"""Read-only M6 checkpoint audit, single in-memory gradient probe, and validation replay."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from dataset.state_codec import observation, restore_state, state_before_action
from environment import Action, execute
from evaluate import evaluate_samples
from learning.data import batch_logits, load_splits, source_padding_mask, token_loss
from learning.feedback import FeedbackDataset, feedback_collate, paired_source, rollout
from learning.tokenizer import ACTION_TOKENS, action_ids
from models import build_model
from .data_scaling_report import predictions, sha
from .dynamic_feedback_results import paired_stats
from .run_data_scaling import write_json
from .tokenizer import Tokenizer

RUN = Path('outputs/m6')
AUDIT = RUN / 'diagnosis'
BASELINE = Path('checkpoints/m5b_5000_best.pt')
CONFIG = Path('configs/m6.yaml')
GROUP_PREFIXES = {
    'language_encoder': ('language_encoder.',), 'entity_encoder': ('entity_encoder.',),
    'decoder': ('decoder.',), 'pointer': ('pointer.',),
    'cross_fusion': ('language_to_entity.', 'entity_to_language.', 'language_norm.', 'entity_norm.'),
    'input_embeddings': ('src_embedding.', 'entity_type.', 'entity_id.', 'entity_projection.'),
    'action_embedding': ('tgt_embedding.',),
}
DELTA = ('state_delta.weight', 'state_delta.bias')


def stats(tensor):
    values = tensor.detach().double()
    return {'elements': values.numel(), 'nonzero': int(torch.count_nonzero(values)),
            'l2': values.norm().item(), 'max_abs': values.abs().max().item() if values.numel() else 0.0}


def difference(current, initial):
    measured = stats(current.double() - initial.double())
    norm = stats(initial)['l2']
    measured['relative_l2'] = measured['l2'] / norm if norm else None
    return measured


def compare_weights(payload, initial):
    state = payload['model']
    groups = {}
    for name, prefixes in GROUP_PREFIXES.items():
        keys = [k for k in initial if k.startswith(prefixes)]
        before = torch.cat([initial[k].reshape(-1) for k in keys])
        after = torch.cat([state[k].reshape(-1) for k in keys])
        groups[name] = difference(after, before)
    return {'epoch': payload['epoch'], 'delta': {k: {'value': stats(state[k]), 'change': difference(state[k], initial[k])}
                                               for k in DELTA}, 'shared_parameter_changes': groups}


def changed_state_fields(a, b):
    def fields(state):
        values = {'robot.position': state['robot']['position'], 'robot.holding': state['robot']['holding'],
                  'interaction_target': state['interaction_target']}
        for item in state['objects']:
            for key in ('position', 'is_grasped', 'container_id'):
                values[f"{item['id']}.{key}"] = item[key]
        for item in state['containers']:
            for key in ('occupied', 'object_ids'):
                values[f"{item['id']}.{key}"] = item[key]
        return values
    before, after = fields(a), fields(b)
    return {k: {'from': value, 'to': after[k]} for k, value in before.items() if after[k] != value}


def action_counts(dataset, positions):
    by_type, lengths, absolute, deciles, by_episode = (Counter() for _ in range(5))
    for i, t in positions:
        acts = dataset.actions[i]
        by_type[ACTION_TOKENS[acts[t]].split('_')[0]] += 1
        lengths[len(acts)] += 1
        absolute[t] += 1
        deciles[min(9, t * 10 // max(len(acts) - 1, 1))] += 1
        by_episode[i] += 1
    return {'by_action': dict(by_type), 'action_length': dict(lengths), 'absolute_steps': dict(absolute),
            'relative_step_bins': dict(deciles), 'per_trajectory': dict(Counter(by_episode.values())),
            'total': sum(by_type.values())}


def sampling_audit(dataset, history):
    count = 0
    sampled, unique = [], set()
    active_by_epoch = []
    for row in history:
        epoch = int(row['epoch'])
        if not epoch:
            continue
        trained = dataset.select_epoch(epoch)
        assert trained == json.loads(row['sampling'])
        sampled.extend(dataset.positions)
        unique.update(dataset.positions)
        active_by_epoch.append({'epoch': epoch, **trained})
        count += int(row['epoch_optimizer_steps'])
    all_positions = [(i, t) for i, acts in enumerate(dataset.actions) for t in range(len(acts))]
    full = action_counts(dataset, all_positions)
    actual = action_counts(dataset, sampled)
    expected = defaultdict(float)
    for i, t in all_positions:
        kind = ACTION_TOKENS[dataset.actions[i][t]].split('_')[0]
        expected[kind] += 1 / len(dataset.actions[i]) / len(dataset.actions)
    return {'full': full, 'sampled': actual, 'equal_trajectory_weight_expected_action_share': dict(expected),
            'unique_positions_seen': len(unique), 'possible_positions': len(all_positions),
            'updates_in_csv': count, 'all_logged_epoch_counts_reproduced': True, 'per_epoch': active_by_epoch}


def gradient_probe(config, tokenizer, dataset, initial):
    model = build_model(tokenizer, config)
    model.load_state_dict(initial, strict=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    grouped = {id(p) for group in optimizer.param_groups for p in group['params']}
    params = dict(model.named_parameters())
    selected = []
    kinds = Counter()
    for i, actions in enumerate(dataset.actions):
        sample = dataset.samples[i]
        for t, action in enumerate(sample['actions']):
            kind = action['name']
            if t == 0 or kind not in {'MOVE', 'GRASP', 'RELEASE', 'EOS'} or kinds[kind] >= 2:
                continue
            current = state_before_action(sample, t)
            changes = changed_state_fields(sample['initial_state'], current)
            if changes:
                kinds[kind] += 1
                selected.append((i, t, changes))
                break
        if len(selected) == 8:
            break
    assert len(selected) == 8 and set(kinds) == {'MOVE', 'GRASP', 'RELEASE', 'EOS'}
    dataset.positions = [(i, t) for i, t, _ in selected]
    batch = feedback_collate([dataset[j] for j in range(len(selected))])
    audits = []
    for index, (i, t, changes) in enumerate(selected):
        current = state_before_action(dataset.samples[i], t)
        env = restore_state(dataset.samples[i]['initial_state'])
        for action in dataset.samples[i]['actions'][:t]:
            assert execute(env, Action(**action)).success
        assert observation(env) == current
        assert batch['decoder_input_ids'][index, :t+1].tolist() == [1, *dataset.actions[i][:t]]
        target = batch['target_ids'][index]
        assert target.nonzero().flatten().tolist() == [t] and target[t].item() == dataset.actions[i][t]
        assert batch['src_ids'][index, :, :23].ne(batch['src_ids'][index, :, 23:]).any()
        audits.append({'sample_id': dataset.samples[i]['sample_id'], 'step': t, 'action': dataset.samples[i]['actions'][t], 'changes': changes})
    before = {k: params[k].detach().clone() for k in DELTA}
    logits = batch_logits(model, batch)
    loss = token_loss(logits, batch['target_ids'], log_probs=True) / len(selected)
    loss.backward()
    grads = {k: stats(params[k].grad) for k in DELTA}
    assert grads['state_delta.weight']['l2'] > 0
    preclip = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    return {'sampled_positions': audits, 'loss': loss.item(), 'total_gradient_norm_before_clip': preclip.item(),
            'parameters': {k: {'requires_grad': params[k].requires_grad, 'optimizer_registered': id(params[k]) in grouped,
                               'gradient_before_clip': grads[k], 'gradient_after_clip': stats(params[k].grad),
                               'one_step_delta': difference(params[k], before[k]),
                               'adamw_step': int(optimizer.state[params[k]]['step'])} for k in DELTA}}


@torch.no_grad()
def sensitivity(model, tokenizer, sample, *, before_carry=False):
    release = next(i for i, a in enumerate(sample['actions']) if a['name'] == 'RELEASE')
    grasp = max(i for i in range(release) if sample['actions'][i]['name'] == 'GRASP')
    assert grasp > 0 and release > grasp + 1
    initial = state_before_action(sample, 0)
    prefix_end = release - int(before_carry)
    prefix = torch.tensor([[1, *action_ids(sample['actions'][:prefix_end])]])
    rows = tokenizer.encode(sample)

    def features(current):
        source = paired_source(rows, current, tokenizer.token_to_id).unsqueeze(0)
        raw0, rawt = source.split(23, dim=-1)
        entities = raw0[..., 1].ne(0)
        e0, et = model.source_features(raw0), model.source_features(rawt)
        change = et - e0
        residual = model.state_delta(change).masked_fill(~entities[..., None], 0)
        fused = e0 + residual
        actual = model.embed_source(source)
        torch.testing.assert_close(actual, model.position(fused * math.sqrt(model.d_model)), atol=0, rtol=0)
        memory, _ = model.encode(source, source_padding_mask(source))
        captured = []

        def capture(_, inputs):
            captured.append(inputs)

        with model.pointer.register_forward_pre_hook(capture):
            output, _ = model.decode(prefix, memory, need_weights=True)
        hidden, candidates, present = captured[0]
        final_hidden = hidden[:, -1:, :]
        keys = model.pointer.key(candidates)
        move = (model.pointer.move_query(final_hidden) @ keys.transpose(-2, -1) / math.sqrt(model.d_model)).flatten()[present.flatten()]
        grasp = (model.pointer.grasp_query(final_hidden) @ keys[:, :6].transpose(-2, -1) / math.sqrt(model.d_model)).flatten()[present[:, :6].flatten()]
        common, _ = memory
        return {'E0': e0[entities], 'Et': et[entities], 'Et_minus_E0': change[entities],
                'fusion': fused[entities], 'encoder_memory': common[0], 'pointer_candidates': candidates[present],
                'pointer_move_logits': move, 'pointer_grasp_logits': grasp,
                'action_type_logits': model.pointer.action_type(final_hidden).flatten(), 'probabilities': output[0, -1].exp()}

    names = [('initial', 0), ('after_approach', grasp), ('after_grasp', grasp + 1),
             ('carrying_before_release', release), ('after_release', release + 1)]
    snapshots = [(label, index, state_before_action(sample, index)) for label, index in names]
    e0 = features(initial)
    non_zero_reset = (e0['fusion'] - e0['E0']).double()
    bias = model.state_delta.bias.detach()
    torch.testing.assert_close(e0['fusion'], e0['E0'] + bias, rtol=0, atol=0)
    transitions = []
    for (left_label, left_t, a), (right_label, right_t, b) in zip(snapshots, snapshots[1:]):
        before, after = features(a), features(b)
        torch.testing.assert_close(before['E0'], after['E0'], atol=0, rtol=0)
        keys = [name for name in after if name != 'E0']
        changes = {key: stats(after[key] - before[key]) for key in keys}
        probability_change = after['probabilities'] - before['probabilities']
        transitions.append({'from': left_label, 'to': right_label, 'state_index_before': left_t, 'state_index_after': right_t,
                            'physical_changes': changed_state_fields(a, b), 'tensor_changes': changes,
                            'probability_l1': probability_change.abs().sum().item(),
                            'top_action_before': ACTION_TOKENS[before['probabilities'].argmax().item()],
                            'top_action_after': ACTION_TOKENS[after['probabilities'].argmax().item()],
                            'top_probability_before': before['probabilities'].max().item(),
                            'top_probability_after': after['probabilities'].max().item(),
                            'probabilities_before': before['probabilities'].tolist(), 'probabilities_after': after['probabilities'].tolist()})
    assert all(row['tensor_changes']['probabilities']['l2'] > 0.0 for row in transitions)
    return {'sample_id': sample['sample_id'], 'fixed_history': [ACTION_TOKENS[i] for i in prefix[0].tolist()],
            'history_source': 'expert prefix for sensitivity only, unchanged across interventions',
            'fixed_input_preposition_residual': stats(non_zero_reset), 'bias': stats(bias), 'states': transitions}


def rollout_observation_audit(model, tokenizer, sample):
    initial = observation(restore_state(sample['initial_state']))
    rows = tokenizer.encode({'instruction': sample['instruction'], 'initial_state': initial})
    result = {'sample_id': sample['sample_id']}
    for mode, enabled in (('live', True), ('fixed', False)):
        events = []
        with patch.object(model, 'encode', wraps=model.encode) as watch:
            actions = rollout(model, tokenizer, sample['instruction'], initial, feedback=enabled, trace=events)
        expected = [initial, *[e['state'] for e in events[:-1]]] if enabled else [initial]
        assert len(expected) == watch.call_count
        for call, current in zip(watch.call_args_list, expected):
            raw = paired_source(rows, current, tokenizer.token_to_id).unsqueeze(0)
            torch.testing.assert_close(call.args[0], raw, rtol=0, atol=0)
        result[mode] = {'executed_attempts': len(actions), 'actual_encode_calls': watch.call_count,
                        'current_observation_changes_before_input': sum(a != b for a, b in zip(expected, expected[1:])),
                        'exact_input_matches': len(expected), 'last_execution_result': events[-1]['reason']}
    return result


def validation_comparison(model, tokenizer, validation, max_steps, epoch):
    metrics, records = {}, {}
    for mode, feedback in (('live', True), ('fixed', False)):
        stats_by_mode, rows = evaluate_samples(model, tokenizer, validation, max_steps, feedback=feedback)
        path = AUDIT / f'epoch{epoch}_{mode}_predictions.jsonl'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        temporary.replace(path)
        metrics[mode], records[mode] = stats_by_mode, rows
        print(f'{mode}: TSR={stats_by_mode["task_success_rate"]:.4f} EM={stats_by_mode["exact_match"]:.4f}', flush=True)
    initial_records = list(predictions(RUN / 'epoch0_predictions.jsonl'))
    assert [x['sample_id'] for x in initial_records] == [x['sample_id'] for x in validation]
    deltas = []
    for live, fixed in zip(records['live'], records['fixed']):
        assert live['sample_id'] == fixed['sample_id']
        deltas.append({'sample_id': live['sample_id'], 'changed': live['predicted_actions'] != fixed['predicted_actions'],
                       'live_success': live['success'], 'fixed_success': fixed['success'],
                       'live_reason': live['reason'], 'fixed_reason': fixed['reason']})
    write_json(AUDIT / 'prediction_changes.json', deltas)
    early = {}
    for key, rows in [('epoch0', initial_records), *records.items()]:
        by_length = {}
        for length in sorted({s['num_subtasks'] for s in validation}):
            items = [row for row in rows if row['num_subtasks'] == length]
            by_length[str(length)] = {'cases': len(items), 'premature_eos': sum(row['reason'] == 'PREMATURE_EOS' for row in items)}
        early[key] = {'cases': len(rows), 'premature_eos': sum(r['reason'] == 'PREMATURE_EOS' for r in rows),
                      'eos_before_expert_length': sum(r['eos'] and len(r['predicted_actions']) < len(s['actions']) for r, s in zip(rows, validation)),
                      'by_subtask_count': by_length}
    return {'modes': metrics, 'changed_predictions': sum(row['changed'] for row in deltas),
            'fixed_vs_live': paired_stats(records['fixed'], records['live']), 'early_eos': early}


def audit():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    AUDIT.mkdir(exist_ok=True)
    config = yaml.safe_load(CONFIG.read_bytes())
    checkpoint_files = sorted({p for ext in ('.pt', '.pth', '.ckpt', '.safetensors') for p in RUN.rglob('*'+ext)} |
                              {p for ext in ('.pt', '.pth', '.ckpt', '.safetensors') for p in Path('checkpoints').rglob('*'+ext) if 'm6' in p.stem.lower()})
    payloads = {p: torch.load(p, weights_only=True, map_location='cpu') for p in checkpoint_files}
    archived_results = [RUN/name for name in ('history.csv', 'metrics.json', 'training_summary.json',
                        'epoch0_predictions.jsonl', 'validation_live_predictions.jsonl', 'validation_fixed_predictions.jsonl')]
    protected = {p.as_posix(): sha(p) for p in [*checkpoint_files, BASELINE, CONFIG, *archived_results,
                                               Path('data/train.jsonl'), Path('data/expanded/train_5000.jsonl'), Path('data/validation.jsonl')]}
    initial = payloads[RUN/'epoch0.pt']
    last = payloads[RUN/'baseline_last.pt']
    original = payloads[Path('checkpoints/m6_best.pt')]
    assert initial['epoch'] == original['epoch'] == last['best_epoch'] == 0 and last['epoch'] == 10
    assert all(last['best_weights'][k].equal(p) and original['model'][k].equal(p) for k, p in initial['model'].items())
    assert initial['config'] == last['config'] == config
    candidates = [path for path, payload in payloads.items() if payload['epoch'] == 6]
    chosen_path = candidates[0] if candidates else RUN/'baseline_last.pt'
    chosen = payloads[chosen_path]
    tokenizer = Tokenizer(initial['vocabulary'], 'm6')
    assert chosen['config'] == config and initial['action_tokens'] == ACTION_TOKENS
    if 'action_tokens' in chosen:
        assert chosen['action_tokens'] == ACTION_TOKENS
    model = build_model(tokenizer, config).eval()
    model.load_state_dict(chosen['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    optimizer.load_state_dict(last['optimizer'])
    states = {name: optimizer.state[param] for name, param in model.named_parameters() if name in DELTA}
    adamw = {name: {'registered': True, 'requires_grad': dict(model.named_parameters())[name].requires_grad,
                    'step': int(state['step']), 'first_moment': stats(state['exp_avg']),
                    'second_moment': stats(state['exp_avg_sq'])} for name, state in states.items()}
    splits = load_splits('data', ['train', 'validation'], config['train_file'])
    dataset = FeedbackDataset(splits['train'], tokenizer, False, config['seed'])
    with (RUN/'history.csv').open(newline='', encoding='utf-8') as handle:
        history = list(csv.DictReader(handle))
    sampling = sampling_audit(dataset, history)
    gradient = gradient_probe(config, tokenizer, dataset, initial['model'])
    sample = next(s for s in splits['train'] if any(a['name'] == 'RELEASE' for a in s['actions']))
    print(f'Checking dynamic response at saved epoch {chosen["epoch"]}', flush=True)
    layers = sensitivity(model, tokenizer, sample)
    before_carry = sensitivity(model, tokenizer, sample, before_carry=True)
    evaluation = validation_comparison(model, tokenizer, splits['validation'], config['max_decode_steps'], chosen['epoch'])
    live_records = list(predictions(AUDIT / f'epoch{chosen["epoch"]}_live_predictions.jsonl'))
    case_id = next(row['sample_id'] for row in live_records if row['success'] and len(row['predicted_actions']) >= 5)
    case = next(s for s in splits['validation'] if s['sample_id'] == case_id)
    rollout_check = rollout_observation_audit(model, tokenizer, case)
    assert rollout_check['live']['current_observation_changes_before_input'] > 0
    assert all(sha(Path(p)) == digest for p, digest in protected.items())
    write_json(AUDIT/'metrics.json', {'inventory': {p.as_posix(): compare_weights(payload, initial['model']) for p, payload in payloads.items()},
               'epoch6_checkpoint_paths': [p.as_posix() for p in candidates], 'selected_checkpoint': chosen_path.as_posix(),
               'selected_epoch': chosen['epoch'], 'selected_sha256': protected[chosen_path.as_posix()], 'adamw': adamw,
               'gradient_probe': gradient, 'sensitivity': layers, 'sensitivity_before_carry': before_carry,
               'rollout_observation_audit': rollout_check, 'sampling': sampling, 'evaluation': evaluation,
               'unchanged_sha256': protected})


if __name__ == '__main__':
    audit()
