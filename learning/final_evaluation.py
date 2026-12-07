"""Stage 8: freeze, audit, resumable inference. Never trains or selects on test scores."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

import torch

from dataset.generate_dataset import generate
from dataset.analyze_dataset import audit
from dataset.split_manager import load_config, combinations
from dataset.state_codec import digest, state_hash
from dataset.task import Task
from dataset.task_evaluator import evaluate
from evaluate import load_checkpoint, prediction_record, summarize
from learning.physics_constraint import rollout

OUT = Path('outputs/final_evaluation')
DATA = Path('data/final_test')
MODELS = [('m2_50', 'm2_50_best.pt', False, 2000),
          ('m5b_2000', 'm5b_best.pt', False, 2000),
          ('m5b_5000', 'm5b_5000_best.pt', False, 5000),
          ('m7_5000', 'm5b_5000_best.pt', True, 5000),
          ('m5b_10000', 'm5b_10000_best.pt', False, 10000)]
SPLITS = ['test_' + s for s in ('id', 'language', 'composition', 'length', 'obstacle', 'layout', 'counterfactual')]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(s) for s in f]


def preserved():
    return {p.as_posix(): sha(p) for root in ('data', 'checkpoints', 'outputs')
            for p in Path(root).rglob('*') if p.is_file()
            and not p.is_relative_to(DATA) and not p.is_relative_to(OUT)}


def verify(mapping):
    bad = [p for p, h in mapping.items() if not Path(p).is_file() or sha(p) != h]
    if bad:
        raise ValueError('Frozen files changed: ' + str(bad))


def prepare():
    if (DATA / 'freeze.json').exists():
        verify(read(DATA / 'freeze.json')['files'])
        verify(read(OUT / 'preserved.json'))
        print('Existing frozen test data verified; no regeneration.', flush=True)
        return
    if (DATA / 'manifest.json').exists():
        raise RuntimeError('Unfrozen generated data exists; inspect before proceeding, never silently regenerate.')
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'preserved.json').exists():
        write(OUT / 'preserved.json', preserved())
    verify(read(OUT / 'preserved.json'))
    cfg = load_config()
    cfg.update(seed=20261204, output_dir=DATA.as_posix(), counterfactual_splits=['test_counterfactual'],
               counterfactual_pairs={'position': 15, 'color': 10, 'occupancy': 10, 'language': 15})
    cfg['splits'] = {s: {'count': 300 if s == 'test_id' else 100, 'seed_start': 100000000 + i * 1000000}
                     for i, s in enumerate(SPLITS)}
    specs = []
    for name, ck, constrained, n in MODELS:
        model, tokenizer, checkpoint = load_checkpoint('checkpoints/' + ck)
        specs.append(dict(name=name, checkpoint='checkpoints/' + ck, sha256=sha('checkpoints/' + ck),
                          config=checkpoint['config'], epoch=checkpoint['epoch'], training_samples=n,
                          parameters=sum(p.numel() for p in model.parameters()), constrained=constrained))
    protocol = dict(models=specs, generation=cfg, max_steps=32, batch_size=1,
                    cpu_threads=4, interop_threads=1, python=platform.python_version(), torch=torch.__version__,
                    termination=['EOS', 'PHYSICAL_FAILURE', 'NO_AVAILABLE_ACTION', 'STEP_LIMIT'],
                    sequence_policy='Attempted prefix including first failed action; excludes every later action.',
                    timing='wall ms: serialization + initial encoding + autoregressive decode + live physics; excludes scoring; one historical-validation warmup per model',
                    inference_inputs=['instruction', 'initial_state'],
                    statistical_scope='ID: Wilson 95%; four paired exact two-sided McNemar tests, unadjusted; fixed checkpoints',
                    counterfactual_semantics='Both variants independently succeed AND predictions differ; also report exact expert action-delta match as conservative secondary measure',
                    source_hashes={p.as_posix(): sha(p) for root in ('dataset', 'environment', 'models', 'learning')
                                   for p in Path(root).glob('*.py')} | {'evaluate.py': sha('evaluate.py')})
    write(OUT / 'protocol.json', protocol)
    history = {p.as_posix(): rows(p) for p in Path('data').rglob('*.jsonl') if not p.is_relative_to(DATA)}
    generate(cfg, blocked_samples=[r for rs in history.values() for r in rs], sample_id_start=100000, pair_id_start=1000)
    new = [r for s in SPLITS for r in rows(DATA / (s + '.jsonl'))]
    # Reuse the complete V3 audit, including its training primitive/template baseline.
    acfg = deepcopy(cfg)
    original = load_config()
    acfg['splits'] = {'train': original['splits']['train'], **cfg['splits']}
    acfg['counterfactual_splits'] = ['train', 'test_counterfactual']
    checked = audit(history['data/train.jsonl'] + new, acfg,
                    pair_quotas={'train': original['counterfactual_pairs'], 'test_counterfactual': cfg['counterfactual_pairs']})
    checked['note'] = 'Replay includes 2000 historical training rows as reference plus all 900 new rows.'
    write(OUT / 'data_audit.json', checked)
    overlaps = {}
    functions = {'scene': lambda r: state_hash(r['initial_state']),
                 'sample': lambda r: digest([r['initial_state'], r['instruction']]),
                 'group': lambda r: r['scene_group_id'], 'sample_id': lambda r: r['sample_id'],
                 'seed': lambda r: r['environment_seed']}
    for path, old in history.items():
        overlaps[path] = {k: len({f(r) for r in new} & {f(r) for r in old}) for k, f in functions.items()}
        assert not any(overlaps[path].values()), (path, overlaps[path])
    axis = {}
    for path, old in history.items():
        old_templates = {t for r in old for t in r['template_ids']}
        old_combinations = set().union(*(combinations(Task.from_dict(r['task'])) for r in old))
        axis[path] = {'language_template_overlap': sorted({t for r in new if r['split']=='test_language' for t in r['template_ids']} & old_templates),
                      'heldout_combination_overlap': sorted(set(map(tuple, cfg['heldout_combinations'])) & old_combinations)}
    for path in ('data/train.jsonl', 'data/expanded/train_5000.jsonl', 'data/expanded/train_10000.jsonl', 'data/validation.jsonl'):
        assert not axis[path]['language_template_overlap'] and not axis[path]['heldout_combination_overlap']
    distributions = {s: {'action_types': dict(Counter(a['name'] for r in new if r['split']==s for a in r['actions'])),
                         'obstacle_counts': dict(Counter(len(r['initial_state']['obstacles']) for r in new if r['split']==s)),
                         'object_counts': dict(Counter(len(r['initial_state']['objects']) for r in new if r['split']==s))} for s in SPLITS}
    write(OUT / 'independence.json', dict(overlaps=overlaps, axes=axis, distributions=distributions,
          limitation='Fresh samples and scenes, not newly invented OOD definitions. Heldout templates/combinations were present in historical diagnostic tests.'))
    files = {p.as_posix(): sha(p) for p in DATA.glob('*') if p.is_file()}
    files.update({(OUT/p).as_posix(): sha(OUT/p) for p in ('protocol.json', 'data_audit.json', 'independence.json', 'preserved.json')})
    write(DATA / 'freeze.json', dict(frozen_before_inference=True, samples=len(new), files=files))
    print('FROZEN: 900 samples, audited and hashed before inference.', flush=True)


def ratios(records):
    def ratio(num, den):
        return dict(numerator=num, denominator=den, value=num/den if den else None)
    n = len(records)
    result = {k: ratio(sum(bool(r[k]) for r in records if r[k] is not None), sum(r[k] is not None for r in records))
              for k in ('success', 'exact_match', 'first_entity_accuracy', 'action_types_accuracy')}
    result['completed_subtask_rate'] = ratio(sum(r['completed_subtasks'] for r in records), sum(r['num_subtasks'] for r in records))
    result['illegal_action_rate'] = ratio(sum(r['illegal_actions'] for r in records), sum(r['attempted_actions'] for r in records))
    result['illegal_sequence_rate'] = ratio(sum(r['illegal_actions'] > 0 for r in records), n)
    result['inference_mean_ms'] = ratio(sum(r['inference_ms'] for r in records), n)
    import statistics
    result['inference_median_ms'] = dict(value=statistics.median(r['inference_ms'] for r in records), observations=n, numerator=None, denominator=None)
    return result


def run():
    freeze = read(DATA / 'freeze.json')
    verify(freeze['files'])
    protocol = read(OUT / 'protocol.json')
    verify(protocol['source_hashes'])
    verify(read(OUT / 'preserved.json'))
    torch.set_num_threads(protocol['cpu_threads'])
    torch.set_num_interop_threads(protocol['interop_threads'])
    for spec in protocol['models']:
        assert sha(spec['checkpoint']) == spec['sha256']
        model, tokenizer, checkpoint = load_checkpoint(spec['checkpoint'])
        warmup = rows('data/validation.jsonl')[0]
        rollout(model, tokenizer, warmup['instruction'], warmup['initial_state'], 32, constrained=spec['constrained'])
        for split in SPLITS:
            dest = OUT / spec['name'] / split
            dest.mkdir(parents=True, exist_ok=True)
            signature = digest([sha(DATA/'freeze.json'), sha(OUT/'protocol.json'), spec, split])
            if (dest/'metrics.json').exists():
                saved = read(dest/'metrics.json')
                assert saved['signature'] == signature and saved['prediction_sha256'] == sha(dest/'predictions.jsonl')
                print('SKIP', spec['name'], split, flush=True)
                continue
            samples = rows(DATA/(split+'.jsonl'))
            records = rows(dest/'predictions.jsonl') if (dest/'predictions.jsonl').exists() else []
            # Each complete row is a resumable task record; config checked even for partial combinations.
            if (dest/'signature.json').exists():
                assert read(dest/'signature.json') == signature
            else:
                assert not records
                write(dest/'signature.json', signature)
            assert [r['sample_id'] for r in records] == [s['sample_id'] for s in samples[:len(records)]]
            with (dest/'predictions.jsonl').open('a', encoding='utf-8') as f:
                for s in samples[len(records):]:
                    start = time.perf_counter()
                    result = rollout(model, tokenizer, s['instruction'], s['initial_state'], 32, constrained=spec['constrained'])
                    elapsed = (time.perf_counter()-start)*1000
                    rec = prediction_record(s, result.actions, elapsed)
                    assert rec['attempted_actions'] == len(result.actions)
                    assert bool(rec['illegal_actions']) == (result.termination == 'PHYSICAL_FAILURE')
                    rec.update({k:v for k,v in asdict(result).items() if k != 'actions'})
                    f.write(json.dumps(rec, ensure_ascii=False)+'\n'); f.flush()
                    records.append(rec)
            metric = dict(signature=signature, prediction_sha256=sha(dest/'predictions.jsonl'),
                          parameters=spec['parameters'], summary=summarize(records), counts=ratios(records))
            write(dest/'metrics.json', metric)
            print(spec['name'], split, 'TSR', metric['counts']['success'], flush=True)
    verify(read(OUT/'preserved.json'))
    write(OUT/'integrity.json', dict(unchanged_files=len(read(OUT/'preserved.json')), differences=[]))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['prepare', 'run'])
    args = p.parse_args()
    {'prepare': prepare, 'run': run}[args.command]()
