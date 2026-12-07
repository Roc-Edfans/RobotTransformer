"""Capture sparse, real attention traces and summarize the M5 experiments."""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import textwrap
import time
from learning.archive_paths import write_report
from collections import Counter
from pathlib import Path


ROOT = Path('outputs/dual_branch')
RUNS = ('m5a', 'm5b')
MODELS = {'m2_50': 'M2-50', 'm3_50': 'M3-50', 'm4': 'M4-B', 'm5a': 'M5-A', 'm5b': 'M5-B'}
COLORS = dict(zip(MODELS, ('#7E8492', '#A86923', '#23659B', '#168474', '#9A3F88')))
GROUPS = {'pure_attribute': ('Pure attribute', '纯属性'),
          'distance': ('Distance', '距离关系'), 'relative_spatial': ('Relative spatial', '相对空间关系'),
          'container_state_reasoning': ('Container state', '容器状态推理'),
          'dynamic_reference': ('Dynamic reference', '动态参考'),
          'subtasks_1': ('One subtask', '单子任务'), 'subtasks_2': ('Two subtasks', '两个子任务'),
          'subtasks_3': ('Three subtasks', '三个子任务'), 'compound': ('All compound', '全部复合任务')}
FIGURES = ROOT / 'figures'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, contents):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(contents, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def verify_m4():
    import torch
    from evaluate import evaluate_samples, load_checkpoint
    from learning.data import load_splits

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    path = Path('checkpoints/m4_best.pt')
    model, tokenizer, checkpoint = load_checkpoint(path)
    samples = load_splits(splits=['validation'])['validation']
    expected = {row['sample_id']: row for row in read_jsonl(Path('outputs/m4/m4_validation_predictions.jsonl'))}
    started = time.perf_counter()
    metrics, records = evaluate_samples(model, tokenizer, samples, checkpoint['config']['max_decode_steps'])
    seconds = time.perf_counter() - started
    matched = sum(row['predicted_actions'] == expected[row['sample_id']]['predicted_actions'] for row in records)
    revision = hashlib.sha256(path.read_bytes()).hexdigest()
    wanted = '7d4ef3bf192fd1ae4991f309d1dc61efccabcab043f0cb9c2496f6a697ecc32e'
    if matched != len(samples) or revision != wanted:
        raise RuntimeError(f'M4-B regression: {matched}/{len(samples)} predictions match, SHA256={revision}')
    write_json(ROOT / 'm4b_regression.json', {'checkpoint_epoch': checkpoint['epoch'],
               'parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'sha256': revision, 'matching_sequences': matched, 'wall_seconds': seconds, 'validation': metrics})


def entity_labels(rows, state):
    from models.entity_encoder import entity_index

    objects = {entity_index(entity['id']): entity for entity in state['objects']}
    containers = {entity_index(entity['id']): entity for entity in state['containers']}
    labels, candidate_ids = [], []
    for row in rows:
        kind, index = int(row[1]), int(row[2])
        candidate_ids.append(index if kind in (3, 4) else None)
        if kind == 1:
            label = f"Map {state['width']}×{state['height']}"
        elif kind == 2:
            label = f"Robot {tuple(state['robot']['position'])}"
        elif kind == 3:
            obj = objects[index]
            label = f"O{index - 1} {obj['color']} {obj['shape']} {tuple(obj['position'])}"
        elif kind == 4:
            box = containers[index]
            occupancy = 'occupied' if box['object_ids'] else 'empty'
            label = f"C{index - 7} {box['color']} ({occupancy}) {tuple(box['position'])}"
        else:
            x, y = (round(row[8] * (state['width'] - 1)), round(row[9] * (state['height'] - 1)))
            label = f'Obstacle ({x}, {y})'
        labels.append(label)
    return labels, candidate_ids


def capture(variant):
    import torch
    from evaluate import load_checkpoint
    from learning.data import load_splits, source_padding_mask
    from learning.tokenizer import ACTION_TOKENS, ACTION_TO_ID, ids_to_actions

    model, tokenizer, checkpoint = load_checkpoint(f'checkpoints/{variant}_best.pt')
    config = checkpoint['config']
    torch.set_num_threads(config['cpu_threads'])
    torch.set_num_interop_threads(config['interop_threads'])
    output = Path('outputs') / variant
    samples = load_splits(config['data_dir'], ['validation'])['validation']
    predictions = {row['sample_id']: row for row in read_jsonl(output / f'{variant}_validation_predictions.jsonl')}
    selected, cases = set(), []
    with torch.no_grad():
        for group, phrase, prefer_success in (
            ('pure_attribute', r'\bblue sphere\b', True),
            ('distance', r'\bnearest\b|\bclosest\b', True),
            ('relative_spatial', r'\bleft of the red cube\b|\bleft of\b', False),
            ('container_state_reasoning', r'\bempty yellow box\b|\bempty\b', False),
        ):
            options = [s for s in samples if s['sample_id'] not in selected and group in predictions[s['sample_id']]['groups']]
            if not options:
                continue
            sample = min(options, key=lambda s: (predictions[s['sample_id']]['success'] != prefer_success,
                         re.search(phrase, s['instruction'].lower()) is None, len(s['instruction']), s['sample_id']))
            sample_id = sample['sample_id']
            selected.add(sample_id)
            record = predictions[sample_id]
            rows = tokenizer.encode(sample)
            source = torch.tensor([rows], dtype=torch.float32)
            mask = source_padding_mask(source)
            greedy = model.greedy_decode(source, mask, config['max_decode_steps'])
            actions = ids_to_actions(greedy[0].tolist())
            if actions != record['predicted_actions']:
                raise RuntimeError(f'Greedy trace differs from stored evaluation: {sample_id}')
            prefix = torch.cat((greedy.new_tensor([[ACTION_TO_ID['BOS']]]), greedy[:, :-1]), dim=1)
            scores, details = model(source, prefix, mask, need_weights=True)
            if not torch.equal(scores.argmax(dim=-1), greedy):
                raise RuntimeError(f'Greedy diagnostic differs from incremental prediction: {sample_id}')
            fusion = details['encoder']
            pointer = details['decoder']['pointer']
            tokens = tokenizer.decode(row[0] for row in rows if row[1] == 0)
            labels, candidates = entity_labels([row for row in rows if row[1] != 0], sample['initial_state'])
            pointer_case = None
            for step, action in enumerate(actions):
                if action['name'] in {'MOVE', 'GRASP'}:
                    action_type = action['name']
                    probabilities = pointer[f'{action_type.lower()}_log_probs'][0, step].exp().tolist()
                    reference = sample['actions'][step] if step < len(sample['actions']) else None
                    pointer_case = {'step': step + 1, 'type': action_type,
                                    'predicted_entity': action['entity_id'],
                                    'expert_entity_at_step': reference['entity_id'] if reference and reference['name'] == action_type else None,
                                    'probabilities': [probabilities[index - 1] if index is not None and index <= len(probabilities)
                                                      else None for index in candidates],
                                    'joint_probability': scores[0, step, greedy[0, step]].exp().item()}
                    break
            reverse = fusion['entity_to_language']
            cases.append({'sample_id': sample_id, 'group': group, 'instruction': sample['instruction'],
                          'success': record['success'], 'reason': record['reason'],
                          'expert_actions': sample['actions'], 'predicted_actions': actions,
                          'first_entity_correct': record['first_entity_accuracy'], 'language_tokens': tokens,
                          'entity_labels': labels, 'pointer': pointer_case,
                          'entity_ids': [None if i is None else f'object_{i - 1}' if i < 7 else f'container_{i - 7}'
                                         for i in candidates],
                          'language_queries_entities': fusion['language_to_entity'][0].mean(dim=0).tolist(),
                          'entities_query_language': reverse[0].mean(dim=0).tolist() if reverse is not None else None,
                          'decoded_tokens': [ACTION_TOKENS[i] for i in greedy[0].tolist()]})
    write_json(output / 'attention_cases.json', {'checkpoint_epoch': checkpoint['epoch'],
               'checkpoint_sha256': hashlib.sha256(Path(config['checkpoint']).read_bytes()).hexdigest(),
               'aggregation': 'Mean of four pre-dropout softmax attention heads. Pointer distribution is conditional on the predicted action type.',
               'cases': cases})


def comparison_values(result, split):
    data = result['splits'][split]
    ar, tf = data['autoregressive'], data['teacher_forced']
    permutation = result['id_permutation'][split]
    return {'TSR': ar['task_success_rate'], 'EM': ar['exact_match'],
            'TF tokens': tf['token_accuracy'], 'First entity': ar['first_entity_accuracy'],
            'TF MOVE': tf['by_action_type']['MOVE']['accuracy'],
            'Action sequence': ar['action_types_accuracy'],
            'Entity | gold type': tf['entity_accuracy_given_gold_type'],
            'ID equivariance': permutation['equivariance_rate'], 'Permuted TSR': permutation['task_success_rate'],
            'Illegal actions': ar['illegal_action_rate']}


def export_figure(plt, figure, name):
    figure.savefig(FIGURES / f'{name}.png', dpi=190)
    figure.savefig(FIGURES / f'{name}.pdf')
    plt.close(figure)


def plot_comparisons(plt, results):
    from matplotlib.ticker import PercentFormatter

    def format_axis(axis, orientation):
        axis.set_axisbelow(True)
        axis.grid(axis=orientation, color='#DFE5EC', linewidth=0.7)
        axis.spines[['right', 'top']].set_visible(False)

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
    for key in ('m4', *RUNS):
        with (Path('outputs') / key / 'history.csv').open(newline='', encoding='utf-8') as source:
            rows = list(csv.DictReader(source))
        for axis, field in zip(axes, ('train_loss', 'validation_loss', 'task_success_rate')):
            points = [(int(row['epoch']), float(row[field])) for row in rows if row[field]]
            x, y = zip(*points)
            axis.plot(x, y, label=MODELS[key], color=COLORS[key], linewidth=1.5,
                      marker='.' if field == 'task_success_rate' else None)
    for axis, title in zip(axes, ('Training loss', 'Validation loss', 'Validation task success')):
        axis.set_title(title, loc='left', fontweight='bold')
        axis.set_xlabel('Epoch')
        format_axis(axis, 'y')
    axes[0].set_ylabel('Mean token NLL')
    axes[1].set_ylabel('Mean token NLL')
    axes[2].set_ylabel('Task success rate')
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False)
    export_figure(plt, figure, 'training_curves')

    figure, axes = plt.subplots(2, 1, figsize=(11, 6.1), sharex=True, layout='constrained')
    labels = ('TSR', 'EM', 'TF tokens', 'First entity', 'TF MOVE', 'Action sequence', 'Entity | gold type')
    centers, width = range(len(labels)), 0.15
    for axis, split in zip(axes, ('train', 'validation')):
        for i, (key, name) in enumerate(MODELS.items()):
            values = comparison_values(results[key], split)
            axis.bar([j + (i - 2) * width for j in centers], [values[label] for label in labels],
                     width=width, color=COLORS[key], label=name)
        axis.set_title(split.capitalize(), loc='left', fontweight='bold')
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        format_axis(axis, 'y')
    axes[-1].set_xticks(list(centers), labels)
    handles, legends = axes[0].get_legend_handles_labels()
    figure.legend(handles, legends, frameon=False, ncols=5, loc='outside lower center')
    figure.suptitle('Full-split evaluation at selected checkpoints', x=0.02, ha='left', fontweight='bold')
    export_figure(plt, figure, 'model_comparison')

    figure, axes = plt.subplots(1, 2, figsize=(12, 5.9), layout='constrained')
    y, width = range(len(GROUPS)), 0.15
    for axis, split in zip(axes, ('train', 'validation')):
        for i, (key, name) in enumerate(MODELS.items()):
            groups = results[key]['splits'][split]['autoregressive']['groups']
            axis.barh([j + (i - 2) * width for j in y], [groups[group]['task_success_rate'] for group in GROUPS],
                      height=width, color=COLORS[key], label=name)
        axis.set_yticks(list(y), [f"{english} (n={groups[key]['samples']})" for key, (english, _) in GROUPS.items()])
        axis.invert_yaxis()
        axis.set_title(split.capitalize(), loc='left', fontweight='bold')
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlabel('Task success rate')
        format_axis(axis, 'x')
    handles, legends = axes[0].get_legend_handles_labels()
    figure.legend(handles, legends, frameon=False, ncols=5, loc='outside lower center')
    figure.suptitle('Task success by group', x=0.02, ha='left', fontweight='bold')
    export_figure(plt, figure, 'task_groups')


def plot_attention(plt, variant, capture_data):
    from matplotlib.ticker import PercentFormatter

    reverse = variant == 'm5b'
    cases = capture_data['cases']
    widths = [4.2, 4.2, 1.25] if reverse else [4.2, 1.25]
    figure = plt.figure(figsize=(15 if reverse else 10, sum(2.5 + 0.19 * len(c['entity_labels']) for c in cases)),
                        layout='constrained')
    figure.suptitle(f"{MODELS[variant]} cross-attention and pointer probabilities · checkpoint {capture_data['checkpoint_epoch']}",
                    x=0.02, ha='left', fontweight='bold', fontsize=15)
    subfigures = figure.subfigures(len(cases), 1, height_ratios=[2.5 + 0.19 * len(c['entity_labels']) for c in cases])
    if len(cases) == 1:
        subfigures = [subfigures]
    for section, case in zip(subfigures, cases):
        axes = section.subplots(1, len(widths), sharey=True, width_ratios=widths)
        tokens, entities = case['language_tokens'], case['entity_labels']
        outcome = 'success' if case['success'] else 'failure'
        caption = f"{case['sample_id']} · {GROUPS[case['group']][0]} · {outcome}"
        instruction = textwrap.fill(case['instruction'], width=115 if reverse else 90)
        section.suptitle(f'{caption}\n{instruction}', x=0.02, ha='left', fontsize=10, fontweight='bold')
        matrices = [list(zip(*case['language_queries_entities']))]
        titles = ['Language queries entities']
        if reverse:
            matrices.append(case['entities_query_language'])
            titles.append('Entities query language')
        maximum = max(max(max(row) for row in matrix) for matrix in matrices)
        for axis, matrix, title in zip(axes, matrices, titles):
            heatmap = axis.imshow(matrix, aspect='auto', interpolation='nearest', cmap='cividis',
                                  vmin=0, vmax=maximum)
            axis.set_xticks(range(len(tokens)), tokens, rotation=55, ha='right', fontsize=7)
            axis.set_title(title, fontsize=9)
        axes[0].set_yticks(range(len(entities)), entities, fontsize=7)
        section.colorbar(heatmap, ax=list(axes[:-1]), fraction=0.024, pad=0.02, label='Mean attention weight')
        pointer_ax = axes[-1]
        pointer = case['pointer']
        if pointer:
            for index, probability in enumerate(pointer['probabilities']):
                if probability is not None:
                    color = COLORS[variant]
                    pointer_ax.barh(index, probability, height=0.62, color=color)
            pointer_ax.set_title(f"P(entity | {pointer['type']})\nStep {pointer['step']} · {pointer['predicted_entity']}", fontsize=9)
        else:
            pointer_ax.set_title('No entity action', fontsize=9)
        pointer_ax.set_ylim(len(entities) - 0.5, -0.5)
        pointer_ax.set_xlim(0, 1)
        pointer_ax.set_xticks([0, 0.5, 1])
        pointer_ax.xaxis.set_major_formatter(PercentFormatter(1))
        pointer_ax.grid(axis='x', alpha=0.18)
        pointer_ax.set_xlabel('Conditional probability', fontsize=8)
    export_figure(plt, figure, f'{variant}_attention')


def percent(value):
    return f'{value:.2%}' if value is not None else '—'


def table(headers, rows):
    return [f"| {' | '.join(headers)} |", f"| {' | '.join(['---'] * len(headers))} |",
            *(f"| {' | '.join(map(str, row))} |" for row in rows), '']


def assert_protocol(results, training):
    historical_ids = read_json(Path('outputs/m4/overfit_samples.json'))['sample_ids']
    for key in RUNS:
        path = Path('outputs') / key
        with (path / 'history.csv').open(newline='', encoding='utf-8') as stream:
            history = list(csv.DictReader(stream))
        checks = [row for row in history if row['task_success_rate']]
        top = max(checks, key=lambda row: (float(row['task_success_rate']), float(row['exact_match']),
                                           -float(row['validation_loss'])))
        recorded = training[key]['baseline']
        if ([int(row['epoch']) for row in history] != list(range(1, 51)) or
                [int(row['epoch']) for row in checks] != list(range(2, 51, 2)) or
                int(top['epoch']) != recorded['best_epoch'] or recorded['best_epoch'] != results[key]['epoch']):
            raise ValueError(f'Formal run does not match the 50-epoch protocol: {key}')
        if read_json(path / 'overfit_samples.json')['sample_ids'] != historical_ids or len(historical_ids) != 128:
            raise ValueError(f'Overfit sample IDs differ from M4-B: {key}')
        if training[key]['overfit']['initial_parameter_sha256'] != recorded['initial_parameter_sha256']:
            raise ValueError(f'Formal initialization differs from its seeded initialization: {key}')
    for split, n in [('train', 2000), ('validation', 300)]:
        for key, run in results.items():
            if run['splits'][split]['autoregressive']['samples'] != n or run['id_permutation'][split]['samples'] != n:
                raise ValueError(f'Unexpected split size: {key}/{split}')
    for name in ('train', 'validation'):
        for group in GROUPS:
            counts = {run['splits'][name]['autoregressive']['groups'][group]['samples'] for run in results.values()}
            if len(counts) != 1:
                raise ValueError(f'Group sample count mismatch: {name}/{group}')


def compact_actions(actions):
    return ' → '.join(action['name'] + (f"({action['entity_id']})" if action['entity_id'] else '')
                      for action in actions)


def paired_success_changes(before, after):
    def outcomes(key):
        path = Path('outputs') / key / f'{key}_validation_predictions.jsonl'
        return {record['sample_id']: record['success'] for record in read_jsonl(path)}

    initial, changed = outcomes(before), outcomes(after)
    if initial.keys() != changed.keys():
        raise ValueError('Paired validation sample IDs differ')
    gained = sum(changed[sample] and not initial[sample] for sample in initial)
    lost = sum(initial[sample] and not changed[sample] for sample in initial)
    return gained, lost


def attention_notes(capture_data):
    rows = []
    for case in capture_data['cases']:
        pointer = case['pointer']
        if pointer:
            predicted = pointer['predicted_entity']
            if len(case['entity_ids']) != len(case['entity_labels']):
                raise ValueError(f"Missing aligned entity IDs in attention case {case['sample_id']}")
            entity_index = case['entity_ids'].index(predicted)
            probability = pointer['probabilities'][entity_index]
            if probability is None or pointer['joint_probability'] > probability + 1e-6:
                raise ValueError(f"Inconsistent pointer probabilities in case {case['sample_id']}")
            tokens = case['language_tokens']
            attention = [row[entity_index] for row in case['language_queries_entities']]
            words = [i for i, token in enumerate(tokens) if token not in {'SRC_BOS', 'SEP', 'SRC_EOS'} and token.isalnum()]
            source = max(words, key=attention.__getitem__)
            observation = f'词 `{tokens[source]}` 查询时分给该实体 {percent(attention[source])}'
            if case['entities_query_language'] is not None:
                reverse = case['entities_query_language'][entity_index]
                strongest = max(words, key=reverse.__getitem__)
                observation += f'，该实体反向查询时分给词 `{tokens[strongest]}` {percent(reverse[strongest])}'
            reference = pointer['expert_entity_at_step'] or '—'
            detail = (f"第 {pointer['step']} 步 `{pointer['type']}` 选择 `{predicted}`，条件概率 {percent(probability)}，"
                      f"联合动作概率 {percent(pointer['joint_probability'])}，同类型同位置专家实体 `{reference}`")
        else:
            detail, observation = '贪心序列没有 MOVE 或 GRASP', '—'
        rows.append([f"`{case['sample_id']}`", case['instruction'], '成功' if case['success'] else f"失败，`{case['reason']}`",
                     detail, observation])
    return rows


def report():
    # A directly invoked Windows Conda interpreter can otherwise resolve foreign BLAS DLLs.
    native = Path(sys.prefix) / 'Library' / 'bin'
    if sys.platform == 'win32' and native.is_dir():
        os.environ['PATH'] = os.pathsep.join((str(native), os.environ.get('PATH', '')))
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    results = {key: read_json(Path('outputs') / key / 'metrics.json')[key] for key in MODELS}
    training = {key: read_json(Path('outputs') / key / 'training_summary.json') for key in MODELS}
    captures = {key: read_json(Path('outputs') / key / 'attention_cases.json') for key in RUNS}
    regression = read_json(ROOT / 'm4b_regression.json')
    assert_protocol(results, training)
    validation = {key: result['splits']['validation']['autoregressive'] for key, result in results.items()}
    best = max(results, key=lambda key: (validation[key]['task_success_rate'], validation[key]['exact_match'],
               -results[key]['splits']['validation']['teacher_forced']['loss']))
    baseline = validation['m4']
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.labelsize': 9, 'axes.titlesize': 11,
                         'font.size': 9, 'pdf.fonttype': 42, 'figure.facecolor': 'white'})
    plot_comparisons(plt, results)
    for variant, data in captures.items():
        plot_attention(plt, variant, data)

    lines = ['# M5 双分支编码与交叉注意力实验', '',
             f"**{MODELS[best]} 的验证 TSR 最高，为 {percent(validation[best]['task_success_rate'])}。** "
             f"M4-B 为 {percent(baseline['task_success_rate'])}。正式对比使用原有 2,000 条训练样本和 300 条验证样本。", '',
             '## M4-A 历史队列终止与工程清理', '',
             'M4-A 在先前暂停前已完成 50 轮，最佳权重为第 50 轮，验证 TSR 9.67%，EM 8.00%。被中断的步骤是 M3-50 存在性掩码评价。M4-A 留作诊断，历史队列状态见 [停机核验](outputs/m4b_verification/experiment_status.json)。', '',
             '训练记录集中在各模型目录。每个阶段保留一份可续训状态，正式训练另保留一份最佳权重。新队列将训练日志直接写入模型目录。'
             ' 清理了两份空启动日志，历史权重、输出和冻结数据通过 142 项既有哈希核对。 [本轮清理记录](outputs/dual_branch/cleanup.json)', '',
             '## M4-B 权重与验证复现', '',
             f"严格加载 `checkpoints/m4_best.pt` 第 {regression['checkpoint_epoch']} 轮权重，在相同 300 条验证数据上复现 {regression['matching_sequences']}/300 条完整贪心序列，"
             f"TSR {percent(regression['validation']['task_success_rate'])}，EM {percent(regression['validation']['exact_match'])}，"
             f"首实体准确率 {percent(regression['validation']['first_entity_accuracy'])}。复现耗时 {regression['wall_seconds']:.2f} 秒。"
             ' [复现数据与权重哈希](outputs/dual_branch/m4b_regression.json)', '',
             '## 结构、注意力方向与维度', '',
             '沿用 M4-B 的词表、共享颜色和形状词嵌入、23 列输入、实体顺序、归一化坐标、输入缩放与绝对正弦位置。先加原位置编码，再把语言词与 `SRC_BOS`、`SEP`、`SRC_EOS` 收入语言分支，把地图、机器人、物体、容器及障碍物收入实体分支。'
             ' 两个分支分别右填充。两个单层 Encoder 的参数独立，特征为 `H_L [B,L,64]` 和 `H_E [B,E,64]`。', '',
             '```text',
             'H_L = Encoder_L(E_L)                         H_E = Encoder_E(E_E)',
             'C_L = MHA_L(Q=H_L, K=H_E, V=H_E)            L_new = LN(H_L + Dropout(C_L))',
             'M5-A: E_out = H_E',
             'M5-B: C_E = MHA_E(Q=H_E, K=H_L, V=H_L)      E_out = LN(H_E + Dropout(C_E))',
             'Memory = Concat(L_new, E_out)                MemoryMask = Concat(L_mask, E_mask)',
             '```', '',
             '两个方向都读取融合前特征，由手写 MHA 投影 Q、K、V。每头维度 16，注意力权重分别为 `[B,4,L,E]` 和 `[B,4,E,L]`，Decoder 的 Memory 和掩码分别为 `[B,L+E,64]` 和 `[B,L+E]`。'
             ' 自回归预测对静态输入只做一次编码。Pointer 从 `E_out` 按真实 ID 收集 `[B,10,64]` 候选，通过 `[B,10]` 存在掩码排除缺失实体，并输出 `[B,T,21]` 联合动作对数概率。'
             ' 每增加一个融合方向增加 16,768 个可训练参数。训练继续使用 NLL 和 21 项动作词表。', '',
             '## 训练过程与 CPU 成本', '',
             'M5-A 与 M5-B 各自在 M4-B 原来的同一组 128 条样本上验证过拟合。正式训练按种子 42 分别重新初始化，使用 CPU 4 个计算线程和 1 个算子间线程。'
             ' 每轮保存训练与验证损失，每两轮对全验证集计算自回归 TSR 和 EM。50 轮内关闭早停。最佳轮依次比较验证 TSR、EM、损失。'
             ' 101 项测试覆盖分支位置及掩码、融合 QKV、候选实体映射、前后向数值、无泄漏推理及 checkpoint 兼容性。'
             ' Pointer 用负无穷屏蔽 PAD、BOS 和缺失实体，训练 NLL 和梯度为有限值。 [测试记录](outputs/dual_branch/tests.txt)', '']
    lines += table(['过拟合验证', '样本', '实际轮数', 'TSR', 'EM', '墙钟秒'],
                   [[MODELS[key], 128, row['epochs'], percent(row['best_validation_task_success_rate']),
                     percent(row['best_validation_exact_match']), f"{row['wall_seconds']:.2f}"]
                    for key in RUNS for row in [training[key]['overfit']]])
    lines += table(['模型', '正式轮数', '最佳轮', '可训练参数', '训练更新秒', '总墙钟秒'],
                   [[name, row['epochs'], row['best_epoch'], f"{results[key]['parameters']:,}",
                     f"{row['train_seconds']:.2f}", f"{row['wall_seconds']:.2f}"]
                    for key, name in MODELS.items() for row in [training[key]['baseline']]])
    lines += ['训练更新秒累计各轮优化步骤的墙钟时间，总墙钟秒包含训练期间评价与写盘。旧模型计时沿用历史运行，存在负载差异。'
              ' 完整记录见 [M5-A 逐轮 CSV](outputs/m5a/history.csv) 与 [M5-B 逐轮 CSV](outputs/m5b/history.csv)。', '',
              '[训练、验证 Loss 和验证 TSR](outputs/dual_branch/figures/training_curves.png) · [PDF](outputs/dual_branch/figures/training_curves.pdf)', '',
              '## 训练集与验证集指标', '',
              'TSR 由独立环境执行器计算。EM 比较完整动作序列，动作类型序列准确率含顺序、长度与 EOS。TF MOVE 包含动作类型和目标，给定正确类型的实体准确率仅统计 MOVE 与 GRASP。'
              ' ID 一致率要求对照置换后映射的整条预测序列。非法动作率以物理回放实际尝试的动作数为分母。延迟为单样本输入编码及贪心解码，排除环境回放，M5 计时前预热一次。', '']
    for split, title in [('train', '训练集'), ('validation', '验证集')]:
        lines += [f'### {title}', '']
        headers = ['模型', 'TSR', 'EM', 'TF Token', '首实体', 'TF MOVE', '动作类型序列', '实体丨正确类型',
                   'ID 一致率', '置换 TSR', '非法动作率', '推理均值 / 中位数 ms']
        rows = []
        for key, name in MODELS.items():
            ar = results[key]['splits'][split]['autoregressive']
            rows.append([name, *[percent(v) for v in comparison_values(results[key], split).values()],
                         f"{ar['inference_mean_ms']:.2f} / {ar['inference_median_ms']:.2f}"])
        lines += table(headers, rows)
    lines += ['[主要指标图](outputs/dual_branch/figures/model_comparison.png) · [PDF](outputs/dual_branch/figures/model_comparison.pdf)', '',
              '## 分组任务成功率', '', '各分组沿用既有定义。同一条样本可能进入多个分组。', '']
    for split, title in [('train', '训练集'), ('validation', '验证集')]:
        grouping = {key: result['splits'][split]['autoregressive']['groups'] for key, result in results.items()}
        lines += [f'### {title}', '']
        lines += table(['分组', '样本数', *MODELS.values()],
                       [[name, grouping['m4'][group]['samples'],
                         *[percent(grouping[key][group]['task_success_rate']) for key in MODELS]]
                        for group, (_, name) in GROUPS.items()])
    lines += ['验证纯属性组只有 15 条，单条样本就会改变 6.67 个百分点。验证表现仅覆盖该组实际出现的属性和任务。', '',
              '[分组结果图](outputs/dual_branch/figures/task_groups.png) · [PDF](outputs/dual_branch/figures/task_groups.pdf)', '',
              '## 注意力热力图与 Pointer', '',
              '每个模型从验证集选择四个案例，覆盖纯属性、距离、相对空间和容器状态，并保存对应贪心轨迹。热力图为真实权重的四头平均，按每条样本统一两个方向的色标。'
              ' 条形图是第一条带实体的预测动作中给定预测动作类型的 Pointer 概率。每个案例重新运行实际贪心推理，再用贪心前缀重放，复核逐步 argmax 和已保存的动作序列。', '']
    for variant, data in captures.items():
        name = MODELS[variant]
        lines += [f'### {name}', '',
                  f'[{name} 热力图](outputs/dual_branch/figures/{variant}_attention.png) · '
                  f'[PDF](outputs/dual_branch/figures/{variant}_attention.pdf) · [案例与数值](outputs/{variant}/attention_cases.json)', '']
        lines += table(['样本', '指令', '任务结果', 'Pointer 首次实体决策', '样例注意力读数'], attention_notes(data))
        failure = next((case for case in data['cases'] if case['group'] == 'relative_spatial' and not case['success']), None)
        if failure:
            lines += [f"相对空间案例 `{failure['sample_id']}` 的专家动作为 `{compact_actions(failure['expert_actions'])}`，"
                      f"预测为 `{compact_actions(failure['predicted_actions'])}`。", '']
    lines += ['交叉注意力描述融合时各查询对键的分配，Pointer 概率描述 Decoder 在特定动作类型下的目标分布。热力图属于描述性观察，空间关系能力仍以实际分组执行结果评价。', '',
              '## 失败模式、局限与保留建议', '']
    for key in RUNS:
        current = validation[key]
        deltas = [f"{100 * (current[field] - baseline[field]):+.2f}" for field in ('task_success_rate', 'first_entity_accuracy')]
        deltas += [f"{100 * (current['groups'][group]['task_success_rate'] - baseline['groups'][group]['task_success_rate']):+.2f}"
                   for group in ('distance', 'relative_spatial', 'compound')]
        gained, lost = paired_success_changes('m4', key)
        lines += [f"- {MODELS[key]} 相对 M4-B 的变化为 TSR {deltas[0]}、首实体 {deltas[1]}、距离 {deltas[2]}、"
                  f"相对空间 {deltas[3]}、复合任务 {deltas[4]} 个百分点。逐条配对得到 {gained} 条转为成功、{lost} 条转为失败。"]
    lines += ['']
    for key in ('m4', *RUNS):
        reasons = Counter({reason: count for reason, count in validation[key]['reasons'].items() if reason != 'OK'})
        breakdown = '、'.join(f'`{reason}` {count} 条' for reason, count in reasons.most_common(3))
        lines += [f'- {MODELS[key]} 常见的验证失败结果为 {breakdown}。']
    extra_parameters = results['m5b']['parameters'] - results['m5a']['parameters']
    extra_seconds = training['m5b']['baseline']['wall_seconds'] - training['m5a']['baseline']['wall_seconds']
    spatial_delta, compound_delta = [100 * (validation['m5b']['groups'][group]['task_success_rate'] -
                                             validation['m5a']['groups'][group]['task_success_rate'])
                                     for group in ('relative_spatial', 'compound')]
    lines += ['', f'双向融合相对单向增加 {extra_parameters:,} 个参数，正式训练总墙钟变化 {extra_seconds:+.2f} 秒。'
              f"验证 TSR 变化 {100 * (validation['m5b']['task_success_rate'] - validation['m5a']['task_success_rate']):+.2f} 个百分点，"
              f"首实体变化 {100 * (validation['m5b']['first_entity_accuracy'] - validation['m5a']['first_entity_accuracy']):+.2f}，"
              f"相对空间变化 {spatial_delta:+.2f}，复合任务变化 {compound_delta:+.2f} 个百分点。", '']
    net_successes = round((validation[best]['task_success_rate'] - baseline['task_success_rate']) * baseline['samples'])
    if net_successes == 0:
        lines += ['建议保留 M4-B 作为后续默认架构。三种 Pointer 架构中最高 TSR 与 M4-B 持平。'
                  '保留两种 M5 配置、权重和结果用于复核。']
    else:
        lines += [f'建议将 {MODELS[best]} 保留为双分支候选，本次相对 M4-B 净增 {net_successes} 条验证成功。'
                  '继续保留 M4-B 作为对照。']
    lines += ['', '本实验只有一个随机种子，验证差异无法推断统计显著性。后续仍需解决相对关系指代、复合任务的动作顺序与提前结束，以及 ID 变化下的稳定性。动态参考评价仍使用初始场景和自身动作历史进行预测。', '']
    write_report('dual_branch_report.md', '\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--verify-m4', action='store_true')
    action.add_argument('--capture', choices=RUNS)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.verify_m4:
        verify_m4()
    elif args.capture:
        capture(args.capture)
    else:
        report()


if __name__ == '__main__':
    main()
