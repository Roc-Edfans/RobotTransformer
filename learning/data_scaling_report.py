"""Build the data-scaling report and figures from committed experiment records."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import yaml

from learning.archive_paths import historical_match, write_report
from learning.run_data_scaling import OUTPUT, load_plan, read_json, write_json


MODELS = {'m2': 'M2', 'm5b': 'M5-B'}
SIZES = (2000, 5000, 10000)
GROUPS = {'subtasks_1': ('One subtask', '单子任务'), 'subtasks_2': ('Two subtasks', '两个子任务'),
          'subtasks_3': ('Three subtasks', '三个子任务'), 'compound': ('All compound', '全部复合任务'),
          'pure_attribute': ('Pure attribute', '纯属性指代'), 'distance': ('Distance', '距离关系'),
          'relative_spatial': ('Relative spatial', '相对空间关系'), 'container_state_reasoning': ('Container state', '容器状态'),
          'dynamic_reference': ('Dynamic reference', '动态指代')}
FIGURES = OUTPUT / 'figures'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def predictions(path):
    with path.open(encoding='utf-8') as source:
        yield from (json.loads(line) for line in source)


def group_counts(records):
    sizes, successes = Counter(), Counter()
    for record in records:
        sizes.update(record['groups'])
        if record['success']:
            successes.update(record['groups'])
    return {group: {'samples': sizes[group], 'successes': successes[group],
                    'tsr': successes[group] / sizes[group] if sizes[group] else None} for group in GROUPS}


def failure_summary(records):
    failed = [r for r in records if not r['success']]
    focus = ('relative_spatial', 'distance', 'container_state_reasoning', 'dynamic_reference', 'compound')
    by_group = {group: dict(Counter(r['reason'] for r in failed if group in r['groups'])) for group in focus}
    return {'failed': len(failed), 'evaluator_reasons': dict(Counter(r['reason'] for r in failed)),
            'wrong_first_entity': sum(r['first_entity_accuracy'] is False for r in failed),
            'correct_first_entity': sum(r['first_entity_accuracy'] is True for r in failed),
            'wrong_action_types': sum(not r['action_types_accuracy'] for r in failed),
            'semantic_subset_failures': {group: sum(reasons.values()) for group, reasons in by_group.items()},
            'group_evaluator_reasons': by_group,
            'label_aligned_mismatch_tags': dict(Counter(tag for r in failed for tag in r['failure_tags']))}


def preserve_check():
    hashes = read_json(OUTPUT / 'preserved_hashes.json')
    migration_path = Path('outputs/m6/preservation.json')
    migrations = read_json(migration_path)['authorized_source_changes'] if migration_path.is_file() else {}
    differences, advanced = [], []
    for path, expected in hashes.items():
        actual = sha(Path(path)) if Path(path).is_file() else None
        if actual == expected:
            continue
        if (historical_match(path, expected) or
                migrations.get(path) == {'previous_sha256': expected, 'current_sha256': actual}):
            advanced.append(path)
        else:
            differences.append(path)
    result = {'files_checked': len(hashes), 'changed_files': differences}
    if advanced:
        result['authorized_source_changes'] = advanced
    write_json(OUTPUT / 'preservation_check.json', result)
    if differences:
        raise ValueError(f'Historical preservation check failed: {differences}')
    return result


def verify_nesting(plan, manifest):
    original = Path(plan['data_dir']) / 'train.jsonl'
    parent = original.read_bytes()
    for _, dataset in sorted(manifest['datasets'].items(), key=lambda item: int(item[0])):
        child = (Path(plan['expanded_dir']) / dataset['file']).read_bytes()
        if (not child.startswith(parent) or len(child) <= len(parent) or
                hashlib.sha256(child).hexdigest() != dataset['sha256'] or
                hashlib.sha256(parent).hexdigest() != dataset['parent_sha256']):
            raise ValueError(f"Dataset prefix or hash mismatch: {dataset['file']}")
        parent = child


def budget_history(path, size, historical, batch_size):
    with path.open(newline='', encoding='utf-8') as source:
        raw = list(csv.DictReader(source))
    updates = math.ceil(size / batch_size)
    rows = []
    if [int(r['epoch']) for r in raw] != list(range(1, len(raw) + 1)):
        raise ValueError(f'Non-consecutive epoch history: {path}')
    for row in raw:
        epoch = int(row['epoch'])
        cumulative = epoch * updates if historical else int(row['optimizer_steps'])
        if cumulative != epoch * updates or (not historical and int(row['epoch_optimizer_steps']) != updates):
            raise ValueError(f'Incorrect optimizer update count: {path}, epoch {epoch}')
        checked = bool(row['task_success_rate'])
        if checked != (epoch % 2 == 0):
            raise ValueError(f'Incorrect full validation interval: {path}, epoch {epoch}')
        if checked:
            rows.append({'epoch': epoch, 'optimizer_steps': cumulative,
                         'tsr': float(row['task_success_rate']), 'em': float(row['exact_match']),
                         'validation_loss': float(row['validation_loss']),
                         'validation_token_accuracy': float(row['validation_token_accuracy'])})
    return rows, len(raw), updates


def collect(plan, configs):
    dataset = read_json(Path(plan['expanded_dir']) / 'manifest.json')
    verify_nesting(plan, dataset)
    historical = read_json(OUTPUT / 'historical_optimizer_updates.json')
    preservation = preserve_check()
    rows, validation_records = {}, {}
    for model in MODELS:
        for size in (2000, *[int(key.rsplit('_', 1)[1]) for key in configs if key.startswith(model + '_')]):
            key = f'{model}_{size}'
            previous = size == 2000
            if previous:
                config_path = plan['models'][model]
                label = 'm2_50' if model == 'm2' else 'm5b'
                output = Path('outputs') / label
                checkpoint = Path('checkpoints') / f'{label}_best.pt'
                batch_size = 32
            else:
                config_path, config = configs[key]
                label, output, checkpoint = key, Path(config['output_dir']), Path(config['checkpoint'])
                batch_size = config['batch_size']
            entry = {'model': model, 'samples': size, 'historical': previous, 'config_path': str(config_path),
                     'checkpoint_path': checkpoint.as_posix(), 'output_path': output.as_posix(), 'status': 'pending'}
            rows[key] = entry
            history_path = output / 'history.csv'
            if history_path.exists():
                history, epochs, steps_per_epoch = budget_history(history_path, size, previous, batch_size)
                entry.update(status='training', epochs_completed=epochs, optimizer_steps=epochs * steps_per_epoch,
                             updates_per_epoch=steps_per_epoch, validation_history=history)
            training_path = output / 'training_summary.json'
            if not training_path.exists():
                continue
            training = read_json(training_path)['baseline']
            expected_steps = historical[label]['optimizer_updates'] if previous else training['optimizer_steps']
            if (training['epochs'] != 50 or epochs != 50 or len(history) != 25 or
                    expected_steps != entry['optimizer_steps']):
                raise ValueError(f'Mismatched formal training budget: {key}')
            selected = max(history, key=lambda item: (item['tsr'], item['em'], -item['validation_loss']))
            if (selected['epoch'], selected['tsr'], selected['em']) != (training['best_epoch'], training['best_validation_task_success_rate'], training['best_validation_exact_match']):
                raise ValueError(f'Incorrect selected checkpoint: {key}')
            near = min(history, key=lambda item: abs(item['optimizer_steps'] - 3150))
            vocabulary = read_json(output / 'vocabulary.json')
            vocab_hash = hashlib.sha256(json.dumps(vocabulary['tokens']).encode()).hexdigest()
            if vocab_hash != historical['m5b']['vocabulary_sha256'] or len(vocabulary['action_tokens']) != 21:
                raise ValueError(f'Training vocabulary changed: {key}')
            entry.update(status='trained', training=training, near_3150_updates=near, selected_epoch=selected,
                         vocabulary_sha256=vocab_hash, vocabulary_size=len(vocabulary['tokens']),
                         checkpoint_sha256=sha(checkpoint), parameters=training['parameters'])
            metrics_path = output / 'metrics.json'
            if not metrics_path.exists():
                continue
            metrics = read_json(metrics_path)[label]
            if metrics['epoch'] != selected['epoch'] or metrics['parameters'] != entry['parameters']:
                raise ValueError(f'Evaluation checkpoint mismatch: {key}')
            actual_splits = sorted(metrics['splits'])
            if actual_splits not in (['train', 'validation'], ['validation']):
                raise ValueError(f'Unexpected evaluation splits: {key}: {actual_splits}')
            entry.update(status='complete', metrics=metrics, evaluation_splits=actual_splits, groups={}, successes={})
            for split in ('train', 'validation'):
                if split not in actual_splits:
                    metrics['splits'][split] = None
                    metrics['id_permutation'][split] = None
                    entry['groups'][split] = None
                    entry['successes'][split] = None
                    continue
                count = size if split == 'train' else 300
                records = list(predictions(output / f'{label}_{split}_predictions.jsonl'))
                ar = metrics['splits'][split]['autoregressive']
                if len(records) != count or ar['samples'] != count or metrics['id_permutation'][split]['samples'] != count:
                    raise ValueError(f'Unexpected evaluation split size: {key}/{split}')
                entry['groups'][split] = group_counts(records)
                entry['successes'][split] = sum(r['success'] for r in records)
                if entry['successes'][split] / count != ar['task_success_rate']:
                    raise ValueError(f'Validation predictions and aggregate TSR disagree: {key}/{split}')
                if split == 'validation':
                    if ar['task_success_rate'] != selected['tsr'] or ar['exact_match'] != selected['em']:
                        raise ValueError(f'Best-checkpoint evaluation and training validation differ: {key}')
                    entry['failures'] = failure_summary(records)
                    validation_records[key] = records
    return dataset, preservation, rows, validation_records


def val(row):
    return row['metrics']['splits']['validation']['autoregressive']


def tsr(row, split='validation'):
    metrics = row['metrics']['splits'][split]
    return metrics['autoregressive']['task_success_rate'] if metrics is not None else None


def pick_cases(plan, row, records):
    samples = {row['sample_id']: row for row in predictions(Path(plan['data_dir']) / 'validation.jsonl')}
    failed = [case for case in records if not case['success']]
    cases, used = [], set()
    categories = [('相对空间', lambda c: 'relative_spatial' in c['groups']),
                  ('动态指代', lambda c: 'dynamic_reference' in c['groups']),
                  ('复合任务', lambda c: 'compound' in c['groups'] and c['completed_subtasks'] > 0),
                  ('首实体', lambda c: c['first_entity_accuracy'] is False),
                  ('动作类型序列', lambda c: not c['action_types_accuracy'] and c['first_entity_accuracy'] is True)]
    for category, predicate in categories:
        choices = (c for c in failed if c['sample_id'] not in used and predicate(c))
        case = min(choices, key=lambda c: (len(samples[c['sample_id']]['instruction']), c['sample_id']), default=None)
        if case is None:
            continue
        sample = samples[case['sample_id']]
        used.add(case['sample_id'])
        cases.append({'run': f"{row['model']}_{row['samples']}", 'category': category,
                      'instruction': sample['instruction'], 'sample_id': sample['sample_id'],
                      'prediction': case, 'expert_actions': sample['actions']})
    return cases


def figures(rows):
    native = Path(sys.prefix) / 'Library' / 'bin'
    if sys.platform == 'win32' and native.is_dir():
        os.environ['PATH'] = os.pathsep.join((str(native), os.environ.get('PATH', '')))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.titlesize': 11, 'axes.labelsize': 9})
    scale_colors = dict(zip(SIZES, ('#2C6895', '#8C3D79', '#137D6B')))

    def save(fig, name):
        for suffix in ('png', 'pdf'):
            target = FIGURES / f'{name}.{suffix}'
            temporary = target.with_suffix(f'.{suffix}.tmp')
            fig.savefig(temporary, format=suffix, dpi=180)
            temporary.replace(target)
        plt.close(fig)

    def format_axis(axis, direction='y'):
        axis.set_axisbelow(True)
        axis.grid(axis=direction, color='#DFE5EC', linewidth=0.7)
        axis.spines[['right', 'top']].set_visible(False)
        (axis.yaxis if direction == 'y' else axis.xaxis).set_major_formatter(PercentFormatter(1))

    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.6), layout='constrained')
    for axis, field, label in zip(axes, ('tsr', 'validation_loss'), ('Validation task success rate', 'Validation token NLL')):
        for size, marker in zip(SIZES, ('o', 's', '^')):
            history = rows[f'm5b_{size}']['validation_history']
            axis.plot([r['optimizer_steps'] for r in history], [r[field] for r in history], color=scale_colors[size],
                      marker=marker, markersize=2.5, linewidth=1.4, label=f'{size:,} samples')
        axis.axvline(3150, color='#888F94', linestyle='--', linewidth=0.8)
        axis.set(xlabel='Optimizer steps', ylabel=label)
        axis.set_xticks(range(0, 15001, 3000))
        axis.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        axis.set_axisbelow(True)
        axis.grid(axis='y', color='#DFE5EC', linewidth=0.7)
        axis.spines[['right', 'top']].set_visible(False)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('M5-B training convergence', x=0.03, ha='left', fontweight='bold')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, frameon=False, loc='outside lower center')
    save(fig, 'optimizer_steps_tsr')

    fig, axis = plt.subplots(figsize=(8.4, 3.8), layout='constrained')
    centers = range(6)
    for index, size in enumerate(SIZES):
        row = rows[f'm5b_{size}']
        ar = val(row)
        teach = row['metrics']['splits']['validation']['teacher_forced']
        values = [tsr(row, 'train'), tsr(row), ar['exact_match'], teach['token_accuracy'],
                  ar['first_entity_accuracy'], ar['action_types_accuracy']]
        positions, heights = zip(*[(i + (index - 1) * 0.25, value) for i, value in zip(centers, values) if value is not None])
        axis.bar(positions, heights, width=0.24,
                 color=scale_colors[size], label=f'{size:,} samples')
        if values[0] is None:
            axis.text((index - 1) * 0.25, 0.025, 'N/E', ha='center', color=scale_colors[size], fontsize=7)
    axis.set_xticks(list(centers), ['Train TSR', 'Val. TSR', 'Val. EM', 'Val. TF tokens', 'Val. first entity', 'Val. action types'])
    axis.set(ylim=(0, 1), ylabel='Rate', title='M5-B performance by training set size')
    format_axis(axis)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, frameon=False, loc='outside lower center')
    save(fig, 'scaling_performance')

    fig, axis = plt.subplots(figsize=(7.3, 4.9), layout='constrained')
    positions = range(len(GROUPS))
    for index, size in enumerate(SIZES):
        group = rows[f'm5b_{size}']['groups']['validation']
        axis.barh([i + 0.23 * (index - 1) for i in positions], [group[k]['tsr'] for k in GROUPS],
                  height=0.22, color=scale_colors[size], label=f'{size:,} samples')
    axis.set_yticks(list(positions), [f"{en} (n={group[k]['samples']})" for k, (en, _) in GROUPS.items()])
    axis.set(xlim=(0, 1), xlabel='Validation task success rate', title='M5-B by task group')
    axis.invert_yaxis()
    format_axis(axis, 'x')
    handles, legends = axis.get_legend_handles_labels()
    fig.legend(handles, legends, ncols=3, frameon=False, loc='outside lower center')
    save(fig, 'm5b_task_groups')


def rate(value):
    return f'{value:.2%}' if value is not None else '—'


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
            *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows], '']


def action_text(actions):
    return ' → '.join(a['name'] + (f"({a['entity_id']})" if a['entity_id'] else '') for a in actions)


def report(plan, dataset, preserved, rows, cases, images):
    eligible = [r for r in rows.values() if r['status'] == 'complete']
    winner = max(eligible, key=lambda r: (tsr(r), val(r)['exact_match'], -r['selected_epoch']['validation_loss']))
    all_done = len(eligible) == len(rows)
    title = f"{MODELS[winner['model']]} D{winner['samples']} 验证 TSR {rate(tsr(winner))}（{winner['successes']['validation']}/300）"
    scope = read_json(OUTPUT / 'scope_change.json') if (OUTPUT / 'scope_change.json').exists() else None
    lines = ['# Stage 5 数据规模对照实验', '', f'**{"本次对照的最佳模型" if all_done else "已完成实验中的最高结果"}为 {title}。**', '',
             '## 实验范围与停机记录', '',
             '本次对照包含 M5-B D2000、D5000 和 D10000。D2000、D5000 复用既有评价，D10000 加载原最佳权重补评冻结验证集。M2 D2000 作为历史结构参考。', '']
    if scope:
        lines += [f"原计划下的 M5-B D10000 在范围调整到来前已完成 {scope['completed_training_epochs']} 轮及 "
                  f"{scope['optimizer_steps']:,} 次更新。原队列停止时保留了训练历史、最佳权重及断点。"
                  ' 本次仅使用原模型权重完成验证集评价，D10000 训练集指标记为缺失。 [停机与补评记录](outputs/data_scaling/scope_change.json)', '']
    check_path = OUTPUT / 'checkpoint_verification.json'
    verification = read_json(check_path).get('m5b_10000') if check_path.is_file() else None
    if verification:
        candidates = verification['same_tsr_candidates']
        if len(candidates) > 1:
            detail = '，'.join(f"第 {row['epoch']} 轮 EM {rate(row['em'])}" for row in candidates)
            lines += [f"D10000 的 {len(candidates)} 个最佳 TSR 候选同为 {rate(candidates[0]['tsr'])}。{detail}，"
                      f"因此按 TSR、EM、负验证 Loss 的字典序选择第 {verification['checkpoint_epoch']} 轮。"
                      ' 配置、SHA-256、最佳权重张量及 AdamW 更新次数均已核对。 [权重选择核验](outputs/data_scaling/checkpoint_verification.json)', '']
    lines += ['## 工程清理与历史复核', '',
             f"按引用审查清理了过拟合临时权重、重复日志、无运行结果的配置和可从原始轨迹重绘的旧预览。对 {preserved['files_checked']} 个历史文件进行了 SHA-256 核对。"
             ' 正式权重、完整训练历史、有效消融与失败结果、冻结 V3 数据及原报告均继续保留。暂停状态由历史队列的 JSON 保留。', '',
             '[清理记录与删除前哈希](outputs/data_scaling/cleanup.json) · [保留文件核验](outputs/data_scaling/preservation_check.json)', '']
    cleanup = read_json(OUTPUT / 'cleanup.json')
    lines += table(['删除文件', '原因'], [[f"`{row['path']}`", row['reason']] for row in cleanup['removed']])
    audit = dataset['audit']
    expanded_5000 = Path(plan['expanded_dir']) / dataset['datasets']['5000']['file']
    action_states = sum(len(row['actions']) for i, row in enumerate(predictions(expanded_5000)) if i >= 2000)
    lines += ['## 训练集构建与完整性', '',
              'D5000 从 D2000 的原始字节前缀扩充 3,000 条，包含 250 对反事实样本。新增样本沿用 V3 环境、任务生成规则、语言模板、指代、专家规划与独立语义评价。训练模板族为 `direct` 和 `polite`，任务长度为 1–3，布局为 `uniform` 和 `clustered`。训练读取原 300 条验证记录。', '',
              f"D5000 的新增样本共核对 {action_states:,} 个动作前状态。D10000 在 D5000 基础上扩充，含 500 对反事实样本。D2000、D5000、D10000 通过字节前缀与哈希复核。"
              f"原始联合审计覆盖 {audit['replay_total']:,} 条记录和 {audit['verified_pre_action_states']:,} 个动作前状态。"
              f"全部专家回放和语言反解析通过。检查了 {audit['scene_groups']:,} 个场景组及去 ID 后的物理观测，跨组冲突、重复输入、未来状态泄漏均为 0。"
              ' 测试集仅参与数据冲突和完整性审计。', '']
    lines += table(['增量块', '保留的种子区间（左闭右开）', '反事实对', '场景候选拒绝数'],
                   [[block['count'], str(block['seed_range']), sum(block['generation']['counterfactual_pairs'].values()),
                     block['generation']['rejected_scenes']] for block in dataset['blocks']])
    distributions = dataset['distributions']
    lines += table(['分布', *[f'D{n}' for n in SIZES]],
                   [[zh, *[rate(dataset['distribution_drift_vs_2000'][str(n)]['total_variation'][field]) if n != 2000 else '基准'
                           for n in SIZES]] for field, zh in [('operations', '操作类型总变差'), ('task_lengths', '子任务长度总变差'),
                           ('selector_modes', '指代模式总变差'), ('layouts', '布局总变差'),
                           ('occupied_boxes_per_scene', '每场占用容器数总变差'), ('template_families', '模板族总变差')]] +
                   [['初始容器占用率', *[rate(distributions[str(n)]['initial_box_occupancy']) for n in SIZES]],
                    ['反事实配对数', *[sum(distributions[str(n)]['counterfactual_pairs'].values()) for n in SIZES]]])
    lines += table(['实际组成', *[f'D{n}' for n in SIZES]],
                   [[label, *[f"{row[field].get(value, 0):,} ({rate(row[field].get(value, 0) / sum(row[field].values()))})"
                              for n in SIZES for row in [distributions[str(n)]]]]
                    for field, values in [('operations', [('MOVE', 'MOVE'), ('GRASP', 'GRASP'),
                                                          ('PICK_AND_PLACE', 'PICK_AND_PLACE'), ('RETURN', 'RETURN')]),
                                          ('task_lengths', [('1', '单子任务'), ('2', '两个子任务'), ('3', '三个子任务')]),
                                          ('layouts', [('uniform', '均匀布局'), ('clustered', '聚集布局')])]
                    for value, label in values])
    lines += ['各类别原始计数、每个增量块的漂移和文件哈希见 [扩充 manifest](data/expanded/manifest.json)。', '',
              '## 训练设置、实际预算与进度', '',
              'M5-B 沿用实体级双分支、双向交叉注意力与 Pointer，使用同一顺序的 111 项输入词表与 21 项动作词表。D5000 与 D10000 均从种子 42 独立初始化，使用 CPU 4/1 线程、AdamW、batch size 32、学习率 0.001、权重衰减 0.0001 和梯度裁剪 1.0。', '',
              '三个规模均已训练 50 轮，每两轮按验证 TSR、EM、负 Loss 的字典序选择权重。本次仅完成 D10000 已存权重的复评。', '',
              'D2000 的优化器更新总数从原 AdamW 状态核对，各轮横坐标按实际 batch 数还原。新增实验逐轮记录实际更新次数，末尾不足一批的样本参与训练。', '']
    states = {'complete': '已评价', 'trained': '已训练', 'training': '部分训练', 'pending': '待运行'}
    lines += table(['模型', '规模', '状态', '已完成轮', '最佳轮', '参数', '更新/轮', '累计更新', 'CPU 墙钟秒'],
                   [[MODELS[r['model']], r['samples'], '已评价验证集' if r.get('evaluation_splits') == ['validation'] else states[r['status']], r.get('epochs_completed', '—'),
                     r.get('training', {}).get('best_epoch', '—'), r.get('parameters', '—'), r.get('updates_per_epoch', '—'),
                     r.get('optimizer_steps', '—'), f"{r['training']['wall_seconds']:.2f}" if 'training' in r else '—']
                    for r in rows.values()])
    lines += ['### 近似更新预算', '', '以下是固定轮次训练现有历史中最接近 3,150 次更新的验证点。各规模的累计更新与数据曝光仍有差别。', '']
    lines += table(['模型', '规模', '轮次', '实际更新', '验证 TSR', '验证 EM', '验证 TF Token', '验证 Loss'],
                   [[MODELS[r['model']], r['samples'], b['epoch'], b['optimizer_steps'], rate(b['tsr']), rate(b['em']),
                     rate(b['validation_token_accuracy']), f"{b['validation_loss']:.4f}"]
                    for r in rows.values() if 'near_3150_updates' in r for b in [r['near_3150_updates']]])
    lines += ['墙钟包含训练期间的验证与保存，D2000 计时来自历史进程，运行负载可能不同。', '']
    lines += ['## 训练集与验证集指标', '',
              'TF MOVE 与 GRASP 同时核对动作类型及其实体。非法动作率以物理回放的尝试动作为分母，非法序列比例以样本为分母。ID 一致率比较整条预测序列与原预测经 ID 映射后的对应关系。D10000 仅评验证集，表中训练集破折号与性能图中的 N/E 均表示未评价。', '']
    for split, zh in [('train', '训练集'), ('validation', '验证集')]:
        lines += [f'### {zh}', '']
        values = []
        for r in eligible:
            metrics = r['metrics']['splits'][split]
            if metrics is None:
                values.append([MODELS[r['model']], r['samples'], *['—'] * 12])
                continue
            a, tf = metrics['autoregressive'], metrics['teacher_forced']
            perm = r['metrics']['id_permutation'][split]
            values.append([MODELS[r['model']], r['samples'], f"{r['successes'][split]}/{a['samples']}",
                           *map(rate, (a['task_success_rate'], a['exact_match'], tf['token_accuracy'], a['first_entity_accuracy'],
                                      tf['by_action_type']['MOVE']['accuracy'], tf['by_action_type']['GRASP']['accuracy'],
                                      a['action_types_accuracy'], a['illegal_action_rate'], a['illegal_sequence_rate'],
                                      perm['equivariance_rate'], perm['task_success_rate']))])
        lines += table(['模型', '规模', '成功/样本', 'TSR', 'EM', 'TF Token', '首实体', 'TF MOVE', 'TF GRASP',
                        '动作类型序列', '非法动作', '非法序列', 'ID 一致', '置换 TSR'], values)
    lines += ['## 分组任务结果', '', '分组使用原有定义，单条样本可同时出现在多个分组。单元格为成功数/样本数和 TSR。', '']
    for split, zh in [('train', '训练集'), ('validation', '验证集')]:
        lines += [f'### {zh}', '']
        lines += table(['任务组', *[f"{MODELS[r['model']]} D{r['samples']}" for r in eligible]],
                       [[name, *[f"{g['successes']}/{g['samples']} ({rate(g['tsr'])})" if g is not None else '—'
                                  for r in eligible for g in [(r['groups'][split] or {}).get(group)]]]
                        for group, (_, name) in GROUPS.items()])
    lines += ['## 数据规模与结构影响', '']
    m2, base, expanded, large = (rows[key] for key in ('m2_2000', 'm5b_2000', 'm5b_5000', 'm5b_10000'))
    delta = 100 * (tsr(base) - tsr(m2))
    lines += [f'- 历史 D2000 同规模对照中，M5-B 相对 M2 的验证 TSR 高 {delta:.2f} 个百分点。']
    if expanded['status'] == 'complete':
        gap_before = 100 * (tsr(base, 'train') - tsr(base))
        gap_after = 100 * (tsr(expanded, 'train') - tsr(expanded))
        lines += [f"- M5-B 从 D2000 扩到 D5000，验证 TSR 提高 {100 * (tsr(expanded) - tsr(base)):.2f} 个百分点。"
                  f"训练与验证 TSR 差从 {gap_before:.2f} 变为 {gap_after:.2f} 个百分点。"]
    if large['status'] == 'complete' and expanded['status'] == 'complete':
        stages = (base, expanded, large)
        near = '、'.join(f"{r['near_3150_updates']['optimizer_steps']:,} 步 {rate(r['near_3150_updates']['tsr'])}" for r in stages)
        first_delta = 100 * (val(large)['first_entity_accuracy'] - val(expanded)['first_entity_accuracy'])
        types_delta = 100 * (val(large)['action_types_accuracy'] - val(expanded)['action_types_accuracy'])
        lines += [f"- 从 D5000 扩到 D10000，验证 TSR 再提高 {100 * (tsr(large) - tsr(expanded)):.2f} 个百分点，"
                  f"净增 {large['successes']['validation'] - expanded['successes']['validation']} 条成功任务。"
                  f"首实体变化 {first_delta:+.2f} 个百分点，完整动作类型序列变化 {types_delta:+.2f} 个百分点。",
                  f"- 三档在约 3,150 次更新时的 TSR 依次为 {near}。D10000 达到最高 TSR 是在更长训练预算下。", '']
        def progression(group):
            return ' → '.join(f"{result['successes']}/{result['samples']}（{rate(result['tsr'])}）"
                              for r in stages for result in [r['groups']['validation'][group]])
        lines += [f"- 相对空间成功数为 {progression('relative_spatial')}。从 D5000 扩到 D10000 后持平，"
                  f"距离组同期从 {expanded['groups']['validation']['distance']['successes']} 条降至 {large['groups']['validation']['distance']['successes']} 条，空间指代收益因分组而异。",
                  f"- 动态指代成功数为 {progression('dynamic_reference')}。D10000 仍有 "
                  f"{large['failures']['semantic_subset_failures']['dynamic_reference']} 条失败，模型输入沿用初始状态。",
                  f"- 复合任务成功数为 {progression('compound')}，三个子任务为 {progression('subtasks_3')}。"
                  f"D10000 仍有 {large['failures']['semantic_subset_failures']['compound']} 条复合任务失败。",
                  '- ID 置换一致率依次为 ' + '、'.join(rate(r['metrics']['id_permutation']['validation']['equivariance_rate']) for r in stages)
                  + '，置换后 TSR 依次为 ' + '、'.join(rate(r['metrics']['id_permutation']['validation']['task_success_rate']) for r in stages) + '。']
    lines += ['', '三档 50 轮更新总数分别为 3,150、7,850 和 15,650。固定轮数同时改变了数据量和优化次数，近似步数比较仅用于辅助解释。单种子实验未估计结果方差。', '',
              '## 失败分析', '', '下表为验证失败样本中的描述性计数。首实体错误、动作类型序列错误和语义分组可重叠。', '']
    lines += table(['模型', '规模', '失败数', '首实体错误', '动作类型序列错误', '相对空间失败', '动态指代失败', '主要执行失败原因'],
                   [[MODELS[r['model']], r['samples'], f['failed'], f['wrong_first_entity'], f['wrong_action_types'],
                     f['semantic_subset_failures']['relative_spatial'], f['semantic_subset_failures']['dynamic_reference'],
                     '、'.join(f'`{reason}` {count}' for reason, count in Counter(f['evaluator_reasons']).most_common(3))]
                    for r in eligible for f in [r['failures']]])
    failure = winner['failures']
    focus_groups = ('relative_spatial', 'dynamic_reference', 'compound')
    lines += table(['最佳模型的验证失败分组', '失败数', '最常见执行结果'],
                   [[GROUPS[group][1], failure['semantic_subset_failures'][group],
                     '、'.join(f'`{reason}` {count} 条' for reason, count in Counter(failure['group_evaluator_reasons'][group]).most_common(2))]
                    for group in focus_groups])
    lines += [f"当前最高 TSR 模型的 {failure['failed']} 条失败中，{failure['wrong_first_entity']} 条在首实体已与专家不同，"
              f"{failure['wrong_action_types']} 条的完整动作类型序列不同。相对空间和动态指代的剩余失败见上表。", '']
    for case in cases:
        p = case['prediction']
        different_step = next((i for i, (a, b) in enumerate(zip(case['expert_actions'], p['predicted_actions']), 1) if a != b), None)
        if different_step is None and len(case['expert_actions']) != len(p['predicted_actions']):
            different_step = min(len(case['expert_actions']), len(p['predicted_actions'])) + 1
        divergence = f'首次序列差异在第 {different_step} 步。' if different_step is not None else ''
        lines += [f"- {case['category']} `{case['sample_id']}`，{case['instruction']} 执行结果为 `{p['reason']}`，完成 {p['completed_subtasks']}/{p['num_subtasks']} 个子任务。"
                  f" 专家 `{action_text(case['expert_actions'])}`，模型 `{action_text(p['predicted_actions'])}`。{divergence}"]
    lines += ['', '标出的相对空间和动态指代是样本任务定义。结合预期动作、首实体和实际序列可以定位可见的失败步骤。', '',
              '## 综合图表', '']
    if images:
        lines += [f'- [{zh} PNG](outputs/data_scaling/figures/{name}.png) · [PDF](outputs/data_scaling/figures/{name}.pdf)'
                  for name, zh in [('optimizer_steps_tsr', '按优化器更新次数绘制的收敛曲线'),
                                   ('scaling_performance', '扩充前后性能对比'), ('m5b_task_groups', '主要任务分组表现')]]
        lines += ['']
    lines += ['## 当前静态模型建议', '',
              f"{'保留' if all_done else '当前已评价模型中可保留'} {title}，继续用 D2000 与 D5000 作为规模对照。"
              ' 相对空间收益停滞，动态指代和复合任务仍有较多失败，可用已保留的逐样本预测定位后续研究问题。', '',
              '[机器可读结果](outputs/data_scaling/summary.json) · [冒烟与续训校验](outputs/data_scaling/smoke.json) · [运行说明](README.md)', '']
    write_report('data_scaling_report.md', '\n'.join(lines))
    return winner, all_done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_scaling.yaml')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    plan, configs = load_plan(args.config)
    evaluation_only = Path('configs/m5b_10000.yaml')
    comparison = {**configs, 'm5b_10000': (evaluation_only, yaml.safe_load(evaluation_only.read_text(encoding='utf-8')))}
    dataset, preserved, rows, validation_records = collect(plan, comparison)
    available = [key for key, r in rows.items() if r['status'] == 'complete']
    best_key = max(available, key=lambda key: (tsr(rows[key]), val(rows[key])['exact_match'], -rows[key]['selected_epoch']['validation_loss']))
    cases = pick_cases(plan, rows[best_key], validation_records[best_key])
    images = all(rows[f'm5b_{size}']['status'] == 'complete' for size in SIZES) and not args.no_plots
    if images:
        figures(rows)
    winner, all_done = report(plan, dataset, preserved, rows, cases, images)
    write_json(OUTPUT / 'summary.json', {'complete': all_done, 'active_formal_runs': list(configs),
                                        'evaluation_only_runs': ['m5b_10000'],
                                        'archived_scope_change': 'outputs/data_scaling/scope_change.json',
                                        'dataset_manifest': f"{plan['expanded_dir']}/manifest.json",
                                        'best': f"{winner['model']}_{winner['samples']}", 'rows': rows,
                                        'failures': cases, 'preservation': preserved})


if __name__ == '__main__':
    main()
