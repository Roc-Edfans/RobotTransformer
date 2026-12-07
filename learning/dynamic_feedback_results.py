"""Evaluate the selected M6 checkpoint and rebuild the Stage 6 report."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

from learning.archive_paths import historical_match, write_report
from .run_data_scaling import read_json, write_json

OUTPUT = Path('outputs/m6')
STATIC = Path('outputs/m5b_5000')
GROUPS = {
    'subtasks_1': ('单子任务', 'One subtask'),
    'subtasks_2': ('两个子任务', 'Two subtasks'),
    'subtasks_3': ('三个子任务', 'Three subtasks'),
    'compound': ('复合任务', 'Compound'),
    'dynamic_reference': ('动态指代', 'Dynamic reference'),
    'distance': ('距离关系', 'Distance'),
    'relative_spatial': ('相对空间关系', 'Relative spatial'),
    'container_state_reasoning': ('容器状态', 'Container state'),
}
NAMES = {'m5b_5000': 'M5-B D5000', 'live': 'M6 feedback', 'fixed': 'M6 fixed input'}


def archive_audit():
    from .data_scaling_report import sha

    stage5 = Path('outputs/data_scaling')
    original = read_json(stage5 / 'preserved_hashes.json')
    scope = read_json(stage5 / 'scope_change.json')
    original.update(scope['archive_verified'])
    for name in ('metrics', 'predictions'):
        event = scope['follow_up_evaluation']
        original[event[name]] = event[f'{name}_sha256']
    original['checkpoints/m5b_5000_best.pt'] = 'ddf210b99bcba1bf87dc9b795e5f19907aafa03a03153bb0d32be9ea765c5281'
    for row in read_json(Path('data/expanded/manifest.json'))['datasets'].values():
        original[f"data/expanded/{row['file']}"] = row['sha256']
    changed = {}
    allowed_sources = {'models/__init__.py', 'models/entity_encoder.py'}
    for path, expected in original.items():
        actual = sha(Path(path)) if Path(path).is_file() else None
        if expected != actual:
            if path not in allowed_sources and not historical_match(path, expected):
                raise ValueError(f'Historical artifact hash mismatch: {path}')
            changed[path] = {'previous_sha256': expected, 'current_sha256': actual}
    return {'files_checked': len(original), 'authorized_source_changes': changed, 'unexpected_changes': []}


def selected_history():
    with (OUTPUT / 'history.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    checkpoints = [r for r in rows if r['task_success_rate']]
    winner = max(checkpoints, key=lambda r: (float(r['task_success_rate']), float(r['exact_match']), -float(r['validation_loss'])))
    return rows, winner


def evaluate_best():
    import torch
    from evaluate import evaluate_samples, load_checkpoint, permutation_diagnostics, physical_replay, predict, teacher_metrics
    from learning.data import load_splits
    from learning.feedback import feedback_loader, rollout
    from .data_scaling_report import predictions, sha

    archive = archive_audit()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    training = read_json(OUTPUT / 'training_summary.json')['baseline']
    path = Path('checkpoints/m6_best.pt')
    model, tokenizer, checkpoint = load_checkpoint(path)
    config = checkpoint['config']
    samples = load_splits(config['data_dir'], ['validation'])['validation']
    history, selected = selected_history()
    state = torch.load(OUTPUT / 'baseline_last.pt', weights_only=True, map_location='cpu')
    step_counts = {int(p['step'].item()) for p in state['optimizer']['state'].values()}
    assert len(samples) == 300 and len(history) == training['epochs'] + 1
    assert step_counts == {training['optimizer_steps']} == {157 * training['epochs']}
    assert checkpoint['epoch'] == training['best_epoch'] == int(selected['epoch']) == state['best_epoch']
    for name, weight in model.state_dict().items():
        torch.testing.assert_close(weight, state['best_weights'][name], rtol=0, atol=0)

    baseline, baseline_tokenizer, _ = load_checkpoint(config['initial_checkpoint'])
    baseline_metrics = read_json(STATIC / 'metrics.json')['m5b_5000']['splits']['validation']
    baseline_permutation = read_json(STATIC / 'metrics.json')['m5b_5000']['id_permutation']['validation']
    baseline_records = list(predictions(STATIC / 'm5b_5000_validation_predictions.jsonl'))
    assert [r['sample_id'] for r in baseline_records] == [s['sample_id'] for s in samples]
    # The existing static latency excludes the simulator. Benchmark its complete task path once.
    warmup = samples[0]
    physical_replay(warmup['initial_state'], predict(baseline, baseline_tokenizer, warmup))
    times = []
    for sample, record in zip(samples, baseline_records):
        started = time.perf_counter()
        actions = predict(baseline, baseline_tokenizer, sample, config['max_decode_steps'])
        physical_replay(sample['initial_state'], actions)
        times.append((time.perf_counter() - started) * 1000)
        assert actions == record['predicted_actions']

    results = {'m5b_5000': {**baseline_metrics, 'id_permutation': baseline_permutation,
                           'full_task_mean_ms': statistics.mean(times), 'full_task_median_ms': statistics.median(times),
                           'action_types_accuracy_with_physical_stop': action_types_at_stop(baseline_records, samples),
                           'parameters': sum(p.numel() for p in baseline.parameters())}}
    predictions_by_mode = {'m5b_5000': baseline_records}
    positions = sum(len(sample['actions']) for sample in samples)
    for label, enabled in (('live', True), ('fixed', False)):
        predict(model, tokenizer, warmup, feedback=enabled)
        loader = feedback_loader(samples, tokenizer, config['batch_size'], training=False, seed=config['seed'], feedback=enabled)
        tf = teacher_metrics(model, loader)
        assert tf['tokens'] == positions
        ar, records = evaluate_samples(model, tokenizer, samples, config['max_decode_steps'], feedback=enabled)
        id_metrics = permutation_diagnostics(model, tokenizer, samples, records, config['max_decode_steps'], feedback=enabled)
        results[label] = {'teacher_forced': tf, 'autoregressive': ar, 'id_permutation': id_metrics,
                          'parameters': training['parameters'], 'full_task_mean_ms': ar['inference_mean_ms'],
                          'full_task_median_ms': ar['inference_median_ms']}
        predictions_by_mode[label] = records
        outfile = OUTPUT / f'validation_{label}_predictions.jsonl'
        temporary = outfile.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
        temporary.replace(outfile)
        print(f'{label}: TSR={ar["task_success_rate"]:.4f} EM={ar["exact_match"]:.4f}', flush=True)

    final_live = results['live']
    assert final_live['autoregressive']['task_success_rate'] == float(selected['task_success_rate'])
    assert final_live['autoregressive']['exact_match'] == float(selected['exact_match'])
    assert abs(final_live['teacher_forced']['loss'] - float(selected['validation_loss'])) < 1e-7
    assert (OUTPUT / 'epoch0.pt').is_file() and read_json(OUTPUT / 'epoch0_metrics.json')['teacher_forced']['tokens'] == positions

    examples = select_cases(samples, predictions_by_mode)
    for example in examples:
        sample = example.pop('sample')
        for label, enabled in (('live', True), ('fixed', False)):
            trace = []
            actions = rollout(model, tokenizer, sample['instruction'], sample['initial_state'], config['max_decode_steps'],
                              feedback=enabled, trace=trace)
            assert actions == example[label]['predicted_actions']
            example[f'{label}_trace'] = trace
    write_json(OUTPUT / 'cases.json', examples)
    paired = {label: paired_stats(predictions_by_mode[label], predictions_by_mode['live'])
              for label in ('m5b_5000', 'fixed')}
    write_json(OUTPUT / 'preservation.json', archive)
    write_json(OUTPUT / 'metrics.json', {'checkpoint_epoch': checkpoint['epoch'], 'checkpoint_sha256': sha(path),
               'validation_sha256': sha(Path(config['data_dir']) / 'validation.jsonl'), 'validation_cases': len(samples),
               'supervised_validation_positions': positions, 'timing_protocol': 'Batch one, one warmup, observation/encoding, decoding and simulator execution; excludes semantic scoring and ID diagnostics.',
               'training': training, 'results': results, 'paired_vs_live': paired})


def paired_stats(reference, candidate):
    assert [r['sample_id'] for r in reference] == [r['sample_id'] for r in candidate]
    rows = list(zip(reference, candidate))
    return {group: {'gained': sum(not a['success'] and b['success'] for a, b in chosen),
                    'lost': sum(a['success'] and not b['success'] for a, b in chosen), 'samples': len(chosen)}
            for group in ('all', *GROUPS)
            for chosen in [[(a, b) for a, b in rows if group == 'all' or group in b['groups']]]}


def action_types_at_stop(records, samples):
    assert [r['sample_id'] for r in records] == [s['sample_id'] for s in samples]
    return sum([a['name'] for a in record['predicted_actions'][:record['attempted_actions']]] ==
               [a['name'] for a in sample['actions']] for record, sample in zip(records, samples)) / len(samples)


def select_cases(samples, records):
    joined = list(zip(samples, records['m5b_5000'], records['live'], records['fixed']))

    def with_release(record):
        return any(action['name'] == 'RELEASE' for action in record['predicted_actions'])

    successes = [row for row in joined if row[2]['success']]
    failures = [row for row in joined if not row[2]['success']]
    cases = []
    for outcome, candidates in (('success', successes), ('failure', failures)):
        if not candidates:
            continue
        if outcome == 'success':
            key = lambda row: (not with_release(row[2]), row[3]['success'], 'dynamic_reference' not in row[2]['groups'], row[0]['sample_id'])
        else:
            key = lambda row: (not row[3]['success'], 'dynamic_reference' not in row[2]['groups'], -row[2]['completed_subtasks'], row[0]['sample_id'])
        sample, static, live, fixed = min(candidates, key=key)
        cases.append({'outcome': outcome, 'sample': sample, 'sample_id': sample['sample_id'],
                      'instruction': sample['instruction'], 'initial_state': sample['initial_state'],
                      'expert_actions': sample['actions'], 'm5b_5000': static, 'live': live, 'fixed': fixed})
    return cases


def figures(metrics, cases):
    native = Path(sys.prefix) / 'Library' / 'bin'
    if sys.platform == 'win32' and native.is_dir():
        os.environ['PATH'] = os.pathsep.join((str(native), os.environ.get('PATH', '')))
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from dataset.state_codec import restore_state
    from environment.visualizer import draw_environment

    folder = OUTPUT / 'figures'
    folder.mkdir(exist_ok=True)
    colors = ('#2C6895', '#137D6B', '#8C3D79')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.labelsize': 9, 'axes.titlesize': 11})
    results = metrics['results']
    produced = []

    def save(figure, name):
        for ext in ('png', 'pdf'):
            target = folder / f'{name}.{ext}'
            pending = target.with_suffix(f'.{ext}.tmp')
            figure.savefig(pending, format=ext, dpi=170)
            pending.replace(target)
        produced.append(name)
        plt.close(figure)

    def style(axis, direction):
        axis.set_axisbelow(True)
        axis.grid(axis=direction, color='#DFE5EC', linewidth=0.7)
        axis.spines[['right', 'top']].set_visible(False)
        (axis.xaxis if direction == 'x' else axis.yaxis).set_major_formatter(PercentFormatter(1))

    fig, axis = plt.subplots(figsize=(9.6, 4.1), layout='constrained')
    labels = ('Task success', 'Exact match', 'First entity', 'TF token', 'Action types', 'Subtasks done')
    for index, (key, color) in enumerate(zip(NAMES, colors)):
        item = results[key]
        ar = item['autoregressive']
        values = [ar['task_success_rate'], ar['exact_match'], ar['first_entity_accuracy'],
                  item['teacher_forced']['token_accuracy'], item.get('action_types_accuracy_with_physical_stop', ar['action_types_accuracy']),
                  ar['completed_subtask_rate']]
        axis.bar([i + 0.24 * (index - 1) for i in range(len(labels))], values, width=0.23, color=color, label=NAMES[key])
    axis.set(ylim=(0, 1), ylabel='Validation rate', title='Static baseline and M6 closed-loop control')
    axis.set_xticks(range(len(labels)), labels)
    style(axis, 'y')
    handles, legends = axis.get_legend_handles_labels()
    fig.legend(handles, legends, ncols=3, frameon=False, loc='outside lower center')
    save(fig, 'main_metrics')

    fig, axis = plt.subplots(figsize=(7.5, 4.2), layout='constrained')
    groups = ('subtasks_1', 'subtasks_2', 'subtasks_3', 'compound', 'dynamic_reference')
    for index, (key, color) in enumerate(zip(NAMES, colors)):
        values = results[key]['autoregressive']['groups']
        axis.barh([i + 0.24 * (index - 1) for i in range(len(groups))],
                  [values[g]['task_success_rate'] for g in groups], height=0.23, color=color, label=NAMES[key])
    axis.set_yticks(range(len(groups)), [f"{GROUPS[g][1]} (n={values[g]['samples']})" for g in groups])
    axis.set(xlim=(0, 1), xlabel='Validation task success rate', title='Subtask length and dynamic references')
    axis.invert_yaxis()
    style(axis, 'x')
    handles, legends = axis.get_legend_handles_labels()
    fig.legend(handles, legends, ncols=3, frameon=False, loc='outside lower center')
    save(fig, 'group_results')

    case = next((item for item in cases if item['outcome'] == 'success' and
                 any(step['action']['name'] == 'RELEASE' and step['success'] for step in item['live_trace'])), None)
    if case:
        steps = case['live_trace']
        release = next(i for i, step in enumerate(steps) if step['action']['name'] == 'RELEASE')
        grasp = max(i for i in range(release) if steps[i]['action']['name'] == 'GRASP')
        move = next((i for i in range(grasp) if steps[i]['action']['name'] == 'MOVE'), None)
        if move is not None:
            fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.2), layout='constrained')
            for ax, index in zip(axes, (-1, move, grasp, release)):
                state = case['initial_state'] if index < 0 else steps[index]['state']
                env = restore_state(state)
                path = [env.robot.initial_position]
                for step in steps[:index+1]:
                    path.extend(tuple(point) for point in step['path'] if tuple(point) != path[-1])
                env.trajectory = path
                if index < 0:
                    title = 'Initial observation'
                else:
                    action = steps[index]['action']
                    label = action['name'] + (f" {action['entity_id']}" if action['entity_id'] else '')
                    title = f'Step {index + 1}: {label}'
                draw_environment(env, ax=ax, title=title)
                legend = ax.get_legend()
                handles, labels = legend.legend_handles, [label.get_text() for label in legend.get_texts()]
                legend.remove()
            fig.legend(handles, labels, ncols=len(labels), frameon=False, loc='outside lower center')
            fig.suptitle(f"Closed-loop transport · {case['sample_id']}", fontweight='bold')
            save(fig, 'closed_loop_trace')
    return produced


def render_report():
    from .data_scaling_report import action_text, rate, table

    metrics = read_json(OUTPUT / 'metrics.json')
    cases = read_json(OUTPUT / 'cases.json')
    archive = read_json(OUTPUT / 'preservation.json')
    training = metrics['training']
    results = metrics['results']
    static, live, fixed = [results[name]['autoregressive'] for name in NAMES]
    reference_delta = 100 * (live['task_success_rate'] - static['task_success_rate'])
    feedback_delta = 100 * (live['task_success_rate'] - fixed['task_success_rate'])
    initial = read_json(OUTPUT / 'epoch0_metrics.json')
    history, _ = selected_history()
    trained_best = max((row for row in history if int(row['epoch']) > 0 and row['task_success_rate']),
                       key=lambda row: (float(row['task_success_rate']), float(row['exact_match']), -float(row['validation_loss'])))
    sampling = [json.loads(row['sampling']) for row in history if row['sampling']]
    totals = Counter()
    for row in sampling:
        totals.update(row['by_action'])
    final_coverage = sampling[-1]
    assert sum(totals.values()) == 5000 * training['epochs']
    assert all(totals[kind] > 0 for kind in ('MOVE', 'GRASP', 'RELEASE', 'RETURN', 'EOS'))
    follow_up = (OUTPUT / 'diagnosis' / 'metrics.json').is_file()
    images = ['closed_loop_trace'] if follow_up else figures(metrics, cases)
    headline = f"M6 第 {metrics['checkpoint_epoch']} 轮闭环 TSR 为 **{rate(live['task_success_rate'])}**。"
    headline += f" M5-B D5000 为 {rate(static['task_success_rate'])}，同权重固定初始输入为 {rate(fixed['task_success_rate'])}。"
    info = ['# Stage 6 动态状态反馈 M6', '', headline, '',
            '## 结构、时序和隔离检查', '',
            'M6 用 M5-B D5000 第 42 轮权重初始化。初始观察和当前观察共用实体编码器，经实体 ID、实体类型和固定障碍坐标对齐。'
            '在原输入缩放和位置编码前应用 `E_dynamic = E_0 + W_delta(E_t - E_0)`，新增线性层的权重与偏置均置零。语言表示保持原样，Pointer 使用双向交叉注意力后的实体表示。', '',
            '训练位置 t 读取原数据的动作前观察，Decoder 输入为 `BOS, a_0, …, a_(t-1)`，因果和 padding Mask 沿用原实现。'
            '损失仅监督 `a_t`，含 EOS。每轮覆盖全部 5,000 条轨迹，按种子、轨迹索引及轮次循环抽取，单轨迹在每次循环内无放回排列。验证 Teacher Forcing 覆盖全部真实位置。', '',
            '推理从冻结指令及初始场景开始，执行模型自己的预测，随后读取仿真观察并更新动作历史。达到 EOS、首次物理失败或 32 步时终止。'
            '任务评价器在生成后独立判定结果，按子任务开始时冻结源物体和目标容器。固定反馈消融始终使用 S0，执行动作和终止条件相同。', '',
            f"零初始化在 300 条验证轨迹首步和 {metrics['supervised_validation_positions']:,} 个监督位置上逐元素复现静态模型 logits。"
            '另核对了实体对齐、物体归属与占用变化、执行历史、时序隔离和断点前后参数一致性。 [前置测试](outputs/m6/preflight_tests.txt)', '',
            '## 实际训练预算', '',
            f"训练使用 AdamW、学习率 0.0003、batch size 32、权重衰减 0.0001、裁剪 1.0、种子 42 和 CPU 4/1 线程。"
            f"实际完成 {training['epochs']} 轮、{training['optimizer_steps']:,} 次优化器更新，优化耗时 {training['train_seconds']:.2f} 秒，"
            f"含验证与保存的总墙钟 {training['wall_seconds']:.2f} 秒。采用 TSR、EM、负验证 NLL 的字典序，"
            f"第 0 轮作为选优候选，验证间隔 2 轮，最多 20 轮，连续 5 次未改善时早停。实际停止原因为 \x60{training['stop_reason']}\x60。", '',
            f"第 0 轮 TSR {rate(initial['closed_loop']['task_success_rate'])}，EM {rate(initial['closed_loop']['exact_match'])}，"
            f"TF Token {rate(initial['teacher_forced']['token_accuracy'])}。微调后最高 TSR 为第 {trained_best['epoch']} 轮的 "
            f"{rate(float(trained_best['task_success_rate']))}，EM 为 {rate(float(trained_best['exact_match']))}。"
            f"采样覆盖 {final_coverage['positions_seen']:,}/{final_coverage['positions_total']:,} 个合法监督位置。", '']
    info += table(['动作类别', '监督次数'], [[kind, f'{totals[kind]:,}'] for kind in ('MOVE', 'GRASP', 'RELEASE', 'RETURN', 'EOS')])
    info += ['[逐轮训练、验证与采样 CSV](outputs/m6/history.csv) · [第 0 轮权重](outputs/m6/epoch0.pt) · [第 0 轮评价](outputs/m6/epoch0_metrics.json)', '',
             '## 验证结果和同权重消融', '',
             'M5-B 与 M6 的比较包含结构和额外微调。真实反馈与固定初始输入使用同一份 M6 最佳权重，考查推理阶段状态反馈的贡献。'
             '完整任务延迟为单样本 CPU 墙钟，包含输入编码、预测与物理执行，排除独立语义评分。静态基线只复测本项耗时，并核对原有预测。', '']
    indicators = []
    for key, result in results.items():
        ar, tf, identity = result['autoregressive'], result['teacher_forced'], result['id_permutation']
        indicators.append([NAMES[key], rate(ar['task_success_rate']), rate(ar['exact_match']), rate(ar['first_entity_accuracy']),
                           rate(tf['token_accuracy']), rate(tf['by_action_type']['MOVE']['accuracy']), rate(tf['by_action_type']['GRASP']['accuracy']),
                           rate(result.get('action_types_accuracy_with_physical_stop', ar['action_types_accuracy'])),
                           rate(ar['completed_subtask_rate']), rate(ar['illegal_action_rate']),
                           rate(identity['equivariance_rate']), rate(identity['task_success_rate']), f"{result['parameters']:,}",
                           f"{result['full_task_mean_ms']:.2f}/{result['full_task_median_ms']:.2f}"])
    info += table(['权重与输入', 'TSR', 'EM', '首实体', 'TF Token', 'TF MOVE', 'TF GRASP', '动作类型序列', '完成子任务',
                   '非法动作', 'ID 一致', '置换 TSR', '参数', '任务耗时均值/中位 ms'], indicators)
    info += [f"动作类型序列按首次物理失败截断。M5-B 原始贪心序列的该指标为 {rate(static['action_types_accuracy'])}；"
             '该序列可包含首次物理失败后的未执行后缀，截断后才与 M6 闭环记录口径一致。', '']
    paired = metrics['paired_vs_live']
    info += [f"M6 闭环相对静态基线变化 {reference_delta:+.2f} 个百分点，新增成功 {paired['m5b_5000']['all']['gained']} 条，转为失败 {paired['m5b_5000']['all']['lost']} 条。"
             f"同权重实时反馈相对固定输入变化 {feedback_delta:+.2f} 个百分点，新增成功 {paired['fixed']['all']['gained']} 条，转为失败 {paired['fixed']['all']['lost']} 条。", '']
    if metrics['checkpoint_epoch'] == 0:
        info += ['选中的第 0 轮权重保留零初始化的状态投影，因此实时与固定输入给出相同预测。这个消融验证了初始旁路行为，对已学到的反馈贡献仍缺少证据。', '']
    group_rows = []
    for key, (label, _) in GROUPS.items():
        group_rows.append([label, *[f"{round(group['samples'] * group['task_success_rate'])}/{group['samples']} ({rate(group['task_success_rate'])})"
                                    for data in results.values() for group in [data['autoregressive']['groups'][key]]],
                           f"{paired['fixed'][key]['gained']}/{paired['fixed'][key]['lost']}"])
    info += table(['验证分组', *NAMES.values(), '实时相对固定 新增成功/转失败'], group_rows)
    for group in ('compound', 'dynamic_reference'):
        label = GROUPS[group][0]
        names = ('静态基线', '实时反馈', '固定输入')
        rates = '、'.join(f"{name} {rate(result['groups'][group]['task_success_rate'])}" for name, result in zip(names, (static, live, fixed)))
        info.append(f'{label}成功率依次为 {rates}。')
    info += ['', '## 闭环案例与失败原因', '']
    for outcome, item in ((case['outcome'], case) for case in cases):
        row = item['live']
        label = '成功' if outcome == 'success' else '失败'
        exec_changes = [step for step in item['live_trace'] if step['action']['name'] in {'GRASP', 'RELEASE'} and step['success']]
        state_text = '、'.join(f"{step['action']['name']} 后位置 {tuple(step['state']['robot']['position'])}，持物 {step['state']['robot']['holding'] or '空'}"
                              for step in exec_changes)
        info += [f"- {label} \x60{item['sample_id']}\x60。{item['instruction']} 执行结果为 \x60{row['reason']}\x60，完成 {row['completed_subtasks']}/{row['num_subtasks']} 个子任务。"
                 f" 原标签 \x60{action_text(item['expert_actions'])}\x60，实时反馈 \x60{action_text(row['predicted_actions'])}\x60，"
                 f"固定输入 \x60{action_text(item['fixed']['predicted_actions'])}\x60。" + (f' 状态变化包括 {state_text}。' if state_text else '')]
    counts = Counter({reason: n for reason, n in live['reasons'].items() if reason != 'OK'})
    frequent = '、'.join(f'\x60{k}\x60 {n} 条' for k, n in counts.most_common(4))
    info += ['', f'实时反馈失败样本中常见执行结果为 {frequent}。报告里的执行原因是仿真和语义评分所观察到的结果。', '',
             '## 当前推荐与产物', '']
    if reference_delta > 0:
        info += [f"按固定验证集 TSR 推荐第 {metrics['checkpoint_epoch']} 轮 M6 实时反馈权重。继续保留 M5-B D5000 作为静态参照。"]
    else:
        info += ['按固定验证集 TSR 推荐保留 M5-B D5000 作为主模型。M6 权重和真实反馈消融结果可用于复核。']
    info += ['', f"历史和冻结文件共核查 {archive['files_checked']} 项。公共模型代码中的功能注册与输入特征拆分已记录，原模型权重、数据和历史评价保持原哈希。"
             ' 保留最新恢复权重、初始权重和最佳权重。自动保存与绘图所用临时文件在提交后替换到正式路径。'
             ' [保全记录](outputs/m6/preservation.json) · [清理记录](outputs/m6/cleanup.json)', '',
             '[机器可读评价](outputs/m6/metrics.json) · [真实闭环预测](outputs/m6/validation_live_predictions.jsonl) · [固定输入预测](outputs/m6/validation_fixed_predictions.jsonl) · [执行轨迹](outputs/m6/cases.json) · [最佳权重](checkpoints/m6_best.pt)', '']
    for name, label in [('main_metrics', '主要指标'), ('group_results', '分组结果'), ('closed_loop_trace', '闭环搬运轨迹')]:
        if name in images:
            info += [f'- [{label} PNG](outputs/m6/figures/{name}.png) · [PDF](outputs/m6/figures/{name}.pdf)']
    if follow_up:
        info += ['', '两张对比图已替换为第 10 轮同权重消融及配对变化，数据与图表见 [训练后权重专项核查](m6_diagnosis.md)。本报告保留原第 0 轮结果。']
    write_report('dynamic_feedback_report.md', '\n'.join(info) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    if args.evaluate:
        evaluate_best()
    else:
        render_report()


if __name__ == '__main__':
    main()
