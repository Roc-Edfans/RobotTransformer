"""Paired validation of M5-B D5000 with and without a physical action mask."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import yaml

from learning.archive_paths import write_report
from .data_scaling_report import action_text, predictions, rate, sha, table
from .run_data_scaling import read_json, write_json


OUTPUT = Path('outputs/m7')
BASELINE = Path('checkpoints/m5b_5000_best.pt')
EXPECTED_SHA256 = 'ddf210b99bcba1bf87dc9b795e5f19907aafa03a03153bb0d32be9ea765c5281'
GROUPS = {'subtasks_1': '单子任务', 'subtasks_2': '两个子任务', 'subtasks_3': '三个子任务',
          'compound': '复合任务', 'pure_attribute': '纯属性指代', 'distance': '距离关系',
          'relative_spatial': '相对空间关系', 'container_state_reasoning': '容器状态', 'dynamic_reference': '动态指代'}


def preservation():
    archive = read_json(Path('outputs/m6/diagnosis/metrics.json'))['unchanged_sha256']
    figures = read_json(Path('outputs/m6/diagnosis/artifact_updates.json'))
    expected = {**archive, **figures['replacement_sha256'], **figures['closed_loop_trace_preserved_sha256']}
    for path, digest in expected.items():
        if sha(Path(path)) != digest:
            raise ValueError(f'Archived artifact hash mismatch: {path}')
    return {'files_checked': len(expected), 'unexpected_changes': [],
            'retained_figures': {'main_metrics': '第 10 轮同权重对照，包含物理非法率差异',
                                 'group_results': '第 10 轮分组配对变化', 'closed_loop_trace': '闭环执行示意图'}}


def masked_stats(records):
    events = [event for row in records for event in row['mask_events']]
    return {'samples_with_top_masked': sum(bool(row['mask_events']) for row in records),
            'steps_with_top_masked': len(events),
            'samples_with_candidates_filtered': sum(row['rejected_candidates'] > 0 for row in records),
            'checked_joint_candidates': sum(row['checked_candidates'] for row in records),
            'rejected_joint_candidates': sum(row['rejected_candidates'] for row in records),
            'top_mask_reasons': dict(Counter(event['reason'] for event in events)),
            'top_mask_actions': dict(Counter(event['rejected'].split('_')[0] for event in events))}


def paired_rows(baseline, constrained):
    paired = []
    for left, right in zip(baseline, constrained, strict=True):
        if left['sample_id'] != right['sample_id'] or left['groups'] != right['groups']:
            raise ValueError('Paired validation records must have identical sample IDs and groups')
        paired.append({'sample_id': left['sample_id'], 'groups': left['groups'],
                       'prediction_changed': left['predicted_actions'] != right['predicted_actions'],
                       'greedy_success': left['success'], 'm7_success': right['success'],
                       'greedy_reason': left['reason'], 'm7_reason': right['reason'],
                       'top_masked_steps': len(right['mask_events'])})
    return paired


def transitions(paired):
    return {'samples': len(paired), 'predictions_changed': sum(r['prediction_changed'] for r in paired),
            'gained_success': sum(not r['greedy_success'] and r['m7_success'] for r in paired),
            'lost_success': sum(r['greedy_success'] and not r['m7_success'] for r in paired),
            'prediction_changed_m7_failed': sum(r['prediction_changed'] and not r['m7_success'] for r in paired),
            'prediction_changed_both_failed': sum(r['prediction_changed'] and not r['greedy_success'] and not r['m7_success'] for r in paired)}


def changed_failures(constrained, paired):
    rows = [record for record, change in zip(constrained, paired, strict=True)
            if change['prediction_changed'] and not change['m7_success']]
    events = [event for row in rows for event in row['mask_events']]
    return {'cases': len(rows), 'top_mask_reasons': dict(Counter(event['reason'] for event in events)),
            'replacement_actions': dict(Counter(event['replacement'] or 'NO_AVAILABLE_ACTION' for event in events)),
            'semantic_reasons': dict(Counter(row['reason'] for row in rows))}


def examples(samples, baseline, constrained, paired):
    by_id = {s['sample_id']: s for s in samples}
    examples = []
    cases = [('失败转成功', lambda row: not row['greedy_success'] and row['m7_success']),
             ('成功转失败', lambda row: row['greedy_success'] and not row['m7_success']),
             ('动作改变且两组均失败', lambda row: row['prediction_changed'] and not row['greedy_success'] and not row['m7_success'])]
    for label, belongs in cases:
        matches = [(left, right, row) for left, right, row in zip(baseline, constrained, paired) if belongs(row)]
        if matches:
            left, right, row = min(matches, key=lambda triplet: (len(triplet[1]['predicted_actions']), triplet[2]['sample_id']))
            sample = by_id[row['sample_id']]
            examples.append({'category': label, 'instruction': sample['instruction'], 'sample_id': row['sample_id'],
                             'expert_actions': sample['actions'], 'greedy': left, 'm7': right})
    return examples


def evaluate_pair(config_path='configs/m7.yaml'):
    import torch
    from evaluate import load_checkpoint, prediction_record, summarize
    from .data import load_splits
    from .physics_constraint import rollout

    settings = yaml.safe_load(Path(config_path).read_bytes())
    expected_settings = {'checkpoint': BASELINE.as_posix(), 'checkpoint_sha256': EXPECTED_SHA256,
                         'checkpoint_epoch': 42, 'data_dir': 'data', 'split': 'validation',
                         'max_decode_steps': 32, 'constrained': True}
    if settings != expected_settings:
        raise ValueError('M7 paired evaluation requires the frozen validation settings')
    snapshot = preservation()
    if sha(BASELINE) != EXPECTED_SHA256:
        raise ValueError('M5-B D5000 checkpoint hash mismatch')
    model, tokenizer, checkpoint = load_checkpoint(BASELINE)
    config = checkpoint['config']
    if (config['architecture'] != 'm5' or not config['model']['bidirectional'] or
            checkpoint['epoch'] != settings['checkpoint_epoch']):
        raise ValueError('Expected M5-B D5000 selected at epoch 42')
    torch.set_num_threads(config['cpu_threads'])
    torch.set_num_interop_threads(config['interop_threads'])
    samples = load_splits(settings['data_dir'], [settings['split']])[settings['split']]
    if len(samples) != 300:
        raise ValueError('Expected exactly 300 frozen validation samples')
    modes = {'greedy': False, 'm7': settings['constrained']}
    max_steps = settings['max_decode_steps']
    collected = {key: [] for key in modes}
    for constrained in modes.values():
        warmup = samples[0]
        rollout(model, tokenizer, warmup['instruction'], warmup['initial_state'], max_steps, constrained=constrained)
    for index, sample in enumerate(samples):
        order = list(modes) if index % 2 == 0 else list(reversed(modes))
        for key in order:
            start = time.perf_counter()
            generated = rollout(model, tokenizer, sample['instruction'], sample['initial_state'], max_steps,
                                constrained=modes[key])
            elapsed = (time.perf_counter() - start) * 1000
            record = prediction_record(sample, generated.actions, elapsed)
            if (record['attempted_actions'] != len(generated.actions) or
                    bool(record['illegal_actions']) != (generated.termination == 'PHYSICAL_FAILURE')):
                raise RuntimeError('Physical stop disagrees with independent replay')
            record.update(termination=generated.termination, execution_reason=generated.execution_reason,
                          mask_events=generated.mask_events, checked_candidates=generated.checked_candidates,
                          rejected_candidates=generated.rejected_candidates)
            collected[key].append(record)

    historical = list(predictions(Path('outputs/m5b_5000/m5b_5000_validation_predictions.jsonl')))
    for saved, current in zip(historical, collected['greedy'], strict=True):
        if (saved['sample_id'] != current['sample_id'] or
                saved['predicted_actions'][:saved['attempted_actions']] != current['predicted_actions'] or
                saved['success'] != current['success']):
            raise ValueError(f'Greedy differs from the saved rollout through its physical stop: {current["sample_id"]}')
    pair = paired_rows(collected['greedy'], collected['m7'])
    OUTPUT.mkdir(exist_ok=True)
    for key, rows in collected.items():
        temporary = OUTPUT / f'{key}_validation_predictions.tmp'
        temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
        temporary.replace(OUTPUT / f'{key}_validation_predictions.jsonl')
    write_json(OUTPUT / 'paired_changes.json', pair)
    write_json(OUTPUT / 'cases.json', examples(samples, collected['greedy'], collected['m7'], pair))
    if preservation() != snapshot or sha(BASELINE) != EXPECTED_SHA256:
        raise ValueError('Historical artifacts changed during the validation run')
    metrics = {'checkpoint': BASELINE.as_posix(), 'checkpoint_sha256': EXPECTED_SHA256, 'epoch': checkpoint['epoch'],
               'validation_sha256': sha(Path(settings['data_dir']) / 'validation.jsonl'), 'validation_samples': len(samples),
               'max_steps': max_steps, 'cpu_threads': config['cpu_threads'],
               'greedy_reproduced_through_physical_stop': len(historical), 'preservation': snapshot,
               'timing_protocol': 'Batch 1, one untimed warmup each, alternating order, includes static source encoding, decoder, mask and live execution; excludes semantic scoring/replay.',
               'results': {key: summarize(records) for key, records in collected.items()},
               'terminations': {key: dict(Counter(r['termination'] for r in records)) for key, records in collected.items()},
               'm7_mask': masked_stats(collected['m7']), 'paired': transitions(pair),
               'changed_failures': changed_failures(collected['m7'], pair),
               'group_pairs': {name: transitions([r for r in pair if name in r['groups']]) for name in GROUPS}}
    write_json(OUTPUT / 'metrics.json', metrics)
    print(f"Greedy TSR={metrics['results']['greedy']['task_success_rate']:.4f}; M7 TSR={metrics['results']['m7']['task_success_rate']:.4f}", flush=True)


def report():
    metrics = read_json(OUTPUT / 'metrics.json')
    left, right = (metrics['results'][key] for key in ('greedy', 'm7'))
    pairs, masks = metrics['paired'], metrics['m7_mask']
    n = metrics['validation_samples']
    delta = 100 * (right['task_success_rate'] - left['task_success_rate'])
    invalid = metrics['changed_failures']
    lines = ['# Stage 7 物理状态约束解码 M7', '',
             f"**M7 验证 TSR 为 {rate(right['task_success_rate'])}（{round(n*right['task_success_rate'])}/{n}），"
             f"相对原始 Greedy 变化 {delta:+.2f} 个百分点。**", '',
             '## 解码与评价口径', '',
             f"两组使用同一个 M5-B D5000 第 {metrics['epoch']} 轮 checkpoint、原 {n} 条验证数据与同一环境执行规则。"
             '每条指令的 Encoder memory 编码一次，Decoder 按自身已执行历史逐步预测动作及实体的联合分数。', '',
             'M7 将每个有有限模型分数的联合动作交给执行器，在当前环境的独立深拷贝上试执行。失败项置为 `-∞`，对剩余联合分数取 argmax。'
             '选择后在当前仿真环境执行，并逐步核对试执行结果与实际执行一致。同一个 MOVE 类型下可以有可达、不可达、持物冲突等不同候选。'
             '合法性仅来自执行器，允许访问已满容器与持物后 EOS。', '',
             f"两组均在 EOS、首次物理执行失败、无可用动作或最多 {metrics['max_steps']} 步时停止。"
             '无候选时记录 `NO_AVAILABLE_ACTION` 及具体原因，物理失败的尝试动作计入预测及非法率分母。'
             '独立语义评价、任务标签和专家动作只用于生成结束后的评分与样例说明。', '',
             f"与历史 M5-B 原始 Greedy 对比，{metrics['greedy_reproduced_through_physical_stop']}/{n} 条的动作前缀和成败逐条一致。"
             '历史文件可包含物理失败后的未执行后缀，本报告的 EM 与完整动作类型序列均按共同终止规则计算。', '',
             '## 验证指标', '']
    fields = [('TSR', 'task_success_rate'), ('EM', 'exact_match'), ('首实体', 'first_entity_accuracy'),
              ('完整动作类型序列', 'action_types_accuracy'), ('完成子任务比例', 'completed_subtask_rate'),
              ('非法动作率', 'illegal_action_rate'), ('非法序列比例', 'illegal_sequence_rate')]
    lines += table(['指标', '原始 Greedy', 'M7'], [[label, rate(left[key]), rate(right[key])] for label, key in fields] + [
        ['成功任务', f"{round(n*left['task_success_rate'])}/{n}", f"{round(n*right['task_success_rate'])}/{n}"],
        ['非法动作/实际尝试', f"{left['illegal_actions']}/{left['attempted_actions']}", f"{right['illegal_actions']}/{right['attempted_actions']}"],
        ['完整推理均值/中位数 ms', f"{left['inference_mean_ms']:.2f}/{left['inference_median_ms']:.2f}",
         f"{right['inference_mean_ms']:.2f}/{right['inference_median_ms']:.2f}"]])
    lines += ['CPU 单样本计时包含输入编码、Decoder、物理 Mask 检查与真实执行，排除事后语义评分与复放。两组各预热一次，逐样本交替先后顺序。', '',
              '### 推理终止原因', '']
    terms = metrics['terminations']
    lines += table(['推理终止', '原始 Greedy', 'M7'], [[key, terms['greedy'].get(key, 0), terms['m7'].get(key, 0)]
                    for key in ('EOS','PHYSICAL_FAILURE','STEP_LIMIT','NO_AVAILABLE_ACTION')])
    lines += ['### 任务分组', '', '分组沿用冻结验证集定义，同一样本可归入多个语义组。', '']
    lines += table(['组别', '样本数', 'Greedy 成功/TSR', 'M7 成功/TSR', '转成功', '转失败'],
                   [[label, entries[0]['samples'], *[f"{round(g['samples']*g['task_success_rate'])} ({rate(g['task_success_rate'])})" for g in entries],
                     metrics['group_pairs'][name]['gained_success'], metrics['group_pairs'][name]['lost_success']]
                    for name, label in GROUPS.items() for entries in [[left['groups'][name], right['groups'][name]]]])
    lines += ['## Mask 触发与逐样本变化', '',
              f"{masks['samples_with_top_masked']}/{n} 条样本的原始最高分动作被屏蔽，合计 {masks['steps_with_top_masked']} 步。"
              f"共检查 {masks['checked_joint_candidates']:,} 个有限分数联合候选，其中 {masks['rejected_joint_candidates']:,} 个物理不可执行；"
              f"有 {masks['samples_with_candidates_filtered']} 条样本至少过滤过一个候选。", '']
    lines += table(['原最高分动作被屏蔽的执行器原因', '次数'], Counter(masks['top_mask_reasons']).most_common())
    lines += [f"预测完整动作序列变化 {pairs['predictions_changed']} 条，失败转成功 {pairs['gained_success']} 条，成功转失败 {pairs['lost_success']} 条。"
              f"变化后 M7 仍失败 {pairs['prediction_changed_m7_failed']} 条，其中 {pairs['prediction_changed_both_failed']} 条为两组均失败。", '']
    if invalid['cases']:
        replacements = '、'.join(f'`{action}` {count} 次' for action, count in invalid['replacement_actions'].items())
        prior = '、'.join(f'`{reason}` {count} 次' for reason, count in invalid['top_mask_reasons'].items())
        semantic = '、'.join(f'`{reason}` {count} 条' for reason, count in invalid['semantic_reasons'].items())
        lines += [f'这些样本的屏蔽原因为 {prior}，改选为 {replacements}。独立语义评价记录到 {semantic}。', '']
    lines += [
              '### 代表案例', '']
    for case in read_json(OUTPUT / 'cases.json'):
        greedy, constrained = case['greedy'], case['m7']
        first = constrained['mask_events'][0] if constrained['mask_events'] else None
        trigger = (f" 第 {first['step']} 步排除 `{first['rejected']}`（`{first['reason']}`），选 `{first['replacement']}`。" if first else '')
        lines += [f"- {case['category']} `{case['sample_id']}`。{case['instruction']} Greedy 为 `{greedy['reason']}`，M7 为 `{constrained['reason']}`。" + trigger,
                  f"  Greedy `{action_text(greedy['predicted_actions'])}`；M7 `{action_text(constrained['predicted_actions'])}`。"]
    reasons = Counter({reason: count for reason, count in right['reasons'].items() if reason != 'OK'})
    remaining = '、'.join(f'`{reason}` {count} 条' for reason, count in reasons.most_common(4))
    lines += ['', f'M7 的主要剩余任务失败为 {remaining}。物理约束保留了可执行但语义上错误的选择。', '',
              '## 工程核验与结果', '',
              f"已核对 {metrics['preservation']['files_checked']} 个 M6 历史文件和共享基线的哈希。M6 专项诊断、训练后权重和已替换为第 10 轮有效对照的图表继续保留。"
              '新测试覆盖持物、抓取距离、满容器访问和释放、不可达 MOVE/RETURN、无候选及物理停止。', '',
              f"M7 将非法序列从 {metrics['terminations']['greedy'].get('PHYSICAL_FAILURE',0)} 条降至 {metrics['terminations']['m7'].get('PHYSICAL_FAILURE',0)} 条。"
              f"成功任务净变化 {pairs['gained_success']-pairs['lost_success']:+d} 条，依据验证结果采用表格呈现。此次评价在冻结验证集结束。", '',
              '[机器可读指标](outputs/m7/metrics.json) · [逐样本配对变化](outputs/m7/paired_changes.json) · [验证案例](outputs/m7/cases.json) · [测试记录](outputs/m7/tests.txt)', '',
              '[Greedy 预测](outputs/m7/greedy_validation_predictions.jsonl) · [M7 预测及 Mask 事件](outputs/m7/m7_validation_predictions.jsonl)', '']
    write_report('physics_constraint_report.md', '\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/m7.yaml')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if not args.report_only:
        evaluate_pair(args.config)
    report()


if __name__ == '__main__':
    main()
