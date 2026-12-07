"""Render the M6 checkpoint diagnosis and replace the two Stage 6 comparison figures."""
import os
from pathlib import Path
import sys

from learning.archive_paths import write_report
from .data_scaling_report import predictions, rate, table
from .dynamic_feedback_results import GROUPS, OUTPUT
from .run_data_scaling import read_json

AUDIT = OUTPUT / 'diagnosis'
FIGURES = OUTPUT / 'figures'


def figures(result, changes):
    native = Path(sys.prefix) / 'Library' / 'bin'
    if sys.platform == 'win32' and native.is_dir():
        os.environ['PATH'] = os.pathsep.join((str(native), os.environ.get('PATH', '')))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42})
    colors = {'live': '#137D6B', 'fixed': '#826195'}
    names = {'live': 'Live feedback', 'fixed': 'Fixed initial state'}
    epoch = result['selected_epoch']
    evaluation = result['evaluation']

    def style(axis, direction='y'):
        axis.set_axisbelow(True)
        axis.grid(axis=direction, color='#DFE5EC', linewidth=.7)
        axis.spines[['top', 'right']].set_visible(False)

    def save(fig, stem):
        for ext in ('png', 'pdf'):
            out = FIGURES / f'{stem}.{ext}'
            pending = out.with_suffix(f'.{ext}.tmp')
            fig.savefig(pending, format=ext, dpi=175)
            pending.replace(out)
        plt.close(fig)

    fig, (task, safety) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[2.1, 1], layout='constrained')
    fields = ('task_success_rate', 'exact_match', 'first_entity_accuracy', 'completed_subtask_rate')
    for i, (key, row) in enumerate(evaluation['modes'].items()):
        offset = (i - .5) * .31
        task.bar([j + offset for j in range(4)], [row[k] for k in fields], width=.30, color=colors[key], label=names[key])
        safety.bar([j + offset for j in range(2)], [row['illegal_action_rate'], row['illegal_sequence_rate']],
                   width=.30, color=colors[key])
    task.set_xticks(range(4), ['Task success', 'Exact match', 'First entity', 'Subtasks done'])
    task.set(ylim=(0, 1), ylabel='Validation rate')
    safety.set_xticks(range(2), ['Illegal actions', 'Illegal episodes'])
    safety.set(ylim=(0, .05))
    for axis in (task, safety):
        style(axis)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = task.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, frameon=False, loc='outside lower center')
    fig.suptitle(f'M6 epoch {epoch} · same-weight feedback ablation', fontsize=13, fontweight='bold')
    save(fig, 'main_metrics')

    rows = list(predictions(AUDIT / f'epoch{epoch}_live_predictions.jsonl'))
    changed_ids = {r['sample_id'] for r in changes if r['changed']}
    groups = ('subtasks_1', 'subtasks_2', 'subtasks_3', 'compound', 'dynamic_reference', 'relative_spatial')
    counts = [sum(group in row['groups'] and row['sample_id'] in changed_ids for row in rows) for group in groups]
    pairs = evaluation['fixed_vs_live']
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.1), sharey=True, layout='constrained')
    y = list(range(len(groups)))
    left.barh(y, counts, color='#2C6895', height=.52)
    left.set_yticks(y, [f"{GROUPS[g][1]} (n={pairs[g]['samples']})" for g in groups])
    left.invert_yaxis()
    left.set(xlabel='Changed predicted sequences', xlim=(0, max(counts) + 2))
    left.xaxis.set_major_locator(MultipleLocator(3))
    right.barh(y, [pairs[g]['gained'] for g in groups], color=colors['live'], height=.52, label='Gained success')
    right.barh(y, [-pairs[g]['lost'] for g in groups], color='#C35C42', height=.52, label='Lost success')
    right.axvline(0, color='#4C5560', linewidth=.7)
    right.set(xlabel='Successes gained or lost', xlim=(-1.4, 1.4), xticks=[-1, 0, 1])
    for axis in (left, right):
        style(axis, 'x')
    handles, labels = right.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, frameon=False, loc='outside lower center')
    fig.suptitle(f'M6 epoch {epoch} · paired changes with live feedback', fontsize=13, fontweight='bold')
    save(fig, 'group_results')


def number(value):
    return f'{value:.6g}'


def render():
    metrics = read_json(AUDIT/'metrics.json')
    changes = read_json(AUDIT/'prediction_changes.json')
    epoch = metrics['selected_epoch']
    figures(metrics, changes)
    original = read_json(OUTPUT/'metrics.json')
    live, fixed = (metrics['evaluation']['modes'][key] for key in ('live', 'fixed'))
    epoch0 = original['results']['live']['autoregressive']
    sampling = metrics['sampling']
    paired = metrics['evaluation']['fixed_vs_live']['all']
    early = metrics['evaluation']['early_eos']
    lines = ['# M6 动态状态反馈专项核查', '',
             f"**第 {epoch} 轮的动态反馈确实参与预测，整体验证 TSR 与固定输入同为 {rate(live['task_success_rate'])}。**"
             f" 两个模式在 {metrics['evaluation']['changed_predictions']}/300 条样本上给出了不同序列。实时反馈让 {paired['gained']} 条转为成功、{paired['lost']} 条转为失败。"
             ' 第 0 轮用于验证初始化等价性。', '',
             '## 一、权重盘点与参数变化', '',
             '第 6 轮 TSR 35.33% 保存在逐轮记录中，当前工程无第 6 轮权重。`baseline_last.pt` 的 `model` 是第 10 轮，内嵌 `best_weights` 是第 0 轮。'
             ' `epoch0.pt` 与 `m6_best.pt` 的参数逐元素相同。权重变化以 `epoch0.pt` 为参考。', '']
    lines += table(['文件', '实际轮次', '参数', '非零 / 总数', 'L2', '最大绝对值', '变化 L2', '最大绝对变化'],
                   [[f'\x60{path}\x60', row['epoch'], name, f"{p['value']['nonzero']}/{p['value']['elements']}",
                     number(p['value']['l2']), number(p['value']['max_abs']), number(p['change']['l2']), number(p['change']['max_abs'])]
                    for path, row in metrics['inventory'].items() for name, p in row['delta'].items()])
    current = metrics['inventory'][metrics['selected_checkpoint']]
    lines += ['共享模块的变化量由各模块参数展平后合并计算。相对 L2 为 `||θ_t−θ_0||₂/||θ_0||₂`，状态投影的初始化分母为零，相对值记为缺失。', '']
    lines += table(['共享模块', '第 0 轮变化 L2', '第 6 轮', '第 10 轮变化 L2', '第 10 轮相对 L2', '最大绝对变化'],
                   [[key, '0', '权重未保存', number(row['l2']), rate(row['relative_l2']), number(row['max_abs'])]
                    for key, row in current['shared_parameter_changes'].items()])
    lines += ['## 二、代码核查与梯度探针', '',
              '### 已确认的代码错误', '',
              '本次检查未发现梯度或闭环状态链路的实现错误。原 Stage 6 图表比较的是第 0 轮权重，只能验证零投影初始化。这里以真实训练后的权重作为反馈消融主体。', '',
              '### 已排除的代码错误', '']
    check = metrics['rollout_observation_audit']
    lines += table(['检查项', '证据'], [
        ['注册和反传', '两个投影参数已注册且 `requires_grad=True`。真实 AdamW 状态中两者均为第 1,570 步，一阶和二阶矩非零。实测反传与一次参数更新见下表。'],
        ['detach、no_grad 与复制', '原始物理字段转为输入张量后才进入可训练实体编码。前向中的状态差分、投影、融合、Encoder、Decoder 与 Pointer 保留计算图。detach 出现在记录与快照，no_grad 用于推理、评价。'],
        ['S0、St 与对齐', 'S0 从初始场景编码，St 由对应动作前状态重建。每个探针位置先独立回放专家前缀，再逐项比较观察；8 个位置的观察均匹配且均有变化。物体与容器按类型和稳定 ID 对齐，固定障碍按坐标对齐。'],
        ['位置、持物与容器', '原始行及投影测量覆盖机器人位移、持物、物体位移、抓取标记、容器归属和占用成员变化。'],
        ['前缀、监督与 Mask', '位置 t 的 Decoder 输入为 BOS 加上前 t 个动作；仅监督位置 t，其他标签被掩码。探针逐行验证前缀、非零标签索引和目标 ID。文中 t 从 0 开始。'],
        ['闭环与缓存', f"训练后权重在 {check['sample_id']} 的实时推理执行 {check['live']['executed_attempts']} 步、调用 Encoder {check['live']['actual_encode_calls']} 次，输入逐次与执行后的实际观察匹配。固定输入仅编码 {check['fixed']['actual_encode_calls']} 次，两种模式均真实执行动作。"],
        ['Pointer', '融合后的实体经双向交叉注意力后按真实实体索引收集为 Pointer 候选；候选特征、原始 MOVE/GRASP 指针分数及全部动作概率的实测差异见下一节。'],
    ])
    lines += ['[训练入口](train.py) · [状态构造与闭环](learning/feedback.py) · [残差模型](models/dynamic_feedback.py) · [融合与 Pointer 候选收集](models/dual_branch.py)', '',
              '独立内存副本从第 0 轮加载，使用 8 个有物理变化的训练位置组成一个 batch，执行一次前向、反传、梯度裁剪及 AdamW 更新。正式文件哈希前后一致。', '']
    lines += table(['参数', '历史 AdamW 步数', '探针裁剪前梯度 L2', '梯度非零', '一次更新变化 L2', '一次更新最大绝对变化'],
                   [[name, metrics['adamw'][name]['step'], number(probe['gradient_before_clip']['l2']),
                     probe['gradient_before_clip']['nonzero'], number(probe['one_step_delta']['l2']), number(probe['one_step_delta']['max_abs'])]
                    for name, probe in metrics['gradient_probe']['parameters'].items()])
    lines += ['## 三、动态输入敏感性', '',
              '实际公式为 `E_dynamic = E_0 + W_delta(E_t - E_0) + b_delta`，适用于非 padding 的实体行；语言行绕过残差。'
              '固定初始输入令 `E_t = E_0`，因此训练后固定模式仍得到 `E_0 + b_delta`。它控制即时变化量，同时保留已学参数与偏置。', '',
              f"第 {epoch} 轮 `||b_delta||₂ = {number(metrics['sensitivity']['bias']['l2'])}`。"
              f"样本 {metrics['sensitivity']['sample_id']} 固定输入的实体残差合计 L2 为 {number(metrics['sensitivity']['fixed_input_preposition_residual']['l2'])}。", '']
    for field, title in [('sensitivity', '固定在放置前的历史'), ('sensitivity_before_carry', '固定在搬运移动前的历史')]:
        data = metrics[field]
        lines += [f'### {title}', '', '语言与初态固定，历史固定为 \x60' + ' → '.join(data['fixed_history']) + '\x60。'
                  '只替换当前观察。各行比较两份真实动作前状态，单次物理操作可同时改变多个字段。除概率 L1 外均为相邻状态的张量差 L2。', '']
        lines += table(['改变的字段', 'ΔE_t', 'Δ(E_t−E0)', '融合', 'Memory', 'Pointer 候选', 'MOVE logits', 'GRASP logits', '动作概率 L2', '动作概率 L1', '贪心动作'],
                       [['、'.join(row['physical_changes']), *[number(row['tensor_changes'][k]['l2']) for k in
                         ('Et','Et_minus_E0','fusion','encoder_memory','pointer_candidates','pointer_move_logits','pointer_grasp_logits','probabilities')],
                         number(row['probability_l1']), f"{row['top_action_before']} → {row['top_action_after']}"] for row in data['states']])
    lines += ['放置前历史使 RELEASE 概率接近 1，同样的物理变化传到了编码器和指针分数，完整动作分布变化较小。搬运移动前历史下，放置改变容器占用时的概率 L1 达 0.137179；该探针中的贪心动作仍为同一容器。逐样本闭环结果可检验这些变化何时改变整条轨迹。', '',
              '## 四、第 10 轮同权重反馈消融', '',
              '两组加载同一个 `baseline_last.pt` 的 `model`，每步都执行模型预测；遇 EOS、物理失败或 32 步上限终止。在相同 300 条冻结验证样本上复评。', '']
    lines += table(['指标', '实时状态', '固定初态'], [[label, rate(live[key]), rate(fixed[key])] for key, label in (
        ('task_success_rate', 'TSR'), ('exact_match', 'EM'), ('first_entity_accuracy', '首实体'),
        ('completed_subtask_rate', '已完成子任务比例'), ('action_types_accuracy', '完整动作类型序列'),
        ('illegal_action_rate', '物理非法动作率'))] + [
        ['非法动作数 / 尝试数', f"{live['illegal_actions']}/{live['attempted_actions']}", f"{fixed['illegal_actions']}/{fixed['attempted_actions']}"],
        *[[GROUPS[key][0], *[f"{round(row['groups'][key]['samples'] * row['groups'][key]['task_success_rate'])}/{row['groups'][key]['samples']} ({rate(row['groups'][key]['task_success_rate'])})"
                             for row in (live, fixed)]] for key in ('dynamic_reference','compound','subtasks_2','subtasks_3')]])
    lines += [f"18 条预测发生变化，其中 \x60validation_00256\x60 由容器已满转为成功，\x60validation_00170\x60 从成功转为语义提前结束。第 0 轮基线 TSR 为 {rate(epoch0['task_success_rate'])}，训练后两种模式均为 {rate(live['task_success_rate'])}。", '',
              '[实时反馈逐样本预测](outputs/m6/diagnosis/epoch10_live_predictions.jsonl) · [固定初态逐样本预测](outputs/m6/diagnosis/epoch10_fixed_predictions.jsonl) · [300 条配对变化](outputs/m6/diagnosis/prediction_changes.json)', '',
              '## 五、训练策略与结构的潜在问题', '',
              '已用同一采样逻辑重建 10 轮位置，逐轮动作计数和训练记录一致。50,000 次监督等权分给 5,000 条轨迹，覆盖 27,075/27,402 个合法位置。'
              '与全位置等权比较时，长度为 L 的轨迹内单个位置每轮名义抽中率为 1/L，短轨迹及较早的绝对位置权重上升。', '']
    full, sampled = sampling['full'], sampling['sampled']
    lines += table(['动作', '全位置计数', '全位置占比', '实际采样计数', '实际占比', '变动百分点'],
                   [[k, full['by_action'][k], rate(full['by_action'][k]/full['total']), sampled['by_action'][k], rate(sampled['by_action'][k]/sampled['total']),
                     f"{100*(sampled['by_action'][k]/sampled['total']-full['by_action'][k]/full['total']):+.2f}"]
                    for k in ('MOVE','GRASP','RELEASE','RETURN','EOS')])
    def share(row, key, condition):
        return sum(n for i, n in row[key].items() if condition(int(i))) / row['total']
    lines += table(['监督位置分组（动作轨迹长度含 EOS）', '全位置占比', '实际占比'],
                   [[label, rate(share(full,key,condition)), rate(share(sampled,key,condition))] for label,key,condition in (
                       ('长度 2–4','action_length',lambda x:x<=4), ('长度 ≥8','action_length',lambda x:x>=8),
                       ('绝对位置 t=0–1','absolute_steps',lambda x:x<=1), ('绝对位置 t≥8','absolute_steps',lambda x:x>=8))])
    lines += table(['结束行为（原 300 条验证）', '第 0 轮', '第 10 轮实时', '第 10 轮固定'],
                   [[name, *[early[mode][field] for mode in ('epoch0','live','fixed')]] for field,name in (
                       ('premature_eos','语义未完成而 EOS'), ('eos_before_expert_length','EOS 序列短于专家标签'))])
    lines += ['EOS 监督占比由 18.25% 升至 22.69%，RELEASE 从 13.02% 降至 10.03%。实时模式的语义提前结束从 44 条降到 41 条，短于专家序列的 EOS 从 0 条增到 1 条。'
              '这两个口径的变化方向不同，当前单次训练无法把变化归因于 EOS 采样权重。', '',
              '状态投影在 Encoder 前与初态混合，且共享 Encoder、Decoder 和 Pointer 也在微调。固定输入仍受训练后偏置及共享参数影响。'
              '因此跨轮下降与同轮反馈效应需要分别解释。此处有反馈敏感性和物理合法性差异，但 TSR 净收益为零。', '',
              '## 六、结论与交付', '',
              '本次证据支持保留 M5-B D5000 作为更高 TSR 的静态基线。没有定位到需要先修复的梯度或状态执行缺陷。'
              '如果之后继续研究动态反馈，优先控制轨迹长度与 EOS 的监督权重，并保存验证点的真实权重以便同权重消融。', '',
              '[机器可读诊断](outputs/m6/diagnosis/metrics.json) · [第 10 轮恢复文件](outputs/m6/baseline_last.pt) · [原 Stage 6 指标](outputs/m6/metrics.json)', '',
              '[训练后指标 PNG](outputs/m6/figures/main_metrics.png) · [PDF](outputs/m6/figures/main_metrics.pdf)', '',
              '[训练后分组配对 PNG](outputs/m6/figures/group_results.png) · [PDF](outputs/m6/figures/group_results.pdf)', '',
              '[保留的闭环执行示意图](outputs/m6/figures/closed_loop_trace.png) · [文件整理记录](outputs/m6/diagnosis/artifact_updates.json)', '']
    write_report('m6_diagnosis.md', '\n'.join(lines))


if __name__ == '__main__':
    render()
