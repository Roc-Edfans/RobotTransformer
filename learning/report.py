"""Regenerate Stage 3 figures and concise report from recorded results only."""
import argparse
import csv
import json
from pathlib import Path
from learning.archive_paths import write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archived-preview', action='store_true',
                        help='Also regenerate the archived baseline scenario preview')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from environment.visualizer import save_figure

    root = Path('outputs/baseline')
    m = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
    runtime = json.loads((root/'runtime.json').read_text())
    figdir = Path('outputs/figures')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for name, row in [('overfit_history.csv', 0), ('history.csv', 1)]:
        rows = list(csv.DictReader((root/name).open()))
        epochs = [int(r['epoch']) for r in rows]
        axes[row,0].plot(epochs, [float(r['train_loss']) for r in rows], label='Train')
        axes[row,0].plot(epochs, [float(r['validation_loss']) for r in rows], label='Evaluation')
        for key, label in [('exact_match','Autoregressive EM'), ('task_success_rate','Task success')]:
            valid = [r for r in rows if r[key]]
            axes[row,1].plot([int(r['epoch']) for r in valid], [float(r[key]) for r in valid], label=label)
        axes[row,1].plot(epochs,[float(r['validation_token_accuracy']) for r in rows],label='Teacher-forced accuracy',alpha=.6)
        for col in range(2):
            axes[row,col].set(xlabel='Epoch', ylabel='Cross entropy' if col == 0 else 'Rate', title=('128-sample overfit' if row == 0 else 'Baseline validation'))
            axes[row,col].legend(fontsize=8)
            axes[row,col].grid(alpha=.2)
    save_figure(fig, figdir/'baseline_training')
    fig, axes = plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    names = [k for k in m['splits'] if k.startswith('test')]
    for j,(key,label) in enumerate([('exact_match','Exact match'),('task_success_rate','Task success'),('completed_subtask_rate','Completed subtasks')]):
        axes[0].bar([i+(j-1)*.25 for i in range(len(names))],[m['splits'][k]['autoregressive'][key] for k in names],width=.25,label=label)
    axes[0].set_xticks(range(len(names)),[n.removeprefix('test_') for n in names],rotation=35)
    axes[0].set(ylabel='Rate',title='Held-out evaluation')
    axes[0].legend(fontsize=8)
    for name in names:
        g=m['splits'][name]['autoregressive']['groups']
        pairs=[(i,g[f'subtasks_{i}']) for i in range(1,6) if f'subtasks_{i}' in g]
        axes[1].plot([i for i,v in pairs],[v['task_success_rate'] for i,v in pairs],marker='o',label=name.removeprefix('test_'))
    axes[1].set(xlabel='Number of subtasks',ylabel='Task success rate',title='Success by task length',xticks=range(1,6))
    axes[1].legend(fontsize=8)
    save_figure(fig,figdir/'baseline_evaluation')
    if args.archived_preview:
        from dataset.state_codec import restore_state
        from environment.visualizer import draw_environment

        examples = json.loads((root/'examples.json').read_text())
        selected = [next(e for e in examples if e['prediction']['success'] == success
                         and e['split'].startswith('test')) for success in (True, False)]
        fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
        for row, example in enumerate(selected):
            initial = example['initial_state']
            trace = example['physical_trace']
            final = trace[-1]['state'] if trace else initial
            draw_environment(restore_state(initial), axes[row, 0], title=f"Initial: {example['sample_id']}")
            draw_environment(restore_state(final), axes[row, 1], title=f"Prediction: {example['evaluation']['reason']}")
        save_figure(fig, figdir/'baseline_examples')
    lines=['# Stage 3：手写标准 Transformer 基线',
    '环境与数据定义沿用 technical_report.md。九个 V3 JSONL 在加载前核对 SHA-256 和数量；不重新划分。正式模型未调用官方 Transformer、多头注意力封装、SDPA 或 Hugging Face。',
    '## 实现与输入',
    '核心位于 models/transformer.py。输入为 SRC_BOS + 小写英文词/数字/标点 + SEP + 完整物理状态 + SRC_EOS。词表仅训练指令与固定环境定义构建；状态按实体 ID、障碍坐标排序。输入通过 model_input 白名单，标签与任务元数据不进入预测。详细长度及 OOV 见 outputs/baseline/token_statistics.json。',
    '动作词表共21项，含PAD/BOS、18项机器人动作及EOS。Teacher Forcing 输入 BOS 加标签前缀，监督包含EOS。推理只使用自身历史，最多32步，Encoder仅计算一次；只排除PAD/BOS，不作环境约束或专家修正。',
    '## 网络数学与张量',
    'Q=XqWq+bq，K=XkWk+bk，V=XvWv+bv。Q形状[B,Lq,64]，K/V为[B,Lk,64]，拆分为[B,4,L,16]。A=softmax(QKᵀ/√16+M)，Dropout(A)V拼接后输出线性投影。自注意力Q/K/V同源，交叉注意力Q来自Decoder、K/V来自Encoder，Lq可不等于Lk，K/V长度必须相等。可选返回每层每头的Dropout前权重；默认不缓存注意力。',
    'PE(pos,2i)=sin(pos/10000^(2i/64))，PE(pos,2i+1)=cos(pos/10000^(2i/64))。Embedding乘√64后加PE并Dropout。位置编码按实际长度构造，无截断。',
    'Encoder/Decoder各2层，各层独立参数；FFN=Linear(ReLU(Linear(x)))，中间维128并Dropout。每个子层遵循LayerNorm(x+Dropout(Sublayer(x)))，即Post-LN。dropout=0.1。输出[B,T,21] logits直接送交叉熵，忽略PAD，以非PAD标签数归一化。',
    '布尔True表示禁止关注。Encoder/Memory padding [B,S]广播为[B,1,1,S]；Decoder padding [B,T]广播为[B,1,1,T]；因果mask [T,T]广播为[1,1,T,T]，严格上三角为True。合并后应用于[B,H,Lq,Lk]分数。全Key屏蔽行在softmax前替换有限分数，之后权重归零，避免NaN；输出投影仍可含偏置。Padding Query的输出不参与损失。',
    f"参数量：{m['parameters']:,}。CPU环境：`{runtime}`。",
    '## 训练协议与实际结果',
    'AdamW，学习率0.001、weight_decay=0.0001、batch=32、梯度裁剪1.0、seed=42。CPU计算线程4、interop线程1。128样本随机固定抽样并检查属性、距离、相对空间、复合及容器状态覆盖，ID保存于overfit_samples.json。正式模型重新初始化，与过拟合实验不共享训练权重。',
    '正式最多50轮，每2轮完整验证300条；以TSR、EM、负验证损失字典序选最佳，连续5次验证未改善早停。测试集不参与选择。',
    '```json\n'+json.dumps(m['training'],ensure_ascii=False,indent=2)+'\n```',
    '## 各划分结果',
    '|集合|N|TF准确率|AR EM|TSR|完成子任务率|非法动作率|非法序列率|EOS率|平均/中位推理ms|',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in m['splits'].items():
        a=v['autoregressive']
        rates=[v['teacher_forced']['token_accuracy']]+[a[k] for k in ['exact_match','task_success_rate','completed_subtask_rate','illegal_action_rate','illegal_sequence_rate','eos_completion_rate']]
        lines.append(f"|{name}|{a['samples']}|"+'|'.join(f'{x:.2%}' for x in rates)+f"|{a['inference_mean_ms']:.2f}/{a['inference_median_ms']:.2f}|")
    lines += ['非法动作通过独立物理回放计数，遇首个失败或EOS停止，分母是实际尝试动作数（含EOS），不计未执行后续动作；错误但合法的抓取不算物理非法。语义成功由原评价器独立判断。完成子任务率按总完成数/总请求数统计。推理耗时为单样本含序列化、编码及生成，排除评价器，一次预热。',
    '## 反事实与失败分析',
    '反事实双样本均成功才计为一对成功；完整分组样本数见metrics.json。',
    '```json\n'+json.dumps(m['splits']['test_counterfactual']['autoregressive']['counterfactual_pairs'],indent=2)+'\n```']
    for name in names:
        a=m['splits'][name]['autoregressive']
        lines += [f"**{name}**：失败原因 `{a['reasons']}`；诊断标签 `{a['failure_tags']}`。"]
    lines += ['标签对齐的目标ID/顺序差异只是描述性诊断，不等同于失败的因果归因；动态参考样本失败不直接证明动态目标选错。少量成功失败案例、必要环境及轨迹见 outputs/baseline/examples.md 和 examples.json。模型需要从有限样本同时学习指代、几何关系与动作组合，长任务与状态变化会累计误差。下一阶段可研究分支表示和动态反馈，本阶段未实现。',
    '## 验证及复现',
    '80项测试全部通过，其中21项新增手写模型测试；包含标量数学参考、多头拆拼、掩码、全屏蔽梯度、位置公式、Post-LN残差、参数独立、白名单、保存加载及无专家推理。日志见outputs/baseline/tests.txt。',
    '安装：`D:\\conda-envs\\rt\\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu`。官方源实际匹配cp313-win_amd64，CPU反传梯度[4,6]正常。依赖快照见dependencies.txt。现有NumPy BLAS与PyTorch的OpenMP运行库冲突，因此数学参考采用纯Python循环，绘图单独进程执行，未修改NumPy或使用KMP_DUPLICATE_LIB_OK。安装时发现原环境FastAPI/pydantic和python-pptx/lxml缺失，与本训练无关，未修复。',
    '复绘已存结果可运行 `python -B -m learning.report`。保留的 [训练图](outputs/figures/baseline_training.pdf) 和 [评价图](outputs/figures/baseline_evaluation.pdf) 均有 PNG 和 PDF。历史场景预览可添加 `--archived-preview` 重绘。']
    text = '\n\n'.join(lines).replace('|\n\n|', '|\n|')
    text += '\n\n正式训练首次在第18轮因会话额度中断；该轮次记录保存于 interrupted_history.csv。随后按相同种子从头重跑，最终36轮实验耗时574.23秒，不含首次中断运行。未使用缺少优化器状态的checkpoint冒充精确续训。\n'
    write_report('baseline_report.md', text)


if __name__ == '__main__':
    main()
