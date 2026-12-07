"""Build the two-factor report strictly from completed experiment artifacts."""
import csv
import json
from pathlib import Path
from learning.archive_paths import historical_match, write_report


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ROOT = Path('outputs/pointer_ablation')
    RUNS = {'M2': 'm2_50', 'M3': 'm3_50', 'M4-A': 'm4a', 'M4-B': 'm4'}
    data, summaries, histories, masked = {}, {}, {}, {}
    for name, run in RUNS.items():
        folder = Path('outputs')/run
        data[name] = json.loads((folder/'metrics.json').read_text())[run]
        summaries[name] = json.loads((folder/'baseline_summary.json').read_text())
        histories[name] = list(csv.DictReader((folder/'history.csv').open()))
        assert summaries[name]['epochs'] == len(histories[name]) == 50
        assert int(histories[name][-1]['epoch']) == 50
    for name in ['M2', 'M3']:
        run = RUNS[name]
        masked[name] = json.loads((ROOT/(run+'_masked')/'metrics.json').read_text())[run]

    preserved = json.loads((ROOT/'preserved_hashes.json').read_text())
    changed = [p for p, digest in preserved.items() if not historical_match(p, digest)]
    assert not changed, changed
    (ROOT/'verification.json').write_text(json.dumps({'preserved_files': len(preserved), 'changed': changed}))
    registry = {name: {'architecture': {'M2': 'm2', 'M3': 'm3', 'M4-A': 'm4a', 'M4-B': 'm4'}[name],
                       'checkpoint': f'checkpoints/{run}_best.pt', 'output': f'outputs/{run}',
                       'encoding': 'sequence' if name in ['M2', 'M4-A'] else 'entity',
                       'head': 'fixed' if name in ['M2', 'M3'] else 'pointer'} for name, run in RUNS.items()}
    (ROOT/'models.json').write_text(json.dumps(registry, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for name, rows in histories.items():
        epochs = [int(r['epoch']) for r in rows]
        axes[0].plot(epochs, [float(r['train_loss']) for r in rows], label=name)
        axes[1].plot(epochs, [float(r['validation_loss']) for r in rows], label=name)
        valid = [r for r in rows if r['task_success_rate']]
        axes[2].plot([int(r['epoch']) for r in valid], [100*float(r['task_success_rate']) for r in valid], label=name)
    for ax, title in zip(axes, ['Train loss', 'Validation loss', 'Validation task success (%)']):
        ax.set(xlabel='Epoch', title=title)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(ROOT/'training_curves.png', dpi=170)
    plt.close(fig)

    def pct(value):
        return f'{100*value:.2f}%'

    def ar(name, split='validation', source=data):
        return source[name]['splits'][split]['autoregressive']

    lines = ['# Pointer 二因素消融实验',
        '## 范围与实现',
        '本次仅补齐 M4-A（原始序列编码+Pointer）和 M2-50。M3-50、M4-B-50直接复用已有权重与完整训练/评价记录；历史文件中的 `m4` 统一对应本文 M4-B。原16轮M3、原始M2、延长训练实验A均保留。',
        '|模型|环境编码|输出头|配置/结果目录|', '|---|---|---|---|']
    for name, row in registry.items():
        lines.append(f"|{name}|{row['encoding']}|{row['head']}|configs/{RUNS[name]}.yaml；{row['output']}|")
    lines += [
        'M4-A在状态序列化构造object/container定义时记录紧随定义标记的ID位置。输入打包为[B,S,2]，第一列为与M2逐Token完全相同的词ID，第二列仅为实体位置元数据，不进入Embedding或Encoder。Encoder仍接收[B,S]词序列；从其输出[B,S,64]中抽取实体自身定义ID处的上下文向量，按object_0…5、container_0…3映射为[B,10,64]。holding、in、members、interaction等关系字段中的重复ID不参与抽取。语言和环境仍按原顺序使用同一正弦位置编码。',
        'M4-A和M4-B复用同一个PointerActionHead及Decoder：q=W_action h，k=W_key e，score=qᵀk/√64；MOVE和GRASP分别归一化候选分数，并与5类动作类型的概率相乘。输出原21项动作的log联合概率，使用NLLLoss，推理比较完整动作联合概率。没有每实体独立分类头，没有官方Transformer/MHA/SDPA调用，没有标签、专家未来状态或任务规则进入模型。',
        '## 训练预算与选择协议',
        '四组均使用冻结的2000训练/300验证数据、seed=42、CPU 4线程、batch_size=32、AdamW lr=0.001、weight_decay=0.0001、clip=1.0；d_model=64、4头、2层Encoder/2层Decoder、FFN128、dropout=0.1。每轮63次优化器更新，共50轮3150次。每2轮自回归验证，前50轮不早停；最佳模型按验证TSR、Exact Match、负验证Loss依次择优。实测相同编码下固定头与Pointer模型的共享骨干初始参数逐项相同；输出头不同，后续Dropout随机数消耗也会不同。四组实际参数量不等，不能声称完全等参数。',
        '旧实验A前50轮最佳记录在第50轮（验证TSR11.00%），但现存最佳权重属于第70轮；缺少可严格恢复第50轮的权重/优化器状态，因此新跑M2-50，未将70轮模型冒充50轮结果。M3-50日志在第50轮标为early_stopping，但实际完成了50轮，预算一致。M4-B此前在第25轮中断后恢复，耗时不计中断等待。',
        '|模型|轮数/更新数|选中epoch|参数量|训练计算秒|训练总秒（含验证）|平均输入长度|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name, s in summaries.items():
        lines.append(f"|{name}|50 / 3150|{s['best_epoch']}|{s['parameters']}|{s['train_seconds']:.2f}|{s['wall_seconds']:.2f}|{data[name]['token_statistics']['train']['lengths']['input']['mean']:.2f}|")
    lines += ['实测时间为CPU运行的墙钟时间；训练计算秒为逐轮训练部分之和，总秒含训练中验证，不含本文训练后诊断。历史与本次运行负载可能不同（本次初期亦有测试运行），轮数和更新次数相同不代表等耗时。',
        '![训练曲线](outputs/pointer_ablation/training_curves.png)',
        '固定头交叉熵与Pointer联合NLL的候选支持集不同，Loss曲线用于检查各自学习过程，不应单凭不同模型的绝对Loss判定机制优劣。',
        '## 完整动作与实体指标',
        'TSR由未修改的独立任务评价器计算；EM和完整动作类型准确率比较整条自回归序列（含EOS）。首实体准确率分母为有实体目标的样本数。TF MOVE分母为专家序列中的MOVE Token，使用真实历史，要求完整MOVE类型及实体都正确；并非自由运行准确率。TF GRASP可能直接读取前一专家MOVE中的ID，不能当作独立实体识别能力。']
    for split, title in [('train', '训练集'), ('validation', '验证集')]:
        lines += [f'### {title}', '|模型|TSR|EM|首实体|TF MOVE|完整类型序列|推理均值ms/样本|', '|---|---:|---:|---:|---:|---:|---:|']
        for name in RUNS:
            a = ar(name, split)
            tf = data[name]['splits'][split]['teacher_forced']
            values = [a['task_success_rate'], a['exact_match'], a['first_entity_accuracy'], tf['by_action_type']['MOVE']['accuracy'], a['action_types_accuracy']]
            lines.append('|'+name+'|'+'|'.join(map(pct, values))+f"|{a['inference_mean_ms']:.3f}|")
        lines += ['|模型|纯属性|距离|相对空间|容器状态|单任务|复合任务|', '|---|---:|---:|---:|---:|---:|---:|']
        keys = ['pure_attribute', 'distance', 'relative_spatial', 'container_state_reasoning', 'single_subtask', 'compound']
        for name in RUNS:
            groups = ar(name, split)['groups']
            lines.append('|'+name+'|'+'|'.join(f"{pct(groups[k]['task_success_rate'])} ({groups[k]['samples']})" for k in keys)+'|')
    lines += ['括号为样本数。纯属性组要求全部指代仅含属性模式并排除坐标、参考实体和占用状态，不使用重叠的reasoning_attribute标签代替。距离、相对空间及容器状态组可重叠；验证纯属性仅15条，百分比不应过度泛化。',
        '## 候选Mask对照',
        '固定分类头原始训练/推理没有实体存在性Mask（自由解码仅禁止PAD/BOS）；Pointer训练和推理仅允许存在物体/容器作为MOVE参数，存在物体作为GRASP参数。下面对M2/M3同一最佳权重加相同存在性/参数类型Mask，仅重新评价，没有重训。该控制减少推理支持集差异，但固定头训练目标及归一化与Pointer仍不同。Mask不利用属性、占用、距离、目标答案或动作可行性。',
        '|模型/数据|TSR 原始→Mask|EM 原始→Mask|首实体 原始→Mask|TF MOVE 原始→Mask|完整类型 原始→Mask|', '|---|---:|---:|---:|---:|---:|']
    for name in masked:
        for split in ['train', 'validation']:
            old, new = ar(name, split), ar(name, split, masked)
            cells = [f"{pct(old[k])}→{pct(new[k])}" for k in ['task_success_rate', 'exact_match', 'first_entity_accuracy']]
            cells.append('→'.join(pct(source[name]['splits'][split]['teacher_forced']['by_action_type']['MOVE']['accuracy']) for source in [data, masked]))
            cells.append(f"{pct(old['action_types_accuracy'])}→{pct(new['action_types_accuracy'])}")
            lines.append(f'|{name}/{split}|'+'|'.join(cells)+'|')
    lines += ['Mask组完整分组、ID置换、TF和推理耗时同样保存于outputs/pointer_ablation/m2_50_masked及m3_50_masked/metrics.json。',
        '## 实体编号依赖',
        'ID置换采用既有诊断：物体/容器内部循环置换ID，同步更新持物、交互目标、归属、成员和专家动作；逐条验证更新后专家任务语义。等变一致率比较新预测与按同一置换映射后的原预测完整动作序列，非仅比较首目标。置换TSR使用更新后的正确任务语义。',
        '|模型/数据|ID置换一致率|置换TSR|输出变化率|首预测object_0次数/样本数|', '|---|---:|---:|---:|---:|']
    for name in RUNS:
        for split in ['train', 'validation']:
            p = data[name]['id_permutation'][split]
            s = data[name]['splits'][split]
            lines.append(f"|{name}/{split}|{pct(p['equivariance_rate'])}|{pct(p['task_success_rate'])}|{pct(p['prediction_change_rate'])}|{s['first_entity_prediction_counts'].get('object_0',0)}/{p['samples']}|")
    lines += ['全部首实体预测与标签频数保存在各metrics.json。Pointer不天然保证ID等变：M4-A仍有ID词Embedding及序列位置，M4-B仍有ID Embedding、按ID排序PE和成员维度，Decoder动作历史也带固定ID。',
        '## 二因素结果分析', '|对比（验证集）|TSR差值（百分点）|首实体差值（百分点）|', '|---|---:|---:|']
    for title, a, b in [('原始序列中Pointer效应', 'M4-A', 'M2'), ('实体编码中Pointer效应', 'M4-B', 'M3'), ('固定头中实体编码效应', 'M3', 'M2'), ('Pointer中实体编码效应', 'M4-B', 'M4-A')]:
        lines.append(f"|{title}|{100*(ar(a)['task_success_rate']-ar(b)['task_success_rate']):+.2f}|{100*(ar(a)['first_entity_accuracy']-ar(b)['first_entity_accuracy']):+.2f}|")
    interaction = {k:100*((ar('M4-B')[k]-ar('M3')[k])-(ar('M4-A')[k]-ar('M2')[k])) for k in ['task_success_rate', 'first_entity_accuracy']}
    lines += [f"描述性交互差值[(M4-B−M3)−(M4-A−M2)]：TSR {interaction['task_success_rate']:+.2f}个百分点、首实体 {interaction['first_entity_accuracy']:+.2f}个百分点。正值意味着本次单种子实验中实体编码下Pointer增益更大；不是统计显著性检验。应结合相同Mask控制，不能把所有差异归结为单一机制。"]
    records = {}
    for name in ['M4-A', 'M4-B']:
        run = RUNS[name]
        records[name] = {r['sample_id']: r for r in map(json.loads, Path(f'outputs/{run}/{run}_validation_predictions.jsonl').read_text().splitlines())}
    assert records['M4-A'].keys() == records['M4-B'].keys()
    counts = {(a,b): sum(bool(records['M4-A'][i]['success']) == a and bool(records['M4-B'][i]['success']) == b for i in records['M4-A']) for a in [False,True] for b in [False,True]}
    lines += [f"300条配对验证样本：两者均成功{counts[True,True]}条，仅M4-A成功{counts[True,False]}条，仅M4-B成功{counts[False,True]}条，两者均失败{counts[False,False]}条。",
        '## 模型选择建议']
    raw_gain = ar('M4-A')['task_success_rate'] - ar('M2', source=masked)['task_success_rate']
    entity_gain = ar('M4-B')['task_success_rate'] - ar('M3', source=masked)['task_success_rate']
    lines += [f"相同存在性Mask下，原始序列上的Pointer相对固定头TSR变化为{100*raw_gain:+.2f}个百分点，实体编码上的对应变化为{100*entity_gain:+.2f}个百分点。"
              + ('因此本次原始序列下也观察到任务成功率改善。' if raw_gain > 0 else '因此本次原始序列下未观察到任务成功率改善，不能认为Pointer在任意输入表示下都会有效。')]
    preferred = max(['M4-A', 'M4-B'], key=lambda n:(ar(n)['task_success_rate'], ar(n)['first_entity_accuracy']))
    other = 'M4-A' if preferred == 'M4-B' else 'M4-B'
    lines += [f"在本次50轮、单种子对照下，建议以{preferred}作为后续模型基础：验证TSR {pct(ar(preferred)['task_success_rate'])}、首实体{pct(ar(preferred)['first_entity_accuracy'])}；{other}分别为{pct(ar(other)['task_success_rate'])}、{pct(ar(other)['first_entity_accuracy'])}。"
              + f"{preferred}的置换一致率为{pct(data[preferred]['id_permutation']['validation']['equivariance_rate'])}，仍不具备完整编号等变性。",
              f"计算代价也需单独考虑：M4-B比M4-A多{summaries['M4-B']['parameters']-summaries['M4-A']['parameters']}个参数，但平均输入更短；实际训练计算时间为{summaries['M4-B']['train_seconds']:.2f}秒对{summaries['M4-A']['train_seconds']:.2f}秒，验证单样本推理为{ar('M4-B')['inference_mean_ms']:.3f}ms对{ar('M4-A')['inference_mean_ms']:.3f}ms。",
              '实体表示与Pointer是否互补应以交互差值、首实体指标及相同Mask对照共同判断。上述结果仅覆盖一个种子、一个训练预算与一个验证划分，不能证明普遍最优；即使TSR改善，也不代表复杂空间、容器状态或复合任务已解决。后续研究建议与本次实现范围分开，本次到二因素消融为止。',
        '## 正确性与复现',
        '全套98项测试通过，新增5项测试覆盖全部2300条样本的M2词序列逐Token一致性、定义位置唯一映射、关系字段重复ID、上下文特征抽取与Padding、联合概率归一化、梯度、checkpoint/自回归接口以及固定头存在性Mask。既有Pointer数学/空候选/梯度测试继续复用。共享代码修改后，M4-B全部300条验证预测逐条复现一致。',
        '`python -B -m learning.run_pointer_ablation`按顺序运行缺失实验和公共评价；每轮CSV、最佳权重、最新优化器/RNG和progress.json保存在独立目录，已完成模型直接复用。architecture=m2/m3/m4a/m4分别选择四种组合，无四套训练/评价实现。',
        f'保存前后核验{len(preserved)}个历史/冻结文件SHA256均未改变。未修改数据集、仿真环境、规划器或任务评价器。测试集此前用于失败分析的事实继续保留；本次未使用测试集，所有模型选择只依据训练和验证集。未实现双分支、动态反馈、FSM、ID增强或其他超参数搜索。']
    document = ''.join(line + ('\n' if i+1 < len(lines) and line.startswith('|') and lines[i+1].startswith('|') else '\n\n')
                       for i, line in enumerate(lines))
    write_report('pointer_ablation_report.md', document)
    print('Report generated from completed runs; preferred model:', preferred)


if __name__ == '__main__':
    main()
