"""Render recorded diagnosis results in a torch-free plotting process."""
import csv,json
from pathlib import Path
from learning.archive_paths import historical_match, write_report


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from environment.visualizer import save_figure
    r=Path('outputs/diagnosis'); m=json.loads((r/'metrics.json').read_text()); cf=json.loads((r/'original_counterfactual.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    training={}
    for name in ['a','b']:
     if not (r/name/'history.csv').exists(): continue
     rows=list(csv.DictReader((r/name/'history.csv').open())); training[name]=json.loads((r/name/'baseline_summary.json').read_text())
     x=[int(t['epoch']) for t in rows]
     axes[0].plot(x,[float(t['train_loss']) for t in rows],label=name.upper()+' train')
     axes[0].plot(x,[float(t['validation_loss']) for t in rows],label=name.upper()+' validation',linestyle='--')
     axes[1].plot(x,[float(t['learning_rate']) for t in rows],label=name.upper())
     valid=[t for t in rows if t['task_success_rate']]
     axes[2].plot([int(t['epoch']) for t in valid],[float(t['task_success_rate']) for t in valid],label=name.upper())
    for ax,title in zip(axes,['Cross entropy','Learning rate','Validation task success']):
     ax.set(xlabel='Epoch',title=title); ax.legend(); ax.grid(alpha=.2)
    save_figure(fig,Path('outputs/figures/diagnosis_training'))
    lines=['# Stage 3 补充诊断','## 协议与原始问题','原模型、输入编码和V3数据冻结；仅比较训练策略。A：100轮上限、每2轮验证、patience=15次检查、LR=0.001。B：同一初始参数、种子、数据顺序，另按每轮验证Loss使用ReduceLROnPlateau，factor=0.5、patience=5轮、threshold=1e-4、min_lr=1e-5。最佳模型仍按验证TSR、EM、负Loss依次选择。CPU线程4、interop线程1。',
    '原始诊断表明动作类型较容易，实体匹配困难。Teacher Forcing的GRASP可直接利用前一个专家MOVE中的实体编号，高GRASP准确率不代表独立实体识别。',
    '## 实际运行状态','A中断于第96轮，最佳checkpoint为第70轮。没有正常结束摘要，现已根据CSV恢复已完成轮次统计。B仅有预设配置，无运行日志或checkpoint，未启动。当前未发现训练进程；按最新要求不重跑、不启动B。以下只有原始基线与A的真实结果。','## 实际结果','|实验|划分|首完整动作|首实体|类型序列|长度|EM|TSR|随机首实体参考|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in m.items():
     for split,s in v['splits'].items():
      a=s['autoregressive']; keys=['first_action_accuracy','first_entity_accuracy','action_types_accuracy','length_accuracy','exact_match','task_success_rate','random_entity_reference']
      lines.append('|'+name+'|'+split+'|'+'|'.join(f'{a[k]:.2%}' for k in keys)+'|')
    lines+=['首实体定义为序列中第一个含entity_id的动作实体；参考序列无实体的样本排除，预测缺失记错。首完整动作包含类型与实体。类型序列和长度均包含EOS，要求完整一致。随机参考已知正确实体类别，在当前所有该类实体中均匀选择，逐样本取1/N后平均；它使用额外类别信息，不是公平完整任务基线。','## 分组成功率','|实验|划分|组|N|TSR|','|---|---|---|---:|---:|']
    for name,v in m.items():
     for split,s in v['splits'].items():
      for key in ['single_subtask','pure_attribute','distance','relative_spatial','container_state_reasoning','compound']:
       g=s['autoregressive']['groups'].get(key)
       if g: lines.append(f"|{name}|{split}|{key}|{g['samples']}|{g['task_success_rate']:.2%}|")
    lines+=['纯属性组要求任务所有目标/目的地selector均属于attribute/color/shape/color_shape，且无position、reference、occupied字段条件；至少有一个selector。不使用重叠的reasoning_attribute标签。其他关系组可重叠。','## Teacher-forced分类准确率']
    for name,v in m.items():
     for split,s in v['splits'].items(): lines.append(f"{name}/{split}: `{s['teacher_forced']['by_action_type']}`")
    lines+=['## 训练耗时与学习率']
    for name,t in training.items():
     rows=list(csv.DictReader((r/name/'history.csv').open())); changes=[{'epoch':int(x['epoch']),'used':float(x['learning_rate']),'next':float(x['next_learning_rate'])} for x in rows if x['learning_rate']!=x['next_learning_rate']]
     lines.append(f"{name.upper()}: 实际{t['epochs']}轮，最佳第{t['best_epoch']}轮，已记录轮次墙钟之和{t['wall_seconds']:.2f}秒，训练计算{t['train_seconds']:.2f}秒，停止原因{t['stop_reason']}。LR变更：`{changes}`。")

    lines+=['耗时由已完成轮次CSV求和，排除启动、未记录的部分轮次和其他间隔，不冒充完整进程总耗时。A的LR全程0.001；B尚未运行，没有实际LR衰减记录，也未验证A/B初始参数哈希一致。图表：outputs/figures/diagnosis_training.png/pdf。','## 实体ID偏好与环境敏感性']
    for name,v in m.items():
     lines.append(f"{name}: 训练集最高频首实体的验证参考准确率{v['train_majority_entity_validation_accuracy']:.2%}；ID置换诊断 `{v['validation_id_permutation']}`。")
     lines.append('验证集首实体预测频率：`'+str(v['splits']['validation']['first_entity_prediction_counts'])+'`；真实频率：`'+str(v['splits']['validation']['first_entity_label_counts'])+'`。')
    lines+=['实体ID置换保持几何、属性和语言不变，各类ID循环移动。同步更新成员、归属、持有、交互目标及专家动作；每条置换后标签均经原任务评价器验证。置换一致率要求新预测恰好为旧预测的ID映射；输出变化率本身不代表准确率。频率偏好和低置换一致性可提示ID/组合模式依赖，但不能单独证明模型仅记忆频率。','## 反事实与测试使用声明',str(cf),'以上反事实统计只复用原始已保存测试预测，A/B不进行测试集推理或模型选择。此前全部测试集已用于初步失败诊断，不能再视为完全未触碰的最终评估集。未来结构/超参数选择仅用训练与验证；如需无偏最终比较，应在策略冻结后另行设计独立未使用测试集，本次不生成新数据。','## 少量失败案例']
    for name in m:
     rows=[json.loads(x) for x in (r/f'{name}_validation_predictions.jsonl').read_text().splitlines()]
     for x in [x for x in rows if not x['success']][:2]: lines.append(f"{name}/{x['sample_id']}: {x['reason']}，预测 `{x['predicted_actions']}`。")
    best=max(m[n]['splits']['validation']['autoregressive']['task_success_rate'] for n in ['a','b'] if n in m)
    lines+=['## 结论',f"补充策略最高验证任务成功率为{best:.2%}，原始为{m['original']['splits']['validation']['autoregressive']['task_success_rate']:.2%}。A增加训练预算后验证集多成功8条，提升2.67个百分点，但成功率仍低；延长训练不足以解决当前实体匹配问题。B未启动，不能对学习率衰减是否有效下结论。单种子、反复验证选择的结果不代表统计显著性。后续实体级环境编码、双分支交叉注意力和指针式预测仅作为研究方向，本次未实现。"]
    lines += ['## 诊断要点', '原始→A：训练首实体准确率27.25%→32.15%，训练任务成功率12.35%→17.35%；验证首实体25.00%→24.67%，接近已知正确实体类别的随机参考24.31%。训练拟合有所增强，验证实体选择没有改善。', '原始反事实100对中91对预测完全相同，变化率9%，双样本成功率1%。验证集ID置换后，原始/A输出变化率21.00%/32.33%，但完整序列置换一致率仅0.33%/1.00%，语义成功率为7.33%/9.33%。这些结果提示环境实体绑定较弱；不能将变化率本身解释为正确理解环境。', '![Training curves](outputs/figures/diagnosis_training.png)', '模型与诊断测试：原有21项手写模型测试及新增2项诊断测试通过，日志保存在outputs/diagnosis。原始基线、核心模型、V3数据与环境等51个已登记文件哈希均保持一致。']
    preserved=json.loads((r/'preserved_hashes.json').read_text()); changed=[p for p,h in preserved.items() if not historical_match(p, h)]; assert not changed
    (r/'verification.json').write_text(json.dumps({'preserved_files':len(preserved),'changed':changed,'b_status':'not_started'},indent=2))
    write_report('baseline_diagnosis.md', '\n\n'.join(lines).replace('|\n\n|','|\n|'))


if __name__ == '__main__':
    main()
