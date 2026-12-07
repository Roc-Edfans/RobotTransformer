"""Rebuild M3 report from measured artifacts; separate torch-free plot process."""
from pathlib import Path
import csv,json
from learning.archive_paths import historical_match, write_report


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from environment.visualizer import save_figure
    r=Path('outputs/m3')
    m=json.loads((r/'metrics.json').read_text())['m3']
    refs=json.loads(Path('outputs/diagnosis/metrics.json').read_text())
    training=json.loads((r/'training_summary.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for i,file in enumerate(['overfit_history.csv','history.csv']):
     rows=list(csv.DictReader((r/file).open()));x=[int(t['epoch']) for t in rows]
     for key,label in [('train_loss','Train'),('validation_loss','Evaluation')]: axes[i,0].plot(x,[float(t[key]) for t in rows],label=label)
     valid=[t for t in rows if t['task_success_rate']]
     for key,label in [('exact_match','Autoregressive EM'),('task_success_rate','Task success')]: axes[i,1].plot([int(t['epoch']) for t in valid],[float(t[key]) for t in valid],label=label)
     for j in range(2):
      axes[i,j].set(xlabel='Epoch',ylabel='Cross entropy' if j==0 else 'Rate',title='128-sample overfit' if i==0 else 'M3 validation');axes[i,j].legend();axes[i,j].grid(alpha=.2)
    save_figure(fig,Path('outputs/figures/m3_training'))
    allmodels={'M2':refs['original'],'M2-A':refs['a'],'M3':m}
    lines=['# Stage 4.1：实体级环境编码 Transformer（M3）','## 动机与范围','M2把实体拆成多个词项，属性与实体身份的绑定需从长序列重建。M2/A验证首实体准确率25.00%/24.67%，接近已知实体类别随机参考24.31%。M3仅改变输入环境表示，复用手写EncoderLayer、DecoderLayer、MultiHeadAttention与正弦位置编码，保留单Encoder、21项原子动作输出和无约束贪心生成。未实现双分支、Pointer、动态反馈或FSM。',
    '## 编码与数学','每行原始特征23维：8项类别索引（语言词、实体类型、ID、颜色词、形状词、归属容器、持物、交互目标）和15项数值（x、y、home_x、home_y、width、height、grasped、capacity、occupied、6维容器成员指示）。缺省字段为0。地图1行，机器人1行，每物体/容器/障碍各1行。成员向量第i维对应object_i，保留成员身份而非只保留数量。',
    '坐标x/(width−1)、y/(height−1)；单格维度用分母1避免除零。地图宽高单独保留原始数值，因此归一化不丢地图尺寸。对象ID映射object_0…5→1…6、container_0…3→7…10，0为空；动作ID仍由原21项词表定义，通过实体名称保持对应。',
    '实体向量 e = W [E_type(t); E_id(id); E_id(owner); E_id(holding); E_id(interaction); E_word(color); E_word(shape); numeric] + b。类型Embedding维8、ID维16，颜色/形状共享语言的64维Embedding；拼接215维后Linear投影到64维。语言词直接查同一E_word。',
    '序列为SRC_BOS、语言词、SEP、地图、机器人、按ID排序物体、按ID排序容器、按坐标排序障碍、SRC_EOS。完整序列统一乘√64并加固定正弦PE；动态Padding放末尾，True表示屏蔽。实体顺序与显式ID都可被模型使用，因此不宣称结构具备ID置换等变性。输入仅经过model_input白名单，不加入目标解析、排名、距离矩阵或未来状态。',
    '## 参数量与序列长度',f"M2/M2-A参数177,237；M3参数{m['parameters']:,}，并非等参数对比。Encoder/Decoder各2层、d=64、4头、FFN=128、dropout=0.1。",'|划分|M2环境均长|M3环境均长|M2完整均长|M3完整均长|M3完整范围|','|---|---:|---:|---:|---:|---|']
    oldstats=json.loads(Path('outputs/baseline/token_statistics.json').read_text())
    for split in ['train','validation']:
     a=oldstats[split]['lengths'];b=m['token_statistics'][split]['lengths']
     lines.append(f"|{split}|{a['state']['mean']:.2f}|{b['state']['mean']:.2f}|{a['input']['mean']:.2f}|{b['input']['mean']:.2f}|{b['input']['min']}–{b['input']['max']}|")
    lines+=['## 训练与耗时','沿用seed=42、batch=32、AdamW lr=0.001、weight_decay=0.0001、clip=1.0、CPU计算线程4/interop线程1。128样本ID与M2相同；过拟合上限200轮，每10轮检查95%目标。正式从随机初始化开始，上限50轮、每2轮验证300条、patience=5次检查，按TSR/EM/负验证Loss选最佳，无延长或调参。']
    for name,t in training.items(): lines.append(f"{name}：{t['epochs']}轮，最佳第{t['best_epoch']}轮，耗时{t['wall_seconds']:.2f}秒（训练计算{t['train_seconds']:.2f}秒），最佳TSR {t['best_validation_task_success_rate']:.2%}、EM {t['best_validation_exact_match']:.2%}，结束原因{t['stop_reason']}。")
    assert training['overfit']['initial_parameter_sha256']==training['baseline']['initial_parameter_sha256']
    assert json.loads((r/'overfit_samples.json').read_text())['sample_ids']==json.loads(Path('outputs/baseline/overfit_samples.json').read_text())['sample_ids']
    lines+=['两次初始化参数哈希相同，分别在run_experiment中创建全新模型和优化器，没有加载过拟合权重。M2正式训练36轮/574.23秒；M2-A记录96轮/1532.15秒（中断，不含未记录时间）。不同运行时系统负载可能不同，耗时不是严格硬件基准。', '![Training curves](outputs/figures/m3_training.png)','## 主要评价','|模型|划分|TSR|EM|TF准确率|首实体|动作类型序列|TF MOVE|推理均值/中位ms|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,v in allmodels.items():
     for split,s in v['splits'].items():
      a=s['autoregressive'];tf=s['teacher_forced'];rates=[a['task_success_rate'],a['exact_match'],tf['token_accuracy'],a['first_entity_accuracy'],a['action_types_accuracy'],tf['by_action_type']['MOVE']['accuracy']]
      lines.append(f'|{name}|{split}|'+ '|'.join(f'{x:.2%}' for x in rates)+f"|{a['inference_mean_ms']:.2f}/{a['inference_median_ms']:.2f}|")
    lines+=['单样本推理耗时含白名单、序列化、编码及贪心生成，不含评价器。TF使用真实动作前缀，GRASP可利用前一步专家MOVE的实体编号，不能视为独立识别；首实体与TSR来自自回归。','## 分组任务成功率','|模型|划分|组|N|TSR|','|---|---|---|---:|---:|']
    for name,v in allmodels.items():
     for split,s in v['splits'].items():
      for key in ['single_subtask','compound','pure_attribute','distance','relative_spatial','container_state_reasoning']:
       g=s['autoregressive']['groups'].get(key)
       if g: lines.append(f"|{name}|{split}|{key}|{g['samples']}|{g['task_success_rate']:.2%}|")
    lines+=['纯属性组排除所有position/reference/occupied条件和非属性模式；验证集该组只有15条，应避免过度解释。','## ID置换与编号偏好']
    for name,v in allmodels.items():
     lines.append(f"{name} 验证置换：`{v['validation_id_permutation']}`。")
     lines.append(f"验证预测首实体频率：`{v['splits']['validation']['first_entity_prediction_counts']}`。")
    lines.append('M3训练集置换：`'+str(m['id_permutation']['train'])+'`。')
    lines+=['ID在各类现有实体中循环置换，同步更新所有物理关系和专家动作；每条标签均由原语义评价器验证。置换一致率要求新预测等于旧预测的ID映射，变化率不代表正确率。M2/A置换指标沿用此前真实验证结果，未重复测试集评价。','## 结论与局限']
    a=m['splits']['validation']['autoregressive'];base=refs['original']['splits']['validation']['autoregressive']
    lines.append(f"M3验证TSR为{a['task_success_rate']:.2%}（M2 {base['task_success_rate']:.2%}），首实体准确率{a['first_entity_accuracy']:.2%}（M2 {base['first_entity_accuracy']:.2%}，A 24.67%）。")
    lines.append(('本次M3验证首实体准确率高于M2。' if a['first_entity_accuracy'] > base['first_entity_accuracy'] else '本次M3验证首实体准确率未高于M2，不能认为实体匹配问题已解决。') + '首实体与任务成功率应分别判断；只有任务成功率增加不能证明实体绑定问题解决。ID置换和分组指标反映残余编号依赖、几何关系及复合动作难点；单次种子实验不证明统计显著性。')
    lines+=['本次M3验证首实体预测object_0占255/300=85%，M2为32/300=10.67%，A为138/300=46%。M3验证ID置换一致率0%，输出变化率3%，置换后任务成功率9.33%。这表明当前选中checkpoint的编号偏好反而更集中，没有改善实体绑定；置换后小幅成功率波动不代表等变性。', '统一早停协议下M3只训练16轮，不能据此断言所有实体编码方案无效，也无法排除训练动态与表示尺度影响。本阶段不延长预算、不调参；仅将这次固定方案作为真实负结果。']
    lines+=['测试集曾用于Stage 3失败分析，本阶段只加载训练/验证集进行训练和评价；不声称获得未使用测试集上的泛化结论。未启动实验B、扩大数据或实现后续模型。','## 工程与复现','完整88项测试通过，包括新增6项实体编码测试；见outputs/m3/tests_final.txt。覆盖属性隔离、归一化、成员关系、ID映射、Padding、前反传、白名单与checkpoint推理。','核心新增models/entity_encoder.py；train.py、evaluate.py、Tokenizer/DataLoader按architecture配置复用。命令：`python -B train.py --config configs/m3.yaml --experiment all`，随后`python -B -m learning.diagnosis --checkpoint checkpoints/m3_best.pt --output outputs/m3`，绘图报告`python -B -m learning.entity_report`。训练每轮flush CSV和日志，M3原子更新progress.json、保存最佳权重；遇已有历史拒绝覆盖。本版不承诺优化器精确续训，中断时保留全部完成轮次和最佳模型。']
    records=[json.loads(x) for x in (r/'m3_validation_predictions.jsonl').read_text().splitlines()]
    lines+=['## 失败案例']
    for x in [x for x in records if not x['success']][:3]: lines.append(f"{x['sample_id']}: {x['reason']}；预测`{x['predicted_actions']}`。")
    hashes=json.loads((r/'preserved_hashes.json').read_text());changed=[p for p,h in hashes.items() if not historical_match(p, h)];assert not changed
    (r/'verification.json').write_text(json.dumps({'preserved_count':len(hashes),'changed':changed,'same_overfit_ids':True,'fresh_initialization_hash_equal':True},indent=2))
    write_report('entity_encoding_report.md', '\n\n'.join(lines).replace('|\n\n|','|\n|'))


if __name__ == '__main__':
    main()
