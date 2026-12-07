# Stage 3 补充诊断

## 协议与原始问题

原模型、输入编码和V3数据冻结；仅比较训练策略。A：100轮上限、每2轮验证、patience=15次检查、LR=0.001。B：同一初始参数、种子、数据顺序，另按每轮验证Loss使用ReduceLROnPlateau，factor=0.5、patience=5轮、threshold=1e-4、min_lr=1e-5。最佳模型仍按验证TSR、EM、负Loss依次选择。CPU线程4、interop线程1。

原始诊断表明动作类型较容易，实体匹配困难。Teacher Forcing的GRASP可直接利用前一个专家MOVE中的实体编号，高GRASP准确率不代表独立实体识别。

## 实际运行状态

A中断于第96轮，最佳checkpoint为第70轮。没有正常结束摘要，现已根据CSV恢复已完成轮次统计。B仅有预设配置，无运行日志或checkpoint，未启动。当前未发现训练进程；按最新要求不重跑、不启动B。以下只有原始基线与A的真实结果。

## 实际结果

|实验|划分|首完整动作|首实体|类型序列|长度|EM|TSR|随机首实体参考|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|original|train|27.25%|27.25%|76.75%|88.70%|11.70%|12.35%|24.44%|
|original|validation|25.00%|25.00%|76.67%|88.00%|9.00%|10.00%|24.31%|
|a|train|32.15%|32.15%|83.75%|92.25%|16.80%|17.35%|24.44%|
|a|validation|24.67%|24.67%|81.00%|91.00%|12.00%|12.67%|24.31%|

首实体定义为序列中第一个含entity_id的动作实体；参考序列无实体的样本排除，预测缺失记错。首完整动作包含类型与实体。类型序列和长度均包含EOS，要求完整一致。随机参考已知正确实体类别，在当前所有该类实体中均匀选择，逐样本取1/N后平均；它使用额外类别信息，不是公平完整任务基线。

## 分组成功率

|实验|划分|组|N|TSR|
|---|---|---|---:|---:|
|original|train|single_subtask|759|22.79%|
|original|train|pure_attribute|125|27.20%|
|original|train|distance|1052|9.70%|
|original|train|relative_spatial|417|9.83%|
|original|train|container_state_reasoning|1253|7.50%|
|original|train|compound|1241|5.96%|
|original|validation|single_subtask|98|22.45%|
|original|validation|pure_attribute|15|13.33%|
|original|validation|distance|157|4.46%|
|original|validation|relative_spatial|66|3.03%|
|original|validation|container_state_reasoning|208|7.21%|
|original|validation|compound|202|3.96%|
|a|train|single_subtask|759|26.75%|
|a|train|pure_attribute|125|32.80%|
|a|train|distance|1052|14.83%|
|a|train|relative_spatial|417|12.95%|
|a|train|container_state_reasoning|1253|12.45%|
|a|train|compound|1241|11.60%|
|a|validation|single_subtask|98|23.47%|
|a|validation|pure_attribute|15|26.67%|
|a|validation|distance|157|7.64%|
|a|validation|relative_spatial|66|4.55%|
|a|validation|container_state_reasoning|208|8.65%|
|a|validation|compound|202|7.43%|

纯属性组要求任务所有目标/目的地selector均属于attribute/color/shape/color_shape，且无position、reference、occupied字段条件；至少有一个selector。不使用重叠的reasoning_attribute标签。其他关系组可重叠。

## Teacher-forced分类准确率

original/train: `{'MOVE': {'correct': 1766, 'count': 4979, 'accuracy': 0.3546896967262502}, 'GRASP': {'correct': 2190, 'count': 2191, 'accuracy': 0.9995435874030123}, 'RELEASE': {'correct': 1423, 'count': 1423, 'accuracy': 1.0}, 'RETURN': {'correct': 272, 'count': 316, 'accuracy': 0.8607594936708861}, 'EOS': {'correct': 1947, 'count': 2000, 'accuracy': 0.9735}}`

original/validation: `{'MOVE': {'correct': 232, 'count': 795, 'accuracy': 0.2918238993710692}, 'GRASP': {'correct': 344, 'count': 346, 'accuracy': 0.9942196531791907}, 'RELEASE': {'correct': 237, 'count': 237, 'accuracy': 1.0}, 'RETURN': {'correct': 36, 'count': 38, 'accuracy': 0.9473684210526315}, 'EOS': {'correct': 285, 'count': 300, 'accuracy': 0.95}}`

a/train: `{'MOVE': {'correct': 2260, 'count': 4979, 'accuracy': 0.4539064069090179}, 'GRASP': {'correct': 2184, 'count': 2191, 'accuracy': 0.9968051118210862}, 'RELEASE': {'correct': 1423, 'count': 1423, 'accuracy': 1.0}, 'RETURN': {'correct': 294, 'count': 316, 'accuracy': 0.930379746835443}, 'EOS': {'correct': 1978, 'count': 2000, 'accuracy': 0.989}}`

a/validation: `{'MOVE': {'correct': 266, 'count': 795, 'accuracy': 0.33459119496855344}, 'GRASP': {'correct': 345, 'count': 346, 'accuracy': 0.9971098265895953}, 'RELEASE': {'correct': 237, 'count': 237, 'accuracy': 1.0}, 'RETURN': {'correct': 36, 'count': 38, 'accuracy': 0.9473684210526315}, 'EOS': {'correct': 290, 'count': 300, 'accuracy': 0.9666666666666667}}`

## 训练耗时与学习率

A: 实际96轮，最佳第70轮，已记录轮次墙钟之和1532.15秒，训练计算1346.51秒，停止原因interrupted_not_early_stopping。LR变更：`[]`。

耗时由已完成轮次CSV求和，排除启动、未记录的部分轮次和其他间隔，不冒充完整进程总耗时。A的LR全程0.001；B尚未运行，没有实际LR衰减记录，也未验证A/B初始参数哈希一致。图表：outputs/figures/diagnosis_training.png/pdf。

## 实体ID偏好与环境敏感性

original: 训练集最高频首实体的验证参考准确率23.67%；ID置换诊断 `{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.21, 'equivariance_rate': 0.0033333333333333335, 'task_success_rate': 0.07333333333333333}`。

验证集首实体预测频率：`{'object_4': 53, 'object_2': 93, 'object_1': 52, 'object_0': 32, 'object_3': 30, 'object_5': 18, 'container_1': 7, 'container_0': 15}`；真实频率：`{'object_4': 31, 'object_2': 69, 'object_3': 38, 'object_0': 71, 'object_5': 9, 'object_1': 56, 'container_1': 9, 'container_0': 12, 'container_2': 5}`。

a: 训练集最高频首实体的验证参考准确率23.67%；ID置换诊断 `{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.3233333333333333, 'equivariance_rate': 0.01, 'task_success_rate': 0.09333333333333334}`。

验证集首实体预测频率：`{'object_0': 138, 'object_2': 2, 'object_1': 24, 'object_4': 59, 'object_3': 39, 'container_1': 10, 'object_5': 11, 'container_0': 14, 'container_2': 3}`；真实频率：`{'object_4': 31, 'object_2': 69, 'object_3': 38, 'object_0': 71, 'object_5': 9, 'object_1': 56, 'container_1': 9, 'container_0': 12, 'container_2': 5}`。

实体ID置换保持几何、属性和语言不变，各类ID循环移动。同步更新成员、归属、持有、交互目标及专家动作；每条置换后标签均经原任务评价器验证。置换一致率要求新预测恰好为旧预测的ID映射；输出变化率本身不代表准确率。频率偏好和低置换一致性可提示ID/组合模式依赖，但不能单独证明模型仅记忆频率。

## 反事实与测试使用声明

{'all': {'pairs': 100, 'prediction_change_rate': 0.09, 'pair_success_rate': 0.01}, 'position': {'pairs': 30, 'prediction_change_rate': 0.03333333333333333, 'pair_success_rate': 0.0}, 'color': {'pairs': 20, 'prediction_change_rate': 0.0, 'pair_success_rate': 0.0}, 'occupancy': {'pairs': 20, 'prediction_change_rate': 0.3, 'pair_success_rate': 0.05}, 'language': {'pairs': 30, 'prediction_change_rate': 0.06666666666666667, 'pair_success_rate': 0.0}}

以上反事实统计只复用原始已保存测试预测，A/B不进行测试集推理或模型选择。此前全部测试集已用于初步失败诊断，不能再视为完全未触碰的最终评估集。未来结构/超参数选择仅用训练与验证；如需无偏最终比较，应在策略冻结后另行设计独立未使用测试集，本次不生成新数据。

## 少量失败案例

original/validation_00000: PREMATURE_EOS，预测 `[{'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'GRASP', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'EOS', 'entity_id': None}]`。

original/validation_00001: UNEXPECTED_GRASP，预测 `[{'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'GRASP', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'GRASP', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'EOS', 'entity_id': None}]`。

a/validation_00000: UNEXPECTED_GRASP，预测 `[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_2'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'GRASP', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`。

a/validation_00001: UNEXPECTED_GRASP，预测 `[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_2'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'GRASP', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'EOS', 'entity_id': None}]`。

## 结论

补充策略最高验证任务成功率为12.67%，原始为10.00%。A增加训练预算后验证集多成功8条，提升2.67个百分点，但成功率仍低；延长训练不足以解决当前实体匹配问题。B未启动，不能对学习率衰减是否有效下结论。单种子、反复验证选择的结果不代表统计显著性。后续实体级环境编码、双分支交叉注意力和指针式预测仅作为研究方向，本次未实现。

## 诊断要点

原始→A：训练首实体准确率27.25%→32.15%，训练任务成功率12.35%→17.35%；验证首实体25.00%→24.67%，接近已知正确实体类别的随机参考24.31%。训练拟合有所增强，验证实体选择没有改善。

原始反事实100对中91对预测完全相同，变化率9%，双样本成功率1%。验证集ID置换后，原始/A输出变化率21.00%/32.33%，但完整序列置换一致率仅0.33%/1.00%，语义成功率为7.33%/9.33%。这些结果提示环境实体绑定较弱；不能将变化率本身解释为正确理解环境。

![Training curves](../../outputs/figures/diagnosis_training.png)

模型与诊断测试：原有21项手写模型测试及新增2项诊断测试通过，日志保存在outputs/diagnosis。原始基线、核心模型、V3数据与环境等51个已登记文件哈希均保持一致。