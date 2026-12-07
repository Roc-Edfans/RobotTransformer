# Stage 4.1：实体级环境编码 Transformer（M3）

## 动机与范围

M2把实体拆成多个词项，属性与实体身份的绑定需从长序列重建。M2/A验证首实体准确率25.00%/24.67%，接近已知实体类别随机参考24.31%。M3仅改变输入环境表示，复用手写EncoderLayer、DecoderLayer、MultiHeadAttention与正弦位置编码，保留单Encoder、21项原子动作输出和无约束贪心生成。未实现双分支、Pointer、动态反馈或FSM。

## 编码与数学

每行原始特征23维：8项类别索引（语言词、实体类型、ID、颜色词、形状词、归属容器、持物、交互目标）和15项数值（x、y、home_x、home_y、width、height、grasped、capacity、occupied、6维容器成员指示）。缺省字段为0。地图1行，机器人1行，每物体/容器/障碍各1行。成员向量第i维对应object_i，保留成员身份而非只保留数量。

坐标x/(width−1)、y/(height−1)；单格维度用分母1避免除零。地图宽高单独保留原始数值，因此归一化不丢地图尺寸。对象ID映射object_0…5→1…6、container_0…3→7…10，0为空；动作ID仍由原21项词表定义，通过实体名称保持对应。

实体向量 e = W [E_type(t); E_id(id); E_id(owner); E_id(holding); E_id(interaction); E_word(color); E_word(shape); numeric] + b。类型Embedding维8、ID维16，颜色/形状共享语言的64维Embedding；拼接215维后Linear投影到64维。语言词直接查同一E_word。

序列为SRC_BOS、语言词、SEP、地图、机器人、按ID排序物体、按ID排序容器、按坐标排序障碍、SRC_EOS。完整序列统一乘√64并加固定正弦PE；动态Padding放末尾，True表示屏蔽。实体顺序与显式ID都可被模型使用，因此不宣称结构具备ID置换等变性。输入仅经过model_input白名单，不加入目标解析、排名、距离矩阵或未来状态。

## 参数量与序列长度

M2/M2-A参数177,237；M3参数191,285，并非等参数对比。Encoder/Decoder各2层、d=64、4头、FFN=128、dropout=0.1。

|划分|M2环境均长|M3环境均长|M2完整均长|M3完整均长|M3完整范围|
|---|---:|---:|---:|---:|---|
|train|124.59|24.55|146.62|46.59|30–83|
|validation|124.99|24.59|147.87|47.47|30–76|

## 训练与耗时

沿用seed=42、batch=32、AdamW lr=0.001、weight_decay=0.0001、clip=1.0、CPU计算线程4/interop线程1。128样本ID与M2相同；过拟合上限200轮，每10轮检查95%目标。正式从随机初始化开始，上限50轮、每2轮验证300条、patience=5次检查，按TSR/EM/负验证Loss选最佳，无延长或调参。

overfit：140轮，最佳第140轮，耗时78.43秒（训练计算45.80秒），最佳TSR 97.66%、EM 95.31%，结束原因overfit_target。

baseline：16轮，最佳第6轮，耗时111.92秒（训练计算79.99秒），最佳TSR 8.67%、EM 7.67%，结束原因early_stopping。

两次初始化参数哈希相同，分别在run_experiment中创建全新模型和优化器，没有加载过拟合权重。M2正式训练36轮/574.23秒；M2-A记录96轮/1532.15秒（中断，不含未记录时间）。不同运行时系统负载可能不同，耗时不是严格硬件基准。

![Training curves](../../outputs/figures/m3_training.png)

## 主要评价

|模型|划分|TSR|EM|TF准确率|首实体|动作类型序列|TF MOVE|推理均值/中位ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|M2|train|12.35%|11.70%|69.65%|27.25%|76.75%|35.47%|9.99/9.12|
|M2|validation|10.00%|9.00%|66.08%|25.00%|76.67%|29.18%|10.46/9.95|
|M2-A|train|17.35%|16.80%|74.61%|32.15%|83.75%|45.39%|10.11/9.32|
|M2-A|validation|12.67%|12.00%|68.41%|24.67%|81.00%|33.46%|10.85/10.08|
|M3|train|10.55%|9.55%|65.84%|24.05%|66.30%|27.01%|9.60/8.75|
|M3|validation|8.67%|7.67%|64.45%|25.00%|65.00%|25.16%|9.19/8.72|

单样本推理耗时含白名单、序列化、编码及贪心生成，不含评价器。TF使用真实动作前缀，GRASP可利用前一步专家MOVE的实体编号，不能视为独立识别；首实体与TSR来自自回归。

## 分组任务成功率

|模型|划分|组|N|TSR|
|---|---|---|---:|---:|
|M2|train|single_subtask|759|22.79%|
|M2|train|compound|1241|5.96%|
|M2|train|pure_attribute|125|27.20%|
|M2|train|distance|1052|9.70%|
|M2|train|relative_spatial|417|9.83%|
|M2|train|container_state_reasoning|1253|7.50%|
|M2|validation|single_subtask|98|22.45%|
|M2|validation|compound|202|3.96%|
|M2|validation|pure_attribute|15|13.33%|
|M2|validation|distance|157|4.46%|
|M2|validation|relative_spatial|66|3.03%|
|M2|validation|container_state_reasoning|208|7.21%|
|M2-A|train|single_subtask|759|26.75%|
|M2-A|train|compound|1241|11.60%|
|M2-A|train|pure_attribute|125|32.80%|
|M2-A|train|distance|1052|14.83%|
|M2-A|train|relative_spatial|417|12.95%|
|M2-A|train|container_state_reasoning|1253|12.45%|
|M2-A|validation|single_subtask|98|23.47%|
|M2-A|validation|compound|202|7.43%|
|M2-A|validation|pure_attribute|15|26.67%|
|M2-A|validation|distance|157|7.64%|
|M2-A|validation|relative_spatial|66|4.55%|
|M2-A|validation|container_state_reasoning|208|8.65%|
|M3|train|single_subtask|759|20.03%|
|M3|train|compound|1241|4.75%|
|M3|train|pure_attribute|125|25.60%|
|M3|train|distance|1052|7.70%|
|M3|train|relative_spatial|417|6.71%|
|M3|train|container_state_reasoning|1253|5.83%|
|M3|validation|single_subtask|98|17.35%|
|M3|validation|compound|202|4.46%|
|M3|validation|pure_attribute|15|33.33%|
|M3|validation|distance|157|3.82%|
|M3|validation|relative_spatial|66|4.55%|
|M3|validation|container_state_reasoning|208|2.40%|

纯属性组排除所有position/reference/occupied条件和非属性模式；验证集该组只有15条，应避免过度解释。

## ID置换与编号偏好

M2 验证置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.21, 'equivariance_rate': 0.0033333333333333335, 'task_success_rate': 0.07333333333333333}`。

验证预测首实体频率：`{'object_4': 53, 'object_2': 93, 'object_1': 52, 'object_0': 32, 'object_3': 30, 'object_5': 18, 'container_1': 7, 'container_0': 15}`。

M2-A 验证置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.3233333333333333, 'equivariance_rate': 0.01, 'task_success_rate': 0.09333333333333334}`。

验证预测首实体频率：`{'object_0': 138, 'object_2': 2, 'object_1': 24, 'object_4': 59, 'object_3': 39, 'container_1': 10, 'object_5': 11, 'container_0': 14, 'container_2': 3}`。

M3 验证置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.03, 'equivariance_rate': 0.0, 'task_success_rate': 0.09333333333333334}`。

验证预测首实体频率：`{'object_0': 255, 'object_2': 4, 'object_1': 15, 'container_0': 26}`。

M3训练集置换：`{'samples': 2000, 'labels_semantically_verified': 2000, 'prediction_change_rate': 0.025, 'equivariance_rate': 0.0005, 'task_success_rate': 0.081}`。

ID在各类现有实体中循环置换，同步更新所有物理关系和专家动作；每条标签均由原语义评价器验证。置换一致率要求新预测等于旧预测的ID映射，变化率不代表正确率。M2/A置换指标沿用此前真实验证结果，未重复测试集评价。

## 结论与局限

M3验证TSR为8.67%（M2 10.00%），首实体准确率25.00%（M2 25.00%，A 24.67%）。

本次M3验证首实体准确率未高于M2，不能认为实体匹配问题已解决。首实体与任务成功率应分别判断；只有任务成功率增加不能证明实体绑定问题解决。ID置换和分组指标反映残余编号依赖、几何关系及复合动作难点；单次种子实验不证明统计显著性。

本次M3验证首实体预测object_0占255/300=85%，M2为32/300=10.67%，A为138/300=46%。M3验证ID置换一致率0%，输出变化率3%，置换后任务成功率9.33%。这表明当前选中checkpoint的编号偏好反而更集中，没有改善实体绑定；置换后小幅成功率波动不代表等变性。

统一早停协议下M3只训练16轮，不能据此断言所有实体编码方案无效，也无法排除训练动态与表示尺度影响。本阶段不延长预算、不调参；仅将这次固定方案作为真实负结果。

测试集曾用于Stage 3失败分析，本阶段只加载训练/验证集进行训练和评价；不声称获得未使用测试集上的泛化结论。未启动实验B、扩大数据或实现后续模型。

## 工程与复现

完整88项测试通过，包括新增6项实体编码测试；见outputs/m3/tests_final.txt。覆盖属性隔离、归一化、成员关系、ID映射、Padding、前反传、白名单与checkpoint推理。

核心新增models/entity_encoder.py；train.py、evaluate.py、Tokenizer/DataLoader按architecture配置复用。命令：`python -B train.py --config configs/m3.yaml --experiment all`，随后`python -B -m learning.diagnosis --checkpoint checkpoints/m3_best.pt --output outputs/m3`，绘图报告`python -B -m learning.entity_report`。训练每轮flush CSV和日志，M3原子更新progress.json、保存最佳权重；遇已有历史拒绝覆盖。本版不承诺优化器精确续训，中断时保留全部完成轮次和最佳模型。

## 失败案例

validation_00000: UNEXPECTED_GRASP；预测`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'EOS', 'entity_id': None}]`。

validation_00001: UNEXPECTED_GRASP；预测`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'EOS', 'entity_id': None}]`。

validation_00002: UNEXPECTED_GRASP；预测`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`。