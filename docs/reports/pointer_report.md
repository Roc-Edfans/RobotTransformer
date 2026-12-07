# Stage 4.2：实体指针 Transformer（M4）

## M3检查与研究边界

M3缩短了序列，但原16轮模型验证TSR为8.67%，首实体准确率25%，85%首预测为object_0，置换一致率0%。低成功率不等同编码错误。本阶段保留M3输入、ID Embedding、ID排序位置编码、成员向量和动作历史Embedding，仅替换输出头。没有双分支、归一化改造、ID增强、Pointer历史表示、动态反馈或FSM。

### 实测特征尺度

|验证特征|均值|标准差|平均L2范数|
|---|---:|---:|---:|
|language_raw|0.0192|1.0091|8.0479|
|entity_raw|0.0149|0.5657|3.4823|
|language_scaled|0.1534|8.0730|64.3835|
|entity_scaled|0.1190|4.5254|27.8586|
|language_pre_encoder|0.5776|8.0978|64.7361|
|entity_pre_encoder|0.4778|4.5174|28.4023|

raw表示Word Embedding或实体Linear投影之后；scaled表示乘√64；pre_encoder表示加PE后、eval关闭Dropout时的实际Encoder输入。统计覆盖完整2000训练与300验证，实体统计含地图/机器人/障碍。实体范数明显更低，这是现有投影的结构尺度差异，不是已经证实的编码错误。属性测试、模型输入hook及实体唯一ID映射检查未发现字段丢失/错位，因此本次不修改M3输入。

M3前16轮：训练Loss 1.8358→0.8501，验证Loss 1.3036→0.8548；最佳checkpoint第6轮。完整统计见outputs/m4/m3_feature_audit.json。

## Pointer数学与Mask

q_MOVE=W_MOVE h，q_GRASP=W_GRASP h，k_i=W_k e_i，s(t,i)=q_tᵀk_i/√64。e_i是共享Encoder输出中对应实体位置的向量。按实体ID将其收集到10个槽：object_0…5、container_0…3；槽位仅用于动作映射，没有每ID分类器。MOVE/GRASP查询独立，Key投影共享。

5类类型头产生log P(type)。MOVE在所有实际存在实体上log_softmax；GRASP仅在存在物体上log_softmax。log P(MOVE,i)=log P(MOVE)+log P(i|MOVE)，GRASP同理；RELEASE/RETURN/EOS直接使用类型概率。输出21维对数联合概率，PAD/BOS为−∞；采用NLLLoss(ignore_index=PAD)，非参数动作不含实体损失。贪心比较完整联合概率，而非先选类型。

不存在候选的参数类型被屏蔽，空候选分数在log_softmax前安全置零、之后屏蔽，剩余类型重新归一化。Mask只依赖存在性、object/container类型及Padding，不看颜色、形状、抓取可行性、距离、箱占用或任务目标。M3固定分类器没有这层存在性限制，因此同预算比较仍包含候选支持集差异；不能将全部提升单独归因于匹配公式。

Pointer不天然保证ID置换等变：输入ID、实体顺序PE、成员维度、历史动作ID仍可引入编号依赖。后续改进本次未加入。

## 独立基础首实体诊断

固定随机512条训练子集、30轮，最佳验证第21轮，耗时51.53秒；仅输入语言、初始状态、BOS。已核验训练/验证首动作均为MOVE，用该动作实体监督MOVE条件指针。无真实动作前缀、未来状态或目标解析输入。该任务不是机器人任务成功率，权重未用于正式初始化。

|范围|组|样本数|首实体准确率|
|---|---|---:|---:|
|subset|all|512|61.13%|
|subset|single_subtask|200|70.00%|
|subset|pure_attribute|25|84.00%|
|subset|distance|267|55.81%|
|train_full|all|2000|45.35%|
|train_full|single_subtask|759|55.07%|
|train_full|pure_attribute|125|80.00%|
|train_full|distance|1052|40.87%|
|validation|all|300|39.33%|
|validation|single_subtask|98|40.82%|
|validation|pure_attribute|15|80.00%|
|validation|distance|157|39.49%|

完整训练集指标包含512条实际拟合样本与其余未参与诊断训练样本，不等于全部2000条均用于该诊断训练。纯属性验证只有15条。

## 训练预算、参数与耗时

M4/overfit：90轮，最佳第90轮，参数202,725，墙钟58.72秒，训练计算30.06秒，最佳TSR 98.44%、EM 96.88%。

M4/baseline：50轮，最佳第46轮，参数202,725，墙钟406.30秒，训练计算282.29秒，最佳TSR 27.33%、EM 26.67%。

M3-50/baseline：50轮，最佳第38轮，参数191,285，墙钟255.67秒，训练计算182.87秒，最佳TSR 10.33%、EM 9.67%。

两组正式均随机初始化、2000训练/300验证，50轮×ceil(2000/32)=3150更新，前50轮禁止早停，整个过程中每2轮按TSR/EM/负验证Loss选最佳。没有继续到100轮。AdamW lr=0.001、weight_decay=0.0001、clip=1、seed=42、CPU线程4。M4先运行相同128样本过拟合，不复用其权重。原始M3-16和M2-A是不同预算参考，不当作严格同预算对照。

M4参数202,725，M3参数191,285，差值+11,440。共享Encoder/Decoder仍为d=64、4头、各2层、FFN128、dropout0.1。

![Curves](../../outputs/figures/pointer_training.png)

## 主要结果

|模型|划分|TSR|EM|首实体|TF MOVE|完整类型序列|推理均值/中位ms|
|---|---|---:|---:|---:|---:|---:|---:|
|M2|train|12.35%|11.70%|27.25%|35.47%|76.75%|9.99/9.12|
|M2|validation|10.00%|9.00%|25.00%|29.18%|76.67%|10.46/9.95|
|M2-A|train|17.35%|16.80%|32.15%|45.39%|83.75%|10.11/9.32|
|M2-A|validation|12.67%|12.00%|24.67%|33.46%|81.00%|10.85/10.08|
|M3-16|train|10.55%|9.55%|24.05%|27.01%|66.30%|9.60/8.75|
|M3-16|validation|8.67%|7.67%|25.00%|25.16%|65.00%|9.19/8.72|
|M3-50|train|15.00%|14.10%|29.65%|40.89%|85.45%|6.99/6.39|
|M3-50|validation|10.33%|9.67%|23.33%|31.70%|83.33%|7.03/6.47|
|M4-50|train|45.95%|45.00%|66.25%|68.23%|88.45%|8.59/7.77|
|M4-50|validation|27.33%|26.67%|48.33%|50.57%|85.33%|8.91/8.44|

### M3同存在性Mask评价对照

M3-16只在评价时加存在性/参数类型Mask：验证TSR 8.67%、EM 7.67%、首实体 25.00%。不重新训练，不使用动作可行性规则。

M3-50只在评价时加存在性/参数类型Mask：验证TSR 10.33%、EM 9.67%、首实体 23.33%。不重新训练，不使用动作可行性规则。

## Teacher-forced类型与条件目标

|模型|划分|动作Token数|类型准确率|实体动作数|给定真实类型的目标准确率|
|---|---|---:|---:|---:|---:|
|M2|train|10909|96.21%|7170|56.42%|
|M2|validation|1716|94.93%|1141|51.18%|
|M2-A|train|10909|98.19%|7170|63.29%|
|M2-A|validation|1716|96.56%|1141|54.08%|
|M3-16|train|10909|95.01%|7170|51.58%|
|M3-16|validation|1716|94.11%|1141|50.04%|
|M3-50|train|10909|98.41%|7170|59.96%|
|M3-50|validation|1716|97.61%|1141|53.20%|
|M4-50|train|10909|98.59%|7170|79.01%|
|M4-50|validation|1716|97.44%|1141|66.78%|

类型准确率分母为所有非PAD标签（含EOS），预测类型取完整动作概率按类型求和后的argmax。目标准确率分母为真实MOVE/GRASP标签数，假设真实类型已知，在该类型候选中选最大值；即便模型类型预测错误也计入。二者均使用真实专家历史，不是自回归目标准确率。TF MOVE列则要求完整MOVE实体Token正确。GRASP可能直接复制此前专家MOVE的ID。

## 分组成功率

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
|M3-16|train|single_subtask|759|20.03%|
|M3-16|train|compound|1241|4.75%|
|M3-16|train|pure_attribute|125|25.60%|
|M3-16|train|distance|1052|7.70%|
|M3-16|train|relative_spatial|417|6.71%|
|M3-16|train|container_state_reasoning|1253|5.83%|
|M3-16|validation|single_subtask|98|17.35%|
|M3-16|validation|compound|202|4.46%|
|M3-16|validation|pure_attribute|15|33.33%|
|M3-16|validation|distance|157|3.82%|
|M3-16|validation|relative_spatial|66|4.55%|
|M3-16|validation|container_state_reasoning|208|2.40%|
|M3-50|train|single_subtask|759|24.51%|
|M3-50|train|compound|1241|9.19%|
|M3-50|train|pure_attribute|125|29.60%|
|M3-50|train|distance|1052|12.93%|
|M3-50|train|relative_spatial|417|10.31%|
|M3-50|train|container_state_reasoning|1253|10.14%|
|M3-50|validation|single_subtask|98|17.35%|
|M3-50|validation|compound|202|6.93%|
|M3-50|validation|pure_attribute|15|26.67%|
|M3-50|validation|distance|157|5.73%|
|M3-50|validation|relative_spatial|66|3.03%|
|M3-50|validation|container_state_reasoning|208|5.77%|
|M4-50|train|single_subtask|759|71.15%|
|M4-50|train|compound|1241|30.54%|
|M4-50|train|pure_attribute|125|95.20%|
|M4-50|train|distance|1052|37.64%|
|M4-50|train|relative_spatial|417|25.18%|
|M4-50|train|container_state_reasoning|1253|38.87%|
|M4-50|validation|single_subtask|98|50.00%|
|M4-50|validation|compound|202|16.34%|
|M4-50|validation|pure_attribute|15|86.67%|
|M4-50|validation|distance|157|21.02%|
|M4-50|validation|relative_spatial|66|7.58%|
|M4-50|validation|container_state_reasoning|208|21.15%|

纯属性分组逐项排除坐标、状态和几何附加条件，不直接使用重叠reasoning_attribute。其他组可重叠。

## 编号偏好与置换

M2 验证首实体频率：`{'object_4': 53, 'object_2': 93, 'object_1': 52, 'object_0': 32, 'object_3': 30, 'object_5': 18, 'container_1': 7, 'container_0': 15}`；置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.21, 'equivariance_rate': 0.0033333333333333335, 'task_success_rate': 0.07333333333333333}`。

M2-A 验证首实体频率：`{'object_0': 138, 'object_2': 2, 'object_1': 24, 'object_4': 59, 'object_3': 39, 'container_1': 10, 'object_5': 11, 'container_0': 14, 'container_2': 3}`；置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.3233333333333333, 'equivariance_rate': 0.01, 'task_success_rate': 0.09333333333333334}`。

M3-16 验证首实体频率：`{'object_0': 255, 'object_2': 4, 'object_1': 15, 'container_0': 26}`；置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.03, 'equivariance_rate': 0.0, 'task_success_rate': 0.09333333333333334}`。

M3-50 验证首实体频率：`{'object_0': 191, 'object_2': 3, 'object_3': 5, 'object_5': 9, 'object_4': 48, 'container_1': 17, 'object_1': 20, 'container_2': 6, 'container_0': 1}`；置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.45, 'equivariance_rate': 0.013333333333333334, 'task_success_rate': 0.07333333333333333}`。

M4-50 验证首实体频率：`{'object_2': 54, 'object_3': 43, 'object_0': 67, 'object_4': 46, 'object_1': 50, 'object_5': 13, 'container_1': 11, 'container_0': 11, 'container_2': 4, 'container_3': 1}`；置换：`{'samples': 300, 'labels_semantically_verified': 300, 'prediction_change_rate': 0.96, 'equivariance_rate': 0.36333333333333334, 'task_success_rate': 0.2633333333333333}`。

置换同步修改所有实体ID及物理引用、标签，逐条验证任务语义；不是随机换环境后比较旧标签。变化率不等于准确率。M4/M3-50的训练集置换结果也保存在各自metrics.json。

## 匹配分数与案例

outputs/m4/pointer_examples.json保存12个验证环境在BOS时的类型与MOVE/GRASP条件概率，候选槽与上文ID对应；不存在候选概率为0。无需保存全部注意力矩阵。

validation_00000：Please place the nearest object into the empty yellow box, next move to the farthest blue box, after that move to the rightmost yellow object.；首标签`{'name': 'MOVE', 'entity_id': 'object_4'}`，预测Token 4；MOVE概率`[0.033, 0.225, 0.304, 0.037, 0.202, 0.0, 0.051, 0.123, 0.024, 0.0]`。

validation_00001：Please place the leftmost yellow sphere into the empty yellow box, next pick up the nearest sphere below the red cube, then please go to the closest object to the right of the closest sphere.；首标签`{'name': 'MOVE', 'entity_id': 'object_2'}`，预测Token 4；MOVE概率`[0.165, 0.197, 0.322, 0.164, 0.137, 0.0, 0.006, 0.005, 0.003, 0.0]`。

validation_00002：Please place the yellow object at (8, 4) into the empty blue box, next put the rightmost purple object into the empty green box, after that put the nearest purple sphere to the right of the yellow sphere into the empty yellow box.；首标签`{'name': 'MOVE', 'entity_id': 'object_2'}`，预测Token 5；MOVE概率`[0.41, 0.019, 0.119, 0.45, 0.0, 0.0, 0.001, 0.001, 0.0, 0.0]`。

## 结论与限制

同50轮预算：M3→M4验证任务成功率10.33%→27.33%，首实体准确率23.33%→48.33%；M4置换一致率36.33%，置换后成功率26.33%。

本次固定配置下，Pointer确实改善了实体选择：首实体提升25个百分点，任务成功率提升17个百分点。验证首预测object_0从M3-50的191/300（63.67%）降至M4的67/300（22.33%），更接近真实71/300（23.67%）；结合置换一致率提升，可认为极端编号偏好减弱，而非天然消除。M3评价时加相同存在性Mask指标不变，不能仅用排除不存在实体解释提升，但这不是完全隔离候选Mask训练影响的消融实验。

仍有明显局限：验证相对空间组仅5/66成功（7.58%），复合任务33/202（16.34%），变化后动态指代19/172（11.05%）；纯属性13/15（86.67%）虽较好但样本很少。置换一致率36.33%仍远低于100%，说明ID、PE和历史动作编号依赖未完全消除。单种子不能证明统计显著性。

本阶段只用训练/验证，未加载测试集调参。既有测试集已用于早期失败分析，不作为未触碰最终泛化证据。没有新增数据、双分支、ID增强、动态反馈或FSM。

## 保存与复现

新增models/pointer.py，公共train.py/evaluate.py通过配置复用。配置configs/m4.yaml与configs/m3_50.yaml。每轮CSV、最佳权重、progress.json及覆盖更新的last.pt（含模型、优化器、Torch RNG、DataLoader RNG、验证选择状态）保留；已有目录拒绝覆盖；使用train.py --experiment baseline --resume恢复模型、优化器和Torch/DataLoader随机状态，配置必须相同。M4在第25轮中断后恢复，第26轮接续；模拟中断测试证明最终参数逐项一致。报告耗时为已记录中断前轮次与恢复后运行之和，排除会话等待，不冒充不间断总墙钟。诊断、过拟合与正式初始化相互独立。92项既有测试及新增1项精确恢复测试通过（含4项Pointer测试），详见outputs/m4/tests.txt与resume_tests.txt。