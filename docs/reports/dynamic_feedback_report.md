# Stage 6 动态状态反馈 M6

M6 第 0 轮闭环 TSR 为 **38.00%**。 M5-B D5000 为 38.00%，同权重固定初始输入为 38.00%。

## 结构、时序和隔离检查

M6 用 M5-B D5000 第 42 轮权重初始化。初始观察和当前观察共用实体编码器，经实体 ID、实体类型和固定障碍坐标对齐。在原输入缩放和位置编码前应用 `E_dynamic = E_0 + W_delta(E_t - E_0)`，新增线性层的权重与偏置均置零。语言表示保持原样，Pointer 使用双向交叉注意力后的实体表示。

训练位置 t 读取原数据的动作前观察，Decoder 输入为 `BOS, a_0, …, a_(t-1)`，因果和 padding Mask 沿用原实现。损失仅监督 `a_t`，含 EOS。每轮覆盖全部 5,000 条轨迹，按种子、轨迹索引及轮次循环抽取，单轨迹在每次循环内无放回排列。验证 Teacher Forcing 覆盖全部真实位置。

推理从冻结指令及初始场景开始，执行模型自己的预测，随后读取仿真观察并更新动作历史。达到 EOS、首次物理失败或 32 步时终止。任务评价器在生成后独立判定结果，按子任务开始时冻结源物体和目标容器。固定反馈消融始终使用 S0，执行动作和终止条件相同。

零初始化在 300 条验证轨迹首步和 1,716 个监督位置上逐元素复现静态模型 logits。另核对了实体对齐、物体归属与占用变化、执行历史、时序隔离和断点前后参数一致性。 [前置测试](../../outputs/m6/preflight_tests.txt)

## 实际训练预算

训练使用 AdamW、学习率 0.0003、batch size 32、权重衰减 0.0001、裁剪 1.0、种子 42 和 CPU 4/1 线程。实际完成 10 轮、1,570 次优化器更新，优化耗时 133.09 秒，含验证与保存的总墙钟 188.99 秒。采用 TSR、EM、负验证 NLL 的字典序，第 0 轮作为选优候选，验证间隔 2 轮，最多 20 轮，连续 5 次未改善时早停。实际停止原因为 `early_stopping`。

第 0 轮 TSR 38.00%，EM 37.00%，TF Token 82.17%。微调后最高 TSR 为第 6 轮的 35.33%，EM 为 35.00%。采样覆盖 27,075/27,402 个合法监督位置。

| 动作类别 | 监督次数 |
| --- | --- |
| MOVE | 22,971 |
| GRASP | 9,284 |
| RELEASE | 5,014 |
| RETURN | 1,388 |
| EOS | 11,343 |

[逐轮训练、验证与采样 CSV](../../outputs/m6/history.csv) · [第 0 轮权重](../../outputs/m6/epoch0.pt) · [第 0 轮评价](../../outputs/m6/epoch0_metrics.json)

## 验证结果和同权重消融

M5-B 与 M6 的比较包含结构和额外微调。真实反馈与固定初始输入使用同一份 M6 最佳权重，考查推理阶段状态反馈的贡献。完整任务延迟为单样本 CPU 墙钟，包含输入编码、预测与物理执行，排除独立语义评分。静态基线只复测本项耗时，并核对原有预测。

| 权重与输入 | TSR | EM | 首实体 | TF Token | TF MOVE | TF GRASP | 动作类型序列 | 完成子任务 | 非法动作 | ID 一致 | 置换 TSR | 参数 | 任务耗时均值/中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M5-B D5000 | 38.00% | 37.00% | 66.00% | 82.17% | 64.03% | 97.69% | 87.33% | 46.48% | 1.06% | 45.33% | 34.33% | 236,261 | 10.31/10.05 |
| M6 feedback | 38.00% | 37.00% | 66.00% | 82.17% | 64.03% | 97.69% | 87.33% | 46.48% | 1.06% | 45.33% | 34.33% | 240,421 | 20.21/19.00 |
| M6 fixed input | 38.00% | 37.00% | 66.00% | 82.17% | 64.03% | 97.69% | 87.33% | 46.48% | 1.06% | 45.33% | 34.33% | 240,421 | 9.93/9.51 |

动作类型序列按首次物理失败截断。M5-B 原始贪心序列的该指标为 92.67%；该序列可包含首次物理失败后的未执行后缀，截断后才与 M6 闭环记录口径一致。

M6 闭环相对静态基线变化 +0.00 个百分点，新增成功 0 条，转为失败 0 条。同权重实时反馈相对固定输入变化 +0.00 个百分点，新增成功 0 条，转为失败 0 条。

选中的第 0 轮权重保留零初始化的状态投影，因此实时与固定输入给出相同预测。这个消融验证了初始旁路行为，对已学到的反馈贡献仍缺少证据。

| 验证分组 | M5-B D5000 | M6 feedback | M6 fixed input | 实时相对固定 新增成功/转失败 |
| --- | --- | --- | --- | --- |
| 单子任务 | 61/98 (62.24%) | 61/98 (62.24%) | 61/98 (62.24%) | 0/0 |
| 两个子任务 | 38/108 (35.19%) | 38/108 (35.19%) | 38/108 (35.19%) | 0/0 |
| 三个子任务 | 15/94 (15.96%) | 15/94 (15.96%) | 15/94 (15.96%) | 0/0 |
| 复合任务 | 53/202 (26.24%) | 53/202 (26.24%) | 53/202 (26.24%) | 0/0 |
| 动态指代 | 36/172 (20.93%) | 36/172 (20.93%) | 36/172 (20.93%) | 0/0 |
| 距离关系 | 51/157 (32.48%) | 51/157 (32.48%) | 51/157 (32.48%) | 0/0 |
| 相对空间关系 | 11/66 (16.67%) | 11/66 (16.67%) | 11/66 (16.67%) | 0/0 |
| 容器状态 | 65/208 (31.25%) | 65/208 (31.25%) | 65/208 (31.25%) | 0/0 |

复合任务成功率依次为 静态基线 26.24%、实时反馈 26.24%、固定输入 26.24%。
动态指代成功率依次为 静态基线 20.93%、实时反馈 20.93%、固定输入 20.93%。

## 闭环案例与失败原因

- 成功 `validation_00028`。Put the bottommost green object into the nearest empty box, next please grab the blue cube, after that please move to the rightmost purple box. 执行结果为 `OK`，完成 3/3 个子任务。 原标签 `MOVE(object_1) → GRASP(object_1) → MOVE(container_2) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_2) → EOS`，实时反馈 `MOVE(object_1) → GRASP(object_1) → MOVE(container_2) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_2) → EOS`，固定输入 `MOVE(object_1) → GRASP(object_1) → MOVE(container_2) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_2) → EOS`。 状态变化包括 GRASP 后位置 (1, 4)，持物 object_1、RELEASE 后位置 (4, 7)，持物 空、GRASP 后位置 (3, 7)，持物 object_3。
- 失败 `validation_00002`。Please place the yellow object at (8, 4) into the empty blue box, next put the rightmost purple object into the empty green box, after that put the nearest purple sphere to the right of the yellow sphere into the empty yellow box. 执行结果为 `UNEXPECTED_GRASP`，完成 2/3 个子任务。 原标签 `MOVE(object_2) → GRASP(object_2) → MOVE(container_2) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_1) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_0) → RELEASE → EOS`，实时反馈 `MOVE(object_2) → GRASP(object_2) → MOVE(container_2) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_1) → RELEASE → MOVE(object_0) → GRASP(object_0) → MOVE(container_1) → RELEASE`，固定输入 `MOVE(object_2) → GRASP(object_2) → MOVE(container_2) → RELEASE → MOVE(object_3) → GRASP(object_3) → MOVE(container_1) → RELEASE → MOVE(object_0) → GRASP(object_0) → MOVE(container_1) → RELEASE`。 状态变化包括 GRASP 后位置 (7, 4)，持物 object_2、RELEASE 后位置 (2, 2)，持物 空、GRASP 后位置 (5, 3)，持物 object_3、RELEASE 后位置 (6, 1)，持物 空、GRASP 后位置 (5, 3)，持物 object_0。

实时反馈失败样本中常见执行结果为 `UNEXPECTED_GRASP` 122 条、`PREMATURE_EOS` 44 条、`UNEXPECTED_RELEASE` 18 条、`ILLEGAL_TARGET_IS_HELD` 1 条。报告里的执行原因是仿真和语义评分所观察到的结果。

## 当前推荐与产物

按固定验证集 TSR 推荐保留 M5-B D5000 作为主模型。M6 权重和真实反馈消融结果可用于复核。

历史和冻结文件共核查 269 项。公共模型代码中的功能注册与输入特征拆分已记录，原模型权重、数据和历史评价保持原哈希。 保留最新恢复权重、初始权重和最佳权重。自动保存与绘图所用临时文件在提交后替换到正式路径。 [保全记录](../../outputs/m6/preservation.json) · [清理记录](../../outputs/m6/cleanup.json)

[机器可读评价](../../outputs/m6/metrics.json) · [真实闭环预测](../../outputs/m6/validation_live_predictions.jsonl) · [固定输入预测](../../outputs/m6/validation_fixed_predictions.jsonl) · [执行轨迹](../../outputs/m6/cases.json) · [最佳权重](../../checkpoints/m6_best.pt)

- [闭环搬运轨迹 PNG](../../outputs/m6/figures/closed_loop_trace.png) · [PDF](../../outputs/m6/figures/closed_loop_trace.pdf)

两张对比图已替换为第 10 轮同权重消融及配对变化，数据与图表见 [训练后权重专项核查](m6_diagnosis.md)。本报告保留原第 0 轮结果。
