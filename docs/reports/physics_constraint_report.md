# Stage 7 物理状态约束解码 M7

**M7 验证 TSR 为 38.33%（115/300），相对原始 Greedy 变化 +0.33 个百分点。**

## 解码与评价口径

两组使用同一个 M5-B D5000 第 42 轮 checkpoint、原 300 条验证数据与同一环境执行规则。每条指令的 Encoder memory 编码一次，Decoder 按自身已执行历史逐步预测动作及实体的联合分数。

M7 将每个有有限模型分数的联合动作交给执行器，在当前环境的独立深拷贝上试执行。失败项置为 `-∞`，对剩余联合分数取 argmax。选择后在当前仿真环境执行，并逐步核对试执行结果与实际执行一致。同一个 MOVE 类型下可以有可达、不可达、持物冲突等不同候选。合法性仅来自执行器，允许访问已满容器与持物后 EOS。

两组均在 EOS、首次物理执行失败、无可用动作或最多 32 步时停止。无候选时记录 `NO_AVAILABLE_ACTION` 及具体原因，物理失败的尝试动作计入预测及非法率分母。独立语义评价、任务标签和专家动作只用于生成结束后的评分与样例说明。

与历史 M5-B 原始 Greedy 对比，300/300 条的动作前缀和成败逐条一致。历史文件可包含物理失败后的未执行后缀，本报告的 EM 与完整动作类型序列均按共同终止规则计算。

## 验证指标

| 指标 | 原始 Greedy | M7 |
| --- | --- | --- |
| TSR | 38.00% | 38.33% |
| EM | 37.00% | 37.33% |
| 首实体 | 66.00% | 66.00% |
| 完整动作类型序列 | 87.33% | 87.67% |
| 完成子任务比例 | 46.48% | 46.64% |
| 非法动作率 | 1.06% | 0.00% |
| 非法序列比例 | 6.00% | 0.00% |
| 成功任务 | 114/300 | 115/300 |
| 非法动作/实际尝试 | 18/1692 | 0/1693 |
| 完整推理均值/中位数 ms | 8.39/8.21 | 24.63/23.32 |

CPU 单样本计时包含输入编码、Decoder、物理 Mask 检查与真实执行，排除事后语义评分与复放。两组各预热一次，逐样本交替先后顺序。

### 推理终止原因

| 推理终止 | 原始 Greedy | M7 |
| --- | --- | --- |
| EOS | 282 | 300 |
| PHYSICAL_FAILURE | 18 | 0 |
| STEP_LIMIT | 0 | 0 |
| NO_AVAILABLE_ACTION | 0 | 0 |

### 任务分组

分组沿用冻结验证集定义，同一样本可归入多个语义组。

| 组别 | 样本数 | Greedy 成功/TSR | M7 成功/TSR | 转成功 | 转失败 |
| --- | --- | --- | --- | --- | --- |
| 单子任务 | 98 | 61 (62.24%) | 61 (62.24%) | 0 | 0 |
| 两个子任务 | 108 | 38 (35.19%) | 39 (36.11%) | 1 | 0 |
| 三个子任务 | 94 | 15 (15.96%) | 15 (15.96%) | 0 | 0 |
| 复合任务 | 202 | 53 (26.24%) | 54 (26.73%) | 1 | 0 |
| 纯属性指代 | 15 | 15 (100.00%) | 15 (100.00%) | 0 | 0 |
| 距离关系 | 157 | 51 (32.48%) | 51 (32.48%) | 0 | 0 |
| 相对空间关系 | 66 | 11 (16.67%) | 12 (18.18%) | 1 | 0 |
| 容器状态 | 208 | 65 (31.25%) | 65 (31.25%) | 0 | 0 |
| 动态指代 | 172 | 36 (20.93%) | 37 (21.51%) | 1 | 0 |

## Mask 触发与逐样本变化

18/300 条样本的原始最高分动作被屏蔽，合计 18 步。共检查 25,676 个有限分数联合候选，其中 9,053 个物理不可执行；有 300 条样本至少过滤过一个候选。

| 原最高分动作被屏蔽的执行器原因 | 次数 |
| --- | --- |
| CONTAINER_FULL | 17 |
| TARGET_IS_HELD | 1 |

预测完整动作序列变化 18 条，失败转成功 1 条，成功转失败 0 条。变化后 M7 仍失败 17 条，其中 17 条为两组均失败。

这些样本的屏蔽原因为 `CONTAINER_FULL` 17 次，改选为 `EOS` 17 次。独立语义评价记录到 `UNEXPECTED_GRASP` 11 条、`UNEXPECTED_RELEASE` 5 条、`PREMATURE_EOS` 1 条。

### 代表案例

- 失败转成功 `validation_00109`。Please grab the yellow object, finally go to the closest object to the left of the yellow cube. Greedy 为 `ILLEGAL_TARGET_IS_HELD`，M7 为 `OK`。 第 3 步排除 `MOVE_object_0`（`TARGET_IS_HELD`），选 `MOVE_object_1`。
  Greedy `MOVE(object_0) → GRASP(object_0) → MOVE(object_0)`；M7 `MOVE(object_0) → GRASP(object_0) → MOVE(object_1) → EOS`。
- 动作改变且两组均失败 `validation_00017`。Put the topmost cube into the nearest empty box, next please place the rightmost blue object into the nearest empty box. Greedy 为 `UNEXPECTED_GRASP`，M7 为 `UNEXPECTED_GRASP`。 第 8 步排除 `RELEASE`（`CONTAINER_FULL`），选 `EOS`。
  Greedy `MOVE(object_0) → GRASP(object_0) → MOVE(container_2) → RELEASE → MOVE(object_4) → GRASP(object_4) → MOVE(container_2) → RELEASE`；M7 `MOVE(object_0) → GRASP(object_0) → MOVE(container_2) → RELEASE → MOVE(object_4) → GRASP(object_4) → MOVE(container_2) → EOS`。

M7 的主要剩余任务失败为 `UNEXPECTED_GRASP` 122 条、`PREMATURE_EOS` 45 条、`UNEXPECTED_RELEASE` 18 条。物理约束保留了可执行但语义上错误的选择。

## 工程核验与结果

已核对 20 个 M6 历史文件和共享基线的哈希。M6 专项诊断、训练后权重和已替换为第 10 轮有效对照的图表继续保留。新测试覆盖持物、抓取距离、满容器访问和释放、不可达 MOVE/RETURN、无候选及物理停止。

M7 将非法序列从 18 条降至 0 条。成功任务净变化 +1 条，依据验证结果采用表格呈现。此次评价在冻结验证集结束。

[机器可读指标](../../outputs/m7/metrics.json) · [逐样本配对变化](../../outputs/m7/paired_changes.json) · [验证案例](../../outputs/m7/cases.json) · [测试记录](../../outputs/m7/tests.txt)

[Greedy 预测](../../outputs/m7/greedy_validation_predictions.jsonl) · [M7 预测及 Mask 事件](../../outputs/m7/m7_validation_predictions.jsonl)
