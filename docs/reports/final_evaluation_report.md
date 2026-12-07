# Stage 8：最终独立测试与泛化评价

日期：2026-12-04。固定既有权重，仅运行五组方案，共 4500 条正式任务推理；未训练、未调参、未根据结果筛选数据。

## 1. 最终评价方案

方案与权重 SHA256、完整 checkpoint 配置、代码摘要见 [protocol.json](../../outputs/final_evaluation/protocol.json)。测试冻结证据见 [freeze.json](../../data/final_test/freeze.json)。

| 方案 | 训练量 | 参数量 | 最佳轮 | 解码 |
| --- | --- | --- | --- | --- |
| M2-50 | 2000 | 177237 | 50 | 原始 Greedy |
| M5-B D2000 | 2000 | 236261 | 48 | 原始 Greedy |
| M5-B D5000 | 5000 | 236261 | 42 | 原始 Greedy |
| M7 D5000 | 5000 | 236261 | 42 | M7 物理约束 |
| M5-B D10000 | 10000 | 236261 | 38 | 原始 Greedy |

所有方案使用 CPU、4 个计算线程/1 个 interop 线程、batch=1、32 步上限和同一执行器。Encoder 仅编码初态和语言；Decoder 仅使用自身动作前缀。M7 试执行候选物理动作，不读取任务、目标答案或评价器。EOS、首次物理失败、无候选、32 步任一条件终止。序列指标保留失败尝试本身，但剔除其后的未执行动作。评分在预测结束后独立进行。

耗时包含输入编码、完整自回归和实时物理执行（M7 含候选物理检查），不含专家/语义评分；各模型仅用历史验证样本预热一次。固定模型顺序运行，墙钟耗时受系统负载影响，不能当作硬件无关基准。参数量是整数计数；中位耗时没有自然分子/分母，记录观测数；其余率的分子/分母均在机器文件中明确保存。

## 2. 测试集构建与独立性核查

复用 V3 生成器、语言模板、专家规划器和完整审计函数。随机种子为 20261204，七类环境种子从 100000000 起按百万间隔分配。每场景两个样本，拒绝仅依赖专家可执行性与原生成规则，发生在任何模型运行前。ID 300，其余各 100，共 900；反事实 position/color/occupancy/language 为 15/10/10/15 对。

全部 900 新样本通过种子复现、专家动作回放、独立语义评分、语言反解析、模板重渲染和动作前状态核查。复用审计同时核查 D2000 的 2000 条参考数据，因此 data_audit.json 的 replay_total 为 2900。

与 D2000、D5000、D10000、验证集及全部历史测试逐文件比较，场景哈希、输入哈希、scene_group_id、sample_id 和环境种子交集全部为零。Language 的 postposed 模板与三个训练集和验证集无模板 ID 重合；Composition 的留出定义为 (PICK_AND_PLACE, relative_left) 与 (GRASP, farthest)，不是整条任意任务序列的新颖性。构成该组合的单项原语已出现在训练中。

Language 与 Composition 的留出规则及模板曾用于历史诊断测试，故这是全新样本的独立最终评价，不能称为开发者从未见过的分布或全新语言模板体系。Layout 沿用 separated，对照为 uniform/clustered；Obstacle 沿用 0.30 密度，对照为 0.15。完整分布、配对核查和重合明细见 [data_audit.json](../../outputs/final_evaluation/data_audit.json) 与 [independence.json](../../outputs/final_evaluation/independence.json)。

## 3. 各模型完整结果

以下分别报告各分布，不构造难度混合的唯一总体 TSR。完整数值及全部实际分子、分母见 [metrics.csv](../../outputs/final_evaluation/metrics.csv) 和 [metrics.json](../../outputs/final_evaluation/metrics.json)。

### M2-50

| 测试 | TSR | EM | 首实体 | 动作类型序列 | 子任务完成 | 非法动作 | 非法序列 | 均值/中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 7.33% | 6.33% | 23.00% | 56.67% | 10.99% | 4.64% | 23.67% | 9.01 / 8.16 |
| language | 9.00% | 8.00% | 27.00% | 65.00% | 14.72% | 1.68% | 10.00% | 10.12 / 8.84 |
| composition | 11.00% | 11.00% | 27.00% | 73.00% | 11.83% | 3.72% | 19.00% | 8.61 / 7.68 |
| length | 0.00% | 0.00% | 18.00% | 3.00% | 4.45% | 3.30% | 23.00% | 11.57 / 11.02 |
| obstacle | 9.00% | 9.00% | 20.00% | 67.00% | 9.09% | 2.16% | 11.00% | 9.01 / 8.48 |
| layout | 7.00% | 6.00% | 13.00% | 68.00% | 7.58% | 1.88% | 10.00% | 9.09 / 7.96 |
| counterfactual | 14.00% | 14.00% | 25.00% | 90.00% | 14.00% | 2.67% | 10.00% | 6.77 / 6.86 |

### M5-B D2000

| 测试 | TSR | EM | 首实体 | 动作类型序列 | 子任务完成 | 非法动作 | 非法序列 | 均值/中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 23.00% | 21.67% | 48.67% | 78.00% | 30.53% | 1.56% | 8.67% | 11.25 / 10.63 |
| language | 26.00% | 26.00% | 53.00% | 78.00% | 34.01% | 2.01% | 12.00% | 11.66 / 10.61 |
| composition | 28.00% | 27.00% | 45.00% | 78.00% | 27.96% | 1.68% | 9.00% | 10.80 / 10.00 |
| length | 1.00% | 0.00% | 41.00% | 4.00% | 12.69% | 1.18% | 9.00% | 14.46 / 14.03 |
| obstacle | 23.00% | 23.00% | 50.00% | 81.00% | 33.97% | 1.72% | 9.00% | 11.00 / 9.80 |
| layout | 30.00% | 27.00% | 46.00% | 83.00% | 33.33% | 1.08% | 6.00% | 11.17 / 10.06 |
| counterfactual | 47.00% | 45.00% | 57.00% | 100.00% | 47.00% | 0.00% | 0.00% | 8.29 / 8.78 |

### M5-B D5000

| 测试 | TSR | EM | 首实体 | 动作类型序列 | 子任务完成 | 非法动作 | 非法序列 | 均值/中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 34.00% | 32.33% | 61.00% | 85.67% | 43.30% | 1.07% | 6.00% | 11.28 / 10.60 |
| language | 34.00% | 30.00% | 60.00% | 78.00% | 41.12% | 1.74% | 10.00% | 11.57 / 10.90 |
| composition | 29.00% | 29.00% | 52.00% | 87.00% | 31.18% | 0.93% | 5.00% | 10.69 / 9.98 |
| length | 0.00% | 0.00% | 69.00% | 2.00% | 22.49% | 1.37% | 10.00% | 14.12 / 13.66 |
| obstacle | 36.00% | 34.00% | 64.00% | 88.00% | 46.41% | 0.19% | 1.00% | 11.06 / 10.61 |
| layout | 34.00% | 32.00% | 56.00% | 92.00% | 40.91% | 0.54% | 3.00% | 11.09 / 10.37 |
| counterfactual | 46.00% | 46.00% | 58.00% | 100.00% | 46.00% | 0.00% | 0.00% | 8.19 / 8.81 |

### M5-B D10000

| 测试 | TSR | EM | 首实体 | 动作类型序列 | 子任务完成 | 非法动作 | 非法序列 | 均值/中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 31.67% | 30.67% | 59.33% | 94.00% | 40.39% | 0.83% | 4.67% | 10.97 / 10.49 |
| language | 43.00% | 43.00% | 62.00% | 95.00% | 45.69% | 0.87% | 5.00% | 11.60 / 11.01 |
| composition | 33.00% | 33.00% | 55.00% | 88.00% | 33.33% | 1.88% | 10.00% | 10.91 / 10.09 |
| length | 1.00% | 0.00% | 71.00% | 0.00% | 23.83% | 1.77% | 13.00% | 14.33 / 14.42 |
| obstacle | 30.00% | 30.00% | 60.00% | 94.00% | 40.19% | 0.77% | 4.00% | 10.75 / 10.22 |
| layout | 37.00% | 37.00% | 64.00% | 96.00% | 43.94% | 0.36% | 2.00% | 10.89 / 10.12 |
| counterfactual | 55.00% | 53.00% | 62.00% | 100.00% | 55.00% | 0.00% | 0.00% | 8.07 / 8.65 |

### M7 D5000

| 测试 | TSR | EM | 首实体 | 动作类型序列 | 子任务完成 | 非法动作 | 非法序列 | 均值/中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 34.00% | 32.33% | 61.00% | 86.33% | 43.30% | 0.00% | 0.00% | 31.67 / 29.43 |
| language | 34.00% | 30.00% | 60.00% | 78.00% | 41.12% | 0.00% | 0.00% | 32.72 / 31.05 |
| composition | 29.00% | 29.00% | 52.00% | 88.00% | 31.18% | 0.00% | 0.00% | 30.16 / 27.31 |
| length | 0.00% | 0.00% | 69.00% | 2.00% | 22.72% | 0.00% | 0.00% | 42.00 / 41.91 |
| obstacle | 36.00% | 34.00% | 64.00% | 88.00% | 46.41% | 0.00% | 0.00% | 34.39 / 30.80 |
| layout | 34.00% | 32.00% | 56.00% | 92.00% | 40.91% | 0.00% | 0.00% | 33.01 / 28.09 |
| counterfactual | 46.00% | 46.00% | 58.00% | 100.00% | 46.00% | 0.00% | 0.00% | 22.71 / 23.67 |

## 4. 泛化与任务分组

![Generalization](../../outputs/final_evaluation/figures/generalization.png)

![Task length](../../outputs/final_evaluation/figures/task_length.png)

长度图分别展示 ID 的 1–3 子任务和 Length 的 4–5 子任务，不跨分布连线；每个长度标注实际样本数。M7 与 D5000 曲线数值完全重合，以虚线区分。长度、操作构成、指代及场景分布同时变化，不能把两侧差异仅归因于长度。Language/Composition 等与 ID 是不同样本，差异也是有限样本下的描述性比较。

M7 在 ID、Language、Composition、Obstacle、Layout 的 TSR 为 34%、34%、29%、36%、34%。本次没有观察到语言模板、障碍或布局类别相对 ID 的一致下降；不能因此推断环境变化无影响。Composition 略低，长时序则降至 0/100；五个方案在 Length 均仅为 0–1%。ID 内 M7 的 1/2/3 子任务成功分别为 46/86、37/109、19/105，复杂度增加时明显下降。

最终方案 M7 分组如下，分组可重叠；空分组记为 0/0，而非 0%：

| 测试 | 纯属性 | 距离 | 相对空间 | 容器状态 | 动态指代 |
| --- | --- | --- | --- | --- | --- |
| id | 13/13 | 42/157 | 15/69 | 49/186 | 43/189 |
| language | 4/4 | 14/58 | 4/23 | 18/64 | 8/55 |
| composition | 0/0 | 25/87 | 8/53 | 9/51 | 6/47 |
| length | 0/1 | 0/74 | 0/40 | 0/84 | 0/97 |
| obstacle | 7/7 | 17/62 | 7/22 | 16/53 | 14/60 |
| layout | 8/8 | 13/46 | 4/24 | 21/61 | 9/55 |
| counterfactual | 14/14 | 28/82 | 0/0 | 25/58 | 0/0 |

完整逐模型、逐分布、逐子任务长度的分组指标见 [group_metrics.csv](../../outputs/final_evaluation/group_metrics.csv)。

M7 的 ID 纯属性组为 13/13，但样本很少；距离 42/157、相对空间 15/69、容器状态 49/186、动态指代 43/189，表明主要困难仍集中于关系解析与状态变化。各组重叠且长度构成不同，不据此估计某个推理因素的独立因果效应。

反事实“语义正确变化”要求两侧独立任务均成功且预测不同，不能用变化率代替正确率。另保留专家动作差异完全匹配的保守指标，以及将预测交换到另一侧后的评分结果；这些是预测后分析，未用于解码。

| 方案 | 单样本 TSR | 两侧均成功 | 预测变化 | 语义正确变化 | 专家动作差异匹配 |
| --- | --- | --- | --- | --- | --- |
| M2-50 | 14/100 | 0/50 | 7/50 | 0/50 | 2/50 |
| M5-B D2000 | 47/100 | 14/50 | 20/50 | 13/50 | 14/50 |
| M5-B D5000 | 46/100 | 13/50 | 22/50 | 13/50 | 14/50 |
| M5-B D10000 | 55/100 | 16/50 | 17/50 | 15/50 | 15/50 |
| M7 D5000 | 46/100 | 13/50 | 22/50 | 13/50 | 14/50 |

M7 有 22/50 对预测发生变化，但只有 13/50 对满足两侧语义成功且变化，不能把 44% 变化率称为理解正确率。“专家动作差异匹配”只比较两序列之间的差异，可能伴随两边共有的错误，不能作为成功判据。该操作性语义标准也不证明模型内部具备因果推理能力。

## 5. 结构与数据规模

M2-50 与 M5-B D2000 使用相同 2000 条训练数据、50 轮训练预算；最终 ID 差异及配对统计见下节。历史验证 M3-50 为 10.33%，M4-A 为 9.67%，M4-B 为 27.33%，M5-A 为 27.67%，M5-B 为 31.33%。实体编码或词序列 Pointer 单独没有显示同等提升；实体编码与 Pointer 联合后提升较明显，双向融合在该设置下进一步提高验证 TSR。这些是单次训练的关联证据，不能把组合效应完全拆为各模块独立因果贡献。

数据规模比较使用相同结构及词表，D5000 与 D10000 分别保留父训练集。训练历史中的优化器更新次数、耗时与原验证结果见第 9 节；同样 50 轮不意味着相同更新预算，不能把性能变化全部归因于样本量。D10000 不追加 M7 评价，训练集完整评价仍缺失。

同预算结构对照中，ID 从 M2-50 的 22/300 提高到 M5-B D2000 的 69/300（+15.67 个百分点）。D2000→D5000 从 23% 提高到 34%（+11 个百分点）；D5000→D10000 降至 31.67%（−2.33 个百分点，配对 p=0.443），没有证据表明扩大至 D10000 能继续改善 ID。D10000 在 Language、Composition、Layout、Counterfactual 分别为 43%、33%、37%、55%，收益随分布变化，不是全面退化或全面改善。

原验证 D2000→D5000→D10000 为 31.33%→38%→40%，增益从 6.67 降至 2 个百分点；训练 wall 约 323→822→1088 秒。D5000 和 D10000 的实际记录更新次数为 7850 和 15650，几乎翻倍，而本次 ID 未相应提升。较早 D2000 日志未记录累计 optimizer_steps，机器汇总保留 null，不伪装成实测值。

## 6. 物理约束与计算成本

Greedy D5000 与 M7 共用同一 checkpoint、样本与截断口径。下表比较成功样本数、非法序列数及完整任务平均耗时：

| 测试 | Greedy 成功 | M7 成功 | Greedy 非法序列 | M7 非法序列 | Greedy ms | M7 ms |
| --- | --- | --- | --- | --- | --- | --- |
| id | 102 | 102 | 18 | 0 | 11.28 | 31.67 |
| language | 34 | 34 | 10 | 0 | 11.57 | 32.72 |
| composition | 29 | 29 | 5 | 0 | 10.69 | 30.16 |
| length | 0 | 0 | 10 | 0 | 14.12 | 42.00 |
| obstacle | 36 | 36 | 1 | 0 | 11.06 | 34.39 |
| layout | 34 | 34 | 3 | 0 | 11.09 | 33.01 |
| counterfactual | 46 | 46 | 0 | 0 | 8.19 | 22.71 |

物理合法不等于任务正确：可执行的错误对象抓取、错误容器放置和提前 EOS 仍可失败。M7 只屏蔽不可执行候选，无语义完成检查，也不保证 TSR 必然上升。

本批数据中 M7 消除了七类测试共 47 条物理非法序列，且每类 TSR 都与同权重 Greedy 一致。ID 非法序列由 18/300 降为 0/300，平均耗时由 11.28 ms 增至 31.67 ms（约 2.81 倍）。因此本次证据支持物理可靠性的改善，但不支持任务成功率增益。

## 7. 置信区间与配对统计

| 方案 | ID 成功 | Wilson 95% CI |
| --- | --- | --- |
| M2-50 | 22/300 | [4.89%, 10.85%] |
| M5-B D2000 | 69/300 | [18.60%, 28.09%] |
| M5-B D5000 | 102/300 | [28.87%, 39.53%] |
| M5-B D10000 | 95/300 | [26.66%, 37.13%] |
| M7 D5000 | 102/300 | [28.87%, 39.53%] |

| 比较（左→右） | 失败→成功 | 成功→失败 | 均成功 | 均失败 | 精确 McNemar p |
| --- | --- | --- | --- | --- | --- |
| M2-50 -> M5-B D2000 | 55 | 8 | 14 | 223 | 9.76167e-10 |
| M5-B D2000 -> M5-B D5000 | 42 | 9 | 60 | 189 | 3.38883e-06 |
| M5-B D5000 -> M5-B D10000 | 27 | 34 | 68 | 171 | 0.442626 |
| M5-B D5000 -> M7 D5000 | 0 | 0 | 102 | 198 | 1 |

检验基于 ID 逐样本配对，双侧精确二项 McNemar，四次检验报告未校正 p 值，不进行多随机种子训练。Wilson 区间采用样本级 Bernoulli 口径；同场景两个样本存在相关性，区间可能低估场景聚类不确定性，McNemar 的独立配对假设也受此限制。固定权重、有限测试样本的区间和检验不能替代多随机种子训练实验。

## 8. 失败原因与代表案例

![Failure reasons](../../outputs/final_evaluation/figures/failure_reasons.png)

图中采用独立评价器首个停止原因，互斥计数并以颜色保留测试集来源。UNEXPECTED_GRASP 表示语义要求之外的抓取，UNEXPECTED_RELEASE 表示错误放置事件，PREMATURE_EOS 表示未完成就结束。实体选择错误另以首实体错误和对齐动作不匹配统计，不把重叠诊断标签相加为互斥失败原因，也不声称找到模型内部因果机制。

| 测试 | 失败数 | 失败中首实体错误 | 评价器原因 |
| --- | --- | --- | --- |
| id | 198 | 116 | {'UNEXPECTED_GRASP': 133, 'PREMATURE_EOS': 52, 'UNEXPECTED_RELEASE': 12, 'FINAL_GOAL_MISMATCH': 1} |
| language | 66 | 40 | {'UNEXPECTED_GRASP': 47, 'UNEXPECTED_RELEASE': 9, 'PREMATURE_EOS': 9, 'FINAL_GOAL_MISMATCH': 1} |
| composition | 71 | 48 | {'PREMATURE_EOS': 7, 'UNEXPECTED_GRASP': 54, 'UNEXPECTED_RELEASE': 10} |
| length | 100 | 31 | {'PREMATURE_EOS': 34, 'UNEXPECTED_GRASP': 57, 'UNEXPECTED_RELEASE': 9} |
| obstacle | 64 | 36 | {'UNEXPECTED_GRASP': 38, 'PREMATURE_EOS': 18, 'UNEXPECTED_RELEASE': 8} |
| layout | 66 | 42 | {'UNEXPECTED_GRASP': 44, 'PREMATURE_EOS': 17, 'UNEXPECTED_RELEASE': 5} |
| counterfactual | 54 | 42 | {'UNEXPECTED_GRASP': 25, 'PREMATURE_EOS': 17, 'UNEXPECTED_RELEASE': 12} |

按冻结文件顺序，每类取首个成功和首个失败；不存在成功样本时只记录失败。完整初态、真实指令、专家动作、预测、结构任务及原因均保存在 [examples.json](../../outputs/final_evaluation/examples.json)。

### test_id_100000 · OK

Move to the nearest object below the nearest cylinder, next pick up the nearest sphere, then please go back to the starting position.

专家：`[{'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'GRASP', 'entity_id': 'object_1'}, {'name': 'RETURN', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'GRASP', 'entity_id': 'object_1'}, {'name': 'RETURN', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

### test_id_100002 · UNEXPECTED_GRASP

Grab the object at (0, 3), next move to the rightmost purple object, after that move to the green box.

专家：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'GRASP', 'entity_id': 'object_1'}, {'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'EOS', 'entity_id': None}]`

### test_language_100000 · OK

Put the nearest cylinder to the right of the nearest object into the empty box, please.

专家：`[{'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'GRASP', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'GRASP', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

### test_language_100002 · UNEXPECTED_GRASP

Put the nearest cube into the empty box, please, finally go to the closest object to the right of the purple cube, please.

专家：`[{'name': 'MOVE', 'entity_id': 'object_5'}, {'name': 'GRASP', 'entity_id': 'object_5'}, {'name': 'MOVE', 'entity_id': 'container_2'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'GRASP', 'entity_id': 'object_1'}, {'name': 'MOVE', 'entity_id': 'container_2'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'EOS', 'entity_id': None}]`

### test_composition_100006 · OK

Pick up the farthest object.

专家：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'EOS', 'entity_id': None}]`

### test_composition_100000 · PREMATURE_EOS

Please grab the farthest object, then go to the closest blue object above the leftmost object, then go to the closest object above the closest object.

专家：`[{'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'GRASP', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'GRASP', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'EOS', 'entity_id': None}]`

### test_length_100000 · PREMATURE_EOS

Pick up the yellow cylinder, then please go to the rightmost object, after that return home, then move to the rightmost yellow sphere, after that go to the closest yellow sphere.

专家：`[{'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'GRASP', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'RETURN', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'GRASP', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'RETURN', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

### test_obstacle_100000 · OK

Please move to the leftmost purple object, finally go to the purple box.

专家：`[{'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_4'}, {'name': 'MOVE', 'entity_id': 'container_0'}, {'name': 'EOS', 'entity_id': None}]`

### test_obstacle_100002 · UNEXPECTED_GRASP

Please grab the nearest cube to the left of the red cube, next please move to the blue object, then please go back to the starting position.

专家：`[{'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'GRASP', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'RETURN', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'RETURN', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

### test_layout_100000 · OK

Please place the nearest yellow object into the empty green box.

专家：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

### test_layout_100001 · UNEXPECTED_GRASP

Go to the object at (7, 3), then place the farthest red object into the empty green box, after that please move to the blue cylinder.

专家：`[{'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'GRASP', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'MOVE', 'entity_id': 'object_2'}, {'name': 'GRASP', 'entity_id': 'object_2'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'EOS', 'entity_id': None}]`

### test_counterfactual_100005 · OK

Please put the closest object into the empty yellow box.

专家：`[{'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'GRASP', 'entity_id': 'object_1'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_1'}, {'name': 'GRASP', 'entity_id': 'object_1'}, {'name': 'MOVE', 'entity_id': 'container_1'}, {'name': 'RELEASE', 'entity_id': None}, {'name': 'EOS', 'entity_id': None}]`

### test_counterfactual_100000 · UNEXPECTED_GRASP

Please grab the nearest object.

专家：`[{'name': 'MOVE', 'entity_id': 'object_3'}, {'name': 'GRASP', 'entity_id': 'object_3'}, {'name': 'EOS', 'entity_id': None}]`

预测：`[{'name': 'MOVE', 'entity_id': 'object_0'}, {'name': 'GRASP', 'entity_id': 'object_0'}, {'name': 'EOS', 'entity_id': None}]`

## 9. 全部历史实验汇总

历史记录只读提取；以下均为原验证集，不能与第 3 节的最终独立测试混用。完整配置、权重哈希、评价口径和来源见 [historical_experiments.json](../../outputs/final_evaluation/historical_experiments.json)；所有历史与本阶段结果统一见 [all_experiments.json](../../outputs/final_evaluation/all_experiments.json)。

| 实验 | 参数 | 训练量 | 实际轮/权重轮 | 原验证 TSR | 原验证 EM | 训练 wall s | 更新次数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | 177237 | 2000 | 36/26 | 10.00% | 9.00% | 574.23 | 未记录 |
| M2-A | 177237 | 2000 | 96/70 | 12.67% | 12.00% | 缺失（另存日志累计） | 未记录 |
| M2-50 | 177237 | 2000 | 50/50 | 11.00% | 10.33% | 1368.59 | 未记录 |
| M3-16 | 191285 | 2000 | 16/6 | 8.67% | 7.67% | 111.92 | 未记录 |
| M3-50 | 191285 | 2000 | 50/38 | 10.33% | 9.67% | 255.67 | 未记录 |
| M4-A | 188677 | 2000 | 50/50 | 9.67% | 8.00% | 988.7 | 未记录 |
| M4-B | 202725 | 2000 | 50/46 | 27.33% | 26.67% | 406.3 | 未记录 |
| M5-A | 219493 | 2000 | 50/46 | 27.67% | 27.00% | 303.91 | 未记录 |
| M5-B D2000 | 236261 | 2000 | 50/48 | 31.33% | 30.33% | 323.4 | 未记录 |
| M5-B D5000 | 236261 | 5000 | 50/42 | 38.00% | 37.00% | 821.97 | 7850 |
| M5-B D10000 | 236261 | 10000 | 50/38 | 40.00% | 39.33% | 1087.66 | 15650 |
| M6 epoch 0 | 240421 | 5000 | 10/0 | 38.00% | 37.00% | 188.99 | 1570 |
| M6 epoch 10 live | 240421 | 5000 | 10/10 | 34.67% | 34.00% | 188.99 | 1570 |
| M6 epoch 10 fixed | 240421 | 5000 | 10/10 | 34.67% | 34.00% | 188.99 | 1570 |
| M7 D5000 | 236261 | 5000 | 50/42 | 38.33% | 37.33% | 821.97 | 7850 |

M6 第 0 轮是未学习反馈的静态旁路；第 10 轮 live/fixed 诊断使用真实训练后的保存权重，不能将其权重轮误写为验证最佳轮。第 6 轮未保存 checkpoint，不提供复评。M7 没有新增参数或训练时间，表中训练成本属于复用的 M5-B。历史 M2–M5 的完整序列 EM/类型序列口径与本阶段首次物理失败截断不同，不能直接据此解释模型变化。D10000 保留验证 TSR 40.00%，不补填缺失训练集评价。

## 10. 局限性

固定生成器、模板系统和小型离散仿真，不能代表开放自然语言或真实机器人；历史诊断已见过 OOD 规则。两样本/场景及反事实配对存在依赖；每类 100 样本时估计较粗。单次训练、不同规模更新预算、固定顺序墙钟测量限制因果解释与性能外推。动作标签完全匹配比语义成功更严格；语义失败停止原因不一定等于最早的模型决策错误。

## 11. 文件整理与完整性

新增数据与产物位于 data/final_test、outputs/final_evaluation，另保留两份 Stage 8 脚本、只读核验测试及报告/索引；共享解码入口只增加 M2 输入 dtype 与 padding 兼容。5 项原物理解码测试、3 项统计/冻结产物测试及 9 个历史验证动作回归通过，未在正式测试样本上调试模型。原 data 的 13 份文件、全部 22 份正式/恢复权重和历史 outputs 均按原 SHA256 核验，共 301 份文件无修改。详细数量见 [integrity.json](../../outputs/final_evaluation/integrity.json)。

重建报告：`D:\conda-envs\rt\python.exe -B -m learning.final_evaluation_report`。报告脚本为本机 Windows DLL 路径显式注册 Conda Library/bin，并仅对报告设置 MKL_THREADING_LAYER=SEQUENTIAL，避免 NumPy/PyTorch 的 OpenMP 冲突；正式推理未使用该改动。续跑入口：`python -B -m learning.final_evaluation run`，只跳过签名、数据和预测哈希一致的完成组合；测试生成入口遇已有 freeze 仅核验，不重新生成。PDF/PNG 与绘图源码保留，本阶段结束后不开展训练、界面或论文撰写。
