# 模型版本 M2–M7

各组共用仿真环境、动作词表、手写 Transformer 基础算子和独立任务评价器。下表引用各阶段正式记录的原验证集结果。TSR 为任务成功率，EM 为预测与专家动作序列的完全匹配率。最佳轮和训练轮用“最佳 / 实际”表示。

| 模型与数据 | 结构变化与主要源码 | 配置 | 参数量 | 轮数 | 验证 TSR | 验证 EM |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| M2 · D2000 | 词序列、手写 Encoder–Decoder、固定动作分类头。[Transformer](../models/transformer.py) | [train.yaml](../configs/train.yaml) | 177,237 | 26 / 36 | 10.00% | 9.00% |
| M2-A · D2000 | M2 的训练预算诊断，结构相同。[Transformer](../models/transformer.py) | [diagnosis_a.yaml](../configs/diagnosis_a.yaml) | 177,237 | 70 / 96 | 12.67% | 12.00% |
| M2-50 · D2000 | 固定 50 轮的标准结构对照。[Transformer](../models/transformer.py) | [m2_50.yaml](../configs/m2_50.yaml) | 177,237 | 50 / 50 | 11.00% | 10.33% |
| M3-16 · D2000 | 增加实体行与结构化输入编码，保留分类头。[EntityTransformer](../models/entity_encoder.py) | [m3.yaml](../configs/m3.yaml) | 191,285 | 6 / 16 | 8.67% | 7.67% |
| M3-50 · D2000 | M3 的 50 轮结构对照。[EntityTransformer](../models/entity_encoder.py) | [m3_50.yaml](../configs/m3_50.yaml) | 191,285 | 38 / 50 | 10.33% | 9.67% |
| M4-A · D2000 | 词序列输入，收集实体 token 后用 Pointer。[SequencePointerTransformer](../models/pointer.py) | [m4a.yaml](../configs/m4a.yaml) | 188,677 | 50 / 50 | 9.67% | 8.00% |
| M4-B · D2000 | 实体行输入与 Pointer 联合使用，保存前缀沿用 `m4`。[PointerTransformer](../models/pointer.py) | [m4.yaml](../configs/m4.yaml) | 202,725 | 46 / 50 | 27.33% | 26.67% |
| M5-A · D2000 | 分别编码语言和实体，语言分支以实体分支为 K/V。[DualBranchTransformer](../models/dual_branch.py) | [m5a.yaml](../configs/m5a.yaml) | 219,493 | 46 / 50 | 27.67% | 27.00% |
| M5-B · D2000 | 加入实体分支对语言分支的反向读取。[DualBranchTransformer](../models/dual_branch.py) | [m5b.yaml](../configs/m5b.yaml) | 236,261 | 48 / 50 | 31.33% | 30.33% |
| M5-B · D5000 | 双分支、双向融合与 Pointer，沿用 D2000 词表。[DualBranchTransformer](../models/dual_branch.py) | [m5b_5000.yaml](../configs/m5b_5000.yaml) | 236,261 | 42 / 50 | 38.00% | 37.00% |
| M5-B · D10000 | 同结构与词表，历史规模扩充对照。[DualBranchTransformer](../models/dual_branch.py) | [m5b_10000.yaml](../configs/m5b_10000.yaml) | 236,261 | 38 / 50 | 40.00% | 39.33% |
| M6 · D5000 | M5-B 初始化后加入零初始化的状态差分线性层，微调并在闭环使用实时观测。[DynamicFeedbackTransformer](../models/dynamic_feedback.py) | [m6.yaml](../configs/m6.yaml) | 240,421 | 0 / 10 | 38.00% | 37.00% |
| M6 · D5000 第 10 轮 | 同权重诊断，实时与初态两组均实际执行预测动作。[反馈推理](../learning/feedback.py) | [m6.yaml](../configs/m6.yaml) | 240,421 | 10 / 10 | 34.67% / 34.67% | 34.00% / 34.00% |
| M7 · D5000 | 复用 M5-B D5000 权重，用执行器屏蔽物理非法的联合动作。[物理约束解码](../learning/physics_constraint.py) | [m7.yaml](../configs/m7.yaml) | 236,261 | 复用 42 / 50 | 38.33% | 37.33% |

M2-A 在第 96 轮中断，使用第 70 轮已保存权重。M2 扩充配置只保留原计划；两组都没有正式运行。D10000 数值来自历史验证评价，训练集完整评价缺失。M7 的 EM 来自与 Greedy 共用首次物理失败截断的评价口径。

M6 选中的第 0 轮保留静态旁路。第 10 轮的 `state_delta` 已学到非零参数，固定初态时仍保留线性层的偏置。配对诊断记录 18 条改变预测，1 条转成功、1 条转失败。第 6 轮有在线记录，未保存唯一 checkpoint。历史结果及权重见 [M6 专项核查](reports/m6_diagnosis.md)。

最终运行路径使用实体行、独立语言与实体 Encoder、双向跨分支注意力、共享的自回归 Decoder、Pointer，以及执行器驱动的 M7 联合掩码。**M7 无新增可训练参数。** M6 的状态差分层与在线训练位置采样只在历史实验中使用。所有配置、权重、逐样本预测及图表入口见 [实验索引](EXPERIMENT_INDEX.md)。
