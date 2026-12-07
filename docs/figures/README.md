# 论文候选图片

每幅图保留原路径的 PDF 和 PNG，便于论文排版与快速预览。图或表的统计口径以相应阶段报告为准。图片文件只有一套。

## Stage 8 最终独立测试

全部来自冻结的 900 条新样本和 4500 条真实预测；[报告](../reports/final_evaluation_report.md) 与 [机器指标](../../outputs/final_evaluation/metrics.json) 给出统计口径。

| 内容 | PNG · PDF | 绘图源码 |
| --- | --- | --- |
| 七类测试泛化 TSR（五组方案） | [PNG](../../outputs/final_evaluation/figures/generalization.png) · [PDF](../../outputs/final_evaluation/figures/generalization.pdf) | [Stage 8 图表](../../learning/final_evaluation_report.py) |
| 子任务长度与 TSR（ID/Length 分面、实际 n） | [PNG](../../outputs/final_evaluation/figures/task_length.png) · [PDF](../../outputs/final_evaluation/figures/task_length.pdf) | [Stage 8 图表](../../learning/final_evaluation_report.py) |
| M7 失败首因（按测试来源分层） | [PNG](../../outputs/final_evaluation/figures/failure_reasons.png) · [PDF](../../outputs/final_evaluation/figures/failure_reasons.pdf) | [Stage 8 图表](../../learning/final_evaluation_report.py) |

不同分布的长度结果不可解释为纯长度效应；M7 与 D5000 长度曲线重合。失败原因为评价器停止原因，不是模型内部因果归因。完整指标、约束效果和耗时以表格展示。

## 任务、环境与执行

| 内容 | PNG · PDF | 绘图源码 |
| --- | --- | --- |
| 栅格布局与实体 | [PNG](../../outputs/figures/layouts.png) · [PDF](../../outputs/figures/layouts.pdf) | [数据分析器](../../dataset/analyze_dataset.py) |
| 布局、动作与任务长度分布 | [PNG](../../outputs/figures/distributions.png) · [PDF](../../outputs/figures/distributions.pdf) | [数据分析器](../../dataset/analyze_dataset.py) |
| 占用与语言消歧 | [PNG](../../outputs/figures/disambiguation_occupancy.png) · [PDF](../../outputs/figures/disambiguation_occupancy.pdf) | [数据分析器](../../dataset/analyze_dataset.py) |
| 反事实场景配对 | [PNG](../../outputs/figures/counterfactuals.png) · [PDF](../../outputs/figures/counterfactuals.pdf) | [数据分析器](../../dataset/analyze_dataset.py) |
| 仿真搬运轨迹 | [PNG](../../outputs/figures/execution.png) · [PDF](../../outputs/figures/execution.pdf) | [环境演示](../../demo_environment.py) |
| M6 闭环观测与执行示意 | [PNG](../../outputs/m6/figures/closed_loop_trace.png) · [PDF](../../outputs/m6/figures/closed_loop_trace.pdf) | [动态反馈图表脚本](../../learning/dynamic_feedback_results.py) |

## 模型与数据对照

| 内容 | PNG · PDF | 绘图源码 |
| --- | --- | --- |
| M2–M5 结构消融指标 | [PNG](../../outputs/dual_branch/figures/model_comparison.png) · [PDF](../../outputs/dual_branch/figures/model_comparison.pdf) | [双分支图表脚本](../../learning/dual_branch_report.py) |
| 双分支模型与结构对照分组 | [PNG](../../outputs/dual_branch/figures/task_groups.png) · [PDF](../../outputs/dual_branch/figures/task_groups.pdf) | [双分支图表脚本](../../learning/dual_branch_report.py) |
| M5-A 与 M5-B 收敛 | [PNG](../../outputs/dual_branch/figures/training_curves.png) · [PDF](../../outputs/dual_branch/figures/training_curves.pdf) | [双分支图表脚本](../../learning/dual_branch_report.py) |
| M5-A 单向交叉注意力 | [PNG](../../outputs/dual_branch/figures/m5a_attention.png) · [PDF](../../outputs/dual_branch/figures/m5a_attention.pdf) | [双分支图表脚本](../../learning/dual_branch_report.py) |
| M5-B 双向交叉注意力 | [PNG](../../outputs/dual_branch/figures/m5b_attention.png) · [PDF](../../outputs/dual_branch/figures/m5b_attention.pdf) | [双分支图表脚本](../../learning/dual_branch_report.py) |
| D2000、D5000、D10000 指标 | [PNG](../../outputs/data_scaling/figures/scaling_performance.png) · [PDF](../../outputs/data_scaling/figures/scaling_performance.pdf) | [规模图表脚本](../../learning/data_scaling_report.py) |
| 按更新步数对照验证 TSR | [PNG](../../outputs/data_scaling/figures/optimizer_steps_tsr.png) · [PDF](../../outputs/data_scaling/figures/optimizer_steps_tsr.pdf) | [规模图表脚本](../../learning/data_scaling_report.py) |
| M5-B 数据规模与任务分组 | [PNG](../../outputs/data_scaling/figures/m5b_task_groups.png) · [PDF](../../outputs/data_scaling/figures/m5b_task_groups.pdf) | [规模图表脚本](../../learning/data_scaling_report.py) |
| M6 第 10 轮同权重实时反馈指标 | [PNG](../../outputs/m6/figures/main_metrics.png) · [PDF](../../outputs/m6/figures/main_metrics.pdf) | [M6 专项图表脚本](../../learning/m6_diagnosis_report.py) |
| M6 第 10 轮配对变化与任务分组 | [PNG](../../outputs/m6/figures/group_results.png) · [PDF](../../outputs/m6/figures/group_results.pdf) | [M6 专项图表脚本](../../learning/m6_diagnosis_report.py) |

## 历史分析备查

| 内容 | PNG · PDF | 绘图源码 |
| --- | --- | --- |
| 原始 M2 对历史特殊划分的诊断 | [PNG](../../outputs/figures/baseline_evaluation.png) · [PDF](../../outputs/figures/baseline_evaluation.pdf) | [基线报告脚本](../../learning/report.py) |
| 原始 M2 训练与 128 条拟合检查 | [PNG](../../outputs/figures/baseline_training.png) · [PDF](../../outputs/figures/baseline_training.pdf) | [基线报告脚本](../../learning/report.py) |
| M2-A 训练策略诊断 | [PNG](../../outputs/figures/diagnosis_training.png) · [PDF](../../outputs/figures/diagnosis_training.pdf) | [训练诊断图表脚本](../../learning/diagnosis_report.py) |
| M3 实体编码训练诊断 | [PNG](../../outputs/figures/m3_training.png) · [PDF](../../outputs/figures/m3_training.pdf) | [实体编码报告脚本](../../learning/entity_report.py) |
| M3-50 与 M4-B 训练对照 | [PNG](../../outputs/figures/pointer_training.png) · [PDF](../../outputs/figures/pointer_training.pdf) | [Pointer 图表脚本](../../learning/pointer_report.py) |

M7 用 [报告中的配对表](../reports/physics_constraint_report.md) 展示结果。整理时核对了 [21 组图片文件](../audit/figure_pairs.json)。
