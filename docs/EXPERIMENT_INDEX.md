# 实验索引

阶段报告统一放在 [docs/reports/](reports/)。每个实验原有的指标、预测、历史和恢复文件继续放在 `outputs/` 的运行目录。历史报告中的命令及行内相对路径从工程根目录使用。M4-B 的目录与 checkpoint 使用历史前缀 `m4`。

## 环境与冻结数据

[环境配置](../configs/environment.yaml) · [数据生成配置](../configs/dataset.yaml) · [V3 技术报告](reports/technical_report.md) · [冻结 manifest](../data/manifest.json) · [代表样例](../outputs/examples/dataset_examples.md) · [扩充 manifest](../data/expanded/manifest.json) · [图表目录](figures/README.md)

## 训练与评价

| 运行 | 配置 | 权重与恢复 | 原始结果 | 技术报告 |
| --- | --- | --- | --- | --- |
| M2 初始基线 · D2000 | [配置](../configs/train.yaml) | [最佳](../checkpoints/baseline_best.pt) | [目录](../outputs/baseline/) · [训练历史](../outputs/baseline/history.csv) · [指标](../outputs/baseline/metrics.json) · [预测](../outputs/baseline/predictions.jsonl) | [标准 Transformer](reports/baseline_report.md) |
| M2-A · D2000 | [配置](../configs/diagnosis_a.yaml) | [第 70 轮最佳](../checkpoints/diagnosis_a_best.pt) | [运行目录](../outputs/diagnosis/a/) · [训练历史](../outputs/diagnosis/a/history.csv) · [诊断指标](../outputs/diagnosis/metrics.json) · [验证预测](../outputs/diagnosis/a_validation_predictions.jsonl) | [基线诊断](reports/baseline_diagnosis.md) |
| M2-50 · D2000 | [配置](../configs/m2_50.yaml) | [最佳](../checkpoints/m2_50_best.pt) · [断点](../outputs/m2_50/baseline_last.pt) | [训练历史](../outputs/m2_50/history.csv) · [指标](../outputs/m2_50/metrics.json) · [验证预测](../outputs/m2_50/m2_50_validation_predictions.jsonl) | [对照汇总](reports/dual_branch_report.md) |
| M3-16 · D2000 | [配置](../configs/m3.yaml) | [最佳](../checkpoints/m3_best.pt) | [训练历史](../outputs/m3/history.csv) · [指标](../outputs/m3/metrics.json) · [验证预测](../outputs/m3/m3_validation_predictions.jsonl) | [实体编码](reports/entity_encoding_report.md) |
| M3-50 · D2000 | [配置](../configs/m3_50.yaml) | [最佳](../checkpoints/m3_50_best.pt) · [断点](../outputs/m3_50/baseline_last.pt) | [训练历史](../outputs/m3_50/history.csv) · [指标](../outputs/m3_50/metrics.json) · [验证预测](../outputs/m3_50/m3_50_validation_predictions.jsonl) | [实体 Pointer 对照](reports/pointer_report.md) |
| M4-A · D2000 | [配置](../configs/m4a.yaml) | [最佳](../checkpoints/m4a_best.pt) · [断点](../outputs/m4a/baseline_last.pt) | [训练历史](../outputs/m4a/history.csv) · [指标](../outputs/m4a/metrics.json) · [验证预测](../outputs/m4a/m4a_validation_predictions.jsonl) | [完成轮次核验](reports/m4b_verification_report.md) |
| M4-B · D2000 | [配置](../configs/m4.yaml) | [最佳](../checkpoints/m4_best.pt) · [断点](../outputs/m4/baseline_last.pt) | [训练历史](../outputs/m4/history.csv) · [指标](../outputs/m4/metrics.json) · [独立复现预测](../outputs/m4b_verification/validation_predictions.jsonl) | [Pointer](reports/pointer_report.md) · [第 46 轮复现](reports/m4b_verification_report.md) |
| M5-A · D2000 | [配置](../configs/m5a.yaml) | [最佳](../checkpoints/m5a_best.pt) · [断点](../outputs/m5a/baseline_last.pt) | [训练历史](../outputs/m5a/history.csv) · [指标](../outputs/m5a/metrics.json) · [验证预测](../outputs/m5a/m5a_validation_predictions.jsonl) | [双分支消融](reports/dual_branch_report.md) |
| M5-B · D2000 | [配置](../configs/m5b.yaml) | [最佳](../checkpoints/m5b_best.pt) · [断点](../outputs/m5b/baseline_last.pt) | [训练历史](../outputs/m5b/history.csv) · [指标](../outputs/m5b/metrics.json) · [验证预测](../outputs/m5b/m5b_validation_predictions.jsonl) | [双分支消融](reports/dual_branch_report.md) |
| M5-B · D5000 | [配置](../configs/m5b_5000.yaml) · [数据](../data/expanded/train_5000.jsonl) | [第 42 轮最佳](../checkpoints/m5b_5000_best.pt) · [断点](../outputs/m5b_5000/baseline_last.pt) | [训练历史](../outputs/m5b_5000/history.csv) · [指标](../outputs/m5b_5000/metrics.json) · [验证预测](../outputs/m5b_5000/m5b_5000_validation_predictions.jsonl) | [数据规模对照](reports/data_scaling_report.md) |
| M6 · D5000 | [配置](../configs/m6.yaml) | [第 0 轮最佳](../checkpoints/m6_best.pt) · [第 10 轮训练后权重与恢复](../outputs/m6/baseline_last.pt) | [训练历史](../outputs/m6/history.csv) · [原始指标](../outputs/m6/metrics.json) · [诊断指标及逐样本文件](../outputs/m6/diagnosis/) | [动态反馈](reports/dynamic_feedback_report.md) · [第 10 轮核查](reports/m6_diagnosis.md) |
| M7 · D5000 | [推理配置](../configs/m7.yaml) | [共享第 42 轮最佳](../checkpoints/m5b_5000_best.pt) | [指标](../outputs/m7/metrics.json) · [M7 预测](../outputs/m7/m7_validation_predictions.jsonl) · [Greedy 预测](../outputs/m7/greedy_validation_predictions.jsonl) · [配对变化](../outputs/m7/paired_changes.json) | [物理状态约束](reports/physics_constraint_report.md) |

## Stage 8 最终独立测试（已完成）

- [最终报告](reports/final_evaluation_report.md) · [冻结方案与权重 SHA256](../outputs/final_evaluation/protocol.json) · [数据 manifest](../data/final_test/manifest.json) · [推理前冻结清单](../data/final_test/freeze.json)。
- [900 条新数据核验](../outputs/final_evaluation/data_audit.json) · [独立性与分布](../outputs/final_evaluation/independence.json) · [35 组完整指标 JSON](../outputs/final_evaluation/metrics.json) · [CSV](../outputs/final_evaluation/metrics.csv) · [逐组指标](../outputs/final_evaluation/group_metrics.csv)。
- [Wilson 与 McNemar](../outputs/final_evaluation/statistics.json) · [成功/失败案例](../outputs/final_evaluation/examples.json) · [全部历史及最终实验 JSON](../outputs/final_evaluation/all_experiments.json) · [CSV](../outputs/final_evaluation/all_experiments.csv) · [完整性](../outputs/final_evaluation/integrity.json)。
- [生成/冻结/续跑源码](../learning/final_evaluation.py) · [分析与绘图源码](../learning/final_evaluation_report.py)。逐样本预测保存在 `outputs/final_evaluation/<model>/<split>/predictions.jsonl`，每组独立校验哈希后续跑。

最终 ID：M2-50 22/300、M5-B D2000 69/300、D5000 102/300、D10000 95/300、M7 102/300。与上表历史验证严格分开。M7 没有新增训练；D10000 仍不补做训练集完整评价或 M7 D10000。

## 归档与未启动项目

| 项目 | 保留位置与状态 |
| --- | --- |
| M5-B D10000 | [配置](../configs/m5b_10000.yaml)、[数据](../data/expanded/train_10000.jsonl)、[第 38 轮最佳](../checkpoints/m5b_10000_best.pt)、[第 50 轮断点](../outputs/m5b_10000/baseline_last.pt)、[历史](../outputs/m5b_10000/history.csv)、[已有指标](../outputs/m5b_10000/metrics.json)及[预测](../outputs/m5b_10000/m5b_10000_validation_predictions.jsonl)。按归档状态保留在原路径。规模对照表见 [Stage 5 汇总](../outputs/data_scaling/summary.json)。 |
| M6 工程快照 | [原始核查压缩包](../archive/RobotTransformer_m6_diagnosis.zip)保留历史交付内容。当前源码和训练后权重见上表。 |
| Pointer 存在性掩码 | [M2-50 已有评价](../outputs/pointer_ablation/m2_50_masked/metrics.json) 与 [中断状态](../outputs/pointer_ablation/run_status.json)。M3-50 掩码评价未写成指标，完整两因素报告没有生成。 |
| M2-A 的 LR 调度对照 B | [原诊断](reports/baseline_diagnosis.md)记载为未启动。 |
| M2 D5000 与 D10000 | [D5000 计划配置](../configs/m2_5000.yaml) · [D10000 计划配置](../configs/m2_10000.yaml) · [范围调整记录](../outputs/data_scaling/scope_change.json)。保留配置与计划，没有正式权重或结果。 |

图表以原位置索引，见 [论文候选图片](figures/README.md)。运行环境和 token 统计的精确别名见 [归档清单](audit/layout_changes.json)。模型参数和验证结果的可读对照见 [模型版本](MODEL_VERSIONS.md)。
