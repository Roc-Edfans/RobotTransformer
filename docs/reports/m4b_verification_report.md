# M4-B 兼容性与验证复现核验

## 结论

继续以 **M4-B（实体级环境编码 + Pointer）** 作为主要研究模型。原配置、最佳权重及真实实验结果完整，当前公共代码兼容原checkpoint，无需回退工程或重新训练。

本次重新加载 `checkpoints/m4_best.pt`（第46轮最佳模型），仅评价完整300条验证数据，未训练、未使用测试集。

|指标|原结果|本次复现|
|---|---:|---:|
|Task Success Rate|27.33%|82/300 = 27.33%|
|Exact Match|26.67%|80/300 = 26.67%|
|首实体准确率|48.33%|145/300 = 48.33%|
|逐条完整动作预测一致|—|300/300|

完整指标和新预测分别保存在 `outputs/m4b_verification/validation_metrics.json`、`validation_predictions.jsonl`。本次评价总墙钟时间4.54秒，CPU 4线程；没有覆盖原评价结果。

## 文件与兼容性

- 原始配置：`configs/m4.yaml`，与checkpoint内配置完整一致。历史架构名 `m4` 对应研究命名M4-B，保留该兼容标识。
- 原始最佳权重：`checkpoints/m4_best.pt`，参数量202725，SHA256为 `7d4ef3bf192fd1ae4991f309d1dc61efccabcab043f0cb9c2496f6a697ecc32e`。
- 原始50轮训练历史、总结、训练/验证评价和预测位于 `outputs/m4`，原研究报告为 `pointer_report.md`。
- 对先前保存清单中的142个历史及冻结文件核验SHA256，全部未改变。记录见 `outputs/m4b_verification/preservation_check.json`。
- M4-A新增了原始序列的定义位置元数据及独立架构选择；M4-B仍使用原实体编码。两者共用Pointer Head、实体特征收集函数和手写Transformer Decoder。直接调用公共Decoder取得隐藏状态与旧行为一致；旧模型参数名称/形状未变，严格加载成功。
- 本次全套98项单元测试通过，包括手写注意力、Mask、实体编码、Pointer概率与梯度、实体定义位置映射、checkpoint、自回归推理及恢复状态测试。记录见 `outputs/m4b_verification/tests.txt`。单元测试的小型优化步骤不属于新增正式训练实验。

## 暂停时的实际状态

收到暂停要求后，原终端会话已不存在；系统进程检查未发现存活的Python实验进程。磁盘显示此前队列已完成以下训练，不能将它们错误标为未完成训练：

|实验|已完成轮次|最佳checkpoint|验证TSR|验证EM|训练总墙钟秒|
|---|---:|---:|---:|---:|---:|
|M4-A|50|第50轮|9.67%|8.00%|988.70|
|M2-50|50|第50轮|11.00%|10.33%|1368.59|

两个实验的CSV轮数、最后恢复checkpoint轮次、最佳checkpoint轮次与总结相互一致，训练及训练/验证评价结果均已保存。权重、配置、源码和所有有效结果保留；没有重新启动或延长训练。

队列状态文件仍残留在 `m3_50_masked` 评价步骤，但没有该步骤的有效指标文件。因此**该评价步骤标记为中断、整个消融队列标记为用户暂停**，不声称二因素消融已完整完成，也没有生成声称完整的消融报告。此前已完成的M2 Mask评价仍保留。

完整核验状态见 [当期状态快照](../../outputs/m4b_verification/experiment_status.json)。当期同时写入了暂停 JSON 和 `PAUSED` 标记，后者在 Stage 5 清理时移除。队列入口如今通过 [持久暂停状态](../../outputs/pointer_ablation/run_status.json) 防止误启动。

## 清理与后续边界

仅删除3个确认无新增信息的日志：M4-A与M2-50训练console分别与保留的training_log逐行相同；中断M3 Mask评价的console为空。保留训练日志、逐轮CSV、最佳/恢复权重、全部真实评价、测试记录和有效模型代码。清理清单及删除前哈希见 `outputs/m4b_verification/cleanup_manifest.json`。

没有回退公共组件，没有新增模型模块，没有修改或扩大数据集，没有启动新的正式训练。当前主研究模型恢复为M4-B，等待下一阶段的数据规模实验指令。
