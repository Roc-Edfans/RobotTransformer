# 小型运行示例

`data/` 包含原训练集前32条和原验证集前8条合成样本，以及对应的 SHA256 manifest。
两种划分保持独立，每个样本保留语言指令、初态、专家动作和评分所需字段。

这些样本仅用于验证数据加载、模型训练、保存和推理流程，不能用来复现论文成功率。
训练指令为英文；项目说明为中文。没有预训练权重随代码分发。

从仓库根目录运行：

```sh
python -B train.py --config configs/quickstart.yaml --experiment baseline
python -B scripts/predict_example.py --checkpoint outputs/quickstart/best.pt --constrained
```

训练只进行2轮，模型可能无法完成任务。运行结果写入被 Git 忽略的 `outputs/quickstart/`。
