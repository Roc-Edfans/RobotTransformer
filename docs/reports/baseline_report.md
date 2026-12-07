# Stage 3：手写标准 Transformer 基线

环境与数据定义沿用 technical_report.md。九个 V3 JSONL 在加载前核对 SHA-256 和数量；不重新划分。正式模型未调用官方 Transformer、多头注意力封装、SDPA 或 Hugging Face。

## 实现与输入

核心位于 models/transformer.py。输入为 SRC_BOS + 小写英文词/数字/标点 + SEP + 完整物理状态 + SRC_EOS。词表仅训练指令与固定环境定义构建；状态按实体 ID、障碍坐标排序。输入通过 model_input 白名单，标签与任务元数据不进入预测。详细长度及 OOV 见 outputs/baseline/token_statistics.json。

动作词表共21项，含PAD/BOS、18项机器人动作及EOS。Teacher Forcing 输入 BOS 加标签前缀，监督包含EOS。推理只使用自身历史，最多32步，Encoder仅计算一次；只排除PAD/BOS，不作环境约束或专家修正。

## 网络数学与张量

Q=XqWq+bq，K=XkWk+bk，V=XvWv+bv。Q形状[B,Lq,64]，K/V为[B,Lk,64]，拆分为[B,4,L,16]。A=softmax(QKᵀ/√16+M)，Dropout(A)V拼接后输出线性投影。自注意力Q/K/V同源，交叉注意力Q来自Decoder、K/V来自Encoder，Lq可不等于Lk，K/V长度必须相等。可选返回每层每头的Dropout前权重；默认不缓存注意力。

PE(pos,2i)=sin(pos/10000^(2i/64))，PE(pos,2i+1)=cos(pos/10000^(2i/64))。Embedding乘√64后加PE并Dropout。位置编码按实际长度构造，无截断。

Encoder/Decoder各2层，各层独立参数；FFN=Linear(ReLU(Linear(x)))，中间维128并Dropout。每个子层遵循LayerNorm(x+Dropout(Sublayer(x)))，即Post-LN。dropout=0.1。输出[B,T,21] logits直接送交叉熵，忽略PAD，以非PAD标签数归一化。

布尔True表示禁止关注。Encoder/Memory padding [B,S]广播为[B,1,1,S]；Decoder padding [B,T]广播为[B,1,1,T]；因果mask [T,T]广播为[1,1,T,T]，严格上三角为True。合并后应用于[B,H,Lq,Lk]分数。全Key屏蔽行在softmax前替换有限分数，之后权重归零，避免NaN；输出投影仍可含偏置。Padding Query的输出不参与损失。

参数量：177,237。CPU环境：`{'python': '3.13.18 | packaged by conda-forge | (main, Nov 27 2026, 03:59:20) [MSC v.1944 64 bit (AMD64)]', 'interpreter': 'D:\\conda-envs\\rt\\python.exe', 'torch': '2.15.0+cpu', 'numpy': '2.5.5', 'cpu': 'AMD Ryzen 7 8745H w/ Radeon 780M Graphics', 'logical_cpus': 16, 'threads': 4, 'interop_threads': 1, 'cuda_build': None, 'cpu_backward_gradient': [4.0, 6.0]}`。

## 训练协议与实际结果

AdamW，学习率0.001、weight_decay=0.0001、batch=32、梯度裁剪1.0、seed=42。CPU计算线程4、interop线程1。128样本随机固定抽样并检查属性、距离、相对空间、复合及容器状态覆盖，ID保存于overfit_samples.json。正式模型重新初始化，与过拟合实验不共享训练权重。

正式最多50轮，每2轮完整验证300条；以TSR、EM、负验证损失字典序选最佳，连续5次验证未改善早停。测试集不参与选择。

```json
{
  "overfit": {
    "epochs": 130,
    "wall_seconds": 251.84658650000003,
    "train_seconds": 189.2244348,
    "parameters": 177237,
    "initial_parameter_sha256": "f5bae227c227d95ba557df203b5ae9d853ac709a487d00a0b6eb0b90925ed33f",
    "best_epoch": 130,
    "best_validation_task_success_rate": 0.96875,
    "best_validation_exact_match": 0.9609375,
    "final": {
      "epoch": 130,
      "train_loss": 0.17619645080140778,
      "train_token_accuracy": 0.9470013947001394,
      "validation_loss": 0.0521034768768268,
      "validation_token_accuracy": 0.99302649930265,
      "exact_match": 0.9609375,
      "task_success_rate": 0.96875,
      "train_seconds": 1.6074055999999928,
      "epoch_seconds": 4.306965300000002
    },
    "stop_reason": "overfit_target"
  },
  "baseline": {
    "epochs": 36,
    "wall_seconds": 574.2288470000021,
    "train_seconds": 506.0372264999969,
    "parameters": 177237,
    "initial_parameter_sha256": "f5bae227c227d95ba557df203b5ae9d853ac709a487d00a0b6eb0b90925ed33f",
    "best_epoch": 26,
    "best_validation_task_success_rate": 0.1,
    "best_validation_exact_match": 0.09,
    "final": {
      "epoch": 36,
      "train_loss": 0.7440271268287384,
      "train_token_accuracy": 0.685397378311486,
      "validation_loss": 0.785349419066956,
      "validation_token_accuracy": 0.6602564102564102,
      "exact_match": 0.08333333333333333,
      "task_success_rate": 0.09333333333333334,
      "train_seconds": 14.22760389999894,
      "epoch_seconds": 17.576807599998574
    },
    "stop_reason": "early_stopping"
  }
}
```

## 各划分结果

|集合|N|TF准确率|AR EM|TSR|完成子任务率|非法动作率|非法序列率|EOS率|平均/中位推理ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|train|2000|69.65%|11.70%|12.35%|14.93%|2.96%|15.05%|100.00%|8.02/7.50|
|validation|300|66.08%|9.00%|10.00%|12.42%|2.90%|15.33%|100.00%|8.30/7.77|
|test_id|300|63.81%|5.00%|5.67%|9.45%|3.23%|16.67%|100.00%|8.24/7.66|
|test_language|200|63.59%|4.50%|7.00%|10.51%|2.92%|16.00%|100.00%|8.48/7.86|
|test_composition|200|66.61%|12.00%|12.00%|11.22%|3.28%|17.00%|100.00%|8.26/7.42|
|test_length|200|54.21%|0.00%|0.00%|5.76%|3.26%|22.50%|100.00%|10.73/10.31|
|test_obstacle|200|64.71%|5.50%|7.00%|10.53%|3.28%|16.00%|100.00%|8.09/7.62|
|test_layout|200|63.29%|7.50%|8.00%|9.38%|2.95%|15.00%|100.00%|7.96/7.59|
|test_counterfactual|200|71.64%|18.00%|18.50%|18.50%|3.25%|11.50%|100.00%|5.87/5.69|

非法动作通过独立物理回放计数，遇首个失败或EOS停止，分母是实际尝试动作数（含EOS），不计未执行后续动作；错误但合法的抓取不算物理非法。语义成功由原评价器独立判断。完成子任务率按总完成数/总请求数统计。推理耗时为单样本含序列化、编码及生成，排除评价器，一次预热。

## 反事实与失败分析

反事实双样本均成功才计为一对成功；完整分组样本数见metrics.json。

```json
{
  "all": {
    "pairs": 100,
    "incomplete_pairs": 0,
    "success_rate": 0.01
  },
  "position": {
    "pairs": 30,
    "incomplete_pairs": 0,
    "success_rate": 0.0
  },
  "color": {
    "pairs": 20,
    "incomplete_pairs": 0,
    "success_rate": 0.0
  },
  "occupancy": {
    "pairs": 20,
    "incomplete_pairs": 0,
    "success_rate": 0.05
  },
  "language": {
    "pairs": 30,
    "incomplete_pairs": 0,
    "success_rate": 0.0
  }
}
```

**test_id**：失败原因 `{'UNEXPECTED_GRASP': 223, 'PREMATURE_EOS': 42, 'OK': 17, 'ILLEGAL_CONTAINER_FULL': 9, 'UNEXPECTED_RELEASE': 9}`；诊断标签 `{'action_order_mismatch': 82, 'container_id_mismatch': 136, 'failure_on_dynamic_reference_sample': 177, 'object_id_mismatch': 249, 'early_eos': 42, 'physical_illegal_at_semantic_stop': 9, 'consecutive_repeated_action': 14}`。

**test_language**：失败原因 `{'UNEXPECTED_GRASP': 144, 'OK': 14, 'PREMATURE_EOS': 28, 'UNEXPECTED_RELEASE': 10, 'ILLEGAL_CONTAINER_FULL': 2, 'AMBIGUOUS_REFERENT': 1, 'FINAL_GOAL_MISMATCH': 1}`；诊断标签 `{'action_order_mismatch': 71, 'container_id_mismatch': 85, 'failure_on_dynamic_reference_sample': 115, 'object_id_mismatch': 156, 'consecutive_repeated_action': 12, 'early_eos': 28, 'physical_illegal_at_semantic_stop': 2}`。

**test_composition**：失败原因 `{'UNEXPECTED_GRASP': 153, 'OK': 24, 'UNEXPECTED_RELEASE': 9, 'PREMATURE_EOS': 9, 'ILLEGAL_TARGET_IS_HELD': 1, 'ILLEGAL_CONTAINER_FULL': 4}`；诊断标签 `{'container_id_mismatch': 93, 'failure_on_dynamic_reference_sample': 102, 'object_id_mismatch': 166, 'action_order_mismatch': 32, 'early_eos': 9, 'consecutive_repeated_action': 3, 'physical_illegal_at_semantic_stop': 5}`。

**test_length**：失败原因 `{'UNEXPECTED_GRASP': 159, 'ILLEGAL_CONTAINER_FULL': 10, 'UNEXPECTED_RELEASE': 15, 'PREMATURE_EOS': 16}`；诊断标签 `{'action_order_mismatch': 198, 'container_id_mismatch': 105, 'failure_on_dynamic_reference_sample': 197, 'long_task_incomplete': 200, 'object_id_mismatch': 178, 'physical_illegal_at_semantic_stop': 10, 'early_eos': 16, 'consecutive_repeated_action': 5}`。

**test_obstacle**：失败原因 `{'UNEXPECTED_GRASP': 137, 'ILLEGAL_CONTAINER_FULL': 13, 'OK': 14, 'PREMATURE_EOS': 29, 'UNEXPECTED_RELEASE': 7}`；诊断标签 `{'action_order_mismatch': 54, 'failure_on_dynamic_reference_sample': 110, 'object_id_mismatch': 151, 'container_id_mismatch': 90, 'consecutive_repeated_action': 8, 'physical_illegal_at_semantic_stop': 13, 'early_eos': 29}`。

**test_layout**：失败原因 `{'UNEXPECTED_GRASP': 151, 'OK': 16, 'PREMATURE_EOS': 25, 'UNEXPECTED_RELEASE': 6, 'ILLEGAL_CONTAINER_FULL': 2}`；诊断标签 `{'container_id_mismatch': 79, 'object_id_mismatch': 169, 'failure_on_dynamic_reference_sample': 113, 'action_order_mismatch': 61, 'consecutive_repeated_action': 9, 'early_eos': 25, 'physical_illegal_at_semantic_stop': 2}`。

**test_counterfactual**：失败原因 `{'PREMATURE_EOS': 45, 'UNEXPECTED_GRASP': 107, 'OK': 37, 'UNEXPECTED_RELEASE': 7, 'ILLEGAL_CONTAINER_FULL': 4}`；诊断标签 `{'early_eos': 45, 'object_id_mismatch': 152, 'container_id_mismatch': 62, 'physical_illegal_at_semantic_stop': 4}`。

标签对齐的目标ID/顺序差异只是描述性诊断，不等同于失败的因果归因；动态参考样本失败不直接证明动态目标选错。少量成功失败案例、必要环境及轨迹见 outputs/baseline/examples.md 和 examples.json。模型需要从有限样本同时学习指代、几何关系与动作组合，长任务与状态变化会累计误差。下一阶段可研究分支表示和动态反馈，本阶段未实现。

## 验证及复现

80项测试全部通过，其中21项新增手写模型测试；包含标量数学参考、多头拆拼、掩码、全屏蔽梯度、位置公式、Post-LN残差、参数独立、白名单、保存加载及无专家推理。日志见outputs/baseline/tests.txt。

安装：`D:\conda-envs\rt\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu`。官方源实际匹配cp313-win_amd64，CPU反传梯度[4,6]正常。依赖快照见dependencies.txt。现有NumPy BLAS与PyTorch的OpenMP运行库冲突，因此数学参考采用纯Python循环，绘图单独进程执行，未修改NumPy或使用KMP_DUPLICATE_LIB_OK。安装时发现原环境FastAPI/pydantic和python-pptx/lxml缺失，与本训练无关，未修复。

复绘已存结果可运行 `python -B -m learning.report`。保留的 [训练图](../../outputs/figures/baseline_training.pdf) 和 [评价图](../../outputs/figures/baseline_evaluation.pdf) 均有 PNG 和 PDF。历史场景预览可添加 `--archived-preview` 重绘。

正式训练首次在第18轮因会话额度中断，记录保存于 interrupted_history.csv。随后使用同一配置和种子从头重跑，36轮正式实验耗时574.23秒，不含首次中断运行。
