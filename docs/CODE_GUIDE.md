# 代码阅读指南

用冻结验证样本 `validation_00109` 串起整个工程。指令是 “Please grab the yellow object, finally go to the closest object to the left of the yellow cube.” 初始场景为 10×10，机器人在 `(4, 4)`，黄色立方体 `object_0` 在 `(2, 9)`，绿色球 `object_1` 在 `(0, 6)`。这个验证样本提供可观察的示例与评价依据，训练时使用相同表示的训练轨迹。

## 1. 仿真环境

先读 [GridEnvironment](../environment/environment.py) 的 `interaction_positions`、`plan_to_entity`、`snapshot`，再读 [astar](../environment/astar.py) 和 [execute](../environment/actions.py)。输入是地图、机器人、实体以及一个 `Action(name, entity_id)`。规划器给出路径，执行函数更新活环境并返回成败、原因和实际路径。

目标物体所在的格子与机器人可以交互的相邻格是两个概念。A* 在四邻域用 (g+h) 优先扩展，其中 (g) 是已走步数，(h) 是当前点到搜索目标的曼哈顿距离。抓取后物体位置随机器人同步移动，放置时检查当前容器、交互距离与容量。示例的第一个 `MOVE(object_0)` 使机器人到达黄色方块的相邻格，随后 `GRASP` 将物体设为持物。

## 2. 数据生成

按 [generate_dataset.build_sample](../dataset/generate_dataset.py) → [generate_task](../dataset/task_generator.py) → [generate_language / parse_instruction](../dataset/language_generator.py) → [plan / execute_subtask](../dataset/expert_planner.py) 阅读。输入为生成配置、场景和随机数。输出为包含英文指令、场景初态、专家动作、动作前状态与元数据的 JSONL 样本。正式配置和冻结记录见 [V3 manifest](../data/manifest.json)。

[referent_resolver](../dataset/referent_resolver.py) 先以属性、空间条件和占用条件筛选候选，再按指定距离排序，距离比较可用平方欧氏距离。在示例中，第二子任务在抓取后才解析，黄色方块随机器人移动后仍是该子任务的参照实体。而搬运子任务的物体与容器在同一子任务开始时共同锁定。专家规划用仿真器重放并为动作前观测编号，语言反解析用于核验模板语义。

## 3. 数据加载

读 [load_splits、ActionDataset、collate_fn](../learning/data.py)。输入是数据划分、manifest、词表和 batch 样本。读取器校验文件摘要和样本数。训练扩充只替换 `train_file`。DataLoader 对变长源序列及动作序列右侧补 PAD，把每条动作轨迹拆成输入前缀与目标。

示例的专家序列经映射后，目标是 `[MOVE(object_0), GRASP(object_0), MOVE(object_1), EOS]`，Decoder 输入是 `[BOS, MOVE(object_0), GRASP(object_0), MOVE(object_1)]`。位置 (t) 的目标与右移后的前缀同列。若使用 M6，[FeedbackDataset / feedback_collate](../learning/feedback.py) 依据动作前快照构造该位置的输入，损失只覆盖选中的目标位置。

## 4. 输入编码

读 [Tokenizer.encode](../learning/tokenizer.py)、[model_input](../dataset/state_codec.py) 和 [encode_entities / EntityTransformer.source_features](../models/entity_encoder.py)。输入只包含指令和场景观测，正式标签及专家解析独立保留。M2 给语言词和状态序列 token 编号，形状为 `[B,S]`。M5-B 的语言词占一行，每个地图、机器人、实体或障碍也各占一行，形状为 `[B,S,23]`。

语言行直接走词嵌入。实体行将类型、ID、颜色、形状、归属、持物、交互对象等类别嵌入与数值列拼接，通过线性层投影到 `D=64`。位置按地图大小归一化，容器成员位记录其中有哪些物体。示例的黄色方块在神经网络里体现为颜色和形状嵌入、实体 ID 以及坐标数值，预测端需要从语言及观测中关联这些字段。

## 5. 手写 Transformer

读 [PositionalEncoding、MultiHeadAttention、EncoderLayer、DecoderLayer、Transformer](../models/transformer.py)，然后读 [DualBranchTransformer.encode](../models/dual_branch.py)。输入是源嵌入、动作前缀和可选掩码。静态 Encoder 产出 memory，Decoder 把每个前缀位置映射为隐状态。Pointer 模型还从 memory 收集实体候选。

- **Embedding 和位置**。源输入与动作 token 各查各自的嵌入表。嵌入按 `sqrt(D)` 缩放，再加以不同频率生成的 sin/cos 位置向量。M5-B 在按语言和实体分流前保留原位置。
- **Q、K、V 与多头**。三个独立线性投影把输入映射为 Q、K、V。拆成 `H` 个头后，Q 为 `[B,H,Lq,D/H]`，K/V 为 `[B,H,Lk,D/H]`。每头计算 `softmax(Q @ K.T / sqrt(D/H)) @ V`。概率沿键维归一化，缩放抑制高维点积过大。各头输出拼接并线性映射回 `[B,Lq,D]`。
- **Padding 和因果掩码**。键 Padding Mask 为 `[B,Lk]`，防止注意力读到补齐项。Decoder 的 `[T,T]` 上三角因果 Mask 排除未来动作。两者广播为 `[B,H,Lq,Lk]` 并屏蔽相应分数，整行全部屏蔽时将对应概率归零。
- **Encoder、Decoder 与 Cross-Attention**。Encoder 自注意力的 Q/K/V 来自同一序列。M5-B 分别编码语言与实体，双向融合用语言 Q 读实体 K/V、实体 Q 读语言 K/V。Decoder 先对已见动作自注意，再用 Decoder 的 Q 读取融合后的 Encoder K/V。
- **残差与归一化**。子层采用 `LayerNorm(x + Dropout(sublayer(x)))`。前馈层逐位置变换，残差维持原表示的信息通路，归一化控制各位置特征尺度。

M6 的 [DynamicFeedbackTransformer.embed_source](../models/dynamic_feedback.py) 按实体键对齐 [B,S,46] 的初态和当前态后，在加位置之前用 `E0 + W(Et − E0) + b` 融合实体行。M5-B 使用静态初态记忆；当前 M7 只在执行时用实时物理状态检查动作。

## 6. Pointer

读 [entity_memory 与 PointerActionHead.forward](../models/pointer.py)。输入为 Decoder `[B,T,D]`、按 ID 收集的实体向量 `[B,10,D]` 与存在掩码 `[B,10]`。输出为 `[B,T,21]` 的动作词表联合对数概率。动作类型头输出 MOVE、GRASP、RELEASE、RETURN、EOS，MOVE 与 GRASP 再各自用隐状态投影查询实体键。

候选过滤先处理实体存在性，GRASP 的候选只包括物体。指定实体的动作按 `log P(type) + log P(entity | type)` 拼回原词表，RELEASE、RETURN、EOS 直接使用类型概率。示例的 `MOVE_object_0` 与 `MOVE_object_1` 是两个单独的联合候选，当前持物是否合法由后续 M7 判断。

## 7. 损失函数

读 [batch_logits / token_loss](../learning/data.py) 和 [train_epoch](../train.py)。输入是预测 `[B,T,V]` 与监督 ID `[B,T]`。交叉熵先归一化 M2、M3 的分类分数。Pointer 已返回联合对数概率，使用负对数似然。PAD 目标从损失中排除，训练将非 PAD 位置损失之和除以有效 token 数后反传。

在示例中，Decoder 读到专家 `GRASP(object_0)` 后，下一列监督是 `MOVE(object_1)`。M6 用该动作之前的状态只监督这一列，避免将该状态用于更早的动作列。

## 8. 训练

读 [run_experiment / save_checkpoint](../train.py) 和 [build_model](../models/__init__.py)。输入为配置、词表、训练轨迹与验证轨迹。模型构造器根据 architecture 选择同一工程的实现。训练逐 batch 前向、计算损失、反向、裁剪梯度，再按模型配置使用 AdamW 更新。

输出包括训练历史、验证结果、按 TSR、EM、负验证 loss 选出的最佳权重，以及含优化器和随机数状态的断点。保存的最佳权重内含架构和词表，`load_checkpoint` 由这两项重建模型。任一训练样本的 `[BOS,…]` 前缀用于并行监督，示例验证轨迹用于生成后的独立评价。

## 9. 自回归推理

读 [Transformer.greedy_decode](../models/transformer.py) 与 [evaluate.predict](../evaluate.py)。输入语言、初态和 `BOS`，静态模型只编码一次源序列。每步把已预测的动作前缀送入 Decoder，从末列选下一动作，并将所选动作加入前缀。静态历史生成在 EOS 或步数上限停止。M7 的成对对照让两种模式都按同一仿真终止条件执行。

示例中，两种解码均先预测 `MOVE(object_0)` 和 `GRASP(object_0)`。到第三步，模型的最高分仍为 `MOVE(object_0)`。这一结果来自同一个 M5-B D5000 checkpoint。

## 10. 物理约束

读 [physics_constraint.rollout / check_physics](../learning/physics_constraint.py)。输入为语言、初态、M5-B 与每步的真实仿真环境。每个候选动作在独立环境副本上调用 `execute`，非法的联合动作分数置为负无穷，然后对其余分数取 argmax。选中动作在当前环境真正执行，执行结果与试执行逐步核对。EOS、物理失败、无候选或最多 32 步会终止。

第三步尝试移动至正在持有的 `object_0` 会返回 `TARGET_IS_HELD`。M7 屏蔽该候选，选择 `MOVE(object_1)` 后预测 EOS。这一检查依据执行规则与模型分数。访问已满容器本身合法，持物时也可以 EOS。

## 11. 任务评价

读 [task_evaluator.evaluate](../dataset/task_evaluator.py) 与 [prediction_record / summarize](../evaluate.py)。输入为初态、预测动作及独立的结构化评价任务。评价器用规则解析子任务目标并重放预测，输出是否完成、完成子任务数、失败原因以及状态轨迹。物理非法来自执行器，TSR 看最终语义任务完成，EM 则比较预测与专家动作序列是否逐项相等。

示例的 M7 序列为 `MOVE(object_0) → GRASP(object_0) → MOVE(object_1) → EOS`，两个子任务都完成。相同终止口径下 Greedy 止于第三步物理失败。机器可读样例与结果见 [M7 配对案例](../outputs/m7/cases.json)。
