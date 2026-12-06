# RobotTransformer

基于手写 Transformer 的自然语言机器人任务规划研究。模型将**英文指令与结构化栅格环境**映射为离散动作序列，支持实体级编码、双向交叉注意力、指针机制，以及推理阶段的物理约束过滤。

本项目使用二维仿真环境和离散高层动作，未包含真实机器人控制或视觉感知系统。

## 快速开始

要求 Python 3.13。已在 Windows / Python 3.13 / PyTorch 2.15.0 CPU 环境验证；其他平台由 GitHub Actions 提供运行检查，尚未在本地验证。

```sh
python -m venv .venv
```

激活环境（Windows PowerShell）：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B scripts/check_public.py
python -B train.py --config configs/quickstart.yaml --experiment baseline
python -B scripts/predict_example.py --constrained
```

小样例包含32条训练样本和8条验证样本。训练2轮以检查加载、前向/反向、保存和推理流程，**不代表论文实验结果**。模型可能生成错误动作；物理约束只过滤环境规则不允许的动作，不保证任务成功。

输出写入 `outputs/quickstart/`，默认不会提交至 Git。重复实验请在配置中换用新的输出目录；需要断点恢复时添加 `--resume`。

也可用 `conda env create -f environment.yml`、`conda activate rt` 创建历史实验依赖环境。该配置保留已验证的 PyTorch CPU 版本；普通安装的版本范围见 `requirements.txt`。

## 方法与入口

| 模块 | 位置 | 作用 |
| --- | --- | --- |
| 仿真与路径规划 | [environment](environment/) | 栅格状态、A*、动作执行规则 |
| 数据与专家 | [dataset](dataset/) | 指令生成、目标解析、专家规划、独立语义评价 |
| 模型 | [models](models/) | 手写 Transformer、实体编码、Pointer、双向融合 |
| 训练 | [train.py](train.py) | 教师强制、模型选择、精确断点恢复 |
| 推理与评价 | [evaluate.py](evaluate.py) | 动作预测、任务成功率、非法动作统计 |
| 物理约束 | [physics_constraint.py](learning/physics_constraint.py) | 当前状态下过滤联合动作候选 |
| 实验配置 | [configs](configs/) | M2–M7 历史配置及可独立运行的 quickstart |
| 测试 | [tests](tests/) | 环境、数据、注意力、指针和恢复逻辑 |
| 小型示例 | [examples](examples/) | 可公开分发的合成数据子集与 manifest |

建议按 [代码阅读指南](docs/CODE_GUIDE.md) 阅读，再查看 [模型版本](docs/MODEL_VERSIONS.md) 与 [实验索引](docs/EXPERIMENT_INDEX.md)。这些历史文档中的完整数据、模型权重及 outputs 链接属于本地实验资产，不随源码包分发。

## 完整实验与可复现范围

源码仓库包含代码、配置、文档和小型样例。**不包含**完整数据、训练权重、断点、逐样本预测、历史压缩包、论文 LaTeX 工作稿或其临时文件。已有实验产物保留在作者本地，未提供公开下载地址。

可生成新的完整数据，然后训练基础 M5-B：

```sh
python -B -m dataset.generate_dataset --config configs/dataset.yaml --output data
python -B train.py --config configs/m5b.yaml --experiment baseline
```

注意：生成器会写入目标目录，请在新克隆的仓库执行；有本地冻结数据时，应指定另一个输出目录，并同步修改训练配置中的 `data_dir`。不同依赖版本生成的新数据不保证与历史冻结文件逐字节相同。

D5000/D10000 配置另外依赖 `data/expanded/` 和已登记的基础词表；M6/M7 与论文图重绘还依赖历史权重。仅有源码不足以逐项复现已发表在文档中的历史数字。运行历史脚本前先阅读对应报告中的前置条件和输出路径。

## 已记录的实验结果

900条独立测试样本中，同分布测试占300条：

| 模型 | 训练样本量 | 同分布任务成功率 |
| --- | ---: | ---: |
| 标准 Transformer（M2-50） | 2000 | 7.33% |
| M5-B | 2000 | 23.00% |
| M5-B | 5000 | 34.00% |
| M5-B | 10000 | 31.67% |
| M5-B + M7 物理约束 | 5000 | 34.00% |

M7 在这900条测试中将物理非法序列从47条降为0条，但未提高各类别任务成功率。长时序任务仍是主要限制。结果口径和局限见 [最终评价报告](docs/reports/final_evaluation_report.md)；这些数字来自历史实验，未由 quickstart 重新计算。

## 测试与图表

`python -B scripts/check_public.py` 运行不依赖完整数据或权重的公开测试子集，并解析 Python 源码检查语法。GitHub Actions 另运行小样例训练与推理。

`python -B -m unittest discover -s tests -v` 是完整本地测试入口；部分测试必须具备冻结数据、扩充数据及历史实验输出，不能在仅有源码的克隆中直接运行。

[论文绘图脚本](learning/paper_figures.py) 从真实权重提取交叉注意力、从 CSV 日志绘制数据规模曲线。其输入资产未随源码分发，不会用合成注意力替代真实结果。

## 上传 GitHub

上传准备说明见 [GITHUB_UPLOAD.md](docs/GITHUB_UPLOAD.md)。`.gitignore` 已排除数据、权重、训练产物、机器配置与临时文件；这些文件仍保留在本地。

本仓库暂未指定开源许可证。公开托管不等于授予复用许可；维护者确定授权方式后再添加 LICENSE。
