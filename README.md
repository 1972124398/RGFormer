# RGFormer

RGFormer 将数据方已归一化的不完整工业 XYZ 点云分解为变长的矩形薄板集合（中面中心、右手旋转矩阵、完整长度、宽度和厚度），用于推断对象的完整主体结构，而不是复刻精细 CAD 或仅拟合可见表面。

**软件版本：0.2** · 模型架构 9 · 部署 checkpoint schema 5 · 完整恢复 schema 2 · 数据及几何 JSON schema 1。

## 功能与边界

| 功能 | 当前实现 |
| --- | --- |
| 完整观测 | 原始 TXT 的全部合法 XYZ 记录（含重复、单点及变长对象）在 CPU 组织为自适应互斥空间叶；每条记录实际进入共享可学习 MLP、全叶均值与有符号逐通道峰值归约。FP64 累加、首胜者及逐块一阶 VJP 保留学习路径；Token 容量和 `compute.stem_point_chunk` 不限制原始点数。 |
| 几何网络 | 同集合多尺度几何卷积、GRC 层级 Encoder、完整成员正权重压缩及活质心、细/粗 Observation Memory 和连续参考 Structure Memory。各序列只编码一次，Decoder 串联两银行并复用固定 K/V。 |
| 板件与监督 | 6D 右手旋转（局部 FP64 正交化）、FP32 正尺寸 Softplus、完整厚度；N 个参考板对应 N 次自身预测 ADD 和一次终止 EOS 监督。一次 CPU FP64 Hungarian 求解离散匹配，选中的活 FP32 几何重算 D4 代价及梯度；四角均值防止中间和溢出，样本内损失均值采用 FP64 累加后返回 FP32。参考几何不进入历史。 |
| 自主生成 | 读取完整预测历史，逐步提交实际 ADD 或 EOS。无人工板数上限、去重或修板；非 EOS 结束是失败，保留已提交前缀用于诊断。独立时间保护可配置，不能立即抢占原生算子。 |
| 正式评价与选优 | CPU FP64 有限矩形中面覆盖、共面 first-cover 面积积分、含厚度的材料并集 IoU、逐参考板等权局部覆盖、匹配与额外重复诊断。固定 K 槽保留失败零质量；五维 `object-half-up-local-fraction-v1` 排序按主 F、材料 IoU、局部覆盖、有效非空完成数、额外重复数负值严格比较。 |
| 训练与恢复 | 稳定 SQLite 快照、均匀有放回记录抽样、样本等权更新、原生 AdamW、分阶段调度、Weight EMA。可提供独立验证快照；`last.pt`/`best.pt` 为部署权重，`resume.pt` 保存完整续训状态并协调实际提交。 |
| 部署与诊断 | Windows 原生 Python/官方 PyTorch wheel；单件、目录批量推理、checkpoint 固定评价、JSON 几何评价及 train/learn/infer 诊断。JSON、实体及可选中面 PLY 在输入归一化坐标系输出。 |

以上为当前源码行为和设计契约，不代表实际工业训练已收敛。压缩并非无损；轴向分区并非任意旋转不变；有限几何积分并非精确布尔体积。不完整 XYZ 不能唯一确定隐藏结构、真实厚度或物理分板。真实 Windows/CUDA、联合资源和独立工业质量仍需验收，见 [验证状态](docs/validation.md)。

## 快速开始

已有项目内置 runtime 时，在仓库根目录执行 `.\runtime\run.ps1 runtime/check_runtime.py` 检查环境。检查通过后，直接用 `.\runtime\run.ps1 train.py --version` 或将下文 `$py` 设为 `.\runtime\python\python.exe`，跳过创建环境和安装依赖的步骤。

从解压后的 `RGFormer/` 根目录，在 Windows PowerShell 中执行。下面是明确选择 CPU 的小容量功能诊断；正式 CUDA/BF16 安装与使用见 [训练与推理指南](docs/training.md#1-首次安装windows-powershell)。

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py train.py --version
& $py diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/quickstart"
```

该命令使用人工五样本 SQLite 库和 16 个 Stem Token 的 FP32 小容量模型，运行一次真实完整优化更新；每个被抽取对象的原始点数不受 Token 容量限制。`performance.json` 中 `geometry_encodings` 提供真实布局、参与首级归约的记录数、Token 和双记忆计数；`--geometry-positions` 可额外记录实际位置及来源。诊断不发布正式权重。输出目录每次使用新名称。

若需要正式小容量训练、部署、评分，可继续执行（正式训练需要真实 TensorBoard）：

```powershell
& $py train.py --config "configs/smoke.yaml" --device cpu --ema-device cpu --output "runs/cpu_train_001"
& $py evaluate.py --database "examples/database/index.sqlite3" --checkpoint "runs/cpu_train_001/last.pt" --device cpu --output "runs/cpu_eval_001"
& $py infer.py --checkpoint "runs/cpu_train_001/last.pt" --input "examples/database/scans/sample_001.txt" --device cpu --timeout-seconds 10 --output "runs/cpu_infer_001"
```

在实际 `last.pt` 发布后才能运行后两条命令。小容量随机短训可能全部超时、没有合格 best；不能据此宣称模型学会自主终止。独立评价完成不代表每个对象 EOS；推理若非 EOS 则返回失败，已发布的几何前缀仅供诊断。

无需模型权重也可以用内置已知几何对照直接执行 CPU 评价：

```powershell
& $py evaluate.py --config "configs/smoke.yaml" --prediction "examples/geometry/predictions/identical.json" --reference "examples/database/references/sample_001.json" --output "runs/geometry_001"
```

该对照的期望主 C/Q/F=1、材料 IoU=1、距离为 0；这不是模型预测质量测试。

## 正式训练与部署

1. 按 [数据规范](docs/data-spec.md) 准备稳定训练 SQLite 快照及完整 TXT/参考 JSON。独立验证库须由数据方确保原始对象与增强样本隔离，且具备不同数据库 ID。未指定独立验证库时只进行训练内评价。
2. 按 [训练与推理指南](docs/training.md) 安装目标环境，复制 `config.yaml` 为本地配置，指定真实 `data.database`、可选 `data.validation_database`、设备与新输出目录。`configs/large-8gb.yaml` 与 `configs/large-pilot.yaml` 分别为同一大容量模型的长训/短训模板，不代表当前全点实现已满足 8 GiB 显存；先按 [训练前检查](docs/preflight.md) 实测。
3. 先做单样本学习、真实代表性小库、完整容量诊断和短正式训练，再确定长训预算、容量、运行资源及评价协议。不得用减少原始点数、隐藏失败或临时改变固定选优规则替代实际质量验收。

```powershell
& $py train.py --config "config.local.yaml" --output "runs/production_001"
# 若原运行中断并已提交完整 resume.pt：
& $py train.py --resume "runs/production_001/resume.pt"
# 若存在实际部署权重：
& $py infer.py --checkpoint "runs/production_001/last.pt" --input-dir "data/normalized scans" --device cuda:0 --timeout-seconds 120 --output "runs/batch_inference_001"
```

新 run 可用 `--validation-database`、`--device`、`--ema-device`、`--output` 覆盖对应 YAML 字段；不自动改变 AMP 或 EMA 开关。恢复只能从原运行目录读取 `resume.pt`，不接受新配置或覆盖项。last 默认 raw，可选 `--weights ema`（须保存 EMA）；best 使用自身权重。架构 1–8、旧部署 schema 与旧 resume schema 不兼容；不能仅凭文件扩展名或同架构号保证任意历史配置/协议兼容。旧 `data.num_points`、`data.sampling`、`geometry` 尺寸下限段及阶段 `data` 覆盖不是合法配置。

批量推理一次加载权重、逐件独立处理目录直接 TXT；单件以最后发布的 `run.json` 为交付边界，批次最后发布 `batch.json`。首次 Ctrl+C 为协作取消，第二次可立即打断，不能保证完整输出。正常空 EOS 仍可能几何错误；任何批次失败不计作全部成功。详见 [使用指南](docs/training.md#4-正式训练评价与独立推理)。

## 文档与工程结构

| 路径 | 职责 |
| --- | --- |
| [docs/design.md](docs/design.md) | 正式数学、模型、训练、评价、配置及接口 |
| [docs/data-spec.md](docs/data-spec.md) | XYZ、薄板 JSON、SQLite、数据方职责 |
| [docs/training.md](docs/training.md) | Windows 安装、实际命令、诊断、训练、恢复和部署 |
| [docs/preflight.md](docs/preflight.md) | 真实数据、资源、学习及独立验收操作 |
| [docs/validation.md](docs/validation.md) | 软件功能证据与当前尚待验证的事项 |
| `rgformer/` | 正式模型、数据、训练、评价、生成及文件接口 |
| `config.yaml`、`configs/` | 基础默认配置、长训/短训模板及人工诊断配置 |
| [examples/](examples/README.md) | 人工配对数据库、几何对照及样例说明 |
| `test_core.py`、`tests/` | 维护中的统一代表性功能回归 |

五个命令行入口为 `train.py`、`infer.py`、`evaluate.py`、`diagnose.py` 和 `prepare_small_database.py`。所有入口支持 `--help`、`--version`，不需要为此加载数值依赖。主要 Python 接口按模块职责划分，见 [使用指南](docs/training.md)。

在根目录使用 `python -m unittest -q test_core` 运行统一代表性回归。人工样例与实际整网链路只验证相应软件功能，不能替代目标平台、工业数据和独立泛化验收。反馈信息见 [贡献指南](CONTRIBUTING.md)。

源码包不附带机器专用 YAML、虚拟环境、真实数据或运行产物。本地配置使用 `config.local.yaml`、`config.*.local.yaml` 或 `configs/*.local.yaml`；从 `configs/` 复制模板时优先保留在同目录，避免改变相对路径解析基准。内置三个 SQLite 样例及其引用文件随源码完整交付。

## 许可证

[Apache License 2.0](LICENSE)。第三方依赖遵循各自许可证。
