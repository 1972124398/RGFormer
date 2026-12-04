# RGFormer · 薄板几何自回归重建

**当前版本：** `v4.1.426 / EC-426`　 **下一轮：** `R77 / EC-427`

RGFormer 从用户已归一化的 XYZ 点云自主生成带厚度的矩形板件。工程包含数据读取与采样、GC/CGC/GRC、Geometry EMA、双记忆、增量 Decoder、D4/Hungarian 无序监督、正式训练、固定集合评价、checkpoint 及独立 JSON/PLY 导出。实现完成不等于模型已经从真实工业数据学会；本包没有真实工业数据库或训练权重。

## 1. 首次安装（Windows PowerShell）

目标：Windows 11、Python 3.11、官方 PyTorch 2.10.0 cu128、RTX 50 系列单卡。解压完整工程，从 `RGFormer` 根目录执行：

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable'); print(torch.cuda.is_bf16_supported(including_emulation=False) if torch.cuda.is_available() else False)"
& $py train.py --version
```

安装依赖时使用同一个 Python；不用激活虚拟环境，不需要运行任何自动下载脚本。正式 GPU 运行需要 CUDA 可用，默认 BF16 配置需要原生 BF16。上述环境仍须在目标机器实测。

**仅 CPU 施工/诊断机器：** 在另一个新虚拟环境中，将 Torch 安装命令替换为 `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`（其中 `python` 使用该虚拟环境的 Python）；然后安装同一份 `requirements.txt`。CPU 不是正式 CUDA 的自动回退。Linux/macOS 使用各自平台可用的官方 wheel，以下示例的 `& $py` 改为虚拟环境的 Python 命令。

`requirements.txt` 中 NumPy、SciPy、PyYAML 是数据/几何/匹配/配置依赖，TensorBoard 用于正式训练日志，plyfile 用于独立 PLY 读回验收。工程自行写 PLY，人工 `diagnose` 不启动正式 TensorBoard 日志。缺少实际所需依赖即报告错误，不自动安装。

## 2. 真实数据与路径

把符合 `RGFormer_DATA_SPEC_v1.1.1.md` 的 SQLite 快照和它引用的 TXT/JSON 文件放在本机，按数据规范保留原配对和路径。默认正式配置已经给出全部模型与训练参数；一般只需在 `config.yaml` 修改以下两个字段（其余内容保持不变）：

```yaml
data:
  database: 'D:/工业数据/板件库/index.sqlite3'
train:
  output: 'D:/训练结果/正式运行 001'
```

这是两个字段的示意，不是用来替换完整配置的 YAML。默认 `data.database` 是 `data/index.sqlite3`；可直接将数据库放到该位置，或填写真实绝对路径。Windows YAML 路径建议使用 `/` 或单引号，避免双引号将反斜杠解释成转义。`data/` 和 `runs/` 是本地工作目录，不应将真实数据或权重纳入源码提交。

路径规则（所有四个入口相同）：

- CLI 的 `--config`、`--checkpoint`、`--input`、`--prediction`、`--reference`、`--output` 相对调用时的工作目录；可使用绝对路径，包含空格或中文时加引号。
- YAML 的 `data.database` 与 `train.output` 相对 YAML 文件所在目录；绝对路径保持绝对。训练显式 `--output` 优先且相对工作目录。
- 不自动查找数据库、不更改当前目录、不展开 YAML 中的环境变量、不复制数据。SQLite 内部的文件定位遵循 DATA_SPEC。
- 正式训练使用新的空 run 目录；独立评价、推理与诊断不能覆盖已有同名结果。失败后查看实际报告，需要重试时换一个新目录。

从其他目录调用同样有效，只需提供脚本和各输入的正确路径，例如 `& $py "D:/工程目录/RGFormer/train.py" --config "D:/工程目录/RGFormer/config.yaml"`（此时 `$py` 必须指向实际 Python 的绝对路径）。

## 3. 先做小容量真实诊断

下列命令都从工程根目录执行（重新打开 PowerShell 时先设置 `$py = ".\.venv\Scripts\python.exe"`）。

人工五样本库，明确指定 CPU 和 EMA 设备，一次真实完整 AdamW/Weight EMA 更新，不生成：

```powershell
& $py diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_cpu_001"
```

目标 GPU 同一小容量路径，明确指定 CUDA：

```powershell
& $py diagnose.py train --config "configs/smoke.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output "runs/diag_gpu_001"
```

`configs/smoke.yaml` 使用包内人工五样本库、64 点小容量及 FP32，不是正式默认容量。`--stage-index` 从 0 开始；`--updates` 是所选阶段的实际更新前缀，不改变该阶段 LR 预算，也不会继承之前阶段的权重。去掉 `--skip-generation` 可观察训练后 raw 自主生成，必要时显式设置 `--timeout-seconds`（仅为失败保护，不是板数上限）。

### 小容量正式整网闭环（目标 CUDA，R75）

安装第 1 节依赖后，用原人工五样本库和完整小容量配置执行正式新 run、固定评价和独立推理：

```powershell
& $py train.py --config "configs/smoke.yaml" --output "runs/smoke_train_001"
& $py evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/smoke_train_001/last.pt" --output "runs/smoke_eval_raw_001"
& $py evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/smoke_train_001/last.pt" --weights ema --output "runs/smoke_eval_ema_001"
& $py infer.py --checkpoint "runs/smoke_train_001/last.pt" --input "examples/database/scans/sample_001.txt" --weights ema --output "runs/smoke_infer_001"
& $py evaluate.py --config "configs/smoke.yaml" --prediction "runs/smoke_infer_001/patches.json" --reference "examples/database/references/sample_001.json" --export-reference --output "runs/smoke_geometry_001"
```

该 run 只训练 2 次完整更新（batch=1、accum=2，共 4 次 draw），阶段末固定评价 K=5。保留原 FP32、小容量结构、EMA、完整 N+1 和 10 秒单样本超时保护。`last.pt` 默认加载 raw；`--weights ema` 选择实际保存的 EMA。只有正式选优成立才产生 `best.pt`。随机短训可能全部 timeout，独立推理此时退出码为 1，已接受 ADD 前缀仍可用于检查 JSON/PLY，但不能算作正常预测或学习成功；若存在上述导出文件，最后一条 JSON 评价仍可执行并按失败语义计分。

没有 CUDA 时，第 3 节的显式 CPU 诊断可运行真实更新；如需 CPU 正式训练链路，在独立的 smoke YAML 中显式设置 `train.device: cpu` 与 `train.ema.device: cpu`，并将数据库路径改为原人工库的绝对路径（不改正式配置）。正式 `train.py` 仍需要实际 TensorBoard；缺失时不会静默使用替身。CPU 上 checkpoint 固定评价及完整导出可由现有 `tests.full_workflow` 调用显式 CPU 接口，正式 `evaluate.py` checkpoint 模式和 `infer.py` 仍选择 CUDA:0。

### 人工单样本学习（R76 已实际复验）

```powershell
& $py diagnose.py learn --config "configs/single_sample.yaml" --device cpu --ema-device cpu --output "runs/learn_single_001"
```

该独立 S=1 配对为原人工 sample_004（64 点、1 板，sample_index=0，厚度中位数 0.025）。配置以 CPU FP32、完整小容量模型、100 次实际更新及每 20 次 raw 固定评价观察真实学习；保留 EMA 更新，但以 raw 评价。`performance.json` 的 `status=completed` 表示诊断训练完成，是否学会应看 `observations` 中正常非空 EOS、板数、C/Q/F 和距离。R32/R56/R76 已实际观察到该人工样本学会；R76 在原 100 次更新配置下第 0/20 次观察超时，第 40/60/80/100 次观察均自主生成 1 板后正常 EOS，C/Q/F 均为 1/1/1。这不是工业泛化或默认容量验收。

`diagnose.py learn` 在初始及每次计划评价完成后直接输出 raw 终止原因、板数（超时明确标为失败前缀）、C/Q/F、归一化距离，以及对应最近一次更新的 Plate/EOS、matched 厚度 MAE、裁剪前梯度范数和 LR。`performance.json` 保留所有 `completed_updates` 及固定评价 `observations` 原始记录；每次观察新增 `training_window`（该观察前实际更新区间的均值、末值与梯度范围，初始观察为 null），`learning_summary` 汇总实际首末更新、观察到的有效非空 EOS 更新及最后完整评价位置。训练损失及 matched 厚度 MAE 来自 AdamW 更新前的 N+1 自身预测 Hungarian 监督，不是自主生成几何误差；生成/距离来自更新后的 raw 权重。不要将失败前缀的板数、空 EOS 或单个低 loss 当成学习成功。诊断不保存正式 last/best/权重，不改变 LR、EOS 或生成预算。

### 正式默认容量的短资源诊断（需真实数据库和目标 GPU）

```powershell
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output "runs/diag_default_001"
```

这会使用正式 YAML 的真实模型、数据、batch/accum、AMP、checkpoint 和阶段 LR 预算，只运行所选阶段的一个完整更新；不保存正式 last/best。不同 GPU/数据库的真实资源需实测。

诊断输出为 `performance.json`，记录实际样本、update、wall_seconds、训练/生成结果及粗粒度 timings。`train.encode`、`train.decode` 分别是实际样本编码和完整 N+1 展开，`match.cost_matrix` 含所有阻塞 D2H 与代价组装；`match.hungarian`、`match.matched_recompute` 分别为匹配与重算。`infer.decode` 是完整 guarded decode，实际步数与已接受 ADD 数见 `generation`。CPU 的 CUDA 时间/显存为 null；CUDA stream elapsed 含可能的 host 空隙，不能作为 kernel 总时长。不要累加重叠父子时间。需要观察真实 SDPA operator 时另起目录加 `--profile-sdpa`，它会扰动时间。

## 4. 正式训练、评价与独立推理

数据库配置好后启动正式新 run。若已修改 YAML 的 `train.output`，可省略 `--output`；否则用以下方式显式覆盖：

```powershell
& $py train.py --config "config.yaml" --output "runs/production_001"
```

实际训练采用 YAML 配置的 device、AMP 和 EMA；不会因 CUDA 不可用自动改为 CPU。正式 `config.yaml` 保持设计默认容量。终端显示实际更新、loss、loss_plate、loss_eos、grad_norm、LR、最近评价和已提交权重路径。`events.jsonl`、`updates.csv`、`evaluations.csv`、`tensorboard/` 记录实际更新/评价步，last/best 只按原正式评价和发布规则保存。查看曲线：

```powershell
& $py -m tensorboard.main --logdir "runs/production_001/tensorboard"
```

已有真实 `last.pt` 后，以其默认 raw 权重做固定集合评价（CUDA:0）：

```powershell
& $py evaluate.py --config "config.yaml" --checkpoint "runs/production_001/last.pt" --output "runs/evaluation_001"
```

正式独立推理（CUDA:0），不需要数据库或参考模型：

```powershell
& $py infer.py --checkpoint "runs/production_001/last.pt" --input "scan.txt" --output "runs/inference_001"
```

两者均可对 last 显式指定 `--weights ema`；best 使用其保存的部署权重，不指定 `--weights`。`--eos-threshold` 是可选的本次阈值覆盖（0 到 1 之间，不含端点）；infer 另支持 `--timeout-seconds`。固定评价使用 checkpoint 保存的评价规则和外部 YAML 明确提供的数据库，不由外部 YAML 覆盖推理配置。

独立诊断实际权重在 CPU 上的生成（只报告，不导出完整推理网格）：

```powershell
& $py diagnose.py infer --checkpoint "runs/production_001/last.pt" --input "scan.txt" --device cpu --output "runs/diag_deploy_cpu_001"
```

如只需比较几何 JSON，无需 CUDA、模型、训练数据库，使用实际 CPU 几何评价；包内样例可立即运行：

```powershell
& $py evaluate.py --config "configs/smoke.yaml" --prediction "examples/geometry/predictions/identical.json" --reference "examples/database/references/sample_001.json" --output "runs/geometry_001"
```

这对样例的期望 C/Q/F=1，距离为 0（见 `examples/geometry/cases.json`）；JSON 评价不会读取 YAML 中的训练/数据库字段。可选 `--export-reference` 输出 `reference.ply`。

**结果解释：** 正式推理的 `run.json` 记录实际终止、步数、板数和权重来源；`patches.json`、`model.ply` 是板件几何及实体网格，可选输入/中面 PLY。EOS（包括空 EOS）是正常结束，timeout、取消、数值或资源失败不是 EOS；保留失败已接受 ADD 前缀只供诊断。固定/JSON 评价输出 `metrics.json`，评价失败或无定义距离不能解释为真实零误差。CLI 参数错误退出码 2，运行失败 1，取消 130，正常完成 0；评价报告完成也不代表所有样本达到非空 EOS。

## 5. 核心功能回归与最终训练就绪

安装依赖后，从工程根目录执行唯一默认核心测试入口：

```powershell
& $py -m unittest -q test_core
```

该入口实际加载 `tests/` 中的现行核心模块，覆盖 DESIGN §11.1 的几何、监督、网络、训练、独立推理和评价输出。缺 CUDA/BF16 或可选读回依赖的对应测试明确跳过；普通功能失败不隐藏。无需用户逐 EC 重跑，最终和真实训练/部署一起确认。历史极端算术与高阶 AD 测试已归档到 Git；不是验收目标。

最终统一待验见 `DEFERRED_VALIDATION.md`。小容量人工训练、真实工业学习和正式容量资源是不同验收层次，不能以测试通过或单次 update 声称收敛。

## 6. 常见启动问题与工程记录

- **缺依赖：** 以实际报错模块为准，在运行脚本的同一虚拟环境安装 README 指定的 wheel/requirements。`--help` 和 `--version` 不要求数值依赖已安装。
- **CUDA 不可用、设备索引或 BF16：** 检查第 1 节的实际输出及配置的 train.device/EMA device；正式 infer/checkpoint evaluate 使用 cuda:0，显式 CPU 诊断请用 diagnose。没有隐藏回退。
- **缺文件/数据库打不开：** 核对错误给出的路径与第 2 节相对路径规则、文件权限及 SQLite 快照配对，不要建立空数据库替代真实快照。
- **输出目录冲突：** 使用新的输出目录，不删除原有权重、报告或占用标记。

各入口参数：`train.py --help`、`evaluate.py --help`、`infer.py --help`、`diagnose.py --help`（以及 `diagnose.py train/learn/infer --help`）。

正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。继续施工以 `AGENTS.md` 和 `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md` 为准。当前状态及近期实际证据见 `PROJECT_STATUS.md`、`CONSTRUCTION_REPORT.md`；唯一活动训练就绪清单见 `DEFERRED_VALIDATION.md`，逐轮旧记录由 Git 追溯。本包保留完整 Git 历史、测试与人工联调材料；目标 Windows/CUDA BF16、正式容量、工业训练与部署、实际 TensorBoard/第三方 PLY 仍需最终统一验收。
