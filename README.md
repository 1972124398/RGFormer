# RGFormer · 薄板几何自回归重建

**当前版本：** `v4.1.432 / EC-432`　 **原施工计划：** R01–R80（至 EC-430）已结束；EC-431–432 为单项部署功能续作。

**软件就绪状态：** 见 `PROJECT_STATUS.md`。本包为完整源码交付，不是已训练权重，也不代表目标 GPU、工业学习或最终几何质量已经验收。

RGFormer 从用户已归一化的 XYZ 点云自主生成带厚度的矩形板件。工程包含数据读取与采样、GC/CGC/GRC、Geometry EMA、双记忆、增量 Decoder、D4/Hungarian 无序监督、正式训练、固定集合评价、checkpoint 及独立 JSON/PLY 导出。实现完成不等于模型已经从真实工业数据学会；本包没有真实工业数据库或训练权重。

### 实机启动顺序

首次使用时，从工程根目录按以下顺序操作；已有 CPU 人工联调记录无需重做。

| 顺序 | 操作入口 | 何时继续 |
|---|---|---|
| 1 | §1 安装、确认实际 CUDA/BF16，§5 现有核心测试一次 | 所需依赖可用；无阻止实际训练的普通功能错误 |
| 2 | §3 小容量正式 `train.py`、固定 `evaluate.py`、独立 `infer.py` | 实际 update、日志、last 及部署/失败语义正确；短随机模型未学会并不等于软件错误 |
| 3 | §3 准备 1–3 条真实配对，`diagnose.py learn` 与独立正式小库 run | 检查自主 EOS、板数、C/Q/F、距离、厚度和可视化；真实学习问题据实际数据定位 |
| 4 | §2 配置代表性真实数据库，§3 正式默认容量一次完整窗口 | 实测 GPU 显存、耗时、数据供给和长 N 资源，确认原正式容量可运行 |
| 5 | §4.1 独立短正式 run 与真实权重部署 | 观察真实日志、完整固定评价、last/best 与几何输出；确认无启动阻塞 |
| 6 | §4.2 新正式生产 run | 完成必要实机联调后启动；继续根据真实学习曲线和几何结果判断训练质量 |

只有 `DEFERRED_VALIDATION.md` 是活动待验清单，以上是执行顺序，不是另设验收项目。目标环境、真实配对或显存暂不具备时，先完成可运行部分并记录缺口。不得把诊断替代正式训练、把已发布 best 当成学会，或用改变正式 EOS/损失/模型容量来绕过实际阻塞。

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

这是两个字段的示意，不是用来替换完整配置的 YAML。默认 `data.database` 是 `data/index.sqlite3`；可直接将数据库放到该位置，或填写真实绝对路径。Windows YAML 路径建议使用 `/` 或单引号，避免双引号将反斜杠解释成转义。`data/` 和 `runs/` 是本地工作目录，不应将真实数据或权重纳入源码提交。也可从工程根目录将 `config.yaml` 复制为 `config.local.yaml` 后修改副本，所有后续正式命令的 `--config` 改为该文件；根目录的 `config.local.yaml`、`config.*.local.yaml` 及 `configs/*.local.yaml` 已加入 Git 忽略规则，避免误提交本机路径。

路径规则（训练、评价、推理、诊断入口）：

- CLI 的 `--config`、`--checkpoint`、`--input`、`--prediction`、`--reference`、`--output` 相对调用时的工作目录；可使用绝对路径，包含空格或中文时加引号。
- YAML 的 `data.database` 与 `train.output` 相对 YAML 文件所在目录；绝对路径保持绝对。训练显式 `--output` 优先且相对工作目录。
- 训练、评价、推理和诊断不自动查找数据库、不更改当前目录、不展开 YAML 中的环境变量、不复制数据。SQLite 内部的文件定位遵循 DATA_SPEC。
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

没有 CUDA 时，第 3 节的显式 CPU 诊断可运行真实更新；如需 CPU 正式训练链路，在独立的 smoke YAML 中显式设置 `train.device: cpu` 与 `train.ema.device: cpu`，并将数据库路径改为原人工库的绝对路径（不改正式配置）。正式 `train.py` 仍需要实际 TensorBoard；缺失时不会静默使用替身。EC-431 起可通过 `evaluate.py --checkpoint ... --device cpu` 和 `infer.py --device cpu` 直接使用同一严格加载、固定评价和完整导出后端；默认仍为 CUDA:0，不自动回退、不改变已保存 AMP。具体命令见 §4.3。

### 人工单样本学习（R76 已实际复验）

```powershell
& $py diagnose.py learn --config "configs/single_sample.yaml" --device cpu --ema-device cpu --output "runs/learn_single_001"
```

该独立 S=1 配对为原人工 sample_004（64 点、1 板，sample_index=0，厚度中位数 0.025）。配置以 CPU FP32、完整小容量模型、100 次实际更新及每 20 次 raw 固定评价观察真实学习；保留 EMA 更新，但以 raw 评价。`performance.json` 的 `status=completed` 表示诊断训练完成，是否学会应看 `observations` 中正常非空 EOS、板数、C/Q/F 和距离。R32/R56/R76 已实际观察到该人工样本学会；R76 在原 100 次更新配置下第 0/20 次观察超时，第 40/60/80/100 次观察均自主生成 1 板后正常 EOS，C/Q/F 均为 1/1/1。这不是工业泛化或默认容量验收。

`diagnose.py learn` 在初始及每次计划评价完成后输出整个固定集及各对象的 raw 终止原因、板数（超时明确标为失败前缀）、C/Q/F、归一化距离，以及对应最近一次更新的 Plate/EOS、matched 厚度 MAE、裁剪前梯度范数和 LR。`performance.json` 保留所有 `completed_updates` 及固定评价 `observations` 原始记录；每次观察新增 `training_window`（该观察前实际更新区间的均值、末值与梯度范围，初始观察为 null），`learning_summary` 汇总实际首末更新、观察到的有效非空 EOS 更新及最后完整评价位置。训练损失及 matched 厚度 MAE 来自 AdamW 更新前的 N+1 自身预测 Hungarian 监督，不是自主生成几何误差；生成/距离来自更新后的 raw 权重。不要将失败前缀的板数、空 EOS 或单个低 loss 当成学习成功。诊断不保存正式 last/best/权重，不改变 LR、EOS 或生成预算。

### 少量配对对象变长学习（R77）

`configs/variable_length.yaml` 是独立诊断配置：复用 R76 的完整小容量结构、64 个采样槽、FP32、batch=1、accum=1、seed=42、原 LR/EMA/阈值，360 次实际更新，每 120 次及阶段末 raw 固定评价。`evaluation.sample_count: 3` 可覆盖所有 S=1–3 对象（实际 K=min(3,S)）。该配置的默认路径是 `examples/variable_length/index.sqlite3`，其中三个原人工对象的参考板数分别为 1、2、2，未新增几何文件。

先使用人工配对直接体验变长训练及完整固定集观察：

```powershell
& $py diagnose.py learn --config "configs/variable_length.yaml" --device cpu --ema-device cpu --output "runs/learn_variable_fixture_001"
```

**准备真实小库（实际配对由用户提供，不需修改源码）：** 选择 1–3 条已按 DATA_SPEC 归一化且 TXT/JSON 坐标一致的对象，尽量覆盖不同参考板数、几何布局、厚度；输入必须是真实配对，不能将未配对、漏标或重复标注当成正确参考。漏板和重复预测通过真实生成与几何评价观察。每一条 `--pair` 由样本 ID、TXT、参考 JSON 三个参数组成，使用引号保护中文或空格路径。以下为两条的示例，换成真实文件位置即可；三条时再加一条 `--pair`，单条时删除第二条。

```powershell
& $py prepare_small_database.py --output "data/real_small_001" --pair "object_A" "D:/工业数据/A/scan.txt" "D:/工业数据/A/reference.json" --pair "object_B" "D:/工业数据/B/scan.txt" "D:/工业数据/B/reference.json"
Copy-Item "configs/variable_length.yaml" "configs/variable_length.local.yaml"
```

准备入口创建**不存在的新目录**，逐条原样复制 TXT/JSON 到 `scans/000.txt`、`references/000.json` 等连续索引名；以生产解析器读取复制后的点云、参考几何与 FP32 训练转换，统计所有参考板（而不是先逐对象取中位数）的全局归一化厚度中位数，发布 DATA_SPEC schema-1 的独立 `index.sqlite3`、新唯一 `database_id` 及连续 `sample_index`。不自动匹配、不重新归一化、不修改原大库；不验证物理配对是否正确，配对及坐标语义仍由数据方保证。输出中列出 ID、点数、N 和复制后路径。创建成功后运行期间保持小库不变，新的内容使用新目录重新准备，不复用旧 ID。

在 `configs/variable_length.local.yaml` **只修改相应字段**（不要用下面片段覆盖整个 YAML）：

```yaml
data:
  database: ../data/real_small_001/index.sqlite3
train:
  device: cuda:0
  ema:
    device: cuda:0
  output: ../runs/real_small_train_001
```

真实小库仍默认小容量 FP32；此处不是正式默认容量，也没有自动 CPU 回退。需要更完整点云输入或不同训练预算时，按实际对象在独立配置中调整 `data.num_points`、`train.stages[0].updates`、`train.eval_every_updates`，记录实际设置；不以参考板数改变生成停止条件。若 CPU 诊断，则显式指定 CPU/EMA CPU；不要让过小采样容量遮盖真实几何。

```powershell
& $py diagnose.py learn --config "configs/variable_length.local.yaml" --device cuda:0 --ema-device cuda:0 --output "runs/learn_real_small_001"
```

`learn` 要求独立 S=1–3 快照且固定评价覆盖全部对象（`evaluation.sample_count >= S`）；原 S=1 配置不变。固定集使用原 `evaluate_fixed`，不额外抽样、不丢失败对象；JSON 保留每次完整评价和每个样本的身份、板数、生成状态、C/Q/F、距离。`learning_summary` 的原 `observed_nonempty_eos_updates` 表示至少一个对象获得有效非空 EOS（S=1 语义不变），新增 `observed_all_nonempty_eos_updates` 以及 `per_sample` 各对象观察历史与末次结果。前者绝不是所有对象学会的证据。终端显示较少/相同/较多预测板数及未成功评分的数量。只有正常 EOS 且可评价的板数才进入正式 count 比较，空 EOS 属于零板，超时前缀不算多板预测。板数相同也可能存在漏板与重复板同时发生，不能仅凭 count 判定；结合 C（覆盖）/Q（质量）、距离和实际几何查看。matched 厚度 MAE 为更新前 N+1 训练匹配误差，不能代替自主生成的厚度精度。

**真实权重与可视化：** `diagnose learn` 不保存权重，也不作为正式选优。安装真实 TensorBoard 后，使用同一独立配置另起正式训练 run（新初始化，不是诊断续训），再由原正式入口逐对象独立推理和 JSON 评价。下方选择 sample_index=0，其余对象将 `000` 换为 `001`/`002`，使用不同的新输出目录；推理退出 1 时若 `patches.json` 已发布，仍可执行几何评价，但失败前缀不评分。

```powershell
& $py train.py --config "configs/variable_length.local.yaml" --output "runs/real_small_train_001"
& $py evaluate.py --config "configs/variable_length.local.yaml" --checkpoint "runs/real_small_train_001/last.pt" --output "runs/real_small_eval_raw_001"
& $py infer.py --checkpoint "runs/real_small_train_001/last.pt" --input "data/real_small_001/scans/000.txt" --output "runs/real_small_infer_000"
& $py evaluate.py --config "configs/variable_length.local.yaml" --prediction "runs/real_small_infer_000/patches.json" --reference "data/real_small_001/references/000.json" --export-reference --output "runs/real_small_geometry_000"
```

`model.ply`、`midplanes.ply`（配置启用时）、`input_xyz.ply`（配置启用时）与 `reference.ply` 可在支持 PLY 的查看器中同坐标系叠加；`patches.json` 给出各预测板长度/宽度/厚度/姿态，参考 JSON 提供相同语义的参数。对少量对象的自主板数、漏板、重复板和厚度逐项查看，不把小库拟合当成工业泛化，不为得到 best 修改正式选优规则。真实数据、目标设备与正式日志/第三方 PLY 待读回的状态统一见 `DEFERRED_VALIDATION.md`。

### 正式默认容量的短资源诊断（R78；目标 GPU 与真实数据库待实测）

先按第 2 节把 `config.yaml` 的 `data.database` 指向真实代表性快照。保持原 8192 采样槽、正式模型、BF16、batch=1、accum=4、checkpoint（encoder/structure/decoder 均启用）及 EMA 设备，不用小容量 YAML 代替资源验收。

```powershell
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output "runs/diag_default_001"
```

这会使用正式 YAML 的真实模型、数据、batch/accum、AMP、checkpoint 和阶段 LR 预算，只运行所选阶段的一个完整更新（默认阶段 0 的 3000-update LR 预算不变）；不保存正式 last/best。终端直接显示所完成窗口的实际 draw、micro-batch、参考 N 范围/总数、有效点数/采样槽、loss/Plate/EOS、裁剪前 grad_norm、LR、EMA 状态、wall time、各阶段 host scope 时间及可用的 CUDA stream/allocator 峰值。各 scope 有重叠，不能相加；CUDA allocator 指被测设备的 PyTorch 分配器，不是整卡占用。CPU 不伪造 CUDA 数字。R78 已在 Linux 显式 CPU BF16 用原默认 33,642,375 参数网络与人工五样本库完成真实完整更新（4 个 micro-batch、4 个 draw、4 个 sample backward、1 次 AdamW/EMA 更新）。人工输入实际仅 3–100 个有效点，不能代表工业点云或目标 GPU 的速度、显存和长 N 历史资源。

如需同时观察训练后 raw 自主生成，用新的输出目录去掉 `--skip-generation`，显式提供运行保护（单位秒，不是生成板数上限）：

```powershell
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --timeout-seconds 120 --output "runs/diag_default_generation_001"
```

`train` 诊断的 raw 生成只测真实终止、尝试步数、接受板数与时间，不做几何评分或正式 best。超时/空 EOS 与正常非空 EOS 应区分；生成失败不抹去已经完成的 update 记录，CLI 保持原失败退出码。代表性长 N、真实数据读入、worker RSS/缓存和固定评价资源仍需目标设备实测，见唯一待验清单。

诊断输出为 `performance.json`，记录实际样本、update、wall_seconds、训练/生成结果及粗粒度 timings。`train.encode`、`train.decode` 分别是实际样本编码和完整 N+1 展开，`match.cost_matrix` 含所有阻塞 D2H 与代价组装；`match.hungarian`、`match.matched_recompute` 分别为匹配与重算。`infer.decode` 是完整 guarded decode，实际步数与已接受 ADD 数见 `generation`。CPU 的 CUDA 时间/显存为 null；CUDA stream elapsed 含可能的 host 空隙，不能作为 kernel 总时长。不要累加重叠父子时间。需要观察真实 SDPA operator 时另起目录加 `--profile-sdpa`，它会扰动时间。

## 4. 正式训练、评价与独立推理

### 4.1 首次短正式 run（R79）

先按第 1–3 节完成依赖、数据路径与真实容量窗口诊断。在工程根目录复制完整正式配置（保留 YAML 相对路径基准），准备独立短预算 run，而不是截断已启动的正式 run：

```powershell
Copy-Item "config.yaml" "config.short.local.yaml"
```

在副本中只编辑需要的字段：`data.database` 指向真实代表性快照；保留正式 model、8192 采样槽、BF16、batch/accum、EMA、checkpoint、损失和 EOS；在 `train.stages` 中保留第一阶段的全部原设置，将其 `updates` 改为例如 20，并删除第二阶段；将 `train.log_every_updates` 改为 1、`train.eval_every_updates` 改为 10。短 run 使用新预算的正常 warmup/cosine 调度，不是原 3000-update 调度的前 20 步。根据可用时间，在启动前为此独立 run 明确固定 `evaluation.sample_count`（例如 3 或 8）；实际 K=min(设定值,S)，完整固定集合在本 run 内不变，不跳过失败样本。生产原配置不修改。短预算或较小 K 只用于首次联调，不能作为学习、正式资源或泛化结论。

```powershell
& $py train.py --config "config.short.local.yaml" --output "runs/short_formal_001"
& $py evaluate.py --config "config.short.local.yaml" --checkpoint "runs/short_formal_001/last.pt" --output "runs/short_eval_last_001"
& $py infer.py --checkpoint "runs/short_formal_001/last.pt" --input "scan.txt" --timeout-seconds 120 --output "runs/short_infer_last_001"
```

将 `scan.txt` 替换为实际符合 DATA_SPEC 的归一化 XYZ 文件；若 `best.pt` 确实存在，可将上述 checkpoint 换成 best 并使用不同输出目录，不指定 `--weights`。如要观察 last 的 EMA，显式加 `--weights ema`（EMA 必须已启用）；last 默认 raw，即使训练正式评价使用 EMA。权重可以移动、改名，不依赖原训练输出目录；固定评价仍需显式提供数据库，推理只需要模型文件与输入。先核对生成终止和几何 C/Q/F、距离、板数与实际可视化，不把有 best 或正常 EOS 解释为几何已学会。

启动 `ready` 行确认实际初始化完成、设备/AMP、数据库与固定 K；每次 `evaluation_start` 表示真正进入完整固定评价，显示 update、权重种类、K 和单对象生成保护。默认 K=128、每对象生成保护 120 秒，若 K=128 且各对象接近超时，仅生成就可能耗时约 4 小时 16 分钟；读入、几何评分、权重快照与恢复另需时间，这不是总耗时上限。独立短 run 可在启动前合理配置 K/评价频率，禁止运行中缩减固定集或用参考 N 停止生成。完成行和 `evaluations.csv`、JSONL、TensorBoard 的 `evaluation/evaluation_seconds` 记录正式评价事务实际 wall time（含权重快照、生成、评分及恢复，不含 checkpoint 发布）；`improved` 显示是否满足正式选优，实际文件只以 `saved` 发布行为准。取消/中止不会伪造完整评价。独立 checkpoint 的 `metrics.json` 顶层 `evaluation_seconds` 记录已加载权重后数据库建立固定集合、评价及关闭的实际时间；CLI 的 `wall_seconds` 还包含加载和结果发布等步骤。推理 CLI 分别显示生成时间与整体 wall time。时间记录不进入评分、排名、checkpoint schema 或模型计算。

### 4.2 正式生产 run

数据库配置好后启动正式新 run。若已修改 YAML 的 `train.output`，可省略 `--output`；否则用以下方式显式覆盖：

```powershell
& $py train.py --config "config.yaml" --output "runs/production_001"
```

实际训练采用 YAML 配置的 device、AMP 和 EMA；不会因 CUDA 不可用自动改为 CPU。正式 `config.yaml` 保持设计默认容量。终端显示初始化完成、实际更新、loss、loss_plate、loss_eos、grad_norm、LR、完整固定评价开始/耗时/选优结果和已提交权重路径。`events.jsonl`、`updates.csv`、`evaluations.csv`、`tensorboard/` 记录实际更新/评价步，last/best 只按原正式评价和发布规则保存。查看曲线：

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

### 4.3 显式设备部署（EC-431）

两种 checkpoint 命令新增 `--device cpu` 或 `--device cuda:N`（N 为当前进程可见的非负 GPU 索引；`cuda` 等价于 `cuda:0`）。省略时保持原 `cuda:0`。CPU 为显式诊断用途，使用 checkpoint 内保存的 AMP、模型、采样、评价规则和原有生成/导出流程；不降低精度、不自动回退。JSON 对 JSON 的几何评价固定为 CPU float64，不接受 `--device`。

例如在已取得真实 checkpoint、但当前机器没有 CUDA 时，用新的输出目录执行：

```powershell
& $py evaluate.py --config "config.yaml" --checkpoint "runs/production_001/last.pt" --device cpu --output "runs/evaluation_cpu_001"
& $py infer.py --checkpoint "runs/production_001/last.pt" --input "scan.txt" --device cpu --timeout-seconds 120 --output "runs/inference_cpu_001"
```

CPU 可能明显慢于 GPU，运行保护仅记录超时失败，并保留已接受的 ADD 前缀；不会改动 EOS 或生成预算。实际设备写入 `metrics.json` / `run.json`。使用其他可见 GPU 时可显式改为 `--device cuda:1`；设备不存在、CUDA 不可用、索引无法表示或保存的 BF16 配置不受支持时明确报错，不改用另一设备。

若只需要独立性能诊断（只报告，不导出完整推理网格），仍使用：

```powershell
& $py diagnose.py infer --checkpoint "runs/production_001/last.pt" --input "scan.txt" --device cpu --output "runs/diag_deploy_cpu_001"
```

如只需比较几何 JSON，无需 CUDA、模型、训练数据库，使用实际 CPU 几何评价；包内样例可立即运行：

```powershell
& $py evaluate.py --config "configs/smoke.yaml" --prediction "examples/geometry/predictions/identical.json" --reference "examples/database/references/sample_001.json" --output "runs/geometry_001"
```

这对样例的期望 C/Q/F=1，距离为 0（见 `examples/geometry/cases.json`）；JSON 评价不会读取 YAML 中的训练/数据库字段。可选 `--export-reference` 输出 `reference.ply`。

**结果解释：** 正式推理的 `run.json` 记录实际终止、步数、板数和权重来源；`patches.json`、`model.ply` 是板件几何及实体网格，可选输入/中面 PLY。EOS（包括空 EOS）是正常结束，timeout、取消、数值或资源失败不是 EOS；保留失败已接受 ADD 前缀只供诊断。固定/JSON 评价输出 `metrics.json`，评价失败或无定义距离不能解释为真实零误差。CLI 参数错误退出码 2，运行失败 1，取消 130，正常完成 0；评价报告完成也不代表所有样本达到非空 EOS。

### 4.4 单 checkpoint 批量独立推理（EC-432）

当同一部署权重需要处理多个归一化 XYZ 扫描时，把待推理的 TXT 文件放在一个目录，使用 `--input-dir`（与 `--input` 互斥）。不需要数据库、参考 JSON 或训练 YAML；默认 CUDA:0，也可显式指定 `--device cpu` 或 `--device cuda:N`。

```powershell
& $py infer.py --checkpoint "runs/production_001/last.pt" --input-dir "data/normalized_scans" --output "runs/batch_inference_001" --device cuda:0 --timeout-seconds 120
```

- 一次加载同一 checkpoint、选择同一 raw/EMA 或 best 权重，按文件名稳定排序依次处理直接子文件（`.txt` 后缀不区分大小写，不递归）；每个对象仍独立采样、编码、初始化增量状态、执行原自主 ADD/EOS，且各自使用完整的运行时间保护。不是并行 batch tensor，也不是一次编码多个对象；不改变模型数学、生成终止或采样规则。
- 批量输出根必须不存在或真正为空。每个尝试的对象使用固定编号目录 `000001/`、`000002/` 等，避免不同名称、大小写或 Windows 路径产生的命名冲突；完成的对象保留原 `run.json`、`patches.json`、`model.ply` 和配置启用的 `midplanes.ply`、`input_xyz.ply`。编号与源文件的映射见根目录 `batch.json`，不会覆盖已有批次或单对象结果。读取坏文件时不伪造几何结果。
- `batch.json` 是批次完成或可记录中止后的清单，记录 checkpoint/权重/设备/阈值、每个源文件的状态、相对输出路径、实际生成终止、板数、耗时和错误。`eos_count` 包括空 EOS，`nonempty_eos_count` 另行记录非空正常 EOS；两者均不表示几何已学会。`input_error` 和可恢复的生成失败后继续下一对象，不安全执行错误、导出失败或取消停止批次；未尝试对象明列为 `not_attempted`，其目录不创建。已成功发布的单对象结果不回滚。
- 正常处理全部扫描且每个对象正常 EOS 时退出 0；存在任一输入/生成失败或中止退出 1；取消退出 130；参数错误退出 2。`status=completed` 只表示走完清单，不能单独作为全批成功依据。加载/目录等前置失败或无法写出最终清单时命令明确失败；进程被强制终止不保证存在 `batch.json`，已提交的单对象 `run.json` 仍是其完成边界。

`--weights`、`--eos-threshold`、`--timeout-seconds` 继承单对象含义。逐对象执行意味着只保留一个已加载模型和当前扫描/当前生成状态；不是同时持有所有扫描和几何。吞吐和目标 GPU 的实际显存改善幅度需实测，不在本轮宣称固定加速比例。

## 5. 核心功能回归与最终训练就绪

安装依赖后，从工程根目录执行唯一默认核心测试入口：

```powershell
& $py -m unittest -q test_core
```

该入口实际加载 `tests/` 中的现行核心模块，覆盖 DESIGN §11.1 的几何、监督、网络、训练、独立推理和评价输出。缺 CUDA/BF16 或可选读回依赖的对应测试明确跳过；普通功能失败不隐藏。无需用户逐 EC 重跑，最终和真实训练/部署一起确认。历史极端算术与高阶 AD 测试已归档到 Git；不是验收目标。

最终统一待验见 `DEFERRED_VALIDATION.md`，历次真实证据及最终环境内结果见 `PROJECT_STATUS.md`、`CONSTRUCTION_REPORT.md` 与 Git 历史。小容量人工训练、真实工业学习和正式容量资源是不同验收层次，不能以测试通过或单次 update 声称收敛。正式 last 是部署权重而非断点续训文件；工程只支持新 run，不能用 `last.pt` 自动续训。

## 6. 常见启动问题与工程记录

- **缺依赖：** 以实际报错模块为准，在运行脚本的同一虚拟环境安装 README 指定的 wheel/requirements。`--help` 和 `--version` 不要求数值依赖已安装。
- **CUDA 不可用、设备索引或 BF16：** 检查第 1 节的实际输出及配置的 train.device/EMA device；infer/checkpoint evaluate 默认 cuda:0，显式 CPU 完整部署请使用 §4.3 的 `--device cpu`，性能测量可使用 diagnose。没有隐藏回退。
- **缺文件/数据库打不开：** 核对错误给出的路径与第 2 节相对路径规则、文件权限及 SQLite 快照配对，不要建立空数据库替代真实快照。
- **输出目录冲突：** 使用新的输出目录，不删除原有权重、报告或占用标记。

各入口参数：`train.py --help`、`evaluate.py --help`、`infer.py --help`、`diagnose.py --help`（以及 `diagnose.py train/learn/infer --help`）、`prepare_small_database.py --help`。

正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。原 80 轮计划已于 EC-430 结束，`AGENTS.md` 与 `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md` 保留为完成的施工记录与技术边界。EC-431 的显式部署设备选择与 EC-432 的单 checkpoint 批量独立推理是用户要求续作后分别确定的功能，不另立开放式验证计划；后续仍以具体实际问题或明确功能需求为范围。当前状态及近期实际证据见 `PROJECT_STATUS.md`、`CONSTRUCTION_REPORT.md`；唯一活动训练就绪清单见 `DEFERRED_VALIDATION.md`，逐轮旧记录由 Git 追溯。本包保留完整 Git 历史、测试与人工联调材料；目标 Windows/CUDA BF16 正式容量资源、工业训练与部署、实际 TensorBoard/第三方 PLY 仍需最终统一验收。
