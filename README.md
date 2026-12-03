# RGFormer · v4.1.297 / EC-297

**当前状态：** EC-297 已完成生产代码优化及直接相关 CPU 采样回归，目标环境与真实学习验收仍待完成。

**本轮基线：** 输入 v4.1.296 / `5e66e20d861e50a902b955bce86eb378a8605a9e`，输出 v4.1.297；下一次有效生产修复为 EC-298。

**本轮生产优化：大规模 CPU 可编码稀疏整数网格拒绝筛选后的完整 run 分块回退。** 依据 DESIGN §2.3、§8.2，接续 EC-294–296。原可编码稀疏网格已经获得精确稳定的 int64 rank 排列与选中完整 run；在高密度近候选筛选不适用或拒绝、等容量代表筛选拒绝、欠容量补点筛选不适用或拒绝时，仍丢弃排列并进行整扫描物理排序。EC-297 扩展 `_cpu_select_sparse_over_capacity`，在至少262144有效 CPU 点且 capacity <= n//4、每个相关完整 run 不超过65536点时，复用已有 rank 排列及边界，接入 `_cpu_sort_complete_grid_run_blocks`；该共用内核按完整 run 分块稳定排序物理 XYZ，保留原三轴整数格中心、FP32近距精化、重合点源身份及最终稳定输出。欠容量使用一次原 n-占用格数 randperm 的补点总体及原种子、精确块内补集序号映射；超容量保留已抽取的占用格，不重复抽格；等容量不抽样。先保留原近候选快路径，只有不适用或整体拒绝才进入分块回退，不消费部分候选。超长 run 仍走原完整排序，普通低密度、密集占用、超宽不可编码网格、小扫描、CUDA及 n<=capacity 路径保持。共用物理块的内部位键门槛8192仅重命名，不改取值。无配置、依赖、模型数学或训练/推理语义变更。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。输入版本在分辨率4096、容量8192、可编码但稀疏 rank 的三组人工归一化扫描（270000点/6000格、270336点/8192格、297000点/9000格）均实际调用一次全扫描物理排序，修改后均为0次，原新 indices SHA256 分别一致：`c164b25ee6ed287b958d9ebdcf3d23ff45cac46a36b85528d77903bbd7ca31b1`、`2f48c2e69c16105defad493c3c804108377701f5bf563b862ce59ac179ef9e2c`、`d703e190c079a8de70f5bad656b0c6135b097d1d26d71a250d165a7b70798061`。新增2项功能测试覆盖六个真实尺寸算例：四种占用分布（含高密度直接拒绝、实际候选预算拒绝）、重复记录、非连续输入、mask 排除 NaN、小欠容量实际候选拒绝、超长 run 回退、原抽样次数/总体和全局 RNG 隔离。与禁用稀疏选择的原完整数值排序/全边界参考比较，indices、FP32 points 位模式、mask 一致；成功分块的物理工作集不超过65536点并覆盖全部入选完整记录。新增专项2项通过（2.124s）；全量采样类最终 `python -m unittest -q tests.foundation_data.TestSampling` 78项通过（11.848s），0失败/错误/跳过，退出0。初次回归的旧全扫描位键路径专项目标与新分流冲突，已显式关闭新分流以保留旧路径独立覆盖；其测试编辑中的临时变量错误也已修复，最终回归通过。宿主无关 spreadsheet runtime warmup 警告未影响执行。

**剩余边界：** 本轮自主选择可编码稀疏网格的完整 run 分块回退为唯一 EC；延用262144点准入、n//4 输出比例、65536点物理块及8192点块内位键门槛。已有稳定 rank 排列、网格与 rank 银行、原完整 randperm、NumPy 整数排序工作区仍随输入增长；不声称固定总内存。等/欠容量短 run 的近筛选尝试期间，为复用失败后的排列，会较原提前释放策略多保留约8N字节整数排列；超长 run 仍按原策略提前释放，成功的近筛选结果仍优先使用。该内存取舍、真实工业扫描占用/拒绝比例、峰值 RSS/速度、多个 worker 供数、FTZ/DAZ、目标 Windows/Python3.11/PyTorch/NumPy 及 P5 集中待验，不将人工细网格结果外推为默认分辨率或整网加速。本轮未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-296 全部有效待验保留。

历轮施工证据统一查阅 `CONSTRUCTION_REPORT.md`，全部有效待验查阅 `DEFERRED_VALIDATION.md`，验收状态查阅 `CONSTRUCTION_CHECKLIST.md`。整理前入口文档原文保留在 Git 提交 `d2f9f55563fb46d408998572d47e1f47bae85836`（例如 `git show d2f9f55563fb46d408998572d47e1f47bae85836:AGENTS.md`），不在现行入口反复复制历史记录。

用户在工程施工期间独立制作已归一化、已增强的大型数据库，双方按 DATA_SPEC 对接。

## 1. 首先阅读

| 文件 | 用途 |
| --- | --- |
| `RGFormer_DESIGN_v4.1.1.md` | 完整技术/数学/工程规范（含正式默认 YAML） |
| `RGFormer_DATA_SPEC_v1.1.1.md` | 数据准备与代码工程的共同数据契约 |
| `RGFormer_CONSTRUCTION_PLAN_ONE_PASS_v3.1.md` | 正式整体施工方案 v3.1（均衡版），覆盖建设、完善、检查及交付 |
| `AGENTS.md` | AI 开工入口、技术边界及实施责任 |
| `GITHUB_SETUP.md` | GitHub 仓库创建、首次推送与开发说明 |
| `PROJECT_STATUS.md` | 项目结构、当前实现范围及下一步施工状态 |
| `rgformer/` | 正式 Python 模块：配置、数据、板件几何、GC/CGC/EMA/空间 Attention 、观测层级 Encoder、双记忆、增量 Decoder 与预测头、整网接口、无序板件/EOS 正式监督、单样本反向、AdamW/Weight EMA、多阶段训练引擎、统一自主生成及 CPU float64 几何评分已实现 |
| `train.py`、`evaluate.py`、`infer.py` | CLI 解析及调度入口；训练、独立 JSON 与 checkpoint 评价及独立推理均已接通正式实现 |
| `test_core.py`、`tests/` | 统一测试入口：配置、数据、板件几何、真实邻域与 GC/CGC 数学、组件、观测层级、双记忆、增量 Decoder/整网、D4/Hungarian 与 N+1 正式监督、累积窗口与阶段参数状态及原结构/CLI 契约 |
| `CONSTRUCTION_CHECKLIST.md` | 功能覆盖和验收参考；P0–P4 不规定开发先后顺序，P5 实测按正式规范 |
| `AUDIT.md` | 原技术定版修订记录、实现消歧及尚待实测事项 |
| `config.yaml` | DESIGN §9.4 原样提取的正式默认配置 |
| `configs/smoke.yaml` | 独立小容量诊断配置，可直接引用包内人工数据库 |
| `requirements.txt` | 原规范指定的非 Torch Python 依赖 |
| `examples/database/` | 可读取 SQLite 索引、5 个配对样本、建表 SQL |
| `examples/geometry/` | 6 个几何及终止状态测试样例、预期值 |
| `tools/check_package.py` | 标准库联调材料核验脚本（不是模型实现或生产数据审查器） |
| `PACKAGE_CHECK.txt` | 原施工包静态/人工样例检查记录 |
| `FINAL_PACKAGE_CHECK.txt` | 恢复施工基线、本轮实测与原 EC-243 历史交付记录（非模型验收报告） |
| `CONSTRUCTION_REPORT.md` | 当前施工证据、关键历史实测及最新 EC-297 记录 |
| `DEFERRED_VALIDATION.md` | 累计环境待验证事项及后续联调要求 |
| `VERSION` | 工程交付版本（独立于技术规范版本） |
| `SHA256SUMS.txt` | 当前施工快照完整性清单 |

DESIGN 是模型、训练与推理规范；DATA_SPEC 是交付数据格式和几何契约。两者应同时遵守。若发现真实冲突，先报告具体条款，不擅自重构网络或扩大范围。`config.yaml` 与 DESIGN 的默认 YAML 一致，辅助配置仅用于独立诊断。

## 2. 解压后的第一步

在 Windows 11 x64 原生环境，进入解压后的 `RGFormer` 目录：

```powershell
py -3.11 tools/check_package.py
git status --short
git rev-parse HEAD
git fsck --full
```

该脚本仅检查施工包完整性及内置人工联调数据库/几何样例，使用 Python 标准库，不需要 CUDA、网络或真实数据库。它不检查生产数据库，也不是 RGFormer 的 `test_core.py`。初始完整校验会核对施工快照哈希；开发修改后可用 `py -3.11 tools/check_package.py --fixtures-only` 仅核验人工联调材料。GitHub Actions 使用此模式。

## 3. 工程环境（按原规范）

目标：Python 3.11、PyTorch 2.10.0 官方 cu128、RTX 50 系列单卡、Windows 原生 PyTorch eager。实际安装兼容性、CUDA/BF16 支持及性能须在用户后续目标设备部署时验证；工程方在施工期完成可用环境验证及实机测试准备。不要引入 WSL、自定义编译算子或第三方训练框架来替代规范中的实现。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable'); print(torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

记录实际驱动、Python、Torch、依赖及设备版本。若安装或目标 GPU 不满足要求，明确记录并协商环境，不静默改变精度或网络结构。

## 4. 交给 AI 实施

将本目录作为工程根目录，以 `AGENTS.md` 为恢复施工入口，先通读正式规范、现行状态、施工证据及待验事项。当前不是从零搭建网络的阶段；后续按已复现缺陷、正式规范偏差及实际资源/功能需要推进。P0–P4 是功能覆盖范围，不要求机械重复施工；P5 实测按 DESIGN §11.2 执行。

可直接使用以下开工指令：

> 以本包 v4.1.297 / EC-297 为当前基线接续施工，下一次有效生产修复编号 EC-298。先核对 FINAL_PACKAGE_CHECK.txt 中最近一次实际回归。通读 AGENTS.md、DESIGN、DATA_SPEC、整体施工方案、当前状态、最新实测证据及待验事项；继承全部现有实现，按正式规范选择一个有明确证据、实际价值的工程问题必要时完成下一项有明确证据的 EC。先复现再修复，执行真实相关回归，保留设计、配置、数据契约、完整跨步梯度、统一生成及既有测试。记录实际结果和边界；完成生产修复后同步工程版本并交付完整精简 ZIP。若仅完成诊断、尚无真实修复或环境受限，如实记录，不虚增 EC。目标设备和真实数据库实测按 DESIGN §11.2 统一推进。

当前训练优化执行引擎、自主生成、几何评分、固定集合正式评价及权重文件闭环已实现。训练、独立 JSON、checkpoint 评价及推理 CLI 均已接通正式后端；失败路径以非零退出码结束，不生成虚假的模型、预测或指标。包内不包含预训练权重或真实数据。

安装第3节依赖后可执行当前真实基础测试：

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_core
.\.venv\Scripts\python.exe train.py --help
.\.venv\Scripts\python.exe evaluate.py --help
.\.venv\Scripts\python.exe infer.py --help
```

现有统一测试入口覆盖数据、几何、各级网络及缓存、完整跨步梯度、正式监督、训练优化、评价事务、权重、推理、导出、日志和诊断，并保留截至 EC-297 的全部专项回归代码。正式模型测试应依据 DESIGN §11 和验收清单完整补齐；目标设备/真实数据未测项与未完成代码须明确区分。

正式网络接口供训练与生成外层调用：`RGFormer(model, geometry)`；新训练显式 `initialize_for_training(h0)`（部署严格加载不执行）；`set_runtime(sampling_seed=..., grid_resolution=..., compute=..., checkpoint=...)`；样本 autocast 内依次 `encode(points, point_mask)`、`init_decode_state(memory)`、`decode_step(memory, state, prev_plate)`。输入 FP32 XYZ 和 bool mask，第一次传 `None`，仅在外层 ADD 后把候选 Plate 传入下一步。网络不作 EOS 判定或限制历史长度；阶段全局 matmul precision、冻结由训练引擎负责，生成运行保护由已实现的统一生成外层负责；正式训练损失与单样本反向已实现。

统一自主生成接口（EC-08，供后续正式评价和独立推理共同调用）：`rgformer.generation.sample_inference_input(xyz, cfg)` 接收已读 CPU FP32 TXT，返回同 Dataset 采样结果；`generation_session(model, cfg)` 使用 `rgformer.config.inference_config(base_config)` 或之后由模型文件载入的自包含配置，设置 eval/基础 compute/关闭 checkpoint，并在退出时恢复原执行状态。调用方将采样 XYZ/mask 加 B=1 并传至模型设备，然后在作用域内调用 `generate(model, points, point_mask, amp=cfg["amp"], eos_threshold=..., timeout_seconds=..., cancelled=...)`。评价使用保存的 `evaluation.sample_timeout_seconds`，独立推理使用保存的 `runtime.sample_timeout_seconds`（或显式覆盖）；不能误用阶段配置或参考板数控制。生成返回 CPU FP32 已 ADD 板元组、终止状态、实际耗时、尝试解码步数和错误信息，空 EOS 合法；非 EOS 只作失败诊断，取消或不可恢复失败必须停止整体评价。实际权重读取、PLY/推理输出和训练 CLI 均已完成；固定评价和 raw/EMA/RNG 事务已接通；目前不提供伪权重或伪预测。

独立 JSON 评价（EC-09，当前已真实可运行；无需扫描、数据库、模型权重或可用 GPU）：

```powershell
.\.venv\Scripts\python.exe evaluate.py --config "config.yaml" --prediction "examples/geometry/predictions/identical.json" --reference "examples/database/references/sample_001.json" --output "runs/diagnostics/geometry"
```

仅解析 YAML 的 `evaluation` 部分；启用 `evaluation.volume_iou: true` 才输出材料 IoU。几何规则保持正式默认，采用原始 float64 参考、有限矩形中面距离、参考角点直径及源板面积积分；材料 IoU 是独立固定种子、首覆盖并集/交集的有限样本估计。相同/拆合/重复板按正式规则，不去重、不附加板数惩罚。无终止元数据的普通模型不推断 EOS；空或非 EOS 预测计零分、距离 null。`metrics.json` 记录实际终止状态、评分状态、输入文件与评价规则，合法的失败预测也可正常完成评分；无效输入/数值错误非零退出。输出目录不能已有 `metrics.json` 或 `reference.ply`（包括未启用的可选文件）。默认仅写指标；附加 `--export-reference` 可选输出原始参考参数的厚板 `reference.ply`，只适用于单对象 JSON 评价，不改变评价规则。

正式评价共用 `rgformer.metrics.evaluate_geometry(prediction, reference, rules, termination=...)`。生成 CPU 已 ADD 板用 `parameters_from_plates(result.plates)`，参考用原始 `GeometryRecord.parameters`，实际 EOS 状态由外层传入，几何分数不反过来控制生成。`geometry_status="scored"` 表示非空几何成功计算（F 仍可能为0）；空预测/非 EOS 有零分与 null，评分数值错误抛出 `GeometryEvaluationError`，外层可通过 `failed_geometry_metrics` 记录失败且保留实际终止。`GeometryChunks` 仅内部 CPU 临时计算分块，不是新配置或板数限制。EC-20 的内部可选 `cancelled` 回调在角点直径、双向表面积分、材料积分分块及生成板参数转换时检查协作取消，不增加评分超时、不改变积分位置；已实际 EOS 的行保持 EOS，取消整组评价且不得更新 best。

训练引擎接线接口：`rgformer.losses.sample_training_loss(model, points, point_mask, target_plates, amp=..., h0=..., effective_loss=...)` 返回未缩放的可微总损失及脱图指标；`rgformer.training.backward_training_sample(model, sample, device=..., amp=..., h0=..., effective_loss=..., non_blocking=...)` 直接接收 Dataset 普通字典，执行正式逐样本反向并返回指标。`effective_loss` 从 `StageConfig.effective_loss` 取得，`h0` 从同一 run 的 `SnapshotIndex.metadata.thickness_scale(size_floor)` 取得。`rgformer.optimization` 已统一实现梯度按实际样本数归约、非有限检查、剪裁、AdamW 和 Weight EMA；单样本接口仍不清空梯度、不执行优化器或 EMA。

`rgformer.training.TrainingEngine(base_config)` 接收 `load_training_config` 解析后的基础配置，`run(on_evaluation=..., on_event=...)` 一次构造正式模型，按阶段执行真实完整累积窗口。`on_evaluation(engine, update_record)` 必须在指定更新边界完成实际固定评价/权重保存及状态恢复后才返回；EC-10 已提供 `rgformer.evaluation.evaluate_training_update(engine, update_record)` 真实评价器；EC-11 已提供真实 `CheckpointWriter` 权重保存回调，EC-13 已在 `run_training` 中接入 `RunLog` 持久化事件与实际 `CheckpointWriter`，没有生产空回调或伪指标。CPU 仅用于显式诊断（同时指定训练和 EMA 设备为 CPU），不静默回退 CUDA；正式 YAML 保持原样。

固定评价事务（EC-10）：`evaluate_training_update(engine, update_record, *, cancelled=None)` 返回 `FormalEvaluation`（完整 `evaluation` 报告、独立 CPU `raw`、`ema`、实际评价 `.weights`）。同一正式 run 使用固定来源、基础推理/评价/loader 配置；单对象失败不补抽，全部 K 等权归约 C/Q/F、EOS 率、非空完成率与可选 IoU，距离仅在可评分的非空正常 EOS 样本内统计；板数比较还包括两侧板数已知的正常空 EOS（零预测，计少板），几何评分失败和非 EOS 前缀不计入有效板数比较。`is_better(candidate.evaluation, incumbent.evaluation)` 依 Python round 后三个排序量严格选优；无有效完成或完全同分不更新。评价退出（含取消/错误）恢复 raw、冻结模式、运行设置、全部训练主进程 RNG，不更改优化器及训练抽样。`EvaluationAborted`/`EvaluationCancelled` 只提供诊断行，不返回完整可保存的评价报告。独立 `evaluate_fixed` 共用相同后端并接收已选权重及固定来源；checkpoint 严格读取和模型文件持久化已由 EC-11 完成。详细字段和接线见 PROJECT_STATUS.md。

EC-11 权重文件闭环：`rgformer.checkpoint.CheckpointWriter(output, engine.run_id, on_event=...)` 是可直接供真实 `TrainingEngine.run(on_evaluation=writer, on_event=...)` 使用的回调。新 run 目录必须为空或不存在。每次完整评价必要时先原子保存 best.pt（实际评价权重），再保存 last.pt（raw/EMA），取消或不完整评价不更新。模型文件仅含 schema2 权重和自包含配置/来源/评价指标，不支持训练恢复。`load_checkpoint_model` 共用 CPU weights-only 严格加载，last 默认 raw，显式 EMA 缺失时报错，best 禁止额外权重选择；不读取原 YAML 或数据库，不执行 h0 初始化。

已有实际模型文件后可执行独立 checkpoint 评价（默认 CUDA:0，外部 YAML 仅提供数据库路径，不覆盖保存的配置）：

```powershell
.\.venv\Scripts\python.exe evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/smoke/last.pt" --output "runs/diagnostics/smoke_eval"
```

显式 `--weights ema` 仅诊断 last，`--eos-threshold` 仅覆盖当次。相同数据库 ID 核对保存的固定集合，不同数据库按保存规则重新固定抽样；`metrics.json` 包含真实汇总/逐对象及来源，不导出每个对象，不覆盖已有文件，不影响 best。CPU 内部函数诊断使用 `device="cpu"`，CLI 不自动回退。专项实测见 CONSTRUCTION_REPORT.md。

独立推理（EC-12，已有真实 schema2 模型文件即可执行）：

```powershell
.\.venv\Scripts\python.exe infer.py --checkpoint "model.pt" --input "scan.txt" --output "runs/diagnostics/deploy" --timeout-seconds 10
```

默认 CUDA:0，last 默认 raw、可显式 `--weights ema`；best 使用其自带权重且禁止指定 weights。未显式提供阈值与时间保护时沿用模型保存的基础 `infer.eos_threshold` 和 `runtime.sample_timeout_seconds`。只依赖权重文件与当前 TXT，无训练 YAML、数据库或参考。输出 `patches.json`（schema1 原始归一化参数及终止）、`model.ply`（每板8顶点12外向三角面）、`run.json`（实际权重来源、耗时、保护、终止及错误），可选 `midplanes.ply`、`input_xyz.ply` 由保存配置控制。输入 PLY 包含全部读取的 FP32 XYZ，保留顺序和重复点。空 EOS 正常输出空网格；其他终止输出已接受有限板诊断，退出码1，取消130；正常 EOS 退出0。全部保留文件名预检查，禁止覆盖。二进制小端 PLY、double 坐标、可选逐板 RGB，不恢复物理尺寸。CPU 仅供内部显式诊断，不是生产回退。

### 训练日志与新 run（EC-13）

```powershell
.\.venv\Scripts\python.exe train.py --config "config.yaml" --output "runs/new_run"
.\.venv\Scripts\python.exe -m tensorboard.main --logdir "runs/new_run/tensorboard"
```

不提供 `--output` 时使用 YAML 中 `train.output`（相对 YAML 所在目录解析）；显式路径相对当前工作目录。目录必须不存在或真正为空，不续训、不覆盖旧 run。启动后可查看以下文件：

| 文件 | 内容 |
| --- | --- |
| `events.jsonl` | 逐行 UTF-8 JSON，含 run_id、UTC 时间与序号；基础/阶段有效配置、h0、数据库 ID/S、固定评价来源、预算、更新窗口、完整评价汇总与逐样本、保存成功、阶段完成/异常/取消 |
| `updates.csv` | 按实际成功 update 的训练指标、实际窗口样本数、micro-batch/draw 计数、八项损失/精度指标、学习率、梯度范数、EMA 是否推进 |
| `evaluations.csv` | 仅完整正式评价的标量视图，含阶段、全局 update、实际权重、阈值与选优比较结果 |
| `tensorboard/` | 实际 `SummaryWriter` 标量，横轴统一为 global_update，训练 `train/`、模块 LR `lr/`、计数 `progress/`、正式评分 `evaluation/` |
| `last.pt` / `best.pt` | 真实正式评价后的模型文件；无有效非空完成时不生成 best |

JSONL 为完整事件记录；CSV/TensorBoard 不重新计算指标。训练更新按各阶段 `log_every_updates` 及阶段末记录；固定评价按 `eval_every_updates` 及阶段末执行，不为日志新增模型执行。空距离在 JSON 中为 null、CSV 留空、TensorBoard 不写该标量；未启用 IoU 不添加伪零值。`evaluation.improved` 只是本次比较结果；只有 `checkpoint_saved` 才代表目标文件已成功原子替换。不完整评价仅记录 `evaluation_aborted` 诊断，不能形成有效评价汇总或 best。

正常结束退出 0；异常退出 1；KeyboardInterrupt/评价取消退出 130。已保存权重不因后续失败而删除。新 run 初始化失败、TensorBoard 依赖缺失或日志写入失败均不静默继续；可写时保留 `run_failed` 诊断，配置无效/目录冲突则在启动 run 前拒绝。事件与标量视图及时 flush，完成前关闭标量资源；多个文件不是跨文件事务，物理磁盘不可写时无法保证再写一条失败日志。当前施工环境缺少 TensorBoard，真实事件文件读回待验；CPU 已实测真实训练入口与 JSONL/CSV，标量调用使用测试替身。

三条正式 CLI 已接通。EC-14 完成小容量链路 CPU 诊断并完善错误与评价恢复边界。以下为目标环境完整 CLI 联调入口（评价与推理依赖本次真实训练实际产生的模型文件；输出使用不同的新目录）：

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_core
.\.venv\Scripts\python.exe train.py --config "configs/smoke.yaml"
.\.venv\Scripts\python.exe evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/smoke/last.pt" --weights ema --output "runs/diagnostics/smoke_eval"
.\.venv\Scripts\python.exe infer.py --checkpoint "runs/smoke/last.pt" --weights ema --input "examples/database/scans/sample_001.txt" --output "runs/diagnostics/smoke_infer" --timeout-seconds 10
.\.venv\Scripts\python.exe evaluate.py --config "configs/smoke.yaml" --prediction "runs/diagnostics/smoke_infer/patches.json" --reference "examples/database/references/sample_001.json" --output "runs/diagnostics/smoke_geometry" --export-reference
```

`smoke.yaml` 为小容量、2 update 的功能诊断，含10秒生成运行保护；不会因人工样本或随机初始权重而要求实际达到学习质量。无有效正常生成时可能没有 best，但完整评价后仍应有 last。若目标设备慢，可调整诊断运行保护并记录，不增加板件数上限。上面的 `--weights ema` 对齐 smoke 的正式 EMA 评价；独立调用 last 默认 raw 不变。推理超时返回1，但若已输出 patches.json，可继续单对象 JSON 评分以核对失败计分；不将其视为正常生成。真实事件文件读回与目标 CUDA CLI 完整执行仍待用户最终统一验收。


### 整网性能诊断（EC-16）

`diagnose.py` 是独立诊断入口，不是第四种生产网络、训练恢复或正式评价。按 DESIGN §11.2 的顺序，在小容量整网、单样本学习和少量真实对象联调后，用实际默认容量配置、数据库及目标 GPU 测量。若只为核对入口，可以先用原 smoke 配置。

```powershell
# 小容量显式 CPU 诊断（无自动回退；训练和 EMA 设备均明确指定）
.\.venv\Scripts\python.exe diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --timeout-seconds 2 --output "runs/diagnostics/perf_cpu"

# 目标默认容量：使用指向真实数据库的 config.yaml，实际 CUDA 与 EMA 设备按配置
.\.venv\Scripts\python.exe diagnose.py train --config "config.yaml" --stage-index 0 --updates 2 --skip-generation --output "runs/diagnostics/perf_train"

# 同一配置、独立新诊断目录；选择开启算子 profiler 的测量，不混同无 profiler 基准
.\.venv\Scripts\python.exe diagnose.py train --config "config.yaml" --updates 1 --skip-generation --profile-sdpa --output "runs/diagnostics/perf_sdpa"

# 已有真实训练模型：完全独立的部署测量，只读取保存权重及当前 XYZ
.\.venv\Scripts\python.exe diagnose.py infer --checkpoint "model.pt" --input "scan.txt" --output "runs/diagnostics/perf_infer" --timeout-seconds 10
```

训练诊断默认测量第一阶段的一个完整 update，包括实际有放回抽样、全部 micro-batch/样本、N+1 自身预测、D4/Hungarian、反向、AdamW 和 Weight EMA。`--stage-index` 是从 0 开始的阶段索引；`--updates` 是原阶段预算的正整数前缀，不改变原阶段 LR 公式或缩减单个 update 的样本数，不限制板件数。即使选择后续阶段，也从新构造权重、优化器及 EMA 开始，不模拟前序阶段继承；报告明确记载这一点。诊断默认在完成更新后，用实际最后一次抽到的扫描、基础推理配置及当前 raw 模型自主生成；可通过 `--infer-sample-index` 指定数据库中另一条主键，或 `--skip-generation` 仅测训练。不运行正式固定评价/选优、不保存 last/best、不使用正式训练输出目录。生成测量前释放训练 optimizer/EMA，保留 live model，allocator 已保留内存仍可能存在。`infer` 模式与 `infer.py` 一样严格加载 schema2，自包含配置决定结构、采样和 AMP；last 默认 raw，显式 `--weights ema`，best 不接受额外权重选择。`--eos-threshold` 仅允许独立 infer 模式覆盖本次阈值。诊断不保存预测几何，只记录真实终止与板数。

每个诊断目录独占创建 `performance.json`，不覆盖旧文件。报告包含环境及实际设备、配置/权重来源、参数量与参数字节数、实际样本身份/点数/参考板数、窗口统计与计数、各测量区间的主机时间、CUDA stream event 时间与 allocator 显存、生成终止/步数/耗时、错误及已完成的部分证据。正常测量或正常 EOS 退出0；timeout/其他非 EOS 退出1（取消130），已完成训练测量仍保存，不能将失败生成作为成功。随机初始或刚更新权重的超时不代表实现错误或学习成功。

测量说明：

- `training_update_N` 是完整窗口墙钟，包括结束设备同步；`train.data_wait` 是主线程等待 DataLoader 交付的时间，不等于 worker 总 I/O 耗时；首个窗口含冷启动与 AdamW 首次分配，不隐含热身。
- `train.encode` / `infer.encode` 包含一次完整双记忆及每层固定 K/V，`encode.fixed_memory_kv` 是其子区间；GC/CGC 子区间包含正式消息计算，反向子区间只标识 checkpoint 中实际重算的调用。`train.decode` 和 `train.decode_step` 分别是完整 N+1 展开及单步聚合，`match.*` 分别记录代价矩阵、CPU 传输、Hungarian、匹配索引传输和可微重算；`train.backward` 覆盖真实完整反向。
- `infer.logit_sync` 记录动作 logit 的标量读回；自 EC-94 起，`infer.snapshot_sync` 记录 ADD 的 FP32 合并打包/阻塞传输，`infer.geometry_sync` 记录传输后的 CPU 有限性检查（该历史名称不再表示 GPU 几何标量同步），`infer.snapshot_commit` 记录 CPU 独立参数快照构造。各区间为真实主机时间，阻塞传输可能包含等待此前异步 GPU 工作的时间。与旧版分项计时的工作内容不同，不直接比较同名单项。`host_seconds` 与 `device_stream_seconds` 不是可相加的分项；父子区间也不可相加。CUDA event 是同一当前 stream 的经过时间，不是 kernel 耗时和。CPU 不填虚假 CUDA 时间/显存。非 reentrant checkpoint 的正常提前停止重算记为 `interrupted_calls`，未完整结束的子区间不填 CUDA event 时间。
- 显存为 PyTorch allocator 的实际模型设备字节数（各区间开始 allocated/reserved、重置峰值后 peak、结束 allocated/reserved），包含同设备仍驻留的权重/状态，不等于显卡总使用量，也不计另一 EMA 设备的 allocator。`event_backpressure_syncs` 记录极长序列为限制待回收诊断 events 而增加的同步次数。正常生产入口无 collector，不增加 CUDA event、profiler 或设备同步。
- `--profile-sdpa` 是显式附加诊断。首个训练窗口中首次编码、首次完整 N+1 解码、首次反向，以及推理首次编码/首次解码的实际 CPU dispatcher 算子及调用数被记录；例如 `aten::_scaled_dot_product_attention_math`、`aten::_scaled_dot_product_flash_attention...`。不从 enabled flags 猜测后端；没有观察到某阶段时不宣称已验证。后续更长历史的后端可能不同。profiling 有额外主机内存/时间开销，真实长序列优先先跑无 profiler 基准，单独开启 profiler；生成时间保护仍按实际墙钟，不人为暂停、延长或强制 EOS。
- 发生不可恢复执行错误时不继续同步或探测可能不安全的 GPU；保留已有主机数据及已完成区间，未解析的 device events 及不完整状态显式记录。目标 CUDA 计时、后端及峰值实测仍需在 Windows/目标 GPU 上执行。


## 5. 数据方并行交付

按 DATA_SPEC 制作归一化 TXT XYZ 与配对参考 JSON，完成全部离线增强。提交只读 SQLite 索引及引用文件；真实库可使用任意存储目录，工程配置只需明确 `data.database`。索引中包含样本总数与归一化板厚全局中位数。默认 `config.yaml` 的 `data/index.sqlite3` 是正式库的预期路径，占位配置；未附真实数据库，不会自动回退到人工库。也可显式修改路径指向你的实际快照。

人工库仅供施工测试；不要把它误并入正式工业数据。真实数据集规模、实际训练 update 预算、EOS 可靠性、默认容量显存/耗时均由后续实测确认。

## 6. 开工与验收原则

- 仅有 Plate/EOS 监督；完整自身预测历史与跨步梯度。
- 大型数据库均匀有放回随机取样，按 update 预算训练；固定抽样评价，不要求遍历全库。
- 独立推理仅依赖模型权重、其自包含配置和当前已归一化 XYZ；正常终止仅 EOS。
- 施工过程中如需改变正式结构、数据契约或训练语义，先修改规范并明确记录；不要将未批准的新机制混入实现。
- `CONSTRUCTION_CHECKLIST.md` 中尚未执行的条目不得标记通过；以实际测试输出和真实设备测量作为验收证据。


## 7. 目标环境与真实数据统一验证顺序

本轮无需拆开逐个 EC 重新验收。按 DESIGN §11.2 及累计 `DEFERRED_VALIDATION.md` 实际执行。以下为交付后目标环境的统一路线，不代表已在施工机完成。

1. 使用第3节原定 Python/PyTorch 安装命令；记录 `python -VV`、`python -m pip freeze`、`nvidia-smi` 及真实 CUDA/BF16 能力。运行 `python -m unittest -v test_core`，确认设备可用的 CUDA 用例与 `tests.training_cli.TestTrainingCLI.test_actual_tensorboard_event_readback` 实际运行而非跳过。
2. 使用第4节 smoke 完整 CLI 联调命令，核对实际 2 update、4 draws、K=5、last 的 schema2/真实权重、EMA 独立评价、真实事件文件以及独立输入的 JSON/PLY。正常空 EOS 与 timeout 都可能发生；不要求随机模型学会几何。每个输出使用新目录。可用 `plyfile.PlyData.read()` 核对实际主网格与可选中面、完整输入及参考 PLY 的 vertex/face。
3. 单样本学习：按 DATA_SPEC 制作仅含一个真实配对的独立快照（S=1、索引0、真实厚度中位数及独立 database_id），再准备少量真实对象的独立快照。保留正式 YAML；以 smoke 配置副本作为小容量诊断起点，明确改副本的 `data.database`（建议绝对路径）、`train.output`、实际阶段 updates 和评价频率。根据真实学习曲线选择预算，不给出虚假已收敛阈值。按原训练入口启动新 run，不使用 `diagnose.py train` 替代正式训练与权重保存。核对训练 Plate/EOS、厚度 MAE、实际自主生成和固定集合漏板/重复板、正常 EOS，独立 PLY 可视化；不加入额外损失或强制动作。
4. 小规模学习链路确认后，再使用原默认容量、真实数据库和真实板数执行第4节独立性能诊断。先不启用 profiler 记录实际峰值/墙钟/数据等待，然后另开目录记录 SDPA 实际算子。单样本/少量样本、默认容量资源、正式随机训练按此顺序推进，不能用 CPU 时间推断目标 GPU。
5. 最后正式训练及独立部署：在新 run 中使用指向实际快照的正式配置；保存 `events.jsonl`、CSV、TensorBoard events、模型来源、独立 `metrics.json` / `run.json`、必要预测与环境信息。真实失败时回传日志与可复现配置，按问题修复。无训练恢复功能，不覆盖已完成 run。

有效待验要求集中在 DEFERRED_VALIDATION.md；关键历史实测及最新 EC-297 证据见 CONSTRUCTION_REPORT.md。整理前的入口文档可由上述 Git 基线恢复，更早的完整历史见原始备份 ZIP。正式配置未被调整为 CPU 或缩减容量；实际依赖版本与驱动兼容性在目标设备确认后记录。
