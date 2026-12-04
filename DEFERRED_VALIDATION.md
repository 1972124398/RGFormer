# RGFormer 当前必要待验证事项

本清单只保留会影响真实训练、目标部署或资源判断的事项。历史 EC 的极端数值专项、重复数据审查和已退役特性的验证记录不再逐条累积；历史证据可由 Git 追溯。

## R01 completion note

Completed in the available CPU environment: one real smoke training update through `diagnose.py`, including data draws, model forward, N+1 supervision, backward, the configured `clip_grad_norm_` call, AdamW and Weight EMA. The diagnostic reported `status=completed`; two samples were drawn and one optimizer update finished. This closes only the CPU one-update baseline item. It does not close real-data learning, autonomous EOS, target CUDA, default-capacity performance, TensorBoard event readback, checkpoint deployment or convergence.

## R02 completion note

Configuration resolution, sparse overrides, independent stages, legal disabled/zero-depth branches and strict checkpoint config loading were exercised on CPU. The existing CPU smoke diagnostic completed one additional real optimizer update with R01-matching loss and gradient norm. No new target-only validation category is introduced; the device/BF16, production capacity, learning, generation and deployment items below remain open.

## R03 completion note

CPU FP32/BF16 ordinary backward, frozen-Decoder input-gradient propagation, native non-reentrant RNG restoration, chunked attention and dual-memory replay, controlled EOS generation and an actual smoke AdamW/Weight EMA update completed. The shared sample autocast and FP32 geometry context preserve the previous dtype contracts. The former checkpoint+forward AD/private-level capability is retired by plan, not a pending validation. In the target environment, verify the same FP32/BF16 ordinary backward and RNG preservation with checkpoint enabled/disabled, including a stage-frozen child, using the planned real training and capacity runs below. CUDA is unavailable in the construction environment; no formal GPU memory/performance or autonomous learning claim is made.

## R04 completion note

Native activation values and first gradients, actual FP32/BF16 feature and geometry paths, strict EC-353 smoke model state loading, and a real CPU AdamW/Weight EMA update completed. The old standalone activation tail/stationary-point and higher-AD contracts are retired, not pending verification. Remaining legacy fusion/EOS/normalization/reduction implementations are assigned to their scheduled rounds. Target CUDA BF16 native activation/geometry training, formal capacity and real-data learning will be checked together in the existing target environment runs below; no extra standalone extreme-gradient validation is requested.

## R05 completion note

Native LayerNorm ordinary FP32/BF16 values and first gradients (including constant and small-variance rows), real padding/empty-source handling, checkpoint and frozen-Decoder input gradients, strict EC-354 smoke state loading and one CPU AdamW/Weight EMA update completed. Retired normalization-only extreme-range/constant/radial recovery and mixed higher-AD contracts are not pending verification. During the existing target CUDA BF16 training/capacity runs below, confirm native normalization and feature dtype transitions with real observations, padding and optional memory output norms. No additional standalone extreme-gradient suite is requested. CUDA, formal capacity, autonomous EOS and real-data learning remain open; `plyfile` and `tensorboard` are absent in this construction environment and their existing deployment/logging verification remains open.

## R06 completion note

The common MLP/first-affine continuation and prediction-head FP32 output path, feature stack, SwiGLU, LayerScale and DropPath ordinary CPU behavior passed the focused checks, including BF16 autocast and checkpoint RNG, actual GC and attention masks, and strict EC-355 smoke state loading. A real CPU AdamW/Weight EMA update completed with baseline-matching loss and gradient norm. The target Windows/CUDA BF16 training/capacity runs below must confirm ordinary feature/geometry dtype transitions, the five FP32 final prediction affines (including EOS), dropout/DropPath and checkpoint behavior at representative production sizes. No new extreme-gradient or higher-AD suite is requested. Full historical tests were not run; CUDA, real data, formal capacity, autonomous EOS and existing deployment/logging validations remain open.

## R07 completion note

Native FP32 softmax and ordinary first gradients, broadcast/partial/empty masks, real padding isolation and batched gathers passed the focused CPU tests, including GC, Observation Memory and Structure/Decoder empty-key paths. Four retained private contraction helper tests also passed. One real CPU smoke AdamW/Weight EMA update completed with the R01–R06 loss and grad norm. Ordinary public softmax bit-exact residual recovery and specialized higher-AD contracts are retired by plan, not pending validation; remaining private contraction consumers are scheduled for their own migrations. During the existing target Windows/CUDA BF16 and production-capacity runs below, confirm ordinary FP32 weight normalization under autocast, partial/all-empty scale/key masks, valid-token padding isolation and real training gradients, without creating a new extreme-gradient test matrix. Full historical tests and a new strict-load comparison were not run for this parameter-free change. CUDA, real-data learning, autonomous EOS and existing logging/deployment items remain open.

## R08 completion note

Native FP32 masked mean, population standard deviation, four-corner mean and ECA/MLP channel attention passed the focused CPU checks, including invalid NaN/Inf padding, empty masks and token axes, zero variance, grouped/broadcast counts, GC's rank-five neighborhood reduction, Geometry EMA's grouped pool and the real HistoryEncoder corner path. Pooling-only integer exact-rounding and specialized higher-order AD are retired by plan, not pending target validation. A real CPU smoke AdamW/Weight EMA update completed with the R01–R07 loss and gradient norm. The construction environment has no CUDA; during the existing target Windows/CUDA BF16 and production-capacity runs, confirm the same ordinary FP32 pooling boundaries and gradients on representative real batches. No separate extreme-range or higher-AD pooling suite is requested. Real-data learning, autonomous EOS, formal capacity and deployment/logging items remain open.

## R09 completion note

Native FP32 weighted message products and reductions completed ordinary CPU value/gradient tests and one real smoke optimizer update. The public integer product recovery and custom weighted-sum AD are retired. Target CUDA/BF16 and representative production-capacity runs should confirm the actual ordinary reductions and feature gradients; no separate extreme-range matrix is requested. Legacy contraction consumers remain scheduled for their corresponding migration.

## R10 completion note

Native FP32 affine and complementary fusion, feature-dtype grouped residual gates, independent learned group parameters, both feature input gradients, mixed/empty masks, checkpoint and disabled paths passed the focused CPU tests. One real CPU AdamW/Weight EMA update completed with baseline-matching loss and gradient norm. Public gate affine/fusion exceptional cancellation and tail/higher-AD recovery are retired, not pending validation. Geometry EMA's private composite backward remains scheduled for R47–R48. During the existing target Windows/CUDA BF16 and production-capacity runs, confirm ordinary group-gate and FP32 fusion dtype transitions, two-branch gradients and real padding behavior; no new extreme-gradient validation is requested. The full historical suite and a fresh strict-load comparison were not run. CUDA is unavailable; `plyfile` and `tensorboard` are absent, so existing target deployment/logging tasks remain open. Real learning, autonomous EOS and formal capacity remain unverified.

## R73 / EC-423 · 删除历史数学后端与失效依赖

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。直接相关 12 项 unittest 通过、0 失败（7.381 s），涉及真实 GC descriptor 静态/反向及 checkpoint、live 注意力坐标与静态缓存身份、实际 Geometry EMA 的 GC/CGC 双分支、真实 Encoder 静态几何复用、激活与 MLP/SwiGLU、旋转预测头和 CPU BF16 checkpoint 样本监督。使用 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` 在工程根目录实际执行 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，最终 4.1.423 报告 status=completed、退出码 0；原 sample_004/005 两次抽样、两次 backward、1 次 AdamW global_update、Weight EMA 已更新。loss=0.4004482924938202、loss_plate=0.2877392992377281、loss_eos=1.127090036869049、grad_norm=0.28040751814842224，与 R71 记录的相同 smoke 数值一致；未运行自主生成。宿主无关 spreadsheet warmup 警告不影响实际退出码。

本轮只确认计划内清理、直接功能及普通 CPU 训练路径；没有逐一组合验证所有正式开关，没有重跑全部历史测试，没有声称提高速度、默认容量就绪或学习收敛。目标 Windows/CUDA BF16、真实工业数据库、默认容量、学习/自主 EOS、实际 TensorBoard event、第三方 PLY 读回及已有 R11 必要项继续集中到后续实机联调。已退役内部旧符号、极端最后一位恢复、专门 forward AD/高阶 AD 不再作为待验项目。 不新增独立审计轮；按 R74–R80 和下方原有目标实机项目统一验收。

## R72 / EC-422 · 运行入口、依赖及路径体验

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3。实际执行 `python -m unittest -q test_core.TestCLIContracts test_core.TestCLIUsage tests.foundation_config tests.performance_diagnostics.TestPerformanceDiagnostics.test_training_cli_prefix_and_real_generation`，27 项通过、0 失败（10.175 s）。包括正式参数分派、模式互斥、非法阈值/时间拒绝、四入口在 `python -S` 下真实 `--version`、诊断子入口 help、独立工作目录的带 UTF-8 BOM YAML/中文空格路径解析、CLI 显式 output 优先、实际 CPU JSON 评价 F=1/mean_distance=0 与参考 PLY、真实二样本一次 AdamW/Weight EMA 更新和受控空 EOS。另实际执行 `tests.full_workflow.TestFullWorkflow.test_real_small_capacity_deployment_roundtrip` 及 `tests.inference_exports.TestRealInference.test_failure_exit_codes_and_preparation_diagnostics` 两项，均通过（18.047 s）。完整小容量真实训练 2 updates/4 draws，实际 last 写入、跨目录严格 EMA 加载、固定 K=5 评价、无需原训练 YAML 的独立生成与 JSON/PLY 导出，以及实际推理 JSON 再评价；这次 1 s guard 下固定评价 5 次 timeout、独立推理 timeout（155 个已接受板，数量为该次机器实际结果而非上限）、JSON F=0，未产生 best，正确保留失败前缀与状态；不构成自主 EOS 或学习证据。完整 workflow 以 RecordingWriter 替代缺少的 TensorBoard。另在 `python -S` 下真实执行 train，缺 torch 时退出 1 并明确指出安装来源，未建立输出目录。共 29 项直接相关功能方法通过；宿主无关 spreadsheet warmup 警告未影响两个 unittest 退出码。

**边界与待验：** 当前没有目标 Windows/CUDA GPU、真实工业数据库、TensorBoard 或 plyfile。Linux 实际中文空格路径、BOM 和 CPU 真实链路通过不等于 Windows/PowerShell 或 CUDA 实测。最终统一联调按新版 README 从含空格/中文的工程/数据/输出路径安装官方 cu128 wheel 与其余依赖，真实运行 GPU 小容量诊断、正式训练与固定评价/独立推理，核对配置相对路径、实际错误提示、正式容量 BF16、真实 TensorBoard event/PLY 读回和工业学习、资源。CPU 测试替身不作为 TensorBoard 通过；本轮没有重跑全部历史测试，不新设独立审计轮。既有 R11、正式容量及真实工业学习、自主 EOS、工业评价/导出等待验继续开放。

## R71 / EC-421 · 性能诊断收敛

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。实际执行 `python -m unittest -v tests.performance_diagnostics`：4 通过、1 CUDA 跳过、0 失败（22.025 s）；`python -m unittest -q tests.generation`：18 通过、1 CUDA 跳过、0 失败（1.129 s）。合计 22 个直接相关方法通过、2 跳过；包括真实有/无计时训练 UpdateRecord、模型 state、EMA state 和 CPU RNG 完全相同，真实 opt-in SDPA 算子、checkpoint 独立诊断、正常空 EOS/真实 timeout、长 ADD 序列及生成停止边界。额外执行原 `diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation`（使用工程外独立临时 output），退出码 0，status=completed；sample_004（index=3，64/64 点，1 板）与 sample_005（index=4，3/64 有效点，2 板），2 micro-batches/2 draws/2 backward、1 global_update，EMA 已更新。base_lr=0.0002，loss=0.4004482924938202，loss_plate=0.2877392992377281，loss_eos=1.127090036869049，grad_norm=0.28040751814842224。本次 CPU 测得完整 update 6.0044 s，数据等待 0.01715 s，encode 1.67658 s，decode 0.44126 s，match 0.00661 s（含 cost 0.00117 s / Hungarian 0.00348 s / recompute 0.00182 s），backward 3.54426 s；仅为本机小容量单次有测量运行，不用于正式吞吐或 GPU 加速结论；generation 在此 smoke 命令中显式跳过。宿主无关 spreadsheet warmup 警告与 opt-in profiler 说明未影响退出码 0。

目标 Windows/CUDA BF16、正式容量、真实工业数据库与训练/自主 EOS 尚未验证。在 R78 及最终统一实机联调中，用现有 diagnose train/infer（默认无 --profile-sdpa）读取实际 wall_seconds、data_wait、encode/decode、cost_matrix/Hungarian/recompute、backward、optimizer/EMA 和 model-device allocator baseline/peak；按实际问题另起独立目录使用 --profile-sdpa 获取首个真实算子路径；比较相同配置与测量设置，不叠加重叠时间。CUDA timing/peak 与后端算子实测缺失，CPU 的 cuda_memory/device_stream_seconds 为 null，loader interval 也是 CPU-only；未宣称 GPU 速度、显存提升或工业收敛。既有 TensorBoard event、第三方 PLY、目标部署及 R11 等必要待验保持开放。未运行完整历史测试，无新增独立审计轮。

## R70 / EC-420 · 训练日志精简

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。实际运行 `python -m unittest -q tests.training_cli` 与 3 项直接 checkpoint 事件发布方法（committed_checkpoint_survives_event_sink_failure、publication_cancel_after_evaluation_event_and_first_sync、publication_cancel_between_best_and_last_keeps_committed_best），合计 14 项，12 通过、2 项因缺少 TensorBoard 跳过、0 失败（unittest 14.233 s，退出码 0）。包括正式 CLI 真实两阶段 AdamW/Weight EMA 更新，实际三次 update 中仅在第 2/3 次记录训练指标、评价在第 1/2/3 次分别产生真实指标与 last；终端显示的最近评价分别为第 1/2 次，CSV、JSONL 与 SummaryWriter 替身的实际步一致。保留真实零/未定义距离及双精度标量、中文输出路径、失败窗口、取消、已有权重保护、已提交权重后的事件失败与标量关闭失败不产生虚假完成。评价采用高 EOS 初始偏置的实际空 EOS 路径，不是自主学习证据。宿主 spreadsheet warmup 警告不影响测试退出码。

当前无 CUDA、目标 Windows、真实工业数据，tensorboard 与 plyfile 未安装。最终目标联调应安装真实依赖，运行短正式训练并用 TensorBoard EventAccumulator/UI 读回 train/loss、loss_plate、loss_eos、lr/*、train/grad_norm 及 evaluation/*，核对实际 global_update、原 DT_DOUBLE 距离/grad_norm、null 缺点与真实零、阶段末/评价独立节奏，并观察真实训练终端及中文路径、评价和模型文件。本轮仅验证实际 CPU 训练与 SummaryWriter 替身，未验证真实 event 文件、UI 曲线、目标 GPU 性能或工业学习；未重跑整仓历史测试。既有 Windows/CUDA BF16、正式容量、真实工业自主 EOS、第三方 PLY、部署、R11 等必要待验继续开放，不额外设立独立工程审计轮。

## R69 / EC-419 · PLY 及导出工作区

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。实际执行 `python -m unittest -q tests.inference_exports`，30 项全部通过、0 失败、0 跳过（unittest 13.017 s，进程退出码 0；宿主 spreadsheet warmup 警告未影响结果）。独立 Python struct 实际读回一般非对称三轴旋转、不同长度/宽度/厚度、原角点顺序、外向封闭三角面、全局面索引、颜色跨分块和 palette 周期、空网格、全量 XYZ、后块顶点溢出拒绝及无覆盖、联合/独立文件字节一致和实际独立推理。在同一模型权重下真实执行两次 ADD 后受控 EOS，开关可选中面/输入 PLY 和颜色，预测 JSON 字节、主网格坐标和面索引一致；受控 EOS 不是自主学习证据。

当前无目标 Windows/CUDA，且 `plyfile`、`tensorboard` 未安装；第三方 PLY 读回尚未执行，随最终目标联调使用 plyfile 读回真实 solid/midplanes/input_xyz/reference（含空网格、有色及无色），核对 double/uchar/int 类型、面绕序、完整原始点数/顺序、实际工业模型输出与 JSON/run.json 一致性，并按既有统一验收记录代表性大导出的实际时间/RSS。普通 FP64 舍入允许差异，已退役的极端次正规、精确抵消残差及不可表示中间值恢复不再列为待验；真实非有限输出拒绝保留。不承诺 PLY 性能增益或 GPU 学习。未重跑完整历史测试、训练或正式容量；既有目标 CUDA/BF16、工业数据学习/自主 EOS、权重部署、Windows 文件系统、TensorBoard event 和 R11 等必要待验保持开放。

## R68 / EC-418 · 权重保存与结果目录保护

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。实际执行 11 项 checkpoint/目录/固定评价发布用例（unittest 11.940 s）及 13 项导出/独立推理/目录用例（4.867 s），合计 24 个不同测试方法通过，0 失败、0 跳过。最终将暂存发布入口限定为无参数的独占发布调用后，相关 3 项再次通过（0.834 s），不重复计数。覆盖真实两次 AdamW/Weight EMA 更新后的 last/raw、last/EMA、best 权重读回及独立部署，普通写入/fsync/replace 失败与首次竞争保护、取消于评价事件/私有文件同步/两次提交之间的边界、事件写入失败后已提交 last 状态、训练 owner 的独占和失败释放、独立评价命名空间、联合导出字节一致、全量 XYZ 暂存与释放、独立推理空 EOS、竞争与失败后重试。EOS 决策受控的实际生成证据不代表自主学习。宿主 spreadsheet warmup 启动警告未影响各测试进程退出码 0。

当前为 Linux CPU 环境，缺少目标 Windows/CUDA 与 plyfile、tensorboard。目标联调中的真实工业 last/best 保存、Windows 本地目标文件系统独占 rename 与关闭后 replace、普通目录占用/取消保留旧权重、跨目录部署、完整正式容量与真实学习继续统一验收；真实 TensorBoard event 和第三方 PLY 读回及既有 R11 等必要待验保留。不承诺跨文件事务、断电持久性或非合作外部进程篡改保护；不新增独立工程审计轮。未运行完整历史套件、正式 GPU 容量或真实工业训练；R69 的 PLY 顶点数学与工作区、R70 的日志精简留待后续。

## R67 / EC-417 · Checkpoint schema 与加载

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。15 项配置测试与 6 项直接 Checkpoint 功能测试共 21 项通过，0 失败、0 跳过（unittest 13.646 s）；包括实际两次 AdamW/Weight EMA 更新后的 last/raw、last/EMA、best 权重保存和重载、独立评价来源核对、未选 state 损坏拒绝、整数 dtype 隐式转换拒绝、扩展指标与 OrderedDict 兼容、CPU RNG/设备隔离。另从 Git EC-350（05d1fa1b726ef958742b2fe87722c4c689797bdc）历史源码用相同 smoke 配置真实构造 1387 个 state tensors / 995171 个元素；经 EC-417 strict=True/assign=False 加载、受控阈值实际空 EOS 固定评价、schema-2 保存和再次共用加载，所有名称、形状、dtype 和数值逐项一致。该旧权重仅为未训练构造兼容诊断（计数为诊断 schema 占位），不作为训练权重交付。宿主 spreadsheet warmup 启动警告未影响 Python 测试结果。

目标 Windows/CUDA BF16 正式容量、真实工业训练权重的跨目录部署、真实自主 EOS、TensorBoard/第三方 PLY 及既有 R11 等必要待验继续合并到最终目标联调；本轮未执行完整历史测试或新增正式容量/性能比较。无新增独立工程审计项。 目标部署合并确认真实训练 last/raw、last/EMA、best 文件迁移后的 CPU 解包、严格重建及仅所选模型进入目标 GPU；历史 EC-350 兼容诊断已通过，不要求另行重跑。R68 保存事务已完成代码施工，目标文件系统行为按 R68 记录合并验收。

## R66 / EC-416 · 独立推理和几何 JSON

Linux / Python 3.13.5 / CPU PyTorch；`python -m unittest -q tests.inference_exports tests.checkpoint_files.TestCheckpointFiles.test_real_update_publication_and_detached_model_roundtrip tests.full_workflow` 实际 31 项全部通过，0 失败、0 跳过（unittest 53.076 s，退出码 0）。直接覆盖严格 JSON 字节/顺序/全局 ADD 编号、空和失败前缀、有界联合数值块、完整原始 XYZ、独占结果发布、采样/恢复异常及 CLI 0/1/130。真实两次 optimizer update 的 last/raw、last/EMA、best/EMA 权重均移出原训练目录，删除原目录后只使用独立复制的中文名 TXT 走实际部署入口，真实编码/几何/ADD/导出，EOS 动作受控；禁止数据库、YAML 与 h0 初始化，读回 JSON 原几何完全一致。另一次真实短训练 updates=2、draws=4、固定 K=5，五个对象均 timeout，未产生 best；独立部署实际 timeout、保留 75 个已接受板件，JSON 评价 F=0.0。受控 EOS 的测试只证明部署行为，不证明自主学习。宿主 spreadsheet warmup 启动警告未影响结果。

目标 Windows/CUDA BF16、真实工业 last/best 迁移部署、正式容量及实际自主 EOS 仍需统一验收；真实第三方 plyfile 读回和 TensorBoard event 依赖缺失，当前 PLY 使用独立 Python struct 实际读回，真实短训练日志使用既有 SummaryWriter 替身。未重跑完整历史测试、真实工业学习或正式容量。继续保留 R11 及既有必要待验，不新增单独工程审计轮。

## R65 / EC-415 · 统一自主生成

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，`python -m unittest -q tests.generation tests.fixed_evaluation` 最终 36 项中 34 通过、2 项 CUDA BF16 跳过、0 失败（unittest 15.720 s，退出码 0）。覆盖 513 ADD 后 EOS（脚本动作）、真实 FP32/BF16 网络编码/固定 K/V/增量缓存与两步 ADD+EOS（仅 EOS 受控）、空 EOS、终端不用几何、非有限 raw/四字段/logit、真实前缀独立存储、编码/解码/传输/快照边界的取消与超时及同时到达时取消优先、异常分类、runtime/mode/精度恢复、正式固定评价及训练状态恢复。初次测试启动因新增测试的转义语法错误失败，已改为括号式 with，最终整组通过；宿主 spreadsheet runtime 启动警告未影响最终退出码。

目标 Windows/CUDA BF16 的真实当前流编码同步、logit D2H 与 packed ADD D2H、实际长序列缓存资源和取消/超时响应随真实工业自主生成与正式容量统一确认；无 guard 路径在 CUDA 上首个 logit 对前序编码的完成依赖亦待目标实机确认。本轮无 CUDA、未做真实工业自主 EOS 学习、未重跑整仓历史套件或 100 次人工学习；真实 event/PLY、独立部署、工业完整评价及 R11 既有待验继续开放，不额外建立工程审计轮。CPU 控制 EOS 与脚本长序列是功能证据，不代表真实学习、真实长序列资源或 GPU 性能。

## R64 / EC-414 · 正式评价事务与独立评价

Linux / Python 3.13.5 / CPU PyTorch，最终执行 `python -m unittest -q tests.fixed_evaluation tests.checkpoint_files`，31 项中 30 通过、1 项目标 CUDA BF16 跳过、0 失败（unittest 20.656 s，退出码 0）。覆盖实际短训练两次 optimizer update、四个固定样本的真实编码/增量生成和 CPU 几何（仅 EOS logits 受控，不是自主学习证明）、raw/EMA 快照独立性、原位参数和 optimizer 状态、冻结模式/runtime/matmul precision/RNG 恢复、真实部分 EMA 加载中断、raw/RNG 恢复期间取消、恢复失败诊断行、loader 提前结束及输入失败、已有权重保护、真实权重往返、独立同/异数据库及 JSON 输出占用保护。宿主 spreadsheet warmup 警告不影响 RGFormer 测试结果。

在最终 Windows/CUDA BF16 环境及代表性工业数据库上，结合真实训练的正式固定评价确认 raw/EMA 独立快照（含跨设备）、冻结模式/runtime/matmul precision、CPU/CUDA/Python/NumPy RNG、Windows worker 结束及独立 reader 清理；实际失败/取消必须不发布新的可用报告或更新 best，已成功提交的权重文件保持。同/异数据库的独立 checkpoint 评价、JSON 几何与实际第三方 PLY、TensorBoard event 读回随部署统一确认。R57–R64 真实工业完整评价耗时/RSS、正式容量、真实学习、自主 EOS 和 R11 既有待验保持开放；不增加单独工程审计轮，不将状态恢复解释成外部 run 可续训。当前无目标 CUDA/真实工业数据，plyfile/tensorboard 缺失。

## R63 / EC-413 · 固定评价集合与统计归约

**实际功能证据：** Linux / Python 3.13.5 / CPU PyTorch，`tests.fixed_evaluation` 16 项中 15 项通过、1 项目标 CUDA BF16 跳过，0 失败（unittest 7.846 s）。真实短训练执行两次优化更新、四个固定样本的真实编码/增量生成及 CPU 几何（仅用 hook 控制 EOS 行为，不能当作自主学习证据）；还覆盖真实缺失扫描、空 EOS、timeout 前缀、EOS 后几何异常、固定分母、未知板数、成对 null/真实零距离、F=0 的成功样本、关闭 IoU、舍入优先级/完全同分、非法次序、伪造完成数、取消及 loader 提前结束。旧最大有限值指数补偿专项按计划退役。 另外两项直接 checkpoint 消费者功能测试通过（真实更新后发布/独立模型往返、全失败及取消不破坏既有文件，10.252 s）；合计 17 通过、1 CUDA 跳过、0 失败。宿主 Python 启动时的 spreadsheet warmup 警告与 RGFormer 无关，两次测试进程均退出 0。

**边界与待验：** 当前无目标 CUDA/BF16、真实工业数据库、`plyfile`/`tensorboard`。未重跑整仓历史专项、100 次人工学习或真实工业评价；R57–R63 在实际工业完整评价中统一确认时间/RSS、真实评分、固定身份/分母、可恢复失败、null/零及 best 选择；目标 Windows/CUDA、正式容量、真实学习/自主 EOS、日志/PLY、部署和 R11 既有待验继续开放。标准 FP64 归约容许正常舍入，求和溢出明确失败；退役极端指数恢复不列为待验。

## R62 / EC-412 · 可选材料 IoU 积分

80 项直接 CPU 评价方法通过（普通 FP64 体积、原始 PCG64 采样/联合板序、首覆盖、重叠/错位/厚度、不等体积和尾块、开关/空预测、原生不可表示体积和非有限积分失败、取消、JSON/固定评价与不参与 best）。旧体积指数/尾数及极端比值恢复已按计划退役，不是欠验。

R57–R62 的实际工业完整评价合并确认：代表性真实模型及实际较大板数、K、宽源、多小板、密集重叠、重复板的材料 IoU 与中面 C/Q/F、双向距离、原始参考直径和材料开关，记录完整评价耗时/RSS，尤其关注 R61 已观察到的重叠/重复输入资源取舍。未实际运行工业数据或新资源基准，不承诺性能提升。本轮不重跑历史训练/整仓套件。CPU-only PyTorch、`plyfile` / `tensorboard` 缺失；目标 Windows/CUDA BF16、正式容量、真实工业学习、自主 EOS、日志/PLY、独立部署及 R11 既有待验继续开放，不新增单独工程审计轮。

## R61 / EC-411 · 材料盒成员关系

最终 77 项相关 CPU 评价方法通过（真实三轴 inclusive 成员、旋转/重叠/错位/厚度、有界 any、原序首覆盖/PCG64、固定评价消费者及失败/取消）。区间直接覆盖、旧递归树、prefix/suffix 排程及独立 cache/LRU 已按计划退役，不列为额外待验；有限坐标范围下的固定目标块真实短路保留。R62 才迁移体积权重及积分归约。

随 R62 后实际工业完整评价统一确认多小板/宽源、密集重叠、重复板、实际较大 K 和板数下的材料时间、RSS、实际 IoU 与中面结果。合成三组128板 IoU 均与 EC-410 一致，但简化搜索仍较旧专项慢，特别是重复板；不承诺实际工业性能改善，不新增独立工程审计轮。本轮未重跑训练/整仓历史套件；CUDA 不可用、plyfile/tensorboard 缺失，既有目标 Windows/CUDA BF16、正式容量、真实数据学习、自主 EOS、日志/PLY/部署及 R11 待验继续开放。

## R60 / EC-410 · 面积积分与中面指标

95 项相关 CPU 评价功能方法通过，含原生 FP64 面积加权和不等尾块、解析/旋转/拆合重复、参考直径归一化、实际非有限积分失败、独立 JSON 与固定评价消费者。普通 FP64 结果允许标准舍入；已移除的表面指数工作单位、不可表示面积与末位恢复不列为额外目标。材料路径及旧体积辅助仍由 R61–R62 继续施工。

在既定目标工业完整评价中，R61–R62 完成后与 R57–R59 合并验证代表性实际模型的面积加权 C/Q/F、双向距离、原始参考直径归一化及材料开关，记录整评价耗时/RSS；不新增极端位级或历史训练重复验收。本轮未运行整网训练/历史学习或整仓套件，CUDA 不可用且 plyfile/tensorboard 缺失。实际工业数据、正式容量、真实学习/自主 EOS、目标 Windows/CUDA、日志/PLY 及部署的既有待验继续保留。

## R59 / EC-409 · 表面最近距离分块

CPU 93 项评价功能方法通过；默认 g=16 的 256×256、1024×1024 合成方向和宽源面/旋转小板/重叠大板实际完成，与 EC-408 逐点或积分结果一致。单源线性变换 bank 只保留每目标 112 字节的三数组；下界准备最多 4096 目标、直接工作区不超过 65536 pairs 且遵循 plate chunk。退役递归候选树、上下界多段 band、eager/streamed LRU 与旧证书内部结构，不列为欠验；普通距离、取消、非有限拒绝、等号阈值继续保留。

目标真实工业评价中，在 R60–R62 完成后与 R57 一并实测实际完整双向表面、参考直径和材料积分耗时/RSS；尤其确认源板很宽、密集重叠或目标数远超合成千板的真实候选与线性 bank 内存代价。合成单次时间不代表工业性能，不单独新增旧证书审计轮。训练/模型路径未改，不重跑历史学习；CUDA 不可用，plyfile/tensorboard 缺失，实际工业数据、正式容量、真实学习、自主 EOS、日志/PLY、目标部署和其他既有待验继续开放。

## R58 / EC-408 · 局部坐标与有限矩形距离

最终 v4.1.408 全部 113 项几何评价模块及 5 项固定评价消费者 CPU 功能方法通过。普通有限矩形内外/边角/法向、原始 FP64 一般旋转与同源局部几何、材料盒三轴 inclusive、真实固定评价与失败/取消得到实际证据。局部变换 dyadic/低字、sub-ULP 面差恢复和次正规整数三轴单舍入已按计划退役，不作为欠验。保留原分块/缓存、最近距离、首覆盖、积分公式及保守筛选；R59–R62 继续收敛其生产策略。实际工业最大板数下需与 R57 的 reference diameter 一并测量完整 CPU 评价耗时/RSS，确认实际分块与材料选项在常规几何上可用；不要求逐轮额外极端精确字测试。目标 Windows/CUDA BF16、正式容量、真实工业学习、日志/部署既有事项继续开放；本轮未重复旧 CPU 学习或训练诊断，CUDA 不可用且 `plyfile` / `tensorboard` 缺失。整仓历史套件未执行。

## R57 / EC-407 · 评价参数银行与参考直径

26 项直接 CPU 功能方法全部通过；一般旋转板件、解析参考、4099 板件真实有界工作区及固定评价/独立 JSON 消费者已验证。三组合成参考 EC-406/EC-407 实际直径一致、实测 pair 核工作量下降。本轮未改训练路径，未重复旧 smoke/学习；不是新的真实学习证据。实际工业最大 reference 板数下，需在统一验收测量线性 offset bank、整数排序和块 bounds 的 CPU RSS、单层上界扫描及完整评价时间；极端下的末位精确字/递归证书已退役，不列为待验。目标 Windows/CUDA BF16、真实工业数据、正式容量与部署等既有项目继续保留。

## R56 / EC-406 · 整网接口与五 Head

18 项相关 CPU 功能方法最终通过、1 CUDA 跳过；实际 EC-405 小容量 state_dict 全 1387 项严格加载、正式默认模型 CPU 构造、实际 SQLite 双样本 AdamW/Weight EMA update 及原 R32 独立人工 S=1 的 100 次正式训练/raw 自主评价均完成。原始 R32 同源诊断第 40/60/80/100 次正常一板 EOS、C/Q/F=1 的结果已复现，末次平均距离 1.500736103e-05；不再将 R56 原人工学习复验列为欠验。

目标 Windows/CUDA BF16 与既定正式容量及真实工业训练统一确认：实际三个独立 checkpoint 开关与冻结子模块、共享 live Observation 输入和固定双 bank K/V、五 FP32 末层、完整 N+1 与长前缀梯度、实际默认容量资源/吞吐。当前无 CUDA、tensorboard、plyfile，正式容量完整前后向、真实工业多板/变长学习及自主 EOS、真实 event/PLY、独立部署文件与 R11 既有目标验证继续开放。未执行完整历史套件；本轮实际学习是同一人工训练样本，不等于真实数据泛化。R76 按计划再复验。无需用户逐轮重跑或新增单独工程审计。

## R55 / EC-405 · 增量缓存与 Decoder Block

23 项直接相关 CPU 功能用例全部通过；全六残差增量/全序列因果公式、K/V 与输入后缀、width1、BOS/ADD 位置、错误缓存、空读、末步到最早 token 及最早预测的普通梯度、固定 K/V、checkpoint/冻结、CPU BF16 均有实际证据。真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-404 loss/grad_norm 一致。目标 Windows/CUDA BF16 中合并确认实际左填充/cache dtype、完整长序列前缀、固定双记忆与跨步反向、replay/RNG/冻结及正式容量资源。不增加单独工程校验轮；无 CUDA、tensorboard、plyfile，生成跳过、完整历史套件和独立旧权重 strict-load 未执行。既有真实工业学习、自主 EOS、正式容量、日志/PLY、独立部署和 R11 待验保持开放。

## R54 / EC-404 · 历史几何编码与关系偏置

23 项直接相关 CPU 功能方法通过，实际双样本 AdamW/Weight EMA update 与 EC-403 loss/grad_norm 一致。D4、原生七维关系/普通梯度、真实双层独立关系偏置、七步自身预测前缀、BOS、动态位置、冻结 Decoder、CPU BF16、非重入 checkpoint/RNG 已有 CPU 证据。旧 `right_tail`、选定乘积恢复、精确字及相应专项测试按计划退役，不再列为目标验证项。目标 Windows/CUDA BF16 在正式训练中统一验证真实历史几何和每层 bias、长序列完整中心/法向及参数梯度、checkpoint/RNG 和显存吞吐。无 CUDA、tensorboard、plyfile；完整历史套件与独立旧权重 strict-load 未执行，生成按命令跳过。工业学习、自主 EOS、正式容量、日志/PLY、部署与既有 R11 项继续开放。

## R53 / EC-403 · Structure Encoder 连续参考与层序

14 项直接相关 CPU 功能方法通过；实际 SQLite 双样本 AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-402 一致。初始 Z/U 公式、零层、关闭 local、无 CGC/零深度 CA/EMA、单层与多层共享观测输入、空观测 cross 参数零梯度、非有限 padding、最后有效观测 key 梯度、逐层参考更新、冻结输入梯度、CPU BF16 和整层/分段 checkpoint 已有实际证据。完整历史测试及独立旧权重 strict-load 对照本轮未执行，参数构造不变。

在既定目标 Windows/CUDA BF16 与真实工业/正式容量训练中合并确认：共享观测输入的 FP32 初始池化与 BF16 K/V 梯度累积、各层 live U/全对 CGC/全 key 观测读取、空样本、单层与多层、非重入 RNG、缓存预算和真实显存/吞吐。当前无 CUDA、tensorboard、plyfile；生成跳过，真实学习、自主 EOS、日志/PLY、独立部署及 R11 既有待验保持开放，不新增独立工程检查轮。

## R52 / EC-402 · Observation Memory 采样与插值

最终 22 项相关 CPU 功能方法通过、1 CUDA 跳过；实际 SQLite 双样本 AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-401 一致。真实细粗独立种子及身份、超容量重合点、正距离与零距离、少邻居和缺失级、全空 mask、真实多 stage 公式/梯度、BF16 和 checkpoint 已有 CPU 证据。未运行完整历史套件或独立旧权重 strict-load 对照，参数构造不变。

随既定 Windows/CUDA BF16、默认/正式容量和真实工业训练统一确认：各实际 stage 的精确细源 gather-first 及独立粗源、跨级 min(d)/d 与零距等权、选中源 mask、分块 FP32 加权归约、静态 plan 复用和实际梯度；不同 GEMM 形状的正常舍入与显存/吞吐取舍需实测。没有 CUDA、tensorboard、plyfile；真实学习、自主 EOS、日志/PLY、部署和 R11 既有待验继续开放。本轮生成跳过，不新增单独工程或极端数值审计轮。

## R51 / EC-401 · Stem、Transition、Encoder 与 GRC

原 Encoder/padding 相关 19 项 CPU 方法通过、1 CUDA 跳过；最终最大 K local gate 调整后的 3 项直接功能复验与新增模块零 Block/混合 stage 前后向通过。实际双样本 AdamW/Weight EMA update 完成且 loss/grad_norm 与 EC-400 一致。首次新增用例发现正式 YAML 本来要求正 stage depth；不扩大配置契约，直接验证模块零 Block 路径。无需独立工程审计轮。

在既定 Windows/CUDA BF16 与正式容量真实训练中统一确认：实际 Stem 和降容量 Transition 采样身份、同容量 Neighborhood 与 Attention layout 复用、gate-only 最大 K、EMA 独立 K、关闭局部/全局分支、非有限 padding 隔离、正常反向及 checkpoint 资源边界；实测 GPU 显存和吞吐。当前无 CUDA，完整历史测试、实际工业学习/自主 EOS、正式容量、真实 event/PLY、独立部署和 R11 已有待验保持开放。生成本次跳过。

## R50 / EC-400 · 原生 SDPA 与固定 K/V

已完成：原生 SDPA 普通一阶梯度、多头完整 prefix、train/eval dropout、bool/additive mask、空 bank、空间 bias 开关、BF16、分块/固定双记忆投影及冻结输入梯度的 29 项相关 CPU 功能方法；真实 SQLite 双样本 AdamW/Weight EMA update（生成跳过）与 EC-399 一致。专项 forward AD/math backend 分派已退役，不再要求验证。

目标统一待验：Windows/CUDA BF16 的实际 SDPA 后端、加性偏置/mask、空 bank、train dropout 与非重入 replay、固定 K/V 及正式容量下的峰值显存和吞吐。完整历史测试、独立旧权重 strict-load 对照本轮未执行；无参数结构改动。真实工业数据、学习、自主 EOS、日志/PLY 与独立部署仍沿用以下既有统一验收项目，不为本轮增加重复工程检查。

## R49 / EC-399 · 空间 Attention 几何与缓存

本轮直接 FP32 方向/范数、单一有界静态距离缓存、真正同集合与跨集合 mask、live U 更新及梯度、真实 Encoder 多 reader、BF16 和 checkpoint 已通过 20 项相关 CPU 功能方法及真实 EC-399 双样本 AdamW/Weight EMA update（生成跳过）。镜像段、紧凑矩形、多级距离缓存、旧极端范数补偿已按计划退役，不列为待验。

在既定目标 Windows/CUDA BF16 与正式容量真实训练中合并确认：空间偏置 FP32 query-minus-key、正常距离和 live U 梯度、每有序静态集合距离预算和原 query partition，以及实际显存/吞吐（单一距离缓存相比旧小规模全描述缓存的真实资源取舍）。固定 bank K/V 继续 R50 施工；不新增独立工程审计轮。CUDA、tensorboard、plyfile 缺失，完整历史测试未运行。真实工业学习、自主 EOS、日志/PLY、部署、正式容量与 R11 既有待验继续开放。

## R48 / EC-398 · 观测记忆融合与 contraction 退役

21 项直接相关 CPU 功能方法最终通过，实际双样本 AdamW/Weight EMA update 与 EC-397 loss/grad_norm 一致。真实多级投影与逆距离/零距离插值、有效级/缺失级、仅粗源、全空行与 batch、异宽 stage、隐藏 GELU、独立粗源、类型 embedding、可选 LayerNorm、普通输入及全参数一阶梯度、CPU BF16、真实 Encoder/Structure 前后向与 checkpoint/RNG/chunk 已有证据。旧联合 contraction、精确残差、次正规及专用 JVP/VJP 按计划退役，不列为新增待验；当时保留的 Decoder spatial-dot tail 已在 R54 退役。

在既定目标 Windows/CUDA BF16、正式容量和工业训练中合并确认实际融合 FP32 权重/归约、不同级有效 mask、跨级插值、真实前后向、静态 plan 复用和 checkpoint 资源；实际测量显存/吞吐，不由 CPU smoke 推断加速。当前 CUDA、tensorboard、plyfile 不可用；生成跳过，完整历史套件及新一轮独立旧权重 strict-load 对照未运行。真实工业学习、自主 EOS、正式容量、日志/PLY、部署及 R11 既有待验保持开放，不增加独立工程或极端数值审计轮。下一轮 R49 继续空间 Attention 几何与缓存。

## R47 / EC-397 · Geometry EMA 组门控原生化

11 项直接相关 CPU 功能方法通过，实际双样本 AdamW/Weight EMA update 与 EC-396 loss/grad_norm 一致。真实 GC/CGC A/B 分支、逐样本逐组 FP64 交叉池化公式及普通 X/U/各参数梯度、共享/独立组、原生正饱和、混合/全空 mask、零层/disabled、零深度零 token、CPU BF16 与真实 chunk/Structure checkpoint 已有证据。旧私有复合 VJP、门参数精确字、极端饱和尾部与专用 AD 按计划退出契约，不列为新增待验。

在既定目标 Windows/CUDA BF16、真实工业数据和正式容量训练中合并确认实际 A/B 特征 dtype、FP32 组池化/交叉内积/门融合、各组 gamma/beta 与两分支的正常一阶梯度、共享/独立组、真实分块与 checkpoint、显存及吞吐。当前 CUDA、tensorboard、plyfile 不可用；生成跳过、完整历史套件及本轮独立 strict-load 对照未运行。真实工业学习、自主 EOS、正式容量、日志/PLY、部署及 R11 既有项目保持开放，不增加独立极端或工程审计轮。Observation Memory 剩余 contraction 和共享辅助清理按 R48 继续。

## R46 / EC-396 · CGC Softmax、消息聚合及尺度门

15 项直接相关 CPU 功能方法最终通过；真实双样本 AdamW/Weight EMA update 完成且 loss/grad_norm 与 EC-395 一致。CGC 旧极端 logit、方向及 joint contraction 修复退出当前契约，不作为新增待验。目标 Windows/CUDA BF16 的普通多尺度 CGC 值、U/参数一阶梯度、真实分块/共享组、正式容量显存与吞吐，随既有目标训练和容量验收统一完成。当前 CUDA、tensorboard、plyfile 缺失；完整历史套件未运行，真实工业学习、生成/EOS、日志/PLY 和部署依旧开放。共享 contraction 退役留 R48。

## R45 / EC-395 · CGC 连续几何构造

12 项直接相关 CPU 功能测试通过，实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-394 loss/grad_norm 一致。普通分块 FP32 delta/d/eta/d²、零与重合距离、固定/重复尺度、独立 FP64 分组 CGC 公式及原参数/U 梯度、下一层参考更新、同层 live 几何复用与显式分段 checkpoint 输入、整层流式回退及 CPU BF16 已有证据。CGC 旧权重与消息方向补偿仍是 R46 的计划内生产迁移，不增加独立极端精度验证轮。

在既定目标 Windows/CUDA BF16 与正式容量、真实工业训练中合并确认连续几何 FP32 dtype、零距离/参考更新梯度、共享/独立 EMA 组、真实 query chunk 的正常一致性、分段/整层 checkpoint 及几何 bank 复用的实机显存和吞吐。固定 bank 的 1 MiB 可见数组预算不等于总激活峰值。当前 CUDA、tensorboard、plyfile 不可用；生成跳过，完整历史套件未运行，真实工业学习、自主 EOS、正式容量、日志/PLY、部署与 R11 既有待验保持开放。下一轮 R46 继续 CGC Softmax、消息聚合及尺度门。

## R44 / EC-394 · GC 多尺度、统计及输出融合

29 项直接 CPU 功能用例最终通过，实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-393 loss/grad_norm 一致。普通 masked softmax 与加权消息/可选均值、部分有效尺度、全空有效中心与 bias、padding、重复 K 的独立尺度参数、同集合/跨集合、静态 count 与固定描述缓存、真实分块/checkpoint/Encoder 和普通一阶梯度已覆盖。旧 GC 尺度融合极端抵消、次正规及专用 JVP 按计划退役，不列为待验；CGC 独立实现留 R45–R46。

目标 Windows/CUDA BF16 与正式容量/真实工业训练中合并确认实际尺度门、统计 MLP、可选均值、真实 mask、组共享与 checkpoint 资源。新增每锚点每尺度一个整数计数、跨重叠尺度列表复用固定描述的显存/吞吐收益需实测；CPU smoke 不替代实机。当前 CUDA 不可用、tensorboard/plyfile 缺失，生成跳过、完整历史套件未运行。真实工业学习、自主 EOS、正式容量、日志/PLY、部署与 R11 既有待验保持开放，不增加独立工程或极端精度审计轮。下一轮 R45 为 CGC 连续几何构造。

## R43 / EC-393 · GC 距离权重与归一化

原生 FP32 Gaussian/学习 sigmoid 权重、EPS 归一化、真实 mask、零权重与空邻域、单邻居/重复点、真实分组学习梯度和 checkpoint 已有 14 项直接 CPU 功能用例证据；实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-392 loss/grad_norm 一致。首次 smoke 发现遗漏的 `math` 导入，已修复并重新完成实际 update。旧整数商、特殊 EPS 梯度尾部、极端抵消/次正规和专用 VJP/JVP 按计划退役，不列为待验。

在既定目标 Windows/CUDA BF16 与真实工业数据/正式容量训练中合并确认 Gaussian 距离权重、普通分组权重与消息梯度、有效零权重/空邻域 mask、真实分块 checkpoint 和实际资源。当前 CUDA、tensorboard、plyfile 不可用；生成跳过、完整历史测试未运行。真实工业学习、自主 EOS、正式容量、日志/PLY、部署及 R11 既有待验继续开放，不增加独立精度审计轮。R44 继续多尺度/统计融合。

## R42 / EC-392 · GC 消息核与位置消息

14 项直接相关 CPU 功能用例与实际 EC-392 SQLite 双样本 AdamW/Weight EMA update 已完成。普通 FP32 差分/tanh/addcmul、两支 MLP 及两端点/几何的真实一阶梯度、混合/空 mask、共享组、CPU BF16、实际 GC/CGC 及分块 checkpoint 已有证据。旧端点精确差积、极端恢复、专用 AD 按计划退役，不纳入待验。

在既定目标 Windows/CUDA BF16 与正式容量、真实工业数据训练中统一确认实际 MLP autocast 到 FP32 message 的 dtype、普通 kernel/position/端点梯度、有效邻边和空尺度 mask、组广播与 query chunk 资源；实测显存与吞吐，不由 CPU smoke 推断加速。CUDA 不可用，`tensorboard` / `plyfile` 缺失；生成跳过，工业学习、自主 EOS、正式容量、日志/PLY、部署及 R11 既有待验继续开放。未执行完整历史专项，不增加位级验证轮。R43 为下一轮 GC 权重归一化代码任务。

## R41 / EC-391 · 动态权重 MLP 等价分解

9 项直接相关 CPU 用例和真实 EC-391 SQLite 双样本 AdamW/Weight EMA update 已完成。普通 FP32 concat 公式、特征/坐标/MLP 参数一阶梯度、GC mask、空隐藏层 FP32 输出、CPU BF16 三段投影和分组 checkpoint 点 bank 复用已得到实际证据。旧仿射精确抵消、极端上界与专用 AD 按计划退役，不纳入待验。

在既定目标 Windows/CUDA BF16 与正式容量训练中统一确认三段投影的实际 dtype、普通梯度及原有分块/共享组资源，测真实显存与吞吐；没有 CUDA 实测，不宣称加速。生成跳过；真实工业数据学习、正式容量、日志/PLY、部署、R11 既有待验继续开放。无需另建历史极端验证轮。下一轮 R42 消息核与位置消息。

## R40 / EC-390 · 局部半径、RMS 与总体统计

原生 FP32 RMS、12/15 维总体统计、全样本半径、正常薄轴/单邻居/重复点/空邻域、GC 实际统计 MLP 梯度及 padding/checkpoint/CPU BF16 已通过相关功能用例；原五样本 SQLite 实际 sample_004→sample_005（有效点 64→3，板数 1→2）完成 2 draw/2 backward/1 AdamW 与 Weight EMA update，loss/grad_norm 与 EC-389 一致。21 项相关 CPU 用例通过，含真实 loader 顺序、独立 RNG 和预算。旧二进制矩、精确抵消及单 ulp 薄轴恢复按计划退役，不列为待验。

在既定目标 Windows/CUDA BF16 和正式容量、真实工业数据训练中统一确认 native RMS、总体协方差和可选 eigvalsh、混合/空 mask、真实 GC 统计输入及参数梯度、全样本半径在 query/message chunk 下的正常一致性，观察实际 chunk 工作区与吞吐。R40 真实多样本更新仅为现有人工 SQLite 样例，不代表工业学习；不新设位级精确或单独工程校验轮。当前 CUDA、tensorboard、plyfile 不可用，完整历史套件、真实学习、自主 EOS、正式容量、event/PLY、部署和 R11 既有待验继续开放。下一轮 R41 动态权重 MLP。

## R39 / EC-389 · KNN 原生查询

20 项直接相关 CPU 功能用例最终通过；原生 direct 距离/并列 cutoff、真实索引及最大 K 前缀、普通近重合点、跨集合/缺失源及 padding、auto 查询阈值和尾块、GC 相对几何与真实 Observation 插值梯度均有证据；真实 CPU smoke 完成一次 AdamW/Weight EMA update（与 EC-388 指标一致，生成跳过）。旧精确近并列排序、两字 key、恢复距离 flag 及 direct 极端范围恢复按 R39 退役，不属于待验。R40 的 RMS/总体统计仍是下一轮代码任务。

目标 Windows/CUDA BF16 和真实正式容量时，随原定训练及资源诊断统一确认 direct/mm/auto 的真实邻居、正常近重合和重复点、最大 K 复用、少邻居 mask、最终相对几何及逆距离/零距离插值；观察实际 query chunk 的距离矩阵资源、可选 MM 消差候选块的设备同步与吞吐。MM 幅度带并非任意设备精确误差界，不要求原生 FP32 并列逐位一致，不增加独立极端数值或工程审计轮。本机 CUDA、tensorboard、plyfile 不可用；真实工业数据供数、学习、自主 EOS、正式容量、日志/导出/部署和 R11 既有待验继续开放，完整历史套件未运行。

## R38 / EC-388 · SQLite、Dataset 与 DataLoader

首次实际只读连接复用、独立绑定 reader、各进程新连接身份校验、训练/评价 Dataset 独立所有权、坏路径/资源异常身份、固定失败槽位、精确有放回预算和独立 RNG 已完成；24 项直接相关 CPU 功能用例最终通过（含真实五样本、18 次 draw、Linux spawn、实际跨阶段快照拒绝与原始 FP64 评价），EC-388 真实 CPU AdamW/EMA update 与 EC-387 loss/grad_norm 一致。未运行完整历史套件。

目标 Windows 原生 worker/prefetch/persistent 生命周期、实际工业数据库相对/绝对及中文路径、真实供数吞吐/RSS、缓存使用，随原定默认容量和短正式训练统一验证；不做全库 SELECT/COUNT/遍历或新强一致性监控。当前 CUDA、tensorboard、plyfile 不可用；真实学习、自主 EOS、正式容量、日志/导出/部署及 R11 既有待验继续开放。R39 继续原生 KNN，不新增独立工程校验轮。

## R37 / EC-387 · 大文件资源与有界数据缓存

共用实际打开文件的签名/准入/错误处理、独立 scan/reference LRU 和 spawn 缓存隔离；大 CPU 稀疏边界双流写入与跨块代表点标量复用。23 项相关 CPU 功能用例通过，含 270019 行 TXT / 4096 板件 JSON 的真实 Linux spawn、真实大型稀疏/密集 run、无缓存对照及预算/变化/失败语义；原 smoke 真实 AdamW/EMA update 与 EC-386 loss/grad_norm 一致。未执行完整历史套件。

目标 Windows 的真实 worker/prefetch 与代表性工业扫描及板件参考，在原定供数、默认容量、短正式训练联调中统一观察缓存命中率、实际读取、worker RSS 与吞吐；原每进程 8 MiB scan/4 MiB reference 的 tensor payload 限额不等于 RSS。保持不可变快照和轻量签名，不测试任意可变文件或强一致性。当前 CUDA、tensorboard、plyfile 不可用；真实学习、变长自主 EOS、正式容量、日志/导出/部署及 R11 原有待验继续开放，不新增单独工程验证轮。R38 继续 SQLite/Dataset/DataLoader。

## R36 / EC-386 · 容量、种子与 padding

共享单/批选择、真实点全保留、稀疏/高容量完整网格 run、独立设备 Generator、稳定 complement 与源索引、混合/全空 mask、零 padding 共 17 项直接 CPU 功能用例最终通过；原 smoke 实际 AdamW/EMA update 完成，loss/grad_norm 与 EC-385 一致。新增用例包含实际 262163 单点格及 262178 两记录/格高容量扫描；未重复完整历史套件。

目标 Windows/CUDA BF16 与真实工业数据和正式容量统一联调时，确认各固定采样位置的设备独立 Generator、原生 `randperm`/`searchsorted` 剩余点映射、层级真实索引、零/混合 mask、批量预分配输出及不消费模型 RNG；真实长扫描观察稀疏与高容量 offset bank 的 worker RSS/吞吐。原生 permutation 仍需要与随机人口对应的工作区，不宣称新的工业性能。当前 CUDA、tensorboard、plyfile 不可用，真实学习、自主 EOS、正式容量、event/PLY、部署和 R11 原有待验继续开放。不新增单独工程验证轮。R37 继续有界数据缓存。

## R35 / EC-385 · 稳定空间采样与代表点

直接数值网格/XYZ 稳定排序、普通 FP32 最近中心代表点和稳定并列、宽有限坐标、实际 294912 点过容量和 262171 点跨块长 run、独立补点 RNG、共享真实 Dataset/推理及层级锚点共 14 项直接 CPU 功能用例通过，原 smoke 真实 AdamW/EMA update 完成，loss/grad_norm 与 EC-384 一致。近候选精确恢复及旧整数/浮点字多套编码按计划退役，不列为待验。

目标 Windows/CUDA BF16 与代表性真实工业数据供数、正式容量统一联调时，确认实际 CPU 稳定排序的耗时/worker RSS/吞吐，以及 GPU 各层级正常代表点、稳定并列、源索引和真实 mask。直接 NumPy 数值排序替代旧专用大扫描选择后端，实际资源取舍需在真实扫描上测量；不新增历史位级专项。当前 CUDA、tensorboard、plyfile 不可用，完整历史套件未运行，真实学习、自主 EOS、正式容量、event/PLY 与部署及 R11 既有待验继续开放。R36 继续容量/种子/padding。

## R34 / EC-384 · 参考 JSON 读取精简

统一标准 JSON 解码/严格 schema、参考非空及预测可空、原始旋转列轴和厚度、训练 FP32 与评价 FP64、真实失败预测计数/省略无用参数、单向已有流及 Dataset 缓存共 45 项直接相关 CPU 用例通过。原 smoke 实际 AdamW/EMA update 完成，loss/grad_norm 与 EC-383 一致。多段区间 ID 表示按计划退役，不列为待验；单主区间加精确集合仍验证所有 ID，无数量或位宽上限。

在原定 Windows/真实工业数据库/正式容量供数与训练统一联调中确认代表性大型、非连续 ID 参考的实际读取耗时及 worker RSS，正常 FP32/FP64 输出、失效文件上下文和独立失败评价计数。没有本轮新资源实测结论，不新增单独工程审计或极端专项；完整历史测试未运行。CUDA、tensorboard、plyfile 不可用，真实学习、自主 EOS、正式容量、event/PLY 与部署及 R11 既有事项继续开放。R35 继续稳定空间采样和代表点。

## R33 / EC-383 · TXT 读取精简

严格行语法、正常/单点/重复点/中文路径、缺失与错误文件、65,604 行跨块顺序和非有限拒绝、训练缓存与训练/评价 dataset 的 10 项直接相关 CPU 用例通过；原 smoke 完成实际 AdamW/EMA update，loss/grad_norm 与 EC-382 一致。旧位级极端十进制转换及舍入为有限值却因 FP64 幅度越界而拒绝的断言已按 R33 退役，不列为待验。

在既有目标 Windows / 真实工业数据 / 正式容量的统一供数与训练联调中，确认大型代表性 TXT 的实际读取内存、时间、完整有效点输入、中文路径及常见坏文件的上下文；不新增独立极端数值或自动审计轮。本环境无 CUDA、tensorboard、plyfile，完整历史套件、真实容量/工业学习/正式 event、PLY 和部署仍待统一验证。R32 人工学习证据保持，下轮 R34 继续 JSON 几何读取。

## R32 / EC-382 · 训练热路径闭环与首次单样本学习

实际独立 S=1 人工 sample_004，100 次 CPU FP32 AdamW/EMA 更新（完整 smoke 网络、raw 评价）及原双样本累积 smoke 已完成，8 项直接相关 CPU 用例通过。初始和第 20 次 raw 生成超时；第 40、60、80、100 次真实自主输出 1 板并正常 EOS，C/Q/F=1/1/1。末次 Plate `2.519994666e-07`、EOS `0.03116882406`（step 前实际监督指标）；step 后 raw 自主评价平均距离 `1.501513878e-05`。不把同一人工样本学习解释为工业泛化，也不把训练 matched 厚度 MAE 当作独立自主厚度评价。复用 `configs/single_sample.yaml`、`examples/single_sample/` 和 `python diagnose.py learn --config configs/single_sample.yaml --output <new-run-directory>`，R56/R76 观察相同材料的真实训练变化。

仍需最终合并确认 Windows/CUDA BF16、代表性真实多板/变长工业样本的几何、厚度和自主 EOS 学习、默认容量及真实短正式训练的 event/PLY、last/best/严格加载/独立部署；现环境无 CUDA、tensorboard、plyfile，完整历史套件未运行。保留 R11 和下方已有真正待验事项，不要求用户现在重跑两次人工学习或逐轮工程审计。R33 按计划继续 TXT 读取，不以本轮人工学习成功作为后续数据和模型迁移已验收的依据。

## R31 / EC-381 · 初始化、阶段切换与运行状态

真实 CPU 多阶段（同一网络、参数、EMA，运行配置变化、冻结/解冻、AdamW 继承/reset、全局 update 和 EMA 连续）及一轮 smoke update 已完成；22 项直接相关用例通过。共享 run 资源清理、评价取消、初始化异常及 CLI 结束日志失败路径已有 CPU 证据。

最终在目标 Windows / CUDA BF16 环境结合既有多阶段真实训练确认 base/stage AMP 设备资格、同一网络及固定 h0、EMA（含跨设备）连续、不同 stage runtime/checkpoint、继承或重置、固定评价及正常结束/取消的数据库、梯度与全局 matmul precision 恢复。不增加单独工程审计轮。当前 CUDA、tensorboard、plyfile 不可用；真实 event/PLY、正式容量、真实数据、自主 EOS、学习及 R11 的累计待验仍开放。R31 当时尚未进行首次人工单样本学习，R32 的实际结果见上方。

## R30 / EC-380 · 训练循环与资源生命周期

本轮真实 CPU smoke 及 9 项相关功能测试通过，包括真实样本失败/取消后的激活引用及梯度释放、Linux spawn persistent worker 提前退出/取消、原序累积、多阶段与 CLI 既有权重保护。未新增独立历史专项待验任务。

在最终目标 Windows / PyTorch 2.10.0 cu128 / RTX 50 环境，随既有正式小容量与默认容量训练统一确认：原生 Windows spawn 多 worker、persistent_workers、prefetch、pinned memory 与 non_blocking 传输，正常阶段结束和中途异常/取消的 worker/SQLite/CPU/GPU 资源释放；CUDA 实际峰值显存及吞吐需实测。观察取消窗口是否不执行剩余样本、不推进失败 step 的 update/EMA 或发布，并保持原异常身份和已有成功结果。CPU 成功不代表目标设备已验收；不要求为每轮逐一重跑历史专项。失败 traceback 仍保留类型、消息、栈位置及 sample identity，但已展开帧 locals 会被主动释放。

## R29 / EC-379 · 学习率、更新预算与指标累积

正常 LR 首末步、warmup/cosine 曲线、原生组 LR、真实多阶段及重复抽样、实际样本均值和失败窗口计数已有 8 项 CPU 功能用例与实际 smoke update 证据。退役 LR 的 Fraction 精确舍入及 host 极端次正规专项，不列为待验。目标 Windows/CUDA BF16 与正式容量/真实训练中，合并确认实际窗口/阶段 draw、micro-batch、成功 update、LR 日志和 Weight EMA cadence 对齐，以及 GPU 指标累积与 host 归约的正常结果；不增加独立工程审计轮。CUDA 不可用，完整历史套件、真实 event/PLY、自主生成、真实数据学习、正式容量、部署和 R11 既有待验仍开放。R30 是下一轮生产施工，不要求用户现在执行额外测试。

## R28 / EC-378 · Weight EMA 原生化

原生 FP32 lerp、普通 decay、warmup/cadence、decay=0、独立 shadow/快照、非浮点 buffer 复制、禁用、真实冻结与解冻/多阶段训练、评价 raw 恢复和实际权重保存/strict 加载已有 CPU 证据；11 项通过、1 CUDA 跳过，实际 EC-378 smoke AdamW/Weight EMA update 完成。旧 EMA 专属指数/lattice、精确字、极端 decay 和位级补偿已退役，不是待验事项。

在既定目标 Windows/CUDA BF16、正式容量和真实训练中合并确认同 GPU 与跨设备 EMA（raw GPU→EMA CPU、raw CPU→EMA GPU），FP32 shadow、普通舍入、warmup/cadence、阶段继承与独立评价/权重语义。当前 CUDA 不可用，`tests.training_engine.TestOptimization.test_weight_ema_independent_device` 跳过；无需用户现在逐轮运行，最终有 CUDA 时可合并此代表性测试与真实训练。`plyfile` / `tensorboard` 缺失；真实 event/PLY、正式资源、真实学习、自主 EOS、完整部署及 R11 既有事项继续开放。未运行完整历史套件，smoke 生成跳过；评价联调采用受控 EOS，不能替代自主生成学习。R29 已完成，见上方记录。

## R27 / EC-377 · 取消每步全状态防御扫描

7 项直接相关 CPU 功能用例最终通过，实际 native AdamW 后写入异常的单次使用 run 停止、失败窗口不计数/EMA/评价/发布，上一 last 原字节及条件 best 保持；实际不同 micro-batch 的 FP32/BF16 更新和非有限 norm 拒绝均通过。实际 EC-377 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-376 一致。旧全状态 inf-norm/失败复扫及当步发现罕见静默状态溢出的保证按计划退役，不属于待验；无默认周期扫描或原子 rollback。

目标 Windows/CUDA BF16、正式容量和真实训练中合并确认实际原生更新、必要预测/损失/梯度检查及实际 step 异常的停止与发布边界。不增加独立极端状态或工程审计轮，若真实故障出现再单独诊断优化器状态。当前 CUDA 不可用、`plyfile` / `tensorboard` 缺失，实际 event/PLY、正式资源、真实数据学习、自主 EOS、部署及 R11 既有待验继续开放。完整历史套件未运行，smoke 生成跳过；CLI 使用已有 SummaryWriter 替身。R28–R29 已完成，见上方记录。

## R26 / EC-376 · 梯度累积与原生裁剪

实际样本数归一化、原生 FP32 全局 L2 裁剪和真实正常 AdamW 更新（含裁剪/不裁剪/零梯度、冻结与无 grad）、实际 FP32/BF16 同样样本序列不同 micro-batch 划分、失败窗口不 step/EMA、不发布新 last 的功能证据已完成。相关测试 14 通过、1 TensorBoard 跳过、0 失败；实际 EC-376 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-375 一致。有限元素导致原生范数溢出时拒绝是新契约；FP64 范数回退、极小裁剪系数/逐元素恢复已按 R26 退役，不属于待验。R26 当时保留的 step 后状态保护已在 R27 按计划退役。

在既定目标 Windows/CUDA BF16 与正式容量/真实训练中合并确认实际累积平均、正常裁剪前范数与触发裁剪的梯度/更新、非有限窗口停止。真实 TensorBoard grad_norm event 读回（普通值，仍为 float64 投影）本轮因依赖缺失跳过，并入下方既有日志验收；不增加独立数值极端或工程审计任务。CUDA 不可用、`plyfile` / `tensorboard` 缺失，生成跳过，完整历史套件未运行。真实学习、自主 EOS、正式容量、部署与 R11 既有待验保持开放。

## R25 / EC-375 · 参数组、冻结与 AdamW 构造

固定六组（含冻结与空组）、实际参数覆盖、冻结 eval/requires_grad/grad=None 和上游梯度、原生 AdamW 的矩状态与计数继承、解冻及 reset、实际 stage LR/weight_decay/betas 已有 7 项相关 CPU 功能测试证据（0 失败），其中包括真实多阶段 FP32/BF16 训练。实际 EC-375 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-374 记录一致。继承不重新扫描整网参数身份，遵循固定 run model/参数约定；不存在另外一套优化器状态。

在既定目标 Windows/CUDA BF16 与正式容量/真实训练中合并确认实际固定组、冻结/解冻及阶段 AdamW 继承/reset。CUDA 不可用、`plyfile` / `tensorboard` 缺失，生成跳过，完整历史套件未运行。真实学习、自主 EOS、正式容量、部署/日志及 R11 既有待验保持开放。不增加独立参数审计轮；R28–R29 已完成，见上方记录。

## R24 / EC-374 · 正式 N+1 损失闭环与旧辅助清理

实际小容量 FP32/BF16 checkpoint 下，终端 EOS 到两步原始 ADD 几何的有限非零梯度、终端 raw 排除、唯一 live loss、所有 EOS logits 梯度、脱图日志及五个预测头的真实 AdamW 参数更新均通过；相关 geometry/supervision 套件 71 通过、1 CUDA 跳过。实际 EC-374 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-373 记录一致。旧 half-units、独立范数 VJP/JVP、EOS Jacobian 及其无消费者舍入包装按计划退役，不属于待验。R17–R24 损失阶段代码闭环完成。

目标 Windows/CUDA BF16、正式容量与真实工业数据训练中统一确认实际变长 N 的一次编码、完整自身历史、终端几何排除、合并预测检查、匹配/live 重算、脱图日志和普通一阶梯度；`plyfile` / `tensorboard` 缺失，生成跳过，完整历史套件未运行。真实学习、自主 EOS、正式容量、部署/日志及 R11 既有待验继续开放。不增加独立极端数值或工程审计任务。

## R23 / EC-373 · 平衡 EOS 与唯一总损失

原生 FP32 signed-logit Softplus 的 ADD/EOS 两组等权、N=1/2/7/33、非默认 stage 权重、普通大 logits 及其原生梯度、脱图 EOS 日志、真实 N+1 FP32/BF16 checkpoint 及五头梯度均有本轮 CPU 证据。相关监督套件最终 48 通过、1 CUDA 跳过、0 失败；实际 EC-373 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-372 记录一致。R21/R22 记录的旧 EOS 极端尾部、subnormal stage VJP 和精确方向恢复，以及旧 FP32 上限 mean 恢复断言按 R23 计划退役，不属于运行待验；原生非有限总损失拒绝继续保留。R24 为后续代码施工任务。

目标 Windows/CUDA BF16、正式容量及真实训练中统一确认实际变长 N 的组平衡、stage 权重、普通原 logit/自身历史梯度与无图日志。CUDA 不可用，`plyfile` / `tensorboard` 缺失；本次生成跳过、完整历史套件未运行。真实工业数据、学习、自主 EOS、正式容量、部署/日志及 R11 既有待验继续开放。不增加独立极端数值或工程审计任务。

## R22 / EC-372 · Plate 集合归约与阶段权重

原生 FP32 选中总成本 mean、普通阶段加权、真实选中项脱图 corner/weighted thickness/MAE、N=1/多板、非默认权重、原几何参数和真实 N+1 FP32/BF16 checkpoint 普通梯度已有 15 项 CPU 功能测试证据。一次实际 EC-372 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-371 记录一致。旧集合均值极端缩放、自定义反向和阶段次正规联合恢复按计划退役，不列为待验。独立 EOS 极端遗留实现及 R21 记录的旧失败仍留 R23，未在本轮重新执行；R24 为后续代码清理。

在既定目标 Windows/CUDA BF16、正式容量及真实训练中统一确认实际选中 FP32 mean、stage 权重、日志指标和普通跨步梯度。CUDA 不可用，`plyfile` / `tensorboard` 缺失；生成跳过，完整历史套件未运行。真实工业数据、学习、自主 EOS、正式容量、部署/日志及 R11 既有待验继续开放。不增加独立极端数值或工程审计任务。

## R21 / EC-371 · 匹配后普通可微重算

配对工作区已退役：共享普通 FP32 角点差值/径向/D4、脱图全局索引及四个原 live 向量的真实重算与普通梯度、原参数两侧及实际 N+1 FP32/BF16 checkpoint、实际 512 板矩阵/匹配和一次真实 AdamW/Weight EMA update 有 CPU 证据。相关套件 48 个方法通过，1 CUDA 跳过，两个独立 EOS 极端尾部测试方法的 5 个子用例失败在未修改 EC-370 原版完全复现，留 R23 既定 EOS 原生化处理，不新增历史极端专项待验；R22–R24 是代码施工任务。

在目标 Windows/CUDA BF16、正式容量和真实训练中合并确认实际 selected live 重算、原参数/自身历史梯度、匹配矩阵与选中成本、二维 tile/host 路径及真实显存吞吐。CUDA 不可用，`plyfile` / `tensorboard` 缺失，生成跳过，未执行完整历史工程测试。真实工业数据、学习、自主 EOS、部署/日志和 R11 既有待验继续开放。

## R20 / EC-370 · 全局 Hungarian 及有界矩阵

本轮 19 项直接相关及过渡 CPU 测试最终通过，实际 512 板默认 host 阈值、不同分块完整矩阵、一次全局 SciPy 匹配、非有限拒绝、原参数梯度及真实 EC-370 CPU AdamW/Weight EMA update 已有证据（生成跳过）。旧 EC-369 厚度专项残留断言在原版上复现，已按 R19 原生 FP32 厚度契约修正，非 R20 核心缺陷。阶段工作区收敛后仍保留的角点/阶段/EOS 旧辅助继续 R21–R24 迁移，不新增历史极端验证任务。

目标 Windows/CUDA BF16 与正式容量/真实长序列训练中合并确认：实际二维 pair_chunk、完整矩阵有限拒绝、FP32 cost 到 host float64 solver 存储、选中 live 重算和原参数梯度；实测 GPU 峰值显存、分块 D2H、Hungarian 与整网吞吐。CPU 512 板功能结果不能替代目标资源实测。CUDA 不可用，`plyfile` / `tensorboard` 缺失，完整历史套件未运行。真实工业数据、学习、自主 EOS、既有部署/日志与 R11 剩余事项继续按下方统一验收。

## R19 / EC-369 · 厚度代价

共享原生 FP32 厚度公式、真实 stage beta/系数、原 live 参数梯度、权重 0、误差符号、实际数据库 h0 和原尺度 MAE 已完成。25 项相关 CPU 功能/过渡检查与一次真实 EC-369 AdamW/Weight EMA update 通过（生成跳过）。旧厚度指数/整数恢复、专用 stage VJP、独立 thickness stage units、联合厚度方向和极端混合 AD 契约按计划退役，不列为待验事项。实际模型方向检查和普通反向分别通过；不恢复 R04 已取消的 SiLU 混合高阶 AD 路径。

目标 Windows/CUDA BF16 与正式容量训练中合并确认共享 FP32 厚度矩阵/live 重算、普通原参数梯度、实际固定 h0、阶段 beta、正负误差、权重 0 和原 MAE。真实学习、EOS、真实数据库/部署/日志及 R11 剩余事项继续按下方统一验收。无须单独重跑已退役极端专项；完整历史测试本轮未运行。

## R18 / EC-368 · D4 八种角点排列

本轮 D4 普通四项 FP32 均值/min、选中 live gather、角点加厚度普通 pair total、全局 Hungarian 与实际训练反向已迁移。26 项直接相关及过渡 CPU 功能测试和一次真实 EC-368 CPU AdamW/Weight EMA update 完成（生成跳过）。旧 D4 detached tiny/joint mean/min、极小值排列 tie-break 与 per-pair 联合精确舍入已退役，不列为待验事项。独立 stage 工作区、厚度、差值/乘积及显式方向仍按 R19–R24 施工。

目标 Windows/CUDA BF16、正式容量、真实数据学习、自主 EOS、既有部署/日志及 R11 剩余事项继续待统一验收；本环境 CUDA 不可用，`plyfile` / `tensorboard` 缺失。目标训练/容量中合并确认实际 FP32 D4 的八种正常表示、并列、同一 detached/live 公式、全局匹配及原参数和跨步梯度；不增加位级或工程审计轮。未运行完整历史测试；当前无已知本轮普通训练核心阻塞。

## R17 / EC-367 · 径向 SmoothL1 与损失迁移入口

本轮普通径向、真实 detached D4 代价和选中 live 四角重算、普通 stage 角点反向已完成。20 项直接相关 CPU 功能测试、8 项保留过渡测试及一次真实 EC-367 CPU AdamW/Weight EMA update 通过（生成跳过）。旧 half-unit/宽值、次正规径向和阶段角点解析 VJP、零点专用高阶导数按施工计划退役，不列为待验事项。D4 detached tiny/joint mean/min、几何差值的旧值修复、显式 legacy 方向和 stage/厚度/EOS 剩余独立辅助是 R18–R24 的代码施工任务，不要求用户单独验证它们的历史极端契约。

在既定目标 Windows/CUDA BF16 正式训练与容量运行时合并确认：实际 FP32 径向值、普通零距离及 beta 两侧、阶段 beta/系数、一次全局匹配后的原预测参数与自身历史梯度、真正非有限代价可见性。当前 CUDA 不可用，`plyfile` / `tensorboard` 缺失；真实学习、自主 EOS、正式容量及既有部署/日志和 R11 剩余事项继续开放。完整历史测试未运行，不新增独立工程审计轮或位级专项。普通 CPU smoke 无已知本轮核心训练阻塞。

## R16 / EC-366 · 几何结构与有限值检查集中

本轮 50 项相关 CPU 功能测试和真实 EC-366 smoke AdamW/Weight EMA update 完成。共享 Plate 元数据与 raw/EOS 检查、普通零值和退化旋转、空结构与 N+1 终端不读取几何、各字段非有限值和非法元数据拒绝、实际匹配及跨步反向、受控生成失败/正常 EOS 均有本轮 CPU 证据。共用真实 smoke loss/grad_norm 与上一版本记录一致。

在既定目标 Windows/CUDA BF16 正式训练与容量/部署运行时统一确认：实际 FP32 raw/参数化几何和 EOS 在 BF16 主干下的边界、N+1 合并有限检查、ADD packed host transfer 和拒绝后 partial result、实际匹配后重算与普通梯度。无需独立增加位级或工程同步审计测试。CPU smoke 的生成部分跳过；CUDA 不可用，`plyfile` / `tensorboard` 未安装，完整历史测试未运行。真实学习、自主 EOS、正式容量、目标部署/日志及 R11 未完成项继续开放。损失自己的精度分支继续 R17–R24；本轮无已知核心普通训练阻塞。

## R15 / EC-365 · 中面/实体角点与历史不变几何

本轮 30 项直接相关 CPU 测试和真实 EC-365 smoke AdamW/Weight EMA update 完成。一般旋转非对称厚板的相对/世界中面、上下两面及完整 h、D4 八种表示（含法向反转交换实体两面）、独立公式普通一阶梯度、BF16 autocast、非连续/空 N、真实历史 mean/max、checkpoint、跨步梯度、普通 Hungarian 与配对重算均有本轮 CPU 证据。R12 所记两个 R08 旧极端 history mean 用例已在本轮按普通 FP32 契约退役/改写，不再列为待验。角点专用精确乘积恢复、极端切向和专用混合高阶 AD 已按计划退役；损失自己的旧精度辅助留 R17–R24，不为其新增独立的极端校验轮。

目标 Windows/CUDA BF16 与正式容量运行时统一确认实际角点 FP32、历史跨步普通一阶梯度、正常 D4 及匹配后重算，不要求位级一致。生成跳过、CUDA 不可用，完整历史测试未执行；真实学习、自主 EOS、正式容量与既有 R11/部署/日志待验继续保留。未发现本轮普通训练核心阻塞。

## R14 / EC-364 · 正尺寸与预测参数

本轮 10 项直接相关 CPU 功能测试已通过，L/W/h 原生 FP32 Softplus+floor、稳定反函数初始化、普通梯度、BF16 autocast 下五个真实 FP32 最终 Linear、raw12/EOS 独立、checkpoint 重算、非法配置及 h0 拒绝、严格加载不依赖新训练初始化均得到本轮实际证据。现有 smoke 入口完成 EC-364 的一次 AdamW/Weight EMA update（生成跳过）。不需要再建次正规/极端 bias 专项或逐轮重跑历史测试。

在既定目标 Windows/CUDA BF16 正式训练与容量运行中合并确认实际 L/W/h 的 FP32 参数化及梯度、原始几何/EOS 的必要有限性检查、跨步使用预测几何、新训练与严格部署加载的 h0 边界；R15–R16 后继续共用整网诊断，不单独增加工程审计轮。CUDA 在本轮环境不可用，正式容量、真实数据学习、自主 EOS 和既有部署/日志/历史待验仍开放。未运行完整历史测试；未发现本轮已知核心训练阻塞。

## R13 / EC-363 · 6D 旋转参数化

普通 FP32 6D 旋转、严格 epsilon 边界、零/小向量及近共线回退、右手列轴、非连续/空前缀、BF16 autocast、普通一阶梯度、非有限行可见性、真实预测头及历史角点/checkpoint/跨步梯度均已通过 27 项相关 CPU 测试（23 基础几何、4 额外 Decoder 集成）。一次真实 CPU smoke AdamW/Weight EMA update 已完成，生成跳过。本轮删除的单位化位级行列式、极端切向恢复和专用高阶 AD 不属于待验事项。

目标 Windows/CUDA BF16 及正式容量运行时合并确认：实际预测 Rotation Head 的 FP32 raw6 到 R、合法退化回退、有限普通反向及跨步历史梯度。零向量和近共线是必须保留的正常几何边界；不单独增加位级或高阶专项矩阵。未运行全套历史测试，不要求用户逐轮重跑；既有 R11 待验、目标设备、真实学习、自主 EOS、正式容量和部署任务仍保持开放。无新的已知核心训练阻塞。

## R12 / EC-362 · 点积、叉积与投影

R12 已在 CPU 环境完成 32 项直接相关测试及一次真实 smoke AdamW/Weight EMA update。普通 dot/cross 的极端抵消、次正规位级恢复与专用高阶 AD 已按施工计划退役，不属于待验事项。仅保留的 `right_tail` 旧 Decoder 路径已由 CPU 实际关系偏置和尾部联合投影测试覆盖。后续统一验证只需在目标 Windows/CUDA BF16 与正式容量真实训练中确认：普通 FP32 dot/cross 在 autocast 下输出精度正确、局部/世界投影列轴和真实坐标梯度正确；旧 Decoder tail 过渡路径已由 R54 退役，不再待验；不需要新增极端位级矩阵。

全量 `incremental_decoder` 本轮未完整运行；探索性执行中两个 EC-358 旧四角均值极端用例失败，与 R12 代码无关，当时应在后续整理 R08 历史测试时处理，不应将其记作 R12 失败或目标设备待验。R15 已按普通 FP32 契约退役/改写这两项，见 R15 记录。

## R11 / EC-361 · 距离与范数原生化（历史运行待验记录）

R11 的生产代码与相关普通功能用例已完成；修改 Python 文件的语法编译与 Git diff 检查通过。本轮 Python 3.12.16、系统 Python 3.13.5 均在实际导入时报告 `ModuleNotFoundError: No module named 'torch'`，无法执行 PyTorch 功能测试或共用训练诊断。本轮不重复安装大型依赖或制造额外校验轮次；按照用户要求，后续环境可用（包括 R16 共用诊断）或最终统一验证时完成下列必要项：

- 普通 FP32 欧氏/平方距离的值与一阶梯度、BF16 autocast 下 FP32 输出、重合/近重合点、空轴及真实非有限可见性。
- 实际 CGC 多尺度连续参考点 U（含重合边、分块及普通饱和距离核），Attention padding/空 key、Observation 零距离均值/正距离逆权重、Decoder 历史距离的正常坐标梯度。保留原资源边界与相同权重结构。
- 在现有 smoke 配置完成实际一次 N+1 监督、backward、AdamW/Weight EMA update，必要时和后续 R16 诊断合并。目标 CUDA/BF16、正式容量及真实数据按下述统一目标环境验收，不单独增加位级或专用高阶 AD 验证。

环境就绪后可从工程根目录先执行以下代表性相关测试（不要求重跑所有历史专项）：

```text
python -m unittest tests.foundation_geometry.TestPlateGeometry.test_spatial_norm_native_fp32_values_and_first_gradients tests.foundation_geometry.TestPlateGeometry.test_spatial_squared_norm_native_fp32_values_and_first_gradients tests.foundation_geometry.TestPlateGeometry.test_native_spatial_norm_scalar_empty_and_nonfinite
python -m unittest tests.geometry_convolution.TestConvolutions.test_continuous_geometry_native_distances_and_reference_gradients tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
python -m unittest tests.observation_encoder.TestSpatialAttention.test_invalid_spatial_edges_do_not_contaminate_backward tests.dual_memory.TestObservationMemory.test_interpolation_zero_padding_inverse_and_gradient tests.incremental_decoder.TestDecoderMath.test_history_relations_native_distance_and_projection_gradient
python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r11"
```

诊断使用新目录；如已在后续累计轮次运行同一真实训练路径并覆盖上述功能，则记录实际版本与证据，不必返回旧版反复执行。普通范数的极端指数缩放、位级方向/次正规恢复已按计划退役，不属于待验事项；未迁移损失的 half-units 仍独立保留至 R24。R01–R10 成功 CPU smoke 记录为历史证据，不能宣称本轮已重新实测。

## 1. 目标 Windows / CUDA 环境

在目标机器确认：

- Windows 11 原生环境、Python 3.11。
- PyTorch 2.10.0 官方 cu128 wheel 与驱动兼容。
- RTX 50 系列设备可用，BF16 支持符合正式配置。
- `numpy`、`scipy`、`plyfile`、`pyyaml`、`tensorboard` 正常安装和导入。

必须记录实际 Python、PyTorch、CUDA、驱动与 GPU 型号。当前历史施工环境为 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，不能替代此项。

## 2. 真实训练闭环与日志/导出

使用人工 smoke 配置先完成可运行闭环，再在真实数据上复验：

- CPU smoke 配置已在 R01 实际完成一次前向、N+1 监督、反向、梯度裁剪、AdamW/Weight EMA 和更新计数；真实工业数据及目标 GPU 仍待复验。
- 真实 TensorBoard event 文件读回，核对评价距离与普通 grad_norm 的双精度事件和曲线；EC-348 的两项 event 读回测试曾因缺少 TensorBoard 依赖跳过。
- 使用 `plyfile` 读回真实推理输出 PLY；确认 JSON、PLY 和 `run.json` 的终止状态一致。
- 真实 last/best 权重严格加载、固定集合评价和独立推理完成。

不把随机初始模型的 timeout 当作模型已学会，也不把 timeout 解释为正常 EOS。

## 3. 单样本与少量真实对象学习

准备符合 DATA_SPEC 的独立真实快照：

- 单样本快照：`S=1`、`sample_index=0`、独立 `database_id`，厚度中位数按该快照真实参考计算。
- 少量真实对象快照：建议先 1–3 个对象，覆盖不同板件数量。
- 观察 Plate/EOS loss、梯度、厚度误差、几何评价、漏板/重复板及真实自主 EOS。
- 如果没有改善，依据真实梯度、匹配、初始化、学习率、输入和状态证据定位；不得用有限 loss 或短期更新数宣称收敛。

R32 提前开展首次单样本学习尝试；R76 复验。无需等到最终轮才第一次观察学习。

## 4. 默认容量与真实数据资源

在目标 GPU 和代表性真实数据库上测量：

- 正式默认配置的完整 optimizer update、峰值显存和墙钟时间。
- DataLoader 等待、worker/prefetch/pinned memory 和真实参考缓存命中率。
- 长板件序列的代价分块、D2H、Hungarian、可微重算和整网吞吐。
- 正式生成、评价和部署的实际资源使用。

CPU 理论矩阵字节数或合成样本局部耗时不能替代目标设备实测。不得为隐藏资源问题擅自缩小正式模型或改变板件数量语义。

## 5. 短正式训练与统一部署验收

目标环境及真实数据就绪后，使用新 run 目录完成短正式训练，检查：

- 实际 update、Plate/EOS、grad_norm、LR 与固定评价 C/Q/F。
- last/best 是否按正式规则保存，raw/EMA 加载是否正确。
- 独立推理是否只依赖 checkpoint 与当前 XYZ，输出真实 JSON/PLY 和终止状态。
- 训练标量、评价记录、运行环境和失败信息是否足以定位实际问题。

软件能够启动训练与模型已经学会是两件事。最终状态必须区分“代码就绪、目标实机待验”“目标环境可开始正式训练”或“存在实际训练阻塞”。

## 执行规则

按施工方案 R01–R80 推进。每轮只追加本轮真正新发现且影响训练/部署的待验项；已完成的事项及时移除。缺少目标环境或真实数据时，先完成可做的生产代码，不伪造结果，也不要求用户逐轮重跑历史专项。
