# RGFormer 训练就绪清单 · EC-432（继承 EC-430–431）

本文件是原 80 轮计划结束后的唯一活动待验清单，不是新一轮施工计划。实机统一按 README 的启动顺序完成：目标环境与小容量闭环（§1–2）、少量真实配对（§3）、原正式容量 GPU 资源（§4）、真实短正式训练及部署（§5）。完成的 CPU 人工证据不要求用户重跑；发现实测普通功能错误时，记录输入、配置、异常和实际结果，按具体问题修改。EC-423 以前的逐轮功能证据及待验原文保留在 Git `e206067185b07d2f65b15f2aa505e477e76bd4c4` 及历史提交；不需重做已退役的浮点最后一位、极端指数、专用 forward AD/高阶 AD、重复工程检查。旧测试不是待验目标，真实普通功能失败仍是代码问题。

**当前状态：** EC-430 已结束原计划；EC-431 续作为显式部署设备选择、EC-432 续作为单 checkpoint 批量独立推理，软件状态仍为 A（代码就绪、目标实机待验证）。EC-430 历史核心回归的 530 项通过证据与 12 项环境跳过详见 Git `22f49f6` 的 `CONSTRUCTION_REPORT.md`；本轮验证证据见当前同名报告。当前 Linux/Python 3.13.5/Torch 2.10.0+cpu 环境无 CUDA、真实 TensorBoard、plyfile 或工业数据。目标 Windows/CUDA BF16、实际工业数据和目标 GPU 正式默认容量资源未实测；R75 已实际完成原 smoke 的两次 CPU AdamW/EMA 更新、四次 draw、K=5 EMA 与独立 raw 固定评价、真实 last 保存/严格加载、独立 EMA 生成及实际 JSON/PLY 读回；原 CLI 因缺 TensorBoard 明确报错，内部运行仅使用既有测试日志替身。真实 TensorBoard/第三方 PLY 读回仍待实机。R76 已复验原 S=1 人工配置 100 次真实 CPU 更新，第 40/60/80/100 次自主 1 板正常 EOS，C/Q/F=1/1/1；不以人工学习代替真实数据、目标环境或正式容量验收。R77 已提供真实 1–3 配对独立小库准备入口、完整变长学习诊断与真实 N=1/2 CPU 前后向功能联调；工业配对及真实学习/可视化尚待用户统一配合。R78 已实际完成原正式 33,642,375 参数容量在人工五样本库上的 CPU BF16 完整 update，保留 8192 采样槽、batch=1/accum=4、全部 checkpoint 和原阶段预算；实际点数 3–100、N=1/2，不代表工业资源或 GPU 性能。

## 1. 目标环境与核心功能

- [ ] Windows 11 原生 Python 3.11、官方 torch 2.10.0 cu128、RTX 50 GPU；记录实际 Python/Torch/CUDA、GPU 型号、驱动、原生 BF16。安装 NumPy/SciPy/PyYAML/TensorBoard/plyfile。按 README 在带中文/空格的工程、数据库及输出路径真实启动，确认配置/CLI 相对路径。
- [ ] 在上述目标环境按 README 运行一次 `python -m unittest -q test_core`，如有实际普通功能失败优先定位，CUDA/依赖跳过不记为通过。结合实际训练确认 GPU FP32 关键几何/监督、BF16 特征、mask/空邻域、GC/CGC/EMA/双记忆、SDPA、checkpoint 开关、冻结子模块和早期预测到终端的普通反向。R11 的历史普通距离/范数、重合点、非有限可见性和模型坐标梯度纳入此项，不调用已经删除的历史专用方法。
- [ ] Windows spawn/persistent worker/prefetch/pinned memory/non_blocking 真实供数及正常结束/取消资源释放；SQLite 独立只读连接、样本身份、固定抽样、真实长 TXT/JSON、缓存命中/worker RSS，训练与评价 RNG 隔离。实际普通坏文件/取消时不补抽、不虚报 update、不覆盖已有结果。

## 2. 正式小容量训练与部署（R75）

CPU 已完成的普通功能不要求用户逐轮重做；以下复用 README 的小容量正式命令确认目标 CUDA 环境及缺失依赖，尤其记录真实日志与生成终止。

- [ ] 使用原 `configs/smoke.yaml`、`examples/database/`，真实完成 N+1 前后向、实际样本平均与裁剪、AdamW/Weight EMA、多阶段配置/冻结/继承或重置（R75 原 smoke CPU 已实测两次完整更新、有限 loss/grad、所有 1387 个 raw 参数张量变化，EMA 1146 个张量变化；多阶段已有 CPU 历史功能证据，目标 CUDA 待验）。记录实际 draw/backward/update、有限 loss/grad、参数变化、生成终止及输出路径。
- [ ] 真实固定集合 raw/EMA 评价及独立同/异库评价，确认全部固定槽位、失败分母、best 排序、raw/模式/runtime/全局精度/RNG 恢复；真实 last/best（有有效选优时）原子保存、严格加载、移动/重命名后独立生成无需训练 YAML/数据库/h0。R75 原 smoke EMA 固定集合全部 timeout，未产生 best；真实 last 已移动、严格加载 raw 与 EMA，独立 raw 同库 K=5 同为 5 个 timeout；独立 EMA 生成 1390 个失败前缀板件，JSON F=0。异库/目标设备仍待验。EMA 同设备与 CPU/GPU 跨设备在目标配置中确认。
- [ ] 实际 TensorBoard event 读回（更新与评价步、距离及 grad_norm 双精度投影）、CSV/JSONL 一致（R75 CPU 的实际 CSV/JSONL 已一致）；实际 `plyfile` 读回推理实体/可选中面和全部输入点 PLY，坐标及 `patches.json`/`run.json` 一致（R75 已使用既有独立二进制 reader 读回实际实体、中面和全量输入点，未代替第三方读回）。缺依赖时记录阻塞，不用替身冒充真实 event 或第三方 PLY 读回。随机模型 timeout/空 EOS/无 best 如实记录；失败前缀不评分。

## 3. 单样本与少量真实对象（R76–R77）

- [x] R76 已用原 `configs/single_sample.yaml` 与 `examples/single_sample/` 实际完成 100 次 CPU FP32 更新，raw 固定观察 0/20/40/60/80/100，记录 Plate/EOS、裁剪前梯度、matched 厚度 MAE、自主 EOS、板数、C/Q/F 与距离；40/60/80/100 均为 1 板正常 EOS、C/Q/F=1/1/1。无需用户重复该 CPU 诊断；这不是工业泛化证据。目标 Windows/CUDA 可按统一实机计划复用同一 `diagnose.py learn` 入口，不为人工结果单独增加验收轮。
- [x] R77 已实现 `prepare_small_database.py`、独立 `configs/variable_length.yaml`、原人工 1/2/2 参考 N 小索引及 `diagnose.py learn` 全部固定对象逐行观察。实际由准备入口生成三配对快照（全板厚度中位数 0.025），原后端真实 6-update 测量前缀覆盖 N=1/2；120-update 人工短诊断已全部正常结束训练，40/80/120 三次观察均为 3/3 非空 EOS，但两个双板对象少板、几何未学好。最终独立 360-update 诊断真实完成 360 次前后向与更新；120/240/360 全部固定对象正常非空 EOS，360 时预测板数为 1/2/2（全等参考 N），mean C/Q/F=0.974359/1/0.986667，mean normalized distance=0.001345786；第三对象覆盖率仍非满分。详细结果见 EC-427 Git 提交 `937f564` 下的施工报告。CPU 功能联调不要求用户重跑；人工对象拟合不作为真实数据验收。
- [ ] 用户提供符合 DATA_SPEC 的 1–3 条真实配对；按 README 使用 `prepare_small_database.py --output ... --pair ID SCAN REFERENCE` 建立独立 S=1 或小库（每次新 database_id、连续 sample_index、真实全板归一化厚度中位数），复制 `configs/variable_length.yaml` 为本地 YAML 并覆盖不同 N/几何/厚度。用原后端 `diagnose.py learn` 完整固定集观察 actual loss/grad、matched 厚度、逐对象自主 EOS/板数/C/Q/F/距离；区分失败前缀、空 EOS、少板及重复/多板。若欠拟合，先用实际数据分析采样、预算、梯度、匹配及 LR 等原因，不以参考 N 停止、teacher forcing、改阈值/选优或增加 loss 制造成功。
- [ ] 目标设备安装真实日志依赖后，按 README 以同一独立小库配置另起正式 train run，真实 last/raw 或有效 best 独立评价、逐对象 infer 与配对 JSON 评价（`--export-reference`），同坐标查看实体/中面、输入与参考 PLY、比较自主厚度及漏/重复板；如失败按正式语义处理。该项与最终真实短训练统一进行，不要求用户补写源码。

## 4. 正式默认容量资源（R78）

- [x] R78 原默认容量、BF16、4 个累积 micro-batch、原 checkpoint/阶段 LR 预算在显式 CPU 和原人工五样本库上实际完成完整 4 draw、4 sample backward、1 AdamW 和 1 EMA 更新，有限 loss 与 grad_norm；记录实际点数、参考 N、数据等待、编码/N+1、完整匹配、反向、AdamW/EMA 及整体时间，具体见 EC-428 Git 提交 `38a487408885e0d1e208f61cb54c72a6f5c620ee` 下的 `CONSTRUCTION_REPORT.md`。终端直接显示已有窗口资源测量，不新增训练同步或审计。此项是现有环境的真实功能证据，不是 CUDA/工业资源验收，无需用户重跑 CPU。
- [ ] 在目标 GPU、真实代表性数据库、原正式模型/AMP/checkpoint 和 batch/accum 下，按 README §3 使用 `diagnose.py train --config config.yaml --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output runs/diag_default_001`（先正确设置 data.database，新输出目录）运行完整 optimizer update。用终端及 `performance.json` 的 `training_update_1` 记录实际峰值分配/保留显存、wall time、实际有效点与参考板数、数据等待、编码/N+1、完整匹配矩阵 D2H/Hungarian/重算、反向/AdamW/EMA；另用新目录按 README 有保护地观察自主生成，并在 R79 真实固定评价中记录评价耗时。真实长 TXT/JSON 的 worker RSS 与缓存命中还需单独实机观测（当前诊断 JSON 未自动记录这两项；不能由 data_wait 或 CPU 人工短前缀推算）；可选诊断 SDPA 实际算子。只对实测瓶颈作必要分块/临时量修复，不缩正式网络、降低精度或截断历史隐藏 OOM。无 GPU 实测不宣称资源通过或加速。

## 5. 短正式训练与最终交付（R79–R80）

- [x] R79 在当前 CPU 环境实际使用生产 `TrainingEngine` + `CheckpointWriter` 完成原人工三对象 120-update 新 run（120 draw/backward，@40/80/120 完整 K=3 raw 固定评价），正式选优与原子发布 last@120/best@80；两份权重改名后严格加载、独立 CPU 固定评价与自主 EOS 生成、写出真实 JSON/PLY，实际 JSON 评价 CLI 退出 0。固定评价 mean F 全为 0、两个双板对象少板，短预算欠拟合，不是学习验收。新增真实评价开始/耗时及独立运行提示，无新模型数学或选优改变；详细实际数据见 EC-429 Git 提交 `bfa83cb1e68a1077da825e4a1154ba6d5853129e` 下的 `CONSTRUCTION_REPORT.md`。无需用户重跑本次 CPU 实测。
- [ ] R79 实际正式 `train.py` CLI 因缺真实 TensorBoard 在 update=0 退出 1，未有实际 TensorBoard event；CUDA 不可用，正式 checkpoint evaluate/infer CLI 实际均退出 1，明确报告当前 Torch 无 CUDA 支持；CPU 直接生产接口实测不可替代上述验收。按 README §1、§4.1 在目标设备依赖安装后以新目录运行短正式 run，观察 `ready`、`evaluation_start`、`evaluation_seconds`、`improved`、实际权重发布和部署输出，核对 TensorBoard/CSV/JSONL 与实际时间。与下方真实工业短训以及 §2 日志/PLY 待验合并执行，不另开验证轮。

- [ ] 从新 run 以用户真实快照运行短正式训练，检查 loss_plate/loss_eos/grad_norm/LR、实际更新计数、固定评价 C/Q/F、EOS 与失效原因、last/best、真实日志及独立部署输出；确认正常结束、失败/取消边界与既有成功结果保护。实际评价耗时也纳入启动体验。
- [x] R80 完成最终源码、依赖说明、实际操作入口与现有环境证据的交接，按施工计划 §9 在 `PROJECT_STATUS.md` 明确当前唯一软件状态。计划结束不等于所有实机项目通过。
- [ ] 统一实机联调后，依据以上真实测量更新最终状态：满足目标环境、小库、默认容量与短正式工作流且无阻塞时才可判为 B；发现实际核心/接口/资源阻塞时明确 C 与具体原因。训练启动不代表收敛；工业泛化需独立实际验证。

## 执行命令

安装与路径见 README；统一核心入口 `python -m unittest -q test_core`，CPU/目标 GPU 实际诊断、S=1 学习、默认容量与正式训练/评价/推理命令均已在 README 和施工方案 §7–8 给出。使用新的输出目录，不覆盖已有权重。无需用户现在逐轮验证，也不新建独立工程验收框架。实机完成后只更新真正变化的状态或实际阻塞，旧详细证据由 Git 追溯。不自动开启新的施工序列；EC-431–432 后续实机项沿用本清单。

## EC-431 续作交接（合并至上述现有实机项）

EC-431 CPU 显式设备 CLI 的实际小容量训练后权重固定评价及完整推理/失败前缀导出已通过局部联调（14 项，Git `158f3af` 下的 `CONSTRUCTION_REPORT.md`）。旧 R79 正式 CLI 无 CUDA 记录是历史真实证据；现在可显式 `--device cpu` 完整运行同一后端，但默认 `cuda:0` 仍不能在无 CUDA 环境运行，也不能视 CPU 为目标 GPU 通过。§1、§2、§5 中实际 Windows/CUDA BF16、设备索引（如有多卡可显式选非零可见索引）、正常 EOS 新 CLI 部署、真实 TensorBoard/plyfile、工业配对与实际训练资源待验项保持未完成。直接复用 README §4.3 与原统一联调，不另建验证计划。

## EC-432 续作交接（合并至 §2、§5 的独立部署）

EC-432 CPU 小容量真实模型的多扫描 batch 主路径及旧单对象 CLI 定向 25 项通过，坏输入、已发布结果保护和失败边界的定向证据见当前 `CONSTRUCTION_REPORT.md`。测试非空路径使用确定性的 ADD/EOS logit 注入，不是训练成功证明。目标 Windows/CUDA BF16、真实 checkpoint/工业多个扫描的正常自主 EOS、实际耗时和设备内存、中文/空格路径以及真实第三方 PLY 读回，直接在上述实机独立部署项中用 README §4.4 批量命令确认；不增设独立验证轮，也不要求用户现在重跑 CPU 局部测试。
