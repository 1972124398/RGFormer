## EC-350 增补 · 大型 Hungarian 代价矩阵目标设备与训练资源

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128：运行三个新增匹配专项和原 D4/forward AD/训练损失回归，核对 CUDA FP32 代价逐值一致、N² 阈值两侧、列块尾块、有限性拒绝、一次全局 Hungarian、实际 FP32/BF16+checkpoint 整网梯度及 CPU 代价输入。
- 在真实长板件序列及训练配置下测量 `match.cost_matrix`、`match.to_cpu`、`match.hungarian`、`match.matched_recompute`，对照原完整设备矩阵和新逐块阻塞 D2H 路径的设备峰值、CPU RSS、吞吐及同步开销。N²≥262144、有限值扫描块1048576 为内部策略，不能按理论 4N² 存储差推定整网峰值下降；CPU 仍有全量 float64 矩阵及 SciPy 工作区。`match.to_cpu` 大型路径子阶段包含于外层代价构建，不能重复累计时间。
- 如目标设备验证发现精度差、传输瓶颈或资源问题，记录实际形状、模型配置与证据后继续整改；保持原全局匹配与板数语义。全部此前有效待验保留，完整 test_core、真实数据/学习质量、TensorBoard、P5 仍最终集中验收。

### 专项入口

- `tests.set_supervision.TestPlateSetMath.test_host_assignment_tiles_preserve_costs_and_live_derivatives`
- `tests.set_supervision.TestPlateSetMath.test_host_assignment_default_threshold_and_nonfinite_guard`
- `tests.set_supervision.TestRealSampleSupervision.test_host_assignment_preserves_real_sample_objective_and_gradients`

---

## EC-349 增补 · 训练参考板件缓存与真实供数资源

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128 实际 DataLoader spawn/persistent worker 环境复验两个参考缓存专项和扩展的真实 worker 专项；核对重复主键/共享路径、参考张量独立存储、原 FP32 字节、原始 FP64 评价、严格 miss、进程与阶段切换、文件缺失/普通签名变化、条目和字节淘汰，确保正常训练与固定评价的数据契约不变。
- 在真实工业数据库和正式训练 worker 配置下记录参考文件尺寸、板数、重复命中率、解析耗时、实际 `train.data_wait`、进程 RSS/预取/pinned 内存及整网吞吐；4 MiB/64 项参考缓存与原 8 MiB 扫描缓存独立，仅为有效载荷限额。低命中、大文件超预算及无缓存路径需实测；合成四抽局部测量不代替正式数据训练。
- 真实文件不可变契约保持；签名非强内容标识，不支持运行中更改快照。目标 CUDA BF16、完整 test_core、真实 TensorBoard/第三方 PLY、正式学习与 P5 仍集中待验；EC-01 至 EC-348 全部有效待验保留。

### 专项入口

- `tests.foundation_data.TestSnapshot.test_training_reference_cache_reuses_strict_targets_without_aliasing`
- `tests.foundation_data.TestSnapshot.test_training_reference_cache_limits_and_process_lifecycle`
- `tests.foundation_data.TestSnapshot.test_training_scan_cache_spawned_loader_owns_samples`
- `python -m unittest -q tests.foundation_data.TestSnapshot tests.foundation_data.TestStrictData`

---

## EC-348 增补 · 正式评价 FP64 距离的真实 TensorBoard event 读回

- 在原目标 Python 3.11 / PyTorch 2.10.0 cu128 / TensorBoard 依赖环境执行 `tests.training_cli.TestTrainingCLI.test_actual_tensorboard_distance_event_readback` 与原 `test_actual_tensorboard_event_readback`；核对两条评价距离序列均为 DT_DOUBLE、标签和 global_update 原样保留、JSONL/CSV/event 的有限距离一致，正常值、超 FP32 范围、正距离下溢、真实零与缺失值均保持其语义。
- 程序化旧 `Scalars(tag)` 读取应改为 `Tensors(tag)`，核对 TensorBoard Scalars UI 正常显示；不迁移历史 run、不更改选优或原评价计算。当前仅实际 CPU 几何评分、归约、JSONL/CSV 与标量调用替身已验证；真实 TensorBoard event 仍未验证。
- EC-01 至 EC-347 的全部有效待验保留；目标 Windows/CUDA BF16、真实数据库/长模型、P5 学习及资源、完整 test_core、第三方 PLY 均按原计划集中验证。

---

## EC-347 增补 · 正式评价后 best/last 发布协作取消边界

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128 环境复验首次无覆盖 rename、已拥有文件 replace、临时文件关闭和清理；发出持续协作取消请求的场景包括完整评价事件回调、真实 `torch.save`/fsync 过程中，以及 best 已成功提交而 last 尚未开始或提交。
- 核对目标设备真实训练及 EMA 权重：取消发生在原子提交检查前时，未提交文件不覆盖、临时文件按原清理路径处理，已成功提交文件不回滚；训练状态 cancelled、成功 update 计数保持真实，完整评价事件与 `checkpoint_publication_cancelled` 区分，实际 `checkpoint_saved` 顺序和可加载权重一致。
- 本轮仅保证检查点间的协作取消，不保证中断正在执行的序列化/fsync 或原子系统调用；取消检查与系统调用之间仍有不可避免的竞态，不引入 best/last 跨文件事务或全局训练取消协议。原 Ctrl+C 异常传播及原子文件清理路径保留。
- 目标 TensorBoard 实际事件/完整 test_core、真实数据库和长模型、CUDA BF16、P5 学习及资源验收继续集中待验；EC-01 至 EC-346 所有有效待验保留。

### 专项入口

- `tests.checkpoint_files.TestCheckpointFiles.test_publication_cancel_after_evaluation_event_and_first_sync`
- `tests.checkpoint_files.TestCheckpointFiles.test_publication_cancel_after_sync_preserves_existing_checkpoints`
- `tests.checkpoint_files.TestCheckpointFiles.test_publication_cancel_between_best_and_last_keeps_committed_best`
- `python -m unittest -q tests.checkpoint_files tests.fixed_evaluation tests.training_cli`

---

## EC-346 增补 · 材料 IoU 空范围 LRU 目标环境待验

- 在目标 Windows/Python 3.11 环境复验 `tests.geometry_metrics.TestVolumeMetrics.test_material_empty_range_memo_is_bounded_lru` 及材料 IoU 相关回归，确认 OrderedDict/LRU 行为和取消检查一致。
- 使用真实长预测/参考板件数与正式 `chunks.plates`，记录每个源板的空范围命中、淘汰/重算次数及材料积分端到端耗时；确认有界元数据未引入不可接受的重复几何准备开销。
- 记录实际 RSS；本轮只建立空范围元数据项数上限，不宣称总峰值内存上限或 RSS 改善。EC-01 至 EC-345 其它有效待验全部保留。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_empty_range_memo_is_bounded_lru`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`

---


# RGFormer 当前待验证事项

工程版本 v4.1.347 / EC-347。此文件集中保留尚未完成的实际验证要求。按 README §7 / DESIGN §11.2 统一实测，不要求用户逐轮分散验证。下方保留各专项的具体场景、测试入口、资源限制及适用边界；历史 CPU 证据只表示当时版本实际运行，不等于本整理版重新执行。不同 EC 中的实现描述属于当时的历史背景，若后续实现已更新，以现行源码和正式规范为准。已实施不等于实机验收完成。

## 恢复施工使用方式

EC-343 复工基线实际统一 CPU 回归 921 项、911 通过、10 跳过，详见 `git show ca41ee5910bcc97125644c8c072bd440d402feb2:FINAL_PACKAGE_CHECK.txt`。EC-344 历史直接相关回归 146 项、145 通过、1 设备条件跳过；EC-345 当前直接相关回归 149 项、148 通过、1 设备条件跳过；全量 CPU 和目标实机仍需统一复验。

输入 v4.1.243 曾完整执行 CPU `test_core`（686 项、676 通过、10 环境跳过，0 失败/错误）；历史证据见 FINAL_PACKAGE_CHECK.txt。EC-292 历史执行完整数据模块89项 CPU 回归；EC-293–299 历史执行采样类70/72/74/76/78/80/82项，EC-300 输入版实际执行采样类84项 CPU 回归；EC-301 历史实际执行导出/评价/训练 CLI 相关74项测试；EC-302 历史执行权重文件8项测试全部通过；EC-303 历史执行独立评价、权重文件与推理导出80项全部通过；EC-304 历史实际执行权重文件及训练 CLI 18项（17通过、1项因 TensorBoard 缺失跳过）；EC-305 历史实际执行推理及独立评价相关23项全部通过；EC-306 历史执行导出/评价/权重相关87项全部通过；EC-307 执行推理/导出19项全部通过；EC-308 历史执行推理/导出、几何评价及权重文件96项全部通过；EC-309 历史直接相关回归：103项测试，102通过、1项目标 CUDA BF16 跳过，0失败/错误，45.198s，退出码0；EC-310 历史直接相关回归49项，48通过、1项目标 CUDA BF16 跳过，0失败/错误，25.911s，退出码0；EC-311 历史直接相关52项，51通过、1项目标 CUDA BF16 跳过，0失败/错误，31.282s，退出码0；EC-312 纯 NumPy/标准库源码与5个实际测试方法隔离运行通过；当前无 PyTorch，普通推理测试入口导入阻塞，新增真实模型专项尚未执行；未重跑 `test_core` 全量及目标 Windows/CUDA，不将历史 v4.1.243 全量证据视为本版重跑。目标设备、真实数据、资源及下方待验要求不据此取消。 EC-313 实际执行直接相关 67 项 CPU 测试全部通过，包含完整 tests.inference_exports；EC-312 当时无 torch 的 CPU 推理专项已在本轮补验。其余有效待验不变。EC-314 实际直接相关回归57项，56通过、1环境跳过、0失败/错误；原跨块合法数字误拒绝已修复并通过真实 Dataset 专项。

EC-300 历史生产优化为大规模 CPU 欠容量超长网格的精确补点按需物理排序。EC-301 历史修复结果文件单文件原子发布；直接相关74项测试中73项通过、1项因 TensorBoard 依赖缺失跳过。EC-302 历史修复权重首次发布竞争覆盖。EC-303 历史修复独立评价结果来源混合；EC-304 历史修复训练目录跨 run 的 best/last 来源混合；EC-305 修复同目录重复推理迟发冲突；EC-306 将大型预测 JSON 序列化改为流式原子写入；EC-307 将完整物化预测文档改为有界板件记录批次编码；EC-308 让推理直接从 CPU FP32 板件快照分批转换，并在同一批次内复用 JSON/实体/中面 PLY 参数，消除完整 FP64 参数银行及重复转换；EC-309 让固定评价直接构建最终 FP64 参数银行并在评分前释放评价器持有的 CPU 快照。EC-310 让 Schema-1 JSON 读取直接构建最终数组、生产数值消费者不保留原 patches 文档。EC-311 进一步逐板流式解码、分块构建 FP64 参数银行，避免完整 patches 文档解码峰值。EC-312 在独立推理外层私有暂存完整输入 PLY 并采样后早释完整 XYZ，块级有限性检查与原发布契约保持。目标设备、特殊文件系统、真实数据及跨模块全量回归仍保持待验。 EC-313 生产实现为几何 JSON 精确区间身份记录，连续 ID 不再逐板持有集合。

| 验证主题 | 重点及定位 |
| --- | --- |
| 环境、数据与资源生命周期 | Windows 路径、SQLite/spawn、真实 DataLoader、快照身份、文件与设备异常；EC-01/07/10–16/19/21 |
| 网络数学与完整梯度 | GC/CGC、GRC、双记忆、增量 Decoder、FP32/BF16、无效行隔离、checkpoint、高阶导数；EC-02–06/17–27 及后续数值专项 |
| 几何评价与导出 | CPU float64 有限矩形、面积/材料积分、保守剪枝、协作取消、第三方 PLY；EC-09/12/20/28–35 |
| FP32 范围与近抵消 | 距离、池化、激活、Softmax、GC 含 EPS、几何/旋转、KNN/插值、协方差、共享归约及 FTZ；EC-36–67/70–89/116 |
| 训练优化器与状态 | Weight EMA、全局 L2 clip、AdamW、真实累积、多阶段、raw/EMA、严格模型文件；EC-07/10/11/68/69/90/91 |
| 实际整网和学习 | TensorBoard 真实事件、统一 CLI、真实 EOS、单样本、少量对象、默认容量性能、正式训练与独立部署；P5 及全部资源待验 |

## 一、已实施，目标环境待验证

| 来源 | 验证项目 | 当前证据 / 剩余工作 |
| --- | --- | --- |
| EC-01 | Windows 原生 Python/PyTorch 与 SQLite spawn | Linux CPU 与实际 spawn 通过；目标 Windows 路径（中文、空格、独立 worker）、loader 预取待验 |
| EC-01 | GPU 网格采样与源索引 | CPU 独立参考通过；CUDA 上重复点、稳定排序、padding、独立 generator 及固定层级采样待验 |
| EC-01 | CUDA FP32 板件几何 | CPU/autocast 前后向与退化路径通过；GPU 实际非退化/近退化/有限值及 FP32 几何待验 |
| EC-02 | CUDA KNN/GC/CGC/CA BF16 | CPU FP32 直接公式与梯度、CPU BF16 通过；`tests.geometry_convolution.TestConvolutions.test_cuda_bf16` 因无设备明确跳过 |
| EC-02 | CUDA cdist 模式和分块一致性 | 默认 direct 在 CPU 通过；目标 GPU 上 direct/mm/auto 及距离并列舍入、半径/RMS/统计、可选 eigvalsh、共享组梯度待验 |
| EC-02 | GC/CGC 目标资源表现 | 无默认容量 GPU 测量。待观察最大 K 缓存、静态统计缓存、message chunks、CGC 连续参考反向、FP32/BF16 计算及实际显存/耗时 |
| EC-03 | CUDA BF16 观测编码 / EMA / SDPA | CPU FP32 独立公式、CPU BF16 含激活检查点前后向通过；`tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16` 因无设备跳过。实机检查实际 SDPA 后端、空间 bias、全空 key、GC/CGC 组共享及独立组性能 |
| EC-03 | 固定容量层级及资源 | CPU 小容量验证同容量复用、跨容量采样、最大 K 查询次数、真实源索引、padding、运行 chunk 调整；目标 GPU 验证稳定采样、默认容量峰值与耗时、检查点重计算/显存收益；独立 EMA 组使用独立参数模块、共享邻域/静态统计，实际性能待测 |
| EC-04 | CUDA BF16 双记忆与结构参考梯度 | CPU FP32 公式/源索引/插值与梯度、CPU BF16 含检查点通过；`tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16` 因无设备跳过。目标 GPU 检查多级采样、零距离/不足 K、实际 SDPA 后端、结构参考更新及连续核梯度。 |
| EC-04 | 双记忆目标资源与距离模式 | CPU 小容量 direct 分块一致性通过；待测默认容量插值/融合和结构编码显存、耗时、checkpoint 重算、mm/auto 最近邻距离并列与舍入。插值按配置模式选邻居，选定候选重新计算 FP32 相对距离用于零距离和逆距离权重。 |
| EC-05 | 目标 CUDA BF16 增量 Decoder / 整网 | CPU FP32 直接卷积/关系 Attention、D4、一次 K/V、跨步梯度及 CPU BF16 三 checkpoint 通过；`tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16` 无设备跳过。实机复查 FP32 raw/几何/EOS、BF16 SDPA、各层固定 K/V 与历史增长、卷积缓存/梯度、启停检查点和冻结时跨步梯度。 |
| EC-05 | 默认容量和长历史资源 | 默认结构 CPU 实际构造 33,642,375 参数；未测默认容量 encode/decode、长序列完整反向、峰值显存或吞吐。目标 GPU 检查固定 K/V 一次投影、历史 K/V cat 和逐单元缓存的实际开销、SDPA 后端及全序列梯度保留；不设置板数上限。 |
| EC-06 | CUDA BF16 正式 Plate/EOS 监督 | CPU 独立 D4 公式、Hungarian 全局匹配、匹配后梯度、平衡 EOS、实际人工库样本 FP32/BF16 三 checkpoint 前后向通过；`tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint` 因无设备跳过。目标 GPU 复查 FP32 4×4 代价矩阵/CPU 传输、匹配后梯度、h0 与 beta 倍率及正式 EOS 路径。 |
| EC-06 | 长板件序列正式损失与资源 | 内部二维 pair_chunk=8192 仅限制单次板对临时张量，完整 N×N 矩阵仍必须保存；未测真实板数分布下 GPU 匹配矩阵构造/同步传输、CPU Hungarian 耗时、完整序列前后向与峰值。无固定板数上限。 |
| EC-07 | CUDA BF16 累积窗口、AdamW 与 Weight EMA | CPU 独立均值梯度/clip/AdamW、FP32/BF16 真实三阶段4 update/7次样本反向通过；`tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update` 因无设备跳过。目标 GPU 检查实际 BF16 前后向、FP32 参数/动量及 EMA、非有限梯度拒绝、GPU/CPU EMA 设备配置、冻结/解冻与优化器状态继承/重置。 |
| EC-07 | 阶段 DataLoader 生命周期与实际资源 | 现有 Linux spawn 数据层测试通过；本轮真实三阶段训练使用 workers=0，目标 Windows 需实测 persistent_workers/prefetch/pin_memory/non_blocking、阶段重建及异常关闭、实际消费抽样顺序与 RNG 隔离；`_stage_batches` 使用 PyTorch 2.10 iterator 的 `_shutdown_workers` 明确释放 worker。正式默认容量 AdamW/EMA/多阶段峰值与数据等待待测。 |
| EC-08 | CUDA BF16 自主生成及运行保护 | CPU 实际小容量网络 FP32/BF16（固定 K/V、真实几何、仅动作注入以控制测试序列）、513 ADD 控制流、正常/空 EOS、超时/取消/数值/OOM/运行异常及 CPU 快照通过；`tests.generation.TestRealGeneration.test_cuda_bf16` 无设备跳过。目标 GPU 验证编码 stream 同步、解码/几何检查和 CPU snapshot 的实际同步延迟、长序列缓存资源、真实 OOM 后上下文复用、不可恢复 CUDA 错误停止及取消。运行保护不保证抢占 kernel；真实设备上的故障恢复不以注入测试代替。 |
| EC-09 | CPU 大板数几何评价与真实数据 | 已通过 CPU 原始 float64、6组解析样例、独立旋转板/面积积分及固定 PCG64 逐板首覆盖积分参考；待真实工业板数、默认网格/材料采样量、跨平台数值边界和评分资源耗时。无板件数上限；临时点对板/角点对按块计算，材料 IoU 默认关闭。目标 Windows 的路径、严格 JSON 和冲突保护随整体验收复查。 |
| EC-10 | 正式评价事务 CUDA BF16 / Windows loader / CPU-GPU 权重交换 | 已实施正式基础配置、独立 loader、固定 K、完整 raw/EMA/模式/runtime/RNG 恢复及取消语义。CPU 真实训练更新与自主生成/评分联调见 CONSTRUCTION_REPORT.md。`tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training` 目标 GPU 验证真实训练/评价切换、CUDA RNG、EMA/raw CPU 快照及恢复开销、模型/优化器引用、同步/OOM 与不可恢复上下文；Windows 验证并存的训练和评价 loader、persistent workers、pin/prefetch/non_blocking 及失败/退出时资源释放。大板数/真实数据评价质量、耗时与 CPU 双快照内存未实测。 |
| EC-11 | schema2 模型文件及独立 checkpoint 评价目标 Windows/CUDA | CPU 小容量真实 AdamW 更新后的 last/best、raw/EMA 权重选择、实际文件读回、改名迁移、原子写入故障注入及独立固定评价已通过。目标 Windows 复查同目录临时文件关闭/flush/fsync/replace、中文空格路径、真实磁盘权限/锁/写满异常、默认容量文件大小、保存/加载峰值主存与耗时；目标 CUDA 验证 CPU 加载后唯一 live model 移至 GPU、BF16 自主生成/评分及实际输出。独立 checkpoint 评价 CLI 默认 CUDA:0；CPU 内部显式诊断不替代目标 CLI 实机验收。 |
| EC-12 | 独立推理 CLI、PLY 与目标 Windows/CUDA | 小容量真实 CPU 模型严格加载、实际 ADD/EOS、空 EOS、部分失败、超时/取消及采样异常诊断，schema1/PLY 独立字节读回与可选输出已通过；EC-308 新增同一有界 FP64 批次写出 JSON/实体/中面 PLY、写入失败清理与晚发冲突保全。目标 Windows/Python3.11/CUDA BF16 验证生产 `infer.py`（默认 CUDA:0）、中文空格路径、磁盘/文件权限、真实超长输入端到端 RSS/耗时、第三方 `plyfile`/可视化软件读回（当前缺少 plyfile），真实模型学习质量与资源异常恢复待验。CPU 内部显式诊断不替代目标 CLI。 |
| EC-13 | 训练 CLI 日志、TensorBoard、目标环境异常关闭 | CPU 真实小容量两阶段 train.main、固定评价、last 写入、JSONL/CSV 读回、中文空格目录、取消保留先前 last 及日志失败退出已验证。当前缺 TensorBoard；使用测试替身核对实际标量调用与缺失值处理，未验证真实 event 文件。安装原依赖后执行 `tests.training_cli.TestTrainingCLI.test_actual_tensorboard_event_readback`，再在 Windows/Python3.11/CUDA 环境运行 smoke CLI，检查 TensorBoard 读回、日志刷新、Ctrl+C/worker 退出、真实磁盘权限与写满异常、阶段及评价长时间运行。A10 已完成 CPU 实际训练→独立评价→独立推理→JSON 评价，目标 CLI 待验；不以注入测试代替真实设备验收。 |
| EC-14 | A10 目标环境完整 CLI 闭环与恢复边界 | CPU 使用 smoke 配置副本完成真实训练、正式固定评价、实际 last、独立 EMA 评价、移名权重推理和实际 JSON/PLY 再评价（2 update、4 draws、K=5；真实 timeout，未伪造 best）；1 秒诊断保护仅用于本次 CPU 测试。目标 Windows/CUDA 默认 CLI、原配置运行保护、真实 TensorBoard、实际 EOS/学习质量及 GPU RNG/权重恢复故障仍待验；恢复失败的 CPU 注入专项已通过。 |
| EC-15 | 大型 TXT 紧凑读取、重叠静态邻域尺度与稳定 FP32 RMS | 同一500,000行文件的 CPU 前后 FP32 字节摘要完全一致；单机读取耗时和进程峰值增量实测降低；重叠 K 静态张量字节数与准备耗时对比见施工报告。CPU 新增极端有限 RMS/溢出半径、缓存配置隔离和实际 GC 梯度测试通过。目标 Windows/Python3.11、真实大型工业文件、并行 worker/预取内存与持续吞吐，CUDA direct/mm/auto、可选特征值、相同/重叠 K、半径检查同步代价与稳定 RMS/整网 BF16 checkpoint 前后向仍待验。不要把 CPU 缓存微测量当成整网 GPU 加速。 |
| EC-16 | 真实性能诊断与目标 CUDA/Windows | `diagnose.py train`、`diagnose.py infer` 已实现；CPU 真实小容量 update、真实独立 checkpoint 推理、自然 timeout 及 CPU dispatcher SDPA profiling 已验证，测量开启/关闭的真实 update 结果一致。目标 CUDA 验证实际 event elapsed、设备峰值/多设备 EMA 归属、长序列 pending event 回收、GC/CGC checkpoint 重算子区间、SDPA dispatcher 算子及 profiler 支持、实际同步成本/时间保护。真实默认容量按 DESIGN §11.2 顺序实测；Profiler 额外开销须单独报告；Windows worker 启停/异常同时清理仍待实机。 |

## 二、已接通的集成链路及仍待实测的项目

- 固定双记忆、Decoder 每层固定 K/V、缓存和最终 Memory 接口已实施；真实网络后续 raw/EOS 对早期 ADD、双记忆及末层 U 已有 CPU 梯度证据；EC-06 已用正式 Plate/EOS 监督在 CPU FP32/BF16 联调，目标 CUDA 与真实长序列待验。
- 整网激活检查点、跨步梯度已通过小容量 CPU 验证；正式损失及单样本未缩放 backward 已通过 CPU 联调；EC-07 已完成窗口梯度归约/非有限 clip、AdamW、阶段 compute/冻结/EMA 的 CPU 真实训练更新；EC-10 已联调真实固定评价事务及 CPU 训练/评价恢复；EC-11 实际权重文件保存/加载及独立 checkpoint 评价已接通；EC-13 已接通实际训练 CLI 和持久化日志。
- 统一生成结束与失败语义已实现且 CPU 测试通过；CPU 几何评价和独立 JSON CLI 已完成；固定评价归约/完整 raw/EMA/RNG 恢复已实施；模型文件和独立 checkpoint 评价已接通；EC-12 已接通 PLY 与独立推理，EC-13 已完成训练持久化日志及 train.py 接线，EC-14 已执行 smoke 副本的 CPU 完整链路；原配置目标 CUDA CLI 和真实 TensorBoard 待验。
- DESIGN §11.2：单样本学习、少量真实工业配对、默认容量参数量/峰值显存/编码解码匹配反向耗时/数据等待/SDPA 后端、正式随机训练与独立部署。
- `plyfile`、`tensorboard` 等最终运行依赖的真实环境兼容性与整网使用。

## 三、累计验证入口

EC-16 可运行的目标环境测试（不是现在要求用户执行；可在整体施工结束统一执行）：

```powershell
py -3.11 -m unittest -v test_core
py -3.11 -m unittest -v tests.foundation_data tests.geometry_convolution.TestNeighborhood
py -3.11 -m unittest -v tests.geometry_convolution.TestConvolutions.test_cuda_bf16
py -3.11 -m unittest -v tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16
py -3.11 -m unittest -v tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16
py -3.11 -m unittest -v tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16
py -3.11 -m unittest -v tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint
py -3.11 -m unittest -v tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update
py -3.11 -m unittest -v tests.generation.TestRealGeneration.test_cuda_bf16
py -3.11 -m unittest -v tests.geometry_metrics
py -3.11 -m unittest -v tests.fixed_evaluation
py -3.11 -m unittest -v tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training
py -3.11 -m unittest -v tests.checkpoint_files
py -3.11 -m unittest -v tests.inference_exports
py -3.11 -m unittest -v tests.training_cli
py -3.11 -m unittest -v tests.full_workflow
py -3.11 -m unittest -v tests.performance_diagnostics
```

EC-16 已补齐整网性能诊断；在真实数据和目标环境齐备且完成 DESIGN §11.2 前三步后，使用新目录统一执行并回传原始 `performance.json`，区分无 profiler 基准和启用 profiler 的后端证据：

```powershell
py -3.11 diagnose.py train --config config.yaml --updates 2 --skip-generation --output runs/diagnostics/perf_train
py -3.11 diagnose.py train --config config.yaml --updates 1 --skip-generation --profile-sdpa --output runs/diagnostics/perf_sdpa
py -3.11 diagnose.py infer --checkpoint model.pt --input scan.txt --timeout-seconds 10 --output runs/diagnostics/perf_infer
```

独立 infer 需要实际训练生成的 schema2 文件，不提供伪造权重。按实际显存、配置和板数记录测量条件；如使用不同 EMA 设备，另行实测其内存。遇到 timeout 如实回传非 EOS 报告，不将部分 ADD 当作成功。CPU 诊断已完成，不能代替 CUDA 实测。现有测试不会人为减少模型正式容量或将异常当成功。真正规范冲突或现有代码失败仍需施工解决，不归入环境待验。

## EC-17 增补

本轮 FP32 标量范围和正式 seed/EMA 契约已在代码中统一。后续目标 Windows/CUDA 实机验证沿用 P1/P3 真实训练：确认合法常规配置下 FP32 几何、损失、跨步梯度及 AdamW/EMA 正常；接近 FP32 表示边界的次正规数可能受设备 flush-to-zero 或后续算术影响，范围校验不是极端参数计算稳定性的保证。保留此前全部待验项目（TensorBoard 实际事件、默认容量性能、真实数据和学习质量等）。无需本轮用户单独验证。

## EC-18 增补

已实现共享 FP32 缩放范数、有效空间边隔离与增量缓存元数据检查；CPU 实际回归见 CONSTRUCTION_REPORT.md。目标 Windows/Python3.11/CUDA BF16 上复测 GC/CGC、跨级插值、空间偏置、D4 监督、重复/零距离、完整跨步梯度及 activation checkpoint；确认目标设备的次正规数/flush-to-zero 表现、实际大/小坐标距离以及新增缩放和 mask 在默认容量中的时间、峰值显存、SDPA 后端及 checkpoint 重算开销。KNN 选择和半径仍使用正式 cdist/topk，不能保证极端坐标下 cdist 或所有后续 FP32 算术均可表示，未引入数值裁剪或 FP64 网络后端。正常 FP32 范数可能有舍入差异及匹配并列选择差异，目标性能不以 CPU 回归推定。此前所有 TensorBoard、目标 CUDA/Windows、真实数据、学习质量及默认容量待验事项继续保留，无需当前用户逐轮验收。

## EC-19 增补

固定样本身份冲突、RNG/运行设置恢复、独立模型构造 CPU RNG 隔离、取消后不发布完整评价及部署异常输出的代码已整改。目标 Windows/Python 3.11/CUDA BF16 上仍需随统一实测核对：多 worker spawn 的固定身份变化和普通文件错误区分、正式评价中断后 raw/EMA/模式/运行设置/CPU 与全部 CUDA RNG 的恢复、独立 checkpoint 评估和生成期间 CUDA OOM/不可恢复错误的传播（不得人为制造破坏性故障）、实际已 ADD 前缀输出及退出码、Windows index/输出文件句柄关闭。CUDA 不可用时不得推定其行为；真实 TensorBoard 事件读回、默认容量资源与实际数据库学习质量等前轮待验保持不变。无需用户本轮分别验收。

## EC-20 最终增补与统一实机路线

- 监督：CPU 已实际验证禁用厚度权重仍保留 MAE/零梯度、有限大 SmoothL1 二次项和平均、真实 D4 匹配及平衡 EOS。目标 Windows/Python 3.11/CUDA BF16 上按 P1–P3 再验证 FP32 张量除数、极小正 h0/beta 的设备次正规数处理、有限梯度、实际匹配与完整训练，以及新增张量算术的默认容量代价。数学等价允许 FP32 舍入不同；不保证所有极端正值的后续乘加都可表示。不裁剪真正不可表示结果，不用 FP64 代替正式监督。
- 评价：CPU 实际分块取消在中面与材料积分发生时保留真实 EOS 和已有诊断行，正式/独立评价不发布完整结果；正常空 EOS 计少板但仍是零分/无距离/无 best 资格。目标环境复测真实长序列 CPU 评分期间的取消、输出和训练恢复；协作取消只能在分块边界检查，不能抢占正在运行的 NumPy/PyTorch/系统调用。独立 JSON CLI 的 Ctrl+C 仍沿原退出语义；不新增生成或评分运行保护字段。
- 前述 EC-01 至 EC-19 全部目标设备、真实依赖、数据与性能待验仍有效。特别是 TensorBoard 与 plyfile 当前未安装，不能声称真实事件文件或第三方 PLY 兼容性已实测；测试替身或自有字节读回不是这些依赖的实机通过。
- 最终用户统一验证入口见 README §3、§4 和 §7：安装官方目标环境 → 一次 `test_core`（确认真实 CUDA 和 TensorBoard 相关项实际运行）→ 小容量实际 CLI 闭环 → 单真实对象学习 → 少量真实对象 → 默认容量性能 → 正式随机训练与独立部署。保存实际日志、配置、模型来源及诊断原始报告。若目标环境发现代码缺陷，应按复现内容整改而不是将其标记为通过。

## EC-21 增补

- 进程本地 SQLite 连接与固定快照绑定已实施。目标 Windows/Python 3.11 上随原 P0/P3 验证独立 worker spawn、persistent worker、阶段切换、评价 loader 并存时原快照一致读取；用临时副本（不要修改实际正式运行中的数据库）验证阶段间新 ID/计数/厚度统计变化导致整体停止、无后续 update 或伪完整评价。确认真实中文/空格路径与文件句柄释放。
- 固定身份建立仅查询主键和 sample_id；普通文件路径/读取/解析错误保留 K，索引/身份不可确认则整体中止。目标环境仍按原固定评价/独立 checkpoint 评价回归；新连接只校验 metadata，不持续监控已打开连接及外部几何文件变动，也不做全库验证。数据方保持 DATA_SPEC §5.5 不可变快照。
- 之前 EC-01 至 EC-20 全部目标 Windows/CUDA BF16、真实 TensorBoard、第三方 PLY、真实数据、学习质量、默认容量资源及性能待验保持有效。本轮未要求用户执行分散验收，统一按 README §7。

## EC-22 增补

- 目标 Windows/Python 3.11/CUDA BF16 统一按 P1–P3 验证实际 GC 权重预归一化、可选未加权邻域均值、ECA/MLP CA、共享/独立 Geometry EMA、Structure 池化和完整 activation checkpoint 反向。重点检查有效/全空 mask、重复点、实际极端有限值、零方差与 padding 梯度、`frexp/ldexp` 的 FP32 CUDA 行为、归约的次正规数/flush-to-zero；新增专项随 `test_core` 执行，不需要本轮用户单独运行。
- 新的二进制单位选择和标准差平移会增加特征池化归约与逐元素运算；未测默认容量 GPU 运行时间、峰值显存或重计算代价。沿用 EC-16/README §7 性能诊断，区分实际网络与局部数值测试。GC 默认不启用可选均值，不引入全部边的额外 FP64 缓冲或 CUDA 主机同步。
- 这是有限中间求和和中心化稳定性整改，并非全 FP32 动态范围保证：普通舍入与匹配并列可能不同；次正规数、极小归一化权重和满量程舍入仍有边界（CPU 的交替正负 FP32 最大有限值、8 个有效 token 的 std 可因最后舍入为 inf）。不夹紧真实特征、梯度或结果，不隐藏实际非有限算术。先前 EC-01 至 EC-21 的目标 Windows/CUDA、真实 TensorBoard/plyfile、真实数据学习及默认容量待验全部保留。

## EC-23 增补

- 随 P1–P3/test_core 在目标 Windows/Python 3.11/CUDA BF16 上复测 GC 无效源/锚点、半径拒绝边、极端有限特征、空邻域、共享/独立组、空及多层隐藏 MLP、实际 encoder/Geometry EMA 和 activation checkpoint 反向。核对有效边梯度、padding 梯度与隔离自邻边参考一致，CGC 连续 U 梯度保持。
- 新增 dense mask 逐元素操作不改变分块、参数布局、Dropout 次序或主机同步；实际默认容量运行时及峰值显存、重计算代价未测。仍采用 EC-16 性能诊断，不使用 CPU 局部测试推定目标设备性能。
- 不承诺任意极端有效特征、点投影、参数或后续 FP32 运算均有限；本轮只消除被明确拒绝的边/行对有效梯度的污染，不对真实有效边裁剪、修复或跳过。此前全部目标环境、实际依赖、真实数据库学习及性能待验继续保留。

## EC-24 增补

- 随 P1/P2/P3/test_core 在目标 Windows/Python 3.11/CUDA BF16 上复测空间 Attention 的真实有效查询、padding、全空 key、无空间偏置/带空间偏置、MLP 多隐藏层，以及实际 Decoder query-reference 与固定 K/V 读取。检查无贡献输入/坐标梯度为零、共享参数梯度有限、有效参考与自身历史跨步梯度保留、activation checkpoint 与 Dropout/RNG 回归。
- 原 dense SDPA 的无效查询仍读取 safe key mask，只清零 Q 与空间 bias 并屏蔽输出；不进行动态 query 压紧或额外 dummy token 扩容。真实有效 K/V 和极端设备算术不在本轮有限性保证内。按 EC-16/README §7 记录目标实际 SDPA 后端、额外 mask/any 的默认容量运行时间、峰值显存和重计算成本。
- 保留 EC-01 至 EC-23 所有目标环境、真实依赖、真实数据库学习和默认容量待验。新增专项随统一 test_core 执行，无需用户本轮单独验证。

## EC-25 增补

- 随 P1–P3/test_core 在目标 Windows/Python 3.11/CUDA BF16 上复测观测 Stem/Transition/GRC 的非前缀/全空 padding，局部与全局门、SwiGLU、MLP CA、共享/独立 Geometry EMA pointwise 隐藏层、细粗记忆源索引与缺失级、有效级融合、输出 LayerNorm，以及实际 encoder/structure/decoder 完整反向和 activation checkpoint/Dropout RNG。新增专项是 CPU 有效输出及参数/特征梯度证据，不替代目标设备测试。
- mask 保持 dense shape、原参数和 Dropout 调用，不新增主机同步或 FP64 网络路径。观测残差与投影增加逐元素 mask，EMA pointwise/MLP CA 在全有效 Structure 路径也执行 mask；实际默认容量运行时间、峰值显存、checkpoint 重算代价随 EC-16/README §7 统一测量。真实有效行中的不可表示中间算术、目标 BF16/FP32 舍入及次正规数边界不在无效行隔离保证内。
- 保留 EC-01 至 EC-24 全部目标 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据学习及默认容量资源待验，不要求当前用户分轮执行。

## EC-26 增补

- 随 P1–P3/test_core 在目标 Windows/Python 3.11/CUDA BF16 上复测 Structure 观测 cross read、Decoder 两路记忆读取的混合有效/空 key、外层 PreNorm 与多隐藏层门控，核对零读取不改变真实 token、共享参数与实际有效参考/特征梯度有限、padding 梯度为零。保持固定 K/V、连续 U、串联顺序、自身历史与 activation checkpoint/Dropout RNG。
- 本轮新增逐元素 mask 与 `any` 在全有效生产路径同样执行，未测默认容量运行时间、峰值显存或 checkpoint 重算开销，按 EC-16/README §7 统一实测。只保证所述无贡献行隔离，不承诺任意真实有效数据、权重或设备极端算术均有限。
- 保留 EC-01 至 EC-25 全部目标 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据库学习和默认容量待验。本轮无需用户单独执行测试。

## EC-27 增补

- 随 P3/test_core 在目标 Windows/Python 3.11/CUDA BF16 复测 D4 中心差与相对角点差、普通及微小尺寸/公共平移、不同旋转、反序匹配、真实中心位移、分块代价与匹配后重算、原始厚度项、真实 N+1 训练和 checkpoint 梯度。新增专项提供独立 FP64 世界角点参考的 CPU 证据，不代表 GPU 验收。
- 保持 FP32 监督和原二维 pair_chunk，不对中心作对齐或归一化。已舍入的输入位移无法恢复，极端相反中心差/相对角点差及后续算术仍有 FP32 表示边界；实际非有限代价仍明确拒绝。普通舍入和并列匹配可变化。新增中心差及广播加法的默认容量性能与峰值显存沿用 EC-16/README §7 实测。
- EC-01 至 EC-26 全部目标设备、真实 TensorBoard/第三方 PLY、真实数据学习和默认容量性能待验保持有效。本轮不要求用户单独运行验证。

## EC-28 增补

- 随 P4/P5/test_core 和 README §7 在目标 Windows/Python 3.11/CPU NumPy 上复测小中面、不同旋转、公共平移、真实中心偏移、超薄材料、拆/合板、重复板、容差边界、分块直径、中点积分及 PCG64 首覆盖积分；正式固定评价与独立 JSON 共用核，核对失败分母、空 EOS、取消、真实距离与 best 比较。三项新增定向功能测试已在施工 Linux CPU 实际执行；不要求用户逐轮运行。
- 仍使用原始 float64 参考和 CPU 已 ADD FP32 参数的 float64 提升。没有重新归一化、全局重心对齐或额外容差。已舍入输入、极端相反中心差、面积/体积乘积、旋转近退化、极端长宽厚比及其他浮点乘加仍有表示限制；实际不可表示直径继续失败。普通舍入、阈值和实体边界命中及选优结果可能与旧版不同，不自动回写历史权重记录或报告。
- 直径阶段增加线性规模的中心数组及每个角点块的一次中心差计算；仍只使用原 corners/points/plates 分块，无全局两两距离矩阵。长板数实际 CPU 墙钟、峰值主存与正式评价耗时尚待真实对象统一测量。
- EC-01 至 EC-27 全部目标 Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、真实数据库学习及默认容量资源待验保持有效。本轮不增加 GPU 网络操作。

## EC-29 增补

- 随 P4/P5、`test_core` 和 README §7，在目标 Windows/Python 3.11/NumPy 上复测面积及体积跨二进制指数的相对权重、极端面积与距离组合、非零微小 C/Q/F、正常旋转板和拆合重复板的原积分、PCG64 首覆盖及分块一致性；正式固定评价及独立 JSON 继续共用评分核。施工 Linux CPU 三项新增专项及相关功能回归实际通过。
- 新的尾数/指数及缩放归约仅作用于 CPU 每板积分的权重及 F，不重新缩放输入几何。最终比例仍按 float64 表示，低于可表示范围的结果可以归零；实际不可表示的参考直径、容差、距离或其他几何中间算术继续按原语义失败。不保证所有极端几何、次正规数、半尺寸、旋转或局部坐标可精确表示。每板平均距离仍采用原积分归约，普通舍入和近并列选优可能变化；不追溯修改历史结果。
- 新增线性规模的每板尾数/指数和积分归约临时数组，不扩大点×板或角点×角点分块。实际长板数 CPU 时间和峰值主存未实测；沿用 EC-16/README §7 统一测量。
- EC-01 至 EC-28 全部目标 Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、真实数据库学习和默认容量资源待验继续保留。本轮不要求用户逐轮执行验证。

## EC-30 增补

- 随 P4/P5、test_core 与 README §7 在目标 Windows/Python 3.11/NumPy 上统一复测旋转薄板同框架、实际 FP32 生成旋转提升、精确 D4 等价交换/反向轴、共法向但不同平面内姿态、实际非零微小转角、中心偏移和有限边界；比较直接局部 PCG64 首覆盖参考、正常尺寸标量参考及原分块。施工 Linux CPU 三项定向功能及相关评价/权重回归实际通过。
- 精确轴处理依赖数据/预测的正交旋转契约，仅用于相对框架系数，不改输入旋转或给几何增加容差。近似共轴、旋转正交误差、极端中心差和局部算术仍有 float64 表示限制；常规浮点舍入、阈值及成员命中与近并列选优可能变化，不回写历史结果。
- 每个板块新增小型相对旋转及精确轴比较，保留 points/plates/corners 原容量；未实测目标 NumPy 后端在真实长板数上的 CPU 时间/峰值主存，按 EC-16/README §7 统一测量。
- EC-01 至 EC-29 目标 Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、实际数据库学习及默认容量资源待验全部保留。本轮不要求用户逐轮验证。

## EC-31 增补

- 随 P4/P5、`test_core` 和 README §7 在目标 Windows/Python 3.11/NumPy 上统一复测每点/每板/双向中面距离、极小非零误差、大有限距离、归一化距离先于绝对值舍入、EC-29/30 的面积/体积与局部参考系、固定 K 指标及成功距离子集、正常 EOS/取消/失败及 checkpoint 选优。新增四项定向功能及相关实际 CPU 回归已完成（49通过、1 CUDA跳过）；无需本轮逐个执行验证。
- 本轮只改变 CPU 距离积分和等权指标归约的数值实现；不变更几何、采样、容差或训练网络。绝对距离舍入为0时归一化距离可合法保持非零；真实局部距离/直径/容差不可表示及最终比值不可表示仍存在边界。普通 float64 舍入、阈值附近及近并列选优可能变化，不自动重算历史结果。
- 新增点块缩放求和和每板/点块归约记录，原分块容量不变。真实长板数的评价时间/峰值主存及目标 NumPy 行为未实测，沿用 EC-16/README §7。EC-01 至 EC-30 所有 Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、实际数据库学习质量及默认容量性能待验全部保留。

## EC-32 增补

- 随 P4/P5、test_core 与 README §7 在目标 Windows/Python 3.11/NumPy 上复测预测在前的材料首覆盖积分，涵盖重复、内含、部分重叠、分离、旋转/超薄板、板顺序及多种 points/plates 分块；核对独立标量 PCG64 参考、固定随机序列、实际取消和固定评价/独立 JSON 共用入口。施工 Linux CPU 相关51项实际回归50通过、1 CUDA跳过。
- 已命中点只在后续材料成员判定中删除，未改几何、采样预算、容差或评分公式；仅需原合法几何契约。无贡献的关系不再执行，因此不要求保留其旧无用算术异常；真正参与判定的数值失败保持原处理。有效成员边界及极端浮点表示仍有限。
- 重复板合成案例实际点—板对减少88.18%，不是工业对象的性能承诺；实际非重复、重叠分布、长板数 CPU 时间/峰值主存与默认容量资源沿用 EC-16/README §7 统一测量。EC-01 至 EC-31 所有 Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、实际数据库学习和性能待验保持有效。本轮无需用户逐项执行。

## EC-33 增补

- 随 P4/P5、test_core 和 README §7 在目标 Windows/Python 3.11/NumPy 上复测材料 IoU 保守目标局部区间、精确相切/近边界、不同旋转及 D4 等价、薄板/公共平移、分离和内含重叠、原 PCG64 首覆盖及多种分块。确保不确定区间回退原包含判断、固定评价和独立 JSON 共用核、评分取消及失败行为。施工 Linux CPU 相关53项中52通过、1真实 CUDA训练跳过。
- 区间仅排除严格分离目标，不对成员谓词增加容差；外向舍入依赖实际 float64 乘加及保存的相对参考系系数，仍存在输入、真实局部几何与平台浮点限制。无贡献目标不再计算点级坐标，不要求保持其旧无用算术异常；参与成员判定的真正数值失败仍沿原路径。没有重新定义积分或改写旧权重、历史评价。
- 实际合成分离板与混合板点—目标板对分别由909312降至32768、92997降至9414，重复案例不变且本次时间略增加。当前源板新增线性规模的懒缓存；按 EC-16/README §7 实测实际板数与重叠分布、CPU 墙钟与峰值主存、目标 NumPy 后端。不可由合成测试推断真实工业数据速度。
- EC-01 至 EC-32 全部目标 Windows/CUDA BF16、真实 TensorBoard、第三方 PLY、实际数据库学习质量和默认容量资源待验继续保留；本轮无需用户单独验证。

## EC-34 增补

- 随 P4/P5、test_core 和 README §7 在目标 Windows/Python 3.11/NumPy 上复测双向中面最短距离，涵盖分离与重叠、拆合板、不同旋转与 D4、公共平移、近边界和相切、极小非零距离、非零但已满足 epsilon、多个 points/plates 分块及真实协作取消。比较未剪枝的原有限矩形距离逐点最小值和独立解析/标量评分；材料首覆盖共用区间函数仍须保持原结果。施工 Linux CPU 相关56项55通过、1 CUDA BF16 训练跳过。
- 剪枝使用实际存储局部变换系数、外向舍入区间及坐标残差下界，与实际已计算距离比较；不增加几何容差。下界再向0舍入以保护浮点 hypot 比较边界，仍须在目标 NumPy 平台复测；不确定区间不剪枝。真实参与的局部变换或距离不可表示仍明确失败；已确定无贡献的点级关系不再执行，不要求重现其无用数值异常。输入舍入、极端几何表示和正常浮点边界仍有限，不追溯重写历史评分与权重。
- 当前源板缓存为目标板数线性规模，原 pair chunk 上限保持；每源板至少检查全部目标系数，最坏点—板计算复杂度仍不变。实际分离与重复合成案例减至原点—板对的1/32，默认分块的混合案例墙钟略增，不是普遍加速承诺。按 EC-16/README §7 在真实板数、真实重叠分布下统一测 CPU 墙钟、峰值主存及正式评价端到端时间。
- EC-01 至 EC-33 的所有 Windows/CUDA BF16、真实 TensorBoard、第三方 PLY、真实数据库学习质量与默认容量资源待验全部保留。本轮不要求用户单独验证。

## EC-35 增补

- 随 P4/P5、test_core 和 README §7 在目标 Windows/Python 3.11/NumPy 上复测参考中面角点直径及派生容差，涵盖不同旋转、D4、重复/拆合板、乱序与多种 corners 分块、极小非零尺寸及大公共平移、接近 float64 上限的可表示直径、真实不可表示的距离和协作取消。与未剪枝原相对角点距离穷举和独立解析参考对照。施工 Linux CPU 三项新增专项及相关功能共59项（58通过、1真实 CUDA BF16训练跳过）。
- 上界基于实际存储中心/相对角点偏移及原浮点减加顺序；两个 hypot 阶段有向上舍入裕量，仍须在目标 NumPy/libm 上验证舍入边界与向量实现。排序仅调整访问次序，不替代实际距离，不新增几何容差。不确定或不可表示的上界不剪枝，真正参与的不可表示窄相距离仍明确失败。已舍入的输入、角点偏移乘加及极端几何表示仍有限；不追溯修改历史报告与权重。
- 新增线性规模排序、独立分块极值及单行候选工作区，不增加 corners 角点对容量，不保存全局块对矩阵；最坏仍为二次块对检查及窄相计算。默认分块的合成分离案例计算对数降低90%，密集混合案例墙钟本次略增；真实长板数、乱序/密集程度、CPU 墙钟/峰值主存、正式评价整体时间按 EC-16/README §7 统一实测，不以合成数据承诺真实工业场景加速。
- EC-01 至 EC-34 全部目标 Windows/CUDA BF16、真实 TensorBoard、第三方 PLY、实际数据库学习质量与默认容量资源待验保持有效。本轮不要求用户单独执行验证。

## EC-36 新增 / 继续待验证

| 项目 | 当前证据与剩余工作 |
| --- | --- |
| 共享 FP32 欧氏距离 VJP | CPU 极端尺度和上游梯度、普通二阶导数、零点、CPU BF16 autocast、实际 D4/Hungarian 匹配梯度，以及六个相关功能模块共87项（82通过、5 CUDA跳过）已验证。目标 Windows/Python 3.11/CUDA BF16 重新运行相关模块和完整 test_core；特别检查设备次正规数/FTZ、不同算子后端与 checkpoint 重算下的实际梯度。 |
| 真实训练及资源 | 统一验证时检查实际损失梯度、有限性、权重更新、默认容量峰值显存和耗时；未测 GPU 上自定义 VJP 的性能。极端方向分量自身舍入/下溢与实际 FP32 不可表示边界不属于已消除的限制。 |

继续保留 EC-01 至 EC-35 的累计待验事项；不将未运行的目标测试标记为通过。

## EC-37 新增 / 继续待验证

- 随 P1–P3、README §7 与 `test_core` 在目标 Windows/Python 3.11/CUDA BF16 统一验证共享 FP32 池化：实际 GC 可选未加权消息均值、ECA/MLP CA、共享/独立 Geometry EMA、Structure 全局观测均值、分组/非前缀 padding、全空、单有效 token、零方差、极端有限特征与上游梯度、真实 checkpoint 重算及完整训练 update。新增三个定向功能及相关模块 93 项在 Linux CPU 实际执行（87通过、6 CUDA跳过）。
- 新的解析反向不再乘除前向数值单位，保留实际标准差、有效 mask、真实零梯度与非有限前向。实际 FP32 方向系数舍入、次正规数/FTZ、原前向最终表示边界和真实非有限梯度仍须如实处理；不将普通点高阶梯度测试推广到退化点或任意极端值。
- 目标 GPU 默认容量的 autograd 保存张量、反向峰值显存/耗时、checkpoint 重计算和真实学习质量按既有诊断路径统一实测；不以 CPU 局部数值案例宣称真实设备加速。保留 EC-01 至 EC-36 全部待验，不要求用户本轮逐项运行。

## EC-38 新增 / 继续待验证

- 随 P3/P5、README §7 和 `test_core` 在目标 Windows/Python 3.11/CUDA BF16 统一验证径向 SmoothL1 与非负监督均值的解析 VJP，重点为正常/次正规 beta、正负上游梯度、`frexp/ldexp` 的 CUDA 行为、FTZ、D4/Hungarian 匹配后重算、真实厚度项、平衡 EOS、N+1 完整跨步反向与 activation checkpoint。新增三个专项及相关模块74项在 Linux CPU 实际执行（70通过、4 CUDA跳过）。定向边界案例目前为 CPU 测试；目标 GPU 次正规数须另做等价设备张量对照。
- 本轮保留原前向与 FP32 语义，不保证所有极端值的最终损失、其他乘除或高阶导数可表示。新增尾数/指数备用运算的实际 GPU 开销、保存距离的反向显存、checkpoint 重算、真实学习质量和默认容量资源按既有性能诊断统一测量。无梯度匹配成本仍执行原前向；不以 CPU 回归推定目标设备性能或极端数值表现。
- 继续保留 EC-01 至 EC-37 全部累计待验事项（目标 Windows/CUDA、TensorBoard、第三方 PLY、真实数据和学习质量等）。无需用户当前逐轮验证。

## EC-39 新增 / 继续待验证

- 随 P1–P3、README §7 与 `test_core` 在目标 Windows/Python 3.11/CUDA BF16 统一验证共享距离的极端方向比例、实际次正规 FP32 分量和上游梯度、`frexp/ldexp` CUDA 行为、FTZ、零向量与混合非有限行、真实 CGC 连续参考/Attention/Decoder 历史、D4/Hungarian 重算及带 activation checkpoint 的完整反向和训练 update。新增四项定向及相关模块111项在 Linux CPU 实际执行（105通过、6 CUDA跳过）。边界定向目前是 CPU 证据，目标设备需另做等价设备张量对照。
- 保留原前向及正常方向 VJP，不承诺恢复输入/上游已舍入的信息、极端备用路径高阶导数或数学上不可表示的结果。新增 dense 尾数/指数备用计算及每距离尺度保存的实际 GPU 峰值显存/时间、checkpoint 重算、默认容量资源和学习质量按原诊断统一实测；不能由 CPU 回归外推 GPU 性能。
- EC-01 至 EC-38 全部累计 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据和学习质量待验继续保留。当前无需用户逐轮执行验证。

## EC-40 新增 / 继续待验证

- 随 P1–P3、README §7 与 `test_core` 在目标 Windows/Python 3.11/CUDA BF16 统一复测历史四角 FP32 归约、真实 D4 等价表示、corner_hidden_dims 空/非空、正常及极端有限编码、非有限传播、解析 g/4、max 及后续历史 MLP、实际预测旋转/尺寸和完整跨步梯度。新增三项定向在 Linux CPU 实际通过；相关功能回归100项（94通过、6 CUDA跳过）。
- 仍按相对中面的循环角点契约；D4 对称归约不消除输入/MLP 已发生的舍入、任意相消、极端浮点表示或目标设备次正规数/FTZ 限制。按既有性能诊断测量默认容量长序列、activation checkpoint 重算及新增归约实际代价；CPU 功能证据不代表目标设备性能。
- 继续保留 EC-01 至 EC-39 所有目标 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据学习与资源待验，不要求本轮用户分开运行验证。

## EC-41 新增 / 继续待验证

- 随 P1–P3、README §7 与 `test_core` 在目标 Windows/Python 3.11/CUDA BF16 复测真实 CGC 饱和距离核：普通及极端有限归一化相对坐标、混合近/远真实 key、自邻边、共享/独立组、多尺度、正常和很小的配置尺度、连续 U 的非零梯度、BF16 autocast 和 activation checkpoint 重算。两项新增 Linux CPU 定向测试通过，相关六模块89项（84通过、5 CUDA跳过）；目标设备需另做等价设备张量对照。
- 本轮无新增裁剪、掩码、离散选择、FP64 网络或自定义 CUDA；不保证真正不可表示的几何/梯度、次正规数、FTZ、其他有效算术及所有高阶导数。乘积 VJP 的累加、目标 GPU 默认容量反向峰值显存/耗时、真实训练和 checkpoint 开销按既有性能诊断统一实测。
- EC-01 至 EC-40 全部目标环境、真实 TensorBoard、第三方 PLY、真实数据库和学习质量待验保持有效，本轮不要求用户单独验证。

## EC-42 新增 / 继续待验证

- 随 P1–P3、README §7 与 `test_core` 在目标 Windows/Python 3.11/CUDA BF16 统一复测正尺寸与 EOS 共享 FP32 Softplus：普通区间与 threshold=20、极负尾、正负大上游、最终正常/次正规/不可表示的梯度、非有限输入、真实尺寸 raw 和 D4/Hungarian 匹配重算、平衡 EOS、多步自身预测及 activation checkpoint。新增四项 Linux CPU 定向和相关四模块70项（67通过、3 CUDA BF16跳过），目标设备应另做等价设备张量对照。
- 保持原 F.softplus 前向、floor 与原 EOS 损失权重；不保证已经舍入的上游、极端高阶导数和真正不可表示的结果。目标设备的 sigmoid/exp 次正规数、FTZ、四因子 VJP 舍入及执行成本、保存输入的反向显存、checkpoint 重算、默认容量资源和真实数据学习质量按既有诊断统一实测。
- EC-01 至 EC-41 全部目标环境、真实 TensorBoard/第三方 PLY、真实数据库和学习质量待验保持有效。本轮不要求用户单独验证。

## EC-43 新增 / 继续待验证

- 在目标 Windows/Python 3.11/CUDA BF16 上验证 `fp32_geometry_tanh` 的原生前向一致性、常规输入和饱和输入的解析梯度，特别是 BF16 输出回传时的舍入、FP32 次正规数/FTZ、±80 分支边界及最大有限上游。随后验证 GC/CGC 的实际 kernel MLP 梯度、分组/分块及无效邻边隔离，以及 Structure 的真实连续参考更新、跨层梯度与非重入 activation checkpoint。当前 Linux CPU 的定向验证不等同于目标设备通过。
- 两处几何 FP32 调用路径保留原前向；本轮未更改普通可配置特征激活中的 `nn.Tanh` 或其他门控。新反向保存原始 FP32 输入并增加逐元素指数与乘除算术；目标默认容量显存、训练吞吐、CUDA 算子性能及实际学习效果仍须按既有统一诊断验证。已舍入/非有限的上游梯度、BF16 回传和设备次正规数限制不能由本改动消除。
- EC-01 至 EC-42 全部目标环境、实际依赖、真实数据及资源/学习质量待验事项完整保留，不要求用户本轮单独验证。

## EC-44 新增 / 继续待验证

- 在目标 Windows/Python 3.11/CUDA BF16 统一运行 `test_core` 与相关生产模块；验证 `learned_gate_sigmoid` FP32/BF16 原生前向及 dtype、饱和正负 logit、有限大上游、设备次正规数/FTZ 和梯度返回 BF16 时的舍入。重点核对真实 GC 邻边动态权重、ECA/MLP CA、共享/独立 Geometry EMA、GRC 局部门、Encoder/Structure/Decoder 分组门、Decoder 通道门、padding/全空 key、非重入 checkpoint、多步完整反向与真实训练 update。当前 Linux CPU 的七项新增功能均通过；相关七模块117项（111通过、6 CUDA BF16跳过）不等同于目标平台通过。
- 原前向、特征 autocast、门控位置、原公式和 schema 保持。真实不可表示值、已发生的 BF16 量化及设备次正规数限制不由本次实现消除。新增指数、除法及乘积反向和 FP32 临时张量的目标 GPU 默认容量时间、峰值显存、checkpoint 重算及实际学习质量按既有诊断方法统一实测，不宣称 CPU 验证代表 GPU 性能收益。
- EC-01 至 EC-43 全部累计目标环境、实际依赖、第三方 PLY、TensorBoard、真实数据库及学习质量待验保持有效。本轮无需用户单独验证。

## EC-45 新增 / 继续待验证

- 随 `test_core`、P1–P3 及 README §7 在目标 Windows/Python 3.11/CUDA BF16 上复测 `learned_silu` 的 FP32/BF16 原生前向、极负尾和普通区间、-80 分支边界、正负有限上游、次正规数/FTZ、真实不可表示和非有限值、仿射层 BF16 梯度舍入。用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents` 四项 EC-45 功能案例，并验证真实 GRC、Structure、Decoder FFN、配置 SiLU 的 MLP、padding/全空行、checkpoint 多步反向及正式训练 update。Linux CPU 四项新增定向及相关七模块121项（115通过、6真实 CUDA BF16跳过）不是目标平台通过证据。
- 保持原 F.silu 前向；其负尾输出仍可能舍入为零，不承诺恢复已量化/下溢的上游、驻点附近的任意相消、所有极端高阶导数、真实不可表示值或设备 FTZ 行为。新 VJP 额外保存输入，并使用 FP32 指数、逐元素分支、除法及乘积。默认容量长序列、checkpoint 重算、反向显存、吞吐与真实学习质量沿用既有性能诊断；本轮未实测目标 GPU 资源，不声称有加速。
- EC-01 至 EC-44 所有累计 Windows/CUDA、TensorBoard、第三方 PLY、真实数据库、真实学习及默认容量资源待验保持有效，不要求用户本轮单独验证。

## EC-46 新增 / 继续待验证

- 随 `test_core`、P1–P3 及 README §7 在目标 Windows/Python 3.11/CUDA BF16 上统一验证 `learned_gelu` 的原生前向、dtype、`torch.special.erfcx` CUDA 后端、普通点和负尾解析 VJP、-10 计算顺序切换、正负及零上游、极端有限尺度和实际次正规数/FTZ。复测 `tests.geometry_convolution.TestComponents` 中三项 EC-46 定向、`tests.incremental_decoder.TestDecoderMath.test_causal_gelu_preserves_gradient_through_cached_input`，以及实际 GC/CGC、Encoder、双记忆、预测头、历史编码、因果卷积缓存和整网非重入 checkpoint 完整跨步反向与训练 update。当前 Linux CPU 四项新增功能及七模块125项（119通过、6 CUDA BF16跳过）并非目标平台通过证据。
- 原 F.gelu exact 前向保持；原前向舍入、极端正向中间溢出、驻点附近消去、已量化上游、非有限或真实不可表示值及极端高阶导数不在本轮保证范围。新 VJP 保存实际输入，增加 FP32 erfcx、指数及逐元素运算；目标默认容量下的反向显存、耗时、checkpoint 重算、吞吐和真实学习质量按既有诊断统一实测。本轮未测 GPU 性能，不保证加速。
- EC-01 至 EC-45 的全部累计 Windows/CUDA、实际依赖、TensorBoard、第三方 PLY、真实数据库、真实学习及默认容量待验完整保留，无需用户本轮单独验证。

## EC-47 新增 / 继续待验证

- 随 `test_core`、P1–P3 及 README §7 在目标 Windows/Python 3.11/CUDA BF16 验证显式 `fp32_softmax`：FP32 原生前向、普通与主概率饱和行、0.5 分支附近、同上游公共分量、正负大有限上游与次正规概率/FTZ、掩码广播、单 key、全空、非有限传播及原生 SDPA 独立路径。用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents` 中两项 EC-47 定向；复测真实 `TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`、`tests.dual_memory.TestObservationMemory.test_peaked_fusion_softmax_preserves_both_level_gradients`、GC 尺度门、共享/独立 Geometry EMA 通道池化、Structure 的真实 CGC 连续参考及整网非重入 checkpoint、多步反向和真实训练 update。
- 本轮仅对显式 FP32 Softmax 使用基于原生概率的解析 VJP，不恢复已舍入为零的前向概率，不改变原生 SDPA 后端，也不承诺所有有限大归约、微小概率、极端高阶导数、BF16 仿射及连续参考累加的可表示性。首次 CGC 专项构造观察到大自邻位置项与微小竞争项在 BF16 反向的坐标累加中相消；最终专项将消息设为仅随真实特征变化以隔离 Softmax/距离权重 VJP，而不是宣称解决该独立累加边界。目标设备需复测实际真实网络中的坐标梯度与学习。
- 新增 `max/gather`、点积及若干稠密逐元素反向操作，按原分块执行，无额外两两雅可比矩阵、主机数据同步或 FP64 边缓冲。目标 GPU 默认容量反向显存、吞吐、checkpoint 重算及实际训练效果未测，沿用 EC-16/README §7 诊断。EC-01 至 EC-46 全部累计目标环境、实际依赖、TensorBoard、第三方 PLY、真实数据库与学习质量和性能待验继续保留，本轮无需用户单独运行。

## EC-48 新增 / 继续待验证

- 随 `test_core`、P1–P3 及 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测共享 `learned_tanh` 和原几何 `fp32_geometry_tanh`，包括 BF16/FP32 的原生前向及 dtype、普通和饱和区、大有限上游、次正规数/FTZ、非有限传播和普通点高阶反向。实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents` 的 EC-48 三项功能及 `tests.incremental_decoder.TestDecoderMath.test_causal_tanh_preserves_gradient_through_cached_input` 中的 FP32/BF16、非重入 checkpoint、mask、跨步缓存；独立构造已有合法 `activation=tanh` 配置的 GC/CGC、CA/融合、历史/预测头与因果卷积进行真实整网训练及部署一致性实测，默认 YAML 不修改。
- 该改动仅使用真实存储 logit 的解析 VJP，不恢复 BF16 量化已丢失的输入信息，不消除仿射层/缓存梯度累加相消或不可表示的最终梯度。新增特征 Tanh 反向使用 FP32 逐元素计算及原 dtype 回写；目标 GPU 资源代价、设备内核及真实数据学习未测。原 EC-01 至 EC-47 的环境、整网、真实数据、TensorBoard、第三方 PLY 与性能待验完整保留。本轮无需用户单独验证，累计至最终实测。

## EC-49 新增 / 继续待验证

- 随 `test_core`、P1–P3 及 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测共享 6D 安全单位化：原前向及右手矩阵、近零/近共线及并列轴回退、实际有限极端旋转向量和上游、恢复的次正规及正常微小切向梯度、`frexp/ldexp` CUDA/FTZ、混合非有限行、普通二阶导数。用实际 CUDA 张量复测 `tests.foundation_geometry.TestPlateGeometry` 三项 EC-49 定向，尤其实际板件角点、FP32/BF16 autocast 和非重入 checkpoint；随后随原验收验证真实 Decoder 头、历史几何、D4/Hungarian、N+1 训练及统一生成。当前 Linux CPU 五模块89项（85通过、4 CUDA BF16跳过）不代表目标平台通过。
- 新反向保持原几何 FP32 前向及回退，不保证两个近等乘积的消去、真实不可表示梯度、输入/上游量化、所有极端高阶或后续叉积/仿射/历史累加的精确性。每步四处单位化的配对尾数/指数操作、额外保存张量、CUDA 算子发射开销、反向时间/显存和 checkpoint 重算按既有默认容量诊断统一实测，真实训练学习质量待实际数据库；本轮未测目标 GPU 性能，不宣称加速或学习收益。
- EC-01 至 EC-48 的全部累计 Windows/CUDA、实际依赖、TensorBoard、第三方 PLY、真实数据及学习质量、默认容量待验保持有效。无需用户逐轮单独运行。

## EC-50 增补

- 随 P1–P3/test_core 在目标 Windows/Python 3.11/CUDA BF16 上统一复测显式 FP32 Softmax 非主导均匀/近均匀权重、共同/近共同同向有限上游、零概率及全空 mask、极大正负上游、EC-47 主权重路径和非主导混合符号路径；核对实际 GC/CGC、Geometry EMA、观测记忆融合、FP32/BF16 checkpoint 和真实训练。施工 Linux CPU 两项新增专项和相关135项功能回归已实际完成。
- 保持原生概率，不恢复前向已下溢信息；混合符号极端加权归约及相消、其他仿射/梯度累加、真实不可表示结果、设备次正规数/FTZ 和极端高阶导数仍受限制。新增两次按权重轴的符号存在性归约及 mask 的目标默认容量开销、显存、checkpoint 重算与实际学习质量按 EC-16/README §7 集中测量；不增加全量两两雅可比或替换 SDPA。
- 完整保留 EC-01 至 EC-49 的目标 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据库学习及默认容量资源待验。本轮无需用户单独运行验证。

## EC-51 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测 GC 含 ε 邻边归一化：相同/近相同消息、16/32/64/128 邻边、同向及混合符号上游、有效零权重、无效边和全空行、正负大有限上游及小分母、次正规梯度和 FTZ。用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_epsilon_vjp`、`test_gc_weight_normalization_hessian_and_invalid_rows`，以及 `TestConvolutions.test_gc_equal_messages_retain_epsilon_weight_gradient` 的共享组、FP32/BF16、分块和非重入 checkpoint。随后验证真实 Stem/Transition/GRC、共享/独立 Geometry EMA、整网 N+1 反向与 AdamW/EMA update。当前 Linux CPU 相关138项（132通过、6 CUDA BF16跳过）不是目标设备通过证据。
- 保留原 FP32 前向、权重 ε 分母和可选均值；不将 GC 当作 Softmax、也不修改 CGC/SDPA。极端混合符号点积/差值、真正不可表示的梯度、已发生的消息/上游量化、仿射累加、设备 FTZ 及任意极端高阶仍有精度边界。新增行级 min/max 和加权归约、若干逐元素 FP32 反向操作、保存张量及 checkpoint 重算的真实 GPU 显存/耗时和默认容量吞吐按 EC-16 诊断统一测量；真实数据库学习质量待测。
- EC-01 至 EC-50 全部累计 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据、学习质量及默认容量资源待验保持有效。无需本轮用户单独验证。

## EC-52 新增 / 继续待验证

- 随 P1–P3、`test_core` 和 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测 GC ε 权重归一化的弱权重异消息行：16/64/128 强边、有效零/近零权重、正负同向和受保护混合符号、普通及大有限上游、小分母 EC-51 回退、非有限/无效槽及普通二阶导数。复测 `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_weak_outlier_vjp` 与 `TestConvolutions.test_gc_weak_outlier_retains_strong_edge_gradient`，包括真实共享组、分块、FP32/BF16、非重入 checkpoint，再随统一验证检查实际 Stem/Transition/GRC、Geometry EMA、整网 N+1 和 AdamW/EMA update。新增测试当前使用 CPU FP32/BF16；目标 CUDA 专项应在实际 CUDA 张量上复测。Linux CPU 七模块140项（134通过、6 CUDA BF16跳过）不代表目标平台通过。
- 新数值参考只重排真实商式反向，不修复前向已经舍入的概率/消息，不保证极端强相消混合符号、差值或点积溢出、输入/上游/仿射累加量化、真实不可表示值、设备次正规数/FTZ 或全部极端高阶导数。对 D<1 的原 EC-51 小分母计算顺序保持。本轮增加一次 FP32 邻边轴乘积归约和行级参考选择，仍按原分块、线性邻边复杂度，无全量两两雅可比或主机数据同步；实际 CUDA 峰值显存、吞吐、checkpoint 重算及真实数据学习质量按 EC-16 统一诊断，未声称目标 GPU 性能收益。
- EC-01 至 EC-51 的全部累计 Windows/CUDA、实际依赖、TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验保持有效。用户无需本轮单独执行。

## EC-53 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测显式 FP32 Softmax 非主导混合行：真实弱反向竞争、加权贡献占优/强相消选择边界、64/128 等多 key、正负方向、最大有限上游与宽差、次正规数/FTZ、零概率和有效 mask、普通二阶导数。用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages` 与 `TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`，检查真实共享组、分块、BF16、非重入 checkpoint，再随原验收检查 CGC 连续参考、GC/CGC 尺度门、Geometry EMA、双记忆、N+1 完整训练及 AdamW/EMA。当前 Linux CPU 七模块142项（136通过、6 CUDA BF16跳过）不代表目标设备通过。
- 本次参考选择不是对所有混合行的精确求和保证；强相消、不确定或代表上游远离估计的行保留原零参考。原生前向概率舍入、极端归约与梯度累加、不可表示的值、设备 FTZ 及任意极端高阶仍有限。新增两次权重轴归约及 FP32 临时张量的目标设备默认容量反向峰值显存、耗时、checkpoint 重算、实际吞吐及真实数据学习按 EC-16/README §7 统一实测，不承诺加速。
- EC-01 至 EC-52 的全部累计目标环境、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。本轮无需用户逐轮单独验证。

## EC-54 新增 / 继续待验证

1. 目标 Windows/Python 3.11/CUDA BF16：在 RTX 50 系列目标设备复测 GC ε 权重归一化宽差反向、相干混合行有效零权重边、分母大于/小于1、真实不可表示梯度和无效 mask。以 `tests.geometry_convolution` 中两个 EC-54 专项的独立参考及真实 GC 参数/输入梯度为依据，检查 CUDA FP32、BF16 autocast、非重入 checkpoint 及实际 FTZ/舍入行为。现有新增测试用 CPU 张量及 CPU BF16 autocast；目标测试需使用对应 CUDA 张量，而不是将 CPU 专项结果当作 GPU 验收。
2. 对大规模邻域评估新增有限性判断、逐边宽差加权差、半单位商式及其临时张量的 GPU 显存/吞吐影响；实际长序列训练、梯度累加和学习质量尚未测量。不保证任意混合符号归约、上游或下游梯度累加、所有极端高阶梯度均可表示或精确。
3. EC-01 至 EC-53 的全部目标设备、真实数据、依赖及资源待验原样保留。本轮仅执行五项定向和七个相关功能模块的 CPU 回归；无全量 `test_core` 或目标 GPU 验收结论。

## EC-55 新增 / 继续待验证

- 随 P1–P3、`test_core`、README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测 GC 小分母参考选择：D<1、EPS 占优与 EPS/D=0.5 附近、正规/次正规候选 ε 分子、同向及相干混合符号、近抵消边的真实方向、零/弱权重有效边、无效槽、宽差及大上游。使用实际 CUDA 张量复测 `tests.geometry_convolution` 两项 EC-55 定向的独立 FP64 参考、真实 GC 动态权重特征/参数梯度、共享组、chunk、BF16 autocast 和非重入 checkpoint。随后复查真实观测 Encoder、Geometry EMA、完整 N+1 反向及 AdamW/EMA update。当前 Linux CPU 七模块146项（140通过、6 CUDA BF16跳过）不代表目标设备验收。
- 新参考选择仅重排原解析 VJP，不保证任意近根相消、高阶极端值、设备 FTZ、输入/上游/梯度累加量化或真不可表示梯度。新增行级判定和实际 CUDA 默认容量反向显存/耗时、checkpoint 重算、真实数据学习按 EC-16 诊断统一实测，不承诺加速或学习收益。
- EC-01 至 EC-54 所有累计目标设备、真实 TensorBoard、第三方 PLY、实际数据库、学习质量及资源待验完整保留；本轮无需用户单独验证。

## EC-56 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上验证 GC ε 归一化小分母、次正规乘积与多项微小贡献：D<1、EPS占优、有限正负混合/同向上游、有效零/弱权重边、无效 mask、FP32 二进制工作尺度、CUDA 次正规数与 FTZ。以实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products` 及 `TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`，分离归一化 FP32 VJP 与真实 BF16 仿射梯度量化，再统一验证共享组、chunk、非重入 checkpoint、真实 Encoder/Geometry EMA、N+1 监督和 AdamW/EMA 更新。当前 Linux CPU 七模块148项（142通过、6 CUDA BF16跳过）不是目标设备验收。
- 本轮保持原前向及原 EPS 语义，不修复前向权重/消息、上游或后续 BF16 已量化的数值、混合正常量级积的强相消、设备 FTZ、真实不可表示结果或所有极端高阶导数。新增行级判定、稠密备用算术的实际 CUDA 时间、显存、checkpoint 重算及真实学习质量按 EC-16 统一诊断；未测目标 GPU，不宣称加速或学习收益。
- EC-01 至 EC-55 所有目标设备、真实 TensorBoard、第三方 PLY、实际数据库、学习质量和默认容量资源的待验完整保留，本轮不需要用户单独执行。

## EC-57 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 验证共享 `_weighted_message_sum`：实际存储概率/消息、正常和全微小乘积通道、正负及混合符号、有效零权重、无效 mask、非有限传播、FP32 次正规数/FTZ、BF16 投影与回写，训练/推理一致及双线性 VJP。用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`、`TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`、`test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint` 的共享组、分块、真实梯度及非重入 checkpoint，再检查真实 Encoder/Geometry EMA、Structure 连续参考、完整 N+1 监督和 AdamW/EMA update。Linux CPU 相关150项（144通过、6 CUDA BF16跳过）不是目标设备验收。
- 新增每块逐通道最大值、备用乘积与选择临时张量，实际 CUDA 默认容量的训练/推理峰值显存、吞吐、checkpoint 重算及真实学习质量按 EC-16 统一诊断。只解决归一化后的全微小乘积通道，未恢复权重、消息或后续 BF16 量化、设备 FTZ、正常量级混合项任意相消及跨尺度/其他归约，不声称性能收益。
- EC-01 至 EC-56 的全部目标设备、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验继续完整保留。本轮不要求用户逐轮验证。

## EC-58 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上复测 `components.fp32_weighted_sum` 在 GC/CGC 邻边和尺度融合、GC 可选均值融合、观测记忆静态插值和多级融合中的行为：正规/全微小乘积通道、正负实际特征、有效零权重、无效 mask、缺失级、全空行、零距离优先、正常及极端权重、设备 FP32 次正规数/FTZ、BF16 投影及回写。用实际 CUDA 张量复测 `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`、`tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum` 和 `test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint` 的真实梯度、共享组、chunk 和非重入 checkpoint。随后验证整网双记忆、N+1 自主监督及 AdamW/EMA 更新。当前 Linux CPU 七模块153项（147通过、6 CUDA BF16跳过）不是目标设备通过证据。
- 新增逐通道极值与备用乘积计算、临时缓冲和选择；实际 GPU 训练/推理峰值显存、吞吐、checkpoint 重算及真实学习质量随 EC-16 与 README §7 统一实测。静态插值权重只保存 feature VJP 所需权重。未修复前序量化、真实不可表示值、普通量级混合项的任意相消、设备 FTZ 或其他独立归约；不宣称加速。未执行全量 test_core。
- EC-01 至 EC-57 全部目标设备、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验保持有效；用户本轮无需逐项验证。

## EC-59 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上验证共享 `fp32_weighted_sum` 的 weight VJP 通道点积：普通/全微小乘积、正负混合、有效零权重、最大有限上游与零消息、次正规数/FTZ、真实非有限传播、普通高阶导数及实际 BF16 仿射回写。以真实 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp` 和 `TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`，独立 FP64 参考、共享组、GC 无效和空行、连续参考、chunk、非重入 checkpoint；继续按既有入口统一复测实际观测/结构双记忆、N+1 监督及 AdamW/EMA update。当前 Linux CPU 相关155项（149通过、6目标 CUDA BF16跳过）不是目标环境验收。
- 新增每个 item 的极值、逐通道安全放大因子、稠密备用 FP32 乘积与选择缓冲（仅需权重 VJP 时执行）。目标 GPU 默认容量的峰值显存、反向时间/吞吐、checkpoint 重算与真实数据学习效果按 EC-16 诊断集中实测。未修复含正常量级项的强相消、极端溢出、设备 FTZ、前序或后续 BF16 量化、实际不可表示结果或任意极端高阶导数；不宣称加速。
- EC-01 至 EC-58 的全部目标设备、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。未重跑全量 test_core；用户无需本轮逐项验证。

## EC-60 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上验证共享 `fp32_weighted_sum` 权重 VJP 宽范围：实际有限乘积/归约溢出后的正负抵消、真实不可表示梯度、最大有限乘数和零积、有效零权重、实际非有限输入、EC-59 微小乘积、FP32/BF16 dtype、`frexp/ldexp` CUDA 与设备 FTZ。用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp` 和 `TestConvolutions.test_gc_cgc_wide_channel_weight_gradient_checkpoint` 的独立参考、真实动态权重仿射、共享组、chunk、padding/空行及非重入 checkpoint。随后统一验证真实观测/结构双记忆、完整 N+1 反向及 AdamW/EMA update。现有 CPU 定向及七模块157项（151通过、6 CUDA BF16跳过）不是目标平台验收。
- 新增稠密尾数/指数、行极值、逐通道放缩及备用归约（仅权重 VJP 路径，仍在设备端按原 chunk 执行）；目标 GPU 默认容量的反向显存、时间、checkpoint 重算、实际吞吐与真实数据学习按 EC-16 统一诊断。范围保护不修复任意强相消、工作单位中极小残差、普通有限但不准确的点积、BF16 量化、设备 FTZ、真实不可表示或任意极端高阶，不宣称加速。
- EC-01 至 EC-59 全部累计 Windows/CUDA、实际依赖、TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。本轮未重跑全量 test_core，用户无需逐项执行。

## EC-61 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上验证 Geometry EMA 的共享 FP32 通道得分及双分支融合。用实际 CUDA 张量复测 `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`、`test_two_branch_tiny_fusion_keeps_actual_feature` 与扩展的 `test_gate_formula_zero_layers_and_disabled`：正负次正规数、设备 FTZ、原生通道 softmax、普通及微小/宽动态范围权重 VJP、零系数、共享/独立组、mask、零深度、非重入 checkpoint、FP32/BF16 dtype 回写；随后统一复测实际 GC/CGC 分支、观测与结构双记忆、完整 N+1 监督及 AdamW/EMA update。当前新增专项用 CPU 张量，CPU 七模块159项（153通过、6 CUDA BF16跳过）不是目标设备通过证据。
- 共享通道得分以转置视图传入，不显式为各 token 扩展概率；双分支融合增加 stack、系数和共享归约临时张量。实际目标 GPU 默认容量训练/推理峰值、耗时、吞吐与 checkpoint 重算按 EC-16 统一诊断，真实学习质量待实际数据库。未修复独立得分相加、门控仿射、补数和其他梯度累加的任意极端误差、设备 FTZ、真实不可表示值或已量化信息，不承诺加速。
- EC-01 至 EC-60 的全部目标设备、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源继续累计。用户无需本轮单独验证。

## EC-62 新增 / 继续待验证

- 随 P1–P3、`test_core` 与 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上使用实际 CUDA 张量复测 `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`、`TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient` 及既有 Softmax 普通/混合/宽差 VJP：单/双强项、正负次正规数、设备 FTZ、FP32 几何坐标梯度、实际 BF16 动态权重仿射回写、共享组、chunk、非重入 checkpoint、零概率及全空 mask。随后统一复测真实观测/结构双记忆、完整 N+1 监督及 AdamW/EMA update。新增专项在本环境为 CPU 实际张量；七模块161项（155通过、6 CUDA BF16跳过）不能当作目标设备验收。
- 评估全微小加权差行的极值判断、二进制工作单位、稠密备用 VJP 对目标设备默认容量反向时间、峰值显存、吞吐及 checkpoint 重算的影响；真实数据及学习质量按 EC-16 统一诊断。不保证任意强相消、普通点积溢出、真实不可表示梯度、前序量化或硬件 FTZ，不宣称性能改善。
- EC-01 至 EC-61 全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。本轮未重跑全量 test_core，用户无需逐项执行。

## EC-63 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 使用实际 CUDA 张量统一复测 `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token` 和 `test_mlp_ca_std_near_mean_gradient_checkpoint` 及既有池化/CA 专项；检查真实 FP32/BF16 特征、非重入 checkpoint、普通二阶梯度、极端量级、设备次正规数/FTZ、padding、零方差与全空样本。当前 CPU 相关七模块 163 项（157 通过、6 CUDA BF16 跳过，0 失败、0 错误），不作为目标设备验收。
- 实测可选 MLP CA 的逐特征平移判定新增布尔工作张量、归约耗时、峰值显存及 checkpoint 重算影响。ECA 默认路径没有此新增判断。原 FP32 均值求和仍有普通舍入和强相消边界；不将本轮局部精度修复外推为所有排列或真实学习质量改善。
- EC-01 至 EC-62 全部累计目标设备、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量与默认容量资源待验完整保留。未重跑全量 test_core；用户本轮无需单独验证。

## EC-64 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上用真实 CUDA 张量复测 `tests.set_supervision.TestPlateSetMath.test_weighted_thickness_range_protection_real_hungarian` 和 `test_weighted_thickness_zero_nonfinite_and_higher_derivatives`：FP32 次正规数、FTZ、frexp/ldexp、正常与极端归一化比值、二次代价和最终权重、正负实际厚度 VJP、零差、真不可表示结果、CPU Hungarian 矩阵传输、FP32/BF16 autocast、匹配 pair_chunk 及非重入 checkpoint；随后统一实测真实 N+1 训练、AdamW/EMA 和固定评价。当前 CPU 相关七模块 165 项（159 通过、6 CUDA BF16 跳过，0 失败、0 错误），24.496s，退出 0，不作为目标设备验收。
- 新增备用 FP32 尾数/整数指数与选择张量在原 pair_chunk 内工作，不添加主机同步、FP64 网络路径或额外匹配。本轮不恢复输入、厚度差、后续总损失/梯度累加已经量化的信息，不保证任意极端高阶导数或设备 FTZ。实际匹配/反向耗时、峰值显存、真实数据库学习质量随 EC-16/README §7 集中实测，不宣称加速。
- EC-01 至 EC-63 全部累计 Windows/CUDA、实际依赖、TensorBoard、第三方 PLY、真实数据库、学习质量与默认容量资源待验保留。本轮不要求用户逐项执行验证。

## EC-65 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 使用实际 CUDA 张量复测 `tests.set_supervision.TestPlateSetMath.test_wide_corner_distance_preserves_real_hungarian_and_vjp` 和 `test_wide_corner_distance_selection_nonfinite_and_higher_derivatives`：有限超范围 3D 范数、beta 大小、普通及宽 D4 候选、实际有限/真不可表示代价、原坐标极小方向、FTZ、大正负上游、FP32/BF16 autocast、pair_chunk、非重入 checkpoint、CPU Hungarian 与实际 N+1 训练、AdamW/EMA 更新。当前 CPU 八模块186项（180通过、6 CUDA BF16跳过，0失败、0错误）不作为目标设备验收。
- 新增单位标记、候选共同半单位与恢复操作，保持单次缩放范数和单次四角归约及原 pair_chunk；实际匹配/反向峰值显存、耗时、checkpoint 重算和真实数据库学习按 EC-16/README §7 集中实测。本轮不恢复中心差、角点偏移差或合成差向量中已溢出/舍入的信息，不保证实际不可表示值、设备 FTZ、任意极端高阶导数或性能收益。
- EC-01 至 EC-64 全部累计 Windows/CUDA、实际依赖、TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留；未重跑全量 test_core，用户本轮无需单独验证。

## EC-66 新增 / 继续待验证

- 随 P1–P3、`test_core` 和 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上使用实际 CUDA 张量复测 `tests.set_supervision.TestPlateSetMath.test_corner_cancellation_preserves_real_hungarian_and_vjp` 和 `test_corner_cancellation_low_tail_and_higher_derivatives`：有限异号近抵消、单/双减法低位、余量和尾数、真零差、正负实际梯度、默认及小 beta、FP32/BF16 autocast、设备舍入/次正规数/FTZ、真实 D4/Hungarian、pair_chunk、非重入 checkpoint、中心/尺寸/旋转梯度及正常二阶导数；随后统一实测实际 N+1、AdamW/EMA 及固定评价。当前 CPU 三模块 63 项（61通过、2目标 CUDA BF16跳过，0失败、0错误）不代表目标设备验收。
- 评估新增每块 4×4 三维角点差的 FP32 余量、有限性/近抵消条件及临时张量对实际匹配、反向时间/峰值、checkpoint 重算和真实数据库学习的影响。保持原 pair_chunk、模型和配置。仅补偿已有有限中心/偏移差的选定近抵消区域，不恢复已经溢出或量化的角点/梯度、不保证任意强相消和设备 FTZ，不宣称加速或学习收益。
- EC-01 至 EC-65 的全部目标设备、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。未重跑全量 test_core，本轮无需用户逐项验证。

## EC-67 新增 / 继续待验证

- 随 P1–P3、`test_core` 和 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上以真实 CUDA 张量复测 `tests.set_supervision.TestPlateSetMath.test_d4_nonzero_cost_is_invariant_under_cyclic_reindexing` 与 `test_d4_invariant_matching_and_vjp_in_ordinary_and_half_units`：普通归一化非零代价、八种预测及参考 D4 表示、实际径向项重新编号与构造舍入的区分、宽范数半单位、真非有限和零差、次正规数/FTZ、正负中心/尺寸 VJP、FP32/BF16 autocast、pair_chunk、非重入 checkpoint、真实 CPU Hungarian 与完整 N+1 监督/AdamW/EMA 更新。当前 Linux CPU 三模块65项（63通过、2目标 CUDA BF16跳过，0失败、0错误）不是目标设备验收；新增测试 CPU 张量及 CPU autocast 不可直接当作 CUDA 证据。
- 按 EC-16/README §7 实测对角配对显式加法、净均值尺度恢复的实际 GPU 匹配时间、峰值显存、checkpoint 重算与真实数据库学习质量。该修复针对相同实际有限径向项的 D4 重排，不保证不同旋转/角点构造或并列梯度选择逐位一致、实际不可表示值、设备 FTZ、任意强相消或所有排列正确舍入；不宣称加速或学习收益。
- EC-01 至 EC-66 所有累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。未重跑全量 test_core，用户本轮无需逐项验证。

## EC-68 新增 / 继续待验证

- 随 P3、P5、`test_core` 和 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上，以实际 CUDA 参数及浮点/整数 buffer 复测 `tests.training_engine.TestOptimization.test_weight_ema_constant_state_and_convex_blend` 和 `test_real_default_decay_frozen_then_unfrozen_ema` 的等值保持、默认及近端点系数、宽异号、次正规/FTZ、调度、冻结/解冻、真实 CUDA FP32/BF16 AdamW/EMA 更新及独立 checkpoint 读回；原新增测试实际使用 CPU，不直接作为 CUDA 证据。当前相关五模块44项（41通过、2 CUDA BF16与1 TensorBoard跳过、0失败、0错误）。
- 按 EC-16/README §7 实测单参数两路图外临时张量及新增条件对实际默认容量 GPU/CPU shadow 的 EMA 峰值资源、耗时、kernel 启动和真实学习的影响；不宣称加速或学习收益，不保证异号任意强相消、极小 decay 标量量化、符号零位模式和设备 FTZ。
- EC-01 至 EC-67 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留；未重跑全量 test_core，本轮无需用户逐项验证。

## EC-69 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 使用真实 CUDA FP32 参数、实际宽有限梯度、真实 AdamW 状态，复测 `tests.training_engine.TestOptimization.test_wide_finite_global_gradient_clipping`、`test_wide_gradient_failure_preserves_existing_adamw_state` 的同等 CUDA 案例：可表示宽范数、范数超 FP32、正负、真实 Inf/NaN 混合梯度、实际累积样本除法及裁剪系数、冻结参数、FP32 状态、更新/EMA 计数。随后随 P3/P5 统一复测真实 N+1 FP32/BF16 训练和 checkpoint 往返；当前新专项为 CPU，不代表目标 CUDA 验收。
- 安装目标 TensorBoard 后执行 `tests.training_cli.TestTrainingCLI.test_actual_tensorboard_event_readback`；读取真实 `train/grad_norm` tensor scalar（float64）与 JSONL/CSV 对照，确认超 FP32 范数仍有限，TensorBoard scalar 插件显示正常。`test_wide_finite_gradient_update_and_durable_logs` 已实际 CPU 训练、AdamW/EMA、固定评价及 last 保存，TensorBoard 为记录接口替身，不是实际事件读回。本轮相关三模块 31 项（29通过、1 CUDA BF16 与1 TensorBoard 跳过，0失败、0错误）。
- 依 EC-16/README §7 实测正常路径原生两个组成操作和 Inf 范数备用路径的同步、GPU FP64 逐参数临时缓冲、峰值资源与耗时；正常原生范数有限时不分配 float64 梯度副本。仍不恢复样本 backward/FP32 累积中已出现的非有限梯度，不改变正常原生范数舍入及极小范数下溢，不承诺实际数据学习或资源收益。
- EC-01 至 EC-68 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留；未重跑全量 test_core，用户本轮无需单独验证。

## EC-70 新增 / 继续待验证

- 随 P1–P3/P5、`test_core` 与 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上使用实际 CUDA FP32 旋转、尺寸和板件，复测 `tests.foundation_geometry.TestPlateGeometry.test_rotated_corner_cancellation_and_bilinear_vjp` 与 `tests.set_supervision.TestPlateSetMath.test_rotated_corner_residual_in_real_d4_matching_and_gradient` 的同等 CUDA 案例：普通近抵消、真零/非有限、八种等价表示、正负大小尺度、TwoProduct 乘积余量、设备 `frexp`/`ldexp`、次正规数/FTZ、真实 D4/Hungarian 与配对 VJP、FP32/BF16 autocast、pair_chunk、非重入 checkpoint；随后统一实测 HistoryEncoder、完整 N+1、AdamW/EMA 及固定评价。当前新增测试为实际 CPU；四模块90项（87通过、3目标 CUDA BF16跳过，0失败、0错误）不代替目标验收。
- 按 EC-16/README §7 实测每板三轴对角线工作张量、拆分尾数和指数算子的 GPU kernel 启动、HistoryEncoder 每步成本、匹配及反向峰值/耗时、checkpoint 重算及真实数据库学习。保持原配置、pair_chunk 和模型规模。该修复仅涉及选定有限正常乘积的近抵消，不恢复已量化输入、先前半尺寸下溢、普通非抵消角点舍入造成的全部微小角点差或任意强相消梯度；不宣称加速或学习收益。
- EC-01 至 EC-69 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留。未重跑全量 test_core，本轮无需用户逐项验证。

## EC-71 新增 / 继续待验证

- 随 P1–P3/P5、`test_core` 与 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上使用实际 CUDA FP32 raw 6D、单位轴及板件，复测 `tests.foundation_geometry.TestPlateGeometry.test_rotation_cross_retains_near_collinear_fallback` 和 `test_rotation_cross_vjp_and_near_collinear_corners_checkpoint` 的同等 CUDA 案例：基于实际存储 FP32 单位轴的独立 FP64 叉积参考、双向错误退化回退、严格阈值附近 vector_norm 舍入、正负/宽小上游、真实零与非有限、TwoProduct 与设备 frexp/ldexp、次正规数/FTZ、BF16 autocast、非重入 checkpoint、普通高阶导数；随后统一实测实际 HistoryEncoder、完整 N+1、D4/Hungarian、AdamW/EMA、固定评价与生成。当前新增定向为 CPU 实际张量，四模块 92 项（89 通过、3 CUDA BF16 跳过，0 失败、0 错误）不能作为目标设备验收。
- 依 EC-16/README §7 实测每次旋转叉积及 VJP 新增的三组两乘积工作张量、稠密尾数/指数操作及 kernel 启动成本，尤其默认容量 Decoder 逐步执行、整体训练峰值与耗时、checkpoint 重算及真实数据库学习。保持原模型结构、几何、配置、监督和状态。只补偿已经存储的有限正常近抵消乘积，不恢复 raw 或前序单位化的舍入/下溢，不保证向量范数阈值处任意设备逐位一致、设备 FTZ、任意强相消/极端梯度或学习与性能收益。
- EC-01 至 EC-70 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量和默认容量资源待验完整保留。本轮未重跑全量 test_core，用户无需逐项验证。

## EC-72 新增 / 继续待验证

- 随 P1–P3/P5、`test_core` 与 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 使用实际 CUDA FP32 raw 6D 和上游梯度复测 `tests.foundation_geometry.TestPlateGeometry.test_rotation_unitize_near_radial_determinants`、`test_rotation_unitize_near_radial_history_corner_checkpoint` 的同等 CUDA 案例：近径向真实非零切向、公共尾数/指数、宽物理乘积、次正规数/FTZ、真径向零及非有限、FP32/BF16 autocast、非重入 checkpoint、普通一阶及混合二阶导数；随后统一实测真实 HistoryEncoder、N+1、D4/Hungarian、AdamW/EMA、固定评价与生成。当前新增测试使用 CPU 实际张量；四模块94项（91通过、3 CUDA BF16跳过，0失败、0错误）不是目标 CUDA 验收。
- 按 EC-16/README §7 实测四处安全单位化的 VJP 额外三维/两邻项尾数工作张量、指数运算及 kernel 启动对默认容量训练、反向峰值/耗时、checkpoint 重算和真实数据库学习的影响。只补偿有限近抵消尾数行列式，不保证后续任意强相消、真实不可表示结果、前序量化、设备 FTZ 或极端高阶导数。无前向几何、网络状态及监督语义改变，不宣称加速或学习收益。
- EC-01 至 EC-71 的全部目标 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据学习及默认容量资源待验完整保留；未重跑全量 test_core，用户本轮无需逐项验证。

## EC-73 新增 / 继续待验证

- 随 P1–P3/P5、`test_core` 与 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 上以实际 CUDA 张量复测 `tests.incremental_decoder.TestDecoderMath.test_history_relation_near_plane_and_orthogonal_projections` 和 `test_history_projection_vjp_in_actual_incremental_relation_bias` 的同等 CUDA 案例：普通近共面/近正交、实际 FP32 法向和中心差、三项有符号投影、真零与非有限、D4 法向翻转、三乘积的共同单位/TwoProduct/TwoSum、次正规数/FTZ、实际中心与旋转 VJP、BF16 autocast、非重入 checkpoint、真实 N+1、AdamW/EMA、固定评价与生成。当前新增定向使用 CPU，四模块96项（93通过、3目标 CUDA BF16跳过、0失败、0错误）不替代目标验收。
- 按 EC-16/README §7 实测每新增历史位置一次批量三项投影的额外 `[B,t,3,3]` 工作形状、尾数/加法余量、掩码和指数运算的 GPU kernel 启动、长历史训练及生成时间、反向与 checkpoint 峰值资源和真实数据库学习。仅补偿有限正常近抵消且指数对齐范围安全的乘积，未改变模型结构、配置和监督；不恢复先前中心差/法向量化、极端尺度不安全的乘积或设备 FTZ，不宣称加速或学习收益。
- EC-01 至 EC-72 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据学习及默认容量资源待验完整保留；未重跑全量 test_core，本轮用户无需分散验证。

## EC-74 新增 / 继续待验证

- 随 P0–P3/P5、`test_core` 和 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 复测 `tests.foundation_data.TestSampling.test_near_grid_center_distance_ordering`（CUDA 可用时包含实际 CUDA 输入）和 `test_refined_grid_candidates_across_sampling_adapters` 的同等 GPU 层级案例：原 FP32 网格/中心、近距伪并列与非并列排序反向、中心差低位、真正等距与独立重复记录、共同二进制单位、TwoProduct/TwoSum、frexp/ldexp、稳定 argsort/scatter_reduce、跨补偿块、随机抽取/补足、实际 BF16 autocast、设备次正规数/FTZ、源索引及 padding。随后统一实测真实 Stem/Encoder、双记忆、完整 N+1 训练、评价及独立生成。当前 Linux CPU 相关三模块57项（55通过、2目标 CUDA BF16跳过，0失败、0错误），不是目标验收。
- 按 EC-16/README §7 实测每次超容量采样新增的全点布尔候选/按组计数、近候选压缩与两字键缓冲、最大位移归约和分块尾数工作张量，对真实超大扫描 CPU 内存/耗时、目标 GPU 层级锚点和细/粗记忆采样 kernel 启动、默认容量训练与推理峰值资源的影响。采用固定65536候选临时块，原真实点、容量、随机源和参数保持；不保证任意极端指数差、不可表示距离、网格键本身舍入或 FTZ 的精确排序，不宣称加速或学习收益。
- EC-01 至 EC-73 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库、学习质量及默认容量资源待验完整保留；未重跑全量 test_core，用户本轮无需分散验证。

## EC-75 新增 / 继续待验证

- 随 P0–P3/P5、`test_core` 及 README §7 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 运行 `tests.geometry_convolution.TestNeighborhood.test_near_coincident_knn_before_topk_and_radius` 与 `tests.dual_memory.TestObservationMemory.test_near_coincident_interpolation_selects_correct_feature_and_gradient` 的真实 CUDA 分支，覆盖普通归一化近重合与极小正距离、direct/mm/auto、highest/high/medium matmul、auto 查询块阈值与尾块、实际 BF16 autocast、近候选覆盖、真正并列与独立重复记录、padding/全空、原非有限错误、最大 K 前缀/半径/统计、实际插值特征及梯度、设备次正规数/FTZ。当前 Linux CPU 相关三模块 106 项（103通过、3目标 CUDA BF16跳过，0失败、0错误），不是目标设备验收。
- 按 EC-16/README §7 实测 direct 几何对预检同步，mm/auto 的近候选带、全距离矩阵布尔筛选及一维候选索引压缩、每块 65536 对坐标/范数工作张量和 kernel 启动；包含大量近重合/重复坐标的真实层级、默认容量 GC 与双记忆、训练/推理时间与峰值资源。保留原 cdist 模式和 topk，不保证任意后端近零候选带完全覆盖或任意非零近等距离精确排序，不恢复已量化坐标或设备 FTZ，不宣称加速或学习收益。
- EC-01 至 EC-74 的全部累计 Windows/CUDA、实际依赖、真实 TensorBoard、第三方 PLY、真实数据库学习及默认容量资源待验完整保留；未重跑全量 test_core，用户本轮无需逐项验证。

## EC-76 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50，随 P0–P5 及 README §7 实测 `tests.geometry_convolution.TestNeighborhood.test_wide_finite_knn_recovers_before_topk_and_gc`、`tests.dual_memory.TestObservationMemory.test_wide_finite_interpolation_weights_and_feature_vjp`、更新后的 `test_knn_numeric_failure_not_padding`。覆盖 direct/mm/auto（包括实际查询块/尾块跨过25）、highest/high/medium matmul、普通路径保持、CUDA BF16 autocast 下 FP32 几何、设备 FTZ、宽坐标及近上限真实可表示距离、真正不可表示/非有限仍报错、有效/无效源、半径/RMS/统计和实际 GC/跨级特征与反向。当前 Linux CPU 相关三个模块 108 项（105 通过、3 目标 CUDA BF16 跳过，0 失败、0 错误），不是目标环境验收。
- 按 EC-16/README §7 实测 direct 宽坐标预检、mm/auto 与触发 direct 非有限候选筛选及一维索引压缩、最多65536对坐标/范数临时工作块；密集宽候选的索引总量、设备同步、峰值及时间。不得将本次特殊宽输入的成功外推到所有采样网格/半径/特征可表示范围，不承诺任意近等距精确排序或学习/性能收益。局部协方差公式本轮未改。
- EC-01 至 EC-75 全部既有 Windows/CUDA、实际 TensorBoard、第三方 PLY、真实数据库学习、默认容量资源等待验保留。未运行全量 test_core，本轮不要求用户分散验证。

## EC-77 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50，随 P0–P5、test_core 及 README §7 实测 `tests.geometry_convolution.TestNeighborhood.test_local_covariance_retains_thin_axis_variance` 与 `test_local_covariance_independent_of_feature_matmul_precision` 的实际 CUDA 分支。覆盖普通薄轴和恒定轴、真实近共面点集、有效邻边的两次中心化、六独立矩与 FP32 eigvalsh、highest/high/medium 的实际后端精度（含 TF32）、BF16 autocast、不同 chunk、padding/全空、真实 GC/Encoder/双记忆及特征与参数反向。当前 Linux CPU 相关三模块110项（107通过、3 CUDA BF16跳过，0失败、0错误），不是目标环境验收。
- 按 EC-16/README §7 实测静态几何残余再中心化、显式六矩归约的 kernel 启动、正常默认 K、可选 eigvalsh、默认容量 CPU/GPU 编码和整网训练/推理峰值/耗时；随后统一测实际数据库学习。无边级3×3全量矩阵，不恢复已量化的相对坐标或任意强相消/FTZ，不保证严格非负最小特征值、逐位一致、加速或学习收益。
- EC-01 至 EC-76 的所有累计 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据库学习及默认容量资源待验完整保留；未重跑全量 test_core，本轮无需单独验证。

## EC-78 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 随 P0–P5、test_core、README §7 运行 `tests.geometry_convolution.TestNeighborhood.test_positive_rounded_knn_ties_at_cutoff_and_inside_prefix` 与 `tests.dual_memory.TestObservationMemory.test_positive_rounded_tie_interpolation_uses_true_neighbors` 的实际 CUDA 分支。重点覆盖 ordinary direct/mm/auto（查询及源容量跨过25的实际块）、最高/高/中 matmul 精度、正有限舍入伪并列的内部前缀和 K 截止、组内公共单位、减法/平方低位、真实并列和重复记录、稳定排序、分块、BF16 autocast、padding/全空、FTZ，实测真实 GC/Encoder/双记忆与特征/参数反向。当前 Linux CPU 直接相关三个模块112项（109通过、3 CUDA BF16跳过，0失败、0错误）不代替目标环境验收；实际不同 matmul 精度下 tie 分布/结果仍待验。
- 按 EC-16/README §7 实测每查询块末组稠密 bool 比较和 scatter、动态非零候选索引压缩（可能同步）、每组两字补偿键、全候选稳定排序、正常默认 K 与密集真并列/重复扫描、默认容量训练/推理峰值和耗时。候选坐标与补偿临时块最多65536对，候选索引/键及排序总量不以65536为上限。只细化现有距离完全相等的正有限组，不保证原距离不同的错误排序、极限指数差、已经量化坐标、FTZ 或任意精确排序；不承诺加速或学习收益。
- EC-01 至 EC-77 所有既有 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据库学习、默认容量资源等累计待验完整保留。未运行全量 test_core，本轮无需用户分散验证。

## EC-79 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 随 P0–P5、test_core、README §7 运行 `tests.geometry_convolution.TestNeighborhood.test_close_unequal_knn_order_and_physical_radius` 和 `tests.dual_memory.TestObservationMemory.test_close_unequal_knn_interpolation_routes_actual_feature` 的实际 CUDA 分支。重点覆盖 direct/mm/实际 auto MM 与 direct 尾块、highest/high/medium、TF32/BF16 下候选带覆盖、原距离不同的反序与原同值精化、K 截止与内部前缀、共同二进制单位、两字平方/sqrt 余量、设备次正规数/FTZ、原真实非有限、mask、实际半径、GC/Encoder/双记忆及特征参数反向。当前 Linux CPU 三模块114项（111通过、3 CUDA BF16跳过、0失败、0错误）不是目标环境验收。
- 按 EC-16/README §7 测量普通窄带、实际 MM 幅值候选带、密集近距离/重复点、动态索引和分组、每块最多65536对坐标及尾数/范数临时工作、条件第二次 topk、稳定排序、GPU 同步/峰值/时间及真实默认容量训练和推理。候选带不是任意后端误差保证，候选总量不限于单个补偿块；不保证带外错误、设备 FTZ、已量化坐标或任意 sqrt 逐位精确，不宣称性能或学习收益。
- EC-01 至 EC-78 的全部既有 Windows/CUDA、真实 TensorBoard、第三方 PLY、真实数据库学习和默认容量资源等累计待验完整保留。未运行全量 test_core，本轮无需用户分散验证。

## EC-80 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50，随 P0–P5、test_core、README §7 实测 `tests.geometry_convolution.TestNeighborhood.test_rounded_tie_restores_physical_radius_and_raw_edges` 与 `tests.dual_memory.TestObservationMemory.test_rounded_tie_interpolation_reuses_restored_physical_distance`。覆盖真实归一化坐标、direct/mm/实际 auto MM、同值/混合候选、最终源索引的恢复标识、真实半径/GC 排除边 VJP、RMS/描述及跨级权重与特征 VJP、BF16 autocast、候选/query/message 分块、真同值/重复记录、无效和全空 mask。当前 Linux CPU 116项（113通过、3 CUDA BF16跳过，0失败、0错误）不是目标验收。
- 按 EC-16/README §7 在 highest/high/medium、目标 CUDA 实际 matmul 精度与 FTZ 环境中实测原候选带覆盖、不同舍入值和同值组恢复、条件第二次 topk、全组选中身份的布尔标识；每查询块仅候选存在时新增一份稠密 bool 临时标识，持久新增 [B,Q,K] bool 选中边标识；补偿及范数临时块最多65536对，候选索引总量不限于块大小。测量真实默认容量的显存、时间、密集同值候选以及完整训练/推理；不保证带外排序或任意极端舍入精确、已量化坐标恢复或性能/学习收益。
- 原 EC-01 至 EC-79 的所有 Windows/CUDA、真实 TensorBoard/PLY、实际数据库、学习质量及资源待验原样保留。本轮不要求用户单独验证；未重跑全量 test_core。

## EC-81 新增 / 继续待验证

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 随最终 `test_core` 运行 `tests.geometry_convolution.TestNeighborhood.test_binary_unit_covariance_preserves_predivision_thin_variation` 与 `test_binary_unit_covariance_real_gc_cross_axis_signal`，覆盖实际 CUDA FP32/BF16、二进制尺度生成及除法、EPS floor、宽有限坐标、薄轴/跨轴变化、恒定轴、分块、padding/全空、真实 GC 统计分支及梯度。Linux CPU 三模块 118 项（115 通过、3 CUDA BF16 跳过、0 失败、0 错误）不代替目标验收。
- 依原 EC-16/README §7 测量新增尺度与恢复操作在默认容量下的真实时间、临时显存、实际薄板几何与数据学习。当前方案不保证任意抵消精度、FTZ/次正规数或恢复输入及相对坐标计算已丢失的信息。
- EC-01 至 EC-80 全部累计事项原样保留；本轮未重跑全量 test_core，无需用户分散验证。

## EC-82 新增 / 继续待验证

- 随 P0–P5、最终 `test_core` 及 README §7，在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 实测 `tests.geometry_convolution.TestNeighborhood.test_cross_covariance_compensates_cancelling_products_and_residual_mean` 和 `test_cross_covariance_signal_reaches_real_gc_statistics_branch`。覆盖真实 CUDA FP32/BF16、近抵消正负跨轴总体矩、有限正常产品、TwoSum/TwoProduct、设备 frexp/ldexp、FTZ、对称/常量轴/无效与全空邻域、候选/message 分块、实际 GC 统计 MLP 与参数/特征 VJP。Linux CPU 三模块 120 项（117 通过、3 CUDA BF16 跳过、0 失败、0 错误）不代替目标验收。
- 依 EC-16/README §7 实测三组绝对乘积归约、候选行压缩可能引发的设备同步、按最多 65536 邻边（至少一整行）分块的补偿工作张量、工作坐标延长存活的实际峰值、时间及真实几何/学习。该修复只针对有限近抵消候选；不保证任意强抵消、带外误差、次正规数/FTZ 或先前坐标差已经丢失的信息可恢复，不宣称性能或学习收益。
- EC-01 至 EC-81 全部累计待验保留；未重跑全量 test_core，本轮无需用户分散验证。

## EC-83 新增 / 继续待验证

- 目标 Windows/Python 3.11/PyTorch CUDA BF16 环境，随原 P0–P5、最终 `test_core` 及 README §7 运行 `tests.geometry_convolution.TestNeighborhood.test_gc_mean_cancellation_keeps_stored_signed_residual` 与 `test_gc_mean_cancellation_reaches_real_statistics_mlp_and_vjp` 的实际 CUDA 分支。验证不同设备的 FP32 加法规约、frexp/ldexp、TwoSum 正负小残差与候选阈值、次正规数/FTZ、真实含自邻居 KNN、GC 统计 MLP 前向和梯度、BF16、mask/空邻域、query/message chunk。当前 Linux CPU 122项（119通过、3 CUDA BF16跳过）不替代目标环境验收。
- 按 EC-16/README §7 观察普通/高抵消邻域的额外绝对值归约、非零候选压缩（可能引发 CUDA 同步）和有界两字临时张量在默认容量训练/推理的显存、时间、设备利用率。近抵消选取带并非任意输入长度或设备的严格误差界，不承诺完全消除数值问题、性能提高或真实数据学习收益；原数据量化已丢失的信号不可恢复。
- EC-01 至 EC-82 原全部累积待验、未验证的 TensorBoard/PLY、真实数据学习、目标 GPU/Windows 验收和默认容量资源问题继续保留。本轮没有要求用户单独分散验证；全量 `test_core` 尚未在当前环境重跑。

## EC-84 新增 / 继续待验证

- 目标 Windows/Python 3.11/PyTorch CUDA BF16 环境随原 P0–P5、最终 test_core 与 README §7 实测 `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`、`tests.geometry_convolution.TestConvolutions.test_gc_cgc_signed_message_residual_reaches_output_and_vjp`、`tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual` 的实际 CUDA 分支。覆盖 TwoSum/TwoProduct、frexp/ldexp、有限普通正负抵消、奇数项、转置/分组、真零、零权重、真实非有限、宽指数差回退、FTZ、BF16、非重入 checkpoint、双线性 VJP、真实 GC/CGC 和插值、mask 与 query/message chunk。当前 Linux CPU 三模块125项（122通过、3目标 CUDA BF16跳过）与既有小容量实际完整工作流1项通过，不替代目标验收。
- 依 EC-16/README §7 观察额外绝对值归约、候选通道压缩及可能的设备同步、最多65536项（至少一整通道）的双字工作张量与候选索引总量，实测默认容量训练/推理显存、时间、设备利用率及真实数据库学习。正常路径、全微小路径及原权重 VJP 保持；有限候选带和76指数差非任意强抵消、次正规数/FTZ或带外误差的完整保证，不宣称性能提高或学习收益。
- EC-01 至 EC-83 原累计待验、实际 Windows/CUDA、TensorBoard、PLY、真实数据库学习与默认容量资源全部保留。未重跑全量 test_core，本轮无需用户分散验证。

## EC-85 新增 / 继续待验证

- 目标 Windows/Python 3.11/PyTorch CUDA BF16 环境随原 P0–P5、最终 `test_core` 与 README §7 运行 `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp` 和 `tests.geometry_convolution.TestConvolutions.test_gc_cgc_cancelling_channel_vjp_reaches_learned_edge_weights` 的真实 CUDA 分支。覆盖有限近抵消通道点积、TwoProduct/TwoSum、frexp/ldexp、正负/奇数项/真零/零权重、超指数跨度回退、真实非有限、FTZ、BF16、实际 GC/CGC 动态边权 MLP 与源特征梯度、padding、候选/message chunk、非重入 checkpoint 及混合二阶导数。当前 Linux CPU 127项（124通过、3目标 CUDA BF16跳过）和小容量真实完整工作流1项通过不是目标设备验收。
- 按 EC-16/README §7 实测普通反向新增绝对和归约、动态候选压缩可能引起的设备同步、最多65536项（至少完整一通道点积）的补偿工作张量、候选总量及高阶图资源，观察默认容量训练耗时/峰值显存、真实数据学习。该修复不扩展全微小和宽范围点积原处理边界；有限候选带与76指数差限制不是任意强抵消/任意归约长度/设备 FTZ 的正确舍入保证。无性能或学习收益承诺。
- EC-01 至 EC-84 原累计待验、实际 Windows/CUDA、TensorBoard、第三方 PLY、真实数据库学习及默认容量资源全部保留。未重跑全量 test_core，本轮无需用户分散验证。

## EC-86 新增 / 继续待验证

- 目标 Windows/Python 3.11/PyTorch CUDA BF16 环境随原 P0–P5、最终 test_core 与 README §7 执行 `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`、`test_channel_attention_retains_cancelling_mean_in_learned_gate`、`tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail` 和 `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection` 的实际 CUDA 分支。覆盖二进制工作单位、TwoSum、frexp/ldexp、真零、非有限、次正规数/FTZ、近抵消符号、D4 顺序、padding/全空、实际 ECA/MLP CA、GC、HistoryEncoder、Geometry EMA 的整网训练和增量生成、BF16、checkpoint 与高阶反向。当前 Linux CPU 功能结果不是目标设备验收。
- 按 EC-16/README §7 测量额外绝对和归约、动态候选压缩可能引发的同步、最多65536项（至少完整一行）的两字工作张量、总体标准差原始/平移后的两个均值候选处理、全部候选索引总量及默认容量训练/推理时间、显存、真实数据库学习。有限绝对和候选和100指数差保护不是任意长度、任意强相消的精确舍入保证；不能恢复输入量化、前序工作单位转换已丢失信息或设备 FTZ。无性能或学习收益承诺。
- EC-01 至 EC-85 全部累计待验原样保留；未重跑全量 test_core，本轮无需用户分散验证。

## EC-87 新增 / 继续待验证

- 目标 Windows/Python 3.11/PyTorch CUDA BF16 环境随原 P0–P5、最终 test_core、README §7 运行 `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails` 和 `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight` 的实际 CUDA 分支。覆盖实际 native FP32 概率、中心选择、TwoSum 减法低字、TwoProduct/成对归约、正负近抵消、非末轴/1D、mask/全空、跨度回退、FTZ、BF16、checkpoint、高阶反向、真实 CGC 动态权重参数及源/参考梯度，并核对 GC/CGC 多尺度、Geometry EMA 和观测融合整网消费。当前 Linux CPU 相关156项（152通过、4目标 CUDA BF16跳过）不是目标环境验收。
- 依 EC-16/README §7 实测新增绝对和归约、宽差判定、动态索引可能设备同步、每块最多65536个双字乘积项（至少完整一行）及全部候选索引/高阶图资源，观察实际默认容量训练和推理时间、峰值显存、设备利用率及真实数据库学习。有限候选带/76指数差非任意强相消或任意归约长度的正确舍入保证；原全微小/宽差、输入量化/原生概率/设备 FTZ 的边界保持，无性能或学习收益承诺。
- EC-01 至 EC-86 全部既有累计待验完整保留。未重跑全量 test_core，本轮无需用户分散验证。

## EC-88 · Softmax 最终中心化残差的追加待验

- 在目标 Windows/Python 3.11/CUDA BF16 上执行 `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`、`tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`，确认实际 FP32/BF16、非末轴、mask/全空、原生概率、真零、真实非有限、跨度回退、checkpoint 与高阶导数，以及真实 CGC 参数/连续参考梯度。
- 在默认容量实测逐通道候选带、行级非零压缩/同步、双字乘积及残差工作块（最多 65536 个双字乘积项，至少完整一行）的触发分布、显存和耗时；确认次正规数/FTZ 与指数边界。该补偿并非任意跨度或相消精确性保证；不承诺加速或学习收益。
- 当前 Linux CPU 五模块 158 项（154 通过、4 CUDA BF16 跳过）、既有小容量工作流 1 项通过。短训练模型固定评价与独立推理仍 timeout，不作为正常 EOS 或学习质量验收。全量 test_core、实际 Windows/CUDA、默认容量及真实数据学习随原 EC-01 至 EC-87 累计事项统一实测。

## EC-89 · GC 含 EPS 权重归一化近抵消 VJP 补偿的追加待验

- 在目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 随 P0–P5、最终 test_core 与 README §7 执行 `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon` 和 `tests.geometry_convolution.TestConvolutions.test_gc_cancelling_neighbor_vjp_reaches_learned_weight` 的真实 CUDA 分支。确认正常有限候选、真零/零权重、原始权重的高低字乘积、EPS 低字、相等/相邻上游、跨度回退与次正规数/FTZ、FP32/BF16、分块、真实 GC 参数/源特征梯度、mask/空行、checkpoint 和高阶反向。当前 Linux CPU 五模块 160 项（156 通过、4 CUDA BF16 跳过）与小容量工作流 1 项通过不是目标环境验收。
- 依 EC-16/README §7 观察新增绝对贡献尺度和候选行检查、动态索引可能同步、每块最多 65536 项（至少一完整目标）的补偿工作张量、相同首目标复用和多不同目标逐项重算的最坏二次计算量、全部索引与默认容量 GPU 峰值及耗时；实测真实数据库学习和完整模型。有限候选带、指数保护、原分母舍入及设备 FTZ 并非任意精度保证，不宣称速度或学习收益。
- EC-01 至 EC-88 全部原累计事项完整保留：实际 Windows/CUDA、TensorBoard、第三方 PLY、真实数据库学习/正常 EOS、默认容量资源和全量 test_core 统一验收。本轮不要求用户分散验证。

## EC-90 · Weight EMA 异号凸组合跨零残差补偿追加待验

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 随最终 P0–P5、test_core 与 README §7 执行 `tests.training_engine.TestOptimization.test_weight_ema_cross_zero_coefficient_and_product_tails`、`test_weight_ema_cross_zero_boundaries_and_ordinary_path`。检查真实 CUDA 分支与实际 CPU/GPU shadow，FP32 系数尾数/TwoProduct/TwoSum/二进制指数恢复、FTZ/次正规数、真零、非有限、同号与普通异号路径、真实训练跨零更新、raw/EMA 权重切换及保存加载。CPU 次正规数及宽指数边界的定向结果需在目标设备另实测，不默认逐位一致。
- Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，直接相关 22 项：21 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误（16.760s）。 未重跑全量 test_core 或完整 CLI 工作流；不替代真实目标设备、实际数据与学习质量验收。
- 边界：有限候选带与两阶段76指数跨度保护不保证任意宽差、任意强相消及任意次正规数正确舍入；超范围或非有限恢复保留原值。未改变原同号极端系数及普通非候选计算。候选布尔判断、每个浮点状态的 `nonzero` 可能引起 CUDA 同步，候选索引总量不限于单块，双字临时计算按块约束；实际默认容量 GPU/CPU shadow 开销、设备 FTZ、真实数据训练及学习质量集中待验，不宣称加速。

## EC-91 · 全局 L2 梯度裁剪有限系数与小范数范围保护追加待验

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50 随最终 P0–P5、test_core 与 README §7 执行 `tests.training_engine.TestOptimization.test_finite_norm_clipping_preserves_tiny_coefficient_products`、`test_small_global_gradient_norm_recovers_squared_reduction`。测试包含真实 CUDA 可用时的实际分支；核对多元素与跨参数组 L2、正常及异常 FP32 范数、极小/超范围配置阈值、非零次正规系数、FP64 临时范数及单次写回、真实非有限、实际累积反向、FP32 AdamW 参数/矩和 raw/EMA 保存加载、CPU/GPU FTZ。此轮未在目标设备执行。
- 依 EC-16/README §7 实测普通路径新增的主机元素计数与标量判定；异常路径逐参数 FP64 临时范数、全局归约、host 同步和逐参数双精度乘法/回写在默认容量下的额外时间与峰值（单参数最大临时大小，不承诺固定小块上限）。风险带不是任意混合尺度归约的精确保证；不恢复已经由实际累积或 FP32 平均丢失的梯度，不改变 native AdamW 自身精度或范围边界，不宣称学习或加速收益。
- Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，直接相关 24 项：23 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误（16.929s）。 未重跑全量 test_core 或完整 CLI 工作流。EC-01 至 EC-90 原累计待验全部保留；实际 Windows/CUDA、TensorBoard、第三方 PLY、真实数据库学习/正常 EOS 和默认容量资源集中验证。当前无需用户分散验证。

## EC-92 · GC/CGC 动态边权首层四项 FP32 仿射和

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128、RTX 50：统一运行 `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp` 与 `test_dynamic_affine_residual_reaches_real_gc_and_cgc`（两个完整 unittest 方法），以及相关模块和正式 `test_core`。核查普通及共享组、GC 无效边、CGC 全对、FP32/BF16 投影、相消/有限溢出恢复、真实非有限、带掩码及广播的原生 VJP、高阶反向、checkpoint；另实测目标设备次正规数/FTZ、范围边界及实际训练稳定性。本轮无 CUDA，目标分支未执行。
- 按 EC-16/README §7 在默认容量下记录实际 GC/CGC 动态第一层的候选比例、`nonzero` 设备同步、候选索引/恢复值和临时块的显存及时间；分块限制补偿工作张量为每次最多 65536 个候选，不代表整个前向或索引张量的总资源有固定上限。比较普通、频繁相消、有限宽范围与真实训练。无实际目标数据不得宣称性能、收敛或学习质量改善。
- 本次选取有限且普通结果的绝对值不超过最大项的 2^-8，或普通求和已非有限的候选；非零项二进制指数跨度不超过 100 才修复，恢复非有限时沿用原值。候选区和两字归约不是任意 FP32 四项正确舍入保证，不修复投影本身已经舍入、溢出或下溢的值，也不改变 BF16/FP32 投影规范。跨度之外和非候选区保留普通求和；真实非有限仍沿原行为传播。CPU 有限算例及网络前后向实测见 CONSTRUCTION_REPORT.md。原 EC-01 至 EC-91 累计待验全部有效，统一实测即可。

## EC-93 · GC/CGC 几何消息原生 FP32 乘加

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients`，并按原验收入口完成正式 `test_core`。核查实际 CUDA 原生 `torch.addcmul` 融合行为、FP32/BF16 特征投影与几何核/位置、真实邻边消息残差、共享组与分块、无效边/padding、非重入 checkpoint、核/位置/动态边权/输出投影及连续参考梯度；保留原非有限失败语义，另观察目标设备 FTZ 和次正规结果。本轮 CPU 实测乘加恢复，未在目标 CUDA 上执行，不把原生算子接口当作跨设备正确舍入保证。
- 按原诊断入口在默认容量实际测量 GC/CGC 消息路径的临时张量、算子次数、峰值显存、训练及推理耗时。新实现不需要独立的乘积张量或数据依赖候选筛选/同步；实际后端执行与性能收益仍须测量，不承诺加速比例。上游特征差仍以 FP32 形成并执行既有 mask；此轮不逆转 BF16/FP32 投影、特征差舍入/溢出、真实非有限或 FTZ，不改变网络结构/损失/梯度语义。EC-01 至 EC-92 原待验全部有效，真实学习及正常 EOS 仍按统一验收顺序推进。

## EC-94 · 统一生成 ADD 几何合并传输与快照

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：运行 `tests.generation`、`tests.fixed_evaluation`、`tests.inference_exports`、`tests.checkpoint_files`、`tests.performance_diagnostics` 与 `tests.full_workflow`，最终统一执行正式 `test_core`。重点检查真实 CUDA FP32/BF16 的 EOS logit 优先读取、27项几何合并阻塞读回、所有原始/参数化几何的有限性检测、15项独立 CPU 快照的逐位一致性/非连续布局、真实 GPU 历史候选不改变、连续 ADD 与部分结果、超时/取消/资源/不可恢复错误。在真实设备检查 D2H 及异步错误传播，确认 EOS 不访问未采用几何、CUDA stream 同步边界合法、取消/超时发生于传输或 CPU 检查/快照时不接受未完成候选。现有 CPU 真实模型与控制流专项通过；无目标 CUDA。
- 使用 `diagnose.py infer` 和真实固定评价测量长序列的解码、逐步阻塞传输、主机检查与快照构造、实际端到端耗时、显存及 CPU 输出存储。EC-94 从原有 logit、GPU 几何有限标量和四个参数 D2H 的显式同步边界改为 logit 和单次合并 D2H（ADD 两次显式读回边界，EOS 仍仅 logit），但新增小型 CUDA 打包操作及 CPU 复制；实际设备 kernel/transfer/sync 次数、物理带宽及净收益依实测，不等同于边界数量。`infer.snapshot_sync` 现涵盖合并打包/读回，`infer.geometry_sync` 现仅 CPU 检查，`infer.snapshot_commit` 为独立快照；旧同名区间工作内容不同。CPU profiler 对同一真实模型输出的 32 次后处理只证明实际算子调用计数变化，不代表 CUDA 实测或端到端提速。
- 新旧的真实网络 FP32 几何与动作阈值不变。合并传输在 ADD 前检查元数据，异常形状/dtype/device 属内部接口错误；正常 EOS 不检查候选。每个已接受快照独立拥有 15 个 FP32 参数的 CPU 存储，同一快照的四个字段为互不重叠的视图，不保留原始12项/临时缓冲；原始 GPU plate 仍作为下一步历史。CPU 有限检查在传输后完成；运行保护在完整检查后及最终提交前复查，不承诺预占正在执行的 CUDA kernel 或完全一致的墙钟停止位置。此前各轮待验项目、目标资源及真实学习/正常 EOS 全部保留。

## EC-95 · 容量感知空间均衡采样

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：统一执行 `tests.foundation_data.TestSampling`（包含新增 `test_over_capacity_selects_only_needed_grid_runs`、`test_over_capacity_compaction_preserves_ties_duplicates_and_singletons`），及相关编码、双记忆、监督/训练和生成/评价模块，最终执行正式 `test_core`。检查 CUDA 同设备局部 Generator 的固定抽样、全网格/所选网格单点快速路径、不规则连续点段、近距离精算、真实重复记录及源索引、随机补足、非有限 padding 隔离和模型随机源不消费；不可要求 CPU 与 CUDA 随机排列跨设备逐位一致。
- 使用原诊断入口在实际扫描规模与正式容量下测量 CPU worker 读取/采样等待、GPU 层级锚点选择及显存。EC-95 仍对全部有效点进行网格键与稳定排序；仅在网格过容量时避免未抽中网格的代表点距离和精算。`nonzero`/`repeat_interleave` 的动态形状、所选点段及索引可能带来额外设备同步或工作区，不能从 CPU 合成扫描推断目标 GPU 速度。CPU 计时为同输入新旧代码的交替七次中位数；不包括 TXT/JSON 读入、完整编码、DataLoader 预取或正式训练。网格不足容量仍需要全部代表点和补足人口；小容量或集中分布不承诺净收益，个别早期重复计时有噪声或变慢。
- 不改正式模型、网格公式、FP32 最近点精算、稳定排序、局部随机源及数据身份；无新增缓存、数据库扫描、重抽、去重或过滤。真实大规模数据库、学习质量、正常 EOS 和全部既有目标环境待验仍保留。

## EC-96 · Weight EMA 有界状态打包

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.training_engine.TestOptimization`（新增 `test_weight_ema_bounded_packs_preserve_state_and_repair`、`test_weight_ema_shape_mismatch_preflight_keeps_shadow`），及 `tests.training_engine`、`tests.fixed_evaluation`、`tests.checkpoint_files`、`tests.training_cli`、`tests.performance_diagnostics`、`tests.full_workflow`，统一最终 `test_core`。覆盖 CUDA raw/CUDA EMA、CUDA raw/CPU EMA、CPU raw/CUDA EMA、混合源设备缓冲；检查不替换 shadow 对象/存储/shape、不修改 raw、调度/warmup/冻结/非浮点 buffer、独立 CPU 快照及 checkpoint/正式评价 raw/EMA 事务。新增专项已包含 CUDA 可用时执行的真实设备分支，当前无 CUDA，尚未执行。原 EC-90 有理数参考、相消/范围边界、真实非有限和 FTZ 待验保持；需对照相同后端逐张量旧路径，打包改变 kernel 布局，普通路径最后舍入位不保证跨布局/设备全域一致。
- 正式默认配置实际构造 33,642,375 个浮点状态元素、4177 个浮点状态张量。CPU 对照首次更新的 `_repair_ema_cancellation` 实际调用 4177→180（smoke 1387→11）；其调用中包含 `nonzero`，这不是目标 CUDA kernel 或物理同步的实测数量。使用 `diagnose.py train` 的 `train.weight_ema` 及实际训练窗口测量默认容量、CPU/CUDA EMA 的设备传输、候选密度、GPU allocator 峰值和耗时。打包上限每组 262144 个 FP32 元素与128个张量，两组上限属于工程内部资源选择；各个平坦 pack 最大1 MiB，另有 cat/reshape/跨设备转换、原逐元素候选及补偿工作区；不是全部 EMA 临时峰值上限。大于元素上限、其他 dtype、空张量及单张量组继续直接更新，补偿仍按原65536候选块执行。实际速度与显存均须目标实测。
- 新旧 CPU 性能对照只运行 EMA：真实两种容量模型，确定性小幅参数变化，首次调用计数，其余5次交替计时中位数，首次及第6次全部 shadow 值一致。不是完整训练或真实学习测试。形状/键预检拒绝变更，不承诺运行异常后的全 EMA 事务回滚；既有失败训练语义不变。所有历史目标环境、真实学习、正常 EOS、正式性能待验继续有效。

## EC-97 · 长序列训练监督有界 FP32 合并检查

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.foundation_geometry.TestPlateGeometry.test_packed_prediction_guard_boundaries_and_all_fields`、`test_packed_prediction_guard_rejects_bad_metadata_before_promotion`、`tests.set_supervision.TestRealSampleSupervision.test_real_loss_and_gradients_unchanged_by_packed_guard`，以及 `tests.set_supervision`、`tests.training_engine`、`tests.fixed_evaluation`、`tests.checkpoint_files`、`tests.performance_diagnostics`、`tests.full_workflow`，最终统一 `test_core`。新增513板专项包含 CUDA 可用时的设备分支，当前仅 CPU 执行；另在目标 CUDA FP32/BF16 checkpoint 的真实模型上对照原逐张量 guard 的指标及全部参数梯度（同输入/参数/RNG，考虑 CUDA 非确定性舍入，不要求跨设备逐位一致）。核查全部 ADD raw/四参数及 N+1 EOS logits、raw -inf 经 Softplus 映射有限参数仍拒绝、终止未采用几何排除、分块边界/最后块、非连续旋转、错误元数据、单次主机判定及实际非有限值/异常时不进入匹配或更新。保留 EC-06 的 Hungarian、完整跨步可微重算及全部正式损失规则。
- `_PREDICTION_CHECK_STEPS=256` 为内部临时 pack 长度；每个全 ADD block 7168 FP32 值（28项/步，约28 KiB），不是 N 上限。原每步小张量检查变为 `cat`/`isfinite`/`all` 分块及一次最终 scalar 同步；实际 CPU profiler 中 isfinite 调用从 6N+1 变为 ceil((N+1)/256)，不是 CUDA kernel/同步实测。目标用 `diagnose.py train` 的 `train.finite_sync`、`train.match` 和完整前后向评估真实板数、GPU `cat`/reshape 调度、额外临时工作区、异步失败传播、单次主机等待及端到端训练性能。pack 不参与梯度；GPU allocator 峰值还取决于排队操作与原预测/缓存，不保证全部临时分配仅为28 KiB。当前 CPU benchmark 仅检查实际128步 smoke 输出和其重复扩展至2048板的局部 guard，非完整2048板训练或真实数据学习。
- 元数据按原 B=1 FP32 输出契约检查，不接受非 FP32、混合设备或每步多板输出；不对数据质量、模型几何有效性进行新筛选，不改正式数学、训练/推理规则或配置。无需提前逐轮执行目标验证。所有历史待验、真实学习、正常 EOS、默认容量资源与真实部署依旧保留。

## EC-98 · D4 匹配后最优排列径向计算图优化

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.set_supervision.TestPlateSetMath.test_selected_d4_radial_graph_all_permutations_ties_and_units`、`test_selected_d4_real_hungarian_and_matched_gradients`，以及完整 `tests.set_supervision`、`tests.foundation_geometry`、`tests.incremental_decoder`、`tests.training_engine`、`tests.fixed_evaluation`、`tests.full_workflow`，最终统一 `test_core`。新增专项包含 CUDA 可用时的实际设备分支，当前仅 CPU 实测。核查原完整4×4距离/八种D4最优选择、首个并列项、无梯度矩阵、原一对一 Hungarian、宽距离/混合数值单位、正常及次正规梯度、原非有限拒绝规则、最优四组角点的可微径向重算与完整跨步反向；目标 FP32/BF16 checkpoint 下与旧完整径向图同后端对照值和梯度，并考虑设备 kernel 布局、归约舍入和索引反向非确定性。不要求跨设备逐位一致。
- 以 `diagnose.py train` 的 `match.cost_matrix`、`match.matched_recompute`、`train.match` 和实际 N+1 训练前后向，在真实板数分布下测量峰值显存、GPU kernel、额外径向重算时间和整体更新成本。优化只缩减匹配后的径向范数/代价 autograd 状态；仍需完整4×4角点差、8候选及 N×N 矩阵，未限制 N 或改变 pair_chunk。CPU 比较 8/64/256/1024/4096 个已配对板的 saved_tensors_hooks 保存逻辑字节数、前后向中位数，不是 allocator 峰值或4096板整网训练；前向有少量额外重算，性能收益依规模/后端。保持正式数学、配置及梯度语义，原待验项目和真实学习/正常EOS依旧有效。

## EC-99 · 结构层内连续几何的有界可微复用

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`、`test_layer_geometry_cache_budget_modes_and_standalone`，以及 `tests.geometry_convolution`、`tests.dual_memory`、`tests.incremental_decoder`、`tests.set_supervision`、`tests.full_workflow`，最终统一 `test_core`。真实多层共享/独立 EMA 组与 FP32/BF16 非重入 checkpoint 专项含 CUDA 可用时实际设备分支，目前仅 CPU 执行；直接预算/模式/无状态 helper 专项为 CPU。核查目标设备的逐块几何值、每尺度平方距离乘积、真实 reference_init/learned U/上层参考更新的完整梯度、共享图各消费者、Dropout 与 RNG、更新后新建缓存、同设备舍入及 checkpoint 重放。cache 启用与原逐CGC计算的数学一致，U 梯度先沿共享中间图汇合，FP32 累加次序和 BF16 上游舍入可不同；当前 CPU 原层对照普通值差异极小，不承诺所有设备/极端输入逐位一致。重点实测有限超范围上游梯度经多分支共享范数/尺度/距离核合并后的中间溢出、相消、FTZ 和真实非有限传播；已有单 CGC 稳定 VJP 未替换，跨分支累加不是任意范围的精确归约。
- 按 `diagnose.py train` / `diagnose.py infer` 及 README §7 测量正式 structure 编码和完整 train/eval/infer 时间、GPU 分配器峰值与 checkpoint 资源，分别对照原 EC-98、EC-99 启用复用及超预算回退。在 EC-99 实际生产层以 `_reuse_continuous_geometry=False/True` 隔离复用路径，正式64结构/512观测 Token 的单层 CPU 记录 raw_edges4→1、描述12→3，固定距离核随描述一同计算；saved_tensors_hooks 保存逻辑字节数206771096→205493072，计时见施工报告。不是唯一存储或峰值显存，不保证整网或 CUDA 同幅加速；首次仅描述缓存实验有局部变慢，最终版增加固定距离核共用后局部前向改善，计时仍有环境噪声。
- 仅缓存当前层的可微坐标描述及平方距离数组（每边每尺度6个 FP32 数值），内部262144元素/1MiB预算由本轮选择；超过预算、单次消费者或不匹配的分块/尺度/执行模式沿用流式计算，不限制模型 Token/尺度或生成板数。当前层最后 CGC 后清空，下一层与 checkpoint 重新构造；无持久参数或 buffer、无跨样本缓存、无学习型 MLP/特征/权重共用、无 U detach。整个层的反向图可能保留消费者所需几何；预算仅针对可见缓存数组。正式规范、配置、旧专项及所有待验、真实学习/正常EOS均保留。

## EC-100 · 观测编码同集合静态消息几何的有界复用

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.observation_encoder.TestObservationHierarchy.test_static_message_geometry_reuse_real_encoder_gradients`、`test_static_message_geometry_budget_and_scale_identity`，及 `tests.geometry_convolution`、`tests.observation_encoder`、`tests.dual_memory`、`tests.incremental_decoder`、`tests.set_supervision`、`tests.full_workflow`，最终统一 `test_core`。真实 Stem/Encoder 专项包含 CUDA 可用时的 FP32 和 BF16 checkpoint 设备分支，当前仅 CPU；预算/身份/可微回退专项为 CPU。目标核对相同设备下源索引、mask、尺度描述、固定径向核、全部特征/参数梯度及 Dropout/RNG 与原 EC-99 逐块路径一致性；覆盖同集合跨 stage、独立/共享EMA、邻域配置差异、部分缓存/超预算、不同分块、非有限padding、EC-80恢复物理距离、原高范围与补偿。无跨设备逐位一致要求。
- 以 `diagnose.py train` / `diagnose.py infer` 和 DESIGN §11.2 实测默认真实数据的 Stem/Encoder、checkpoint重放、完整update/生成、显存峰值及allocator生命周期，对照禁用复用与启用。EC-100 每个静态同集合 Neighborhood 最多保留1048576个 FP32 值（4MiB），缓存条目按实际 ScaleGeometry 身份、start/end 和截断后的原始最大K隔离；每边eta5项、径向因子1项。默认 Fine 的缓存688128元素/2.625MiB；多个邻域与checkpoint可同时保留，4MiB不是总显存限制，亦非模型容量上限；缓存饱和可能只复用部分尺度/块，剩余原流式计算。实际额外占用、节省的重复计算、前后向吞吐、长序列资源收益由目标设备决定，不保证净显存下降或所有规模加速。
- CPU正式 Fine 两实际GRC Block 的不复用/复用对照：包含首次静态prepare、不含共同KNN，raw_edges36→8，描述/径向核各96→12，三组交替计时中位数2632.896→2311.998ms，完全一致输出。该结果是局部CPU推理态前向，不代表默认完整训练、CUDA kernel、物理同步或端到端速度。小容量实际 EC-99 原生产 Stem/Encoder 的 FP32/BF16 checkpoint 全部输出、损失、897个参数梯度条目及RNG一致。
- 仅原编码所有的当前静态坐标对象可复用；构造后按原不变几何契约使用，禁止跨样本或原位修改其数据。普通Neighborhood、跨集合、可微坐标及不匹配执行模式不缓存。几何描述/固定径向核之外的所有学习参数、消息、动态权重、归一化、聚合、随机调用及原模型状态保持，EC-99连续可微结构缓存亦不改。目标真实训练/正常EOS、TensorBoard、PLY和原全部待验继续集中处理。100轮源码施工不等于实机验收完成；此后的生产EC应由真实问题或目标验证证据驱动。

## EC-101 · 观测 GRC 残差级激活检查点

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`、`test_grc_checkpoint_no_grad_does_not_replay`，及 `tests.observation_encoder`、`tests.dual_memory`、`tests.incremental_decoder`、`tests.set_supervision`、`tests.training_engine`、`tests.full_workflow`，最终统一 `test_core`。新增整块/残差级专项含 CUDA 可用时的设备分支，当前只在 CPU FP32/BF16 运行；覆盖分支启闭、冻结权重但上游有梯度、非有限padding、Dropout/DropPath/SDPA dropout与RNG、非重入checkpoint及实际参数/输入梯度，核查同后端原整块checkpoint与残差级前后向一致性（CUDA 归约/SDPA 后端可非逐位一致）。另验证配置关闭、no_grad及正式推理不触发checkpoint；Stem/Transition/结构/Decoder 原检查点保持。
- `train.checkpoint.encoder` 原布尔开关及运行语义不变；EC-101 仅将 GRCBlock 从整块 checkpoint 改为原局部/全局/FFN 残差边界，依次执行每个启用分支的 non-reentrant/preserve_rng_state=True checkpoint。完整可微 residual input 留在边界；不截断任何历史/图、不改数学/参数/模块冻结。边界粒度由本次内部实现选择，额外残差输入及 checkpoint/RNG 元数据会产生一定开销；实际峰值取决于各分支的图、allocator、BF16 kernel/SDPA 和其它整网状态。
- 目标按 `diagnose.py train`、DESIGN §8.3/§11.2 测量正式容量、不同真实板数及样本，比较 EC-100 整块与 EC-101 三残差检查点，记录 `train.encode`、`train.backward`、实际 CUDA peak allocated/reserved、GC/CGC重放、整窗时间及CPU/GPU资源；同时保留原 checkpoint-off、真实输入、冻结/解冻及其他历史待验。当前 CPU 测试使用正式Fine单 GRCBlock（1024 Token、96通道、1007有效点、17 padding），BF16 前后向、两独立进程/版，峰值RSS中位数1380.80→1014.32 MiB。RSS包括运行时/CPU分配器与模型，不等于激活字节数或GPU显存，不是全网正式训练；计时受环境噪声及部分同期专项测试影响，不宣称加速。真实数据学习、正常EOS、正式目标资源及之前全部待验仍保留。

## EC-102 · 结构层可微几何独立检查点及残差级重算

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`、`test_structure_checkpoint_budget_fallback_and_no_grad`，及 `tests.dual_memory`、`tests.geometry_convolution`、`tests.incremental_decoder`、`tests.set_supervision`、`tests.training_engine`、`tests.full_workflow`，最终统一 `test_core`。新增整层/分支专项含 CUDA 可用时的设备分支，目前仅 CPU FP32/BF16；真实多分支共享/独立EMA、非整除几何分块、重合连续参考、冻结、空观测与非有限padding、Dropout/RNG、真实 U/观测/特征及全部参数梯度、非重入重放；目标验证同后端数值与梯度、前后向 RNG 和实际学习链路，考虑 CUDA 舍入/非确定性，不要求跨设备逐位一致。既有 EC-99 极端共享梯度累加、FTZ 等待验继续有效。
- 保留 `train.checkpoint.structure` 原布尔控制。仅当多个几何消费者、完整 FP32 描述/固定平方距离数组满足原262144元素（1MiB）预算时采用独立几何 checkpoint，输出私有不可变 `_PreparedContinuousGeometry` 容器，显式包含同层可微 U 及每分块各尺度张量；各残差checkpoint读取同一容器，不执行缓存写入/清空。重放几何构造重新建立对象。无新增 learned 特征或权重缓存、无 detach，真实梯度沿各消费者汇合；关闭或 no_grad 保持原层内 lazy reuse，超预算/单或无消费者保留原整层 checkpoint。原预算不变且只约束可见几何数组，不是总显存限制。各残差边界及跨checkpoint几何图会额外持有小型输入、RNG及中间状态；需实测释放时机和峰值，不保证每种容量均获益。
- 目标按 `diagnose.py train` / DESIGN §8.3、§11.2 比较 EC-101 整层和 EC-102 预算内分支重算，测量结构编码、真实参考梯度、CGC及Attention重放、CUDA peak allocated/reserved、完整update及真实板数资源；覆盖超预算回退、原 checkpoint-off 与冻结阶段。当前 CPU 正式64结构/512观测 Token、256通道单层BF16各两独立进程实测峰值RSS中位数531.14→487.52MiB（8.21%）；同一损失及四组输入梯度范数，全梯度有限；小容量整层/分支专项另检查所有梯度。RSS含运行时/分配器/模型，不等于激活字节数或CUDA显存，不是整网完整训练；额外调度和几何持有成本及速度取舍须目标实测。真实数据学习、正常EOS和全部历史待验保留。

## EC-103 · Decoder 共享历史关系独立激活检查点

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.incremental_decoder.TestIncrementalIntegration.test_shared_history_relation_checkpoint_full_sequence`、`test_shared_history_relation_checkpoint_skip_paths`，及 `tests.incremental_decoder`、`tests.set_supervision`、`tests.training_engine`、`tests.generation`、`tests.fixed_evaluation`、`tests.full_workflow`，最终统一 `test_core`。新增真实7步整网自回归专项含 CUDA 可用时的设备分支，当前仅 CPU FP32/BF16；比较原直接关系构造（各层原checkpoint仍启用）与实际独立关系checkpoint，核对每步原FP32七维完整历史关系与共享一次构造/一次反向重放、补偿投影及范数、BOS/最新板自身关系、完整K/V及原历史缓存、各层关系MLP、较晚损失到早期预测/双记忆/结构参考/全参数的梯度及RNG，含冻结Decoder。另验证关系禁用、BOS、不可微历史、checkpoint-off/no_grad及自主推理不增加关系重算；原 EC-73 历史近抵消和有限梯度专项均保留。目标设备允许同后端舍入差异，不要求跨设备逐位一致。
- 原 `train.checkpoint.decoder` 控制不变；仅当关系启用、use_checkpoint=True、梯度启用且中心或法向有真实梯度时，独立使用 non-reentrant/preserve_rng_state=True checkpoint 重算原 `history_relations`，显式传递完整历史前缀，不detach、不截断、不改七维公式、缓存布局、独立各层关系MLP、Attention或生成语义。没有新的配置/容量阈值。完整前缀、每步关系结果及各层K/V仍可能随训练图累积，不消除自回归历史的二次级资源项。新增每步checkpoint元数据与实际反向重算成本须计入。
- 按 `diagnose.py train` / DESIGN §8.3、§11.2 比较原EC-102与EC-103真实默认容量及不同实际板数的 `train.decode`、`train.backward`、整窗时间、CUDA peak allocated/reserved，衡量关系重放/完整训练开销及原checkpoint-off的取舍；当前CPU长前缀专项为真实参数化板产生的中心/法向与原关系函数，不是完整网络生成2048板。32/128/512/1024步的saved_tensors_hooks记录关系构造保存逻辑字节减少80.33%（不含诊断损失、重复存储按调用计）；2048步各两独立进程RSS中位数796.75→594.1875MiB，内含运行时及CPU allocator，原/新诊断损失和输入梯度范数一致。局部反向重算时间显著上升，小序列额外调度成本不一定值得；仅在既有checkpoint选项开启时使用，实际目标显存及整体吞吐待测，不保证净收益或固定百分比。真实学习、正常EOS及全部既有待验保留。

## EC-104 · Stem/Transition 静态多分块 GCResidual 激活重算

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`、`test_gc_residual_checkpoint_fallback_and_no_grad`，及 `tests.geometry_convolution`、`tests.observation_encoder`、`tests.dual_memory`、`tests.incremental_decoder`、`tests.set_supervision`、`tests.full_workflow`，最终统一 `test_core`。新增真实GCResidual专项含 CUDA 可用时设备分支，目前只执行CPU FP32/BF16；核对静态同集合/跨集合、不同有效数、重复坐标源身份、非有限padding、非整除原分块、源投影一次执行/真实可微共享、各尺度/原归约、冻结权重时输入梯度、全部实际参数与输入梯度及前后向RNG。目标按同后端容差验证而非要求跨设备逐位一致；原GC高范围/稳定归约、组共享、静态几何复用及其它checkpoint专项继续有效。
- `train.checkpoint.encoder` 原布尔控制不变。仅 Stem 和跨集合/后续同集合 Transition 的 GCResidual 在梯度启用、静态源/锚坐标且存在多于一个消息分块时使用 chunk checkpoint：先执行原残差输入处理、源瓶颈与动态首层源投影，按原查询块显式传入共享 live v/center_v/projected 及原 prepared geometry、start/end/maxK；每块完整原尺度与邻域计算、输出投影，拼接 Token 输出。非重入/preserve_rng_state=True，源投影原梯度保留，不重新执行其前向，不截断图；仅静态几何既有缓存可按原规则复用，无新的学习型边缓存。单块或可微坐标仍整残差checkpoint，关闭/no_grad直接执行；GRC/CGC/结构/Decoder策略不变。原模型数学、配置、状态键、分块容量及学习参数不改。
- 按 `diagnose.py train` / DESIGN §8.3、§11.2 比较 EC-103 整残差重算与 EC-104 原查询块重算，实际正式Stem、各Transition以及完整真实样本/整窗 CUDA peak allocated/reserved、源投影图持有和释放、重放耗时、冻结阶段、不同输入数量及原分块设置。现有CPU证据为实际正式Stem首个8192→1024点、输入通道32/输出64、16/32/64邻域、256锚点分块、BF16单残差各两独立进程；RSS中位数510.791015625→417.26953125MiB（18.31%），相同损失及输入梯度范数；不含整Stem/整网，RSS包括运行时、分配器及模型而非GPU显存。跨查询块共享源投影图会增加一定常驻输入/投影激活及checkpoint调度成本，实际整网收益受其它保留图和allocator影响，局部节省并非普适显存比例。真实学习、正常EOS、目标性能及全部既有待验保留。

## EC-105 · 观测 GRC 静态多分块 GC 及独立 Attention 重算

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints`、`test_grc_chunk_checkpoint_single_chunk_and_live_geometry_fallback`，以及 `test_grc_residual_checkpoints_match_whole_block`、`tests.geometry_convolution`、`tests.observation_encoder`、`tests.dual_memory`、`tests.incremental_decoder`、`tests.set_supervision`、`tests.full_workflow`，最终统一 `test_core`。新原残差/分块专项含 CUDA 可用时真实设备分支，目前仅CPU FP32/BF16；覆盖共享/独立EMA、冻结权重、局部/全局无GC配置、非整除查询块、重复坐标、NaN padding、完整源投影与全梯度、Dropout/DropPath/SDPA随机态。核对原同后端容差与RNG；单块、live坐标及no_grad回退专项当前CPU。原EC-101整块/残差比较明确固定原残差策略，避免被新策略替换。保留全部旧高范围数值/梯度和静态/连续几何专项。
- 原 `train.checkpoint.encoder` 控制及 EC-104 源投影/查询块接口不变。EC-105 静态多块且该分支有实际GC时，局部GC及Geometry EMA共享/独立组GC启用原 `_aggregate_chunk` checkpoint；CA、全Token池化、组门、融合与残差计算留在外部，使用原全部有效Token。全局GC前后同样分块重算，原全键Attention独立non-reentrant/preserve_rng_state=True checkpoint。无外层嵌套整残差checkpoint；单块/live坐标/无GC分支继续原残差级策略，FFN原checkpoint。关闭/no_grad走直接路径，Structure CGC及Decoder策略不变。源投影及组间实际梯度不detach，原参数、数值、mask、邻域、采样、随机顺序和模型配置不变。额外源投影及池化/门/残差小型图、checkpoint元数据和重放开销可能影响整网净收益。
- 按 `diagnose.py train` / DESIGN §8.3、§11.2 对照EC-104原残差checkpoint和EC-105原查询块checkpoint/独立Attention，测量默认各GRC Stage、冻结阶段、实际完整样本及训练整窗的CUDA peak allocated/reserved、真实源投影图持有/释放、Geometry EMA共享/独立组及重算耗时。当前正式Fine 1024 Token/96通道、16/32/64邻域、原geometry chunk256/attention chunk128、BF16单GRC各两独立CPU进程，峰值RSS中位数1011.732421875→640.03125MiB（36.74%降低），实际损失及输入梯度L2一致。RSS含CPU运行时、分配器和模型，不等于显存或单独激活字节数；测量不含完整Stem/Encoder/Decoder。局部反向中位耗时增加，部分运行与小容量专项有CPU竞争，不能外推完整训练吞吐；目标资源、真实学习、正常EOS及全部历史待验保留。

## EC-106 · 观测空间Attention原查询块独立重算

- 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128/RTX 50：执行 `tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention`、`test_attention_query_checkpoint_inactive_paths`，以及 `tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints`、`test_grc_chunk_checkpoint_single_chunk_and_live_geometry_fallback`，最终统一 `test_core`。新增真实Attention专项包含CUDA可用时设备分支，目前只运行CPU FP32/BF16；核对空间偏置开关、cross-set不同宽度、非整除查询块、空记忆dummy key、可微坐标及重复坐标、NaN padding、冻结权重、SDPA和输出Dropout、真实完整K/V及所有输入/参数梯度和RNG。CUDA SDPA自动后端与归约可存在舍入差异，按同设备容差核对，不要求跨设备逐位一致。原EC-101/105的残差/GC专项保留，EC-105对照扩展观察新Attention块。
- `train.checkpoint.encoder` 原布尔控制不变，仅EC-105静态多GC块的全局细分分支且原Attention超过单查询块时，启用 `SpatialAttention(...,checkpoint_chunks=True)`；原Q/K/V、掩码及sanitized位置图显式传入各块，按原分区、全键空间bias/SDPA独立non-reentrant/preserve_rng_state=True checkpoint，只有Token输出拼接，输出投影和projection dropout仍执行一次。单Attention块沿原独立整模块checkpoint；单GC块/live坐标/无GC分支仍原整残差策略。关闭/no_grad直接执行。原Structure/Decoder调用不启用该选项，现行固定记忆/历史策略和数学不变。新增每块checkpoint元数据、可微投影及位置图持有需要实际测量。
- 按 `diagnose.py train` / DESIGN §8.3、§11.2 比较EC-105独立整Attention与EC-106逐查询块，记录真实正式Fine/Regional各块、不同原分块、冻结阶段及完整样本训练的CUDA peak allocated/reserved、实际SDPA后端、Q/K/V图持有释放、重算时延和吞吐。CPU实测正式Fine 1024 Token/96通道/4头/128查询块，BF16单Attention各两独立进程峰值RSS中位数578.263671875→425.763671875MiB（26.37%），同一配置整GRC各两进程636.11328125→631.1171875MiB（仅0.79%，可能属于测量波动）。两类局部实测损失和输入梯度范数各自一致。RSS包括CPU运行时、分配器和模型，不等于CUDA显存；局部整GRC的峰值改善很小，不承诺整网净节省或加速。部分整GRC测量与小容量专项有CPU竞争，时间只作参考。真实学习、正常EOS、目标资源和全部历史待验保留。

## EC-107 · 严格XYZ解析及数据供给优化

- 目标Windows/Python3.11/实际NumPy环境执行 `tests.foundation_data.TestStrictData.test_xyz_scalar_range_and_decimal_conversion` 及原TXT、SQLite、固定采样、spawn worker、评价和部署测试，最终统一 `test_core`。当前CPU已验证签名零、正常/次正规、极值和FP32转换中点、4096随机十进制及三个字段的超范围/溢出、严格非法语法、CRLF/末行、准确错误行号。保留Python float64转换后np.fromiter FP32写入，不用宽松批量解析器，不改变数据接受范围、返回张量和原固定空间采样。不增加数据缓存、文件扫描或抽样限制。
- 按 DESIGN §2.1、§11.2 在目标真实数据/磁盘和现有loader配置下测量实际 `train.data_wait`、数据准备时间、worker并发/预取、内存与端到端吞吐。当前合成100万点TXT约35.76MiB、临时SQLite及实际PlateDataset[0]固定8192点空间采样，CPU两线程、原/新各三次交替测量，读取中位数2266.10→1592.62ms（29.72%降低），Dataset3045.95→2299.36ms（24.51%）；全部百万点FP32位模式、最终采样点/掩码/身份/参考训练张量一致。文件反复读取，可能受操作系统文件缓存影响；此为CPU局部供数性能，不等于多worker/真实磁盘/完整GPU训练吞吐。真实数据学习、正常EOS、目标CUDA、全部历史待验保持。

## EC-108 · 大CPU点云稳定网格排序

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128：执行 `tests.foundation_data.TestSampling.test_cpu_grid_rank_exact_order_and_overflow_fallback`、`test_cpu_rank_sampler_preserves_source_indices_and_rng` 及原采样、真实编码、评价/生成/训练专项，最终统一 `test_core`。当前CPU已验证int64最小/最大附近的负/正偏移、三轴跨度乘积等于2^63（最大合法序号为2^63-1）、单轴或乘积不可安全编码的回退、稳定XYZ和重合点源身份，及实际采样在不同容量/分布/NaN padding/宽整数网格下的FP32位模式、源索引、mask与模型RNG一致。CUDA可用时专项还检查大CUDA输入永不使用CPU序号路径；目前未执行。保持原同设备RNG及原不要求跨硬件逐位一致的契约。
- 原FP32 `floor(x*grid_resolution/2)`、网格中心、范围检查、候选距离精算、代表与随机补足、最终稳定输出规则不变。仅对至少8192个有效CPU点检查网格轴向整数跨度；各跨度<=2^63-1且乘积<=2^63，才用混合进制唯一字典序int64 rank；检查使用Python任意精度整数，避免先做可能溢出的int64减法。任何超范围、小输入或CUDA保留原三个整数轴稳定排序；原三个XYZ稳定排序总保留。内部8192阈值是工程选择而非点数上限、配置项或新采样算法。额外 min/max、rank临时数组和整数操作的CPU内存/时间代价取决于分布。
- 按 DESIGN §2.1、§2.3、§11.2 在目标实际数据/CPU线程/worker并发和磁盘条件下记录空间采样、`train.data_wait`、主机内存和整体吞吐。当前合成均匀/平面100万点、密集30万点，原/新真实完整 `spatial_sample` 各三次交替、8192容量/网格32、含重复和无效点，CPU两线程：中位耗时626.285→549.501ms、546.261→500.814ms、153.669→156.388ms；全部结果同位模式/源索引/RNG。密集分布略慢，不承诺普遍加速；原NumPy lexsort候选没有稳定收益而未采用。尚未测目标CPU、多worker峰值或真实工业数据，不外推整网收益。原目标CUDA、真实学习/正常EOS及所有累计待验保持。

## EC-109 · 训练固定大扫描采样的进程独立有界LRU

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128：执行 `tests.foundation_data.TestSnapshot.test_training_scan_cache_reuses_only_fixed_scan`、`test_training_scan_cache_budget_settings_and_process_scope`、`test_training_scan_cache_spawned_loader_owns_samples` 及原训练/评价/数据失败测试，最终统一 `test_core`。当前Linux CPU执行真实SQLite、共享扫描的独立身份/参考、相同采样、独立返回存储、LRU/预算、配置、pickle/PID/close、文件状态变化与错误、评价直读及真实spawn DataLoader。目标还需验证Windows文件状态签名及原默认多worker/persistent_workers/pin_memory路径、跨阶段worker释放、共享内存与返回张量独立性；Linux spawn非Windows验收。
- DESIGN §2.1、DATA_SPEC §5.4–5.5 允许固定快照按需有界采样缓存。EC-109 仅训练路径，按进程/PlateDataset隔离，原主键查询每次执行；文件至少1MiB且普通文件、采样输出字节满足预算才缓存。每进程最多64项及8MiB张量有效载荷（默认64项为6.5MiB；默认4 worker若全部填满为26MiB有效载荷，另有Python对象、返回副本、预取/pinned和分配器开销，不是总主机内存上限）。内部准入阈值/预算为实现选择，无新YAML字段；缓存不包含原始全点云、源索引、参考或网络特征，不预加载。命中重新打开文件并检查fstat签名（设备/文件号/大小/mtime_ns/ctime_ns），只复用同一采样配置的points/mask并复制返回；检测到变化重新解析，打开失败照常报错，参考每次严格读取。miss读取前后签名不同时不入缓存。spawn序列化丢弃缓存、进程变化清空、stage新建Dataset、close清空；固定评价/推理仍直接读取。不可变快照契约不改变；此签名不是强内容标识，不支持运行中修改数据，命中时不重读全部内容，无法承诺发现保留签名的改写或已打开文件的潜在读错误。
- 目标实际工业库/CPU线程/磁盘和既有worker配置测量命中比例、实际 `train.data_wait`、冷读与主机峰值、整网吞吐。当前合成百万点文件，两条不同索引记录共享扫描，各有自身参考；EC-108原源码/EC-109实际Dataset各两个新实例，每实例按0,1,0,1读取。首次中位2361.20→2201.51ms；后续重复读取2201.26→0.204ms；四次累计中位8.955→2.202s（约75.4%降低）。全部采样FP32位模式、mask、身份、参考及RNG一致；默认一项缓存106496字节。首次时间差可能属于运行波动；缓存未命中无解析/采样节省，并有签名检查及副本开销。单进程热访问合成样本不代表真实工业库命中率、磁盘冷读、多worker或整网收益。原CUDA、真实学习/正常EOS及全部历史待验保留。

## EC-110 · 有限矩形中面评价精确局部点tile筛选

- 目标Windows/Python3.11/实际NumPy版本：执行 `tests.geometry_metrics.TestSurfaceMetrics.test_surface_tile_bounds_and_full_minimum`、`test_surface_tile_uncertain_ranges_and_cancel`、原中面/IoU/参考直径/固定评价事务与部署专项，最终统一 `test_core`。当前Linux实际CPU float64已验证局部区间下界不高于原narrow phase逐点最小值、旋转/共享轴/非零与零距离、宽指数范围、原点索引顺序、完整拆合板指标、外部分块变化、范围不确定回退/真实overflow及取消。目标NumPy einsum/hypot/nextafter后端下继续核对同设备精确对照。
- 仅中面评分的已完成原整板筛选后候选块启用。内部条件：至少32个目标候选、查询点多于32、点板对至少8192、source-local z=0、有限局部跨度且至少半数目标的最大半尺寸小于最大局部点跨度的1/8。按最大局部跨度轴稳定排序为最多32点tile，向外舍入实际两项相对坐标乘积、和及中心位移，计算每轴残差的保守距离下界；若坐标/距离范围不确定则整tile完整精确计算。每tile一个真实最小下界候选提供新的点级上界，剩余候选仅在下界严格超过当前所有未解决点上界时排除；零距离保持原已解决规则。结果写回原点索引，不改变中点网格、面积加权归约、参考直径、厚度/材料IoU、失败指标、best和模型配置。tile大小及启用阈值是内部资源取舍，不是容量限制。额外区间计算、排序和更多narrow phase调用可能抵消部分收益。
- 当前合成大板/256细分板，原/新双向完整评价精确点板对131072→81824（37.57%减少），每版3组、每组12次无计数instrumentation计时，完整评价中位35.113→32.564ms（7.26%降低）；128重叠板和24分离板精确对数不变，所有完整指标逐项一致。部分后两类计时与功能回归有CPU竞争，时间波动明显，不推断稳定加速或减速。目标真实大板与细分板、不同尺寸/旋转/重叠的真实对象和默认积分设置下测实际精确对数、CPU峰值/评价时间、取消响应；不宣称训练或任意数据整体加速。全部既有待验、真实学习/正常EOS及目标CUDA保留。

## EC-111 · AdamW 实际写入状态的有限更新边界

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128/RTX50：执行 `tests.training_engine.TestOptimization.test_native_adamw_nonfinite_written_state_rejects_update`、`test_adamw_finite_result_guard_preserves_range_and_frozen_state`、`tests.training_engine.TestTrainingEngine.test_real_finite_loss_adamw_overflow_aborts_before_ema_and_evaluation`，及原训练/集合监督/固定评价/权重/部署专项，最终统一 `test_core`。前两项包含CUDA可用时的设备分支；目前仅CPU。特别核对目标CUDA native get_total_norm(inf)及其自动foreach后端对NaN、正负Inf、最大有限FP32值的实际归约，实际参数、exp_avg、exp_avg_sq、step按设备/dtype分组、CPU step标量不跨GPU批量逐项传输、冻结/无梯度参数及既有状态继承；检查正常更新的原参数及优化器状态不受只读归约改变。实际小容量诊断失败专项目前为CPU FP32；目标还需验证真实CUDA/BF16失败隔离。
- 按 DESIGN §6.1、§8.3，原生AdamW、原FP32状态/累积平均/全局裁剪/阶段LR保持；`optimizer.step()`正常返回之后、调用方成功计数和EMA/评价之前，检查本次实际参与更新的参数及其一/二阶矩和step。使用公开原生 `torch.nn.utils.get_total_norm(...,norm_type=math.inf,error_if_nonfinite=False)`，按相同设备/dtype分组，正常每组一次标量读取，无整网状态副本/新持久张量；非有限时进一步定位字段后抛出FloatingPointError。仅参与更新的参数及原生状态被检查；不改变未参与更新/冻结状态，不增加训练恢复或回滚。原位step已执行，失败run的内存状态可能已损坏；不得重试、恢复训练或将该失败更新用于评价/权重发布。原先已成功保存的文件不会因本次未进入评价而被替换。此保护不是修复异常AdamW矩值或保证任意超大合法超参可训练。
- 当前CPU实际原EC-110和新EC-111小容量真实模型/数据/N+1损失对照：仅prediction_heads可训练，独立极端诊断loss_scale.eos=1e23、grad_clip=1e30，实际各完成一次样本反向，均写入2个非有限exp_avg_sq张量、参数有限；旧run完成并推进update/EMA至1且进入评价回调，新run失败、update/EMA保持0且无评价、梯度清理。另以小参数原生AdamW复现权重衰减参数溢出。均为极端诊断输入，不代表默认配置发生该故障。
- 按 `diagnose.py train` / DESIGN §11.2 在目标实测正常更新的额外状态扫描耗时、foreach资源、CPU/CUDA同步及完整吞吐。正式模型33642375参数、4177参数张量、真实native AdamW全部状态已分配，CPU两线程只读guard五次耗时中位约239.608ms；与功能回归同时运行、有CPU竞争，不是独立稳定性能基准。目标GPU读取参数和两个FP32矩的额外流量约385MiB（不含step/归约中间量），并有按组标量同步开销；实际时延和完整训练代价待测，不宣称性能优化。正式规范、默认配置、真实学习、正常EOS和全部历史待验保持。

## EC-112 · D4角点差补偿私有工作空间复用

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128：执行 `tests.set_supervision.TestPlateSetMath.test_corner_delta_private_scratch_preserves_value_and_vjp` 及原D4/Hungarian、宽数值范围、补偿低尾、检查点和完整跨步监督专项，最终统一 `test_core`。新增专项包含CUDA可用分支，当前仅CPU；目标验证广播非连续输入的 `torch.sub(...,out=private_tensor)`、原位sub/neg/mask/add、no_grad/inference_mode及BF16外层下FP32值和导数。原生运算顺序不变，未引入额外数值算法或修改非有限传播/范围保护；原FP32不可表示的中间量及FTZ仍受既有边界限制，不宣称任意有限输入均有可表示代价。
- 依据 DESIGN §5.3、§8.3、§11.2：TwoDiff原先五次减/加运算分配输出，保留前两个私有scratch，最后三次减法原位覆盖；角点差取消判据mask复用，提前释放绝对值及offset_delta，offset_low在低位求和之后原位取负给尾部TwoDiff，原recover条件及低/尾修正顺序不变。无梯度delta原位叠加，实际需要梯度的delta仍使用原两次非原位加法以保留原VJP及高阶导数。只修改新建私有临时量，不写预测/参考/共享缓存；不修改矩阵分块、D4及Hungarian、配对重算、损失/配置，不新增同步或持久缓存。
- 当前Linux CPU两线程、合成512×512实际矩阵/全局匹配及反向、每版2独立进程：全部262144代价、分配索引、损失及中心/旋转原始量/长宽/厚度梯度SHA256一致；矩阵构造中位630.72→577.48ms，进程累计峰值310.67→300.84MiB；完整匹配（含再次构造矩阵）及反向中位501.90→535.70ms，累计峰值311.57→302.06MiB。局部CPU峰值减少约9.5MiB，完整匹配反向耗时增加且样本少、计时波动；不推断普遍速度或显存收益。目标实测真实板数分布、匹配临时显存、CUDA allocator峰值及整网训练吞吐，不以CPU RSS替代。
- 上一轮v4.1.111合成单板80 update实际学习证据随包外层 `LEARNING_EVIDENCE.md`/`.json` 原样保留，40/60/80 update正常EOS、正确1板、F=1。此为历史独立合成CPU小容量诊断，不是本轮重跑；真实工业单样本、少量不同板数对象、默认容量、目标CUDA及全部累计待验仍未完成。

## EC-113 · 大 CPU 点云先抽占用网格、后稳定排序

- 当前 Linux CPU：`tests.foundation_data.TestSampling` 12/12 通过。联合 `tests.foundation_data tests.observation_encoder tests.fixed_evaluation tests.inference_exports` 触及 subprocess 40 秒限制，未完成，待统一重跑，不把中断当通过。目标 Windows/Python3.11/PyTorch2.10.0/NumPy 环境重跑定向采样及完整回归 `test_core`，保留所有先前待验项。验证 `np.bincount`、`np.flatnonzero`、64 位索引和 Torch CPU 转换、精确稳定排序及 worker 并发。
- 测试真实扫描的大占用、平面/稀疏占用、接近容量、重复及有符号零、宽/溢出键、源索引、局部随机流及完整点云入模，原/新采样输出逐位对照。EC-113 原路径无语义变更；CUDA 不进入 CPU 占用优化，仍需目标 GPU 原采样、分层锚点、全链路验证。
- 合成 50 万点、32,768 占用网格、容量 8,192 的 CPU 实测 342.99→119.85 ms，所选点段 125,233；平面 325.54→350.75 ms，近网格容量 315.82→336.77 ms，后两场景未获速度收益。各版各三次、同进程、CPU 两线程，非真实扫描/整网性能。实测真实占用分布、读取/采样/缓存/DataLoader 并发、CPU 峰值与训练吞吐；不得将本轮 CPU 局部时间替代整网/GPU 验收。
- 启用条件为内部资源策略：CPU 大输入、精确有界键，观察键空间小于 min(2^20, 4×有效点数)，选中网格内记录比例不超过 75%；其余走原完整排序/补足。最大计数表约 8 MiB（64 位 CPU），另有临时子集/索引/掩码等；不新增数据/板数/坐标/模型容量上限。

## EC-114 · 自回归历史编码及预测头学习型激活重算

- 当前 CPU 相关 30 项中 28 通过、2 CUDA 跳过；新增端点两项实际 CPU 通过。目标 Windows/Python3.11/PyTorch2.10.0 cu128 重跑 `tests.incremental_decoder`、`tests.set_supervision.TestRealSampleSupervision` 及统一 `test_core`，验证两项新增测试 CUDA FP32/BF16 分支、实际 checkpoint replay、dropout RNG、冻结 Decoder/PredictionHeads 的完整上游梯度、仅参数梯度、no_grad/inference_mode、全量 N+1 和终端 raw 排除。旧 EC-103 历史关系、EC-113 未完成联合回归和全部原待验保留。
- 现行原 `train.checkpoint.decoder` 同时控制 Decoder 内学习型历史编码及预测头 raw/EOS 重算，预测头仍独立参数组，参数化、缓存更新及生成判定在外；无梯度、关闭开关、端点输入和参数均不需要梯度时直接执行。目标真实多阶段冻结/解冻及训练/部署共享接口重验，不增加任何梯度截断或改变模型结构。
- 12 板合成诊断、smoke 网络及正式预测头宽度、CPU BF16 与原策略指标/参数梯度/RNG 完全一致，反向前外层 hook 可观察去重非参数保存存储 1,335,655→226,359 字节（83.05%）；不等于 GPU allocator 峰值或整网独立节省。真实板数分布下测量默认容量 decoder checkpoint 开/关的实际 GPU peak allocated/reserved、步耗时、重算代价、长序列梯度及整网吞吐；不以 CPU hook 或单次计时替代。真实工业多板学习、自主 EOS 及 P5 其他项目仍待验。

## EC-115 · 固定双记忆 K/V 投影激活重算

- 当前 Linux CPU 两项新增定向用例 2/2 通过，相关回归 `python -m unittest -v tests.incremental_decoder tests.set_supervision.TestRealSampleSupervision` 32 项（30 通过、2 CUDA 跳过、0失败/错误）。目标 Windows/Python3.11/PyTorch2.10.0 cu128 重跑这两模块及统一 `test_core`；实际执行 `test_fixed_memory_projection_checkpoint_formal_supervision` 和 `test_fixed_memory_projection_checkpoint_parameter_only_and_skip` 的 CUDA FP32/BF16 分支，核对仅前向一次投影、独立 K/V 参数、checkpoint backward 重放、实际 autocast/SDPA、完整 K/V 及上游梯度、冻结 Decoder/仅参数需梯度、padding/空记忆、RNG、不改变生成状态，实测多阶段冻结/解冻。正式/独立评价和推理仍关闭全部检查点。
- 正式六层 256 维 Decoder、512+64 记忆 Token 的局部 CPU BF16 saved-tensor hook 去重额外保存存储（不含原 bank/参数及最终 K/V）6,695,040→0 B，FP32 3,549,312→0 B；输入与输出仍存在，非总显存/零内存，前向/反向有重算成本。按 DESIGN §11.2 在实际默认容量、真实板数分布下记录 GPU peak allocated/reserved、局部与完整编码/解码/训练耗时、训练吞吐、重算代价；不以局部保存状态替代整网峰值或承诺速度提升。
- 原 EC-114/103 历史编码、预测头及关系的重算策略保持；EC-113 未完成联合回归、EC-111 历史单板合成学习证据及所有旧目标环境/真实工业数据/P5 项目继续保留。未重跑全量。

## EC-116 · D4 有限宽角点差范围保护

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128：执行 `tests.set_supervision.TestPlateSetMath.test_component_overflow_d4_equivalence_and_mixed_assignment`、`test_component_overflow_selected_mean_physical_vjp`、完整 `tests.set_supervision` 和统一 `test_core`。当前 Linux CPU 新增2项通过，相关39项（38通过、1 CUDA跳过）；目标实际 CUDA FP32/BF16 外层、有限/非有限传播、D4 选优、原矩阵分块与真实 Hungarian、普通/扩展混合行、全部板参数梯度、大上游、中心高阶方向、FTZ及宽指数边界均需复查。
- DESIGN §5.2–5.3、§8.3：仅当输入集合中心/相对角点有绝对值大于 FP32_MAX/8 时进入宽路径；只有有限原操作数的非有限角点向量使用八分之一单位恢复，统一候选四角归约后恢复物理量。真实非有限及最终不可表示代价不裁剪。选中宽角点在原可微相对差图返回物理 VJP，普通选中行保留原图。未改变正式数学、模型、配置、梯度或生成机制。缩放原极小分量可能下溢，不承诺所有极端指数与近最大值正确舍入。
- 按 DESIGN §11.2 实测正常矩阵/重算各一次额外范围判定的 CUDA 标量同步、O(N+M) 临时检查、宽 tile 额外补偿/工作区和选中行压缩，实际默认容量匹配时间、整网峰值及吞吐；当前仅功能诊断，未测性能，不宣称加速。原 EC-115 等全部历史待验、EC-113 未完成联合回归、真实工业学习及正常 EOS 保留；v4.1.111 学习证据原样继承，非本轮重跑。

## EC-117 · CPU float64 盒面伪接触的最终加法低字恢复

- 目标 Windows/Python3.11/实际 NumPy：执行 `tests.geometry_metrics.TestSurfaceMetrics.test_rounded_face_contact_preserves_positive_surface_distance`、`tests.geometry_metrics.TestVolumeMetrics.test_rounded_face_contact_preserves_material_first_cover`、完整 `tests.geometry_metrics tests.fixed_evaluation`，最终统一 `test_core`。当前 Linux CPU 相关56项（55通过、1 CUDA跳过），真实固定评价、独立 JSON CLI 与正式小容量训练通过。核对相等面的正负残差、真实边界包含、正负轴/D4 置换、宽指数、渐进下溢、分块/筛选下界/取消；原四项工作计数断言及实际取消保持。目标 NumPy 浮点行为及真实训练数据尚未验收。
- DESIGN §7.1–7.3：共享窄相位在原最终局部坐标的绝对值恰等于半尺寸时恢复 FastTwoSum 最终加法低字；中面与材料成员关系共用，保持原 normal 距离、包围区间、源点/板顺序、积分采样、有限性、失败处理及 best 规则。非相等残差及投影/中心位移各自内部舍入不变；不承诺所有数值边界精确。已复现真实 C=1→0.5、材料 IoU 修复及独立参考一致，属于合成极端尺度诊断。
- 真实工业对象默认网格与积分选项测量增加的 projection 生命周期、残差/边界掩码、候选稠密索引和临时向量的 CPU RSS、窄相位与整组评价时延；未进行本轮性能测量，不承诺加速。EC-113未完成联合回归、EC-116等原累计待验、真实数据学习与正常 EOS、目标 CUDA BF16 和 v4.1.111 历史学习证据保持。

## EC-118 · CPU float64 中心位移投影近抵消低字恢复

当前 Linux CPU 新增2项通过、相关58项（57通过、1 CUDA跳过、0失败/错误）；未重跑全量。

- 目标 Windows/Python3.11/实际 NumPy：执行 `tests.geometry_metrics.TestSurfaceMetrics.test_center_projection_cancellation_preserves_normal_gap`、`tests.geometry_metrics.TestVolumeMetrics.test_center_projection_cancellation_preserves_disjoint_thin_material`，完整 `tests.geometry_metrics tests.fixed_evaluation`，最终统一 `test_core`。核对真实相消、乘积低字、正负方向、轴置换、宽二进制尺度、相同轴与正常距离、真实材料首覆盖、原筛选与取消；目标 NumPy einsum/ldexp 与 Python fsum 的实际行为待验。
- DESIGN §7.1–7.3：共享 `_center_projection` 普通 einsum 结果在候选带外原样保留；有界候选为投影绝对值不超过最大中心差分量乘16个 float64 eps 且含异号非零乘积。候选用标准 Dekker TwoProduct 的尾数乘积及 fsum，指数跨度<=900使用共同工作单位，否则使用物理单位低字；范围不确定保留原结果。此为内部计算策略，不是几何接触容差、板数限制或新配置。中心差已经舍入、相对旋转及点投影内部误差、极端次正规/宽指数低字下溢及最终非候选舍入未由本轮处理，不承诺任意输入正确舍入。原 EC-117 最终盒面低字恢复继续启用。
- 实际旋转薄板诊断（g=1，极小正容差，K=513）：旧完整 C/Q/F=1、平均距离0、IoU=0.49255952380952384；新 C/Q/F=0、平均距离6.133173666733497e-19、IoU=0。此为人为宽尺度测试，不代表真实工业对象尺寸分布或实际学习收益。目标用真实数据和默认积分规则测中心投影候选密度、额外临时数组及 fsum 调度、CPU RSS、评价时延、整网训练评价开销；本轮未测性能，不承诺加速。EC-113未完成联合回归、目标 CUDA BF16、真实工业学习/正常 EOS 及全部旧待验、v4.1.111历史学习证据保持。

## EC-119 · CPU float64 非共享相对旋转轴近抵消低字恢复

- 当前 Linux CPU 相关60项（59通过、1 CUDA跳过），两项新增功能测试通过。入口 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation`；特别核查 `TestSurfaceMetrics.test_relative_rotation_cancellation_preserves_thin_axis_coupling`、`TestVolumeMetrics.test_relative_rotation_cancellation_preserves_material_first_cover`。目标 Windows/NumPy 下复核异号乘积尾字、近正交/共享轴身份、符号置换、宽指数、点/板分块与独立首覆盖计数；保持全部既有几何与固定评价回归。
- 真实工业旋转板分布下评估候选密度、CPU 评价时延、补偿临时数组和整体资源；无本轮性能基准，不承诺加速。不恢复后续局部采样点积或中心差已丢失的精度，也不保证任意极端指数正确舍入。
- 未执行全量 test_core、目标 CUDA BF16 正式评价/训练、真实工业学习与正常 EOS、默认容量资源、真实 TensorBoard/第三方 PLY；EC-113 联合回归及全部原有效待验依原统一顺序继续，不要求用户本轮验证。

## EC-120 · CPU float64 局部采样点投影与盒面组合残差低字恢复

- 当前 Linux CPU 新增2项通过、相关62项（61通过、1 CUDA跳过）。目标 Windows/Python3.11/NumPy 执行 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation`，重点核对 `TestSurfaceMetrics.test_local_projection_tails_preserve_normal_and_face_distances` 与 `TestVolumeMetrics.test_local_projection_tails_preserve_material_first_cover`。验证浮点乘积尾字、中心抵消、符号反转、同平面正负盒面、宽指数、共享轴、点/板分块、真实PCG64首覆盖以及原保守筛选/协作取消。
- DESIGN §7.1–7.3：共享窄相位以实际存储三项乘积、中心位移和有符号−half 的共同补偿和恢复近抵消，不改变阈值、样本和积分。已舍入中心差、旋转系数及局部点自身的误差不在本轮范围；非候选与超宽/次正规边界不保证全域正确舍入。独立 Fraction 算例用于证明故障，不代表真实工业发生率。
- 目标实际旋转板分布和正式积分配置测量候选密度、筛选的点×板块临时矩阵、4096候选工作组、索引/尾字内存、fsum调度、CPU RSS、整体评价时延；本轮未测性能，不承诺加速。全量 test_core、目标 CUDA BF16、真实工业学习和正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归以及原有全部待验保留。按 README §7 / DESIGN §11.2 集中执行，不要求用户本轮验证。

## EC-121 · CPU float64 中心坐标相减低字与近抵消投影联合恢复

- 当前 Linux CPU 新增2项通过，相关64项（63通过、1 CUDA跳过、0失败/错误）。目标 Windows/Python3.11/NumPy 执行 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation`，重点核对 `TestSurfaceMetrics.test_center_subtraction_tails_preserve_normal_gap` 和 `TestVolumeMetrics.test_center_subtraction_tails_preserve_disjoint_material`，涵盖原中心差 FastTwoSum 低字、两种减法幅值顺序、正负号、共享轴、共同平移、实际乘积尾字、宽指数、完整中面与 PCG64 材料首覆盖；统一 `test_core` 及原保守筛选/取消回归。
- DESIGN §7.1–7.3：共享 `_local_transform` 仅在原中心投影近抵消候选内从实际存储源/目标中心恢复相减低字；复用尾数 TwoProduct 与 fsum，原高/低中心差的最多六项乘积联合求和。保留普通中心投影、零尾字原路径和 EC-117–120。此轮不保留投影输出的第二个字至后续局部采样/盒面，不修复非候选、不可表示中心差及所有超宽指数/次正规舍入问题。
- 实际正式尺度分布下测候选密度、目标块小型临时数组、CPU RSS 和完整评价时间；未测本轮性能，不承诺加速。全量 test_core、目标 CUDA BF16、真实工业学习/正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归和原有效待验保持。按 README §7 / DESIGN §11.2 集中执行，不要求用户本轮验证。

## EC-122 · CPU float64 中心投影残差字贯通中面与材料窄相位

- 当前 Linux CPU 新增2项通过，直接相关66项（65通过、1 CUDA跳过、0失败/错误）。目标 Windows/Python3.11/NumPy 执行 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation`，重点核对 `TestSurfaceMetrics.test_center_projection_residual_reaches_surface_narrow_phase`、`TestVolumeMetrics.test_center_projection_residual_reaches_material_first_cover`。覆盖符号/共享轴置换、实际中心乘积低字、宽尺度、板级和 tile 筛选、点/板块、PCG64首覆盖、原取消及固定评价恢复；统一重跑 `test_core`。
- DESIGN §7.1–7.3：保留原中心投影高字和一个残差字，评分近残差候选统一处理原中心两字与局部乘积/盒面，候选筛选区间保守扩大。不改阈值或几何积分。非候选、不可表示中心差、超宽指数/次正规、已舍入相对旋转及采样点的数值边界仍在，不保证全域正确舍入。
- 实际旋转板分布及正式积分规则下评估每目标额外24字节缓存、非单位轴的补偿归约、候选密度、CPU RSS、整体评价和正式训练时延。本轮无性能基准。目标 CUDA BF16、真实工业学习与正常 EOS、默认容量、TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部既有待验继续保留，按 README §7 / DESIGN §11.2 集中实测。无需用户现在逐轮验证。

## EC-123 · CPU float64 相对旋转残差字贯通中面与材料窄相位

- 当前 Linux CPU 新增2项通过，直接相关68项（67通过、1 CUDA跳过、0失败/错误）。目标 Windows/Python3.11/NumPy 执行 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation`，重点核对 `TestSurfaceMetrics.test_relative_rotation_residual_reaches_surface_narrow_phase`、`TestVolumeMetrics.test_relative_rotation_residual_reaches_material_first_cover`，共享轴、相对旋转/中心两字抵消、正负方向、宽尺度、板级和点 tile 保守下界、分块及实际 PCG64 首覆盖。统一重跑 `test_core`。
- DESIGN §7.1–7.3：非共享轴相对旋转残差及中心残差与局部点、盒面联合补偿。保留精确共享轴身份和正式积分规则；非候选、不可表示数值、超宽指数/次正规、采样点已舍入及两字有限精度仍不保证全域正确舍入。
- 在真实旋转板分布及正式积分配置下测每目标额外72字节相对旋转低字缓存（另有 EC-122 的24字节中心低字）、补偿准备/候选密度、临时数组、CPU RSS 与正式评价时延。本轮没有性能基准。目标 Windows/CUDA BF16、真实工业学习与正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部既有待验保持，按 README §7 / DESIGN §11.2 统一实测。无需用户本轮单独验证。

## EC-124 · CPU float64 宽指数补偿的精确二进制归约回退

- 当前 Linux CPU 新增2项通过，直接相关70项（69通过、1 CUDA跳过、0失败/错误）。目标 Windows/Python3.11/NumPy 运行 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation`，重点核对 `TestSurfaceMetrics.test_wide_exponent_compensation_preserves_subnormal_surface_gap` 与 `TestVolumeMetrics.test_wide_exponent_compensation_preserves_material_first_cover`，包括宽指数抵消、最终次正规舍入、实际 PCG64 首覆盖、分块及正常积分。统一执行 `test_core`。
- DESIGN §7.1–7.3：仅针对已有补偿候选的宽指数跨度（>900）或最终次正规舍入风险；用 Python 内置任意精度整数按实际 float64 操作数精确合并有符号 dyadic 乘积/加项，再一次舍入。不恢复已经丢失的源采样、中心或旋转两字之外的信息，不修改候选带、几何容差或积分规则，不保证整个几何链对任意极端输入全域正确舍入。真正超出 float64 的值不伪造有限恢复。同号极小项仅在已经进入候选的次正规边界允许归约。
- 回退为短向量逐候选运算，不引入新的外部依赖、全局缓存或模型参数。目标实测真实板分布的回退频率、CPU RSS 与整体评价时间；本轮没有性能基准。极端次正规算例是独立 FP64 评价诊断，不是符合训练 FP32 尺寸范围的工业数据或学习证据。目标 Windows/CUDA BF16、真实工业学习及正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归、所有原有效待验保留，按 README §7 / DESIGN §11.2 统一执行。

## EC-125 · CPU float64 PLY 完整世界角点抵消与次正规恢复

- 当前 Linux CPU 新增2项通过、直接相关79项（78通过、1目标CUDA跳过、0失败/错误）。目标 Windows/Python3.11/NumPy 执行 `py -3.11 -m unittest -v tests.inference_exports tests.geometry_metrics tests.fixed_evaluation`，重点核对 `TestPLYGeometry.test_complete_corner_cancellation_survives_ply_export`、`test_vertex_range_recovery_and_true_overflow`。验证实际 PLY 中面/实体顶点、完整尺寸的精确半因子、符号、分块/索引/着色、次正规舍入及真实超范围拒绝。继续执行第三方 PLY 读回与统一 `test_core`。
- DESIGN §10.2：普通 float64 顶点路径保持；仅选中近抵消、有效次正规或非有限中间坐标，使用原中心、旋转和完整尺寸一次舍入的二进制整数归约。EC-124 评价原语仅抽取共用，不改变评分规则及原候选。非候选普通舍入、double 绝对坐标本身不能区分的顶点、源参数精度及真正超范围仍受原表示边界限制。本轮没有对几何作拟合、平移、裁剪或网格修改。
- 在真实工业旋转、尺寸和板数分布下实测选中候选比例、4096板导出块的临时掩码/索引、Python 整数归约、CPU RSS 与导出时延；本轮未测性能，不承诺加速。目标 Windows/CUDA BF16、真实工业学习与正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归、全部原有效待验均保留，按 README §7 / DESIGN §11.2 统一执行。无需用户本轮独立验证。

## EC-126 · CPU float64 三轴次正规欧氏距离一次舍入

- 当前 Linux CPU 新增2项通过、直接相关81项（80通过、1目标CUDA跳过、0失败/错误）。目标 Windows/Python3.11/NumPy 执行 `py -3.11 -m unittest -v tests.geometry_metrics tests.fixed_evaluation tests.inference_exports`，重点核对 `TestSurfaceMetrics.test_tiny_three_axis_norm_rounds_once_in_surface_scoring`、`test_tiny_reference_diameter_rounds_once_with_block_pruning`；确认极小范数的两种舍入方向、最低正规 binade、普通及零轴路径、真实中面命中及参考直径、保守剪枝和分块。统一执行 `test_core`。
- DESIGN §7.1：只针对原范数正且小于 2×float64 tiny、三轴均非零的候选，从实际存储分量的最小次正规整数单位平方和一次舍入，不改变正式几何距离、参考直径、容差及积分定义。非候选普通舍入、已舍入坐标/半尺寸、源参数和不可表示数值保持原数值边界；不宣称全域正确舍入。
- 在真实板数/尺寸/旋转分布和正式评价配置下测普通候选扫描、极小候选整数归约、临时数组、CPU RSS 和评价耗时；本轮未测性能。极端次正规量不是实际学习质量证据。目标 Windows/CUDA BF16、真实工业学习/正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部旧待验保持，按 README §7 / DESIGN §11.2 统一执行。无需用户本轮独立验证。

## EC-127 · Decoder 历史中心差低字与法向投影联合补偿

- Linux CPU 新增两项定向功能测试通过，相关85项（82通过、3 CUDA跳过，0失败/错误）：`tests.incremental_decoder.TestDecoderMath.test_history_center_subtraction_tail_and_joint_product_cancellation`、`test_history_center_subtraction_tail_in_actual_incremental_relation_bias`。目标 Windows/Python3.11 先执行 `py -3.11 -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`，完整测试按 `test_core` 统一执行。
- 目标 CUDA/BF16：使用同一正常尺度 FP32 存储中心和真实 6D 旋转，在 GPU 上核对独立高精度参考的投影值、符号、真零、法向翻转、自关系、历史顺序；验证两条法向特征与实际注意力、中心/旋转 VJP、跨步梯度、冻结与 checkpoint。原有 CUDA 整网 BF16 和正式监督入口继续执行。极接近抵消例以设备实际存储 normal 为参考，不假定跨后端位级一致。
- DESIGN §4.2：原中心差与范数、法向夹角及正式七维关系、BOS、固定 K/V、历史增长均保留。低字是无梯度数值元数据，VJP 仍通过 live FP32 差和普通双线性点积；只对既有近抵消、安全共同单位候选联合恢复，非候选、下溢乘积、极宽指数跨度、不可表示结果、真实 FTZ、普通梯度乘积舍入保持原数值边界。不是全域精确点积，也不是学习质量证据。
- 实测默认容量、长历史下额外 FastTwoSum、尾字乘积及补偿张量的显存和时延（前向、完整反向和重算）；没有新增持久缓存或主机同步，本轮未测资源，不承诺加速。真实工业数据、正常 EOS、学习、默认容量、Windows/CUDA、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部此前未验事项均保持，不要求用户本轮独立验证。

## EC-128 · Decoder 历史法向投影宽指数精确抵消残差恢复

- 当前 Linux CPU 新增两项定向测试通过；相关87项（84通过、3 CUDA跳过、0失败/错误）。详见 CONSTRUCTION_REPORT.md。目标 Windows/Python3.11/CUDA BF16 执行 `py -3.11 -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`，重点核对 `TestDecoderMath.test_wide_history_projection_preserves_exact_pair_residual` 与 `test_wide_history_projection_in_actual_incremental_relation_bias`。CUDA 应以实际设备存储法向及中心为参考，验证正负、轴置换、真正零、正常尺度中心、非零宽指数第三项、原中心低字安全隔离、双线性 VJP、真实 BOS/ADD、跨步梯度及 checkpoint。次正规算例的 FTZ 行为单列记录，不假定跨后端逐位一致。
- DESIGN §4.2：仅在原有限异号近抵消候选中验证恰一个乘积超共同单位安全跨度且另两项的高/低字分别精确互抵；若无有效中心差尾字，恢复第三项原物理 FP32 乘积。不改变正式七维关系、缓存及监督。未精确抵消的主导项、附加非零中心差低字的宽指数行、其他超跨度与不可表示结果、普通梯度乘积舍入仍受旧边界，不保证全域正确舍入。
- 真实默认容量、长历史及目标 CUDA 评估新增候选掩码、两词判定与归约的临时显存、前向/反向/重算耗时及真实触发率。本轮未测资源，不承诺加速。按 README §7 / DESIGN §11.2 集中执行全量 test_core、Windows/CUDA BF16、真实工业学习与正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部此前有效待验。v4.1.111 历史学习证据保留，不要求用户本轮独立验证。

## EC-129 · Decoder 历史法向投影宽指数下不等乘积尾字恢复

- 当前 Linux CPU 最终7项定向测试全部通过（新增2项）；完整 `tests.incremental_decoder` 子进程40秒超时，未完成。目标 Windows/Python3.11/CUDA BF16 统一执行 `py -3.11 -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`，重点核对 `test_wide_history_projection_recovers_unequal_product_tails` 和 `test_wide_unequal_product_tails_in_actual_incremental_relation_bias`。实际设备存储法向/中心作为独立高精度参考，检查主导高字相等而尾字不同、相邻指数、轴置换、符号、宽尺度、精确互抵第三项及 EC-127 有效低字隔离、双线性 VJP、真实关系偏置、跨步梯度和 checkpoint。
- DESIGN §4.2/§8.3：有限异号近抵消、恰一项超跨度、两主导高字互抵且无有效中心差低字，恢复严格大于 FP32 最低正规值的有限不等尾字和。非等高字、宽跨度有效中心低字、次正规/最低正规边界、不可表示、真实 FTZ、普通梯度舍入仍走原边界。
- 目标默认容量和长历史实测新增掩码、低字和及物理单位恢复的前向/完整反向/重算耗时、临时显存和真实触发率。本轮未测资源，不承诺速度或学习改善。按 README §7 / DESIGN §11.2 集中执行全量 test_core、真实工业学习及正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 联合回归及全部此前有效待验。历史 v4.1.111 学习证据保持，无需用户本轮独立验证。


## EC-130 · Decoder 历史法向投影宽跨度中心差低字的联合精确归约

- Linux CPU 新增2项及直接相关15项回归均通过；未执行完整 incremental_decoder、set_supervision、generation、test_core 或实际训练。目标 Windows/Python3.11/CUDA 统一运行 `py -3.11 -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`；重点 `test_wide_center_tail_joint_projection` 与 `test_wide_center_tail_in_actual_incremental_relation_bias`，检查实际存储法向、中心差低字、六项联合真零/非零、符号与轴置换、整数位模式、FP32/BF16 checkpoint、真实关系偏置及完整跨步梯度。
- CUDA 验证 int64 bitcast、scatter_add_、位移/进位及舍入边界；原浮点候选检测的 FTZ、次正规中心差/输出、设备实际梯度及溢出边界仍待实测。仅原有限异号且有效中心低字无法用原有界联合补偿的候选使用精确归约，不覆盖其他非候选。
- 目标默认容量/长历史实际测量新增 `nonzero` 同步（包括空候选）、候选率、最多4096行的局部整数归约及完整索引缓冲、scatter/carry 开销、显存与 checkpoint 重算；未承诺加速、显存收益或学习改善。全部此前待验与 P5 按 DESIGN §11.2 统一完成，无需本轮用户分散验证。

## EC-131 · Decoder 历史法向投影极小乘积联合一次舍入

- Linux CPU 新增2项和直接相关18项功能回归全部通过（18.308秒，无失败/错误/跳过）。目标 Windows/Python3.11/PyTorch2.10.0 cu128 统一执行 `py -3.11 -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`，重点核对 `test_tiny_history_projection_rounds_joint_products_once` 与 `test_tiny_joint_projection_reaches_actual_history_relation_bias`。按实际设备存储位模式核对同号累积、异号真零、舍入中点、次正规与最低正规、中心尾字、三/六项联合、非连续广播及跨4096候选分块、双线性一二阶导数和真实跨步/检查点。
- 直接精确归约和数值选择可保留选中行的 FP32 存储位模式；当前 CPU 人为启用 FTZ 的局部诊断中，正常因子半次正规乘积的联合输出位模式仍为1（含需梯度路径）。这不表示目标 CUDA FTZ 已解决。实际历史中心相减、原候选的浮点判断、abs、MLP、SDPA 及梯度乘加仍服从后端行为。特别是最小 FP32 次正规关系偏置无法由 BF16 SDPA mask 表示；新测试观察 FP32 关系 MLP 输出与其 VJP，不宣称最终 BF16 注意力输出具有对应非零差异。若目标原生后端冲刷，单列实际失败阶段，不伪造结果或擅改正式精度。
- DESIGN §4.2/§8.3：保留普通、原有界补偿、EC-128/129 与 EC-130 既有修复。仅有限小和/原混合近抵消且有极小乘积、有效中心尾字的小和、部分浮点比较漏检尾字，或已选补偿结果接近次正规边界且乘积格点允许的候选复用精确归约。其他未选宽跨度、已丢失的坐标/旋转精度及真实非有限/不可表示仍受原边界；不保证全域正确舍入或任意后端梯度。
- 目标默认容量及真实长历史测量额外位模式扫描、非连续/广播潜在复制、候选密度、索引/整型工作区、CUDA nonzero 同步及 checkpoint 前后向吞吐/显存。本轮无性能基准。正式全量 test_core、真实工业学习/正常 EOS、Windows/CUDA BF16、TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部旧待验继续保留；无需用户本轮逐项验证。

## EC-132 · Decoder 历史法向投影宽跨度非互抵主导乘积的联合精确归约

- Linux CPU 新增2项及直接相关21项通过（12.146秒）。目标 Windows/Python3.11/CUDA 统一运行 `py -3.11 -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`，重点核对 `test_wide_history_projection_nonopposite_high_words`、`test_wide_nonopposite_products_in_actual_incremental_relation_bias`。使用实际设备存储 6D 法向与中心，验证非互抵主导高字、远第三项决定中点、中心差低字、符号/轴置换、非连续广播及4096工作块、整数精确舍入、真实关系 MLP、完整跨步梯度、FP32/BF16 checkpoint。独立 Fraction 参考不得经 binary64 中间舍入决定 FP32 中点。
- DESIGN §4.2/§8.3：仅扩展原有限异号近抵消且超共同单位跨度、未被既有快捷路径证明的候选；其他普通/有界/非有限路径不变。目标 CUDA int64 bitcast/scatter/carry、实际候选检测与 FTZ、原生 abs/MLP/SDPA、BF16 表示及 live 梯度按既有待验执行；不宣称全域正确舍入。
- 实测新增候选率、已有 nonzero 同步、候选索引/广播复制/最多4096行整数工作区、长历史前后向及 checkpoint 重算耗时和显存；本轮未测资源，不承诺加速或学习改善。正式全量 test_core、真实工业数据学习及正常 EOS、默认容量、Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、EC-113 未完成联合回归和全部旧待验按 README §7 / DESIGN §11.2 集中实测，不要求用户本轮单独验证。

## EC-133 新增 / 继续待验证

- 目标 Windows/Python 3.11/CUDA BF16 随 `tests.incremental_decoder`、`test_core` 与 README §7 统一运行原普通/近抵消/中心低字/宽跨度/次正规路径，尤其非连续广播 gather、动态候选索引、块间原行号回写、GPU 位模式/FTZ、原完整梯度与非重入 checkpoint。CPU 新增2项及相关23项已通过；不是目标设备验收。
- 实际长历史的候选分布、零候选与密集候选、短前缀/多块、`nonzero` 的一次/两次 host-device 同步、动态索引、FP32 工作区及 allocator 峰值/实际整网训练与生成吞吐统一实测。4096仅约束单补偿工作块，不是整网峰值或板数限制；短前缀 CPU 个别场景略慢，未承诺 GPU 加速。
- EC-01 至 EC-132 所有既有待验（目标 CUDA/Windows、完整模块与全量回归、真实 TensorBoard、第三方 PLY、真实工业数据、P5 学习/正常 EOS 和默认容量资源）继续保留。无需用户本轮单独验证。

## EC-134 · 平衡 EOS BCE 极小组归约与阶段权重范围保护

- Linux CPU 新增2项通过；完整 `tests.set_supervision` 41项（40通过、1目标 CUDA BF16 跳过、0失败/错误，12.777秒）。目标 Windows/Python3.11/CUDA BF16 统一执行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_balanced_eos_joint_tail_and_stage_weight`、`test_real_weighted_eos_tail_reaches_training_loss` 及既有真实 CUDA BF16；后一新增测试的真实网络校准当前为 CPU FP32/BF16，目标设备需用实际 CUDA 存储 logits、正式训练 loss 与 VJP 作相同独立参考核对。
- 检查 `frexp/ldexp/exp` 的目标设备、次正规及 FTZ 行为、极小 ADD/EOS 平衡组均值、有效阶段权重恢复、真零和非有限传播；仅全部有限负尾且原未加权/加权值处于风险带时恢复，不宣称全域正确舍入或已解决任意极小系数梯度、Plate loss、混合尺度/近中点问题。若原生后端冲刷，明确失败阶段，不伪造有限结果、不降正式精度。
- 实测普通路径中性候选计算、局部指数归约/数值选择及真实长序列资源、日志语义（舍入后的未加权 metric 可能为0而真实加权项非零）、实际训练学习与正常 EOS。未测本轮开销，不承诺速度或学习收益。原 EC-01 至 EC-133 全部待验、完整 test_core/CLI、真实 TensorBoard/第三方 PLY、真实工业数据、默认容量及 P5 按 README §7 / DESIGN §11.2 集中实测，无需本轮用户单独验证。

## EC-135 · 匹配后 Plate 均值与阶段权重范围保护

- Linux CPU 新增两项通过；完整 `tests.set_supervision` 43项（42通过、1目标CUDA BF16跳过、0失败/错误）。目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_weighted_plate_mean_preserves_subnormal_matched_cost` 和 `test_real_weighted_plate_tail_reaches_training_loss`；后一项 CPU 两精度校准需在 CUDA 以同一 live/checkpoint 路径及实际存储代价扩展核对；首项已有 CUDA 条件分支。
- 核对 FP32 次正规代价、`frexp/ldexp`、真实 FTZ、非有限传播、接近最近偶数舍入中点、混合尺度均值、真实有效阶段权重、原匹配与完整跨步 VJP。未加权 metric 可舍入为零而加权 loss 非零，不用 metric 重建已恢复的损失。仅恢复匹配后有限代价的次正规样本均值，不声称修复更早角点/厚度损失或全部次正规算术。
- 实测非单位 Plate 权重多板样本的候选率、O(N) 设备工作区、前后向/重算、日志及默认容量资源。单位权重与单板原路径保持。本轮未测性能或真实学习。EC-01 至 EC-134 全部原有效待验、全量 test_core/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、工业数据、正常 EOS、P5 与默认容量按 README §7 / DESIGN §11.2 集中完成，无需本轮单独验证。


## EC-136 · D4 薄板角点差原始乘积残差恢复

- Linux CPU 新增2项及完整 `tests.set_supervision` 45项（44通过、1目标 CUDA BF16 跳过）通过。目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_narrow_rotated_corner_products_preserve_hungarian_and_vjp`、`test_real_narrow_rotated_width_residual_reaches_prediction_head`；两项新专项目前使用 CPU 张量与 CPU autocast，需在目标 CUDA 扩展相同实际存储几何、矩阵/Hungarian、D4 等价及完整双板监督/反向独立参考。
- 目标设备 `nonzero`、高级索引、原整数六乘积 `scatter_add_`、位模式与 nearest-even、真实 FTZ、零/少量/密集候选及分块一致性；测量矩阵每 tile 的同步、索引与单工作块资源、长序列匹配和训练吞吐。正常局部尺度近零候选、精确半尺寸之外不宣称全域精确；后续范数和损失仍遵循原 FP32 表示边界。
- 全部 EC-01 至 EC-135 原有效待验、完整 test_core/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、工业数据、正常 EOS、P5 与默认容量按 README §7 / DESIGN §11.2 集中完成，无需本轮用户单独验证。

## EC-137 · D4 次正规角点径向代价与解析梯度恢复

- Linux CPU 新增2项及完整 `tests.set_supervision` 47项（46通过、1目标CUDA BF16跳过、0失败/错误，15.881秒）。目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_subnormal_corner_norm_uses_unrounded_radial_and_vjp`、`test_real_subnormal_corner_radius_reaches_center_head`，两项新测试当前是 CPU/CPU autocast 诊断，目标设备扩展对应张量与真实 head/checkpoint；按实际存储分量核对二次/线性边界、精确中点、符号、真零、D4、全局 Hungarian、普通 beta 的极小方向、实际 loss/中心 VJP。
- 目标 CUDA 复核 `frexp/ldexp`、除以2**-126、次正规几何相减、实际 head bias/梯度及 FTZ、宽候选中混合极小普通角点、近最低正规 binade 及近中点；若原生后端冲刷，记录实际失败阶段，不伪造结果，不降正式精度。不保证所有中点正确舍入，原先已丢失的坐标、后续四角均值、次正规上游和非候选边界仍保持。
- 实测普通 beta 匹配后活图新增 O(N) 候选/VJP 工作区和重算、极小 beta matrix tile 内工作区、目标设备资源及实际学习。本轮不承诺速度或学习收益。全部 EC-01 至 EC-136 有效待验、全量 test_core/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量按 README §7 / DESIGN §11.2 集中执行，无需本轮用户单独验证。

## EC-138 · D4 极小径向代价的四角联合归约恢复

- Linux CPU 新增2项及完整 `tests.set_supervision` 49项（48通过、1目标CUDA BF16跳过，20.040秒）。目标 Windows/Python 3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_tiny_d4_mean_recovers_before_physical_rounding`、`test_real_tiny_d4_mean_reaches_prediction_heads`；新增测试当前为 CPU 与 CPU autocast，目标设备须扩展相同实际存储几何、普通 beta、混合线性/二次、小损失近中点、D4 和全局 Hungarian、真实双板 N+1 加权损失及中心/旋转预测头 VJP。
- 复测 GPU `frexp/ldexp`、原角点相减与候选的次正规数/FTZ、候选压缩及索引回写、不同 pair tile 和真零/非有限行为。当前公共单位归约不保证全域正确舍入；不修复更早角点差、wide sentinel 或已量化梯度。若 CUDA 冲刷，记录实际失败阶段，不降正式精度。
- 目标实际重复/近重合板率、每 tile 候选 `nonzero` 同步、候选索引及4096四角工作块、默认容量整网前后向与 checkpoint 重算、真实学习及正常 EOS 均待验。本轮未测性能，不宣称加速。全部 EC-01 至 EC-137 有效待验、完整 test_core/CLI、真实 TensorBoard/第三方 PLY、真实工业数据、P5 按 README §7 / DESIGN §11.2 集中完成，无需用户本轮逐项验证。

## EC-139 · D4 选中角点极小代价的阶段权重联合恢复

- Linux CPU 新增2项通过，完整 `tests.set_supervision` 51项（50通过、1目标CUDA BF16跳过、0失败/错误，19.327秒）。目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_stage_weight_recovers_unrounded_selected_corner_mean` 与 `test_real_stage_weight_recovers_zero_stored_corner_mean`。新增专项当前使用 CPU/CPU autocast；目标 GPU 扩展实际存储几何、单/多板、D4、原矩阵/匹配/日志、普通和 extended 路径、实际阶段加权值及完整双板 N+1 的中心/旋转预测头 VJP。
- 目标设备核对 `frexp/ldexp`、实际存储 FP32 权重>1 的候选、2**-160 公共工作单位、次正规/FTZ、真零/非有限、已存储厚度与普通行合并、真实设备存储几何的独立参考。原舍入匹配并列与 D4 首最小不变；非候选、早期已丢失的角点差/厚度和近中点不宣称全域恢复。若 CUDA 冲刷，记录实际失败阶段，不降正式精度。
- 在真实板数、近重合分布及阶段权重下核对已同步 CPU 矩阵的 O(N) 预筛、候选匹配后工作区、前后向和 checkpoint 重算、实际整网显存/耗时及学习；本轮未测性能。全量 test_core、training_engine、完整 CLI、Windows/CUDA、真实 TensorBoard/第三方 PLY、工业数据、默认容量、正常 EOS、P5 及 EC-01 至 EC-138 全部原有效待验保持。按 README §7 / DESIGN §11.2 集中完成，无需用户本轮逐项验证。

## EC-140 · 选中厚度极小代价与阶段 Plate 权重联合恢复

- Linux CPU 新增2项通过，完整 `tests.set_supervision` 53项（52通过、1目标CUDA BF16跳过、0失败/错误，26.158秒）。目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_stage_weight_recovers_unrounded_selected_thickness`、`test_real_stage_weight_recovers_zero_stored_thickness`；当前专项为 CPU / CPU autocast，目标 GPU 用实际设备存储厚度、角点、原矩阵/匹配、未加权日志、加权总损失及真实 N+1 厚度预测头 VJP 复核。
- 目标设备确认 `frexp/ldexp`、次正规权重和厚度差、线性/二次分支、宽 h0、2**-160 工作单位、真零、近舍入中点、原 public 成本及匹配并列、原解析反向/FTZ；若设备原生冲刷记录实际失败阶段，不降正式精度。不保证全域正确舍入，不恢复更早已丢失的差值、矩阵量化信息或非候选。
- 实测真实阶段权重和近重合分布、既有 CPU 预筛及匹配后 O(N) 工作区、前后向/重算时延和整网显存。无本轮性能或学习基准。目标 Windows/CUDA、全量 test_core、training_engine、CLI、真实 TensorBoard/第三方 PLY、实际工业数据、正常 EOS、P5、默认容量与 EC-01 至 EC-139 全部原有效待验保持，按 README §7 / DESIGN §11.2 统一完成。

## EC-141 · 阶段 Plate 极小均值系数的厚度解析反向恢复

- Linux CPU 新增2项通过；完整 `tests.set_supervision` 55项（54通过、1目标CUDA BF16跳过、0失败/错误，29.004秒）。目标 Windows/Python3.11/CUDA BF16 统一执行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_stage_mean_thickness_vjp_preserves_tiny_coefficient`、`test_real_tiny_stage_mean_thickness_vjp_reaches_head`，将相同实际存储几何、h0、权重和真实双板 FP32/BF16 checkpoint 监督扩展至 CUDA 核对。
- 目标设备验证 `frexp/ldexp`、次正规及 FTZ、实际存储阶段权重/N、正常/小 h0、线性/二次、正负与零上游、原始前向与日志、原角点梯度及厚度预测头反向。若原生后端冲刷，记录实际失败阶段，不降正式精度；本轮不宣称修复角点/EOS 的极小阶段梯度、任意上游或高阶导数、后续量化及非候选。
- 测量候选实际发生率、O(N) 反向工作区、前后向/重算时延及整网显存；本轮未测性能或实际学习。EC-01 至 EC-140 全部原有效待验、完整 test_core、training_engine、CLI、目标 Windows/CUDA、真实 TensorBoard/第三方 PLY、实际工业数据、正常 EOS、P5 和默认容量按 README §7 / DESIGN §11.2 集中验证，无需本轮用户逐项验证。

## EC-142 · 平衡 EOS 极小组系数的解析反向恢复

- [ ] 目标 Windows/Python 3.11/CUDA BF16：复测实际存储阶段权重/(2N) 次正规路径、frexp/ldexp、FTZ、Softplus 极负尾部及非有限保护；重点核对 `TestPlateSetMath.test_balanced_eos_stage_vjp_preserves_subnormal_group_coefficients`（含可用 CUDA 条件分支）及 `TestRealSampleSupervision.test_real_subnormal_eos_group_vjp_reaches_fp32_head` 的目标设备实际 FP32 预测头与 BF16 checkpoint 梯度。CPU 已通过直接相关57项（56通过、1目标 CUDA BF16 跳过）。
- [ ] 整网真实数据训练、默认容量资源/时延、完整 test_core、training_engine 和 CLI 按原统一入口实测；本轮未测性能或真实学习。不因 CPU 数值修复删除 EC-01 至 EC-141 的有效待验或 v4.1.111 历史证据。正常阶段系数下其他极端上游、全域正确舍入及任意高阶导数不在本轮修复范围。

## EC-143 · 阶段 Plate 极小四角系数的联合解析反向恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_stage_corner_vjp_preserves_subnormal_coefficients`、`test_real_subnormal_stage_corner_vjp_reaches_fp32_head`，将当前 CPU/CPU BF16 算例扩展到目标设备；CPU 完整监督模块分组59项（58通过、1目标CUDA BF16跳过、0失败/错误）。
- [ ] 核对实际存储阶段权重/(4N)、次正规/FTZ、frexp/ldexp、真零/非有限、普通/half/eighth 单位、线性/二次分支、原始 D4/Hungarian 与加权前向、既有厚度 VJP、选中角点差到中心/旋转/尺寸及实际 FP32 预测头梯度汇合、checkpoint。若设备冲刷，记录实际失败阶段，不降低正式精度；不把选中角点差的单次舍入当作整个梯度图正确舍入。
- [ ] 实际候选率、O(N) 匹配后工作区、默认容量和长历史显存/耗时、真实训练学习和正常 EOS、全量 test_core/CLI、真实 TensorBoard/第三方 PLY、P5 及 EC-01 至 EC-142 全部原有效待验按 README §7 / DESIGN §11.2 集中完成；本轮没有性能或真实学习基准。

## EC-144 · D4/Hungarian 极小角点与厚度联合代价整改

- [ ] 目标 Windows/Python3.11/CUDA BF16 统一运行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_joint_tiny_corner_thickness_cost_preserves_matching`、`test_real_joint_tiny_plate_cost_reaches_training_loss`，将当前 CPU / CPU BF16 校准算例扩展到目标设备。CPU 完整监督模块61项（60通过、1目标CUDA BF16跳过）。
- [ ] 检查实际存储角点/厚度差、两项极小联合值、独立组件与 total、真零及非有限、D4 角点并列及联合首最小、矩阵/Hungarian/分块、普通及 extended 路径、原中心和厚度 VJP、EC-139/140 阶段工作单位及 EC-141/143 联合反向、实际 FP32 head 和 BF16 checkpoint。目标 CUDA frexp/ldexp、FTZ、scatter/gather、where(out=...) 与实际最近偶数边界待验；不保证全域正确舍入，若冲刷记录实际失败阶段，不降正式精度。
- [ ] 实测原候选同步、联合缓冲区（按原 pair tile）、候选率、真实板数下矩阵和整网前后向/重算资源。没有本轮性能或真实学习基准。目标 Windows/CUDA、全量 test_core、training_engine、CLI、真实 TensorBoard/第三方 PLY、工业数据、正常 EOS、P5、默认容量及 EC-01 至 EC-143 全部原有效待验保持，按 README §7 / DESIGN §11.2 集中完成，无需本轮单独验证。

## EC-145 · 匹配后极小 Plate 样本均值与阶段权重的联合恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16：统一执行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_selected_plate_mean_before_physical_rounding`、`test_real_selected_plate_mean_at_unit_stage_weight`，将当前 CPU/CPU BF16 诊断扩展至目标设备。CPU 完整监督模块63项（62通过、1目标CUDA BF16跳过）。
- [ ] 复核实际设备存储几何及 FP32 匹配矩阵、D4/Hungarian 并列、匹配后2**-160工作单位、单位/非单位阶段权重、普通路径与真零、独立样本均值/阶段值、原组件日志、中心/厚度 VJP、真实 checkpoint、frexp/ldexp 与 FTZ；如原生后端冲刷则记录实际失败阶段，不降低正式精度。不保证全域正确舍入，也不恢复更早已丢失的几何量或其他未修复边界。
- [ ] 测量真实多板样本、普通样本预筛和极小候选率、额外 O(N) 选中工作区、整网显存及前后向/重算时间。无本轮性能或真实工业学习基准。全部 EC-01 至 EC-144 有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5及默认容量均按 README §7 / DESIGN §11.2 集中验证，无需本轮用户逐项操作。

## EC-146 · 极小阶段 Plate/EOS 总损失联合归约恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16 统一执行 `py -3.11 -m unittest -v tests.set_supervision tests.training_engine`，重点 `test_joint_tiny_sample_loss_before_final_rounding`、`test_real_selected_plate_mean_at_unit_stage_weight`。当前专项为 CPU / CPU BF16 checkpoint，完整监督模块64项（63通过、1目标 CUDA BF16 跳过）。
- [ ] 复核设备实际存储几何、单/多板、单位和极小阶段权重、正常/极负 EOS logits、两分项独立物理恢复与共同总和、原未加权日志、真零和非有限、原 D4/Hungarian、中心/厚度/EOS VJP 及实际 N+1。核对 `frexp/ldexp`、FTZ、近中点和 CPU 预筛；若设备冲刷，记录实际失败阶段，不降低正式精度。非候选、早期已丢失量和全域正确舍入不在本轮承诺范围。
- [ ] 测量真实数据候选率、标量恢复及单板候选额外 O(N) 工作区、整网前后向/重算资源及实际学习。本轮未测性能或真实工业学习。全量 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5、默认容量及 EC-01 至 EC-145 全部原有效待验按 README §7 / DESIGN §11.2 集中完成。

## EC-147 增补

- [ ] 目标 Windows/Python3.11/CUDA BF16，运行 `tests.training_engine.TestOptimization.test_weight_ema_subnormal_decay_exact_finite_blend` 与 `tests.training_engine.TestOptimization.test_weight_ema_subnormal_decay_real_state_schedule`；复核 CPU/GPU 或跨设备 EMA、stored FP32 位模式、正规/次正规、int64 scatter/carry、guard/sticky、零/符号、预筛、分块、原地存储、warmup/调度与 raw 隔离。默认配置不触发新整数路径。
- [ ] 复测共享 `_exact_six_product_sum` 的 Decoder 历史关系既有专项及实际 FP32/BF16 checkpoint。目标 FTZ 和整网后续运算仍需实测。异常 decay 下的候选率、临时工作区、实际默认容量资源、真实工业学习未测，不将合成算例解释为性能或学习收益。
- [ ] 全量 test_core、训练/CLI、Windows/CUDA、真实 TensorBoard/第三方 PLY、实际工业数据、正常 EOS、P5、默认容量及 EC-01 至 EC-146 全部有效待验保留，按 README §7 / DESIGN §11.2 集中验收。不要求本轮用户单独执行。

## EC-148 · 正常 decay 下 Weight EMA 极小凸组合的联合精确舍入

- [ ] 目标 Windows/Python3.11/CUDA BF16，统一运行 `tests.training_engine.TestOptimization.test_weight_ema_normal_decay_tiny_result_exact_blend`、`tests.training_engine.TestOptimization.test_weight_ema_normal_decay_tiny_real_state_schedule` 和原真实网络默认 EMA 回归。复核实际存储端点、实际 binary64 decay、同/异号及零端点、位模式/次正规/FTZ、补偿后极小残差、近最低正规边界、跨设备和 int64 scatter/carry；若设备原生冲刷记录实际阶段，不降正式精度。CPU 直接相关23项已通过。
- [ ] 目标实际训练核对全状态候选掩码、合并 nonzero、候选内分流/同步、4096行工作区、峰值/时间、跨设备 EMA 与原 pack，真实工业学习、默认容量和正常 EOS。结果带外与原补偿未发现的极小值不承诺全域正确舍入；未测本轮性能或实际学习。
- [ ] 全量 test_core/CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、P5及 EC-01 至 EC-147 全部有效待验保持，按 README §7 / DESIGN §11.2 统一验收，无需本轮单独操作。

## EC-149 · Weight EMA 正常结果的宽指数近抵消精确回退

- [ ] 目标 Windows/Python3.11/CUDA BF16，运行 `tests.training_engine.TestOptimization.test_weight_ema_wide_normal_cancellation_exact_fallback`、`tests.training_engine.TestOptimization.test_weight_ema_wide_normal_cancellation_real_state` 及真实默认 EMA 网络回归。复核正常 decay 的实际 binary64 系数、FP32 存储端点、原候选带、公共指数跨度、正常正负残差和极远 sticky 的 nearest-even；核对跨设备、次正规/FTZ、int64 scatter/carry、原 pack、原位及独立快照。CPU 25项相关回归通过。
- [ ] 实测异常 wide decay 下的实际候选率、原压缩及双字安全失败分流、额外精确4096行工作区、设备同步、默认容量及真实工业训练；不宣称全域正确舍入、性能或学习提升。
- [ ] 全量 test_core/CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、P5及 EC-01 至 EC-148 全部原有效待验保持，按 README §7 / DESIGN §11.2 集中完成，无需本轮单独验证。

## EC-150 · Weight EMA 近抵消候选统一精确归约

- [ ] 目标 Windows/Python3.11/CUDA BF16，统一运行 `tests.training_engine.TestOptimization.test_weight_ema_safe_word_cancellation_rounds_sticky_once`、`tests.training_engine.TestOptimization.test_weight_ema_safe_word_cancellation_real_scheduled_state` 及原真实默认 EMA 网络回归，复核 2**-72 至 2**-75 系数、存储端点位模式、近中点、次正规/FTZ、跨设备、整数归约、分块、pack、调度和独立快照。CPU 27 项相关回归已通过。
- [ ] 目标设备测量原近抵消/极小候选率、整数路径替代原双字补偿后的实际工作区峰值及耗时，重点默认 decay 和异常 decay；不将块上限当作总峰值，不宣称性能或学习收益。不要求非候选全域正确舍入。
- [ ] EC-01 至 EC-149 全部原有效待验、完整 test_core / CLI、真实 TensorBoard、第三方 PLY、真实数据、正常 EOS、P5、默认容量与资源实测保持，按 README §7 / DESIGN §11.2 统一完成。无需本轮分散验证。

## EC-151 · Weight EMA 主系数舍入为 1 的对称端点更新恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16，统一运行 `tests.training_engine.TestOptimization.test_weight_ema_unit_rounded_major_coefficient`、`tests.training_engine.TestOptimization.test_weight_ema_unit_rounded_coefficient_real_state` 及原真实默认 EMA 多阶段网络回归。复核两端系数临界点、binary64 补数双重舍入、实际 FP32 位模式、正负及真零、最低正规/最大有限端点、非连续和跨设备、int64 scatter/carry 地址、次正规/FTZ、同号严格预筛、pack、调度及独立快照。CPU 29项相关回归已通过。
- [ ] 目标设备实测极端 decay 的真实候选率、全状态预筛和4096行精确工作区、默认容量下的峰值及时间；默认 decay 保持普通路径，不宣称性能或真实学习提升。若 FTZ 发生，记录实际后端与失败阶段，不降低正式精度。
- [ ] EC-01 至 EC-150 全部原有效待验、完整 test_core / CLI、真实 TensorBoard、第三方 PLY、真实工业数据、正常 EOS、P5、默认容量与资源实测保留，按 README §7 / DESIGN §11.2 集中完成，无需本轮分散验证。

## EC-152 · Weight EMA 同号局部首次可表示更新的舍入边界恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16，执行 `tests.training_engine.TestOptimization.test_weight_ema_same_sign_first_update_rounding`、`tests.training_engine.TestOptimization.test_weight_ema_first_update_cross_binade_real_state` 及原真实默认 EMA 多阶段网络回归；检查实际 binary64 系数、FP32 位模式、同 binade 首格点、跨 binade 邻距、奇偶中点、正负、次正规/FTZ、非连续、跨设备、整数运算和 radix 工作块、原 pack/调度/独立快照。CPU 31项相关回归已通过；目标设备条件分支未执行。
- [ ] 实测正常/default decay 的全状态整数比较及工作区、跨 binade 近端候选实际发生率、极端普通系数与4096行精确工作块、真实整网显存/耗时及学习。本轮不承诺其余普通插值全域正确舍入、性能或学习收益；若 FTZ 发生，记录实际设备失败阶段，不降低正式精度。
- [ ] EC-01 至 EC-151 全部原有效待验、完整 test_core / CLI、真实 TensorBoard、第三方 PLY、真实工业数据、正常 EOS、P5、默认容量及资源实测保持，按 README §7 / DESIGN §11.2 统一完成。无需用户本轮逐项验证。

## EC-153 · Weight EMA 同号同指数全格点精确舍入

- [ ] 目标 Windows/Python3.11/CUDA BF16，统一执行 `tests.training_engine.TestOptimization.test_weight_ema_common_binade_all_update_distances`、`tests.training_engine.TestOptimization.test_weight_ema_common_binade_real_scheduled_state` 及默认 EMA 实际网络回归。核对实际 binary64 系数、FP32 存储位模式、正负/奇偶/双向、全部同指数格点、次正规/FTZ、guard/sticky、int64 乘积与位移、非连续、跨设备及原 pack/调度/独立快照。CPU 33项相关回归通过；目标设备条件分支未执行。
- [ ] 目标实测正常/default decay 同指数候选率、额外压缩/同步/索引数组、262144行整数算术工作区及原4096行 radix 工作区、实际整网显存/耗时。块上限不是总峰值，不宣称其余跨指数/异号普通路径全域正确舍入、性能或真实学习收益；如 FTZ 发生，记录实际阶段，不降低正式精度。
- [ ] EC-01 至 EC-152 全部原有效待验、完整 test_core/CLI、真实 TensorBoard、第三方 PLY、真实工业数据、正常 EOS、P5、默认容量及资源实测保持，按 README §7 / DESIGN §11.2 统一完成。无需用户本轮分散验证。

## EC-154 · Weight EMA 同号跨指数全区间精确舍入

- [ ] 目标 Windows/Python3.11/CUDA BF16，统一执行 `tests.training_engine.TestOptimization.test_weight_ema_cross_binade_all_update_distances`、`tests.training_engine.TestOptimization.test_weight_ema_cross_binade_real_scheduled_state` 及 `tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema`。核对实际默认与正常 binary64 decay、FP32 存储位模式、有效指数差0/1/2/9和>9分流、下降分数1-r、最终格点 half/sticky、次正规/正规进位、最大有限端点、int64 乘积/位移、FTZ、非连续/跨设备、实际 pack/调度/独立快照。CPU 35项相关回归通过；目标设备条件分支未执行。
- [ ] 目标实测正常/default decay 同指数/局部跨指数/宽指数候选率、额外压缩/设备同步、完整索引数组、65536行局部算术、262144行同指数及4096行通用 radix 工作区、实际整网显存/耗时；块上限不是总峰值。宽指数行增加可能提高通用 radix 成本，普通异号非候选仍保留原路径。不得把定向 CPU 功能证据当作全域设备舍入、性能或学习保证。
- [ ] EC-01 至 EC-153 全部原有效待验、完整 test_core/CLI、真实 TensorBoard、第三方 PLY、真实工业数据、正常 EOS、P5、默认容量及资源实测保持，按 README §7 / DESIGN §11.2 统一完成。无需用户本轮分散验证。

## EC-155 · Weight EMA 异号全区间精确舍入

- [ ] 目标 Windows/Python3.11/CUDA BF16：统一执行 `tests.training_engine.TestOptimization.test_weight_ema_opposite_sign_all_update_distances`、`tests.training_engine.TestOptimization.test_weight_ema_opposite_sign_real_scheduled_state` 及 `tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema`。复核实际 binary64 decay 与 stored FP32 位模式、异号有效指数差0/1/2/8及9和更宽、跨零正负、精确抵消+0、非零残差舍入为±0、次正规/正规进位、局部格点及 finer 回退、int64 乘积/位移、radix、FTZ、非连续/跨设备、pack/调度/独立快照。37项 CPU 定向相关回归通过，目标设备条件分支未执行。
- [ ] 实际默认容量/真实数据测量异号局部、宽指数及 finer 发生率、全状态候选索引、局部65536行整数工作区、每局部块 finer 压缩和 CUDA nonzero 同步、通用4096行 radix 工作区、整网峰值及耗时。原同号262144/65536行工作块保持；单块上限不是总峰值。异号普通行增加精确工作量，真实资源成本未实测，不承诺加速或学习收益。目标设备冲刷时记录实际失败阶段，不降低正式精度。
- [ ] EC-01 至 EC-154 全部原有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard、第三方 PLY、真实工业数据、正常 EOS、P5、默认容量及资源实测保持，按 README §7 / DESIGN §11.2 统一完成。无需用户本轮分散验证。

## EC-156 · Weight EMA 大状态全链路有界分块

- 已实施：独立外层 `_EMA_STATE_CHUNK=262144`，连续 view 分片、非连续 narrow 递归；转换及分类/候选索引按 tile 执行，保留 EC-147–155 内核及原 pack/调度/存储。已实际通过新增两项和直接相关39项 CPU 回归。
- 当前证据：默认构造无状态超过该上限；合法诊断扩宽 `model.decoder.ffn.hidden_dim=2048` 构造18个524288元素状态。一个真实形状的参数、合成 raw 扰动与原未分块算法逐位一致；单次分类范围减半，不等于 allocator 或整网峰值减半。未改正式配置。
- 待验：目标 Windows/CUDA、GPU↔CPU 及异精度分块转换、非连续视图、FTZ、不同 decay 的位模式，实际显存/主存峰值、候选压缩同步及分块传输开销。分块会增加大状态的调用/同步次数，需实际评估；默认结构无外层新增分片，不声称提速。全部旧有效待验及真实学习保留。
- 入口：`python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema`；目标正式全量测试与实际诊断仍按 README §7 / DESIGN §11.2 执行。

## EC-157 · Weight EMA 有限恒值免写回与精确归约前置分流

- 已实施：正常系数按 FP32 位模式前置有限恒值判定，普通有限不同端点直接原精确内核，原形状的 NaN/Inf/符号零例外保留；完全恒值 tile 及 pack 免写回，冻结但未收敛的影子仍正常更新。新增2项和41项直接相关 CPU 回归通过。
- [ ] 目标 Windows/Python3.11/CUDA BF16 运行 `tests.training_engine.TestOptimization.test_weight_ema_finite_tile_skips_native_blend_and_inert_write`、`tests.training_engine.TestOptimization.test_weight_ema_inert_packs_and_lagged_frozen_state` 及原真实默认 EMA 多阶段冻结/解冻回归。核对 FP32 位模式、次正规/FTZ、原形状 native NaN/Inf 和符号零、整数分流、跨设备/异精度、非连续视图、独立影子、pack 免写回、完整 tile、实际 warmup 和 cadence。若设备冲刷，记录真实失败阶段，不降精度。
- [ ] 实测默认及合法扩宽结构的恒值/活跃/例外比例、前置主机读取、候选 nonzero 同步、原生临时张量、实际 pack/转换传输、峰值显存及吞吐。CPU 合成局部对照不等于 CUDA 或整网加速，极端 decay 路径未优化，恒值 pack 仍需打包和比较。
- [ ] 原 EC-01 至 EC-156 全部有效待验、全量 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5、默认容量按 README §7 / DESIGN §11.2 集中完成，无需本轮逐项操作。

## EC-158 · 阶段余弦退火末端精度与极小学习率范围保护

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `python -m unittest -v tests.training_engine`，重点 `test_cosine_schedule_preserves_long_tail_and_tiny_range`、`test_cosine_tail_reaches_native_adamw_group_update`，确认普通及长预算实际 host 调度、原模块倍率、冻结状态、CUDA 原生 AdamW 对非零 LR 的实际参数写入、正常阶段末和实际 FP32/BF16 多阶段训练。CPU 完整模块51项（50通过、1目标CUDA BF16跳过）。
- [ ] 不宣称全域 binary64 正确舍入、任意极小 LR 的设备可表示性或长预算实际训练效果；合成单步测试并非运行10**9次 update。目标设备的实际训练状态、资源和学习按原联合验收安排实测。
- [ ] EC-01 至 EC-157 所有既有有效待验、完整 test_core/CLI、真实 TensorBoard、第三方 PLY、真实工业数据、正常 EOS、P5、默认容量及历史学习证据保持，按 README §7 / DESIGN §11.2 集中完成。无需用户本轮分散验证。

## EC-159 · Decoder 双记忆固定 key 布局跨层跨步复用

- [ ] 目标 Windows/Python3.11/CUDA BF16，运行 `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_key_layout_reuse_in_formal_multiplate_training`、`tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_key_layout_mixed_empty_and_disabled_geometry`，以及 `tests.incremental_decoder`、`tests.memory_residuals`、`tests.observation_encoder`、`tests.generation`、`tests.set_supervision.TestRealSampleSupervision`。目标条件分支需实际执行；核对两份布局每序列各一次、独立每层 K/V、原始 mask 与 dummy key、真实连续坐标 FP32 VJP、checkpoint 重算、冻结 Decoder、无空间偏置、实际 SDPA 后端及有效/无效边。共享屏蔽节点可能改变梯度加法的 FP32 末位，按原数值容差和实际学习验收，不降精度。
- [ ] 目标默认容量和实际板数分布测量共享布局的真实显存、原分配/调用次数、长序列训练前后向及推理耗时；布局次数理论减少不代表整体峰值/耗时，新增样本级布局在完整序列期间持有。检查不同设备、CPU BF16/CUDA BF16、实际生成保护和正常 EOS，禁止将合成算例当作真实数据学习证据。
- [ ] 全部 EC-01 至 EC-158 原有效待验、全量 test_core、完整 CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量按 README §7 / DESIGN §11.2 集中完成，无需本轮逐项操作。

## EC-160 · Decoder 固定双记忆投影输入跨层复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.incremental_decoder.TestIncrementalIntegration.test_shared_fixed_projection_inputs_in_formal_supervision`、`tests.incremental_decoder.TestIncrementalIntegration.test_shared_fixed_projection_inputs_padding_and_frozen_paths`，以及现有固定双记忆布局、投影 checkpoint、冻结、双记忆无效边、真实生成与全量监督相关测试。核对真实设备 FP32/BF16、原始 bank 特征/坐标及早期预测 VJP、独立层投影梯度、原生 autocast、显式共享输入的 checkpoint 重放、NaN padding、全空分支、参数或输入单侧可微、单层及 inference_mode。共享节点可能改变低位加法顺序；以正式数值容差与真实学习验收，不降精度。
- [ ] 目标设备实测真实默认容量及不同板数的固定投影前后向、原生 autocast 转换、mask 分配、checkpoint 重算、整网显存和吞吐。默认尺寸合成 FP32 局部投影中输入存储12→2，无 checkpoint 的该输入保存存储3,538,944→589,824字节；checkpoint 时新路径需要持有原来可重算的589,824字节。该权衡可能随 dtype、冻结状态和实际后端变化，非整网峰值，不承诺加速。
- [ ] EC-01 至 EC-159 全部原有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard、第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 和默认容量按 README §7 / DESIGN §11.2 统一验证，无需用户本轮逐项验证。

## EC-161 · Structure Encoder 固定 Observation Memory 输入跨层复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 运行 `tests.dual_memory.TestStructureMemory.test_fixed_observation_inputs_shared_across_structure_layers`、`tests.dual_memory.TestStructureMemory.test_fixed_observation_inputs_disabled_bias_single_and_inference`，以及双记忆、空间 Attention、正式监督相关回归。检查原始 Observation 特征及坐标 VJP、每层独立 K/V、动态 U、无效 key 和空记忆、原生 autocast、分段及整层 checkpoint 显式输入和 RNG、冻结、无空间偏置、零/单层与 inference_mode。共享节点可能改变低位梯度加法顺序，按正式数值容差与真实学习验收，不降低精度。
- [ ] 在默认及合法扩宽容量、真实数据上测量固定 Observation 准备的局部保存张量、checkpoint 新保留的共享输入、重算、实际 CUDA allocator 峰值及整网吞吐。默认4层、512×256 的 FP32 特征按形状计算，每份512 KiB，独立屏蔽输入4份→1份；这只是输入存储上限的局部形状估算，非整网显存/耗时实测，autocast/冻结/设备保存策略会改变结果。不承诺提速或学习收益。
- [ ] EC-01 至 EC-160 所有原有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 和默认容量按 README §7 / DESIGN §11.2 集中完成。无需用户本轮逐项操作。

## EC-162 · 同集合 SpatialAttention 的 Q/K/V 输入与 FP32 坐标共享

- [ ] 目标 Windows/Python3.11/CUDA BF16 运行 `tests.observation_encoder.TestSpatialAttention.test_same_set_attention_shares_live_preparation_and_replay`、`tests.observation_encoder.TestSpatialAttention.test_same_set_attention_requires_identity_not_storage_or_equal_masks`，以及 GRC、Structure、双记忆和正式监督的原相关用例。核对同对象/异对象及 alias 独立梯度、混合 padding 与全空样本、不同 mask、预投影、无空间偏置、连续和非连续输入、原 Q/K/V、全键 SDPA、FP32 坐标和各块 VJP、原生 autocast/Dropout/RNG、冻结、整层及块级非重入 checkpoint、inference_mode；共享节点可能改变累加末位，按正式容差及实际学习验收，不降精度。
- [ ] 目标默认容量及真实数据测量 GRC/Structure 同集合共享准备的实际 dtype、saved tensors、autocast 转换、共享特征持有至读取完毕的推理代价、重算、设备 allocator 峰值及整网吞吐。每次准备少一份特征和坐标并非峰值节省的保证。没有本轮目标 GPU 性能或真实学习实测。
- [ ] EC-01 至 EC-161 全部有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 和默认容量按 README §7 / DESIGN §11.2 集中验证，无需本轮用户逐项验证。

## EC-163 · 观测记忆同源跨级静态插值计划复用

- [ ] 目标 Windows/CUDA BF16 执行 `tests.dual_memory.TestObservationMemory.test_shared_interpolation_plans_real_encoder_and_checkpoint`、`tests.dual_memory.TestObservationMemory.test_shared_interpolation_plans_identity_fine_source_and_lifetime` 及相关双记忆/整网回归；核查真实同容量 Encoder 同对象复用、不同对象/alias/mask 隔离、重复点、空样本、FP32 权重、各级独立特征梯度、checkpoint 重算和跨样本/forward 生命周期。
- [ ] 在目标合法同容量配置及默认容量、实际工业数据上分别测量 KNN 构造次数、静态计划占用、实际 allocator 峰值和整网吞吐。专项2→1仅为计划构造次数，默认不同源容量无此节省，不作为性能或学习结论。
- [ ] EC-01 至 EC-162 全部有效待验及完整训练/部署/P5 实机项目保留，按 README §7 / DESIGN §11.2 统一完成，不要求用户逐轮单独验证。

## EC-164 · Structure Encoder 与 Decoder 同源 Observation Memory 输入跨模块复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_formal_supervision`、`tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_bias_padding_and_lifetime` 及原固定记忆、Structure、双记忆和正式监督相关回归。检查同一 bank 的共享输入身份、独立投影、FP32/BF16、两侧空间偏置相同或不同、空样本/NaN padding、实际连续坐标与特征 VJP、冻结、checkpoint 重放、RNG、inference_mode 和跨样本生命周期。正式完整模型层数仍须大于零；零层只为独立模块的防御边界。
- [ ] 在默认及合法扩宽容量、实际工业数据和真实板数分布下测量两消费者共享准备的保存张量、实际 CUDA autocast/allocator、特征提前构造及更长持有的权衡、完整反向和推理吞吐。每编码少一次局部输入准备不等于整网峰值或学习收益；共享节点可改变低位梯度累加，不降低精度。
- [ ] EC-01 至 EC-163 全部有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 和默认容量按 README §7 / DESIGN §11.2 统一完成；不要求用户本轮分散验证。

## EC-165 · Encoder 同一有序观测集合的空间注意力 key 布局跨 GRC Block 复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy`、`tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation` 及实际 GRC、双记忆、正式 N+1 相关回归；新增专项当前 CPU 实测，实机应补充 CUDA 参数化场景。确认同一有序坐标/mask 身份、跨采样隔离、混合/关闭偏置、无/单消费者、NaN padding/全空样本、连续坐标/特征 VJP、独立学习权重及完整跨步反向，原生 autocast/Dropout/DropPath/RNG 和整 residual/分块 checkpoint。共享梯度累加末位按正式容差实测。
- [ ] 目标默认容量、同容量合法配置及真实数据，测量布局创建与保存张量、实际 CUDA autocast/SDPA 后端、跨块生命周期、allocator 峰值及完整前后向/推理吞吐。实际小容量7→3及默认理论9→3仅为布局准备次数，非整网性能保证。
- [ ] EC-01 至 EC-164 全部有效待验、完整 test_core/training_engine/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 和默认容量按 README §7 / DESIGN §11.2 集中完成，无需用户逐轮验证。


## EC-166 · Encoder 静态同集合空间注意力逐边几何有界复用

本段记录 EC-166 当时仅支持完整集合缓存的目标预期；EC-167 已允许原 query_chunk 的部分缓存，M=384 的 EC-167 历史预期见 EC-167 专项；EC-168 两级策略及 EC-169 镜像消费策略见相应专项。

- 在目标 Windows/Python 3.11/CUDA BF16 执行 `tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse` 和 `tests.observation_encoder.TestSpatialAttention.test_static_attention_pairs_budget_identity_and_live_fallback` 的目标设备等价测试，核对每个原始 query 分块的 FP32 描述符、真实边掩码、各级特征、模型/输入梯度、独立 learned bias、Dropout/DropPath 和 RNG；包含全空/混合样本、重复点、padding、同容量多 stage、降采样、大容量回退、live 坐标回退、完整残差及分块 checkpoint。
- 目标默认 B=1、1024/384/128、深度2/3/4、query_chunk=128 路径预期仅第三级共享静态逐边描述符（4→1），单集合描述符与真实边 mask 为 278528 字节；测实际分配/保存生命周期、临时工作区、前后向峰值显存及吞吐。B=4×128 已超过 1 MiB；另测合法改配的不同容量/批量/分块以及多独立集合的累计持有成本。大容量集合仍完整分块、非近似，不将静态缓存预算当作模型 token 上限。
- 重点核对目标 GPU FP32/BF16 数值、SDPA 实际后端与 checkpoint 重放，原始输入变更/下一次 encode 不得读取旧布局。真实工业训练、正常 EOS、默认容量资源、TensorBoard/第三方 PLY 和历史各 EC 全部有效待验保留。CPU 小容量对照与理论张量大小不等于目标 GPU 学习或性能验收。

## EC-167 · Encoder 静态同集合 Attention 原查询块部分有界复用

以下容量与计数是 EC-167 原完整块策略的历史预期。EC-168 保留原完整块选择并可进一步缓存距离；EC-168/169 目标检查见相应专项。

- [ ] 在目标 Windows/Python3.11/CUDA BF16 运行 `tests.observation_encoder.TestSpatialAttention.test_partial_static_pairs_preserve_partition_rng_and_backward`、`tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint` 及 EC-166/165 原空间 Attention 与双记忆/正式 N+1 监督相关测试。核对 FP32/ BF16 的 native autocast、真实 SDPA 后端、padding NaN/空样本、静态与 live xyz、真正保持原 query_chunk、独立 learned bias、缓存缺口 fallback、原 RNG 与完整 VJP，checkpoint 不应额外重建已有缓存块。
- [ ] 实际默认 B=1、M=384、chunk=128、深度3 下，按预测缓存首块 `835584` 字节，前向完整准备+消费理论 `9→7` 次；M=1024 单原始查询块超过 1 MiB 不应保存，M=128 保留 EC-166 全集合复用。重点量测实际缓存常驻/allocator/临时工作区、层间生命期及总峰值、吞吐增减，不能将查询块次数当作训练加速/显存改善。针对变更 B、M、query_chunk 及最后短块，确认按原真实分配量限制缓存，单集合上限不是跨集合累计上限。
- [ ] 本轮整模块 `tests.observation_encoder` 曾在既有静态消息几何专项长时运行处超过本地时间限制，尚无完整模块结论；随后统一完成该模块、全量 test_core、真实训练/CLI、TensorBoard/第三方 PLY 及此前所有 EC 有效待验。用户目标 GPU/数据库和 Windows 环境才能完成实机验收。

## EC-168 · Encoder 静态同集合 Attention FP32 距离二级有界复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.observation_encoder.TestSpatialAttention.test_static_distance_chunks_exact_storage_identity_and_fallback`、`tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint`，将两项当前 CPU 专项的实际设备等价场景补至 CUDA。核查 FP32 距离缓存和原重建四通道、真实边 mask、NaN padding、重复点、全空样本、同对象与异源/alias/mask/partition 隔离、live 坐标 VJP、完整/距离/流式混合槽、短尾和恰好预算、实际 storage、SDPA 原 full-key 分块、原生 autocast/Dropout/DropPath/RNG、两类 checkpoint 与 inference_mode。
- [ ] 目标默认 B=1、M=1024/384/128、chunk=128、深度2/3/4，当前预算预期保留2个距离块（1048576字节）、1完整块+1距离块（1032192字节）、1完整块（278528字节），按准备+消费计数16→14、7→5、1→1（相对 EC-167 等价）；在真实默认网络及合法改配批量/容量/chunk 中确认，不将局部窄宽度 CPU 对照当作目标资源证据。测量实际 cache backing storage、各集合并存、临时工作区与 CUDA allocator 峰值、各层重算、实际 forward/backward 与推理吞吐；距离路径仍重建 Δxyz 和边 mask，可能增加显存而不加速。
- [ ] 原 EC-01 至 EC-167 所有有效待验、完整 `test_core`、完整 observation_encoder/training_engine/训练部署 CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 与默认整网性能按 README §7 / DESIGN §11.2 集中完成。不要求用户本轮分散验证。

## EC-169 · Encoder 静态同集合 Attention 反向边距离复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.observation_encoder.TestSpatialAttention.test_static_mirrored_distances_exact_directed_geometry_and_storage`、`tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint` 的目标设备等价场景及已有空间 Attention/Encoder/双记忆/正式 N+1 相关回归。核对原方向 Δxyz、FP32 reverse-edge 距离、真实边 mask、签名零/次正规/宽尺度及 FTZ、NaN padding、重复点、全空样本、两级缓存/空缺/短尾/无缓存/全缓存/碎片回退、同对象与异源/alias/mask/partition 隔离及 live 坐标 VJP；核查目标 norm 后端不同切片布局的精度、实际 native SDPA、autocast、Dropout/DropPath/RNG、冻结、两种非重入 checkpoint 和 inference_mode。CPU 位模式和输出证据不直接代替 CUDA。
- [ ] 按默认 B=1、M=1024/384/128、chunk=128、深度2/3/4 及合法改配的不同批量/容量/分块，在目标设备确认 EC-168 缓存 backing storage 完全不增、实际镜像视图/非连续访存、copy/分段 kernel launch、临时工作区、全部集合生命周期、allocator 峰值和真实整网前后向/推理吞吐。理论含准备范数向量数1835008→1441792、245760→147456、16384→16384 仅为形状推导，不作为实机性能承诺。极小 chunk 及区间数>8时验证原完整/距离缓存和原流式 fallback。
- [ ] EC-01 至 EC-168 全部有效待验、完整 `test_core`、完整 observation_encoder/training_engine、训练部署 CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 及默认容量按 README §7 / DESIGN §11.2 集中完成。不要求用户本轮分散验证。


## EC-170 · Encoder 静态同集合 Attention 对称距离后缀压缩复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.observation_encoder.TestSpatialAttention.test_compact_static_distance_suffix_geometry_and_replay`、`tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint` 的实际设备等价场景，以及原空间 Attention/Encoder/双记忆/正式 N+1 相关回归。核对等长块2–8、完整优先、仅严格覆盖增加时启用、全/部分压缩缓存、原不规则尾块/碎片/无增益回退、前缀源偏移、真实 FP32 位模式与 FTZ（包括次正规、宽尺度、signed zero、重复点、NaN padding、全空样本），相同对象和异源/alias/mask/partition 隔离、live 坐标 VJP、独立 learned bias、原全键 SDPA、autocast/Dropout/DropPath/RNG、原两种非重入 checkpoint 和 inference_mode。CPU 位模式和 VJP 证据不代替 GPU。
- [ ] 实测默认 B=1、M=1024/384/128、chunk=128、depth=2/3/4 和合法改配批量/容量/分块，目标实际缓存类型、真实 backing storage、镜像读取/分段 copy 与临时工作区、各集合持有及 allocator 峰值和整网吞吐。默认 M=384 的预算内实际缓存1032192字节覆盖2→3块；含准备 norm 向量数理论147456→98304（完整重放196608→98304），不是默认整网 CUDA 实测。新路径可能在某些形状内增加实际缓存字节（不超单集合预算）及 copy 启动次数；实际吞吐和峰值不承诺改善。
- [ ] EC-01 至 EC-169 所有原有效待验、完整 `test_core`、observation_encoder/training_engine、训练部署 CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 及默认容量按 README §7 / DESIGN §11.2 统一完成，不要求用户本轮分散验证。

## EC-171 · Encoder 静态同集合 Attention 不等长尾块双侧距离压缩复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 实际执行 `tests.observation_encoder.TestSpatialAttention.test_ragged_compact_static_distance_geometry_and_replay`、扩展的 `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint` 及原空间 Attention/Encoder/双记忆/正式 N+1 相关回归。检查实际原分区、完整尾块单独/两端完整、仅距离短尾、精确预算及无覆盖增益/超8块回退、双侧源的列偏移、空缺重建、FP32 norm 位模式/FTZ、signed zero/次正规/宽尺度/重复点、padding NaN、全空样本、异源与 live 坐标 VJP、独立 learned bias、原全 key SDPA、autocast、Dropout/DropPath/RNG、两类 checkpoint、inference_mode；CPU 21项通过不替代目标设备。
- [ ] 目标默认及合法不等长容量/不同 B、query_chunk（含末块独立完整），测实际缓存 backing storage、反向边转置与分段 copy/临时工作区、CUDA allocator 峰值及完整前后向/推理吞吐。实际 CPU B=2 M=10 Q=3 三层的局部范数向量前向194→134、含重放248→134、缓存1600→1576 B，不是默认整网性能证据；默认等长路径未变。新策略只保证覆盖增加和预算，不保证所有形状缓存字节减少或加速。
- [ ] EC-01 至 EC-170 全部有效待验、完整 test_core、observation_encoder/training_engine、训练部署 CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5及默认容量继续按 README §7 / DESIGN §11.2 集中完成，无需本轮用户分散验证。

## EC-172 · Encoder 静态同集合 Attention 缓存构建阶段反向边距离复用

- [ ] 目标 Windows/Python3.11/CUDA BF16 实际执行 `tests.observation_encoder.TestSpatialAttention.test_dense_cache_preparation_reuses_reverse_edges_without_storage_change`、扩展的 `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint` 及此前空间 Attention、Encoder、双记忆和正式 N+1 相关回归的目标设备等价场景。核查构建阶段的全完整、普通距离、两端完整短尾、紧凑策略、>8块及无源回退，FP32 位模式/FTZ（宽范围、次正规、signed zero、重复点、NaN padding、全空样本）、方向位移和真实 mask、全 key SDPA、独立 learned bias、live/异源隔离、autocast、RNG、VJP 和两类 checkpoint。CPU 22项通过不替代目标设备。
- [ ] 目标默认及合法不同 B、M、Q，量测缓存构建中的镜像视图/转置复制、真实 backing storage、临时 delta/norm 工作区、kernel 启动、总 allocator 峰值、整网实际吞吐。默认 Fine 局部两普通距离行的计算向量262144→245760且保留1048576 B不变；三层全完整200→128且保留3400 B不变。只代表当前 CPU 工作量，不保证整网加速或峰值下降。
- [ ] 保留 EC-01 至 EC-171 全部有效待验；完整 test_core、observation_encoder/training_engine、训练部署 CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量资源/学习按 README §7 / DESIGN §11.2 最后统一验收。

## EC-173 · Encoder 静态 Attention 描述符最终存储直接构造

- [ ] 目标 Windows/Python3.11/CUDA BF16 执行 `tests.observation_encoder.TestSpatialAttention.test_static_descriptor_writes_final_storage_without_delta_copy` 的实际设备等价场景及原空间 Attention、Encoder、双记忆与正式 N+1 相关回归。核查 static 缓存构建及普通/镜像/紧凑消费的 out= 与原地屏蔽、全部原缓存选择和预算、方向 Δxyz/真实边 mask、FP32 norm 位模式/FTZ（宽范围、次正规、signed zero、重复点、NaN padding、全空样本），stride=4 写入/读取、独立 learned bias、异源及 live 坐标 VJP、原生 autocast、Dropout/DropPath/RNG、两类 checkpoint 与 inference_mode。CPU 23项分组通过不替代目标设备。
- [ ] 目标默认 B=1、M=1024/384/128、Q=128 和合法改配批量/容量/分块，量测实际 out= 内核、分段范数/转置 copy、临时工作区、各集合生命周期、总 allocator 峰值与真实整网前后向/推理吞吐。默认 Fine CPU 局部已缓存距离消费正 self_cpu_memory_usage 累计5505024→2359296 B（未含准备及 MLP/SDPA），非 CUDA/峰值/整网实测。尤其完整新建描述符在范数前已分配第四通道，不能保证所有路径峰值下降；实际 stride 与算子后端代价待测。
- [ ] 保留 EC-01 至 EC-172 全部有效待验；完整 test_core、observation_encoder/training_engine、训练部署 CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量资源/学习按 README §7 / DESIGN §11.2 最后统一验收。

## EC-174 · 静态流式 Attention 描述符直写与距离工作区复用

- [ ] 目标 Windows/Python3.11/CUDA BF16：独立 query/key、无缓存及缓存回退的静态 descriptor 直接写入、stride=4 norm 视图的 FP32/FTZ 位模式、原真实边 mask、live query/key（含单侧、冻结）VJP；复测本轮三项专项、原 Attention/Encoder/Structure/Decoder 集成、两类 checkpoint、RNG、推理。若实际使用 forward AD，复测设备 tangent 回退及不建立静态 cache；不新增其他变换后端承诺。
- [ ] 实际默认 Fine 与合法批量/容量/query_chunk、结构与 Decoder 独立读路径：测量本轮直接构造和距离 scratch 原位屏蔽的真实 CUDA allocator 峰值、额外判定开销、非连续写/读及原稳定范数的吞吐；单集合缓存预算不变，CPU 局部累计分配不代表整网峰值/速度。
- [ ] 保留 EC-01 至 EC-173 全部有效待验；完整 test_core、相关整模块及 CLI、真实工业数据、正常 EOS、P5 与正式默认容量按 README §7 / DESIGN §11.2 最后统一验收。

## EC-175 · 空间 Attention 可微位移工作区与已屏蔽描述符直读

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.observation_encoder.TestSpatialAttention.test_live_attention_owned_displacement_preserves_autograd` 和 `test_attention_bias_uses_owned_masked_descriptor` 的实际设备等价场景及 Attention、Encoder、Structure、Decoder 多板正式训练回归。核查连续与非连续回退、单侧/双侧 live、FP32/FTZ、NaN padding、空 bank、实际首层输入 storage、全部缓存与独立 cross-read、全 key、独立 learned bias、autocast、Dropout/DropPath、两类 checkpoint、RNG、源坐标/参数 VJP 与二阶导数；如实际使用 forward AD，核查 primal/tangent 路径。CPU 28项通过不替代目标设备。
- [ ] 目标默认 Fine B=1 Q=128 K=1024 及合法批量/分块，Structure/Decoder 的 live 几何路径：量测实际连续 mask 与首层已屏蔽输入直读的 CUDA allocation、autograd 保存/重放、各集合生命周期、allocator 峰值和真实吞吐；非连续结果保持原连续化，缓存预算不变。局部按形状避免的12 B/边及16 B/边分配不能视为整网峰值或加速实测。
- [ ] 保留 EC-01 至 EC-174 全部有效待验；完整 test_core、相关整模块及 CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA BF16、真实工业数据、正常 EOS、P5 及默认容量资源/学习按 README §7 / DESIGN §11.2 最后统一验收。

## EC-176 · 空间 Attention 最终偏置屏蔽与 SDPA 原生布局直接构造

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.observation_encoder.TestSpatialAttention.test_spatial_sdpa_mask_owned_layout_and_derivatives` 和 `test_spatial_bias_final_mask_deferral_real_attention` 的实际设备等价场景及既有 Attention/Encoder/Structure/Decoder 多板正式训练回归。核查空 bank/dummy key、NaN/Inf padding、零/多隐藏层、单 head/query/key、FP32/BF16 cast 与真实边/unsafe key 的位模式、unit key stride、实际 SDPA dispatcher、静态/可微坐标 VJP、冻结、两类非重入 checkpoint、RNG 与推理；若实际使用 forward AD，核查 primal/tangent。内部 deferred MLP hook 看到 raw affine，不将其误作已屏蔽最终 mask。
- [ ] 正式默认 Fine B=1 Q=128 K=1024 H=4 及合法其他批量/宽度/分块和 Decoder 真实读路径：实测 native contiguous dtype copy、两次原位 mask、后端临时工作区、allocator 峰值、重算代价及实际整网吞吐。显式避免的 FP32 2 MiB / BF16 3 MiB 局部分配不代表 CUDA 峰值降低或性能改善，不得强制更改 SDPA 后端以获得特定结果。
- [ ] EC-01 至 EC-175 全部原有效待验（完整 test_core/整模块/CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实数据、正常 EOS、P5 与默认容量）继续按 README §7 / DESIGN §11.2 最后统一完成，无需本轮用户分散验收。

## EC-177 · GC 已屏蔽描述符共享与逐边消息工作区复用

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives` 和 `test_gc_shared_masked_descriptor_real_forward_backward` 的实际设备等价场景，并执行 GC/CGC、Encoder/GRC 的直接相关回归。核查连续及非连续结果 storage/stride、FP32/FTZ、屏蔽后真实边、组维和多尺度、真实 kernel/position 首层输入身份、未修改 descriptor/cache/源操作数、空 bank/NaN padding、极宽有限值、冻结、真实坐标及参数 VJP、checkpoint/RNG；若实际使用 forward AD，核查三种局部算术 primal/tangent。CPU16项通过不替代目标验收。
- [ ] 正式 stem 及 Fine/Coarse 的不同 B/G/Q/K/d：实测三种自有结果 contiguous 比例、descriptor 共用后的 autograd 保存和生命周期、native autocast dtype 转换、allocator 峰值、重放代价及整网吞吐。单尺度单块按形状避免的40 B/边与条件上的 G×(2d+1)×4 B/边重复分配不等于实测显存降低或加速，不改变缓存预算。
- [ ] EC-01 至 EC-176 的全部历史有效待验（完整 test_core、整模块/CLI、真实 TensorBoard、第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量）继续按 README §7 / DESIGN §11.2 最后统一验收，无需本轮分散用户验收。

## EC-178 · GC 五通道几何描述符直接构造与原始边工作区复用

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.geometry_convolution.TestConvolutions.test_observation_descriptor_owned_storage_and_live_derivatives`、`test_gc_descriptor_direct_construction_real_replay` 的实际设备等价场景与既有 Neighborhood/GC/GRC 直接相关回归。核查真实原位写与连续/非连续布局、FP32/FTZ、signed zero、不同 dtype 输入转换、极宽有限值、NaN/Inf 无效边、radius-rejected 真实邻居、全空 bank、原 refined physical distance、RMS 及 radial、静态缓存与流式路径、各尺度独立参数、autocast、checkpoint/RNG 和完整输入/参数梯度；如使用 forward AD，核查局部 descriptor primal/tangent 与禁止 dual 进入静态 scratch/cache 的边界。本轮局部 dual 对照不表示整个 KNN/GC 图均已支持 forward-mode AD。
- [ ] 正式 Stem 及 Fine/Coarse 各 B/Q/K 组合：实测五通道 stride=5 视图的 copy、mask、div 与原连续临时张量路径的实际 kernel/allocator 开销，测量真实 raw-edge 重算、autograd 保存/生命周期、静态缓存持有与峰值显存、端到端吞吐；不强制后端或牺牲模型数学。静态 canonical FP32 描述符按显式形状减少 52 B/边的中间量，连续 raw delta 另减少 12 B/原始边（各尺度共用一次 raw pass）；live 连续 cat 最终屏蔽减少 20 B/边。以上不计 kernel 内部临时空间，不代表峰值显存或加速实测。静态路径未改变既有缓存字节预算。
- [ ] 保留 EC-01 至 EC-177 全部历史有效待验；完整 test_core/整模块/CLI、真实 TensorBoard、第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量资源/学习统一按 README §7 / DESIGN §11.2 最后完成。

## EC-179 · GC/CGC 动态权重首层宽指数抵消精确恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask`、扩展的 `test_dynamic_affine_finite_cancellation_and_native_vjp` 和 `test_dynamic_affine_residual_reaches_real_gc_and_cgc`，及真实 GC/CGC、Encoder/GRC、Structure 的相关回归。核查 FP32 存储项的精确位模式、frexp/候选选择/次正规数及 FTZ、整数 shift/scatter_add/进位、tie-to-even/真实溢出、padding/半径屏蔽、独立尺度与共享组、原生 autocast、参数/输入 VJP、checkpoint 与 RNG；不降低正式精度或更换后端。15项 CPU 定向通过不替代目标设备。
- [ ] 在正式 Stem、各观测 stage 与连续 Structure 的不同 B/G/Q/K/H 下测量原候选数量、宽指数子集数量、每个候选块内额外 nonzero 同步与整数临时工作区、实际 CUDA allocator 峰值、完整训练/推理吞吐。仅对原已选跨度超过100的有限候选启用，不声称全域正确舍入或实机加速。真实数据学习、正常 EOS 与实际宽指数问题发生率待实测。
- [ ] 保留 EC-01 至 EC-178 全部历史有效待验；完整 test_core/整模块/CLI、真实 TensorBoard、第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量资源/学习统一按 README §7 / DESIGN §11.2 最终验收。

## EC-180 · GC/CGC 动态权重首层选中抵消项的一次精确舍入

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_narrow_midpoint_sticky_rounding`、`test_dynamic_affine_wide_exponent_exact_rounding_and_mask`、`test_dynamic_affine_finite_cancellation_and_native_vjp`、`test_dynamic_affine_residual_reaches_real_gc_and_cgc` 的实际设备等价场景及既有 GC/CGC、Encoder/GRC、Structure 回归。核查窄/宽指数有限投影项的正负中点、sticky、tie-to-even、次正规数与 FTZ、原候选/真实边隔离、整数位模式、原生 autocast、共享组与几何/偏置 VJP、checkpoint/RNG；不改变真实非有限传播或未选中的普通加法。CPU 16项通过不替代目标设备。
- [ ] 正式 Stem、各观测 stage 和连续 Structure 的不同 B/G/Q/K/H 下实测原候选占比、全部已选候选改用精确整数求和后实际 scatter/carry、原工作块上限、总索引/临时存储、CUDA allocator 峰值、候选选择同步、完整训练/推理吞吐。删除原窄补偿和宽二次筛选不意味着实际加速；不将局部整数位模式与定向语料当作整网性能或工业学习证据。
- [ ] EC-01 至 EC-179 全部历史有效待验继续保留；原 EC-179 宽分支验证中的窄/宽分流描述以 EC-180 现行实现为准。完整 test_core/整模块/CLI、真实 TensorBoard、第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 与默认容量资源/学习按 README §7 / DESIGN §11.2 最后统一验收。

## EC-181 · GC/CGC 有限宽特征差的消息前向与解析反向范围保护

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.geometry_convolution.TestConvolutions.test_wide_message_finite_forward_and_native_derivatives` 和 `test_wide_message_real_gc_cgc_and_checkpoint` 的实际设备分支；复测原 GC/CGC、Encoder/GRC、Structure 正式训练与推理。覆盖 FP32/BF16 2**127 临界探测、宽反号差、零核、有限与真实不可表示消息、宽上游、已屏蔽/半径拒绝/NaN padding、共享组、跨组/跨边梯度累加、连续/非连续输出、设备 FTZ、冻结与高阶反向、checkpoint/RNG。CPU 定向证据不能替代 CUDA。此路径不新增整个 GC/CGC 的 forward AD 支持承诺。
- [ ] 正式 Stem/Fine/Coarse 与 Structure 各 B/G/Q/K/d：量测每次卷积新增的 bank 幅值判定及 CUDA 主机同步、罕见候选块的布尔 mask/索引和分块收集、索引写入/反向归约、实际峰值及吞吐。65536 限制每次异常项收集计算块，不限制该查询块内全部异常索引或保留的梯度路径总量。实际发生率、性能和工业学习待实测。半尺度差仍按 FP32 舍入，未对原特征投影、极端核 VJP 跨边归约或整个公式提供全域精确舍入保证。
- [ ] EC-01 至 EC-180 所有历史有效待验继续保留；完整 test_core/整模块/CLI、真实 TensorBoard、第三方 PLY、目标 Windows/CUDA、真实工业数据、正常 EOS、P5 及默认容量资源/学习统一按 README §7 / DESIGN §11.2 最终验收。

## EC-182 · GC/CGC 消息端点低位残差与选中核 VJP 精确舍入

- [ ] 目标 Windows/Python3.11/CUDA BF16：执行 `tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_exact_rounding_and_vjp`、`test_message_endpoint_residual_real_gc_cgc` 的实际设备分支和 EC-181 宽差、EC-93 fused 消息、动态权重、GC/CGC、Encoder/GRC、Structure 的正式回归。核查存储 FP32 端点、正负宽差/普通近抵消、精确中点/次正规数/FTZ、整数 bit reinterpret/scatter/carry、真实非有限和不可表示结果、共享组/跨边累加、原 mask、独立尺度、FP32/BF16 投影、原生 autocast、非连续结果、混合高阶反向、局部 forward AD、冻结、checkpoint 与 RNG。局部 forward AD 不等于整网 forward AD 已支持。CPU 定向结果不替代目标设备。
- [ ] 正式 Stem、Fine/Coarse 及 Structure 的各 B/G/Q/K/d 实测普通近抵消全块筛选新增的布尔工作区与 `nonzero` CUDA 同步、选中比例、65536项收集块中的19-limb 精确前向与核 VJP、累计索引/梯度路径、实际 allocator 峰值、重算及吞吐。保留普通路径原舍入，不对候选带外、先前投影、跨边归约提供全域正确舍入保证。精确整数算术没有消除原模型投影舍入、实际不可表示梯度或设备其他算子的 FTZ；真实工业学习与错误发生率待实测。
- [ ] EC-01 至 EC-181 全部历史有效待验保留；EC-181 半尺度修复的选中计算以 EC-182 当前精确路径为准。完整 test_core、整模块/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据、正常 EOS、P5 与正式默认容量按 README §7 / DESIGN §11.2 最终统一验收。

## EC-183 · GC/CGC 消息 FP32 量程边界与 BF16 中点舍入恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16 运行 `tests.geometry_convolution.TestConvolutions.test_message_range_boundary_exact_rounding_and_vjp`、`test_message_range_boundary_real_gc_cgc`、`test_message_range_boundary_bf16_midpoint_real_cgc` 及 EC-182、EC-181 原专项与直接相关 GC/CGC、Encoder/GRC、Structure 回归。覆盖原生 FP32/BF16 端点、真实正负次正规与 tie、最低正规 binade、误有限/误溢出及真实非有限、零核/零差、原 mask、共享组与原独立尺度、非连续路径、整数位模式、FTZ、native autocast、解析 VJP、高阶及局部 forward AD、checkpoint/RNG。CPU 24项通过不替代目标设备。若设备已将非零输入/差或比较结果冲刷为零，本轮候选不提供全域 FTZ 恢复。
- [ ] 正式 Stem/Fine/Coarse 与 Structure 各 B/G/Q/K/d 下，量测量程边界候选比例、额外比较/筛选和 CUDA nonzero 同步、65536项精确计算块及累计索引/反向持有、实际 allocator 峰值、吞吐和真实学习影响。普通未选项保留原舍入；不保证候选带外、此前投影、跨边归约全域正确舍入或实际加速。
- [ ] EC-01 至 EC-182 所有历史有效待验保留；完整 test_core/整模块/CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA BF16、真实工业数据、正常 EOS、P5 及默认容量按 README §7 / DESIGN §11.2 统一验收，无需用户逐轮分散验证。

## EC-184 · GC/CGC 动态权重分解仿射 FP32 上限舍入与局部 JVP 恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16 实际运行 `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_upper_range_rounding_and_forward_ad` 与 `test_dynamic_affine_upper_range_real_projection_and_checkpoint` 及原 EC-179/180/183 专项、实际 GC/CGC、GRC、Structure 相关回归。核对最高 binade ULP、正负真实溢出/有限恢复、精确中点与 sticky、真实非有限投影、无效边、共享组/几何广播、普通路径、非连续布局、FP32/BF16 实际投影、局部 forward AD、VJP/混合高阶与 checkpoint/RNG；设备 FTZ 与 native projection 的真实存储舍入另行确认。本轮仅保证分解仿射求和选中项，不是全网 forward AD 支持声明。
- [ ] 目标正式容量按 README §7 / DESIGN §11.2 记录新增上限比较、候选数量和 nonzero 同步、整数恢复与独立输出存储的实际 allocator 峰值和吞吐；与既有动态权重补偿共同测量，不把 CPU 定向数值测试当成 GPU 性能或真实学习证据。不恢复原三个投影本身的误差，不承诺未选中的普通求和全域正确舍入。
- [ ] 保留 EC-01 至 EC-183 所有有效累计待验；全量 test_core、完整 CLI、真实 TensorBoard/第三方 PLY、目标 Windows/CUDA、真实工业数据及正常 EOS/P5/正式容量统一验收。

## EC-185 · CGC 连续核公共分数偏移与精确最大键相对分数恢复

- [ ] 目标 Windows/Python3.11/CUDA BF16：实际运行 `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`、`test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint` 及本轮19项相关回归；验证真实设备正负公共偏置、相邻舍入区间、并列最大低字、有限负溢出分数、饱和正无穷距离、非有限偏置行、非连续布局、共享距离广播、独立尺度、原始投影舍入、native VJP/局部 JVP/高阶、原生 softmax 与 checkpoint/RNG。CPU 21项通过不替代目标设备验证；局部 JVP 不等于整网 forward AD 支持。
- [ ] 目标正式 Structure 容量及不同 B/G/Q/K/尺度数：实测逐行最大值/候选选择及 nonzero 同步、候选占比、精确最大参考计算、clone 与全候选索引、FP32/int64 工作区、真实 allocator 峰值、checkpoint 重算、整网训练/推理吞吐和工业学习。65536 约束单次整数恢复项数，不是完整候选行收集/所有索引或总显存上限。不承诺 FTZ 已丢失低字、原偏置/距离投影、候选阈值之外、整网梯度或全域正确舍入；不宣称目标设备加速。
- [ ] 保留 EC-01 至 EC-184 所有有效累计待验；全量 test_core、完整 CLI、真实 TensorBoard/第三方 PLY、Windows/CUDA、真实工业数据及正常 EOS/P5/正式容量统一验收。

## EC-186 · 共享加权归约及 Softmax 中心点积

- 本轮实际 Linux/Python 3.13.5/PyTorch 2.10.0+cpu 定向回归36项全通过；新增入口 `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact` 与 `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight` 当前为 CPU 专项。
- 目标 Windows/Python 3.11/CUDA BF16 环境：按上述专项输入移至目标设备复核普通/强抵消/真实溢出/非有限、次正规与 FTZ（包括候选形成及写回后消费）、跨工作块的负进位、共享组广播、混合高阶导数、checkpoint/RNG 及实际 GC/CGC/EMA/Observation 融合。旧有 CUDA 条件用例照常执行；本轮未测试 CUDA。
- 新路径使用 21-limb 设备内 int64 散加/进位，整数工作块最多65536乘积，完整候选索引与输出克隆另计；目标测真实候选比例、nonzero 同步、逐块 scatter/carry 开销、整网峰值与吞吐，不将 CPU 功能结果宣称为性能提升。
- 普通非候选、独立 all-tiny 缩放、Softmax 最终近均值残差的旧双字补偿、其他模块的独立归约均不在本轮全域精确性承诺内；native 概率和上游 BF16/FP32 投影已有舍入不被重建。未重跑完整 test_core、CLI、真实工业学习和正常 EOS。全部历史有效待验保留，集中验收。

## EC-187 · Softmax 最终近均值残差的行共享精确累加

- 本轮实际 Linux x86_64 / Python 3.13.5 / PyTorch 2.10.0+cpu 定向回归42项全部通过。新增 `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`、`test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference` 为 CPU 专项；原 `test_fp32_softmax_final_residual_retains_near_mean_gradient` 已更新旧宽指数 fallback 断言，现有可用 CUDA 条件分支保留。
- 目标 Windows/Python3.11/CUDA BF16：将上述新增专项输入移至目标 CUDA 执行，对照存储概率与上游位模式、正/负宽指数、精确中点/sticky/最小次正规、非零 anchor、非末轴/非连续布局、多个选中 lane、超宽分块、真实 NaN/Inf、FTZ、混合高阶、局部 JVP、实际共享组与参考坐标、checkpoint/RNG，以及 GC/CGC、EMA、Observation/Structure 融合的实际链路。
- 新路径用 21-limb 共享整数点积，每行只累加一次，选中 lane 单独复制并增加两项；点积工作块不超过65536乘积，lane 分片按每 lane 两个乘积约束。实测实际候选行/lane 比例、integer scatter/carry、nonzero 同步、row/lane 临时存储与完整候选索引和输出克隆、真实 allocator 峰值与完整训练吞吐，不宣称 CPU 证据等于性能提升。
- 仅针对原有限近均值候选的完整残差一次舍入。native 概率、原始 upstream、centered dot 候选、其它 ordinary/all-tiny/wide 分支及末端 p_i*residual 的二次舍入保持；不承诺全域正确舍入、设备已发生的 FTZ 恢复或整网 forward AD 支持。未重跑完整 test_core/CLI、目标设备、TensorBoard、第三方 PLY、真实工业学习和正常 EOS；保留 EC-01 至 EC-186 全部有效待验，按 README §7 / DESIGN §11.2 最终统一验收。

## EC-188 · Softmax 近均值完整 VJP 的一次精确舍入

- 实际 Linux/Python 3.13.5/PyTorch 2.10.0+cpu 定向44项同次通过。新增 `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`、`tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient` 当前为 CPU 专项；EC-187 原专项继续保留，现行选中末端乘法以 EC-188 一次舍入为准。
- 目标 Windows/Python3.11/CUDA BF16：将新专项输入移至目标设备复核真实存储概率、三因子精确位模式、正负次正规/中点/sticky、真实非有限、原非末轴/分片、紧凑索引写回、局部 JVP 和混合高阶、共享组、FP32/BF16 实际投影与 checkpoint/RNG；核查最小次正规是否在候选形成、写回后消费或其他算子/梯度累加被 FTZ 冲刷，BF16 本身不可表示最小 FP32 次正规，不以 FP32 算例承诺 BF16 存储。
- 目标正式容量实测实际候选 row/lane 比率、带符号进位和23-limb 标量乘法/舍入、分片/非零索引同步、紧凑候选值/索引拼接与完整结果 clone、真实 CUDA allocator 峰值、整网训练/推理吞吐。65536 限制单次乘积项数而非全部候选索引、紧凑值或总内存。不承诺实机性能提升。
- 仅原有限近均值候选的完整中心化 VJP 一次 FP32 舍入；native 概率、原上游投影和其它未选 ordinary/all-tiny/wide 路径保持，不承诺全域正确舍入、全网 forward AD、设备先前 FTZ 恢复。保留 EC-01 至 EC-187 所有历史有效待验，完整 test_core/CLI、真实 TensorBoard/第三方 PLY、目标设备、真实工业学习/正常 EOS/P5 按 README §7 / DESIGN §11.2 统一验收。

## EC-189 · 共享加权特征聚合全微小乘积的一次精确舍入

- 实际 Linux/Python 3.13.5/PyTorch 2.10.0+cpu 定向51项同次通过。新增 `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`、`tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output` 当前为 CPU 专项。既有 EC-186 正常强抵消/宽差路径、EC-188 Softmax 近均值及全部历史测试保留。
- 目标 Windows/Python3.11/CUDA BF16：将新专项张量移至目标设备，核对存储 FP32 正负零/次正规位、正负精确中点与 sticky、极小非零因子乘积、空轴及真实非有限、同尺寸 int32 非连续/广播视图、整数 scatter/carry、选中值写回后消费、局部 JVP、混合高阶、实际 GC/CGC、Geometry EMA、Observation 插值/融合、原共享组/独立尺度、BF16 autocast 与 checkpoint/RNG。CPU 最小次正规证据不替代 CUDA/FTZ 或 BF16 存储验证。
- 正式默认容量测量 ordinary product sum、位掩码/布尔候选形成、选中比例、nonzero 同步、21-limb 整数逐块恢复与完整索引/输出 clone 的实际 allocator 峰值、吞吐、训练/推理及真实工业数据学习。65536仅限制单次乘积工作块，不是全局内存上限；不承诺移除旧放大路径带来目标设备加速。
- 仅针对已选有限 stored-product contractions，一次舍入不恢复输入位已经丢失、上游投影或其他算子 FTZ，不保证候选外的普通归约/独立 Softmax all-tiny 路径全域正确舍入或整网 forward AD。完整 test_core/CLI、真实 TensorBoard/第三方 PLY、目标设备、真实工业学习/正常 EOS/P5 与 EC-01 至 EC-188 所有有效累计待验均保留，按 README §7 / DESIGN §11.2 最终统一验收。

## EC-190 · 共享 FP32 Softmax 全微小竞争梯度的一次精确舍入

- 实际 Linux/Python 3.13.5/PyTorch 2.10.0+cpu，新增专项2项及原51项同次定向回归全部通过（53项，34.315秒）。专项入口 `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`、`tests.geometry_convolution.TestComponents.test_cgc_softmax_all_tiny_retains_geometry_gradient` 当前为 CPU 专项。
- 目标 Windows/Python3.11/CUDA BF16：按专项输入移至目标设备复核实际 native 概率位模式、正负次正规、中点/sticky、非均匀和存储次正规概率、signed zero、有效常值/空 mask、真实非有限及零概率宽差、非末轴/非连续、共享组、混合高阶、真实 CGC/Geometry EMA/Observation/Structure/Decoder 中 fp32_softmax、BF16 autocast 与 checkpoint/RNG。若目标 softmax 已将 p 冲刷为0，则不能以 CPU 存储概率作相同预期；逐设备对照实际存储因子，并记录后续算子/梯度累加 FTZ。最小 FP32 次正规不代表 BF16 能保存。
- 正式容量实测全微小候选行及 lane 占比、存储位比较/额外 mask、nonzero 同步、21/23-limb 整数工作区、候选索引和结果 clone、真实 allocator 峰值、训练/推理吞吐及工业学习。65536 约束单次乘积工作块，不是总索引、输出存储或全局内存上限。
- 仅选中的全微小/原近均值 lane 完整中心化 VJP 一次舍入；保持原中心化约定与 native 概率，不恢复上游已丢失信息。未选普通/宽差路径、零概率 lane 的高阶数值、其他归约及整网高阶/forward AD 不作全域精确性承诺。未重跑完整 test_core/CLI、目标设备、真实 TensorBoard/第三方 PLY、正常 EOS/P5 和真实工业学习，保留 EC-01 至 EC-189 全部历史有效待验按 README §7 / DESIGN §11.2 集中验收。

## EC-191 · 共享 FP32 Softmax 有限宽差与概率质量的成对 VJP 精确恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终55项定向功能回归同次通过（22.269秒，0失败/错误/跳过，退出码0），CUDA 不可用。
- 目标 Windows/Python 3.11/CUDA BF16：复跑 `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`、`tests.geometry_convolution.TestComponents.test_cgc_softmax_finite_range_reaches_bias_and_reference`；移至目标设备并按实际存储概率对照 Fraction 成对公式，核对有限反号中心差、最终残差溢出、非均匀存储概率质量、中心点积非有限、零概率与真非有限、正负、非末轴/非连续、分块、混合高阶、native BF16 autocast 和 checkpoint/RNG。CPU 证据不是 CUDA 或 FTZ 验收。
- 正式容量实测范围候选行/lane 比例、原21/23-limb 加额外概率质量累加/乘移、nonzero 同步、分块工作区和全部候选索引/输出 clone 的实际 allocator 峰值、训练/推理吞吐及工业学习。65536 仅约束单次乘积项工作块，不是总内存上限。8-limb 为有限 native 概率质量的有效位容量，暂用共享21-limb累加器归约再提取有效字。
- 本轮仅声明选中范围行的一阶存储成对 VJP 一次 FP32 舍入；原普通、近均值、全微小路径继续使用既有中心化约定，未重新定义 native 概率或其解析 Jacobian。不承诺此前投影或设备 FTZ 已丢失信息、未选路径的全域正确舍入；原 live 图保留混合高阶求导能力，但极端范围（特别是原中心点积 Inf）的全部高阶数值与整网 forward AD 不作保证。目标 Windows/CUDA BF16、真实资源/学习、正常 EOS/P5、完整 test_core/CLI 与历史有效待验继续统一验收。


## EC-192 · GC ε 权重归一化近根宽指数残差与最终商的一次精确舍入

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与原61项直接相关定向功能测试同次全部通过（63项，23.930秒，0失败/错误/跳过，退出码0），CUDA 不可用。 新增专项入口 `tests.geometry_convolution.TestComponents.test_gc_selected_quotient_exact_wide_span_and_rounding`、`tests.geometry_convolution.TestComponents.test_gc_wide_span_quotient_reaches_dynamic_weight` 当前为 CPU 专项。
- 目标 Windows/Python3.11/CUDA BF16：将专项张量移至目标设备，对比原 native 前向 D 与实际存储 FP32 因子 Fraction 参考，核对 int64 scatter/carry、15-bit 整数长除的整数精度、正负中点/sticky、最低正规及最高量程、负零/存储次正规、有效零权重、非连续布局、超宽分片、真实非有限和无效 mask、混合高阶，以及真实 grouped GC 动态边权与 checkpoint/RNG。实际 BF16 投影/后续消费、FTZ 需分别验证。
- 正式容量测量原近根候选比例、两次每行整数归约、十 limb 权重质量、每选中 lane 21-limb 长除（42次整数 div）、相同上游复用、候选同步、完整结果 clone、实际 allocator 峰值和训练/推理吞吐。65536约束单次乘积工作块，不是总候选索引/整数工作区或全局内存上限。不承诺目标 GPU 加速。
- 仅保证已选有限近根 lane 的精确存储分子除以原存储 FP32 D 的平方后一次 FP32 舍入；不声称使用未舍入的真实分母，也不扩大候选到原 all-tiny/放大、宽差、未选普通路径；不恢复前序投影或设备 FTZ 已丢失的位。混合高阶仍沿原 live 解析图，不承诺全域高阶精确舍入或整网 forward AD。目标 Windows/CUDA BF16、FTZ、int64 除法后端、真实默认容量资源/吞吐、整网工业学习、正常 EOS/P5、完整 test_core/CLI 及全部历史有效待验仍集中验收。 EC-01 至 EC-191 所有历史有效待验继续保留，按 README §7 / DESIGN §11.2 集中执行。


## EC-193 · GC ε 权重归一化全微小乘积反向的一次精确舍入

- 复跑 `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_exact_rounding` 与 `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_real_grouped_edge_vjp` 及相关回归；移植到目标 CUDA 设备后以实际存储 FP32 输入和实际存储 D 构造独立有理数参考。核对全微小乘积、有效次正规、真实零、反号残差、零权重导数及真实 grouped GC。
- 实测 BF16 autocast 和投影前后消费、FTZ/次正规支持、整数 limb/carry/长除、候选比例、同步、工作块之外的索引和输出存储、实际 CUDA allocator 峰值及正式训练吞吐。不以 CPU BF16 证明 CUDA BF16。
- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项及前轮63项定向功能回归全部通过（65项，29.674秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 仅对选中有限 all-tiny lane 与 EC-192 原近根 lane 保证以存储 D 为分母的精确分子一次 FP32 舍入，不保证未选普通/宽差路径、真实未舍入分母、设备前序 FTZ 或 BF16 投影后续消费。原缩放 live 图保留高阶导数；极端主导 lane 的混合高阶仍有 FP32 近抵消误差，不承诺全域高阶精确舍入或整网 forward AD。新增位掩码和候选整行/全部有效 lane 的精确恢复可能增加资源代价，65536仅约束单次乘积工作块；真实候选比例、整数长除、同步和实际 allocator/吞吐须实测。目标 Windows/CUDA BF16、FTZ、真实默认容量、正常 EOS/P5、整网真实工业学习、完整 test_core/CLI 与全部历史有效待验继续集中验收。
- 不要求用户逐轮分散验证；以上并入最终统一验收。


## EC-194 · GC ε 权重归一化有限范围异常行的精确商 VJP 恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与前轮65项相关功能回归同次全部通过（67项，24.661秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 目标 Windows/Python3.11/CUDA BF16：复跑 `tests.geometry_convolution.TestComponents.test_gc_finite_range_quotient_exact_rounding` 与 `tests.geometry_convolution.TestComponents.test_gc_finite_range_quotient_real_grouped_edge_vjp`；将专项张量移至目标设备，以实际存储 FP32 权重、上游和 D 的 Fraction 参考核对小 D 合并分子、宽差/宽残差、非有限中心估计、零权重、真正 Inf、正负次正规、无效 mask、非连续布局、跨块、整数长除以及真实 grouped GC 学习边权和 checkpoint。CPU BF16 不替代目标设备实测。
- 正式容量测量范围行比例、整个有效行的整数恢复、两次每行归约、长除、相同上游商复用、索引/同步、完整输出 clone、实际 allocator 峰值与训练/推理吞吐。无需用户逐轮分散验证。
- 只对已选有限范围行及既有已选近根/all-tiny lane 保证存储因子分子除以存储 D 平方的一次 FP32 舍入。未选路径、真实未舍入分母、非有限 D、上游已丢失信息、设备 FTZ 不属于恢复承诺；真实不可表示梯度保留有符号 Inf。原 wide/live 解析图保持高阶求导能力，但极端范围行或非有限中间归约的高阶值并不保证有限或正确舍入，不承诺整网 forward AD。选中整行增加整数归约、长除及候选存储，65536 只约束单次乘积工作块，不限制总候选索引、clone 或全局 allocator 峰值。目标 Windows/CUDA BF16、FTZ、实际资源/吞吐、真实工业学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard/第三方 PLY 和全部历史有效待验继续集中验收。

## EC-195 · 共享 FP32 均值池化宽指数残差与精确商恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与28项直接相关 CPU 功能回归同次全部通过（30项，14.891秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 目标 Windows/Python3.11/CUDA BF16：复跑 `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding` 与 `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`，将新增 CPU 专项输入/模块移至 CUDA 并以设备实际存储 FP32 token 与 count 的 Fraction 参考核对，覆盖 int64 scatter/carry/除法、跨块、宽指数、normal/subnormal 中点和 sticky、有符号零、最大有限端点、非连续布局、D4、真实 CA/GC 权重与输入梯度、BF16 autocast、checkpoint/RNG；区分前序 FTZ 与整数恢复后的下游消费。
- 实测默认容量候选比例、位掩码、同步、实际索引、13-limb 长除工作区、CUDA allocator 峰值和训练/推理吞吐，不以 CPU 时间或合成反例推断实机学习质量。
- 只对选中的有限存储 FP32 均值（原存储 count>=1）保证一次 nearest-even 舍入；普通未选行、原 count 转 FP32 之前的精度、上游投影/设备 FTZ 已丢失的位、后续 BF16 消费及总体标准差的极端中心方向/高阶数值不属于全域恢复承诺。每次整数累加工作块至多65536项，超宽行按项分片并带符号进位；候选索引、原始张量、结果及每行13-limb长除等资源另计。正常路径新增存储位掩码、候选判断与同步，实际目标资源及吞吐须实测。保留目标 Windows/CUDA BF16、FTZ、实际默认容量资源、真实数据学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard/第三方 PLY 与全部历史有效待验。
- 不要求用户逐轮分散验证；本轮并入最终统一验收。


## EC-196 · 共享 FP32 标准差池化近均值中心残差与宽指数反向恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与前轮30项直接相关功能回归同次全部通过（32项，21.400秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 目标 Windows/Python3.11/CUDA BF16：移植并复跑 `tests.geometry_convolution.TestComponents.test_pooling_std_wide_centered_gradient_recovery` 与 `tests.geometry_convolution.TestComponents.test_mlp_ca_wide_centered_gradient_reaches_real_gate`，按实际存储 token、count、上游和独立高精度参考验证宽指数、近均值、整数进位、正负次正规/FTZ、真实零、真实 NaN/Inf、mask、分组/非连续、分片、真实 MLP CA 权重和输入梯度、原生 BF16 autocast 与 checkpoint/RNG；复核原普通及混合高阶回归。
- 正式容量测量候选 lane/row 比例、额外 mask/索引同步、21-limb 归约、正常尾数与指数算术、紧凑写回和实际 CUDA allocator 峰值/训练吞吐。
- 适用边界：中心整数分子对实际存储 FP32 token 和 count 精确，之后的尾数乘除、sqrt(count) 和原 norm 仍为 FP32，不声明总体标准差或 VJP 全域正确舍入；原未选普通 lane、mean/std 合并梯度舍入、真实 count 转 FP32 之前的精度、前序 FTZ/投影丢失及后续 BF16 消费不在恢复承诺内。保留原 live 高阶导数图，不保证极端近均值方向的高阶数值准确或整网 forward AD。65536仅限制单次整数 term/lane 工作块，完整近均值 mask、行索引、紧凑值及结果 clone 另计；额外候选判断、nonzero 同步、21-limb 工作区及实机吞吐须测量，不承诺加速。Windows/CUDA BF16、FTZ、真实默认容量资源、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard、第三方 PLY 以及全部历史有效待验继续集中验收。
- 不要求用户逐轮分散验证；并入最后统一验收。


## EC-197 · 共享 FP32 总体标准差池化上端量程与次正规中点精确舍入

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项及前轮32项直接相关功能回归同次全部通过（34项，15.662秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 目标 Windows/Python3.11/CUDA BF16：移植并复跑 `tests.geometry_convolution.TestComponents.test_pooling_std_exact_upper_and_tiny_rounding`、`tests.geometry_convolution.TestComponents.test_mlp_ca_finite_upper_std_reaches_real_gate` 和原32项相关回归。按实际存储 token 与独立整数/Fraction 参考核对上端有限端点、正负次正规、中点和 sticky、实际有效 count、非连续/分组、真 NaN/Inf、mask、零方差、宽行分块及 fallback；验证 int64 scatter/carry/乘积/比较、FTZ 前后消费、原 norm 反向、真实 MLP CA 门控和 checkpoint/RNG。最大 FP32 本身不能有限转换为 BF16，目标 BF16 使用其可表示的上端输入。
- 正式容量测量候选行比例、普通候选形成及 nonzero 同步、零 norm 候选检查、整数分块和近估计/全域搜索工作量、真实 allocator 峰值、吞吐和工业学习。不得将 CPU 定向结果视作实机验收。
- 适用边界：仅对已选有限存储 token 的总体标准差前向保证精确 nearest-even 舍入，以真实有效 count 为分母；原未选普通行、EC-196 的 norm/尾数 VJP 及高阶方向、极端真实 count 的旧 FP32 反向计数、上游 FTZ/投影丢失和 BF16 后续消费不在该承诺内。13/21-limb 分块矩、24-limb 方差分子与26-limb比较空间、候选索引及额外整数平方/中点搜索开销须在目标 GPU 正式容量实测；65536约束工作块而非全局内存。目标 Windows/CUDA BF16、FTZ、实际默认容量资源/吞吐、真实工业学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard、第三方 PLY 及全部历史有效待验集中验收。
- 不要求用户逐轮分散验证，以上并入最终统一验收。EC-01 至 EC-196 全部历史有效待验保留。

## EC-198 · 共享 FP32 mean/std 联合 VJP 的精确一次舍入

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项与前轮34项直接相关功能回归同次全部通过（36项，22.112秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 目标 Windows/Python3.11/CUDA BF16：移植并复跑 `tests.geometry_convolution.TestComponents.test_pooling_joint_moment_vjp_single_rounding` 与 `tests.geometry_convolution.TestComponents.test_mlp_ca_joint_moment_vjp_reaches_real_gate` 及前轮34项直接相关回归；按实际存储 FP32 token、上游及有效 int64 count 的独立 host 任意精度整数参考，核对联合微小结果、精确中点/负零、无理方向与宽指数强抵消、上端量程、真常值/单 token/空 mask、真实非有限、非连续分组及跨块、零 norm 的真实存储 token 检查、局部/全域中点搜索、真实 MLP CA 输入与学习权重、BF16 autocast、checkpoint/RNG 和混合高阶。复核目标设备 int64 scatter/carry/乘积与比较、native FTZ 以及整数值写回后实际下游消费。
- 正式容量测量联合候选比例、普通候选形成及同步、每行矩累加、整数平方与中点搜索次数、48-limb lane 银行的并存内存、完整索引和输出 clone、实际 allocator 峰值与训练/推理吞吐。CPU 定向证据不替代目标环境实测。
- 适用边界：仅保证已选有限存储 token、两路有限非零存储上游、实际有效 count>1 的联合一阶 VJP 按真实总体方差一次 nearest-even 舍入；原未选普通 lane、独立 mean-only/std-only 分支、真实非有限因子、高阶 live 图的极端数值、上游已丢失的位和后续 BF16/FTZ 消费不在恢复承诺内。新增 row/lane 候选、非零索引同步、整数平方/进位与多次中点比较可能增加设备资源代价；65536仅限制单次 token 工作块及每个48-limb 比较银行，不是全部索引、完整结果 clone、并存整数银行或全局峰值上限。目标 Windows/CUDA BF16、FTZ、实际默认容量资源/吞吐、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、真实 TensorBoard、第三方 PLY 及全部历史有效待验集中验收。
- 不要求用户逐轮分散验证；EC-01 至 EC-197 全部历史有效待验保留，以上并入最后统一验收。

## EC-199 · 共享 FP32 独立总体标准差 VJP 的精确一次舍入

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终生产实现新增2项专项与前轮36项直接相关功能回归同次全部通过（38项，31.524秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- 目标 Windows/Python3.11/CUDA BF16：移植并复跑 `tests.geometry_convolution.TestComponents.test_pooling_independent_std_vjp_single_rounding`、`tests.geometry_convolution.TestComponents.test_mlp_ca_independent_std_vjp_reaches_real_gate` 及前轮36项相关回归。按实际存储 FP32 token、上游、有效 int64 count 独立整数参考核对纯 std 与正负零 mean、微小梯度、中点及 signed zero、宽指数/近均值、常值、有效 mask 空洞、非连续分组、分块、真实非有限、混合上游、真实 MLP CA 权重/输入梯度、BF16 autocast、checkpoint/RNG、高阶图；区分 native FTZ 与整数写回后的实际下游消费。
- 正式容量测量独立及联合候选占比、逐行矩、整数平方比/中点搜索、lane 分组及 nonzero 同步、48-limb 工作银行和真实 allocator 峰值、整网训练/推理吞吐；不以 CPU 功能结果推断实机加速。
- 适用边界：仅对已选有限独立 std 一阶 VJP（mean 上游缺失或存储零、std 上游有限非零、实际有效 count>1）以存储因子和真实总体方差保证一次 nearest-even 舍入；EC-198 已选联合路径保持。普通未选 lane、独立 mean-only、真实非有限、高阶 live 图极端数值、上游已丢失的位及后续 BF16/FTZ 消费不在本轮恢复承诺内。增加的候选形成、行矩、lane 分组、整数平方及中点搜索可能增加资源代价；65536仅约束单次 token 工作块及每个48-limb 比较银行，不是完整索引/输出 clone/并存银行或全局显存上限。目标 Windows/CUDA BF16、FTZ、正式容量资源/吞吐、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、真实 TensorBoard、第三方 PLY 与全部历史有效待验继续统一验收。
- EC-01 至 EC-198 全部历史有效待验保留，不要求用户逐轮分散验证；本轮并入最终统一验收。

## EC-200 · 默认精确 GELU 驻点附近的稳定解析反向

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项真实专项及5项直接相关回归同次全部通过（7项，0.849秒，0失败、0错误、0跳过，退出码0）。扩展28项回归运行超过40秒工具时限，未计为通过；本轮不逐项追加大规模验证。解释器出现与项目无关的 spreadsheet runtime warmup 警告，未影响已完成测试及退出码。CUDA 不可用。
- 在目标设备复跑本轮两个专项 `tests.geometry_convolution.TestComponents.test_learned_gelu_stationary_slope_and_mixed_derivatives`、`tests.geometry_convolution.TestComponents.test_default_mlp_gelu_stationary_gradient_checkpoint_and_padding` 及报告所列回归，使用实际存储 FP32/BF16 输入、独立 FP64 解析参考，检查驻点邻接字、区间边界、正负有限上游、混合高阶、默认 MLP 与因果卷积、无效 mask、checkpoint/RNG。
- 扩展28项回归未完整执行，后续统一复跑 GC/CGC、EC-198/199、双记忆、Encoder/GRC、Decoder 的相关功能回归及完整 test_core。
- 局部多项式是同一 GELU 解析斜率的有限精度评价，不承诺全域正确舍入、所有次正规最终乘积或任意阶高阶导数精确。BF16 在实际已存储输入和上游处求值，不恢复先前投影丢失的信息。向量化局部判断与 Horner 会增加反向临时张量和运算，不新增设备主机同步、整数搜索或持久缓存；实际目标 GPU 工作区、吞吐和 FTZ/BF16 行为待实测。其余全量 test_core/CLI、真实 TensorBoard、第三方 PLY、真实工业学习、正常 EOS/P5及 EC-01 至 EC-199 全部历史有效待验统一保留。

## EC-201 · 共享 SiLU 驻点附近的稳定解析反向

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项和6项直接相关回归同次全部通过（8项，0.895秒，0失败、0错误、0跳过，退出码0）。覆盖驻点邻接 FP32 字、局部区间及切换边界、非连续布局、正负大上游、FP32/CPU BF16 autocast、原生前向、混合高阶、真实 SwiGLU/SiLU MLP 学习权重与输入梯度、无效 mask、非重入 checkpoint/RNG，以及 EC-45 负尾和 EC-200 GELU 专项。CUDA 不可用。解释器有与项目无关的 spreadsheet runtime warmup 警告，未影响实际运行及退出码。
- 在目标 Windows/Python3.11/CUDA BF16 复跑 `tests.geometry_convolution.TestComponents.test_learned_silu_stationary_slope_and_mixed_derivatives`、`tests.geometry_convolution.TestComponents.test_silu_stationary_gradient_real_swiglu_and_mlp` 及本轮6项直接相关回归；以实际存储 FP32/BF16 输入和上游、独立 FP64 参考核查驻点邻接字、切换边界、正负大上游、非连续布局、真实非有限、混合高阶、实际 SwiGLU 与 MLP 权重及输入梯度、原生 autocast、无效 mask、checkpoint/RNG。核查设备 expm1 精度和 FTZ，记录临时张量、实际 allocator 峰值和正式容量吞吐。
- 仅整改 SiLU 驻点附近的解析斜率评价，不承诺全域正确舍入、极端次正规末端乘积或任意阶高阶导数的精确性；BF16 按实际存储因子求值，不恢复先前投影或设备 FTZ 已丢失的位。向量化局部选择和 expm1 增加反向逐元素运算及临时张量，实际 CUDA BF16、FTZ、正式容量峰值显存和训练吞吐待实测；不声称实机加速。本轮未重新执行全量 test_core/CLI、完整训练及真实数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-200 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中验收，不要求用户逐轮分散验证。

## EC-202 · 共享 FP32 Softplus 正半轴提前饱和与非线性曲率恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项真实功能专项及4项直接相关原回归同次全部通过（6项，0.816秒，0失败、0错误、0跳过，退出码0）。覆盖原反例、8和20切换边界（含相邻存储字）、非连续布局、正负大上游、signed zero、真实非有限、CPU BF16 autocast 下的显式 FP32、真实两轴尺寸及厚度参数化、真实 ADD/EOS 平衡损失的一阶与二阶导数、非重入 checkpoint，以及原负尾、Hungarian 匹配、Softplus 普通导数与非有限专项。CUDA 不可用。解释器出现与工程无关的 spreadsheet runtime warmup 警告，不影响实际测试与退出码。
- 目标 Windows/Python3.11/CUDA BF16：移植并复跑 `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_positive_tail_vjp_and_curvature`、`tests.set_supervision.TestPlateSetMath.test_balanced_eos_positive_tail_curvature_checkpoint` 及本轮4项既有回归；使用设备实际存储 FP32 输入和上游、独立 FP64 补数与曲率参考核对区间边界、有限上端、正负零、真实非有限、非连续布局、实际尺寸/厚度、真实平衡 EOS、checkpoint 与 autocast。关注 CUDA addcmul 舍入及 FTZ、实际工作区和训练吞吐。
- 本轮仅整改选中正半轴的解析 VJP 与 live 曲率；不承诺 addcmul 在所有设备融合为 FMA、任意次正规最终乘积或全域正确舍入、任意高阶/混合方向精确性。BF16 autocast 下几何与损失仍显式 FP32，不恢复上游投影/FTZ 已丢失的位。额外逐元素 mask、exp、addcmul 和临时张量的目标 CUDA 资源及实际吞吐待测，不声称加速。未重新执行全量 test_core/CLI、完整训练及真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-201 全部历史有效待验（含 EC-200 未完成的扩展28项回归）集中保留，不要求用户逐轮分散验证。

## EC-203 · 共享 LayerNorm 有限宽特征归一化范围保护

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项真实功能专项与4项既有直接相关回归同次全部通过（6项，3.400秒，0失败、0错误、0跳过，退出码0）。覆盖普通行 native 前向逐值相等、宽幅异号/同号近常值/真常值、FP32 上端及次正规方向、非连续布局、实际存储 FP32/BF16 输入和独立 FP64 公式参考、学习 affine 参数和输入 VJP、真实非有限、no_grad、真实 Observation Memory 细粗双 bank 及 padding、非重入 checkpoint、CPU BF16 autocast，以及原 Encoder、双记忆及增量 Decoder CPU BF16 整体组件回归。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告，未影响实际测试及退出码。
- 目标环境复跑本轮两项新增专项及四项已有回归。使用设备实际存储 FP32/BF16 特征和 FP64 独立参考，核对普通/宽幅混合行、同值大行 epsilon、正负极值、非连续、真实非有限、padding、输入及 affine VJP、no_grad、非重入 checkpoint 和三个真实网络组件。记录 GPU BF16 autocast 输出 dtype、aminmax/ldexp 支持、次正规消费/FTZ、正式容量显存和长序列耗时，尤其测量无宽幅候选时逐层新增向量化工作区与吞吐开销。
- 本轮是有限宽输入的 LayerNorm 范围保护，并非普通行舍入整改或全域正确舍入承诺。极端上游与 affine 权重乘积、微小径向/中心残差、前序 BF16/FTZ 已丢失的位、任意高阶方向及最终超 dtype 的真实结果不在恢复承诺内。CUDA 无候选主机同步，但每次 normalizer 需要额外逐行 extrema、掩码、工作单位与向量化恢复分支；即便全为普通行也存在额外设备算子/临时张量及训练图，实际正式容量峰值、长 Decoder 序列吞吐和 CPU/GPU 差异待实测，不宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备 autocast/aminmax/ldexp/次正规回写及权重兼容性继续集中验收。本轮未重新执行全量 test_core/CLI、完整训练、真实工业学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-202 全部历史有效待验（含 EC-200 未完成的扩展28项回归）保留，不要求用户逐轮分散验证。


## EC-204 · 共享 LayerNorm 大公共偏移近常值行的中心化与梯度恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项真实功能专项与 EC-203 的6项直接相关既有回归同次全部通过（8项，10.022秒，0失败、0错误、0跳过，退出码0）。覆盖正负公共偏移、正常及近 epsilon 尺度的有限行、真常值、1/64 选择边界、实际存储 FP32/BF16、非连续布局、普通行 native 逐值相等、输入与 affine VJP、独立 FP64 参考、混合高阶、无 affine、no_grad、真实非有限，及真实 Observation Memory 细粗双 bank 学习输出/两独立投影权重梯度、NaN padding、非重入 checkpoint/RNG、原 EC-203 宽幅保护及 Encoder、双记忆、增量 Decoder CPU BF16 联调。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告，不影响 unittest 结果及退出码。
- 目标环境执行 CONSTRUCTION_REPORT.md 中本轮8项入口，特别是 `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp` 与 `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`；使用设备实际存储字和独立 FP64 参考，覆盖正负公共偏移、1/64 与 64*sqrt(eps) 两个触发条件及相邻边界、同号常值、BF16 极值比较、未选行与宽幅混合、真实非有限及 mask、实际双 bank 学习参数、混合 VJP、checkpoint/RNG。核对 FP32/BF16 设备输出与回写、FTZ、普通和近常值候选的峰值工作区及真实长序列吞吐。
- 本轮只对已选近常值/宽幅行实施数值保护；1/64 与 64*sqrt(eps) 是自主选定的保守触发条件，不是全域误差界，未选普通行保留原生舍入；不保证极端上游与 affine 乘积、微小径向/中心残差、任意高阶方向、前序 BF16/FTZ 已丢失位或最终超 dtype 结果的恢复。CUDA 仍无候选主机同步，额外逐行比较和更多近常值行进入原 EC-203 恢复分支，目标 Windows/Python3.11/CUDA BF16、FTZ、实际存储字、autocast、真实正式容量 allocator 峰值、长序列训练/推理吞吐及设备差异集中待验，不声称加速。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-203 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中保留，不要求用户逐轮分散验证。


## EC-205 · 共享 LayerNorm 保护分支有限宽反向方向的范围恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；最终代码新增2项真实功能专项及 EC-204 的8项直接相关回归同次全部通过（10项，3.843秒，0失败、0错误、0跳过，退出码0）。覆盖宽幅/近常值/真常值、正负有限大方向、2**64 附近工作单位、上端特征、真实常数方向、普通行原生输出/VJP、实际存储 FP32/BF16、非连续布局、独立 FP64 参考、live 混合高阶、局部 forward AD、no_grad、真实非有限方向、真实细粗双 bank 学习 affine 与两独立投影权重、NaN padding、非重入 checkpoint/RNG、Encoder/双记忆/增量 Decoder CPU BF16。真实 dual-memory 使用每通道有限直接上游 [1e38,1.5e38,1.5e38,1e38] 而不是不必要的超范围标量 loss；两个 bank 的参数梯度均有限。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告，不影响 unittest 结果及退出码。
- 目标环境复跑 CONSTRUCTION_REPORT.md 中10项入口，特别是 `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp` 和 `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`；按实际存储 FP32/BF16、独立 FP64 参考，核查宽方向、公共偏移、设备 frexp/ldexp/FP32/BF16/FTZ、局部 forward AD、高阶图、双 bank affine 及投影、checkpoint/RNG。测量真实正式容量工作区及长序列训练/推理吞吐。
- 本轮仅修复 EC-203/204 已选保护行中，归一化核心所接收的实际有限 FP32 方向在反向归约中提前溢出的缺陷。2**64 是自主选定的保守工作上界，不是全域正确舍入或精确径向/近中心残差保证；方向宽指数分布中极小项、先前 affine 上游乘积 g*weight 已溢出/下溢、affine 参数归约、未选普通行的原生 VJP、极端 epsilon、任意高阶方向、前序 BF16/FTZ 丢失位及最终真实超 dtype 不在恢复承诺内。不改变 native 普通行的舍入；保护行普通方向的解析反向舍入可能不同于旧自动微分。新增重算总体矩及方向缩放/归约临时量；CUDA 无新增候选主机同步，但全为普通行时 CUDA 原双分支仍有额外保护路径反向工作，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、实际设备存储/回写、forward AD、checkpoint、真实正式容量 allocator 峰值和长序列吞吐集中待验。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-204 全部历史有效待验（含 EC-200 未完成的扩展28项回归）集中保留，不要求用户逐轮分散验证。

## EC-206 · 共享 LayerNorm 保护分支学习 affine 乘积反向范围恢复

- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；最终源码新增2项功能专项与 EC-205 的10项直接相关回归同次全部通过（12项，3.976秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16 特征及 affine 存储、有限超范围 g*w、配对指数不同通道、正负公共偏移/宽幅/真常值、总物理指数超过127的真零方向、普通行逐值原生 VJP、bias=False、no_grad、真实非有限、非连续布局、独立 FP64 参考、live 混合导数、局部 JVP、真实细粗双 bank 学习 affine/独立投影权重和 bias、NaN padding、非重入 checkpoint/RNG 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器出现与项目无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告，不影响实际 unittest 结果及退出码。
- 目标环境复跑 CONSTRUCTION_REPORT.md 中12项入口，尤其 `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp` 和 `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`；使用实际存储 FP32/BF16 数据及独立 FP64 参考，核查配对指数128/129选择、逐通道尺度分配、物理指数超过127的真零方向、有限/真实非有限、无 bias、混合高阶及局部 JVP、真实双 bank 独立投影、checkpoint/RNG、设备 frexp/ldexp、整数指数运算和 FTZ。测量正式默认容量工作区和长序列训练/推理吞吐。
- 本轮仅恢复 EC-203/204 已选保护行中潜在 FP32 乘积溢出的有限 g*w 输入 VJP；配对指数和>128、工作峰值指数64及各操作数工作指数至120为自主选择的保守范围边界，不保证所有极端指数宽差小项、次正规/FTZ、近径向/中心抵消、先前乘积下溢、affine 参数梯度乘积与归约、未选普通行 native VJP、affine 后乘的极端 JVP、极端 epsilon、任意高阶方向或最终真实超 dtype 的恢复。普通未选行及保护分支前向不变；有限非候选乘积的缩放因子为1，仍使用 EC-205 的方向保护。新增逐通道 frexp/整数工作指数/缩放临时量与重算，CUDA 无新增候选主机同步，但即使全为普通行也有原双分支及新增保护反向算子，实际正式容量 allocator 峰值、训练/推理长序列吞吐仍待测，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备实际存储/回写、局部 forward AD、checkpoint 以及全部历史有效待验集中保留。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-205 全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续保留，不要求用户逐轮分散验证。

## EC-207 · 共享 LayerNorm 保护分支学习 affine 参数归约范围与抵消恢复

- 当前证据：Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-206 的12项直接相关回归同次全部通过（14项，5.769秒，0失败、0错误、0跳过，退出码0）。覆盖有限逐项乘积溢出、有限 bias 抵消、FP32 次正规乘积联合一次舍入、非连续双 token 轴、实际 FP32/BF16、冻结 weight、bias=False、真实非有限和真实最终溢出、普通通道原归约及原生普通行、live 混合导数、真实双 bank 学习参数与独立投影、NaN padding、非重入 checkpoint/RNG、原 EC-203–206 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际测试或退出码。
- 目标环境与范围：仅对保护分支中选中的有限实际存储 FP32 因子收缩保证一次 nearest-even 舍入；不恢复原归一化因子自身舍入误差、未选普通通道、原 native 与保护分支的独立参数梯度合并、跨模块/跨样本参数累积、输入 VJP 的其他极端方向、任意阶高阶数值或后续 BF16/FTZ 消费。候选为全微小且有非零存储因子对，或多 token 的非有限中间归约/强抵消（32*FP32 epsilon 相对绝对和）；真实非有限因子保留原传播，真实最终超范围保留 Inf。新增逐通道候选判断及一次共享 nonzero 索引提取（CUDA 可能引入设备主机同步，即使无实际候选），有候选才展开 token 银行并复用65536项分块整数累加；此预算非全局内存上限。目标 Windows/Python3.11/CUDA BF16、FTZ、实际设备回写、候选同步/工作区、正式容量资源/吞吐及全部历史有效待验继续集中验收，不声称加速。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-206 的历史有效待验（含 EC-200 未完成的扩展28项回归）保留，不要求用户逐轮分散验证。
- 追加专项入口（集中验证，不要求当前用户执行）：

```powershell
py -3.11 -m unittest -v tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions
py -3.11 -m unittest -v tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint
```

- 目标设备须复查有限乘积提前溢出、强抵消、微小因子写回、真实非有限、实际 BF16 autocast、学习参数冻结、非连续布局、原 native/保护分支边界、非重入 checkpoint/RNG，记录正式容量下候选同步与整数工作区、训练吞吐。全部历史待验保持。

## EC-208 · 共享 LayerNorm 保护行微小 affine 输入 VJP 范围恢复

基线 v4.1.207 实测 RangeSafeLayerNorm(4)，x=[1e20]*4，w=[2**-80]*4，g=[2**-70,-2**-70,2**-70,-2**-70]，默认 eps=1e-5：原输入 VJP 为全零。本轮恢复 [±2.2141e-43] 交替符号，CPU FP32 存储正幅度字为158，负幅度字为0x8000009e，与独立 FP64 公式 g*w/sqrt(eps) 转 FP32 的各字一致。

EC-208 自主选择修复 EC-206/207 已记录的保护行输入反向范围遗留问题：有限微小上游 g 与学习 affine 权重 w 的乘积在进入归一化 Jacobian 前下溢，即使真实物理输入 VJP 可表示也会错误清零。保留原前向、保护行选择、普通 native 路径、EC-206 宽乘积保护与 EC-207 参数 VJP。对有限且实际非零配对指数峰值<=-120 的全微小行，在乘积形成前分配正常二进制工作单位放大两个 live 操作数，工作指数目标 -32、总放大最多120位；中心/径向投影及逆标准差完成后才联合回写物理指数。零配对的全部放大分配到零操作数，避免其任意大有限另一因子产生假 0*Inf；真实非有限行不修补。保留原参数名、权重 schema、模型数学、配置及 live 混合导数，不新增 FP64 生产计算、持久状态或额外设备主机同步。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-207 的14项直接相关回归同次全部通过（16项，5.349秒，0失败、0错误、0跳过，退出码0）。覆盖原错误零、正负方向、真常值和近常值、非连续布局、实际 FP32/BF16 特征和 affine 存储、零方向、零配对的大有限另一因子、真实非有限上游、普通 native 行前向与输入 VJP 逐值不变、no_grad、live 混合导数，真实 Observation Memory 细粗双 bank 学习型投影的输入/权重/bias 梯度、NaN padding、非重入 checkpoint/RNG、原 EC-203–207 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际测试或退出码。

本轮仅恢复 EC-203/204 已选保护行中的全微小有限 affine 输入方向；-120、-32 与最多120位是自主选定的保守工作边界，不是全域正确舍入保证。混合大/小配对指数行的极小项、缩放前已被 FTZ 或投影丢失的存储位、极端近中心/径向抵消、次正规末端二次舍入、最终超 dtype 范围、任意高阶方向、极端 epsilon、原 native 与保护分支参数梯度合并及跨模块/样本累积不在本轮恢复承诺内。增加存储非零位判断、带符号工作指数及零配对选择等向量算子和临时量；不新增候选主机同步，但 EC-207 原参数候选同步仍在，目标 Windows/Python3.11/CUDA BF16、FTZ、frexp/ldexp/存储位、设备最终次正规回写、实际投影梯度、正式容量 allocator 峰值和长序列吞吐集中待验，不声称加速。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-207 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中保留，不要求用户逐轮分散验证。

专项入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`

## EC-209 · 共享 LayerNorm 保护行近径向抵消与 epsilon 梯度恢复

基线 v4.1.208 实测 RangeSafeLayerNorm(4)，x=[1e20,-1e20,1e20,-1e20]，默认 weight=1、bias=0、eps=1e-5，g=[1e38,-1e38,1e38,-1e38]：原输入 VJP 全零；独立解析物理值幅度约 9.999999079059416e-28，现恢复交替正负幅度 9.999998346522067e-28。原归一化方向舍入为 ±1 后，径向投影丢失了非零 epsilon 导数。

EC-209 自主选择修复 EC-208 已记录的保护行近径向抵消缺陷，不扩展 LayerNorm 前向保护行选择。共享 `_layer_norm_work_direction` 保留普通结果，对有限、严重抵消且工作尺度满足边界的行紧凑选择，在实际存储的缩放特征 v 与方向 h 的两个特征极值锚点之间作 h=r+a*v+常数的分解；横向残差分子使用六项带符号存储 FP32 乘积的精确累加与一次 FP32 舍入，复用原分块整数恢复器，保持 live 解析表达式；独立计算 epsilon 径向分量，将 epsilon、特征单位的三次幂、方向单位及 affine 单位的指数联合回写，不以舍入后 1-mean(n*n) 作为真实非零径向因子。原前向、普通 native 路径、非候选保护行、已有 affine 输入/参数 VJP、配置、参数名、权重 schema 与模型数学保持；共享 Encoder、双记忆、Decoder 调用点无需改动，无新增 FP64 生产设备算子或持久状态。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-208 的16项直接相关 CPU 回归同次全部通过（18项，3.980秒，0失败、0错误、0跳过，退出码0）。覆盖正负纯径向、非对称多值、近径向非零横向残差、公共偏移、非连续实际 FP32/BF16、真实常方向零、真实非有限隔离、no_grad、live 上游混合导数、无 affine 局部 JVP、实际 Observation Memory 细粗独立投影及学习 affine 梯度、NaN padding、非重入 checkpoint/RNG，以及 EC-203–208、Encoder/双记忆/增量 Decoder CPU BF16 既有回归。CUDA 不可用。与项目无关的 spreadsheet runtime 启动警告和 Torch JIT 弃用警告不影响上述 unittest 结果。

本轮仅恢复 EC-203/204 已选保护行中实际存储工作方向的严重径向抵消；64*FP32 epsilon 相对抵消筛选、中心方向幅度>=2**-64、缩放特征跨度与工作标准差>=2**-16 为自主选择的保守工作边界。六乘积行列式对已存储工作因子精确累加一次舍入，不保证原始未缩放因子的全域精确性、已丢失的 affine/FTZ 位、极端中心化残差、非候选普通行、极端 epsilon、任意高阶方向、物理两分量分别超范围后的抵消或最终次正规一次正确舍入。新增逐行候选选择和一次 nonzero 紧凑索引，CUDA 可能产生主机同步（无候选时亦可能），只在候选中 gather 工作银行并复用65536项预算的整数分块恢复；索引与候选银行不是全局内存上限。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及 frexp/ldexp、实际整数工作区、候选同步、正式容量峰值与长序列吞吐、整网真实训练及全部历史有效待验统一执行，不声称加速。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard 或第三方 PLY；EC-01 至 EC-208 的全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

专项入口（最终集中验证）：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_radial_epsilon_vjp`
- `tests.dual_memory.TestObservationMemory.test_radial_epsilon_observation_output_norm_checkpoint`

目标设备补验非对称多值及纯径向/近径向，独立 Decimal 参考、实际 CUDA FP32/BF16/FTZ、真实双 bank 投影、checkpoint/RNG、设备指数恢复与候选整数工作区、正式容量资源及吞吐。其余所有历史验收不取消。

## EC-210 · 共享 LayerNorm 保护行极小方向工作尺度与中心化梯度恢复

EC-210 自主选择修复 EC-209 已明确记录的微小工作方向边界：共享 `_layer_norm_work_direction` 对全微小、非零且有限的实际 FP32 工作方向（frexp 指数≤-64）增加正常二进制工作单位，目标工作指数 -32，最多放大120位；保留 live 方向，先完成中心化、径向投影、逆标准差及 EC-209 epsilon 径向恢复，再组合 affine/方向/特征指数回写。普通方向原计算顺序保持，原生普通行及前向保护选择不变。联合物理指数可低至 -360，使用最多三个正常二进制因子，微小方向延后主要衰减，减少提前次正规舍入。不新增 FP64 生产算子、持久状态或候选主机同步；原共享 Encoder/双记忆/Decoder 调用、模型数学、配置、参数名和权重 schema 保持。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项实际功能测试与 EC-209 的18项直接相关回归同次通过（20项，6.330秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/BF16、非连续布局、正负微小径向及常值中心化、真实零方向、普通 native 行精确不变、真实非有限隔离、no_grad、live 上游混合导数、无 affine JVP、CPU 次正规字、联合三工作单位下的真实零、实际 Observation Memory 细粗独立学习投影、输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，及既有 Encoder、双记忆、增量 Decoder CPU BF16 回归。CUDA 不可用。无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响实际 unittest 结果。

本轮仅扩展已选保护行的全微小工作方向，-64、-32、120位为自主选定的保守工作边界。不保证混合宽指数方向的小分量、已丢失的 affine 乘积/FTZ 位、极端 epsilon、任意高阶或最后次正规值的全域正确舍入；原 EC-209 候选条件、整数恢复器资源边界及非候选径向残差限制仍有效。增加逐行指数筛选、物理尺度和逐元素乘法，未声称性能提升；目标 Windows/Python3.11/CUDA BF16、FTZ、存储字/frexp/ldexp、实际长序列及正式容量资源、整网训练与真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5。EC-01 至 EC-209 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

目标设备专项入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_tiny_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_tiny_direction_observation_output_norm_checkpoint`

其余直接相关18项入口见 CONSTRUCTION_REPORT.md；在目标环境统一执行完整回归。

## EC-211 · 共享 LayerNorm 保护常值行宽指数混合方向中心化恢复

EC-211 自主选择修复 EC-210 已记录的混合宽指数方向遗留缺陷，限定在 EC-203/204 已选保护分支的真实常值特征行。共享 `rgformer/components.py::_layer_norm_constant_recovery` 从原始存储 FP32 上游 g（有 affine 时同时读取实际学习权重 w）恢复 h_i=g_i 或 g_i*w_i 的精确带符号整数乘积。利用常值行的解析 Jacobian `(C*h_i-sum(h))/(C*sqrt(eps))`，每行仅精确累计一次 sum(h)，复用21-limb radix-2**30 累加器，在有界 lane 块中构造 C*h_i-sum(h)，将工作标准差的二进制指数与正常 reciprocal mantissa 直接作用于整数分子，避免共同工作单位或中心化先丢失低位，以及先舍入中心化分量再由 epsilon 放大。通过 `_SelectedGradientValues` 保留原 live 解析 VJP/混合导数图。非候选保护行、原生普通行、前向保护选择、EC-209 径向及 EC-210 全微小方向恢复、学习 affine 参数归约均保留，不新增 FP64 生产设备算子、持久状态、配置或参数；共享 Encoder/双记忆/Decoder 调用、数学、参数名及权重 schema 不变。

基线 v4.1.210 实测无 affine RangeSafeLayerNorm(4)，x=[1e8]*4、eps=1e-5、g=[1e30,1,-1e30,0]：旧小通道 VJP 为 [316.227783203125,0]，修复后为 [237.17083740234375,-79.05694580078125]；独立 Decimal 180位物理公式转 FP32 为 [237.1708221435547,-79.05693817138672]，均在正常 FP32 舍入误差内。另实测 g=[2**120,2**-149,-2**120,2**-149] 的两个小通道修复后为 2.214051573633211e-43，与独立参考的 CPU FP32 字相同；两大通道真实超范围仍为正负 Inf。新增专项覆盖 affine 原始配对乘积超 FP32 及混合工作单位丢位后的小通道恢复，未将真实最终超范围裁剪为有限。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项功能专项与 EC-210 的20项直接相关 CPU 回归同次全部通过（22项，4.575秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16、4/5通道、非连续布局、正负混合宽指数、原始 affine 因子对、真实最终 Inf、CPU 次正规字、强制跨分块、真实零和非有限隔离、普通 native 行逐值不变、live 上游混合导数、无 affine JVP、实际 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及既有 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响 unittest 结果。

本轮仅恢复保护分支真实常值行中实际有限工作方向同时含正负且最小幅度不超过峰值 2**-16 的混合范围情形；宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 是自主选定的保守实现边界。整数中心化分子对实际存储原始因子精确；倒数 mantissa 仍为 FP32 近似，不宣称对真实 sqrt(eps) 全域正确舍入。非候选/非恒值行、同号混合近中心抵消、极端 epsilon、前序 BF16/FTZ 已丢失位、任意高阶数值、affine 参数的 native/保护分支合并及跨模块/样本累积不在本轮恢复承诺内。新增逐行选择与一次 nonzero 紧凑索引（CUDA 可能额外同步，即使无候选），使用65536项工作预算的分块整数处理，但候选索引、非连续银行复制、整数 limb 临时量及修复值列表不是全局内存上限。不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及设备整数 scatter/reduction、frexp、候选同步和实际工作区、正式容量与长序列吞吐、真实整网训练和数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-210 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

目标设备专项入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_mixed_scale_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_constant_mixed_scale_observation_output_norm_checkpoint`

其余直接相关20项入口见 CONSTRUCTION_REPORT.md；用户最终统一执行累计验证。

## EC-212 · 共享 LayerNorm 保护常值行近均值抵消及 affine 乘积残差恢复

EC-212 自主选择修复 EC-211 明确记录的同号混合近中心抵消缺陷，并覆盖舍入后看似恒定的 affine 方向。在 `rgformer/components.py::_layer_norm_constant_recovery` 保留 EC-211 异号宽范围候选，新增实际保护常值特征行中的近均值候选：以已经二次中心化的工作 tangent 最小绝对值与同一工作单位的方向峰值比较，阈值为 64×FP32 epsilon；对有 affine 的行检查原始实际存储 g 与 w 是否跨通道变化，不把舍入后的恒定乘积误判为真实恒定方向。继续从原始 FP32 存储因子精确累积 `C*h_i-sum(h)`（h=g 或 g*w），复用 EC-211 的 21-limb radix-2**30 分块及标准差指数/倒数 mantissa 物理回写，通过 `_SelectedGradientValues` 保留原 live 解析图。真实恒定精确乘积保持零，真实超范围保留 Inf，非有限原始因子不恢复。前向、原生普通行、非候选保护行、原有 EC-209/210/211 保护、学习 affine 参数 VJP、配置、模型数学、参数名及权重 schema 不变；没有新增 FP64 生产设备算子、持久状态、候选 nonzero 或主机同步调用。

基线 v4.1.211 实测无 affine，x=[65536]*4，g=[2**90,1,2**89,2**89]，原最后两通道 VJP=[0,0]，本轮恢复 [-79.05694580078125,-79.05694580078125]，独立 Decimal 200 位物理公式转 FP32 为 [-79.05693817138672,-79.05693817138672]；全负方向符号反转。有 affine 时 g=[1048576,1048576.125,1048576,1048576]，w=[1,1-2**-23,1,1]，旧整行 VJP 为零，修复后为 [1.178040292870719e-06,-3.534120878612157e-06,1.178040292870719e-06,1.178040292870719e-06]，与独立参考 [1.1780401791838813e-06,-3.5341206512384815e-06,1.1780401791838813e-06,1.1780401791838813e-06] 一致到 FP32 舍入误差。实际 BF16 可存储 g=[128,129,128,128] 与 FP32 学习权重 w=[1,float32(128/129),1,1] 的旧乘积均舍入为128；新 VJP 恢复约 [3.769729e-05,-1.130919e-04,3.769729e-05,3.769729e-05]，并通过真实双 bank 梯度验证。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项及 EC-211 的22项直接相关回归同次通过（24项，14.742秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16（混合精度 FP32 affine）、4/5通道、非连续布局、同号正负宽指数、舍入后恒值的 affine 乘积、真实精确恒定乘积、原始配对乘积超 FP32 且最终部分真实 Inf、强制跨分块、真实零、非有限隔离、普通 native 输入 VJP 逐值不变、no_grad、live 上游混合导数、无 affine 局部 JVP、真实 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及原 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际 unittest 退出码。

新增候选仅作用于 EC-203/204 已选择的真实常值特征行，64×FP32 epsilon 为自主选择的保守相对抵消判据，沿用 EC-211 宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 及65536项分块工作预算。对入选实际存储因子精确累计整数中心化分子，标准差倒数 mantissa 仍为 FP32 近似；不保证全域正确舍入、带外残差、非恒值行、此前投影/BF16/FTZ 已丢失位、极端 epsilon、任意高阶数值、有 affine 局部 JVP 后乘范围、native/保护参数梯度合并或跨模块/样本累计。增加逐行选择计算并可能扩大既有紧凑候选索引及整数工作区；复用原 nonzero（CUDA 仍可能同步），工作预算非全局内存上限，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备整数 scatter/reduction、实际存储位及 frexp/ldexp、候选同步和工作区、默认容量资源/长序列吞吐、真实整网训练及数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-211 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

目标设备专项入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_near_mean_recovery`
- `tests.dual_memory.TestObservationMemory.test_constant_near_mean_observation_output_norm_checkpoint`

目标设备补验同号正负宽指数、近均值及精确原始 affine 乘积，实际 BF16/FP32 学习权重、真实双 bank、checkpoint/RNG、设备整数累加及末端写回、候选索引和正式容量资源。其余22项入口见 CONSTRUCTION_REPORT.md；历史待验不取消。


## EC-213 · 共享 LayerNorm 保护行 affine JVP 物理范围恢复

EC-213 自主选择 EC-212 明确保留的 affine 局部 JVP 后乘范围缺陷。`rgformer/components.py::_layer_norm_post_affine` 在已选保护行的无 affine 裸导数非有限或非正规时，分离有限实际存储 numerator、denominator 与输出学习权重的正常二进制工作单位，组合整数指数后回写物理值。保持 JVP=weight*J(x)*dx 的正确权重位置，不将其误写为 VJP 的 J(x)*(weight*dx)。常值行复用 EC-211/212 有界整数中心化恢复器，将每通道输出权重的存储 mantissa/指数并入末端物理回写，包括混合宽指数中心化及局部非有限权重的原传播；径向恢复在裸物理和不正常时对横向与 epsilon 径向分量分别作输出权重范围保护。保留原生普通行、前向、训练 VJP、学习 affine 参数 VJP、参数切向和 bias 切向的原解析规则、配置、模型数学、权重 schema。未新增 FP64 生产设备算子或持久状态。仅 affine JVP 增加计算，复用原有候选 nonzero。

基线 v4.1.212 实测 x=[65536]*4、eps=1e-5、dx=[2**125,-2**125,2**125,-2**125]、w=[2**-80]*4 的实际 LayerNorm 局部 forward AD 返回交替 Inf；新版使用等幅正/负及零输出权重的定向反例，恢复前两通道 +1.1126275989045248e16，第三通道真实零，第四通道 w=1 的真实最终 -Inf；独立 Decimal 220位公式前两通道转 FP32 为 +1.1126274915303424e16。另实测非恒值 x=[1e20,-1e20,1e20,-1e20]、dx=[2**-125,2**-125,-2**-125,-2**-125]、w=[2**120]*4 修复后横向幅度 3.124999900829758e-22，与独立参考相同；相同 x、dx=[1,-1,1,-1] 的 epsilon 径向幅度 1.329227947051076e-29，与独立参考相同。最终新增专项对二进制精确非恒值输入和实际 CPU BF16 同样通过。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项与 EC-212 的24项直接相关回归同次全部通过（26项，6.930秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/CPU BF16、正负和零输出权重、真实最终 Inf、非连续特征、常值行混合方向和 CPU 次正规输入、强制跨分块、非恒值横向下溢、epsilon 径向下溢、真实零、非有限方向隔离、普通 native JVP 逐值不变、真实 weight/bias dual 和普通 live 混合导数、实际 Observation Memory 细粗独立学习投影的输出归一化边界局部 JVP 及 NaN padding；既有实际训练反向、非重入 checkpoint/RNG、Encoder/双记忆/增量 Decoder CPU BF16 回归保持通过。CUDA 不可用。解释器启动时出现与项目无关的 spreadsheet runtime warmup 警告，不影响 unittest 退出码。

本轮只修复 EC-203/204 已选保护行的 affine 局部 JVP 输入导数后乘范围。FP32 正规范围边界和 [-120,120] 正常二进制单位为自主选择，常值整数恢复沿用宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 和65536项分块工作预算；倒数与权重 mantissa 相乘仍为 FP32 近似，不保证全域正确舍入。非候选行的原舍入、非恒值混合方向在工作中心化中已丢失的低位、带外径向抵消、极端 epsilon、径向与横向分别回写后抵消、weight/bias 参数切向间最终加法范围、任意极端高阶导数、前序 BF16/FTZ 已丢失位、native/保护参数梯度合并及跨模块/样本累计不在恢复承诺内。实际端到端 Observation Memory forward AD 探测遇到既有 `_FP32Softmax` 未实现 jvp 的 NotImplementedError，本轮不改另一算子；真实双 bank 专项是在实际投影后 LayerNorm 输入边界注入 dual，不是整网 forward AD。非重入 checkpoint 的训练反向已有回归通过，不宣称 checkpoint 支持 forward AD。目标 Windows/Python3.11/CUDA BF16、FTZ、设备实际存储/回写、整数 scatter/reduction、候选同步与工作区、正式容量资源及长序列吞吐、真实数据学习集中待验；候选分块预算非全局内存上限，不声称加速。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-212 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

目标设备专项入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_post_affine_jvp_range`
- `tests.dual_memory.TestObservationMemory.test_post_affine_jvp_real_observation_output_norm`

目标环境重点检查实际 CUDA FP32/BF16 输出导数、零权重、极端物理指数、真非有限隔离、次正规 FTZ、整数恢复和正式容量资源；整网 forward AD 的既有 Softmax 支持缺口另行整改或明确范围，非本轮完成项。其余24项直接相关回归入口见 CONSTRUCTION_REPORT.md；所有历史有效待验保持。


## EC-214 · 共享 FP32 Softmax 与加权特征融合的稳定局部 JVP

EC-214 自主选择 EC-213 已记录的 Observation Memory 前向自动微分阻塞。基线 v4.1.213 在带反向图的实际 `fp32_softmax` 和 `fp32_weighted_sum` 上分别触发 `NotImplementedError`（未实现 `jvp`）。`rgformer/components.py` 抽取 `_softmax_jacobian_action`，使原 VJP 与新增 JVP 共用同一个对称 Softmax 雅可比动作，保持原生 FP32 概率、中心化、宽范围、微小竞争、整数残差及选中值写回规则；补齐原生支持的标量轴行为。加权特征聚合新增 `_weighted_sum_direction`，按 `sum_k(dw_k*m_k+w_k*dm_k)` 实现双线性 JVP：单方向复用原精确异常归约，双方向对实际存储的两个因子对联合选择并复用有界整数分块累加，避免分别舍入、提前溢出或半次正规乘积丢失。不物化未传入的方向，保留静态插值权重语义；真实非有限因子沿原表达式传播。两个包装器识别实际 dual，故无反向图或 no_grad 时也能正确执行局部 JVP；无 dual 的普通前向、已有训练反向及 checkpoint VJP、模型结构、数学、正式配置和权重 schema 均不变。没有新增 FP64 生产设备算子、持久状态或新参数。

实际 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、Torch CPU 线程2：新增3项功能测试与19项直接相关旧回归同次全部通过（22项，7.397秒，0失败、0错误、0跳过，退出码0）。基线 `[0,-40]` Softmax 在切向 `[1,-1]` 时异常，现恢复交替约 ±8.4967e-18；联合加权 JVP 的两个有限因子乘积可单独超 FP32，实际例 `w=[.5,.5]`、`dw=[2**40,-2**40]`、`m=[[2**100,2**60],[2**100,2**60]]`、`dm=[[1,-2],[1,-4]]` 的真实结果 `[1,-3]` 已逐值恢复。两项各为半个最小次正规数的乘积联合恢复正负最小次正规 FP32 存储字。覆盖非末轴、非连续布局、实际 FP32/BF16 Softmax、零权重、空轴、真非有限、no_grad、live 混合导数及真实双 bank。真实 `ObservationMemory` 测试从编码器特征银行注入 dual，经实际采样、两点插值、缺失层 mask、饱和学习融合、独立粗投影、可选 output LayerNorm 得到实际细粗输出；有 NaN padding 与全空样本，CPU FP32/BF16 对独立 FP64 公式通过，普通训练反向也保持有限。该测试使用合法 `fusion_hidden_dims=[]`、`use_checkpoint=False`。首次22项回归有1项旧测试导入基线已不存在的 `_ExactSoftmaxGradient`，将其改为现行 `_SelectedGradientValues` 后，原 Fraction 参考、分块与 AD 断言全部保留且通过。原有 Encoder、双记忆、增量 Decoder BF16 训练回归及 checkpoint 回归通过。解释器无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告不影响最终 unittest 退出码。

本轮范围为两个共享显式 FP32 算子的 `torch.autograd.forward_ad` 局部 JVP 与合法线性 fusion 的真实 Observation Memory 特征方向；不宣称正式默认 `fusion_hidden_dims=[128]` / GELU 或整网任意配置已经支持 forward AD。现行 `_LearnedGELU` 等自定义激活、池化及其他算子尚缺局部 JVP，默认隐藏激活路径及更完整 forward AD 需后续按真实缺陷处理；不宣称 `torch.func.jvp`、vmap、坐标/采样索引微分或非重入 checkpoint 的 forward AD 支持。双方向候选沿用共享归约的全微小存储因子与32×FP32 epsilon 相对抵消/非有限中间结果判据；仅入选实际存储因子的一次精确舍入，不是全域精度保证，原 Softmax 的存储概率和各候选边界均沿用，上游 BF16/FTZ 已丢失位、未选残差、任意高阶极端数值、真实最终超范围均不作有限化。新增 JVP 的两个乘积银行、候选索引、65536项分块整数恢复的工作量和可能的 CUDA nonzero 主机同步待实测；分块预算非全局内存上限。无 dual 普通路径增加公开 dual 状态检查的 Python 开销，未宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字、设备整数累加、正式容量 allocator 峰值与长序列吞吐、真实工业数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-213 的全部历史有效待验（含 EC-200 未完成扩展28项回归）保留。EC-213 中 Softmax/加权聚合未实现 jvp 的阻塞由本轮在上述范围内解除，其他历史边界不取消；不要求用户逐轮分散验证。

目标设备新增专项入口（最终集中验证）：

- `tests.geometry_convolution.TestComponents.test_fp32_softmax_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_weighted_sum_bilinear_forward_ad`
- `tests.dual_memory.TestObservationMemory.test_multilevel_observation_memory_full_forward_ad`

其余19项直接相关回归入口见 CONSTRUCTION_REPORT.md。目标设备重点核查实际 FP32/BF16 方向、FTZ、选中联合乘积累加、真实插值与缺失层、输出归一化、训练反向与资源；所有历史有效待验保持。


## EC-215 · 共享稳定激活函数的局部 JVP 与默认 GELU 观测融合

EC-215 自主选择 EC-214 明确记录的默认 GELU 隐藏层 forward AD 阻塞，并同时补齐同一共享逐元素激活接口的五种自定义算子。基线 v4.1.214 实测 `_LearnedGELU`、`_LearnedSiLU`、`_LearnedTanh`、`_LearnedGateSigmoid`、`_FP32Softplus` 在带反向图的实际 dual 调用均抛出 `NotImplementedError`。`rgformer/components.py` 抽取五个局部对角 Jacobian action，原 VJP 与新增 JVP 共用原有解析算术：GELU/SiLU 驻点局部恢复、负尾分解指数、tanh 饱和 sech²、sigmoid 有界平方根因子及 Softplus 默认阈值/上侧补量。每个自定义 Function 保存 forward AD 所需的实际存储输入，不从舍入后的饱和输出反推斜率；共享 `_activation_needs_analytic_ad` 在有真实 dual 时即使无反向图或 no_grad 也走稳定局部导数。普通前向仍使用原 native 算子，普通 VJP 保持原算术和 grad-mode 分支，保持特征 FP32/BF16 边界及显式 FP32 Softplus 语义。原模型数学、正式配置、参数名、权重 schema、采样与训练链路不变，无新参数/持久状态、无新增 FP64 生产算子或 CUDA 主机同步。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，新增2项功能专项与48项直接相关回归同次全部通过（50项，8.524秒，0失败、0错误、0跳过，退出码0）。局部测试使用真实 FP32/BF16 非连续特征、正负大方向、GELU/SiLU 最近驻点存储值、饱和尾部、真实零、非有限传播、native primal 逐值不变、no_grad/无反向图及独立 FP64 mixed AD 参考；原 tanh 在 grad-enabled 与普通 VJP 的良态区使用不同等价公式，初次新增专项的跨模式逐值比较出现约1.52e-7相对差异，改为同一 create_graph 模式逐值比较，独立参考仍保留，未修改原 tanh 数学。真实 `ObservationMemory` 用默认 `fusion_hidden_dims=[128]` 和 `activation=gelu`，从真实 stage 特征 dual 经过独立投影、采样、两点插值、缺失层 mask、GELU(-8/-2) 隐藏层、学习 logits、共享 Softmax/加权融合及可选输出归一化，含 NaN padding 与全空样本；CPU FP32/BF16 对独立解析 GELU 方向和存储精度下的双 bank 参考通过，no_grad 的整段特征 JVP 与带反向图的结果逐值一致，训练反向有限。原 EC-214 的22项回归全部保留通过，另覆盖既有激活驻点/尾部、MLP/SwiGLU、GroupResidualGate、结构记忆参考更新、Decoder 因果缓存、真实 Hungarian 几何及 EOS Softplus 监督与非重入 checkpoint 的训练反向。CUDA 不可用；无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响退出码。

本轮的自主范围是五个共享逐元素激活的 `torch.autograd.forward_ad` 局部方向，以及默认隐藏宽度/激活的小容量真实 ObservationMemory 固定几何特征方向（`use_checkpoint=False`）；不是正式全部容量或整网任意配置 forward AD 验收，不宣称 `torch.func.jvp`、vmap、坐标/离散采样索引方向、非重入 checkpoint 的 forward AD 或剩余池化/其他自定义算子已支持。原 VJP 的工作区、指数/驻点阈值、原生前向舍入及有限数值保护边界保持；JVP 复用同一 FP32 近似公式，非全域正确舍入，不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，也不承诺任意极端高阶导数。新增保存是对同一输入的 forward AD 引用，普通无 dual 反向路径短路；无反向图普通前向增加公开 unpack_dual 查询的 Python 开销，未声称性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备激活/erfcx/exp、实际 affine 舍入及默认容量资源、长序列吞吐和真实工业数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-214 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。EC-214 所记五种激活缺少 jvp 及默认 GELU 隐藏融合阻塞在本轮上述范围内解除，其他边界不取消；不要求用户逐轮分散验证。

目标设备专项入口（最终集中验证）：

- `tests.geometry_convolution.TestComponents.test_shared_activation_stable_forward_ad`
- `tests.dual_memory.TestObservationMemory.test_hidden_gelu_observation_memory_forward_ad`

其余48项直接相关回归见 CONSTRUCTION_REPORT.md；所有历史有效待验保持。


## EC-216 · 共享 FP32 特征池化稳定 JVP 与实际通道注意力

EC-216 自主选择 EC-215 明确保留的共享池化 forward AD 缺口。基线 v4.1.215 实测 `masked_mean`、`masked_mean_std`、`four_corner_mean` 在有反向图的实际 dual 调用均报 `NotImplementedError`；在 no_grad 下，对原始特征 [2,-2,0,0] 的全一方向，三种均值方向原返回0（正确值1）。`rgformer/components.py` 为 `_PooledMean` 与 `_PooledMeanStd` 补齐局部 JVP 和实际 dual 分流（含 no_grad），均值方向复用原 FP32 稳定归约、实际 count 和 D4 对角树；标准差方向先按解析式 `sum((x-mean)*dx)/(sqrt(n)*||x-mean||)` 在独立二进制方向工作单位内计算，异常行回读原始存储的特征及方向。`rgformer/_fp32_words.py` 复用原13/21-limb radix-2**30 累加及方差整数构造，流式精确累计 Sx、Sd、Qxx、Qxd，构造 `C=n*Qxd-Sx*Sd` 和 `V=n*Qxx-Sx**2`，用原 VJP 的有符号平方比 midpoint 搜索（抽为共享函数）对 `C/(n*sqrt(V))` 作一次 FP32 最近偶数舍入。真实常值、单 token 和全空行 std 方向为零；真实非有限不进整数恢复；NaN padding 从两银行隔离。通过 `_SelectedGradientValues` 保持活的解析混合导数图；普通前向及现有 VJP 算术、D4 语义、模型数学、配置、参数和权重 schema 保持，无新增 FP64 生产算子或持久状态。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与33项直接相关回归同次全部通过（35项，28.733秒，0失败、0错误、0跳过，退出码0）。独立 Python 整数 midpoint 参考核对实际存储 FP32/BF16 的宽幅混合方向、极小残差、正负次正规及 ties-to-even、原始方差低于 FP32 范围、有限最大值、真常值与全空；非连续分组、实际 mask 孔、强制跨行/term 分块、no_grad/带图/无反向图、GC 形状广播 count、D4 均值方向和普通解析方向均通过。独立 FP64 参考验证实际 mixed AD 依赖两原始银行。真实 ECA 与含 GELU 隐藏层 MLP ChannelAttention 从实际输入 dual 出发，四个 2**100 量级方向抵消后向另一特征通道传递真实 1/3（ECA）及 1/6（MLP）门控导数，FP32/BF16、no_grad、NaN padding 与全空样本均通过，正常训练反向有限。旧独立/联合 std VJP 的逐位测试、真实 CA/GC 门控、四角历史特征、Geometry EMA、既有 checkpoint 训练反向和 Encoder/双记忆/增量 Decoder CPU BF16、观测融合及共享激活 JVP 回归保持通过。CUDA 不可用；解释器启动时与项目无关的 spreadsheet runtime warmup 警告未影响 unittest 退出码。

本轮自主范围为共享特征池化及真实 CA 的 `torch.autograd.forward_ad` 局部特征方向，非整网任意配置、坐标/离散采样索引、非重入 checkpoint forward AD、`torch.func.jvp` 或 vmap 的验收。其他自定义几何、GC 权重归一化、监督算子仍有局部 JVP 缺口，不宣称整网 forward AD 已支持。std JVP 的候选沿用现行二进制工作单位（绝对 frexp 指数阈值32、范围[-96,96]），并以32×FP32 epsilon 相对抵消、末端极小/上 binade、非有限中间结果或丢失 norm 为自主选择的保守触发；仅入选有限存储因子保证单次正确舍入，未选行维持 FP32 解析近似。不承诺任意极端高阶导数、已丢失 BF16/FTZ 位、极大实际 count 下原 FP32 均值 count 近似或跨模块累计恢复；真实非有限沿解析传播。JVP 增加方向工作银行、候选 nonzero、整数累加和 midpoint 搜索（设备同步可能）；65536项分块是局部工作预算而非全局内存上限，无 dual 路径新增公开 unpack_dual 查询，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、存储字、整数 scatter/reduction、实际方向与设备资源、正式容量与长序列吞吐及真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-215 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

目标设备专项入口（最终集中验证）：

- `tests.geometry_convolution.TestComponents.test_pooling_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_channel_attention_pooling_forward_ad`

目标设备重点核查有限宽指数精确协方差、次正规/FTZ、单次舍入、实际 BF16 CA 与两银行 mask 隔离、候选同步和工作区；其余33项直接相关回归入口见 CONSTRUCTION_REPORT.md，所有历史有效待验保持。


## EC-217 · GC 含 ε 邻边权重归一化稳定 JVP 与真实分组消息

EC-217 自主选择 EC-216 明确保留的 GC 含 ε 权重归一化 forward AD 缺口（DESIGN §3.2、§8.3）。基线实测 `_normalize_gc_weights` 的真实 dual 在有反向图时抛出 `NotImplementedError`；no_grad 时 w=[1,0,0]、dw=[1,0,0] 的主边方向为 9.5367431640625e-7，未保留正确 ε 残余。`rgformer/convolution.py` 为 `_GCWeightNormalization` 增加 JVP 与实际 dual 分流，保持普通前向及既有 VJP 不变。归一化雅可比非对称：JVP 为 `(dw-p*sum(dw))/D`，不能直接复用 VJP 的加权 upstream 点积。普通局部方向保留活的解析图；有限宽方向用 2**-96 工作单位控制中间范围。对选中的有限风险行，从实际存储因子共享累计 W=sum(w)、T=sum(dw)，按 `dw_i*(W+EPS)-w_i*T` 在 2**-298 整数单位构造精确有符号分子，复用既有 EPS 拆字、存储 FP32 D=EPS+sum(w)、radix-2**30 累加及除 D**2 最近偶数舍入。W/T 分别使用10/12 limb 有界质量，22 limb 分子容纳最宽方向和安全 scatter 下标；按原65536项工作预算分行与分邻边块，无 K×K Jacobian 或新增 FP64 生产算子。修复值与解析图分离，普通 mixed AD 保持两因子依赖；无效方向先 mask，真实非有限不进入整数恢复。主边 JVP 恢复为约 9.99998e-7，宽方向相消和方向和超范围也保留可表示最终结果。原正式公式、配置、模型参数、权重 schema、训练 VJP 与 checkpoint 语义不变。同时发现输入包 VERSION 为4.1.216、`rgformer.__version__` 仍为4.1.215，本轮两处同步为4.1.217。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2，新增2项功能专项及18项直接相关旧回归同次全部通过（20项，2.543秒，0失败、0错误、0跳过，退出码0）。独立 Fraction 最近偶数参考核对选中行实际 FP32 存储值，覆盖正负方向、2**100 宽跨度相消、有限最大值方向和超范围、次正规尾、零权重、无效 NaN 方向、全空行、非连续分组/广播 mask、强制跨行与邻边分块、带图/no_grad/无反向图。独立 FP64 参考验证普通 reverse-on-forward mixed AD 的权重与方向依赖；空轴与真实非有限传播通过。真实分组 GeometryConvolution 经学习 edge logit、Sigmoid、含 ε 归一化、固定消息、尺度融合与输出投影，在 FP32/BF16、正负方向、两种 chunk、no_grad 与带图模式得到独立 ε 导数参考，NaN padding 与全空样本隔离，普通训练反向有限。旧 GC 精确 VJP、真实分组边梯度、直接公式、GC/CGC 消息及 CPU BF16 和共享加权/Softmax JVP 回归通过。解释器启动时与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

自主范围为 GC 权重归一化和固定几何真实分组 GC 的局部 `torch.autograd.forward_ad` 特征方向（不启用 checkpoint）。选择条件为方向最大幅值≥2**96、方向和或残差相对抵消（32×FP32 epsilon）、非有限中间结果、极小/上界结果及极小竞争项；仅入选且满足有限非负权重、有限方向、有限存储 D 的行承诺上述数学分子的单次舍入。普通未选行仍为 FP32 近似；不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，不承诺宽/极端混合高阶导数正确舍入。现有 VJP 的 `_RepairedGCWeightVJP` 仍无独立 jvp，故不宣称 forward-over-reverse、任意整网 forward AD、几何/监督自定义算子、离散索引微分、非重入 checkpoint forward AD、torch.func.jvp 或 vmap 支持。新增 JVP 候选选择、索引 nonzero（目标设备同步可能）、22 limb 工作区和整行方向/修复银行的实际资源成本待测；65536项为局部工作预算非全局内存上限。无 dual 且无反向图路径新增公开 unpack_dual 查询，不宣称加速。CUDA 不可用；目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数 scatter/reduction、正式容量资源、长序列吞吐、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 实测、全量 test_core/CLI/完整训练均待最终集中验证。EC-01 至 EC-216 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

目标设备专项入口（最终集中验证）：

- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_gc_normalization_forward_ad_real_grouped_messages`

其余18项直接相关回归入口见 CONSTRUCTION_REPORT.md；重点验证目标设备宽方向整数质量、次正规/FTZ、分块、真实 BF16 消息链路及工作区。所有历史有效待验保持。


## EC-218 · 6D 旋转稳定局部 JVP 与实际板件预测 Head

EC-218 自主选择 EC-217 明确保留的几何自定义算子 forward AD 缺口中的 6D 旋转参数化（DESIGN §1.1、§4.4、§8.3）。基线 v4.1.217 的实际 `rotation_6d_to_matrix` 在带反向图的 dual 调用抛出 `NotImplementedError`。`rgformer/geometry.py` 为 `_ScaledUnitize` 和 `_RotationCross` 增加 `jvp` 与真实 dual 分流（含 no_grad、无反向图）。单位化的对称 Jacobian action 复用原 `_unitize_vjp` 的三维配对行列式、近径向残差补偿及二进制物理指数回写，不从已经舍入的单位向量反推导数；原 EPS 严格退化判据和最不平行坐标轴选择仅依赖 primal，分支选定后的实际输入/可微 fallback 进入解析图。`_cross_direction` 对 `da×b+a×db` 的最多四个带符号存储 FP32 乘积联合选择，复用共享 21-limb radix-2**30 有界整数累加及 FP32 最近偶数舍入，避免两个叉积分别舍入、提前 Inf-Inf 或半次正规乘积各自归零。原普通 primal、原训练 VJP、正式旋转列轴、模型数学、配置、参数名、权重 schema 和既有 checkpoint 训练语义保持。无新增 FP64 生产算子、模型参数或持久状态。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；两项新增功能专项与33项直接相关旧回归同次全部通过（35项，4.101秒，0失败、0错误、0跳过，退出码0）。局部测试覆盖实际 FP32 非连续存储、带图/no_grad/无反向图、单方向及双方向、正负宽指数抵消、真实最终 Inf、真实非有限、正负最小次正规存储字、真实径向零、近径向 `[1,±2**-80,0]` 在 `[2**100,0,0]` 方向保留第一分量 `2**-60`、第二分量 `∓2**20`，可微 fallback、普通混合导数及独立 Fraction/FP64 参考。真实 `PredictionHeads` 使用合法无隐藏层的学习投影配置，FP32/BF16 实际输入经独立输出 Head 与 `parameterize_plate` 得到旋转矩阵，普通/平行/零 raw 的 JVP 与独立 FP64（按实际 FP32 轴选择）参考一致，带图/no_grad 逐值一致，原训练反向有限。全 `TestPlateGeometry`、增量 Decoder 的真实跨步梯度及 checkpoint 等价、预测 Head 初始化、EC-217 的 GC 两项 JVP 和 EC-215 共享激活 JVP 保持通过。解释器启动的非工程 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告未影响 unittest 退出码。CUDA 不可用。

本轮自主范围仅为 6D 旋转的局部 `torch.autograd.forward_ad` 及真实 PredictionHeads 小容量合法线性 Head 的固定分支方向；不宣称全部默认隐藏层/整网/任意几何或监督算子 forward AD、`torch.func.jvp`、vmap、非重入 checkpoint forward AD、离散分支边界的经典导数或任意极端高阶数值。单位化复用原 FP32 近似及行列式补偿边界，不承诺全域正确舍入；叉积 JVP 在非有限中间值、非零微小乘积、结果绝对值≥2**127 或相对抵消（|result|≤mass/3，自主采用对应原成对近抵消范围的保守阈值）时选择精确乘积联合恢复，仅入选有限因子承诺单次 FP32 舍入，未选普通结果保留 FP32 近似。真实非有限和真实最终溢出不有限化，不恢复上游 BF16/FTZ 已丢失位；原 primal 叉积的数值恢复范围保持不变；角点、空间 norm/dot、监督、后续几何及跨模块累积的 forward AD 尚需独立处理。叉积 JVP 新增临时产品银行、候选 nonzero（CUDA 同步可能）与复用的65536项整数分块工作预算；预算不是全局内存上限，不声称加速。无 dual 的普通无反向图路径增加公开 dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际叉积/单位化存储字、整数 scatter/reduction、候选及实际工作区、正式容量资源、长序列吞吐、真实数据学习及正常 EOS、真实 TensorBoard、第三方 PLY、P5、全量 test_core/CLI/完整训练集中待验。EC-01 至 EC-217 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

目标设备专项入口（最终集中验证）：

- `tests.foundation_geometry.TestPlateGeometry.test_rotation_local_stable_forward_ad`
- `tests.foundation_geometry.TestPlateGeometry.test_rotation_prediction_head_forward_ad`

其余直接相关回归见 CONSTRUCTION_REPORT.md。全部历史有效待验保留。


## EC-219 · 空间范数与三维投影稳定 JVP 及 Decoder 历史关系

EC-219 自主选择 EC-218 明确保留的空间 norm/dot 前向自动微分缺口。基线 v4.1.218 实际 dual 测试中，`spatial_norm` 和 `spatial_norm_half_units` 带反向图时报 NotImplementedError；no_grad 下 x=[1,1,1]、dx=[2**100,1,-2**100] 的范数方向错误为0（应为1/√3），`spatial_dot3(x,[1,1,1])` 的方向也错误为0（应为1）。`rgformer/geometry.py` 为普通范数与半单位范数补充解析 JVP 及真实 dual 分流，普通方向沿用原缩放范数和极小分量 VJP 算术，候选行从实际 FP32 存储因子累计 C=Σ(x·dx)、Q=Σ(x²)，复用21-limb radix-2**30 整数累加、平方比 midpoint 比较及最近偶数舍入，直接恢复 C/√Q 或选中半单位 C/(2√Q)，避免先舍入点积、方向、溢出或提前减半。三维投影新增 dual 专用解析分支，联合 da·b+a·db 的最多六个带符号乘积，复用原有选中整数乘积和恢复；普通非 dual 投影与训练 VJP 保持原图。历史中心差 low word 明确由 primal 产生并 detach，继续仅作 primal 数值修复元数据，不作为新增可微输入；JVP 与原双线性 VJP 一致。正式七维历史关系、模型参数、配置、权重 schema、几何定义、监督公式及原非重入 checkpoint 训练语义不变，无新增 FP64 生产算子、持久状态或新依赖。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增3项功能专项首次全部通过（0.881秒），随后与44项直接相关既有回归同次全部通过（47项，4.814秒，0失败、0错误、0跳过，退出码0）。范数覆盖实际非连续 FP32 输入、带图/no_grad、真实零、正负最小次正规、宽指数相消、有限输入真实最终 Inf、半单位保留可表示结果及独立240位 Decimal 数学参考；混合导数对独立 FP64 正常尺度公式通过。三维投影覆盖双方向乘积联合抵消、两个半次正规乘积联合恢复、单方向、标量和广播、分离元数据、真实非有限和真实最终溢出，并核对正常尺度 mixed AD 及 dual primal VJP。真实 Decoder 层 `HistoryAttention.relation_mask` 从实际 6D 参数化板件法向、历史中心 dual 经七维 `history_relations` 及其学习关系 MLP 得到距离和法向投影方向，FP32/BF16 偏置输出均保留正确方向；BOS 与自身关系保持零方向，原训练反向有限。完整 TestPlateGeometry、既有历史近共面与中心差尾字补偿、宽/极小点积、稀疏候选工作区、实际增量关系偏置、跨步训练梯度及 checkpoint 等价回归通过。CUDA 不可用；解释器启动时与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

本轮自主范围为共享空间范数（含三维半单位范数）和三维点积的局部 `torch.autograd.forward_ad`，以及真实 Decoder 历史关系到实际层 relation_mask 输出的链路（不启用 checkpoint），并非完整 SDPA、整网、全部监督或坐标采样方向的 forward AD 验收；不宣称 `torch.func.jvp`、vmap、非重入 checkpoint 的 forward AD 或极端高阶导数正确舍入。数值恢复仅针对选中的有限实际存储因子：相对抵消 |result|≤mass/3、非零微小项、非有限中间结果、上 binade，范数另检查丢失的 norm；选择阈值为本轮自主的保守实现细节，未选普通行维持 FP32 近似。零向量沿用原零次梯度约定，半单位标志由 primal 固定；真实非有限和不可表示最终结果不有限化，不恢复上游 BF16/FTZ 已丢失位，不改变原中心差、角点及 primal 投影数值修复范围。selected-value 修复仅保证选中有限因子的一次舍入，普通解析图仍承担 mixed AD；风险行内部的整数平方比比较、候选 nonzero 和可能的设备同步、临时张量及性能尚未目标实测，65536项分块预算不是全局内存上限；不声称加速。角点构造、监督自定义算子及其他整网 forward AD 缺口保留后续独立处理。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际整数归约与半单位中点、候选资源、正式容量和长序列吞吐、全量 test_core/CLI、完整训练、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 尚待最终集中验证。EC-01 至 EC-218 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

目标设备专项入口（最终集中验证）：

- `tests.foundation_geometry.TestPlateGeometry.test_spatial_norm_stable_forward_ad`
- `tests.foundation_geometry.TestPlateGeometry.test_spatial_dot_stable_forward_ad`
- `tests.incremental_decoder.TestDecoderMath.test_history_relation_stable_forward_ad`

目标设备重点核查宽方向相消、半单位标志及一次舍入、次正规/FTZ、实际 FP32/BF16 偏置、整数累加与平方比 midpoint 搜索、设备同步及工作区。其余直接相关回归入口见 CONSTRUCTION_REPORT.md。所有历史有效待验保留。

## EC-220 · 角点稳定 JVP 与真实历史编码链路

EC-220 自主选择 EC-219 明确保留的角点 forward AD 缺口（DESIGN §1.1、§4.1、§5.2、§8.3）。基线 v4.1.219 实际 45° 旋转、extent=[1,1]、dextent=[2,0]、相对 (+,+) 角点的 x 方向：带反向图错误为 1.4142135381698608，no_grad 为 0.7071067690849304，独立双线性数学参考为后者。原 `_corner_diagonals` 的 `no_grad` 不会禁用 forward AD，导致 primal 数值补偿和 live−detach 锚各传播一次方向。`rgformer/geometry.py` 将相对/世界中面角点及实体角点原前向抽成 value 路径；仅真实相关 dual 进入 `_CornerForwardAD`，以解包 primal 的原训练图计算坐标，反向只向该 value 回传，不改变原普通非 dual 前向、VJP、高阶普通训练图或 D4 角点次序。`_corner_direction` 直接从实际 FP32 全 extent、thickness、rotation 及各方向构造 dc+1/2 Σ s_j(de_j R_j+e_j dR_j)，相对角点忽略中心，实体角点含正负法向。普通方向按轴成对归约；有限风险坐标以 2dc 作同一产品银行的一项、共享21-limb radix-2**30 精确累加（最多7项）并以 2**-299 物理单位直接最近偶数舍入，避免先减半丢位、单项溢出、跨中心/厚度抵消或半次正规项各自归零。`_SelectedGradientValues` 保留活的普通解析混合导数；无相关方向不制造零乘积，不从数值补偿反推导数。不改变正式几何定义、角点排序、网络数学、正式配置、模型参数、权重 schema 或 checkpoint 训练反向语义；无新增 FP64 生产算子、持久状态或依赖。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增3项功能专项首次全部通过（0.886秒），随后最终源码与42项直接相关既有回归同次全部通过（45项，15.791秒，0失败、0错误、0跳过，退出码0）。覆盖实际非连续 FP32 输入和 CPU BF16 autocast、带图/no_grad、相对/世界/实体角点、原 primal 逐值一致、中心/厚度单方向、无关中心方向、空板件、真实非有限、正负最小次正规、精确宽指数相消、未减半中间值超范围而末端可表示、真实最终 Inf、跨候选小分块、D4 交换与符号及独立 Fraction 最近偶数参考。普通 mixed AD 和原 primal VJP 与独立 FP64 或原普通图一致。真实 HistoryEncoder 合法线性 corner/history 投影通过近抵消角点的唯一学习 max 特征传递方向，FP32/BF16 输出与独立数学参考一致，带图/no_grad 一致、原训练反向有限。完整 TestPlateGeometry、旧历史角点池化/D4/真实学习投影、历史关系 JVP 与投影 VJP、增量 Decoder 跨步梯度、共享历史关系 checkpoint、启用/冻结 Decoder checkpoint 等价回归通过。CUDA 不可用；解释器启动时的无关 spreadsheet runtime warmup 警告未影响 unittest 退出码。

本轮自主范围为三类角点的局部 `torch.autograd.forward_ad` 及真实 HistoryEncoder 合法线性投影、固定唯一 max 分支（不启用 checkpoint）的实际 extent 方向；独立 Plate 字段方向测试不表示所有任意旋转矩阵方向均为物理可实现旋转。普通非候选 JVP 仍为 FP32 近似；候选选择自主沿用相对抵消（物理 |result|≤未减半 mass/6）、非零微小乘积（≤2×FP32 tiny）、极小末端、非有限中间结果及上 binade 判据。仅选中有限实际存储因子承诺上述角点方向数学的单次 FP32 舍入；不有限化真实非有限或不可表示最终值，不恢复上游 BF16/FTZ 已丢失位。原角点 primal、VJP 的既有数值边界保持不变；本轮不宣称新修复 primal/VJP 极端范围、所有高阶 AD、torch.func.jvp、vmap、非重入 checkpoint forward AD、默认完整 HistoryEncoder/整网或监督/采样方向已验收。新 dual 路径含展开产品银行、候选 nonzero（CUDA 可能同步）、有界整数回写及 primal 输出 clone；65536项局部工作预算不是全局内存上限，不声称加速；普通无 dual 路径新增相关字段公开 unpack_dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际整数 scatter/reduction 与半单位中点、候选资源、真实正式容量/长序列吞吐、全量 test_core/CLI、完整训练、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 均待最终集中验证。EC-01 至 EC-219 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。后续施工仍需按真实缺陷处理监督自定义算子的 forward AD 等独立范围。

目标设备专项入口（最终集中验证）：

- `tests.foundation_geometry.TestPlateGeometry.test_corner_stable_forward_ad`
- `tests.foundation_geometry.TestPlateGeometry.test_corner_forward_ad_preserves_reverse_and_mixed_graph`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_stable_forward_ad`

现有专项为 CPU 可复现入口；目标设备复用相同的独立参考和角点顺序，将实际存储输入、方向、模型及参考比较放到目标设备（BF16 autocast 仅按目标支持启用），核查次正规/FTZ、实体角点中心/法向跨尺度抵消、整数回写、dual primal VJP 与实际学习历史编码，测量候选工作区及同步。不可将 CPU 入口通过等同 CUDA 验收。其余直接相关回归入口见 CONSTRUCTION_REPORT.md。全部历史有效待验保留。

## EC-221 · 平衡 EOS 稳定 JVP 与真实 N+1 样本监督链路

EC-221 自主选择 EC-220 明确保留的监督 forward AD 缺口中的 EOS 分支（DESIGN §5.4、§5.5、§6.1、§8.3）。基线 v4.1.220 对实际三项 FP32 EOS logits=[0,0,0]、方向=[1,1,-1]，普通权重1及极小权重5×2**-149，带反向图的局部 dual 均抛出 NotImplementedError；no_grad 原路径还将方向带入本应分离的 EOS metric。rgformer/losses.py 在 _reduce_balanced_eos 的真实 dual 入口解包 primal，以原完整数值恢复及 VJP 计算 value、metric 和 tiny_units，独立计算 λ/2·[Σ sigmoid(s_i)·ds_i/N − sigmoid(−s_N)·ds_N] 并重新附加方向。保留 Softplus 的 x>20 线性分支、x∈[8,20] 的 1−complement 和 x<−80 的指数工作单位；有限方向使用 36-limb radix-2**30、2**-832 单位的有符号产品银行，每块最多4096项，在 ADD 和 N×终止 EOS 共同分子中精确归约存储 FP32 方向×归一化 FP32 斜率因子；实际整数 ADD count、存储阶段权重的整数尾数与半权重共同处理，最终最近偶数舍入，避免单项、均值、stage 或跨组提前溢出/下溢/抵消。原解析 Softplus 方向图通过 _RecoveredForwardValue 保留普通 mixed AD；真实非有限因子保留普通传播。_combine_sample_loss 在已有 tiny_units 的补偿分支中分离 primal 元数据并保留两项已计算的切向之和。普通非 dual 损失前向及原 _StageEOSVJP、D4/Hungarian/Plate、N+1 步、日志、模型参数、配置、权重 schema 与 checkpoint 反向语义不变，无新 FP64 生产算子、依赖、持久状态或板数上限。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；新增3项功能专项首次全部通过（2.163秒），随后完整 tests.set_supervision 模块68项（67通过、1目标 CUDA BF16 跳过、0失败、0错误，46.048秒，退出码0）。覆盖非连续 FP32 logits/方向、CPU BF16 autocast、带图/no_grad、primal 与旧 value/metric 逐值一致、metric/tiny_units 不携带 dual、最小次正规及极小阶段权重、宽指数/跨组/4096项边界抵消、上侧 sigmoid 补数、极负尾乘积先溢出/下溢而最终可表示、真实最终 Inf、真实非有限方向、独立240位 Decimal 参考、普通 mixed AD 的独立 FP64 参考及原 primal VJP 逐值对照。实际两板 RGFormer 三步监督分别以 FP32 普通权重和 CPU BF16 autocast 极小权重验证最终 EOS bias 方向到真实样本 total loss，所有三步 logits 保留方向，几何历史无 EOS 方向，原 EOS 及 center head 反向仍连通。完整监督回归含既有真实 FP32/BF16 checkpoint、匹配、D4、厚度、阶段及总损失、N+1 语义。CUDA 不可用；解释器启动时无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

本轮自主范围为公开 balanced_eos_bce、阶段 EOS 归约和实际 RGFormer EOS-only 最终 FP32 affine bias 方向，仅用不启用 checkpoint 的完整小容量 N+1 样本链路；Plate 其余自定义监督算子的 forward AD、任意整网/坐标采样方向、torch.func.jvp、vmap、非重入 checkpoint 的 forward AD 与极端 mixed/high-order AD 仍未验收。斜率来自 FP32 sigmoid 或上侧补数及 x/8 指数尾部近似，整数归约对这些存储近似因子及实际整数 N 和存储 λ 执行精确产品/归约/一次末端舍入，不是所有真实超越函数值的全域正确舍入；−400 以下尾项自主截为零（有限 FP32 方向和阶段权重下单项幅度低于2**-321），不保证任意精确中点的最终方向符号/末位。真实非有限或不可表示的最终方向不有限化，不恢复上游 BF16/FTZ 已丢失位。ordinary live 解析图承担普通 mixed AD；不保证极端范围混合导数的正确舍入。最终 Plate+EOS 仅保留已计算切向之和，不新修复两分支切向各自舍入或跨分支范围问题。新 EOS dual 路径为每样本 O(N) 工作及有界归约块，整数核次数、目标设备 int64 scatter/carry/除法、FTZ 和吞吐未实测，不声称加速；普通无 dual 路径增加 unpack_dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、真实 TensorBoard、第三方 PLY、正式容量长序列、全量 test_core/CLI、真实数据学习及正常 EOS、完整 P5 统一待验，EC-01 至 EC-220 所有历史有效待验（含 EC-200 未完成扩展28项）保留。后续若存在真实施工价值，优先定位 Plate 监督 custom Function 及相关数值补偿的实际方向缺陷；不以轮数替代功能。

目标设备专项入口（最终集中验证）：

- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_forward_ad_preserves_reverse_and_mixed_graph`
- `tests.set_supervision.TestRealSampleSupervision.test_real_eos_forward_ad_reaches_sample_objective`

目标设备复用相同独立参考，实际将 primal、direction、loss 和真实模型放在 CUDA；核查非连续、次正规/FTZ、跨4096项块与 ADD/EOS 的宽指数抵消、极小阶段系数、正侧补数/负侧指数及实际整数 scatter/carry/除法、原 VJP 和真实 FP32 EOS head 在 BF16 autocast 中的方向。测量正式长序列 JVP 资源与耗时，检查 no-dual 常规训练行为；CPU 专项不是目标验收。保留历史有效待验，不要求用户逐轮分散验证。

## EC-222 · 加权厚度稳定 JVP 与匹配后阶段监督

EC-222 自主选择 EC-221 明确保留的 Plate 监督 forward AD 缺口中的加权归一化厚度分支（DESIGN §5.2–§5.5、§6.1、§8.3）。基线 v4.1.221 的实际 `_weighted_thickness_rho` 在带反向图的 dual 输入上抛出 NotImplementedError；no_grad 下实际 FP32 x=2**-100、dx=2**100、beta=2**-149、h0=2**100、w=2**127 的方向错误为 Inf，独立数学参考为 2**76，新实现返回约 7.5558e22。`rgformer/losses.py` 将既有 `_WeightedThicknessRho.backward` 的解析 action 原算术抽出复用，只对真实 dual 解包原值、保留原 primal/VJP 并附加局部方向；保持原普通路径和稳定二进制范围保护。Hungarian 代价矩阵显式分离全部几何输入的 reverse/forward AD，匹配仍由原 FP32 代价和 CPU 求解器决定；匹配后原值恢复、D4 次序、极小联合 corner/thickness per-pair total 及阶段单位元数据保持，恢复值不吞掉 live 厚度切向。阶段厚度-only 入口以原值运行完整既有 `_reduce_matched_plate_primal`（包括原 joint VJP），对实际存储绝对差 x、方向 d 独立计算 λw·[Σ_quad d·x+Σ_lin d·h0·beta]/(N·h0²·beta)。正系数 h0·beta 的精确二进制乘积用 host scalar 比较阈值并向上取 FP32 存储字，设备按字比较严格二次/线性分支；复用上一轮的整数方向乘积工具与 radix 除法，2**-900 单位、50 limbs radix-2**30、每块4096项的有符号银行，两项系数存储尾数和实际整数 N、h0²、beta 的整数尾数共同处理，逐次精确整数除法的 remainder 合并为 sticky 并只在末端最近偶数舍入；避免 per-pair 方向、均值、阶段权重及跨二次/线性组提前舍入、Inf-Inf 或下溢。普通 live 解析图保留正常尺度 mixed AD，真实非有限方向沿用原解析传播，禁用厚度不计算归一化比值；训练指标和 stage 单位不携带 dual。原正式监督/网络数学、配置、模型参数、权重 schema、checkpoint 训练反向和正式 N+1 语义保持，无新增 FP64 设备算子、依赖、持久状态或板数上限。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；新增4项功能专项最终全部通过（4.564秒）。随后完整 `tests.set_supervision` 模块72项（71通过、1目标CUDA BF16跳过、0失败、0错误，50.972秒，退出码0）。 局部测试覆盖非连续实际 FP32 存储、带图/no_grad、CPU BF16 autocast、零/边界/线性、宽范围 ratio/乘积恢复、正负最小次正规、真实 Inf、原 primal/VJP 逐值一致及普通 mixed AD。阶段专项以独立 Fraction 与独立 nearest-even 整数 FP32 位编码核对跨二次/线性组、4097项跨块相消、单项先溢出/下溢而联合结果可表示、真实最终 Inf、正负次正规及精确半 ULP、非 FP32 可表示 h0·beta 阈值邻字、两项极小系数和普通非二次幂系数；实际三板 reversed Hungarian 匹配在不同 plate 权重/启用或禁用 thickness 下保持匹配和 VJP，同时对 pred/target thickness 注入方向，真实极小联合 per-pair 前向恢复仍保留切向。实际小容量 RGFormer 两板三步 sample_training_loss 以 FP32 正常权重及 CPU BF16 极小 stage/大厚度系数，在参考 thickness-only 方向下从真实匹配到总目标与独立 FP64 固定匹配方向一致，所有日志分离且原 thickness/EOS head 的训练反向非零有限。CUDA 不可用；解释器启动的非工程 spreadsheet runtime warmup 警告不影响 unittest 退出码。

本轮自主范围为加权归一化厚度的局部 `torch.autograd.forward_ad`、固定匹配/固定 midplane 下 pred 或 target thickness-only 方向及真实 N+1 样本的参考厚度方向（不启用 checkpoint）；不宣称模型 thickness 参数方向通过自回归历史后的整网 JVP。同时携带 corner/厚度方向的 stage 入口不静默丢弃 corner 方向，显式拒绝尚无 selected corner JVP 合约的组合；radial、mixed-unit corner、extended selected corner 与 joint stage corner 等 forward AD 仍需按真实缺陷独立施工。局部 action 复用既有 FP32 近似/范围边界，不承诺全域正确舍入；阶段整数路径对有限的实际存储 x、d、beta、h0、w、lambda 与实际 N 计算所述有理数方向并单次 FP32 最近偶数舍入，不恢复 abs/difference、上游 BF16 或 FTZ 已丢失位，不保证离散 Hungarian/D4 分支边界的经典导数，绝对差零点沿用 abs 的零次梯度。真实非有限方向保留普通解析传播而不有限化，真实最终溢出保留 Inf。普通 live 图负责正常尺度 mixed AD，不保证极端 mixed/high-order AD 或 `torch.func.jvp`、vmap、非重入 checkpoint forward AD。Plate+EOS 末端仍为已计算两分支切向之和；不新修复跨分支方向范围。整数 JVP 路径包含按块的产品 scatter/carry、50-limb 归约和四次整数除法；目标 GPU 资源、同步、核启动开销与次正规/FTZ 未实测，局部工作预算不是全局内存上限，不声称加速。无 dual 的普通训练仍走原数值公式，增加少量 unpack_dual 查询和匹配输入 detach 视图。目标 Windows/Python3.11/CUDA FP32/BF16、正式容量及长序列、真实 TensorBoard、第三方 PLY、全量 test_core/CLI、真实数据学习、正常 EOS 与完整 P5 统一待验。EC-01 至 EC-221 全部历史有效待验（含 EC-200 未完成扩展28项）继续保留；不要求用户逐轮分散验证。下一轮若存在真实施工价值，优先定位 selected corner 监督 JVP 缺口。

目标设备专项入口（最终集中验证）：

- `tests.set_supervision.TestPlateSetMath.test_weighted_thickness_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_thickness_stage_exact_signed_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_matched_thickness_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_thickness_forward_ad_reaches_sample_objective`

目标设备复用上述独立参考及真实匹配，将 primal、direction、参考板件和真实模型放在 CUDA；重点核对 h0·beta 阈值的实际 FP32 字、signed scatter/carry、50-limb 末端 midpoint/多重整数除法、真实正负次正规/FTZ、极端系数、4096项块边界、原反向和实际 FP32/BF16 N+1 监督，以及 no-dual 普通训练、JVP 实际工作区和耗时。CPU 专项不是目标验收。其余直接相关回归见 CONSTRUCTION_REPORT.md；保留历史有效待验。

## EC-223 · 匹配后 D4 角点稳定 JVP 与阶段监督

本轮范围为已选择 D4 后角点局部 forward AD 及实际 N+1 样本参考角点方向；不承诺预测头任意参数方向经全自回归模型的 forward AD、torch.func/vmap、非重入 checkpoint forward AD 或极端高阶 AD。四项方向先形成实际存储 FP32 角点方向，若其真实和已经超 FP32，后续不恢复该已丢失方向。二次区和单轴线性以实际存储因子精确归约；非单轴线性范数及共享系数仍为归一化 FP32 近似，不宣称无理数径向斜率全域正确舍入。离散匹配/排列/分支边界不求导。真实非有限方向按普通公式传播。角点与厚度及 EOS 不作跨分支一次舍入；若分别舍入后抵消或先超范围，仍待后续实证处理。无目标 CUDA BF16/FTZ、长序列资源或真实工业数据验收；普通无 dual 路径保留原数学但未实测目标开销。累计历史待验不取消。

目标专项入口：

- `tests.set_supervision.TestPlateSetMath.test_selected_corner_direction_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_corner_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_corner_forward_ad_reaches_sample_objective`

在实际 CUDA FP32/BF16 中复用独立参考，核对实际存储方向四项符号和、selected D4 普通/半单位/八分之一单位、跨块有符号 scatter/carry、三因子乘积与整数除法余数、RN-even/次正规及 FTZ、普通与极小阶段权重、原训练 VJP 和 N+1 样本方向；记录长序列整数银行及无 dual 训练工作区与耗时。CPU 证据不是目标验收。EC-222 所列 selected corner 局部缺口已有本轮实现，目标验证仍保留。


## EC-224 · 匹配后角点与厚度阶段方向联合精确归约

本轮仅完成同一匹配后 Plate 阶段内角点与厚度的联合方向一次舍入。公开 per-pair total 及最终 Plate+EOS 仍为已舍入方向之和；不恢复上游已超 FP32 的四项角点切向或已丢失的 BF16/FTZ 位。非单轴线性径向系数继续使用 EC-223 的归一化 FP32 近似，不宣称所有无理数或极端 mixed/high-order AD 的全域正确舍入；绝对差零点和离散匹配/排列选择沿用原合约。不承诺模型任意参数方向经完整自回归历史、torch.func/vmap 或非重入 checkpoint forward AD。联合路径新增一次有限性标量读取、68-limb 共用工作银行及整数运算，目标 CUDA 同步、int64 scatter/carry/除法、FTZ、资源及实际吞吐待实测，不声称加速。普通无 dual 训练及单分支保留原公式。目标 Windows/Python3.11/CUDA FP32/BF16、真实 TensorBoard/第三方 PLY、正式容量长序列、真实数据学习、正常 EOS、完整 P5 及未运行回归仍集中待验。保留 EC-01 至 EC-223 全部有效历史待验，不要求逐轮分散验证。

新增专项入口：

- `tests.set_supervision.TestPlateSetMath.test_joint_plate_stage_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_joint_plate_direction_recovers_cross_term_range`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_joint_plate_forward_ad_reaches_sample_objective`

最终集中验证时在目标 CUDA FP32/BF16 设备复用独立 Fraction 位参考、实际匹配及实际 N+1 样本：核对同一阶段内角点/厚度分别超范围的恢复、双半 ULP、正负次正规/FTZ、近抵消、4096/4097 边界、非二次幂分母、68-limb 有符号扩展/移位/乘法/余数 sticky、原匹配/VJP 和无 dual 训练；记录联合方向路径额外同步、长序列耗时及峰值。当前新增测试在 CPU 执行，不作为 CUDA 验收。此前 EC-223 所列同一 Plate 阶段跨分支方向范围缺口已有实现；公开 per-pair total、Plate+EOS 联合方向及其它历史待验保持。全量 `tests.set_supervision`、`test_core` 与正式 CLI 未在本轮重跑，集中实测时执行。

## EC-225 · 正式样本 Plate + EOS 跨分支方向联合精确归约

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，CUDA 不可用。新增3项功能专项全部通过（8.173秒）；另外12项直接相关历史回归全部通过（21.193秒），两次 unittest 退出码0，共15通过、0失败、0错误、0跳过。独立 Fraction 及整数 FP32 最近偶数编码核对角点-only+EOS、厚度-only+EOS、三项同时、异号宽范围相消、正负半/1.5 最小次正规单位、真实最终 Inf、非二次幂系数、宽角点、极端 beta/h0/weights、4097项跨块归约；EOS 精确测试选 signed logits=0 或 >20，另以非恒定 sigmoid 测普通 mixed AD。实际 reversed Hungarian/D4 在带图/no_grad、CPU BF16 autocast、collect_total_units 开/关对照原 primal、指标与原训练 VJP 逐值一致，真实非有限方向保留传播。实际小容量 RGFormer 两板三步，FP32 普通权重及 CPU BF16 极小 Plate/EOS 阶段权重，同时参考中心/extent/厚度方向及最终 EOS affine bias 方向贯通总样本损失，与独立 FP64 固定匹配及 balanced EOS 参考一致；全部日志分离，center/thickness/EOS head 原训练梯度有限且普通权重下非零。未重跑完整监督模块、全量 test_core 或 CLI。解释器启动的非工程 spreadsheet runtime warmup 警告、Torch JIT 弃用警告未影响上述实际测试退出码。

本轮只解决正式单样本总目标中已选几何方向与 EOS 方向的联合范围/舍入，不改变训练损失定义。当时公开 per-pair PlateCostTerms.total 仍为各已舍入方向之和（EC-226 已接续修复）；上游四项角点切向、厚度差或 BF16/FTZ 已丢失的位不恢复，不处理优化窗口跨样本方向归约。非单轴线性径向系数和 EOS 超越斜率沿用 EC-223/221 的归一化 FP32 近似（含上侧补数、极负尾部近似及<-400截断），仅承诺对实际存储因子所构成的有理数方向精确联合归约，不宣称无理数/超越函数全域正确舍入或任意极端 mixed/high-order AD。真实最终溢出保留 Inf，离散 D4/Hungarian 与绝对差零点保持旧合约。未承诺模型任意参数方向经过完整自回归历史、torch.func/vmap、非重入 checkpoint forward AD。联合路径只在真实同时 dual 时新增有限性标量读取、按系数确定的设备内整数工作银行及 carry/除法；目标 CUDA 同步、int64 scatter/除法、FTZ、实际显存和吞吐待实测，不声称训练加速。普通无 dual 的原数值与训练 VJP 保持；原 P0–P5 状态、EC-01至EC-224全部有效历史待验保持。目标 Windows/Python3.11/CUDA FP32/BF16、实际 TensorBoard/第三方 PLY、正式容量长序列、真实数据学习、正常 EOS、完整 P5 及尚未运行的回归由用户具备环境后统一验证，不要求逐轮单独验证。

统一验证入口：

- `tests.set_supervision.TestPlateSetMath.test_sample_joint_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_sample_joint_direction_preserves_primal_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_joint_plate_eos_forward_ad_reaches_sample_objective`

## EC-226 · 公开逐对 Plate 代价角点与厚度方向联合精确归约

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，CUDA 不可用。两次定向 unittest 分别6项（2.696秒）和7项（10.268秒）全部通过，退出码均0；共12项不同测试（2项新增、10项既有，公开 API 新专项在补充 tiny-primal 场景后重复执行），13次测试执行，0失败、0错误、0跳过。独立 Fraction 与整数 FP32 最近偶数编码核对正负半/1.5最小次正规、负零、真零、有限宽范围中间溢出、真实最终 Inf、非二次幂系数、宽角点、极端 beta/h0/weight、非连续输入、跨块及非有限行隔离；真实 reversed Hungarian 和 D4 等价表示，CPU BF16 autocast、带图/no_grad、直接 matched_plate_cost、真实 primal tiny recovery、原训练 VJP 逐值不变、正常 mixed AD、关闭厚度、tuple replacement/detach 及 dual 退出。原 EC-144 tiny joint primal、EC-221/222/223/224/225 的定向功能回归，以及实际两板三步 EC-224/225 样本监督继续通过。解释器无关 spreadsheet runtime warmup 和 Torch JIT 弃用警告未影响 unittest 退出码。

本轮只扩展公开逐对 matched Plate 总代价的真实同时双分支方向。对实际存储因子的有理数方向联合精确归约；非单轴线性径向归一化系数仍沿用 EC-223 近似，不承诺无理数全域正确舍入。上游四项角点切向、厚度差、BF16/FTZ 已丢失位不恢复；真实最终溢出和非有限方向保留传播，离散 D4/Hungarian 与 abs 零点保持原合约。不处理跨样本/优化窗口方向归约，不承诺任意极端 mixed/high-order AD、完整整网任意参数 forward AD、torch.func/vmap 或非重入 checkpoint forward AD。按需每次读取同时 dual 的 total 会执行逐对整数归约；块预算并非全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、int64 scatter/carry/division、实际资源与长序列吞吐、真实工业数据学习、正式默认容量、实际 TensorBoard、第三方 PLY、正常 EOS 与完整 P5 集中待验；未重跑全量 tests.set_supervision、test_core 或 CLI。P0–P5 状态及 EC-01 至 EC-225 所有历史有效待验保持。不要求用户逐轮分散验证。

统一验证入口：

- `tests.set_supervision.TestPlateSetMath.test_joint_plate_pair_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_public_matched_plate_total_joint_forward_ad`

## EC-227 · SDPA 注意力前向自动微分与真实参数方向贯通

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增3项功能专项全部通过（13.673秒），另13项直接相关既有回归全部通过（21.773秒）；两次 unittest 退出码0，共16项通过、0失败、0错误、0跳过。实际 FP32/BF16 Q/K/V 单独或联合方向、仅加性 mask 方向、布尔与加性 mask、带图/no_grad，与独立 FP64 注意力解析公式和反向梯度点积对照；原生 math Dropout 值/方向共享随机实现且 RNG 状态与单次原生调用一致。真实 SpatialAttention 含无效坐标/特征 NaN、padding、空记忆 dummy、学习空间偏置开关、分块全键读和 CPU BF16 autocast，输出及切向有效行有限、无效行零，原 VJP 保持。实际小容量两板三步 RGFormer，分别注入第一级 Encoder 空间注意力 V 投影权重方向和首个 Decoder 历史注意力 V 投影权重方向，FP32/BF16 均通过完整编码、固定记忆、增量缓存、预测头、匹配及唯一总样本损失；各步 geometry_raw、EOS logits 方向有限非零，日志无 dual，JVP 与该次原值 VJP 点积吻合（BF16 使用明确近似容差）。测试使用包内人工数据库及小的非零预测头末层权重以暴露真实参数方向，不代表学习质量。直接回归含全键数学、padding 隔离、原生 RNG、原有 mask 布局、历史关系、跨步梯度、普通及冻结 Decoder 非重入 checkpoint 训练反向等价和 EC-225 真实样本监督。解释器的无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告未影响测试退出码。

本轮自主选择原生 math 后端路由，而非另写 attention、强制所有训练使用 math 或尝试 fused 后端失败后重放。math SDPA 与 fused SDPA 的归约顺序、BF16 内部累计和 Dropout RNG 映射可能不同，仅保证同一次 math 调用的原值/方向一致，不保证与 fused 原值逐位一致；不承诺极端切向正确舍入。仅实测不启用 checkpoint 的真实 forward_ad，普通非 dual checkpoint 训练反向回归通过；不宣称任意参数/坐标整网方向、torch.func/vmap、非重入 checkpoint 的 forward AD 或任意高阶 AD 已验收。math SDPA 在真实 dual 时可能显式形成当前 query 块×全部 key 的注意力权重和额外梯度工作区，不保证 fused 后端的资源效率；目标 CUDA 后端支持、BF16/FTZ、显存、长历史吞吐及多线程后端作用域并发安全仍待实测。普通训练不强制 math，只有少量公开 unpack_dual 查询；不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、正式默认容量、长序列、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未运行的全量 test_core、监督模块及 CLI 集中待验。P0–P5 既有状态与 EC-01 至 EC-226 全部历史有效待验保持，不要求逐轮分散验证。

统一验证入口：

- `tests.observation_encoder.TestSpatialAttention.test_sdpa_native_math_forward_ad`
- `tests.observation_encoder.TestSpatialAttention.test_spatial_attention_live_forward_ad`
- `tests.set_supervision.TestRealSampleSupervision.test_real_attention_parameter_forward_ad_reaches_sample_objective`

目标环境实际运行：核对 CUDA FP32/BF16 math SDPA 的布尔/加性 mask、真实 dual（包括仅 mask 方向）、实际 dropout 随机实现及梯度点积、恢复调用者后端策略；将真实空间注意力与 N+1 模型的张量、模型、参考都放到目标设备。新增第一项专项在 CUDA 可用时自动覆盖 CUDA；后两项为 CPU 可复现入口，目标实机需按相同逻辑移至 CUDA。记录 query 分块与历史增长时 math SDPA 的额外显存、耗时及普通无 dual 原生后端行为；若存在多线程独立推理/方向分析，额外核对公开后端上下文并发作用域。保持所有历史有效待验。

## EC-228 · 前向自动微分与梯度检查点执行兼容

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项功能专项全部通过（4.796秒），另10项直接相关既有回归全部通过（44.779秒）；两次 unittest 退出码0，共12项通过、0失败、0错误、0跳过。新增实际预测头专项覆盖显式 input dual、捕获 EOS bias dual、空 level、真实训练 Dropout、退出 level 且恢复参数后的 VJP、相同 RNG 下与 checkpoint 关闭路径逐值一致、原普通 checkpoint 帧调用及 no_grad 跳过。真实两板三步样本专项使用 FP32 Encoder V 参数方向（Decoder 冻结）与 CPU BF16 历史注意力 V 参数方向，启用真实 Decoder/Head Dropout、8/4 几何/注意力块，分别对照全部 checkpoint 关闭、全部开启及显式向下层传递开启请求。对各实现的 checkpoint 调用设置断言，验证活跃 level 中无重计算；三步 geometry_raw/EOS 的 primal 与 tangent、总样本损失、退出 level 后原参数 VJP、RNG 状态逐值一致，JVP 与同次 VJP 点积吻合（BF16 近似容差），指标无 dual，runtime 不改变。测试使用人工数据库和非零小预测头末层权重以暴露模型方向，不代表学习效果。普通回归覆盖 SpatialAttention query chunk、GC/GRC 分块、真实 Encoder 插值计划、Structure 分段、固定 K/V 投影、预测头及历史编码、共享历史关系、冻结 Decoder 及真实 CPU BF16 checkpoint 样本。未重跑全量 test_core、监督模块或 CLI。解释器的无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响测试退出码。

本轮自主选择按 forward AD level 统一停用 RGFormer 内部激活重计算，而不是仅检查显式输入是否携带 tangent；后者会漏掉捕获的参数方向和嵌套缓存。因此即使空 dual level 也走实时图。PyTorch 2.10.0 无公开 active-level 查询，已将唯一私有 `_current_level` 查询隔离在共享 helper；若未来 Torch 缺失该字段或字段类型不符，保守保留实时图而不猜测可安全重计算，需在升级依赖前复验策略及资源。本轮实现的是开启 checkpoint 配置时可正确执行 forward AD 的无重计算兼容路径，不是给 PyTorch checkpoint 新增 JVP 或保证同时获得重计算显存收益；活跃 level 下保存实时图与方向可能显著增加显存。外部用户自加 torch.utils.checkpoint 包装不受此策略保护。不宣称任意整网参数/坐标方向、torch.func/vmap、嵌套 level、极端 mixed/high-order AD 或跨线程 level 语义全部可用。目标 Windows/Python3.11/CUDA FP32/BF16、实际 math SDPA 与 FTZ、默认容量和长序列的显存/吞吐、完整 test_core/监督模块/CLI、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY 及完整 P5 仍集中待验。EC-01 至 EC-227 所有历史有效待验及 P0–P5 既有状态保持，不要求用户逐轮分散验证。

最终集中验证入口：

- `tests.incremental_decoder.TestIncrementalIntegration.test_prediction_head_checkpoint_forward_ad_standalone`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

目标实机将新专项的模型、输入、方向与参考移至 CUDA，复用相同 Dropout 随机实现及同设备对照。核查普通反向 checkpoint 请求、无梯度、空 level、显式 dual、参数-only/嵌套缓存、退出 level 后 VJP 和 runtime/RNG 恢复；开启/关闭三组 checkpoint 的方向模式均使用实时图，记录相对普通训练的真实峰值显存、长序列工作区及耗时。现有 CPU 入口不替代 CUDA 验收。依赖升级时核对唯一 level 查询；若不支持，应显式评估实时图资源，不声称重计算收益。其余原普通 checkpoint 回归入口见 CONSTRUCTION_REPORT.md；全部历史有效待验保留。

## EC-229 · CGC 连续平方距离核联合方向精确归约

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项专项首次通过（1.144秒），最终源码同次运行两项新增与11项直接相关既有回归共13项（9.796秒），全部通过、0失败、0错误、0跳过，退出码0。专项对独立 Fraction 与整数最近偶数 FP32 编码核对大项相消、NaN 恢复、弱项假零、正负最小次正规、真实零、真实最终 Inf、真实非有限方向、非连续布局、带图/no_grad、正常混合导数、退出 dual level 后 VJP 与原表达式逐值一致。真实分组 CGC 使用可控实际学习权重（常值消息核、零几何偏置）隔离距离核路径，两个尺度1/2、两组、query chunk 1/2、真实缓存重复读取，CPU FP32/BF16 输出方向与独立解析参考一致，primal 及原参考坐标 VJP 逐值一致，no_grad 有限方向恢复。既有回归含空间 norm/dot JVP、连续参考微小梯度、实际 CGC 前反向、饱和距离训练反向、原 CGC common-logit 修复、Structure 多层缓存/检查点及 EC-228 实际两板三步 FP32/BF16 样本。基线实际完整模型学习参考方向及1387个参数张量联合方向 FP32/BF16 探测也能正常执行，不将其作为全域支持或正式学习验收证据。解释器无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响测试退出码。

本轮自主范围仅为 CGC 平方距离局部 JVP：对选中实际存储 FP32 归一化相对坐标与方向的六项乘积联合精确舍入，沿用既有共享相对抵消、微小乘积、非有限中间结果与上 binade 候选及有界整数分块；普通未选方向保持原舍入。真实最终非有限不有限化，不恢复上游坐标差/除尺度、BF16/FTZ 已丢失位，也不保证真实已超 FP32 的局部方向经后续 Softmax 缩小后仍可恢复；该跨算子范围及原生饱和方向 NaN 的情形尚需另行按实际缺陷处理。不宣称任意整网参数/坐标方向、torch.func/vmap、嵌套 dual level、极端 mixed/high-order AD 或全域正确舍入。普通无 dual 路径增加公开 unpack_dual 查询，真实 dual 路径增加方向银行、候选 nonzero（可能 CUDA 同步）和共享整数工作区；分块非全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备存储位/整数 scatter、实际默认容量和长序列峰值显存、吞吐，真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未运行的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-228 所有有效历史待验及 P0–P5 既有状态保持，不要求用户逐轮分散验证。

目标统一验证入口：
- `tests.geometry_convolution.TestConvolutions.test_continuous_squared_distance_joint_forward_ad`
- `tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output`

第一项在 CUDA 可用时含 CUDA 路径；第二项为 CPU 可复现，目标实机将模型、特征、坐标、方向及参考移至 CUDA 并使用同设备 autocast。核查非连续 FP32 存储、正负次正规位、有限相消/真实溢出、独立尺度、分组共享、连续参考缓存、普通 checkpoint 训练反向与 forward AD 活跃期间实时图策略；记录候选比例、同步及实际显存/吞吐。目标实机核验失败时记录实际现象，不修改正式配置以规避。

## EC-230 · CGC 动态偏置与平方距离 Softmax 方向联合精确归约

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。修正首次测试入口遗漏 import 后，新增2项专项通过（1.264秒）；最终源码同次运行新增2项与7项直接相关既有回归，共9项（8.736秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction / RN-even FP32 位参考覆盖共同超大方向、有限分数切向溢出、异号/抵消、次正规最终乘积、零概率、非连续布局、独立组、2051键跨最终 scratch 块、真实非有限/单方向回退、带图/no_grad 与正常混合导数、原概率和 VJP 逐值不变。真实分组 CGC 使用可控实际学习消息核、对两个尺度的真实动态边权偏置参数注入 2**100 共同方向，同时对参考点注入 .5 的 x 方向，FP32 和 CPU BF16、query chunk 1/2、同一实时缓存重复消费均通过；与独立解析方向相符，旧组合路径在相同模型和输入下输出方向全部为零，新路径保持 primal 及原参考/动态偏置 VJP。既有 EC-229 局部距离方向、CGC common-logit primal、饱和距离训练反向及实际 CGC 前后向、EC-228 真实两板三步 FP32/BF16 样本均通过。解释器无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响最终 unittest 退出码。

本轮自主限定范围为有限、已存储 FP32 的 bias 与平方距离两个方向进入 Softmax 的联合范围与舍入，不是对底层超越概率、任意参数/坐标方向或整网 forward AD 的全域精确承诺。若平方距离本身的 JVP 已溢出为 Inf/NaN（包括远边饱和、真实局部方向超过 FP32 而加权后本可表示），或偏置 MLP、坐标差/尺度、BF16/FTZ 上游已丢位，则不能由本轮恢复；仍为后续真实缺陷施工候选。保留原 p、真实非有限来源传播、单分支和全零银行方向合约；有限双银行选中行使用成对概率质量定义，相对原近均值/普通舍入路径可能有末位区别。正常 mixed AD 继续用原解析 JVP 图，不保证极端中间溢出场景的高阶导数，不承诺 torch.func/vmap、嵌套 dual level 或任意混合高阶 AD。新增整数修复只在真实同时 dual 且有限、两银行均非零的行执行；真实联合方向会增加整行筛选、nonzero 同步、两次概率加权银行和逐 lane 整数运算，块预算不代表总体显存上限，也不声称训练或分析加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备位编码、int64 scatter/carry/整数舍入、默认容量与长序列显存和吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未运行全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-229 全部有效历史待验及 P0–P5 既有状态保持，不要求逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax`
- `tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output`

两项新专项在 CUDA 可用时进入相应设备路径。目标环境核查正负次正规位和零概率、同一 p 行的成对质量、极宽有限方向、真实 Inf/NaN 回退、单银行及全零方向、非连续布局、跨组共享、多尺度和缓存、原训练 VJP、正常 mixed AD；记录正常/极端联合方向候选行数、大键数与多组整行整数工作区、同步、实际显存/吞吐，保持正式配置，不把 CPU 证据视为 GPU 验收。

## EC-231 · CGC 平方距离超范围方向的 Softmax 联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项功能专项首次运行全部通过（1.654秒）；最终源码同次运行新增2项及9项直接相关既有回归，共11项（10.415秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考覆盖有限源局部溢出、饱和零概率、超大公共方向与正负次正规竞争、真实最终 Inf、单/双方向、非连续几何、独立组、2051键跨块、真非有限源和普通行回退、带图/no_grad 以及原概率和 VJP 逐值保持。实际两组两尺度 CGC 使用可控学习消息核，在 FP32/CPU BF16、query chunk 1/2、同一实时几何缓存重复消费、单参考方向和同时动态偏置方向下均恢复有限输出，与独立解析公式一致；对照旧边界同样模型/方向输出含非有限值。原训练参考及动态偏置 VJP 与普通调用逐值相同。既有 EC-229/230 专项、CGC common-logit、饱和距离反向及 checkpoint autocast、实际 CGC 前后向、EC-228 真实两板三步 FP32/BF16 样本通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

本轮自主限定范围为实际存储 FP32 相对坐标/方向、学习偏置方向与已存储概率的有限源局部距离 JVP 非有限行。未选行沿用原数值（包括有限局部方向先舍入后可能丢位）；不恢复坐标减法/尺度、偏置 MLP、BF16/FTZ 上游已经丢失的位，不重新求超越概率或保证整网任意方向正确舍入。真实最终超范围仍返回 Inf，真实非有限源及非有限概率行保留原传播。选中修复值沿用旧解析方向图的 AD 连接，极端非有限中间量的 mixed/high-order AD 仍可能非有限，不承诺 torch.func/vmap 或嵌套 level。若真实 Softmax 方向已超 FP32 但后续消息乘积/融合可恢复，本轮不处理。普通训练保留原路径；真实几何 dual 增加有限性行筛选，整数修复有候选索引同步、双遍分块和设备 int64 运算，块预算不等于总体显存上限，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数位运算/散加/进位、实际默认容量及长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未运行全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-230 全部有效历史待验及原 P0–P5 状态保持，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax`
- `tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output`

两项新专项在 CUDA 可用时覆盖目标设备路径，其中2051键跨块用例当前固定为CPU，目标复验时另将该段移至CUDA。目标实机重点核对宽有限三轴方向、饱和概率零及有符号次正规/FTZ、概率质量、真非有限源/真最终 Inf、整数 bank 与 RN-even、各组各尺度及缓存、普通训练原 VJP；记录真实方向的候选比例、键长与组数、额外同步、峰值显存与吞吐，不修改正式配置规避缺陷。普通 CPU 证据不能替代目标实机验收。

## EC-232 · CGC 有限平方距离方向的弱竞争残差恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项功能专项首次通过（1.201秒）。首次组合回归发现 EC-230 历史反事实测试只替换内层 `_cgc_softmax_weights`，新版外层仍独立恢复该缺陷，因此该反事实不再代表旧版；修正测试替换完整几何 Softmax 边界、保留原零方向断言及所有实际前向/梯度断言后，最终新增2项及11项直接相关回归共13项（7.663秒）全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考覆盖有限共同方向吞弱轴项、单乘积低字舍入、正负次正规、全微小乘积、非连续布局、独立组、几何-only/共同偏置、2051键跨块、普通行与零几何行、真实非有限源、带图/no_grad、原概率和原 VJP。实际三 token、两组、两尺度 CGC 采用可控真实学习权重使自边概率饱和为零，旧边界第一 query 输出方向为零，修复后与独立解析竞争公式相符；CPU FP32/BF16、query chunk 1/3、实时缓存重复读取、原参考/动态权重 VJP 均通过。既有 EC-229/230/231、CGC 正常训练和饱和反向及 EC-228 两板三步 FP32/BF16 样本回归通过。解释器无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响最终退出码。

本轮自主选择有限局部舍入后弱竞争的风险选行，而非所有方向全量精确重算；2**-18 是保守工程筛选尺度，不是全域误差上界。未选行保留原方向舍入；仍可能存在不落入风险条件的有限误差。精确域只覆盖已存储 FP32 坐标、方向、偏置方向和概率，不恢复坐标减法/尺度、偏置 MLP、BF16/FTZ 上游已丢失位，不重新求超越概率。真实最终 Inf 和真正非有限源保留语义；极端高阶/mixed AD、torch.func/vmap、任意整网方向，以及真实 Softmax 方向超范围后在消息乘积/融合中本可恢复的情况仍未承诺。真实几何 dual 增加乘积峰值与按组概率筛选、布尔中间量、候选索引及既有双遍整数工作区；分块不是全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加与 carry、实际候选比例/默认容量/长序列显存和吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及未重跑全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-231 的全部有效历史待验及 P0–P5 状态保持，不要求逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_exact_softmax`
- `tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output`

新增两项均在 CUDA 可用时进入目标设备路径（BF16 需设备支持）。集中复验已存储位、正负次正规及 FTZ、单乘积低字、弱方向与概率质量、真实非有限行、不同组/尺度与缓存、跨 2048 lane 块、原 VJP 和普通训练；记录正式容量下风险候选比例、实际显存/耗时及 CUDA 同步，不修改正式配置掩盖缺陷。CPU 证据不能替代目标硬件和真实数据学习验收。


## EC-233 · CGC 超范围 Softmax 方向的消息聚合联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项实际功能专项首次通过（2.787秒）；最终同次运行新增2项及10项直接相关旧回归共12项（10.976秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考核对有限恢复、常值消息零竞争、真实最终 Inf、极小消息与有符号次正规/半单位舍入、同时学习偏置与消息方向、异号抵消、非连续布局、独立组和真实非有限源/通道隔离、2051键及17通道跨块、带图/no_grad、原概率和原聚合 VJP。实际三 token、两组、两尺度 CGC 使用可控真实学习权重，FP32/CPU BF16、query chunk 1/3、实时缓存重复消费及原参考与动态偏置参数 VJP 均通过。历史 EC-231 的反事实测试同步改为绕过完整新消息边界，保留原失败断言，避免新版恢复掩盖旧缺陷。既有 EC-229/230/231/232、饱和距离 checkpoint autocast、正常 CGC 前后向和 EC-228 两板三步真实样本回归通过。解释器的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

本轮自主限定为实际 Softmax 权重方向非有限、原存储因子有限的 CGC 邻边消息聚合，不是所有 Softmax、GC 或跨尺度融合的全域精确 JVP。局部权重方向仍可真实为 Inf；仅其下游有限源加权收缩在一次舍入后可恢复。未选择的有限权重方向（包括提前舍入、下溢以及弱方向丢失）沿用原路径，若局部消息本身已超范围、最终邻边聚合仍超范围但之后尺度融合或输出投影可恢复，或上游坐标减法/尺度、偏置 MLP、BF16/FTZ 已丢位，本轮不处理。对选中通道保持原 analytic JVP 的 AD 连接，不承诺极端非有限中间量的 mixed/high-order AD、torch.func/vmap、任意整网方向或超越函数全域正确舍入。真实权重 dual 增加有限性行筛选，选中行增加逐通道有限性检查、候选索引/标量同步与设备内整数工作区；分块不等于总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、真实默认容量与长序列显存/吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-232 所有有效历史待验及 P0–P5 既有状态保持，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum`
- `tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_real_grouped_output`

两项专项在 CUDA 可用时覆盖目标设备路径（BF16 需设备支持）。集中复验实际 FP32 存储位、负零及正负次正规/FTZ、真局部 Inf/有限输出、真最终 Inf、概率质量、联合消息方向与偏置方向、非有限行/通道隔离、跨2048 lane 与16通道块、各组各尺度和缓存、原训练 VJP。记录正式容量下真实候选比例、GPU 标量同步及44-limb 工作区实际显存/吞吐，不修改正式配置规避缺陷。CPU 证据不能替代目标硬件和真实数据学习验收。


## EC-234 · CGC 下溢及次正规 Softmax 方向的消息聚合联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次通过（4.145秒）。首次组合回归14项中两个历史反事实测试（EC-230、EC-232，各4个子场景）失败：只替换内部几何 Softmax 仍会被新版外层恢复，不再代表旧版真实边界；修改为绕过完整消息聚合入口，保留原失败断言和全部生产路径断言。最终源码同次运行新增2项及12项直接相关既有回归，共14项（13.913秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考核对偏置-only、几何-only、联合偏置/几何/消息方向、零及非零次正规权重、半 ULP、正负最小次正规和零、常值消息、联合项抵消、真实非有限通道/行隔离、普通行/零源/单概率支撑、非连续布局、双组、2051键及17通道跨块、带图/no_grad、原 primal/VJP。实际三 token 双组双尺度 CGC 使用真实可控学习权重，FP32/CPU BF16、query chunk 1/3、实时缓存重复消费、原参考/动态偏置参数 VJP 和旧边界反事实均通过。EC-229 至 EC-233、正常 CGC 前后向、饱和距离 checkpoint autocast、EC-228 实际两板三步 FP32/BF16 样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告不影响最终退出码。

本轮自主选择以真实存储权重方向零/次正规为风险筛选，而非全量精确重算所有有限正常数方向。共同方向或恰为零的竞争也可能被保守选中；不承诺未选正常数方向的低字、局部消息方向已丢位、跨尺度融合/输出投影中的范围恢复，或整网任意方向全域正确舍入。数学域仅为实际存储 FP32 几何、方向、偏置方向、概率和消息原值/方向；不恢复上游坐标减法/尺度、偏置 MLP、BF16/FTZ 已经丢失的位，不重新计算超越概率。真实非有限源及真最终 Inf 保留原语义。原解析方向图连接保留，不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。真实权重 dual 增加位检查、支撑计数、按组活跃性筛选及候选同步；选中行复用原44-limb 工作区，分块非全局显存上限，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数运算、候选比例、正式容量及长序列资源、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-233 所有有效历史待验及 P0–P5 既有状态保持，不要求逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_exact_message_sum`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_real_grouped_output`

最终集中验证在目标设备执行新增两项入口（CUDA 可用时进入设备分支，BF16 需设备支持）。重点记录实际存储位、正负零及次正规/FTZ、非零概率支撑、单概率与零源排除、有限源联合方向的低字、半 ULP、真正非有限源及跨键/通道块、真实双组多尺度缓存和原训练 VJP；评估真实候选比例、44-limb 工作区、设备同步、默认容量与长序列吞吐/显存。CPU 证据不能替代实机验收。

## EC-235 · CGC 正常数 Softmax 方向的消息近抵消联合恢复

本轮自主选择正常权重方向在最终消息通道近抵消/非有限时的风险筛选，而不是对所有有限正常数方向全量精确重算。2**-18 是工程候选尺度而非全域误差上界；独立幅值峰值可跨键组合，零概率键的有限大消息也可扩大候选范围，共同方向或精确零亦可能保守选中。未选强方向及峰值下溢但非零结果的其它低字风险仍沿用原路径；局部消息或上游坐标减法/尺度、偏置 MLP、BF16/FTZ 已丢失的位、跨尺度融合或输出投影中的进一步范围恢复不在本轮范围。恢复域仅为已存储有限 FP32 几何、方向、偏置方向、概率、消息及消息方向，不重新求超越概率，不把真最终 Inf 有限化；普通解析方向图连接保留，不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level 或整网方向全域正确舍入。真实权重 dual 路径新增峰值归约、逐通道候选、设备同步及原44-limb 工作区，既有分块不是总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数运算、真实候选比例及资源、默认容量、长序列显存/吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-234 全部有效历史待验及 P0–P5 原状态保持，不要求逐轮分散验证。

统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_exact_message_cancellation`
- `tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_cancellation`

最终集中验证新增两项入口（CUDA 可用时进入设备分支，BF16 需设备支持）。重点记录正常 dp 的半 ULP、消息/直接方向相消残差、三键和弱几何项、真 Inf、无效通道/单概率支撑、普通强方向、跨键/通道块、分组双尺度实时缓存与原 VJP；评估真实数据的逐通道候选比例、峰值筛选和44-limb 工作区资源、设备同步、默认容量与长序列吞吐/显存。CPU 证据不能替代实机验收。

## EC-236 · CGC 正常数 Softmax 方向的消息次正规与上溢舍入边界恢复

本轮自主选择首个正常数 binade 及最大有限值以下64 ULP 的输出范围保护，而非全域精确重算；这与 2**-18 近抵消风险尺度均为工程候选，不是误差上界或所有正常输出正确舍入承诺。零概率键的非零消息仍可保守扩大候选，精确零/共同方向仍可保守选中；位幅值归约可能增加整块 int32 临时量、候选比例和整数恢复成本，不宣称加速。恢复域是实际存储有限 FP32 坐标、方向、偏置方向、概率、消息及消息方向，不复算超越概率，不恢复上游已丢失位，不修复后续尺度融合或输出投影的 BF16/FTZ、超范围中间量或任意整网方向，不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level。既有分块不是总显存上限。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数归约、真实候选比例/资源、正式默认容量/长序列吞吐及显存、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/监督模块仍集中待验。EC-01 至 EC-235 全部有效历史待验及 P0–P5 原状态保持。

统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_message_range_boundaries`
- `tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_range_boundary`

目标设备重点记录实际存储字、次正规/FTZ、中点两侧、第一正常 binade、最大有限值和溢出中点、联合直接项有限恢复、真实分组 FP32/BF16 聚合与原 VJP；分开观察聚合之后的 BF16/FTZ 丢位。实测候选比例、int32 峰值临时量、44-limb 工作区、设备同步、默认容量与长序列吞吐/显存。CPU 证据不能替代实机验收。

## EC-237 · GC/CGC 多尺度 Softmax 门控方向与消息融合联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项专项通过；首次组合16项中15项实际通过，1项历史测试入口误指 TestConvolutions 而非 TestComponents，未执行该历史测试（非生产功能失败）。修正实际测试类路径并加入既有 EC-228 两板三步完整样本回归，最终同次运行新增2项及15项直接相关旧回归，共17项（12.646秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖双组反号、联合消息方向、独立门控方向、非单位存储概率质量、零/次正规 dp、真实上溢、次正规中点、非连续布局和17通道跨块、mask 无效 logits/方向、单支撑/全空行、真正非有限源/通道、普通强方向、带图/no_grad 与原 primal/VJP。实际 FP32/CPU BF16 双组双尺度 GC/CGC、query chunk 1/3、GC 规范化及可选均值、padding 与空样本、原门控和位置参数 VJP 通过；相关 EC-232–236、GC 权重归一化 JVP、GC/CGC 正常前后向、CGC 饱和距离 checkpoint autocast 和 EC-228 实际样本通过。解释器的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响最终退出码。

本轮自主选择 GC/CGC 已存储尺度门控 logits、方向、概率、消息和消息方向的联合恢复，不是跨所有上游网络或所有 Softmax 调用的精确 JVP。仅在至少两个存储非零概率且存在活跃门控方向的有限行中选择风险通道；复用零/次正规/非有限权重方向及 EC-235/236 的近抵消与输出范围候选。这些候选不是全域舍入误差界，未选强方向沿用原路径，共同方向或零输出可能保守选中。真正非有限有效源/消息通道保留原传播；无效 GC logits/方向按原 mask 隔离。真最终 Inf 不有限化。不恢复上游已丢失的邻边聚合方向、门控 MLP/BF16/FTZ 位、输出投影范围，不改变独立 Softmax 或共享加权和 API；不扩展到 Observation/Geometry EMA 的其他门控融合，不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。真实门控 dual 需位筛选、候选索引/同步及复用整数工作区；不声称加速或全局显存上限。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、实际候选比例和资源、正式默认容量及长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑全量 test_core/CLI/监督模块继续统一待验。EC-01 至 EC-236 全部有效历史待验与 P0–P5 原状态保持。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_exact_message_fusion`
- `tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_real_gc_cgc`

新增两项专项在 CUDA 可用时进入设备分支（BF16 需设备支持）。集中核对实际门控/消息存储字、正负次正规和 FTZ、概率质量、GC EPS、mask、真非有限源及真最终溢出、GC/CGC FP32/BF16 原 primal/VJP、实际候选比例和整数工作区资源；区分上游邻边消息和下游输出投影的舍入。CPU 证据不能替代目标硬件、真实学习和正式容量验收。

## EC-238 · Observation Memory 与 Geometry EMA Softmax 收缩方向联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。两项新增真实功能专项首次同次运行通过（1.672秒）；最终源码同次运行新增2项及22项直接相关历史回归，共24项（16.629秒），全部通过、0失败、0错误、0跳过，退出码0。Observation 使用真实三层模型、两点插值、实际学习 fusion bias dual、双特征方向、缺失层、单有效层、NaN padding、全空样本、独立 coarse bank；Geometry EMA 使用合法零几何卷积深度的真实双组模块，分别从 pointwise 实际参数方向及 geometry 输入方向激发两个交叉池化收缩，测试共享和独立组参数、交错目标 token、真实 gate_scale、Sigmoid 与最终输出投影。两条链路都覆盖 CPU FP32/BF16、带反向图/no_grad、原 primal/VJP 一致及同一模型仅绕过新入口的旧边界反事实。既有 EC-237 Fraction/RN-even 位参考、GC/CGC 实际门控、EC-232/233/235/236、Geometry EMA 全类既有真实 GC/CGC 与普通训练、Observation 默认隐藏 GELU/归一化/插值、EC-228 真实两板三步样本通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响最终退出码。

本轮自主选择 EC-237 尚未接入的 Observation 多层融合与 Geometry EMA 两个直接 Softmax 交叉收缩，将共同实现抽取为独立内部数值模块而非重复复制或让 memory 依赖卷积模块。每个收缩独立保留实际 FP32 logits/方向、概率、消息及消息方向，并沿用既有至少两个非零概率支撑、活跃方向、零/次正规/非有限 dp、近抵消及输出范围的风险候选与有限源逐通道隔离；候选不是全域舍入误差上界。无 dual、message-only dual、单支撑、未选通道和真实非有限源沿用原路径。不恢复上游 masked_mean、插值、门控 MLP、BF16/FTZ 已丢失的位；Geometry EMA 的两个交叉点积仍按原顺序相加，不承诺跨这两个点积、后续 scale/bias、Sigmoid、互补门控或输出投影的联合精确方向，不承诺任意整网方向、极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。共享整数工作区的64行/16输出通道/2048 lane 分块不等于总显存上限；实际池化输出 token 数较大，真实候选比例、设备同步及资源须在目标容量测量，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、正式默认容量及长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑全量 test_core/CLI/监督模块继续统一待验。EC-01 至 EC-237 全部有效历史待验及 P0–P5 原状态保持，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.dual_memory.TestObservationMemory.test_softmax_contraction_real_observation_memory`
- `tests.observation_encoder.TestGeometryEMA.test_softmax_contraction_real_geometry_ema`

最终集中执行新增两个入口（CUDA 可用时进入设备分支，BF16 需设备支持）。结合 EC-237 位参考验证存储概率质量、正负次正规与 FTZ、非连续通道/输出 token 布局、缺失层与空样本隔离、单概率支撑、真实双组的两个交叉池化方向、实际原 primal/VJP；单独记录后续 score 相加、Sigmoid/互补门控和最终投影的舍入及真实候选比例。在正式容量测量 44-limb 工作区、设备同步、显存与吞吐，不修改正式配置规避问题。CPU 证据不能替代目标硬件、正式容量和真实学习验收。

## EC-239 · Geometry EMA 双交叉池化得分方向联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次同次运行通过（1.153秒）；首次组合回归16项通过（9.405秒）；随后加强独立概率质量和直接方向算例，最终源码同次运行新增2项及14项直接相关历史回归，共16项（9.692秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖正常半 ULP 残差、局部反号 Inf 到有限 ±1、两个半最小次正规直接方向到一个最小次正规单位、真正最终 Inf、非单位且不同的存储概率质量、普通强方向、单概率与双概率直接项、真实非有限行/通道隔离、非连续布局、双组和17通道跨块、带图/no_grad、原 primal/VJP。真实两组 Geometry EMA 使用合法零几何卷积深度、实际 pointwise 线性权重/偏置及 geometry 输入的同时 dual，共享与独立组、CPU FP32/BF16、交错目标 token、NaN padding 与全空样本、原训练 VJP 和绕过本轮联合边界的 EC-238 反事实均通过。既有 Geometry EMA 全类、Observation EC-238、GC/CGC EC-233/235/236/237、EC-228 真实两板三步样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 最终退出码。

本轮自主选择 DESIGN §3.3 两个交叉池化方向的联合恢复。仅对双侧实际方向均存在、有限源且在非零概率支撑上具有活跃竞争或直接消息方向的输出通道，按最终方向近抵消 2**-18、首个正常 binade、最大有限值以下64 ULP 及局部非有限选取候选；这些是风险候选，不是全域误差界。每个概率银行保留各自实际质量，不假定为1。真实非有限有效源、未选强方向及无效 token 沿用原路径；真实最终 Inf 不有限化。不恢复上游 masked_mean、GC/CGC、pointwise MLP、BF16/FTZ 已丢失位，不改变原两个 primal 得分的 FP32 相加，也不扩展到后续 scale/bias、Sigmoid、互补门控及输出投影的跨算子联合方向；不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level 或整网全域正确舍入。联合候选会额外读取两银行因子、计算两套行矩与同单位整数银行，可能引入 GPU 同步及候选临时量；既有64行/16通道/2048 lane 分块不等于全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、候选比例、正式默认容量及长序列资源、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及未重跑全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-238 全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_joint_softmax_contraction_sum_exact_direction`
- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_score_real_geometry_ema`

目标设备重点核对两银行不同存储概率质量、真实局部 Inf/最终有限及真实最终 Inf、正常半 ULP、正负次正规和 FTZ、直接方向与竞争联合、单支撑及非有限隔离、组共享/独立、实际 gate_scale 和原训练 VJP。记录实际候选比例、两银行工作区、设备同步、正式容量及长序列吞吐/显存；区分后续 gate affine、Sigmoid、互补门控与输出投影舍入。CPU 证据不能替代目标硬件与真实数据学习验收。

## EC-240 · Geometry EMA 门控仿射乘加的前向与方向联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次同次通过（1.162秒）；最终直接相关14项（7.441秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖相消后的±1、乘积溢出后恢复最大有限值、真最终 Inf、反号局部 Inf 到有限方向、两个半最小次正规项的联合舍入、正负次正规舍入、普通强方向、真实非有限源/方向、非连续布局、mask、缺失方向、广播及原仿射 VJP。实际双组 Geometry EMA 覆盖共享/独立组参数、真实可学习 scale/bias 同时 dual、输入方向、CPU FP32/BF16、NaN padding/全空样本、带图/no_grad、修正前向的解析 gate 参数 VJP、原方向图及 EC-239/238/237、真实 EC-228 两板三步样本回归。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响 unittest 退出码。

本轮自主选择 DESIGN §3.3、§8.3 的已存储 FP32 门控仿射边界，包括普通训练/推理的前向值及局部 forward AD，不跨越上游交叉池化或下游 Sigmoid/互补门控/投影继续扩大精确算术。风险候选为实际输出近抵消 2**-18、首个正常 binade 及最大有限值以下64 ULP、局部非有限，不构成全域正确舍入误差界；未选正常路径、真实非有限源及无效 token 保持原语义，真实最终 Inf 不有限化。修复不重算得分，不恢复上游已丢失的 FP32/BF16/FTZ 位；修正前向 logit 后下游解析梯度随正确前向值改变，仿射本身的 VJP 保留原公式；不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。普通前向新增有限性/位幅值筛选与候选索引（可能 CUDA 同步），选中项复用既有按65536乘积项分块的21-limb银行；分块不等于总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、真实候选比例、默认容量与长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-239 全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_exact_selected_primal_and_direction`
- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_real_geometry_ema`

目标设备重点核对实际存储位、正负次正规/FTZ、有限乘加恢复、三项方向联合抵消、真实最终 Inf、实际双组门控前向及解析梯度、CPU BF16 与目标 CUDA BF16 的投影舍入；记录正常 forward 筛选与异常方向候选比例、整数工作区和设备同步、正式容量资源，不以 CPU 证据替代实机验收。


## EC-241 · Geometry EMA 饱和 Sigmoid 与互补分支融合方向联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。首次两项专项中真实模块通过，跨1024 lane测试误用重叠 expand view 构造 forward dual，PyTorch 拒绝；改为合法 clone 后两项通过（0.900秒），未修改生产逻辑规避该异常。首次21项组合回归通过（7.607秒）；补充远尾非零直接项、160/161表示切换和有限 mixed AD 后，最终源码同次运行21项（7.697秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖局部零/次正规 dgate、正常 dgate 低字抵消、两个方向项联合半最小次正规、正负零及次正规、极宽差、真最终 Inf、远尾与直接项联合抵消、普通强方向、真实非有限源/方向逐通道隔离、无效 mask、非连续布局、缺失方向、跨1024项工作块、带图/no_grad、原 primal/VJP 和有限 tangent mixed AD。实际合法零几何卷积深度双组 Geometry EMA，真实 gate_bias 参数 dual，共享/独立组、CPU FP32/BF16、NaN padding/全空样本、实际输出投影、同模型原融合反事实及原训练 VJP 通过；Geometry EMA 全类、EC-239/238/237、共享激活与加权归约、CA、GRC 门控和 EC-228 两板三步样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响 unittest 退出码。

本轮自主限定 DESIGN §3.3、§8.3 的 Geometry EMA 实际 FP32 Sigmoid→互补两分支融合局部 JVP。只在真实 logit dual、有限源、活跃门控方向的通道按局部 dgate 零/次正规/非有限，或最终近抵消 2**-18、首个正常 binade、最大有限值以下64 ULP及非有限输出筛选；候选不是全域误差界。对 |logit|<=160 使用原存储平方根斜率因子平方，超过160使用存储 quarter-exp 的四次方（此尾区分母与1的差远低于FP32精度），整数归约保证的是选中存储因子的联合一次舍入，而不是超越函数的全域正确舍入。不改变原存储前向系数（包括饱和后的0/1）、独立 Sigmoid JVP/VJP、message-only 路径、未选强方向和真实非有限源的传播；真实最终 Inf 不有限化。上游交叉池化/仿射、BF16/FTZ 已丢位及非有限 logit 方向、其他乘性门控、后续输出投影与跨算子反向范围缺口不在本轮范围。原解析 tangent 图连接保留，普通有限 mixed AD 已核对，但不承诺极端高阶、torch.func.jvp/vmap、嵌套 level 或整网全域正确舍入。仅真实 logit dual 路径新增候选筛选与索引/同步，选中项按1024输出通道项分块，复用31/41-limb radix-2**30工作区；分块不等于总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、指数设备差异、整数运算、实际候选比例/资源、默认容量与长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-240 全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_direction_exact_selected_fusion`
- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_direction_real_geometry_ema`

新增两项入口在 CUDA 可用时进入目标设备分支（BF16 需设备支持）。集中核对实际存储位、FP32 指数及次正规/FTZ、正常 dgate 低字、两种尾区因子表示切换、极宽分支差与直接项联合舍入、真非有限源/真最终 Inf、共享/独立组、真实投影后的 BF16 方向和原训练 VJP；单独观察后续输出投影舍入。在默认容量与长序列测量真实候选比例、31/41-limb 工作区、设备同步、显存与吞吐，不通过改正式配置规避缺陷。CPU 证据不能替代目标硬件及真实数据学习验收。


## EC-242 · Geometry EMA 互补分支通道收缩与 Sigmoid 门控反向联合恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。基线真实函数四个反例 VJP 为 [Inf,NaN,0,Inf]；修复后分别为约 [4.4393e24,1.6514e-19,-.25,8.5071e37]。两项新增实际功能专项首次同次运行全部通过（0.512秒）；最终同次直接相关回归21项（7.255秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖正负远尾、双点积相消、两个局部 Inf 到有限、真最终 Inf、正负次正规及半最小次正规中点、160/161表示切换、无效 mask 与真正非有限源、非连续布局、1025行和65539通道跨工作块、仅 logit/仅特征梯度、原 primal/直接分支 VJP、有限二阶 AD。实际合法零几何卷积深度双组 Geometry EMA 在共享和独立参数、CPU FP32/BF16、NaN padding/全空样本、真实输出投影和 gate_bias 参数反向中验证；原融合入口作为同模型反事实。EC-241 原 JVP、EC-240/239/238、GC/CGC 真实门控、共享加权归约与学习 Sigmoid、GRC 残差门及 EC-228 两板三步完整样本通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响 unittest 退出码。

本轮自主限定 DESIGN §3.3、§8.3 的实际 FP32 Geometry EMA 互补融合 logit 局部 VJP。在有限、活跃且有效 token 上，选择原独立点积/差非有限、差相对点积峰值不超过2**-18、最终输出位处于首个正常 binade 以下或最大有限值以下64 ULP 至非有限的风险行；这些为工程候选，不是全域误差界。未选强方向、真实非有限源/无效 token 与直接分支 VJP 保持原语义，真实最终 Inf 不有限化。|logit|<=160 复用存储平方根斜率因子两次，远尾复用四分之一指数因子四次，仅保证选中已存储有限因子的联合一次舍入，不保证超越函数全域正确舍入。不跨后续 gate_scale/gate_bias 的参数归约、上游 score/softmax/特征网络或下游投影反向继续扩大范围；不恢复 BF16/FTZ 或上游已丢失位。EC-241 的 live analytic tangent 保留，普通有限二阶 AD 已核对，不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level 或整网全域正确舍入。普通非 dual 前向使用紧凑反向上下文而非保留旧加权融合反向图；实际 logit 反向增加风险筛选、索引/同步、候选分支的负值因子及有界整数工作区（最多1024行、每块最多65536项），不等于全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、指数设备差异、整数散加/进位、真实候选比例和默认容量/长序列资源、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未重跑全量 test_core/CLI/监督模块继续统一待验。EC-01 至 EC-241 的全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_vjp_exact_selected_rows`
- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_vjp_real_geometry_ema`

最终目标设备重点核对实际存储位、正负次正规/FTZ、指数因子、局部超范围点积与真实最终有限/Inf、两分支相消、上游梯度与原直接分支 VJP、共享/独立组及真实 BF16 投影反向。单独观察 gate 参数跨 token 归约、上游交叉池化及后续训练链路的舍入。实测实际候选比例、整数工作区、设备同步及默认容量/长序列显存吞吐，不通过修改正式配置规避问题。CPU 证据不能替代目标硬件和真实学习验收。

## EC-243 · Geometry EMA 门控仿射跨样本与 token 参数反向归约恢复

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，CUDA 不可用。实际输入 score=[2**80,1,2**80]、dlogit=[2**80,1,-2**80]，基线直接函数 scale=NaN、bias=0，修复后均为1。真实模块基线 FP32/BF16 同为 scale=[NaN,NaN]、bias=[0,0]；新版均为[1,-1]。首次两项专项通过（1.031s），改进候选工作区和零因子/额外广播后的16项 Geometry EMA 功能通过（2.868s）。最终 `tests.observation_encoder` 全模块及 `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample` 同次运行65项，64通过、1跳过、0失败、0错误，退出码0（50.823s）。独立精确参考覆盖乘积低字、正负抵消、两个半最小次正规乘积、最大有限值/真 Inf、真实非有限源、无效活跃/全空、非连续双轴广播、标量、65539项跨工作块、独立参数梯度、bias 额外广播、先归约溢出再乘零、空尺寸、直接 score VJP、原 primal/JVP、有限高阶图。真实共享/独立双组、NaN padding、全空样本、CPU FP32/BF16 与实际输出投影通过；既有观测层级、GC/CGC、GRC、空间 Attention、checkpoint 和两板三步整网 forward/reverse AD 回归通过。宿主无关 spreadsheet warmup 警告与 Torch JIT 弃用警告不影响退出码。

本轮自主限定 DESIGN §3.3、§8.3 中实际已存储 FP32 score/dlogit 的门控仿射参数 VJP，不重新计算上游局部 logit VJP。有限风险候选基于绝对乘积和非有限、最终近抵消2**-18、首个正常 binade 以下与最大有限值以下64 ULP至非有限，以及有限源局部归约非有限；不构成全域误差界。正常未选项及无效活跃行保留原算术，真实非有限因子不解码，真最终 Inf 不有限化。只修复已存储因子的联合一次舍入；不恢复此前 BF16/FTZ、上游 logit 梯度已丢失位，不跨越 sigmoid 与跨 token 参数 VJP 联合保留尚未存储的中间值，也不修复 score VJP、上游交叉池化、跨 micro-batch 累积或优化器边界。保持解析高阶连接，不保证极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。普通反向增加风险筛选、有限性检查与候选索引，工作区限制仅指选中整数项，不等于全局显存上限或性能收益。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、实际候选比例/同步/显存吞吐、默认容量与长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、完整 P5 及未重跑全量 test_core/CLI 继续集中待验；EC-01 至 EC-242 历史有效待验及 P0–P5 原状态保留。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_broadcast_vjp_selected_values`
- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_broadcast_vjp_real_geometry_ema`

目标设备重点核对存储次正规与 FTZ、双广播轴及标量、正负抵消、乘积局部溢出后的有限梯度、真最终 Inf、无效/非有限源、真实共享/独立组的 BF16 参数与直接输入 VJP；记录实际风险候选、整数工作区、同步和默认容量/长序列显存与吞吐。CPU 证据不替代目标设备和真实学习验收。


## EC-244 · Geometry EMA 双交叉池化前向收缩联合舍入恢复

EC-244 修复 Geometry EMA 双交叉池化 score 的实际前向精度断点：旧版分别舍入两条加权点积再求和，有限残差可变为零。真实存储概率 [0.5,0.5] 和 [1,0] 的复现中，理论 score=1，旧版=0，新版=1；真实共享/独立双组 FP32、CPU BF16 的门控输出和 scale 梯度均恢复。仅对选中的有效风险输出，用两条原始存储因子各自的有界21-limb整数银行联合求和后一次 RN-even FP32 舍入；保持原解析 VJP、EC-239 JVP、普通路径和 mask 契约。正式设计、参数、配置、依赖及权重 schema 不变。

适用范围：DESIGN §3.3、§8.3 的实际存储 FP32 概率/消息两条点积之和；候选依据首个正常 binade 以下、最大有限值以下64 ULP至非有限、局部非有限或相对近抵消 2**-18，并要求两条均有非零存储因子对。该筛选不构成全域舍入误差界。真实非有限源保持原结果，真最终 Inf 不有限化；不恢复上游已丢失的 BF16/FTZ 位，不重新定义 Softmax，不跨越后续 gate affine、Sigmoid 或参数梯度的其他存储边界。保留正常解析高阶图，不保证极端高阶 AD、torch.func/vmap 或嵌套 level。候选检测和活跃位筛选可能增加布尔工作区与设备同步；整数项按每银行65536项/1024行上限分块，不代表全局显存上限或性能收益。目标设备、实际资源和真实数据统一待验。

目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、整数散加进位、非连续/广播布局、真 Inf/NaN、双组真实前向/反向/JVP、候选比例与实际同步/显存/吞吐、默认容量长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、P5 与本版未重跑全量 test_core/CLI 均集中待验；EC-01 至 EC-243 原有有效待验与 P0–P5 状态不变。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_primal_selected_values`
- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_primal_real_geometry_ema`
- `tests.geometry_convolution.TestConvolutions.test_joint_softmax_contraction_sum_exact_direction`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

CPU 实测不替代目标设备和真实学习验收；本轮具体回归结果见 CONSTRUCTION_REPORT.md。


## EC-245 · Geometry EMA 交叉池化概率收缩与 Softmax 反向联合恢复

EC-245 修复 Geometry EMA 私有交叉池化的实际反向精度断点：旧版先将跨 token 的概率梯度 D_i=Σ_t(g_t m_it) 舍入为 FP32，再执行 Softmax VJP，可能消除真实竞争残差，或让有限源因局部乘积/归约超范围而产生 NaN。新版保留真实概率、EC-239 JVP、EC-244 primal、直接消息 VJP 和普通解析高阶图；仅对有限风险行，以原存储因子计算 p_i*(Σ_j p_j·D_i−Σ_j p_j·D_j)，先完成有符号整数归约，再一次 RN-even FP32 舍入。真实共享/独立双组 CPU FP32/BF16 模块中旧池化 logit 梯度 [0,0] 恢复为 [.25,-.25]；有限源局部超范围反例的 NaN 也恢复为有限梯度。正式模型、参数、配置、依赖及权重 schema 不变。

适用范围：DESIGN §3.3、§8.3 中 Geometry EMA 独占的实际通道 Softmax 概率与跨 token 消息点积反向。仅该调用点接入专用 VJP，不改变通用 softmax_weighted_sum 的独立权重接口；直接消息 VJP 保持 g·p。对支持概率多于1且存在真实非零因子对的行，风险选择依据局部/最终首个正常 binade 以下、最大有限值以下64 ULP至非有限或最终相对竞争尺度2**-18；有限源非有限局部/最终值另选，包括单支持键与非支持键溢出。风险行使用存储概率质量的成对恒等式，不构成全域正确舍入或全域误差界。保留真实非有限源、活跃无效 token 的原结果及真最终 Inf；不恢复上游 BF16/FTZ 已丢失的位，不跨越后续 masked mean VJP、特征分支共享累积、跨 micro-batch 梯度累积或 gate affine 的其他存储边界。按最多64个概率行、1024个 key 行及每银行65536个乘积项分块两遍扫描；21-limb D、8-limb 概率质量、29-limb 矩/残差与共享舍入均在原设备执行。普通 VJP 保留 live analytic graph；不保证极端高阶 AD、torch.func/vmap 或嵌套 level。普通反向增加筛选与源有限检查，风险行增加整数工作区、同步和重复点积；分块上限不是全局显存上限，不宣称加速。

目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、整数散加及进位、非连续布局、非均匀概率质量、单支持键和局部 Inf/NaN、真实双组反向及前向/反向 AD、候选比例与实际同步/显存/吞吐、默认容量长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、P5 与本版未重跑全量 test_core/CLI 均集中待验；EC-01 至 EC-244 的全部有效历史待验与 P0–P5 状态不变。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_logit_vjp_stored_products`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_logit_vjp_real_geometry_ema`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

CPU 实测不替代目标设备和真实学习验收；本轮具体结果见 CONSTRUCTION_REPORT.md。

## EC-246 · Geometry EMA 交叉池化 masked mean 与直接消息反向联合恢复

EC-246 修复 Geometry EMA 实际私有双交叉池化反向的均值边界：EC-245 先将通道 logit VJP 舍入为 FP32，再除以有效 token 数并加上另一池化的直接消息梯度，可能使最终可表示的特征梯度变为 Inf、0 或丢失相消残差。新版在真实双私有池化到原已屏蔽特征的 VJP 中，对有限风险 lane 联合保留存储概率、跨 token 点积、概率竞争、原 masked mean 分母及另一池化的直接消息乘积，以有符号整数分块完成分子归约和除法，再一次 RN-even FP32 舍入。真实双组模块的 FP32/BF16 反事实由 ±Inf 恢复为 ±2**127；非二进制分母近抵消和两个半最小次正规贡献也恢复。EC-239/244 前向及 JVP、正式模型、参数、配置、依赖及权重 schema 不变。

适用范围：DESIGN §3.3、§8.3 中 Geometry EMA 独占的已存储 FP32 通道概率和已清零无效 token 的特征。对每条特征路径令 D_i=Σ_t(g_t m_it)、P=Σ_j p_j、W=Σ_j p_j D_j，n 为原 mask 有效数 clamp_min(1) 后的存储 FP32 值，选中 lane 直接计算 [p_i(P D_i−W)+n·q_i·g_t]/n，q 为另一池化概率。普通值沿用原 EC-245 局部 logit VJP、均值及直接项的解析公式；风险选择依据最终首个正常 binade 以下、最大有限值以下64 ULP至非有限、局部非有限或最终相对分支峰值2**-18，要求有效 token、有限存储源和活跃贡献；这些为工程候选，不是全域误差界。真实非有限源、活跃无效 token 的原算术及真最终 Inf 保留。采用 EC-245 流式残差块和35-limb 2**-596 联合分子，按最多64概率行、1024 key 行、每银行65536项、每次1024选中输出 lane 分块；正正常数分母的24位尾数长除法余数作为 sticky，共享原均值舍入实现且原单位不变。生产 reverse 直接连到两条真实特征，保存原概率生产图，普通有限高阶连接保留；EC-245 显式 logit 边界仍作为直接专项及反事实入口，其真实模块旧专项仅在测试中显式接回该较窄边界，新专项验证实际生产特征 VJP。不恢复此前 BF16/FTZ 已丢位，不联合后续互补融合的直接特征梯度、学习特征投影/共享参数归约、跨 micro-batch 或优化器，不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。风险筛选含完整形状浮点/布尔暂存与候选同步；选中行可能重复扫描 EC-245 点积，分块仅限制整数项工作区，不代表全局显存上限或性能收益。

目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规及 FTZ、整数散加进位与长除法、不同有效计数/非均匀概率质量、非连续布局、真 Inf/NaN、真实双组前向/反向 AD、候选比例及实际同步/显存/吞吐、默认容量及长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、P5 与本版未重跑的全量 test_core/CLI 均集中待验；EC-01 至 EC-245 的全部有效历史待验及 P0–P5 原状态不变。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_stored_products`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_real_geometry_ema`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`
- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`

集中核对真实存储位、不同有效 token 数及非均匀概率质量、logit 真超范围但均值后有限、两个半最小次正规贡献的联合舍入、长除法余数和真最终 Inf、无效 token 及实际双组 BF16 特征梯度。单独观察后续融合直接梯度与原特征网络/共享参数梯度；记录风险候选率、重复点积、35-limb 工作区、设备同步及默认容量和长序列的显存吞吐。不通过改变正式配置规避缺陷。CPU 实测不替代目标设备及真实学习验收；本轮具体结果见 CONSTRUCTION_REPORT.md。

## EC-247 · Geometry EMA 交叉池化与互补门控特征 VJP 联合恢复

EC-247 修复 Geometry EMA 最终特征梯度的**跨边界舍入丢失**：EC-246 已联合私有 Softmax、masked mean 和另一交叉池化的直接消息梯度，但后续互补 Sigmoid 融合的直接特征梯度仍独立计算并与前者相加，其有限大数相消可能让实际可表示的残差变成 0。现在仅在真实 Geometry EMA 的输出反向处合并两条交叉池化、均值分母、门控直接特征梯度，以原存储 FP32 因子完成选中有限风险 lane 的分块有符号整数求和及一次 RN-even 舍入；门控 scale/bias 保留 EC-243 的稳定跨 batch/token 参数归约，原前向、JVP 和普通高阶梯度连接不变。真实小容量双组共享/独立与 CPU BF16 反例中，原特征梯度 [0,0] 恢复为 [-2**89,+2**89]；正式模型参数布局、配置、依赖、权重 schema 与训练算法均未改变。

适用范围：DESIGN §3.3 / §8.3 中真实 Geometry EMA 已存储 FP32 交叉池化概率、已清零无效特征、既有 gate logit 局部 VJP 与 sigmoid/complement 系数。对某一特征分支令 D_i=Σ_t(u_t m_it)、P=Σ_j p_j、W=Σ_j(p_j D_j)、n=max(1,有效 token 数)；选中 lane 计算 [p_i(P D_i-W)+n(q_i u_t+c_t v_it)]/n，其中 u 为已存储 gate score 梯度、q 为另一私有池化概率、c 为该分支存储门控系数、v 为融合输出的已存储上游梯度。复用 EC-245/246 的 35-limb、2**-596 单位银行、1024 lane / 每 bank 65536 项及正 FP32 n 的长除法。非候选沿用原解析路径；有限源和活动位检查加上接近零、最大有限边界、非有限中间量及相消带筛选，并非全域精确舍入证明。真实非有限存储源、真最终 Inf 和无效 token 保留原行为；不恢复上游已舍入的 logit/score 低位、BF16/FTZ、跨 micro-batch 累积或下游 Linear/AdamW 误差。新的复合 VJP 替换真实模块特征和门控参数的反向边，独立中间张量的诊断梯度仍可用 EC-245/246 的专项调用入口检查，但不承诺直接对融合内部 score/logits 的 autograd.grad 查询；普通输入二阶与参数—输入混合高阶导数已对照原计算图。候选筛选和整数工作区在 CUDA 上可能同步/增加显存或计算；不宣称性能提升。

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程 2，未提供目标 CUDA。定向 Geometry EMA 全类（25 项）加真实两板三步 checkpoint forward AD（1 项）同次 26 项全部通过，0 失败/0 错误/0 跳过（13.762s，子进程退出 0；宿主启动时间另计）；训练引擎全模块 51 项中 50 通过、1 CUDA BF16 跳过（27.254s，子进程退出 0）。合计两个已完成批次 77 项：76 通过、1 环境跳过。新增 3 项直接功能用例覆盖独立 Fraction/FP32 位级参考、非二进制均值、双路径抵消、次正规、真实 Inf/NaN、无效 padding、共享/独立组、CPU BF16、原 JVP、普通一阶、二阶及参数—输入混合梯度；修订 EC-242/243/245/246 历史反事实测试只在构造 legacy 路径时禁用 EC-247 新总 VJP，原目标断言不放宽。完整 observation_encoder 非 EMA 批次受当前单次测试进程 52s 时限中断，不记通过或失败；本版未执行完整 test_core、CLI 全流程、CUDA/Windows、真实数据学习及默认容量性能。宿主无关的 spreadsheet runtime warmup 警告与 torch.jit 弃用警告不影响已通过批次的退出码。

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、整数设备进位/长除法、不同有效 token 数与组容量、非常长 token/key 轴及候选比例、真实非有限源与真实最终 Inf、实际共享/独立组及完整训练/推理、原前向/JVP、二阶和混合高阶导数均待统一目标设备复核。重点测量默认容量和长序列的整数行缓存、重复扫描/分块比例、device sync、显存与吞吐；同批次测试正常 EOS/真实数据库学习、完整 CLI、TensorBoard 实际事件、第三方 PLY 与 DESIGN §11.2 的 P5。此次更大范围的 Observation/SpatialAttention/Hierarchy 回归在当前单次52秒子进程限制下中断，未取得最终通过结论，集中待验（可在目标机分批运行）。所有历史 EC-01 至 EC-246 的剩余要求与 P0–P5 原状态不变；不将 CPU 测试当作 CUDA 或训练质量验收。

本轮定向复核入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_fusion_feature_vjp_exact_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_fusion_feature_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_fusion_feature_vjp_ordinary_higher_order`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`
- `tests.training_engine`

## EC-248 · Geometry EMA 门控 scale 与双交叉池化特征反向联合恢复

EC-248 修复真实 Geometry EMA 复合反向中 gate logit VJP 与可学习 scale 先行 FP32 相乘的范围及低位损失。旧 EC-247 将 `dl*scale` 舍入后传入私有交叉池化；有限因子可能产生 Inf/0，导致后续特征梯度 NaN 或丢失本可表示的残差。新版将已存储 logit VJP 和每组 token-constant scale 分别传入实际两条特征反向路径，在有限风险 lane 中联合私有 Softmax 竞争、有效 token 均值、另一池化直接消息与互补融合直接梯度后一次舍入。真实共享/独立双组模块 FP32/CPU BF16 的原 NaN 输入及点式分支 bias 梯度恢复为预期有限 ±2**127。原前向、JVP、gate 参数归约、参数布局、正式配置、依赖、权重 schema 和训练算法不变。

适用范围：DESIGN §3.3 / §8.3。令 d_t 为已存储 gate logit 梯度、s 为每组已存储的 token-constant scale、D_i=Σ_t(d_t m_it)、P=Σ_j p_j、W=Σ_j(p_j D_j)、n=max(1,有效 token 数)。候选 lane 计算 `[s·p_i(P·D_i-W)+n·(s·q_i·d_t+c_t·v_it)]/n`；s 只乘两个私有池化贡献，不乘直接融合贡献。保留 EC-247 普通解析图，复用原 35-limb 工作区并为额外 FP32 因子扩展至 45-limb、2**-745 单位，原分块为最多64行/1024 key 行、每 bank 65536 产品项、1024 选中 lane，分母按存储 FP32 有效计数长除法与余数 sticky。在原 EC-247 风险筛选之外，检查活跃有限仿射乘积的零/次正规、最大有限边界与非有限结果，并恢复由有限源 Inf*0 污染的原本零贡献。真实非有限存储源、活跃无效 token、非候选强方向与真实最终 Inf 保持原语义。风险筛选不构成全域误差界，不重算上游 sigmoid logit VJP，不承诺恢复已经舍入的 logit 低位、BF16/FTZ、其他正常带内乘积误差、跨 micro-batch 或优化器范围，不保证极端高阶 AD、torch.func/vmap 或嵌套 level。普通反向增加仿射范围和活动位筛选；选中工作区较 EC-247 增大，实际候选比例、设备同步、显存/吞吐仍待目标容量测量，不宣称加速。

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。基线真实两组模块复现 gate logit VJP=±2**28、scale=2**100，旧 score VJP=±Inf，输入及点式 bias 梯度 NaN；新版同输入恢复 ±2**127，原 gate scale/bias 梯度和 forward 保持。新增两项专项首次执行先发现测试续行语法错误，修正后定位有限源溢出导致数学上不活跃 lane 仍 NaN 的真实遗漏，扩大有限风险行的非有限零贡献修复后，两项通过（0.774s）。最终 Geometry EMA 全类27项（含两项新增）加实际两板三步 checkpoint forward AD 1项，同次28项全部通过（12.195s，退出码0），0失败、0错误、0跳过。覆盖独立 Fraction/RN-even 位参考、正负溢出/下溢、正常乘积低字、次正规、真实 Inf/NaN、零 scale、无效活跃源、非连续布局、非二进制计数、跨1024 lane、普通高阶图与真实共享/独立组 CPU BF16。未重跑完整 test_core、全部 CLI 或训练引擎。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响已完成测试退出码。

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、45-limb 整数进位/长除法、真实候选比例、默认容量及长序列显存/吞吐、真实数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI、完整 Observation/SpatialAttention/Hierarchy 及历史全部有效待验集中执行。EC-01 至 EC-247 的原待验和 P0–P5 状态保持；本轮 CPU 证据不替代目标验收。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_affine_feature_vjp_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_affine_feature_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-249 · Geometry EMA 通道收缩、Sigmoid 与跨样本/token 门控参数反向联合恢复

EC-249 修复真实 Geometry EMA 的 gate_scale / gate_bias 参数反向中仍存在的逐 token FP32 舍入断点。旧 EC-248 先把每个 token 的通道收缩与 Sigmoid 斜率乘积舍入为 logit VJP，再乘 score 或沿 batch/token 归约；有限源局部下溢、溢出和正常大数的低字抵消可能使真实可表示的组参数梯度变为零、Inf 或 NaN。新版仅在有限风险组中使用真实已存储 a/z、融合上游梯度、logit 斜率因子及 score，跨通道、样本、token 联合有符号整数归约并一次 RN-even FP32 舍入。实际双组共享/独立 FP32、CPU BF16 模块的饱和门控 scale 梯度由0恢复为约4.33e-34 / -1.59e-34，四个半最小次正规 bias 项的累计由0恢复为±2**-148；冻结特征的参数独立训练中，局部超范围的旧 NaN 恢复为±1。原前向、EC-239/241 JVP、EC-248 特征 VJP、普通解析高阶图、参数布局、正式配置、依赖、权重 schema 与训练算法保持。

适用范围：DESIGN §3.3 / §8.3 的 Geometry EMA 私有 [B,G,T,C] 特征融合和 [1,G,1] 组门控参数。令 r_bt=Σ_c g_btc(z_btc-a_btc)，f 为 |logit|<=160 时原存储平方根斜率因子，远尾为存储 quarter-exp，k 分别为2或4；选中组 bias 梯度计算 Σ_bt r_bt f_bt**k，scale 梯度计算 Σ_bt score_bt r_bt f_bt**k。直接复用 EC-242 双点积和斜率整数工具，使用44/54-limb、2**-894/2**-1043单位统一两种斜率表示；按最多1024 token行、每银行65536个乘积项分块，移位数字先拆高低 limb 后归约避免 int64 累加溢出。候选依据真实活跃的存储差、局部 dlogit 首个正常 binade 以下或最大有限值以下64 ULP至非有限、参数归约绝对和非有限或最终相对绝对和2**-18近抵消/范围风险；这些不是全域误差界。保留 EC-243 未选路径和原解析梯度图；真实非有限相关源、活跃无效 token 保持原算术，真最终 Inf 不有限化。scale 专属 score 非有限不阻止独立 bias 修复；支持只训练 gate 参数的冻结特征路径。保证的是选中已存储因子的联合一次舍入，不保证超越函数全域正确舍入。不恢复上游 score/BF16/FTZ 已丢位，不扩展到 EC-248 特征 VJP 所消费的已舍入 dlogit、跨 micro-batch 梯度累积或优化器，不承诺极端高阶 AD、torch.func/vmap 或嵌套 level。普通反向增加活跃/有限源筛选及参数风险归约；选中组可能为 scale 与 bias 分别扫描原通道点积并增加整数工作区和设备同步，分块仅约束选中整数乘积项，不是全局显存上限，不宣称加速。

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。基线真实双组模块 scale=0、logit=160、z=2**110、融合上游2**-100 时旧 scale 梯度0，新版约4.3299e-34；logit=161 的独立远尾表示也恢复。四个 logit=0、z=2**-68、上游2**-80 的半最小次正规项旧 bias 梯度0，新版2**-148。新增两项实际功能专项首次同次运行通过（1.023s）；首次30项组合通过（10.505s）。补充独立参数请求和冻结特征真实旧路径反事实后，最终源码同次运行 Geometry EMA 全类29项与真实两板三步 checkpoint forward AD 1项，30项全部通过（10.457s，退出码0），0失败、0错误、0跳过。独立 Fraction/RN-even 位参考覆盖跨样本正常低字抵消、局部±Inf到有限、真最终Inf、正负次正规、160/161混合斜率单位、非连续布局、真实非有限源、活跃无效 token、score 非有限的独立 bias、1025行跨工作块、仅一个参数梯度、共享/独立双组 FP32/CPU BF16、冻结特征实际路径、原前向与既有普通高阶 AD。未重跑完整 test_core、CLI、训练引擎及完整非 EMA Observation/SpatialAttention/Hierarchy；宿主无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54-limb 整数进位、参数候选比例、跨 batch/token 通道重复扫描及实际同步、默认容量和长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 与历史全部有效待验集中执行。EC-01 至 EC-248 原有效待验与 P0–P5 状态保留；CPU 证据不替代目标硬件及真实学习验收。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_unrounded_token_contractions`
- `tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-250 · Geometry EMA 门控通道收缩与双交叉池化特征反向联合恢复

EC-250 修复 EC-248/249 仍提前舍入逐 token logit VJP 的特征反向边界。实际有限源的通道收缩乘 Sigmoid 斜率若下溢为零或溢出，后续 scale、私有池化与直接融合原本可表示的梯度会丢失或成为 NaN。新版仅对风险 batch/group 行从原始存储因子联合恢复 A/Z 特征梯度，保留 EC-249 参数 VJP、前向/JVP、普通解析高阶图及模型结构、配置、训练语义和权重 schema。真实双组共享/独立 FP32、CPU BF16 模块中，旧版下溢后的直接项 2**-70 恢复到 2**-31，旧版 NaN 恢复到 3*2**38。

依据 DESIGN §3.3 / §8.3，令 h_t=Σ_c g_tc(z_tc-a_tc)f_t**k，其中 f、k 与 EC-242/249 原存储斜率一致；D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i D_i。选中行的特征梯度为 s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it。使用共同 44-limb 2**-894 门控银行、54-limb 2**-1043 token 点积、62-limb 概率矩与 78-limb 2**-1490 最终分子；保留实际概率质量、mask 计数与除法 sticky 余数，一次 RN-even FP32 舍入。普通 EC-248 路径保留，仅在实际活跃差值且已舍入 dlogit 落入首个正常 binade 以下或最大有限值以下64 ULP至非有限的候选行恢复；scale 为零仅恢复局部非有限引起的污染。真实非有限源、活跃无效 token 保持旧算术，真最终 Inf 不有限化。每次最多128 token、1024 key/token 乘积 lane，通道点积每银行最多65536乘积项；单选中行保留 O(C) 整数银行和原存储 FP32 行，不构造持久 [C,T,limbs] 整数张量。两次 token 扫描且 A/Z 可分别重扫，普通反向新增范围与有限性筛选/设备同步；不宣称加速或全局显存上限。候选带不是全域误差界，不保证正常范围内任意抵消、上游 BF16/FTZ 已失位、指数因子正确舍入、极端高阶 AD、跨 micro-batch 累积或优化器恢复。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，无 CUDA。新增两项定向功能测试首次同批通过（1.448s）。最终源码同批执行 Geometry EMA 全类31项及真实两板三步 checkpoint forward AD 1项，共32项全部通过（12.302s，退出码0，0失败/错误/跳过）。独立 Fraction/RN-even 位参考覆盖局部零/±Inf、混合160/161斜率、非单位存储概率质量、非二进制计数、跨128 token及1024乘积lane边界、负 scale、零 scale、真实非有限/无效行隔离、真最终Inf、非连续布局；真实共享/独立双组 FP32/CPU BF16 反例对照、既有普通二阶/混合 AD、实际 checkpoint 前向AD回归通过。未重跑全量 test_core、CLI、训练引擎及非EMA完整 Observation/SpatialAttention/Hierarchy。宿主无关 spreadsheet warmup 与 Torch JIT 弃用警告不影响测试退出码。

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54/62/78-limb 整数进位及长除法、实际候选比例、两次 token 扫描及 A/Z 重扫成本、设备同步、默认容量和长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 与历史全部有效待验集中执行。EC-01 至 EC-249 原有效待验及 P0–P5 状态保持；CPU 证据不替代目标验收。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_unrounded_gate_feature_vjp_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_unrounded_gate_feature_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-251 · Geometry EMA 正常范围门控梯度的后续抵消恢复

EC-251 修复 EC-250 范围选择器遗漏的正常 FP32 局部门控 VJP 舍入断点。即使逐 token dlogit 正常且自身正确舍入，丢失的通道乘积/归约低位仍可能在随后私有池化与直接融合抵消后成为唯一可表示的梯度。真实双组共享/独立 Geometry EMA FP32、CPU BF16 中，两个通道的旧零梯度恢复为 ±2**-26；单通道 FP32 正常乘积反例恢复为 (1-2**-23)*2**-47。另一个纯私有 mean 与交叉消息抵消的定向反例由 0 恢复为 -2**-27。不改变原前向/JVP、EC-249 参数 VJP、普通解析高阶图、模型结构、训练公式、配置或权重 schema。

依据 DESIGN §3.3 / §8.3，保留 EC-250 的原范围风险判定及精确恢复公式 h_t=Σ_c g_tc(z_tc-a_tc)f_t**k、D_i=Σ_t h_t*m_it、P=Σ_i p_i、W=Σ_i p_i D_i，最终梯度 s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it。增加正常范围候选：存在有效且实际活跃的正常 dlogit、非零存储 scale，且某有效 lane 的完整 EC-248 梯度绝对值不超过两个直接贡献（互补融合 c*g、另一池化消息 q*(s*dlogit)）的有限非零最大绝对值乘原 2**-18 风险阈值。选择整条 batch/group 行（弱 lane 的误差可能通过共享 mean 影响其他 lane），复用 EC-250 从原存储因子生成的 44/54/62/78-limb 分块整数银行及带 sticky 余数长除法、一次 RN-even FP32 舍入。额外乘积仅用于 detached 选择，不进入精确恢复；真实非有限相关源、活跃无效 token、零 scale 正常贡献保持原语义。原两遍 token 扫描、128 token / 1024 key-token lane / 65536 通道乘积的分块约束保持。新增选择器不覆盖全部正常范围抵消（特别是仅 mean 内部相消而两个直接贡献均为零的 lane），也不是全域误差界；不恢复上游 BF16/FTZ 已丢位、未选择路径、跨 micro-batch 或优化器舍入，不保证极端高阶 AD 或目标设备位级一致。普通反向额外计算两个直接贡献的幅度与风险归约，可能新增张量、同步和选中行整数工作量；目标容量实际候选比例、峰值显存、吞吐待验，不宣称加速。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，无 CUDA。修改前直接运行输入基线真实模块，FP32 单通道正常乘积反例、FP32/CPU BF16 双通道反例均复现零梯度。新增两项功能测试首次同批通过（1.177s）；直接相关 Geometry EMA 全类33项及真实两板三步 checkpoint forward AD 1项同批34项全部通过（13.496s，退出码0，0失败/错误/跳过）。将专项 fixture 调整为真正非连续布局后，两项专项再次通过（1.043s，退出码0）；生产源码未再变。测试覆盖独立 Fraction/RN-even 位参考、正常乘积低字与跨通道归约低字、两条特征路径、纯私有 mean/消息抵消、共享/独立组、FP32/CPU BF16、正负 scale、零 scale、普通路径与无效/非有限隔离、前向及 gate 参数梯度不变、既有普通二阶和混合 AD、真实 checkpoint 前向 AD。未重跑全量 test_core、CLI、训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy。宿主无关 spreadsheet warmup 与 Torch JIT 弃用警告不影响实际测试退出码。

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54/62/78-limb 整数进位与长除法、正常抵消筛选的 CUDA 舍入/候选比例、两个额外直接贡献的临时张量、设备同步、两次 token 扫描和 A/Z 重扫成本、默认容量及长序列显存/吞吐、真实工业数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 统一待验。EC-01 至 EC-250 原有效待验和 P0–P5 状态保留；不以 CPU 功能证据替代目标设备、真实数据或学习质量验收。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_normal_gate_feature_vjp_cancellation_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_normal_gate_feature_vjp_cancellation_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`


## EC-252 · Geometry EMA 私有均值内部竞争的门控梯度恢复

EC-252 修复 EC-251 已明确的私有 masked mean / Softmax 内部抵消遗漏：正常 dlogit 的舍入低位可能在 token 点积或竞争 key 的中心化归约中成为唯一有效残差，即使两个直接贡献均为零，旧选择器也不会恢复。真实 Geometry EMA 双组共享/独立 FP32、CPU BF16 模块中，A 分支 key0 在第二个有效 token 的旧零 VJP 恢复为 -255*2**-29（独立组反号）；对应单组 pointwise bias 梯度由 +2**-25 改为 -494*2**-29，方向纠正，共享组为两倍。保留原前向/JVP、EC-249 门控参数 VJP、普通解析高阶图、模型结构、配置、训练公式与权重 schema。

依据 DESIGN §3.3 / §8.3，原精确恢复仍计算 h_t=Σ_c g_tc(z_tc-a_tc)f_t**k、D_i=Σ_t h_t*m_it、P=Σ_j p_j、W=Σ_j p_j D_j，最终梯度 s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it。新增 `_gate_mean_cancellation_rows`：在 EC-250/251 范围及直接抵消选择之后，仅检查其余有限、存在有效活跃正常 dlogit 且 scale 非零、至少两个非零存储概率的 batch/group 行。利用恒等式 P*D_i-W=Σ_j p_j Σ_t h_t(m_it-m_jt)，以已舍入 dlogit 构造私有均值竞争尺度 |s|*p_i*P*Σ_t |dlogit_t|*range_j(m_jt)/count；range 仅取非零概率支持的 key，token 仅取有效位置。支持 key 完全共同的消息及单支持 key 不产生此竞争。分离二进制指数与尾数，有限宽差溢出时以 2*max(|lo|,|hi|) 作保守幅度，避免先行 FP32 产品溢出/下溢；以原 2**-18 风险阈值比较每支持 key 的有效有限输出最小幅度，弱 lane 选择整行。此包络仅为 detached 筛选，不参与恢复数值；选中行复用 EC-250 44/54/62/78-limb 整数银行、两次 token 扫描、128 token / 1024 key-token lane / 65536 通道乘积分块、带 sticky 余数长除法与一次 RN-even FP32 舍入。保持真实非有限存储源、活跃无效 token、零 scale 和其他原路径语义。筛选额外 gather/屏蔽极值归约按最多32行且以262144特征元素为目标分块（单行超出时仍处理完整行）；不构造新的持久缓存，不引入设备 FP64。包络是风险启发式而非严格全域误差界：可能保守多选，不保证任意正常范围抵消或极端高阶 AD，不恢复已舍入的上游、BF16/FTZ、跨 micro-batch 或优化器误差，亦不保证下游 BF16 bias 归约恢复所有低位。实际额外筛选成本、行候选率、同步、默认容量与长序列资源待目标设备实测，不宣称加速。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，无 CUDA。直接运行未改输入工程真实双组模块，独立/共享及 FP32/CPU BF16 均复现 key0 点式 bias 梯度方向错误（独立组 +2**-25，共享组 +2**-24）；生产修复后同输入分别为 -494*2**-29、-988*2**-29。新增两项专项同批通过（1.039s，退出0）；Geometry EMA 全类35项加真实两板三步 checkpoint forward AD 1项同批36项全部通过（14.732s，退出0，0失败/错误/跳过）。新增测试覆盖独立 Fraction/RN-even 位参考、token 抵消与非零 D_i 间竞争、宽于 FP32 的 key 差、微小概率与宽 scale、非单位存储概率质量、正负 scale、零 scale、非连续布局、单支持 key / 共同消息、无效/非有限隔离、旧 EC-251 选择器反事实、共享/独立真实 FP32/BF16 模块、前向和 gate 参数梯度不变；组合回归包含原普通高阶 AD 与真实 checkpoint 前向 AD。真实 FP32 修复也恢复 key1 bias 的 2**-20，CPU BF16 下该低位仍被正常的下游特征舍入抹去，不把它视为本轮已恢复。未重跑全量 test_core、CLI、训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy。宿主无关 spreadsheet runtime warmup 和 Torch JIT 弃用警告未影响实际功能测试退出码。

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备 frexp/ldexp 与指数筛选、44/54/62/78-limb 整数进位和长除法、私有 mean 风险包络的保守候选率与 common-mode 隔离、筛选分块/临时张量、设备同步、两次 token 扫描及 A/Z 重扫成本、默认容量及长序列显存/吞吐、真实工业数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 集中待验。EC-01 至 EC-251 原有效待验和 P0–P5 状态全部保留；CPU 功能证据不替代目标设备、真实数据或学习质量验收。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_private_mean_competition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_private_mean_competition_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-253 · Geometry EMA 门控特征 VJP 最终上溢边界的精确恢复

**已实测：** 原始实际双组 Geometry EMA 中，正常局部 h=2*(1-2**-46) 舍入为 2，scale=2**127 时出现错误 Inf；恢复后精确得到 FP32 最大有限值 0x7f7fffff（3.4028234663852886e38）。独立正负号、共享相反梯度抵消（NaN→0）、真正上溢（旧有限最大值→Inf）、私有均值单独路径及普通输入均有定向覆盖。新增两项专项测试最终均通过（1.103s）。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu 的 Geometry EMA 全类与真实 checkpoint forward AD 直接相关回归最终 38 项全部通过（15.757s，退出码0，无失败/错误/跳过）。初次回归的4个旧反事实子测试因新增恢复机制也修复了其故意构造的历史 NaN 而失败；仅在历史反事实分支禁用新增候选函数以隔离旧缺陷，保留原生产分支与原断言，复测通过。专项私有均值测试构造也经调整，以区分既有恢复与本轮新增路径。

**累计待验：** 未重跑全量 test_core、完整训练/CLI、非 EMA 完整 Observation/SpatialAttention/Hierarchy。目标 Windows/Python 3.11/CUDA、FTZ 与极端整数恢复设备一致性、BF16 极值在后续 dtype 转换或归约中的范围限制、正常容量候选率、显存/吞吐、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY 及默认容量性能继续累计待验。新增筛选为上溢风险候选而非全域误差保证，可能保守多选；不修复上游已经丢失的数值或下游 BF16 表示范围，不宣称整体学习质量或速度改善。

验证入口：`rgformer/_softmax_contraction.py`；`tests/observation_encoder.py`，新增两项专项 `test_gate_feature_vjp_final_upper_range`、`test_gate_feature_vjp_final_upper_range_real_geometry_ema`。

## EC-254 · Geometry EMA 门控特征 VJP 最终下溢边界的精确恢复

EC-254 修复 EC-253 未覆盖的最终下溢舍入断点：正常局部 dlogit 先舍入后再乘 gate scale、私有池化并加互补融合，即使最终 FP32 次正规值可表示，也可能误舍入为零或相邻次正规值。新增 `_gate_feature_lower_range_rows`，在既有有限源、活跃正常 dlogit、非零 scale 及无活跃 padding 约束内，对最终绝对幅值低于 2**-125（含零、次正规及首个正常 binade）的有效 lane 检查实际直接池化依赖（活跃 token 与非零 q）或私有均值竞争依赖（非零 p 支持至少两个 key 且活跃正常 token 的支持消息端点不同）。用存储整数位比较端点，避免差值运算的额外下溢，正负零视为相同；筛选按最多32行、目标262144特征元素分块，单行超预算仍处理完整行。复用 EC-250 的 44/54/62/78-limb 原存储因子整数恢复、两遍 token 扫描、带 sticky 余数长除法和最终一次 RN-even FP32 舍入。保留 EC-250–253 原有选择、前向、JVP、EC-249 参数 VJP、普通解析高阶图、模型结构、训练公式、配置及权重 schema。

**已实测：** 原始真实双组 Geometry EMA FP32 模块取最小次正规 scale=2**-149，正常局部 h=1.5-2**-32 / 2.5+2**-32 分别舍入为 1.5/2.5；两条目标特征梯度均误舍入为 2*2**-149，新版分别恢复为 1*2**-149 与 3*2**-149，输入和独立点式 bias 梯度均恢复。共享组保持真实参数归约。独立 Fraction/RN-even 位参考覆盖零到最小次正规、正负、精确 ties-to-even、私有均值单独路径、非连续布局、padding、零 scale、普通范围、真实非有限及活跃无效源隔离，真实双组共享/独立模块的 mean-only 梯度由 ±2 个单位恢复为 ±1 个单位（共享参数归约为两倍）。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、OMP/MKL/OpenBLAS=2、CUDA 不可用。新增2项专项同批通过（1.401s）；初次40项组合回归的5个失败均为 EC-252 历史反事实：新增筛选也恢复了其故意保留的旧零梯度。仅在模拟旧版时禁用新增筛选，原生产分支和原断言保持；最终 Geometry EMA 全类加真实两板三步 checkpoint forward AD 同批40项全部通过（17.354s，退出码0，0失败/错误/跳过）。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响 unittest 实际结果。

**累计待验：** 本轮筛选是绝对范围风险启发式而非全域误差界；可能保守多选，尤其是数学上恰好为零的竞争 lane。增加普通反向低幅值归约及候选分块筛选、私有均值支持极值比较；实际候选率、同步、峰值显存和吞吐需目标设备实测，不宣称加速。不恢复上游已舍入因子、设备 FTZ 已失位或下游 BF16/低精度转换及梯度归约造成的表示损失，不承诺极端高阶 AD、torch.func/vmap 或跨 micro-batch/优化器累积恢复。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、整数进位长除法设备一致性、默认容量及长序列资源、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY、完整 P5 继续累计待验。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-253 原有效待验、历史证据和 P0–P5 状态全部保留。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_lower_range`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_lower_range_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`


## EC-255 · Geometry EMA 无竞争私有均值的精确 VJP 快路径

本轮只优化严格无竞争均值的已选中行；一般多支持均值保留原路径，普通候选筛选仍可能保守多选，新增支持检测与索引也有成本。CPU 小行局部计时不得外推默认容量、CUDA 或完整训练。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、整数舍入设备一致性、稀疏支持实际出现频率、同步/索引/峰值显存/吞吐及默认容量和长序列需实测；上游已失位、下游 BF16 转换、极端高阶 AD 与跨 micro-batch/优化器累积原边界不变。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy。真实数据库学习、正常 EOS、TensorBoard、第三方 PLY、完整 P5 与 EC-01 至 EC-254 现行有效待验继续累计，不要求逐轮分散验证。

- 已实施：严格无竞争均值分支不计算 D/P/W/mean bank 或 count 长除法，按 q 支持精确重建直接梯度；未改变候选选择与实际梯度公式。
- CPU 实测：新增独立精确参考通过，直接相关41项通过。目标设备需重点复核 signed zero/次正规 q 及第二个次正规 p 的路径判定，非连续/跨块输入、真实共享与独立组、checkpoint及原竞争均值；同时测实际稀疏率、峰值显存和端到端性能。
- 入口：`tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_structurally_absent_mean` 与 `TestGeometryEMA` 全类；真实两板三步 checkpoint forward AD 同 EC-254。

## EC-256 · Geometry EMA 稀疏竞争私有均值的精确 VJP 分区恢复

本轮仅优化已选中有限源行的严格零 p 项，不丢弃任何非零概率，不引入近似阈值；普通候选风险启发式、源因子已失位、下游 BF16 转换、极端高阶 AD 和跨 micro-batch/优化器累积的原限制不变。新增支持索引与 gather/scatter 有开销，密集支持行不减少整数运算，CPU 小行局部测量不得外推 GPU 或训练吞吐。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规支持、整数进位/舍入/长除法设备一致性、实际稀疏率、索引与设备同步、峰值显存/吞吐及默认容量/长序列资源集中待验。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及 EC-01 至 EC-255 原有效待验全部保留。

实际 CPU 证据见 CONSTRUCTION_REPORT.md。目标设备重点核对稀疏/全支持、第二个次正规 p、零 p 的 q 支持分区、跨块原索引、两遍 token bank 复用及全支持成本。

集中验证入口：`tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_competing_mean`；`TestGeometryEMA` 全类及真实两板三步 checkpoint forward AD（同 EC-255）。

## EC-257 · Geometry EMA 竞争私有均值的精确商余复用

本轮只改变已选择有限源行的精确整数恢复实现，不改变候选覆盖或恢复此前已丢失的上游/下游精度。商余复用新增每竞争行一次读取真实存储 count 指数的 `.item()` 设备同步、每支持 key 一个余数标志及最终有符号 floor 的借位处理；短 token 行未必降低总开销，不能由 CPU 局部计时推断 GPU 或完整训练收益。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、整数除法、进位/借位、最终 RN-even/负零与共享除法入口设备一致性、实际候选率、同步、峰值显存/吞吐、默认容量/长序列继续累计待验。未重跑全量 test_core、完整 CLI/训练引擎和非 EMA 完整 Observation/SpatialAttention/Hierarchy；真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及 EC-01 至 EC-256 原有效待验全部保留。

实际 CPU 证据见 CONSTRUCTION_REPORT.md。目标设备集中核对存储 count 的不同指数、非二进制 count、正负分数余数与跨零借位、精确/非精确中点、真实模块共享/独立组与 checkpoint、原共享除法入口；记录候选行比例、设备同步和密集/稀疏支持下的真实资源成本，不用合成超大 count 替代实际长序列验证。

集中验证入口：`tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_mean_quotient_reuse`；`TestGeometryEMA` 全类及真实两板三步 checkpoint forward AD（同 EC-256）。

## EC-258 · Geometry EMA 门控仿射中间上溢后的有限抵消梯度恢复

本轮只修复有限正常局部 VJP 的仿射乘积上溢导致相对抵消漏选的缺口；风险阈值仍为启发式，不是全域正确舍入保证。新增 token 级上溢标识、候选行索引及候选分块指数/尾数比较；普通训练额外开销、极端候选率、设备同步、峰值显存与吞吐未经实测。目标 Windows/Python3.11/CUDA FP32/BF16、次正规概率/FTZ、指数比较和原整数恢复设备一致性、默认容量/长序列、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。不恢复已失位的上游存储因子或下游 BF16/梯度累积精度，不宣称极端高阶 AD、torch.func/vmap、性能或学习质量已验收。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-257 的全部原有效待验和 P0–P5 状态保留。

目标设备重点核对正常 dlogit、有限正负 scale 的乘积 Inf 后概率缩小和有限抵消；q 存储最小次正规、正负零、阈值边界、padding、真实非有限源、共享/独立组及原 EC-257 商余恢复；对实际默认容量统计普通筛选开销、候选行比例和新增索引同步。合成极端梯度不代表真实训练发生率。

实际 CPU 证据见 CONSTRUCTION_REPORT.md。集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_wide_affine_cancellation`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_wide_affine_cancellation_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-259 · Geometry EMA 竞争私有均值的精确公共项消除

本轮只优化已选中有限源行的严格数学零均值，不扩大候选恢复范围，不丢弃任何非零 p/q 或使用近似阈值。公共消息扫描每块可能引起 CUDA 同步；非公共消息有额外的首个差异比较，D 相等判断也增加一次整数比较/同步。密集真实竞争行未减少原数学计算；消息不公共但 D 相等时仍需原第一遍 D 收缩。仅记录实际生产调用次数变化，不宣称 CPU/GPU 吞吐或端到端加速；真实共同消息/等 D 出现率、同步、峰值显存、吞吐、默认容量及长序列资源待实测。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、整数位比较、规范化有符号 D 银行及 RN-even 设备一致性、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 的原限制不变。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-258 全部原有效待验、历史证据及 P0–P5 状态保留。

实际 CPU 功能证据见 CONSTRUCTION_REPORT.md。目标设备集中核对公共消息正负零、非零次正规支持、非单位概率质量、有效 token/非支持 key 隔离、跨块差异、不同消息的规范化 D 精确相等、真实极小竞争残差、共享/独立组及 checkpoint；记录预检同步、真实公共行比例及端到端资源。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_common_mean_recovery`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_common_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-260 · Geometry EMA 精确恢复的零门控 token 分区

本轮为已选中有限源精确恢复的资源整改，不修复候选覆盖之外的精度问题，也不使用近似稀疏化。原有效 token 仍全部写回完整梯度，竞争均值仍须按全有效 count 和精确余数计算。稀疏路径新增索引分区、整数零判定和少量 gather；可能引起目标 CUDA 同步，密集候选行不一定减少总耗时，未实测端到端加速、实际稀疏率、设备峰值显存或训练吞吐。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、零银行与原索引/RN-even 一致性、默认容量/长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎和非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-259 全部原有效待验、历史证据及 P0–P5 状态保留。

目标设备集中核对结构零和正负零、精确整数零、低于 FP32 的非零 h、尾部斜率零、稀疏/密集活跃 token 与共享/独立组、全有效 count、mean/fusion 梯度在零 h token 的传播和 padding；记录新增分区同步、实际稀疏率及资源。实际 CPU 证据见 CONSTRUCTION_REPORT.md。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_exact_zero_token_partition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_tokens_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-261 · Geometry EMA 早期双池化特征 VJP 的精确均值商余复用

本轮仅改变早期已选中有限源精确恢复的计算资源，不扩大候选范围或保证全域正确舍入。全 key 概率矩仍须完整计算；紧凑索引、key 支持归约、逐 lane 整数移位、scatter_add 和 floor 借位新增开销，只有一个候选 token 的 key 未必更快；额外非零索引可能引起 CUDA 同步。记录长除法处理量的减少，不宣称整网加速、实际候选率、显存或吞吐收益。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、跨设备整数索引/进位/长除法/最终 RN-even、混合存储 count、稀疏和密集候选资源、默认容量/长序列、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-260 全部原有效待验、历史证据及 P0–P5 状态保留。

目标设备集中核对同 key 跨 token 商余复用、跨 row 不同 count 指数、带 scale 与 fusion 的整数对齐、真正上溢、带符号次正规与零、候选身份及 padding、共享/独立组和 checkpoint；记录真实候选率、同步、显存和吞吐。实际 CPU 证据见 CONSTRUCTION_REPORT.md。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_quotient_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-262 · Geometry EMA 早期双池化 VJP 的非零概率支持与有界精确点积复用

本轮只改变已选中有限源的精确恢复资源；不扩大候选、不保证全域正确舍入。新增存储支持索引可能导致 CUDA 同步，稀疏 gather 与密集路径的实际成本仍须实测；宽行仍重算非零支持的 D。所记录的是精确 D 的 key 处理量减少，不等于整网加速、真实候选率、显存或吞吐改善。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规概率、支持索引、跨块进位及最终 RN-even、密集/稀疏/宽行资源、默认容量与长序列、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎与非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-261 原有效待验、历史证据及 P0–P5 状态保留。

目标设备集中核对非零存储支持、正负零/次正规、单块复用/宽行空块、完整 P/W、两种精确消费者、未选中梯度与有效 count；记录实际同步、稀疏率、显存和吞吐。实际 CPU 证据见 CONSTRUCTION_REPORT.md。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_supported_key_bank`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_bank_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`


## EC-263 · Geometry EMA 早期双池化特征 VJP 的严格零均值分区与直接联合舍入

本轮只整改已选中有限源的严格零均值计算资源，不扩大候选或保证全域正确舍入。仍计算 EC-262 的完整 P/W 和非零支持 D；新增精确零判断、紧凑索引及混合 lane gather 可能引起 CUDA 同步，真实密集竞争行未必更快。所记录的是实际长除法 key 数减少，不等于设备吞吐、峰值显存或整网性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、零与非零均值混合/跨块索引、原生单位及商余的 RN-even（含负舍入零、真实上/下溢）、默认容量、长序列与实际候选/零均值率及资源，真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 均继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-262 全部原有效待验、历史证据及 P0–P5 状态保留。

集中核对同一块严格零/非零均值、零概率与零 scale、canonical residual 零判定、最小次正规贡献、直接/fusion 原单位及非零均值商余分区、原索引与 padding；记录实际资源。CPU 证据见 CONSTRUCTION_REPORT.md。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_exact_zero_mean_partition`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_zero_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_quotient_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-264 · Geometry EMA 早期双池化 VJP 的严格零竞争行短路

- 本轮只对已选中有限源的严格结构零竞争做资源整改，不扩大恢复候选或承诺全域正确舍入；不同消息但精确 D 相同仍由原整数路径处理。新增有限 tile 的存储比较、支持索引和紧凑行分区可能引起 CUDA 同步，真实竞争行增加预检，长公共消息行可能扫描全部支持；所记录的 D lane 减少不是设备耗时、峰值显存或整网吞吐保证。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、跨 key/token tile、混合行映射、原 RN-even（含负舍入零及真上/下溢）、实际候选与公共消息比例、默认容量及长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-263 全部原有效待验、历史证据及 P0–P5 状态保留。
- 目标设备重点执行 `tests.observation_encoder.TestGeometryEMA.test_cross_pool_structural_zero_competition`、`tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_supported_key_bank`、`tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_bank_real_geometry_ema`，及 Geometry EMA 全类/整网 P1–P5 统一验证；保留原 `test_core` 与 README §7 入口。实际 CPU 56 项已通过，不要求本轮用户单独运行。

## EC-265 · Geometry EMA 后期门控特征 VJP 的严格零均值 key 分区

本轮只对已选中有限源的严格零均值 key 做资源整改，不扩大恢复候选或承诺全域正确舍入。完整 D/P/W 仍须按原概率支持计算；新增规范化残差判定、紧凑索引和混合 key 分区可能增加目标 CUDA 同步与密集竞争行开销，保留的宽商余 key 数减少不等于实际峰值显存、吞吐或整网性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、跨 key/token 块映射、非零商余与直接原单位 RN-even（含负舍入零及真正上/下溢）、实际混合零均值率、默认容量及长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-264 全部原有效待验、历史证据及 P0–P5 状态保留。

目标设备集中核对混合零/非零精确均值、跨1024-key和128-token块、次正规存储因子、真正非零但最终舍入零、负舍入零、联合 direct/fusion 真抵消、全部有效 count、原 key/token 身份和 padding；记录真实候选比例、零均值率、索引同步、峰值显存及实际吞吐。实际 CPU 功能证据见 CONSTRUCTION_REPORT.md；不要求用户本轮单独验证。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_exact_zero_mean_key_partition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_zero_mean_keys_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_competing_mean`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-266 · Geometry EMA 后期门控特征 VJP 非零均值 key 的严格 q 支持分区

本轮只对已选中有限源的非零均值 key 严格零 q 直接项做资源整改，不扩大恢复候选或承诺全域正确舍入。全部私有均值与 fusion 仍计算；混合块新增索引分区及舍入调用，可能增加 CUDA 同步及密集块成本。直接乘积 lane 数减少不等于端到端加速、峰值显存或吞吐改善；目标设备实际收益须实测。Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、混合支持索引及跨块 RN-even（含负舍入零及真正上/下溢）、实际候选/稀疏率、默认容量与长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-265 全部原有效待验、历史证据及 P0–P5 状态保留。

目标设备集中核对非零均值与 q 支持的独立性、正负零和存储次正规 q、全支持/全无支持/混合块、跨1024-key与128-token块的 floor/余数和原始 key/token 映射、非零 h 与零 h、零均值 key、完整 count、联合舍入和 padding；记录分区同步、候选/稀疏率、峰值显存及实际吞吐。实际 CPU 功能证据见 CONSTRUCTION_REPORT.md；不要求用户本轮单独验证。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_nonzero_mean_direct_support`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_direct_support_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-267 · 零上游有效 token 的私有均值复用

依据 DESIGN §3.3、§8.3，针对 `_gate_feature_row_values` 的精确恢复路径，按 FP32 存储位识别上游向量严格为零的有效 token（含正负零，不把次正规数误判为零）。复用已有 gate 活跃判定，只对其余有效 token 分块检查；零上游 token 不进入逐 token 的直接项、融合项和宽整数联合舍入，非零私有均值按 key 从原有精确商及余数一次舍入后分块写回。保留全体有效 token 的计数、真实非局部梯度、原始索引、非零上游的完整联合舍入、次正规数及负舍入零；不改变候选筛选、模型结构、训练公式、padding、正常及高阶 AD 路径。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu：真实双组 Geometry EMA 中，256 个有效 token、1 个非零上游 token、4 个 key/组，宽整数商余舍入 lane 每组 512→4，融合乘积 lane 每组 1024→4，精确均值除法仍为 2 次/组。共享/独立参数 × FP32/CPU BF16 四种组合，实际输出及输入、pointwise bias、gate scale/bias 梯度的字节哈希均与 EC-266 一致。新增两项测试通过；Geometry EMA 全部测试及真实样本 checkpoint forward AD 回归共 62 项通过（17.503 s）。首轮唯一失败是 EC-259 的旧分块次数断言：修正为新分块及实际活跃 token 工作量断言，独立数值参考和原有均值除法断言不变。

以上为真实构造样本的计算工作量及 CPU 正确性证据，不等同于端到端加速、峰值显存或 CUDA 性能保证。稠密上游场景额外索引检查成本、目标 CUDA/BF16 实测、真实学习数据与 P0–P5 验收继续累计待验；本轮未重跑全量 test_core，不将旧版本历史结果当成本轮结果。

统一验证：目标设备运行 `TestGeometryEMA`（含 `test_gate_feature_vjp_quiet_token_mean_broadcast`、`test_gate_feature_vjp_quiet_tokens_real_geometry_ema`）及真实样本 checkpoint forward AD；复核共享/独立参数、FP32/BF16、跨块、次正规数、负零、padding 和非局部梯度。按真实上游稀疏度比较端到端耗时、显存峰值及稠密路径开销，结合原 P0–P5 完成最终验收。


## EC-268 · Geometry EMA 早期双池化特征 VJP 的严格零局部项均值复用

依据 DESIGN §3.3 / §8.3，针对 `_cross_pool_feature_values` 已选中有限源 lane 的 `G_it=s*p_i*(P*D_i-W)/count+s*q_i*g_t+c_t*f_it`（无 scale/fusion 时沿原契约），按 FP32 存储位分别证明直接项与融合项严格为零，含正负零、零 q、零 scale、零融合系数或零融合上游；任何非零次正规因子仍参与原联合整数路径。仅对两个局部项同时严格为零的已选中 lane，将非零私有均值按原 signed floor、count 指数和 sticky 余数一次 RN-even 舍入，以 key slot 为身份惰性缓存 FP32 值及 readiness 位，跨 token tile 复用；严格零均值直接写正零。其余 lane 紧凑收集真实因子，继续使用未舍入商余与局部乘积的原联合舍入，即使两个非零局部项数学抵消也不提前截断。保持完整 P/W、有效 count、原索引与未选中位模式、1024-lane 及既有 token 分块、前向/JVP、解析高阶 AD、后期恢复、参数 VJP、模型结构、配置及权重 schema 不变。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu（CUDA 不可用），Geometry EMA 全部测试及真实样本 checkpoint forward AD 同批 64 项全部通过（22.639s，退出码0，0失败/错误/跳过）。真实双组零深度 Geometry EMA，132 个有效 token（另有两个 padding 与全空 batch），每组 4 key，仅 1 个 token 有非零上游，gate scale=2**-120。对输入 v4.1.267 原 `_cross_pool_feature_values` 与新版做真实模块差分：早期无 fusion 和带 scale/fusion 两次恢复各选中 1048 lane，每次非零均值宽整数舍入 lane 524→4，局部乘积 lane 分别 1048→0 与 2096→0，精确均值长除法处理量保持 4 key/次。独立/共享参数 × FP32/CPU BF16 四例前向、输入、pointwise bias、gate scale/bias 梯度的合并存储字节 SHA256 逐例一致。

本轮只对已选中有限源的严格零局部项做精确恢复资源整改，不扩大候选或承诺全域正确舍入。额外存储位检查、非零索引、unique 与缓存 scatter 可能引起 CUDA 同步，密集 lane 未必降低成本；记录的宽整数工作量减少不等于实际显存、端到端耗时或吞吐改善。上游已失位、下游 BF16/梯度累积、极端高阶 AD/torch.func/vmap 原限制保持。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际候选/零局部项比例、跨 tile 设备一致性、默认容量及长序列资源、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY 与完整 P5 继续累计待验；未重跑全量 test_core 或完整 CLI/训练引擎，原 EC-01 至 EC-267 的有效待验不取消。

目标设备重点核对存储零因子/次正规、严格零均值与负舍入零、跨1024-key及 token tile 的 key slot/readiness、未选中 lane、融合与直接项非零抵消、完整 count、共享/独立组及 checkpoint；统计真实候选与 mean-only 比例、同步、峰值显存与端到端耗时。无需本轮用户分散验证。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_only_lane_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_only_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-269 · Geometry EMA 早期双池化 VJP 的紧凑概率支持矩与残差

依据 DESIGN §3.3 / §8.3，自主选择 EC-262/264 后仍存在的零概率 key 宽整数乘法与舍入冗余。对已选中有限源行，D_i=Σ_t g_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i，私有 logit VJP 为 p_i*(P*D_i-W)，特征 VJP 为该项经原 count/scale 归约后与独立 direct/fusion 联合舍入。本轮在 `_cross_pool_residual_blocks` 将 FP32 存储非零 p 支持（含次正规数）贯穿 D、W 和 P*D-W 两遍精确计算；稀疏块保留排序后的原始扁平 key 索引，按原 row 身份对有界整数概率质量/加权矩累加，不再为零 p 补齐宽 D 或残差银行，空支持块不创建宽整数银行。密集块保持原归约路径；单块复用原 D，宽行仍为两遍流式计算，最多1024 key lane。`_cross_pool_logit_values` 只对支持 key 舍入，零 p 写精确正零；`_cross_pool_feature_values` 按原 key 索引映射到紧凑残差，零 p 仍按原 q/scale/fusion 计算独立局部贡献。保留完整 P/W、有效 count、严格零均值/零局部项复用、RN-even 商余联合舍入、原候选及未选中位模式、padding、真实非有限隔离、前向/JVP、解析高阶 AD、后期恢复及参数 VJP；网络结构、配置、训练公式和权重 schema 不变。

实际双组零深度 Geometry EMA，132 个有效 token（另有两个 padding 与全空 batch），每组4 key，其中两个非零概率支持，单一非零上游 token，gate scale=2**-120。在输入 EC-268 和本版真实模块差分中，两次有竞争的早期恢复各自的 p*D 及 P*D 宽整数乘积 lane 均由8降至4；另一严格零竞争恢复保持零工作量。独立/共享参数 × FP32/CPU BF16 四例的实际前向、输入、pointwise bias、gate scale/bias 梯度合并存储字节 SHA256 新旧逐例一致。新增两个功能测试通过（1.586s），独立 Fraction/RN-even 位参考覆盖11/2053 key、混合密集/稀疏多行、空支持中间块、跨1024 key块、非连续布局、非单位概率质量、非零次正规 p/q、正负零、未选中 lane、零 p 独立 direct/fusion 与不同 count/scale；真实模块测试保留实际弱参数梯度与 padding。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。Geometry EMA 全部测试及人工联调库真实样本 checkpoint forward AD 同批66项全部通过（19.104s，退出码0，0失败/错误/跳过）。

本轮只对原已选中有限源概率竞争计算做资源整改，不扩大恢复候选或承诺全域正确舍入。稀疏块新增按行整数 scatter_add、紧凑索引及 searchsorted 映射，目标 CUDA 上的同步、整数归约竞争、确定性模式兼容、实际峰值显存及端到端吞吐须实测；乘法 lane 减少不等于实测加速。真实密集块、原候选比例与稀疏率影响收益。上游已失位、下游 BF16/梯度累积、极端高阶 AD/torch.func/vmap 原限制保持。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、跨块原索引、独立 direct/fusion 与 RN-even、默认容量及长序列资源、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY 与完整 P5 继续累计待验；未重跑全量 test_core 或完整 CLI/训练引擎，EC-01 至 EC-268 全部原有效待验不取消。

目标设备重点核对稀疏多行原 key/row 映射、空支持块、密集与稀疏交错块、次正规支持及精确整数 scatter_add 在实际确定性设置下的行为；核对零 p 时独立 direct/fusion 与未选中位模式。结合真实稀疏率、同步、峰值显存及端到端耗时完成原 P0–P5 统一验收，不要求本轮用户单独验证。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_compact_moment_and_residual_support`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_compact_support_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`


## EC-270 · 大规模 CPU 空间均衡采样的无损双字排序

本轮自主采用 262144 点内部阈值及 uint32 rank 上限作为性能策略，非采样/数据容量限制。新路径仍需两个全长 uint64 键、临时 FP32 有序字及 NumPy 排序工作区；未测峰值 RSS，不能将显式 Torch gather 减少等同于峰值内存下降。实际 Windows/Python3.11/目标 NumPy、CPU denormal 模式、重复率/点分布/选中 run 长度、宽 rank 回退、多 worker 缓存冷/热、CPU 数据等待、GPU 训练端到端及默认容量资源必须统一实测；人工点云耗时不等于实机训练吞吐或学习收益。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-269 的所有有效待验与历史证据继续保留。

- 统一执行 `python -m unittest -v tests.foundation_data`；目标 Windows spawn 和真实 loader 以实际配置重复测试，核对原始 indices、points FP32 位模式与 bool mask。
- 以真实原始点云及默认输入容量比较阈值上下、UINT32 边界、密集/宽稀疏网格、混合进制溢出、次正规数、整扫与已选 run、重复/正负零；记录真实单 worker/多 worker CPU 时间、峰值 RSS、数据等待及端到端吞吐。不得据此修改抽样规则或默认网络容量。


## EC-271 · 大规模 CPU 空间均衡采样的有界网格 run 代表点计算

依据 DESIGN §2.1/§2.3、§8.2，接续 EC-95/108/113/270，针对排序后的代表点阶段仍展开全长排序网格、中心、距离及组索引的实际资源问题。`rgformer/data.py` 对至少262144个待计算CPU 点，按完整有序占用网格 run 组织至多65536点的普通工作块，保留原 `_grid_representatives`及共享近距准入带；run 边界按精确 int64 混合进制 rank 或宽范围三轴整数键分块查找（带一记录重叠），不再建立全长排序网格副本。各网格中心只构造一次并按本块 group 映射；非连续已选 run 按原 order位置紧凑读取。超预算单格依次流式求全格 FP32 最小平方距离与首个稳定位置、近候选数量和全格最大位移的二进制尺度、同尺度两字距离比较；跨块重复点按上一条有序记录去重候选，精确同键仍取最早位置。全扫描、密集占用先选网格及普通选中 run 共用上述生产路径。保留 EC-270 无损排序、真实源索引/重复记录、随机抽格与补点的完整总体及独立 torch.Generator、mask/padding、非有限错误检查和小输入/CUDA 原路径；不修改结构、训练公式、配置、权重 schema、依赖或技术规范。

本轮自主采用262144点启用阈值、65536点普通块及巨格扫描块，均为内部资源策略而非点数/网格/模型容量限制；宽键边界扫描至多块长+1记录，run 元数据仍随占用网格数增长。排序、原始 XYZ/grid/rank、索引、randperm 补点及已选 run 的原位置仍可能为 O(N)，不能将代表点工作块视为整个采样器的固定内存上限。超大单格需两遍、存在多个近候选时三遍重读，实际稠密近候选/不同分布、CPU线程、目标 Windows/Python3.11/NumPy/PyTorch、CPU denormal/FTZ、真实 loader 冷热缓存/多worker RSS、数据等待及端到端吞吐仍统一待验。CPU人工算例不是实机训练加速或学习质量保证；未重跑全量 test_core、真实整网CLI/训练、CUDA/BF16、TensorBoard、第三方PLY或真实数据P5。EC-01至EC-270所有有效待验及既有历史证据保留。

统一验证入口：

- `tests.foundation_data.TestSampling.test_cpu_bounded_grid_runs_preserve_draws`
- `tests.foundation_data.TestSampling.test_cpu_large_grid_refinement_spans_blocks`
- `tests.foundation_data.TestSampling.test_cpu_bounded_representatives_default_policy`
- `python -m unittest -v tests.foundation_data`

目标设备核对超过阈值的完整/间隔 run、宽键回退、原位模式、跨块重复/近距反序、单格全局尺度及原随机补点，记录真实分布、worker、CPU时间、RSS和端到端训练吞吐；不要求本轮用户单独验证。

## EC-272 · 大规模 CPU 空间均衡采样的有界网格构建与隐式源索引

依据 DESIGN §2.1/§2.3、§8.2，接续 EC-270/271，解决原始大扫描进入采样时全真 mask、全长 nonzero 源索引、XYZ 高级索引副本及全长 FP32 网格临时缓冲的资源冗余。`rgformer/data.py` 对至少262144个有效 CPU 点，按65536点构建最终 int64 网格，保持原 FP32 multiply/divide/floor 顺序和 int64 有效范围，直接写入最终网格；任一块非有限坐标/网格键优先于先前块的有限越界错误，不转换非法键、不发布部分网格。对同阈值无显式 mask 的 CPU 原始扫描使用隐式源身份，连续 FP32 输入直接读取原存储，非连续/负视图保持原 gather 的连续数值布局；仅最终选择映射源索引，显式 mask 仍逐真实有效记录映射。保留原稳定排序、网格代表点、随机抽格/补点总体、独立 generator、真实源索引、重复点、padding 及小输入/CUDA 原计算。不修改模型结构、训练公式、配置、权重 schema、依赖或正式规范。

本轮自主选择262144点启用阈值和65536点构建块，均为内部资源策略而非数据/容量限制。显式 mask 仍需有效索引与紧凑 XYZ，非连续或特殊视图可能需要连续副本；整数网格、rank、排序、原始点、补点总体及其他必要状态仍随 N 增长，非全采样器固定内存。目标 Windows/Python3.11/PyTorch、CPU denormal/FTZ、实际点云分布/worker线程/冷热点缓存、多worker RSS、数据等待及端到端 P5 仍统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-271 全部有效待验及历史证据保留。

统一验证入口：

- `tests.foundation_data.TestSampling.test_cpu_bounded_grid_build_exact_keys_and_error_precedence`
- `tests.foundation_data.TestSampling.test_cpu_grid_preparation_preserves_source_mapping_and_draws`
- `tests.foundation_data.TestSampling.test_cpu_grid_preparation_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备核对 FP32 边界、非有限/越界优先级、真实无 mask 与显式 mask 源索引、实际大扫描 RSS 和供数；不要求用户本轮单独验证。

## EC-273 · 大规模 CPU 空间均衡采样的隐式剩余总体与精确随机补点

依据 DESIGN §2.3、§8.2，接续 EC-270–272，解决大扫描代表点不足时仍构造全长 bool mask、arange、nonzero/gather 剩余点索引及长期保留已失去用途的几何银行的问题。`rgformer/data.py` 在有效 CPU 点数至少262144且输出容量不超过有效点数四分之一、网格代表点不足时，利用按稳定网格 run 顺序递增的代表点位置 r_i 构造非递减边界 r_i-i。对原 torch.randperm(N-G) 的每个补点序号 j，通过右侧 searchsorted 求其前方被排除的代表点数，以 j+upper_bound(r_i-i,j) 精确映射回原稳定排序位置；相邻代表点形成重复边界，右侧搜索保证正确越过全部排除点。仅映射实际抽中的前缀，返回紧凑独立存储，在 randperm 前释放不再使用的 grid、rank 和紧凑 XYZ 引用。仍使用原设备、dtype、排列长度和局部 torch.Generator，保留重复记录、完整剩余候选总体、同 seed 抽中身份、最终稳定输出顺序、真实源索引、mask/padding、错误检查和 RNG 隔离；小输入、CUDA、较密输出及其他采样分支保持原路径。不修改模型结构、训练公式、配置、权重 schema、依赖或正式规范。

本轮自主复用262144点启用阈值，并选用 capacity≤N//4 的低输出密度策略，均为内部资源策略而非容量限制。实际仍需完整原 randperm(N-G)、排序、原始点及必要的源身份，因此采样器总体内存仍随 N 增长；搜索边界与补点映射额外工作量随实际 G 及补点数增长，不改变随机实现。单次人工扫描的全进程 RSS 不是补点核独占资源，单次耗时更慢，未进行统计重复，不能据此宣称整网吞吐改善。目标 Windows/Python3.11/PyTorch、CPU denormal/FTZ、不同 N/G/容量比例、实际重复率及点分布、真实 loader 冷热缓存与多worker RSS、数据等待、端到端 P5 继续统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-272 全部原有效待验及历史证据保留。

统一验证入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_exact_complement`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_sampling_and_policy`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对实际补点总体与局部 generator 状态、连续代表点及原身份映射、容量阈值上下、不同重复率、完整随机排列峰值与实际 worker 供数。保留原完整 P0–P5 入口；不要求本轮用户单独验证。

## EC-274 · 大规模 CPU 稀疏网格的精确整数占用预选择与局部代表点计算

依据 DESIGN §2.3、§8.2，接续 EC-113、EC-270–273，解决大规模稀疏观察网格因密集占用表超预算而回退到全扫描 XYZ 排序的问题。`rgformer/data.py` 在 CPU 有效点数至少262144、精确非负 int64 混合进制 rank 可用、密集占用表不适用且 capacity≤N//4 时，先按 rank 稳定整数排序，分块获取完整占用 run 的边界，使用同一局部 torch.Generator 和原 randperm(G) 抽取升序网格序号。若入选完整 run 的总点数≤N//4，只紧凑读取这些原始记录并使用共享代表点内核；每个 run 内保留源身份顺序，全部入选 run 为单点时直接返回网格顺序的源索引，无需 XYZ 排序或距离计算。原密集占用分支复用同一代表点入口，保留既有排序和距离精化。若 rank 不可编码、占用数不足或等于容量、入选记录过密、小输入、较密输出、CUDA 等条件不满足，则保留原完整排序/补点路径；试抽仅使用局部生成器，不污染其他随机源。保持完整候选总体、同 seed 的原网格抽取身份、稳定 XYZ/源索引并列、重复记录、mask/padding、FP32 距离精化和最终顺序。不改变网络结构、训练公式、正式配置、依赖、数据契约或权重 schema。

本轮自主选择262144点阈值、capacity≤N//4 及入选记录数≤N//4 策略，均是内部性能策略而非点数、网格或模型容量限制。稀疏预选仍需 O(N) rank 排列、原始 XYZ/grid/rank、O(G) run 边界及完整 randperm(G)，不是固定内存；没有测量峰值 RSS，不能将局部 XYZ 排序规模减少直接视为总内存下降。稀疏但占用很少、入选长 run 或接近阈值时，失败的 rank-only 试选可能增加开销；宽到不能编码 int64 的三轴网格继续沿原排序，默认密集路径未改变。目标 Windows/Python3.11/PyTorch/NumPy、CPU 次正规/FTZ、实际稀疏分布、阈值上下与回退比例、真实多worker 冷热缓存、峰值 RSS、数据等待及端到端 P5 仍须统一实测。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-273 全部原有效待验及历史证据保留。

统一验证入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_selected_runs_and_source_ties`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_singletons_and_fallbacks`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对完整 run、稳定源身份、宽 rank、最后一组、单点入选、阈值与偏斜回退、相同种子输出及实际资源；不要求本轮用户单独验证。

## EC-275 · 大规模 CPU 已选网格的有界最近点候选预筛选

依据 DESIGN §2.3、§8.2，接续 EC-270–274，解决大规模 CPU 超容量抽格后仍对选中完整网格内所有远距离记录进行 XYZ 稳定排序的资源冗余。`rgformer/data.py` 在密集或稀疏整数 rank 占用预选成功后、入选记录不少于262144且选中网格数不超过入选记录数四分之一时，按65536条记录分块两遍计算：先对每个完整选中网格求原 FP32 平方距离全局最小值并检查非有限距离，再使用原 `_grid_distance_cutoff` 收集全部近最小候选，保留源顺序、重复记录及每格候选长度。密集 rank 采用有界直接槽映射，宽稀疏 rank 使用精确 int64 searchsorted。只有候选总数不超过入选记录数四分之一才继续紧凑稳定 rank/XYZ 排序及原代表点内核；候选过密则回退到完整入选 run 排序。筛选不替代精确比较，不改变并列规则，不独立选择块内赢家，不丢弃近候选或重复点身份，不改变原 randperm、完整候选网格总体、最终顺序、真实源索引、mask/padding、补点或 CUDA 路径。正式结构、容量、配置、数据契约、训练公式、依赖及权重 schema 不变。

本轮自主选择262144条入选记录启用阈值、65536记录扫描块及四分之一候选预算，均为内部性能策略而非数据、网格或模型容量限制。完整入选记录及原 grid/rank/XYZ、随机抽格、必要排序与候选索引仍可能随输入增长；收集候选及拼接也有额外工作区，未测峰值 RSS。高度重复、几何并列或候选过密时会在额外最小值扫描及部分候选收集后回退，可能更慢；不宣称全分布加速或整个采样器固定内存。仍遵守原 FP32 最小值、近候选准入及两字精化的边界，不承诺全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、CPU denormal/FTZ、实际候选密度/重复率、阈值及回退比例、多 worker 冷热缓存、峰值 RSS、数据等待、默认容量与端到端 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-274 全部原有效待验及历史证据保留。

统一验证入口：

- `tests.foundation_data.TestSampling.test_cpu_selected_near_candidates_complete_global_band`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备集中核对完整选中 run、跨块最小值和近距反序、重复及正负零、真实源身份、稀疏 rank 映射、阈值上下和过密回退；按真实扫描分布记录排序规模、候选密度、额外扫描成本、RSS、worker 供数及端到端耗时。不要求用户本轮分散验证。

## EC-276 · 大规模 CPU 已选网格近候选的唯一代表直出与竞争组隔离

依据 DESIGN §2.3、§8.2，接续 EC-275，解决完整选中网格经过有界全局近候选筛选后，已唯一确定代表点的网格仍参与稳定 XYZ 排序、距离重算及候选精化的资源冗余。`rgformer/data.py` 保留原两遍完整 run 最小值、有限距离检查、近候选准入带和四分之一候选预算。仅当成功取得全部近候选且其中唯一候选记录不少于已准入记录数四分之一时，通过精确 int64 rank 的 searchsorted 将唯一候选直接写入原升序网格槽位；全部唯一时不执行任何 XYZ 排序或代表点距离重算。其余竞争网格保留全部准入记录及组内稳定源顺序，单独调用抽出的原稳定 rank/XYZ 排序与代表点内核，按原网格槽位回填；若原准入工作集已选择有界代表点路径，分离竞争组后仍保持有界路径。唯一候选稀少、无唯一候选、预筛失败、原始单点网格快捷路径及其它采样分支均保留原行为。不以近候选数量代替完整网格最小值，不提前去重，不变更精确并列、两字距离比较、非有限检查、完整随机抽样总体、randperm、源索引、最终顺序、mask/padding、随机补点及 CUDA 路径。正式网络结构、容量、配置、训练公式、数据契约、依赖和权重 schema 不变。

本轮自主采用唯一候选记录不少于全部准入记录四分之一的分组策略，属于内部资源策略而非点数、网格或网络容量限制。仍需原完整网格两遍扫描、原准入候选索引、精确整数 rank、映射及竞争组压缩工作区；未测峰值 RSS，不能声称整个采样器内存下降或固定内存。额外 searchsorted、布尔选择与回填可能抵消局部排序节省，实际唯一/竞争比例、低比例回退与目标 CPU 线程数影响收益；本轮人工短计时中位数略慢，尚无端到端提速证据。原 FP32 近候选准入与两字比较边界保持，不承诺全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、CPU denormal/FTZ、真实扫描分布/重复率、候选比例、多 worker 冷热缓存、峰值 RSS、数据等待、默认容量及 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-275 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_selected_near_singletons_and_competitors`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_all_singletons_and_finite_gate`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对完整准入证明后唯一/竞争槽位映射、宽 rank、原源顺序及重复身份、FP32 近距反序、正负零与次正规、原有界路径及低唯一比例/过密回退；以真实分布记录选择成本、排序规模、RSS、worker 供数和端到端耗时。不要求用户本轮分散验证。

## EC-277 · 大规模 CPU 稀疏已选网格的有界完整点段展开

依据 DESIGN §2.3、§8.2，接续 EC-274–276，解决稀疏占用预选已成功但展开完整入选网格时同时分配全入选记录规模的 group bank、order-index bank、源索引 bank 及临时索引的问题。`rgformer/data.py` 新增 `_cpu_expand_selected_runs`，在入选记录不少于262144时由正长度 run 的 int64 前缀和构造非递减偏移，按65536条紧凑记录分块定位相交 run，相邻 run 或块内单 run 直接连续复制稳定 rank 排列，跨间隙时仅展开该块裁剪后的局部索引并直接写入最终紧凑源索引 bank；超长单 run 可以跨块，不截断、不重复、不漏记录。小工作集保留原向量化展开，全部入选单点、占用不足、过密入选及不可编码 rank 的原回退不变。保持完整候选网格总体、原 randperm、rank 内稳定源身份、全部重复记录、网格顺序、EC-275/276 近候选准入及竞争精化、随机补点、mask/padding 与 CUDA 路径。正式网络结构、容量、配置、训练公式、数据契约、依赖与权重 schema 不变。

本轮自主采用262144条入选记录启用阈值和65536条展开块，均为内部资源策略而非点数、网格或模型容量限制。原稳定 rank 排列、全部 grid/rank/XYZ、完整紧凑入选源索引、run 元数据、randperm 及后续代表点工作区仍存在；没有测量峰值 RSS 或耗时，分块定位及多次 gather 可能增加开销，不宣称整个采样器固定内存、总内存下降或全分布提速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ、真实稀疏扫描的占用/偏斜分布、长 run、阈值上下、资源及多 worker 冷热缓存、数据等待与端到端 P5 集中待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-276 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_block_boundaries`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_real_sampling`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_default_capacity`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对跨块完整 run 拼接、长 run 与连续段直拷贝、稀疏宽 rank、随机及源身份、阈值边界、完整候选与原回退；按真实输入记录展开工作集、峰值 RSS、实际耗时、worker 供数及端到端耗时。不要求用户本轮分散验证。

## EC-278 · 大规模 CPU 密集占用网格的流式完整源记录准入

依据 DESIGN §2.3、§8.2，接续 EC-275–277，解决密集占用预选在近候选压缩前仍由 `np.flatnonzero(keep[rank_np])` 生成整幅扫描的布尔掩码及全部入选源索引 bank 的问题。`rgformer/data.py` 将既有完整最小距离/近候选准入拆为可重放源块驱动的共享实现 `_cpu_selected_near_from_blocks`；原紧凑 bank 入口仍使用同一实现。密集占用路径在有效输入达到262144条时，按65536条原源记录分块查表、发现入选索引并保留源顺序，第一遍检查每个入选点的有限距离及全局每格最小值，第二遍按原保守 FP32 准入带收集全部近候选，包含所有重复身份；预算成功时只保留近候选并沿用 EC-276 的唯一代表与竞争组精化，不建立完整入选源 bank。准入过密、未达到原准入门槛或全部选中单点时按需重放生成完整源 bank，不截断记录、不重复准入，不改变单点快捷路径。保留原网格抽签 randperm、容量、rank/XYZ/source 稳定顺序、FP32 补偿精化、mask/padding、占用不足或过密的全排序回退、EC-277 稀疏段展开及 CUDA 路径。正式网络结构、配置、训练公式、数据契约、依赖与权重 schema 不变。

本轮自主选用262144条有效输入的启用阈值，复用65536条原源扫描块；均为内部资源策略，不是模型或输入容量限制。准入成功会重复遍历 rank 和查询密集占用表；准入拒绝最多再扫描一次以重建完整源 bank，对低入选比例、近候选密集分布可能增加开销。原 XYZ/grid/rank、密集计数/占用及查找表、randperm、准入候选列表及后续竞争精化工作区仍存在；不宣称整个采样器固定内存、峰值 RSS 下降或普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ、真实输入占用与密度分布、多 worker 冷热缓存、峰值 RSS、数据等待、默认容量及 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-277 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_dense_selected_source_block_replay`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_default_capacity`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对分块源身份、完整准入与过密回退、近距反序、重复记录、原随机序列、阈值边界，按真实输入记录重复扫描成本、峰值 RSS、实际耗时、worker 供数及端到端 P5。无需本轮分散验证。

## EC-279 · 大规模 CPU 稀疏占用网格的流式完整点段准入

依据 DESIGN §2.3、§8.2，接续 EC-274–278，解决稀疏占用预选在完整全局距离准入前仍分配全部入选源索引 bank 的问题。`rgformer/data.py` 抽出 `_cpu_sparse_run_selections`，按紧凑记录序号及非递减 run 偏移分块生成连续切片或局部 int64 索引；新增 `_cpu_sparse_selected_blocks` 可重放每个完整选中 run，包括长 run 的跨块记录、相邻/间隔 run、最后一条记录和所有重复身份。入选记录不少于262144时，直接将稳定 rank 排列上的65536记录块送入 EC-278 共享 `_cpu_selected_near_from_blocks`，先遍历全部入选记录检查有限距离并求每格 FP32 全局最小值，再按原保守准入带保留完整近候选。成功时释放原 rank 排列与 run 起点，直接沿 EC-276 唯一代表回填和竞争组稳定 XYZ/源序精化，不构造完整入选源 bank。若准入门槛未满足或候选过密，则按 EC-277 原紧凑展开恢复完整点段，直接走完整选中排序，不重复准入；大工作集展开继续使用连续段直拷贝及 index_select(out=...) 直写最终 bank，不增加额外整组 gather。小工作集、全部入选单点、密集占用、原完整排序回退、随机补点、mask/padding、CUDA 路径不变。保持原局部 randperm、完整随机网格总体、精确 rank/XYZ/source 稳定顺序、FP32 距离精化及真实源身份；正式网络结构、容量、配置、训练公式、数据契约、依赖与权重 schema 不变。

本轮自主采用262144条完整入选记录启用阈值和65536条准入记录块，复用 EC-275/277/278 的既有资源策略，均不是模型、网格或输入容量限制。原全长稳定 rank 排列、XYZ/grid/rank、占用 run 元数据、randperm、近候选索引及竞争精化工作区仍存在。相较先完整展开的旧入口，成功路径避免完整入选源 bank，但原 rank 排列须保留到两遍距离扫描结束；跨间隙索引可能重复生成，候选过密则另需恢复全部点段。未测峰值 RSS、耗时及实际吞吐，不能声称整个采样器固定内存、总 RSS 下降或普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、CPU FTZ、真实稀疏占用与长 run/重复率/候选密度、阈值上下及回退比例、默认容量、多 worker 冷热缓存、峰值 RSS、数据等待及端到端 P5 集中待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-278 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_block_boundaries`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_real_sampling`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

目标设备集中核对实际稀疏长 run 的分块重放、连续切片与跨间隙精确索引、宽 rank 与原源身份、有限距离先于准入预算拒绝、近距反序和重复身份、全部单点与过密完整回退、相同种子输出及原 RNG 隔离；按真实分布记录排序及重放成本、实际峰值 RSS、多 worker 供数及端到端耗时。无需本轮用户分散验证。

## EC-280 · 大规模 CPU 空间均衡采样的重复近点有界准入恢复

依据 DESIGN §2.3、§8.2，接续 EC-275–279，解决大量完全重复近点导致原候选预算耗尽、恢复完整源 bank 并进行全量稳定排序的问题。`rgformer/data.py` 在共享 `_cpu_selected_near_from_blocks` 中保留原完整第一遍有限距离检查、每格全局 FP32 最小值及保守近候选准入带。普通准入成功时仍保留全部原候选；仅当原四分之一预算溢出时释放未完成的候选 bank，额外重放完整选中源块，每格以 int64 保存最早入带源索引，根据各生产者组内源序单调的契约稳定保留该记录，使用原数值 XYZ 相等规则（包括正负零）去掉它的后续同坐标副本。所有不同坐标、其它坐标的重复记录及其稳定源序均保留；不是按距离相等去重，也不作近似坐标合并。同坐标副本不改变原全局精化尺度、两字距离键或稳定首个源身份；候选重新满足原预算时走 EC-276 唯一代表/竞争组路径，无需完整选中源 bank。若仍过密，保持原完整恢复与排序；有限距离异常在任何候选预算决定前检查。密集源重放、稀疏 run 重放及紧凑源 bank 入口共用实现。保持原完整随机网格总体、局部 randperm、真实源索引、不同坐标精化、随机补点、mask/padding、CUDA 路径、正式配置、模型结构与容量、训练公式、依赖、数据和权重 schema 不变。

本轮自主选择仅在原候选预算溢出时追加一次可中止的源块重放、每格只消除最早入带坐标的一族重复记录；继续使用原262144条启用阈值、65536条块和四分之一候选预算，均为内部资源策略而非模型或数据容量限制。若最早坐标稀有、其它重复族密集或不同坐标真实竞争过多，额外重放可能仍失败并增加开销；没有按哈希全局去重，也不声称普遍加速、整个采样器固定内存或全域正确舍入。完整 XYZ/grid/rank、稀疏 rank 排列、占用元数据、每格首源索引、候选及必要后续工作区仍存在。目标 Windows/Python3.11/PyTorch/NumPy、CPU FTZ/次正规数、真实重复族及近候选分布、重放/回退成本、峰值 RSS、多 worker 冷热缓存、供数吞吐、默认容量与端到端 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-279 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_preserves_competitors`
- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_streaming_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

目标设备集中比较原全排序与重复近点恢复的源身份、不同坐标竞争及两字精化、正负零/次正规、完整有限性、真实重复族分布和重放/回退成本；记录峰值 RSS、多 worker 供数和端到端 P5。无需用户本轮分散验证。

## EC-281 · 大规模 CPU 空间均衡采样的多族重复近点有界精确准入恢复

依据 DESIGN §2.3、§8.2，接续 EC-275–280。EC-280 仅消除每格最早入带坐标的一族副本，多族密集重复仍可耗尽准入预算并恢复完整源 bank。EC-281 保留原完整有限距离检查、每格全局 FP32 最小值、原保守近候选带、普通准入及廉价单族恢复；仅当两种准入均溢出时，释放部分候选 bank，额外重放完整选中源块。`rgformer/data.py` 新增 `_cpu_distinct_near_candidates`，以准确的选中网格序号（不截断原宽 int64 rank）及三个无损 FP32 顺序字组成两个 uint64 键，复用既有正负零等值规则；分块稳定去重，使用有序键查询与合并维护跨块唯一候选 bank，只为新坐标占用预算，保留每个坐标族最早的真实源索引。候选数仍受原四分之一预算约束，返回组内稳定源序及真实组计数，复用 EC-276 唯一代表/竞争组处理及全局两字距离精化。所有不同坐标保留，不按近似坐标或距离相等合并；源点和随机补点总体不去重。遇次正规坐标（CPU FTZ/DAZ 语义可能不同）、选中序号不可无损打包或不同坐标本身过密时保留原完整回退，不返回截断候选。密集、稀疏和紧凑源 bank 共用该实现；原 RNG、稳定源身份、mask/padding、CUDA 路径、模型结构、正式配置、训练公式、数据和权重 schema 及依赖不变。

本轮自主选择只在原普通准入及单族恢复均溢出时增加多族恢复；原262144条启用阈值、65536条块及四分之一预算不变，均非模型容量限制。有序键 bank 与源索引按不同候选数增长，合并时可能同时持有旧/新 bank 和分块 scratch；完整 XYZ/grid/rank、稀疏 rank 排列、占用表等仍存在。多次重放、分块排序、结构化键二分与合并可能增加真实不同近点密集、次正规或低重复场景的代价；不宣称普遍加速、固定内存或全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、CPU FTZ/DAZ、真实重复族/近候选分布、实际重放与回退成本、峰值 RSS、多 worker 冷热缓存、供数吞吐、默认容量与端到端 P5 集中待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-280 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_exact_source_identity`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

目标设备统一比较完整排序与多族恢复的实际代表点身份、正负零、次正规保守回退、宽 rank、多族密度、跨块合并与回退成本；记录峰值 RSS、多 worker 供数和端到端 P5。无需用户本轮分散验证。

## EC-282 · 大规模 CPU 空间均衡采样多族近点的分级精确候选库

依据 DESIGN §2.3、§8.2，接续 EC-281。旧 `_cpu_distinct_near_candidates` 每次发现新坐标都将整个已排序候选库复制到新数组，分块持续发现少量新键时累积搬运量可能随块数和候选数乘积增长。EC-282 改用按 floor(log2(记录数)) 分级的互斥有序键 run，保留原网格序号与三个无损 FP32 顺序字、块内稳定去重、正负零等值及次正规保守回退；新块逐级精确查询全部已有 run，只有真正不同坐标计入原全局四分之一预算。新增 `_cpu_merge_disjoint_near_runs`，仅合并同规模级别且已证实无交集的有序 run，合并后提升一级，使各键的跨级搬运次数至多随候选规模对数增长，不再随每次小批新键复制全部历史候选。最终直接汇总各级真实组计数和源索引并恢复原源序，无需重新合并全局键库；保留最早源身份、所有不同坐标、完整有限距离检查、每格全局 FP32 最小值及原准入带、全局两字距离精化、超预算完整回退。密集、稀疏、紧凑源入口共用原调用链。原 RNG、完整抽样总体、随机补点、mask/padding、CUDA 路径、模型结构与容量、正式配置、训练公式、数据/权重 schema、依赖和正式规范不变。

本轮自主选择二进制规模分级、按大级到小级查询、同级合并和直接计数汇总；原262144条启用阈值、65536条块与四分之一预算均不变，仍仅在普通准入和单族恢复失败时进入多族恢复。逻辑候选数严格受原预算约束；真实工作区仍包括各级键/源银行、合并输入/输出、块内排序/查询 scratch、原始 XYZ/grid/rank、稀疏排列和占用信息。每块可能需要多次结构化键二分，重复族集中或分布特殊时可能增加查询成本；不声称整个采样器固定内存、峰值 RSS 降低、普遍提速或全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实重复族/不同近候选分布、查询与合并开销、回退成本、峰值 RSS、多 worker 冷热缓存、供数吞吐、默认容量及端到端 P5 继续集中待验。本轮按用户要求仅执行直接相关功能回归，未重跑全量 tests.foundation_data、test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-281 全部有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_union_exact_budget`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_exact_source_identity`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_preserves_competitors`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

目标设备统一验证不同候选密度、跨级查重、非均匀块、精确预算和完整回退；记录实际峰值 RSS、合并与查询耗时及端到端 P5。无需用户本轮分散验证。


## EC-283 · 大规模 CPU 空间均衡采样分级候选库的精确区间查询裁剪

依据 DESIGN §2.3、§8.2 及 EC-282 有序互斥键 run。每层将旧 run 首末精确键映射到新批次有序键数组的可能交集；空集不再执行批量成员查询，相交区域仍使用全部无损高/低键精确查重并保持源索引归属。未改变近候选原完整扫描、原 FP32 截止带、全局补偿选优、正负零、次正规保守回退、总预算、随机采样及全量排序回退。

施工 Linux CPU：新增跨区间独立参考测试及直接相关10项全部通过，完整 `tests.foundation_data` 68项全部通过。人工 rank 连续流原/新区间查询向量参数元素计数25594/11376（包括同级 run 合并）；附加4982次标量边界查询；仅为该构造流的调用规模，非时间、RSS/吞吐测量。高交错输入可能没有性能收益。原函数与新函数400网格两族流按正常与 rank 顺序逐项一致，另420组小型差分输入与原完整排序结果一致。

目标 Windows/Python3.11/NumPy/FTZ/DAZ、多 worker 与实际稀疏/密集/混合源顺序、真实大规模候选密度、层级范围交集分布、键比较和合并 CPU 时间/峰值 RSS、默认容量及完整 P5 集中待验。目标 CUDA BF16、TensorBoard、第三方 PLY、实际数据库学习/正常 EOS 与 EC-01 至 EC-282 所有有效待验继续保留。当前不要求用户逐轮分散执行。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_range_pruning_and_overlap`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_union_exact_budget`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_exact_source_identity`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `python -m unittest -q tests.foundation_data`

## EC-284 · 大规模 CPU 偏斜占用网格的有界近候选优先准入

**本轮生产修复：大规模 CPU 偏斜占用网格的有界近候选优先准入。** 依据 DESIGN §2.3、§8.2，接续 EC-275–283。原密集占用入口在入选记录超过全扫描四分之三、稀疏入口超过四分之一时，会在判断近候选工作集之前退回全扫描 XYZ 排序；即使大量入选记录是重复近点或远离网格中心的记录也如此。EC-284 将这两个比例限制保留为完整入选源 bank/排序的资源门槛，而非有界近候选重放的拒绝条件。共享 `_cpu_near_admission_eligible` 复用原启用阈值和四分之一候选预算。偏斜但满足原流式启用条件时，仍先遍历完整入选记录检查有限距离与求各格全局最小值，再走原近候选、单族及多族精确恢复；成功后复用唯一候选直出和竞争组精化，避免全扫描 XYZ 排序及完整入选源 bank。不满足门槛或真实不同候选超预算时，继续原全扫描稳定排序，不建立第二套大规模完整入选银行。原局部 RNG、完整网格总体、真实源身份、等距稳定顺序、原 FP32 准入与补偿距离、随机补点、mask/padding、CUDA 路径不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。输入 EC-283 在两个各409999点、10000格、默认输出容量8192的偏斜人工扫描中均执行一次全扫描排序、零次近候选准入。最终回归使用同规模巨格400000点（两种等距近坐标族各160000条、远坐标族80000条）和9999个单点格，分辨率32（密集）及4096（宽 int64 稀疏），各完整入选408191条。原近候选普通与廉价单族恢复均溢出后，多族精确恢复仅保留8193条候选；与禁用准入的原完整排序路径比较 indices、points 位模式、mask 完全一致，验证等距字典序和最早源身份，不调用全扫描排序或完整入选源 bank。另以48个不同等距近坐标验证预算拒绝、原全排序回退、低于门槛跳过、宽 rank、非连续布局、mask 隔离及 RNG。最终10项直接相关 CPU 功能测试全部通过（2.145s，0失败/错误/跳过，退出0）。

**剩余边界：** 本轮自主选择仅将偏斜占用比例门槛延后至原有界准入判定之后；262144条启用阈值、65536条块、四分之一候选预算、原密集/稀疏完整 bank 比例及所有数值算法不变。准入失败会在原全扫描排序之前增加有限的多次扫描与候选处理成本；完整 XYZ/grid/rank、稀疏稳定 rank 排列、占用表、原候选与合并工作区仍存在。上述人工场景仅证明工作集记录数及正确性，不是峰值 RSS 或吞吐实测，也不保证普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、实际偏斜/重复/候选密度、额外重放与回退成本、多 worker 冷热缓存、默认容量资源及真实 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-283 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_near_replay_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_replay_rejection_preserves_full_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_singletons_and_fallbacks`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_range_pruning_and_overlap`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_union_exact_budget`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

按实际偏斜占用和重复率验证准入成功率、候选密度、原全排序回退及真实资源成本；不要求用户本轮分散验证。

## EC-285 · 大规模 CPU 空间均衡采样的宽 int64 网格无损排序

**本轮生产优化：大规模 CPU 空间均衡采样的宽 int64 网格无损排序。** 依据 DESIGN §2.3、§8.2，接续 EC-270 与 EC-284。原 `_cpu_packed_point_order` 仅支持 uint32 rank，合法的宽 int64 混合基数网格即使点数达到262144条启用阈值，也只能回到三次 XYZ 稳定排序和一次 rank 稳定排序。高分辨率稀疏网格、代表点不足需要完整补点或选中完整 run/近候选准入拒绝时，该路径仍可能处理大量记录。EC-285 保留原双 uint64 窄键路径；对宽 rank 使用原始 int64 主键、无损 uint64 (X,Y) 及 uint32 Z 次键，一次稳定 `np.lexsort`，按原 (rank,x,y,z,source position) 排序，不进行浮点 rank 转换、哈希、截断或近似。复用原 `_ordered_fp32_word`，保留两种零符号的数值等价、最早源身份和原始点存储。整个采样器及紧凑入选排序共用此入口；小输入、CUDA、不可编码网格与任一坐标存储次正规数仍回退原比较路径。原 FP32 距离/补偿精化、全量抽样总体、局部 RNG、补点顺序、mask/padding、EC-284 有界准入及所有预算不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。800000条人工归一化点云、1600个占用格、分辨率8192、默认输出容量8192、最大 rank 510992540677；原完整排序补点与新生产排序交替三次，各次 indices/points/mask 拼接字节 SHA256 均为 `95ae2b50a3c56782066acf7a8dc49afb60d433a277f4667d20059fcaeee62644`。原/新中位 CPU 采样耗时0.4792s/0.3241s（同进程用输入包原函数与现行函数替换排序入口，其余生产采样链一致；人工样本、短计时，非真实吞吐）。新增两项专项，扩展原窄/宽边界、紧凑入选 run 和偏斜准入拒绝回退回归；最终直接相关10项 CPU 功能测试全部通过（1.321s，0失败/错误/跳过，退出0）。独立 Python 整数/XYZ 字典序参考覆盖 2**32 边界、2**55 相邻 rank、int64 上界、重复坐标、正负零、正规指数极端和非连续布局；任意轴两符号存储次正规数保持原排序回退。

**剩余边界：** 本轮自主选择自适应三键宽 rank 布局，保持原262144条排序阈值、32位快速路径和全部采样算法不变。新宽键额外显式排序键为每记录12字节（XY 8字节、Z 4字节，另复用原 int64 rank）；仍存在 FP32 字映射临时量、NumPy 排序 scratch、完整排序索引及原几何银行，未实测峰值 RSS，不宣称整体固定内存或普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实宽键分布、近候选回退、峰值 RSS、多 worker 冷热缓存、供数吞吐及 P5 继续集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-284 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_packed_point_order_exact_keys_and_source_ties`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_order_and_subnormal_fallback`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_packed_sampling_preserves_actual_draws`
- `tests.foundation_data.TestSampling.test_cpu_packed_large_scan_default_policy`
- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_replay_rejection_preserves_full_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_selected_runs_and_source_ties`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_near_replay_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_default_large_scan`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

目标设备统一验证宽 rank 完整排序及紧凑入选、准入拒绝、次正规回退、原补点身份、实际峰值 RSS 与真实供数；不要求用户本轮分散验证。

## EC-286 · 大规模 CPU 空间均衡采样的等容量完整网格有界准入

**本轮生产优化：大规模 CPU 空间均衡采样的等容量完整网格有界准入。** 依据 DESIGN §2.3、§8.2，接续 EC-275–285。原密集与稀疏占用发现对占用网格数恰等于输出容量的情况直接返回完整 XYZ 排序；实际上该边界每格恰选一个代表，无随机网格抽取、无随机补点。新增 `_cpu_all_occupied_representatives`，按升序有效源索引分块重放全部网格的完整记录，复用原完整有限距离检查、每格 FP32 全局最小值、保守近候选带、普通/单族/多族精确准入和竞争组补偿距离精化。密集入口释放占用计数表后直接重放，稀疏入口提取准确有序 int64 占用 rank 后释放完整 rank 排列与 run 起点再按原源序重放；不创建全长选中掩码或完整选中源 bank。准入成功按原网格顺序返回真实代表源索引，不调用全扫描 XYZ 排序；未达到原门槛、不同近候选超预算、占用不足需要随机补点时继续原完整排序路径。占用超过容量、EC-285 窄/宽 rank 无损排序、CUDA、mask/padding、真实重复身份、原随机序列、正式结构、容量、配置、训练公式、数据契约、依赖与权重 schema 均不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。输入 EC-285 在两个400000点、恰8192占用格、输出容量8192的人工归一化扫描中各调用一次完整 XYZ 排序、零次近候选准入；EC-286 各零次完整 XYZ 排序、一次准入。分辨率32（密集，最大 rank 8191）和4096（稀疏，最大 rank 20194780213），同进程使用输入 Git 中真实旧选择器和新选择器交替运行（一次预热、三次计时），旧/新 CPU 中位采样时间分别0.1135s/0.0493s、0.1675s/0.1146s；各次 indices/points/mask 拼接字节 SHA256 在同一场景内完全相同，密集 `3125798afb0bfa8335d727a423858dda5a75d7e02b4ffac7f3f320299a5abc4a`，稀疏 `3a03fef23d0c92bb6f30de4edbb4f7b549868a4250de585558281efc277fd37a`。新增3项专项及7项相关既有测试共10项最终全部通过（1.554s，0失败/错误/跳过，退出0）。覆盖真实默认容量、原等距字典序与重复源身份、无 randperm、不同近候选过密完整回退、低于门槛跳过、占用不足原随机补点、宽 rank、非连续输入、mask 与迟发非有限距离。测试编写时一次反斜线转义错误导致测试模块无法解析，修正后最终回归全过；生产代码不受影响。

**剩余边界：** 本轮自主选择仅对占用网格数恰等于容量、有效点规模符合原流式准入门槛时启用，复用原262144条门槛、65536条源块及四分之一候选预算，均非模型或数据容量限制。稀疏发现仍需原全长 rank 排列和占用 run 元数据；两条路径仍持有原 XYZ/grid/rank、候选及精化工作区。准入拒绝可能增加原全排序前的扫描成本；所述人工短计时不代表真实分布、峰值 RSS 或端到端供数吞吐，不宣称普遍加速或整体固定内存。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实等容量占用出现频率、候选分布、拒绝成本、多 worker 冷热缓存、峰值 RSS、默认容量及 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-285 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_exact_capacity_near_replay_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_exact_capacity_rejection_and_random_fill`
- `tests.foundation_data.TestSampling.test_cpu_exact_capacity_replay_checks_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_near_replay_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_replay_rejection_preserves_full_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_singletons_and_fallbacks`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_default_large_scan`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

目标设备核对等容量出现频率、全部网格完整准入和不同坐标竞争、拒绝及补点、实际内存和供数；无需本轮分散验证。


## EC-287 · 大规模 CPU 空间均衡采样的欠容量精确补点按需排序

**本轮生产优化：大规模 CPU 空间均衡采样的欠容量精确补点按需排序。** 依据 DESIGN §2.3、§8.2，接续 EC-273、EC-275–286。EC-286 对占用数少于容量的密集/稀疏网格仍回到完整 XYZ 排序。EC-287 新增 `_cpu_under_capacity_near_fill`：每格 L 条记录扣除唯一代表后恰有 L-1 条稳定剩余记录，与代表在组内的位置无关。先复用完整网格源序重放及原精确近候选准入选取全部真实代表；按原局部 CPU generator 对 n-占用数执行同长度 randperm，使用 L-1 累计边界定位补点所属网格及组内剩余序号。仅对实际需要补点的完整网格分块重放源索引并精确稳定排序，按源索引排除唯一代表（重合点的其它记录保留），映射原随机序号，最后按原全局 rank/XYZ/源序输出。两条密集/稀疏入口共享该内核；稀疏发现排列在重放前释放。全扫描排序拒绝回退、全部补点总体、种子、mask/padding、既有宽/窄排序、CUDA、正式网络、默认容量、配置、训练公式、数据及权重契约、依赖不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。两个400000点、8000占用格、输出8192的人工归一化场景，分辨率32/4096。以输入 Git 的真实旧密集/稀疏选择器与现行生产代码在同进程交替执行（一次预热、三次计时），旧/新 CPU 中位采样时间分别为0.1226s/0.0578s和0.1735s/0.1171s；同场景每次 indices/points/mask 拼接字节 SHA256 完全一致，分别 `114282ff9fb28ec76f147f50314823729063f18b11a69a469f9e5dd4b4d11308`、`2410a7e42e1bebe49ea9801b65f7942b02db8a4e8dec1146e8ff5d732780bcaa`。新增3项功能测试覆盖默认容量、密集/宽稀疏网格、原 randperm 长度及唯一调用、单点格的零剩余区间、多次同格抽样、重复源身份、等距候选、非连续输入、无效 mask、全局 RNG 隔离、过大缺口/偏斜占用/不同近候选过密拒绝。最终实际执行完整 `python -m unittest -q tests.foundation_data.TestSampling`，57项通过、0失败/错误/跳过，8.804s，退出0；此前57项 verbose 同样通过。测试编写阶段曾有续行转义错误及回退测试点云意外走稀疏门槛的断言失败，均修正后重跑通过；未修改生产语义来迎合测试。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0。

**剩余边界：** 本轮自主采用保守准入：有效点至少262144（原流式门槛）、容量不超过 n/4、补点数不超过占用数的1/4，且最大的 fill 个网格长度之和不超过 n/4；完整代表近候选必须在原预算内成功。以上仅是优化开关，不是数据/模型限制。任一条件不满足或近候选拒绝均回原完整排序；拒绝时不提前执行随机补点。仍需全量 XYZ/grid/rank、稀疏 rank 排列发现、原 n-占用数完整 randperm（仅保留其短前缀）、候选及有界补点排序工作区；并非固定内存。人工短时收益不代表真实点云占用分布、拒绝成本、峰值 RSS、真实吞吐。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实欠容量分布、实际触及网格比例、多 worker 冷热缓存、真实端到端供数及 P5 统一待验。未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-286 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_exact_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_fallback`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

目标设备统一复查原随机补点序号和源身份、密集与稀疏占用、小缺口及偏斜准入、近候选拒绝成本和真实数据供数。无需逐轮分散验证。

## EC-288 · 大规模 CPU 空间均衡采样的有界整数 rank 构建

**本轮生产优化：大规模 CPU 空间均衡采样的有界整数 rank 构建。** 依据 DESIGN §2.3、§8.2，接续 EC-108、EC-272 与 EC-287。旧 `_cpu_grid_rank` 在全局整数包围盒校验后，除最终 N 个 int64 rank 外，逐轴运算还会产生 N 个 int64 坐标差临时数组。EC-288 对至少262144条记录保留原全局上下界及 Python 整数跨度/乘积防溢出判断，预分配连续 rank 输出，按65536条记录分块使用一个可复用 int64 差值工作区，通过 `torch.sub(..., out=...)` 直接写入输出或差值块，原混合基数整数计算就地完成；末块使用真实长度，不复制网格、不逐块重定基准。小输入保留原向量化路径；不可编码盒继续原稳定字典序回退。原 rank 全范围、重复记录稳定次序、密集/稀疏占用、近候选、精确补点、源索引、局部 RNG、mask/padding、CUDA、正式结构/默认容量/配置/训练公式/数据及权重契约/依赖不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。从输入 Git 提取真实旧函数，与新函数同进程交替运行4000017条、默认分辨率32的人工 int64 网格（一次预热、三次计时），全量 rank SHA256 均为 `dab51cf89f15f7e4f108962f6a0344cd2f9d162ad9e5c95c0cbb02588b31c255`；旧/新 rank 构建中位时间0.06122s/0.04809s。显式 rank 与单轴差值同时存活的逻辑字节数由64000272降至32524424（约减少49.2%，不含原网格、归约内核及分配器，非进程峰值 RSS 实测）。新增2项功能测试覆盖不同块极值、非连续视图与存储偏移、末块、重复键、int64 两端、最大合法 rank、宽基数和溢出回退，以及实际默认容量的密集/宽稀疏采样逐字节、mask/源索引及全局 RNG 对照。完整 `python -m unittest -q tests.foundation_data.TestSampling` 实际执行59项，7.144s，全部通过，0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告不影响测试退出0。

**剩余边界：** 本轮自主选择262144条启用门槛及65536条块长，均是内部优化常量，不限制有效点数或网格范围。最终 N×8 rank 和 N×3 int64 网格仍存在；只将显式坐标差工作区从 N×8 限制为至多512KiB，不宣称整个采样器固定内存或真实供数普遍加速。人工短时计时不代表真实数据库吞吐。目标 Windows/Python3.11/PyTorch/NumPy、不同 CPU 线程/布局及真实扫描分布、峰值 RSS、多 worker 冷热缓存和端到端供数、P5 待统一验证。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-287 全部有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_bounded_rank_build_global_box_and_int64_endpoints`
- `tests.foundation_data.TestSampling.test_cpu_bounded_rank_build_sampling_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

目标设备集中复查块长/线程、边界/回退、实际 RSS 与真实供数；无需逐轮分散验证。

## EC-289 · 大规模 CPU 空间均衡采样的有界无损排序键构建

**本轮生产优化：大规模 CPU 空间均衡采样的有界无损排序键构建。** 依据 DESIGN §2.3、§8.2，接续 EC-270、EC-285 与 EC-288。原 `_cpu_packed_point_order` 虽已使用无损双字/三键排序，但每轴仍按 N 条记录构造 FP32 位编码、中间幅值、符号掩码及转换结果。EC-289 在原262144条生产启用门槛内预分配最终键银行，按65536条记录分块调用原 `_ordered_fp32_word`，逐轴将精确位键直接写入最终 uint64/uint32 切片，末块仅处理实际长度。窄 rank 保留 `(rank,X),(Y,Z)` 双 uint64，宽 rank 保留原 int64 主键、uint64 `(X,Y)` 与 uint32 `Z`；不量化、不截断、不改变全局排序范围。所有块完成后仅执行一次原稳定 `np.lexsort`；任意块任意轴遇存储次正规数立即放弃完整打包结果，回原 Torch 稳定排序，从不发布局部排列。保留原 signed-zero 数值相等、重复记录源序、近候选、随机补点、局部 RNG、mask/padding、CUDA、正式结构/默认容量/配置/训练公式/数据及权重契约、依赖。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。从输入 Git 提取真实旧 `_cpu_packed_point_order`，对同一组2000017点人工归一化点云，分辨率32/8192的实际网格 rank 分别为窄/宽键。旧新完整排序排列 SHA256 分别在各场景完全一致：`f26e7b0399c6b1f13633ecdc4ee1b3e9a66f3a3b6f0a991797db5953aa8512fe`、`54737777e117365e00bd50edd5cda05579be0a5c4f037ecd7cf422ca5211c34f`。在原 lexsort 调用入口用 tracemalloc 记录此前新增分配的峰值（含少量 Python 测量开销，不含原 XYZ/rank、lexsort 内部工作区、进程其他内存），窄键旧/新 44021737/32476393 bytes，宽键 28017035/24476293 bytes；分别减少约26.2%及12.6%。一次预热后同进程交替三次无追踪排序计时中位0.560971s/0.538141s、0.799645s/0.731512s。另两组600017点、默认容量8192的人工欠容量扫描（分辨率32/8192，1728/1601个占用格）真实生产采样均完整调用旧/新排序，indices/points/mask 的拼接字节 SHA256 分别一致为`900821f4b898b2bd8b7a93fc3502060166e717ee8af117802e1c4f0d82f3225b`、`31fc452a18f36ce23a42dd162a01e8a651022df91f42c2a8d9aafb2269d3a66d`，全局 Torch RNG 未变化。新增2项功能测试覆盖窄/宽键、非连续存储偏移、跨块相同键、正负零、正常 FP32 指数端点、int64 端点、末块、任意轴正负次正规数的整体拒绝及原数值回退；两项和两个既有默认容量专项全部通过。完整 `python -m unittest -q tests.foundation_data.TestSampling` 实际61项、7.304s，0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告不影响测试退出0。

**剩余边界：** 本轮自主选择65536条编码块长，沿用原262144条生产启用门槛；它们不是点数/网格/模型容量限制。最终窄键16N bytes、宽键12N bytes（原 rank 单独保留）和全局排序排列/lexsort 内部工作区仍为全长；只有额外坐标位编码工作区有界。新实现预分配最终键银行，晚发次正规数可能已填充此前的键块；拒绝时不执行 lexsort，临时键退出函数释放，但不能保证次正规回退前的实际峰值或耗时优于旧版。人工短计时及 tracemalloc 不等价于真实点云吞吐或峰值 RSS。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、不同布局、真实大扫描完整及紧凑入选排序、回退成本、实际峰值 RSS、多 worker 冷热缓存、端到端供数及 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-288 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_bounded_packed_order_complete_keys_and_stability`
- `tests.foundation_data.TestSampling.test_cpu_bounded_packed_order_late_subnormal_rejects_all_keys`
- `tests.foundation_data.TestSampling.test_cpu_packed_large_scan_default_policy`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

目标设备集中复查分块编码、末块/次正规数整体回退、窄与宽 rank、真实完整及紧凑排序成本、RSS 与供数。无需逐轮分散验证。


## EC-290 · 大规模 CPU 稀疏占用网格的按需完整 run 边界定位

**本轮生产优化：大规模 CPU 稀疏占用网格的按需完整 run 边界定位。** 依据 DESIGN §2.3、§8.2，接续 EC-274、EC-277、EC-279 和 EC-287。旧稀疏选择器先构造全部占用格的 int64 起点，分块结果与最终拼接数组同时存活，网格数接近点数时产生不必要的全量边界银行。EC-290 新增 `_cpu_sparse_rank_run_selection`：保留原精确 int64 rank 稳定排列，每65536个潜在边界分块比较（包含块首与前一记录的比较）；计数期间最多保留 capacity 个完整起点，超过容量释放缓存，仅保留每块边界计数。按原局部 CPU generator 对真实占用数执行同长度 randperm，选中序号排序后，使用块计数前缀定位所需起点与后继边界，只重放实际触及的块，跨零计数块及长 run 仍获得完整长度。首边界0及末尾 n 直接处理；全单点格由入选序号直接定位，无须重放。等/欠容量直接使用已收集完整边界，不提前随机抽格；原完整代表准入、精确补点、源身份、随机/完整回退、密集/CUDA 路径及正式网络、默认配置、数据/权重契约均保持不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。新增2项真实功能测试覆盖非连续存储、相邻宽整数键及 int64 最大值、跨块边界、零边界块、首末 run、全单点/长 run、等/欠/超容量、原 randperm 次数及长度、默认8192容量下330017个占用格的330017/400018个有效点（后者另有一条被 mask 排除的 NaN）、重合源记录及近坐标竞争。两组实际采样与原完整排序的 indices/points 位模式/mask 完全一致，外部 Torch RNG 未变化；新增2项先单独通过，强化宽整数键后完整 `python -m unittest -q tests.foundation_data.TestSampling` 执行63项，11.726s，0失败/错误/跳过，退出0。另用2000017条、1800000占用 rank、8192容量的人工整数银行与原 `_cpu_sorted_grid_offsets` + 原序号选段算法同进程比较，旧/新 first+length 的 SHA256 均为 `3afca6372832829302de115a2a355a65d9fd1585b1493d87520cd828285a4eef`；一次对照后交替三次中位0.071106s/0.083958s（不含共同 rank 排序）。旧边界分块结果和拼接输出同时存活的逻辑存储为28800000 bytes；新路径不构造该全占用数银行，边界缓存至多 capacity 个 int64，加每块计数、块大小工作区与 O(capacity) 请求/选段数组。新路径在该算例的局部计时较慢，属于明确的内存/时间折衷，非全链路加速证明。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0。

**剩余边界：** 自主选用原65536代表点块长作为边界块长，沿用原稀疏生产门槛（至少262144条且 capacity <= n//4）；不新增用户配置或容量限制。新实现仍需完整 int64 rank、稳定排列、原 randperm 和输入/网格；边界计数数组随块数增长，不能称全采样固定内存。高占用时可能重放全部边界块，真实时间及峰值 RSS 未测，不宣称所有分布普遍获益。原完整排序回退中的 `_cpu_sorted_grid_offsets` 保持原样。目标 Windows/Python3.11/PyTorch/NumPy、真实占用分布与块命中率、CPU 线程、回退成本、峰值 RSS、多 worker 及真实供数/P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-289 全部有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_rank_run_selection_exact_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_sparse_rank_run_selection_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

目标设备集中复查实际占用数、长 run/跨块/末块、稳定代表、原随机抽样、边界重放成本、真实峰值 RSS 及供数；无需逐轮分散验证。

## EC-291 · 大规模 CPU 密集占用网格的有界序号定位与计数银行提前释放

**本轮生产优化：大规模 CPU 密集占用网格的有界序号定位与计数银行提前释放。** 依据 DESIGN §2.3、§8.2，接续 EC-278 与 EC-290。旧密集选择器对完整 `bincount` 生成全部非零 rank 的 int64 索引，超容量仅使用少数入选 rank；计数数组仍随几何回放/排序存活。EC-291 新增 `_cpu_dense_occupied_selection`，对于跨度至少262144格且 capacity <= span//4 的密集计数银行，每65536格统计真实非零数，以块计数前缀定位原局部 CPU `randperm` 的同长度、同序号抽样，仅在所需块内展开非零位置；整段全占用时直接使用抽中序号，等/欠容量收集全部实际占用 rank 且不抽格。保留小跨度/高容量原向量化选择，保留原密集跨度上限及稀疏分流、完整代表点准入、近候选、补点、稳定源索引、全部回退与 CUDA 路径。选中完整长度复制后立即释放 int64 计数银行，再建布尔成员表或进行代表点几何重放/排序。不新增配置，不改变正式网络、采样种子、默认容量、训练公式、数据/权重契约和依赖。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。新增2项真实功能测试：非连续计数数组、跨块、空块、末块、非单位计数、全占用/空计数、等/欠/超容量、原 randperm 调用次数和长度；实际409600格密集归一化扫描及含空格、重合源记录、非等距竞争、非连续存储、mask 排除 NaN 的扫描，容量8192、合法分辨率128，与原完整稳定排序的 indices、points 位模式、mask 完全一致，外部 Torch RNG 未变化；弱引用核实计数银行在源记录物化之前已释放。最初两项专项执行2项通过（0.288s）；完善生命周期断言后，`python -m unittest -q tests.foundation_data` 执行86项（24.205s），0失败/错误/跳过，退出0。另对1048576格、912397占用、1089431总记录、8192容量的人工整数计数银行，同进程比较原 `flatnonzero` + 原 randperm 表达式与新真实 helper，选中 rank 完全一致，SHA256 `dd10b9c6d56789a38dedb5b03b7b65c12972f85c6905ba04ab2f91c115ef48ea`；一次对照后交替5次中位0.019523s/0.010236s（不含共同 bincount 及后续几何）。旧全占用 rank 索引为7299176 bytes；新路径使用每块计数前缀、块内非零索引和 O(capacity) 结果/请求，不生成全量占用索引。原 int64 histogram 在复制长度后提前释放（本例逻辑存储8388608 bytes）。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0。

**剩余边界：** 自主选择262144格、65536格块长和 capacity <= span//4 门槛，仅面向大跨度、低输出比例的合法 CPU 密集选择；默认32分辨率的常规归一化扫描保持原单次向量化占用发现，仍受益于计数银行生命周期缩短，但未测其端到端收益。仍需要原全量 rank、输入/网格、密集 bincount、原完整 randperm 及布尔成员表；块命中多时可能重新扫描全部计数银行，不能称固定内存或普遍加速。上述仅为人工计数银行局部比较，未测真实峰值 RSS 和整网供数速度。目标 Windows/Python3.11/PyTorch/NumPy、真实占用分布/密集跨度、线程、多个 worker 峰值 RSS、回放与完整回退及真实供数/P5 集中待验。本轮未重跑 `test_core` 全量、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-290 全部仍有效的目标待验保留。

## EC-292 · 大规模 CPU 空间采样完整排序回退的有界网格 run 定位

**本轮生产优化：大规模 CPU 空间采样完整排序回退的有界网格 run 定位。** 依据 DESIGN §2.3、§8.2，接续 EC-290/291。密集/稀疏占用优化被拒绝或整数网格盒无法无损编码时，完整稳定 XYZ 排序回退仍调用 `_cpu_sorted_grid_offsets`，把全部占用格起点逐块收集并拼接；超容量时还构造全部后继边界，实际只需少量入选 run。EC-292 将 EC-290 的边界选择提取为共用 `_cpu_sorted_run_selection`，精确接受一维 int64 rank 或原三轴 signed-int64 网格键（逐轴比较，不转换浮点、不作有溢出风险的相减）。对已经完成完整排序、至少262144有效点且 capacity <= n//4 的 CPU 回退，按原65536点块长计数跨块边界，只保留容量以内的起点或每块计数，按相同局部种子、真实占用格数及 randperm 序号定位入选完整 run 的起点和后继。全单点格直接用抽中序号；等/欠容量不抽格，完整代表点计算和稳定剩余总体补点保持原实现。无论 rank 是否可编码，已排序 run 内不删除或重排任何真实源记录，原近距精化、长 run 代表点、失败语义及全局输出顺序保持。原小扫描、高输出比例、CUDA、密集/稀疏准入与其它功能路径保持；稀疏 rank 选择复用同一内核。不新增配置、依赖、网络或训练/推理语义。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。新增3项真实功能测试：非连续三轴 int64 键/排序排列、int64 两端及相邻宽键、跨块长 run/零边界块、首末边界、等/欠/超容量和原随机次数；真实归一化宽盒 res=2**24、8192容量，300019个独立占用格，单点格与另外70001条重合/同格竞争记录、mask 排除 NaN、非连续输入；默认 res=32、8192容量下267768点偏斜占用真实拒绝、275000点欠容量真实拒绝，以及270336点等容量注入拒绝。与关闭新路径的 EC-291 完整边界基线逐项比较，源 indices、FP32 points 位模式及 mask 完全一致，局部 randperm 次数和总体长度符合原路径，外部 Torch RNG 未变化；旧 EC-290/291 两项实际扫描测试仍明确使用原全边界基线。首次3项专项通过（1.077s）；最终 `python -m unittest -q tests.foundation_data` 执行89项，28.508s，0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告未影响结果。

**剩余边界：** 本轮自主沿用262144点、65536边界块长、capacity <= n//4 的内部低输出比例门槛，保留原全量稳定排列、原网格/可用 rank、代表点计算及原完整 randperm。新路径不再为所有占用格构造起点和后继边界银行；旧起点拼接时块结果和最终数组的逻辑存储合计约16×G字节（G为实际占用格数），新路径的边界工作区随块数、capacity和固定块长增长。这不是整网固定内存证明，块命中多时可能重读全部边界块；未测本轮真实峰值RSS或速度收益，不宣称普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、真实占用与回退分布、极宽合法网格、重复/竞争源记录、多 worker 峰值 RSS/供数、真实默认容量/学习及 P5 集中待验。本轮未重跑全量 test_core、完整整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-291 全部有效目标待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_exact_grid_keys`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_dense_rejection_and_fill`
- `python -m unittest -q tests.foundation_data`（本轮实测通过）
- `python -m unittest -v test_core`（未重跑，统一待验）

## EC-293 · 大规模 CPU 空间均衡采样的超宽整数网格无损稳定排序

**本轮生产优化：大规模 CPU 空间均衡采样的超宽整数网格无损稳定排序。** 依据 DESIGN §2.3、§8.2，接续 EC-289/292。旧生产路径在网格盒无法无损编码为单一 int64 rank 时，先重复尝试一次全局 rank 检查，随后执行 XYZ 与三轴整数网格的六次 Torch 稳定排序。EC-293 扩展原 `_cpu_packed_point_order`：在至少262144点的既有 CPU 门槛内复用65536点分块 FP32 位键构造，以原三轴 signed-int64 网格列为独立主键、uint64 `(X,Y)` 与 uint32 `Z` 为次键，一次 `np.lexsort` 得到全局稳定顺序。不作浮点整数转换、不缩减网格范围、不删除重合记录；正负零仍数值等价，存储次正规数任一块出现即整体回原数值稳定排序。`_stable_point_order` 区分未计算 rank 和已经证明不可编码的 `None`，生产采样不重复构建；原窄/宽 rank、小扫描和 CUDA 路径、代表点距离精化、完整 run 边界、欠容量随机补点、局部 RNG、mask/padding 与真实源索引保持原契约。不新增配置、依赖或网络数学变更。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，OMP/MKL/OpenBLAS=2。输入真实生产源码在300017点归一化随机扫描、分辨率2**24、容量8192下确认 rank 不可编码，实际 rank 检查2次、原 XYZ 稳定排序入口1次，输出8192有效点。新增2项功能测试覆盖跨块及末块、非连续存储偏移、三轴 signed-int64 端点和大于2**53的相邻键、FP32 正常指数端点、正负零、重复键稳定源序、末块任一轴正负次正规数整体拒绝及已拒绝 rank 不重建；扩展既有采样测试覆盖超容量、等/欠容量、全量与 padding 的原排序参考，保留 EC-292 真实300019占用格宽盒扫描的旧完整排序与边界基线，实际单点/重复竞争及 mask 排除 NaN 情形确认一次 rank 检查、一次无损排序、原抽样长度、输出 indices/points 位模式/mask 及全局 RNG 一致。直接专项4项（含既有2项）通过（0.669s）；最终 `python -m unittest -q tests.foundation_data.TestSampling` 实际执行70项（9.374s），0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告未影响 unittest。

**剩余边界：** 本轮自主选择超宽盒稳定排序为唯一 EC，沿用原262144点启用门槛与65536点编码块长；原三轴网格存储、额外12N字节物理位键、完整排序排列及 NumPy 内部工作区仍随 N 增长，不保证固定内存或普遍加速。未实测真实大扫描耗时/峰值RSS、NumPy不同平台排序内部资源、晚发次正规数回退成本，目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用分布、多 worker 供数和 P5 集中待验。本轮只重跑采样类，未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、目标 CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-292 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_packed_unencodable_grid_exact_order`
- `tests.foundation_data.TestSampling.test_cpu_packed_unencodable_grid_late_subnormal_fallback`
- `tests.foundation_data.TestSampling.test_cpu_packed_sampling_preserves_actual_draws`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-294 · 大规模 CPU 超宽整数网格的按需完整入选 run 排序

**本轮生产优化：大规模 CPU 超宽整数网格的按需完整入选 run 排序。** 依据 DESIGN §2.3、§8.2，接续 EC-292/293。输入版本在不能构造无损 int64 rank 的超宽盒上，仍先对全扫描建立物理坐标位键并排序。EC-294 新增 `_cpu_select_unencodable_over_capacity`：至少262144个有效 CPU 点且 capacity <= n//4 时，直接对三轴 signed-int64 网格列执行稳定 `np.lexsort`，复用精确分块 `_cpu_sorted_run_selection`，以原局部种子及真实占用格数抽取相同网格序号。仅在超容量且完整入选记录总数 <= n//4 时采用新路径；入选格全部为单点时直接返回原格序源索引，否则展开完整入选 run，释放全量网格排列，用精确紧凑格序号及物理 XYZ 稳定排序，再执行既有向量化/分块代表点与近距精化内核。中心始终来自原三轴网格键；不缩窄整数坐标，不删重复记录，不改精度、种子、容量或模型。等/欠容量、高入选密度、小扫描与 CUDA 保留原完整排序路径；EC-293 无损排序仍为完整回退。回退时试探抽格使用独立 generator，不消费外部 RNG，正式抽样与原路径一致。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。输入真实生产代码在350017点归一化随机扫描、分辨率2**24、容量8192下，确认 rank 不可编码且全量物理排序350017行；新路径在同一进程、同输入及同种子下不调用全量物理排序，indices、FP32 points 位模式、mask 完全一致，indices SHA256 `c1fbf61f451eda5fb79028dc3fa3f042f6a7f7355804049d6103ae4b6c3808ce`。各一次对照后交替3次局部端到端 CPU 采样中位0.201258s/0.128971s（原/新）。新增2项实际功能测试，覆盖300021个归一化占用格、单点格、重合记录、等距与非等距竞争、非连续存储、mask 排除 NaN、完整入选格序号、次正规数和正负零、等/欠容量与高密度回退、缩小块长后的跨块及长 run、局部 RNG 隔离；原 EC-292/293 宽盒完整排序专项显式保留回退覆盖。初始3项专项通过（1.044s）；强化竞争与分块覆盖后，最终 `python -m unittest -q tests.foundation_data.TestSampling` 实际执行72项（9.578s），0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告未影响 unittest。

**剩余边界：** 本轮自主选择超宽盒低入选密度排序为唯一 EC，沿用262144点启用门槛与稀疏选择的 n//4 密度预算，不新增配置或依赖。仍需完整三轴整数网格、一次全扫描整数排列、原完整 randperm、NumPy 内部排序工作区及与完整入选记录数成比例的紧凑格序号/XYZ 排序工作区；不能称固定总内存。等/欠容量及高密度拒绝可能多一次整数排序及局部抽样试探，未实测其成本、真实工业扫描峰值RSS或跨平台总体速度，不能将单个人工宽盒算例外推到默认分辨率或整网。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用分布、低密度/回退分流、多 worker 峰值RSS/供数与 P5 集中待验。本轮只重跑采样类，未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、目标 CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-293 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unencodable_selected_runs_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-295 · 大规模 CPU 超宽整数网格高密度与等容量的完整 run 分块稳定排序

**剩余边界：** 本轮自主选择宽网格高密度及等容量的完整 run 工作块排序为唯一 EC，沿用现有65536点代表预算与262144点准入，内部选用8192点的位键排序门槛。仍需全量三轴整数网格、完整整数排列及 NumPy 整数排序工作区，超容量仍按原 randperm；只是将成功路径的物理排序与代表工作区约束到完整 run 块，不代表整个采样固定总内存。欠容量、任一入选超长 run、普通小扫描及 CUDA 等既有路径不改；拒绝可能重复整数/物理排序。未测真实工业扫描性能或峰值 RSS，不将人工宽网格结果外推到默认分辨率或整网。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用/回退分流、多 worker 内存与供数、P5 统一待验。本轮只重跑采样类，未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-294 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unencodable_dense_complete_run_blocks_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_blocks_numeric_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selected_runs_actual_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-296 · 大规模 CPU 超宽整数网格欠容量的完整 run 分块精确补点

**剩余边界：** 本轮自主选择超宽整数网格欠容量的完整 run 补点为唯一 EC，沿用原262144点准入、n//4 容量限制、65536点工作块、8192点位键排序门槛；不扩展至超长 run 或其他平台。成功路径仍需全量三轴整数网格、完整整数排列、NumPy 整数排序工作区、原完整 randperm 及 O(capacity) 前缀/输出；仅物理排序、代表及块内补点工作区有界，不声称总内存固定。超长 run 在补点抽取前回退，普通小扫描、可编码网格、CUDA 及 n<=capacity 原路径不变。未测真实工业扫描峰值 RSS、速度、全量 randperm 的资源峰值或回退成本；不将人工宽盒结果外推到默认分辨率或整网。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用与回退分布、多 worker 供数及 P5 统一待验。本轮未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-295 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unencodable_under_capacity_complete_run_fill_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_fill_boundaries_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_exact_complement`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-297 · 大规模 CPU 可编码稀疏整数网格拒绝筛选后的完整 run 分块回退

**剩余边界：** 本轮自主选择可编码稀疏网格的完整 run 分块回退为唯一 EC；延用262144点准入、n//4 输出比例、65536点物理块及8192点块内位键门槛。已有稳定 rank 排列、网格与 rank 银行、原完整 randperm、NumPy 整数排序工作区仍随输入增长；不声称固定总内存。等/欠容量短 run 的近筛选尝试期间，为复用失败后的排列，会较原提前释放策略多保留约8N字节整数排列；超长 run 仍按原策略提前释放，成功的近筛选结果仍优先使用。该内存取舍、真实工业扫描占用/拒绝比例、峰值 RSS/速度、多个 worker 供数、FTZ/DAZ、目标 Windows/Python3.11/PyTorch/NumPy 及 P5 集中待验，不将人工细网格结果外推为默认分辨率或整网加速。本轮未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-296 全部有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_complete_run_fallback_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_sparse_complete_run_fallback_overlong_and_under_rejection`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_exact_capacity_near_replay_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-298 · 大规模 CPU 密集占用网格拒绝筛选后的完整 run 分块回退

**剩余边界：** 本轮自主选择密集占用网格的完整 run 分块回退为唯一 EC；沿用262144点门槛、n//4容量限制、65536点工作块及原密集高密度 total*4>n*3 门槛。仍有完整 grid/rank、失败后新建的 O(N) 整数排列、NumPy 排序内部工作区及原 randperm；仅物理排序工作区有界，不宣称固定总内存或实测速度/RSS收益。成功近候选不多保留 O(N) 排列，但等容量路径多保留 O(capacity) 长度记录；过长 run 保留原回退，普通非高密度超容量仍按原紧凑完整入选排序。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实工业占用与拒绝比例、整数排序和回退成本、多 worker 峰值 RSS/吞吐及 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-297 全部有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_dense_complete_run_fallback_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_dense_complete_run_fallback_rejection_and_near_priority`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_dense_rejection_and_fill`
- `tests.foundation_data.TestSampling.test_cpu_packed_large_scan_default_policy`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_default_large_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-299 · 大规模 CPU 超长完整网格 run 的代表点有界归约

**剩余边界：** 本轮自主选择无补点超长 run 的有界代表点归约为唯一 EC，沿用262144点大扫描准入、n//4 容量限制、65536点代表预算、65536点精化预算、8192点局部位键门槛及原密集/稀疏/宽网格选中密度门槛。仍有 O(N) grid/rank、稳定整数排列、NumPy 内部工作区及原 over-capacity randperm；只将物理排序/代表精化的单工作块约束在既有预算，不声称总内存固定。不同候选块的重复族可能重复精化；可编码稀疏等容量超长 run 为失败后复用排列，在近筛选期间较 EC-298 多保留约8N字节整数排列（成功仍优先近候选）。正补点超长 run 保留原回退。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实扫描占用/近候选与超长 run 分布、候选局部排序/重复精化成本、多 worker 峰值 RSS/吞吐及 P5 集中待验；不宣称实测速度或峰值 RSS 收益。未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-298 全部有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unsorted_long_run_exact_representative`
- `tests.foundation_data.TestSampling.test_cpu_unsorted_long_run_production_selectors`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_blocks_numeric_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_fill_boundaries_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_dense_complete_run_fallback_rejection_and_near_priority`
- `tests.foundation_data.TestSampling.test_cpu_sparse_complete_run_fallback_overlong_and_under_rejection`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-300 · 大规模 CPU 欠容量超长网格的精确补点按需物理排序

**剩余边界：** 本轮自主选择欠容量超长 run 的精确补点为唯一 EC，沿用262144点大扫描准入、n//4 容量限制、65536点代表及位键构造工作块、原精化预算和8192点局部位键门槛。完整 grid/rank、稳定整数排列、原 randperm 和 NumPy 排序内部工作区仍可能为 O(N)；实际触及的超长 run 仍需 O(L) 物理键及局部排列，极端单格可以接近整个扫描，次正规数数值回退需要 O(L) 标量和排列，故不宣称固定总内存或已实测速度/RSS 收益。稀疏欠容量超长 run 在可准入近筛选期间可能较 EC-299 多保留约8N字节稳定整数排列。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实扫描占用与补点触及分布、峰值 RSS/吞吐、多 worker 供数及 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习。EC-01 至 EC-299 所有有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_indexed_long_run_physical_order`
- `tests.foundation_data.TestSampling.test_cpu_long_run_fill_touched_and_untouched_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_dense_complete_run_fallback_rejection_and_near_priority`
- `tests.foundation_data.TestSampling.test_cpu_sparse_complete_run_fallback_overlong_and_under_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_under_capacity_complete_run_fill_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_fill_boundaries_and_rejection`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）


## EC-301 · JSON/PLY 结果文件的单文件原子发布

- [x] 复现有限输入但不可表示角点导致 PLY 最终路径残留仅 header 的207字节损坏文件；修复后仍明确抛出数值错误，但不发布残缺最终文件。
- [x] JSON、实体 PLY、输入 XYZ PLY 共用同目录唯一临时文件；完成写入、flush、fsync 后无覆盖发布。验证写入异常清理自有临时文件、目标在预检查后被竞争创建时保留对方内容、临时名连续冲突不删除已有文件。
- [x] 直接相关 `tests.inference_exports` 11项、`tests.geometry_metrics` 57项、`tests.training_cli` 6项，合计74项；其中 TensorBoard 事件读回1项因缺依赖跳过，0失败/错误。
- [ ] Windows 原生 `os.rename` no-replace 分支、Windows 文件权限/同步、POSIX 不支持 hard-link 的网络/特殊文件系统、断电持久性及第三方 PLY 软件待目标环境验证。该实现只保证单文件原子发布，不提供跨文件事务；先前成功发布的完整文件不会因后续文件失败而删除，`run.json` 仍最后发布。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_vertex_range_recovery_and_true_overflow`
- `tests.inference_exports.TestPLYGeometry.test_atomic_result_publication_failure_and_late_conflict`
- `tests.inference_exports.TestPLYGeometry.test_ply_writer_failure_does_not_publish_partial_file`
- `python -m unittest -q tests.inference_exports`
- `python -m unittest -q tests.geometry_metrics`
- `python -m unittest -q tests.training_cli`

## EC-302 · 训练权重首次原子发布与既有模型保全

本轮自主选择首次 checkpoint 原子发布为唯一 EC；原规范 os.replace 继续用于已拥有文件的更新，首次采用不覆盖原语落实新 run 目录保护。Windows 原生 rename、文件同步及权限、POSIX 不支持 hard-link 的特殊/网络文件系统、断电持久性与实际并发进程待验。本轮以 fsync 插桩在真实文件系统构造确定性竞争，不宣称并行压力实测；POSIX hard-link 已发布后若临时别名删除失败保留完整权重并告警（该异常分支本轮未注入）。不提供跨文件事务、通用目录锁或已拥有路径遭外部替换时的原子身份比较；假定 run 目录由本 run 独占管理。全量 test_core、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、真实数据库学习及 P5 统一待验；EC-01 至 EC-301 全部有效待验保留。

专项入口：

- `tests.checkpoint_files.TestCheckpointFiles.test_first_checkpoint_publication_preserves_late_competitor`
- `python -m unittest -q tests.checkpoint_files`（本轮实测8项通过）
- `python -m unittest -v test_core`（统一待验）

## EC-303 · 独立评价共享结果目录的来源一致性保护

本轮自主选择共享独立评价结果目录为唯一 EC。两种评价入口共享 `metrics.json`，因此 checkpoint 评价也将 `reference.ply` 视为保留名称（此前仅检查 metrics.json）。仅在兼容本协议且不外部修改标记/目录的调用之间互斥；不是通用目录锁、跨文件事务或非合作进程防护。普通异常和取消清理自有标记；进程被强制终止、断电或删除权限错误可能留下标记，须确认无活动评价后人工移除或改用新目录；不自动抢占或删除旧标记，不自动删除已发布的参考文件。清理异常告警分支、实际多进程竞争压力、Windows 原生 O_EXCL/权限、特殊/网络文件系统、断电持久性、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、第三方 PLY、真实数据库学习及 P5 统一待验。本轮未重跑全量 test_core；EC-01 至 EC-302 全部有效待验保留。

统一专项入口：

- `tests.geometry_metrics.TestIndependentGeometryCLI.test_competing_json_evaluations_preserve_reference_provenance`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_evaluation_reservation_failure_retry_and_existing_marker`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_reservation_rechecks_after_previous_owner_releases`
- `tests.checkpoint_files.TestCheckpointFiles.test_independent_checkpoint_and_json_share_output_reservation`
- `python -m unittest -q tests.geometry_metrics tests.checkpoint_files tests.inference_exports`（本轮实测80项通过）
- `python -m unittest -v test_core`（统一待验）

## EC-304 · 训练 run 目录独占归属与 best/last 来源一致性

**剩余边界：** 本轮自主选择训练目录归属为唯一 EC。新增永久归属 JSON 为普通 run 元数据，不是模型权重字段、训练恢复状态或可抢占租约。成功构造 writer 即消耗此新 run 目录，即使尚无日志或权重，也应另选新目录；不自动移除成功归属记录。普通认领失败及取消尝试删除本次创建的记录；强制终止或清理权限失败可能遗留记录，安全拒绝复用。仅保证兼容本协议且不外部修改目录/归属文件的调用；不保证跨文件事务、非合作写入者防护或断电持久性。Windows 原生独占创建、特殊/网络文件系统、实际多进程竞争压力、清理失败分支、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、第三方 PLY、真实数据库学习与 P5 待统一验证。未重跑全量 test_core；保留 EC-01 至 EC-303 全部有效待验。

统一专项入口：

- `tests.checkpoint_files.TestCheckpointFiles.test_training_owner_claim_is_exclusive_and_permanent`
- `tests.checkpoint_files.TestCheckpointFiles.test_training_owner_failed_claim_does_not_remove_foreign_files`
- `tests.checkpoint_files.TestCheckpointFiles.test_real_update_publication_and_detached_model_roundtrip`
- `tests.training_cli.TestTrainingCLI.test_cli_rejects_directory_claimed_by_direct_training_callback`
- `python -m unittest -q tests.checkpoint_files tests.training_cli`（本轮实测18项，17通过、1跳过）
- `python -m unittest -v test_core`（统一待验）

## EC-305 · 独立推理结果命名空间独占与重复生成阻断

**剩余边界：** 本轮自主选择推理输出命名空间独占为唯一 EC。预留标记仅在本次推理期间存在，不是永久 run 归属、全目录锁或跨文件事务；评价使用独立标记，允许两种互不冲突的结果名共存。正常失败/取消清理自有标记，已有完整文件始终保留；强制终止或清理权限错误可能遗留标记，仅确认无活动推理后人工移除，或另选目录；已有结果名仍阻止复用。仅保证合作调用，不防护外部替换目录/标记、非合作写入者，不保证多文件事务、断电持久性或不同目录并行推理的全局 Torch 状态隔离。Windows 原生 O_EXCL/rename、特殊/网络文件系统、真实多进程竞争与清理失败分支、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、第三方 PLY、真实数据库学习与 P5 统一待验。本轮未重跑全量 test_core 或完整 CLI/训练，不将 CPU 局部回归视作目标验收；保留 EC-01 至 EC-304 全部有效待验。

统一专项入口：

- `tests.inference_exports.TestRealInference.test_competing_inferences_rejected_before_model_load`
- `tests.inference_exports.TestRealInference.test_inference_reservation_rechecks_after_prior_publication`
- `tests.inference_exports.TestRealInference.test_inference_reservation_failure_retry_and_partial_publication`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics.TestIndependentGeometryCLI tests.checkpoint_files.TestCheckpointFiles.test_independent_checkpoint_and_json_share_output_reservation`（本轮等价范围实测23项通过）
- `python -m unittest -v test_core`（统一待验）



## EC-306 · 大型预测 JSON 流式原子写入

- Linux/Python 3.13 CPU 已验证严格 JSON 字节格式与旧 `json.dumps` 输出完全一致、中文保持 UTF-8 原文、字段顺序/缩进/换行不变；序列化中途 NaN 失败会删除私有临时文件且不发布目标。
- 40,000条合成板件、18,337,887字节文档的 `tracemalloc` 序列化额外分配峰值由36,684,006字节降至61,509字节；这只度量预先构造文档后的 Python 临时分配，不是 RSS 或整进程内存。单次 CPU 微测显示流式编码耗时增加，真实超长生成端到端权衡待测。
- 仍保留 `prediction_document()` 的完整 Python 字典/patches 列表，整体文档内存仍随板件数增长；不宣称固定总内存。目标 Windows/Python3.11、磁盘满/权限/文件系统、第三方 JSON 消费端、实际超长板件、CUDA/BF16、真实数据与 P5 待统一验收。全量 `test_core` 未重跑。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_json_result_streams_without_full_encode_and_preserves_bytes`
- `tests.inference_exports.TestPLYGeometry.test_json_stream_failure_cleans_partial_temporary_file`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files`（本轮87项通过）

## EC-307 · 大型预测板件记录有界分批 JSON 原子导出

- 本轮已完成独立推理直接写入有界批次的 Schema-1 预测记录，保持旧 JSON 逐字节格式；兼容空板、全部终止状态及失效几何拒绝。CPU 直接相关19项测试通过。
- 20,000条合成板件、8,385,149字节 JSON 与原物化文档+流式写入路径逐字节一致。预先加载依赖并构造 FP64 参数数组后，tracemalloc 导出阶段额外分配峰值从22,063,459字节降至310,360字节（98.59%下降）；单次启用 tracemalloc 的计时约1.848s→0.973s，仅为合成微测，不代表真实吞吐或 RSS。
- 本轮只消除完整 Python 板件文档与整份序列化文本的额外保留；`GenerationResult.plates`、`parameters_from_plates()` 的完整 FP64 参数银行及 `_parameters()` 的校验/必要类型提升仍随板件数增长，不宣称全流程固定内存。目标 Windows/Python3.11/CUDA/BF16、真实超长生成的端到端 RSS/耗时、磁盘满/权限、特殊文件系统、第三方 JSON/PLY、真实数据库学习及 P5 待统一验证。未重跑全量 `test_core`、完整训练或其他模块回归；EC-01 至 EC-306 全部有效待验保留。

统一专项入口：

- `tests.inference_exports.TestPLYGeometry.test_prediction_writer_preserves_schema_bytes_and_order`
- `tests.inference_exports.TestPLYGeometry.test_prediction_writer_consumes_bounded_batches`
- `tests.inference_exports.TestPLYGeometry.test_prediction_writer_validation_and_atomic_failure`
- `tests.inference_exports.TestRealInference.test_competing_inferences_rejected_before_model_load`
- `python -m unittest -q tests.inference_exports`（本轮19项通过）
- `python -m unittest -v test_core`（统一待验）

## EC-308 · 独立推理板件快照有界转换与共享批次导出

- Linux/Python 3.13 CPU 已验证 `write_inference_geometry_exports()` 直接消费 CPU FP32 Plate 快照，以最多4096板件一个临时 FP64 参数块，同时写入 Schema-1 JSON、实体 PLY 与可选中面 PLY；JSON 最多128条编码一批。20,000条合成板件的三个输出与旧完整参数银行路径逐字节一致。
- 导出组先将所有请求文件写入各自同目录私有临时文件并 flush/fsync，再按 JSON、实体、中面顺序逐个无覆盖发布。写入阶段失败不发布几何最终文件；若发布阶段晚发目标冲突，先前已发布的完整文件保留，未发布临时文件清理。仍不是跨文件事务；`run.json` 在该组及可选 XYZ 发布后最后写入。
- 20,000条合成板件的导出阶段 Python 分配峰值16,532,864→3,704,932字节（tracemalloc，降低77.59%）；同次耗时1.910s→1.687s，未跟踪单次计时0.448s→0.438s。只统计 Python 分配，不是进程 RSS，CPU 微测不代表真实网络生成或目标设备性能。
- `tests.inference_exports tests.geometry_metrics tests.checkpoint_files` 96项全部通过；推理/导出模块25项通过。未重跑全量 `test_core`、完整训练、目标 Windows/Python3.11/CUDA/BF16、真实超长推理、第三方 PLY/JSON 消费端、磁盘满/权限/特殊文件系统及 P5。`GenerationResult.plates` 仍随板数增长；正式评价仍保留全量 `parameters_from_plates()`，只消除独立推理导出阶段的全量 FP64 银行。

统一专项入口：

- `tests.inference_exports.TestPLYGeometry.test_combined_inference_exports_reuse_chunks_and_match_legacy_bytes`
- `tests.inference_exports.TestPLYGeometry.test_combined_inference_export_failure_and_late_conflict`
- `tests.inference_exports.TestRealInference.test_inference_exports_cpu_snapshots_without_full_parameter_bank`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files`（本轮96项通过）
- `python -m unittest -v test_core`（统一待验）


## EC-309 · 固定评价 FP64 参数银行直接构建与评分前快照释放

- CPU 已验证一次分配四个最终 FP64 字段数组、逐板精确提升、ADD 顺序、空序列、独立存储、非连续源、FP32 负零/次正规及宽范围、逐板取消与非法 Plate 拒绝；实际 RGFormer ADD/EOS 与 CPU 几何评分入口快照释放专项通过。
- 20,000个合成板件原新数组逐字节一致，转换阶段 tracemalloc 峰值16,533,376→2,401,764字节（降低85.47%），最终银行2,400,000字节。原快照预先构建；不代表真实进程 RSS 或目标吞吐。单次计时仅为合成微测。
- 直接相关功能回归：103项测试，102通过、1项目标 CUDA BF16 跳过，0失败/错误，45.198s，退出码0。目标 Windows/Python3.11/CUDA/BF16、真实长序列转换和评分端到端 RSS/耗时、资源异常、真实数据库学习、全量 `test_core` 与 P5 按正式规范统一待验。最终 FP64 参数银行仍随板数增长，转换期间原快照仍存在，生成阶段、评分工作区和参考几何内存不变；不宣称总内存固定。EC-01 至 EC-308 全部有效待验保留。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_snapshot_promotion_direct_bank_preserves_stored_bits`
- `tests.geometry_metrics.TestSurfaceMetrics.test_snapshot_promotion_cancellation_and_invalid_late_plate`
- `tests.fixed_evaluation.TestFixedEvaluation.test_real_eos_snapshots_released_before_scoring`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation tests.inference_exports`
- `python -m unittest -v test_core`（统一待验）


## EC-310 · Schema-1 几何 JSON 参数银行直接构建与生产消费路径精简

- 49项直接相关 CPU 功能测试执行，48通过、1项 CUDA BF16 目标环境跳过，0失败/错误，25.911s，退出码0。新增4项专项通过，覆盖存储位模式（负零、次正规、极宽有限值）、默认完整文档兼容、非 patches 元数据、空预测、晚发非法记录与重复 ID/键/数字的严格拒绝、实际训练/固定评价 Dataset 目标一致，以及独立评价指标/参考 PLY 字节一致。
- 20,000板件、8,575,924字节合成预测 JSON：四字段输出 SHA256 逐项相同；tracemalloc 读取峰值41,833,021→31,300,724字节（降低25.18%），返回时跟踪存量25,128,369→2,416,152字节（降低90.38%）；新默认完整 document 路径峰值同为31,300,724字节、返回时25,123,697字节。旧/新完整/新精简的单次跟踪耗时2.017/1.874/1.735秒。该测量是预加载依赖后的合成文件读取 Python 分配，不是 RSS、真实 worker 吞吐或实际模型学习收益。
- 标准库 JSON 仍一次读取、解析完整文档；解码峰值、patch_id 去重集合与最终参数银行仍随板数增长，未实现流式解析或恒定总内存。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_json_direct_arrays_and_compact_document`
- `tests.foundation_data.TestStrictData.test_compact_geometry_json_rejects_late_invalid_records`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-311 · Schema-1 几何 JSON 有界流式解码与分块参数构建

- 52项直接相关功能回归，51通过、1项目标 CUDA BF16 跳过，0失败/错误，31.282s，退出码0。新增3项专项通过：逐字符读取、任意顶层字段顺序、跨块引号/反斜杠/Unicode/数字、跨数值块、超读取块单值、晚发非法 UTF-8/重复键/非法数字/容器/尾部拒绝；既有完整文档与精简文档位级一致、真实 Dataset/固定评价及独立 JSON 评价/参考 PLY 测试通过。独立 TestStrictData 14项通过（1.451s）。环境无 CUDA；非项目 spreadsheet runtime startup 警告未影响测试退出。
- 20,000板件、8,916,399字节合成预测 JSON，EC-310 与 EC-311 的四字段 SHA256 逐项相同、非 patches 元数据相同。tracemalloc 读取峰值40,630,724→5,731,408字节（降低85.89%），返回时跟踪存量2,416,433→2,412,771字节；单次跟踪耗时2.079→1.6002秒，未跟踪单次耗时0.2752→0.2876秒。只统计合成文件读取阶段的 Python 跟踪分配，不是进程 RSS 或真实吞吐，不宣称速度提升。
- 最终 FP64 参数银行、暂存数值块、patch_id 去重集合随板数增长；单个极大板件或非 patches 元数据值仍需完整解码和保留相应值，异常未闭合容器可能扫描至 EOF。普通精简路径不再物化完整板件文档；不保证总内存恒定。多重错误的首次报告顺序可因逐板校验而改变，仍拒绝非法输入，不返回部分结果。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

统一专项入口：

- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_split_tokens_and_metadata_order`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_large_value_and_late_syntax`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_rejects_strict_json_grammar`
- `tests.foundation_data.TestStrictData.test_geometry_json_direct_arrays_and_compact_document`
- `tests.foundation_data.TestStrictData.test_compact_geometry_json_rejects_late_invalid_records`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-312 · 独立推理完整 XYZ 私有暂存与全扫描早释放

- **实测与验证状态：** Linux / Python 3.12.16 / NumPy 2.3.5（当前无 PyTorch）。对原新纯 NumPy/标准库 XYZ 写入源码节点做隔离执行，合成2,000,000点（原银行24,000,000字节），两个 PLY 均48,000,212字节且 SHA256 相同。输入已预建，tracemalloc 写入阶段额外分配峰值6,001,191→204,991字节（降低96.58%）；同次跟踪耗时0.1619→0.0671秒，仅为合成单次文件写入测量，非 RSS、真实推理或目标设备性能。阶段上下文进入后源 NumPy 数组与非连续视图可实际释放；未发布退出、取消、晚发冲突、非法末块、fsync/序列化失败及严格 JSON 原字节兼容得到局部证据。五项实际纯 NumPy/标准库测试方法隔离运行通过（0.072s），源码语法编译通过。新增两项真实模型推理专项及增强原采样失败诊断回归；普通 `python -m unittest -q tests.inference_exports` 因 `ModuleNotFoundError: No module named 'torch'` 在导入阶段阻塞，未执行整网、PyTorch Tensor 实际存储释放、真实 ADD/EOS 或 CUDA 回归；不把隔离测试当成完整工程测试。
- 目标运行时验证：运行新增四项专项及增强的原采样失败/导出失败回归，核对真实 torch CPU Tensor 底层存储在进入生成前释放，开启/关闭完整输入导出时采样、真实 ADD/EOS、终止诊断、预测和 run.json 格式不变；原 TXT 在读取后改变时完整 PLY 仍对应该次读取。执行整个推理导出模块及直接相关评价、权重、生成测试。
- 对目标 Windows/NTFS、Python3.11、PyTorch2.10.0 cu128、真实大点云：测量读取/采样阶段、采样后的 CPU 原始银行寿命、进程 RSS/设备资源、磁盘缓存及完整 PLY 的早期写入成本；分别开启/关闭 export_input_xyz。输出应与同权重/同配置/同输入基线一致，不把合成 writer 分配当成端到端收益。
- 验证临时文件创建/写入/flush/fsync 失败、权限/磁盘满/晚发最终名、输出组失败、KeyboardInterrupt 与硬杀进程的私有文件/标记处置；不得覆盖竞争者或发布虚假 run.json；仍为逐文件发布而非跨文件事务。保留真实 CUDA/BF16、第三方 PLY、真实数据库学习、完整 `test_core` 和 P5。
- **剩余边界：** 读取、空间采样阶段仍需完整 FP32 原始点云及原有采样工作区；本轮取消的是采样后持续持有的全量银行，不保证进程 RSS 立即返还或端到端无 OOM。启用完整输入导出时，约每点24字节的私有 PLY 在生成期间占用磁盘，I/O 与 fsync 提前到采样/生成之前；输入 PLY 写入失败现在直接作为序列化/准备失败终止，不执行生成或发布预测文件（有意提前失败，正常输出及生成计时不变）。逐文件原子性不等于跨文件事务；强制杀进程可能遗留私有暂存与独占标记。真实 Windows/Python3.11/PyTorch2.10.0 cu128、实际 CPU/GPU 推理与源存储释放、文件系统/空间/取消、长扫描 RSS 与用时、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留全部历史有效待验。

统一专项入口：

- `tests.inference_exports.TestPLYGeometry.test_staged_xyz_preserves_bytes_and_releases_source`
- `tests.inference_exports.TestPLYGeometry.test_staged_xyz_failure_or_abandonment_has_no_partial_publication`
- `tests.inference_exports.TestRealInference.test_inference_releases_full_scan_before_real_generation`
- `tests.inference_exports.TestRealInference.test_input_stage_failure_precedes_generation_and_late_conflict_is_exclusive`
- `tests.inference_exports.TestRealInference.test_failure_exit_codes_and_preparation_diagnostics`
- `tests.inference_exports.TestRealInference.test_inference_reservation_failure_and_group_export_retry`
- `tests.inference_exports.TestPLYGeometry.test_atomic_result_publication_failure_and_late_conflict`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files tests.generation`
- `python -m unittest -v test_core`


## EC-313 · 几何 JSON 板件 ID 精确区间去重

本轮已执行实际 PyTorch CPU 直接相关 67 项测试（全部通过，无失败、错误、跳过），并完成 50,000 板件原新精简读取结果位级一致性比较。EC-312 历史无 torch 导入阻塞在本轮通过完整 `tests.inference_exports` 得到 CPU 补验；保留其历史原始证据，不再要求把该 CPU 专项作为从未运行处理。下列仍待最终统一实测：

- 目标 Windows/Python3.11 及实际 PyTorch/CUDA 环境运行统一 test_core，保留全部历史失败、跳过及未测边界。
- 使用真实参考和预测 JSON（连续、逆序、乱序、离群起始、稀疏 ID 与缺省混合），在实际长序列规模比较基线和当前读取器的峰值 RSS、耗时与参数/元数据精确一致性；重复/非法 ID 在文件末尾必须拒绝。单一区间无法压缩任意稀疏 ID，且非空稀疏集合底层容量可能暂留；不得承诺所有分布常量空间。
- 真实几何评价、监督数据入口、数据库学习与 P5；继续保留 EC-312 实机文件系统、磁盘压力、强制取消、完整 PLY、实际大扫描 RSS/用时及 CUDA BF16 等未验项。

本轮专项：

- `tests.foundation_data.TestStrictData.test_geometry_patch_id_tracker_preserves_exact_set_semantics`
- `tests.foundation_data.TestStrictData.test_geometry_json_patch_ids_sparse_bridged_and_optional`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.inference_exports`


## EC-314 · 几何 JSON 跨读取块的完整数字判定

已完成生产修复与真实 CPU 直接相关57项回归（56通过、1环境跳过、0失败/错误）。原基线在实际65536字符边界对合法有限科学计数值产生 FP64 范围/整数位数异常，修复后两例均成功。训练与固定评价实际 Dataset 的参考 FP64/训练 FP32 一致性已通过。下列事项集中最终验证：

- Windows/Python3.11 下运行新增专项，核对本机整数词法限制、跨读取块的科学计数/小数及正常生产文件；真正非有限/非法数值和重复键仍须拒绝，不应修改全局 Python 整数转换限制。
- 使用真实参考/预测文件和真实 worker 配置核对读取、数据供给及实际评价；极长单个数字或元数据值仍可能消耗相应存储，异常重读有额外 framing，未承诺性能改善。
- 完整 test_core、目标 CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、P5 及全部此前有效待验继续保留。

专项入口：

- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_complete_numeric_token_before_range_check`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_numeric_retry_still_rejects_invalid_values`
- `tests.foundation_data.TestSnapshot.test_datasets_accept_complete_cross_block_scientific_number`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`

## EC-315 · 训练参考几何 FP32 分块直建

已完成生产优化及67项真实 CPU 直接相关回归（65通过、2环境跳过、0失败/错误）；50,000板件原新实际训练转换位级一致，合成跟踪峰值降低49.70%。本轮未重跑完整 test_core，不代表真实数据库学习或目标设备验收。

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128 上复验实际训练读取、worker spawn、pin_memory/供数、FP64→FP32 的存储位模式、末块及严格晚发错误。参考 FP64 的固定/独立评价不得退化为 FP32。
- 在真实不同板数、实际 worker 数及大参考文件上比较原新读取、进程峰值 RSS、供数与训练吞吐，核对 FP32 目标与实际 loss/更新；合成跟踪内存不能代替目标资源测量。
- 训练最终 FP32 银行及拼接前 FP32 分块仍随板数增长；单个大 JSON 值、稀疏 ID、非 patches 元数据仍有原内存成本。仅消除训练完整 FP64 银行与其拼接开销，不宣称总内存固定或真实长序列训练无 OOM。固定/独立评价保持完整 FP64 参数银行。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、实际多 worker RSS/供数、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 及 P5 统一待验；全部历史有效待验保留。

统一专项入口：

- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.foundation_data.TestSnapshot.test_training_scan_cache_reuses_only_fixed_scan`
- `tests.foundation_data.TestSnapshot.test_datasets_accept_complete_cross_block_scientific_number`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation tests.full_workflow tests.training_cli`
- `python -m unittest -v test_core`（统一待验）


## EC-316 · 几何 JSON 参数银行逐字段组装与晚发校验

本轮完成生产实现及真实 CPU 直接相关69项回归（67通过、2环境跳过、0失败/错误），全部原新合成读取四字段位级一致。完整 test_core 未重跑。

- 目标 Windows/Python3.11/PyTorch2.10.0 cu128 复验逐字段最终组装、实际源存储寿命、尾块、训练转换、晚发 JSON/元数据错误、空预测及固定/独立评价原始精度。
- 实际大参考/预测、不同板数、真实 worker spawn 和供数，比较峰值 RSS、读取耗时及训练吞吐。特别复验大体积末尾元数据时源块驻留的权衡；合成微测的跟踪峰值不能替代实际 RSS。单次跟踪耗时略增，不宣称提速。
- 最终参数及源块仍随板数增长；合并某一字段时该字段的新旧数组短暂共存，最大字段 rotation 为每板9个标量，另有最后未满块、解码缓冲、稀疏 ID 和非 patches 元数据开销。新路径将源块持有到完整外层校验结束；对于很大的尾部元数据，内存改善幅度可能与合成普通文件不同。未宣称总内存固定、读取加速或无 OOM。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker RSS/供数、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-315 全部有效待验。

统一专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_bank_finalizes_one_field_at_a_time`
- `tests.foundation_data.TestStrictData.test_geometry_bank_assembly_waits_for_complete_document`
- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation tests.full_workflow tests.training_cli`
- `python -m unittest -v test_core（统一待验）`


## EC-317 · 训练参考 FP32 分块验证与无效银行早释放

**实测与验证状态：** Linux / Python 3.13.5 CPU（实际 PyTorch、NumPy）。严格数据模块24项全部通过（1.746s，退出码0），包含两项新增专项；实际生产路径弱引用证实失效后已转换的块释放，全部板件继续验证，外层晚发错误优先，末块非有限覆盖早期尺寸失效。50,000板件合成参考 JSON：首块非有限原新转换次数98→1、最终组装1→0、tracemalloc 峰值4,865,724→332,271字节；首块尺寸失效转换98→98、组装1→0、峰值4,866,012→332,215字节；均降低约93.17%，错误文本一致。合法输入8,480,281字节，四字段SHA256逐项一致，峰值4,866,012→4,866,260字节。合成单次跟踪耗时见施工报告；仅代表读取 Python 跟踪分配，不代表 RSS 或学习收益。 直接相关实际 CPU 回归63项，62通过、1环境跳过、0失败/错误，36.103s，退出码0；覆盖严格数据、SQLite/spawn Dataset、独立 JSON 与固定评价。非项目 spreadsheet runtime 启动预热告警未影响测试退出。本轮未重跑完整 test_core、完整训练 CLI 或真实设备/数据。

**剩余边界：** 仅限制无效 FP32 银行在首次发现失败后的数值存储；失败前已经积累的有效块仍产生相应峰值，合法训练仍需完整 FP32 银行及 EC-316 逐字段组装开销。严格 JSON 仍需读至结束，稀疏 ID、单个大 JSON 值、非 patches 元数据和其他阶段资源不变，不保证固定总内存、真实 RSS 改善或提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-316 全部有效待验。

- 目标环境重点验证：首块/中间块/尾块转换失败、非有限与非正尺寸混合、晚发严格语法及元数据错误；所有合法参考训练 FP32 和评价 FP64 位级不变。真实 worker 多进程 RSS、供数、正常/失败文件资源曲线与实际训练更新统一待验。
- 完整训练 CLI/完整 test_core 本轮未重跑，不将本轮直接相关回归视作整网或目标设备验收。

专项入口：

- `tests.foundation_data.TestStrictData.test_training_geometry_discards_failed_banks_without_early_rejection`
- `tests.foundation_data.TestStrictData.test_training_geometry_failed_conversion_preserves_late_validation`
- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-318 · 几何 JSON 多区间精确 ID 去重

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。合成生产 ID 去重器输入共101,000个不同 ID（0…999、100000…149999、-1…-50000），原新额外稀疏记录 50,000→0；tracemalloc 跟踪峰值 3,697,640→496 字节，结束存量 3,697,488→224 字节；单次带跟踪耗时 0.115→0.272s。重复首尾及内部 ID 均拒绝。该测量仅覆盖 ID 去重器，非完整 JSON 读取、实际 RSS、训练吞吐或学习收益；不宣称提速。 最终直接相关 CPU 功能回归65项，64通过、1环境跳过、0失败/错误，23.909s，退出码0；含两项新增专项、既有严格数据读取、SQLite/spawn Dataset、独立 JSON 评价及固定评价。初次严格数据回归发现禁用附加区间预算时仍允许首段附加区间，已修复并纳入最终通过的回归。非项目 spreadsheet runtime 启动预热告警未影响退出。未重跑完整 test_core 或训练 CLI。

**剩余边界：** 附加区间预算为内部实现策略，不是输入限制；大量完全碎片化的 ID 或超出16段预算的非相邻记录仍可能需要线性稀疏存储，稀疏集合部分吸收后可能保留历史容量，直至全部吸收才释放；区间检查和合并有额外 CPU 开销。未改变完整参数银行、JSON 解码、尾部元数据或其他阶段的内存开销，不保证固定总内存、实际 RSS 下降或速度提升。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-317 全部有效待验。

- 目标环境重点验证真实参考/预测 ID 分布（连续、离散、多段、乱序、缺省、负数及超宽整数）、各读取入口重复拒绝及原 FP32/FP64 参数位模式。记录真实 worker RSS、数据等待与整体吞吐；附加区间预算只影响内部表示，不限制输入。
- 统一执行完整 test_core、目标 CUDA BF16、训练/评价/独立部署 CLI、真实数据学习和 DESIGN §11.2 P5，历史有效待验不取消。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_patch_ids_disjoint_runs_and_bounded_fallback`
- `tests.foundation_data.TestStrictData.test_geometry_json_disjoint_runs_keep_order_and_duplicate_rejection`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-319 · 独立 JSON 非 EOS 预测的严格计数与无用参数银行释放

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。实际原 EC-318 与新生产读取路径在同一 50,000 板、6,758,850 字节、termination 前置的合成预测上，真实板数与非 patches 元数据一致；最终 FP64 预测银行 6,000,000→0 字节，tracemalloc 读取峰值 9,675,417→271,528 字节（降低97.19%），返回时跟踪存量 6,012,265→1,410 字节，带跟踪耗时2.8038→2.8722s。仅为合成读取跟踪分配，不是实际 RSS 或端到端评价性能。直接相关真实 CPU 首轮67项，65通过、1目标 CUDA BF16 跳过、1测试样例错误（参考误带预测专用 step，触发原严格参考检查，非生产缺陷）；修正样例后独立 JSON 评价全模块11项全部通过（0.307s，退出码0），包括两项新增专项。两次合计覆盖67个不同测试，66个通过、1跳过，无未解决的测试失败；未在修正样例后重跑其他模块或完整 test_core。非项目 spreadsheet runtime 启动告警未妨碍专项通过。

**剩余边界：** 仅独立 JSON 非 EOS 预测数值存储受益；termination 后置时仍需在读到该字段之前积累原 FP64 块，但不再最终组装并在参考读取前释放。ID 精确去重、单个大 JSON 值、非 patches 元数据、完整严格解析和参考 FP64/直径成本仍存在，不保证固定总内存、真实 RSS 下降或速度提升。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、实际多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-318 全部有效待验。

- 实机使用真实 timeout/cancelled/数值或资源异常的长预测，分别核对 termination 前置、后置、空预测及普通/EOS 的严格读取、实际板数、参考直径/容差、零分/null、参考 PLY、非法尾部拒绝和 FP64 位模式；测量实际进程 RSS 和整个独立评价耗时。
- 不提前终止严格解析，不改变原参考和训练路径；完整 test_core、正式训练与真实数据/Windows/CUDA/P5 继续统一待验。原历史有效待验不删除。

专项入口：

- `tests.geometry_metrics.TestIndependentGeometryCLI.test_failed_prediction_discards_only_validated_geometry_bank`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_failed_prediction_still_validates_all_records_and_reference`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -v tests.geometry_metrics.TestIndependentGeometryCLI tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-320 · 参考中面角点直径的多级保守块剪枝

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。原 EC-319 与新生产函数实际计算相同的4096块乱序空间分离参考板件（16,384角点，内部 corners=16，非默认分块），直径均为8191.224579324283；上界元素比较524,800→522（降低99.90%），上界函数调用1024→36，实际窄相位角点对均为256。带计数的单次耗时0.096117→0.013719s，只是合成直径阶段测量，不是实际全评价或默认容量提速承诺。两项新增专项全部通过（0.156s）；完整 `python -m unittest -v tests.geometry_metrics` 67项全部通过（4.904s，0失败/错误/跳过，退出码0），含原精确参考、数值极端与取消、完整独立 JSON、中面/材料回归及本轮新专项。非项目 spreadsheet runtime 启动警告未影响执行。未重跑完整 test_core、固定评价整网或真实设备/数据库。

**剩余边界：** 16叉为内部实现选择，不是板件数量限制。多级区间仍按原排序轴与独立中心/偏移极值构造，稠密重叠、极宽区间或重复极值可能导致多数节点展开，最坏仍为平方级块对搜索，并增加层级构建、递归与取消轮询成本。上界行最多16个节点；所有层级区间总存储为细块数线性级，原角点、排序及实际窄相位工作区不变；不消除全部角点存储，也不宣称固定总内存、任意数据提速或修复此前的极端浮点几何边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长参考及默认 corners=512 的 RSS/耗时、完整 test_core、固定评价/训练链路、真实数据库学习、TensorBoard/第三方 PLY 与 P5 继续集中待验；保留 EC-01 至 EC-319 全部有效待验。

- 在目标 Windows/Python3.11/NumPy 上统一复验原精确角点公式与多级剪枝的相同结果；覆盖默认512及其他 corners 分块、奇数尾块、多层、空间乱序/重叠/重复板、D4、公共平移、极宽和极小尺度、真实不可表示的距离、协作取消；核查普通/EOS/非 EOS JSON 和固定评价参考直径、容差、C/Q/F/距离及失败诊断。
- 记录真实大型参考的各级候选率、实际窄相位、峰值 RSS 和端到端评价耗时；不将合成非默认分块的粗筛微测外推为正式性能。所有历史有效待验与 P0–P5 状态保留。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_hierarchy_prunes_broad_phase`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_hierarchy_uncertain_ranges_and_cancel`
- `python -m unittest -v tests.geometry_metrics`
- `python -m unittest -v tests.fixed_evaluation test_core`（目标环境统一待验；本轮未运行）


## EC-321 · 参考中面直径的分块角点索引与工作区及时释放

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。三项新增真实专项通过（0.190s），完整 `python -m unittest -q tests.geometry_metrics` 70项全部通过（6.718s，0失败/错误/跳过，退出码0）。包含原排序及角点位模式、默认大参考流式路径、禁用循环 GC 后真实弱引用释放、末块非法偏移、取消、范围错误与既有几何/独立 JSON 回归。原 EC-320 与新生产直径函数在同一50,000板乱序空间分离合成参考、默认 corners=512 上，直径均为99999.35046866895573；tracemalloc 跟踪峰值 24,005,416→9,633,070 字节（下降59.87%），返回时跟踪存量 9,721,768→13,652 字节；单次跟踪耗时 0.1745→0.2408s。输入参数银行预建，测量仅覆盖直径阶段，不是进程 RSS、端到端评价或训练收益；此次不宣称提速。非项目 spreadsheet runtime 启动预热告警未影响 unittest；未重跑完整 test_core、固定评价整网或真实设备。

**剩余边界：** 4096板暂存粒度、4块缓存及至少9个细块的准入是内部资源策略，不是板件数上限。仍需完整 FP64 参考参数、单轴全角点键及稳定排序索引（排序期间共存）、线性级多级区间和原精确距离块工作区；角点块可能因缓存淘汰重建，排序及两遍偏移计算增加 CPU 成本。重叠或极宽区间下最坏搜索仍为平方级；小参考及很大的自定义 corners 分块使用原全角点路径。不保证固定总内存、RSS 下降、任意数据提速或修复原角点公式其他极端边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长参考及默认/非默认分块的 RSS/耗时、完整 test_core、固定评价/训练链路、真实数据库学习、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-320 全部有效待验。

- 目标 Windows/NumPy 复验真实大参考在不同板数、默认和其他角点分块、尾块、公共平移、D4、并列及极端尺度下的原排序/角点位模式、直径与容差；核对正常/EOS/非 EOS 和固定评价入口结果、末块异常、各阶段取消及真实工作区释放。
- 在真实长参考和密集重叠数据上比较实际峰值 RSS、排序和窄相位时间、端到端评价成本；验证自定义大分块原路径，不将单次 tracemalloc 测量外推为实际性能。保留全部历史待验和 P5。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_order_and_corner_identity`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_large_workspace_and_release`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_late_validation_and_cancel`
- `python -m unittest -q tests.geometry_metrics`
- `python -m unittest -v tests.fixed_evaluation test_core`（统一待验）


## EC-322 · 中面最近距离的大目标变换分块缓存与源板工作区释放

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。三项新增专项真实执行全部通过（0.619s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共89项，88通过、1项 CUDA BF16 设备条件跳过、0失败/错误，15.506s，退出码0。覆盖默认4099目标及末尾非满块、实际变换弱引用释放、源板间释放、原种子与下界、实际候选重建及淘汰、相同/不同旋转、FP64 点距离位模式、点分块、共享评价入口、晚发溢出及初扫/重建取消。原 EC-321 与新生产搜索器对同一预建50,000块同向空间分离目标（默认 plates=128，源板16×16积分点，最近板在列表中部）均返回全部256点距离0.125；单源变换初始化及查询的 tracemalloc 峰值11,205,294→538,113字节（降低95.20%），初始化后跟踪存量11,158,010→443,029字节，单次跟踪耗时0.3875→0.4091s。该测量只覆盖一个源板搜索器及其一次查询，不代表进程 RSS、端到端评价或训练收益；不宣称提速。非项目 spreadsheet runtime 启动预热告警未影响测试退出。

**剩余边界：** 4096目标、超过8个板块的准入及4块缓存为内部资源策略，不是生成或评价板数上限。目标参数及每目标一个 FP64 下界仍需线性空间；单源初始全目标变换仍全部执行。重叠、极宽、旋转或其他粗筛低选择性几何可能重建大量块，多点块查询下缓存淘汰可反复重算；缓存上限不包括独立种子、正在构建的块、候选压缩及原窄相位工作区。小目标和少块大分块使用 eager 路径；不保证固定总内存、RSS 改善或所有数据提速。未重跑完整 test_core、真实长模型/数据库、Windows/Python3.11/PyTorch2.10.0 cu128/CUDA BF16、TensorBoard/第三方 PLY 或 P5；保留 EC-01 至 EC-321 全部有效待验。

- 在目标 Windows/NumPy 上复验实际长参考与预测目标的普通、D4、旋转、共面、近抵消、分离、重叠、极端量级和非满尾块，核对逐点最小距离、C/Q/F、双向距离、容差、失败及取消路径。覆盖默认积分及跨多点块、少块大分块 eager 路径、缓存淘汰及真实源板间资源释放。
- 对真实长模型比较两方向的候选率、重建次数、实际峰值 RSS 和端到端评价耗时；验证低选择性重叠场景的时间/内存折中，不将合成单源测量外推至正式训练或全部模型。
- 完整 test_core、目标设备、正式训练及真实学习按原统一验收顺序；保留全部历史有效待验。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_large_target_bank_and_release`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_rebuild_preserves_exact_point_minimum`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_late_validation_and_cooperative_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-323 · 材料 IoU 首覆盖积分的有界候选缓存与源板工作区释放

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项实际专项全部通过（0.360s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共92项，91通过、1项设备条件 CUDA BF16 跳过、0失败/错误，11.899s，退出码0。最初专项调用误用 TestSurfaceMetrics 类名，未执行新方法；改用实际 TestVolumeMetrics 后通过。非项目 spreadsheet runtime 启动预热警告不影响实际退出码。默认目标分块128、预建12,001目标、每次4个源局部点、连续两次同范围查询的合成测量中，旧/新真实结果完全一致。候选均与源盒重叠但不覆盖查询点时，保留变换逻辑数组字节2,592,216→1,043,928，块94→38，tracemalloc峰值2,480,724→1,062,568字节（下降57.17%），返回时存量2,405,068→974,164，带跟踪耗时0.1489→0.1724s。全部目标与源盒分离时，保留空数组块94→0，峰值183,238→118,108字节（下降35.54%），存量97,880→31,236，带跟踪耗时0.0759→0.0628s。仅为合成单源成员查询的 Python/NumPy 跟踪分配，不是进程 RSS、完整 IoU 评价或训练速度；不宣称普遍提速。

**剩余边界：** 1MiB/64块是内部复用准入策略，限制的是保留非空变换的逻辑数组字节及条目，而非实际峰值内存；源/目标参数银行、精确空范围集合（随已访问空切片数增长）、当前构建/候选压缩/点板残差工作区及其他评价资源均另计。超预算非空块在后续点块中重复变换，密集重叠或大自定义分块时可能增加 CPU 耗时，最坏搜索复杂度不变；不改变未到达范围的惰性校验，不承诺固定总内存、真实 RSS 降低或任意数据提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、真实材料积分 RSS/耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-322 全部有效待验。

- 目标 Windows/NumPy 复验普通、分离、薄板、极端尺度、D4/旋转、重复与密集重叠、末尾非整块、大小自定义分块、单/多点块及预算耗尽的原首覆盖积分；检查真实异常、取消及 PCG64 抽样顺序与正式/独立评价一致。
- 对真实长模型启用可选材料 IoU，记录两类缓存准入/重复计算、实际 RSS、端到端积分时间及取消响应；不以合成跟踪替代实机表现。所有历史有效待验继续保留。

专项入口：

- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_bounds_physical_blocks_and_reuses_empty_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_exact_range_keys_and_lazy_errors`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_integral_preserves_order_rng_and_source_lifetime`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-324 · 材料 IoU 首覆盖积分的三维局部点组保守剪枝

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项实际专项全部通过（0.518s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共95项，94通过、1项设备条件 CUDA BF16 跳过、0失败/错误，11.802s，退出码0。原 EC-323 与新生产成员搜索器在固定 PCG64(324) 合成源局部1024点、128个散布于源盒内部的同向小目标（源半尺寸5、目标半尺寸0.2）上的真实精确点板计算量131,072→9,472（下降92.77%），窄相位调用1→16，未覆盖1020点及其原序 FP64 字节 SHA256 完全相同 `b3e5695b49001abe38b829476fa37474772f3ea684e224432487d8cd0cc82873`，单次带调用计数的墙钟0.016223→0.007297s。该测量仅覆盖单源一次成员查询（含真实变换），非完整 IoU/进程 RSS/真实数据/训练速度，不宣称普遍提速。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 64点、至少16个目标、至少16,384点板对及较小目标尺寸占比判据均为内部工作选择策略，不是模型板数或积分点上限。点组排序和索引、保守区间工作区、候选压缩、原源/目标变换及缓存另计；密集或低选择性几何可能保留大部分候选并增加排序和筛选成本，小块/非适用范围使用原 dense 路径；最坏复杂度不变。不承诺固定总内存、实际 RSS 降低或任意数据提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 实际 RSS/耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-323 全部有效待验。

- 在目标 Windows/NumPy 统一验证实际启用材料 IoU 的大源板/小目标、薄板、混合旋转、公共平移、重复板、贴边、稠密重叠、极端尺度与范围错误、末尾点块及自定义点/板分块；核对原随机积分顺序、首覆盖、取消、共享评价与主中面指标。
- 使用真实长模型分别测量分组适用与 dense 回退的实际端到端积分耗时、RSS、筛选选择性及取消响应；合成对数不替代实测。全部历史有效待验继续保留。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_reduce_pairs_without_changing_membership`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_keep_tails_contact_and_uncertain_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_integral_keeps_first_cover_and_rng`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-325 · 主中面最近距离的自适应二维局部点组

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项实际专项全部通过（0.267s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共97项，96通过、1项 CUDA BF16 设备条件跳过、0失败/错误，13.717s，退出码0。原 EC-324 真实搜索函数与 EC-325 在合成默认16×16中点网格、128块空间分布小目标（混合旋转、固定 PCG64(325) 目标排列、默认目标分块128）上，通过实际 `_SurfaceDistance.nearest`（含初始化和原全局种子）的精确点板计算量28,928→19,456（下降32.74%），窄相位调用均17次，256个 FP64 最短距离逐位相同，SHA256 `045f15b465f4dbeb993239ced53b5cc046767f009f7b6ddc481e098b2c1a80ef`；单次带计数墙钟0.010728→0.009402s。仅为合成单源最近距离测量，不是实际长模型端到端评价、进程 RSS、训练速度或学习收益，不宣称普遍提速。非项目 spreadsheet runtime 启动预热告警未影响真实 unittest 退出。

**剩余边界：** 32点、至少32个候选、至少8192点板对和相对尺寸等均为沿用的内部工作选择策略；新次轴跨度判据及叶组预算是内部空间分组策略，不是生成板数或积分网格上限。稀疏、非均匀、细长或高度重叠几何的选择性因数据而异，递归稳定排序及索引有额外开销，最坏搜索复杂度不变；旧范围不确定及非适用 dense 路径保持，不承诺任意模型提速、固定内存或实际 RSS 降低。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际中面评价耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-324 全部有效待验。

- 目标 Windows/NumPy 使用实际长参考及预测、默认16×16与其他网格、不同点/板块、方形/长条/旋转/重复/重叠/空间分离、公共平移及极端量级，核对逐点最小距离、C/Q/F、双向距离、参考尺度、失败/取消及正式/独立评价一致；比较实际筛选率、RSS 与端到端时间，不将单源合成计数外推为性能保证。
- 完整 test_core、目标 CUDA BF16、正式训练与真实数据/P5 按原集中验收顺序；历史有效待验不删除。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_planar_tiles_reduce_strip_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_planar_tiles_partition_tails_and_narrow_regions`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-326 · 主中面最近距离的多轴保守投影下界

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项全部通过（0.131s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共99项，98通过、1项 CUDA BF16 设备条件跳过、0失败/错误，12.078s，退出码0。原 EC-325 真实搜索函数与 EC-326 内存加载的相同生产实现，在默认16×16中点网格、125目标（1个平行最近板、124个四象限斜向分离小板）、目标块128上实际 `_SurfaceDistance.nearest` 精确点板计算量8,384→512（下降93.89%），窄相位调用13→9，256个 FP64 最短距离逐位相同且均为1，SHA256 `ec9d9827912e6fc384605ff044ae1117cb51deba78e578a2a9ca6e5979dba98a`。最终落盘生产源码专项另与旧单轴筛选、完整精确距离及共享双向评分对照通过。合成计数不是实际端到端性能、RSS 或学习收益；未进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响 unittest 退出。

**剩余边界：** 新投影仅用于已准入并通过原有限范围检查的局部点组；固定二进制权重是内部保守筛选策略，不是距离近似或几何容差。仅在至少两个轴具有足够共同分离时可能改进下界，单轴主导、次正规、低选择性及 dense 场景可能无收益，额外向量运算存在成本，最坏复杂度不变。浮点裕量依赖目标平台正常 binary64 舍入及原 hypot 实现的常规精度；目标 Windows/NumPy 仍须验证。未承诺普遍提速、实际 RSS 下降或修复此前全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评价时间/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-325 全部有效待验。

- 目标 Windows/NumPy 复验实际长参考与预测的双轴/三轴斜向分离、近阈值、薄板、极端尺度及旋转补偿；检查实际逐点距离、双向评分、容差、取消、真溢出和旧范围不确定回退。对真实模型记录精确候选对数、实际 RSS 与端到端耗时；不将合成计数外推为性能保证。
- 目标设备完整 test_core、CUDA BF16、真实数据学习、P5 与全部此前待验保留。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_prunes_exact_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_keeps_bounds_and_range_fallback`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-327 · 主中面最近距离的整板多轴保守候选下界

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项及 EC-326 局部剪枝专项共3项全部通过（0.261s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共101项，100通过、1项 CUDA BF16 设备条件跳过、0失败/错误，13.199s，退出码0。实际上传 EC-326 原生产搜索与修改后 EC-327 生产搜索，在默认16×16中点网格、125个同尺寸目标（一个部分重叠的真实最近板与124个斜向分离板）、目标块128上，精确点板计算量32,000→256（下降99.20%），窄相位调用2→1，256个 FP64 最短距离逐位相同，SHA256 `4f9279204aa3cac8b7a2b6e3d5df7489938babe105ec7a53d6634377147687ec`。新专项另与原单轴规则和完整穷举距离、流式缓存及共享双向评价对照；真实极端距离溢出仍报错。合成计数不代表实际端到端速度、RSS 或训练学习收益；未做墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响 unittest 实际退出。

**剩余边界：** 整板投影必须具有足够的多轴共同分离且通过逐目标有限上界认证才可能改善原筛选。重叠、单轴主导、极小尺度或范围不确定时可能无收益，附加向量工作有成本；保守未截断坐标范数上界可能拒绝某些本可安全加强的候选；最坏复杂度不变。保守权重和有限性认证不是距离近似、几何容差、积分网格或板数限制。目标平台正常 binary64 舍入及 hypot 精度、Windows/NumPy、真实板数分布的端到端评价时间和 RSS 仍须验证，不承诺普遍提速或实际 RSS 降低。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-326 全部有效待验。

- 目标 Windows/NumPy 统一复验相近尺寸、局部分组与非分组、小点块、旋转补偿、斜向双/三轴分离、极大/次正规尺度、原单轴种子及有限范围认证。对照逐点最小距离、C/Q/F、双向距离、真溢出、取消及正式/独立评价一致性。
- 在真实长模型与真实板件分布下对照原整板筛选和当前实现的精确候选量、实际端到端耗时及 RSS，包含高度重叠、低选择性以及流式块。附加区间工作可能增加耗时；保留全量 test_core、CUDA BF16、P5 及全部此前有效待验，不要求用户逐轮分散测试。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_prunes_same_size_targets`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_preserves_seed_and_range_errors`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_prunes_exact_pairs`（保留局部投影独立覆盖）
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-328 · 主中面最近距离的实际查询点块保守剪枝

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项专项及 EC-327 隔离专项共3项全部通过（0.361s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共103项，102通过、1项 CUDA BF16 设备条件跳过、0失败/错误，12.923s，退出码0。实际输入 EC-327 和修改后 EC-328 生产路径分别运行默认16×16中点网格、125个同尺寸目标（1个平行最近板及124个边缘相接侧板）、目标块128的相同算例，原种子(0,0)与整板下界不变，精确点板计算量32,000→256（下降99.2%），窄相位调用2→1，256个 FP64 最近距离逐位一致，SHA256 `3e1f6abef3aeb99bc053fc0017b6f6e64e2d0d8f2f42edd01455b0f9f3b2639a`。新增专项覆盖部分候选压缩、真实混合旋转补偿字、边界相等、有限不确定回退、真实范数溢出报错、取消及共享双向评价的奇数网格/尾块；原 EC-327 专项仅隔离本轮后置筛选以维持原对照意义。合成点板计数不代表真实模型端到端速度、RSS 或训练收益，未做墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响测试退出。

**剩余边界：** 新筛选仅适用于原大规模平面块门槛内、未满足小目标局部点组条件且有限跨度的 dense 分支；不新增板数、积分网格或点数限制。整板下界本已充分、候选高度重叠、查询范围覆盖大部分目标、低选择性或任一候选范围不确定时可能没有收益；多一轮区间运算可能增加成本，最坏复杂度不变。沿用原 binary64 正常舍入及 hypot 精度前提；任何不能认证的区间保留完整原计算，不宣称普遍提速、实际 RSS 降低或修复此前全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评价时间和 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-327 全部有效待验。

- 目标 Windows/NumPy 对真实长板件模型统一复验同/近尺寸、边缘相接、重叠、混合旋转、公共平移、D4、大小尺度、奇数网格、不同点/板块及流式块；比较原序精确点距、C/Q/F、双向距离、失败与取消、正式/独立评价一致性。
- 记录真实数据的候选率、端到端耗时、RSS、低选择性及不确定回退成本；不将合成窄相位计数外推为正式性能。完整 test_core、CUDA BF16、真实学习及 P5 按原顺序统一待验。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_prunes_same_size_targets`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_keeps_compensated_and_uncertain_rows`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-329 · 材料 IoU 实际查询点块的三维保守候选剪枝

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项专项全部通过（0.194s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共106项，105通过、1项 CUDA BF16 设备条件跳过、0失败/错误，13.726s，退出码0。实际输入 EC-328 与修改后 EC-329 的 `_MaterialMembership.uncovered` 在默认1024点/128目标分块、PCG64(329) 固定样本、128块同尺寸目标（3块部分覆盖、125块边缘接触）上，整源候选均为128，实际点块认证后剩3个目标，精确点板计算量131,072→3,072（下降97.65625%），窄相位调用均1次，334个未覆盖点原序及 FP64 位模式相同，SHA256 `a7cc5132421548868150627ebc86f66c1b2d8d97eaa91da3d562b18e7f2b979c`。专项覆盖全拒绝/部分拒绝、严格接触、真实混合旋转补偿、范围不确定行与真实溢出、取消、完整共享 IoU 和1025样本尾块；原小目标分组与主中面测试通过。合成单源计数不代表端到端性能、RSS 或学习收益；未做墙钟对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 仅原64点、16目标、16384点板对等大块策略准入且有限跨度、非小目标分组的路径新增一次区间筛选；这些是内部工作选择策略，不是积分、生成或板数限制。高度重叠、低选择性、范围不确定时可能无收益，附加区间运算有成本，最坏复杂度不变。沿用原 binary64 正常舍入和补偿边界；任何逐目标不能认证的行保留原精确计算。不宣称普遍提速、实际 RSS 降低或修复全部既有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际 IoU 耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-328 全部有效待验。

- 目标 Windows/NumPy 与真实长板件验证同尺寸边缘接触、已压缩随机点块、旋转与公共平移、极端范围、重复板、低选择性、不同点/板分块、首覆盖原序及异常取消；与原精确 dense 及正式/独立共享评分核对。
- 真实材料 IoU 端到端耗时、RSS 和候选选择率、额外区间成本，完整 test_core、CUDA BF16、真实学习及 P5 按原顺序统一验证。

专项入口：

- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_query_interval_prunes_same_size_targets`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_query_interval_preserves_tails_and_range_errors`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_query_interval_keeps_shared_first_cover_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-330 · 材料 IoU 三维点组树的保守候选继承

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项实际专项及既有首覆盖积分专项共3项通过（0.733s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共108项，107通过、1项 CUDA BF16 设备条件跳过、0失败/错误，21.809s，退出码0。实际输入 EC-329 与修改后 EC-330 生产 `_MaterialMembership.uncovered` 对同一 PCG64(330) 合成1024个源局部样本、128个空间分布小目标（混合旋转、重复板、明确面接触），原区间筛选16次、累计2048目标行；新版23次、累计1292目标行（减少36.9140625%），精确窄相位均16次、11712点板对，1008个未覆盖点原序和 FP64 位模式一致，SHA256 `bbea09e09a2ccfdce326b81c2e1b3282a4224e4f9fc202a163b47b1bbaaff86d`。另实测全拒绝父组只作一次区间筛选、不排序或运行窄相位；专项覆盖奇数尾块、补偿字同步、真实范围错误、取消，并保持既有共享评价及独立标量积分对照。区间目标行计数不等于墙钟性能、端到端 RSS 或学习收益；未做实际速度对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 四个名义叶组、16候选、原16384点板对等为自主选择的内部工作准入策略，不是模型板数或积分上限。父组无有效拒绝时会增加区间调用、点范围计算和临时索引；低选择性时累计筛选行数也可能增加。按深度优先方式共享各层候选银行，部分拒绝才产生新数组；祖先和待处理兄弟的银行及原点索引/窄相位工作区仍占内存，不宣称固定总内存、实际 RSS 下降或普遍提速。最坏搜索复杂度不变。沿用原 binary64 正常舍入及保守区间认证，不新增近似距离、几何容差或范围错误屏蔽，不宣称修复所有既有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 时间与 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-329 全部有效待验。

- 在目标 Windows/NumPy 和真实长模型上统一验证三维点组多层拒绝、无拒绝、高重叠、空子树、薄板和混合旋转补偿、严格接触、极端有限/溢出、奇数及非满尾块；对照原逐叶筛选、精确成员关系、首覆盖原序、PCG64 随机积分及共享评价。
- 记录真实数据父组和叶组选择率、累计区间目标行、精确点板对、端到端时间、峰值 RSS 与取消响应；保留原低选择性及范围不确定路径。全部此前有效待验与 P5 按原顺序统一验证。

专项入口：

- `tests.geometry_metrics.TestVolumeMetrics.test_material_candidate_tree_inherits_compact_target_banks`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_candidate_tree_empty_contact_and_uncertain_subtrees`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_integral_keeps_first_cover_and_rng`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


## EC-331 · 主中面最近距离的平面点组树保守候选继承

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项实际专项全部通过（0.384s）；全新进程直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共110项，109通过、1项 CUDA BF16 设备条件跳过、0失败/错误，18.358s，退出码0。实际输入 EC-330 与修改后 EC-331 的生产 `_surface_block_minimum` 在默认16×16中面网格、128块混合旋转目标、真实已访问平行板上界算例中，累计区间筛选目标行1024→904（减少11.71875%），筛选次数8→11，精确点板对均4352；256个最短距离与输入版及完整穷举核逐位相同，SHA256 `fd0d606c76e619bec6ce9a1e6dade79dce01ffed3f163b078d311ac6ee51c0fc`。另覆盖全拒绝无需排序、界相等、补偿字同步、奇数点组、不确定区间、真实溢出、取消及共享双向评分。曾在交互解释器重载源码后误复用旧测试类，导致旧异常类型和旧私有函数签名冲突；该次运行不作为有效回归，以上结果均以独立新进程为准。非项目 spreadsheet runtime 启动预热告警未影响实际 unittest 退出。

**剩余边界：** 四个名义叶组、32候选和原8192点板对为自主选择的内部工作准入策略，并非模型、网格或板数限制。父组不具选择性时额外区间检查、索引和临时数组可能增加开销；原全块不确定回退仍保留，不能宣称修复全部浮点边界。累计筛选行计数不等于墙钟加速、RSS 降低或学习收益；未做真实模型端到端性能比较，最坏搜索复杂度不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时和 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-330 全部有效待验。

- 目标 Windows/NumPy/真实长板件集合复验空间分布、低选择性、窄条、奇数点尾组、混合旋转补偿、下界相等、全拒绝、有限与溢出范围及取消；比较原逐叶筛选与新树的逐点距离、C/Q/F、双向距离及正式/独立评价一致性。
- 记录真实模型父组/叶组区间候选率、累计目标行、精确点板对、实际评价墙钟耗时、峰值 RSS、取消响应与低选择性成本；不以合成计数推断实际加速。保留全部历史待验及 P5 原顺序。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_inherits_certified_target_banks`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_empty_equal_and_uncertain_subtrees`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


## EC-332 · 主中面最近距离的逐目标有限性认证与混合候选精确回退

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增1项混合叶组专项及3项直接相关既有专项共4项通过（0.047s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共111项，110通过、1项 CUDA BF16 设备条件跳过、0失败/错误，17.560s，退出码0。实际输入 EC-331 与修改后 EC-332 生产 `_surface_block_minimum` 在默认16×16点网格、128块同向目标（2个极端有限但区间未认证目标、1个可能改善目标、125个认证分离目标）、人工给定0.25及部分0的已知上界上，精确点板对32768→768（减少97.65625%），窄相位均8次，256个最短距离位模式一致，SHA256 `507fb26740df11bc66919522d7c6b7db7aaee9666bf2ca202d97270795d7db54`。专项另覆盖真实混合旋转补偿、交错目标顺序、奇数点组、边界相等、全部未认证、零上界仍执行不确定行及真实范数/坐标溢出；全套相关回归包括共享评价。该合成单块计数不是实际端到端速度、RSS 或训练收益；未做墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响 unittest 实际退出码。

**剩余边界：** 逐目标有限性认证及负无穷哨兵是内部保守搜索策略，不是新的物理距离、几何容差或生成限制；沿用原点块/目标数量及树工作准入。收益限于实际到达、同时具有不确定行和可严格排除的认证行的块；全认证或全不确定、低选择性时无新增拒绝，逐行布尔归约与混合压缩有额外成本，最坏复杂度不变。不改变此前整板筛选、全局零距离短路或已存在的范围语义；不声称修复所有浮点边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时和 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-331 全部有效待验。

- 在目标 Windows/NumPy 和真实长模型统一复验混合认证/全认证/全不确定、实际查询 dense 与树父组/叶组、交错候选、严格边界、补偿高低字、零上界、奇数尾组、极端有限及真实溢出；核对原精确点距、C/Q/F、双向距离、正式与独立评分及取消。
- 记录真实模型混合认证出现率、精确点板对、端到端时间和峰值 RSS；不把合成单块计数外推为真实速度。此前全部有效待验及 P5 按原顺序统一验收。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_mixed_certificates_preserve_full_uncertain_leaf`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_keeps_compensated_and_uncertain_rows`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_empty_equal_and_uncertain_subtrees`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_tile_uncertain_ranges_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-333 · 主中面最近距离的已认证逐点上界分层剪枝

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项真实专项全部通过（0.232s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共114项，113通过、1项 CUDA BF16 条件跳过、0失败/错误（15.008s，退出0）。实际上传 EC-332 与 EC-333 生产 `_SurfaceDistance.nearest` 在同一默认16×16中点网格、128个目标（1个覆盖半面的近板、1个中等距离平行板和126个更远的同尺寸平行板）、目标块128下，真实精确核调用从 (256×1, 256×127) 变为 (256×1, 192×1, 64×127)，总点板对32768→8576（减少73.828125%）；256个 FP64 最短距离与完整穷举核及旧版逐位一致，SHA256 `573b0950f380782126f73f3e0bf8ea80b50fa6cce5578ae0e82ac1d4075f8107`。新增专项亦验证真实混合旋转补偿的65点条带及尾点、原序交错查询、严格相等保留、组间取消、17×17双向共享评价及非满点块。合成精确对数不是端到端速度、RSS 或学习收益；没有进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响测试退出。

**剩余边界：** 1024点板对、至少256个可省点板对及至少四分之一减少量是自主选定的内部工作准入策略，不是距离近似、容差、板数或网格上限。采用一次二分而不是全局最优分组；上界一致、低选择性或不满足门槛时使用原精确计算，新增布尔筛选、索引及分组调用可能增加开销，不保证任意数据提速或 RSS 降低，最坏搜索复杂度不变。依赖原向外区间有限性认证及原 FP64 窄相位，混合不确定块保留 EC-332 回退，不宣称修复此前所有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-332 全部有效待验。

- 目标 Windows/NumPy 和真实长板件：复验全认证 dense 与平面叶组、同上界/分层极不均衡、零与边界相等、无低组候选、混合旋转补偿、非满点块、混合/全不确定及真实范围错误、取消、正式与独立评分；逐点最小距离与 C/Q/F、双向指标同原精确搜索对照。
- 记录实际触发率、点板对、额外分组开销、端到端耗时、峰值 RSS 及取消响应；完整 test_core、目标 CUDA BF16、真实数据学习及 P5 按原顺序集中验证。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_dense_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_keep_equal_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-334 · 主中面最近距离的秩计数最优双上界分层

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项专项和原3项分层专项共5项全部通过（0.233s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共116项，115通过、1项 CUDA BF16 条件跳过、0失败/错误（13.236s，退出0）。上传 EC-333 与 EC-334 生产 `_SurfaceDistance.nearest` 使用相同16×16中点网格、128个目标（半面近板、0.25距离平行板、126个1.0至1.24414距离平行板）、目标块128，旧上界范围约0.125至7.50104，范围中点高于所有其余认证下界；旧精确核调用 `(256×1,256×127)`，新 `(256×1,144×1,112×127)`，精确点板对32768→14624（减少55.37109375%），256个距离与完整穷举核及旧版逐位一致，SHA256 `0ee3e7dcf093b05d1c387860b31eb164dd6043ecfa47ae0c6ac2ed2db4e234bb`。原 EC-333 合成算例进一步从8576对降至6768对（减少21.08208955%），距离 SHA256 保持 `573b0950f380782126f73f3e0bf8ea80b50fa6cce5578ae0e82ac1d4075f8107`；专项还覆盖随机交错点序、独立枚举分界核对、重复上界、相等下界、空低银行、不具选择性的原密集回退、真实混合旋转补偿、取消、奇数叶组和共享双向评价。合成计算对数不是实际端到端加速或学习收益，没有进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 自主选择在已认证且原工作门槛准入的块中求最佳单次双组分界；最优仅指该块在固定认证下界、固定当前上界与高组完整候选下的精确点板对数，不是全局搜索最优、动态重分层或实际耗时最优。排序和秩统计增加 O(P+B) 标量工作区及排序开销；低选择性、原中点已最优或不满足节省门槛时可能无收益，最坏精确搜索复杂度不变。保留 EC-332 混合/全不确定范围回退及 EC-333 准入阈值，不新增容差、模型限制或几何近似，不宣称修复全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-333 全部有效待验。

- 在目标 Windows/NumPy 与真实长模型上复验偏斜与重复上界、目标下界相等、空低组、低选择性、极端有限值、不同点/板分块、混合旋转补偿、奇数叶组、混合/全不确定及取消；比较原密集精确点距、C/Q/F、双向距离和正式/独立评价。
- 记录实际分层触发率、排序开销、点板对、评价墙钟及峰值 RSS；真实数据、CUDA BF16、完整 test_core 及 P5 按原顺序统一验证。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_split_uses_rank_counts_not_range_midpoint`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_split_empty_low_bank_and_unselective_fallback`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_dense_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_keep_equal_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-335 · 主中面最近距离的有界多上界分层

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项通过（0.127s）；`python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共118项，117通过、1项 CUDA BF16 条件跳过、0失败/错误（14.121s，退出0）。实际上传 EC-334 和修改后的 EC-335 生产 `_SurfaceDistance.nearest` 在相同16×16中点网格、128个目标（半面近板、127个0.25至7.25距离平行板）、目标块128、固定交错点序下，旧精确核调用 `(256×1,144×5,112×127)`，新 `(256×1,144×5,48×59,32×95,32×127)`，精确点板对15200→10912（减少28.210526%）；256个 FP64 最短距离与完整穷举核及旧版逐位一致，SHA256 `ccdc54433eabaf4cf41c910317380b90d4084a7b2fd3bdb4f5b40fbedc004aef`。专项还覆盖真实混合旋转补偿、257点非满组、原点序/目标序、第三组之前取消、双向共享评分、既有严格相等、空低组、低选择性和混合/全不确定路径。合成计算对数不是端到端速度、RSS 或训练收益，未作墙钟性能对照。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 最大四组及后续分界的局部八分之一门槛是自主选定的内部工作策略，不是生成板数、积分网格、容差或精度限制。保留初次双组最优切分，后续为贪心细化，不声称多组全局最优或任意模型提速；最多增加两个分组执行及 O(P+B) 标量工作区，实际排序、索引、取消响应和紧凑核成本依输入而异，低选择性回退原路径，最坏精确搜索复杂度不变。依赖原有限性认证和精确 FP64 核，不声称修复全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-334 全部有效待验。

- 目标 Windows/NumPy 和真实长板件统一复验多级上界、重复/相等、空低组、低选择性、奇数尾点、实际混合旋转补偿、混合/全不确定及真范围失败；检查组间取消、逐点距离位模式、双向距离、C/Q/F 以及正式和独立评价。
- 记录真实触发率、分组数量、精确点板对、额外排序及分组成本、端到端评价时间及峰值 RSS；完整 test_core、真实数据与 P5 按原顺序统一验收。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_refinement_reduces_staircase_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_refinement_preserves_compensation_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


## EC-336 · 主中面最近距离的中等候选银行与短有效点块保守剪枝

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项通过（0.131s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共120项，119通过、1项 CUDA BF16 条件跳过、0失败/错误（19.551s，退出0）。实际输入 EC-335 与修改后 EC-336 生产 `_SurfaceDistance.nearest` 使用相同默认16×16中点网格、24块目标（覆盖半面的近板、23块0.025至0.421距离平行板）、目标块128，原精确核调用 `(256×1,256×23)`，新 `(256×1,144×1,48×11,64×23)`，精确点板对6144→2400（减少60.9375%）；256个最近距离与原版及完整穷举核逐位一致，SHA256 `587a400bcf99cffe7c6215e39f2cd44dc2dca1dbd3fb729430dd1cb8dbf7ef77`。同一已构造搜索实例、预热后各30次CPU nearest() 查询的单组合成计时中，原准入中位数约1.174 ms、新准入约1.113 ms；该微测量未隔离系统波动、不是统计显著或端到端性能结论。专项还覆盖真实混合旋转及高低补偿字、17×17非满点块双向共享评分、20点×128候选短块、相等边界、混合不确定、真实范围溢出、取消与小块/非平面回退。非项目 spreadsheet runtime 启动预热告警未影响 unittest 实际退出码。

**剩余边界：** 2048点板对及至少2点为自主选择的内部单次区间工作准入，不是板数、积分网格、距离近似或几何容差。只将已有保守筛选扩大到之前绕过它的中等工作量和短有效点块，不改变原空间树和分层门槛。低选择性或全部候选不确定时可能增加区间/排序开销；未证明任意输入加速、RSS 下降或真实学习收益，最坏精确搜索复杂度不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、真实板数分布下评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-335 全部有效待验。

- 目标 Windows/NumPy 与真实板数分布：复验中等目标数、短有效点块、默认及奇数网格、低选择性、全认证/混合/全不确定、严格相等、补偿旋转、非有限跨度、范围错误、取消及正式和独立评分一致性。
- 测量准入触发率、实际精确点板对、区间筛选开销、端到端评价时间和峰值 RSS；真实数据及 P5 按原顺序统一验证。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_moderate_bank_uses_certified_upper_bands`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_short_active_bank_keeps_mixed_ranges_and_dense_fallback`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-337 · 材料 IoU 实际三维点组的保守完整覆盖判定

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项真实专项通过（0.329s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共123项，122通过、1项 CUDA BF16 条件跳过、0失败/错误（14.706s，退出0）。实际输入 EC-336 与修改后 EC-337 生产 `_MaterialMembership.uncovered` 在 PCG64(337) 生成1024个源盒局部样本、128个重叠目标（其中一个严格包容查询点组）、目标块128的同一算例中，精确核调用从 `(1024×128)` 变为0次，精确点板对131072→0，均与完整穷举成员关系一致，未覆盖点均为空（空数组 SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`）。专项覆盖真实混合旋转及高低补偿字、非小目标与空间树根/部分子树完整覆盖、交错原序和1025点、严格接触与正负补偿字、真实范围溢出、取消、重复/嵌套/部分重叠的完整共享 IoU 及独立标量积分。合成精确点板对计数不代表真实端到端时间、RSS 或训练收益；未做墙钟性能比较。非项目 spreadsheet runtime 启动预热告警未影响实际 unittest 退出码。

**剩余边界：** 严格内部且全部目标行有限认证是自主选择的保守工作策略，不是几何容差、积分近似或新板数限制。保留 EC-329/330 原工作门槛（64点、16候选、16384点板对等），小块及未达到原筛选条件的查询不新增捷径。只有一个目标能覆盖当前点组的整个区间时才直接判定，多个目标联合覆盖但无单目标完整认证、区间过宽、边界接触或存在任意不确定行时不触发。额外逐行布尔判定可能增加少量开销；沿用原向外区间、binary64 正常舍入和原精确回退，不宣称修复全部既有数值边界、任意模型提速或实际 RSS 下降，最坏复杂度不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 耗时与 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-336 全部有效待验。

- 目标 Windows/NumPy 统一复验完整覆盖的 dense/父组/叶组、重复及嵌套板、部分覆盖、奇数尾点、真实混合旋转与补偿字、极端有限与溢出范围、严格接触、取消及原序首覆盖、PCG64 随机积分和正式/独立评分一致性。
- 真实长板件记录完整覆盖触发率、实际精确点板对、额外区间判定成本、材料 IoU 端到端耗时和峰值 RSS；保留此前全部有效待验，完整 test_core、目标 CUDA BF16、真实训练及 P5 按原顺序统一验收。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_tile_coverage_skips_dense_and_tree_pairs`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_coverage_keeps_boundary_uncertainty_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_coverage_preserves_ordered_shared_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-338 · 材料 IoU 已认证目标块的有界精确前缀覆盖短路

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增4项真实专项全部通过（0.368s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共127项，126通过、1项 CUDA BF16 条件跳过、0失败/错误（21.941s，退出0）。实际输入 EC-337 与修改后 EC-338 生产 `_MaterialMembership.uncovered` 在 PCG64(338) 生成1025个源盒局部点、128个重叠目标、目标块128的同一算例中（没有单目标完整覆盖，前4个目标联合覆盖），精确核从 `(1025×128)` 变为 `(1025×4)`，精确点板对131200→4100（减少96.875%），两版均与完整窄相位穷举成员关系一致，未覆盖点均为空。专项覆盖部分命中、前缀全未命中、原序交错、奇数尾点、空间树叶组、正负补偿字及接触、真实范围溢出、组间取消和旋转重复板的完整共享积分。首次专项执行发现构造算例的目标坐标偏移符号错误，修正测试夹具后四项通过；没有放宽生产精度或断言。合成精确点板对数不是端到端加速或学习收益，未进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 自主选定前缀4个目标、至少16个紧凑目标及8192点板对为内部工作策略，不是正式参数、板数上限、采样限制、容差或积分近似。原区间/树准入不变；只有已筛选且全部行有限认证的查询可使用短路。前缀选择固定为原序前4个，不保证最优覆盖；低命中率可能增加一次精确调用和点索引开销，最坏精确点板对数不变。不改变混合/全不确定精确路径，不宣称修复全部已有数值边界或任意模型提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 耗时与峰值 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-337 全部有效待验。

- 目标 Windows/NumPy 实测前缀全部/部分/零命中、树叶组、原序与尾点、真实旋转高低字、接触与混合范围异常、取消，核对完整积分与正式/独立评价一致性。
- 真实板数分布下记录前缀命中率、精确对数、紧凑点工作区、实际材料 IoU 耗时及峰值 RSS；完整 test_core、目标 CUDA BF16、真实训练与 P5 集中验收。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_resolves_partial_and_complete_hits`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_keeps_tails_ranges_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_inherits_tree_leaf_banks`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_preserves_rotated_ordered_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-339 · 材料 IoU 前缀部分命中后实际剩余点的保守后缀再筛选

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项真实专项全部通过（0.355s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共130项，129通过、1项条件跳过、0失败/错误（14.770s，退出0）。PCG64(339) 的1025个源局部点、128个目标、原序前4行覆盖513点的实际 `_MaterialMembership.uncovered` 对照中，关闭新增再筛选等价于 EC-338 路径，精确对数67588；当其余目标仅8行仍可能命中时，新版8196（减少87.87%），后缀全部严格分离或单行严格完整覆盖时新版4100（减少93.93%）。三种情况均与完整穷举原窄相位及原路径逐位一致。专项另覆盖奇数尾点、空间树叶组、保留五组高低字、真实接触/正负补偿、附加筛选后取消、实际混合旋转与重复板完整共享积分。首次专项2项通过、1项测试夹具未真正形成叶内收窄区间；调整该夹具 y 向尺寸后全部通过，生产判定与精度断言不变。宿主非项目 spreadsheet runtime 启动预热告警不影响测试退出。上述为精确点板对数量，不是实测墙钟加速、RSS 或学习收益。

**剩余边界：** 自主选定前缀命中至少1/8、后缀至少16行且剩余点板对至少8192作为内部工作准入策略，不是正式参数、板数/样本上限、几何容差或积分近似。额外一次区间计算在剩余点包围区间不收窄、目标密集、或无可证明分离/覆盖时可能增加开销；最坏精确对数不增加，但不保证实际耗时降低。原认证的范围与数值限制不变，不宣称修复全部已有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 端到端耗时及峰值 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-338 全部有效待验。

- 目标 Windows/NumPy 统一复验剩余点区间、严格分离/完整覆盖/精确部分命中、原序与尾点、混合旋转及高低字、空间树叶组、取消与正式/独立积分一致性。
- 真实板件分布记录附加筛选触发率、候选数、实际区间筛选代价、精确点板对、材料 IoU 端到端耗时与峰值 RSS；其余累计验收不变。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_uses_actual_unresolved_points`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_keeps_contact_and_compensation`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_preserves_spatial_tree_and_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-341 · 材料 IoU 区间证书对非有限中心补偿尾项的拒绝认证

- 目标 Windows/Python 3.11/NumPy 与 CUDA 目标环境复验 `center_tail` 有限/NaN/±Inf 的实际生成边界；检查所有非有限尾项均不能触发区间分离或完整覆盖短路，且仍进入原精确窄相位。
- 对照真实 `_local_transform` 产生的中心高低字、混合旋转、极端有限中心、溢出/取消路径，核对材料成员关系、首覆盖顺序、PCG64 样本及正式/独立评价结果；记录非有限尾项是否可由合法有限输入触发。
- 入口：`tests.geometry_metrics.TestVolumeMetrics.test_material_tile_certificate_rejects_nonfinite_center_tail`；相关回归 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`；统一待验 `python -m unittest -v test_core`。

## EC-340 · 材料 IoU 已认证后缀的有界自适应分段精确成员查询

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项实际专项通过（0.776s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共133项，132通过、1项条件跳过、0失败/错误（19.160s，退出0）。PCG64(340) 固定1025点、128个同/近尺寸目标、原序前4行零命中、后续两组联合覆盖的真实 `_MaterialMembership.uncovered` 对照中，关闭新分段预算等价于 EC-339 后缀路径，精确核调用 `(1025×4,1025×124)`；EC-340 为 `(1025×4,1025×31,512×64)`，精确点板对131200→68643（减少47.68%），后缀最大单次点板对127100→32768，两版均与完整穷举成员判定一致，未覆盖点均为空。专项还覆盖部分覆盖的未命中点位模式及原序、全部未命中等量精确对数、取消、正负高低字接触、缩小测试工作预算后的多点分片与尾片、真实范围溢出回退、混合旋转及重复板的完整共享评价积分。三项旧前缀/再筛选专项仅禁用本轮新增分段以独立保持原计数对照，既有精度与异常断言不变。一次专项启动命令的正则转义错误在真正运行前修正；宿主非项目 spreadsheet runtime 启动预热告警不影响实际 unittest 退出。合成点板对和单次工作规模不是实测墙钟加速、峰值 RSS 或学习收益。

**剩余边界：** 自主选定32768点板对为内部后缀精确核单次工作预算，不是模型板数、积分采样数、容差或近似精度限制。只适用于原已认证前缀准入及仍全认证的后缀；原前缀、未准入/不确定 dense、外层系数银行、区间工作区和其它阶段不受此预算约束，因此不宣称全函数内存上限或真实 RSS 降低。零命中时不会增加精确点板对，但增加分段调用和取消检查，部分命中增加必要紧凑索引及点拷贝；实际运行速度依赖数据分布，不保证任意输入提速。沿用原向外区间、binary64 正常舍入和补偿语义，不声称修复所有既有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 耗时和峰值 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-339 全部有效待验。

- 在目标 Windows/NumPy 统一复验早/晚、部分/全部/零命中、低选择性、大点块、短目标尾段、实际剩余点再筛选、混合旋转及高低字、严格接触、范围不确定和真溢出、空间树叶组与取消；核对未覆盖点原序、成员关系、首覆盖、PCG64 样本及正式/独立评价完整积分。
- 真实板件分布记录分段触发率、命中率、精确点板对、单次核规模、实际墙钟耗时和峰值 RSS；完整 test_core、目标 CUDA BF16、真实学习及 P5 按原顺序统一验证。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_streams_late_coverage_and_all_misses`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_bounded_slabs_keep_contact_and_uncertainty`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_preserves_rotated_shared_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-342 · 材料 IoU 普通精确成员查询双轴有界工作区

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；`python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共 138 项，137 通过、1 项 CUDA BF16 条件跳过、0 失败/错误（16.164s，退出 0）。目标 Windows/CUDA、真实数据及 P5 仍待统一验证，详见 `DEFERRED_VALIDATION.md` 与 `FINAL_PACKAGE_CHECK.txt`。

**剩余边界：** 65536点板对是自主选定的内部普通精确核预算，不是正式配置、模型板数、点数上限、容差、采样变化或近似。仅限制每次原窄相位调用的点板维度，不保证总内存/峰值RSS，外层变换银行、区间与排序等仍由既有策略管理；已认证后缀继续使用原32768对独立预算。分片不减少普通穷举的总对数，可能增加函数调用及取消检查开销；未实测端到端耗时与RSS，不承诺真实加速或学习收益。保留此前数值边界和全部有效待验。目标Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整test_core、TensorBoard/第三方PLY及P5集中待验。

- 目标 Windows/NumPy 复验默认及大点块、少量目标、极宽目标银行、混合/全不确定、严格接触与高低补偿、未覆盖点位模式和原序、已命中仍遍历后续目标、真实范围溢出及取消；核对固定评价与独立 JSON 评分一致性。
- 在真实板件分布中记录 dense 分片触发率、单次核维度、总精确点板对、实际墙钟与峰值 RSS，评估内部65536对工作区取值；目标训练/推理及 P5 保持原统一验证顺序。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_workspaces_bound_real_membership_pairs`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_default_mixed_certificate_preserves_exact_membership`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_two_axis_slabs_preserve_late_errors_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_slabs_preserve_shared_rotated_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-343 · 主中面精确最近距离双轴有界工作区

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；`python -m unittest -v tests.geometry_metrics tests.fixed_evaluation` 共142项，141通过、1项目标CUDA BF16条件跳过、0失败/错误（24.431s，退出0）。四项新增专项全部通过。

**剩余边界：** 65536点板对为自主选定的内部单次精确核预算，与EC-342材料 dense 预算独立，不是板数、样本数、几何容差或近似。只约束已到达窄相位的点板维度，不保证整个评价峰值RSS，变换银行、区间和排序工作区仍由原策略控制。分片不会减少该已到达银行的总精确对数，可能增加调用和取消检查；未实测端到端耗时或RSS，不承诺加速。原整板/点树/上界分层准入及已知数值边界保持，不宣称消除全部极端数值问题。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整test_core、TensorBoard/第三方PLY、实际资源与P5仍按 DEFERRED_VALIDATION.md 集中待验；EC-01至EC-342全部有效待验保留。

- 目标 Windows/NumPy 统一复验默认及超大点块、宽目标银行、初始种子、已认证上界组/空间树叶组、混合/全不确定回退、两组补偿字、严格接触、极小距离、真实坐标/范数溢出、取消；核对逐点距离与正式/独立评价完整积分。
- 真实板件分布记录精确分片触发率、单次核规模、总精确点板对、实际端到端耗时和峰值RSS；完整 test_core、目标CUDA、真实数据与P5原统一顺序保持。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_default_workspaces_preserve_reached_minimum`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_two_axis_slabs_keep_late_failures_and_cancel`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_slabs_preserve_single_seed_and_compensated_contacts`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_slabs_preserve_shared_rotated_integral`
- `python -m unittest -v tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-344 · 参考中面精确角点直径双轴有界工作区

**边界及待验：** 65536 是自主选定的内部单次角点对预算，不是参考板数、角点数量、搜索对数、精度或容差限制；每次原核仍可持有多组对数级临时数组。外层完整/流式角点银行、排列、层级区间、缓存、临时切片视图及其它评分资源另计，不保证固定总内存或实际峰值 RSS 下降。原已到达的全部点对不减少；额外的 NumPy 调用、次正规精确恢复与取消检查可能有耗时，最坏复杂度不变。极端输入的异常类别保持，但同一原块包含多处错误时分片可能改变首先报告的具体错误位置/原因。原 binary64 数学及外层剪枝的既有边界不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、默认/自定义角点块实际时间与 RSS、完整 `test_core`、TensorBoard/第三方 PLY 与 P5 均集中待验；EC-01 至 EC-343 所有有效待验保留。

现有 CPU 专项及真实相关回归见 CONSTRUCTION_REPORT.md。目标实机重点：分别测量默认 512 及较大自定义角点块、偏斜/极小/大平移和真实长参考的直径及完整几何评价，比较分片前后评分、取消、错误语义与实际 RSS/耗时。核对真实固定评价/独立 JSON 入口共享结果。

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_default_exact_workspace`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_keep_relative_words_and_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_keep_late_range_errors_and_cancel`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_streamed_and_shared_evaluation`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-345 · 材料 IoU 预测/参考原始几何银行复用与分块尺寸准备

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3；新增三项专项初次运行全部通过（0.728s）。随后整理测试可读性时引入一处括号语法错误，正式相关回归在导入阶段失败；已修复并重新完整运行相关模块。`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 最终 149 项、148 通过、1 项设备条件跳过、0 失败/错误（22.806s，退出 0）。宿主非项目 spreadsheet runtime 启动预热告警未影响真实测试结果。

**剩余边界：** 普通生产连续 FP64 输入不再在整个积分生命周期内持有中心（24 字节/板）、旋转（72 字节/板）和全尺寸（24 字节/板）三个联合副本，合计少持有 120 字节/联合板；原输入、全局半尺寸、权重及积分计数数组、缓存、切片与其它工作区仍存在。跨界块只复制实际原范围；自定义超大板块时仍可能有大临时拼接。非常规非 C 连续中心/旋转布局保留旧完整拼接路径，以免改变 einsum 运算遍历。尺寸临时块使用既有 chunks.plates，不新增正式配置、容差、板数/样本数上限。附加分块和跨界复制可能增加调用或耗时；未测真实 RSS/耗时，不保证任意输入加速或整体固定内存上限。 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 实际峰值 RSS 和端到端耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 学习质量仍集中待验；EC-01 至 EC-344 所有有效待验保留。

- 在目标 Windows/NumPy 上复验单侧/跨界/尾块、不同板块与点块、非常规布局、最小次正规/大尺寸、混合旋转、缓存重复查询、晚发范围异常与取消；逐项核对原联合银行积分的 PCG64 样本、未覆盖点、权重与正式/独立几何评分。
- 用真实长模型记录两组板件数量、实际跨界块尺寸、旧/新材料积分端到端耗时与峰值 RSS；特别关注低缓存命中、超大自定义板块和非常规内存布局。其余累计验证按原顺序推进。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_split_bank_reuses_frames_and_exact_size_parts`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_split_bank_preserves_first_cover_samples_and_integral`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_split_bank_keeps_cross_boundary_range_errors_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）
