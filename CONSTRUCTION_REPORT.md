# RGFormer 施工证据 · v4.1.350 / EC-350

## EC-350 · 大型 Hungarian 全局匹配的设备矩阵工作区优化

当前基线：v4.1.350 / EC-350；输入 v4.1.349 / `e56a2a551b83ac6f3811dbadeb6d144ee511b207`（ZIP SHA256 `eea94fbc81cbf9cfa046fc7ce797649208711b169f9471cf763d40d66f389c49`）；下一次实际生产施工为 EC-351。

**生产依据与问题：** DESIGN §5.3、§6.1、§8.3 要求原 FP32 no_grad 完整代价、每样本一次 CPU Hungarian 全局最优一一匹配、从原预测张量重新计算可微损失。原 `plate_cost_matrix` 已按板件对分块计算 D4 与厚度代价，但正式匹配仍需先在设备创建完整 N×N FP32 矩阵，随后再生成 CPU 求解输入；该设备矩阵额外占用 4N² 字节。输入版真实 CPU 512 板例的求解器输入为 float32、1048576 字节，说明完整矩阵仍存在。该事实不是目标 GPU OOM 复现。

**生产实现：** `rgformer/losses.py` 提取唯一共享 `_plate_cost_matrix` 分块计算实现。原公开 `plate_cost_matrix` 保持输入设备上的 FP32 Tensor 接口；正式 `match_plate_set`/样本训练损失在 N²≥262144 时直接创建 CPU C-contiguous float64 求解矩阵，每块仍完整使用原 FP32 D4 角点与厚度核，完成后通过阻塞 `.cpu()` 传输，精确提升 FP32 已计算结果填入相应矩阵切片。没有改变计算精度或代价公式，也没有把原代价计算搬到 CPU。块的行列规划、pair_chunk=8192 默认预算、离散选优、原 live 参数与 forward AD/VJP 路径保持；无整张设备代价矩阵，无整张额外 CPU FP32 代价矩阵。对全部求解输入按最多 1048576 个值的块进行有限性检查，任一非有限值仍拒绝求解。每样本依旧恰好一次 scipy.optimize.linear_sum_assignment，全部 N 个索引对仍从原参数重新计算真实可微代价。小矩阵保留原一次完整传输与原 FP32 求解输入；没有新增配置项或板数上限。大型路径的 `match.to_cpu` 为多个子阶段，包含于 `match.cost_matrix` 外阶段，诊断时间不能重复累加。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 单线程。输入版真实 512 板代价矩阵与 SciPy 求解通过。修改版以同一 512 板、反序参考及固定中心偏移，对比原存储路径与默认大型路径：求解输入分别为 float32 1048576 字节、float64 2097152 字节；均为连续矩阵，全部成本提升前的 FP32 字节 SHA256 一致（`3b79f3c7cbf5e7f6c86b59d7edf5326c2dc774f62d6068bf38a91c7ca60d7069`），匹配索引和重算的匹配代价值一致。局部真实匹配调用单次测得 0.8204s / 0.7650s，仅供描述算例，不能作为稳定加速证据。此处记录的是实际输入矩阵字节数与根据生产实现推导的完整设备矩阵存储量，不是 CPU RSS 或目标 CUDA 峰值实测。新增真实 512 板默认阈值专项、强制小块和跨列专项、真实 N+1 小容量模型 FP32 与 BF16/checkpoint 全参数梯度逐值对照；相关旧 D4、forward AD、非有限匹配和自身历史训练序列回归同次运行 10 项全部通过、0 失败/错误/跳过，6.953s，退出 0。宿主非项目 spreadsheet runtime 启动告警未影响测试结果。

**边界与待验：** N²≥262144 和有限值扫描块 1048576 为自主选择的内部工作区策略，不是板数/模型限制。CPU 仍需要 N×N float64 求解矩阵及 SciPy 内部工作区；仅省去大型路径的完整设备 FP32 代价矩阵与显式整张 CPU FP32 中间矩阵，不宣称整网显存或主机总内存降幅。每块阻塞 D2H 可能增加同步开销；目标 CUDA 需真实测量峰值、D2H 次数/耗时、匹配与整网吞吐并核对精度。原所有实际训练/数据/目标环境待验保持，尤其真实工业数据、完整 test_core、TensorBoard、P5 实测；本轮未执行目标 GPU 或完整 test_core。

### 专项入口

- `tests.set_supervision.TestPlateSetMath.test_host_assignment_tiles_preserve_costs_and_live_derivatives`
- `tests.set_supervision.TestPlateSetMath.test_host_assignment_default_threshold_and_nonfinite_guard`
- `tests.set_supervision.TestRealSampleSupervision.test_host_assignment_preserves_real_sample_objective_and_gradients`
- 相关旧回归：`test_chunked_matrix_hungarian_and_direct_gradient`、`test_matching_rejects_nonfinite_cost`、`test_matched_corner_forward_ad_preserves_assignment_and_reverse`、`test_matched_thickness_forward_ad_preserves_assignment_and_reverse`、`tests.set_supervision.TestTrainingSequence`。

---

## EC-349 · 正式训练参考板件按需有界解析缓存

当前基线：v4.1.349 / EC-349；输入 v4.1.348 / `257c9fe5f8e85bf025255f983f8a724841c93ade`（ZIP SHA256 `c1458162b0c6622c1f7b28c51e8be5cb2aefb4802bd5219b9178d40d2d778c22`）；下一次实际生产施工为 EC-350。

**生产依据与实测问题：** DESIGN §2.1、DATA_SPEC §5.4–5.5 允许固定数据库快照的按需有界读取/解析缓存。输入版训练已具备固定扫描采样缓存，但每次命中同一参考文件仍完整执行 JSON 流式解析、板件验证、FP32 转换及组装。在临时 SQLite 人工库副本中把一份参考扩充为 4096 块板件（605366 字节 JSON），实际 `PlateDataset` 重复抽取同一主键四次，原版 `_read_training_geometry` 调用四次；修改后只调用一次。

**生产实现：** `rgformer/data.py` 将原严格 compact 解码器提取为同一打开流的内部函数，普通 FP64/FP32 读取仍使用原解析逻辑。`PlateDataset` 单独拥有进程内参考 LRU；每次抽样仍按主键读取配对记录并打开实际参考文件。普通文件大小至少 64 KiB 且缓存容量有效时，以实际文件路径及打开句柄 fstat 签名（设备、文件号、大小、mtime_ns、ctime_ns）查找；命中返回四个独立 FP32 张量副本，miss 完整解析并验证 JSON 与转换后数据，读前后签名相同且文件正常关闭后才允许缓存。共用 `_TrainingTensorCache` 的 LRU/有效载荷核算，保留原扫描缓存独立限额；参考缓存每个 Dataset/进程最多 64 项、4 MiB 张量有效载荷，超预算的单份参考正常读取而不缓存。进程切换、spawn 序列化和 Dataset close 清理缓存；阶段重建沿用原逻辑。索引、抽样概率、RNG、板件顺序与 FP32 位模式不变，未新增网络特征缓存、预加载、配置项、板数限制或数据质量筛选。评价继续严格读取原始 FP64 参考，独立预测 JSON 解析及其它生产功能不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU 单线程；上述真实 Dataset 局部四次读取耗时（ms）原版 53.298, 58.427, 48.673, 57.374，新版 51.226, 1.016, 0.398, 0.448。四字段 FP32 字节 SHA256 一致，缓存有效载荷 245760 字节。此为同一合成参考文件的单次四抽热缓存对照，未控制磁盘冷缓存和统计波动，不是正式整网训练加速比例。
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.foundation_data.TestSnapshot tests.foundation_data.TestStrictData` 实际 42 项全部通过，0 失败/错误/跳过，18.826s，退出 0。新增两个专项覆盖共享文件身份、全部字段独立存储、RNG、严格晚发错误与文件缺失、原 FP64 评价、大小/条目/字节限额、LRU、进程切换、序列化及签名不一致。原真实 spawn worker 测试扩展至大型参考及跨样本修改隔离，原严格解析和数据库回归保留。宿主非项目 spreadsheet runtime 启动告警未影响测试结果。

**边界：** 64 KiB 文件准入、4 MiB/64 项缓存是自主选择的内部资源策略，不是数据容量或模型约束。参考缓存新增的张量有效载荷上限为每个活跃 Dataset/进程 4 MiB（原扫描 8 MiB 独立）；不包括返回副本、解析临时块、预取、pinned 内存、Python 对象及分配器，非总 RSS 上限。文件打开和签名检查是最佳努力，不是内容哈希或运行中修改快照的支持；遵守原不可变文件契约，命中不会重读整份文档。未命中仍有原完整解析代价和额外签名/副本开销，实际加速取决于重复命中比例与板数；未测正式训练端到端吞吐、真实工业数据库和目标 Windows/CUDA。完整 test_core、TensorBoard/第三方 PLY、真实学习/P5 与此前全部有效待验继续集中验证。

### 专项入口

- `tests.foundation_data.TestSnapshot.test_training_reference_cache_reuses_strict_targets_without_aliasing`
- `tests.foundation_data.TestSnapshot.test_training_reference_cache_limits_and_process_lifecycle`
- `tests.foundation_data.TestSnapshot.test_training_scan_cache_spawned_loader_owns_samples`
- `python -m unittest -q tests.foundation_data.TestSnapshot tests.foundation_data.TestStrictData`

---

## EC-348 · 正式评价 FP64 距离的 TensorBoard 完整精度投影

当前基线：v4.1.348 / EC-348；输入 v4.1.347 / `aa55cf753f37de854ea91d3682cc6c51d6758fcf`（ZIP SHA256 `5cdb2438053ea5c227167db7bcd7758313bd90d052e2189c2afee19134b35352`）；下一次实际生产施工为 EC-349。

**生产问题及复现：** DESIGN §7.3、训练日志及诊断契约。原 `RunLog._scalars` 对 `evaluation/mean_distance` 和 `evaluation/mean_normalized_distance` 仍调用默认 `SummaryWriter.add_scalar`，由已安装 PyTorch 的适配源码确认默认输出为 protobuf `simple_value`（FP32）。实际生产 `evaluate_geometry` → `reduce_fixed_samples` → `RunLog` 路径的 CPU 定向算例产生有限归一化距离 `7.285533905932737e39`、有限原距离 `1e-50` 和 `1e40`；在旧 FP32 通道中分别转换成 inf、0、inf。实测 protobuf FloatValue 也将 `1e40` 转换成 inf、`1e-50` 转换成 0。这是日志视图丢失有效结果，不代表评价公式或 best 权重计算错误；当前缺少 TensorBoard，未声称已实际读回旧版 event 文件。

**生产修复：** `rgformer/run_logging.py` 对上述两条距离序列始终调用 `add_scalar(..., new_style=True, double_precision=True)`，与已有 `train/grad_norm` 的双精度标量策略一致。普通值与宽范围值统一编码，标签及 global_update 步数不变，真实零仍记录，None 仍不记录。JSONL/CSV、其他标量编码、评价归约、选优及模型训练/生成实现、schema2、正式规范和配置不变。EventAccumulator 的程序化读取由旧 `Scalars(tag)` 改用 `Tensors(tag)`；不混用两种格式，不迁移旧日志。

**本轮实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.training_cli tests.checkpoint_files` 共 23 项，21 通过、2 项 TensorBoard 缺失跳过、0 失败/错误（33.182s，退出0）。新增 CPU 专项实际执行真实 FP64 几何评分和固定集归约，覆盖普通距离、归一化超范围、正距离下溢、两距离超范围、真实零和失败样本 null；实际 JSONL/CSV 精确读回，使用记录替身检查标量调用及其他编码保持。新增真实 TensorBoard event 读回专项已编写但因依赖缺失跳过。宿主非项目 spreadsheet runtime 启动告警不影响 unittest 执行及退出。未运行完整 test_core 或目标 CUDA。

**剩余边界：** 本轮只修复两条距离日志投影，非正式评价算法变更，不承诺改善训练精度或学习质量；目标 TensorBoard/Protobuf 环境须实际复验 DT_DOUBLE 事件、UI 曲线及读回（含正常值、极值、零与缺失值），不能用记录替身作为真实 event 通过证据。此前全部有效目标环境/真实数据库/资源/P5 待验保留。

### 专项入口

- `tests.training_cli.TestTrainingCLI.test_evaluation_distances_use_consistent_double_scalar_projection`
- `tests.training_cli.TestTrainingCLI.test_actual_tensorboard_distance_event_readback`（真实依赖待验）
- `python -m unittest -q tests.training_cli tests.checkpoint_files`

---

# RGFormer 施工证据 · v4.1.347 / EC-347

## EC-347 · 正式训练评价后 best/last 发布的协作取消边界

当前基线：v4.1.347 / EC-347；输入 v4.1.346 / `83c296865758ad56d872eaeefe658cd81500b0ea`（ZIP SHA256 `71418cc66f79aec133341d87586a7b2deb58cfd2abe3553bfaefa7a55aa3161c`）；下一次实际生产施工为 EC-348。

**生产问题及复现：** DESIGN §7.3、§8.5。原 `CheckpointWriter.__call__` 在 `evaluate_training_update` 返回后仅检查一次协作取消。随后的完整报告复核、评价事件回调、权重序列化/同步，以及 best 到 last 的发布间隔不再检查。用输入版实际 `TrainingEngine` 小容量训练（1 个成功更新、人工数据库、真实模型前后向、真实固定评价；仅用头部 hook 固定 ADD/EOS 决策）复现：`on_event` 接收到完整 `evaluation` 时设置持续取消标志，结果仍为 `engine.status=completed`，事件依次为 `evaluation, checkpoint_saved, checkpoint_saved`，best.pt 和 last.pt 均实际存在。说明原取消缺口能让已请求停止的正式训练继续提交权重并报告完成。

**生产实现：** `rgformer/checkpoint.py`。保留评价返回后的初始检查；每个目标文件序列化前再次检查，并给原 `atomic_save_checkpoint` 增加可选的 `before_publish` 检查，在 `torch.save`、flush、fsync 和关闭私有临时文件之后、原 rename/link/replace 前调用。检查抛出取消时沿原异常清理路径清除私有临时文件，不覆盖既有目标、不取得首次发布所有权。best/last 仍各自独立原子提交：如果 best 已成功提交，随后取消则保留该 best，不回滚、不继续提交 last；`last_update` 仍表示实际完成 last 发布的更新。真实成功训练 update 和 EMA 不回滚；`TrainingEngine` 沿原 KeyboardInterrupt 路径停止并清理梯度。完整评价和权重发布是两个不同边界，完整评价之后的协作取消新增 `checkpoint_publication_cancelled` 事件，记录本 update 已成功提交的文件类型及待提交类型，而不是伪造未完成评价。正常评分、选优、保存权重类型、schema2、严格 CPU 加载、模型、训练、数据契约、默认配置均保持原实现。

**实测证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3。新增三个专项均实际通过（8.691s，退出 0），包含四个场景：完整评价事件触发取消、首次发布实际 fsync 后取消、已拥有 last 的实际 fsync 后取消、best 已提交而 last 未提交的取消。全部实际执行小容量训练/固定评价/EMA，采用真实序列化和文件操作，检查引擎状态、已提交文件/旧文件的真实字节及权重可加载性、成功 update 计数、梯度清理、事件与临时文件。独立相关回归 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.checkpoint_files tests.fixed_evaluation tests.training_cli` 共 37 项，35 通过、2 项条件跳过（目标 CUDA BF16、TensorBoard 未安装），0 失败/错误，43.699s，退出码 0。宿主非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。未重跑几何专项或完整 test_core；既有实测记录保留。

**边界与待验：** 这是已有 `CheckpointWriter(cancelled=...)` 协作取消的发布边界修复，不新增全训练循环取消协议、线程或跨文件事务。正在运行的 torch.save/fsync 无法由该检查立即打断；检查与单个原子系统调用之间仍存在不可避免的竞态，已提交文件不回滚。原 Ctrl+C 异常及临时文件清理保持，不将所有异步信号竞态宣称为已消除。目标 Windows 的 rename/replace 与实际文件系统行为、CUDA BF16、真实长模型/数据库、TensorBoard、第三方 PLY、完整 test_core、P5 学习及资源仍集中待验；EC-01 至 EC-346 有效待验全部保留。

### 专项入口

- `tests.checkpoint_files.TestCheckpointFiles.test_publication_cancel_after_evaluation_event_and_first_sync`
- `tests.checkpoint_files.TestCheckpointFiles.test_publication_cancel_after_sync_preserves_existing_checkpoints`
- `tests.checkpoint_files.TestCheckpointFiles.test_publication_cancel_between_best_and_last_keeps_committed_best`
- `python -m unittest -q tests.checkpoint_files tests.fixed_evaluation tests.training_cli`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.346 / EC-346

## EC-346 · 材料 IoU 空范围证书缓存有界化

当前基线：v4.1.346 / EC-346；输入 v4.1.345 / `4e87e198f8bca2df47d0937356f79b83d42c44b8`；下一次有效生产施工为 EC-347。

**生产实现及依据：** DESIGN §7.2–7.3。EC-345 后 `_MaterialMembership` 的非空物理变换块缓存受 64 项与 1 MiB 双预算约束，但完全拒绝的精确范围只存入 `_empty_ranges` 普通集合，没有数量上限。每个源板会独立创建 membership，因此在超大目标银行/小 `plate_chunk` 下，空范围元数据仍可随已扫描目标块数线性增长，绕过现有物理缓存的有界生命周期设计。EC-346 将空范围证书改为独立 64 项 LRU：命中时更新最近使用顺序，超限时只淘汰最久未使用的键；被淘汰范围再次访问时重新执行原 `_material_block` 证书计算。仅缓存元数据生命周期变化，不缓存部分结果，不改变精确 `(first,end)` 键、候选筛选、命中点顺序、首覆盖、PCG64 消耗、取消检查、异常传播或材料 IoU 数学。关闭复用的单点块路径仍不保留任何空范围条目。

**实测证据：** 新增 `test_material_empty_range_memo_is_bounded_lru`，以两项预算验证第三个空范围触发最旧键淘汰、命中更新 LRU 顺序、淘汰键重新访问时确实重新计算并重新缓存。直接相关四项专项 4/4 通过。`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 实际 150 项全部通过，1 项因目标 CUDA BF16 设备不可用跳过，0 失败/错误，15.605s，退出码 0。运行环境 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3。

**边界及待验：** 64 项是内部空证书元数据预算，不是几何板数、样本数、积分块大小或精度限制。淘汰只会使未来同一精确范围重新计算，不改变评分值；可能增加重复区间筛选/变换开销。未声称端到端 RSS 或耗时改善。目标 Windows/Python 3.11/PyTorch 2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 实际峰值 RSS/耗时、完整 `test_core`、TensorBoard/第三方 PLY 与 P5 学习质量仍待统一验证，EC-01 至 EC-345 的有效待验全部保留。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_empty_range_memo_is_bounded_lru`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_bounds_physical_blocks_and_reuses_empty_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_exact_range_keys_and_lazy_errors`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_integral_preserves_order_rng_and_source_lifetime`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.345 / EC-345

## EC-345 · 材料 IoU 预测/参考原始几何银行复用与分块尺寸准备

当前基线：v4.1.345 / EC-345；输入 v4.1.344 / `14a32291a92dc944ed7e446d0c58d0bbb80c0464`（ZIP SHA256 `5ea6259edc8ff4ca4a4239d15c764d33e23081a9f0f6a64b95c8d262817780cb`）；下一次有效生产施工为 EC-346。

**生产实现及依据：** DESIGN §1.1、§7.2–7.3 与施工方案阶段 B。输入版 `_volume_integral` 在每次材料积分中完整拼接预测/参考 center、rotation、sizes，再建立半尺寸及体积权重。EC-345 在 `rgformer/metrics.py` 中以原全局索引直接复用两组连续中心/旋转银行；`_MaterialMembership._target_geometry` 对单侧范围返回原数组视图，跨越预测/参考分界的原范围才按原顺序拼接，并作为同一原目标块整体变换及查询，禁止因提前命中遮蔽同块后段范围异常。原 exact range key、非空/空缓存、块大小及早停顺序不变。`_material_size_bank` 按既有 plate chunk 从原始 extent/thickness 构建半尺寸与二进制缩放体积权重；直接使用各源板原始完整尺寸乘 PCG64 局部样本，不从可能舍入为零的半尺寸反推。联合贡献存入连续 FP64 数组，仍调用原 `_measure_sum` 与 `_measure_ratio`。保留单银行私有查询入口及非连续布局旧回退。仅变更材料积分几何准备及生命周期，不改变成员残差、双轴精确工作区、采样数量/顺序、首覆盖、C/Q/F、距离、best、模型、训练或正式配置。

**实测证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3；新增三项专项初次运行全部通过（0.728s）。随后整理测试可读性时引入一处括号语法错误，正式相关回归在导入阶段失败；已修复并重新完整运行相关模块。`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 最终 149 项、148 通过、1 项设备条件跳过、0 失败/错误（22.806s，退出 0）。宿主非项目 spreadsheet runtime 启动预热告警未影响真实测试结果。 三个新增专项在真实几何实现上覆盖原视图共享与跨界范围值、最大有限/最小次正规尺寸的半尺寸和体积高低尺度、不同块大小及最后短块、重复/嵌套/混合旋转板、PCG64 实际积分样本和每次未覆盖点逐项相等、完整 IoU 与独立标量积分一致、非常规布局回退、同块晚发真实范围溢出、原分块早停与取消；不允许完整尺寸属性在新积分中被调用。测试对照用原 EC-344 联合银行积分算法和未改变的精确成员内核。

**边界及待验：** 普通生产连续 FP64 输入不再在整个积分生命周期内持有中心（24 字节/板）、旋转（72 字节/板）和全尺寸（24 字节/板）三个联合副本，合计少持有 120 字节/联合板；原输入、全局半尺寸、权重及积分计数数组、缓存、切片与其它工作区仍存在。跨界块只复制实际原范围；自定义超大板块时仍可能有大临时拼接。非常规非 C 连续中心/旋转布局保留旧完整拼接路径，以免改变 einsum 运算遍历。尺寸临时块使用既有 chunks.plates，不新增正式配置、容差、板数/样本数上限。附加分块和跨界复制可能增加调用或耗时；未测真实 RSS/耗时，不保证任意输入加速或整体固定内存上限。 目标 Windows/Python 3.11/PyTorch 2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 实际峰值 RSS 和端到端耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 学习质量仍集中待验；EC-01 至 EC-344 所有有效待验保留。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_split_bank_reuses_frames_and_exact_size_parts`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_split_bank_preserves_first_cover_samples_and_integral`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_split_bank_keeps_cross_boundary_range_errors_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

## EC-344 · 参考中面精确角点直径双轴有界工作区

当前基线：v4.1.344 / EC-344；输入 v4.1.343 / `ca41ee5910bcc97125644c8c072bd440d402feb2`（ZIP SHA256 `1c00e8ea091715ce4729a3e1ca60e0938f72a70e77be8888b1e6add440626a7e`）；下一次有效生产修复为 EC-345。

**实现及依据：** DESIGN §1.1、§7.1–7.3 与施工方案阶段 B。`rgformer/metrics.py::_corner_dense_maximum` 统一承接 `_reference_diameter` 的所有已到达 exact 块对（含小参考三角遍历、初始种子和层级访问、eager/streamed corner bank）。默认 `corners=512` 时，原满块一次计算 262144 对；新内部预算 65536 对，每个满块对按 256×256 四次原精确核调用完成。小块保留原向量化路径，长/短轴自适应，尾块用实际长度选择右轴步长；中心/相对偏移按连续切片同步取视图，不构造绝对角点，不修改原 `_corner_block_diameter` 或 `_norm3`。每个已到达块对的全部原候选均求值（含对角块的两个方向），仅按原精确距离取完整最大值再更新外部下界；内部不剪枝、不因已有大最大值而早停。分片前后检查取消，晚发坐标、偏移或范数异常仍抛出，不发布部分块最大值。外层排序、层级认证、流式角点身份、缓存和积分/评分不改。

**证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3。新增四项专项实际运行 4/4 通过（0.143s）；首次运行发现新测试文本双反斜杠语法错误，已修正后重跑通过。`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 实际 146 项、145 通过、1 设备条件跳过、0 失败/错误，16.849s，退出码0。宿主非项目 spreadsheet runtime 启动 warmup 警告未影响回归。真实原核对照覆盖默认无剪枝及层级种子路径，完整达到的对数相等，最大单次 262144→不超过65536，最大距离完全相等；另覆盖双轴尾块、单行/单列、大平移下相对角点、次正规范数、流式银行、取消、三种晚发范围异常（raise/ignore）及共享 EOS/timeout 评价输出一致。不是实际 RSS、端到端加速或学习质量证据。

**边界及待验：** 65536 是自主选定的内部单次角点对预算，不是参考板数、角点数量、搜索对数、精度或容差限制；每次原核仍可持有多组对数级临时数组。外层完整/流式角点银行、排列、层级区间、缓存、临时切片视图及其它评分资源另计，不保证固定总内存或实际峰值 RSS 下降。原已到达的全部点对不减少；额外的 NumPy 调用、次正规精确恢复与取消检查可能有耗时，最坏复杂度不变。极端输入的异常类别保持，但同一原块包含多处错误时分片可能改变首先报告的具体错误位置/原因。原 binary64 数学及外层剪枝的既有边界不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、默认/自定义角点块实际时间与 RSS、完整 `test_core`、TensorBoard/第三方 PLY 与 P5 均集中待验；EC-01 至 EC-343 所有有效待验保留。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_default_exact_workspace`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_keep_relative_words_and_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_keep_late_range_errors_and_cancel`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_streamed_and_shared_evaluation`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

## EC-343 · 主中面精确最近距离双轴有界工作区

当前基线：v4.1.343 / EC-343；输入 v4.1.342 / `a31f8d35d0a27afcf110a56b3d7ef4a23104b48d`（ZIP SHA256 `5a05be2e7bcb1e6ee035e8e71458285694d27b854efd3485e3de330f1e200c1f`）；下一次有效生产修复为 EC-344。

**生产实现及依据：** DESIGN §1.1、§7.1–7.3 与施工方案阶段 B。`rgformer/metrics.py::_surface_dense_minimum` 统一约束主中面初始种子、普通/混合不确定 dense、空间树叶组及认证上界分层的已到达精确距离工作区；单次原窄相位最多65536点板对。按连续点段与目标段归约原精确距离，已到达银行内即使出现零距离仍完整遍历，不掩盖后续坐标/范数异常。原候选准入、补偿字、距离公式、积分和评分不变。 未超预算仍用原向量化距离核；超过预算按实际点段长度选取连续目标段、逐片求最小值并释放距离数组，保存可选中心与相对旋转低字及原序，片前后检查取消。局部独立最小值归约完成后才回写该 dense 组的调用方。网络结构、训练损失、生成、正式配置、数据契约、材料 IoU、参考直径及 best 规则均保持。

**实测证据：** PCG64(343) 固定1024个源中面点与128个真实混合旋转目标，全部候选均为可能改进者；另构造一个最大有限中心的混合范围银行，其区间证书不确定但实际窄相位有限。两种真实 `_surface_block_minimum` 算例原单次131072对，新版均为两次512×128；总对数保持131072，全部1024个最短距离与未分片原窄相位逐位一致。缩小预算至97对验证双轴分片、短尾段、None可选尾项/五组数组、已到达银行全零距离仍完整遍历、后续真实范数溢出及末点坐标溢出、取消、不发布未完成dense结果；13对预算验证补偿接触及真实单目标种子分片；37对预算验证真实双向混合旋转、重复/嵌套板的共享完整积分与独立标量公式。首次四项专项中三项通过，一项夹具用单位源旋转未形成所要求的非零相对旋转低字；改为真实非共享旋转后相关回归四项全部通过，原精度和计数断言不变。宿主非项目 spreadsheet runtime warmup 告警不影响实际 unittest 退出。上述为精确核规模对照，不是端到端性能结论。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；`python -m unittest -v tests.geometry_metrics tests.fixed_evaluation` 共142项，141通过、1项目标CUDA BF16条件跳过、0失败/错误（24.431s，退出0）。四项新增专项全部通过。

**剩余边界：** 65536点板对为自主选定的内部单次精确核预算，与EC-342材料 dense 预算独立，不是板数、样本数、几何容差或近似。只约束已到达窄相位的点板维度，不保证整个评价峰值RSS，变换银行、区间和排序工作区仍由原策略控制。分片不会减少该已到达银行的总精确对数，可能增加调用和取消检查；未实测端到端耗时或RSS，不承诺加速。原整板/点树/上界分层准入及已知数值边界保持，不宣称消除全部极端数值问题。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整test_core、TensorBoard/第三方PLY、实际资源与P5仍按 DEFERRED_VALIDATION.md 集中待验；EC-01至EC-342全部有效待验保留。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_default_workspaces_preserve_reached_minimum`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_two_axis_slabs_keep_late_failures_and_cancel`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_slabs_preserve_single_seed_and_compensated_contacts`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_slabs_preserve_shared_rotated_integral`
- `python -m unittest -v tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-342：材料 IoU 普通精确成员查询的双轴有界工作区

当前基线：v4.1.342 / EC-342；输入 v4.1.341 / `7b605c84b315ecb252a3eed338dd96fd37cbd342`（ZIP SHA256 `f47c0baab46637309b401207c98227acf8bbb6aad8d6f7dffe37d34a8fa23525`）；下一次有效生产修复为 EC-343。

**生产实现及依据：** DESIGN §1.1、§7.2–7.3 与施工方案阶段 B。EC-340 仅对已认证后缀限制单次精确工作区，普通 dense 路径仍一次构造整个点×目标残差数组。EC-342 在原 `_material_block_hits` 共用 dense 入口接入 `_material_dense_hits`；不超过65536对时仍使用原向量化窄相位。超过预算时按连续源点段及目标段遍历，优先保留完整目标银行，过宽时再沿目标轴分片，短尾段按实际点数调整目标宽度。每片使用原中心/相对矩阵/半尺寸及两组补偿尾项，不重算或修改几何。命中掩码在原点序上逐片做逻辑 OR，不得因已命中而停止扫描不确定银行；因此仍能报告后段的真实范围错误。分片前后检查取消。原区间筛选、空间树、EC-340 已认证后缀的32768对预算及早停、PCG64样本和 first-cover 外层顺序不变。不改网络、损失、训练、配置、C/Q/F、距离及材料 IoU 定义。

**实测证据：** 新增4个专项均已在最终相关回归中实际执行通过。PCG64(342) 的8193个有限源点和9个真实混合旋转目标，原直接穷举规模73737对，新路径在全部点×目标对数不变的条件下分为7281×9和912×9；未覆盖点原序与原窄相位逐位一致。真实 `_MaterialMembership.uncovered` 的默认1024×128算例含一个最大有限中心、不能通过区间范围认证但实际窄相位有限的目标，原规模131072对，新调用两次512×128，单次对数减半，总对数不变；混合命中及未覆盖点逐位一致。缩小测试预算至160对覆盖双轴分片、短尾、全命中仍遍历所有对、后段真实加法溢出和取消；另一专项以真实混合旋转、重复/嵌套板及129个PCG64样本核对共享评分与独立标量积分。首次扩大相关回归时，旧 EC-338 专项固定的单次后缀形状断言与新增 dense 预算冲突；仅将原本禁用 EC-340 分段的三项历史计数专项及一项 EC-340 旧版对照同时隔离新增预算，所有精度、原序、错误及计数断言保留。最终138项相关回归137通过、1项条件跳过，0失败/错误。宿主非项目 spreadsheet runtime warmup 告警不影响真实 unittest 退出码。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；`python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共 138 项，137 通过、1 项 CUDA BF16 条件跳过、0 失败/错误（16.164s，退出 0）。目标 Windows/CUDA、真实数据及 P5 仍待统一验证，详见 `DEFERRED_VALIDATION.md` 与 `FINAL_PACKAGE_CHECK.txt`。

**剩余边界：** 65536点板对是自主选定的内部普通精确核预算，不是正式配置、模型板数、点数上限、容差、采样变化或近似。仅限制每次原窄相位调用的点板维度，不保证总内存/峰值RSS，外层变换银行、区间与排序等仍由既有策略管理；已认证后缀继续使用原32768对独立预算。分片不减少普通穷举的总对数，可能增加函数调用及取消检查开销；未实测端到端耗时与RSS，不承诺真实加速或学习收益。保留此前数值边界和全部有效待验。目标Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整test_core、TensorBoard/第三方PLY及P5集中待验。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_workspaces_bound_real_membership_pairs`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_default_mixed_certificate_preserves_exact_membership`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_two_axis_slabs_preserve_late_errors_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_slabs_preserve_shared_rotated_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

## EC-341：材料 IoU 区间证书拒绝非有限中心补偿尾项

当前基线：v4.1.341 / EC-341；输入 v4.1.340 / `b28d56aae397a5657a47cff2c1128c769ac9828d`；下一次有效生产修复为 EC-342。

**生产修复：** `rgformer/metrics.py::_material_tile_candidates` 在构造 outward interval 后，原本仅以 `center_tail < 0` 和 `center_tail > 0` 分别决定是否向下/向上扩张。若中心补偿尾项某坐标为 NaN，两项比较都会为 False；该尾项因此没有扩张上下界，也没有使 `certain` 失效。若其余高位区间恰好严格位于目标盒内部，`covered` 可能错误认证整组点均已命中，跳过原窄相位。EC-341 将每行 `center_tail` 的有限性显式纳入 `certain`，非有限尾项只能保留为不确定候选，不能用于分离或完整覆盖短路。有限尾项原有 outward 扩张、严格接触处理、窄相位与积分顺序均不变。

新增专项 `tests.geometry_metrics.TestVolumeMetrics.test_material_tile_certificate_rejects_nonfinite_center_tail` 对照有效零尾项的严格内部完整覆盖证书，并将其中一个目标轴的中心尾项替换为 NaN；修复后必须保留全部候选、`covered=False`、`all_certain=False`。此项是证书安全性回归，不代表已从用户真实数据中观测到 NaN；其生产意义是确保任何非有限补偿残差都不会被布尔符号比较静默忽略。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增专项 1 项通过（0.001s）；`python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共 134 项，133 通过、1 项目标 CUDA BF16 条件跳过、0 失败、0 错误（实际耗时见 `FINAL_PACKAGE_CHECK.txt`）。目标 Windows/Python 3.11/CUDA、真实长板件与极端有限输入下的尾项分布、材料 IoU 耗时/RSS、完整 `test_core` 与 P5 仍待统一验证。

**边界：** 仅补足区间证书对 `center_tail` 非有限值的认证门槛；不改变非有限输入的正式评分策略，不将不确定值转成有限值，不改动精确窄相位、容差、采样、PCG64 顺序或模型。非有限行继续进入原精确路径，后续是否报告数值错误仍由既有窄相位/评分契约决定。

---


## EC-340：材料 IoU 已认证后缀的有界自适应分段精确成员查询

当前基线：v4.1.340 / EC-340；输入 v4.1.339 / `17bfc14057c34bd652d3b1295917688945a3a417`（ZIP SHA256 `f89289a739f3ed0512dd4c7805610c8b4f684c3db7a5ef9dc8ab2950df6de13c`）；下一次有效生产修复为 EC-341。

**本轮生产优化：材料 IoU 已认证后缀的有界自适应分段精确成员查询。** 依据 DESIGN §1.1、§7.2–7.3，EC-339 在已认证前缀零命中或部分命中后的未解决目标中，仍可一次性构造整个后缀的点板窄相位工作区。EC-340 在 `rgformer/metrics.py::_material_block_hits` 增加共用 `suffix_hits`，对全范围认证且超过内部32768点板对预算的剩余目标，按原目标顺序进行精确分段；仅实际未命中点进入下一段，按剩余点数动态调整目标段宽，非满末段与大点块的原序点分片均保持完整。全部命中及时停止，零命中不复制活跃点或建立索引银行；每个目标段使用原五组高低字和原 FP64 窄相位，段前后检查取消。EC-339 后缀再筛选保留，仅在其新证书仍为全认证时分段；混合/全不确定银行、原小工作量及未准入路径保留原精确 dense 回退，不以早期命中掩盖范围错误。不重复前缀、不改变积分样本数、PCG64 随机顺序、首覆盖板件顺序、严格接触、材料 IoU、C/Q/F、双向距离、best、网络、训练、正式配置和数据契约。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项实际专项通过（0.776s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共133项，132通过、1项条件跳过、0失败/错误（19.160s，退出0）。PCG64(340) 固定1025点、128个同/近尺寸目标、原序前4行零命中、后续两组联合覆盖的真实 `_MaterialMembership.uncovered` 对照中，关闭新分段预算等价于 EC-339 后缀路径，精确核调用 `(1025×4,1025×124)`；EC-340 为 `(1025×4,1025×31,512×64)`，精确点板对131200→68643（减少47.68%），后缀最大单次点板对127100→32768，两版均与完整穷举成员判定一致，未覆盖点均为空。专项还覆盖部分覆盖的未命中点位模式及原序、全部未命中等量精确对数、取消、正负高低字接触、缩小测试工作预算后的多点分片与尾片、真实范围溢出回退、混合旋转及重复板的完整共享评价积分。三项旧前缀/再筛选专项仅禁用本轮新增分段以独立保持原计数对照，既有精度与异常断言不变。一次专项启动命令的正则转义错误在真正运行前修正；宿主非项目 spreadsheet runtime 启动预热告警不影响实际 unittest 退出。合成点板对和单次工作规模不是实测墙钟加速、峰值 RSS 或学习收益。

**剩余边界：** 自主选定32768点板对为内部后缀精确核单次工作预算，不是模型板数、积分采样数、容差或近似精度限制。只适用于原已认证前缀准入及仍全认证的后缀；原前缀、未准入/不确定 dense、外层系数银行、区间工作区和其它阶段不受此预算约束，因此不宣称全函数内存上限或真实 RSS 降低。零命中时不会增加精确点板对，但增加分段调用和取消检查，部分命中增加必要紧凑索引及点拷贝；实际运行速度依赖数据分布，不保证任意输入提速。沿用原向外区间、binary64 正常舍入和补偿语义，不声称修复所有既有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 耗时和峰值 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-339 全部有效待验。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_streams_late_coverage_and_all_misses`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_bounded_slabs_keep_contact_and_uncertainty`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_preserves_rotated_shared_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

## 历史证据查阅（EC-339 及此前）

整理前完整施工记录及勾选历史保存在可达 Git 基线 `2b2fd24135280dd8a210e08c48ed4aabb0c50088`，现行工作树仅保留必要入口与近期施工证据；`DEFERRED_VALIDATION.md` 的所有原待验细节、测试代码及功能验收清单均保留。需要旧记录时执行：

```powershell
git show 2b2fd24135280dd8a210e08c48ed4aabb0c50088:CONSTRUCTION_REPORT.md
git show 2b2fd24135280dd8a210e08c48ed4aabb0c50088:FINAL_PACKAGE_CHECK.txt
```

旧版报告中的环境、执行结果、失败/跳过记录、数值边界及专项入口均按原文恢复，不把历史 CPU 通过当作现行版重跑。
