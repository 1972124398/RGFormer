# RGFormer 施工证据 · v4.1.343 / EC-343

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

# RGFormer 施工证据 · v4.1.339 / EC-339

## EC-339：材料 IoU 前缀部分命中后实际剩余点的保守后缀再筛选

当前基线：v4.1.339 / EC-339；输入 v4.1.338 / `60c0024343d1d23f2f9b05f75add2ff02be638f4`（ZIP SHA256 `b485a4b05dc1f036f825c38f4de18d4a846bc8b982a3bb1cf61e85a5938d8800`）；下一次有效生产修复为 EC-340。

**本轮生产优化：材料 IoU 前缀部分命中后实际剩余点的保守后缀再筛选。** 依据 DESIGN §1.1、§7.2–7.3，EC-338 在已认证目标块内先精确计算原序前4行，但部分命中后仍将所有后缀目标送入剩余点窄相位，即使实际剩余点的局部包围区间已经显著收窄。EC-339 在 `rgformer/metrics.py::_material_block_hits` 的真实已认证前缀部分命中路径，复用原序未命中点数组和原 `_material_tile_candidates` 向外区间证书，对后缀仅进行一次附加筛选：严格分离行剔除，严格完整覆盖直接解决全部剩余点，其余行连同五组原始高低字进入原 FP64 窄相位。保留原前缀与目标顺序、实际点顺序、严格接触、原始范围认证及取消检查；不确定行不剔除。前缀全命中、零命中、小工作量、低命中率、原混合/全不确定银行及初始 dense 回退语义保持；不重复前缀或递归筛选。正式规范、配置、模型、训练、PCG64 样本及数量、首覆盖顺序、材料 IoU、C/Q/F、双向距离和 best 规则不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项真实专项全部通过（0.355s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共130项，129通过、1项条件跳过、0失败/错误（14.770s，退出0）。PCG64(339) 的1025个源局部点、128个目标、原序前4行覆盖513点的实际 `_MaterialMembership.uncovered` 对照中，关闭新增再筛选等价于 EC-338 路径，精确对数67588；当其余目标仅8行仍可能命中时，新版8196（减少87.87%），后缀全部严格分离或单行严格完整覆盖时新版4100（减少93.93%）。三种情况均与完整穷举原窄相位及原路径逐位一致。专项另覆盖奇数尾点、空间树叶组、保留五组高低字、真实接触/正负补偿、附加筛选后取消、实际混合旋转与重复板完整共享积分。首次专项2项通过、1项测试夹具未真正形成叶内收窄区间；调整该夹具 y 向尺寸后全部通过，生产判定与精度断言不变。宿主非项目 spreadsheet runtime 启动预热告警不影响测试退出。上述为精确点板对数量，不是实测墙钟加速、RSS 或学习收益。

**剩余边界：** 自主选定前缀命中至少1/8、后缀至少16行且剩余点板对至少8192作为内部工作准入策略，不是正式参数、板数/样本上限、几何容差或积分近似。额外一次区间计算在剩余点包围区间不收窄、目标密集、或无可证明分离/覆盖时可能增加开销；最坏精确对数不增加，但不保证实际耗时降低。原认证的范围与数值限制不变，不宣称修复全部已有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 端到端耗时及峰值 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-338 全部有效待验。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_uses_actual_unresolved_points`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_keeps_contact_and_compensation`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_preserves_spatial_tree_and_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-338：材料 IoU 已认证目标块的有界精确前缀覆盖短路

当前基线：v4.1.338 / EC-338；输入 v4.1.337 / `6b611908f8bb099524a7ddc5fc9a50048250c653`（ZIP SHA256 `5446e9bb16ad7507595f9454e32eebc4565a9eccbfb3a0a4b97c14ce8eff229d`）；下一次有效生产修复为 EC-339。

**本轮生产优化：材料 IoU 已认证目标块的有界精确前缀覆盖短路。** 依据 DESIGN §1.1、§7.2–7.3，EC-337 能识别单目标完整区间覆盖，但多个重叠目标联合覆盖或部分覆盖时仍将全部点送入剩余目标窄相位。EC-338 在 `_material_tile_candidates` 复用已有逐行有限性认证并返回全行认证状态；在 `_material_block_hits` 已筛选的 dense 或空间树叶组中，仅对全部候选已认证且工作量达门槛的实际紧凑目标银行，先用原 FP64 精确核计算顺序前4个候选。全部点命中则跳过剩余目标；部分命中只对原序未命中点计算后缀；前缀全未命中直接使用原点数组计算后缀。前后缀不重复计算，组间检查取消，保留原索引、五组高低字及严格接触；任一不确定行禁用前缀短路并沿用完整精确回退。原整源筛选、空间树、完整覆盖证书、点板块、PCG64 样本及数量、首覆盖与联合列表顺序、材料 IoU 估计、C/Q/F、双向距离、best、网络、训练、配置和正式数据契约不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增4项真实专项全部通过（0.368s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共127项，126通过、1项 CUDA BF16 条件跳过、0失败/错误（21.941s，退出0）。实际输入 EC-337 与修改后 EC-338 生产 `_MaterialMembership.uncovered` 在 PCG64(338) 生成1025个源盒局部点、128个重叠目标、目标块128的同一算例中（没有单目标完整覆盖，前4个目标联合覆盖），精确核从 `(1025×128)` 变为 `(1025×4)`，精确点板对131200→4100（减少96.875%），两版均与完整窄相位穷举成员关系一致，未覆盖点均为空。专项覆盖部分命中、前缀全未命中、原序交错、奇数尾点、空间树叶组、正负补偿字及接触、真实范围溢出、组间取消和旋转重复板的完整共享积分。首次专项执行发现构造算例的目标坐标偏移符号错误，修正测试夹具后四项通过；没有放宽生产精度或断言。合成精确点板对数不是端到端加速或学习收益，未进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 自主选定前缀4个目标、至少16个紧凑目标及8192点板对为内部工作策略，不是正式参数、板数上限、采样限制、容差或积分近似。原区间/树准入不变；只有已筛选且全部行有限认证的查询可使用短路。前缀选择固定为原序前4个，不保证最优覆盖；低命中率可能增加一次精确调用和点索引开销，最坏精确点板对数不变。不改变混合/全不确定精确路径，不宣称修复全部已有数值边界或任意模型提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 耗时与峰值 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-337 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_material_tile_candidates`：返回复用现有区间的全行范围认证，原严格拒绝及完整覆盖证书保持。
- `_material_block_hits`：原序前缀精确命中后仅保留未解决点；已认证 dense 与树叶组共用，任一不确定行回退原完整核，组间检查取消。
- `tests/geometry_metrics.py`：新增四项真实专项，既有私有证书调用同步解包，原成员关系、误差及范围异常覆盖保持。
- 自主选择：解决已复现的联合/部分覆盖后的无效精确点板工作，不改评分数学、正式参数或添加工程门禁。

- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_resolves_partial_and_complete_hits`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_keeps_tails_ranges_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_inherits_tree_leaf_banks`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_preserves_rotated_ordered_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


---

# RGFormer 施工证据 · v4.1.337 / EC-337

## EC-337：材料 IoU 实际三维点组的保守完整覆盖判定

当前基线：v4.1.337 / EC-337；输入 v4.1.336 / `f63694b6bc242d86d281e2a0556b6f5c27383c43`（ZIP SHA256 `578ef25f06af906d38979b0d7160dea3eb42c7dbcb211a43c6646636614a3c4a`）；下一次有效生产修复为 EC-338。

**本轮生产优化：材料 IoU 实际三维点组的保守完整覆盖判定。** 依据 DESIGN §1.1、§7.2–7.3，EC-336 的材料查询区间仅支持严格分离拒绝；已知一个目标完全包容实际查询点组时仍计算所有剩余点板对。在 `_material_tile_candidates` 的原三维向外区间中复用逐行有限性认证，额外判定是否有一个目标的三个轴区间均严格位于盒面内部，且全部当前目标行的坐标和中间量范围均已认证。在 `_material_block_hits` 原非小目标 dense 区间与空间树的父/叶组筛选中，完整覆盖直接返回全真或按原点索引写入真，不再构建无用紧凑银行、排序或执行窄相位；全拒绝仍全假，部分/接触/不确定情况仍执行原精确成员关系，任何不确定行均禁止该完整覆盖捷径，保留真实范围失败。沿用原工作准入、原目标顺序、首覆盖、PCG64 样本与数量、联合列表顺序、面积/体积积分、实际 FP64 评分、C/Q/F、双向距离、best、训练、网络、配置及数据契约。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项真实专项通过（0.329s）；独立进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共123项，122通过、1项 CUDA BF16 条件跳过、0失败/错误（14.706s，退出0）。实际输入 EC-336 与修改后 EC-337 生产 `_MaterialMembership.uncovered` 在 PCG64(337) 生成1024个源盒局部样本、128个重叠目标（其中一个严格包容查询点组）、目标块128的同一算例中，精确核调用从 `(1024×128)` 变为0次，精确点板对131072→0，均与完整穷举成员关系一致，未覆盖点均为空（空数组 SHA256 `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`）。专项覆盖真实混合旋转及高低补偿字、非小目标与空间树根/部分子树完整覆盖、交错原序和1025点、严格接触与正负补偿字、真实范围溢出、取消、重复/嵌套/部分重叠的完整共享 IoU 及独立标量积分。合成精确点板对计数不代表真实端到端时间、RSS 或训练收益；未做墙钟性能比较。非项目 spreadsheet runtime 启动预热告警未影响实际 unittest 退出码。

**剩余边界：** 严格内部且全部目标行有限认证是自主选择的保守工作策略，不是几何容差、积分近似或新板数限制。保留 EC-329/330 原工作门槛（64点、16候选、16384点板对等），小块及未达到原筛选条件的查询不新增捷径。只有一个目标能覆盖当前点组的整个区间时才直接判定，多个目标联合覆盖但无单目标完整认证、区间过宽、边界接触或存在任意不确定行时不触发。额外逐行布尔判定可能增加少量开销；沿用原向外区间、binary64 正常舍入和原精确回退，不宣称修复全部既有数值边界、任意模型提速或实际 RSS 下降，最坏复杂度不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 耗时与 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-336 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_material_tile_candidates`：复用原向外区间，在全部当前目标行有限认证且至少一个目标严格包容点组时返回完整覆盖证书；严格分离筛选不变。
- `rgformer/metrics.py::_material_block_hits`：在 dense 与空间树的实际筛选节点消费证书，按原点索引返回精确成员关系，不构造无用候选数组；任一不确定行仍保留精确回退。
- `tests/geometry_metrics.py`：新增三项专项；原私有筛选调用同步解包，旧 broad 完整覆盖算例的窄相位数量断言更新为0，保留其成员关系断言。
- 自主选择：只复用现有工作门槛，严格内部而不是相等边界准入，不引入额外正式参数或近似算法。

- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_tile_coverage_skips_dense_and_tree_pairs`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_coverage_keeps_boundary_uncertainty_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_coverage_preserves_ordered_shared_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

# RGFormer 施工证据 · v4.1.336 / EC-336

## EC-336：主中面最近距离的中等候选银行与短有效点块保守剪枝

当前基线：v4.1.336 / EC-336；输入 v4.1.335 / `bafe1f4145e59f74f4cb8e0c408e628dbc2afc6e`（ZIP SHA256 `3e7dd5b0ae9a48be9a6eac7033a34b0d9b4c21e5eaf77cb9cdc893b87a70795c`）；下一次有效生产修复为 EC-337。

**本轮生产优化：主中面最近距离的中等候选银行与短有效点块保守剪枝。** 依据 DESIGN §7.1–7.3，EC-335 将单次实际点区间筛选与空间树共同绑定于8192点板对、超过32点且至少32候选的准入条件，导致默认16×16中点网格的中等板数或部分已解决的短点块即使具有真实可用上界也直接进入完整窄相位。EC-336 将单次区间筛选与空间树的工作准入分离：至少2048点板对、至少2个实际中面点且跨度有限时，未达到原空间树准入的查询可复用原 `_surface_tile_lower`、严格候选拒绝及全认证 `_surface_certified_minimum` 的有界上界分层。空间树继续保留原8192点板对、32候选、点数及尺寸策略。混合和全不确定范围仍按原完整精确回退语义，保留不确定行及严格相等；非平面、极小工作量、非有限跨度仍走原密集核。原种子、点板序、补偿字、实际 FP64 距离、积分网格、材料 IoU、C/Q/F、双向距离、容差、best、网络、训练、配置与数据契约不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项通过（0.131s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共120项，119通过、1项 CUDA BF16 条件跳过、0失败/错误（19.551s，退出0）。实际输入 EC-335 与修改后 EC-336 生产 `_SurfaceDistance.nearest` 使用相同默认16×16中点网格、24块目标（覆盖半面的近板、23块0.025至0.421距离平行板）、目标块128，原精确核调用 `(256×1,256×23)`，新 `(256×1,144×1,48×11,64×23)`，精确点板对6144→2400（减少60.9375%）；256个最近距离与原版及完整穷举核逐位一致，SHA256 `587a400bcf99cffe7c6215e39f2cd44dc2dca1dbd3fb729430dd1cb8dbf7ef77`。同一已构造搜索实例、预热后各30次CPU nearest() 查询的单组合成计时中，原准入中位数约1.174 ms、新准入约1.113 ms；该微测量未隔离系统波动、不是统计显著或端到端性能结论。专项还覆盖真实混合旋转及高低补偿字、17×17非满点块双向共享评分、20点×128候选短块、相等边界、混合不确定、真实范围溢出、取消与小块/非平面回退。非项目 spreadsheet runtime 启动预热告警未影响 unittest 实际退出码。

**剩余边界：** 2048点板对及至少2点为自主选择的内部单次区间工作准入，不是板数、积分网格、距离近似或几何容差。只将已有保守筛选扩大到之前绕过它的中等工作量和短有效点块，不改变原空间树和分层门槛。低选择性或全部候选不确定时可能增加区间/排序开销；未证明任意输入加速、RSS 下降或真实学习收益，最坏精确搜索复杂度不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、真实板数分布下评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-335 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_surface_block_minimum`：将单次实际点区间筛选工作准入与空间树分离；复用原区间有限性认证、同步候选压缩及多上界分层。
- `tests/geometry_metrics.py`：新增真实中等目标集与短有效点块专项；旧显式密集参考同时关闭两个独立准入，保留原测试意图。
- 自主选择：仅扩展原有保守搜索工作路径，不增加正式参数、替代后端或工程性门禁。

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_moderate_bank_uses_certified_upper_bands`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_short_active_bank_keeps_mixed_ranges_and_dense_fallback`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

# RGFormer 施工证据 · v4.1.335 / EC-335

## EC-335：主中面最近距离的有界多上界分层

当前基线：v4.1.335 / EC-335；输入 v4.1.334 / `a16d5fe1aef185239f5368f71b4118073147af65`（ZIP SHA256 `6e1a6ab1b07187254fb4e3876dbbfbf1aa075dbc7a9b7a9d4af408f8e97e0671`）；下一次有效生产修复为 EC-336。

**本轮生产优化：主中面最近距离的有界多上界分层。** 依据 DESIGN §7.1–7.3，EC-334 的最优单次双组划分在目标下界呈阶梯分布时，仍会让高组内大量不可能改善距离的点板对进入精确窄相位。EC-335 新增 `_surface_upper_plan`，保留 EC-334 初次最优双组切分及原准入，复用一次排序和严格右侧秩计数，按各已分组的真实边际节省量贪心选择后续分界，最多四组。新增分界要求父组至少1024点板对、节省至少256对且至少父组的八分之一；相同上界不拆分、相等下界保留、并列取较小分界。执行前按未修改的原上界一次分类，按原点序、目标序和两套补偿字逐组执行原精确核，空目标组不执行、末组保留原银行、组间及时释放和检查取消。无足够节省时保留原两组或原 dense 路径。原全认证 dense/叶组入口、混合/全不确定回退、种子、原 FP64 距离、积分网格、材料 IoU、C/Q/F、双向距离、容差、best、训练、网络、配置及数据契约保持。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项通过（0.127s）；`python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共118项，117通过、1项 CUDA BF16 条件跳过、0失败/错误（14.121s，退出0）。实际上传 EC-334 和修改后的 EC-335 生产 `_SurfaceDistance.nearest` 在相同16×16中点网格、128个目标（半面近板、127个0.25至7.25距离平行板）、目标块128、固定交错点序下，旧精确核调用 `(256×1,144×5,112×127)`，新 `(256×1,144×5,48×59,32×95,32×127)`，精确点板对15200→10912（减少28.210526%）；256个 FP64 最短距离与完整穷举核及旧版逐位一致，SHA256 `ccdc54433eabaf4cf41c910317380b90d4084a7b2fd3bdb4f5b40fbedc004aef`。专项还覆盖真实混合旋转补偿、257点非满组、原点序/目标序、第三组之前取消、双向共享评分、既有严格相等、空低组、低选择性和混合/全不确定路径。合成计算对数不是端到端速度、RSS 或训练收益，未作墙钟性能对照。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 最大四组及后续分界的局部八分之一门槛是自主选定的内部工作策略，不是生成板数、积分网格、容差或精度限制。保留初次双组最优切分，后续为贪心细化，不声称多组全局最优或任意模型提速；最多增加两个分组执行及 O(P+B) 标量工作区，实际排序、索引、取消响应和紧凑核成本依输入而异，低选择性回退原路径，最坏精确搜索复杂度不变。依赖原有限性认证和精确 FP64 核，不声称修复全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-334 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_surface_upper_plan`：保留初次最优双组准入，复用排序和秩统计细化至最多四组；`_surface_certified_minimum` 固定原组身份、逐组执行原精确核。
- `tests/geometry_metrics.py`：实际生产 staircase 反例、真实混合旋转与补偿字、取消及共享评分；保留全部旧测试。

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_refinement_reduces_staircase_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_refinement_preserves_compensation_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-334：主中面最近距离的秩计数最优双上界分层

当前基线：v4.1.334 / EC-334；输入 v4.1.333 / `ed62ed70caf5e845ba525940cd5c3c34824e418c`（ZIP SHA256 `710443eef247e2dcbd032108fe5c35fafcb4b5365a4ba9e6df31aee13c46dd92`）；下一次有效生产修复为 EC-335。

**本轮生产优化：主中面最近距离的秩计数最优双上界分层。** 依据 DESIGN §7.1–7.3，EC-333 仅按已知逐点上界的范围中点二分，少数较远点可把中点抬至所有目标下界之上，导致实际可省的大量精确点板对仍被计算。EC-334 在 `_surface_certified_minimum` 的原全认证路径内按实际存储的有限上界和认证下界排序标量副本；遍历每个不同上界的最后一个位置，以 `k × count(lower > u)` 选择节省精确点板对最多的一次双组划分。`searchsorted(side='right')` 保留相等目标；上界相等的点不拆分，节省量并列时选最小上界，仍沿用原1024对、至少256对且四分之一的工作准入。仅对最终分界构造原序点/目标掩码，空低组候选不执行精确核；高组保留原银行，补偿字对齐并在排序前后和组间检查取消。原全认证 dense/叶组入口、混合或全不确定回退、精确距离、积分网格、材料 IoU、C/Q/F、双向距离、容差、best、网络、训练、配置、数据契约均不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项专项和原3项分层专项共5项全部通过（0.233s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共116项，115通过、1项 CUDA BF16 条件跳过、0失败/错误（13.236s，退出0）。上传 EC-333 与 EC-334 生产 `_SurfaceDistance.nearest` 使用相同16×16中点网格、128个目标（半面近板、0.25距离平行板、126个1.0至1.24414距离平行板）、目标块128，旧上界范围约0.125至7.50104，范围中点高于所有其余认证下界；旧精确核调用 `(256×1,256×127)`，新 `(256×1,144×1,112×127)`，精确点板对32768→14624（减少55.37109375%），256个距离与完整穷举核及旧版逐位一致，SHA256 `0ee3e7dcf093b05d1c387860b31eb164dd6043ecfa47ae0c6ac2ed2db4e234bb`。原 EC-333 合成算例进一步从8576对降至6768对（减少21.08208955%），距离 SHA256 保持 `573b0950f380782126f73f3e0bf8ea80b50fa6cce5578ae0e82ac1d4075f8107`；专项还覆盖随机交错点序、独立枚举分界核对、重复上界、相等下界、空低银行、不具选择性的原密集回退、真实混合旋转补偿、取消、奇数叶组和共享双向评价。合成计算对数不是实际端到端加速或学习收益，没有进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 自主选择在已认证且原工作门槛准入的块中求最佳单次双组分界；最优仅指该块在固定认证下界、固定当前上界与高组完整候选下的精确点板对数，不是全局搜索最优、动态重分层或实际耗时最优。排序和秩统计增加 O(P+B) 标量工作区及排序开销；低选择性、原中点已最优或不满足节省门槛时可能无收益，最坏精确搜索复杂度不变。保留 EC-332 混合/全不确定范围回退及 EC-333 准入阈值，不新增容差、模型限制或几何近似，不宣称修复全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-333 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_surface_certified_minimum`：对排序的有限上界取不同值的末端；按右侧查找计算每个有效切分的实际精确对节省量，取最大值；保持原工作准入及完整窄相位。
- `tests/geometry_metrics.py`：新增真实生产入口反例和空低组/低选择性专项；更新原 EC-333 工作量预期至新实测值，保留逐位结果、取消、相等和混合补偿验证。
- 自主选择本轮：仅解决已实测的范围中点漏剪与次优双组分界，不改变正式数学或增加工程性门禁。

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_split_uses_rank_counts_not_range_midpoint`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_split_empty_low_bank_and_unselective_fallback`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_dense_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_keep_equal_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.333 / EC-333

## EC-333：主中面最近距离的已认证逐点上界分层剪枝

当前基线：v4.1.333 / EC-333；输入 v4.1.332 / `a760865e671b42df577611b1d1b1904039cc2460`（ZIP SHA256 `38ff55782865a2bed493e044df2babc8c2e93950e95e67f5b94cfb2ac7b76cf4`）；下一次有效生产修复为 EC-334。

**本轮生产优化：主中面最近距离的已认证逐点上界分层剪枝。** 依据 DESIGN §7.1–7.3，EC-332 已认证的整查询点块及平面叶组以组内最大精确最近距离筛选目标；少量远距离点会使大量已知近距离点也进入不必要的精确点板计算。EC-333 新增 `_surface_certified_minimum`：在有限已知上界范围中点按原序分成低/高两组，仅当低组可严格排除足够候选时实施分层；低组使用自身最大精确上界，高组保留原候选，候选相等仍计算，空低组候选保持已知最小值。沿用原精确核、全局与叶组真实种子、点序与五组系数/补偿字，组间释放工作区并检查取消。只用于全部候选均已认证的路径，原混合/全不确定范围完整精确回退不变；原积分网格、材料 IoU、C/Q/F、双向距离、容差、best、网络、训练、配置和正式数据契约不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项真实专项全部通过（0.232s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共114项，113通过、1项 CUDA BF16 条件跳过、0失败/错误（15.008s，退出0）。实际上传 EC-332 与 EC-333 生产 `_SurfaceDistance.nearest` 在同一默认16×16中点网格、128个目标（1个覆盖半面的近板、1个中等距离平行板和126个更远的同尺寸平行板）、目标块128下，真实精确核调用从 (256×1, 256×127) 变为 (256×1, 192×1, 64×127)，总点板对32768→8576（减少73.828125%）；256个 FP64 最短距离与完整穷举核及旧版逐位一致，SHA256 `573b0950f380782126f73f3e0bf8ea80b50fa6cce5578ae0e82ac1d4075f8107`。新增专项亦验证真实混合旋转补偿的65点条带及尾点、原序交错查询、严格相等保留、组间取消、17×17双向共享评价及非满点块。合成精确对数不是端到端速度、RSS 或学习收益；没有进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响测试退出。

**剩余边界：** 1024点板对、至少256个可省点板对及至少四分之一减少量是自主选定的内部工作准入策略，不是距离近似、容差、板数或网格上限。采用一次二分而不是全局最优分组；上界一致、低选择性或不满足门槛时使用原精确计算，新增布尔筛选、索引及分组调用可能增加开销，不保证任意数据提速或 RSS 降低，最坏搜索复杂度不变。依赖原向外区间有限性认证及原 FP64 窄相位，混合不确定块保留 EC-332 回退，不宣称修复此前所有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-332 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_surface_certified_minimum`：使用现有认证下界及实际逐点最小距离，按范围中点对低/高组选择精确计算；保留相等目标及原始组内点/板顺序。
- `_surface_block_minimum`：接入全部认证的实际查询块及叶种子更新之后的候选银行；不接入任何混合或全不确定叶组。
- 自主选择本轮：复现共同最大上界造成的精确点板对放大，再以一次有界分层减少实际工作；未改变评分数学或增加工程性门禁。

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_dense_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_keep_equal_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-332：主中面最近距离的逐目标有限性认证与混合候选精确回退

当前基线：v4.1.332 / EC-332；输入 v4.1.331 / `7d3c185991ae9e876613b0afbd7443cd86840476`（ZIP SHA256 `17a337b9144496ea7aeb86ed909dcab8a841baacba28755af591541b9886688c`）；下一次有效生产修复为 EC-333。

**本轮生产优化：主中面最近距离的逐目标有限性认证与混合候选精确回退。** 依据 DESIGN §7.1–7.3，EC-331 的实际平面点区间在任一目标的坐标或范数上界不确定时整块放弃筛选，导致其他已可安全拒绝的目标进入精确计算。EC-332 将原向外舍入及有限性认证改为逐目标判断：仅认证行计算原保守残差下界，未认证行以内部负无穷哨兵保留（并非物理距离）；全部未认证时仍返回原 None。整块 dense 路径与父组继承只拒绝下界严格超过现有精确上界的已认证目标；混合叶组对保留的完整点组和候选按原精确核计算，不选新种子、不跳过零距离点，保持实际范围错误、原序回写、中心/旋转/尺寸及补偿字对齐。全部认证时保持旧种子及叶更新；原整板种子、积分点、取消检查、缓存、C/Q/F、双向距离、容差、best、材料 IoU、正式网络/训练/配置及数据规范不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增1项混合叶组专项及3项直接相关既有专项共4项通过（0.047s）；全新进程 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共111项，110通过、1项 CUDA BF16 设备条件跳过、0失败/错误，17.560s，退出码0。实际输入 EC-331 与修改后 EC-332 生产 `_surface_block_minimum` 在默认16×16点网格、128块同向目标（2个极端有限但区间未认证目标、1个可能改善目标、125个认证分离目标）、人工给定0.25及部分0的已知上界上，精确点板对32768→768（减少97.65625%），窄相位均8次，256个最短距离位模式一致，SHA256 `507fb26740df11bc66919522d7c6b7db7aaee9666bf2ca202d97270795d7db54`。专项另覆盖真实混合旋转补偿、交错目标顺序、奇数点组、边界相等、全部未认证、零上界仍执行不确定行及真实范数/坐标溢出；全套相关回归包括共享评价。该合成单块计数不是实际端到端速度、RSS 或训练收益；未做墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响 unittest 实际退出码。

**剩余边界：** 逐目标有限性认证及负无穷哨兵是内部保守搜索策略，不是新的物理距离、几何容差或生成限制；沿用原点块/目标数量及树工作准入。收益限于实际到达、同时具有不确定行和可严格排除的认证行的块；全认证或全不确定、低选择性时无新增拒绝，逐行布尔归约与混合压缩有额外成本，最坏复杂度不变。不改变此前整板筛选、全局零距离短路或已存在的范围语义；不声称修复所有浮点边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时和 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-331 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_surface_tile_lower`：逐目标认证两项投影、加法及未截断范数上界；混合银行只对认证行计算原下界，按原索引回填。
- `_surface_point_tiles` 与 `_surface_block_minimum`：严格比较保留未认证行；混合叶组对全部原叶点和剩余目标直接走精确核，避免新增种子或零距离点短路隐藏失败。
- `tests/geometry_metrics.py`：新增混合叶组实际专项；更新两项原本针对整块回退的工作量断言，保留原有限性、误差和取消覆盖。
- 自主选择本 EC：修复 EC-331 遇到混合范围目标时不必要的全块精确工作，不更改正式评分数学或新增工程性门禁。

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_mixed_certificates_preserve_full_uncertain_leaf`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_keeps_compensated_and_uncertain_rows`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_empty_equal_and_uncertain_subtrees`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_tile_uncertain_ranges_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

---

# RGFormer 施工证据 · v4.1.331 / EC-331

## EC-331：主中面最近距离的平面点组树保守候选继承

当前基线：v4.1.331 / EC-331；输入 v4.1.330 / `98e701d99282ff0e415a90a379e6bf882191303e`（ZIP SHA256 `7afe9899aa3c5b42f1ab2981dbdd6f568894ff253e40ef77c1d21a897fc294fc`）；下一次有效生产修复为 EC-332。

**本轮生产优化：主中面最近距离的平面点组树保守候选继承。** 依据 DESIGN §7.1–7.3，EC-330 主中面小目标二维分组仍逐叶重新筛选全部目标。EC-331 在 `_surface_point_tiles` 的原稳定空间划分中，对至少四个名义叶组、至少32个候选且达到原8192点板对门槛的父组，使用 `_surface_tile_lower` 的既有向外舍入与有限性认证。仅当整组的保守距离下界严格大于该组已知逐点精确距离上界的最大值时，才允许后代继承拒绝；相等或范围不确定不新增拒绝。全拒绝子树不再排序或执行窄相位；部分拒绝按原序同步保留中心、旋转、半尺寸和两类补偿字，兄弟组共享紧凑银行。叶组仍使用原精确种子与最小距离更新；范围不确定完整回退，筛选后检查取消。保留原叶组预算、窄区域连续条带、点序回写、非小目标 dense 路径及材料 IoU 首覆盖积分。正式网络、训练、配置、数据规范、指标公式和 best 规则不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项实际专项全部通过（0.384s）；全新进程直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共110项，109通过、1项 CUDA BF16 设备条件跳过、0失败/错误，18.358s，退出码0。实际输入 EC-330 与修改后 EC-331 的生产 `_surface_block_minimum` 在默认16×16中面网格、128块混合旋转目标、真实已访问平行板上界算例中，累计区间筛选目标行1024→904（减少11.71875%），筛选次数8→11，精确点板对均4352；256个最短距离与输入版及完整穷举核逐位相同，SHA256 `fd0d606c76e619bec6ce9a1e6dade79dce01ffed3f163b078d311ac6ee51c0fc`。另覆盖全拒绝无需排序、界相等、补偿字同步、奇数点组、不确定区间、真实溢出、取消及共享双向评分。曾在交互解释器重载源码后误复用旧测试类，导致旧异常类型和旧私有函数签名冲突；该次运行不作为有效回归，以上结果均以独立新进程为准。非项目 spreadsheet runtime 启动预热告警未影响实际 unittest 退出。

**剩余边界：** 四个名义叶组、32候选和原8192点板对为自主选择的内部工作准入策略，并非模型、网格或板数限制。父组不具选择性时额外区间检查、索引和临时数组可能增加开销；原全块不确定回退仍保留，不能宣称修复全部浮点边界。累计筛选行计数不等于墙钟加速、RSS 降低或学习收益；未做真实模型端到端性能比较，最坏搜索复杂度不变。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际几何评分耗时和 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-330 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py`：平面点组树继承已认证不可能改善上界的候选拒绝，保持既有窄相位和数值边界。
- `tests/geometry_metrics.py`：新增两项实际生产专项；旧 EC-325 分组对照隔离本轮父组筛选，保留历史验证意图。
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_inherits_certified_target_banks`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_empty_equal_and_uncertain_subtrees`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-330：材料 IoU 三维点组树的保守候选继承

当前基线：v4.1.330 / EC-330；输入 v4.1.329 / `4f0955908ef5e8813443605dccc3ee9a238c231f`（ZIP SHA256 `6b027c4d01b70c22eca5580a0a289cd79df9912a20289970ec25e8e0d03f2a01`）；下一次有效生产修复为 EC-331。

**本轮生产优化：材料 IoU 三维点组树的保守候选继承。** 依据 DESIGN §7.2–7.3，EC-329 在小目标三维分组中每个叶组均重新筛选整块目标。EC-330 在 `_material_block_hits` 的原小目标分组路径，对至少四个名义叶组、至少16个候选且达到原点板对门槛的子树，先复用 `_material_tile_candidates` 对实际父组点区间逐目标作向外舍入与有限性认证。仅严格分离的行可被后代继承拒绝；空子树无需排序和窄相位，部分拒绝按原序同步压缩中心、旋转、半尺寸和两类补偿字，两个子组共享缩小的银行。未达父组门槛仍按原稳定中位划分和叶组筛选，范围不确定的行保持原精确计算，每次筛选结束检查取消；不因其他目标覆盖全部点而跳过未认证行。小块、跨度非有限及 EC-329 非小目标实际点块的行为保持。原随机积分样本、首覆盖、精确盒体判定、面积/体积归约、主中面指标、best、网络、训练、正式配置与数据规范不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项实际专项及既有首覆盖积分专项共3项通过（0.733s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共108项，107通过、1项 CUDA BF16 设备条件跳过、0失败/错误，21.809s，退出码0。实际输入 EC-329 与修改后 EC-330 生产 `_MaterialMembership.uncovered` 对同一 PCG64(330) 合成1024个源局部样本、128个空间分布小目标（混合旋转、重复板、明确面接触），原区间筛选16次、累计2048目标行；新版23次、累计1292目标行（减少36.9140625%），精确窄相位均16次、11712点板对，1008个未覆盖点原序和 FP64 位模式一致，SHA256 `bbea09e09a2ccfdce326b81c2e1b3282a4224e4f9fc202a163b47b1bbaaff86d`。另实测全拒绝父组只作一次区间筛选、不排序或运行窄相位；专项覆盖奇数尾块、补偿字同步、真实范围错误、取消，并保持既有共享评价及独立标量积分对照。区间目标行计数不等于墙钟性能、端到端 RSS 或学习收益；未做实际速度对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 四个名义叶组、16候选、原16384点板对等为自主选择的内部工作准入策略，不是模型板数或积分上限。父组无有效拒绝时会增加区间调用、点范围计算和临时索引；低选择性时累计筛选行数也可能增加。按深度优先方式共享各层候选银行，部分拒绝才产生新数组；祖先和待处理兄弟的银行及原点索引/窄相位工作区仍占内存，不宣称固定总内存、实际 RSS 下降或普遍提速。最坏搜索复杂度不变。沿用原 binary64 正常舍入及保守区间认证，不新增近似距离、几何容差或范围错误屏蔽，不宣称修复所有既有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际材料 IoU 时间与 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-329 全部有效待验。

### 生产实现及专项入口

- `rgformer/metrics.py::_material_block_hits`：对已准入三维空间分组的父组筛选并继承保守候选，保持原点组遍历、逐行误差保护和窄相位。
- `tests/geometry_metrics.py`：新增父组候选继承、空子树、补偿字、奇数点组及不确定范围的实际专项；保留所有原测试。
- `tests.geometry_metrics.TestVolumeMetrics.test_material_candidate_tree_inherits_compact_target_banks`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_candidate_tree_empty_contact_and_uncertain_subtrees`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_integral_keeps_first_cover_and_rng`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`

## EC-329：材料 IoU 实际查询点块的三维保守候选剪枝

当前基线：v4.1.329 / EC-329；输入 v4.1.328 / `489d7e82d1e66d7bb47636599e4dfccc542c9947`（ZIP SHA256 `e3afa696e5c81d3c85a218a1da11b2194824c553f84edcf62996fe428e695033`）；下一次有效生产修复为 EC-330。

**本轮生产优化：材料 IoU 实际查询点块的三维保守候选剪枝。** 依据 DESIGN §7.2–7.3，原整源盒区间无法排除部分仅在源板边缘接触、但与实际随机积分点块严格分离的近同尺寸目标。EC-329 在 `_material_block_hits` 的原大块、非小目标 dense 分支复用 `_material_tile_candidates`，一次计算实际活跃点块的三维向外区间，同时包围原高字、补偿字、三项求和各结合顺序及平移。逐目标有限性认证且严格分离才拒绝；接触及不确定行保留。全拒绝返回原序全 false 掩码，部分拒绝按原序同步压缩五组数组，保留精确 `_local_box_residual`；跨度非有限、小块和原小目标分组路径不变。新增取消检查，不因其他目标覆盖全部点而跳过未认证行。保持 PCG64 抽样顺序、首覆盖归约、面积/体积权重、主中面 C/Q/F 与双向距离、best、网络、训练与正式规范/配置/数据契约。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项专项全部通过（0.194s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共106项，105通过、1项 CUDA BF16 设备条件跳过、0失败/错误，13.726s，退出码0。实际输入 EC-328 与修改后 EC-329 的 `_MaterialMembership.uncovered` 在默认1024点/128目标分块、PCG64(329) 固定样本、128块同尺寸目标（3块部分覆盖、125块边缘接触）上，整源候选均为128，实际点块认证后剩3个目标，精确点板计算量131,072→3,072（下降97.65625%），窄相位调用均1次，334个未覆盖点原序及 FP64 位模式相同，SHA256 `a7cc5132421548868150627ebc86f66c1b2d8d97eaa91da3d562b18e7f2b979c`。专项覆盖全拒绝/部分拒绝、严格接触、真实混合旋转补偿、范围不确定行与真实溢出、取消、完整共享 IoU 和1025样本尾块；原小目标分组与主中面测试通过。合成单源计数不代表端到端性能、RSS 或学习收益；未做墙钟对比。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 仅原64点、16目标、16384点板对等大块策略准入且有限跨度、非小目标分组的路径新增一次区间筛选；这些是内部工作选择策略，不是积分、生成或板数限制。高度重叠、低选择性、范围不确定时可能无收益，附加区间运算有成本，最坏复杂度不变。沿用原 binary64 正常舍入和补偿边界；任何逐目标不能认证的行保留原精确计算。不宣称普遍提速、实际 RSS 降低或修复全部既有数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际 IoU 耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-328 全部有效待验。

### 实现与专项入口

- `rgformer/metrics.py::_material_block_hits`：复用实际三维查询点区间，在原 dense 回退中排除严格分离且有限认证的候选。
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_query_interval_prunes_same_size_targets`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_query_interval_preserves_tails_and_range_errors`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_dense_query_interval_keeps_shared_first_cover_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`

## EC-328：主中面最近距离的实际查询点块保守剪枝

当前基线：v4.1.328 / EC-328；输入 v4.1.327 / `74a3b8523afa14073bb1efea6378b168e15228cf`（ZIP SHA256 `b9c08f5da53c3fbbb46db524c5d8374c6a4a5effa8115cf3220dcc14b19631fc`）；下一次有效生产修复为 EC-329。

**本轮生产优化：主中面最近距离的实际查询点块保守剪枝。** 依据 DESIGN §7.1–7.3，EC-327 整板候选下界无法排除某些在整板边缘相接、但与实际中点积分查询块严格分离的近同尺寸目标。EC-328 在 `_surface_block_minimum` 已通过原大规模平面块门槛、但未满足小目标局部点组启用条件的 dense 回退分支，复用 `_surface_tile_lower` 的实际查询点范围、高低字系数/中心补偿、向外区间及有限范数上界认证。以严格大于当前最大最近距离的条件排除目标；所有候选均排除时直接保留原最近距离，部分排除时按原序同步压缩中心、旋转、尺寸和补偿字，使用原精确窄相位。若区间不能认证、存在非有限范数风险或跨度不有限，则维持完整 dense 回退。保留原全局种子、整板候选下界、局部点组、小块路径、缓存、取消、积分顺序、面积权重、C/Q/F、双向距离、容差、best、材料 IoU、正式模型、配置及数据契约。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项专项及 EC-327 隔离专项共3项全部通过（0.361s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共103项，102通过、1项 CUDA BF16 设备条件跳过、0失败/错误，12.923s，退出码0。实际输入 EC-327 和修改后 EC-328 生产路径分别运行默认16×16中点网格、125个同尺寸目标（1个平行最近板及124个边缘相接侧板）、目标块128的相同算例，原种子(0,0)与整板下界不变，精确点板计算量32,000→256（下降99.2%），窄相位调用2→1，256个 FP64 最近距离逐位一致，SHA256 `3e1f6abef3aeb99bc053fc0017b6f6e64e2d0d8f2f42edd01455b0f9f3b2639a`。新增专项覆盖部分候选压缩、真实混合旋转补偿字、边界相等、有限不确定回退、真实范数溢出报错、取消及共享双向评价的奇数网格/尾块；原 EC-327 专项仅隔离本轮后置筛选以维持原对照意义。合成点板计数不代表真实模型端到端速度、RSS 或训练收益，未做墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响测试退出。

**剩余边界：** 新筛选仅适用于原大规模平面块门槛内、未满足小目标局部点组条件且有限跨度的 dense 分支；不新增板数、积分网格或点数限制。整板下界本已充分、候选高度重叠、查询范围覆盖大部分目标、低选择性或任一候选范围不确定时可能没有收益；多一轮区间运算可能增加成本，最坏复杂度不变。沿用原 binary64 正常舍入及 hypot 精度前提；任何不能认证的区间保留完整原计算，不宣称普遍提速、实际 RSS 降低或修复此前全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评价时间和 RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-327 全部有效待验。

### 实现与专项入口

- `rgformer/metrics.py::_surface_block_minimum`：在原 dense 回退中加入实际活跃查询块区间拒绝；不修改共享距离公式或原候选界。
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_prunes_same_size_targets`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_keeps_compensated_and_uncertain_rows`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_prunes_same_size_targets`（隔离本轮后置筛选，保留 EC-327 专项）
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`

## EC-327：主中面最近距离的整板多轴保守候选下界

当前基线：v4.1.327 / EC-327；输入 v4.1.326 / `fc70973c7073d1e2db1f27bd77dcd9589f4802ba`（ZIP SHA256 `f71722ce4c52dfb7e0bde5a96cdf9c3ecd0762ecb02503bdafbbe3a063a7d47f`）；下一次有效生产修复为 EC-328。

**本轮生产优化：主中面最近距离的整板多轴保守候选下界。** 依据 DESIGN §7.1–7.3，EC-326 的多轴投影仅在局部点组路径生效；同尺寸板件、小点块和未准入局部组的路径仍使用整板单轴下界。EC-327 复用原对称源板区间的向外投影 reach 及高/低字补偿，保持原单轴下界独立选择第一个全局精确种子；仅对真正可加强的候选逐目标核查投影、平移及未截断局部坐标范数的有限上界，允许使用原45/64两轴与36/64三轴保守投影强化整板拒绝下界。范围不确定的候选保留原单轴筛选，不强制提前访问，也不掩盖旧路径实际发生的距离错误。保留精确距离、原候选块和种子顺序、缓存、局部点组、严格比较、取消、原积分顺序、C/Q/F、双向距离、容差、best、材料 IoU、正式网络、配置及公开接口。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项及 EC-326 局部剪枝专项共3项全部通过（0.261s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共101项，100通过、1项 CUDA BF16 设备条件跳过、0失败/错误，13.199s，退出码0。实际上传 EC-326 原生产搜索与修改后 EC-327 生产搜索，在默认16×16中点网格、125个同尺寸目标（一个部分重叠的真实最近板与124个斜向分离板）、目标块128上，精确点板计算量32,000→256（下降99.20%），窄相位调用2→1，256个 FP64 最短距离逐位相同，SHA256 `4f9279204aa3cac8b7a2b6e3d5df7489938babe105ec7a53d6634377147687ec`。新专项另与原单轴规则和完整穷举距离、流式缓存及共享双向评价对照；真实极端距离溢出仍报错。合成计数不代表实际端到端速度、RSS 或训练学习收益；未做墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响 unittest 实际退出。

**剩余边界：** 整板投影必须具有足够的多轴共同分离且通过逐目标有限上界认证才可能改善原筛选。重叠、单轴主导、极小尺度或范围不确定时可能无收益，附加向量工作有成本；保守未截断坐标范数上界可能拒绝某些本可安全加强的候选；最坏复杂度不变。保守权重和有限性认证不是距离近似、几何容差、积分网格或板数限制。目标平台正常 binary64 舍入及 hypot 精度、Windows/NumPy、真实板数分布的端到端评价时间和 RSS 仍须验证，不承诺普遍提速或实际 RSS 降低。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-326 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py` 将原 `_local_abs_lower` 的向外区间计算提取为 `_local_abs_interval`，同时返回既有绝对值下界和投影 reach；材料调用原包装接口，计算行为保持。新 `_surface_source_lower` 独立返回旧种子下界及新拒绝下界；平面残差再向零舍入后才计算候选多轴投影。对确有改善且原区间确定的目标逐行用 |中心高字|+reach+|中心低字| 向外舍入包围局部坐标，对未截断坐标范数取向外上界，任一非有限则不加强该目标。多轴投影保留 EC-326 的严格小于1的 L2 权重与次正规回退；有限但无法认证上界的候选保留原单轴下界。
- `_SurfaceDistance` 全局 seed 始终由原单轴下界首次严格最小者选出，不以新下界重排序，不改变各目标块的完整变换校验、stream 缓存、候选访问或 `nearest` 内原局部窄相位。新增整板筛选适用于此前未准入局部分组的同尺寸及小点块；不改变各源板面积积分、原点索引和双向距离公式。
- `tests/geometry_metrics.py` 新增两个真实生产专项：默认网格同尺寸125目标的实际点板对计数、逐位全精确对照、强制流式缓存和非满尾块、正式共享双向评价；原种子排序不同于强化下界时保持种子、混合旋转及补偿宽指数全源区间与精确核对照、逐目标范围不确定保留及真实窄相位溢出。原 EC-326 局部投影专项隔离本轮整板筛选，确保仍验证其本来的局部改善；全部旧测试保留。
- 自主选择本 EC：将此前的保守投影改善扩展到默认主指标的整板候选筛选，尤其同尺寸板件；不修改正式规范、配置、网络或训练语义，不增加工程性门禁。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_prunes_same_size_targets`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_preserves_seed_and_range_errors`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_prunes_exact_pairs`（保留局部投影独立覆盖）
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.326 / EC-326

## EC-326：主中面最近距离的多轴保守投影下界

当前基线：v4.1.326 / EC-326；输入 v4.1.325 / `89999a4a11d7eba8a713ad8ac9f0b1f02a1c76a3`（ZIP SHA256 `332383afeb2a6d2b7b015c04160fc497ad81bbfd4e92af14b365419b0a4f38db`）；下一次有效生产修复为 EC-327。

**本轮生产优化：主中面最近距离的多轴保守投影下界。** 依据 DESIGN §7.1–7.3，EC-325 已采用空间连贯二维点组，但每组目标候选下界仍取三个残差轴的最大值；斜向分离目标可能在各单轴上均不足以排除，却已在欧氏距离上确定不能改善现有最小值。本轮仅在原局部区间及距离上界全部通过有限范围检查后，增加最强两轴的 45/64 等权投影和三轴的 36/64 等权投影；二者系数向量的 L2 范数严格小于1，留有明确的浮点舍入裕量。与原最大轴下界取最大值后向零方向舍入；次正规尺度和非有限投影保留原单轴下界。真实距离、全局种子、原点组、补偿、范围不确定 dense 回退、严格比较、取消、积分顺序、C/Q/F、双向距离、容差、best、材料 IoU、网络、配置及公开接口保持。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项真实专项全部通过（0.131s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共99项，98通过、1项 CUDA BF16 设备条件跳过、0失败/错误，12.078s，退出码0。原 EC-325 真实搜索函数与 EC-326 内存加载的相同生产实现，在默认16×16中点网格、125目标（1个平行最近板、124个四象限斜向分离小板）、目标块128上实际 `_SurfaceDistance.nearest` 精确点板计算量8,384→512（下降93.89%），窄相位调用13→9，256个 FP64 最短距离逐位相同且均为1，SHA256 `ec9d9827912e6fc384605ff044ae1117cb51deba78e578a2a9ca6e5979dba98a`。最终落盘生产源码专项另与旧单轴筛选、完整精确距离及共享双向评分对照通过。合成计数不是实际端到端性能、RSS 或学习收益；未进行墙钟性能对比。非项目 spreadsheet runtime 启动预热告警未影响 unittest 退出。

**剩余边界：** 新投影仅用于已准入并通过原有限范围检查的局部点组；固定二进制权重是内部保守筛选策略，不是距离近似或几何容差。仅在至少两个轴具有足够共同分离时可能改进下界，单轴主导、次正规、低选择性及 dense 场景可能无收益，额外向量运算存在成本，最坏复杂度不变。浮点裕量依赖目标平台正常 binary64 舍入及原 hypot 实现的常规精度；目标 Windows/NumPy 仍须验证。未承诺普遍提速、实际 RSS 下降或修复此前全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评价时间/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-325 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py` 新增 `_surface_residual_lower`，使用非负残差下界中最大两项与三项的保守投影。两轴权重平方和 2×(45/64)^2=0.98876953125，三轴权重平方和 3×(36/64)^2=0.94921875，均严格小于1；有意保留远大于正常 FP64 数次舍入误差的相对裕量。只强化原 `_surface_tile_lower`，不改变 `_surface_distances` 或原整板下界、种子、点组组织及遍历顺序。次正规和非有限投影采用原下界；原区间不确定仍直接返回 None 并进行完整窄相位。
- `tests/geometry_metrics.py` 两项专项分别验证真实125目标搜索与全双向共享评价、实际精确计算量和位模式、两轴/三轴/零/次正规/极大有限尺度，以及混合旋转真实补偿距离和原范围不确定回退。保留所有旧测试。
- 自主选择本 EC：处理默认启用主中面评价中的斜向分离剪枝选择性；不新增模型结构、评分阈值或新的近似距离，不进行额外工程性门禁。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_prunes_exact_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_keeps_bounds_and_range_fallback`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.325 / EC-325

## EC-325：主中面最近距离的自适应二维局部点组

当前基线：v4.1.325 / EC-325；输入 v4.1.324 / `b726a68c38eaebdfa01b9875df9ae64b5a458a38`（ZIP SHA256 `577de2aeb416173c76937a6b34cea29ef10df9a5f3ee8962591af2f8217e3062`）；下一次有效生产修复为 EC-326。

**本轮生产优化：主中面最近距离的自适应二维局部点组。** 依据 DESIGN §7.1–7.3，EC-324 主中面距离精确局部筛选仅按全局最大跨度轴排序，二维中点网格形成贯穿次轴的狭长条带，使单组的候选下界和点距上界偏松。EC-325 对宽二维点集在各子区重新选择最大跨度轴，稳定排序并按既有 ceil(N/32) 组数预算分配二分，形成最多32点的空间连贯叶组；次轴跨度已不大于估计条带宽度时保留原单轴连续分组，避免无必要的递归排序。原入选条件、实际目标局部保守区间、种子精确距离、严格最小值筛选、范围不确定 dense 回退、FP64 补偿及源板、目标板块、点距归约顺序保持；按原索引回填逐点最小距离，分组阶段亦支持协作取消。原中点积分、C/Q/F、双向距离、容差、失败处理、best、材料 IoU、正式配置、网络与公开接口均不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增2项实际专项全部通过（0.267s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共97项，96通过、1项 CUDA BF16 设备条件跳过、0失败/错误，13.717s，退出码0。原 EC-324 真实搜索函数与 EC-325 在合成默认16×16中点网格、128块空间分布小目标（混合旋转、固定 PCG64(325) 目标排列、默认目标分块128）上，通过实际 `_SurfaceDistance.nearest`（含初始化和原全局种子）的精确点板计算量28,928→19,456（下降32.74%），窄相位调用均17次，256个 FP64 最短距离逐位相同，SHA256 `045f15b465f4dbeb993239ced53b5cc046767f009f7b6ddc481e098b2c1a80ef`；单次带计数墙钟0.010728→0.009402s。仅为合成单源最近距离测量，不是实际长模型端到端评价、进程 RSS、训练速度或学习收益，不宣称普遍提速。非项目 spreadsheet runtime 启动预热告警未影响真实 unittest 退出。

**剩余边界：** 32点、至少32个候选、至少8192点板对和相对尺寸等均为沿用的内部工作选择策略；新次轴跨度判据及叶组预算是内部空间分组策略，不是生成板数或积分网格上限。稀疏、非均匀、细长或高度重叠几何的选择性因数据而异，递归稳定排序及索引有额外开销，最坏搜索复杂度不变；旧范围不确定及非适用 dense 路径保持，不承诺任意模型提速、固定内存或实际 RSS 降低。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际中面评价耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-324 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py`：新增 `_surface_point_tiles`，沿用原大点板对、小目标及平面点准入条件；每个节点仅以当前局部两轴跨度确定稳定排序轴。按叶组数比例划分原索引，非整块不增加原 ceil(N/32) 叶组数。窄区域直接用原单轴连续叶组。使用显式栈、及时释放父节点局部点坐标副本，分组与叶组均检查取消；不改变原 points×plates 窄相位分块及数值算法。
- `_surface_block_minimum` 仅把原全局单轴条带迭代替换为上述点组生成器；原 `_surface_tile_lower`、候选区间不确定时完整计算、每组种子及后续实际最短距离搜索、逐点写回及外层积分保持。组内零最短距离与保守剪枝语义不变，材料搜索器不修改。
- `tests/geometry_metrics.py`：在真实 `_SurfaceDistance` 默认网格和混合旋转目标上，对照原单轴条带分组及同一真实穷举距离核，逐点 FP64 位模式一致且精确点板对数减少；实际共享几何评价 g=17、257点块与尾块对照原条带和 dense 路径全部指标相同。检查33/65/97/129/257/289点、重复/带符号零、乱序输入、确定性、叶组预算、细长分组和取消。全部旧专项保留。
- 本轮选择优先处理默认启用的主中面指标计算负担，而非继续扩展默认关闭的材料 IoU；只变更计算组织，不改变几何质量定义。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_planar_tiles_reduce_strip_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_planar_tiles_partition_tails_and_narrow_regions`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

---

# RGFormer 施工证据 · v4.1.324 / EC-324

## EC-324：材料 IoU 首覆盖积分的三维局部点组保守剪枝

当前基线：v4.1.324 / EC-324；输入 v4.1.323 / `c03e158163a06c5f64b75bce38aaa1e0a17d6263`（ZIP SHA256 `840ae5817b67182554a1b0bc5acb7c7e101ed3e4d28cdd6b2925e83580d4fb7e`）；下一次有效生产修复为 EC-325。

**本轮生产优化：材料 IoU 首覆盖积分的三维局部点组保守剪枝。** 依据 DESIGN §7.2–7.3，原材料成员搜索器完成源盒粗筛后，仍对当前全部剩余点和所有保留目标构造完整 FP64 点板残差。EC-324 对大源局部点块与较多小目标候选按最大跨度轴稳定中位数二分，形成最多64点的空间连贯工作组；按目标实际局部三轴投影、中心与相对旋转补偿尾项向外舍入保守包围，只有所有相关算术范围确定且某轴严格分离才排除目标。三项投影的三种加法结合及中间范围全部纳入判断，范围不确定的目标仍调用原精确窄相位。保留点的原输入索引、同一目标切片内完整命中归约、原切片访问顺序及跨切片已覆盖点短路；小块及大面积重叠候选保持原 dense 运算。原 EC-323 缓存、PCG64 每板抽样、首覆盖、边界包含、补偿、取消、失败计分、体积权重、主中面指标和 best 规则不变；不改变正式设计、配置、网络及公开接口。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项实际专项全部通过（0.518s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共95项，94通过、1项设备条件 CUDA BF16 跳过、0失败/错误，11.802s，退出码0。原 EC-323 与新生产成员搜索器在固定 PCG64(324) 合成源局部1024点、128个散布于源盒内部的同向小目标（源半尺寸5、目标半尺寸0.2）上的真实精确点板计算量131,072→9,472（下降92.77%），窄相位调用1→16，未覆盖1020点及其原序 FP64 字节 SHA256 完全相同 `b3e5695b49001abe38b829476fa37474772f3ea684e224432487d8cd0cc82873`，单次带调用计数的墙钟0.016223→0.007297s。该测量仅覆盖单源一次成员查询（含真实变换），非完整 IoU/进程 RSS/真实数据/训练速度，不宣称普遍提速。非项目 spreadsheet runtime 启动预热告警未影响实际测试退出。

**剩余边界：** 64点、至少16个目标、至少16,384点板对及较小目标尺寸占比判据均为内部工作选择策略，不是模型板数或积分点上限。点组排序和索引、保守区间工作区、候选压缩、原源/目标变换及缓存另计；密集或低选择性几何可能保留大部分候选并增加排序和筛选成本，小块/非适用范围使用原 dense 路径；最坏复杂度不变。不承诺固定总内存、实际 RSS 降低或任意数据提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 实际 RSS/耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-323 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py` 新增 `_material_tile_candidates` 和 `_material_block_hits`。基于已完成的原真实 `_material_block`，仅在较大点板规模且目标相对源点跨度较小时启用局部三维分组。按最宽轴稳定排序并递归等分（显式待处理栈），末尾组保留实际点数，布尔命中结果按原索引回写。
- 对每个目标框的三个局部坐标建立向外舍入的上下界；分别包围存储相对旋转高字、可选低字及中心位移高低字，涵盖三项乘积和三种二项合并顺序。非有限乘积范围、中间合并范围或最终区间均不能作为排除依据。严格分离才剪枝；实际成员判定仍由原 `_local_box_residual`（含面接触与抵消补偿）完成。每个点组仍验证所有未被保守排除的目标，即使其他目标已经命中；不改变外层首覆盖顺序或提前访问未到达块。
- `_MaterialMembership.uncovered` 仅替换已到达非空变换块的点板命中计算，原精确缓存键、缓存预算、块间取消、残差生命周期和随机积分调用顺序保持。新点组处理期间增加协作取消轮询。
- 新增三项直接功能测试：默认大点块、128目标含旋转/重复/接触及乱序采样，原密集命中与新点组结果一致、实际精确对数减少、原 dense 回退；中心/相对旋转补偿低字、真接触、真实局部范围溢出不能被其他轴的分离掩盖、组内取消；正式共享评价入口的1025点跨块固定 RNG、原 dense 对照、强制小点组及不同点块下独立标量首覆盖真值、重复和反序。全部旧测试保留。
- 真实基线测量在修改前运行上传包原 `_MaterialMembership`，最终源码重新执行相同输入和同一计数方式，精确未覆盖点字节一致。正式默认 `volume_iou: false` 不变；本优化仅在实际启用材料 IoU 且启用工作组策略时发生，不改变中面主指标或学习数学。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_reduce_pairs_without_changing_membership`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_keep_tails_contact_and_uncertain_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_integral_keeps_first_cover_and_rng`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.323 / EC-323

## EC-323：材料 IoU 首覆盖积分的有界候选缓存与源板工作区释放

当前基线：v4.1.323 / EC-323；输入 v4.1.322 / `80d14ad17faf1c119a3aa3a86777a6da7f4067df`（ZIP SHA256 `d57b75930d3d051b487b2763ab8db5e0f0342ee45370824a901213a65c86bd3e`）；下一次有效生产修复为 EC-324。

**本轮生产优化：材料 IoU 首覆盖积分的有界候选缓存与源板工作区释放。** 依据 DESIGN §7.2–7.3，原 `_MaterialMembership` 对每一实际访问的目标切片长期持有五个 FP64 变换数组，包括完全保守排除后的空数组。EC-323 保留逐源板、逐点块的惰性访问及原完整切片变换/补偿/保守筛选，使用精确 `(first, end)` 键记录已确认的空切片；非空变换只在累计逻辑数组字节数不超过1MiB、条目数不超过64时纳入复用缓存，保留已纳入的早期块而非顺序扫描反复驱逐，超预算块在原切片内按需重算并及时释放。单点块积分不保留缓存；每源板积分结束立即释放成员搜索器。原先预测后参考的顺序、每板 PCG64 K 次三元组抽样、首覆盖归属、包含边界的解析盒体判定、原数值失败/取消语义、体积加权交并集及 best 规则不变。不增设板数或积分点上限，不改变正式设计、配置、网络、主中面指标及公开接口。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增3项实际专项全部通过（0.360s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共92项，91通过、1项设备条件 CUDA BF16 跳过、0失败/错误，11.899s，退出码0。最初专项调用误用 TestSurfaceMetrics 类名，未执行新方法；改用实际 TestVolumeMetrics 后通过。非项目 spreadsheet runtime 启动预热警告不影响实际退出码。默认目标分块128、预建12,001目标、每次4个源局部点、连续两次同范围查询的合成测量中，旧/新真实结果完全一致。候选均与源盒重叠但不覆盖查询点时，保留变换逻辑数组字节2,592,216→1,043,928，块94→38，tracemalloc峰值2,480,724→1,062,568字节（下降57.17%），返回时存量2,405,068→974,164，带跟踪耗时0.1489→0.1724s。全部目标与源盒分离时，保留空数组块94→0，峰值183,238→118,108字节（下降35.54%），存量97,880→31,236，带跟踪耗时0.0759→0.0628s。仅为合成单源成员查询的 Python/NumPy 跟踪分配，不是进程 RSS、完整 IoU 评价或训练速度；不宣称普遍提速。

**剩余边界：** 1MiB/64块是内部复用准入策略，限制的是保留非空变换的逻辑数组字节及条目，而非实际峰值内存；源/目标参数银行、精确空范围集合（随已访问空切片数增长）、当前构建/候选压缩/点板残差工作区及其他评价资源均另计。超预算非空块在后续点块中重复变换，密集重叠或大自定义分块时可能增加 CPU 耗时，最坏搜索复杂度不变；不改变未到达范围的惰性校验，不承诺固定总内存、真实 RSS 降低或任意数据提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、真实材料积分 RSS/耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-322 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py`：在 `_MaterialMembership._get_block` 复用真实 `_material_block` 及其数值校验，不重新定义几何粗筛或局部残差。空切片仅记录精确半开区间键，不能从同起点不同终点的结果推断；异常未完成的块不得入缓存。缓存只在多点块时启用，使用字节与条目联合准入，已存块保持原复用；任何超预算块均完整重算并参与实际成员测试，不拒绝板件或提前改变覆盖结果。
- `uncovered` 保留原逐切片取消检查及已覆盖点短路，对未保留的物理变换、残差及 hit 工作区在下一范围构造前释放；`_volume_integral` 完成当前源板积分即释放搜索器。未到达范围不额外求值，晚发真实异常仍在被访问时报告。
- `tests/geometry_metrics.py`：新增默认预算6659目标、分离/非分离、真实弱引用释放、非满尾块及重复调用检查；独立半开范围键、条目预算、空缓存取消、真实晚发溢出及惰性短路；共享正式评价接口的单点块/多点块、强制低预算、重叠/重复/旋转板、逆序及独立 scalar PCG64 首覆盖真值、源板生命周期验证。
- 合成基线使用输入版本原真实 `_MaterialMembership`；两侧预建相同参数，再跟踪实际两次成员查询，不外推为整网收益。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_bounds_physical_blocks_and_reuses_empty_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_exact_range_keys_and_lazy_errors`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_integral_preserves_order_rng_and_source_lifetime`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-322：中面最近距离的大目标变换分块缓存与源板工作区释放

当前基线：v4.1.322 / EC-322；输入 v4.1.321 / `ff1c7952fdf1c5d95f1093580a380d13762acca5`（ZIP SHA256 `4549b012e70c2c43461e8287d7b64dfd788157a26d5464b0bb977e5ebd81ddfc`）；下一次有效生产修复为 EC-323。

**本轮生产优化：中面最近距离的大目标变换分块缓存与源板工作区释放。** 依据 DESIGN §7.1、§7.3，原 `_SurfaceDistance` 在每块源板的全部点积分期间持有所有目标板的 FP64 相对中心、相对旋转、半尺寸及两类补偿残差，且下一源板的初始化与上一源板的工作区短暂共存。EC-322 在目标板数超过4096且超过8个配置板块时，按原块序完整计算并验证每个目标变换，连续 FP64 数组仅保存每目标一个保守下界；保持同一下界首最小真实种子，独立复制其单行参数并缓存其原始块。之后仅对原粗筛仍有效的块按相同切片重算原变换和补偿尾项，在实际候选压缩前执行完整原块变换，最多保留4个物理缓存块，淘汰后按需重建；各源板积分完成即释放搜索器，不等待下一块源板初始化。小目标及块数较少的情况保持原 eager 变换路径。原距离、下界、种子并列顺序、点序/目标序、精确最小值、面积加权、失败与取消语义、参考直径、材料积分、正式规范和配置不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。三项新增专项真实执行全部通过（0.619s）；直接相关 `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation` 共89项，88通过、1项 CUDA BF16 设备条件跳过、0失败/错误，15.506s，退出码0。覆盖默认4099目标及末尾非满块、实际变换弱引用释放、源板间释放、原种子与下界、实际候选重建及淘汰、相同/不同旋转、FP64 点距离位模式、点分块、共享评价入口、晚发溢出及初扫/重建取消。原 EC-321 与新生产搜索器对同一预建50,000块同向空间分离目标（默认 plates=128，源板16×16积分点，最近板在列表中部）均返回全部256点距离0.125；单源变换初始化及查询的 tracemalloc 峰值11,205,294→538,113字节（降低95.20%），初始化后跟踪存量11,158,010→443,029字节，单次跟踪耗时0.3875→0.4091s。该测量只覆盖一个源板搜索器及其一次查询，不代表进程 RSS、端到端评价或训练收益；不宣称提速。非项目 spreadsheet runtime 启动预热告警未影响测试退出。

**剩余边界：** 4096目标、超过8个板块的准入及4块缓存为内部资源策略，不是生成或评价板数上限。目标参数及每目标一个 FP64 下界仍需线性空间；单源初始全目标变换仍全部执行。重叠、极宽、旋转或其他粗筛低选择性几何可能重建大量块，多点块查询下缓存淘汰可反复重算；缓存上限不包括独立种子、正在构建的块、候选压缩及原窄相位工作区。小目标和少块大分块使用 eager 路径；不保证固定总内存、RSS 改善或所有数据提速。未重跑完整 test_core、真实长模型/数据库、Windows/Python3.11/PyTorch2.10.0 cu128/CUDA BF16、TensorBoard/第三方 PLY 或 P5；保留 EC-01 至 EC-321 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py`：原目标变换数学提取为 `_transform_block`，输入仍为原始连续目标切片；原逐块数值检查与保守下界不变。每目标下界统一写入连续 FP64 银行，不再在流式路径持有所有物理变换。
- `_SurfaceDistance`：小目标保持原完整银行；流式路径完整扫过所有变换后，保持同一 seed/下界/原块顺序，LRU 顺序字典最多缓存4块；种子复制单行，缓存淘汰不会使后续点块失去初始上界。没有自捕获缓存闭包。`_surface_direction` 每源积分结束显式释放搜索器。
- `tests/geometry_metrics.py`：新增实际4099目标的默认分支、跨源板工作区弱引用检查、37目标含旋转的强制流式路径与完整窄相位独立遍历比较、跨缓存淘汰的位模式、完整评分一致性以及晚发范围异常和协作取消。测试原源码均保留。
- 单源合成测量使用上传包原生产实现与新生产实现，输入银行在跟踪前预建；跟踪不替代真实数据的进程 RSS 或速度评估。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_large_target_bank_and_release`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_rebuild_preserves_exact_point_minimum`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_late_validation_and_cooperative_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-321：参考中面直径的分块角点索引与工作区及时释放

当前基线：v4.1.321 / EC-321；输入 v4.1.320 / `b986e09dfbe214be7acaa2aeec4e591e6fe8b77d`（ZIP SHA256 `55e46b16210ac3f834c5eac1c86e792bb1733d2b9c57ad61ac2b5d4e988409a0`）；下一次有效生产修复为 EC-322。

**本轮生产优化：参考中面直径的分块角点索引与工作区及时释放。** 依据 DESIGN §7.1、§7.3，EC-320 大参考直径搜索仍展开全量重复中心、相对角点及排序后的 XYZ 银行，并且递归闭包可能将工作区留至循环 GC。EC-321 对大参考按最多4096板逐块验证实际 FP64 相对角点与三个排序键跨度，第二遍仅写入选定轴的标量键，沿用稳定排序得到原始板件/符号索引。粗筛和真实窄相位按所需索引物化角点块，最多缓存4块，细块上下界直接写入最终数组；递归不捕获自身，正常返回及时释放排序与角点工作区。小参考或少量大角点块保持原直接路径；保留原角点 einsum、中心与偏移分离、排序并列、16叉多级保守剪枝、精确窄相位、真实范围错误、完整验证和取消。中面/材料积分、参考直径、容差、失败记分、训练、网络与正式配置不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。三项新增真实专项通过（0.190s），完整 `python -m unittest -q tests.geometry_metrics` 70项全部通过（6.718s，0失败/错误/跳过，退出码0）。包含原排序及角点位模式、默认大参考流式路径、禁用循环 GC 后真实弱引用释放、末块非法偏移、取消、范围错误与既有几何/独立 JSON 回归。原 EC-320 与新生产直径函数在同一50,000板乱序空间分离合成参考、默认 corners=512 上，直径均为99999.35046866895573；tracemalloc 跟踪峰值 24,005,416→9,633,070 字节（下降59.87%），返回时跟踪存量 9,721,768→13,652 字节；单次跟踪耗时 0.1745→0.2408s。输入参数银行预建，测量仅覆盖直径阶段，不是进程 RSS、端到端评价或训练收益；此次不宣称提速。非项目 spreadsheet runtime 启动预热告警未影响 unittest；未重跑完整 test_core、固定评价整网或真实设备。

**剩余边界：** 4096板暂存粒度、4块缓存及至少9个细块的准入是内部资源策略，不是板件数上限。仍需完整 FP64 参考参数、单轴全角点键及稳定排序索引（排序期间共存）、线性级多级区间和原精确距离块工作区；角点块可能因缓存淘汰重建，排序及两遍偏移计算增加 CPU 成本。重叠或极宽区间下最坏搜索仍为平方级；小参考及很大的自定义 corners 分块使用原全角点路径。不保证固定总内存、RSS 下降、任意数据提速或修复原角点公式其他极端边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长参考及默认/非默认分块的 RSS/耗时、完整 test_core、固定评价/训练链路、真实数据库学习、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-320 全部有效待验。

### 施工依据与生产实现

- `rgformer/metrics.py`：原相对角点公式统一为 `_reference_corner_offsets`；大规模按板块保留原 NumPy einsum 运算，先完整验证、获取全局键跨度，后按唯一排序轴构造标量键。原 stable argsort 返回板件索引×4+符号索引，仍可回到原角点顺序；不生成绝对世界角点。
- `_reference_corner_block` 按块精确去重所涉及的板件，计算同一四角公式后恢复所需中心与符号。`_reference_diameter` 统一按块读取，原上下界与距离函数不变；缓存限定4块，细界数组直接分配，递归显式传入自身避免循环引用。分块和缓存是工作区决策，不增加几何限制。
- 三项新增测试覆盖普通及大公共平移、重复键和尾块、原始中心/偏移位模式、原顺序回退、共享失败尺度、默认实际准入、弱引用生命周期、晚发非法偏移、取消及真实范围异常。新增测试源码初次写入有转义语法错误，已修正后实际运行通过；生产源码未受该错误影响。
- 合成测量直接执行上传包原生产模块及新生产函数，同一预建 FP64 参数银行，依次测量各函数的直径阶段；单次 tracemalloc 峰值/存量不是目标 RSS，跟踪耗时增加，不能承诺提速。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_order_and_corner_identity`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_large_workspace_and_release`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_late_validation_and_cancel`
- `python -m unittest -q tests.geometry_metrics`
- `python -m unittest -v tests.fixed_evaluation test_core`（统一待验）

### 交付

版本同步为 4.1.321；保留正式规范、全部既有源码和测试、配置、依赖、样例、有效待验及 Git 历史。下一次有效施工 EC-322。

---

# RGFormer 施工证据 · v4.1.320 / EC-320

## EC-320：参考中面角点直径的多级保守块剪枝

当前基线：v4.1.320 / EC-320；输入 v4.1.319 / `d9eeb41c91f333f275e15d4a23ba1a4ae0cd8dba`（ZIP SHA256 `bb2d25618fbac19caebb828e1217c3d15dc6592b1e897b24d15d3247c82d03ca`）；下一次有效生产修复为 EC-321。

**本轮生产优化：参考中面角点直径的多级保守块剪枝。** 依据 DESIGN §7.1、§7.3，参考全部中面角点的最大两两距离必须采用 CPU float64 精确分块计算。EC-319 即使仅剩一个真实精确角点块对，仍逐行遍历全部细块对的保守上界；长参考的粗筛成本仍随块数平方增长。本轮在原空间排序与真实端点块种子之后构建16叉多级区间树，独立保留各层中心/相对角点偏移的极值，使用原向上保护的 `_corner_block_upper`，只展开仍可能达到当前精确最大值或范围不确定的节点对。同节点展开三角子块、不同节点展开笛卡尔子块，原 `_corner_block_diameter` 精确窄相位、角点构造、FP64 距离公式、真实不可表示范围错误及协作取消保持。小规模沿用原直接或单层遍历；中面/材料积分、重复板面积权重、参考直径与容差、失败记分、训练/模型/正式配置不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。原 EC-319 与新生产函数实际计算相同的4096块乱序空间分离参考板件（16,384角点，内部 corners=16，非默认分块），直径均为8191.224579324283；上界元素比较524,800→522（降低99.90%），上界函数调用1024→36，实际窄相位角点对均为256。带计数的单次耗时0.096117→0.013719s，只是合成直径阶段测量，不是实际全评价或默认容量提速承诺。两项新增专项全部通过（0.156s）；完整 `python -m unittest -v tests.geometry_metrics` 67项全部通过（4.904s，0失败/错误/跳过，退出码0），含原精确参考、数值极端与取消、完整独立 JSON、中面/材料回归及本轮新专项。非项目 spreadsheet runtime 启动警告未影响执行。未重跑完整 test_core、固定评价整网或真实设备/数据库。

**剩余边界：** 16叉为内部实现选择，不是板件数量限制。多级区间仍按原排序轴与独立中心/偏移极值构造，稠密重叠、极宽区间或重复极值可能导致多数节点展开，最坏仍为平方级块对搜索，并增加层级构建、递归与取消轮询成本。上界行最多16个节点；所有层级区间总存储为细块数线性级，原角点、排序及实际窄相位工作区不变；不消除全部角点存储，也不宣称固定总内存、任意数据提速或修复此前的极端浮点几何边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长参考及默认 corners=512 的 RSS/耗时、完整 test_core、固定评价/训练链路、真实数据库学习、TensorBoard/第三方 PLY 与 P5 继续集中待验；保留 EC-01 至 EC-319 全部有效待验。

### 施工依据与实现

- DESIGN §7.1 的参考直径仅为全参考中面角点两两距离的最大值。原 EC-35 的平面块上界行剪枝保留精确距离，但即使多数块对早已不能提升最大值，仍需逐块计算平面上界行。基线复现见上述实测；不更改规范或引入新误差容限。
- `rgformer/metrics.py` 新增 `_corner_bound_levels`：以16个连续空间排序子块为父组，使用最小/最大分段归约，保持四种中心/相对偏移极值。多层直到顶层不超过16个节点。保留原浮点64窄相位；父级区间严格包含子级区间，有限上界小于当前真实最大值才剪枝。
- `_corner_hierarchical_maximum` 用原 `_corner_block_upper` 对有界子行向量化计算；同组内部只走三角区域，跨组走完整矩形。每个无序细块对拥有唯一祖先路径；动态检查最新精确下界，避免重访端点种子。无限/不确定上界必继续展开，不能遮盖原实际算术失败。构建层级、每行及窄相位保留取消检查。小于等于16个细块的剪枝仍为单层，原小集合无剪枝路径保持。
- `tests/geometry_metrics.py` 两项新增真实共享评价专项：与独立穷举参考精确相等，乱序/非整块尾部、多个层级、边界行工作区、非 EOS 参考容差；有限真实距离但区间上界不可表示、端点种子有限而子块实际距离不可表示、上界阶段取消。全部既有断言保留。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_hierarchy_prunes_broad_phase`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_hierarchy_uncertain_ranges_and_cancel`
- `python -m unittest -v tests.geometry_metrics`
- `python -m unittest -v tests.fixed_evaluation test_core`（目标环境统一待验；本轮未运行）


---

## EC-319：独立 JSON 非 EOS 预测的严格计数与无用参数银行释放

当前基线：v4.1.319 / EC-319；输入 v4.1.318 / `24cdc381cd7dd55fff31e1da6c47e0c88e40f9cd`（ZIP SHA256 `9e5180d6b9cd140c17f7151fe8203dc283636752c138065b22c52bea3bc83e4f`）；下一次有效生产修复为 EC-320。

**本轮生产优化：独立 JSON 非 EOS 预测的严格计数与无用参数银行释放。** 依据 DESIGN §7.1、§7.3 和 DATA_SPEC §3.2，独立 JSON 非 EOS 预测按失败记分，部分板件仅用于诊断。旧生产路径仍构建完整 FP64 预测银行，然后只计算参考直径/容差及失败指标。新路径仅在明确非空非 EOS termination 时省略预测银行：终止字段在 patches 前则复用一个 FP64 暂存行，在 patches 后则立即释放已累计的块；始终完成全部板件、精确 ID、有限正尺寸、形状、严格 JSON 语法、重复键及外层元数据校验，并返回真实板数。参考直径、容差、失败状态、零分/null、可选参考 PLY 与数值错误诊断保持；EOS/普通几何的 FP64 评分、公开完整/精简读取、训练 FP32、网络及配置不变。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。实际原 EC-318 与新生产读取路径在同一 50,000 板、6,758,850 字节、termination 前置的合成预测上，真实板数与非 patches 元数据一致；最终 FP64 预测银行 6,000,000→0 字节，tracemalloc 读取峰值 9,675,417→271,528 字节（降低97.19%），返回时跟踪存量 6,012,265→1,410 字节，带跟踪耗时2.8038→2.8722s。仅为合成读取跟踪分配，不是实际 RSS 或端到端评价性能。直接相关真实 CPU 首轮67项，65通过、1目标 CUDA BF16 跳过、1测试样例错误（参考误带预测专用 step，触发原严格参考检查，非生产缺陷）；修正样例后独立 JSON 评价全模块11项全部通过（0.307s，退出码0），包括两项新增专项。两次合计覆盖67个不同测试，66个通过、1跳过，无未解决的测试失败；未在修正样例后重跑其他模块或完整 test_core。非项目 spreadsheet runtime 启动告警未妨碍专项通过。

**剩余边界：** 仅独立 JSON 非 EOS 预测数值存储受益；termination 后置时仍需在读到该字段之前积累原 FP64 块，但不再最终组装并在参考读取前释放。ID 精确去重、单个大 JSON 值、非 patches 元数据、完整严格解析和参考 FP64/直径成本仍存在，不保证固定总内存、真实 RSS 下降或速度提升。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、实际多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-318 全部有效待验。

### 施工依据与生产实现

- 按 DESIGN §7.1、§7.3 明确非 EOS 独立 JSON 部分几何不参与几何评分，但必须严格读取并提供实际板数；不改变失败指标或跳过参考直径、容差检查。
- `rgformer/data.py` 的 `_read_geometry_patch_blocks` 新增内部保留参数策略：正常参考、EOS/纯几何预测及训练沿用原有分块；明确非 EOS 时复用单个 FP64 scratch 行，仍逐板调用共享 `_store_geometry_patch`，检查任意整数 ID 精确唯一、所有原形状/类型/有限性/正尺寸约束。`_read_geometry_compact` 同一流、单次读取，外层 termination 在 patches 后出现时立即清空已积累块；重复终止字段、非法终止、缺少 termination 的 autoregressive、任何晚发语法/元数据错误仍拒绝。完整文档/精简 FP64 公共接口仍可返回非 EOS 的真实几何，直接训练 FP32 不采用省略策略。
- `_read_evaluation_prediction` 是独立评价私有入口，只有完整严格验证成功且显式非 EOS 时返回 None 参数、原非 patches 元数据及真实计数；其余返回完整原始 FP64 参数。
- `rgformer/metrics.py` 共享 `_evaluate_geometry`；私有已验证失败预测路径不再构造预测 `_PlateSet`，其余参考直径、容差、失败指标和错误处理仍用同一公式；公开 `evaluate_geometry` 保持必须提供实际参数映射的原接口。`run_json_evaluation` 记录真实板数，不把省略的参数误作空 EOS；参考 PLY 原始 FP64、独占输出和异常诊断保持。
- 两项新增生产功能测试覆盖跨两个完整生产块加尾部、前置/后置 termination、任意已有合法非 EOS 字符串、空预测、原 EOS/普通几何位级一致、完整逐板校验次数、单行或原块分配与弱引用释放、禁止失败预测最终组装、共享参考评分指标及参考 PLY 原字节、实际板数、重复 ID/键、晚发无效值、尾部语法与参考直径不可表示。更新既有实际独立评价读取器专项，仍核对完整 FP64 位模式与原元数据及 PLY。

### 实际功能证据

- 首轮命令 `python -m unittest -v tests.geometry_metrics.TestIndependentGeometryCLI tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.fixed_evaluation`：67 项（65 通过、1 CUDA BF16 跳过、1 新测试样例错误，26.425s，退出码1）。错误是参考样例复用预测字段 step；按 DATA_SPEC 修正样例，不修改生产校验、不删除断言。
- 修正后 `python -m unittest -v tests.geometry_metrics.TestIndependentGeometryCLI`：11 项全部通过，0.307s，退出码0。生产源码未因该样例错误修改，其他首轮已通过测试结果有效；未将两次执行描述为单次全绿回归。
- 原新对照直接执行上传包原 `_read_geometry_compact` 生产代码和本轮新读取入口，同一文件、连续 ID、非 EOS 前置，读取之前预加载依赖。板数50,000、非 patches 元数据完全一致；6,000,000 字节预测参数 bank→0；跟踪峰值9,675,417→271,528，下降97.19%。单次跟踪耗时2.8038→2.8722s，不宣称提速；未计独立参考、评分与导出资源。

### 专项入口

- `tests.geometry_metrics.TestIndependentGeometryCLI.test_failed_prediction_discards_only_validated_geometry_bank`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_failed_prediction_still_validates_all_records_and_reference`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -v tests.geometry_metrics.TestIndependentGeometryCLI tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

### 交付

版本同步为 4.1.319；保留正式规范、配置、依赖、人工样例、全部现有源码和历史测试、本地 Git 历史。下一次有效施工 EC-320。

---

# RGFormer 施工证据 · v4.1.318 / EC-318

## EC-318：几何 JSON 多区间精确 ID 去重

当前基线：v4.1.318 / EC-318；输入 v4.1.317 / `4b4b7208d61b79ac72158efe42e6cf26fe49e25b`（ZIP SHA256 `6d8007e2834328b6aeb227ebd6b7566ef40eeb2785ee37a7bf988686debef5c0`）；下一次有效生产修复为 EC-319。

**本轮生产优化：几何 JSON 多区间精确 ID 去重。** DATA_SPEC §3.1–3.2 规定参考板件无序、可选整数 ID 在模型内唯一。EC-313 单锚定区间对其他连续 ID 段仍逐个持有稀疏集合记录。EC-318 保留首段区间快速路径，按需将相邻的非锚定 ID 合并为最多16个附加闭区间；后续连接多个区间或稀疏记录时精确吸收，孤立 ID 和预算外碎片继续使用精确集合。无 ID 位宽或板数新限制、不排序、不重编号、不引入概率判重。完整 JSON、精简 FP64 评价及直接 FP32 训练共享同一实现，EC-317 失效银行早释放、严格校验、板件顺序、目标数值、网络、训练/评价数学及配置保持。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。合成生产 ID 去重器输入共101,000个不同 ID（0…999、100000…149999、-1…-50000），原新额外稀疏记录 50,000→0；tracemalloc 跟踪峰值 3,697,640→496 字节，结束存量 3,697,488→224 字节；单次带跟踪耗时 0.115→0.272s。重复首尾及内部 ID 均拒绝。该测量仅覆盖 ID 去重器，非完整 JSON 读取、实际 RSS、训练吞吐或学习收益；不宣称提速。 最终直接相关 CPU 功能回归65项，64通过、1环境跳过、0失败/错误，23.909s，退出码0；含两项新增专项、既有严格数据读取、SQLite/spawn Dataset、独立 JSON 评价及固定评价。初次严格数据回归发现禁用附加区间预算时仍允许首段附加区间，已修复并纳入最终通过的回归。非项目 spreadsheet runtime 启动预热告警未影响退出。未重跑完整 test_core 或训练 CLI。

**剩余边界：** 附加区间预算为内部实现策略，不是输入限制；大量完全碎片化的 ID 或超出16段预算的非相邻记录仍可能需要线性稀疏存储，稀疏集合部分吸收后可能保留历史容量，直至全部吸收才释放；区间检查和合并有额外 CPU 开销。未改变完整参数银行、JSON 解码、尾部元数据或其他阶段的内存开销，不保证固定总内存、实际 RSS 下降或速度提升。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-317 全部有效待验。

### 施工依据与生产实现

- 复现原 EC-313 生产 `_GeometryPatchIds` 对与首区间不相邻的 50,000 个连续编号逐个持有集合记录；参考板件无序且 ID 可选，不能要求编号从零开始或只有单一连续段。
- `rgformer/data.py` 保留原首区间，使用惰性附加区间表；只有确有相邻的稀疏编号才申请额外区间槽。固定最多16个附加区间是自主选定的内部资源预算，孤立记录不占槽，超预算精确回退。桥接吸收已记录区间和稀疏编号，释放完全吸收的容器。普通连续单区间快路径保留；只有一个附加区间且无稀疏记录时避免不必要的合并扫描。
- 三条已有生产读取路径共用同一去重器；不改变 JSON 语法、原始整数、FP64 参数、FP32 训练位模式、元数据、板件顺序、EC-317 转换错误优先级或任何训练网络/配置。
- 两项新增专项覆盖跨 100/160 位正负整数的升降序分离区间、端点/内部重复、区间槽饱和、桥接释放、预算为0/1/3/16的集合差分，以及真实跨块完整/精简/训练读取和逐字段位模式；完整读取保留缺省 ID 与原板件顺序。初次新增测试定位预算为0时的准入遗漏，已修正。
- 合成实测在独立 Python 进程、依赖预加载后仅跟踪生产 ID 去重器的加入操作；输入顺序与原实现一致，测量结束检查各段重复。不是完整 JSON 读取、RSS 或真实 worker/训练性能测量。带 tracemalloc 的单次耗时增加，不承诺提速。

### 专项入口

- `tests.foundation_data.TestStrictData.test_geometry_patch_ids_disjoint_runs_and_bounded_fallback`
- `tests.foundation_data.TestStrictData.test_geometry_json_disjoint_runs_keep_order_and_duplicate_rejection`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

### 交付

版本同步至 4.1.318；保留完整源码、正式规范、配置、样例、既有测试及本地 Git 历史。下一次有效生产修复 EC-319。

---

# RGFormer 施工证据 · v4.1.317 / EC-317

## EC-317：训练参考 FP32 分块验证与无效银行早释放

当前基线：v4.1.317 / EC-317；输入 v4.1.316 / `2018dc777cd007dfc0f56da876a35fd0f61c7e09`（ZIP SHA256 `fc63ea0e60049a2c09ac50c8c9adc5b14e98fe5da4dd781dbfd096d27eecab2d`）；下一次有效生产修复为 EC-318。

**本轮生产修复：训练参考 FP32 分块验证与无效银行早释放。** DATA_SPEC §3.4、§7 与 DESIGN §8.2 要求训练参考转换为有效 FP32、评价保留原始 FP64。旧生产路径即使首块转换失败，仍积累所有 FP32 块、申请最终银行，然后拒绝。新路径对实际转换后的每个块检查有限性和正尺寸；首次失效即释放已积累 FP32 块，后续只保留固定 FP64 暂存和必要的单块 FP32 转换。若已知非有限则不再转换，若仅尺寸失效则继续检查后续块是否非有限。完整原始 JSON、板件、ID、元数据必须校验成功后才报告转换错误，非有限优先于非正尺寸；有效银行仍按 EC-316 逐字段精确组装，不再创建全银行布尔校验临时量。原始 FP64 评价、公开完整文档接口、训练目标精度、采样、网络、损失、配置及无板数上限契约不变。

**实测与验证状态：** Linux / Python 3.13.5 CPU（实际 PyTorch、NumPy）。严格数据模块24项全部通过（1.746s，退出码0），包含两项新增专项；实际生产路径弱引用证实失效后已转换的块释放，全部板件继续验证，外层晚发错误优先，末块非有限覆盖早期尺寸失效。50,000板件合成参考 JSON：首块非有限原新转换次数98→1、最终组装1→0、tracemalloc 峰值4,865,724→332,271字节；首块尺寸失效转换98→98、组装1→0、峰值4,866,012→332,215字节；均降低约93.17%，错误文本一致。合法输入8,480,281字节，四字段SHA256逐项一致，峰值4,866,012→4,866,260字节。合成单次跟踪耗时见施工报告；仅代表读取 Python 跟踪分配，不代表 RSS 或学习收益。 直接相关实际 CPU 回归63项，62通过、1环境跳过、0失败/错误，36.103s，退出码0；覆盖严格数据、SQLite/spawn Dataset、独立 JSON 与固定评价。非项目 spreadsheet runtime 启动预热告警未影响测试退出。本轮未重跑完整 test_core、完整训练 CLI 或真实设备/数据。

**剩余边界：** 仅限制无效 FP32 银行在首次发现失败后的数值存储；失败前已经积累的有效块仍产生相应峰值，合法训练仍需完整 FP32 银行及 EC-316 逐字段组装开销。严格 JSON 仍需读至结束，稀疏 ID、单个大 JSON 值、非 patches 元数据和其他阶段资源不变，不保证固定总内存、真实 RSS 改善或提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-316 全部有效待验。

### 施工依据与生产实现

- 自主选择 EC-316 尚存的训练转换失败资源边界为单一 EC。以原 DATA_SPEC §3.4、§7、DESIGN §8.2 的严格参考 FP32 目标和原始 FP64 评价为准，不改变输入规则、监督数学或错误归类。
- `rgformer/data.py` 共享 `_fp32_geometry_error` 判定实际转换后的数值。`_append_training_geometry_block` 按块记录转换失败优先级，清除已积累的无用 FP32 参数块；已知非有限后跳过后续 FP32 转换，仅尺寸不正时继续转换以捕获更高优先级的非有限。所有板件仍由原共享 FP64 解析/校验写入暂存块，ID、元数据、尾部和重复键检查均不跳过。
- `_read_geometry_compact` 在完整外层校验成功后才报告转换失败，且不为失败数据调用最终银行组装；正常训练直接共享已逐块校验的最终独立连续 FP32 数组，避免全量布尔临时量。公开 `GeometryRecord.training_tensors()` 继续验证完整转换，评价入口仍返回原始 FP64。
- 两项新增真实生产专项：先成功块后失败块的弱引用释放、继续消费所有板件、转换次数及禁止失效银行组装；末块非有限优先于早期尺寸失效；重复 ID、晚发非法尺寸、外层语法、重复键、schema、禁用字段及非有限 JSON 词法错误仍优先。原有跨块、尾块、位模式、真实 Dataset 和评价回归保持。

### 实测合成输入

50,000 板件，顺序 ID，正常中心 `[i/137,-0.0,-i/173]`，旋转/尺寸取原人工示例。分别将首板中心改为 `[1e100,0,0]` 或宽改为 `1e-100`；两者在原 FP64 精度下有限且允许评价。使用独立 Python 进程、预加载依赖、Torch CPU 线程2、tracemalloc 覆盖生产读取。旧、新分别实测：

| 情况 | FP32 转换次数 | 最终组装次数 | 跟踪分配峰值（字节） | 跟踪耗时（秒） |
| --- | --- | --- | --- | --- |
| 首块非有限 | 98 → 1 | 1 → 0 | 4,865,724 → 332,271 | 3.626 → 3.623 |
| 首块尺寸失效 | 98 → 98 | 1 → 0 | 4,866,012 → 332,215 | 3.657 → 3.649 |
| 有效参考 | 98 → 98 | 1 → 1 | 4,866,012 → 4,866,260 | 3.852 → 3.803 |

原新有效训练四字段 SHA256 逐项相同：`{"center": "745ee90e50009113fbf52fa2b1628c21d9be086c7ea5b8c3713230843c21cc0c", "rotation": "3dcde5aa4ed3ecab91428f74fb2c480ab64902cd3918a5cc03c60b456ef9f4aa", "extent": "74f495c81f7042a1e4e96ce58c6011379ebfbb5741367968d6e608f133780816", "thickness": "30a742571752520ddaa5c54b3668f7ad344498d9cabde41a9a7c6ca958625447"}`。原新失败错误文本一致。仅合成单次分配跟踪，不外推为进程 RSS、训练吞吐或学习质量。

专项入口：

- `tests.foundation_data.TestStrictData.test_training_geometry_discards_failed_banks_without_early_rejection`
- `tests.foundation_data.TestStrictData.test_training_geometry_failed_conversion_preserves_late_validation`
- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

### 交付

版本同步至 4.1.317；保留完整源码、正式规范、配置、样例、既有测试及本地 Git 历史。下一次有效生产修复 EC-318。

---

# RGFormer 施工证据 · v4.1.316 / EC-316

## EC-316：几何 JSON 参数银行逐字段组装与晚发校验

当前基线：v4.1.316 / EC-316；输入 v4.1.315 / `ce0ff1c2b80edcf302d3c78bcfb31377748337e7`（ZIP SHA256 `eb277c73060204881c4a61b0ca69d35dfc01e8201117097ae2ea2968fa6cd82a`）；下一次有效生产修复为 EC-317。

**本轮生产优化：几何 JSON 参数银行逐字段组装与晚发校验。** DATA_SPEC §3.4、§7 与 DESIGN §7、§8.2 要求训练 FP32 目标和评价原始 FP64 参数保持独立、精确。EC-315 流式读取在 patches 数组结束时一次申请四个完整目标数组，此时仍持有全部源块；随后才验证外层剩余 JSON。EC-316 将逐板解码与最终银行组装分离，外层语法、重复键及元数据全部通过后才组装。逐字段申请精确长度的独立连续数组，按原板件顺序拷贝有效行并立即释放该源字段，完成一个字段后才申请下一个；单块精确长度直接转移所有权，空预测保持原形状。训练继续复用一个 FP64 暂存块，按原转换语义积累 FP32 块；固定/独立评价保留原始 FP64。公开完整文档接口、FP32 最终有限性和正尺寸判定、严格 JSON、ID、配置、采样、模型、损失和板数契约不变。

**实测与验证状态：** Linux / Python 3.13.5 CPU（实际 PyTorch、NumPy）。严格数据模块22项全部通过（1.327s，退出码0），包含两项新增专项，实际源数组弱引用验证和末尾非法文档拒绝。50,000板件、8,480,281字节合成参考 JSON 原新实际训练/评价读取四字段 SHA256 分别完全一致。tracemalloc 训练峰值6,102,744→4,865,622字节（降低20.27%），评价峰值12,111,302→9,669,561字节（降低20.16%）；单次跟踪耗时训练2.658→2.998s，评价2.659→2.981s，不宣称速度提升。仅度量合成读取 Python 跟踪分配，不是进程 RSS、真实 worker 供数或学习证据。直接相关真实 CPU 功能回归69项，67通过、2环境跳过、0失败/错误，51.311s，退出码0。覆盖严格数据读取、SQLite/spawn Dataset、独立 JSON 评价、固定评价、真实小容量训练/部署与训练 CLI。小容量回环实际完成2 update、4 draws、K=5；固定评价5槽 timeout、未产生 best；独立推理 timeout、95块已 ADD，独立 JSON F=0.0；不代表真实学习或正常 EOS 验收。非项目 spreadsheet runtime 启动预热告警未影响测试退出。未重跑全量 test_core。

**剩余边界：** 最终参数及源块仍随板数增长；合并某一字段时该字段的新旧数组短暂共存，最大字段 rotation 为每板9个标量，另有最后未满块、解码缓冲、稀疏 ID 和非 patches 元数据开销。新路径将源块持有到完整外层校验结束；对于很大的尾部元数据，内存改善幅度可能与合成普通文件不同。未宣称总内存固定、读取加速或无 OOM。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker RSS/供数、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-315 全部有效待验。

### 施工依据与实现

- 本轮自主选择 EC-315 已记录的最终银行组装内存边界为一个生产 EC，不引入额外模型功能、缓存协议、数据格式或训练算法。基线同时保留全部源块并通过 `_geometry_arrays(n)` 一次分配四个目标字段；对于元数据在 patches 之后的文件，最终银行在剩余文档通过严格校验之前已经申请。该边界在实际 50,000 板件读取测量中得到可复核证据。
- `rgformer/data.py` 将原 `_read_geometry_patch_bank` 拆成 `_read_geometry_patch_blocks` 和 `_assemble_geometry_patch_bank`。前者保留原严格解析、ID、FP64 写入、训练 FP32 分块转换及尾块语义；后者仅在 `_read_geometry_compact` 完整语法、重复顶层键、元数据验证和 patches 存在性检查成功后调用。任何末尾非法文档仍拒绝，不返回部分结果。
- 逐字段目标数组以首块字段的真实 dtype/尾部形状申请精确 N 行，依输入顺序复制各块有效行并 `pop` 该字段，立即释放源数组。字段顺序保持 center、rotation、extent、thickness；最终独立连续、完整有效行、原位模式、独立重读和空预测形状保持。无需重新遍历 JSON、计数预扫描、追加容量约束或更换依赖。单块恰好 N 行直接转移，不作额外复制。
- 新增实际生产读取专项：用弱引用核对每个目标字段申请时此前源字段均释放，下一字段仍保留；跨块 FP32/FP64 位级比较、尾块和元数据保留；完整板件前缀后的额外数据、重复 patches/嵌套键、错误 schema、禁止的参考生成元数据均不得触发最终银行组装。既有完整/精简文档、空预测、转换范围、实际 Dataset、训练和评价回归均通过。

### 实测合成输入与证据

- 输入 8,480,281 字节；50,000 板件，顺序 ID，中心 `[i/137, -0.0, -i/173]`，原始示例的旋转/尺寸；patches 后含必需元数据。使用独立 Python 进程、预加载依赖、Torch CPU 线程2、tracemalloc 仅覆盖实际生产读取/转换。
- FP32 原新 SHA256：`{"center": "745ee90e50009113fbf52fa2b1628c21d9be086c7ea5b8c3713230843c21cc0c", "rotation": "3dcde5aa4ed3ecab91428f74fb2c480ab64902cd3918a5cc03c60b456ef9f4aa", "extent": "74f495c81f7042a1e4e96ce58c6011379ebfbb5741367968d6e608f133780816", "thickness": "30a742571752520ddaa5c54b3668f7ad344498d9cabde41a9a7c6ca958625447"}`。
- FP64 原新 SHA256：`{"center": "73627b8c0778fe7a35132226f2ff02e498993e77c628ac0574957d727400f744", "rotation": "b75be6d336da8a190bb7a28820dc19d14fc4f16d44630d89a9f8c49257ceabf5", "extent": "ed18ca968e15d446f423a18ce5e86924e23ec6706e3a95fbe4a5835d0c6ab23e", "thickness": "3346faaedfa544e9cfda9adb14d2fad070a3086b2f4706acc4942561c95edb83"}`。
- FP32 跟踪峰值：6,102,744 → 4,865,622 字节；最终跟踪存量 3,015,144 → 3,017,171 字节。
- FP64 跟踪峰值：12,111,302 → 9,669,561 字节；最终跟踪存量 6,001,689 → 6,005,153 字节。
- 单次跟踪耗时有增加，真实 RSS/供数和端到端权衡累计待验，不承诺速度或学习收益。

统一专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_bank_finalizes_one_field_at_a_time`
- `tests.foundation_data.TestStrictData.test_geometry_bank_assembly_waits_for_complete_document`
- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation tests.full_workflow tests.training_cli`
- `python -m unittest -v test_core（统一待验）`

### 交付

版本同步至 4.1.316；原正式规范、配置、模型网络、示例、完整 Git 历史及历史有效待验保持；下一次有效生产修复 EC-317。

---

# RGFormer 施工证据 · v4.1.315 / EC-315

## EC-315：训练参考几何 FP32 分块直建

当前基线：v4.1.315 / EC-315；输入 v4.1.314 / `7eb3e41965b84ff67e1dd4c19e96e921ad56dd53`（ZIP SHA256 `e7552d7df9c969e815f7b2eaf271df5e65ee0d9519f3644be8893504075db618`）；下一次有效生产修复为 EC-316。

**本轮生产优化：训练参考几何 FP32 分块直建。** DATA_SPEC §3.4、§7 与 DESIGN §8.2 要求参考保留原始 FP64 评价精度，训练目标使用 FP32。旧训练路径先把流式 JSON 的全部板件积累成 FP64 分块，再拼接完整 FP64 银行并整体转换 FP32。EC-315 让训练入口 `_read_training_geometry()` 复用原严格流式解码、板件/ID/元数据校验，只保留一个512板件 FP64 暂存块；完整或尾部块按原 NumPy FP64→FP32 转换后累计，组装独立、连续、精确形状的最终 FP32 目标 Tensor。完整 JSON 校验结束后才检查 FP32 有限性和正尺寸，不返回部分结果。公开 `read_geometry_json()`、`GeometryRecord.training_tensors()`、固定/独立评价 FP64、点云采样/缓存、正式网络、配置、损失、依赖与板数契约保持。

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。新增两项专项与三项既有训练/评价入口专项合计5项全部通过（0.235s）。本轮直接相关 CPU 功能回归67项，65通过、2环境跳过、0失败/错误，50.332s，退出码0；覆盖严格数据读取、SQLite Dataset、固定评价、独立 JSON 评价、实际训练/部署回环及训练 CLI。小容量回环实际完成2次 update、4次 draw、5个固定评价槽；固定评价及部署由时间保护终止，不代表真实学习通过。未重跑全量 test_core。 50,000 板件、7,223,656 字节合成参考 JSON 的实际原新读取+转换结果四个字段 SHA256 逐项相同；tracemalloc 跟踪峰值 12,113,883→6,092,915 字节（降低 49.70%），最终跟踪存量均 3,014,530 字节，单次跟踪耗时 2.606→2.593 秒。该结果是已加载依赖后的合成读取/转换测量，不是 worker RSS、真实训练吞吐或学习质量证据。

**剩余边界：** 训练最终 FP32 银行及拼接前 FP32 分块仍随板数增长；单个大 JSON 值、稀疏 ID、非 patches 元数据仍有原内存成本。仅消除训练完整 FP64 银行与其拼接开销，不宣称总内存固定或真实长序列训练无 OOM。固定/独立评价保持完整 FP64 参数银行。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、实际多 worker RSS/供数、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 及 P5 统一待验；全部历史有效待验保留。

### 施工依据与实现

- 原基线训练 `PlateDataset._load()` 调用精简 `read_geometry_json()` 得到完整 FP64 参数银行，随后 `training_tensors()` 再转换为 FP32；即使最终训练只需要 FP32，拼接时仍持有 FP64 分块与完整 FP64 银行。
- 在 DATA_SPEC §3.4、§7 / DESIGN §8.2 不改变参考精度、监督语义及实际读取契约的前提下，生产 `rgformer/data.py` 新增训练专用 `_read_training_geometry()`；共用 EC-314 严格流式解码、ID 区间/稀疏去重及原 FP64 字段写入。训练在单个 FP64 暂存块内逐板写入，满块转换到自有 FP32 数值块后复用暂存；尾部仅转换有效行。最终单块直接返回或将多块按顺序拷贝到一次分配的连续 FP32 银行。
- 先验证整个 JSON 文档的语法、元数据、唯一 ID 与 FP64 字段，后执行原 FP32 有限性、正尺寸判定；严格拒绝晚发非法记录、错误元数据及 FP32 非法转换，不返回部分训练样本。不改变公开 `GeometryRecord` 的完整/精简原始 FP64 API；评价仍使用原参考参数，训练采样缓存仅缓存输入扫描，参考逐次读取。
- 专项覆盖实际512块边界（1、511、512、513、1024、1027板件）、负零、FP64→FP32 次正规/舍入中点/极值、紧凑张量存储、独立重读、晚发非法记录、早期 FP32 无效与后续 JSON 语法/元数据错误、实际训练/评价 Dataset 位级一致性。真实 SQLite 读取、训练更新、评价及独立推理的现有回归均保持原生产路径。
- 实测合成输入：7223656 字节，50,000板件，原新读取四字段输出逐项 SHA256 相同；原新跟踪峰值 12113883 / 6092915 字节。哈希：{"center": "ba7f2a22b22b19ce84c124cbd8240a5d9359f43e84e3691742d7d1bcf9355674", "rotation": "3dcde5aa4ed3ecab91428f74fb2c480ab64902cd3918a5cc03c60b456ef9f4aa", "extent": "74f495c81f7042a1e4e96ce58c6011379ebfbb5741367968d6e608f133780816", "thickness": "30a742571752520ddaa5c54b3668f7ad344498d9cabde41a9a7c6ca958625447"}。不将微测解释为 RSS 或真实学习/吞吐。CPU 环境有非项目 spreadsheet runtime startup 警告，相关实际功能回归退出0。

统一专项入口：

- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.foundation_data.TestSnapshot.test_training_scan_cache_reuses_only_fixed_scan`
- `tests.foundation_data.TestSnapshot.test_datasets_accept_complete_cross_block_scientific_number`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation tests.full_workflow tests.training_cli`
- `python -m unittest -v test_core`（统一待验）

### 交付

版本同步至 4.1.315，继承完整规范、正式配置、人工样例、原有测试、历史提交与待验；新增一个 EC-315 本地提交。下一轮有效施工 EC-316。

---

# RGFormer 施工证据 · v4.1.314 / EC-314

## EC-314：几何 JSON 跨读取块的完整数字判定

当前基线：v4.1.314 / EC-314；输入 v4.1.313 / `da7426719789ae8d0c786379f1ab1871afaf0a13`（ZIP SHA256 `6bc47ca13aa99d03af0ae46ba2c24ea8df8ce2685d3f01b0fe3feffa0c130711`）；下一次有效生产修复为 EC-315。

**本轮生产修复：几何 JSON 跨读取块的数字转换判定。** EC-313 的精简流式解码在完整容器尚未读到时，标准库 raw_decode 可能先对数字前缀执行 float 或 int 转换。若前缀暂时溢出 FP64 或触发 Python 整数位数保护，但下一块补齐指数/小数点后完整值合法，原实现误拒绝参考或预测。EC-314 在浮点范围异常、原生数字转换 ValueError 或 JSONDecodeError 时使用既有跨块 framing 重读完整原始值，由同一严格 JSONDecoder 作最终判定；重复键及非标准常量仍立即拒绝。完整文档 API、真正非有限数值/非法整数拒绝、Python 整数保护、精确 FP64/FP32 转换、板件 ID/顺序、网络及正式配置均不改变。

### 施工依据、复现及代码实现

DATA_SPEC §3.2/§3.4：标准 UTF-8 JSON、有限数值及原始 float64 参考精度，训练 FP32 必要转换；DESIGN §2.1 的数据读取职责与固定评价原参考精度要求。本次不是新数据格式或新的数值容差。

在真实默认 `_GEOMETRY_JSON_READ_CHARS=65536` 下，将板件 center 中的数字词法前缀放在第一块末尾。第一例前缀 `1` + 309 个 `0` + `.0`，下一块为 `e-309`；第二例前缀 `1` + 4400 个 `0`，下一块为 `e-4400`。完整词法均为有限 1.0，旧完整读取成功，旧精简读取分别因提前执行 `_parse_json_float` 与默认 `int` 转换抛出 DataError。训练生产路径会因此停止，固定评价可将该合法输入误计为读取失败。

`rgformer/data.py`：在共享浮点解析中以私有 `_JSONFloatRangeError` 区分暂不可判定的数值范围错误；流式自定界值的快速 raw_decode 遇到该异常、语法不完整或原生数字转换 ValueError 时，不推进原输入游标，进入既有跨块 framing 扫描。由同一严格 decoder 对完整值重解码，不采用容错数值转换，不调整 Python 全局整数位数上限。重复 JSON 键与非标准数字常量是不可由后续块修正的错误，保持直接拒绝。完整/精简入口仍以 DataError 对外报告非法文件。正常完整值的 C 解码路径不变；对真实异常值最先报告的错误顺序可能随 framing 改变，仍拒绝输入。

### 实际功能证据

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；原 EC-313 实际生产读取复现两例：完整读取均得到 1.0，而精简读取分别报有限 FP64 范围错误及 Python 4300 位整数转换限制。修复后原两例均成功且得到 1.0。三个新增专项真实测试同次通过（0.065s），覆盖实际 65536 字符边界、补齐科学计数指数/小数点、板件及嵌套元数据、非法溢出/语法/整数保护拒绝、真实 SQLite 训练/固定评价 Dataset 与完整读取的 FP64 参数字节、FP32 训练目标一致。最终直接相关 57 项真实功能回归：56 通过、1 环境跳过、0 失败/错误，25.155s，退出码 0。未重跑全量 test_core，未执行目标 CUDA 或真实学习验收。

直接相关回归命令：`python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`。环境 OMP/MKL/OpenBLAS=2；非本工程的 spreadsheet runtime 启动提示未影响测试退出。新增专项：

- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_complete_numeric_token_before_range_check`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_numeric_retry_still_rejects_invalid_values`
- `tests.foundation_data.TestSnapshot.test_datasets_accept_complete_cross_block_scientific_number`

**剩余边界：** 本轮修复的是可复现的合法极长科学计数词法在流式读取边界处的误拒绝，不代表常见 15–17 位有效数字存在同类实测故障，不宣称提升读取吞吐或学习质量。异常数字候选可能额外执行一次 framing，单个大值仍需完整组装；整数转换限制与实际 Python 环境一致，不关闭或放宽。完整 test_core、目标 Windows/Python3.11/CUDA BF16、真实数据库学习、长序列 RSS/耗时、TensorBoard/第三方 PLY 及 P5 等全部历史有效待验保留。

### 交付

VERSION 与 `rgformer.__version__` 同步至 4.1.314，继承完整源码、正式规范、配置、人工样例、既有测试、累计历史证据与待验，新增一个本地 EC-314 提交。下一轮有效施工 EC-315。

---

# RGFormer 施工证据 · v4.1.313 / EC-313

## EC-313：几何 JSON 板件 ID 精确区间去重

当前基线：v4.1.313 / EC-313；输入 v4.1.312 / `777e04dc5b7e69826a282fce9a1e0cdb00508030`（ZIP SHA256 `4e81f7c3381f1df8d4ec6a7949917793a5af84d67a164852f8cda44db70c4d01`）；下一次有效生产修复为 EC-314。

**本轮生产优化：几何 JSON 板件 ID 精确区间去重。** 完整文档和流式精简读取共用 `_GeometryPatchIds`：首个显式整数 ID 建立闭区间，相邻新 ID 扩展端点并吸收已记录的相邻稀疏 ID；非相邻 ID 由按需集合精确记录，全部吸收后释放集合。正常连续编号不再逐板持有 Python 整数与集合槽位。任意乱序、负数、大整数、缺省 ID 的原有语义与重复拒绝保持；不引入排序、重编号、概率去重或固定 ID 位宽限制。保持 JSON schema、板件次序、FP64 参数、元数据、模型、采样、生成、监督、正式配置和依赖不变。

### 生产问题与实现

EC-311 的流式读取避免了完整 patches 对象图，但仍为每个显式 ID 保存 Python 整数和 set 槽位；正常预测按连续编号写出，此开销可由两个闭区间端点精确表示。此次采用单一锚定区间加惰性精确稀疏集合，兼容任意合法整数；吸收操作只移除已存在的相邻 ID，重复仍严格拒绝，缺省字段不加入身份记录。两种读取方式共用原 `_store_geometry_patch` 验证。无格式升级、概率假阳性、排序或模型改动。

### 实际功能证据

**实测与验证状态：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；直接相关 67 项实际 CPU 功能测试全部通过（30.270s，0 失败/错误/跳过），包括 EC-312 此前未执行的真实推理测试。新增两项专项回归，覆盖区间双向扩展、稀疏吸收、乱序及大整数、缺省与非法 ID、完整/流式读取及分块边界。50 万连续 ID 的独立 tracemalloc 跟踪峰值 35,230,058→248 字节；50,000 板件真实精简读取四字段 SHA256 及非 patches 元数据一致，整次读取跟踪峰值 12,138,925→12,137,636 字节，基本不变；本轮证据仅支持连续 ID 记录开销降低，不证明整次解析内存或耗时普遍改善。

运行命令：`python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.inference_exports`。测试涉及严格数据读取、快照/数据集、独立几何评价与完整推理导出；退出码 0。环境存在与本工程无关的 spreadsheet runtime 启动提示，不影响实际测试退出状态。

- `tests.foundation_data.TestStrictData.test_geometry_patch_id_tracker_preserves_exact_set_semantics`
- `tests.foundation_data.TestStrictData.test_geometry_json_patch_ids_sparse_bridged_and_optional`

合成对照：使用同一 8,225,948 字节、50,000 板件文件，原新实际生产 `read_geometry_json(reference=False, retain_patches=False)` 均返回相同四字段字节摘要和非 patches 元数据。跟踪耗时约 3.3990→3.4997 秒；连续 500,000 ID 独立测试跟踪耗时约 0.3237→0.4639 秒。整次读取峰值受数值银行拼接等支配，不能将去重结构降幅视作整次解析的降幅。跟踪结果是当前环境合成单次数据，不是 RSS 或性能验收。

**剩余边界：** 任意稀疏或离群起始 ID 仍可能需要 O(N) 精确集合；部分吸收后非空集合的底层容量可能暂留，完全吸收时释放。板件 FP64 数组、最终分块拼接、单条 JSON 值、原有元数据仍消耗内存；连续 ID 独立测试用时略增，未声称加速。真实目标 Windows/Python3.11/CUDA BF16、实际大规模长序列 RSS 和读取耗时、全套 test_core、真实数据库学习、P5 及其余历史有效待验统一保留。EC-312 本轮实际 CPU 已通过，目标文件系统、磁盘压力、取消、真实大扫描等仍待验。

### 交付

递增 VERSION 和包版本至 4.1.313，新增一个 EC-313 本地 Git 提交；继承全部规范、配置、样例、既有测试、历史提交与累计待验。下一轮有效施工 EC-314。

---

# RGFormer 施工证据 · v4.1.312 / EC-312

## EC-312：独立推理完整 XYZ 私有暂存与全扫描早释放

- 输入：v4.1.311 / `4806a47a06b0c437a29c64ca7fb934e5030bbbad`，ZIP SHA256 `c71ad0b2cd7997751c34224860872c9da0e6400f00c971de9e8c078ebeb5737b`；输入 Git 工作树干净，99个清单文件、人工 SQLite / 几何样例及 git fsck 检查通过。
- 输出：v4.1.312 / EC-312；下一次有效生产修复为 EC-313。
- 生产代码：`rgformer/export.py`、`rgformer/inference.py`；功能测试：`tests/inference_exports.py`。

**施工依据与问题：** DESIGN §2.1–2.3、§6.2、§10.2（同一次严格 XYZ 读取/采样、生成时间保护、可选完整输入 PLY 原坐标/顺序/重复点、输出无覆盖、run.json 最后）；DATA_SPEC §2、§6.3；施工方案阶段 B 的生成/评价/输出资源优化。基线 `_run_reserved_inference()` 在 `sample_inference_input()` 后、生成及 CPU 预测网格导出之间仍持有完整原始 XYZ，甚至关闭输入 PLY 仍通过 `len(xyz)` 引用至组装记录。2,000,000点的 FP32 银行为24,000,000字节；它不是固定容量采样或模型生成所必需。原 `write_xyz_ply()` 另执行全扫描 `np.isfinite(xyz).all()`，形成3M元素 bool 临时量。针对纯 CPU 写入复现额外分配峰值6,001,191字节；未宣称真实推理 OOM 或目标进程 RSS 实测。

**本轮生产优化：独立推理完整 XYZ 私有暂存与全扫描早释放。** 默认启用 `infer.export_input_xyz` 时从同一次严格读取的 CPU FP32 XYZ 直接按最多4096顶点一块写出完整 double 坐标 PLY，先在同目录独占私有文件中写完、flush/fsync、关闭，解除写入闭包对源数组的引用；不提前公开最终文件、不再读取 TXT。原空间采样结束即释放全量 XYZ（包括关闭可选导出时），只保留固定容量采样与点数进入统一生成。仍先发布预测 JSON/实体/可选中面 PLY，再无覆盖发布完整输入 PLY，最后发布 run.json；失败或取消时清理未发布暂存，保留已发布完整文件。晚发非法点按块拒绝，不建立全扫描有限性 bool 银行。模型、采样顺序和种子、生成/EOS 逻辑及计时、正式配置、数据契约、PLY 字节格式、依赖与板数上限不变。

- `_staged_exclusive()` 抽取单文件既有原子写入的准备与发布阶段，返回作用域内的一次性发布回调；准备完毕后显式丢弃 writer。保留 Windows 同卷 rename 不覆盖、POSIX hard-link 不覆盖、临时名最多100次独占尝试、flush/fsync、异常次级清理备注与成功后清理告警；普通 `_write_exclusive()` 仍立即准备并发布。EC-308 多几何文件组写器不改。
- `_stage_xyz_ply()` 用原 `_write_vertices()` 写出既定 little-endian double 顶点、零面及无颜色；严格形状/dtype 检查、每块有限性检查和晚发非法点退出。相同点保留原记录，不改变读入 FP32 精度。
- 独立推理先记整数 `input_point_count`；启用完整输入导出时准备私有 PLY，不依赖磁盘重新读取原 TXT。原 `sample_inference_input()` 返回独立的固定容量张量，`finally` 删除完整扫描引用；保留所有生成错误分类、实际 ADD/EOS、失败诊断及取消；预测几何组完成后调用输入文件发布回调，最后写运行记录。禁用时不建立临时 PLY，仍在采样后删除扫描引用。

**实测与验证状态：** Linux / Python 3.12.16 / NumPy 2.3.5（当前无 PyTorch）。对原新纯 NumPy/标准库 XYZ 写入源码节点做隔离执行，合成2,000,000点（原银行24,000,000字节），两个 PLY 均48,000,212字节且 SHA256 相同。输入已预建，tracemalloc 写入阶段额外分配峰值6,001,191→204,991字节（降低96.58%）；同次跟踪耗时0.1619→0.0671秒，仅为合成单次文件写入测量，非 RSS、真实推理或目标设备性能。阶段上下文进入后源 NumPy 数组与非连续视图可实际释放；未发布退出、取消、晚发冲突、非法末块、fsync/序列化失败及严格 JSON 原字节兼容得到局部证据。五项实际纯 NumPy/标准库测试方法隔离运行通过（0.072s），源码语法编译通过。新增两项真实模型推理专项及增强原采样失败诊断回归；普通 `python -m unittest -q tests.inference_exports` 因 `ModuleNotFoundError: No module named 'torch'` 在导入阶段阻塞，未执行整网、PyTorch Tensor 实际存储释放、真实 ADD/EOS 或 CUDA 回归；不把隔离测试当成完整工程测试。

- 对比 PLY SHA256：`adb0d92bae651d7ac0153b37f9abfc0d14ec26083e1e27eb20a0bc309470e8f0`（含重复点、负零、最小 FP32 次正规）。使用 AST 仅执行导出器中的纯 NumPy/标准库实际源码定义（无 torch 替身），同一预建数组分别调用基线/当前 `write_xyz_ply`，输出实际文件后比较 SHA256。额外检查当前 `_stage_xyz_ply` 进入作用域并删除源时的 weakref、暂存字节和冲突/晚发非法点清理。
- 隔离运行新增两项 TestPLYGeometry 及既有 `test_atomic_result_publication_failure_and_late_conflict`、`test_json_result_streams_without_full_encode_and_preserves_bytes`、`test_json_stream_failure_cleans_partial_temporary_file` 的原测试方法（5/5，无 torch/模型替身）。未执行依赖实际模型的 TestRealInference。
- 新增实际模型路径测试对真实严格读取、torch.from_numpy 底层所有者、实际模型 decode_step 的 ADD/EOS、启停完整输入导出、单次读取/输入文件后续变化、延迟发布及 run.json、写入失败/晚发冲突后的目录清理进行核对；这些测试须在具备 PyTorch 的环境实际运行，当前不标为通过。

**剩余边界：** 读取、空间采样阶段仍需完整 FP32 原始点云及原有采样工作区；本轮取消的是采样后持续持有的全量银行，不保证进程 RSS 立即返还或端到端无 OOM。启用完整输入导出时，约每点24字节的私有 PLY 在生成期间占用磁盘，I/O 与 fsync 提前到采样/生成之前；输入 PLY 写入失败现在直接作为序列化/准备失败终止，不执行生成或发布预测文件（有意提前失败，正常输出及生成计时不变）。逐文件原子性不等于跨文件事务；强制杀进程可能遗留私有暂存与独占标记。真实 Windows/Python3.11/PyTorch2.10.0 cu128、实际 CPU/GPU 推理与源存储释放、文件系统/空间/取消、长扫描 RSS 与用时、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留全部历史有效待验。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_staged_xyz_preserves_bytes_and_releases_source`
- `tests.inference_exports.TestPLYGeometry.test_staged_xyz_failure_or_abandonment_has_no_partial_publication`
- `tests.inference_exports.TestRealInference.test_inference_releases_full_scan_before_real_generation`
- `tests.inference_exports.TestRealInference.test_input_stage_failure_precedes_generation_and_late_conflict_is_exclusive`
- `tests.inference_exports.TestRealInference.test_failure_exit_codes_and_preparation_diagnostics`
- `tests.inference_exports.TestRealInference.test_inference_reservation_failure_and_group_export_retry`
- `tests.inference_exports.TestPLYGeometry.test_atomic_result_publication_failure_and_late_conflict`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files tests.generation`（真实依赖齐备后统一执行）
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.311 / EC-311

## EC-311：Schema-1 几何 JSON 有界流式解码与分块参数构建

- 输入：v4.1.310 / `0417f258c662ee666a535287746813697af347b8`，ZIP SHA256 `002786ea5de2351d9462e7f0d9dcb8a0e9cd081b6512842aa21af4ca113de6ce`；输入 Git 工作树干净。
- 输出：v4.1.311 / EC-311；下一次有效生产修复为 EC-312。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**施工依据与问题：** DATA_SPEC §3.2–3.4 的严格 Schema-1、UTF-8、有限几何数值、原始 FP64 参考、训练 FP32 转换，以及 DESIGN §7 固定评价。EC-310 虽直接构建最终数值数组并释放私有 patches 文档，仍先使用 `Path.read_text()` 和 `json.loads()` 完整物化输入及板件 Python 对象。20,000板件合成输入实测读取分配峰值40,630,724字节，而最终 FP64 参数仅2,400,000字节；该额外峰值不是几何契约要求，未声称复现真实 OOM。

**本轮生产优化：Schema-1 几何 JSON 有界流式解码与分块参数构建。** `read_geometry_json(..., retain_patches=False)` 在训练 Dataset、固定评价 Dataset 和独立 JSON 评价路径使用标准库 JSONDecoder 逐值解码：以65536字符为读取工作块，常见完整板件直接解码，跨块值按容器/字符串边界组装后严格解码；最多512板件一组写入 FP64 数值块，最后构建精确长度的独立连续参数数组。顶层 patches 可位于任意位置，全部非 patches 元数据按原顺序保留；默认完整 document API 不变。完整与精简路径共用几何字段校验、重复 ID 拒绝及有限数值转换；流式路径保留严格 JSON、嵌套重复键、UTF-8、空预测、ADD/参考顺序、负零与次正规数，拒绝晚发错误及多余尾部。未修改网络、正式配置、数据契约、依赖或板数上限。

**实测：** 20,000板件、8,916,399字节合成预测 JSON，EC-310 与 EC-311 的四字段 SHA256 逐项相同、非 patches 元数据相同。tracemalloc 读取峰值40,630,724→5,731,408字节（降低85.89%），返回时跟踪存量2,416,433→2,412,771字节；单次跟踪耗时2.079→1.6002秒，未跟踪单次耗时0.2752→0.2876秒。只统计合成文件读取阶段的 Python 跟踪分配，不是进程 RSS 或真实吞吐，不宣称速度提升。

**功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL/OpenBLAS=2。52项直接相关功能回归，51通过、1项目标 CUDA BF16 跳过，0失败/错误，31.282s，退出码0。新增3项专项通过：逐字符读取、任意顶层字段顺序、跨块引号/反斜杠/Unicode/数字、跨数值块、超读取块单值、晚发非法 UTF-8/重复键/非法数字/容器/尾部拒绝；既有完整文档与精简文档位级一致、真实 Dataset/固定评价及独立 JSON 评价/参考 PLY 测试通过。独立 TestStrictData 14项通过（1.451s）。环境无 CUDA；非项目 spreadsheet runtime startup 警告未影响测试退出。 默认完整读取继续使用标准库完整解析；流式值边界不替代 JSONDecoder 的数值、字符串或嵌套语法校验。未重跑全量 `test_core`。

**剩余边界：** 最终 FP64 参数银行、暂存数值块、patch_id 去重集合随板数增长；单个极大板件或非 patches 元数据值仍需完整解码和保留相应值，异常未闭合容器可能扫描至 EOF。普通精简路径不再物化完整板件文档；不保证总内存恒定。多重错误的首次报告顺序可因逐板校验而改变，仍拒绝非法输入，不返回部分结果。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

专项入口：

- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_split_tokens_and_metadata_order`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_large_value_and_late_syntax`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_rejects_strict_json_grammar`
- `tests.foundation_data.TestStrictData.test_geometry_json_direct_arrays_and_compact_document`
- `tests.foundation_data.TestStrictData.test_compact_geometry_json_rejects_late_invalid_records`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

# RGFormer 施工证据 · v4.1.310 / EC-310

## EC-310：Schema-1 几何 JSON 参数银行直接构建与生产消费路径精简

- 输入：v4.1.309 / `ff68254afb3d06f2791d9a2961226be5c6982eb3`，ZIP SHA256 `5f96fc09cdffa30d685586f66208ee9cd20dc3a79f829fa6aa2c1080b4cd869b`；输入 Git 工作树干净。
- 输出：v4.1.310 / EC-310；下一次有效生产修复为 EC-311。
- 生产代码：`rgformer/data.py`、`rgformer/metrics.py`；功能测试：`tests/foundation_data.py`、`tests/geometry_metrics.py`。

**施工依据与问题：** DATA_SPEC 的 Schema-1 完整字段、严格 JSON、原始 FP64 参考、训练 FP32 与固定评价精度契约，以及 DESIGN §7 的统一评价。EC-309 已精简生成快照转换，但原 JSON 读取仍先解析全量文档，再为所有板件构造四份 Python 数值列表并形成最终数组。训练和评价仅需要数值参数，独立评价还需顶层生成元数据；旧路径仍保留原 patches 至下游处理。20,000板件合成输入实测复现该开销，不宣称真实 OOM。

**生产实现：** `read_geometry_json()` 按已解析的 patches 数量一次分配四个最终 CPU FP64 数组，逐板严格验证后直接写入对应行，不再构建四份全量 Python 数值列表。新增显式 `retain_patches=False` 供训练 Dataset、固定评价 Dataset 和独立 JSON 评价使用：严格解析并验证全部记录，处理完一块释放其私有 JSON 对象，保留全部非 patches 顶层元数据；默认 API 仍返回原完整 document。保留原 FP64 存储位模式、ADD/参考顺序、patch_id 唯一性、字段/尺寸/重复键/非法数字拒绝和错误定位；训练 FP32 转换、实际 EOS、几何评分和可选参考 PLY 不变。未修改网络、正式配置、数据契约、依赖或板数上限。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，OMP/MKL/OpenBLAS=2，无 CUDA。20,000板件、8,575,924字节合成预测 JSON：四字段输出 SHA256 逐项相同；tracemalloc 读取峰值41,833,021→31,300,724字节（降低25.18%），返回时跟踪存量25,128,369→2,416,152字节（降低90.38%）；新默认完整 document 路径峰值同为31,300,724字节、返回时25,123,697字节。旧/新完整/新精简的单次跟踪耗时2.017/1.874/1.735秒。该测量是预加载依赖后的合成文件读取 Python 分配，不是 RSS、真实 worker 吞吐或实际模型学习收益。

**功能证据：** 49项直接相关 CPU 功能测试执行，48通过、1项 CUDA BF16 目标环境跳过，0失败/错误，25.911s，退出码0。新增4项专项通过，覆盖存储位模式（负零、次正规、极宽有限值）、默认完整文档兼容、非 patches 元数据、空预测、晚发非法记录与重复 ID/键/数字的严格拒绝、实际训练/固定评价 Dataset 目标一致，以及独立评价指标/参考 PLY 字节一致。 环境有与项目无关的 spreadsheet runtime startup 警告，unittest 最终退出0。未运行全量 test_core。

**剩余边界：** 标准库 JSON 仍一次读取、解析完整文档；解码峰值、patch_id 去重集合与最终参数银行仍随板数增长，未实现流式解析或恒定总内存。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_json_direct_arrays_and_compact_document`
- `tests.foundation_data.TestStrictData.test_compact_geometry_json_rejects_late_invalid_records`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

---

## EC-309：固定评价 FP64 参数银行直接构建与评分前快照释放

- 输入：v4.1.308 / `05eee4ba28f705bb4a1cdf83c3fe7df869021801`，ZIP SHA256 `c47dc87e046096aab052644da8fc31493a3396c01077e72abf9c8e76484fdd16`；输入 Git 工作树干净。
- 输出：v4.1.309 / EC-309；下一次有效生产修复为 EC-310。
- 生产代码：`rgformer/metrics.py`、`rgformer/evaluation.py`；功能测试：`tests/geometry_metrics.py`、`tests/fixed_evaluation.py`。

**施工依据与问题：** DESIGN §7.1–7.3 要求原始参考 FP64、预测 FP32 精确提升至 CPU float64、固定集按实际 EOS 进行正式评价。EC-308 已消除独立推理导出完整参数银行；固定评价仍需全序列随机访问。原 `parameters_from_plates()` 为每板生成四个独立 FP64 数组并保留在 Python lists 中，然后 `np.concatenate` 形成完整参数银行，20,000板件即有80,000个临时小数组；`_evaluate_sample()` 在评分期继续持有原生成快照。两者均非数学契约要求。本轮复现转换额外分配成本和快照寿命，未声称已经复现真实数据 OOM。

**本轮生产优化：固定评价 FP64 参数银行直接构建与评分前快照释放。** `parameters_from_plates()` 一次分配四个最终 FP64 数组，将 CPU FP32 Plate 快照按 ADD 顺序直接写入各自数组行，不再为每个板件保留四个 FP64 小数组再拼接第二个完整参数银行。保持每个板件一次取消检查（首个检查在分配之前）、原形状/设备/精度验证、空序列形状及独立存储。`_evaluate_sample()` 在完整转换并记录生成诊断后，释放评价器持有的 `GenerationResult`，再执行原 CPU float64 几何评分。非 EOS 不转换、不评分；实际 EOS、板数、取消及失败语义保持。训练固定评价和独立 checkpoint 固定评价共用该路径，EC-308 独立推理有界导出不变。无生成板数上限、评分公式、模型、配置、数据契约或依赖变化。

**实测：** 20,000个合成板件，四个 FP64 字段与 EC-308 转换逐字节一致，最终数组共2,400,000字节。转换阶段 tracemalloc 峰值16,533,376→2,401,764字节（降低85.47%）；跟踪计时0.993s→1.434s，未跟踪单次计时0.650s→0.553s。只统计预构造快照后的分配，不是进程 RSS，不能据单次微测断言生产加速。真实小容量模型 ADD/EOS、CPU 评分及快照释放专项通过；103项测试，102通过、1项目标 CUDA BF16 跳过，0失败/错误，45.198s，退出码0。

**功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL/OpenBLAS=2，无 CUDA。三项新增直接测试全部通过（1.483s）。分别验证非连续 FP32 源、负零、次正规、宽范围、ADD 顺序、独立存储和空序列；首板取消先于分配、后续取消和非法后续 Plate 失败；实际 RGFormer 两板 ADD 后 EOS、真实几何评分，以及评分入口对 Plate 和字段 Tensor 的弱引用均已释放。EOS logit 受测试 hook 控制，模型生成与评分真实执行，不代表学习质量。原转换与新转换在20,000板件上逐字段字节一致。环境中无关 spreadsheet runtime startup 警告不影响测试进程。

**剩余边界：** 评价仍需要 O(N) 最终 FP64 参数银行，转换时原 CPU 快照仍存在，生成阶段快照/缓存、后续几何积分的资源成本不变；本轮不保证固定总内存或真实长序列无 OOM。目标 Windows/Python3.11/CUDA/BF16、真实长序列评价端到端 RSS/耗时、真实数据学习、TensorBoard/第三方 PLY 及 P5 统一待验；未重跑全量 `test_core` 或完整目标工作流，全部历史有效待验保留。

统一专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_snapshot_promotion_direct_bank_preserves_stored_bits`
- `tests.geometry_metrics.TestSurfaceMetrics.test_snapshot_promotion_cancellation_and_invalid_late_plate`
- `tests.fixed_evaluation.TestFixedEvaluation.test_real_eos_snapshots_released_before_scoring`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation tests.inference_exports`（103项测试，102通过、1项目标 CUDA BF16 跳过，0失败/错误，45.198s，退出码0）
- `python -m unittest -v test_core`（统一待验）

---

## EC-308：独立推理板件快照有界转换与共享批次导出

- 输入：v4.1.307 / `f17fbb48a5d4c16a79f036f27afbd9a775f0f551`，ZIP SHA256 `2da557660d9e9276135d7eaae7e5b667f1fb31395f7dff836ed2d76038074fab`；输入 Git 工作树干净。
- 输出：v4.1.308 / EC-308；下一次有效生产修复为 EC-309。
- 生产代码：`rgformer/export.py`、`rgformer/inference.py`；功能测试：`tests/inference_exports.py`。

**施工依据与问题：** EC-307 已消除完整 Python patches 文档与整份 JSON 字符串，但独立推理仍在导出前调用 `parameters_from_plates()`，将 `GenerationResult.plates` 的 CPU FP32 快照全部提升为完整 FP64 参数银行；随后 JSON、实体 PLY、中面 PLY 分别读取该银行。此路径随板件数额外保留四个 O(N) 数组及转换中间对象，且两种 PLY 分别重新执行几何转换。该边界在 EC-307 已明确记录，本轮通过20,000板件合成输入量化，不将其描述为已复现真实 OOM。

**生产修复：** 新增 `write_inference_geometry_exports()`，独立推理直接传入 `GenerationResult.plates`。每次最多 `_CHUNK=4096` 个板件形成一个临时 FP64 参数块，同一块复用于 Schema-1 JSON（最多128条编码批次）、实体 PLY 和可选中面 PLY；不再构造完整 FP64 参数银行，也不重复为实体/中面转换。保留 `parameters_from_plates()` 供正式评价使用，因评价内核需要完整随机访问数组；通用 `write_prediction_json()` / `write_plate_ply()` 仍兼容原 field-mapping 接口，并额外接受 Plate 快照序列。无板数上限、无配置/依赖变化、无模型或训练数学变化。

三类几何结果分别写入各自同目录私有临时文件；全部内容写完并 flush/fsync 后，按 patches.json、model.ply、midplanes.ply 顺序逐个无覆盖发布。写入阶段失败时不发布任何几何最终文件；若晚发的目标名冲突，先前已发布的完整文件保留、未发布临时文件清理。仍是逐文件原子发布，不宣称多文件事务。原 JSON Schema/UTF-8/缩进/字段顺序/ADD编号、PLY float64坐标/顶点和面顺序/颜色/外向绕序、`run.json` 最后发布保持。`input_xyz.ply` 仍由原写入器独立发布。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3；OMP/MKL/OpenBLAS=2，无 CUDA。`python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files`：96项通过，27.390s，0失败/错误/跳过；其中 `tests.inference_exports` 25项全部通过。新增/增强专项覆盖 Plate 快照与参数银行 JSON/实体/中面 PLY 逐字节一致、4096数值批次与128 JSON编码批次复用、空序列、后续批次无效几何的临时文件清理、晚发目标冲突时已发布文件保全、真实推理调用不再构造参数银行，以及导出失败后的命名空间释放/重试。20,000条合成板件的 JSON、实体 PLY、中面 PLY 与旧路径逐字节相同。

**资源微测：** 在预先构造 `GenerationResult.plates` 后，分别跟踪旧路径 `parameters_from_plates()` + 三文件导出和新路径 `write_inference_geometry_exports()`。tracemalloc 额外 Python 分配峰值由16,532,864字节降至3,704,932字节（降低77.59%）；同次测量耗时1.910s→1.687s。未启用 tracemalloc 的单次计时0.448s→0.438s。输出文件读回/逐字节比较相等。该测量只统计 Python 分配峰值，不是进程 RSS，不包含已构造的 CPU Tensor 快照，不代表真实模型生成、CUDA 显存或目标设备吞吐；单次合成微测不外推生产速度。

**剩余边界：** `GenerationResult.plates` 本身仍随板件数增长；正式评价仍使用完整 FP64 参数银行。目标 Windows/Python3.11/CUDA/BF16、真实超长生成端到端 RSS/耗时、磁盘满/权限、特殊文件系统、第三方 JSON/PLY 消费端、真实数据库学习及 P5 仍统一待验。未重跑全量 `test_core`、完整训练或目标设备 CLI；EC-01 至 EC-307 全部有效待验保留。

统一专项入口：

- `tests.inference_exports.TestPLYGeometry.test_plate_snapshot_exports_match_parameter_bank`
- `tests.inference_exports.TestPLYGeometry.test_combined_inference_exports_reuse_chunks_and_match_legacy_bytes`
- `tests.inference_exports.TestPLYGeometry.test_combined_inference_export_failure_and_late_conflict`
- `tests.inference_exports.TestPLYGeometry.test_empty_plate_snapshot_sequence_exports`
- `tests.inference_exports.TestRealInference.test_inference_exports_cpu_snapshots_without_full_parameter_bank`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files`（96项通过）

---

## EC-307：大型预测板件记录有界分批 JSON 原子导出

- 输入：v4.1.306 / `d7fb645638692cebf36894f4495e329b6cf064a6`，ZIP SHA256 `1e7aac94276761f0fab3e3ff3e698a4596ca2d780d15b604cb9fcf66bf65bee5`；输入 Git 工作树干净。
- 输出：v4.1.307 / EC-307；下一次有效生产修复为 EC-308。
- 生产代码：`rgformer/export.py`、`rgformer/inference.py`；功能测试：`tests/inference_exports.py`。

**本轮生产优化：大型预测板件记录有界分批 JSON 原子导出。** `write_prediction_json()` 由独立推理直接调用，复用 `prediction_document()` 的 Schema-1 元数据、几何校验与 ADD 顺序字段构造；逐板产生记录，最多128条组成一个编码批次，写入 EC-301 同目录私有临时文件。不再构造完整 Python patches 列表，也不构造整份 JSON 字符串。原 UTF-8、严格有限值、字段顺序、缩进、换行、异常清理、无覆盖发布及 run.json 最后发布均保持。原 `prediction_document()` 和通用 `write_json_result()` 接口保留；批大小不是板数限制，不改变生成、训练、配置或依赖。

**施工依据与复现：** DESIGN §6.2、§10.2、§11.1 明确统一自主生成、不设板数上限、Schema-1 板件 ADD 顺序与输出职责。EC-306 已消除序列化整份字符串，但生产推理仍调用 `prediction_document()` 构造并保留所有板件 Python 字典/列表直至 PLY 和 run.json 写完。用20,000条预先构造的参数记录复现物化路径额外内存开销；不把合成算例称为真实生成 OOM。逐板编码试版也通过直接相关测试，但最终选择128条固定小批次，减少重复构造 JSON 编码器与写入调用的开销。使用标准库编码，不依赖私有 JSONEncoder 内部或惰性 list 子类；只重组固定 indent=2 对象和数组外层边界，数值/字符串编码由标准库完成。保留既有统一几何校验、原子文件发布、命名空间预留和失败诊断。

**实测：** Linux / Python 3.13.5，OMP/MKL/OpenBLAS=2。`python -m unittest -q tests.inference_exports`：19项通过，8.371s，0失败/错误/跳过。 新增3项专项：0/1/1025条 FP32/FP64 及全部6种终止状态逐字节兼容、严格读回和有符号零；强制2条批次并观察前批编码后才消费后续记录；非法几何/终止拒绝、前一批完成后下一批 NaN 编码失败清理、晚发目标文件保全。既有竞争推理测试改为拦截真实生产 `write_prediction_json()`，仍验证竞争 API/CLI 加载前拒绝、真实 ADD/EOS、JSON/PLY 与原字节格式。初版测试编辑时多余续行符在运行前修正；宿主无关 spreadsheet runtime warmup 警告未影响测试退出0。20,000条合成板件、8,385,149字节 JSON 与原物化文档+流式写入路径逐字节一致。预先加载依赖并构造 FP64 参数数组后，tracemalloc 导出阶段额外分配峰值从22,063,459字节降至310,360字节（98.59%下降）；单次启用 tracemalloc 的计时约1.848s→0.973s，仅为合成微测，不代表真实吞吐或 RSS。 测量对照采用保留的物化 `prediction_document()` + EC-306 `write_json_result()` 与现有有界写入，预加载 `rgformer.data`、参数数组已在跟踪之外构造；输出 SHA256 `8ec3a78424fc54a9b2d3269a304c87081942100453fdf6420daa88046ce33149`，实际字节比较相等。测量不包含真实网络生成、板件快照/数值银行建立或后续 PLY。

**剩余边界：** 本轮自主选择有界预测文档构造为唯一 EC。本轮只消除完整 Python 板件文档与整份序列化文本的额外保留；`GenerationResult.plates`、`parameters_from_plates()` 的完整 FP64 参数银行及 `_parameters()` 的校验/必要类型提升仍随板件数增长，不宣称全流程固定内存。目标 Windows/Python3.11/CUDA/BF16、真实超长生成的端到端 RSS/耗时、磁盘满/权限、特殊文件系统、第三方 JSON/PLY、真实数据库学习及 P5 待统一验证。未重跑全量 `test_core`、完整训练或其他模块回归；EC-01 至 EC-306 全部有效待验保留。

---

# RGFormer 施工证据 · v4.1.306 / EC-306

## EC-306：大型预测 JSON 流式原子写入

- 输入：v4.1.305 / `cc9800dbd171733202a4c5cdc07b804bdaa215a0`，ZIP SHA256 `c6caf82c788b8fc5ceef83e615dab479a8b92495141ec87b6d50b3c0fb55eafe`；输入 Git 工作树干净。
- 输出：v4.1.306 / EC-306；下一次有效生产修复为 EC-307。
- 生产代码：`rgformer/export.py`；功能测试：`tests/inference_exports.py`。

**本轮生产优化：大型预测 JSON 流式原子写入。** 依据 DESIGN §6.2、§10.1、§11.1，保持不得设置生成板数上限的既有约束。原 `prediction_document()` 已按 ADD 顺序形成完整板件文档，`write_json_result()` 随后再用 `json.dumps()` 构造一份完整 UTF-8 前的 Python 字符串，才写入 EC-301 的同目录临时文件；大结果因此额外保留一份近似整个 JSON 大小的序列化文本。本轮改为 `json.dump(..., ensure_ascii=False, allow_nan=False, indent=2)` 直接写入 `_write_exclusive` 创建的私有同目录临时文件，最后写入原换行并沿用 flush/fsync/无覆盖原子发布。字段顺序、Schema、缩进、UTF-8、Unicode 原文、严格有限数值和最终字节保持一致；编码中途遇到 NaN/Infinity 或其它序列化错误时，原子发布器清理本次临时文件，不出现正式目标文件。EC-301 原子单文件发布、EC-303 评价目录预留、EC-305 推理目录预留均未改变。无新依赖、配置、数据契约、模型数学或板件数量上限。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；OMP/MKL/OpenBLAS=2。新增2项功能测试：较大含中文文档禁止调用 `JSONEncoder.encode` 的完整字符串路径，逐字节比较旧格式并回读；在已写出前缀后遇到 NaN，确认无最终文件且临时文件清理。`python -m unittest -v tests.inference_exports.TestPLYGeometry` 9项通过；`python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files` 87项通过，31.798s，0失败/错误/跳过，退出0。另以40,000条合成板件记录做序列化内存测量，最终 JSON 18,337,887字节；旧 `json.dumps` 与新流式输出字节完全一致。`tracemalloc` 在预先构造文档后测得序列化额外 Python 分配峰值由36,684,006字节降至61,509字节（降低99.83%，不是 RSS 或整进程总内存）。同一原子发布器的单次未启用 tracemalloc CPU 计时为旧路径0.343s、新路径0.803s；流式序列化以更多 Python 写入/迭代换取显著降低的重复文本内存，未宣称吞吐提升，单次测量不外推生产速度。宿主环境无 CUDA，本轮不宣称真实模型超长推理或 GPU 峰值内存已验。

**剩余边界：** 本轮只消除了完整 JSON 字符串副本；`prediction_document()` 的 Python 字典、patches 列表及其每板字段仍按板件数 O(N) 占用，PLY 坐标/顶点分块及多文件非事务语义不变，不声称整个推理输出固定内存。流式路径在本机微测中 CPU 序列化较慢，是否值得的真实超长生成端到端权衡仍需在目标数据上测量。目标 Windows/Python3.11、实际超长板件输出、磁盘满/权限、第三方 JSON 消费端、CUDA/BF16、真实数据库学习及 P5 仍统一待验；本轮未重跑全量 `test_core`、完整 CLI/训练、目标设备或真实数据。保留 EC-01 至 EC-305 全部有效待验。

---

# RGFormer 施工证据 · v4.1.305 / EC-305

## EC-305：独立推理结果命名空间独占与重复生成阻断

- 输入：v4.1.304 / `c9b86c00952daaa94d049d80b46e481a73f9b326`，ZIP SHA256 `1297f065afe5109358ceeb15fefe1a9fa57dfdcce1a13911dc02b33c37f5f7da`；输入 Git 工作树干净。
- 输出：v4.1.305 / EC-305；下一次有效生产修复为 EC-306。
- 生产代码：`rgformer/export.py`、`rgformer/inference.py`；功能测试：`tests/inference_exports.py`。

**本轮生产修复：独立推理结果命名空间独占与重复生成阻断。** 依据 DESIGN §6.2、§10.2、§11.1，接续 EC-301 单文件原子发布及 EC-303 评价命名空间保护。原独立推理仅在模型加载前检查结果名，两个调用可先后完成各自真实生成，再在 patches.json 无覆盖发布处竞争；落败方已无谓执行加载、采样及网络计算。现 `rgformer/export.py` 将既有评价独占预留抽为共享 `_reserve_result_directory`，独立推理使用单独 `.rgformer-inference.lock`，以 O_CREAT|O_EXCL 在权重及 TXT 读取前独占全部推理结果名，取得后再次检查含未启用可选文件的完整保留名，持有至 run.json 最后发布或异常退出。`rgformer/inference.py` 的公开入口与 CLI 均经该作用域；竞争者计算前拒绝，异常/取消仅释放自有标记，保留已有及已完整发布的文件，清理失败保持原异常或告警。评价命名空间、原推理文件格式、raw/EMA 权重选择、生成/EOS/超时、失败诊断、模型及训练数学保持不变；无新配置或依赖。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，NumPy 2.3.5、SciPy 1.17.0、PyYAML 6.0.3；OMP/MKL/OpenBLAS=2。修复前在首次真实推理即将发布 patches.json 时插入第二次真实推理，两次均完成 EOS、各1个解码步；EMA 竞争调用成功，raw 首次调用在发布处报 FileExistsError。并未观察到原版推理文件混合；问题为迟发冲突及无效重复生成，不宣称复现 GPU OOM。修复后新增3项真实功能测试：已有活动推理时 API/CLI 竞争均在模型加载前拒绝，首次预检后先前所有者已发布并释放的二次预检，旧标记保全、加载错误/KeyboardInterrupt 清理及重试、部分已完整发布文件保全。实际 ADD/EOS、板件 JSON、实体/中面 PLY 与原始 XYZ 均回读。直接执行 `unittest` 范围 `tests.inference_exports`、`tests.geometry_metrics.TestIndependentGeometryCLI`、`tests.checkpoint_files.TestCheckpointFiles.test_independent_checkpoint_and_json_share_output_reservation`，23项，11.579s，0失败/错误/跳过，退出0。新增测试初次编辑存在多余行续接符，运行前已修复；宿主无关 spreadsheet runtime warmup 警告未影响最终测试。

**剩余边界：** 本轮自主选择推理输出命名空间独占为唯一 EC。预留标记仅在本次推理期间存在，不是永久 run 归属、全目录锁或跨文件事务；评价使用独立标记，允许两种互不冲突的结果名共存。正常失败/取消清理自有标记，已有完整文件始终保留；强制终止或清理权限错误可能遗留标记，仅确认无活动推理后人工移除，或另选目录；已有结果名仍阻止复用。仅保证合作调用，不防护外部替换目录/标记、非合作写入者，不保证多文件事务、断电持久性或不同目录并行推理的全局 Torch 状态隔离。Windows 原生 O_EXCL/rename、特殊/网络文件系统、真实多进程竞争与清理失败分支、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、第三方 PLY、真实数据库学习与 P5 统一待验。本轮未重跑全量 test_core 或完整 CLI/训练，不将 CPU 局部回归视作目标验收；保留 EC-01 至 EC-304 全部有效待验。

## EC-304：训练 run 目录独占归属与 best/last 来源一致性

- 输入：v4.1.303 / `454db58c599bcd136f9fa49980ef391c560ce13e`，ZIP SHA256 `ad41658f3e01de148fe80b4669a845d71e735dc533af02c47f88dd5e355a0a58`；输入 Git 工作树干净。
- 输出：v4.1.304 / EC-304；下一次有效生产修复为 EC-305。
- 生产代码：`rgformer/checkpoint.py`、`rgformer/training.py`；功能测试：`tests/checkpoint_files.py`、`tests/training_cli.py`。

**本轮生产修复：训练 run 目录独占归属与 best/last 来源一致性。** 依据 DESIGN §8.5、§11.1，延续 EC-302 的单文件原子发布。原 `CheckpointWriter` 构造仅检查目录为空，两个真实训练 run 可在首次保存前分别取得回调；先完成空 EOS 评价的 run A 仅保存 last.pt，后完成非空 EOS 评价的 run B 先保存 best.pt，再因 last.pt 冲突失败，最终两份有效模型具有不同 run_id。现直接回调与 CLI 共用 `_claim_training_directory`，在构造阶段通过独占创建 `.rgformer-training-owner.json` 取得整个目录归属，二次检查其他文件并写入、flush/fsync 实际 run_id；成功认领后永久保留该记录（包括未启动、异常及取消的 run），拒绝任何新 writer 复用同一目录；仅未成功认领的异常清理自有记录，不删除既有文件。竞争者在计算或写入日志/权重前被拒绝，不能跨 run 混合 best/last。保存入口同时核对 payload.run_id 和 checkpoint_type 与本 writer/目标一致。保留 EC-302 首次无覆盖/已拥有文件原子替换、best/last 保存顺序、schema2、实际评价与训练数学。无新配置或依赖；模型部署仅依赖模型文件，不读取归属记录。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，NumPy 2.3.5、SciPy 1.17.0、PyYAML 6.0.3；OMP/MKL/OpenBLAS=2。修复前两次真实小容量训练各完成一个 update，利用 EOS 动作 hook 分别产生空 EOS 和一次 ADD 后 EOS；先保存 run A last，后保存 run B best 并在 last 冲突处报错，实际 torch.load 确认不同 run_id。修复后新增3项功能测试：双方均通过旧预检后的独占竞争、晚发外部文件与认领 fsync 错误/取消清理、直接回调认领后 CLI 拒绝且不启动模型或日志；扩展原真实两 update、best/last 严格回读、取消保全与 CLI 实际日志一致性测试。`python -m unittest -q tests.checkpoint_files tests.training_cli` 实际18项，27.261s，17通过、1项实际 TensorBoard 读回因依赖缺失跳过，0失败/错误，退出0。无 CUDA，宿主无关 spreadsheet runtime warmup 警告未影响测试退出。

**剩余边界：** 本轮自主选择训练目录归属为唯一 EC。新增永久归属 JSON 为普通 run 元数据，不是模型权重字段、训练恢复状态或可抢占租约。成功构造 writer 即消耗此新 run 目录，即使尚无日志或权重，也应另选新目录；不自动移除成功归属记录。普通认领失败及取消尝试删除本次创建的记录；强制终止或清理权限失败可能遗留记录，安全拒绝复用。仅保证兼容本协议且不外部修改目录/归属文件的调用；不保证跨文件事务、非合作写入者防护或断电持久性。Windows 原生独占创建、特殊/网络文件系统、实际多进程竞争压力、清理失败分支、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、第三方 PLY、真实数据库学习与 P5 待统一验证。未重跑全量 test_core；保留 EC-01 至 EC-303 全部有效待验。

## EC-303：独立评价共享结果目录的来源一致性保护

- 输入：v4.1.302 / `d88dde34f3e3de4cfd220a2a5116cae16bca33c9`，ZIP SHA256 `b567ab12ae178dd36adfda65f90f0252a7431374b53cb9e7e9b2081eada8ea33`；输入 Git 工作树干净。
- 输出：v4.1.303 / EC-303；下一次有效生产修复为 EC-304。
- 生产代码：`rgformer/export.py`、`rgformer/metrics.py`、`rgformer/training.py`；功能测试：`tests/geometry_metrics.py`、`tests/checkpoint_files.py`。

**本轮生产修复：独立评价共享结果目录的来源一致性保护。** 依据 DESIGN §7.3、§10.2，接续 EC-301/302 的单文件发布保护。原 JSON 评价先写可选 reference.ply、最后写 metrics.json；两次评价若同时通过预检查，后进入的无参考导出评价可先成功发布 metrics.json，前者随后发布 reference.ply 后在 metrics.json 冲突处失败，导致不同参考来源的两份完整文件混在同一目录。现 JSON 与 checkpoint 独立评价共用 `reserve_evaluation_directory`，以同目录 O_CREAT|O_EXCL 标记 `.rgformer-evaluation.lock` 在计算前取得共享评价命名空间，取得后再次检查 metrics.json/reference.ply，持有至完整指标或失败诊断发布结束。两种入口均拒绝已有 reference.ply（包括既有不完整 JSON 导出的参考），不覆盖、删除既有结果或竞争方标记；异常及取消释放自有标记，清理失败不掩盖原始异常，成功发布后清理失败告警。EC-301 单文件原子无覆盖、reference.ply 先于 metrics.json、评分公式、失败诊断及退出状态、checkpoint schema、配置及模型训练均保持。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；OMP/MKL/OpenBLAS=2。修复前在真实 JSON 评价的参考导出入口插入第二次实际评价，sample_002 的指标成功发布，而 sample_001 的参考 PLY 随后发布且其指标冲突失败；目录留下来源不一致的两份文件。新增4项功能测试覆盖两 JSON 评价、JSON/checkpoint 双向竞争、真实参考 PLY 字节一致、原始竞争标记保全、异常/KeyboardInterrupt 清理及重试、首次预检后前一所有者已发布的二次预检、既有孤立 reference.ply 拒绝。首次专项运行新增跨模式测试误用正式 config.yaml 中未提供的真实数据库路径，改用既有 smoke.yaml 的真实随包数据库，未改生产逻辑或放宽断言。`python -m unittest -q tests.geometry_metrics tests.checkpoint_files tests.inference_exports` 最终实际运行80项，23.714s，80通过，0失败、0错误、0跳过，退出0。

**剩余边界：** 本轮自主选择共享独立评价结果目录为唯一 EC。两种评价入口共享 `metrics.json`，因此 checkpoint 评价也将 `reference.ply` 视为保留名称（此前仅检查 metrics.json）。仅在兼容本协议且不外部修改标记/目录的调用之间互斥；不是通用目录锁、跨文件事务或非合作进程防护。普通异常和取消清理自有标记；进程被强制终止、断电或删除权限错误可能留下标记，须确认无活动评价后人工移除或改用新目录；不自动抢占或删除旧标记，不自动删除已发布的参考文件。清理异常告警分支、实际多进程竞争压力、Windows 原生 O_EXCL/权限、特殊/网络文件系统、断电持久性、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、第三方 PLY、真实数据库学习及 P5 统一待验。本轮未重跑全量 test_core；EC-01 至 EC-302 全部有效待验保留。

## EC-302：训练权重首次原子发布与既有模型保全

- 输入：v4.1.301 / `08ab14287b9a7790486719d1d275046b80d34e5b`，ZIP SHA256 `0ecc4c369d41b941e82100cc6978b5d606562900d78f34dffc4de0df9a439550`；输入 Git 工作树干净。
- 输出：v4.1.302 / EC-302；下一次有效生产修复为 EC-303。
- 生产代码：`rgformer/checkpoint.py`；功能测试：`tests/checkpoint_files.py`。

**生产修复：** 依据 DESIGN §8.5、§11.1，接续 EC-301。原 CheckpointWriter 在首次保存 last/best 前检查目标，但随后无条件 os.replace；在 torch.save/flush/fsync 期间出现的同名外部文件会被覆盖，并错误取得后续覆盖权限。本轮将首次发布与本 run 已拥有文件的更新分离：首次在完整序列化、flush、fsync、关闭后采用 POSIX 同目录 hard-link 或 Windows 同卷不覆盖 rename；只有成功发布才登记 _owned 并记录 checkpoint_saved。发布冲突保留原文件、清理自有临时文件并明确失败；已成功拥有的 last/best 更新继续使用原 os.replace，保持此前有效权重、best/last 顺序、严格 schema2、评价与加载语义。无新增依赖、配置、网络或训练数学变更。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。修复前使用真实 schema2 权重及 fsync 后竞争创建复现：外部文件被覆盖，save 事件被错误发出，_owned 包含 last。修复后新增真实竞争权重测试验证外部文件字节及 run_id 不变、不产生保存事件、不授予所有权、临时文件清理、重复尝试拒绝；另验证正常首次保存、后续替换失败保留原文件和成功更新。`python -m unittest -q tests.checkpoint_files` 实际运行8项，20.299s，0失败/错误/跳过，退出0，包含真实小容量训练 best/last 保存及严格回读。

**剩余边界：** 本轮自主选择首次 checkpoint 原子发布为唯一 EC；原规范 os.replace 继续用于已拥有文件的更新，首次采用不覆盖原语落实新 run 目录保护。Windows 原生 rename、文件同步及权限、POSIX 不支持 hard-link 的特殊/网络文件系统、断电持久性与实际并发进程待验。本轮以 fsync 插桩在真实文件系统构造确定性竞争，不宣称并行压力实测；POSIX hard-link 已发布后若临时别名删除失败保留完整权重并告警（该异常分支本轮未注入）。不提供跨文件事务、通用目录锁或已拥有路径遭外部替换时的原子身份比较；假定 run 目录由本 run 独占管理。全量 test_core、目标 Windows/Python3.11/CUDA/BF16、TensorBoard、真实数据库学习及 P5 统一待验；EC-01 至 EC-301 全部有效待验保留。

专项入口：`tests.checkpoint_files.TestCheckpointFiles.test_first_checkpoint_publication_preserves_late_competitor`；`python -m unittest -q tests.checkpoint_files`（本轮8项通过）。

## EC-301：结果文件单文件原子发布与并发冲突保全

- 输入：v4.1.300 / `97d4547be9fd86ef898ff361287cdb5921400c9f`，ZIP SHA256 `01468b61ef12208cf39b86af537283230b09fa4c41ce0d6af982e29d5377a61d`；输入 Git 工作树干净。
- 输出：v4.1.301 / EC-301；下一次有效生产施工为 EC-302。
- 生产代码：`rgformer/export.py`；功能测试：`tests/inference_exports.py`。

**缺陷复现：** 原 `write_plate_ply` 直接以独占模式打开最终文件，再写 header、逐块构造顶点。使用有限 `float64` 参数 `center.x=1.7e308`、`length=1.0e308`，最终世界角点不可表示，`_vertices` 正确抛出 `FloatingPointError`，但目录留下207字节 `overflow.ply`（仅 PLY header），目标文件名已被占用，用户无法直接重试。此问题违反结果文件失败不产生残缺正式文件的可靠性要求，且不应通过裁剪几何或吞掉数值错误处理。

**生产修复：** 新增 `_write_exclusive(path, writer, mode, ...)`。在目标同目录使用 UUID 名称和 `O_CREAT|O_EXCL` 创建唯一临时文件，权限沿用普通新文件 `0666` 并受进程 umask 限制；writer 完成后执行 flush 与 `os.fsync`，关闭句柄后才发布。POSIX 以 `os.link` 原子建立最终目录项，目标已存在时硬链接失败且不会替换；Windows 使用同卷 `os.rename`（Windows 目标已存在时拒绝替换）。临时名冲突重试100次，碰撞文件不归本函数所有、绝不删除。发布前失败的清理仅限本函数成功创建的临时文件，并将清理异常附加到原异常；POSIX 硬链接已提交后若删除临时别名失败，则保留完整最终文件并发出带路径警告，临时别名可能残留。JSON 在创建临时文件前仍先严格序列化（拒绝 NaN/Infinity）；PLY 继续原格式、顶点/面顺序、分块及 float64 几何恢复。`write_json_result`、`write_plate_ply`、`write_xyz_ply` 统一接入；模型 PLY、中面 PLY、完整输入 XYZ、patches/metrics/run JSON 均获得单文件发布保护。预检查所有保留文件名、禁止覆盖既有结果、`run.json` 最后写入、异常分类与 CLI 退出码均未改变。没有增加跨文件事务：若一个输出序列中的后续文件失败，之前成功发布的文件仍是完整文件并保留，`run.json` 不会被提前发布。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3；CUDA 不可用。修复前最小复现确实留下207字节 header-only 文件；修复后同一不可表示角点继续抛出 `FloatingPointError`，但最终路径不存在，临时文件清理。专项还验证 writer 写入部分内容后抛错不发布最终文件、PLY 顶点计算异常不发布最终文件、目标在写入后/发布前被创建时保留对方字节、临时名称连续100次碰撞时不删除既有文件、fsync 失败不发布最终文件，以及 POSIX 临时别名删除失败时仍保留完整最终文件并发出警告。另用独立小脚本比对普通新文件权限与 umask，结果一致。最终执行：

- `python -m unittest -q tests.inference_exports`：11项通过，6.279s。
- `python -m unittest -q tests.geometry_metrics`：57项通过，4.403s。
- `python -m unittest -q tests.training_cli`：6项执行，5项通过、1项因未安装 TensorBoard 跳过，14.129s。

合计74项相关测试：73通过、1环境跳过、0失败、0错误。保留既有所有测试，不以这组模块回归代替全量 `test_core` 或目标设备验收。

**剩余边界：** 原子发布是每个文件单独保证，不是 patches/model/input/run 等多文件集合事务。POSIX 分支需要目标文件系统支持同目录 hard-link；Windows 分支的 `os.rename` no-replace、Windows 文件权限/同步语义、网络/特殊文件系统和断电持久性未实测。第三方 PLY 软件读回、目标 Windows/Python3.11/CUDA、真实数据库及 P5 仍待后续统一验证。全量 `test_core` 本轮未重跑，历史待验均保留。

---


## EC-300：大规模 CPU 欠容量超长网格的精确补点按需物理排序

- 输入：v4.1.299 / `e3d164bcc0971919804d1f60e1325fd268b6c6fd`，ZIP SHA256 `66d5e563d03d47b0afd4390768f9c1ad58352e279a4c4d0a2863f65b43f61226`；输入工作树干净。
- 输出：v4.1.300 / EC-300；下一次有效生产施工为 EC-301。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 欠容量超长网格的精确补点按需物理排序。** 依据 DESIGN §2.3、§8.2，接续 EC-299。原大扫描欠容量完整 run 路径遇任一超长网格时直接退回整扫描 XYZ 物理排序。现统一密集占用、可编码稀疏占用及不可编码宽网格的完整整数 run 回退：先以原局部 Generator 和原 `N-occupied_count` 总体抽取一次补点排列前缀，按每格 `L-1` 精确映射实际补点序号；未被补点触及的超长 run 使用 EC-299 的全局距离有界归约，实际触及的超长 run 才构造其局部完整物理排序。新增 `_cpu_long_run_physical_order`，复用 `_cpu_packed_point_order` 的无损 FP32 位键，直接从源索引按块读取坐标，单格仅使用 XY 的 uint64 与 Z 的 uint32 键；任何存储次正规数拒绝该局部位键并以稳定 Torch 数值逐轴排序回退。触及的超长 run 使用原已排序全局代表内核，只排除一个准确的代表源身份，再按原补点序号映射并恢复完整稳定 grid/XYZ/source 顺序。保留成功近筛选优先、短 run 原路径、原抽样总体与随机次数、真实重复源身份、FP32 点位和 mask。未调整正式配置、依赖、CUDA 路径、网络结构、损失、跨步梯度或生成契约。

**实测：** Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL/OpenBLAS=2。新增2项功能测试并扩展既有专项，覆盖索引化位键的跨块及晚发次正规回退、正负零、重复源身份、超长 run 无补点/一格/两格被补点触及、短格与单点格混合、原局部 RNG、显式稳定补点总体，以及真实默认容量8192的密集270000点/5000格、稀疏268000点/6000格、不可编码宽网格274002点/6002格。上述大扫描相对于强制原完整排序参考，indices、FP32 points 位模式与 mask 完全相同，生产路径不调用整扫描物理排序，只对实际补点触及的超长 run 局部排序。专项7项通过（1.687s）；首次专项运行存在测试观测变量未绑定的 NameError，已修正测试插桩而未放宽结果比较。最终 `python -m unittest -q tests.foundation_data.TestSampling` 84项全部通过（18.483s，0失败、0错误、0跳过，退出0）。宿主 spreadsheet runtime 启动预热警告不影响实际测试。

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

## EC-299：大规模 CPU 超长完整网格 run 的代表点有界归约

- 输入：v4.1.298 / `ee7aec80e41e04425d6f431a9668da13ec4d9b0a`，ZIP SHA256 `18a0ad3390e07e4dd1f35bf072de47e1076a196caa4a2643ca0f942578da5e1b`；输入工作树干净。
- 输出：v4.1.299 / EC-299；下一次有效生产施工为 EC-300。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 超长完整网格 run 的代表点有界归约。** 依据 DESIGN §2.3、§8.2，接续 EC-295–298。已复现代表数等容量或高密度超容量时，单个已选完整网格超过65536点即退回整扫描物理排序。`_cpu_sort_complete_grid_run_blocks` 对无补点的超长 run 改用 `_cpu_unsorted_large_grid_representative`：复用稳定整数排列，分块检查所有距离并求完整 run 的 FP32 最小值，按原近候选带再遍历确定全局共同二进制精化指数；仅有一个数值 XYZ 族时直接返回最早源。多族时按块和原精化预算对近候选稳定局部排序及精确去重，使用原两字距离键，跨块按 high/low、数值 XYZ、源身份依次比较。相同坐标跨块可重复精化但不构造全 run 候选银行，不排序完整超长 run。短 run 继续原完整块排序；密集、可编码稀疏、不可编码宽网格的既有大扫描高密度/等容量回退共享此实现，成功近筛选优先。保留原抽样总体、次数、种子、最终顺序、mask、FP32 点位和真实源索引。正补点时任何超长 run 仍走原完整物理排序回退，拒绝发生在补点抽取前；不改变小扫描、非高密度紧凑入选排序、CUDA、n<=capacity、配置、依赖或模型数学。

**实测：** Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL/OpenBLAS=2。实际 EC-298 及 EC-299 对照四组人工扫描（密集等容量274800点/8192格、密集超容量295000点/9000格、稀疏等容量274800点/8192格、不可编码宽网格等容量274752点/8192格，均容量8192，单格70025点）；原整扫描物理排序均1次，新版均0次，indices、FP32 points、mask 的 SHA256 逐组一致。新增2项真实功能测试，覆盖 FP32 距离伪并列与反序、共同指数、跨块物理并列、重复及有符号零源身份、次正规数数值路径、后续块非有限距离拒绝、真实近筛选拒绝、非连续输入、mask排除NaN、原 RNG 与工作块预算；与原完整数值排序和独立可分辨 FP64 距离参考一致。专项4项通过（1.641s）。初次新增测试文件写入前的行续接字符串转义错误已纠正；首次采样回归82项中2个子用例的旧整扫描调用次数断言因新分流失败，更新为明确验证新超长分支与保留正补点拒绝，原索引、坐标位级、mask 比较未放宽。最终 `python -m unittest -q tests.foundation_data.TestSampling` 82项全部通过（17.786s，0失败/错误/跳过，退出0）。宿主 spreadsheet runtime 启动预热警告不影响实际测试。

**剩余边界：** 本轮自主选择无补点超长 run 的有界代表点归约为唯一 EC，沿用262144点大扫描准入、n//4 容量限制、65536点代表预算、65536点精化预算、8192点局部位键门槛及原密集/稀疏/宽网格选中密度门槛。仍有 O(N) grid/rank、稳定整数排列、NumPy 内部工作区及原 over-capacity randperm；只将物理排序/代表精化的单工作块约束在既有预算，不声称总内存固定。不同候选块的重复族可能重复精化；可编码稀疏等容量超长 run 为失败后复用排列，在近筛选期间较 EC-298 多保留约8N字节整数排列（成功仍优先近候选）。正补点超长 run 保留原回退。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实扫描占用/近候选与超长 run 分布、候选局部排序/重复精化成本、多 worker 峰值 RSS/吞吐及 P5 集中待验；不宣称实测速度或峰值 RSS 收益。未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-298 全部有效待验保留。

实际输入/输出源索引 SHA256（每行原新相同）：

- dense-equal / 274800 点：`a8262d14cffb87e6723af44a5512a99161c9724bc6dd5a68c4db5783da5461aa`
- dense-over / 295000 点：`e039e8893776c9a3fa7dcb3f1e537d29b89d78b3a066d7f2f20520fb034c29d9`
- sparse-equal / 274800 点：`a8262d14cffb87e6723af44a5512a99161c9724bc6dd5a68c4db5783da5461aa`
- wide-equal / 274752 点：`6a873954e0f8cddfaa34e662f95eb74c780a06135cd3e911e5484936e4dcccfd`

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


## EC-298：大规模 CPU 密集占用网格拒绝筛选后的完整 run 分块回退

- 输入：v4.1.297 / `44da5c80daca5c80ee899a76c6007061ed35db4d`，ZIP SHA256 `26713e4e35bf13aa53848de2348e236b221524bdcac25996e0d9eb2e190c9497`；输入工作树干净。
- 输出：v4.1.298 / EC-298；下一次有效生产施工为 EC-299。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 密集占用网格拒绝筛选后的完整 run 分块回退。** 依据 DESIGN §2.3、§8.2，接续 EC-297，本轮选择正式默认分辨率32/容量8192下可复现的密集占用全扫描物理排序问题。`_cpu_select_over_capacity` 保留密集直方图选出的原有序占用 rank 及精确长度，提前释放直方图；高密度超容量、等容量、欠容量近候选不适用或整体拒绝时，在有效 CPU 点数至少262144、capacity <= n//4、相关完整 run 均不超过65536点的条件下，新 `_cpu_dense_complete_run_fallback` 才稳定排序整数 rank 并通过带 sorter 的 searchsorted 定位完整 run，不显式构造整扫描排序后的 rank 副本，不重复抽取占用格。复用 EC-295/296 的完整 run 分块物理 XYZ 排序、原 FP32中心与近距精化、重复源身份及 L-1 精确补点映射；超容量保留已抽中的格，等容量不抽样，欠容量从原种子一次抽取 n-占用格数补点总体。成功近候选优先且不构造整数排列；超长 run 在整数排序及补点前拒绝，继续原全扫描回退。普通低密度、小扫描、稀疏/不可编码网格、CUDA 与 n<=capacity 路径保持；不改变配置、依赖、模型数学、训练、评价或推理语义。

**实测：** 在本轮 Linux CPU 环境（Python 3.13.5，OMP/MKL/OpenBLAS=2），使用实际 EC-297 源码复现分辨率32、容量8192的五组人工归一化扫描（270000点/6000格、270336点/8192格、297000点/9000格、270000点/10000格、272000点/8000格）。输入版本均实际调用一次整扫描物理排序；新版本均为0次，indices、FP32 points 和 mask 的 SHA256 逐组相同。新增2项生产功能测试，覆盖上述规模的稀疏孔洞密集 rank、直接不适用、真实近候选预算拒绝、大/小欠容量补点、非连续输入、mask排除NaN、重复源身份、原局部随机次数/总体、外部 RNG 隔离，以及成功近候选优先和超长 run 前置拒绝。实际物理块不超过65536点，覆盖所有相关完整记录；与原独立完整数值排序及全边界/补点参考逐位一致。新增及直接旧回退专项3项通过（2.554s）。初次新增测试的行续接转义语法错误已修复；初次完整采样回归的2项旧路径调用次数断言因新分流失败，已显式隔离新分流保留旧全扫描位键和补点专项覆盖，未放宽数值或源身份比较。最终 `python -m unittest -q tests.foundation_data.TestSampling` 80项全部通过（13.975s，0失败/错误/跳过，退出0）。宿主 spreadsheet runtime 启动预热警告不影响实际测试。

实际输入/输出源索引 SHA256（每行原新相同）：

- 270000点/6000格：`f76d296d7ab61ce9f675c8655adb5eab471899d40a2912f3faef557b1c2b9cb8`
- 270336点/8192格：`43f3fb619f9895c2601e798b08135a20f25efbe2a12080cf48568d67949be49b`
- 297000点/9000格：`c8b847487507203d7300d9df523b0d26922ea2682167afd37c7832e518025a12`
- 270000点/10000格：`8f31bee501739745820f9ec438365bd318f00ae7a27c4af901cd7e60b7927b6f`
- 272000点/8000格：`5790a04933172bbea8d95509d113e1bf471a60f1f116fda38e5a7d128a99a59b`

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

## EC-297：大规模 CPU 可编码稀疏整数网格拒绝筛选后的完整 run 分块回退

- 输入：v4.1.296 / `5e66e20d861e50a902b955bce86eb378a8605a9e`，ZIP SHA256 `b8868d0c53baa569c947c8c1c419b798e948df865abad541b21dec8094541bb1`；输入工作树干净。
- 输出：v4.1.297 / EC-297；下一次有效生产施工为 EC-298。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 可编码稀疏整数网格拒绝筛选后的完整 run 分块回退。** 依据 DESIGN §2.3、§8.2，接续 EC-294–296。原可编码稀疏网格已经获得精确稳定的 int64 rank 排列与选中完整 run；在高密度近候选筛选不适用或拒绝、等容量代表筛选拒绝、欠容量补点筛选不适用或拒绝时，仍丢弃排列并进行整扫描物理排序。EC-297 扩展 `_cpu_select_sparse_over_capacity`，在至少262144有效 CPU 点且 capacity <= n//4、每个相关完整 run 不超过65536点时，复用已有 rank 排列及边界，接入 `_cpu_sort_complete_grid_run_blocks`；该共用内核按完整 run 分块稳定排序物理 XYZ，保留原三轴整数格中心、FP32近距精化、重合点源身份及最终稳定输出。欠容量使用一次原 n-占用格数 randperm 的补点总体及原种子、精确块内补集序号映射；超容量保留已抽取的占用格，不重复抽格；等容量不抽样。先保留原近候选快路径，只有不适用或整体拒绝才进入分块回退，不消费部分候选。超长 run 仍走原完整排序，普通低密度、密集占用、超宽不可编码网格、小扫描、CUDA及 n<=capacity 路径保持。共用物理块的内部位键门槛8192仅重命名，不改取值。无配置、依赖、模型数学或训练/推理语义变更。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。输入版本在分辨率4096、容量8192、可编码但稀疏 rank 的三组人工归一化扫描（270000点/6000格、270336点/8192格、297000点/9000格）均实际调用一次全扫描物理排序，修改后均为0次，原新 indices SHA256 分别一致：`c164b25ee6ed287b958d9ebdcf3d23ff45cac46a36b85528d77903bbd7ca31b1`、`2f48c2e69c16105defad493c3c804108377701f5bf563b862ce59ac179ef9e2c`、`d703e190c079a8de70f5bad656b0c6135b097d1d26d71a250d165a7b70798061`。新增2项功能测试覆盖六个真实尺寸算例：四种占用分布（含高密度直接拒绝、实际候选预算拒绝）、重复记录、非连续输入、mask 排除 NaN、小欠容量实际候选拒绝、超长 run 回退、原抽样次数/总体和全局 RNG 隔离。与禁用稀疏选择的原完整数值排序/全边界参考比较，indices、FP32 points 位模式、mask 一致；成功分块的物理工作集不超过65536点并覆盖全部入选完整记录。新增专项2项通过（2.124s）；全量采样类最终 `python -m unittest -q tests.foundation_data.TestSampling` 78项通过（11.848s），0失败/错误/跳过，退出0。初次回归的旧全扫描位键路径专项目标与新分流冲突，已显式关闭新分流以保留旧路径独立覆盖；其测试编辑中的临时变量错误也已修复，最终回归通过。宿主无关 spreadsheet runtime warmup 警告未影响执行。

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

## EC-296：大规模 CPU 超宽整数网格欠容量的完整 run 分块精确补点

- 输入：v4.1.295 / `c6978c2ed7f805f7b018d9511e28ffd737b92a10`，ZIP SHA256 `69cecc498bf6ba971cc662d5875bf1e3e36bed19d7baafcf9f98e49acdc7311f`；输入工作树干净。
- 输出：v4.1.296 / EC-296；下一次有效生产施工为 EC-297。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 超宽整数网格欠容量的完整 run 分块精确补点。** 依据 DESIGN §2.3、§8.2，接续 EC-295。原超宽不可编码网格在占用格数小于采样容量时，即使所有完整 run 都能装入物理工作块，也再次回退全扫描物理排序。EC-296 扩展 `_cpu_sort_complete_grid_run_blocks`，沿用有效 CPU 点数至少262144且 capacity <= n//4 的准入。欠容量时所有占用 run 已按原三轴整数键排序；每个长度 L 的格在稳定补点总体中恰贡献 L-1 条独立记录。在任一 run 超过65536点的前置拒绝之后，使用原独立种子对 n-占用格数执行一次原 CPU randperm，仅保留并排序实际补点前缀。按完整 run 块的点前缀减格前缀划分全局补点序号，使用共用 `_cpu_complement_positions` 将块内补点序号精确映射到删除各格唯一代表后的物理位置。代表点仍使用原 FP32 中心、近距两字精化及稳定 XYZ/源序；块内代表和补点按物理位置合并写回最终固定容量。不构建完整物理排列或剩余源银行，不删除重复记录，不改变容量、mask、padding、随机总体、种子、网络数学、默认配置或依赖。原 EC-294/295 超容量、等容量及超长 run 回退保持。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。新增2项实际功能专项。在分辨率2**24、容量8192下，实际270239点/8191占用格与306002点/6002占用格人工归一化扫描均不可编码为 int64 rank，原完整数值 XYZ 稳定排序参考与新路径 indices、FP32 points 位模式、mask 完全一致；新路径不调用全扫描物理排序、完整入选源展开或全扫描补点函数，物理块不超过65536点且完整覆盖所有有效源，恰一次原 n-占用格数 randperm，补点无源身份重复，外部 RNG 不变。小规模独立显式补点总体参考覆盖多种 fill 和 seed、单点格、相邻删除位置、恰满/末块、重复点、正负零、存储次正规数、超长 run 在排序及抽点前拒绝。既有拒绝回退与共享补点映射测试通过。直接相关4项通过（0.642s）；最终 `python -m unittest -q tests.foundation_data.TestSampling` 实际76项通过（10.880s），0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告未影响执行。

**剩余边界：** 本轮自主选择超宽整数网格欠容量的完整 run 补点为唯一 EC，沿用原262144点准入、n//4 容量限制、65536点工作块、8192点位键排序门槛；不扩展至超长 run 或其他平台。成功路径仍需全量三轴整数网格、完整整数排列、NumPy 整数排序工作区、原完整 randperm 及 O(capacity) 前缀/输出；仅物理排序、代表及块内补点工作区有界，不声称总内存固定。超长 run 在补点抽取前回退，普通小扫描、可编码网格、CUDA 及 n<=capacity 原路径不变。未测真实工业扫描峰值 RSS、速度、全量 randperm 的资源峰值或回退成本；不将人工宽盒结果外推到默认分辨率或整网。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用与回退分布、多 worker 供数及 P5 统一待验。本轮未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-295 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unencodable_under_capacity_complete_run_fill_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_fill_boundaries_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_exact_complement`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-295：大规模 CPU 超宽整数网格高密度与等容量的完整 run 分块稳定排序

- 输入：v4.1.294 / `f02f33777aa9cd993e9ed9bb45a2f57903cead81`，ZIP SHA256 `1309e1c233b30096f12a322b7ea03c94b5da1cdb0010179d7e1667b886d12b5b`；工作树干净。
- 输出：v4.1.295 / EC-295；下一次有效生产施工为 EC-296。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 超宽整数网格高密度与等容量的完整 run 分块稳定排序。** 依据 DESIGN §2.3、§8.2，接续 EC-294。原超宽不可编码网格在高入选密度或等容量时已完成整数网格排序，却再次回退整扫描物理排序。EC-295 新增 `_cpu_sort_complete_grid_run_blocks`：沿用至少262144个有效 CPU 点且 capacity <= n//4 的宽网格准入，当入选完整记录超过 n//4 且每个入选 run 均不超过65536点时，直接复用稳定整数排列与完整边界。按完整 run 组合最多65536点的物理工作块，连续 run 直接切片、非连续 run 按精确局部偏移展开；每块以紧凑格序号作为主键，按原物理 XYZ 稳定排序，保持重合点首源身份。至少8192点的工作块优先使用原无损位键排序，检测存储次正规数后局部恢复原数值稳定排序。原三轴整数格中心、FP32近距精化及完整候选比较均复用原内核，按原入选格序写回代表源索引。不构造完整入选源银行或全扫描物理排序键；原低密度路径保持，欠容量与超长 run 在任何代表点计算前保留完整回退。不改变抽样种子/随机次数、容量、mask、padding、网络结构、默认配置或依赖。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。真实生产函数在分辨率2**24、容量8192下，对429916点/10000占用格（高密度超容量）与352172点/8192占用格（等容量）两个人工归一化扫描，输入版本各触发一次完整物理排序，新路径均为0次；源索引 SHA256 分别为 `be226c97ef448f3bc3e1eb76e11ee2e9b056c1101991895059b3210e019b839a` 与 `6d446fa8b983b991fad032feaab0389cc53c0ce9dbd2c8c3449aff8f041c9dea`，修改前后完全一致。新增2项功能测试：实际大扫描的竞争/重复记录、非连续存储、mask 排除 NaN、原随机调用及完整块预算；小工作集的跨块/gap、正负零/次正规数数值回退、恰满长 run、末块及超长 run 前置拒绝。与原完整路径的 indices、FP32 points 位模式、mask 比较一致。直接相关4项通过（1.076s），最终 `python -m unittest -q tests.foundation_data.TestSampling` 74项通过（10.114s），0失败/错误/跳过。宿主无关 spreadsheet runtime warmup 警告未影响执行。

**剩余边界：** 本轮自主选择宽网格高密度及等容量的完整 run 工作块排序为唯一 EC，沿用现有65536点代表预算与262144点准入，内部选用8192点的位键排序门槛。仍需全量三轴整数网格、完整整数排列及 NumPy 整数排序工作区，超容量仍按原 randperm；只是将成功路径的物理排序与代表工作区约束到完整 run 块，不代表整个采样固定总内存。欠容量、任一入选超长 run、普通小扫描及 CUDA 等既有路径不改；拒绝可能重复整数/物理排序。未测真实工业扫描性能或峰值 RSS，不将人工宽网格结果外推到默认分辨率或整网。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用/回退分流、多 worker 内存与供数、P5 统一待验。本轮只重跑采样类，未重跑完整 `tests.foundation_data`、全量 `test_core`、整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-294 全部有效待验继续保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unencodable_dense_complete_run_blocks_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_blocks_numeric_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selected_runs_actual_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-294：大规模 CPU 超宽整数网格的按需完整入选 run 排序

- 输入：v4.1.293 / `c038094c26cda7b9cf4f1ff60d29f3486acdcf7c`，ZIP SHA256 `8a865ac4aa2b8581b448ab16ae2b564da822c60c4f82c64309cecb477d4e006d`；工作树干净。
- 输出：v4.1.294 / EC-294；下一次有效生产施工为 EC-295。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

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

## EC-293：大规模 CPU 空间均衡采样的超宽整数网格无损稳定排序

- 输入：v4.1.292 / `93370ce445f1f7705520c25afd3069b28c078481`，ZIP SHA256 `820ae9fe601a9ea7dcd339d3fdf52187da429c3c7c1b402f9d4f671dd424728a`；工作树干净。
- 输出：v4.1.293 / EC-293；下一次有效生产施工为 EC-294。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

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

## EC-292：大规模 CPU 空间采样完整排序回退的有界网格 run 定位

- 输入：v4.1.291 / `61cd3362dca01fcce8d92ed09b14db0d1af9eaa1`，ZIP SHA256 `0249ab80e82e4f08c062fcf46dee785c03ba90ed5be6f86fa3e2676a14ae7a2b`；工作树干净。
- 输出：v4.1.292 / EC-292；下一次有效生产施工为 EC-293。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 空间采样完整排序回退的有界网格 run 定位。** 依据 DESIGN §2.3、§8.2，接续 EC-290/291。密集/稀疏占用优化被拒绝或整数网格盒无法无损编码时，完整稳定 XYZ 排序回退仍调用 `_cpu_sorted_grid_offsets`，把全部占用格起点逐块收集并拼接；超容量时还构造全部后继边界，实际只需少量入选 run。EC-292 将 EC-290 的边界选择提取为共用 `_cpu_sorted_run_selection`，精确接受一维 int64 rank 或原三轴 signed-int64 网格键（逐轴比较，不转换浮点、不作有溢出风险的相减）。对已经完成完整排序、至少262144有效点且 capacity <= n//4 的 CPU 回退，按原65536点块长计数跨块边界，只保留容量以内的起点或每块计数，按相同局部种子、真实占用格数及 randperm 序号定位入选完整 run 的起点和后继。全单点格直接用抽中序号；等/欠容量不抽格，完整代表点计算和稳定剩余总体补点保持原实现。无论 rank 是否可编码，已排序 run 内不删除或重排任何真实源记录，原近距精化、长 run 代表点、失败语义及全局输出顺序保持。原小扫描、高输出比例、CUDA、密集/稀疏准入与其它功能路径保持；稀疏 rank 选择复用同一内核。不新增配置、依赖、网络或训练/推理语义。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用，OMP/MKL/OpenBLAS=2。新增3项真实功能测试：非连续三轴 int64 键/排序排列、int64 两端及相邻宽键、跨块长 run/零边界块、首末边界、等/欠/超容量和原随机次数；真实归一化宽盒 res=2**24、8192容量，300019个独立占用格，单点格与另外70001条重合/同格竞争记录、mask 排除 NaN、非连续输入；默认 res=32、8192容量下267768点偏斜占用真实拒绝、275000点欠容量真实拒绝，以及270336点等容量注入拒绝。与关闭新路径的 EC-291 完整边界基线逐项比较，源 indices、FP32 points 位模式及 mask 完全一致，局部 randperm 次数和总体长度符合原路径，外部 Torch RNG 未变化；旧 EC-290/291 两项实际扫描测试仍明确使用原全边界基线。首次3项专项通过（1.077s）；最终 `python -m unittest -q tests.foundation_data` 执行89项，28.508s，0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告未影响结果。

**剩余边界：** 本轮自主沿用262144点、65536边界块长、capacity <= n//4 的内部低输出比例门槛，保留原全量稳定排列、原网格/可用 rank、代表点计算及原完整 randperm。新路径不再为所有占用格构造起点和后继边界银行；旧起点拼接时块结果和最终数组的逻辑存储合计约16×G字节（G为实际占用格数），新路径的边界工作区随块数、capacity和固定块长增长。这不是整网固定内存证明，块命中多时可能重读全部边界块；未测本轮真实峰值RSS或速度收益，不宣称普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、真实占用与回退分布、极宽合法网格、重复/竞争源记录、多 worker 峰值 RSS/供数、真实默认容量/学习及 P5 集中待验。本轮未重跑全量 test_core、完整整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-291 全部有效目标待验保留。

专项入口：

- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_exact_grid_keys`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_dense_rejection_and_fill`
- `python -m unittest -q tests.foundation_data`（本轮实测通过）
- `python -m unittest -v test_core`（未重跑，统一待验）

## EC-291：大规模 CPU 密集占用网格的有界序号定位与计数银行提前释放

- 输入：v4.1.290 / `dbe664e336b0ff312eb997547cad2364ac3d9a55`，ZIP SHA256 `91b8bdd79f7bd1cccb8482fb774e1ccf4f2b2e59f552961c598aa09472a619a3`；工作树干净。
- 输出：v4.1.291 / EC-291；下一次有效生产施工为 EC-292。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 密集占用网格的有界序号定位与计数银行提前释放。** 依据 DESIGN §2.3、§8.2，接续 EC-278 与 EC-290。旧密集选择器对完整 `bincount` 生成全部非零 rank 的 int64 索引，超容量仅使用少数入选 rank；计数数组仍随几何回放/排序存活。EC-291 新增 `_cpu_dense_occupied_selection`，对于跨度至少262144格且 capacity <= span//4 的密集计数银行，每65536格统计真实非零数，以块计数前缀定位原局部 CPU `randperm` 的同长度、同序号抽样，仅在所需块内展开非零位置；整段全占用时直接使用抽中序号，等/欠容量收集全部实际占用 rank 且不抽格。保留小跨度/高容量原向量化选择，保留原密集跨度上限及稀疏分流、完整代表点准入、近候选、补点、稳定源索引、全部回退与 CUDA 路径。选中完整长度复制后立即释放 int64 计数银行，再建布尔成员表或进行代表点几何重放/排序。不新增配置，不改变正式网络、采样种子、默认容量、训练公式、数据/权重契约和依赖。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。新增2项真实功能测试：非连续计数数组、跨块、空块、末块、非单位计数、全占用/空计数、等/欠/超容量、原 randperm 调用次数和长度；实际409600格密集归一化扫描及含空格、重合源记录、非等距竞争、非连续存储、mask 排除 NaN 的扫描，容量8192、合法分辨率128，与原完整稳定排序的 indices、points 位模式、mask 完全一致，外部 Torch RNG 未变化；弱引用核实计数银行在源记录物化之前已释放。最初两项专项执行2项通过（0.288s）；完善生命周期断言后，`python -m unittest -q tests.foundation_data` 执行86项（24.205s），0失败/错误/跳过，退出0。另对1048576格、912397占用、1089431总记录、8192容量的人工整数计数银行，同进程比较原 `flatnonzero` + 原 randperm 表达式与新真实 helper，选中 rank 完全一致，SHA256 `dd10b9c6d56789a38dedb5b03b7b65c12972f85c6905ba04ab2f91c115ef48ea`；一次对照后交替5次中位0.019523s/0.010236s（不含共同 bincount 及后续几何）。旧全占用 rank 索引为7299176 bytes；新路径使用每块计数前缀、块内非零索引和 O(capacity) 结果/请求，不生成全量占用索引。原 int64 histogram 在复制长度后提前释放（本例逻辑存储8388608 bytes）。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0。

**剩余边界：** 自主选择262144格、65536格块长和 capacity <= span//4 门槛，仅面向大跨度、低输出比例的合法 CPU 密集选择；默认32分辨率的常规归一化扫描保持原单次向量化占用发现，仍受益于计数银行生命周期缩短，但未测其端到端收益。仍需要原全量 rank、输入/网格、密集 bincount、原完整 randperm 及布尔成员表；块命中多时可能重新扫描全部计数银行，不能称固定内存或普遍加速。上述仅为人工计数银行局部比较，未测真实峰值 RSS 和整网供数速度。目标 Windows/Python3.11/PyTorch/NumPy、真实占用分布/密集跨度、线程、多个 worker 峰值 RSS、回放与完整回退及真实供数/P5 集中待验。本轮未重跑 `test_core` 全量、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-290 全部仍有效的目标待验保留。

## EC-290：大规模 CPU 稀疏占用网格的按需完整 run 边界定位

- 输入：v4.1.289 / `650e21f414487f79a052b67a1c1eedf737633a68`，ZIP SHA256 `c8e5c1d9e5e1dad7aa93462c9f35e3ba7230fa1b9664c96c2daa38b7c980f375`；工作树干净。
- 输出：v4.1.290 / EC-290；下一次有效生产施工为 EC-291。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 稀疏占用网格的按需完整 run 边界定位。** 依据 DESIGN §2.3、§8.2，接续 EC-274、EC-277、EC-279 和 EC-287。旧稀疏选择器先构造全部占用格的 int64 起点，分块结果与最终拼接数组同时存活，网格数接近点数时产生不必要的全量边界银行。EC-290 新增 `_cpu_sparse_rank_run_selection`：保留原精确 int64 rank 稳定排列，每65536个潜在边界分块比较（包含块首与前一记录的比较）；计数期间最多保留 capacity 个完整起点，超过容量释放缓存，仅保留每块边界计数。按原局部 CPU generator 对真实占用数执行同长度 randperm，选中序号排序后，使用块计数前缀定位所需起点与后继边界，只重放实际触及的块，跨零计数块及长 run 仍获得完整长度。首边界0及末尾 n 直接处理；全单点格由入选序号直接定位，无须重放。等/欠容量直接使用已收集完整边界，不提前随机抽格；原完整代表准入、精确补点、源身份、随机/完整回退、密集/CUDA 路径及正式网络、默认配置、数据/权重契约均保持不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。新增2项真实功能测试覆盖非连续存储、相邻宽整数键及 int64 最大值、跨块边界、零边界块、首末 run、全单点/长 run、等/欠/超容量、原 randperm 次数及长度、默认8192容量下330017个占用格的330017/400018个有效点（后者另有一条被 mask 排除的 NaN）、重合源记录及近坐标竞争。两组实际采样与原完整排序的 indices/points 位模式/mask 完全一致，外部 Torch RNG 未变化；新增2项先单独通过，强化宽整数键后完整 `python -m unittest -q tests.foundation_data.TestSampling` 执行63项，11.726s，0失败/错误/跳过，退出0。另用2000017条、1800000占用 rank、8192容量的人工整数银行与原 `_cpu_sorted_grid_offsets` + 原序号选段算法同进程比较，旧/新 first+length 的 SHA256 均为 `3afca6372832829302de115a2a355a65d9fd1585b1493d87520cd828285a4eef`；一次对照后交替三次中位0.071106s/0.083958s（不含共同 rank 排序）。旧边界分块结果和拼接输出同时存活的逻辑存储为28800000 bytes；新路径不构造该全占用数银行，边界缓存至多 capacity 个 int64，加每块计数、块大小工作区与 O(capacity) 请求/选段数组。新路径在该算例的局部计时较慢，属于明确的内存/时间折衷，非全链路加速证明。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0。

**剩余边界：** 自主选用原65536代表点块长作为边界块长，沿用原稀疏生产门槛（至少262144条且 capacity <= n//4）；不新增用户配置或容量限制。新实现仍需完整 int64 rank、稳定排列、原 randperm 和输入/网格；边界计数数组随块数增长，不能称全采样固定内存。高占用时可能重放全部边界块，真实时间及峰值 RSS 未测，不宣称所有分布普遍获益。原完整排序回退中的 `_cpu_sorted_grid_offsets` 保持原样。目标 Windows/Python3.11/PyTorch/NumPy、真实占用分布与块命中率、CPU 线程、回退成本、峰值 RSS、多 worker 及真实供数/P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-289 全部有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_rank_run_selection_exact_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_sparse_rank_run_selection_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

## EC-289：大规模 CPU 空间均衡采样的有界无损排序键构建

- 输入：v4.1.288 / `ed154dc5cfcc03cdc93b9fa61fe4f1411ccfe547`，ZIP SHA256 `133227556bf8c7aa7b2b281055356bcd2cab8d52c93ef0ea50c9be51a0efebe7`；工作树干净。
- 输出：v4.1.289 / EC-289；下一次有效生产施工为 EC-290。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 空间均衡采样的有界无损排序键构建。** 依据 DESIGN §2.3、§8.2，接续 EC-270、EC-285 与 EC-288。原 `_cpu_packed_point_order` 虽已使用无损双字/三键排序，但每轴仍按 N 条记录构造 FP32 位编码、中间幅值、符号掩码及转换结果。EC-289 在原262144条生产启用门槛内预分配最终键银行，按65536条记录分块调用原 `_ordered_fp32_word`，逐轴将精确位键直接写入最终 uint64/uint32 切片，末块仅处理实际长度。窄 rank 保留 `(rank,X),(Y,Z)` 双 uint64，宽 rank 保留原 int64 主键、uint64 `(X,Y)` 与 uint32 `Z`；不量化、不截断、不改变全局排序范围。所有块完成后仅执行一次原稳定 `np.lexsort`；任意块任意轴遇存储次正规数立即放弃完整打包结果，回原 Torch 稳定排序，从不发布局部排列。保留原 signed-zero 数值相等、重复记录源序、近候选、随机补点、局部 RNG、mask/padding、CUDA、正式结构/默认容量/配置/训练公式/数据及权重契约、依赖。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。从输入 Git 提取真实旧 `_cpu_packed_point_order`，对同一组2000017点人工归一化点云，分辨率32/8192的实际网格 rank 分别为窄/宽键。旧新完整排序排列 SHA256 分别在各场景完全一致：`f26e7b0399c6b1f13633ecdc4ee1b3e9a66f3a3b6f0a991797db5953aa8512fe`、`54737777e117365e00bd50edd5cda05579be0a5c4f037ecd7cf422ca5211c34f`。在原 lexsort 调用入口用 tracemalloc 记录此前新增分配的峰值（含少量 Python 测量开销，不含原 XYZ/rank、lexsort 内部工作区、进程其他内存），窄键旧/新 44021737/32476393 bytes，宽键 28017035/24476293 bytes；分别减少约26.2%及12.6%。一次预热后同进程交替三次无追踪排序计时中位0.560971s/0.538141s、0.799645s/0.731512s。另两组600017点、默认容量8192的人工欠容量扫描（分辨率32/8192，1728/1601个占用格）真实生产采样均完整调用旧/新排序，indices/points/mask 的拼接字节 SHA256 分别一致为`900821f4b898b2bd8b7a93fc3502060166e717ee8af117802e1c4f0d82f3225b`、`31fc452a18f36ce23a42dd162a01e8a651022df91f42c2a8d9aafb2269d3a66d`，全局 Torch RNG 未变化。新增2项功能测试覆盖窄/宽键、非连续存储偏移、跨块相同键、正负零、正常 FP32 指数端点、int64 端点、末块、任意轴正负次正规数的整体拒绝及原数值回退；两项和两个既有默认容量专项全部通过。完整 `python -m unittest -q tests.foundation_data.TestSampling` 实际61项、7.304s，0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告不影响测试退出0。

**剩余边界：** 本轮自主选择65536条编码块长，沿用原262144条生产启用门槛；它们不是点数/网格/模型容量限制。最终窄键16N bytes、宽键12N bytes（原 rank 单独保留）和全局排序排列/lexsort 内部工作区仍为全长；只有额外坐标位编码工作区有界。新实现预分配最终键银行，晚发次正规数可能已填充此前的键块；拒绝时不执行 lexsort，临时键退出函数释放，但不能保证次正规回退前的实际峰值或耗时优于旧版。人工短计时及 tracemalloc 不等价于真实点云吞吐或峰值 RSS。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、不同布局、真实大扫描完整及紧凑入选排序、回退成本、实际峰值 RSS、多 worker 冷热缓存、端到端供数及 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-288 全部有效待验继续保留。

### 最终直接功能回归

- `tests.foundation_data.TestSampling.test_cpu_bounded_packed_order_complete_keys_and_stability`
- `tests.foundation_data.TestSampling.test_cpu_bounded_packed_order_late_subnormal_rejects_all_keys`
- `tests.foundation_data.TestSampling.test_cpu_packed_large_scan_default_policy`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`

---

## EC-288：大规模 CPU 空间均衡采样的有界整数 rank 构建

- 输入：v4.1.287 / `3c7db07e837ff572aba84701ee5506fa5882c3c9`，ZIP SHA256 `9bb77a233d01c29b02b670a299211dd468074923469a3e7b151435bde81e2715`；工作树干净。
- 输出：v4.1.288 / EC-288；下一次有效生产施工为 EC-289。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 空间均衡采样的有界整数 rank 构建。** 依据 DESIGN §2.3、§8.2，接续 EC-108、EC-272 与 EC-287。旧 `_cpu_grid_rank` 在全局整数包围盒校验后，除最终 N 个 int64 rank 外，逐轴运算还会产生 N 个 int64 坐标差临时数组。EC-288 对至少262144条记录保留原全局上下界及 Python 整数跨度/乘积防溢出判断，预分配连续 rank 输出，按65536条记录分块使用一个可复用 int64 差值工作区，通过 `torch.sub(..., out=...)` 直接写入输出或差值块，原混合基数整数计算就地完成；末块使用真实长度，不复制网格、不逐块重定基准。小输入保留原向量化路径；不可编码盒继续原稳定字典序回退。原 rank 全范围、重复记录稳定次序、密集/稀疏占用、近候选、精确补点、源索引、局部 RNG、mask/padding、CUDA、正式结构/默认容量/配置/训练公式/数据及权重契约/依赖不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA，OMP/MKL/OpenBLAS=2。从输入 Git 提取真实旧函数，与新函数同进程交替运行4000017条、默认分辨率32的人工 int64 网格（一次预热、三次计时），全量 rank SHA256 均为 `dab51cf89f15f7e4f108962f6a0344cd2f9d162ad9e5c95c0cbb02588b31c255`；旧/新 rank 构建中位时间0.06122s/0.04809s。显式 rank 与单轴差值同时存活的逻辑字节数由64000272降至32524424（约减少49.2%，不含原网格、归约内核及分配器，非进程峰值 RSS 实测）。新增2项功能测试覆盖不同块极值、非连续视图与存储偏移、末块、重复键、int64 两端、最大合法 rank、宽基数和溢出回退，以及实际默认容量的密集/宽稀疏采样逐字节、mask/源索引及全局 RNG 对照。完整 `python -m unittest -q tests.foundation_data.TestSampling` 实际执行59项，7.144s，全部通过，0失败/错误/跳过，退出0。宿主无关 spreadsheet runtime warmup 警告不影响测试退出0。

**剩余边界：** 本轮自主选择262144条启用门槛及65536条块长，均是内部优化常量，不限制有效点数或网格范围。最终 N×8 rank 和 N×3 int64 网格仍存在；只将显式坐标差工作区从 N×8 限制为至多512KiB，不宣称整个采样器固定内存或真实供数普遍加速。人工短时计时不代表真实数据库吞吐。目标 Windows/Python3.11/PyTorch/NumPy、不同 CPU 线程/布局及真实扫描分布、峰值 RSS、多 worker 冷热缓存和端到端供数、P5 待统一验证。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-287 全部有效待验保留。

### 最终直接功能回归

- `tests.foundation_data.TestSampling.test_cpu_bounded_rank_build_global_box_and_int64_endpoints`
- `tests.foundation_data.TestSampling.test_cpu_bounded_rank_build_sampling_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`

---

## EC-287：大规模 CPU 空间均衡采样的欠容量精确补点按需排序

- 输入：v4.1.286 / `00e39e6ae71cf8d5b6c171fb4908490805b10449`，ZIP SHA256 `b9634a719a4d992f4513be5cc16156eb09afb3556965be29d599b69fa6d0071a`；工作树干净。
- 输出：v4.1.287 / EC-287；下一次有效生产施工为 EC-288。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 空间均衡采样的欠容量精确补点按需排序。** 依据 DESIGN §2.3、§8.2，接续 EC-273、EC-275–286。EC-286 对占用数少于容量的密集/稀疏网格仍回到完整 XYZ 排序。EC-287 新增 `_cpu_under_capacity_near_fill`：每格 L 条记录扣除唯一代表后恰有 L-1 条稳定剩余记录，与代表在组内的位置无关。先复用完整网格源序重放及原精确近候选准入选取全部真实代表；按原局部 CPU generator 对 n-占用数执行同长度 randperm，使用 L-1 累计边界定位补点所属网格及组内剩余序号。仅对实际需要补点的完整网格分块重放源索引并精确稳定排序，按源索引排除唯一代表（重合点的其它记录保留），映射原随机序号，最后按原全局 rank/XYZ/源序输出。两条密集/稀疏入口共享该内核；稀疏发现排列在重放前释放。全扫描排序拒绝回退、全部补点总体、种子、mask/padding、既有宽/窄排序、CUDA、正式网络、默认容量、配置、训练公式、数据及权重契约、依赖不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。两个400000点、8000占用格、输出8192的人工归一化场景，分辨率32/4096。以输入 Git 的真实旧密集/稀疏选择器与现行生产代码在同进程交替执行（一次预热、三次计时），旧/新 CPU 中位采样时间分别为0.1226s/0.0578s和0.1735s/0.1171s；同场景每次 indices/points/mask 拼接字节 SHA256 完全一致，分别 `114282ff9fb28ec76f147f50314823729063f18b11a69a469f9e5dd4b4d11308`、`2410a7e42e1bebe49ea9801b65f7942b02db8a4e8dec1146e8ff5d732780bcaa`。新增3项功能测试覆盖默认容量、密集/宽稀疏网格、原 randperm 长度及唯一调用、单点格的零剩余区间、多次同格抽样、重复源身份、等距候选、非连续输入、无效 mask、全局 RNG 隔离、过大缺口/偏斜占用/不同近候选过密拒绝。最终实际执行完整 `python -m unittest -q tests.foundation_data.TestSampling`，57项通过、0失败/错误/跳过，8.804s，退出0；此前57项 verbose 同样通过。测试编写阶段曾有续行转义错误及回退测试点云意外走稀疏门槛的断言失败，均修正后重跑通过；未修改生产语义来迎合测试。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0。

**剩余边界：** 本轮自主采用保守准入：有效点至少262144（原流式门槛）、容量不超过 n/4、补点数不超过占用数的1/4，且最大的 fill 个网格长度之和不超过 n/4；完整代表近候选必须在原预算内成功。以上仅是优化开关，不是数据/模型限制。任一条件不满足或近候选拒绝均回原完整排序；拒绝时不提前执行随机补点。仍需全量 XYZ/grid/rank、稀疏 rank 排列发现、原 n-占用数完整 randperm（仅保留其短前缀）、候选及有界补点排序工作区；并非固定内存。人工短时收益不代表真实点云占用分布、拒绝成本、峰值 RSS、真实吞吐。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实欠容量分布、实际触及网格比例、多 worker 冷热缓存、真实端到端供数及 P5 统一待验。未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-286 全部有效待验继续保留。

### 最终直接功能回归

- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_exact_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_fallback`
- `python -m unittest -q tests.foundation_data.TestSampling`（57项，全部通过）

---

## EC-286：大规模 CPU 空间均衡采样的等容量完整网格有界准入

- 输入：v4.1.285 / `e23919c557d187abf11c0c1443ef407115364b8e`，ZIP SHA256 `1fdf97b2f282cb988d65ab6eca701d26c1fdd22790af74fa031cf8360446f3bb`；工作树干净。
- 输出：v4.1.286 / EC-286；下一次有效生产施工为 EC-287。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 空间均衡采样的等容量完整网格有界准入。** 依据 DESIGN §2.3、§8.2，接续 EC-275–285。原密集与稀疏占用发现对占用网格数恰等于输出容量的情况直接返回完整 XYZ 排序；实际上该边界每格恰选一个代表，无随机网格抽取、无随机补点。新增 `_cpu_all_occupied_representatives`，按升序有效源索引分块重放全部网格的完整记录，复用原完整有限距离检查、每格 FP32 全局最小值、保守近候选带、普通/单族/多族精确准入和竞争组补偿距离精化。密集入口释放占用计数表后直接重放，稀疏入口提取准确有序 int64 占用 rank 后释放完整 rank 排列与 run 起点再按原源序重放；不创建全长选中掩码或完整选中源 bank。准入成功按原网格顺序返回真实代表源索引，不调用全扫描 XYZ 排序；未达到原门槛、不同近候选超预算、占用不足需要随机补点时继续原完整排序路径。占用超过容量、EC-285 窄/宽 rank 无损排序、CUDA、mask/padding、真实重复身份、原随机序列、正式结构、容量、配置、训练公式、数据契约、依赖与权重 schema 均不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。输入 EC-285 在两个400000点、恰8192占用格、输出容量8192的人工归一化扫描中各调用一次完整 XYZ 排序、零次近候选准入；EC-286 各零次完整 XYZ 排序、一次准入。分辨率32（密集，最大 rank 8191）和4096（稀疏，最大 rank 20194780213），同进程使用输入 Git 中真实旧选择器和新选择器交替运行（一次预热、三次计时），旧/新 CPU 中位采样时间分别0.1135s/0.0493s、0.1675s/0.1146s；各次 indices/points/mask 拼接字节 SHA256 在同一场景内完全相同，密集 `3125798afb0bfa8335d727a423858dda5a75d7e02b4ffac7f3f320299a5abc4a`，稀疏 `3a03fef23d0c92bb6f30de4edbb4f7b549868a4250de585558281efc277fd37a`。新增3项专项及7项相关既有测试共10项最终全部通过（1.554s，0失败/错误/跳过，退出0）。覆盖真实默认容量、原等距字典序与重复源身份、无 randperm、不同近候选过密完整回退、低于门槛跳过、占用不足原随机补点、宽 rank、非连续输入、mask 与迟发非有限距离。测试编写时一次反斜线转义错误导致测试模块无法解析，修正后最终回归全过；生产代码不受影响。

**剩余边界：** 本轮自主选择仅对占用网格数恰等于容量、有效点规模符合原流式准入门槛时启用，复用原262144条门槛、65536条源块及四分之一候选预算，均非模型或数据容量限制。稀疏发现仍需原全长 rank 排列和占用 run 元数据；两条路径仍持有原 XYZ/grid/rank、候选及精化工作区。准入拒绝可能增加原全排序前的扫描成本；所述人工短计时不代表真实分布、峰值 RSS 或端到端供数吞吐，不宣称普遍加速或整体固定内存。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实等容量占用出现频率、候选分布、拒绝成本、多 worker 冷热缓存、峰值 RSS、默认容量及 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-285 全部有效待验继续保留。

### 最终直接功能回归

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

实际命令为 `python -m unittest -v` 后接上述10个用例。宿主无关 spreadsheet runtime 启动 warmup 警告不影响最终退出0；RGFormer 无此依赖。

---

## EC-285：大规模 CPU 空间均衡采样的宽 int64 网格无损排序

- 输入：v4.1.284 / `549bb985dac17b88dd50fdd1015e74332b47383f`，ZIP SHA256 `dd07dca4a903bd4800981eaa3ee91b9b44fbd8b500881d8ae04eca31b8e73ee4`；工作树干净。
- 输出：v4.1.285 / EC-285；下一次有效生产施工为 EC-286。
- 生产代码：`rgformer/data.py`；功能测试：`tests/foundation_data.py`。

**本轮生产优化：大规模 CPU 空间均衡采样的宽 int64 网格无损排序。** 依据 DESIGN §2.3、§8.2，接续 EC-270 与 EC-284。原 `_cpu_packed_point_order` 仅支持 uint32 rank，合法的宽 int64 混合基数网格即使点数达到262144条启用阈值，也只能回到三次 XYZ 稳定排序和一次 rank 稳定排序。高分辨率稀疏网格、代表点不足需要完整补点或选中完整 run/近候选准入拒绝时，该路径仍可能处理大量记录。EC-285 保留原双 uint64 窄键路径；对宽 rank 使用原始 int64 主键、无损 uint64 (X,Y) 及 uint32 Z 次键，一次稳定 `np.lexsort`，按原 (rank,x,y,z,source position) 排序，不进行浮点 rank 转换、哈希、截断或近似。复用原 `_ordered_fp32_word`，保留两种零符号的数值等价、最早源身份和原始点存储。整个采样器及紧凑入选排序共用此入口；小输入、CUDA、不可编码网格与任一坐标存储次正规数仍回退原比较路径。原 FP32 距离/补偿精化、全量抽样总体、局部 RNG、补点顺序、mask/padding、EC-284 有界准入及所有预算不变。

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。800000条人工归一化点云、1600个占用格、分辨率8192、默认输出容量8192、最大 rank 510992540677；原完整排序补点与新生产排序交替三次，各次 indices/points/mask 拼接字节 SHA256 均为 `95ae2b50a3c56782066acf7a8dc49afb60d433a277f4667d20059fcaeee62644`。原/新中位 CPU 采样耗时0.4792s/0.3241s（同进程用输入包原函数与现行函数替换排序入口，其余生产采样链一致；人工样本、短计时，非真实吞吐）。新增两项专项，扩展原窄/宽边界、紧凑入选 run 和偏斜准入拒绝回退回归；最终直接相关10项 CPU 功能测试全部通过（1.321s，0失败/错误/跳过，退出0）。独立 Python 整数/XYZ 字典序参考覆盖 2**32 边界、2**55 相邻 rank、int64 上界、重复坐标、正负零、正规指数极端和非连续布局；任意轴两符号存储次正规数保持原排序回退。

**剩余边界：** 本轮自主选择自适应三键宽 rank 布局，保持原262144条排序阈值、32位快速路径和全部采样算法不变。新宽键额外显式排序键为每记录12字节（XY 8字节、Z 4字节，另复用原 int64 rank）；仍存在 FP32 字映射临时量、NumPy 排序 scratch、完整排序索引及原几何银行，未实测峰值 RSS，不宣称整体固定内存或普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实宽键分布、近候选回退、峰值 RSS、多 worker 冷热缓存、供数吞吐及 P5 继续集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-284 全部有效待验继续保留。

### 最终直接功能回归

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

施工过程中扩展紧凑入选测试时，一次新增断言失败：原种子抽中的 rank 均未超过 uint32。保留原抽样用例，另选择确实包含宽 rank 的确定性紧凑抽样种子，独立参考与生产结果一致；最终10项全过。未放宽数学比较或生产约束。

---

## EC-284：大规模 CPU 偏斜占用网格的有界近候选优先准入

- 输入：v4.1.283 / `fd4f9b37ce16403a937d9928548b7acafad6c853`，ZIP SHA256 `85920750e9f14ba543674a4713e0e37be00efd84e43ae042d4cad61ce3f50fa9`；工作树干净。
- 输出：v4.1.284 / EC-284；下一次有效生产施工为 EC-285。
- 生产代码：`rgformer/data.py`；新增功能测试：`tests/foundation_data.py`。

### 生产问题与实现

**本轮生产修复：大规模 CPU 偏斜占用网格的有界近候选优先准入。** 依据 DESIGN §2.3、§8.2，接续 EC-275–283。原密集占用入口在入选记录超过全扫描四分之三、稀疏入口超过四分之一时，会在判断近候选工作集之前退回全扫描 XYZ 排序；即使大量入选记录是重复近点或远离网格中心的记录也如此。EC-284 将这两个比例限制保留为完整入选源 bank/排序的资源门槛，而非有界近候选重放的拒绝条件。共享 `_cpu_near_admission_eligible` 复用原启用阈值和四分之一候选预算。偏斜但满足原流式启用条件时，仍先遍历完整入选记录检查有限距离与求各格全局最小值，再走原近候选、单族及多族精确恢复；成功后复用唯一候选直出和竞争组精化，避免全扫描 XYZ 排序及完整入选源 bank。不满足门槛或真实不同候选超预算时，继续原全扫描稳定排序，不建立第二套大规模完整入选银行。原局部 RNG、完整网格总体、真实源身份、等距稳定顺序、原 FP32 准入与补偿距离、随机补点、mask/padding、CUDA 路径不变。

### 实际功能证据

**实测：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA，OMP/MKL/OpenBLAS=2。输入 EC-283 在两个各409999点、10000格、默认输出容量8192的偏斜人工扫描中均执行一次全扫描排序、零次近候选准入。最终回归使用同规模巨格400000点（两种等距近坐标族各160000条、远坐标族80000条）和9999个单点格，分辨率32（密集）及4096（宽 int64 稀疏），各完整入选408191条。原近候选普通与廉价单族恢复均溢出后，多族精确恢复仅保留8193条候选；与禁用准入的原完整排序路径比较 indices、points 位模式、mask 完全一致，验证等距字典序和最早源身份，不调用全扫描排序或完整入选源 bank。另以48个不同等距近坐标验证预算拒绝、原全排序回退、低于门槛跳过、宽 rank、非连续布局、mask 隔离及 RNG。最终10项直接相关 CPU 功能测试全部通过（2.145s，0失败/错误/跳过，退出0）。

初次输入版复现的巨格两近族各20%、远族60%；最终测试强化为两近族各40%、远族20%，确保触发精确多族恢复。实际回归命令为 `python -m unittest -v` 后接以下10个用例；unittest 用时2.145s、进程用时8.103s、退出0。宿主 spreadsheet runtime 的无关启动 warmup 警告不属于 RGFormer 依赖，未影响实际测试退出码。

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

### 保持的功能契约与待验

**剩余边界：** 本轮自主选择仅将偏斜占用比例门槛延后至原有界准入判定之后；262144条启用阈值、65536条块、四分之一候选预算、原密集/稀疏完整 bank 比例及所有数值算法不变。准入失败会在原全扫描排序之前增加有限的多次扫描与候选处理成本；完整 XYZ/grid/rank、稀疏稳定 rank 排列、占用表、原候选与合并工作区仍存在。上述人工场景仅证明工作集记录数及正确性，不是峰值 RSS 或吞吐实测，也不保证普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、实际偏斜/重复/候选密度、额外重放与回退成本、多 worker 冷热缓存、默认容量资源及真实 P5 集中待验。本轮未重跑完整 `tests.foundation_data`、`test_core`、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据库学习；EC-01 至 EC-283 全部有效待验继续保留。

## EC-283：大规模 CPU 空间均衡采样分级候选库的精确区间查询裁剪

- 输入：v4.1.282 / `bbb76201b2ac125a7d7d8e26917c35bc7cf605ca`，ZIP SHA256 `d1da4ca21c41275b7870382d40cf6ccee72feb147f62bf663d26ab396559cfec`；输入仓库工作树干净。
- 输出：v4.1.283 / EC-283；下一次有效生产施工为 EC-284。
- 生产代码：`rgformer/data.py`；新增专项：`tests/foundation_data.py`。

### 发现的生产资源问题及实现

依据 DESIGN §2.3、§8.2 及 EC-282 确定的分级互斥有序键 run。之前每次新准入批次按稳定结构化 `(selected_grid_ordinal, xword, yword, zword)` 排序/去重后，都会逐 tier 对整批键执行 `np.searchsorted(prior, keys)`，即使该层所有旧键的范围与新块完全分离。稀疏 rank 按组重放、跨块少量新键持续进入时，可能对不相干的旧 run 重复创建批量查询/成员掩码；不改变最终结果，却增加数据路径工作量。

现在每层先用旧 run 的有序首末精确键，在新 batch 上各定位一次左右包含边界。空区间直接跳过，非空只查询交叠的 `keys[left:right]`；只对确实已存在的完整高/低键删除本轮副本，区间外原样保留。完全被旧 run 覆盖时复用局部掩码，不额外展开全长布尔银行。分级规模合并、每个完整浮点数键及网格序号、原源索引的保留顺序、跨级查重及总候选预算均不变；不存在近似过滤或根据范围直接认定“相等”。下游按组计数、竞争者 FP32 补偿距离及原完整路径保持不变。

### 可执行证据

- 环境 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用；OMP/MKL/OpenBLAS=2。
- 新增独立 Python 数值元组字典参考：从高网格持续插入、返回低/中间网格、同网格新坐标与完整副本、正负零、不同块长；在源序及按 rank 稳定顺序分别比较首源索引、逐格计数、恰好预算通过与少1预算完整回退。
- 直接相关10项：`python -m unittest -v` 指定用例，实际10通过、0失败、0错误、0跳过，unittest报告1.897s（进程总耗时8.288s）。
- 完整数据模块：`python -m unittest -q tests.foundation_data` 实际68通过、0失败、0错误、0跳过，unittest报告24.942s，退出0；未修改原有断言。
- EC-282 原函数与本轮函数在两种400网格、每格两族、正常与 rank 连续源流对比：源索引及组计数逐项一致。350组外加此前70组小型输入，按强制不同优化路线与原完整排序比较，真实结果未发现偏差。这些是差分覆盖，不声称穷尽浮点/硬件情况。
- 对1200网格×30条/格、64条/块的人工 rank 连续流，记录所有 `np.searchsorted` 的结构化向量实参长度累计（包括同级 run 合并调用）：旧函数25594、新函数11376；标量键边界搜索旧0、新4982。该指标只是指定构造流在当前 NumPy 上的入参元素数量统计，不能当成运行时间、峰值内存、分配数、真实吞吐或目标 GPU 结果。
- 当前宿主无关 spreadsheet runtime warmup 报错打印在 unittest 启动的 stderr，RGFormer 不依赖该运行时，两个测试进程返回码均为0。

### 保持的功能契约及待验

分层 run 在按网格连续排列的流上预计更常遇到完全分离区间；高度交错的流则可能增加边界定位开销，没有普遍加速承诺。没有改变 `_CPU_SELECTED_NEAR_MIN_POINTS=262144`、`_CPU_SELECTED_NEAR_BLOCK_POINTS=65536`、总候选四分之一预算和全量回退条件；原完整非有限距离验证、最小值/准入带、次正规保守处理、源身份和 RNG 全部保留。原 GPU 路径、模型结构、训练/监督、评分、容量、正式 YAML、两份规范和数据/权重 schema 均未改动。

目标 Windows/Python 3.11/PyTorch/NumPy、FTZ/DAZ、真实空间分布下交叠率与查询/合并成本、峰值 RSS、多 worker 供数、默认容量及完整 P5 需后续统一验收。本轮未重跑全量 `test_core`、真实 CLI 整网训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实学习。EC-01 至 EC-282 仍有效的待验事项及历史证据全部保留；执行入口见本轮测试及 DEFERRED_VALIDATION.md。

## EC-282：大规模 CPU 空间均衡采样多族近点的分级精确候选库

- 输入：v4.1.281 / `68a6b25a4432d857f5006b439b4432b0bdf3d37f`，ZIP SHA256 `ec1c1148f49cdf84221c16e5876c6d77d06ff16aca91d426410700234ae4f5f2`。
- 输出：v4.1.282 / EC-282；下一次有效施工为 EC-283。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-281。旧 `_cpu_distinct_near_candidates` 每次发现新坐标都将整个已排序候选库复制到新数组，分块持续发现少量新键时累积搬运量可能随块数和候选数乘积增长。EC-282 改用按 floor(log2(记录数)) 分级的互斥有序键 run，保留原网格序号与三个无损 FP32 顺序字、块内稳定去重、正负零等值及次正规保守回退；新块逐级精确查询全部已有 run，只有真正不同坐标计入原全局四分之一预算。新增 `_cpu_merge_disjoint_near_runs`，仅合并同规模级别且已证实无交集的有序 run，合并后提升一级，使各键的跨级搬运次数至多随候选规模对数增长，不再随每次小批新键复制全部历史候选。最终直接汇总各级真实组计数和源索引并恢复原源序，无需重新合并全局键库；保留最早源身份、所有不同坐标、完整有限距离检查、每格全局 FP32 最小值及原准入带、全局两字距离精化、超预算完整回退。密集、稀疏、紧凑源入口共用原调用链。原 RNG、完整抽样总体、随机补点、mask/padding、CUDA 路径、模型结构与容量、正式配置、训练公式、数据/权重 schema、依赖和正式规范不变。

### 实际功能验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用，OMP/MKL/OpenBLAS=2。对实际准入函数使用128块、每块6条记录、两组共256个不同坐标的人工流，EC-281 与 EC-282 返回的全部候选源索引和组计数 [128,128] 完全一致。通过仅记录结构化 high/low 键 np.empty 显式分配大小，累计键槽由17280降至2560（最大单次分配均为256）；这不包含所有隐式 NumPy 临时数组，且不是峰值 RSS、耗时或真实训练吞吐测量。新增独立数值元组参考测试，覆盖不等长块、跨级重复、跨组同坐标、正负零、密集源序与稀疏 rank 源序、精确预算及少1预算完整回退。直接相关9项 CPU 功能测试通过（1.778s，0失败/错误/跳过，退出0），包括 EC-281 两个160万点默认容量场景、近距反序、首源身份、次正规回退、密集与宽 rank 稀疏抽样、原 RNG、真正不同坐标过密及晚发非有限检查。保留原测试断言，未修改原 fixture。宿主无关 spreadsheet runtime warmup 警告不影响 unittest 退出0，工程不依赖该运行时。

### 已知边界与集中验证

本轮自主选择二进制规模分级、按大级到小级查询、同级合并和直接计数汇总；原262144条启用阈值、65536条块与四分之一预算均不变，仍仅在普通准入和单族恢复失败时进入多族恢复。逻辑候选数严格受原预算约束；真实工作区仍包括各级键/源银行、合并输入/输出、块内排序/查询 scratch、原始 XYZ/grid/rank、稀疏排列和占用信息。每块可能需要多次结构化键二分，重复族集中或分布特殊时可能增加查询成本；不声称整个采样器固定内存、峰值 RSS 降低、普遍提速或全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实重复族/不同近候选分布、查询与合并开销、回退成本、峰值 RSS、多 worker 冷热缓存、供数吞吐、默认容量及端到端 P5 继续集中待验。本轮按用户要求仅执行直接相关功能回归，未重跑全量 tests.foundation_data、test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-281 全部有效待验及历史证据保留。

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

## EC-281：大规模 CPU 空间均衡采样的多族重复近点有界精确准入恢复

- 输入：v4.1.280 / `b3ff9f4d14ba8598adbce0c993aa326204a68555`，ZIP SHA256 `d0fb57116658379b864607202eda7ad41fdf533df44898bd167d8f7e8e36d389`。
- 输出：v4.1.281 / EC-281；下一次有效施工为 EC-282。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-275–280。EC-280 仅消除每格最早入带坐标的一族副本，多族密集重复仍可耗尽准入预算并恢复完整源 bank。EC-281 保留原完整有限距离检查、每格全局 FP32 最小值、原保守近候选带、普通准入及廉价单族恢复；仅当两种准入均溢出时，释放部分候选 bank，额外重放完整选中源块。`rgformer/data.py` 新增 `_cpu_distinct_near_candidates`，以准确的选中网格序号（不截断原宽 int64 rank）及三个无损 FP32 顺序字组成两个 uint64 键，复用既有正负零等值规则；分块稳定去重，使用有序键查询与合并维护跨块唯一候选 bank，只为新坐标占用预算，保留每个坐标族最早的真实源索引。候选数仍受原四分之一预算约束，返回组内稳定源序及真实组计数，复用 EC-276 唯一代表/竞争组处理及全局两字距离精化。所有不同坐标保留，不按近似坐标或距离相等合并；源点和随机补点总体不去重。遇次正规坐标（CPU FTZ/DAZ 语义可能不同）、选中序号不可无损打包或不同坐标本身过密时保留原完整回退，不返回截断候选。密集、稀疏和紧凑源 bank 共用该实现；原 RNG、稳定源身份、mask/padding、CUDA 路径、模型结构、正式配置、训练公式、数据和权重 schema 及依赖不变。

### 实际功能验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。修复前以实际准入函数复现192条、48条预算、3个不同近坐标的输入，EC-280 准入失败；修复后准入索引 `[0,1,160]`、组计数 `[2,1]`。新增2项功能测试，三处原过密回退 fixture 调整为每格7条中含2个不同坐标（真正超过四分之一预算），不取消完整回退验证。直接相关7项全部通过（2.640s）；`python -m unittest -v tests.foundation_data` 实际66项全部通过（29.866s，0失败/错误/跳过，退出0，OMP/MKL/OpenBLAS=2）。完整模块启动后强化新增测试的次正规位写入及稀疏 rank>2^32 场景，最终版本新增2项实际再跑均通过（1.798s）；生产代码不变。两种160万点人工扫描（40000格×40条、每格两族各20条、原始源序打散，resolution=64/4096，默认容量8192）各选中327680条完整记录，最终仅保留16384条不同坐标候选；与禁用准入的保留全排序路径比较 indices/points 位模式/mask 完全一致，未调用完整源 bank 构造。同时覆盖近距反序、不同坐标真等距、正负零、跨块稳定首源、次正规保守回退、真实不同坐标过密回退、晚发非有限隔离及 RNG。该候选规模是人工输入的实际记录数，不是峰值 RSS 或性能实测。宿主无关 spreadsheet runtime warmup 警告不影响实际 unittest 退出0，工程不依赖该运行时。

### 已知边界与集中验证

本轮自主选择只在原普通准入及单族恢复均溢出时增加多族恢复；原262144条启用阈值、65536条块及四分之一预算不变，均非模型容量限制。有序键 bank 与源索引按不同候选数增长，合并时可能同时持有旧/新 bank 和分块 scratch；完整 XYZ/grid/rank、稀疏 rank 排列、占用表等仍存在。多次重放、分块排序、结构化键二分与合并可能增加真实不同近点密集、次正规或低重复场景的代价；不宣称普遍加速、固定内存或全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、CPU FTZ/DAZ、真实重复族/近候选分布、实际重放与回退成本、峰值 RSS、多 worker 冷热缓存、供数吞吐、默认容量与端到端 P5 集中待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-280 全部原有效待验及历史证据保留。

- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_exact_source_identity`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

## EC-280：大规模 CPU 空间均衡采样的重复近点有界准入恢复

- 输入：v4.1.279 / `20b504beecb0f108947bb961979c6ddca1c8486a`，ZIP SHA256 `5739eca966c1a57a6c41b60f4b390ea907138e8f2de3e7e55165f13ddddc7034`。
- 输出：v4.1.280 / EC-280；下一次有效施工为 EC-281。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-275–279，解决大量完全重复近点导致原候选预算耗尽、恢复完整源 bank 并进行全量稳定排序的问题。`rgformer/data.py` 在共享 `_cpu_selected_near_from_blocks` 中保留原完整第一遍有限距离检查、每格全局 FP32 最小值及保守近候选准入带。普通准入成功时仍保留全部原候选；仅当原四分之一预算溢出时释放未完成的候选 bank，额外重放完整选中源块，每格以 int64 保存最早入带源索引，根据各生产者组内源序单调的契约稳定保留该记录，使用原数值 XYZ 相等规则（包括正负零）去掉它的后续同坐标副本。所有不同坐标、其它坐标的重复记录及其稳定源序均保留；不是按距离相等去重，也不作近似坐标合并。同坐标副本不改变原全局精化尺度、两字距离键或稳定首个源身份；候选重新满足原预算时走 EC-276 唯一代表/竞争组路径，无需完整选中源 bank。若仍过密，保持原完整恢复与排序；有限距离异常在任何候选预算决定前检查。密集源重放、稀疏 run 重放及紧凑源 bank 入口共用实现。保持原完整随机网格总体、局部 randperm、真实源索引、不同坐标精化、随机补点、mask/padding、CUDA 路径、正式配置、模型结构与容量、训练公式、依赖、数据和权重 schema 不变。

### 实际功能验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增2项实际功能测试，更新既有过密回退 fixture（使用不同的等距坐标族，压缩后仍过密）及晚发非有限隔离测试；直接相关7项全部通过（0.834s）。`python -m unittest -v tests.foundation_data` 实际64项全部通过（23.719s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。直接功能覆盖跨块源序、首个近点并非精化赢家、FP32 近距反序、不同坐标真等距、正负零、重复身份、密集与宽 int64 稀疏 rank、同种子 RNG 隔离、候选过密完整回退、未选中异常隔离和选中晚发非有限。两种实际160万点人工扫描（40000格×40条，resolution=64/4096，默认输出容量8192，每格一个重复坐标族、隔格含一个后段等距竞争者，seed=28001/28002）各选中327680条完整记录。与禁用准入的保留全排序生产路径比较 indices/points 位模式/mask 完全一致；新准入实际最多保留16384条候选（每格1或2条），且不调用完整密集/稀疏源 bank 构造函数。这是人工语料的实际代码工作集上界，不是实测峰值 RSS 或速度收益。宿主无关 spreadsheet runtime startup/warmup 警告不影响实际 unittest 退出0，工程不依赖该运行时。

### 已知边界与集中验证

本轮自主选择仅在原候选预算溢出时追加一次可中止的源块重放、每格只消除最早入带坐标的一族重复记录；继续使用原262144条启用阈值、65536条块和四分之一候选预算，均为内部资源策略而非模型或数据容量限制。若最早坐标稀有、其它重复族密集或不同坐标真实竞争过多，额外重放可能仍失败并增加开销；没有按哈希全局去重，也不声称普遍加速、整个采样器固定内存或全域正确舍入。完整 XYZ/grid/rank、稀疏 rank 排列、占用元数据、每格首源索引、候选及必要后续工作区仍存在。目标 Windows/Python3.11/PyTorch/NumPy、CPU FTZ/次正规数、真实重复族及近候选分布、重放/回退成本、峰值 RSS、多 worker 冷热缓存、供数吞吐、默认容量与端到端 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-279 全部原有效待验及历史证据保留。

- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_preserves_competitors`
- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_streaming_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

目标设备集中比较原全排序与重复近点恢复的源身份、不同坐标竞争及两字精化、正负零/次正规、完整有限性、真实重复族分布和重放/回退成本；记录峰值 RSS、多 worker 供数和端到端 P5。无需用户本轮分散验证。

## EC-279：大规模 CPU 稀疏占用网格的流式完整点段准入

- 输入：v4.1.278 / `18f8a2f7e68b74c9c4cb4363255b8673b380363b`，ZIP SHA256 `4e4dc8204ddf3776808af44843a502a3c2cf606b87a1b4fb4a09b9f0c7ef0143`。
- 输出：v4.1.279 / EC-279；下一次有效施工为 EC-280。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-274–278，解决稀疏占用预选在完整全局距离准入前仍分配全部入选源索引 bank 的问题。`rgformer/data.py` 抽出 `_cpu_sparse_run_selections`，按紧凑记录序号及非递减 run 偏移分块生成连续切片或局部 int64 索引；新增 `_cpu_sparse_selected_blocks` 可重放每个完整选中 run，包括长 run 的跨块记录、相邻/间隔 run、最后一条记录和所有重复身份。入选记录不少于262144时，直接将稳定 rank 排列上的65536记录块送入 EC-278 共享 `_cpu_selected_near_from_blocks`，先遍历全部入选记录检查有限距离并求每格 FP32 全局最小值，再按原保守准入带保留完整近候选。成功时释放原 rank 排列与 run 起点，直接沿 EC-276 唯一代表回填和竞争组稳定 XYZ/源序精化，不构造完整入选源 bank。若准入门槛未满足或候选过密，则按 EC-277 原紧凑展开恢复完整点段，直接走完整选中排序，不重复准入；大工作集展开继续使用连续段直拷贝及 index_select(out=...) 直写最终 bank，不增加额外整组 gather。小工作集、全部入选单点、密集占用、原完整排序回退、随机补点、mask/padding、CUDA 路径不变。保持原局部 randperm、完整随机网格总体、精确 rank/XYZ/source 稳定顺序、FP32 距离精化及真实源身份；正式网络结构、容量、配置、训练公式、数据契约、依赖与权重 schema 不变。

### 实际功能验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU 环境。新增2项实际功能测试、扩展2项 EC-277 既有测试；直接专项5项全部通过（1.631s），`python -m unittest -v tests.foundation_data` 实际62项全部通过（30.524s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖相邻/间隔 run、块内及跨块长 run、最后记录、可重复遍历、宽 int64 rank、FP32 近距反序、重复身份、显式 mask 隔离 NaN、非连续 XYZ、后段选中记录非有限异常、未选中记录隔离、过密/门槛/单点路径及全局 RNG 隔离。实际160万点、40000个占用网格、resolution=4096、默认输出容量8192的人工稀疏扫描，选中327680条完整记录；原向量化展开、EC-277 有界完整展开和 EC-279 流式路径的 indices/points 位模式/mask 完全一致。流式成功路径不调用完整源 bank 展开函数，避免构造该算例的2.5 MiB完整源索引 bank；这是明确的代码分配量，不是实际峰值 RSS 降幅。

默认容量人工 fixture 沿用 EC-277：40000个格各40条记录，resolution=4096，局部 generator seed=27704，采样 seed=27705；每格首两条重复，原输入顺序随机打乱。测试保留原两种展开策略为对照，并以独立小规模网格分组参考核对真实代表点。宿主无关 spreadsheet runtime startup/warmup 警告不影响实际 unittest 退出0，工程不依赖该运行时。

### 已知边界与集中验证

本轮自主采用262144条完整入选记录启用阈值和65536条准入记录块，复用 EC-275/277/278 的既有资源策略，均不是模型、网格或输入容量限制。原全长稳定 rank 排列、XYZ/grid/rank、占用 run 元数据、randperm、近候选索引及竞争精化工作区仍存在。相较先完整展开的旧入口，成功路径避免完整入选源 bank，但原 rank 排列须保留到两遍距离扫描结束；跨间隙索引可能重复生成，候选过密则另需恢复全部点段。未测峰值 RSS、耗时及实际吞吐，不能声称整个采样器固定内存、总 RSS 下降或普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、CPU FTZ、真实稀疏占用与长 run/重复率/候选密度、阈值上下及回退比例、默认容量、多 worker 冷热缓存、峰值 RSS、数据等待及端到端 P5 集中待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-278 全部原有效待验及历史证据保留。

- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_block_boundaries`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_real_sampling`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

目标设备集中核对实际稀疏长 run 的分块重放、连续切片与跨间隙精确索引、宽 rank 与原源身份、有限距离先于准入预算拒绝、近距反序和重复身份、全部单点与过密完整回退、相同种子输出及原 RNG 隔离；按真实分布记录排序及重放成本、实际峰值 RSS、多 worker 供数及端到端耗时。无需本轮用户分散验证。

## EC-278：大规模 CPU 密集占用网格的流式完整源记录准入

- 输入：v4.1.277 / `e3a56be0a2ef0cd961739b98c0d4580549a1a5b4`，ZIP SHA256 `6414c4a30557dfd59fc81b2f72bb495b72be9bdc31f9f0c4f06ca8ea7bcdf547`。
- 输出：v4.1.278 / EC-278；下一次有效施工为 EC-279。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-275–277，解决密集占用预选在近候选压缩前仍由 `np.flatnonzero(keep[rank_np])` 生成整幅扫描的布尔掩码及全部入选源索引 bank 的问题。`rgformer/data.py` 将既有完整最小距离/近候选准入拆为可重放源块驱动的共享实现 `_cpu_selected_near_from_blocks`；原紧凑 bank 入口仍使用同一实现。密集占用路径在有效输入达到262144条时，按65536条原源记录分块查表、发现入选索引并保留源顺序，第一遍检查每个入选点的有限距离及全局每格最小值，第二遍按原保守 FP32 准入带收集全部近候选，包含所有重复身份；预算成功时只保留近候选并沿用 EC-276 的唯一代表与竞争组精化，不建立完整入选源 bank。准入过密、未达到原准入门槛或全部选中单点时按需重放生成完整源 bank，不截断记录、不重复准入，不改变单点快捷路径。保留原网格抽签 randperm、容量、rank/XYZ/source 稳定顺序、FP32 补偿精化、mask/padding、占用不足或过密的全排序回退、EC-277 稀疏段展开及 CUDA 路径。正式网络结构、配置、训练公式、数据契约、依赖与权重 schema 不变。

### 实际功能验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增4项实际功能专项全部通过（0.305s）；`python -m unittest -v tests.foundation_data` 实际60项全部通过（20.994s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖可重复源块扫描、空块、非连续 rank 视图、块末记录、FP32 近距反序、几何并列与重复身份、显式 mask 隔离 NaN、非连续 XYZ、完整有限性检查及晚发错误、准入过密完整回退、门槛及单点回退、全局 RNG 隔离。实际默认容量8192、resolution=32、120万点人工扫描包含27000个占用网格，选中362969条完整记录进入新流式准入；禁用新入口的 EC-277 向量化源发现路径与新路径的 indices/points 位模式/mask 完全一致，且新路径不调用完整源 bank 生成函数。该输入原整幅选择掩码约1.144 MiB、完整源 bank 约2.769 MiB，新成功路径不建立这两个全量数组；单次原源记录块上限65536，仍存在近候选索引及其他工作区。此为代码工作集量级，并非实测 RSS 或吞吐。

默认容量人工 fixture：120万点，`(torch.rand((1200000,3), generator=seed27803)-.5)*1.8`，每31条将下一条替换为同源重复记录，采样 seed=27804。保留原向量化入口并提高新阈值作为直接对照，另有独立小规模代表点参考。新增测试初次写入时出现双反斜杠行延续符语法错误，已修正并重跑；宿主无关 spreadsheet runtime warmup 警告不影响实际 unittest 退出0，工程不依赖该运行时。

### 已知边界与集中验证

本轮自主选用262144条有效输入的启用阈值，复用65536条原源扫描块；均为内部资源策略，不是模型或输入容量限制。准入成功会重复遍历 rank 和查询密集占用表；准入拒绝最多再扫描一次以重建完整源 bank，对低入选比例、近候选密集分布可能增加开销。原 XYZ/grid/rank、密集计数/占用及查找表、randperm、准入候选列表及后续竞争精化工作区仍存在；不宣称整个采样器固定内存、峰值 RSS 下降或普遍加速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ、真实输入占用与密度分布、多 worker 冷热缓存、峰值 RSS、数据等待、默认容量及 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-277 全部原有效待验及历史证据保留。

- `tests.foundation_data.TestSampling.test_cpu_dense_selected_source_block_replay`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_default_capacity`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对分块源身份、完整准入与过密回退、近距反序、重复记录、原随机序列、阈值边界，按真实输入记录重复扫描成本、峰值 RSS、实际耗时、worker 供数及端到端 P5。无需本轮分散验证。

## EC-277：大规模 CPU 稀疏已选网格的有界完整点段展开

- 输入：v4.1.276 / `175230c8ba451ce2347220dabaa989bd8a21570e`，ZIP SHA256 `31d0a02cceeb243b52d1119a1dc87f890a0e4038a4d89d2b7f3b341ba78a145d`。
- 输出：v4.1.277 / EC-277；下一次有效施工为 EC-278。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-274–276，解决稀疏占用预选已成功但展开完整入选网格时同时分配全入选记录规模的 group bank、order-index bank、源索引 bank 及临时索引的问题。`rgformer/data.py` 新增 `_cpu_expand_selected_runs`，在入选记录不少于262144时由正长度 run 的 int64 前缀和构造非递减偏移，按65536条紧凑记录分块定位相交 run，相邻 run 或块内单 run 直接连续复制稳定 rank 排列，跨间隙时仅展开该块裁剪后的局部索引并直接写入最终紧凑源索引 bank；超长单 run 可以跨块，不截断、不重复、不漏记录。小工作集保留原向量化展开，全部入选单点、占用不足、过密入选及不可编码 rank 的原回退不变。保持完整候选网格总体、原 randperm、rank 内稳定源身份、全部重复记录、网格顺序、EC-275/276 近候选准入及竞争精化、随机补点、mask/padding 与 CUDA 路径。正式网络结构、容量、配置、训练公式、数据契约、依赖与权重 schema 不变。

### 实际功能验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项专项全部通过（1.138s）；`python -m unittest -v tests.foundation_data` 实际56项全部通过（22.012s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖相邻/有间隙 run、块首尾位于同一或不同 run、超长 run、最后一条记录、启用阈值、独立稳定切片拼接参考、宽 int64 rank、显式 mask 隔离 NaN、非连续布局、重复/同距点源身份、近候选启用和关闭及全局 RNG 隔离。实际160万点、40000个占用网格、每格40条、resolution=4096、capacity=8192 的稀疏采样，327680条完整入选记录进入生产有界展开；与保留的原向量化展开分支比较 indices/points 位模式/mask 完全一致。该规模原 groups 与 indices 各为327680个 int64（各2.5 MiB），新路径不分配这两个全量工作 bank；有间隙块的 indices 最多65536条（0.5 MiB），另外有块内 arange/repeat_interleave 工作区及 O(入选网格数) 元数据。此为代码工作集量级，不是实测 RSS 或吞吐。

真实默认容量人工 fixture：40000个网格键 `(i//200-100, (i%200)*19-1900, (i*43%4000)-2000)`；中心按原公式构造，40条/格，在格内加入固定随机偏移、每格重复第一条记录一次，然后固定种子打乱。输入 seed=27704，采样 seed=27705。旧向量化分支通过提高启用阈值保留并直接对照，不是另写替代采样器。新增测试写入时曾出现行延续符语法错误，已修正后运行；宿主无关 spreadsheet runtime warmup 警告未影响 unittest，工程不依赖该运行时。

### 已知边界与集中验证

本轮自主采用262144条入选记录启用阈值和65536条展开块，均为内部资源策略而非点数、网格或模型容量限制。原稳定 rank 排列、全部 grid/rank/XYZ、完整紧凑入选源索引、run 元数据、randperm 及后续代表点工作区仍存在；没有测量峰值 RSS 或耗时，分块定位及多次 gather 可能增加开销，不宣称整个采样器固定内存、总内存下降或全分布提速。目标 Windows/Python3.11/PyTorch/NumPy、FTZ、真实稀疏扫描的占用/偏斜分布、长 run、阈值上下、资源及多 worker 冷热缓存、数据等待与端到端 P5 集中待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-276 全部原有效待验及历史证据保留。

- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_block_boundaries`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_real_sampling`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_default_capacity`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对跨块完整 run 拼接、长 run 与连续段直拷贝、稀疏宽 rank、随机及源身份、阈值边界、完整候选与原回退；按真实输入记录展开工作集、峰值 RSS、实际耗时、worker 供数及端到端耗时。不要求用户本轮分散验证。

## EC-276：大规模 CPU 已选网格近候选的唯一代表直出与竞争组隔离

- 输入：v4.1.275 / `0eb0aa7ec399f98be4196e3d4b751f16b19e8775`，ZIP SHA256 `30b13aca3c9c962894c39ce5af11446896cfb08cf728070ffce14bede2a7b75e`。
- 输出：v4.1.276 / EC-276；下一次有效施工为 EC-277。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-275，解决完整选中网格经过有界全局近候选筛选后，已唯一确定代表点的网格仍参与稳定 XYZ 排序、距离重算及候选精化的资源冗余。`rgformer/data.py` 保留原两遍完整 run 最小值、有限距离检查、近候选准入带和四分之一候选预算。仅当成功取得全部近候选且其中唯一候选记录不少于已准入记录数四分之一时，通过精确 int64 rank 的 searchsorted 将唯一候选直接写入原升序网格槽位；全部唯一时不执行任何 XYZ 排序或代表点距离重算。其余竞争网格保留全部准入记录及组内稳定源顺序，单独调用抽出的原稳定 rank/XYZ 排序与代表点内核，按原网格槽位回填；若原准入工作集已选择有界代表点路径，分离竞争组后仍保持有界路径。唯一候选稀少、无唯一候选、预筛失败、原始单点网格快捷路径及其它采样分支均保留原行为。不以近候选数量代替完整网格最小值，不提前去重，不变更精确并列、两字距离比较、非有限检查、完整随机抽样总体、randperm、源索引、最终顺序、mask/padding、随机补点及 CUDA 路径。正式网络结构、容量、配置、训练公式、数据契约、依赖和权重 schema 不变。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增2项专项并更新原默认容量回归的排序工作量断言；最终5项直接相关专项全部通过（0.439s）。`python -m unittest -v tests.foundation_data` 实际53项全部通过（17.536s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖宽 rank、密集和稀疏占用、全唯一无需排序/精化、混合竞争组及有界巨格路径、真实 FP32 距离反序、精确距离并列、正负零、重复点、稳定源身份、晚发非有限距离拒绝（内部不一致输入注入）、显式 mask 隔离 NaN、非连续布局、过密回退、独立参考和 RNG 隔离。EC-275 与 EC-276 实际源码对照150万点默认容量人工扫描，排序记录8451→518（约减少93.9%），输出合并 SHA256 一致。三轮交替无插桩计时中位数83.93→86.51ms，本次未观察到整体提速，不得将排序工作量下降等同于实机吞吐改善。

人工输入复用 EC-275 场景：`(torch.rand((1500000,3),generator=...)-.5)*1.8`，`x[1::31]=x[::31][:len(x[1::31])]`，输入 seed=27501、采样 seed=27502、capacity=8192、resolution=32，Torch CPU 两线程。输入 ZIP 的原 data.py 与最终生产 data.py 分别作为真实模块加载。计数插桩分别记录8451及518条稳定 rank/XYZ 排序记录；另进行三轮交替未插桩调用，EC-275 为91.75/83.93/82.37ms，EC-276 为83.78/101.18/86.51ms。计数及计时共8次输出 indices/points/mask 合并 SHA256 均为 `b7d987372f529e70ab165e577ba45e0ee677df8c76766000c838a0a20876f499`。宿主无关 spreadsheet runtime startup 警告未影响 unittest 退出码；工程不依赖该运行时。

### 边界与累计待验

本轮自主采用唯一候选记录不少于全部准入记录四分之一的分组策略，属于内部资源策略而非点数、网格或网络容量限制。仍需原完整网格两遍扫描、原准入候选索引、精确整数 rank、映射及竞争组压缩工作区；未测峰值 RSS，不能声称整个采样器内存下降或固定内存。额外 searchsorted、布尔选择与回填可能抵消局部排序节省，实际唯一/竞争比例、低比例回退与目标 CPU 线程数影响收益；本轮人工短计时中位数略慢，尚无端到端提速证据。原 FP32 近候选准入与两字比较边界保持，不承诺全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、CPU denormal/FTZ、真实扫描分布/重复率、候选比例、多 worker 冷热缓存、峰值 RSS、数据等待、默认容量及 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-275 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_selected_near_singletons_and_competitors`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_all_singletons_and_finite_gate`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备重点核对完整准入证明后唯一/竞争槽位映射、宽 rank、原源顺序及重复身份、FP32 近距反序、正负零与次正规、原有界路径及低唯一比例/过密回退；以真实分布记录选择成本、排序规模、RSS、worker 供数和端到端耗时。不要求用户本轮分散验证。

## EC-275：大规模 CPU 已选网格的有界最近点候选预筛选

- 输入：v4.1.274 / `cf9b1775a3b50fa8c62a30a2774906fd19711e0c`，ZIP SHA256 `ed9bab2ae31e6ff334c0bc131b64efb68048697128162ed7629d5cc310e52280`。
- 输出：v4.1.275 / EC-275；下一次有效施工为 EC-276。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-270–274，解决大规模 CPU 超容量抽格后仍对选中完整网格内所有远距离记录进行 XYZ 稳定排序的资源冗余。`rgformer/data.py` 在密集或稀疏整数 rank 占用预选成功后、入选记录不少于262144且选中网格数不超过入选记录数四分之一时，按65536条记录分块两遍计算：先对每个完整选中网格求原 FP32 平方距离全局最小值并检查非有限距离，再使用原 `_grid_distance_cutoff` 收集全部近最小候选，保留源顺序、重复记录及每格候选长度。密集 rank 采用有界直接槽映射，宽稀疏 rank 使用精确 int64 searchsorted。只有候选总数不超过入选记录数四分之一才继续紧凑稳定 rank/XYZ 排序及原代表点内核；候选过密则回退到完整入选 run 排序。筛选不替代精确比较，不改变并列规则，不独立选择块内赢家，不丢弃近候选或重复点身份，不改变原 randperm、完整候选网格总体、最终顺序、真实源索引、mask/padding、补点或 CUDA 路径。正式结构、容量、配置、数据契约、训练公式、依赖及权重 schema 不变。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项专项通过（0.288s）；`python -m unittest -v tests.foundation_data` 实际51项全部通过（17.127s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖 FP32 距离真实反序、跨块完整候选带、精确同距与重复源身份、密集及超过 uint32 的稀疏 rank、显式 mask 隔离 NaN、非连续布局、过密回退、独立参考、RNG 隔离及默认容量大扫描。EC-274 原源码及 EC-275 生产源码真实对照150万点、capacity=8192、resolution=32、输入 seed=27501、采样 seed=27502，进入稳定 rank/XYZ 排序的记录453720→8451。三轮交替无插桩计时旧版286.99/192.59/197.31ms，新版104.12/101.24/112.95ms，中位数197.31→104.12ms，六次 indices/points/mask 合并 SHA256 一致。仅为该人工 CPU 扫描，不代表实际学习或整网吞吐。

人工输入为 `(torch.rand((1500000,3),generator=...)-.5)*1.8`，`x[1::31]=x[::31][:len(x[1::31])]`。输入 ZIP 的实际 data.py 单独编译加载，与当前生产源码对照；一次计数插桩测得完整入选排序453720条与候选排序8451条，计时三轮使用未插桩实际实现。合并 SHA256 `b7d987372f529e70ab165e577ba45e0ee677df8c76766000c838a0a20876f499`。新增测试初次写入时出现双重行延续符语法错误，已修正，随后三项专项及完整数据模块全部通过。宿主无关 spreadsheet runtime warmup 警告未影响 unittest，工程不依赖该运行时。

### 边界与累计待验

本轮自主选择262144条入选记录启用阈值、65536记录扫描块及四分之一候选预算，均为内部性能策略而非数据、网格或模型容量限制。完整入选记录及原 grid/rank/XYZ、随机抽格、必要排序与候选索引仍可能随输入增长；收集候选及拼接也有额外工作区，未测峰值 RSS。高度重复、几何并列或候选过密时会在额外最小值扫描及部分候选收集后回退，可能更慢；不宣称全分布加速或整个采样器固定内存。仍遵守原 FP32 最小值、近候选准入及两字精化的边界，不承诺全域正确舍入。目标 Windows/Python3.11/PyTorch/NumPy、CPU denormal/FTZ、实际候选密度/重复率、阈值及回退比例、多 worker 冷热缓存、峰值 RSS、数据等待、默认容量与端到端 P5 统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-274 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_selected_near_candidates_complete_global_band`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_default_large_scan`
- `python -m unittest -v tests.foundation_data`

目标设备集中核对完整选中 run、跨块最小值和近距反序、重复及正负零、真实源身份、稀疏 rank 映射、阈值上下和过密回退；按真实扫描分布记录排序规模、候选密度、额外扫描成本、RSS、worker 供数及端到端耗时。不要求用户本轮分散验证。

## EC-274：大规模 CPU 稀疏网格的精确整数占用预选择与局部代表点计算

- 输入：v4.1.273 / `8e78201bcc331b14be1506ea7037153ba5739432`，ZIP SHA256 `762bc0112ca9389342035a6878a19a7cebdc2d6806e57bf315d2f0b2f50d1c81`。
- 输出：v4.1.274 / EC-274；下一次有效施工为 EC-275。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-113、EC-270–273，解决大规模稀疏观察网格因密集占用表超预算而回退到全扫描 XYZ 排序的问题。`rgformer/data.py` 在 CPU 有效点数至少262144、精确非负 int64 混合进制 rank 可用、密集占用表不适用且 capacity≤N//4 时，先按 rank 稳定整数排序，分块获取完整占用 run 的边界，使用同一局部 torch.Generator 和原 randperm(G) 抽取升序网格序号。若入选完整 run 的总点数≤N//4，只紧凑读取这些原始记录并使用共享代表点内核；每个 run 内保留源身份顺序，全部入选 run 为单点时直接返回网格顺序的源索引，无需 XYZ 排序或距离计算。原密集占用分支复用同一代表点入口，保留既有排序和距离精化。若 rank 不可编码、占用数不足或等于容量、入选记录过密、小输入、较密输出、CUDA 等条件不满足，则保留原完整排序/补点路径；试抽仅使用局部生成器，不污染其他随机源。保持完整候选总体、同 seed 的原网格抽取身份、稳定 XYZ/源索引并列、重复记录、mask/padding、FP32 距离精化和最终顺序。不改变网络结构、训练公式、正式配置、依赖、数据契约或权重 schema。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项专项通过（0.133s）；`python -m unittest -v tests.foundation_data` 实际48项全部通过（20.240s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖大于 uint32 的精确 rank、混合 run、重复和正负零、显式 mask 隔离 NaN、非连续布局、独立 Python 分组参考、分块/超大单格消费、入选单点、偏斜回退、占用不足、padding、全局 RNG 隔离和真实大扫描。EC-273 原源码及 EC-274 新源码实际对照200万点、capacity=8192、resolution=512、输入 seed=27405、采样 seed=27406，完整 XYZ 排序记录数2000000→8641，输出 indices/points/mask 合并 SHA256 六次一致。在同进程 Torch CPU 两线程、结束回归后取消计数插桩并交替运行各三次，旧版毫秒862.63/757.56/811.57，新版389.69/428.77/366.22，中位数811.57→389.69ms；仅代表该人工稀疏扫描，不代表真实训练或默认 grid_resolution=32 的性能。

人工输入为 `(torch.rand((2000000,3),generator=...)-.5)*1.8`，每第23组的第二条复制第一条（`x[1::23]=x[::23][:len(x[1::23])]`）。两版从输入 ZIP 的实际 data.py 与本轮实际生产 data.py 分别编译加载，非替身算法。计数插桩实测各三次全排序2000000与局部排序8641，计时采用独立于插桩的交替运行。合并 SHA256 为 `24e2c63faa0c74aafbbf1d91753a5b9e1b503fb8879ad58239877cf94246c853`。输入26万点专项真实旧版排序262161条；新增专项首次运行因编写测试时行延续符重复而出现语法错误，已修正，后续专项及模块全部通过。宿主无关 spreadsheet startup 警告未影响 unittest，工程不依赖该运行时。

### 边界与累计待验

本轮自主选择262144点阈值、capacity≤N//4 及入选记录数≤N//4 策略，均是内部性能策略而非点数、网格或模型容量限制。稀疏预选仍需 O(N) rank 排列、原始 XYZ/grid/rank、O(G) run 边界及完整 randperm(G)，不是固定内存；没有测量峰值 RSS，不能将局部 XYZ 排序规模减少直接视为总内存下降。稀疏但占用很少、入选长 run 或接近阈值时，失败的 rank-only 试选可能增加开销；宽到不能编码 int64 的三轴网格继续沿原排序，默认密集路径未改变。目标 Windows/Python3.11/PyTorch/NumPy、CPU 次正规/FTZ、实际稀疏分布、阈值上下与回退比例、真实多worker 冷热缓存、峰值 RSS、数据等待及端到端 P5 仍须统一实测。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-273 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_selected_runs_and_source_ties`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_singletons_and_fallbacks`
- `tests.foundation_data.TestSampling.test_cpu_sparse_occupancy_default_large_scan`
- `python -m unittest -v tests.foundation_data`

## EC-273：大规模 CPU 空间均衡采样的隐式剩余总体与精确随机补点

- 输入：v4.1.272 / `6222237b4c9b4e0f880c4818e7c5ee14104250e5`，ZIP SHA256 `446841371cf7b6c5128f4c5d36b04f563af6e9cb9d624887102d95ec01acdcaa`。
- 输出：v4.1.273 / EC-273；下一次有效施工为 EC-274。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.3、§8.2，接续 EC-270–272，解决大扫描代表点不足时仍构造全长 bool mask、arange、nonzero/gather 剩余点索引及长期保留已失去用途的几何银行的问题。`rgformer/data.py` 在有效 CPU 点数至少262144且输出容量不超过有效点数四分之一、网格代表点不足时，利用按稳定网格 run 顺序递增的代表点位置 r_i 构造非递减边界 r_i-i。对原 torch.randperm(N-G) 的每个补点序号 j，通过右侧 searchsorted 求其前方被排除的代表点数，以 j+upper_bound(r_i-i,j) 精确映射回原稳定排序位置；相邻代表点形成重复边界，右侧搜索保证正确越过全部排除点。仅映射实际抽中的前缀，返回紧凑独立存储，在 randperm 前释放不再使用的 grid、rank 和紧凑 XYZ 引用。仍使用原设备、dtype、排列长度和局部 torch.Generator，保留重复记录、完整剩余候选总体、同 seed 抽中身份、最终稳定输出顺序、真实源索引、mask/padding、错误检查和 RNG 隔离；小输入、CUDA、较密输出及其他采样分支保持原路径。不修改模型结构、训练公式、配置、权重 schema、依赖或正式规范。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项专项全部通过（0.273s）；`python -m unittest -v tests.foundation_data` 实际45项全部通过（19.002s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖首尾及相邻排除位置、重复边界、极端合法 seed、完整补点排列及 generator 状态、紧凑返回存储、重复坐标与正负零、显式 mask 隔离非法坐标、非连续布局、容量分支、真实8192点输出及 Windows spawn 对应的 Linux 实际 worker 回归。EC-272 真实源码与 EC-273 独立单线程进程2000000点对照：峰值 RSS 432476→417704 KiB（约3.4%下降），单次采样1067.13→1156.32ms（本次新版本更慢，约8.4%，不宣称速度提升），indices/points/mask 合并存储字节 SHA256 完全一致。宿主无关 spreadsheet startup 警告不影响 unittest 退出码，工程不依赖该运行时。

真实旧版从输入 Git 的 `rgformer/data.py` 原文独立加载，新版直接导入正式模块。输入生成器 seed=27309，`(rand-.5)*.7`，第17条重复第0条；采样 seed=27310、capacity=8192、resolution=32；Torch/OMP/MKL/OpenBLAS 单线程。输入准备后进程 RSS 高水位旧/新322676/322508 KiB；Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 采样后432476/417704 KiB。合并 indices、points、mask 字节 SHA256 均为 `e12e1de9b3f3d2043509ce6d9c4eb98a3bc350f68785761672d9152ea639a429`。从数学上，边界数至多为 G、映射数为 capacity-G，无需构造 N 个布尔及整长候选索引；原完整随机排列仍保留，禁止以不同随机算法替代。

### 边界与累计待验

本轮自主复用262144点启用阈值，并选用 capacity≤N//4 的低输出密度策略，均为内部资源策略而非容量限制。实际仍需完整原 randperm(N-G)、排序、原始点及必要的源身份，因此采样器总体内存仍随 N 增长；搜索边界与补点映射额外工作量随实际 G 及补点数增长，不改变随机实现。单次人工扫描的全进程 RSS 不是补点核独占资源，单次耗时更慢，未进行统计重复，不能据此宣称整网吞吐改善。目标 Windows/Python3.11/PyTorch、CPU denormal/FTZ、不同 N/G/容量比例、实际重复率及点分布、真实 loader 冷热缓存与多worker RSS、数据等待、端到端 P5 继续统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-272 全部原有效待验及历史证据保留。

集中验证入口：

- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_exact_complement`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_sampling_and_policy`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_default_large_scan`
- `python -m unittest -v tests.foundation_data`

## EC-272：大规模 CPU 空间均衡采样的有界网格构建与隐式源索引

- 输入：v4.1.271 / `e6f4bc6310071a25bdf6949a09d82bce544e0a79`，ZIP SHA256 `73a9616e020593c8411daba96b7b8941b91d8498fc3666b84500ab20e7963a7b`。
- 输出：v4.1.272 / EC-272；下一次有效施工为 EC-273。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.1/§2.3、§8.2，接续 EC-270/271，解决原始大扫描进入采样时全真 mask、全长 nonzero 源索引、XYZ 高级索引副本及全长 FP32 网格临时缓冲的资源冗余。`rgformer/data.py` 对至少262144个有效 CPU 点，按65536点构建最终 int64 网格，保持原 FP32 multiply/divide/floor 顺序和 int64 有效范围，直接写入最终网格；任一块非有限坐标/网格键优先于先前块的有限越界错误，不转换非法键、不发布部分网格。对同阈值无显式 mask 的 CPU 原始扫描使用隐式源身份，连续 FP32 输入直接读取原存储，非连续/负视图保持原 gather 的连续数值布局；仅最终选择映射源索引，显式 mask 仍逐真实有效记录映射。保留原稳定排序、网格代表点、随机抽格/补点总体、独立 generator、真实源索引、重复点、padding 及小输入/CUDA 原计算。不修改模型结构、训练公式、配置、权重 schema、依赖或正式规范。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。新增3项专项全部通过（0.269s）；`python -m unittest -v tests.foundation_data` 实际42项全部通过（19.818s，0失败/错误/跳过，退出码0，OMP/MKL/OpenBLAS=2）。覆盖 FP32 网格边界、正负零/次正规、非连续布局、int64 合法端点、跨块错误优先级、无 mask 存储身份、显式 mask、全部保留/padding、两类随机抽样、RNG 隔离及实际8192点默认输入容量。真实 EC-271 源码与 EC-272 独立单线程进程2000000点对照：峰值 RSS 497612→432540 KiB（约13.1%下降），单次采样1091.76→1006.97ms；合并 indices/points/mask 存储字节 SHA256 一致。单次人工算例不代表实机训练加速；宿主无关 spreadsheet startup 警告不影响 unittest 退出码。

实际旧版从输入 Git 的 `rgformer/data.py` 原文独立加载；新版本直接导入正式模块。输入生成器 seed=27209，`(rand-.5)*.7`，第17条重复第0条，采样 seed=27210，capacity=8192，resolution=32，Torch/OMP/MKL/OpenBLAS 单线程。输入准备后进程 RSS 高水位旧/新322484/322748 KiB；Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 实测采样后497612/432540 KiB。合并字节（indices、points、mask）SHA256 均为 `07ce055b5da698bf1f4ef25bf4750c20bb6ebe264318c62827e51ffe8e63f624`。峰值含 Python、PyTorch、输入和所有采样阶段，不是网格核独占内存；耗时为单次独立进程实测，未进行统计重复。

### 边界与累计待验

本轮自主选择262144点启用阈值和65536点构建块，均为内部资源策略而非数据/容量限制。显式 mask 仍需有效索引与紧凑 XYZ，非连续或特殊视图可能需要连续副本；整数网格、rank、排序、原始点、补点总体及其他必要状态仍随 N 增长，非全采样器固定内存。目标 Windows/Python3.11/PyTorch、CPU denormal/FTZ、实际点云分布/worker线程/冷热点缓存、多worker RSS、数据等待及端到端 P5 仍统一待验。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、真实 TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-271 全部有效待验及历史证据保留。

最终统一验证入口：`tests.foundation_data.TestSampling.test_cpu_bounded_grid_build_exact_keys_and_error_precedence`, `tests.foundation_data.TestSampling.test_cpu_grid_preparation_preserves_source_mapping_and_draws`, `tests.foundation_data.TestSampling.test_cpu_grid_preparation_default_large_scan`。

## EC-271：大规模 CPU 空间均衡采样的有界网格 run 代表点计算

- 输入：v4.1.270 / `0cd91e126ffa055504bc5f1f67b038c175bc11b2`，ZIP SHA256 `bb66eb242cf91c76852d030aef519c047b261414130f8d532067da6a3b0f61cf`。
- 输出：v4.1.271 / EC-271；下一次有效施工为 EC-272。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.1/§2.3、§8.2，接续 EC-95/108/113/270，针对排序后的代表点阶段仍展开全长排序网格、中心、距离及组索引的实际资源问题。`rgformer/data.py` 对至少262144个待计算CPU 点，按完整有序占用网格 run 组织至多65536点的普通工作块，保留原 `_grid_representatives`及共享近距准入带；run 边界按精确 int64 混合进制 rank 或宽范围三轴整数键分块查找（带一记录重叠），不再建立全长排序网格副本。各网格中心只构造一次并按本块 group 映射；非连续已选 run 按原 order位置紧凑读取。超预算单格依次流式求全格 FP32 最小平方距离与首个稳定位置、近候选数量和全格最大位移的二进制尺度、同尺度两字距离比较；跨块重复点按上一条有序记录去重候选，精确同键仍取最早位置。全扫描、密集占用先选网格及普通选中 run 共用上述生产路径。保留 EC-270 无损排序、真实源索引/重复记录、随机抽格与补点的完整总体及独立 torch.Generator、mask/padding、非有限错误检查和小输入/CUDA 原路径；不修改结构、训练公式、配置、权重 schema、依赖或技术规范。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。`python -m unittest -v tests.foundation_data` 最终实际执行39项全部通过（18.284s，退出码0，0失败/错误/跳过；OMP/MKL/OpenBLAS=2）。新增3项专项通过（0.385s），覆盖小块强制路径、稀疏/宽网格 rank 溢出、连续与间隔选中 run、跨块重复/精确并列/近距离伪并列和反序、FP64 独立参考、共享精化尺度、signed zero、mask、随机补点、容量与 RNG 隔离、实际默认容量大扫描和超大单格。最终代码同进程阈值开/关差分（保留 EC-270 排序，单线程，预热后3次交替中位数）262161/500000/1000000点耗时96.59→79.35/233.73→169.67/548.78→421.74ms；300000点单格46.04→35.52ms。全部输出 indices、points 存储位、mask 严格一致。2000000点独立进程峰值 RSS 644248→497572 KiB（约22.8%下降），输出 SHA256 一致。宿主无关 spreadsheet startup 警告不影响 unittest 退出码，工程不依赖该组件。

采样对照（固定 generator seed=27100，采样 seed=27101；顺序生成三个随机 `(rand-.5)*.7` 点云，第17下标重复第0条；300000点单格另构造三个近距坐标及跨块重复。基线通过禁用 EC-271 内部阈值实现，原 EC-270 排序不变）：

| 有效点数 | EC-270 ms | EC-271 ms | 输出合并 SHA256（新旧一致） |
| ---: | ---: | ---: | --- |
| 262161 | 96.59 | 79.35 | `7d79e684157ae1664575fb7d9a2d2d3c54f9e514132646a32531b293635e981a` |
| 500000 | 233.73 | 169.67 | `d792d63cd8dcc3dfe1527f35dba468a95a137f021a808617ce28d821c91c4507` |
| 1000000 | 548.78 | 421.74 | `430d15cf97c6a7a1ff23de9a4cc973ae0a7d35615d1c5da291ffead8be9041be` |
| 300000 单格 | 46.04 | 35.52 | `46b6bb5e2c48e9c37c995874a00fc3996f434c199bdb486fd240fe34a265289f` |

另以独立进程、2000000点、generator seed=27109、采样 seed=27110、capacity=8192、resolution=32、单线程，Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 实测输入准备后高水位旧/新322724/322460 KiB，采样后进程峰值644248/497572 KiB，单次采样时间1826.03/1147.94ms。输出合并 SHA256 均为 `37e82e22ec1b9497f4031e097ad5da16b006879bb6f930d27d4b984d8f62ed29`。进程峰值含 Python、PyTorch、输入、排序等全部内存，并非代表点核独占分配；单次高水位与耗时不能代替目标实机多次统计。首个实现仍保留全长排序网格且重复 gather，普通分布耗时增加；正式实现改为分块边界、按 run 构造中心和 index_select 后再实测，未保留初版路径。

### 边界与累计待验

本轮自主采用262144点启用阈值、65536点普通块及巨格扫描块，均为内部资源策略而非点数/网格/模型容量限制；宽键边界扫描至多块长+1记录，run 元数据仍随占用网格数增长。排序、原始 XYZ/grid/rank、索引、randperm 补点及已选 run 的原位置仍可能为 O(N)，不能将代表点工作块视为整个采样器的固定内存上限。超大单格需两遍、存在多个近候选时三遍重读，实际稠密近候选/不同分布、CPU线程、目标 Windows/Python3.11/NumPy/PyTorch、CPU denormal/FTZ、真实 loader 冷热缓存/多worker RSS、数据等待及端到端吞吐仍统一待验。CPU人工算例不是实机训练加速或学习质量保证；未重跑全量 test_core、真实整网CLI/训练、CUDA/BF16、TensorBoard、第三方PLY或真实数据P5。EC-01至EC-270所有有效待验及既有历史证据保留。

最终统一验证入口：`tests.foundation_data.TestSampling.test_cpu_bounded_grid_runs_preserve_draws`、`tests.foundation_data.TestSampling.test_cpu_large_grid_refinement_spans_blocks`、`tests.foundation_data.TestSampling.test_cpu_bounded_representatives_default_policy`。

## EC-270：大规模 CPU 空间均衡采样的无损双字排序

- 输入：v4.1.269 / `c1f9e5d86fc5b083e287433981b95f8e21ff66e3`，ZIP SHA256 `7ef0f4bdb257dadb77e0efbc72654c1b8d5469e0f1c30eab9fb649274bc6a647`。
- 输出：v4.1.270 / EC-270；下一次有效施工为 EC-271。
- 生产文件：`rgformer/data.py`；功能回归：`tests/foundation_data.py`。

### 生产问题与修复

依据 DESIGN §2.1/§2.3、DATA_SPEC 数据职责和 EC-108/113 既有稳定排序路径，自主选择大规模 CPU 原始扫描的排序资源整改。原路径先进行三轮 XYZ 稳定 argsort，再按混合进制网格 rank 稳定排序，产生多次全长索引与坐标 gather。本轮在 `rgformer/data.py` 中，对至少 262144 个待排序有效 CPU 点、非负混合进制 rank 可无损放入 uint32 且坐标无存储次正规数的工作集，把已存储有限 FP32 XYZ 映射为保序 uint32 字（负数反码，非负翻转符号位，正负零同键），组合为无符号 uint64 高字 `(rank<<32)|X` 与低字 `(Y<<32)|Z`，使用稳定 `np.lexsort((low,high))` 一次返回 int64 源序索引。该键为精确顺序编码，不是哈希、坐标量化或新的采样规则。全扫描与 EC-113 已选完整网格 run 共用 `_stable_ranked_point_order`；小容量、CUDA、rank 超 uint32、混合进制不可表示及存储次正规坐标保持既有 Torch 路径。最近网格中心的选择、距离精化、随机代表点与补点总体、独立 torch.Generator、原始位模式、padding、mask、训练缓存及数据库语义不变。未修改模型、正式配置、权重 schema、依赖或技术规范。

### 实测证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA 不可用。`python -m unittest -v tests.foundation_data` 最终实际执行36项全部通过，23.866s，退出码0，无失败/错误/跳过。新增3项覆盖独立 Python 元组参考、非连续布局、uint32 最大 rank/高位相邻 int64 fallback、正负坐标/零、重复记录、存储次正规 fallback、混合进制溢出、紧凑选中 run、原始随机补点、全部保留/padding、无效 NaN 行、模型 RNG 隔离和真实默认容量大扫描。固定随机人工点云（1728 占用格、容量8192、resolution32、CPU 单线程、预热后交替3次取中位数）最终 sampler 的旧/新耗时为 262161点 176.35/128.56ms，500000点 389.29/286.21ms，1000000点 998.20/627.45ms。三个算例 points 存储位、mask、indices 全部严格相同。先前尝试普通多列 np.lexsort 未在默认 worker 线程下获得稳定收益，未保留该方案。宿主独立 spreadsheet startup 警告不影响测试退出码，工程不依赖该宿主组件。

采样对照（固定 `torch.Generator` seed=27005，采样 seed=27006；第17条重复点，均匀坐标 `(rand-.5)*.7`；旧路径通过禁用新增内部阈值实现，其他全部代码相同）：

| 有效点数 | 占用网格 | 旧版 ms | EC-270 ms |
| ---: | ---: | ---: | ---: |
| 262161 | 1728 | 176.35 | 128.56 |
| 500000 | 1728 | 389.29 | 286.21 |
| 1000000 | 1728 | 998.20 | 627.45 |

按 `indices.numpy().tobytes()+points.numpy().tobytes()+mask.numpy().tobytes()` 的旧/新一致 SHA256：

- 262161：`7fff31346d1431ca2db9bf6c4cef1ae6c685b1da14b8125324bbc277b0a1a811`
- 500000：`8610b02aef826f65b11bef450622a275d68e7686c7e69356ea16e1fb7038a1b2`
- 1000000：`47705b1295dff0e6a3bb4be94a3c25bd377c9265d46c252251c4fc79d529eccb`

### 边界与累计待验

本轮自主采用 262144 点内部阈值及 uint32 rank 上限作为性能策略，非采样/数据容量限制。新路径仍需两个全长 uint64 键、临时 FP32 有序字及 NumPy 排序工作区；未测峰值 RSS，不能将显式 Torch gather 减少等同于峰值内存下降。实际 Windows/Python3.11/目标 NumPy、CPU denormal 模式、重复率/点分布/选中 run 长度、宽 rank 回退、多 worker 缓存冷/热、CPU 数据等待、GPU 训练端到端及默认容量资源必须统一实测；人工点云耗时不等于实机训练吞吐或学习收益。未重跑全量 test_core、真实整网 CLI/训练、CUDA/BF16、TensorBoard、第三方 PLY 或真实数据 P5；EC-01 至 EC-269 的所有有效待验与历史证据继续保留。

最终统一验证入口：`tests.foundation_data.TestSampling.test_cpu_packed_point_order_exact_keys_and_source_ties`、`test_cpu_packed_sampling_preserves_actual_draws`、`test_cpu_packed_large_scan_default_policy`。

## EC-269：Geometry EMA 早期双池化 VJP 的紧凑概率支持矩与残差

- 输入：v4.1.268 / `ce29aff30b81fb5020b11faf741e14d4f8a5d960`，ZIP SHA256 `55d5ade094e812b22e913cfc5bc81ce74b242d809a2f5ff6602a6e7b09c3d6a0`。
- 输出：v4.1.269 / EC-269；下一次有效施工为 EC-270。
- 生产文件：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。

### 生产问题与修复

依据 DESIGN §3.3 / §8.3，自主选择 EC-262/264 后仍存在的零概率 key 宽整数乘法与舍入冗余。对已选中有限源行，D_i=Σ_t g_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i，私有 logit VJP 为 p_i*(P*D_i-W)，特征 VJP 为该项经原 count/scale 归约后与独立 direct/fusion 联合舍入。本轮在 `_cross_pool_residual_blocks` 将 FP32 存储非零 p 支持（含次正规数）贯穿 D、W 和 P*D-W 两遍精确计算；稀疏块保留排序后的原始扁平 key 索引，按原 row 身份对有界整数概率质量/加权矩累加，不再为零 p 补齐宽 D 或残差银行，空支持块不创建宽整数银行。密集块保持原归约路径；单块复用原 D，宽行仍为两遍流式计算，最多1024 key lane。`_cross_pool_logit_values` 只对支持 key 舍入，零 p 写精确正零；`_cross_pool_feature_values` 按原 key 索引映射到紧凑残差，零 p 仍按原 q/scale/fusion 计算独立局部贡献。保留完整 P/W、有效 count、严格零均值/零局部项复用、RN-even 商余联合舍入、原候选及未选中位模式、padding、真实非有限隔离、前向/JVP、解析高阶 AD、后期恢复及参数 VJP；网络结构、配置、训练公式和权重 schema 不变。

### 实测证据

实际双组零深度 Geometry EMA，132 个有效 token（另有两个 padding 与全空 batch），每组4 key，其中两个非零概率支持，单一非零上游 token，gate scale=2**-120。在输入 EC-268 和本版真实模块差分中，两次有竞争的早期恢复各自的 p*D 及 P*D 宽整数乘积 lane 均由8降至4；另一严格零竞争恢复保持零工作量。独立/共享参数 × FP32/CPU BF16 四例的实际前向、输入、pointwise bias、gate scale/bias 梯度合并存储字节 SHA256 新旧逐例一致。新增两个功能测试通过（1.586s），独立 Fraction/RN-even 位参考覆盖11/2053 key、混合密集/稀疏多行、空支持中间块、跨1024 key块、非连续布局、非单位概率质量、非零次正规 p/q、正负零、未选中 lane、零 p 独立 direct/fusion 与不同 count/scale；真实模块测试保留实际弱参数梯度与 padding。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。Geometry EMA 全部测试及人工联调库真实样本 checkpoint forward AD 同批66项全部通过（19.104s，退出码0，0失败/错误/跳过）。

| 参数 | 精度 | 每次 p*D 与 P*D lane（各自） | 新旧一致的输出及梯度 SHA256 |
| --- | --- | ---: | --- |
| 独立 | FP32 | 8→4 | `e6fde0bd6735896d48418b6668db46d02fce31f34f4a7a4e56679d2d93fccd0c` |
| 独立 | CPU BF16 | 8→4 | `bea424ae79ef45894850e51595c5b21d62d40fb0bc32aff354c5b232bd84ba56` |
| 共享 | FP32 | 8→4 | `8e83b5b5f9a16a0c07d6c9bae8a617c406cf4f03052551401c6327aeee234c1f` |
| 共享 | CPU BF16 | 8→4 | `be362542a5eb63e92427f9a76972e7400022f9cd675c400a827f241b8282363b` |

宿主无关 spreadsheet runtime startup 警告未影响 unittest 或实际模块差分，工程不依赖该运行时。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_compact_moment_and_residual_support`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_compact_support_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只对原已选中有限源概率竞争计算做资源整改，不扩大恢复候选或承诺全域正确舍入。稀疏块新增按行整数 scatter_add、紧凑索引及 searchsorted 映射，目标 CUDA 上的同步、整数归约竞争、确定性模式兼容、实际峰值显存及端到端吞吐须实测；乘法 lane 减少不等于实测加速。真实密集块、原候选比例与稀疏率影响收益。上游已失位、下游 BF16/梯度累积、极端高阶 AD/torch.func/vmap 原限制保持。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、跨块原索引、独立 direct/fusion 与 RN-even、默认容量及长序列资源、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY 与完整 P5 继续累计待验；未重跑全量 test_core 或完整 CLI/训练引擎，EC-01 至 EC-268 全部原有效待验不取消。

原规范、正式与 smoke 配置、依赖、示例、Git 历史及其他生产模块和测试保留。

## EC-268：Geometry EMA 早期双池化特征 VJP 的严格零局部项均值复用

- 输入：v4.1.267 / `4fb21e724e7e1d12e3dac49f5cdc4703a4250197`，ZIP SHA256 `8f4f918718f3206ad866e69f5707ff4c54bfa6b4fc57b1956df822bf2a91dd1b`。
- 输出：v4.1.268 / EC-268；下一次有效施工为 EC-269。
- 生产文件：`rgformer/_softmax_contraction.py`；相关测试：`tests/observation_encoder.py`。

### 生产问题与修复

EC-267 消除了后期门控特征恢复中的零上游 token 重复舍入；早期双池化恢复虽已按 key 复用长除法商余，仍为每个已选中 lane 构造宽整数局部乘积并重复舍入均值，即使该位置两个局部项已由存储零因子严格证明为零。实际模块差分确认这一问题出现在合法稀疏上游与小有限 gate scale 下，并非仅人工调用内部函数。

依据 DESIGN §3.3 / §8.3，针对 `_cross_pool_feature_values` 已选中有限源 lane 的 `G_it=s*p_i*(P*D_i-W)/count+s*q_i*g_t+c_t*f_it`（无 scale/fusion 时沿原契约），按 FP32 存储位分别证明直接项与融合项严格为零，含正负零、零 q、零 scale、零融合系数或零融合上游；任何非零次正规因子仍参与原联合整数路径。仅对两个局部项同时严格为零的已选中 lane，将非零私有均值按原 signed floor、count 指数和 sticky 余数一次 RN-even 舍入，以 key slot 为身份惰性缓存 FP32 值及 readiness 位，跨 token tile 复用；严格零均值直接写正零。其余 lane 紧凑收集真实因子，继续使用未舍入商余与局部乘积的原联合舍入，即使两个非零局部项数学抵消也不提前截断。保持完整 P/W、有效 count、原索引与未选中位模式、1024-lane 及既有 token 分块、前向/JVP、解析高阶 AD、后期恢复、参数 VJP、模型结构、配置及权重 schema 不变。

### 实测证据

真实双组零深度 Geometry EMA，132 个有效 token（另有两个 padding 与全空 batch），每组 4 key，仅 1 个 token 有非零上游，gate scale=2**-120。对输入 v4.1.267 原 `_cross_pool_feature_values` 与新版做真实模块差分：早期无 fusion 和带 scale/fusion 两次恢复各选中 1048 lane，每次非零均值宽整数舍入 lane 524→4，局部乘积 lane 分别 1048→0 与 2096→0，精确均值长除法处理量保持 4 key/次。独立/共享参数 × FP32/CPU BF16 四例前向、输入、pointwise bias、gate scale/bias 梯度的合并存储字节 SHA256 逐例一致。新增两项专项通过（1.604s）。独立 Fraction/RN-even 参考覆盖 5/1031 key、131/5 token、非连续输入、跨块、不同 count、非单位概率质量、正负零、次正规因子、负舍入零、零 scale、无/有 fusion、混合 local/mean-only、未选中 lane；真实共享/独立模块 FP32/CPU BF16 也直接对生产恢复值使用独立精确参考。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu（CUDA 不可用），Geometry EMA 全部测试及真实样本 checkpoint forward AD 同批 64 项全部通过（22.639s，退出码0，0失败/错误/跳过）。

| 参数 | 精度 | 每次均值舍入 lane | 两次局部乘积 lane | 新旧一致的输出及梯度 SHA256 |
| --- | --- | ---: | ---: | --- |
| 独立 | FP32 | 524→4 | 1048→0 / 2096→0 | `ded8bcd94a5a380e8622d808b0e3eefcd524d7e9e5df79cab054aed97dc3f20c` |
| 独立 | CPU BF16 | 524→4 | 1048→0 / 2096→0 | `8d8ec0624e37c6501603e03263d32ca39e7aadd7203e206db9d7fb81a0d7bf06` |
| 共享 | FP32 | 524→4 | 1048→0 / 2096→0 | `06e6bb2fcef0251c4663aec4687341092f96a9a229423de1a26b0f07fa66767c` |
| 共享 | CPU BF16 | 524→4 | 1048→0 / 2096→0 | `e64a7580d2722575a8261ee36c12d8c610f5ba46814c4f0f89835d29a7c17192` |

- 宿主无关 spreadsheet runtime startup 警告与 Torch JIT 弃用警告不影响上述 unittest 结果，工程不依赖该 spreadsheet runtime。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_only_lane_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_only_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只对已选中有限源的严格零局部项做精确恢复资源整改，不扩大候选或承诺全域正确舍入。额外存储位检查、非零索引、unique 与缓存 scatter 可能引起 CUDA 同步，密集 lane 未必降低成本；记录的宽整数工作量减少不等于实际显存、端到端耗时或吞吐改善。上游已失位、下游 BF16/梯度累积、极端高阶 AD/torch.func/vmap 原限制保持。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际候选/零局部项比例、跨 tile 设备一致性、默认容量及长序列资源、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY 与完整 P5 继续累计待验；未重跑全量 test_core 或完整 CLI/训练引擎，原 EC-01 至 EC-267 的有效待验不取消。

原规范、正式与 smoke 配置、依赖、示例、Git 历史及其他生产模块和测试保留。

## EC-267：Geometry EMA 后期门控特征 VJP：零上游有效 token 的私有均值复用

- 输入：v4.1.266 / `6c238ab17e451dca40ef8e51d9b3f4b0db2cdcda`，ZIP SHA256 `e4c10edc124124086c184f6f89931dce96b25a0462a17717a87b32fb55dee47f`。
- 输出：v4.1.267 / EC-267；下一次有效施工为 EC-268。
- 生产文件：`rgformer/_softmax_contraction.py`；相关测试：`tests/observation_encoder.py`。

### 生产问题与修复

依据 DESIGN §3.3、§8.3，针对 `_gate_feature_row_values` 的精确恢复路径，按 FP32 存储位识别上游向量严格为零的有效 token（含正负零，不把次正规数误判为零）。复用已有 gate 活跃判定，只对其余有效 token 分块检查；零上游 token 不进入逐 token 的直接项、融合项和宽整数联合舍入，非零私有均值按 key 从原有精确商及余数一次舍入后分块写回。保留全体有效 token 的计数、真实非局部梯度、原始索引、非零上游的完整联合舍入、次正规数及负舍入零；不改变候选筛选、模型结构、训练公式、padding、正常及高阶 AD 路径。

对于全零上游，直接项和融合项严格为零，但由全部有效 token 的私有池化形成的均值项仍可能非零。因此只消除重复的局部计算，不能直接清零所有梯度。复用原有精确 floor 和 fractional 标记，对非零均值 key 一次舍入；非静默 token 仍使用未舍入整数商余做最终联合舍入。

### 实测证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu：真实双组 Geometry EMA 中，256 个有效 token、1 个非零上游 token、4 个 key/组，宽整数商余舍入 lane 每组 512→4，融合乘积 lane 每组 1024→4，精确均值除法仍为 2 次/组。共享/独立参数 × FP32/CPU BF16 四种组合，实际输出及输入、pointwise bias、gate scale/bias 梯度的字节哈希均与 EC-266 一致。新增两项测试通过；Geometry EMA 全部测试及真实样本 checkpoint forward AD 回归共 62 项通过（17.503 s）。首轮唯一失败是 EC-259 的旧分块次数断言：修正为新分块及实际活跃 token 工作量断言，独立数值参考和原有均值除法断言不变。

| 参数 | 精度 | 宽整数舍入 lane/组 | 融合乘积 lane/组 | 精确除法/组 | 新旧一致的输出及梯度 SHA256 |
|---|---|---:|---:|---:|---|
| 独立 | FP32 | 512→4 | 1024→4 | 2 | `4cd3807f9700a99edbd3bec9e0a12ac0f02de5d0fc6ebebc2ef3650601a14a30` |
| 独立 | CPU BF16 | 512→4 | 1024→4 | 2 | `b981c5ae61103541f1b0ddee07ea56616dd12b79aef8cb69a4a863b779bc3dc9` |
| 共享 | FP32 | 512→4 | 1024→4 | 2 | `3de0ed5b868011b9c464b4f982396f71bf4556e3cdef0f75d01b95a6ebb8d871` |
| 共享 | CPU BF16 | 512→4 | 1024→4 | 2 | `7a35a9a24c314e87a2d63f652935befa6db5e0d949fe18b6cfaaf49e58251a67` |

新增测试：
- `test_gate_feature_vjp_quiet_token_mean_broadcast`：独立 Fraction/RN-even 位级参考，覆盖跨块、非连续布局、有效/无效 token、全零上游、次正规非零上游、负舍入零及真正的零均值。
- `test_gate_feature_vjp_quiet_tokens_real_geometry_ema`：真实双组模块及共享/独立参数、FP32/CPU BF16。
- 最终相关回归：`TestGeometryEMA` 与 `TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`，62/62 通过。

### 剩余边界

以上为真实构造样本的计算工作量及 CPU 正确性证据，不等同于端到端加速、峰值显存或 CUDA 性能保证。稠密上游场景额外索引检查成本、目标 CUDA/BF16 实测、真实学习数据与 P0–P5 验收继续累计待验；本轮未重跑全量 test_core，不将旧版本历史结果当成本轮结果。

## EC-266 · Geometry EMA 后期门控特征 VJP 非零均值 key 的严格 q 支持分区

- 输入：v4.1.265，Git `1bc2ffd9c84c6b8642b295497c124052ed845e93`，输入 ZIP SHA256 `cdec8c08d16cdce8e185afb6a7c2f09e02642e9fb32761352e04afc489fcb67a`。
- 输出：v4.1.266；本轮唯一正式 EC 为 EC-266，下一编号 EC-267。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

依据 DESIGN §3.3 / §8.3，自主选择 EC-265 后仍存在的宽整数零因子计算。对已选中有限源行，G_it=s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it，D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i。p 决定私有均值，q 独立决定直接项；原非零均值 key 即使 q 为正负零，也在每个非零 h token 上展开 54-limb h*s 银行并构造 60-limb 直接乘积。在 `_gate_feature_row_values` 完成原精确长除法、带符号 floor 与非零余数后，按 FP32 存储 magnitude word 的 q 支持将每个至多1024-key的商余块分为直接项存在/严格为零两类，原 key、floor、sticky 位同步分区；同质块不额外复制，混合块只保留原总行数并释放临时未分区商余。第二遍仅非零 h 且 q 非零的 lane 构造直接项宽整数乘积，其余仍将完整均值和 fusion 在原商单位联合 RN-even 舍入。复用同一 q 支持为零均值 key 分区；任何存储非零 q（含次正规数）保留，零 h token 保留全均值及 fusion。原1024-lane/128-token限制、两遍 token 收缩、D/P/W、全有效 count、EC-259/260/265 短路、长除法数量与候选范围不变。不改变前向/JVP、解析高阶 AD、门控参数 VJP、未选中位模式、padding、真实非有限隔离、网络结构、训练公式、配置或权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。输入 EC-265 的真实双组零深度 Geometry EMA：p=(.5,.5)、q=(0,1)，两个有效 token、另有 padding 与全空 batch，h=(1+2**-26,-1)（独立组另测反号），两 key 均有非零私有均值。实际每例两组 D*p 矩乘积4 lane 不变，h*s*q 直接乘积由8降至4，零 q 因子 lane 由4降至0。共享/独立组、FP32/CPU BF16 四例前向、输入梯度、pointwise bias、gate scale/bias 梯度合并存储字节 SHA256 新旧逐例一致。新增两项专项通过（1.149s）：独立 Fraction/RN-even 位参考覆盖11/1031 key、131/5 token、跨1024-key与128-token块、非连续布局、全支持/全无支持/混合 q、正负零、非零次正规 q/scale/消息、非单位 p 质量、低于 FP32 的非零 h、非零与严格零均值混合、原索引及 padding；真实共享/独立组 FP32/CPU BF16 梯度与工作量断言通过。最终 Geometry EMA 全类与真实两板三步 checkpoint forward AD 同批60项全部通过（21.531s，0失败/错误/跳过，退出0）。宿主无关 spreadsheet runtime startup 及 Torch JIT 弃用警告不影响结果，工程不依赖该运行时。

| 共享参数 | 精度模式 | h*s*q 直接乘积 lane 旧→新 | 合并输出及所比较梯度 SHA256（新旧一致） |
| --- | --- | ---: | --- |
| 否 | FP32 | 8→4 | `7bacf5de6064ab4a4be9a06c7a98b020f3fa7a130ed0746ae138f14b321aec5e` |
| 否 | CPU BF16 autocast | 8→4 | `56bdf0ea193ce9c12b73fd1240560c0cb96f067270d1958816b1bef8829638df` |
| 是 | FP32 | 8→4 | `2872b7d1fba4e4a1910e5afb419b647f00defcd107a51eacb4fe9c28c5084cb1` |
| 是 | CPU BF16 autocast | 8→4 | `a257c5ff9bf35bd86d0cbd9a9c4bb38581c1a40939b1fdd58207c04855e861a0` |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_nonzero_mean_direct_support`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_direct_support_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只对已选中有限源的非零均值 key 严格零 q 直接项做资源整改，不扩大恢复候选或承诺全域正确舍入。全部私有均值与 fusion 仍计算；混合块新增索引分区及舍入调用，可能增加 CUDA 同步及密集块成本。直接乘积 lane 数减少不等于端到端加速、峰值显存或吞吐改善；目标设备实际收益须实测。Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、混合支持索引及跨块 RN-even（含负舍入零及真正上/下溢）、实际候选/稀疏率、默认容量与长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-265 全部原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、原技术/数据规范、正式整体施工方案、正式和 smoke 配置、依赖、联调样例及既有生产代码/测试。统一实机验证按 README §7 / DESIGN §11.2。

## EC-265 · Geometry EMA 后期门控特征 VJP 的严格零均值 key 分区

- 输入：v4.1.264，Git `8135d55b646b79735e67d3d12d0c1a0a599e35f2`，输入 ZIP SHA256 `baf9d563297e3ae5a407388e9d687a2f5705a93073f5b8c35382a95bc2485184`。
- 输出：v4.1.265；本轮唯一正式 EC 为 EC-265，下一编号 EC-266。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

依据 DESIGN §3.3 / §8.3，自主选择 EC-257/259/260 后期门控特征 VJP 中混合竞争行的重复零均值商余与宽整数写回问题。对已选中有限源行，G_it=s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it，D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i；h_t 沿用原未舍入门控通道收缩及存储斜率。非零 p 支持必须全部参与 P/W，但在 D 不全相同的真实竞争行中，个别 D_i 仍可严格等于 W/P。原实现对此类 key 仍执行 78-limb 精确长除法，并对每个有效 token 建立同宽商单位银行。本轮在 `_gate_feature_row_values` 的原 1024-key 残差块内规范化有符号整数 P*D_i-W，仅保留严格非零残差 key；复用规范化幅值与符号计算 p 和 s 的精确乘积，按原 count 存储值长除，保留带符号 floor/非零余数。紧凑商余块保留原 key 身份，不申请完整支持宽度的 78-limb 商余数组，不拼接全宽银行。p 非支持 key 与精确零残差 key 共同按实际 q 支持分区，复用原 `_gate_feature_direct_block`：非零 h 的 direct/fusion 在原 2**-1192 单位联合舍入，纯 fusion 在 2**-298 单位舍入；零 h token 仍接收全部非零均值及 fusion。保持原 128-token/1024-lane 上限与两遍 token 计算、EC-259 整行公共项短路、EC-260 零 h 分区、完整 P/W 和有效 count。任何非零整数残差（含单独 FP32 舍入为零的值）都不被跳过；不更改候选范围、未选中位模式、padding、真实非有限隔离、前向/JVP、普通高阶 AD 图、门控参数 VJP、网络结构、训练公式、配置或权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。在输入 EC-264 真实双组零深度 Geometry EMA 中复现：每组4个均匀概率支持 key、256个有效 token、2个 padding、另一个全空 batch；D=(0,1,-1,0)，仅2个均值严格非零。独立/共享参数的每次整模块反向中，后期恢复精确长除法 key 数由8降至4；FP32 与 CPU BF16 四例直接比较输入原 `_gate_feature_row_values` 和新版，实际前向、输入梯度、pointwise bias、gate scale/bias 梯度存储字节逐例完全一致。新增独立 Fraction/RN-even 位参考与真实模块两项测试，覆盖13/1031 key、131/3 token、非连续布局、跨1024-key块、混合严格零/非零均值、非单位概率质量、次正规 p/q/scale/消息与低于 FP32 的真实非零残差、正负 scale、正负舍入零、direct/fusion 真抵消、原索引及 padding。原 EC-256 工作量断言以独立精确非零均值为参考，原逐位值断言保留。四项直接专项通过（1.261s）；Geometry EMA 全类与真实两板三步 checkpoint forward AD 同批58项全部通过（16.262s，0失败/错误/跳过，退出0）。宿主无关 spreadsheet runtime startup 警告未影响 unittest 结果，工程不依赖该运行时。

| 共享参数 | 精度模式 | 长除法 key 数旧→新 | 合并输出与所比较梯度 SHA256（新旧一致） |
| --- | --- | ---: | --- |
| 否 | FP32 | 8→4 | `4cd3807f9700a99edbd3bec9e0a12ac0f02de5d0fc6ebebc2ef3650601a14a30` |
| 否 | CPU BF16 autocast | 8→4 | `b981c5ae61103541f1b0ddee07ea56616dd12b79aef8cb69a4a863b779bc3dc9` |
| 是 | FP32 | 8→4 | `3de0ed5b868011b9c464b4f982396f71bf4556e3cdef0f75d01b95a6ebb8d871` |
| 是 | CPU BF16 autocast | 8→4 | `7a35a9a24c314e87a2d63f652935befa6db5e0d949fe18b6cfaaf49e58251a67` |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_exact_zero_mean_key_partition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_zero_mean_keys_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_competing_mean`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只对已选中有限源的严格零均值 key 做资源整改，不扩大恢复候选或承诺全域正确舍入。完整 D/P/W 仍须按原概率支持计算；新增规范化残差判定、紧凑索引和混合 key 分区可能增加目标 CUDA 同步与密集竞争行开销，保留的宽商余 key 数减少不等于实际峰值显存、吞吐或整网性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、跨 key/token 块映射、非零商余与直接原单位 RN-even（含负舍入零及真正上/下溢）、实际混合零均值率、默认容量及长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-264 全部原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、原技术/数据规范、正式整体施工方案、正式和 smoke 配置、依赖、联调样例及既有生产代码/测试。统一实机验证按 README §7 / DESIGN §11.2。

## EC-264 · Geometry EMA 早期双池化 VJP 的严格零竞争行短路

- 输入：v4.1.263，Git `05998792393d3481e8dcc7a17de6a01d91d72692`，输入 ZIP SHA256 `6cf8faef1a0f1d81a51a2a8a79b8c43aaadc2b1543caf10b36ec96c30517725d`。
- 输出：v4.1.264；本轮唯一正式 EC 为 EC-264，下一编号 EC-265。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

依据 DESIGN §3.3 / §8.3，自主选择 EC-262/263 之后早期双池化共享残差恢复的冗余宽整数运算。对已选中有限源行，L_i=p_i*(P*D_i-W)，D_i=Σ_t g_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i。如果存储非零 p 支持至多一个 key，或所有支持 key 在每个存储非零 g token 的消息完全相同，则 L_i 对所有 key 严格为零，不依赖 P=1。新 `_cross_pool_common_rows` 按原 row chunk 比较 FP32 存储 word，正负零数值相等，任何非零次正规数保持活跃；仅比较真正参与点积的 key/token，最多1024 key lane×64 token 的消息 tile，发现不同的行立即退出预检。在 `_cross_pool_residual_blocks` 将可证明零竞争的行与真正竞争行分区；零行以 None 表示已乘 p 的严格零均值/logit 项，直接绕过 D、P/W、宽整数残差与 logit 舍入银行。未证明为零的行继续使用 EC-262 的完整概率矩、支持点积与有界单块复用/宽行两遍流式。两个消费者保持原索引：logit 写入严格正零，特征 VJP 仍按 EC-263 联合舍入 direct/fusion，非零均值保留原 floor/余数与 RN-even。不按浮点舍入 dot、概率或幅值阈值删除竞争项；不改变候选范围、有效 count、存储 p/q、padding、未选中位模式、真实非有限源隔离、前向/JVP、普通解析高阶图、后续整行恢复、门控参数 VJP、模型结构、训练公式、配置与权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。输入 EC-263 实际稀疏双组测试通过（1.331s），确认每个恢复调用仍对所有非零支持 key 构造 D。直接对照输入原 `_cross_pool_residual_blocks` 和新版在真实双组零深度 FP32 Geometry EMA：65个有效 token（64个成对正负上游）、2个 padding、另一个全空 batch，密集与稀疏公共消息各有6次恢复调用。共享/独立模式中密集精确 D key lane 48→0，稀疏24→0，实际前向、输入梯度、pointwise bias、gate scale/bias 梯度合并字节 SHA256 新旧逐例一致。新增独立 Fraction/RN-even 位参考覆盖5/1031 key、131 token、非连续布局、混合零/竞争行、非单位概率质量、最小次正规 p/g/message、正负零、单/空支持、全零上游、无贡献消息差异、晚 token tile 与末 key 的真实微小竞争、正负 scale、联合 direct/fusion 和未选中位模式。更新两项 EC-262 工作量断言以反映零竞争短路，保留原独立位级和真实梯度参考。定向5项通过（1.937s）；Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批56项全部通过（22.401s，0失败/错误/跳过，退出0）。真实共享/独立模块 FP32 与 CPU BF16 功能覆盖通过；宿主无关 spreadsheet warmup 和 Torch JIT 弃用警告不影响 unittest 结果。

| 共享参数 | 概率场景 | D key lane 旧→新 | 合并输出 SHA256（新旧一致） |
| --- | --- | ---: | --- |
| 否 | 密集 | 48→0 | `75bb92c4923ed58418723ea57a01b5f505531cf5186ff763bc628f684dd3c381` |
| 否 | 稀疏 | 24→0 | `6cec3ae74c2c704c9f84518647c0da087fe09ca591f5591e82206c194287ad21` |
| 是 | 密集 | 48→0 | `d5a6595ca4cfca26afd284eb616d4ab2ec9a8efd45e7b7bc1058b5a105c9ec77` |
| 是 | 稀疏 | 24→0 | `ed02efc2a45f0bdbf0172d4fcbe064ffc2ca1c95c5ef85d2c7bf1ae0a30c1d35` |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_structural_zero_competition`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_supported_key_bank`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_bank_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_exact_zero_mean_partition`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_zero_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只对已选中有限源的严格结构零竞争做资源整改，不扩大恢复候选或承诺全域正确舍入；不同消息但精确 D 相同仍由原整数路径处理。新增有限 tile 的存储比较、支持索引和紧凑行分区可能引起 CUDA 同步，真实竞争行增加预检，长公共消息行可能扫描全部支持；所记录的 D lane 减少不是设备耗时、峰值显存或整网吞吐保证。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、跨 key/token tile、混合行映射、原 RN-even（含负舍入零及真上/下溢）、实际候选与公共消息比例、默认容量及长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-263 全部原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、原技术/数据规范、正式整体施工方案、正式和 smoke 配置、依赖、联调样例及既有生产代码/测试。统一实机验证按 README §7 / DESIGN §11.2。

## EC-263 · Geometry EMA 早期双池化特征 VJP 的严格零均值分区与直接联合舍入

- 输入：v4.1.262，Git `fd50266f6c890bf64129c685481e23bde3c6e5bc`，输入 ZIP SHA256 `54e28b1f0cc8f28ebd625b3f465675cb377ca5c3741099b777fb5dda39e729b5`。
- 输出：v4.1.263；本轮唯一正式 EC 为 EC-263，下一编号 EC-264。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

依据 DESIGN §3.3 / §8.3，自主选择 EC-261/262 后早期双池化特征 VJP 的重复零均值长除法问题。在 `_cross_pool_feature_values` 中，已选中有限源的 G_it=s*p_i*(P*D_i-W)/count+s*q_i*g_t+c_t*f_it，D_i=Σ_t g_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i；不含 scale 或 fusion 时保留原契约。原实现为每个有候选 token 的 key 建立均值商余 bank，即使 p、scale 或精确残差为零。本轮先按存储 FP32 magnitude word 排除正负零 p/scale，再对剩余 P*D_i-W 的有符号 radix bank 规范化并严格判定整数零。仅非零精确均值 key 构造35/45-limb商余及原 row/key 紧凑映射，不根据 FP32 舍入值、概率阈值或近抵消幅值删减非零贡献。零均值候选直接在原 2**-298 或含 scale 的 2**-447 单位内联合 direct/fusion 整数项，单次 RN-even 写回；混合块按原 key slot 分区，非零均值继续使用 EC-261 的 floor/余数及逐 lane 对齐，包括负舍入零和真实上/下溢。EC-262 的完整概率矩、非零 p 支持 D 收缩、单块复用和宽行两遍流式保持不变；原候选范围、1024 lane/token 分块、有效 count、未选中位模式、padding、真实非有限源隔离、前向/JVP、普通解析高阶图、后续整行恢复、门控参数 VJP、模型结构、训练公式、配置和权重 schema 均不改变。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。先在输入 v4.1.262 的真实双组零深度 Geometry EMA FP32 模块复现：65 个有效 token（64 个成对正负上游）、2 个 padding、另一个全空 batch。共享/独立参数各测密集 p=q=(.25,.25,.25,.25) 与稀疏 p=q=(.5,.5,0,0)，每例4次早期恢复，密集长除法处理32→0个 key、稀疏24→0个 key；四例新旧前向、输入梯度、pointwise bias、gate scale/bias 梯度合并字节 SHA256 逐例一致。新增2项功能测试，独立 Fraction/RN-even 位参考覆盖同一行的零残差与真正竞争、不同消息但精确 D 相同、非单位概率质量、正负零 p/scale、最小次正规概率/scale、非零而最终舍入零的均值、混合 count、直接和融合抵消、非连续布局、跨 token 块、padding 及未选中值。真实共享/独立模块的密集/稀疏 FP32/CPU BF16 梯度和实际前向通过。两项 EC-261 工作量断言更新为独立精确非零均值参考，保留原位级及实际梯度断言。最终四项专项同批通过（1.484s）；Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批55项全部通过（15.128s，0失败/错误/跳过，退出0）。首次专项运行发现新增密集梯度参考写错以及既有测试仍要求为零均值长除，修正测试参考后通过，生产实现未因此修改。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响实际 unittest 结果。

| 实际双组模块 | 选中 key 长除法处理量（旧→新） | 前向与所比较梯度 |
| --- | ---: | --- |
| 密集/独立 | 32→0 | 逐位一致 |
| 密集/共享 | 32→0 | 逐位一致 |
| 稀疏/独立 | 24→0 | 逐位一致 |
| 稀疏/共享 | 24→0 | 逐位一致 |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_exact_zero_mean_partition`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_zero_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_quotient_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只整改已选中有限源的严格零均值计算资源，不扩大候选或保证全域正确舍入。仍计算 EC-262 的完整 P/W 和非零支持 D；新增精确零判断、紧凑索引及混合 lane gather 可能引起 CUDA 同步，真实密集竞争行未必更快。所记录的是实际长除法 key 数减少，不等于设备吞吐、峰值显存或整网性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、零与非零均值混合/跨块索引、原生单位及商余的 RN-even（含负舍入零、真实上/下溢）、默认容量、长序列与实际候选/零均值率及资源，真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 均继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎或非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-262 全部原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、原技术/数据规范、正式整体施工方案、正式和 smoke 配置、依赖、联调样例及既有生产代码/测试。统一实机验证按 README §7 / DESIGN §11.2。

## EC-262 · Geometry EMA 早期双池化 VJP 的非零概率支持与有界精确点积复用

- 输入：v4.1.261，Git `3b52dd3df69dbe4d26e8b6b3799dd32611461bcd`，输入 ZIP SHA256 `d033baeefe5a126208097100ab9486459244482d9c0ca1fe2fb8e6752dcdc8e6`。
- 输出：v4.1.262；本轮唯一正式 EC 为 EC-262，下一编号 EC-263。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

依据 DESIGN §3.3 / §8.3，自主选择 EC-245–248/261 共享精确恢复入口 `_cross_pool_residual_blocks` 的重复整数收缩问题。已选中有限源行的私有 logit VJP 为 L_i=p_i*(P*D_i-W)，D_i=Σ_t g_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i；早期特征 VJP 继续使用 EC-261 的均值商余及 direct/fusion 联合舍入。旧版每个 key 均构造 D，并在矩计算、残差计算两遍重复构造。新版按实际 FP32 存储 magnitude word 选择非零 p，正负零不产生 D，次正规数仍进入全部 P/W 和 D 计算。零 p 的 D 占位为零，因为两个调用者都在任何舍入前乘原 p；不是对原概率近似截断或重新归一化。单个 key block 覆盖当前行块时，直接复用已生成的只读 canonical D/prob bank；宽行仍按原 1024 lane 上限两遍流式计算，不缓存完整宽行。原 p/q、候选范围、完整存储概率质量、有效 count、padding、未选中位模式、商余、真实非有限源隔离、前向/JVP、普通解析高阶图、门控参数 VJP、后续整行恢复、模型结构、训练目标、配置与权重 schema 不变。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。真实双组零深度 Geometry EMA FP32 模块各有65个有效 token、2个 padding token、另一个全空 batch。用输入 Git 原版共享残差函数与新版比较，独立/共享参数模式均保持实际前向、输入梯度、pointwise bias、gate scale/bias 梯度存储位完全一致。每种模式密集概率场景3次恢复调用，精确 D 收缩处理量24→12个 key；稀疏概率场景6次恢复调用，96→24个 key。新增两项测试通过（0.936s）：独立 Fraction/RN-even 位参考涵盖非连续布局、7/1031 key 的单块/宽行、空支持块、正负零、次正规 p、非单位质量、单支持/全零支持、真实零概率高幅值消息、原候选索引、未选中值、padding，核对两个消费者的实际 D 处理量与1024 lane边界；真实双组 FP32/CPU BF16 共享/独立参数使用 p=q=(.5,.5,0,0)，65 token 中64个成对正负上游，验证解析输入 VJP、零参数梯度、实际输出及 padding。Geometry EMA 全类与真实两板三步 checkpoint forward AD 同批53项全部通过（15.907s，0失败/错误/跳过）。

| 实际双组模块 | 精确 D key 处理量（旧→新） | 前向与所比较梯度 |
| --- | ---: | --- |
| 密集/独立 | 24→12 | 逐位一致 |
| 密集/共享 | 24→12 | 逐位一致 |
| 稀疏/独立 | 96→24 | 逐位一致 |
| 稀疏/共享 | 96→24 | 逐位一致 |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_supported_key_bank`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_bank_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只改变已选中有限源的精确恢复资源；不扩大候选、不保证全域正确舍入。新增存储支持索引可能导致 CUDA 同步，稀疏 gather 与密集路径的实际成本仍须实测；宽行仍重算非零支持的 D。所记录的是精确 D 的 key 处理量减少，不等于整网加速、真实候选率、显存或吞吐改善。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规概率、支持索引、跨块进位及最终 RN-even、密集/稀疏/宽行资源、默认容量与长序列、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎与非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-261 原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、原技术/数据规范、正式整体施工方案、正式和 smoke 配置、依赖、联调样例及既有生产代码/测试。统一实机验证按 README §7 / DESIGN §11.2。

## EC-261 · Geometry EMA 早期双池化特征 VJP 的精确均值商余复用

- 输入：v4.1.260，Git `ce118d3066a53751ac9ef0cf7ffd66c091197ec7`，输入 ZIP SHA256 `0a12e1e3e943cc70fc6f75a73b9af7078714d57377630313c821eb7b638136ea`。
- 输出：v4.1.261；本轮唯一正式 EC 为 EC-261，下一编号 EC-262。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

EC-261 自主选择 EC-246–248 的生产精确恢复资源问题，依据 DESIGN §3.3 / §8.3。在 `_cross_pool_feature_values` 中，原已选中有限源梯度 G_it=s*p_i*(P*D_i-W)/count+s*q_i*g_t+c_t*f_it，D_i=Σ_t g_t*m_it；不含 scale 或 fusion 的调用仍保留原语义。原实现逐选中 token 把 direct/fusion 乘存储 count，再与同一 key 的均值分子合并并做整数长除法。本轮保留全 key 的精确 P/W 矩，按实际候选 mask 的 key 支持构造紧凑 mean bank，只对有选中 token 的 key 按原存储 count 的24位有效数精确除一次，保存带符号整数 floor 与非零余数标志。每个 key 使用实际 count 偏置指数 E：商单位为 2**(-596+150-E) 或含 scale 时 2**(-745+150-E)，对应 direct/fusion 单位为 2**-298 或 2**-447；通过逐 lane 整数移位及唯一索引 scatter_add 对齐，不再逐 token 乘 count 或长除法。负均值非整商向下取整，最终跨零时复用 EC-257 的 `_round_fp32_radix_floor` 保留符号、guard/sticky 和 RN-even。原候选范围、完整原存储概率质量（含次正规数）、有效 count、padding 与未选中值位模式、1024 lane 和原 token 分块、真实非有限隔离、前向/JVP、普通解析高阶图、门控参数 VJP、EC-250–260 后续整行恢复、正式模型结构、训练公式、配置与权重 schema 均不改变。

### 实际功能回归

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。在真实双组零深度 Geometry EMA FP32 模块（65 个有效 token、2 个 padding token、另一个全空 batch）中，共享与独立参数模式均比较原 v4.1.260 生产恢复函数与新版；每种模式两个恢复调用各有260个候选 lane、4个候选 key，总长除法处理量由520个 lane 降为8个 key，实际前向、输入、pointwise bias、gate scale/bias 梯度存储位逐位一致。另用六个 batch/group 行、137 token、混合实际/合成存储 count、带或不带 scale/fusion 四种路径直接比较原/新恢复函数，输出（含未选中值）全部逐位一致。新增2项真实功能测试通过（0.858s，退出0），独立 Fraction/RN-even 位参考覆盖非连续布局、非单位概率质量、次正规概率和消息、负舍入零、跨零抵消、真正最终上溢、正负及零 scale、不含/含 fusion、稀疏候选及 padding、混合存储 count（包括2**24以上的合成计数）、强制跨 token 块且验证每个选中 key 只除一次。实际共享/独立模块梯度与解析参考通过。Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批51项全部通过（14.897s，退出0，0失败/错误/跳过）。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响实际 unittest 结果。

| 实际双组模块 | 候选梯度 lane | 长除法处理量旧→新 | 前向与全部梯度 |
| --- | ---: | ---: | --- |
| 独立参数组 | 520 | 520→8 | 逐位一致 |
| 共享参数组 | 520 | 520→8 | 逐位一致 |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_quotient_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮仅改变早期已选中有限源精确恢复的计算资源，不扩大候选范围或保证全域正确舍入。全 key 概率矩仍须完整计算；紧凑索引、key 支持归约、逐 lane 整数移位、scatter_add 和 floor 借位新增开销，只有一个候选 token 的 key 未必更快；额外非零索引可能引起 CUDA 同步。记录长除法处理量的减少，不宣称整网加速、实际候选率、显存或吞吐收益。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、跨设备整数索引/进位/长除法/最终 RN-even、混合存储 count、稀疏和密集候选资源、默认容量/长序列、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-260 全部原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、原技术/数据规范、正式整体施工方案、正式和 smoke 配置、依赖、联调样例及既有生产代码/测试。统一实机验证按 README §7 / DESIGN §11.2。

## EC-260 · Geometry EMA 精确恢复的零门控 token 分区

- 输入：v4.1.259，Git `3b5aed6e7a761bacb52f9aeea2ef3847ef716082`，输入 ZIP SHA256 `3accd748ea913db4fd5389df0d896bdabc12c305cdb4cc646834e87d81fc59a1`。
- 输出：v4.1.260；本轮唯一正式 EC 为 EC-260，下一编号 EC-261。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

EC-260 自主选择 EC-259 后已选中有限源行的冗余宽整数计算，依据 DESIGN §3.3 / §8.3。沿用 G_it=s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it，D_i=Σ_t h_t*m_it。复用候选筛选已计算的存储位级结构活跃掩码：若所有通道的上游为零或 A/Z 数值相等，则该 token 的 h_t 严格为零；正负零视为相等。公共消息预检仅检查有效且结构活跃的 token，未贡献 D 的 token 不再阻碍公共项消除。每个原128-token块仅对结构活跃 token 构造44-limb 门控银行；规范化后按整数银行非零判定进一步去除精确跨通道抵消及存储斜率为零的 h_t，保留任何非零整数尾数（包括单独舍入 FP32 会为零的 h_t）。第一遍 D 收缩仅消费非零 h_t；第二遍按原 token 身份分别恢复非零 h 的 mean/direct/fusion 与零 h 的 mean/fusion，无竞争均值时零 h 仅计算融合项。原有效 count、全部 p/q 存储支持、mean 的 floor/余数、最终 RN-even、padding 不写回、128-token/1024-lane 计算约束和两遍流式结构保持。无候选范围扩张，不修改前向/JVP、门控参数 VJP、普通高阶解析图、模型结构、训练公式、配置或权重 schema。

### 实际功能回归

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。原 v4.1.259 与新版实际双组零深度 Geometry EMA FP32 模块各执行共享/独立参数两种模式，每例257个有效 token，含非零上游但精确零通道收缩。在所比较的竞争均值场景，每种模式宽整数 token bank 调用18→18，处理 token lane 1542→18；公共均值场景调用12→8，lane 1028→8。四例实际前向、输入梯度、pointwise bias、gate scale/bias 梯度合并字节 SHA256 新旧完全一致。新增两项功能测试及 EC-259 公共均值测试合计3项通过（1.029s），独立 Fraction/RN-even 位参考覆盖非单位 p、次正规 p/q、正负零、真正竞争、跨块 padding、结构零、精确跨通道零、存储斜率零、极小非零 h 放大恢复、零 h token 的非零均值/融合及负舍入零。真实共享/独立模块逐 token 输入 VJP 参考通过。Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批49项全部通过（15.900s，退出0，0失败/错误/跳过）。宿主无关 spreadsheet warmup 警告未影响实际 unittest 结果。

| 共享参数 | 公共均值 | bank调用旧→新 | lane旧→新 | 合并输出SHA256（新旧相同） |
| --- | --- | ---: | ---: | --- |
| 否 | 否 | 18→18 | 1542→18 | `06dbd3f19730bbebcd0bc9b41e633a20efb9996b3a7006d1968c45fa4ee805f3` |
| 否 | 是 | 12→8 | 1028→8 | `7645f6f689822e707817201040c0bc5dab8ccbd0009a7858c7cca01a679ff04e` |
| 是 | 否 | 18→18 | 1542→18 | `462b82fe7eb320c7e7e7006c0677dba2abf2330bddf68365e6459040c2af6cd6` |
| 是 | 是 | 12→8 | 1028→8 | `4b8e6224c91409d99735a733f5b09d475cbbf4f06d19ac7e8b96f939450e3ef6` |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_exact_zero_token_partition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_tokens_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮为已选中有限源精确恢复的资源整改，不修复候选覆盖之外的精度问题，也不使用近似稀疏化。原有效 token 仍全部写回完整梯度，竞争均值仍须按全有效 count 和精确余数计算。稀疏路径新增索引分区、整数零判定和少量 gather；可能引起目标 CUDA 同步，密集候选行不一定减少总耗时，未实测端到端加速、实际稀疏率、设备峰值显存或训练吞吐。目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、零银行与原索引/RN-even 一致性、默认容量/长序列资源、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 原限制不变。未重跑全量 test_core、完整 CLI/训练引擎和非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-259 全部原有效待验、历史证据及 P0–P5 状态保留。

完整 Git 历史、原技术/数据规范、正式整体施工方案、正式与 smoke 配置、依赖、联调样例及既有生产代码/测试继续保留。统一实机验证按 README §7 / DESIGN §11.2 进行。

## EC-259 · Geometry EMA 竞争私有均值的精确公共项消除

- 输入：v4.1.258，Git `23410ccca234c094f52d05e2d0d728eba54d619d`，输入 ZIP SHA256 `c4bba8ea9b7674bfd24629f3fece5e5d029757dcb221ef42c162fa5a2c81a491`。
- 输出：v4.1.259；本轮唯一正式 EC 为 EC-259，下一编号 EC-260。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

EC-259 自主选择 EC-258 后已选中有限源行的实际重复计算问题，依据 DESIGN §3.3 / §8.3。原梯度 G_it=s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it，D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i。只要实际非零 p 支持的全部 D_i 完全相同，私有均值项严格为零，即使存储概率质量 P 不等于1。原 EC-255 只识别零 scale 或不足两个支持 key，多个支持 key 的公共消息仍执行完整 D/概率矩/mean bank 和整数长除法。新增 `_gate_mean_messages_common`：仅对已选中、有限源且至少两个存储非零 p 的行，在真实有效 token 与原 key 索引上，以存储 FP32 整数位比较公共消息；正负零相等，不使用浮点差值或近似阈值。按128 token、最多65536个 key-token 比较元素分块，遇到首个不同块即返回。若公共消息成立，复用 EC-255 的单遍 direct/fusion 恢复，跳过全部均值银行及除法。若消息不同，保留原 EC-256 的精确 D 收缩；在规范化的54-limb 有符号整数银行上检查所有支持 D 的精确相等，相等时同样跳过后续 P/W、均值商余、count 指数读取及长除法；不同则原 EC-257 商余路径完整执行。保留次正规支持、非单位概率质量、padding、原分块/索引、最终 RN-even、真实非有限隔离、候选筛选、前向/JVP、门控参数 VJP、普通解析高阶图、模型结构、训练公式、配置和权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。在未修改的实际 v4.1.258 双组零深度 Geometry EMA 模块使用 EC-258 的有限抵消场景，共享及独立组各有4个已选中恢复行；每行原长除法处理2个 key、调用 token bank 两遍，本轮每行降为0个长除法 key、1遍 token bank；完整前向和所有输入、pointwise bias、gate scale/bias 梯度存储位模式新旧完全一致。新增两项功能测试（0.727s，退出0），独立 Fraction/RN-even 位参考覆盖稀疏非单位 p、存储最小次正规 p/q、正负零、非支持消息、padding、跨128 token 分块、不同消息但负值精确 D 相等、巨大公共 D 与最小次正规差异仍有真实竞争、直接及融合项、共享/独立真实双组模块。独立真实模块回归还强制跳过公共消息预检，验证精确 D 相等后的第二路径输出逐位一致。Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批47项全部通过（14.114s，退出0，无失败/错误/跳过）。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告未影响实际 unittest 结果。

| 实际双组模块 | 恢复行数 | 长除法 key 总数（旧→新） | token bank 总调用（旧→新） | 前向与全部梯度 |
| --- | ---: | ---: | ---: | --- |
| 独立参数组 | 4 | 8→0 | 8→4 | 逐位一致 |
| 共享参数组 | 4 | 8→0 | 8→4 | 逐位一致 |

执行入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_common_mean_recovery`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_common_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 边界与累计待验

本轮只优化已选中有限源行的严格数学零均值，不扩大候选恢复范围，不丢弃任何非零 p/q 或使用近似阈值。公共消息扫描每块可能引起 CUDA 同步；非公共消息有额外的首个差异比较，D 相等判断也增加一次整数比较/同步。密集真实竞争行未减少原数学计算；消息不公共但 D 相等时仍需原第一遍 D 收缩。仅记录实际生产调用次数变化，不宣称 CPU/GPU 吞吐或端到端加速；真实共同消息/等 D 出现率、同步、峰值显存、吞吐、默认容量及长序列资源待实测。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、整数位比较、规范化有符号 D 银行及 RN-even 设备一致性、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。上游已失位、下游 BF16/梯度累积精度、极端高阶 AD 与 torch.func/vmap 的原限制不变。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-258 全部原有效待验、历史证据及 P0–P5 状态保留。

保留完整 Git 历史、正式配置、设计、源码、联调样例、既有测试与历轮施工证据；本轮未改变正式规范。统一目标实测顺序仍按 README §7 / DESIGN §11.2。

## EC-258 · Geometry EMA 门控仿射中间上溢后的有限抵消梯度恢复

- 输入：v4.1.257，Git `25137d5a1c4ea2a393d07ea6e643bb8a7b773d78`，输入 ZIP SHA256 `12f6fd3fd2ee2d8ce7b0ce6e96912bbb25c94e21bfdd7148da91a06247e0319b`。
- 输出：v4.1.258；本轮唯一正式 EC 为 EC-258，下一编号 EC-259。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

EC-258 自主选择 EC-257 后仍存在的生产梯度错误，依据 DESIGN §3.3 / §8.3。正常有限局部 dlogit 与有限 gate_scale 的乘积先上溢，EC-248 可从原存储 dlogit、scale、q 等恢复有限最终特征 VJP，但 EC-251 的相对抵消筛选使用已溢出的 |q*(s*dlogit)|，非有限 peak 被排除，因而漏掉局部 dlogit 舍入前的有效低位。新增 `_gate_feature_wide_affine_cancellation_rows`：只对正常活跃 dlogit 的仿射乘积上溢、尚未选中且原源有限的行，按最多32行、目标262144特征元素分块（超预算单行完整处理），将 |q*s*dlogit|×2**-18 表示为独立二进制尾数/指数并与有限最终幅值比较。用 q 原存储 FP32 位解码24位有效数和指数，保留非零次正规概率，排除正负零支持、无效 token 和已选中行；不要求物理单位的中间乘积或风险阈值可表示。符合风险的整行继续使用 EC-250–257 原整数恢复、存储 count 及精确商余复用，直接由原通道收缩、斜率、scale、p/q、mean 和融合因子一次 RN-even 写回。不改变普通相对筛选、最终上/下溢及均值竞争筛选的已有覆盖，保留前向、JVP、参数 VJP、普通解析高阶图、正式模型结构、训练公式、配置和权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，OMP/MKL/OpenBLAS=2。在未修改的实际 v4.1.257 双组零深度 Geometry EMA FP32 模块复现：A=0，Z=-2**-125，p=q=[.5,.5]，scale=2**127，bias=4，logit=0，上游两通道为 [-FP32_max,-2**103]，真实局部 h=2-2**-24，存储 dlogit=2，仿射乘积为 Inf，但最终梯度有限。原输入与独立点式 bias 梯度第一通道为 2**103，修复后为 2**102；第二通道从 2**127 恢复为 2**127-2**103。负号组对应反号，共享参数按原方式归约。原模块复现和修复后的实际 CPU 结果均已观察到。 新增2项功能测试（0.661s，退出0），覆盖独立 Fraction/RN-even 位参考、正负 h/scale、不同 q 支持和概率质量、非连续布局、真实共享/独立组、padding、普通未抵消宽范围、零 scale、非有限及活跃无效源隔离；独立筛选还核对存储最小次正规 q、正负零支持、阈值等号、超阈值、非有限最终值及有效候选排除。实际 Geometry EMA 全类与真实两板三步 checkpoint forward AD 同批45项全部通过（14.852s，退出0，0失败/错误/跳过）。宿主无关 spreadsheet runtime warmup 和 Torch JIT 弃用警告未影响 unittest 实际结果。

执行入口：

```text
tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_wide_affine_cancellation
tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_wide_affine_cancellation_real_geometry_ema
tests.observation_encoder.TestGeometryEMA
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮只修复有限正常局部 VJP 的仿射乘积上溢导致相对抵消漏选的缺口；风险阈值仍为启发式，不是全域正确舍入保证。新增 token 级上溢标识、候选行索引及候选分块指数/尾数比较；普通训练额外开销、极端候选率、设备同步、峰值显存与吞吐未经实测。目标 Windows/Python3.11/CUDA FP32/BF16、次正规概率/FTZ、指数比较和原整数恢复设备一致性、默认容量/长序列、真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 继续累计待验。不恢复已失位的上游存储因子或下游 BF16/梯度累积精度，不宣称极端高阶 AD、torch.func/vmap、性能或学习质量已验收。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-257 的全部原有效待验和 P0–P5 状态保留。

保留完整 Git 历史、正式配置、设计、源码、联调样例、既有测试与历轮施工证据；本轮未改变正式规范。统一目标实测顺序仍按 README §7 / DESIGN §11.2。

## EC-257 · Geometry EMA 竞争私有均值的精确商余复用

- 输入：v4.1.256，Git `59f556d26206195f5bf6989cab6f171222a2c2f6`，输入 ZIP SHA256 `b5567cf1811b31ebfe391d4f8da3ef95800cde9cd5aafea56d52bffbda43ba07`。
- 输出：v4.1.257；本轮唯一正式 EC 为 EC-257，下一编号 EC-258。
- 生产修改：`rgformer/_fp32_words.py`、`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

EC-257 接续 EC-256 已选中有限源竞争行的实际重复计算问题。依据 DESIGN §3.3 / §8.3，原特征 VJP 为 G_it=s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it，D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i。私有均值项与输出 token 无关，但 EC-256 对每个非零 p key 的每个有效 token 都将 direct/fusion 乘 count、拼接78-limb 分子并执行整数长除法。本轮从 `_fp32_words.py` 提取共用无符号长除法与规范化 magnitude 舍入入口，新增 `_round_fp32_radix_floor`，在 `_gate_feature_row_values` 中只对每个 p 支持 key 的原精确均值分子按存储 FP32 count 的24位 significand 除一次；保存有符号整数 floor 与非零分数余数标志，不存储先舍入的浮点均值。若 count 的偏置指数为 E，商单位为 2**(-1490+150-E)，direct 的 2**-1192 和 fusion 的 2**-298 均可整位精确对齐。两项不再乘 count；每 token 仅做整数拼接和最终 RN-even 舍入。由于两项是商单位中的整数，分数部分不变；负总值且余数非零时对整数幅值减一并保留 sticky 与原负号，正确处理跨零抵消、精确/非精确中点、负舍入零和真上溢。原 count 浮点存储语义、次正规 p/q、128-token/1024-lane 分块、非零 p 分区、两遍 token bank、padding 不写回、无竞争快路径、候选与非有限源保护、前向/JVP/参数 VJP、普通解析高阶图、正式结构/配置/训练/权重 schema 均保持。全局持久空间仍为 O(keys) bank，不建立全 token limb 缓存。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用，unittest OMP/MKL/OpenBLAS=2。在同一 CPU 进程以实际输入 v4.1.256 函数与新版函数先 warmup 后各做一次带调用计数的定向比较，固定 seed 257–260，含尾部/正常门控斜率、次正规 q、稀疏/密集支持和非有效 token。16 key、129 有效 token、稀疏 p：长除法 lane 387→3，0.0434s→0.0369s；64 key、129 有效 token、稀疏 p：长除法 lane 387→3，0.0505s→0.0462s；16 key、129 有效 token、密集 p：长除法 lane 2064→16，0.0560s→0.0381s；16 key、256 有效 token、密集 p：长除法 lane 4096→16，0.0861s→0.0581s。四例完整输出 FP32 位模式（含未写 padding）新旧完全相同。局部单次带计数计时不代表端到端吞吐。新增独立 Fraction/RN-even 位参考测试，覆盖 count=1/3/4/129/16777219/2**40/2**63 的存储除数表示（后三者仅为整数舍入核合成测试，不构造相应容量的网络），正负商及余数、跨零、跨 limb 借位、精确及非精确中点、正负次正规/零及上溢。在生产选中行恢复函数中另测 count=3/4/5、半最小次正规两侧、正负 scale、非零/零 p 和 q 支持、padding，断言每个支持 key 只除一次。EC-255/256 旧资源断言更新为新实际除法入口，原独立数学位参考、零支持及两遍扫描断言保持。新增专项与前两轮专项共3项通过（0.726s）；最终 Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批43项全部通过（15.298s，退出0，0失败/错误/跳过）。宿主无关 spreadsheet warmup 和 Torch JIT 弃用警告未影响结果。

四组定向输出的共同 SHA256（原/新版本各自一致）：

| key 数 | 有效 token | p 支持 | 输出 SHA256 |
| --- | --- | --- | --- |
| 16 | 129 | 稀疏 | `f9bba7ecbdebebfc34c7fb58d70c0b4022ff6818639786efb2e9081bc4b08b6d` |
| 64 | 129 | 稀疏 | `0b096d2ff19518510d8a000bde23259fe989e8ea4cde9fb5609b025c8a7724a4` |
| 16 | 129 | 密集 | `870b89661a3a6f31911eee7052743bfb6b1f640e6c7e321efd66ca41209a328e` |
| 16 | 256 | 密集 | `a0f506b6558e2cf894e8752266f642a20d51703de6db94c279b404e8bb8768a0` |

新增测试：`tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_mean_quotient_reuse`。

回归命令：`python -m unittest -v tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`。

### 未验与限制

本轮只改变已选择有限源行的精确整数恢复实现，不改变候选覆盖或恢复此前已丢失的上游/下游精度。商余复用新增每竞争行一次读取真实存储 count 指数的 `.item()` 设备同步、每支持 key 一个余数标志及最终有符号 floor 的借位处理；短 token 行未必降低总开销，不能由 CPU 局部计时推断 GPU 或完整训练收益。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、整数除法、进位/借位、最终 RN-even/负零与共享除法入口设备一致性、实际候选率、同步、峰值显存/吞吐、默认容量/长序列继续累计待验。未重跑全量 test_core、完整 CLI/训练引擎和非 EMA 完整 Observation/SpatialAttention/Hierarchy；真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及 EC-01 至 EC-256 原有效待验全部保留。

---

## EC-256 · Geometry EMA 稀疏竞争私有均值的精确 VJP 分区恢复

- 输入：v4.1.255，Git `89f4389f222c207fc001b079cebe82c0640c9f59`，输入 ZIP SHA256 `2b2719a14a7485550b14613e2e74160bb1866e1fee3461cd342a7e93997f77bc`。
- 输出：v4.1.256；本轮唯一正式 EC 为 EC-256，下一编号 EC-257。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3。

### 生产问题与实现

EC-256 延续 EC-255 的严格零均值快路径，处理至少两个非零存储概率且 scale 非零的竞争行。依据 DESIGN §3.3 / §8.3，原公式 G_it=s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it，其中 D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i*D_i。对 p_i 为存储正负零的 key，第一项严格为零且不参与 P/W，原实现仍为其计算 D、概率矩、78-limb mean 和每有效 token 的整数长除法。改为以存储整数位构造非零 p 的原始 key 索引（含次正规数），只对这些 key 建立54/78-limb bank、归约原存储概率矩及执行原 count 长除法。其余 key 按 q 的实际支持分为 direct+fusion 和 fusion-only，复用 EC-255 60/21-limb 精确恢复，提取 `_gate_feature_direct_block` 共享实现；竞争行的两类路径共用第二遍 h*s token bank，不新增第三次扫描。保持128 token / 1024 key-token lane 分块，不预先 gather 完整 token 矩阵；所有输出按原 key/token 索引回写，padding 不改写，原 count、概率质量、原存储因子与最终 RN-even 舍入不变。全支持行仍执行原数学，零 scale/单支持行仍走 EC-255 路径。保留候选选择、有限源保护、真实溢出/有符号次正规与零、普通解析高阶图、前向/JVP、门控参数 VJP、网络结构、配置、损失及权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，CUDA 不可用。固定 seed=256，131 token 中129有效，稀疏 p 有3个非零存储概率（包括2**-149），q 部分重叠且另有次正规支持。原 EC-255 与 EC-256 真实恢复函数先 warmup 后定向带调用计数单次运行：16 key 的 bank 乘积处理行数8433→1944、长除法 lane 2064→387、0.1088s→0.0665s；64 key 的对应数值33345→1944、8256→387、0.3076s→0.0849s；16 key 全支持对照的两计数8433/2064不变（0.1101s→0.1089s）。三例完整输出字节 SHA256 各自新旧相同，包括未写 padding。局部单次计时不是端到端性能或真实稀疏率测量。新增独立 Fraction/RN-even 位参考覆盖稀疏/密集 p、非连续原 key/token、非单位存储质量、signed zero、次正规 p/q、q 重叠/不相交/全零、正负 scale、两种斜率、真实上溢及融合下溢、跨128 token 与1024 lane 分块、padding 不变，精确核对长除法处理 lane 数等于非零 p 数×有效 token 数，token bank 只做两遍扫描。最终 Geometry EMA 全类及真实两板三步 checkpoint forward AD 同批42项全部通过（23.082s，退出0，无失败/错误/跳过）。宿主无关 spreadsheet warmup 与 Torch JIT 弃用警告未影响实际 unittest 结果。

新增测试：`tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_competing_mean`。

回归命令：`python -m unittest tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`。

### 未验与限制

本轮仅优化已选中有限源行的严格零 p 项，不丢弃任何非零概率，不引入近似阈值；普通候选风险启发式、源因子已失位、下游 BF16 转换、极端高阶 AD 和跨 micro-batch/优化器累积的原限制不变。新增支持索引与 gather/scatter 有开销，密集支持行不减少整数运算，CPU 小行局部测量不得外推 GPU 或训练吞吐。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规支持、整数进位/舍入/长除法设备一致性、实际稀疏率、索引与设备同步、峰值显存/吞吐及默认容量/长序列资源集中待验。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；真实数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及 EC-01 至 EC-255 原有效待验全部保留。

---

## EC-255 · Geometry EMA 无竞争私有均值的精确 VJP 快路径

- 输入：v4.1.254，Git `fd74092f4fe399304b9a0b28102ce0741a5817dd`，输入 ZIP SHA256 `24e8c155c3698790b681263d00e90b0e554883f67f4e03528ddc08cf60abb181`。
- 输出：v4.1.255；本轮唯一正式 EC 为 EC-255，下一编号 EC-256。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3，保留原数学和运行契约，消除精确恢复中严格恒零项的冗余资源消耗。

### 生产问题与实现

EC-255 针对 EC-250–254 已选中有限源行的实际资源问题：当存储 scale 为正负零，或私有 Softmax p 的实际非零支持不足两个 key 时，私有均值项 s*p_i*(P*D_i-W)/count 严格为零。旧版仍计算所有 key 的 token 收缩、概率矩及 78-limb 分子长除法。新增 `_gate_feature_no_mean_values`，以存储整数位判定零（保留非零次正规支持），仅在上述严格代数条件下跳过全部均值工作和计数长除法。按另一池化 q 的实际支持划分 key；支持 direct 的 lane 将 s*q_i*h_t（2**-1192 单位）与互补融合 c_t*g_it（2**-298 单位）对齐于 60-limb 有符号整数 bank 后一次 RN-even 舍入；fusion-only lane 只需 21-limb 二因子乘积恢复。无 direct 支持则不构造 token 斜率 bank；有效 token 仍按128分块、每个 key/token bank 最多1024项，padding 不写回。至少两个非零 p 且非零 scale 的原竞争均值路径完整保留。保持 EC-250–254 候选选择、有限源/无活跃 padding 保护、真实 Inf/有符号次正规及零、普通解析及高阶梯度图、原前向/JVP/参数 VJP、网络、正式配置、训练公式和权重 schema。

### 实际功能回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、OMP/MKL/OpenBLAS=2、CUDA 不可用。旧版与新版同一 CPU 定向已选中行（129 token，其中128有效，16或64 key，单支持 p/q，非零 scale，固定种子、先 warmup 再单次带调用计数测量）的输出 FP32 字逐位完全相同。16 key：有符号 bank 乘积调用12→2、长除法2→0、0.0488s→0.0122s；64 key：乘积调用36→2、长除法8→0、0.1636s→0.0219s。时间为局部单次观察，不是端到端吞吐结论。新增独立 Fraction/RN-even 位参考覆盖7个不同支持/scale 行、129有效 token 跨块、非连续布局、非单位存储质量、signed zero、次正规 p/q、两种斜率、真实上溢与融合下溢、无 direct 支持、padding 未改写；验证第二个次正规 p 仍进入竞争均值原长除法。新增专项1项通过（0.433s），Geometry EMA 全类与真实两板三步 checkpoint forward AD 直接相关回归41项全部通过（17.891s，0失败/错误/跳过）。Torch JIT 弃用警告不影响本轮测试。

新增测试：`tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_structurally_absent_mean`。

回归命令：`python -m unittest tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`。

### 未验与限制

本轮只优化严格无竞争均值的已选中行；一般多支持均值保留原路径，普通候选筛选仍可能保守多选，新增支持检测与索引也有成本。CPU 小行局部计时不得外推默认容量、CUDA 或完整训练。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、整数舍入设备一致性、稀疏支持实际出现频率、同步/索引/峰值显存/吞吐及默认容量和长序列需实测；上游已失位、下游 BF16 转换、极端高阶 AD 与跨 micro-batch/优化器累积原边界不变。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy。真实数据库学习、正常 EOS、TensorBoard、第三方 PLY、完整 P5 与 EC-01 至 EC-254 现行有效待验继续累计，不要求逐轮分散验证。

---

## EC-254 · Geometry EMA 门控特征 VJP 最终下溢边界的精确恢复

- 输入：v4.1.253，Git `734789e736c40fe513cbc79f2aa3330d16331212`，输入 ZIP SHA256 `ba6173324f4fb71b5e5f21a13e45a4a9d2c9f28c77efa75dd0d35e3e449813c4`。
- 输出：v4.1.254；本轮唯一正式 EC 为 EC-254，下一编号 EC-255。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3 / §8.3，保留原数学和运行契约。

### 生产问题与实现

EC-254 修复 EC-253 未覆盖的最终下溢舍入断点：正常局部 dlogit 先舍入后再乘 gate scale、私有池化并加互补融合，即使最终 FP32 次正规值可表示，也可能误舍入为零或相邻次正规值。新增 `_gate_feature_lower_range_rows`，在既有有限源、活跃正常 dlogit、非零 scale 及无活跃 padding 约束内，对最终绝对幅值低于 2**-125（含零、次正规及首个正常 binade）的有效 lane 检查实际直接池化依赖（活跃 token 与非零 q）或私有均值竞争依赖（非零 p 支持至少两个 key 且活跃正常 token 的支持消息端点不同）。用存储整数位比较端点，避免差值运算的额外下溢，正负零视为相同；筛选按最多32行、目标262144特征元素分块，单行超预算仍处理完整行。复用 EC-250 的 44/54/62/78-limb 原存储因子整数恢复、两遍 token 扫描、带 sticky 余数长除法和最终一次 RN-even FP32 舍入。保留 EC-250–253 原有选择、前向、JVP、EC-249 参数 VJP、普通解析高阶图、模型结构、训练公式、配置及权重 schema。

### 实际功能回归

原始真实双组 Geometry EMA FP32 模块取最小次正规 scale=2**-149，正常局部 h=1.5-2**-32 / 2.5+2**-32 分别舍入为 1.5/2.5；两条目标特征梯度均误舍入为 2*2**-149，新版分别恢复为 1*2**-149 与 3*2**-149，输入和独立点式 bias 梯度均恢复。共享组保持真实参数归约。独立 Fraction/RN-even 位参考覆盖零到最小次正规、正负、精确 ties-to-even、私有均值单独路径、非连续布局、padding、零 scale、普通范围、真实非有限及活跃无效源隔离，真实双组共享/独立模块的 mean-only 梯度由 ±2 个单位恢复为 ±1 个单位（共享参数归约为两倍）。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、OMP/MKL/OpenBLAS=2、CUDA 不可用。新增2项专项同批通过（1.401s）；初次40项组合回归的5个失败均为 EC-252 历史反事实：新增筛选也恢复了其故意保留的旧零梯度。仅在模拟旧版时禁用新增筛选，原生产分支和原断言保持；最终 Geometry EMA 全类加真实两板三步 checkpoint forward AD 同批40项全部通过（17.354s，退出码0，0失败/错误/跳过）。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响 unittest 实际结果。

新增测试：
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_lower_range`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_lower_range_real_geometry_ema`

回归命令：`python -m unittest tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`。

### 未验与限制

本轮筛选是绝对范围风险启发式而非全域误差界；可能保守多选，尤其是数学上恰好为零的竞争 lane。增加普通反向低幅值归约及候选分块筛选、私有均值支持极值比较；实际候选率、同步、峰值显存和吞吐需目标设备实测，不宣称加速。不恢复上游已舍入因子、设备 FTZ 已失位或下游 BF16/低精度转换及梯度归约造成的表示损失，不承诺极端高阶 AD、torch.func/vmap 或跨 micro-batch/优化器累积恢复。目标 Windows/Python3.11/CUDA FP32/BF16、次正规/FTZ、整数进位长除法设备一致性、默认容量及长序列资源、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY、完整 P5 继续累计待验。未重跑全量 test_core、完整 CLI/训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy；EC-01 至 EC-253 原有效待验、历史证据和 P0–P5 状态全部保留。

历轮历史证据保留如下。

## EC-253 · Geometry EMA 门控特征 VJP 最终上溢边界的精确恢复

- 输入：v4.1.252，Git `f05b846d7af22bf44f89d93a6c99f211bd6354f0`，输入 ZIP SHA256 `b2cf44dd72dd91769c48b8ad0252a3021dce8cdd7cb8b511eb6072946607ffa6`。
- 输出：v4.1.253；本轮仅一项正式 EC，下一编号 EC-254。
- 生产修改：`rgformer/_softmax_contraction.py`；功能回归：`tests/observation_encoder.py`。
- 设计依据：正式 DESIGN §3.3、§8.3，保留原有数学与运行契约。

### 生产问题与实现

本轮自主选择已经在原始生产模块中复现的缺陷：即使局部 dlogit 为正常有限 FP32，先舍入再合并 gate scale、私有 masked mean/softmax 及互补融合项，仍可能在最终特征 VJP 上错误地产生 Inf/NaN，或将真正的上溢保留为有限值。新增最终上溢候选筛选：复用现有幅值工作区，仅对达到 0x7f7fffbf 幅值字阈值的有效输出行检查直接池化支持及私有均值竞争支持，在有限输入、正常活跃 dlogit、非零 scale 等既有约束内选择需要恢复的行。分块候选检查最多 32 行，目标 262144 特征元素（至少一行）；复用 EC-250 的存储因子整数恢复及最终一次 RN-even FP32 舍入。保留 EC-250/251/252 原有筛选、普通解析高阶路径及真实溢出语义；不截断梯度、不改变网络、前向、JVP、门控参数 VJP、正式配置、损失或权重 schema。

### 实际功能回归

原始实际双组 Geometry EMA 中，正常局部 h=2*(1-2**-46) 舍入为 2，scale=2**127 时出现错误 Inf；恢复后精确得到 FP32 最大有限值 0x7f7fffff（3.4028234663852886e38）。独立正负号、共享相反梯度抵消（NaN→0）、真正上溢（旧有限最大值→Inf）、私有均值单独路径及普通输入均有定向覆盖。新增两项专项测试最终均通过（1.103s）。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu 的 Geometry EMA 全类与真实 checkpoint forward AD 直接相关回归最终 38 项全部通过（15.757s，退出码0，无失败/错误/跳过）。初次回归的4个旧反事实子测试因新增恢复机制也修复了其故意构造的历史 NaN 而失败；仅在历史反事实分支禁用新增候选函数以隔离旧缺陷，保留原生产分支与原断言，复测通过。专项私有均值测试构造也经调整，以区分既有恢复与本轮新增路径。

新增测试：
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_upper_range`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_upper_range_real_geometry_ema`

回归命令：`python -m unittest tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`。

### 未验与限制

未重跑全量 test_core、完整训练/CLI、非 EMA 完整 Observation/SpatialAttention/Hierarchy。目标 Windows/Python 3.11/CUDA、FTZ 与极端整数恢复设备一致性、BF16 极值在后续 dtype 转换或归约中的范围限制、正常容量候选率、显存/吞吐、真实数据库学习、正常 EOS、TensorBoard、第三方 PLY 及默认容量性能继续累计待验。新增筛选为上溢风险候选而非全域误差保证，可能保守多选；不修复上游已经丢失的数值或下游 BF16 表示范围，不宣称整体学习质量或速度改善。

历轮历史证据保留如下。

## EC-252 · Geometry EMA 私有均值内部竞争的门控梯度恢复

**状态：** 正式生产源码施工完成；定向 Linux CPU 功能通过，目标设备及真实数据待统一验证。输入 v4.1.251，Git `6d8cac31bbf44dc42091e018e57fb6656f81bbea`，原始 ZIP SHA256 `c8c895431f6b8991fbe7970826b1099998b649cc5ddf14b9f74b71f6de84a496`。

### 缺陷复现与生产实现

EC-252 修复 EC-251 已明确的私有 masked mean / Softmax 内部抵消遗漏：正常 dlogit 的舍入低位可能在 token 点积或竞争 key 的中心化归约中成为唯一有效残差，即使两个直接贡献均为零，旧选择器也不会恢复。真实 Geometry EMA 双组共享/独立 FP32、CPU BF16 模块中，A 分支 key0 在第二个有效 token 的旧零 VJP 恢复为 -255*2**-29（独立组反号）；对应单组 pointwise bias 梯度由 +2**-25 改为 -494*2**-29，方向纠正，共享组为两倍。保留原前向/JVP、EC-249 门控参数 VJP、普通解析高阶图、模型结构、配置、训练公式与权重 schema。

依据 DESIGN §3.3 / §8.3，原精确恢复仍计算 h_t=Σ_c g_tc(z_tc-a_tc)f_t**k、D_i=Σ_t h_t*m_it、P=Σ_j p_j、W=Σ_j p_j D_j，最终梯度 s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it。新增 `_gate_mean_cancellation_rows`：在 EC-250/251 范围及直接抵消选择之后，仅检查其余有限、存在有效活跃正常 dlogit 且 scale 非零、至少两个非零存储概率的 batch/group 行。利用恒等式 P*D_i-W=Σ_j p_j Σ_t h_t(m_it-m_jt)，以已舍入 dlogit 构造私有均值竞争尺度 |s|*p_i*P*Σ_t |dlogit_t|*range_j(m_jt)/count；range 仅取非零概率支持的 key，token 仅取有效位置。支持 key 完全共同的消息及单支持 key 不产生此竞争。分离二进制指数与尾数，有限宽差溢出时以 2*max(|lo|,|hi|) 作保守幅度，避免先行 FP32 产品溢出/下溢；以原 2**-18 风险阈值比较每支持 key 的有效有限输出最小幅度，弱 lane 选择整行。此包络仅为 detached 筛选，不参与恢复数值；选中行复用 EC-250 44/54/62/78-limb 整数银行、两次 token 扫描、128 token / 1024 key-token lane / 65536 通道乘积分块、带 sticky 余数长除法与一次 RN-even FP32 舍入。保持真实非有限存储源、活跃无效 token、零 scale 和其他原路径语义。筛选额外 gather/屏蔽极值归约按最多32行且以262144特征元素为目标分块（单行超出时仍处理完整行）；不构造新的持久缓存，不引入设备 FP64。包络是风险启发式而非严格全域误差界：可能保守多选，不保证任意正常范围抵消或极端高阶 AD，不恢复已舍入的上游、BF16/FTZ、跨 micro-batch 或优化器误差，亦不保证下游 BF16 bias 归约恢复所有低位。实际额外筛选成本、行候选率、同步、默认容量与长序列资源待目标设备实测，不宣称加速。

- `rgformer/_softmax_contraction.py`：新增有范围保护的私有均值竞争尺度选择器，接入真实 Geometry EMA 特征 VJP 并复用既有精确恢复。
- `tests/observation_encoder.py`：增加独立存储因子参考和真实共享/独立模块的 EC-251 反事实测试。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，无 CUDA。直接运行未改输入工程真实双组模块，独立/共享及 FP32/CPU BF16 均复现 key0 点式 bias 梯度方向错误（独立组 +2**-25，共享组 +2**-24）；生产修复后同输入分别为 -494*2**-29、-988*2**-29。新增两项专项同批通过（1.039s，退出0）；Geometry EMA 全类35项加真实两板三步 checkpoint forward AD 1项同批36项全部通过（14.732s，退出0，0失败/错误/跳过）。新增测试覆盖独立 Fraction/RN-even 位参考、token 抵消与非零 D_i 间竞争、宽于 FP32 的 key 差、微小概率与宽 scale、非单位存储概率质量、正负 scale、零 scale、非连续布局、单支持 key / 共同消息、无效/非有限隔离、旧 EC-251 选择器反事实、共享/独立真实 FP32/BF16 模块、前向和 gate 参数梯度不变；组合回归包含原普通高阶 AD 与真实 checkpoint 前向 AD。真实 FP32 修复也恢复 key1 bias 的 2**-20，CPU BF16 下该低位仍被正常的下游特征舍入抹去，不把它视为本轮已恢复。未重跑全量 test_core、CLI、训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy。宿主无关 spreadsheet runtime warmup 和 Torch JIT 弃用警告未影响实际功能测试退出码。

### 边界与累计待验

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备 frexp/ldexp 与指数筛选、44/54/62/78-limb 整数进位和长除法、私有 mean 风险包络的保守候选率与 common-mode 隔离、筛选分块/临时张量、设备同步、两次 token 扫描及 A/Z 重扫成本、默认容量及长序列显存/吞吐、真实工业数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 集中待验。EC-01 至 EC-251 原有效待验和 P0–P5 状态全部保留；CPU 功能证据不替代目标设备、真实数据或学习质量验收。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_private_mean_competition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_private_mean_competition_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-251 · Geometry EMA 正常范围门控梯度的后续抵消恢复

**状态：** 正式生产源码施工完成；定向 Linux CPU 功能通过，目标设备及真实数据待统一验证。输入 v4.1.250，Git `53043d24a8798be20b5a8d8f852b3ba50e26f87f`，原始 ZIP SHA256 `f5500a330038cfac09f753f36d14fe65e888f259e648ef418a8e66f2e81859c3`。

### 缺陷复现与生产实现

EC-251 修复 EC-250 范围选择器遗漏的正常 FP32 局部门控 VJP 舍入断点。即使逐 token dlogit 正常且自身正确舍入，丢失的通道乘积/归约低位仍可能在随后私有池化与直接融合抵消后成为唯一可表示的梯度。真实双组共享/独立 Geometry EMA FP32、CPU BF16 中，两个通道的旧零梯度恢复为 ±2**-26；单通道 FP32 正常乘积反例恢复为 (1-2**-23)*2**-47。另一个纯私有 mean 与交叉消息抵消的定向反例由 0 恢复为 -2**-27。不改变原前向/JVP、EC-249 参数 VJP、普通解析高阶图、模型结构、训练公式、配置或权重 schema。

依据 DESIGN §3.3 / §8.3，保留 EC-250 的原范围风险判定及精确恢复公式 h_t=Σ_c g_tc(z_tc-a_tc)f_t**k、D_i=Σ_t h_t*m_it、P=Σ_i p_i、W=Σ_i p_i D_i，最终梯度 s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it。增加正常范围候选：存在有效且实际活跃的正常 dlogit、非零存储 scale，且某有效 lane 的完整 EC-248 梯度绝对值不超过两个直接贡献（互补融合 c*g、另一池化消息 q*(s*dlogit)）的有限非零最大绝对值乘原 2**-18 风险阈值。选择整条 batch/group 行（弱 lane 的误差可能通过共享 mean 影响其他 lane），复用 EC-250 从原存储因子生成的 44/54/62/78-limb 分块整数银行及带 sticky 余数长除法、一次 RN-even FP32 舍入。额外乘积仅用于 detached 选择，不进入精确恢复；真实非有限相关源、活跃无效 token、零 scale 正常贡献保持原语义。原两遍 token 扫描、128 token / 1024 key-token lane / 65536 通道乘积的分块约束保持。新增选择器不覆盖全部正常范围抵消（特别是仅 mean 内部相消而两个直接贡献均为零的 lane），也不是全域误差界；不恢复上游 BF16/FTZ 已丢位、未选择路径、跨 micro-batch 或优化器舍入，不保证极端高阶 AD 或目标设备位级一致。普通反向额外计算两个直接贡献的幅度与风险归约，可能新增张量、同步和选中行整数工作量；目标容量实际候选比例、峰值显存、吞吐待验，不宣称加速。

- `rgformer/_softmax_contraction.py`：扩展真实 Geometry EMA 特征 VJP 的风险行选择，复用已有精确恢复内核和原解析梯度连接。
- `tests/observation_encoder.py`：新增独立存储因子精确参考和实际共享/独立模块的旧路径反事实测试。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，无 CUDA。修改前直接运行输入基线真实模块，FP32 单通道正常乘积反例、FP32/CPU BF16 双通道反例均复现零梯度。新增两项功能测试首次同批通过（1.177s）；直接相关 Geometry EMA 全类33项及真实两板三步 checkpoint forward AD 1项同批34项全部通过（13.496s，退出码0，0失败/错误/跳过）。将专项 fixture 调整为真正非连续布局后，两项专项再次通过（1.043s，退出码0）；生产源码未再变。测试覆盖独立 Fraction/RN-even 位参考、正常乘积低字与跨通道归约低字、两条特征路径、纯私有 mean/消息抵消、共享/独立组、FP32/CPU BF16、正负 scale、零 scale、普通路径与无效/非有限隔离、前向及 gate 参数梯度不变、既有普通二阶和混合 AD、真实 checkpoint 前向 AD。未重跑全量 test_core、CLI、训练引擎及非 EMA 完整 Observation/SpatialAttention/Hierarchy。宿主无关 spreadsheet warmup 与 Torch JIT 弃用警告不影响实际测试退出码。

### 边界与累计待验

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54/62/78-limb 整数进位与长除法、正常抵消筛选的 CUDA 舍入/候选比例、两个额外直接贡献的临时张量、设备同步、两次 token 扫描和 A/Z 重扫成本、默认容量及长序列显存/吞吐、真实工业数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 统一待验。EC-01 至 EC-250 原有效待验和 P0–P5 状态保留；不以 CPU 功能证据替代目标设备、真实数据或学习质量验收。

集中验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_normal_gate_feature_vjp_cancellation_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_normal_gate_feature_vjp_cancellation_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-250 · Geometry EMA 门控通道收缩与双交叉池化特征反向联合恢复

**状态：** 正式生产源码施工完成；定向 Linux CPU 功能通过，目标设备及真实数据待统一验证。输入 v4.1.249，Git `8559a88b6e41b60aba6bb9413b8ab49c38dfc923`，原始 ZIP SHA256 `cba1623009c8790812fa648de376f81f879a1cedc80d343b9fa5fe7e73e89f5f`。

### 缺陷复现与生产实现

EC-250 修复 EC-248/249 仍提前舍入逐 token logit VJP 的特征反向边界。实际有限源的通道收缩乘 Sigmoid 斜率若下溢为零或溢出，后续 scale、私有池化与直接融合原本可表示的梯度会丢失或成为 NaN。新版仅对风险 batch/group 行从原始存储因子联合恢复 A/Z 特征梯度，保留 EC-249 参数 VJP、前向/JVP、普通解析高阶图及模型结构、配置、训练语义和权重 schema。真实双组共享/独立 FP32、CPU BF16 模块中，旧版下溢后的直接项 2**-70 恢复到 2**-31，旧版 NaN 恢复到 3*2**38。

依据 DESIGN §3.3 / §8.3，令 h_t=Σ_c g_tc(z_tc-a_tc)f_t**k，其中 f、k 与 EC-242/249 原存储斜率一致；D_i=Σ_t h_t*m_it，P=Σ_i p_i，W=Σ_i p_i D_i。选中行的特征梯度为 s*p_i*(P*D_i-W)/count+s*q_i*h_t+c_t*g_it。使用共同 44-limb 2**-894 门控银行、54-limb 2**-1043 token 点积、62-limb 概率矩与 78-limb 2**-1490 最终分子；保留实际概率质量、mask 计数与除法 sticky 余数，一次 RN-even FP32 舍入。普通 EC-248 路径保留，仅在实际活跃差值且已舍入 dlogit 落入首个正常 binade 以下或最大有限值以下64 ULP至非有限的候选行恢复；scale 为零仅恢复局部非有限引起的污染。真实非有限源、活跃无效 token 保持旧算术，真最终 Inf 不有限化。每次最多128 token、1024 key/token 乘积 lane，通道点积每银行最多65536乘积项；单选中行保留 O(C) 整数银行和原存储 FP32 行，不构造持久 [C,T,limbs] 整数张量。两次 token 扫描且 A/Z 可分别重扫，普通反向新增范围与有限性筛选/设备同步；不宣称加速或全局显存上限。候选带不是全域误差界，不保证正常范围内任意抵消、上游 BF16/FTZ 已失位、指数因子正确舍入、极端高阶 AD、跨 micro-batch 累积或优化器恢复。

- `rgformer/_softmax_contraction.py`：增加选中行的门控整数 token 银行、跨键/时间块收缩及统一分子/长除法恢复；原共享 EC-248 入口不改。
- `rgformer/geometry_ema.py`：在真实 `_GeometryEMAFusedFeatureVJP.backward` 的 A/Z 分支原 EC-248 解析图后附加修复；EC-249 参数 VJP 保留。
- `tests/observation_encoder.py`：新增独立精确参考与实际模块旧路径反事实测试。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，无 CUDA。新增两项定向功能测试首次同批通过（1.448s）。最终源码同批执行 Geometry EMA 全类31项及真实两板三步 checkpoint forward AD 1项，共32项全部通过（12.302s，退出码0，0失败/错误/跳过）。独立 Fraction/RN-even 位参考覆盖局部零/±Inf、混合160/161斜率、非单位存储概率质量、非二进制计数、跨128 token及1024乘积lane边界、负 scale、零 scale、真实非有限/无效行隔离、真最终Inf、非连续布局；真实共享/独立双组 FP32/CPU BF16 反例对照、既有普通二阶/混合 AD、实际 checkpoint 前向AD回归通过。未重跑全量 test_core、CLI、训练引擎及非EMA完整 Observation/SpatialAttention/Hierarchy。宿主无关 spreadsheet warmup 与 Torch JIT 弃用警告不影响测试退出码。

- `tests.observation_encoder.TestGeometryEMA.test_unrounded_gate_feature_vjp_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_unrounded_gate_feature_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### 集中待验

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54/62/78-limb 整数进位及长除法、实际候选比例、两次 token 扫描及 A/Z 重扫成本、设备同步、默认容量和长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 与历史全部有效待验集中执行。EC-01 至 EC-249 原有效待验及 P0–P5 状态保持；CPU 证据不替代目标验收。

原正式设计、数据规范、施工方案、配置、依赖及输入可达 Git 历史保留。


## EC-249 · Geometry EMA 通道收缩、Sigmoid 与跨样本/token 门控参数反向联合恢复

**状态：** 正式生产源码施工完成；定向 Linux CPU 功能通过，目标设备和真实数据待统一验证。输入 v4.1.248，Git `8bc718306a3011912f5cc6136beaacdccd289b04`，原始 ZIP SHA256 `c3d26d3135fab502b04603e7d51bd64a8f3399d4cf7bf11864a483e5216604be`。

### 缺陷复现与实际修复

EC-249 修复真实 Geometry EMA 的 gate_scale / gate_bias 参数反向中仍存在的逐 token FP32 舍入断点。旧 EC-248 先把每个 token 的通道收缩与 Sigmoid 斜率乘积舍入为 logit VJP，再乘 score 或沿 batch/token 归约；有限源局部下溢、溢出和正常大数的低字抵消可能使真实可表示的组参数梯度变为零、Inf 或 NaN。新版仅在有限风险组中使用真实已存储 a/z、融合上游梯度、logit 斜率因子及 score，跨通道、样本、token 联合有符号整数归约并一次 RN-even FP32 舍入。实际双组共享/独立 FP32、CPU BF16 模块的饱和门控 scale 梯度由0恢复为约4.33e-34 / -1.59e-34，四个半最小次正规 bias 项的累计由0恢复为±2**-148；冻结特征的参数独立训练中，局部超范围的旧 NaN 恢复为±1。原前向、EC-239/241 JVP、EC-248 特征 VJP、普通解析高阶图、参数布局、正式配置、依赖、权重 schema 与训练算法保持。

- `rgformer/geometry_ema.py`：新增私有组参数联合归约及风险筛选，接入实际复合 VJP；冻结特征且只训练 gate 参数时同样接入。保留原 EC-243 参数图、EC-248 特征路径及所有前向和方向代码。
- `tests/observation_encoder.py`：新增两项真实功能专项，独立有理数位参考、真实模块旧路径反事实及原梯度链路覆盖。既有测试不放宽。
- 本轮不改正式模型数学、配置、数据契约、权重及训练生成机制。

### 适用边界

适用范围：DESIGN §3.3 / §8.3 的 Geometry EMA 私有 [B,G,T,C] 特征融合和 [1,G,1] 组门控参数。令 r_bt=Σ_c g_btc(z_btc-a_btc)，f 为 |logit|<=160 时原存储平方根斜率因子，远尾为存储 quarter-exp，k 分别为2或4；选中组 bias 梯度计算 Σ_bt r_bt f_bt**k，scale 梯度计算 Σ_bt score_bt r_bt f_bt**k。直接复用 EC-242 双点积和斜率整数工具，使用44/54-limb、2**-894/2**-1043单位统一两种斜率表示；按最多1024 token行、每银行65536个乘积项分块，移位数字先拆高低 limb 后归约避免 int64 累加溢出。候选依据真实活跃的存储差、局部 dlogit 首个正常 binade 以下或最大有限值以下64 ULP至非有限、参数归约绝对和非有限或最终相对绝对和2**-18近抵消/范围风险；这些不是全域误差界。保留 EC-243 未选路径和原解析梯度图；真实非有限相关源、活跃无效 token 保持原算术，真最终 Inf 不有限化。scale 专属 score 非有限不阻止独立 bias 修复；支持只训练 gate 参数的冻结特征路径。保证的是选中已存储因子的联合一次舍入，不保证超越函数全域正确舍入。不恢复上游 score/BF16/FTZ 已丢位，不扩展到 EC-248 特征 VJP 所消费的已舍入 dlogit、跨 micro-batch 梯度累积或优化器，不承诺极端高阶 AD、torch.func/vmap 或嵌套 level。普通反向增加活跃/有限源筛选及参数风险归约；选中组可能为 scale 与 bias 分别扫描原通道点积并增加整数工作区和设备同步，分块仅约束选中整数乘积项，不是全局显存上限，不宣称加速。

### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。基线真实双组模块 scale=0、logit=160、z=2**110、融合上游2**-100 时旧 scale 梯度0，新版约4.3299e-34；logit=161 的独立远尾表示也恢复。四个 logit=0、z=2**-68、上游2**-80 的半最小次正规项旧 bias 梯度0，新版2**-148。新增两项实际功能专项首次同次运行通过（1.023s）；首次30项组合通过（10.505s）。补充独立参数请求和冻结特征真实旧路径反事实后，最终源码同次运行 Geometry EMA 全类29项与真实两板三步 checkpoint forward AD 1项，30项全部通过（10.457s，退出码0），0失败、0错误、0跳过。独立 Fraction/RN-even 位参考覆盖跨样本正常低字抵消、局部±Inf到有限、真最终Inf、正负次正规、160/161混合斜率单位、非连续布局、真实非有限源、活跃无效 token、score 非有限的独立 bias、1025行跨工作块、仅一个参数梯度、共享/独立双组 FP32/CPU BF16、冻结特征实际路径、原前向与既有普通高阶 AD。未重跑完整 test_core、CLI、训练引擎及完整非 EMA Observation/SpatialAttention/Hierarchy；宿主无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

```text
python -m unittest -q tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_unrounded_token_contractions tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_real_geometry_ema
Ran 2 tests in 1.023s
OK
python -m unittest -q tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 30 tests in 10.457s
OK
```

### 累计待验

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54-limb 整数进位、参数候选比例、跨 batch/token 通道重复扫描及实际同步、默认容量和长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 与历史全部有效待验集中执行。EC-01 至 EC-248 原有效待验与 P0–P5 状态保留；CPU 证据不替代目标硬件及真实学习验收。

- `tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_unrounded_token_contractions`
- `tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

---

## EC-248 · Geometry EMA 门控 scale 与双交叉池化特征反向联合恢复

**状态：** 正式生产源码施工完成；定向 Linux CPU 功能通过，目标设备和真实数据待统一验证。输入 v4.1.247，Git `c57325f3365cd86c9a547311efbf1675f06ca221`，原始 ZIP SHA256 `2fe98627bbad9371fbaeb31edcc64d189d1498600d22ae2523b3f64108a89aa8`。

### 缺陷复现与实际修复

EC-248 修复真实 Geometry EMA 复合反向中 gate logit VJP 与可学习 scale 先行 FP32 相乘的范围及低位损失。旧 EC-247 将 `dl*scale` 舍入后传入私有交叉池化；有限因子可能产生 Inf/0，导致后续特征梯度 NaN 或丢失本可表示的残差。新版将已存储 logit VJP 和每组 token-constant scale 分别传入实际两条特征反向路径，在有限风险 lane 中联合私有 Softmax 竞争、有效 token 均值、另一池化直接消息与互补融合直接梯度后一次舍入。真实共享/独立双组模块 FP32/CPU BF16 的原 NaN 输入及点式分支 bias 梯度恢复为预期有限 ±2**127。原前向、JVP、gate 参数归约、参数布局、正式配置、依赖、权重 schema 和训练算法不变。

真实正式零深度 Geometry EMA，双组每组2通道，点式分支为0，几何输入均为2**-70，scale=2**100，bias=-2**30，因此 gate logit=0。上游融合梯度每通道2**99（独立组用反号，共享组仅激活一组），故 logit VJP=±2**28。旧代码的 `dl*scale` 为 ±Inf，私有池化乘积及归约出现 NaN；实际有限期望为 ±2**127（已包含另一池化概率1/2；直接融合2**98 对其最终 FP32 舍入无影响）。

- `rgformer/geometry_ema.py`：将实际存储 dl 和 scale 分别传入复合 VJP 的两条特征分支；保留 EC-243 门控参数反向及原前向/JVP。
- `rgformer/_softmax_contraction.py`：在风险选中行将 token-constant scale 从跨 token 点积提取，用带符号精确整数乘积分别缩放私有竞争及直接消息，不缩放融合直接项。保留分块、长除法和正常解析图。
- `tests/observation_encoder.py`：新增两个实际功能专项，使用独立存储因子参考及实际双组模块旧路径反事实，既有测试不放宽。

### 适用边界

适用范围：DESIGN §3.3 / §8.3。令 d_t 为已存储 gate logit 梯度、s 为每组已存储的 token-constant scale、D_i=Σ_t(d_t m_it)、P=Σ_j p_j、W=Σ_j(p_j D_j)、n=max(1,有效 token 数)。候选 lane 计算 `[s·p_i(P·D_i-W)+n·(s·q_i·d_t+c_t·v_it)]/n`；s 只乘两个私有池化贡献，不乘直接融合贡献。保留 EC-247 普通解析图，复用原 35-limb 工作区并为额外 FP32 因子扩展至 45-limb、2**-745 单位，原分块为最多64行/1024 key 行、每 bank 65536 产品项、1024 选中 lane，分母按存储 FP32 有效计数长除法与余数 sticky。在原 EC-247 风险筛选之外，检查活跃有限仿射乘积的零/次正规、最大有限边界与非有限结果，并恢复由有限源 Inf*0 污染的原本零贡献。真实非有限存储源、活跃无效 token、非候选强方向与真实最终 Inf 保持原语义。风险筛选不构成全域误差界，不重算上游 sigmoid logit VJP，不承诺恢复已经舍入的 logit 低位、BF16/FTZ、其他正常带内乘积误差、跨 micro-batch 或优化器范围，不保证极端高阶 AD、torch.func/vmap 或嵌套 level。普通反向增加仿射范围和活动位筛选；选中工作区较 EC-247 增大，实际候选比例、设备同步、显存/吞吐仍待目标容量测量，不宣称加速。

### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。基线真实两组模块复现 gate logit VJP=±2**28、scale=2**100，旧 score VJP=±Inf，输入及点式 bias 梯度 NaN；新版同输入恢复 ±2**127，原 gate scale/bias 梯度和 forward 保持。新增两项专项首次执行先发现测试续行语法错误，修正后定位有限源溢出导致数学上不活跃 lane 仍 NaN 的真实遗漏，扩大有限风险行的非有限零贡献修复后，两项通过（0.774s）。最终 Geometry EMA 全类27项（含两项新增）加实际两板三步 checkpoint forward AD 1项，同次28项全部通过（12.195s，退出码0），0失败、0错误、0跳过。覆盖独立 Fraction/RN-even 位参考、正负溢出/下溢、正常乘积低字、次正规、真实 Inf/NaN、零 scale、无效活跃源、非连续布局、非二进制计数、跨1024 lane、普通高阶图与真实共享/独立组 CPU BF16。未重跑完整 test_core、全部 CLI 或训练引擎。宿主无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响已完成测试退出码。

命令：
```text
python -m unittest -q tests.observation_encoder.TestGeometryEMA.test_cross_pool_affine_feature_vjp_stored_factors tests.observation_encoder.TestGeometryEMA.test_cross_pool_affine_feature_vjp_real_geometry_ema
Ran 2 tests in 0.774s
OK
python -m unittest -q tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 28 tests in 12.195s
OK
```

### 累计待验

目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、45-limb 整数进位/长除法、真实候选比例、默认容量及长序列显存/吞吐、真实数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI、完整 Observation/SpatialAttention/Hierarchy 及历史全部有效待验集中执行。EC-01 至 EC-247 的原待验和 P0–P5 状态保持；本轮 CPU 证据不替代目标验收。


## EC-247 · Geometry EMA 交叉池化与互补门控特征 VJP 联合恢复

**状态：** 正式生产源码施工完成；定向 Linux CPU 功能通过，目标 Windows/CUDA/真实数据与默认资源待集中验证。输入 v4.1.246，Git `95792cc47c093bf829f002df61d025b0bdbdaa5f`，原始 ZIP SHA256 `6585159c0059fd6a884db66219f36841d1315ee416597f5a29c42ffc14908813`。

### 缺陷复现与设计约束

EC-247 修复 Geometry EMA 最终特征梯度的**跨边界舍入丢失**：EC-246 已联合私有 Softmax、masked mean 和另一交叉池化的直接消息梯度，但后续互补 Sigmoid 融合的直接特征梯度仍独立计算并与前者相加，其有限大数相消可能让实际可表示的残差变成 0。现在仅在真实 Geometry EMA 的输出反向处合并两条交叉池化、均值分母、门控直接特征梯度，以原存储 FP32 因子完成选中有限风险 lane 的分块有符号整数求和及一次 RN-even 舍入；门控 scale/bias 保留 EC-243 的稳定跨 batch/token 参数归约，原前向、JVP 和普通高阶梯度连接不变。真实小容量双组共享/独立与 CPU BF16 反例中，原特征梯度 [0,0] 恢复为 [-2**89,+2**89]；正式模型参数布局、配置、依赖、权重 schema 与训练算法均未改变。

实际零深度 Geometry EMA（正式模块、双通道、gate_bias=-2、scale=1、A 恒为 2、B=[2**-30,-2**-30]、一次有效 token）在上游 [2**120,2**120] 下，原参数/特征反向的 A bias 梯度被两条独立 FP32 路径相消成 `[0,0]`，但基于实际存储概率和门控系数的解析期望为 `[-2**89,+2**89]`。新版在同样真实模块恢复相应值；也通过两组共享/独立参数及 CPU BF16 的复现与普通函数参考。该例证明局部数值断点，而不声称真实数据上发生率或训练质量改进。

### 生产源码范围

- `rgformer/_softmax_contraction.py`：新增 `joint_cross_pool_fusion_feature_vjp`（仅供 Geometry EMA 复合反向），扩展 `_cross_pool_feature_values` 的可选融合源，利用现有35-limb signed radix 累计跨分支存储乘积，保留非二进制有效计数除法 sticky 余数与一次 RN-even 结束舍入。已存在的 EC-245/246 独立入口和共享 Softmax 算子不变；普通路径只解析归约。
- `rgformer/geometry_ema.py`：通过 `_GeometryEMAFusedFeatureVJP` 在 `A`/`B` 实际源特征以及每组 `gate_scale`/`gate_bias` 的**同一个反向入口**合并贡献。原 forward 值与双分支独立结构不变，沿原 `joint_softmax_contraction_sum` 和原 sigmoid affine 产生的 JVP 保留；跨 token 门控参数 VJP 复用既有 `_gate_affine_broadcast_vjp`，避免为修复特征梯度丢掉参数梯度。保存 live `score`/`logits`/softmax 源图，普通二阶及参数—输入混合导数与原路径一致；真实 forward 模型/参数/权重 schema 未更改。
- `tests/observation_encoder.py`：新增 3 项真实功能专项，分别对照 Fraction/RN-even 存储位参考、双组模块前向/反向/BF16/JVP、普通一阶/二阶/参数—输入混合 AD；原 EC-242/243/245/246 的反事实专项目标保持，仅在旧图模拟时显式跳过 EC-247 最终联结器。

### 具体适用与未覆盖边界

适用范围：DESIGN §3.3 / §8.3 中真实 Geometry EMA 已存储 FP32 交叉池化概率、已清零无效特征、既有 gate logit 局部 VJP 与 sigmoid/complement 系数。对某一特征分支令 D_i=Σ_t(u_t m_it)、P=Σ_j p_j、W=Σ_j(p_j D_j)、n=max(1,有效 token 数)；选中 lane 计算 [p_i(P D_i-W)+n(q_i u_t+c_t v_it)]/n，其中 u 为已存储 gate score 梯度、q 为另一私有池化概率、c 为该分支存储门控系数、v 为融合输出的已存储上游梯度。复用 EC-245/246 的 35-limb、2**-596 单位银行、1024 lane / 每 bank 65536 项及正 FP32 n 的长除法。非候选沿用原解析路径；有限源和活动位检查加上接近零、最大有限边界、非有限中间量及相消带筛选，并非全域精确舍入证明。真实非有限存储源、真最终 Inf 和无效 token 保留原行为；不恢复上游已舍入的 logit/score 低位、BF16/FTZ、跨 micro-batch 累积或下游 Linear/AdamW 误差。新的复合 VJP 替换真实模块特征和门控参数的反向边，独立中间张量的诊断梯度仍可用 EC-245/246 的专项调用入口检查，但不承诺直接对融合内部 score/logits 的 autograd.grad 查询；普通输入二阶与参数—输入混合高阶导数已对照原计算图。候选筛选和整数工作区在 CUDA 上可能同步/增加显存或计算；不宣称性能提升。

### 实际测试（不代替目标验收）

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程 2，未提供目标 CUDA。定向 Geometry EMA 全类（25 项）加真实两板三步 checkpoint forward AD（1 项）同次 26 项全部通过，0 失败/0 错误/0 跳过（13.762s，子进程退出 0；宿主启动时间另计）；训练引擎全模块 51 项中 50 通过、1 CUDA BF16 跳过（27.254s，子进程退出 0）。合计两个已完成批次 77 项：76 通过、1 环境跳过。新增 3 项直接功能用例覆盖独立 Fraction/FP32 位级参考、非二进制均值、双路径抵消、次正规、真实 Inf/NaN、无效 padding、共享/独立组、CPU BF16、原 JVP、普通一阶、二阶及参数—输入混合梯度；修订 EC-242/243/245/246 历史反事实测试只在构造 legacy 路径时禁用 EC-247 新总 VJP，原目标断言不放宽。完整 observation_encoder 非 EMA 批次受当前单次测试进程 52s 时限中断，不记通过或失败；本版未执行完整 test_core、CLI 全流程、CUDA/Windows、真实数据学习及默认容量性能。宿主无关的 spreadsheet runtime warmup 警告与 torch.jit 弃用警告不影响已通过批次的退出码。

实际完成的两个批次命令（均 exit 0）：

```text
python -m unittest -q tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 26 tests in 13.762s
OK

python -m unittest -q tests.training_engine
Ran 51 tests in 27.254s
OK (skipped=1)
```

原 EC-01 至 EC-246 的所有仍有效待验、完整 P0–P5 验收约束和原正式规范继续保留；未修改正式 `config.yaml`、`configs/smoke.yaml`、依赖、样例、数据契约及独立推理接口。统一实机待验和本轮入口详见 `DEFERRED_VALIDATION.md`；从下一次实际缺陷修复 **EC-248** 接续。

---

## EC-246 · Geometry EMA 交叉池化 masked mean 与直接消息反向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.245 / Git `c9a114204bf2950a0a2331c7128c72cd9a0a4f18`；输入 ZIP SHA256 `0cc0a2f611bb8553324c7459980a858bedf0c7a9a424ec0b3fa82bf10137b7b1`。

### 缺陷与生产实现

EC-246 修复 Geometry EMA 实际私有双交叉池化反向的均值边界：EC-245 先将通道 logit VJP 舍入为 FP32，再除以有效 token 数并加上另一池化的直接消息梯度，可能使最终可表示的特征梯度变为 Inf、0 或丢失相消残差。新版在真实双私有池化到原已屏蔽特征的 VJP 中，对有限风险 lane 联合保留存储概率、跨 token 点积、概率竞争、原 masked mean 分母及另一池化的直接消息乘积，以有符号整数分块完成分子归约和除法，再一次 RN-even FP32 舍入。真实双组模块的 FP32/BF16 反事实由 ±Inf 恢复为 ±2**127；非二进制分母近抵消和两个半最小次正规贡献也恢复。EC-239/244 前向及 JVP、正式模型、参数、配置、依赖及权重 schema 不变。

- `rgformer/_softmax_contraction.py`：将 EC-245 未舍入概率竞争残差抽为流式共享块；新增 `_cross_pool_feature_vjp` / `_cross_pool_feature_values`，在真实有效 token 上把两条特征反向的原均值分母与另一池化直接消息乘积在整数分子内合并。分子 35-limb、2**-596 单位，分块除原存储 FP32 正计数后共享 RN-even 舍入。
- `rgformer/_fp32_words.py`：抽取 `_round_fp32_radix_divide`，对正正常存储 FP32 分母用 radix-2**30 长除法；余数为 sticky，不二次浮点舍入。原 `_round_fp32_mean_digits` 调用同一实现，原 2**-174 单位保持不变。
- `rgformer/geometry_ema.py`：仅两条实际私有概率的生产调用改为 `attach_geometry_cross_pool_feature_vjp`，通过保存原概率及真实特征的紧凑 reverse 上下文避免独立 logit、均值和直接项舍入断点；不重算前向、不改 EC-239/244 JVP、外层门控或其他通用收缩。
- `tests/observation_encoder.py`：新增两项直接功能测试，覆盖独立 Fraction/RN-even 位参考、局部 logit Inf 后有限、非二进制分母相消、半最小次正规联合、正负值、真 Inf/真实非有限、无效项、非连续、32769 token 跨乘积项块、1025 lane 跨输出块及真实普通二阶连接。实际双组模块共享/独立参数、FP32/CPU BF16、NaN padding、全空样本的特征与输入 VJP 通过。保留 EC-245 直接 logit 测试；真实模块旧专项在测试内显式暴露旧较窄边界，新专项直接验证新生产路径。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，CUDA 不可用。新增两项专项首次同次运行通过（0.542s）；补充1025 lane 分块并复用共享整数除法后，最终直接相关23项全部通过（7.939s），共享均值3项另外同次通过（1.177s），最终两次运行合计26项，0失败、0错误、0跳过、退出码均0。目标 CUDA 分支因无设备未执行；未重跑全量 test_core 或 CLI。

实际基线复现：两个真实 token，z=[[2**63,0],[0,2**63]]，a=0，两个真实存储概率均为 [.5,.5]，上游 score 方向 [2**66,-2**66]。旧版通道 logit VJP 为 [Inf,-Inf]，传至 a 的梯度两 token 均为 [Inf,-Inf]；新版均为 [2**127,-2**127]，即约 ±1.7014118346e38。真实零几何卷积深度双组 Geometry EMA、合法 gate_scale=1、gate_bias=-2**62、真实输出投影后的上游输入 ±32 同样复现并恢复；旧、新前向逐值一致。三有效 token 的 [-6,±2**-25,0] 竞争点积与直接项的近抵消由旧零恢复为 ±2**-25/12 的 FP32 舍入；两个半最小次正规贡献合为最小次正规。此为定向可复现输入，非真实训练发生率或学习收益。

```text
python -m unittest -v tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 23 tests in 7.939s
OK

python -m unittest -v tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc
Ran 3 tests in 1.177s
OK
```

包括原 Geometry EMA 全类、实际 GC/CGC 共享及独立组、连续参考梯度、EC-238–245 局部链路、真实两板三步 checkpoint forward/reverse AD 与共享均值的独立参考/真实 CA、GC/高阶。宿主无关 spreadsheet warmup 警告与 Torch JIT 弃用警告未影响 unittest 退出码。

### 范围与累计待验

适用范围：DESIGN §3.3、§8.3 中 Geometry EMA 独占的已存储 FP32 通道概率和已清零无效 token 的特征。对每条特征路径令 D_i=Σ_t(g_t m_it)、P=Σ_j p_j、W=Σ_j p_j D_j，n 为原 mask 有效数 clamp_min(1) 后的存储 FP32 值，选中 lane 直接计算 [p_i(P D_i−W)+n·q_i·g_t]/n，q 为另一池化概率。普通值沿用原 EC-245 局部 logit VJP、均值及直接项的解析公式；风险选择依据最终首个正常 binade 以下、最大有限值以下64 ULP至非有限、局部非有限或最终相对分支峰值2**-18，要求有效 token、有限存储源和活跃贡献；这些为工程候选，不是全域误差界。真实非有限源、活跃无效 token 的原算术及真最终 Inf 保留。采用 EC-245 流式残差块和35-limb 2**-596 联合分子，按最多64概率行、1024 key 行、每银行65536项、每次1024选中输出 lane 分块；正正常数分母的24位尾数长除法余数作为 sticky，共享原均值舍入实现且原单位不变。生产 reverse 直接连到两条真实特征，保存原概率生产图，普通有限高阶连接保留；EC-245 显式 logit 边界仍作为直接专项及反事实入口，其真实模块旧专项仅在测试中显式接回该较窄边界，新专项验证实际生产特征 VJP。不恢复此前 BF16/FTZ 已丢位，不联合后续互补融合的直接特征梯度、学习特征投影/共享参数归约、跨 micro-batch 或优化器，不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。风险筛选含完整形状浮点/布尔暂存与候选同步；选中行可能重复扫描 EC-245 点积，分块仅限制整数项工作区，不代表全局显存上限或性能收益。

目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规及 FTZ、整数散加进位与长除法、不同有效计数/非均匀概率质量、非连续布局、真 Inf/NaN、真实双组前向/反向 AD、候选比例及实际同步/显存/吞吐、默认容量及长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、P5 与本版未重跑的全量 test_core/CLI 均集中待验；EC-01 至 EC-245 的全部有效历史待验及 P0–P5 原状态不变。

最终统一验证入口见 DEFERRED_VALIDATION.md。本轮自主选择该已复现的 DESIGN §3.3 真实反向边界，不改变正式数学或提出新的技术路线。既有生产源码、规范、样例和累计历史保留；不为测试覆盖扩大工程门禁。

## EC-245 · Geometry EMA 交叉池化概率收缩与 Softmax 反向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.244 / Git `f3421a2bdfab8ff8e8771db2a2b5c1ed495a0aa2`；输入 ZIP SHA256 `6e1f4d30e32fba47c349b289445803097784ca78a22264f6ccb9c63b1ab59e55`。

### 缺陷与生产实现

EC-245 修复 Geometry EMA 私有交叉池化的实际反向精度断点：旧版先将跨 token 的概率梯度 D_i=Σ_t(g_t m_it) 舍入为 FP32，再执行 Softmax VJP，可能消除真实竞争残差，或让有限源因局部乘积/归约超范围而产生 NaN。新版保留真实概率、EC-239 JVP、EC-244 primal、直接消息 VJP 和普通解析高阶图；仅对有限风险行，以原存储因子计算 p_i*(Σ_j p_j·D_i−Σ_j p_j·D_j)，先完成有符号整数归约，再一次 RN-even FP32 舍入。真实共享/独立双组 CPU FP32/BF16 模块中旧池化 logit 梯度 [0,0] 恢复为 [.25,-.25]；有限源局部超范围反例的 NaN 也恢复为有限梯度。正式模型、参数、配置、依赖及权重 schema 不变。

- `rgformer/_softmax_contraction.py`：新增 `_cross_pool_logit_values` 与 `_cross_pool_logit_vjp`，将有限风险 token 点积的原存储乘积保留在21-limb 2**-298 单位；第一遍按块归约概率质量及概率加权点积，第二遍按块恢复各 key 竞争残差，再乘实际存储概率并一次 RN-even FP32 舍入。复用现有 `_product_row_digits`、`_unsigned_radix_product`、`_round_scaled_fp32_radix`；不引入设备 FP64 或完整整数 token/key 张量。真实非有限源不解码。
- `_GeometryCrossPoolVJP` / `attach_geometry_cross_pool_vjp`：仅在 `rgformer/geometry_ema.py` 的真实私有两组 Softmax 生产者处接入 reverse AD；保存原概率及需要反向的消息，普通解析梯度和高阶连接保留，直接消息 VJP 为原概率乘上游。原联合收缩 primal/JVP、gate affine、Sigmoid 和互补融合不改。普通通用加权收缩不改。
- `tests/observation_encoder.py`：新增两项真实功能专项。直接测试使用独立 Fraction/FP32 位参考，覆盖有限共同大项抵消、局部乘积上溢、次正规、真 Inf、单支持键、真实 Inf 源、活跃无效项、非连续视图、32769 token 跨项块、实际双私有概率源的正常 VJP/二阶 AD 以及直接消息梯度；真实共享/独立组模块在 CPU FP32/BF16 下保留输出并恢复池化 logit VJP，NaN padding、全空样本及输入梯度隔离通过。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，CUDA 不可用。新增两项专项首次同次通过（0.475s）；最终直接相关21项全部通过，0失败、0错误、0跳过，8.482s，退出码0。目标 CUDA 分支因无设备未执行；未重跑全量 test_core 或 CLI。

真实存储概率 [.5,.5]、消息行 [2**30,1] 与 [2**30,0]、上游 [1,1] 的基线 VJP 为 [0,0]，新版为 [.25,-.25]。局部溢出反例消息行 [2**80,1] 与 [2**80,0]、上游 [2**80,1]，基线为 [NaN,NaN]，新版为 [.25,-.25]。真实双组模块在上述池化竞争方向上基线为0，新版为正负.25；不改变原前向输出。该证据为定向可复现输入，不代表真实训练发生率或学习收益。

```text
python -m unittest -v tests.observation_encoder.TestGeometryEMA tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 21 tests in 8.482s
OK
```

包括新增两项、既有 Geometry EMA 全类专项、实际 GC/CGC 共享与独立组、连续参考梯度、EC-238–244 局部链路及两板三步整网 checkpoint forward/reverse AD。宿主 spreadsheet warmup 警告和 Torch JIT 弃用警告不影响 unittest 退出码。

### 范围与累计待验

适用范围：DESIGN §3.3、§8.3 中 Geometry EMA 独占的实际通道 Softmax 概率与跨 token 消息点积反向。仅该调用点接入专用 VJP，不改变通用 softmax_weighted_sum 的独立权重接口；直接消息 VJP 保持 g·p。对支持概率多于1且存在真实非零因子对的行，风险选择依据局部/最终首个正常 binade 以下、最大有限值以下64 ULP至非有限或最终相对竞争尺度2**-18；有限源非有限局部/最终值另选，包括单支持键与非支持键溢出。风险行使用存储概率质量的成对恒等式，不构成全域正确舍入或全域误差界。保留真实非有限源、活跃无效 token 的原结果及真最终 Inf；不恢复上游 BF16/FTZ 已丢失的位，不跨越后续 masked mean VJP、特征分支共享累积、跨 micro-batch 梯度累积或 gate affine 的其他存储边界。按最多64个概率行、1024个 key 行及每银行65536个乘积项分块两遍扫描；21-limb D、8-limb 概率质量、29-limb 矩/残差与共享舍入均在原设备执行。普通 VJP 保留 live analytic graph；不保证极端高阶 AD、torch.func/vmap 或嵌套 level。普通反向增加筛选与源有限检查，风险行增加整数工作区、同步和重复点积；分块上限不是全局显存上限，不宣称加速。

目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、整数散加及进位、非连续布局、非均匀概率质量、单支持键和局部 Inf/NaN、真实双组反向及前向/反向 AD、候选比例与实际同步/显存/吞吐、默认容量长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、P5 与本版未重跑全量 test_core/CLI 均集中待验；EC-01 至 EC-244 的全部有效历史待验与 P0–P5 状态不变。

### 最终统一验证入口

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_logit_vjp_stored_products`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_logit_vjp_real_geometry_ema`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

---

## EC-244 · Geometry EMA 双交叉池化前向收缩联合舍入恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.243 / Git `5a8d704e73ad6c6acca5c91048064e8e3be896ca`；输入 ZIP SHA256 `f80a024fb2ffd380a9bbe1c927dc26505ab7f053d18c2c89e2632f50b49f663f`。

### 缺陷与生产实现

EC-244 修复 Geometry EMA 双交叉池化 score 的实际前向精度断点：旧版分别舍入两条加权点积再求和，有限残差可变为零。真实存储概率 [0.5,0.5] 和 [1,0] 的复现中，理论 score=1，旧版=0，新版=1；真实共享/独立双组 FP32、CPU BF16 的门控输出和 scale 梯度均恢复。仅对选中的有效风险输出，用两条原始存储因子各自的有界21-limb整数银行联合求和后一次 RN-even FP32 舍入；保持原解析 VJP、EC-239 JVP、普通路径和 mask 契约。正式设计、参数、配置、依赖及权重 schema 不变。

- `rgformer/_softmax_contraction.py`：增加 `_joint_contraction_primal`，在原生产 `joint_softmax_contraction_sum` 内、返回普通/单分支/双分支 AD 路径之前恢复选中 primal；两条点积独立 key 长度、原布局广播视图、选中输出索引、有界整数产品归约共享 2**-298 单位，累加后仅舍入一次。复用现有 `_product_row_digits`、`_round_fp32_radix` 与 `_SelectedGradientValues`，不构建全量整数消息库，不改 Softmax 概率或 analytic AD。
- `rgformer/geometry_ema.py`：保持真实生产入口及后续门控仿射、Sigmoid、融合和输出投影不变，更新调用注释。
- `tests/observation_encoder.py`：新增两项真实功能专项，独立 Fraction 舍入参考、不同 key 宽度/非连续视图、正负残差、两个半最小次正规乘积、真溢出、真非有限源、无效输出、结构零、正常逆向/二阶和单分支 JVP、1025行跨块；真实共享/独立双组的 FP32/CPU BF16 输出及 scale/bias 梯度、NaN padding/全空样本。
- 复现输入 A=[-2**29,-2**29]，B=[2**30,2]，对应交叉池化概率 [0.5,0.5]、[1,0]：旧 score=0、新 score=1。实际模块第一通道旧输出 268435456，新 FP32 640581376、CPU BF16 641728512；旧 scale 梯度为零，新非零且与 bias 梯度一致。两项新增测试最终同次通过（0.962s）。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2。直接相关回归 68 项，67 通过、1 跳过（目标 CUDA BF16 不可用）、0 失败、0 错误，47.753s，退出码 0。

`python -m unittest -v tests.observation_encoder tests.geometry_convolution.TestConvolutions.test_joint_softmax_contraction_sum_exact_direction tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

两项新增测试、既有 EC-238–243 Geometry EMA、真实观测层级/空间 Attention、GC/CGC 联合方向回归及两板三步整网 checkpoint forward/reverse AD 通过。首次新增测试存在一处重复有效 lane 误归入不变值的测试期待，已按独立存储因子参考纠正；生产修复不因该测试更改。宿主 spreadsheet warmup 与 Torch JIT 弃用警告不影响退出码。未重跑全量 test_core 或 CLI。

### 适用边界及后续验证

适用范围：DESIGN §3.3、§8.3 的实际存储 FP32 概率/消息两条点积之和；候选依据首个正常 binade 以下、最大有限值以下64 ULP至非有限、局部非有限或相对近抵消 2**-18，并要求两条均有非零存储因子对。该筛选不构成全域舍入误差界。真实非有限源保持原结果，真最终 Inf 不有限化；不恢复上游已丢失的 BF16/FTZ 位，不重新定义 Softmax，不跨越后续 gate affine、Sigmoid 或参数梯度的其他存储边界。保留正常解析高阶图，不保证极端高阶 AD、torch.func/vmap 或嵌套 level。候选检测和活跃位筛选可能增加布尔工作区与设备同步；整数项按每银行65536项/1024行上限分块，不代表全局显存上限或性能收益。目标设备、实际资源和真实数据统一待验。

目标 Windows/Python3.11/CUDA FP32/BF16、存储次正规/FTZ、整数散加进位、非连续/广播布局、真 Inf/NaN、双组真实前向/反向/JVP、候选比例与实际同步/显存/吞吐、默认容量长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、P5 与本版未重跑全量 test_core/CLI 均集中待验；EC-01 至 EC-243 原有有效待验与 P0–P5 状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_primal_selected_values`
- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_primal_real_geometry_ema`


## EC-243 · Geometry EMA 门控仿射跨样本与 token 参数反向归约恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.242 / Git `1c1ad805449c043d5d8b7f879a1c57424208cc88`；输入 ZIP SHA256 `e2cebd2c3ff572fbdf1e34859341ec24b5bd5139483d98768958c4d8178db620`。

### 缺陷与生产实现

本轮接续 EC-242 明确保留的 gate_scale/gate_bias 参数归约边界。实际门控仿射 `logit=score*gate_scale+gate_bias` 的参数梯度是跨广播轴的 `sum(dlogit*score)` 与 `sum(dlogit)`；旧版逐乘积舍入、局部溢出与跨 token 抵消可使有限有效梯度变为 NaN 或零。新版在真实 `fp32_gate_affine` 入口接入解析参数 VJP，保留普通广播归约、原 primal/JVP、直接 score VJP，仅对有限风险参数行以存储源因子和21-limb有符号整数银行联合归约、一次 RN-even FP32 舍入。真实双组 Geometry EMA 的 FP32/CPU BF16 门控 scale 旧 [NaN,NaN]、bias 旧 [0,0] 均恢复为 [1,-1]，原输出与输入梯度保持。最终65项直接相关功能回归64通过、1目标 CUDA BF16 跳过（含新增2项通过）；正式结构、参数、配置、权重 schema 与依赖不变。

- `rgformer/components.py`：新增 `_GateAffineVJP` 与 `_attach_gate_affine_vjp`，将原存储前向和 live JVP 接入参数反向；普通 `score` VJP 及 scale/bias 的原生广播归约顺序不变，包括 bias 引入额外广播维的场景；只保存需要的 score/scale 与 mask。
- `_gate_affine_broadcast_vjp` 按各参数的真实广播轴筛选风险，拒绝真实非有限源与包含活跃无效项的行，保留无效 mask 的原调用语义，不把 mask 改作新的梯度门。`_gate_affine_broadcast_values` 按选中参数索引和广播轴坐标从原布局读取有限源，每块最多65536个乘积项、最多1024行；复用现有21-limb radix-2**30 银行（单位2**-298）、分块进位及共享 RN-even 舍入，不将整批转置展平为额外完整银行。`_SelectedGradientValues` 保持普通解析高阶图连接。
- `rgformer/geometry_ema.py` 保留原生产入口及双组融合，注释明确跨 batch/token 参数归约保护；`tests/observation_encoder.py` 新增两项真实功能专项，涵盖独立 Fraction/位参考和真实模块/投影，不更改原断言。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，CUDA 不可用。实际输入 score=[2**80,1,2**80]、dlogit=[2**80,1,-2**80]，基线直接函数 scale=NaN、bias=0，修复后均为1。真实模块基线 FP32/BF16 同为 scale=[NaN,NaN]、bias=[0,0]；新版均为[1,-1]。首次两项专项通过（1.031s），改进候选工作区和零因子/额外广播后的16项 Geometry EMA 功能通过（2.868s）。最终 `tests.observation_encoder` 全模块及 `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample` 同次运行65项，64通过、1跳过、0失败、0错误，退出码0（50.823s）。独立精确参考覆盖乘积低字、正负抵消、两个半最小次正规乘积、最大有限值/真 Inf、真实非有限源、无效活跃/全空、非连续双轴广播、标量、65539项跨工作块、独立参数梯度、bias 额外广播、先归约溢出再乘零、空尺寸、直接 score VJP、原 primal/JVP、有限高阶图。真实共享/独立双组、NaN padding、全空样本、CPU FP32/BF16 与实际输出投影通过；既有观测层级、GC/CGC、GRC、空间 Attention、checkpoint 和两板三步整网 forward/reverse AD 回归通过。宿主无关 spreadsheet warmup 警告与 Torch JIT 弃用警告不影响退出码。

```text
python -m unittest -v tests.observation_encoder tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 65 tests in 50.823s
OK (skipped=1)
```

### 范围与累计待验

本轮自主限定 DESIGN §3.3、§8.3 中实际已存储 FP32 score/dlogit 的门控仿射参数 VJP，不重新计算上游局部 logit VJP。有限风险候选基于绝对乘积和非有限、最终近抵消2**-18、首个正常 binade 以下与最大有限值以下64 ULP至非有限，以及有限源局部归约非有限；不构成全域误差界。正常未选项及无效活跃行保留原算术，真实非有限因子不解码，真最终 Inf 不有限化。只修复已存储因子的联合一次舍入；不恢复此前 BF16/FTZ、上游 logit 梯度已丢失位，不跨越 sigmoid 与跨 token 参数 VJP 联合保留尚未存储的中间值，也不修复 score VJP、上游交叉池化、跨 micro-batch 累积或优化器边界。保持解析高阶连接，不保证极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。普通反向增加风险筛选、有限性检查与候选索引，工作区限制仅指选中整数项，不等于全局显存上限或性能收益。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、实际候选比例/同步/显存吞吐、默认容量与长序列、真实工业数据学习、正常 EOS、TensorBoard、第三方 PLY、完整 P5 及未重跑全量 test_core/CLI 继续集中待验；EC-01 至 EC-242 历史有效待验及 P0–P5 原状态保留。

### 最终统一验证入口

- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_broadcast_vjp_selected_values`
- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_broadcast_vjp_real_geometry_ema`

目标设备重点核对存储次正规与 FTZ、双广播轴及标量、正负抵消、乘积局部溢出后的有限梯度、真最终 Inf、无效/非有限源、真实共享/独立组的 BF16 参数与直接输入 VJP；记录实际风险候选、整数工作区、同步和默认容量/长序列显存与吞吐。CPU 证据不替代目标设备和真实学习验收。

---

## EC-242 · Geometry EMA 互补分支通道收缩与 Sigmoid 门控反向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.241 / Git `5af5f626522048895f9a97130feb9f1150b89ae4`；输入 ZIP SHA256 `92c71f100724e454262308fa6b77abd929317339d516a4eb3a8845f80c7a6f6e`。

### 缺陷与生产实现

本轮接续 EC-241 明确保留的跨算子反向范围缺口。实际 Geometry EMA 门控 logit VJP 为 `sigma'(logit)*sum_c(g_c*(Z_c-A_c))`。旧版两个分支分别收缩再相减，随后才施加 Sigmoid 斜率，可能使有限源得到 Inf、NaN 或错误零值。扩展 `fp32_complementary_gate_fusion`，保留实际存储 Sigmoid/1-gate、原前向、直接分支 VJP 和 EC-241 局部 JVP；有限活跃风险 token 用原特征及上游梯度的两套有符号乘积联合归约，复用21-limb行矩与31/41-limb斜率银行一次 RN-even FP32 舍入。真实双组 Geometry EMA 在 CPU FP32/BF16 的门控 bias 梯度由 Inf/NaN 恢复为有限值，公共大通道抵消后由0恢复为[-.25,+.25]。最终21项直接相关 CPU 功能全部通过（新增2项、历史19项），正式结构、配置、参数、权重 schema 与依赖不变。

- `rgformer/components.py`：复用 EC-241 的斜率整数乘积，抽取 `_gate_slope_product_digits`。新增 `_complementary_gate_logit_vjp` 及 `_complementary_gate_vjp_values`，先沿用原两独立 FP32 点积及稳定 Sigmoid VJP，再对风险行从实际存储 `g,Z,A,logit` 联合求 `sum(g*Z-g*A)`，不先生成 `Z-A` 或独立舍入的点积。21-limb 行矩单位为2**-298；斜率分别由两个/四个5-limb有界存储因子乘入，最后以2**-596/2**-894为单位一次 RN-even FP32 回写。真实非有限源不作为整数尾数解码。
- `_ComplementaryGateVJP` 将真实融合前向与修复的解析 logit VJP 相连，原直接分支梯度为 `g*(1-gate)` 和 `g*gate`，只保存反向所需的源；普通非 dual 前向不保留旧组合反向图。EC-241 的原解析 tangent 及风险修复不变。选中反向数值沿用 `_SelectedGradientValues` 的原解析图连接。`rgformer/geometry_ema.py` 继续使用同一真实生产入口并更新注释。不新增 FP64 生产张量、参数、配置、持久状态或依赖。
- `tests/observation_encoder.py`：新增两项功能专项，分别使用独立精确位参考与真实双组 Geometry EMA 反向；保留原 EC-241 测试和断言。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。基线真实函数四个反例 VJP 为 [Inf,NaN,0,Inf]；修复后分别为约 [4.4393e24,1.6514e-19,-.25,8.5071e37]。两项新增实际功能专项首次同次运行全部通过（0.512秒）；最终同次直接相关回归21项（7.255秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖正负远尾、双点积相消、两个局部 Inf 到有限、真最终 Inf、正负次正规及半最小次正规中点、160/161表示切换、无效 mask 与真正非有限源、非连续布局、1025行和65539通道跨工作块、仅 logit/仅特征梯度、原 primal/直接分支 VJP、有限二阶 AD。实际合法零几何卷积深度双组 Geometry EMA 在共享和独立参数、CPU FP32/BF16、NaN padding/全空样本、真实输出投影和 gate_bias 参数反向中验证；原融合入口作为同模型反事实。EC-241 原 JVP、EC-240/239/238、GC/CGC 真实门控、共享加权归约与学习 Sigmoid、GRC 残差门及 EC-228 两板三步完整样本通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响 unittest 退出码。

### 范围与目标待验

本轮自主限定 DESIGN §3.3、§8.3 的实际 FP32 Geometry EMA 互补融合 logit 局部 VJP。在有限、活跃且有效 token 上，选择原独立点积/差非有限、差相对点积峰值不超过2**-18、最终输出位处于首个正常 binade 以下或最大有限值以下64 ULP 至非有限的风险行；这些为工程候选，不是全域误差界。未选强方向、真实非有限源/无效 token 与直接分支 VJP 保持原语义，真实最终 Inf 不有限化。|logit|<=160 复用存储平方根斜率因子两次，远尾复用四分之一指数因子四次，仅保证选中已存储有限因子的联合一次舍入，不保证超越函数全域正确舍入。不跨后续 gate_scale/gate_bias 的参数归约、上游 score/softmax/特征网络或下游投影反向继续扩大范围；不恢复 BF16/FTZ 或上游已丢失位。EC-241 的 live analytic tangent 保留，普通有限二阶 AD 已核对，不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level 或整网全域正确舍入。普通非 dual 前向使用紧凑反向上下文而非保留旧加权融合反向图；实际 logit 反向增加风险筛选、索引/同步、候选分支的负值因子及有界整数工作区（最多1024行、每块最多65536项），不等于全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、指数设备差异、整数散加/进位、真实候选比例和默认容量/长序列资源、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未重跑全量 test_core/CLI/监督模块继续统一待验。EC-01 至 EC-241 的全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

### 最终统一验证入口

- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_vjp_exact_selected_rows`
- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_vjp_real_geometry_ema`

最终目标设备重点核对实际存储位、正负次正规/FTZ、指数因子、局部超范围点积与真实最终有限/Inf、两分支相消、上游梯度与原直接分支 VJP、共享/独立组及真实 BF16 投影反向。单独观察 gate 参数跨 token 归约、上游交叉池化及后续训练链路的舍入。实测实际候选比例、整数工作区、设备同步及默认容量/长序列显存吞吐，不通过修改正式配置规避问题。CPU 证据不能替代目标硬件和真实学习验收。

---

## EC-241 · Geometry EMA 饱和 Sigmoid 与互补分支融合方向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.240 / Git `3da6c6af61a85cdb0d3973362a434d929b249807`；输入 ZIP SHA256 `c9d47e2347ee714657559f1e46d1ba2e0da95baf09090554dda9ae2a8147d1bf`。

### 缺陷与生产实现

- `rgformer/components.py`：抽取 `_sigmoid_slope_factor` 保持原学习型 Sigmoid 数学及 dtype。新增 `fp32_complementary_gate_fusion`，先按原 gate、complement 与 `fp32_weighted_sum` 计算普通 dual/primal/VJP，有实际 logit 方向时用存储位和有限性筛选风险输出；无 logit dual 时直接返回原结果。选中项以 `dlogit*(B-A)*f**k + (1-gate)*dA + gate*dB` 联合计算，其中前一项的差和乘积先在21-limb银行内精确归约，再乘两次存储平方根因子（k=2）或远尾四次存储四分之一指数因子（k=4）。每个 bounded factor 在2**-149单位内至多5个30-bit limb，最终31/41-limb银行分别使用2**-596/2**-894单位。直接项按298/596位左移对齐到同一银行，最终一次 RN-even FP32 舍入；选中数值通过既有 `_SelectedGradientValues` 保持原解析 tangent 图。未引入 FP64 生产设备运算、参数、持久缓存或依赖。
- `rgformer/geometry_ema.py`：在真实 EC-240 仿射输出后调用新融合入口，将实际分支和 token mask 传入，保留原 sigmoid 前向与互补系数、分组投影、GC/CGC 分支和清零策略。
- 真实反事实：logit=120、dlogit=1、A=0、B=2**100，原独立 gate JVP=0，旧融合=0，实际恢复约9.7199e-23；logit=220、dlogit=2**127、A=0、B=2**127，原半指数本身下溢，旧融合=0，四分之一指数联合归约恢复约8.2572e-20。相反符号组恢复负方向；logit=0、dlogit=2**-149、B=2**100，真实融合为2**-51而原为0；logit=1构造直接项恰好抵消已舍入的正常 dgate，旧融合为0，新结果保留存储斜率乘积低字。前向与训练反向保持原合约。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。首次两项专项中真实模块通过，跨1024 lane测试误用重叠 expand view 构造 forward dual，PyTorch 拒绝；改为合法 clone 后两项通过（0.900秒），未修改生产逻辑规避该异常。首次21项组合回归通过（7.607秒）；补充远尾非零直接项、160/161表示切换和有限 mixed AD 后，最终源码同次运行21项（7.697秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖局部零/次正规 dgate、正常 dgate 低字抵消、两个方向项联合半最小次正规、正负零及次正规、极宽差、真最终 Inf、远尾与直接项联合抵消、普通强方向、真实非有限源/方向逐通道隔离、无效 mask、非连续布局、缺失方向、跨1024项工作块、带图/no_grad、原 primal/VJP 和有限 tangent mixed AD。实际合法零几何卷积深度双组 Geometry EMA，真实 gate_bias 参数 dual，共享/独立组、CPU FP32/BF16、NaN padding/全空样本、实际输出投影、同模型原融合反事实及原训练 VJP 通过；Geometry EMA 全类、EC-239/238/237、共享激活与加权归约、CA、GRC 门控和 EC-228 两板三步样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响 unittest 退出码。

### 范围与目标待验

本轮自主限定 DESIGN §3.3、§8.3 的 Geometry EMA 实际 FP32 Sigmoid→互补两分支融合局部 JVP。只在真实 logit dual、有限源、活跃门控方向的通道按局部 dgate 零/次正规/非有限，或最终近抵消 2**-18、首个正常 binade、最大有限值以下64 ULP及非有限输出筛选；候选不是全域误差界。对 |logit|<=160 使用原存储平方根斜率因子平方，超过160使用存储 quarter-exp 的四次方（此尾区分母与1的差远低于FP32精度），整数归约保证的是选中存储因子的联合一次舍入，而不是超越函数的全域正确舍入。不改变原存储前向系数（包括饱和后的0/1）、独立 Sigmoid JVP/VJP、message-only 路径、未选强方向和真实非有限源的传播；真实最终 Inf 不有限化。上游交叉池化/仿射、BF16/FTZ 已丢位及非有限 logit 方向、其他乘性门控、后续输出投影与跨算子反向范围缺口不在本轮范围。原解析 tangent 图连接保留，普通有限 mixed AD 已核对，但不承诺极端高阶、torch.func.jvp/vmap、嵌套 level 或整网全域正确舍入。仅真实 logit dual 路径新增候选筛选与索引/同步，选中项按1024输出通道项分块，复用31/41-limb radix-2**30工作区；分块不等于总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、指数设备差异、整数运算、实际候选比例/资源、默认容量与长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-240 全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

### 最终统一验证入口

- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_direction_exact_selected_fusion`
- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_direction_real_geometry_ema`

新增两项入口在 CUDA 可用时进入目标设备分支（BF16 需设备支持）。集中核对实际存储位、FP32 指数及次正规/FTZ、正常 dgate 低字、两种尾区因子表示切换、极宽分支差与直接项联合舍入、真非有限源/真最终 Inf、共享/独立组、真实投影后的 BF16 方向和原训练 VJP；单独观察后续输出投影舍入。在默认容量与长序列测量真实候选比例、31/41-limb 工作区、设备同步、显存与吞吐，不通过改正式配置规避缺陷。CPU 证据不能替代目标硬件及真实数据学习验收。

---

## EC-240 · Geometry EMA 门控仿射乘加的前向与方向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.239 / Git `13f924c410c479a985177973257472a94c9367e9`；输入 ZIP SHA256 `40697da91d5500811893d008476fde54ae3d34f50b6070670c68a81bfee6db75`。

### 缺陷与生产实现

依据 DESIGN §3.3、§8.3，接续 EC-239 已明确保留的门控仿射边界。原先乘后加既可能舍弃有限的门控输入，也可能在方向中把有限残差归零或变成非有限值。

- `rgformer/components.py`：新增 `fp32_gate_affine` 与局部风险筛选。原 multiply/add 仍构成 primal 与 VJP/JVP 的解析图；选中的有限实际存储因子分别以 `s*g+b*1` 和 `ds*g+s*dg+db*1` 输入已有 `_repair_selected_product_sum`，每个候选输出在 `2**-298` 工作单位的有符号21-limb radix-2**30 整数银行归约，一次 RN-even FP32 舍入。缺失方向不人工形成零乘 Inf；真实非有限因子不解码；原图通过原 `_SelectedProductReduction` 选值节点连接。无 dual 时不构造方向银行。未引入 FP64 生产设备运算、新参数或持久缓存。
- `rgformer/geometry_ema.py`：真实双交叉池化之后、Sigmoid 之前使用新仿射入口，保留实际每组独立 scale/bias、token mask、交叉池化和后续双分支融合及统一投影。只改变有限风险输出的舍入，不修改网络数学。
- 真实反事实：存储 `s=1+2**-23, g=2**46+2**23, b=-(2**46+2**24)`，旧乘加为0，真实联合结果为1；负号组为-1。真实模块中两组 gate 从原错误的0.5恢复为 sigmoid(±1)。三项方向 `s=1, ds=1+2**-23, dg=-2**46, db=-2**24` 时，旧方向为0，联合方向为1；负号组为-1，经 Sigmoid 与分支融合输出从旧约[.5,.5]恢复到约[.75,.25]。有限源 `2*2**127-2**104` 恢复为最大有限 FP32；真实超范围结果仍为 Inf。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次同次通过（1.162秒）；最终直接相关14项（7.441秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖相消后的±1、乘积溢出后恢复最大有限值、真最终 Inf、反号局部 Inf 到有限方向、两个半最小次正规项的联合舍入、正负次正规舍入、普通强方向、真实非有限源/方向、非连续布局、mask、缺失方向、广播及原仿射 VJP。实际双组 Geometry EMA 覆盖共享/独立组参数、真实可学习 scale/bias 同时 dual、输入方向、CPU FP32/BF16、NaN padding/全空样本、带图/no_grad、修正前向的解析 gate 参数 VJP、原方向图及 EC-239/238/237、真实 EC-228 两板三步样本回归。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响 unittest 退出码。

执行命令（最终同次 unittest 运行）：

```text
python -m unittest -v tests.observation_encoder.TestGeometryEMA tests.geometry_convolution.TestConvolutions.test_joint_softmax_contraction_sum_exact_direction tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_real_gc_cgc tests.dual_memory.TestObservationMemory.test_softmax_contraction_real_observation_memory tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主选择 DESIGN §3.3、§8.3 的已存储 FP32 门控仿射边界，包括普通训练/推理的前向值及局部 forward AD，不跨越上游交叉池化或下游 Sigmoid/互补门控/投影继续扩大精确算术。风险候选为实际输出近抵消 2**-18、首个正常 binade 及最大有限值以下64 ULP、局部非有限，不构成全域正确舍入误差界；未选正常路径、真实非有限源及无效 token 保持原语义，真实最终 Inf 不有限化。修复不重算得分，不恢复上游已丢失的 FP32/BF16/FTZ 位；修正前向 logit 后下游解析梯度随正确前向值改变，仿射本身的 VJP 保留原公式；不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。普通前向新增有限性/位幅值筛选与候选索引（可能 CUDA 同步），选中项复用既有按65536乘积项分块的21-limb银行；分块不等于总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、真实候选比例、默认容量与长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-239 全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_exact_selected_primal_and_direction`
- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_real_geometry_ema`

原技术、数据、整体施工规范、正式/诊断配置、依赖、人工样例及输入包已有 Git 历史保持。

## EC-239 · Geometry EMA 双交叉池化得分方向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.238 / Git `b4a89908bc4814b79bb705236731ad153ecae0c4`；输入 ZIP SHA256 `17f61d4402cf43e2b4c36324e84c4a1500c64605433bbb0d5738af1e6c3b5fae`。

### 缺陷与生产实现

依据 DESIGN §3.3、§8.3，接续 EC-238 已登记的跨两个交叉点积方向舍入边界。原两个独立局部方向即使分别正确舍入，相加仍可能吞掉真实残差，或由反号 Inf 产生 NaN。

- `rgformer/_softmax_contraction.py`：从原 `_WideSoftmaxMessageDirectionValues` 提取 `_channel_bank`，不改变 CGC/GC 或单直接收缩算法；该方法返回未舍入的 44-limb signed radix-2**30 银行（单位 2**-745）。新增 `_JointSoftmaxContractionDirectionValues`，对两个独立存储概率银行分别计算质量 M、方向矩 D 和通道银行，再在同一整数单位相加、carry、一次 RN-even FP32 舍入；保留独立键轴和逐通道有限性隔离，原解析 tangent 图通过选值 Function 接回。
- `joint_softmax_contraction_sum` 先执行原两个 `softmax_weighted_sum`，保持 primal、VJP 及无 dual 路径。仅在两个真实方向存在且输出近抵消、绝对范围边界或局部非有限时读取原 logits/概率/消息及方向；缺失 logit 方向视作零，单概率支撑的直接消息方向仍可参与。要求双侧源有限且活跃，按调用方 token mask 排除无效 token。其余保留原方向，不引入 FP64 设备算术或新持久状态。
- `rgformer/geometry_ema.py`：真实 a_pool·z 与 z_pool·a 接入新联合得分入口，原 masked_mean、两个 softmax、得分 primal、gate scale/bias、Sigmoid、双支路融合及最终输出投影保持。Observation 与 GC/CGC 调用不改。
- 真实反事实：两键 p=q=[.5,.5]、两分支均值方向分别 [1,2**-25] 与 [1,0]，目标 token 的直接方向为零，z=[1,-1]、a=[-1,1]，两个独立方向为 .5-2**-26 与 -.5，EC-238 分别舍入后和为0，联合值为 -2**-26。实际 gate_scale=2**26、score=0，dgate=-.25，目标输出由 [0,0] 恢复为 [-.5,+.5]。反号超范围局部方向例及次正规直接项另以独立 Fraction 位参考覆盖。历史 EC-238 反事实测试明确绕过完整新边界，保留原失败断言和所有功能断言。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次同次运行通过（1.153秒）；首次组合回归16项通过（9.405秒）；随后加强独立概率质量和直接方向算例，最终源码同次运行新增2项及14项直接相关历史回归，共16项（9.692秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖正常半 ULP 残差、局部反号 Inf 到有限 ±1、两个半最小次正规直接方向到一个最小次正规单位、真正最终 Inf、非单位且不同的存储概率质量、普通强方向、单概率与双概率直接项、真实非有限行/通道隔离、非连续布局、双组和17通道跨块、带图/no_grad、原 primal/VJP。真实两组 Geometry EMA 使用合法零几何卷积深度、实际 pointwise 线性权重/偏置及 geometry 输入的同时 dual，共享与独立组、CPU FP32/BF16、交错目标 token、NaN padding 与全空样本、原训练 VJP 和绕过本轮联合边界的 EC-238 反事实均通过。既有 Geometry EMA 全类、Observation EC-238、GC/CGC EC-233/235/236/237、EC-228 真实两板三步样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 最终退出码。

执行命令（最终同次 unittest 运行）：

```text
python -m unittest -v tests.geometry_convolution.TestConvolutions.test_joint_softmax_contraction_sum_exact_direction tests.observation_encoder.TestGeometryEMA tests.dual_memory.TestObservationMemory.test_softmax_contraction_real_observation_memory tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_exact_message_fusion tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_real_gc_cgc tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_exact_message_cancellation tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_message_range_boundaries tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主选择 DESIGN §3.3 两个交叉池化方向的联合恢复。仅对双侧实际方向均存在、有限源且在非零概率支撑上具有活跃竞争或直接消息方向的输出通道，按最终方向近抵消 2**-18、首个正常 binade、最大有限值以下64 ULP 及局部非有限选取候选；这些是风险候选，不是全域误差界。每个概率银行保留各自实际质量，不假定为1。真实非有限有效源、未选强方向及无效 token 沿用原路径；真实最终 Inf 不有限化。不恢复上游 masked_mean、GC/CGC、pointwise MLP、BF16/FTZ 已丢失位，不改变原两个 primal 得分的 FP32 相加，也不扩展到后续 scale/bias、Sigmoid、互补门控及输出投影的跨算子联合方向；不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level 或整网全域正确舍入。联合候选会额外读取两银行因子、计算两套行矩与同单位整数银行，可能引入 GPU 同步及候选临时量；既有64行/16通道/2048 lane 分块不等于全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、候选比例、正式默认容量及长序列资源、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及未重跑全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-238 全部有效历史待验及 P0–P5 原状态保留，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_joint_softmax_contraction_sum_exact_direction`
- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_score_real_geometry_ema`

原技术、数据、整体施工规范、正式/诊断配置、依赖、人工样例及输入包已有 Git 历史保持。

## EC-238 · Observation Memory 与 Geometry EMA Softmax 收缩方向联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.237 / Git `f26e794d257feddd27e35eb50c4d55b123dbd6db`；输入 ZIP SHA256 `59d9e58b655563b4ec2e2b0f480bfbf76f0c186cc75ac8e1e5e729a19361e3e3`。

### 缺陷与生产实现

依据 DESIGN §3.3、§3.4、§8.3，接续 EC-237 明确保留的其他直接 Softmax 门控收缩缺口。原 Observation Memory 与 Geometry EMA 先调用 `masked_softmax` / `fp32_softmax`，再调用共享加权和。即使局部概率 JVP 正确舍入，舍弃的低字仍可能决定最终消息或得分的有限残差。

- 新增内部 `rgformer/_softmax_contraction.py`：将原 convolution.py 中 EC-231–237 的宽行矩、联合消息归约、逐通道风险选择和直接门控收缩移动到共同模块，采用 `_WideSoftmaxDirectionValues`、`_WideSoftmaxMessageDirectionValues`、`_softmax_message_direction_risk` 和 `softmax_weighted_sum` 名称。convolution.py 保留原本地入口别名和真实调用；GC/CGC 数学及筛选逻辑不改变。共享模块不依赖卷积、memory 或 GeometryEMA，不增加参数、状态或外部依赖。
- `rgformer/memory.py`：仅把真实 fine bank 多层融合换为 `softmax_weighted_sum(logits, weights, messages, valid=level_mask)`；保留原 sampling、interpolation plan、精确 fine source、独立 coarse projection、type embedding、输出归一化和原 mask；同一权重只求一次。真正的无效层/空样本已由调用方隔离，不恢复无效值。
- `rgformer/geometry_ema.py`：保留两个实际 masked_mean logits，概率仅计算一次；用同一共享入口分别执行 a_pool·z 与 z_pool·a 的跨通道收缩，消息维为 token，转置布局保持；原交叉得分相加、scale/bias、Sigmoid、最终双支路融合与投影不变。
- 对选中有限通道，由原存储因子联合计算 Σ[p_i(Mg_i-D)m_i+p_i dm_i]，M=Σp_i、D=Σp_i g_i，g_i=实际直接 logit direction；CGC 既有 pre-square 几何路径仍使用 g_i=b_i-2Σ(r_ia·dr_ia)。不把概率质量假定为1。复用 19/8/27-limb 行矩、44-limb 联合消息银行、2**-745 整数单位与最终 RN-even FP32 舍入；原解析 tangent 图经选值 Function 接回，普通 primal/VJP 不变。无新 FP64 生产张量，分块保持。
- 真实旧边界反事实：Observation 三层实际模型前两层概率均 .5，logits 方向 [1,2**-25]，两个消息通道分别 [1,-1] 与 [-1,1]，两层直接方向分别为 -.5 与 +.5。旧融合方向两个通道均为0，精确存储因子联合结果 [-2**-26,+2**-26]，新生产输出逐值恢复；单有效层、coarse bank 及 padding 按原语义。真实 Geometry EMA 的两种构造分别在 a_pool 或 z_pool 路径得到 -2**-26 的交叉方向残差，另一个交叉项在目标 token 方向为0；gate_scale=2**26 时 dscore=-1、score=0、dgate=-1/4。旧目标输出方向 [-.25,-.25]，新版 pointwise 池化方向恢复 [-.5,0]、geometry 池化方向恢复 [0,-.5]。原普通前向与训练 VJP 逐值一致。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。两项新增真实功能专项首次同次运行通过（1.672秒）；最终源码同次运行新增2项及22项直接相关历史回归，共24项（16.629秒），全部通过、0失败、0错误、0跳过，退出码0。Observation 使用真实三层模型、两点插值、实际学习 fusion bias dual、双特征方向、缺失层、单有效层、NaN padding、全空样本、独立 coarse bank；Geometry EMA 使用合法零几何卷积深度的真实双组模块，分别从 pointwise 实际参数方向及 geometry 输入方向激发两个交叉池化收缩，测试共享和独立组参数、交错目标 token、真实 gate_scale、Sigmoid 与最终输出投影。两条链路都覆盖 CPU FP32/BF16、带反向图/no_grad、原 primal/VJP 一致及同一模型仅绕过新入口的旧边界反事实。既有 EC-237 Fraction/RN-even 位参考、GC/CGC 实际门控、EC-232/233/235/236、Geometry EMA 全类既有真实 GC/CGC 与普通训练、Observation 默认隐藏 GELU/归一化/插值、EC-228 真实两板三步样本通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响最终退出码。

执行命令（同次 unittest 运行）：

```text
python -m unittest -v tests.dual_memory.TestObservationMemory.test_softmax_contraction_real_observation_memory tests.observation_encoder.TestGeometryEMA tests.dual_memory.TestObservationMemory.test_multilevel_observation_memory_full_forward_ad tests.dual_memory.TestObservationMemory.test_hidden_gelu_observation_memory_forward_ad tests.dual_memory.TestObservationMemory.test_peaked_fusion_softmax_preserves_both_level_gradients tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward tests.dual_memory.TestObservationMemory.test_shared_interpolation_plans_real_encoder_and_checkpoint tests.dual_memory.TestObservationMemory.test_post_affine_jvp_real_observation_output_norm tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_exact_message_fusion tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_real_gc_cgc tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_exact_message_cancellation tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_message_range_boundaries tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主选择 EC-237 尚未接入的 Observation 多层融合与 Geometry EMA 两个直接 Softmax 交叉收缩，将共同实现抽取为独立内部数值模块而非重复复制或让 memory 依赖卷积模块。每个收缩独立保留实际 FP32 logits/方向、概率、消息及消息方向，并沿用既有至少两个非零概率支撑、活跃方向、零/次正规/非有限 dp、近抵消及输出范围的风险候选与有限源逐通道隔离；候选不是全域舍入误差上界。无 dual、message-only dual、单支撑、未选通道和真实非有限源沿用原路径。不恢复上游 masked_mean、插值、门控 MLP、BF16/FTZ 已丢失的位；Geometry EMA 的两个交叉点积仍按原顺序相加，不承诺跨这两个点积、后续 scale/bias、Sigmoid、互补门控或输出投影的联合精确方向，不承诺任意整网方向、极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。共享整数工作区的64行/16输出通道/2048 lane 分块不等于总显存上限；实际池化输出 token 数较大，真实候选比例、设备同步及资源须在目标容量测量，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、正式默认容量及长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑全量 test_core/CLI/监督模块继续统一待验。EC-01 至 EC-237 全部有效历史待验及 P0–P5 原状态保持，不要求用户逐轮分散验证。

最终统一验证入口：

- `tests.dual_memory.TestObservationMemory.test_softmax_contraction_real_observation_memory`
- `tests.observation_encoder.TestGeometryEMA.test_softmax_contraction_real_geometry_ema`

原技术、数据、整体施工规范、正式/诊断配置、依赖、人工样例及输入包已有 Git 历史保持。

## EC-237 · GC/CGC 多尺度 Softmax 门控方向与消息融合联合恢复

**状态：** 正式生产源码整改完成；直接相关 CPU 功能通过，目标实机待验。输入 v4.1.236 / Git `bdcf376a8d58f5b14e37a941bfd296de3358aeef`；输入 ZIP SHA256 `0c5a2727c4387620217447384d09a04c344e7020004f71b9ac1eff9343defdaa`。

### 缺陷与生产实现

依据 DESIGN §3.2、§3.5、§8.3，EC-237 接续 EC-236 明确保留的多尺度融合缺口。原真实 GC/CGC 门控先调用 `masked_softmax` / `fp32_softmax`，再调用共享加权和。即使局部权重 JVP 正确舍入，舍弃的低字仍可能决定最终融合的有限残差；已存储的零方向也不能表示放大后的非零竞争。

`rgformer/convolution.py` 新增 `_scale_gate_weighted_messages(logits, weights, messages, valid=None)`，接入 GC 规范化消息、GC 可选 unweighted mean 及 CGC 多尺度消息三个实际入口。保持原共享概率（GC 两分支只求一次）、原加权和 primal/VJP 及普通方向，只有实际权重 dual 才读取原 FP32 门控 logits 及方向。GC 的无效 logits 和方向先按原 mask 清零，空行和单概率支撑不触发联合竞争。有限有效源、存储非零概率与方向活跃性限定候选域；零/次正规或非有限的局部 dp 行进入风险选择，其余行复用 EC-235/236 逐通道近抵消与范围保护，再检查消息与直接消息方向的通道有限性。无 dual、message-only dual、未选通道和真实非有限有效源保留原行为。

复用 `_CGCWideDistanceDirectionValues._lane_score` 的19-limb 分数银行及 `_CGCWideMessageDirectionValues` 的共享行矩和44-limb 联合归约：多尺度直接门控令 g_i=dg_i，不分配虚假几何张量；CGC 邻边路径仍为 g_i=b_i-2Σ(r_ia·dr_ia)。对选中输出通道计算 Σ[p_i(Mg_i-D)m_i+p_i dm_i]，M=Σp_i、D=Σp_i g_i，保留实际概率质量，不假定其精确为1；沿用 2**-745 整数单位和最终 RN-even FP32 舍入、64行/16通道/2048 lane 的既有分块上限。原 live analytic JVP 图通过选值 Function 接回；无新 FP64 生产张量、新参数、持久缓存、正式 YAML 或权重字段。

直接旧边界反事实：两尺度 p=[.5,.5]、dg=[1,2**-25]、m=[1,-1]、dm=[-.5,-.5]，旧结果0，新结果 -2**-26；dg=[2**-149,0]、m=[2**100,-2**100] 时旧结果0，新结果 2**-50；dg=[2,-2**-23]、m=[max,-max] 时旧结果 max，新结果真实 +Inf；dg=[1,2**-25]、m=[6*2**-149,0] 时旧结果 2 个最小次正规单位，新结果1个单位。负号对称。真实可控学习门控和位置参数同时注入方向，双组双尺度 CGC 的旧输出0、新输出 -2**-26；GC 的可选均值分支恢复相同值，规范化分支恢复 `(.5/(.5+EPS))*-2**-26`（FP32，按实际存储归一化因子；BF16 最终按 BF16 舍入），原 padding/全空行保持零。旧边界使用相同模型、相同权重、相同真实方向，仅绕过新融合入口。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项专项通过；首次组合16项中15项实际通过，1项历史测试入口误指 TestConvolutions 而非 TestComponents，未执行该历史测试（非生产功能失败）。修正实际测试类路径并加入既有 EC-228 两板三步完整样本回归，最终同次运行新增2项及15项直接相关旧回归，共17项（12.646秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction/RN-even FP32 位参考覆盖双组反号、联合消息方向、独立门控方向、非单位存储概率质量、零/次正规 dp、真实上溢、次正规中点、非连续布局和17通道跨块、mask 无效 logits/方向、单支撑/全空行、真正非有限源/通道、普通强方向、带图/no_grad 与原 primal/VJP。实际 FP32/CPU BF16 双组双尺度 GC/CGC、query chunk 1/3、GC 规范化及可选均值、padding 与空样本、原门控和位置参数 VJP 通过；相关 EC-232–236、GC 权重归一化 JVP、GC/CGC 正常前后向、CGC 饱和距离 checkpoint autocast 和 EC-228 实际样本通过。解释器的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响最终退出码。

执行命令（同次 unittest 运行）：

```text
python -m unittest -v tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_exact_message_fusion tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_real_gc_cgc tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references tests.geometry_convolution.TestComponents.test_gc_normalization_forward_ad_real_grouped_messages tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_exact_message_sum tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_exact_message_cancellation tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_cancellation tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_message_range_boundaries tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_range_boundary tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主选择 GC/CGC 已存储尺度门控 logits、方向、概率、消息和消息方向的联合恢复，不是跨所有上游网络或所有 Softmax 调用的精确 JVP。仅在至少两个存储非零概率且存在活跃门控方向的有限行中选择风险通道；复用零/次正规/非有限权重方向及 EC-235/236 的近抵消与输出范围候选。这些候选不是全域舍入误差界，未选强方向沿用原路径，共同方向或零输出可能保守选中。真正非有限有效源/消息通道保留原传播；无效 GC logits/方向按原 mask 隔离。真最终 Inf 不有限化。不恢复上游已丢失的邻边聚合方向、门控 MLP/BF16/FTZ 位、输出投影范围，不改变独立 Softmax 或共享加权和 API；不扩展到 Observation/Geometry EMA 的其他门控融合，不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。真实门控 dual 需位筛选、候选索引/同步及复用整数工作区；不声称加速或全局显存上限。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、实际候选比例和资源、正式默认容量及长序列吞吐/显存、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未重跑全量 test_core/CLI/监督模块继续统一待验。EC-01 至 EC-236 全部有效历史待验与 P0–P5 原状态保持。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_exact_message_fusion`
- `tests.geometry_convolution.TestConvolutions.test_scale_gate_direction_real_gc_cgc`

原技术、数据、整体施工规范、正式/诊断配置、依赖、人工样例及输入包已有 Git 历史保持。

## EC-236 · CGC 正常数 Softmax 方向的消息次正规与上溢舍入边界恢复

**状态：** 正式生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.235 / Git `4a0d86b9f4e69002b7b021d0978308776a5b156f`；输入 ZIP SHA256 `49e629d1d0ed4c430b1df6265bd1482f034b6c041fd0ae34a0cae037120f3f90`。

### 缺陷与生产实现

EC-236 接续 EC-235 的正常数 dp 低字缺口（DESIGN §3.5、§8.3）。原风险尺度 `peak * 2**-18` 在微小输出时可能舍入为零，从而漏选非零次正规输出；最大有限值附近的输出即使不近抵消，也可能因独立 dp 先舍入而跨越真实上溢中点。

输入 v4.1.235 实际运行真实 `_cgc_weighted_messages`：p=[.5,.5]、db=[1,2**-25]、m=[6*2**-149,0]，存储 dp=[.25,-.25]，旧正向方向为 2 个最小次正规单位，精确存储因子结果略小于 1.5 个单位，应 RN-even 为 1 个单位；负号对称。另一行 db=[2,-2**-23]、m=[max,-max]，存储 dp=[.5,-.5]，旧方向为 max，精确方向为 max*(1+2**-24)，越过 FP32 上溢中点，应为 +Inf（反号为 -Inf）。两处实际基线复现及新版同输入修复均已运行。

`rgformer/convolution.py` 修改真实 `_cgc_normal_message_direction_risk`：消息峰值按 FP32 存储字去符号后沿键轴取整数最大，保留非连续布局和次正规活跃性，不依赖可能 FTZ 的浮点 max/min 判断；继续保留正常数权重方向的相对近抵消筛选。新增最终输出的幅值字保护：`<0x01000000`（零、次正规与首个正常数 binade）或 `>=0x7f7fffbf`（最大有限值以下64 ULP 至非有限）直接作为候选。原概率支撑、活跃竞争、有限源行/逐通道隔离及 EC-233/234 的宽/微小权重方向候选不变。仅选中通道继续复用既有 19/8/27-limb 行矩与44-limb 2**-745 工作单位银行，计算 Σ[p_i(Mg_i-D)m_i+p_i dm_i] 后一次 RN-even FP32 舍入；其中 g_i=b_i-2Σ(r_ia·dr_ia)，M=Σp_i，D=Σp_i g_i。真最终 Inf 不有限化，真实 NaN/Inf 源按原路径传播。普通强方向、无 dual、原概率、聚合 primal/VJP 及解析方向图保持，不引入新整数内核、FP64 生产张量、参数、缓存、配置、依赖或权重字段。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项专项首次运行中精确入口通过，真实模型 BF16 两个 chunk 子场景未通过：测试用 atanh(.5) 作为 BF16 学习权重，转换后实际 tanh 不再精确为 .5，错误地将不同存储因子视为同一参考。改用可在两种模式精确饱和为 1 的真实 tanh 学习系数及相应正常数输入，未放宽断言、未改变生产实现。修正后两项通过（0.984秒）。最终同次运行新增2项与16项直接相关旧回归，共18项（15.508秒），全部通过，0失败、0错误、0跳过，退出码0。

独立 Fraction/RN-even FP32 位参考覆盖全正常因子产生次正规、微小中点两侧、存储次正规消息、最大次正规/最小正常值转换、真上溢与联合直接项回到有限 max、双组反号、非连续布局、17通道跨块、带图/no_grad、真实非有限源及普通强方向隔离、原 primal/VJP。实际三 token 双组单尺度 CGC 使用可控真实学习权重和独立特征方向，FP32/CPU BF16、query chunk 1/3、实时几何缓存重复消费及特征/参考/偏置参数原 VJP 通过；在真实 FP32 邻边聚合边界读取 ±1 个最小次正规单位；CPU FP32 后续 2**100 输出权重将其恢复为 ±2**-49，旧反事实为 ±2**-48。BF16 仅断言真实 FP32 聚合边界，不声称下游转换保留该次正规位。EC-229 至 EC-235 的相关专项、正常 CGC 前后向、饱和距离 checkpoint autocast 与 EC-228 真实样本前向 AD 通过。解释器启动无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响最终测试退出码。

最终同次回归入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_message_range_boundaries
tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_range_boundary
tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_exact_message_cancellation
tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_cancellation
tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与集中待验

本轮自主选择首个正常数 binade 及最大有限值以下64 ULP 的输出范围保护，而非全域精确重算；这与 2**-18 近抵消风险尺度均为工程候选，不是误差上界或所有正常输出正确舍入承诺。零概率键的非零消息仍可保守扩大候选，精确零/共同方向仍可保守选中；位幅值归约可能增加整块 int32 临时量、候选比例和整数恢复成本，不宣称加速。恢复域是实际存储有限 FP32 坐标、方向、偏置方向、概率、消息及消息方向，不复算超越概率，不恢复上游已丢失位，不修复后续尺度融合或输出投影的 BF16/FTZ、超范围中间量或任意整网方向，不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level。既有分块不是总显存上限。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数归约、真实候选比例/资源、正式默认容量/长序列吞吐及显存、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/监督模块仍集中待验。EC-01 至 EC-235 全部有效历史待验及 P0–P5 原状态保持。

## EC-235 · CGC 正常数 Softmax 方向的消息近抵消联合恢复

**状态：** 正式生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.234 / Git `ebcc6027a2767c0b1b6a3b0d9e8da7b14947f2b1`；输入 ZIP SHA256 `cc5ee20a87dca612f7f3d652cbe459940b5f26e5204d1a9f90d9dad937f9ef7b`。

### 缺陷与生产实现

EC-235 接续 EC-234 明确保留的正常数权重方向低字缺口（DESIGN §3.5、§8.3）。基线 v4.1.234 实测：两键概率均为 0.5，学习偏置方向 [1,2**-25]，消息 [1,-1]，消息方向均为 -0.5。两个独立 FP32 权重方向均为正常数 [+0.25,-0.25]，旧聚合方向为 0，而按原存储因子的联合方向为 -2**-26（-1.4901161193847656e-8），本轮实际精确恢复。三键概率 [0.5,0.25,0.25]、偏置方向 [1,2**-26,0]、消息 [0,1,-1]、无消息方向时，旧聚合也错误归零，修复后为 +2**-28。实际两组两尺度 CGC 的第一 query，几何与特征方向联合近抵消，旧 FP32/BF16 输出方向均为零；新版两组第二通道分别精确为 -2**-27、+2**-27，第一通道仍为零。

`rgformer/convolution.py` 新增 `_cgc_normal_message_direction_risk` 并接入真实 `_cgc_weighted_messages`。保留 EC-233/234 的非有限及零/次正规权重方向风险候选，新增有限正常数竞争行的逐输出通道筛选：要求至少两个存储非零概率、概率支撑内存在原偏置方向或坐标×方向因子；原概率、偏置、几何及其方向必须有限。以有效概率支撑上的最大绝对存储权重方向乘消息幅值峰值为竞争尺度，有消息方向时再与最大存储概率乘消息方向峰值取最大值；筛选原聚合方向绝对值不超过该尺度的 2**-18 或非有限的通道，并要求消息有非零幅值。分别采用最大值/最小值归约，避免显式物化全量 dp*m、p*dm 的乘积银行；峰值溢出保守选中，峰值下溢仍能选择零输出。各通道继续检查所有原消息及方向有限性。复用 EC-233 的 19/8/27-limb 分数及行矩与 44-limb 通道整数银行，直接求 Σ[p_i(Mg_i-D)m_i+p_i dm_i]，g_i=b_i-2Σ(r_ia·dr_ia)，M=Σp_i，D=Σp_i g_i，以 2**-745 工作单位一次 RN-even FP32 舍入。普通强方向、无竞争/单概率支撑、真正非有限源的原传播、原概率、聚合 primal、原解析 VJP/方向图与无 dual 训练/推理不改。无需新增 FP64 生产张量、整数内核、模型参数、持久状态、正式 YAML、依赖或权重字段。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次运行全部通过（2.402秒）；最终同次运行新增2项及14项直接相关旧回归，共16项（14.526秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考核对正常权重方向的联合消息近抵消、无直接消息方向的三键竞争、几何弱项、正负残差、常值消息、真最终 Inf、真实非有限源/通道隔离、无源和单概率支撑、未选强方向、非连续布局、双组、2051键及17通道跨块、带图/no_grad、原 primal/VJP。实际三 token 双组双尺度 CGC 用可控真实学习权重，联合特征与几何方向，第一尺度贡献弱残差、均匀尺度门减半，FP32/CPU BF16、query chunk 1/3、实时缓存重复读取、原特征/参考/动态偏置参数 VJP 与旧边界反事实均通过。既有 EC-229 至 EC-234、正常 CGC 前后向、饱和距离 checkpoint autocast、EC-228 真实两板三步 FP32/BF16 样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告、Torch JIT 弃用警告不影响最终 unittest 退出码。

最终同次回归入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_exact_message_cancellation
tests.geometry_convolution.TestConvolutions.test_cgc_normal_weight_direction_real_grouped_cancellation
tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与集中待验

本轮自主选择正常权重方向在最终消息通道近抵消/非有限时的风险筛选，而不是对所有有限正常数方向全量精确重算。2**-18 是工程候选尺度而非全域误差上界；独立幅值峰值可跨键组合，零概率键的有限大消息也可扩大候选范围，共同方向或精确零亦可能保守选中。未选强方向及峰值下溢但非零结果的其它低字风险仍沿用原路径；局部消息或上游坐标减法/尺度、偏置 MLP、BF16/FTZ 已丢失的位、跨尺度融合或输出投影中的进一步范围恢复不在本轮范围。恢复域仅为已存储有限 FP32 几何、方向、偏置方向、概率、消息及消息方向，不重新求超越概率，不把真最终 Inf 有限化；普通解析方向图连接保留，不承诺极端 mixed/high-order AD、torch.func/vmap、嵌套 level 或整网方向全域正确舍入。真实权重 dual 路径新增峰值归约、逐通道候选、设备同步及原44-limb 工作区，既有分块不是总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数运算、真实候选比例及资源、默认容量、长序列显存/吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-234 全部有效历史待验及 P0–P5 原状态保持，不要求逐轮分散验证。

最终集中验证新增两项入口（CUDA 可用时进入设备分支，BF16 需设备支持）。重点记录正常 dp 的半 ULP、消息/直接方向相消残差、三键和弱几何项、真 Inf、无效通道/单概率支撑、普通强方向、跨键/通道块、分组双尺度实时缓存与原 VJP；评估真实数据的逐通道候选比例、峰值筛选和44-limb 工作区资源、设备同步、默认容量与长序列吞吐/显存。CPU 证据不能替代实机验收。

## EC-234 · CGC 下溢及次正规 Softmax 方向的消息聚合联合恢复

**状态：** 正式生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.233 / Git `982b7f23ad986976753f2e45ba912fac8a41a1c9`；输入 ZIP SHA256 `5fa9af0ec7e4d0aba604b6dc6f3ba16cc485a1637b62af09ca8f7548e8f015ee`。

### 缺陷与生产实现

EC-234 接续 EC-233 明确保留的有限权重方向下溢缺口（DESIGN §3.5、§8.3）。基线 v4.1.233 实测：两键存储概率均为 0.5，偏置方向为 [2**-149,-2**-149]，真实权重方向为 [2**-150,-2**-150]，独立 FP32 Softmax 正确舍入为 [+0,-0]。消息为 [2**100,-2**100] 时，旧真实聚合方向错误为 0，存储因子的联合方向为 2**-49（1.7763568394002505e-15），新版 CPU 实测精确恢复。非零次正规局部方向同样可能提前舍入丢失半 ULP。实际分组双尺度 CGC 的第一 query，旧 FP32/BF16 方向为零，新 FP32 两组第二通道约为 -5.0487e-28 和 3.7865e-28，第一通道仍为零。

`rgformer/convolution.py` 在真实 `_cgc_weighted_messages` 扩展既有风险选行：保持 EC-233 非有限权重方向候选；对有限权重方向直接检查 FP32 存储位，识别零及次正规幅值，且要求该 lane 的存储概率非零、行内至少两个非零概率、非零概率支撑上存在实际偏置方向或坐标×坐标方向因子。不依赖已经下溢的乘积或浮点 dp!=0，因而可识别半个最小次正规单位及有符号零。继续对几何、偏置、概率、消息及其方向做原有限源/逐通道隔离。复用 EC-233 `_CGCWideMessageDirectionValues` 的共享 19/8/27-limb 分数与行矩、44-limb 通道银行及 2**-745 单位，直接对 Σ[p_i(Mg_i-D)m_i+p_i dm_i] 一次 RN-even FP32 舍入；其中 g_i=b_i-2Σ(r_ia·dr_ia)，M=Σp_i，D=Σp_i g_i。无需修改独立 Softmax 的 FP32 方向语义；不复算概率，不新增内核、参数、持久缓存、正式 YAML、依赖或权重字段。普通无 dual、message-only dual、原聚合 primal/VJP 及未选通道沿用原路径。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项实际功能专项首次通过（4.145秒）。首次组合回归14项中两个历史反事实测试（EC-230、EC-232，各4个子场景）失败：只替换内部几何 Softmax 仍会被新版外层恢复，不再代表旧版真实边界；修改为绕过完整消息聚合入口，保留原失败断言和全部生产路径断言。最终源码同次运行新增2项及12项直接相关既有回归，共14项（13.913秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考核对偏置-only、几何-only、联合偏置/几何/消息方向、零及非零次正规权重、半 ULP、正负最小次正规和零、常值消息、联合项抵消、真实非有限通道/行隔离、普通行/零源/单概率支撑、非连续布局、双组、2051键及17通道跨块、带图/no_grad、原 primal/VJP。实际三 token 双组双尺度 CGC 使用真实可控学习权重，FP32/CPU BF16、query chunk 1/3、实时缓存重复消费、原参考/动态偏置参数 VJP 和旧边界反事实均通过。EC-229 至 EC-233、正常 CGC 前后向、饱和距离 checkpoint autocast、EC-228 实际两板三步 FP32/BF16 样本回归通过。解释器启动的无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告不影响最终退出码。

最终同次回归入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_tiny_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与集中待验

本轮自主选择以真实存储权重方向零/次正规为风险筛选，而非全量精确重算所有有限正常数方向。共同方向或恰为零的竞争也可能被保守选中；不承诺未选正常数方向的低字、局部消息方向已丢位、跨尺度融合/输出投影中的范围恢复，或整网任意方向全域正确舍入。数学域仅为实际存储 FP32 几何、方向、偏置方向、概率和消息原值/方向；不恢复上游坐标减法/尺度、偏置 MLP、BF16/FTZ 已经丢失的位，不重新计算超越概率。真实非有限源及真最终 Inf 保留原语义。原解析方向图连接保留，不承诺极端 mixed/high-order AD、torch.func/vmap 或嵌套 level。真实权重 dual 增加位检查、支撑计数、按组活跃性筛选及候选同步；选中行复用原44-limb 工作区，分块非全局显存上限，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数运算、候选比例、正式容量及长序列资源、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-233 所有有效历史待验及 P0–P5 既有状态保持，不要求逐轮分散验证。

最终集中验证在目标设备执行新增两项入口（CUDA 可用时进入设备分支，BF16 需设备支持）。重点记录实际存储位、正负零及次正规/FTZ、非零概率支撑、单概率与零源排除、有限源联合方向的低字、半 ULP、真正非有限源及跨键/通道块、真实双组多尺度缓存和原训练 VJP；评估真实候选比例、44-limb 工作区、设备同步、默认容量与长序列吞吐/显存。CPU 证据不能替代实机验收。

## EC-233 · CGC 超范围 Softmax 方向的消息聚合联合恢复

**状态：** 正式生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.232 / Git `44247b36818ba07833714cec787ce4728ec8892c`；输入 ZIP SHA256 `37678fbc458555878a69e6da822814bc62726a52837db54dc0461646f962610f`。

### 缺陷与生产实现

EC-233 接续 EC-232 明确保留的 Softmax→邻边消息聚合方向范围缺口（DESIGN §3.5、§8.3）。输入 v4.1.232 的实际算例：归一化相对坐标 [4,0,0]、[-4,0,0]，两边方向均为 [2**127,0,0]，动态偏置为零。存储概率均为 0.5，Softmax 的真实局部方向为 [-2**129,+2**129]，作为 FP32 正确暴露为 [-Inf,+Inf]。两个消息通道分别取 [0.125,-0.125] 与 [0.125,0.125]，旧聚合 JVP 为 [-Inf,NaN]，实际有限数学结果为 [-2**127,0]；新版 CPU 位模式与该结果一致。实际分组双尺度 CGC 的旧输出第一查询含 NaN，新版 FP32 两组第二通道分别约 -1.06338e38、7.97537e37，第一通道精确为零。

`rgformer/convolution.py` 新增真实 `_cgc_weighted_messages` 与 `_CGCWideMessageDirectionValues`，各尺度 CGC 直接消费此入口，不改变外部 Softmax、平方距离及共享加权归约的独立 FP32 合约。先保留原概率、原聚合 primal/VJP 和普通 JVP，只在真实权重方向有非有限项且实际存储几何、偏置原值/方向、概率有限时选择行；逐消息通道检查原消息及其方向有限性，无效通道保持原传播。复用 EC-231/232 的 19-limb 分数、8-limb 概率质量与 27-limb 加权分数残差，抽取共享 `_row_moments`、`_lane_residual`，不复制数学定义。从 g_i=b_i-2Σ(r_ia·dr_ia)、M=Σp_i、D=Σp_i g_i 直接求 Σ[p_i(Mg_i-D)m_i+p_i dm_i]，不预先舍入超范围 Softmax 方向。对概率、残差和消息的整数尾数乘积使用 2**-745 工作单位；21-limb 直接消息项以 2**-298 工作单位累计后精确左移447位，汇入44-limb 有符号通道银行并一次 RN-even FP32 舍入。概率行块至多64，通道块至多16，逐键通道乘积 scratch 至多2048 lane；跨组按索引读取共享几何，行质量和加权分数不按通道重复计算，不保存全键整数银行。真最终溢出、真正非有限源以及普通未选行保持原语义。不新增 FP64 生产张量、网络参数、持久缓存、正式 YAML、依赖或权重字段，普通反向训练、检查点与原概率不变。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项实际功能专项首次通过（2.787秒）；最终同次运行新增2项及10项直接相关旧回归共12项（10.976秒），全部通过，0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考核对有限恢复、常值消息零竞争、真实最终 Inf、极小消息与有符号次正规/半单位舍入、同时学习偏置与消息方向、异号抵消、非连续布局、独立组和真实非有限源/通道隔离、2051键及17通道跨块、带图/no_grad、原概率和原聚合 VJP。实际三 token、两组、两尺度 CGC 使用可控真实学习权重，FP32/CPU BF16、query chunk 1/3、实时缓存重复消费及原参考与动态偏置参数 VJP 均通过。历史 EC-231 的反事实测试同步改为绕过完整新消息边界，保留原失败断言，避免新版恢复掩盖旧缺陷。既有 EC-229/230/231/232、饱和距离 checkpoint autocast、正常 CGC 前后向和 EC-228 两板三步真实样本回归通过。解释器的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

最终同次回归入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_exact_message_sum
tests.geometry_convolution.TestConvolutions.test_cgc_wide_weight_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主限定为实际 Softmax 权重方向非有限、原存储因子有限的 CGC 邻边消息聚合，不是所有 Softmax、GC 或跨尺度融合的全域精确 JVP。局部权重方向仍可真实为 Inf；仅其下游有限源加权收缩在一次舍入后可恢复。未选择的有限权重方向（包括提前舍入、下溢以及弱方向丢失）沿用原路径，若局部消息本身已超范围、最终邻边聚合仍超范围但之后尺度融合或输出投影可恢复，或上游坐标减法/尺度、偏置 MLP、BF16/FTZ 已丢位，本轮不处理。对选中通道保持原 analytic JVP 的 AD 连接，不承诺极端非有限中间量的 mixed/high-order AD、torch.func/vmap、任意整网方向或超越函数全域正确舍入。真实权重 dual 增加有限性行筛选，选中行增加逐通道有限性检查、候选索引/标量同步与设备内整数工作区；分块不等于总显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加/进位、真实默认容量与长序列显存/吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及未重跑的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-232 所有有效历史待验及 P0–P5 既有状态保持，不要求用户逐轮分散验证。

## EC-232 · CGC 有限平方距离方向的弱竞争残差恢复

**状态：** 正式生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.231 / Git `f45209307206d42e1acdc716c27f1d09f9f44b3e`；输入 ZIP SHA256 `59b9289aaffd02a001d6f1954ae675c5923abfeabeee9583bb0eb81a58e0032e`。

### 缺陷与生产实现

EC-232 接续 EC-231 明确保留的有限局部方向舍入缺口（DESIGN §3.5、§8.3）。基线 v4.1.231 的实际算例：归一化相对坐标 [1,0,0]、[1,1,0]，方向 [2**100,0,0]、[2**100,.5,0]，动态偏置 [0,1]。两个 FP32 平方距离 JVP 都为 2**101，原概率 [0.5,0.5]，旧方向 [0,0]；精确存储因子给出的竞争方向为 [+0.25,-0.25]，新版实测完全恢复。局部平方距离 API 仍保持原有 FP32 合约。

`rgformer/convolution.py` 在真实 `_cgc_geometry_softmax_weights` 内增加 `_cgc_distance_direction_risk`：先保留 EC-230/231 原概率、解析方向图和有限源/真实非有限隔离；对实际存储非零概率的键检查原坐标与方向乘积是否活跃，以这些键的最大绝对坐标乘积乘 2**-18 与各键存储概率构成弱竞争风险尺度；选择普通 JVP 非有限、乘积峰值超范围/低于正常数范围或活跃行某个有效概率键的 JVP 落入该风险尺度的行。原 EC-231 的有限源局部非有限方向行始终保留。复用既有 `_CGCWideDistanceDirectionValues` 的 19/8/27 limb 有符号分数、概率质量、加权残差及每块最多2048 lane 的双遍计算；对选中有限源行按 g_i=b_i-2Σ(r_ia·dr_ia)、JVP_i=p_i·(Σp_j·g_i-Σp_j·g_j) 从原存储因子联合归约并一次 RN-even FP32 舍入，不先舍入距离方向或差分分数。几何-only、联合偏置方向、独立组及实时几何缓存共用路径。普通未选行原样通过，无 dual 普通训练/推理、primal、训练 VJP、模型参数、正式配置、权重 schema、依赖、检查点策略不变；不增加 FP64 生产张量或持久状态。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项功能专项首次通过（1.201秒）。首次组合回归发现 EC-230 历史反事实测试只替换内层 `_cgc_softmax_weights`，新版外层仍独立恢复该缺陷，因此该反事实不再代表旧版；修正测试替换完整几何 Softmax 边界、保留原零方向断言及所有实际前向/梯度断言后，最终新增2项及11项直接相关回归共13项（7.663秒）全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考覆盖有限共同方向吞弱轴项、单乘积低字舍入、正负次正规、全微小乘积、非连续布局、独立组、几何-only/共同偏置、2051键跨块、普通行与零几何行、真实非有限源、带图/no_grad、原概率和原 VJP。实际三 token、两组、两尺度 CGC 采用可控真实学习权重使自边概率饱和为零，旧边界第一 query 输出方向为零，修复后与独立解析竞争公式相符；CPU FP32/BF16、query chunk 1/3、实时缓存重复读取、原参考/动态权重 VJP 均通过。既有 EC-229/230/231、CGC 正常训练和饱和反向及 EC-228 两板三步 FP32/BF16 样本回归通过。解释器无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响最终退出码。

最终同次回归入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_finite_distance_rounding_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_continuous_squared_distance_joint_forward_ad
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_reference_gradient
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主选择有限局部舍入后弱竞争的风险选行，而非所有方向全量精确重算；2**-18 是保守工程筛选尺度，不是全域误差上界。未选行保留原方向舍入；仍可能存在不落入风险条件的有限误差。精确域只覆盖已存储 FP32 坐标、方向、偏置方向和概率，不恢复坐标减法/尺度、偏置 MLP、BF16/FTZ 上游已丢失位，不重新求超越概率。真实最终 Inf 和真正非有限源保留语义；极端高阶/mixed AD、torch.func/vmap、任意整网方向，以及真实 Softmax 方向超范围后在消息乘积/融合中本可恢复的情况仍未承诺。真实几何 dual 增加乘积峰值与按组概率筛选、布尔中间量、候选索引及既有双遍整数工作区；分块不是全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数散加与 carry、实际候选比例/默认容量/长序列显存和吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 及未重跑全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-231 的全部有效历史待验及 P0–P5 状态保持，不要求逐轮分散验证。

## EC-231 · CGC 平方距离超范围方向的 Softmax 联合恢复

**状态：** 正式生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.230 / Git `17dbe67af8297b41dc3daa2998530dae206a6391`；输入 ZIP SHA256 `23d1d4c1d7a5620710b83cecb653cf0cc4f6fc26aaa3da0702ace8ba0a2b7bc2`。

### 缺陷与生产实现

EC-231 接续 EC-230 保留的真实跨算子范围缺口（DESIGN §3.5、§8.3）。在 v4.1.230 中，归一化相对坐标 [0,0,0]、[1,0,0] 的方向分别为零和 [2**127,0,0]，局部距离平方方向 [0,+Inf]，原概率约 [0.7310586,0.2689414]，旧 Softmax 方向 [Inf,NaN]；有限源数学结果约 [+6.6904e37,-6.6904e37]。`rgformer/convolution.py` 新增 `_cgc_geometry_softmax_weights` 和 `_CGCWideDistanceDirectionValues`，真实 CGC 在各尺度消费原实时 `eta[..., :3]` 与原平方距离。保留 EC-230 原概率、反向图和普通方向路径，只选择局部距离方向非有限、原存储相对坐标及其方向、学习偏置原值/方向和概率全有限的行。对已存储 FP32 因子按 g_i=b_i-2Σ(r_ia·dr_ia)，JVP_i=p_i·(Σp_j·g_i-Σp_j·g_j) 一次舍入，不假定存储概率质量为1，不先把平方距离或分数方向舍入为 FP32。几何-only 与联合偏置方向共用路径；真正非有限源行及未选行保留旧行为。每 lane 19-limb 有符号分数、每行8-limb 概率质量和27-limb 加权点积/残差，使用既有 radix-2**30 整数尾数、乘法、carry、RN-even 末端缩放；工作单位分别为2**-298、2**-149、2**-447，最终乘 p_i 直接舍入。每个整数块最多2048 lane，行组最多256，跨组按索引读取共享几何，双遍按键重算分数而不保留全键整数银行。原平方距离 API 仍如实返回局部溢出，未修改模型结构、参数、损失、权重 schema、正式 YAML、依赖、普通训练反向、缓存及检查点策略；无 FP64 生产张量或持久新状态。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项功能专项首次运行全部通过（1.654秒）；最终源码同次运行新增2项及9项直接相关既有回归，共11项（10.415秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction 与 RN-even FP32 位参考覆盖有限源局部溢出、饱和零概率、超大公共方向与正负次正规竞争、真实最终 Inf、单/双方向、非连续几何、独立组、2051键跨块、真非有限源和普通行回退、带图/no_grad 以及原概率和 VJP 逐值保持。实际两组两尺度 CGC 使用可控学习消息核，在 FP32/CPU BF16、query chunk 1/2、同一实时几何缓存重复消费、单参考方向和同时动态偏置方向下均恢复有限输出，与独立解析公式一致；对照旧边界同样模型/方向输出含非有限值。原训练参考及动态偏置 VJP 与普通调用逐值相同。既有 EC-229/230 专项、CGC common-logit、饱和距离反向及 checkpoint autocast、实际 CGC 前后向、EC-228 真实两板三步 FP32/BF16 样本通过。解释器启动的无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

最终同次回归入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_wide_distance_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_continuous_squared_distance_joint_forward_ad
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_reference_gradient
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
```

### 边界与累计待验

本轮自主限定范围为实际存储 FP32 相对坐标/方向、学习偏置方向与已存储概率的有限源局部距离 JVP 非有限行。未选行沿用原数值（包括有限局部方向先舍入后可能丢位）；不恢复坐标减法/尺度、偏置 MLP、BF16/FTZ 上游已经丢失的位，不重新求超越概率或保证整网任意方向正确舍入。真实最终超范围仍返回 Inf，真实非有限源及非有限概率行保留原传播。选中修复值沿用旧解析方向图的 AD 连接，极端非有限中间量的 mixed/high-order AD 仍可能非有限，不承诺 torch.func/vmap 或嵌套 level。若真实 Softmax 方向已超 FP32 但后续消息乘积/融合可恢复，本轮不处理。普通训练保留原路径；真实几何 dual 增加有限性行筛选，整数修复有候选索引同步、双遍分块和设备 int64 运算，块预算不等于总体显存上限，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数位运算/散加/进位、实际默认容量及长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未运行全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-230 全部有效历史待验及原 P0–P5 状态保持，不要求用户逐轮分散验证。

## EC-230 · CGC 动态偏置与平方距离 Softmax 方向联合精确归约

**状态：** 生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.229 / Git `355ccc79e4cd85c18c3ff53130f3d8b9f44c5a8f`；输入 ZIP SHA256 `86472b7e7cda7f5170582e12eab7542cf716040007986f8c0fb5c1ce70d85496`。

### 缺陷与生产实现

EC-230 自主选择 DESIGN §3.5、§8.3 的真实 CGC bias-distance→Softmax 跨算子方向缺陷。基线 v4.1.229 中，原值 logits=[0,-1]、偏置方向 [2**100,2**100]、平方距离方向 [0,1]，旧逐项相减先舍入，Softmax JVP 为 [0,0]，新版为约 [+0.19661194,-0.19661194]。偏置方向 [FP32_MAX,FP32_MAX]、距离方向 [-FP32_MAX,0] 时旧中间分数方向溢出、JVP 为 [NaN,NaN]，新版恢复约 [+6.69035766e37,-6.69035766e37]，原概率完全相同。`rgformer/convolution.py` 新增 `_cgc_softmax_weights`，真实 CGC 每尺度使用该入口。仅当偏置和平方距离均有真实 forward AD tangent 时，拆出原有 `_cgc_log_weights` + `fp32_softmax` 的 primal/VJP，通过 `_CGCJointSoftmaxForwardAD` 接回方向，并用 `_CGCJointDirectionValues` 修复有限、两个方向银行均有非零存储项的整行。按已存储概率 p、方向 b,d 的成对恒等式 p_i·(sum(p_j)·b_i-sum(p_j)·d_i-sum(p_j·b_j)+sum(p_j·d_j))，不先生成舍入后的 b_i-d_i，不假设 FP32 概率质量精确为1；每行共享21-limb 有符号点积、8-limb 概率质量，复用原整数乘积、carry、质量乘法与最终缩放 RN-even 内核，在 2**-298 工作单位保留未舍入残差，最终乘 p_i 一次回写。块级累计复用65536项工作预算，行组最多256，最终逐 lane 整数 scratch 每块最多2048 lane；几何方向跨组使用 broadcast view。普通非 dual、单输入 dual、整行某一银行全零及真实非有限行沿用原方向或原生路径；选中行保持普通 live analytic JVP 图供正常 mixed AD，原 primal、训练 VJP、共享组反向归约、分块、多尺度、层内几何缓存、模型参数、损失、权重 schema、正式配置与依赖保持。无 FP64 生产张量或新持久状态。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。修正首次测试入口遗漏 import 后，新增2项专项通过（1.264秒）；最终源码同次运行新增2项与7项直接相关既有回归，共9项（8.736秒），全部通过、0失败、0错误、0跳过，退出码0。独立 Fraction / RN-even FP32 位参考覆盖共同超大方向、有限分数切向溢出、异号/抵消、次正规最终乘积、零概率、非连续布局、独立组、2051键跨最终 scratch 块、真实非有限/单方向回退、带图/no_grad 与正常混合导数、原概率和 VJP 逐值不变。真实分组 CGC 使用可控实际学习消息核、对两个尺度的真实动态边权偏置参数注入 2**100 共同方向，同时对参考点注入 .5 的 x 方向，FP32 和 CPU BF16、query chunk 1/2、同一实时缓存重复消费均通过；与独立解析方向相符，旧组合路径在相同模型和输入下输出方向全部为零，新路径保持 primal 及原参考/动态偏置 VJP。既有 EC-229 局部距离方向、CGC common-logit primal、饱和距离训练反向及实际 CGC 前后向、EC-228 真实两板三步 FP32/BF16 样本均通过。解释器无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响最终 unittest 退出码。

实际最终定向测试入口：

```text
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax
tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output
tests.geometry_convolution.TestConvolutions.test_continuous_squared_distance_joint_forward_ad
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives
tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_reference_gradient
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 9 tests in 8.736s
OK
```

### 边界与累计待验

本轮自主限定范围为有限、已存储 FP32 的 bias 与平方距离两个方向进入 Softmax 的联合范围与舍入，不是对底层超越概率、任意参数/坐标方向或整网 forward AD 的全域精确承诺。若平方距离本身的 JVP 已溢出为 Inf/NaN（包括远边饱和、真实局部方向超过 FP32 而加权后本可表示），或偏置 MLP、坐标差/尺度、BF16/FTZ 上游已丢位，则不能由本轮恢复；仍为后续真实缺陷施工候选。保留原 p、真实非有限来源传播、单分支和全零银行方向合约；有限双银行选中行使用成对概率质量定义，相对原近均值/普通舍入路径可能有末位区别。正常 mixed AD 继续用原解析 JVP 图，不保证极端中间溢出场景的高阶导数，不承诺 torch.func/vmap、嵌套 dual level 或任意混合高阶 AD。新增整数修复只在真实同时 dual 且有限、两银行均非零的行执行；真实联合方向会增加整行筛选、nonzero 同步、两次概率加权银行和逐 lane 整数运算，块预算不代表总体显存上限，也不声称训练或分析加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备位编码、int64 scatter/carry/整数舍入、默认容量与长序列显存和吞吐、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未运行全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-229 全部有效历史待验及 P0–P5 既有状态保持，不要求逐轮分散验证。

最终统一验证入口：

- `tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_exact_softmax`
- `tests.geometry_convolution.TestConvolutions.test_cgc_joint_logit_direction_real_grouped_output`

两项新专项在 CUDA 可用时进入相应设备路径。目标环境核查正负次正规位和零概率、同一 p 行的成对质量、极宽有限方向、真实 Inf/NaN 回退、单银行及全零方向、非连续布局、跨组共享、多尺度和缓存、原训练 VJP、正常 mixed AD；记录正常/极端联合方向候选行数、大键数与多组整行整数工作区、同步、实际显存/吞吐，保持正式配置，不把 CPU 证据视为 GPU 验收。

## EC-229 · CGC 连续平方距离核联合方向精确归约

**状态：** 生产源码整改完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.228 / Git `05dd8760c9bd9dc9c243d7925eceb7fe1344676a`；输入 ZIP SHA256 `ec9cc437817586ca064eca7a05fdeb3eb2d7e4e332dc6654f9481578b796b13e`。

### 缺陷与生产实现

EC-229 自主选择 DESIGN §3.5、§8.3 中实际可微 CGC 连续距离核的方向归约缺陷。基线 v4.1.228 中，两个参考点差为 [1,1,1]，参考方向差 [2**127,-2**127,1] 时，平方距离原值为3而 JVP 为 NaN；方向差 [2**100,1,-2**100] 时原 JVP 为0，而两个算例按实际存储因子独立有理数公式均为2。真实两 token CGC 的原值约 ±0.0237，旧输出方向分别为 NaN 和0。`rgformer/geometry.py` 增加实际 dual 专用 `_SpatialSquaredNormForwardAD` 与 `_spatial_squared_norm`，复用已有 `_spatial_dot_direction` 及共享有界整数乘积归约，把两个三轴方向乘积银行作为同一带符号和一次舍入，保留非候选原生逐坐标乘加次序。原距离平方 primal、普通无 dual 训练图、解析 VJP 先乘上游再相加、连续参考自身差、自边零方向均保持。`rgformer/neighborhood.py` 的 `ContinuousGeometry.iter_scale_geometry` 直接调用共享内核，真实 CGC 的独立尺度、分组、层内实时几何缓存及下游 Softmax/加权消息均消费修复方向；不另建后端、不增加 FP64 生产算子、参数或持久状态，不修改正式网络数学、配置、数据、权重 schema 或原检查点策略。输入包中 VERSION=4.1.228 而 Python 包 `__version__` 仍为4.1.226，本次两个版本字段统一为4.1.229。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增两项专项首次通过（1.144秒），最终源码同次运行两项新增与11项直接相关既有回归共13项（9.796秒），全部通过、0失败、0错误、0跳过，退出码0。专项对独立 Fraction 与整数最近偶数 FP32 编码核对大项相消、NaN 恢复、弱项假零、正负最小次正规、真实零、真实最终 Inf、真实非有限方向、非连续布局、带图/no_grad、正常混合导数、退出 dual level 后 VJP 与原表达式逐值一致。真实分组 CGC 使用可控实际学习权重（常值消息核、零几何偏置）隔离距离核路径，两个尺度1/2、两组、query chunk 1/2、真实缓存重复读取，CPU FP32/BF16 输出方向与独立解析参考一致，primal 及原参考坐标 VJP 逐值一致，no_grad 有限方向恢复。既有回归含空间 norm/dot JVP、连续参考微小梯度、实际 CGC 前反向、饱和距离训练反向、原 CGC common-logit 修复、Structure 多层缓存/检查点及 EC-228 实际两板三步 FP32/BF16 样本。基线实际完整模型学习参考方向及1387个参数张量联合方向 FP32/BF16 探测也能正常执行，不将其作为全域支持或正式学习验收证据。解释器无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响测试退出码。

实际定向测试入口（最终源码）：

```text
tests.geometry_convolution.TestConvolutions.test_continuous_squared_distance_joint_forward_ad
tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output
tests.foundation_geometry.TestPlateGeometry.test_spatial_dot_stable_forward_ad
tests.foundation_geometry.TestPlateGeometry.test_spatial_norm_stable_forward_ad
tests.foundation_geometry.TestPlateGeometry.test_continuous_geometry_tiny_direction_reference_gradient
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_reference_gradient
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives
tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint
tests.dual_memory.TestStructureMemory.test_fixed_observation_inputs_shared_across_structure_layers
tests.dual_memory.TestStructureMemory.test_structure_checkpoint_budget_fallback_and_no_grad
tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample
Ran 13 tests in 9.796s
OK
```

### 边界与累计待验

本轮自主范围仅为 CGC 平方距离局部 JVP：对选中实际存储 FP32 归一化相对坐标与方向的六项乘积联合精确舍入，沿用既有共享相对抵消、微小乘积、非有限中间结果与上 binade 候选及有界整数分块；普通未选方向保持原舍入。真实最终非有限不有限化，不恢复上游坐标差/除尺度、BF16/FTZ 已丢失位，也不保证真实已超 FP32 的局部方向经后续 Softmax 缩小后仍可恢复；该跨算子范围及原生饱和方向 NaN 的情形尚需另行按实际缺陷处理。不宣称任意整网参数/坐标方向、torch.func/vmap、嵌套 dual level、极端 mixed/high-order AD 或全域正确舍入。普通无 dual 路径增加公开 unpack_dual 查询，真实 dual 路径增加方向银行、候选 nonzero（可能 CUDA 同步）和共享整数工作区；分块非全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备存储位/整数 scatter、实际默认容量和长序列峰值显存、吞吐，真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 与未运行的全量 test_core/CLI/监督模块集中待验。EC-01 至 EC-228 所有有效历史待验及 P0–P5 既有状态保持，不要求用户逐轮分散验证。

目标统一验证入口：
- `tests.geometry_convolution.TestConvolutions.test_continuous_squared_distance_joint_forward_ad`
- `tests.geometry_convolution.TestConvolutions.test_cgc_squared_distance_joint_direction_reaches_output`

第一项在 CUDA 可用时含 CUDA 路径；第二项为 CPU 可复现，目标实机将模型、特征、坐标、方向及参考移至 CUDA 并使用同设备 autocast。核查非连续 FP32 存储、正负次正规位、有限相消/真实溢出、独立尺度、分组共享、连续参考缓存、普通 checkpoint 训练反向与 forward AD 活跃期间实时图策略；记录候选比例、同步及实际显存/吞吐。目标实机核验失败时记录实际现象，不修改正式配置以规避。

## EC-228 · 前向自动微分与梯度检查点执行兼容

**状态：** 源码施工完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.227 / Git `e561e6e18e11d60618cab53b60e9332d3f6c9abb`；输入 ZIP SHA256 `5658eed89074cea0b000323106c309b5800389c9f830f01ce5f4ad76093a7ef7`。

### 缺陷与生产实现

EC-228 自主选择 EC-227 保留的 forward AD 与非重入梯度检查点执行冲突（DESIGN §3–4、§6.1、§8.3）。基线 v4.1.227 实际 PredictionHeads dual 输入及全部三组 checkpoint 打开的真实 N+1 样本均抛出 NotImplementedError；原生最小实验中，checkpoint 显式 dual 张量报缺少 jvp，捕获参数或嵌套参数内的 dual 则可在前向成功后于退出 dual level 的反向重计算触发 CheckpointError（保存张量数不一致）。`rgformer/_activation_checkpoint.py` 集中定义 `checkpoint_allowed`：保留调用者请求与 grad-enabled 条件，在 forward AD level 活跃时使用原实时图，不尝试失败后重放、不 detach、不修改模型 runtime、不进入 no_grad。RGFormer 顶层策略及 Encoder/Stem 的整体残差与分块选择、GC 分块、SpatialAttention 分块、ObservationMemory 融合、StructureLayer 整体/分段、Decoder 的历史编码、固定 K/V 投影、共享历史关系、层级及预测头的实际重计算入口均接入同一策略；直接调用独立模块亦受保护。原普通 reverse-only 训练保持原非重入 checkpoint、preserve_rng_state、冻结参数和无梯度策略；退出 dual level 自动恢复原配置。不改变网络数学、原生 SDPA 策略、N+1 自回归历史/匹配、损失、参数、权重 schema、正式 YAML 或依赖。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增2项功能专项全部通过（4.796秒），另10项直接相关既有回归全部通过（44.779秒）；两次 unittest 退出码0，共12项通过、0失败、0错误、0跳过。新增实际预测头专项覆盖显式 input dual、捕获 EOS bias dual、空 level、真实训练 Dropout、退出 level 且恢复参数后的 VJP、相同 RNG 下与 checkpoint 关闭路径逐值一致、原普通 checkpoint 帧调用及 no_grad 跳过。真实两板三步样本专项使用 FP32 Encoder V 参数方向（Decoder 冻结）与 CPU BF16 历史注意力 V 参数方向，启用真实 Decoder/Head Dropout、8/4 几何/注意力块，分别对照全部 checkpoint 关闭、全部开启及显式向下层传递开启请求。对各实现的 checkpoint 调用设置断言，验证活跃 level 中无重计算；三步 geometry_raw/EOS 的 primal 与 tangent、总样本损失、退出 level 后原参数 VJP、RNG 状态逐值一致，JVP 与同次 VJP 点积吻合（BF16 近似容差），指标无 dual，runtime 不改变。测试使用人工数据库和非零小预测头末层权重以暴露模型方向，不代表学习效果。普通回归覆盖 SpatialAttention query chunk、GC/GRC 分块、真实 Encoder 插值计划、Structure 分段、固定 K/V 投影、预测头及历史编码、共享历史关系、冻结 Decoder 及真实 CPU BF16 checkpoint 样本。未重跑全量 test_core、监督模块或 CLI。解释器的无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响测试退出码。

新增功能专项：

- `tests.incremental_decoder.TestIncrementalIntegration.test_prediction_head_checkpoint_forward_ad_standalone`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

直接相关历史回归：

- `tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention`
- `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints`
- `tests.dual_memory.TestObservationMemory.test_shared_interpolation_plans_real_encoder_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_projection_checkpoint_formal_supervision`
- `tests.incremental_decoder.TestIncrementalIntegration.test_decoder_endpoint_checkpoint_preserves_formal_multiplate_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_shared_history_relation_checkpoint_full_sequence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence_frozen_decoder`
- `tests.set_supervision.TestRealSampleSupervision.test_cpu_bf16_checkpoint`

### 边界与累计待验

本轮自主选择按 forward AD level 统一停用 RGFormer 内部激活重计算，而不是仅检查显式输入是否携带 tangent；后者会漏掉捕获的参数方向和嵌套缓存。因此即使空 dual level 也走实时图。PyTorch 2.10.0 无公开 active-level 查询，已将唯一私有 `_current_level` 查询隔离在共享 helper；若未来 Torch 缺失该字段或字段类型不符，保守保留实时图而不猜测可安全重计算，需在升级依赖前复验策略及资源。本轮实现的是开启 checkpoint 配置时可正确执行 forward AD 的无重计算兼容路径，不是给 PyTorch checkpoint 新增 JVP 或保证同时获得重计算显存收益；活跃 level 下保存实时图与方向可能显著增加显存。外部用户自加 torch.utils.checkpoint 包装不受此策略保护。不宣称任意整网参数/坐标方向、torch.func/vmap、嵌套 level、极端 mixed/high-order AD 或跨线程 level 语义全部可用。目标 Windows/Python3.11/CUDA FP32/BF16、实际 math SDPA 与 FTZ、默认容量和长序列的显存/吞吐、完整 test_core/监督模块/CLI、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY 及完整 P5 仍集中待验。EC-01 至 EC-227 所有历史有效待验及 P0–P5 既有状态保持，不要求用户逐轮分散验证。

## EC-227 · SDPA 注意力前向自动微分与真实参数方向贯通

**状态：** 源码施工完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.226 / Git `ac8f844c56a8d2dfd92e05246c09c8bb91b74d0d`；输入 ZIP SHA256 `6fd4ae770225427c912897410810cbfd4d5e5571e4c459152d225fc58fb72afb`。

### 缺陷与生产实现

EC-227 自主选择实际 SDPA 方向计算缺口（DESIGN §3.3、§3.5、§4、§6.1、§8.3），将此前局部几何/监督 JVP 扩展至真正的注意力参数方向。基线 v4.1.226 在 PyTorch 2.10 CPU 上，FP32/BF16 Q/K/V dual 搭配无梯度布尔或加性 mask 触发 CPU Flash SDPA 的 NotImplementedError；实际关闭 spatial bias 的 SpatialAttention 与冻结、no_grad 的 HistoryAttention 也复现错误。`rgformer/attention.py` 新增共享 `_attention_sdpa`，仅真实 Q/K/V 或加性 mask 携带 forward AD tangent 时，通过公开 `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` 在当前调用选用原生可微 math SDPA。原值与切向从同一次调用产生，使用相同 mask、缩放和同一次 Dropout 随机实现；退出作用域恢复原后端设置。普通非 dual（包括仅进入 dual level）的调用继续使用原生 SDPA 及调用者原后端策略。正式 SpatialAttention（Encoder、Structure、双记忆读取）及 HistoryAttention 共用入口；保持全键读取、query 分块、dummy key、无效行清零、缓存、跨步梯度、训练 Dropout、配置、模型参数、权重 schema、损失数学及 N+1 机制，不新增依赖、持久状态、FP64 生产算子或独立注意力公式。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。新增3项功能专项全部通过（13.673秒），另13项直接相关既有回归全部通过（21.773秒）；两次 unittest 退出码0，共16项通过、0失败、0错误、0跳过。实际 FP32/BF16 Q/K/V 单独或联合方向、仅加性 mask 方向、布尔与加性 mask、带图/no_grad，与独立 FP64 注意力解析公式和反向梯度点积对照；原生 math Dropout 值/方向共享随机实现且 RNG 状态与单次原生调用一致。真实 SpatialAttention 含无效坐标/特征 NaN、padding、空记忆 dummy、学习空间偏置开关、分块全键读和 CPU BF16 autocast，输出及切向有效行有限、无效行零，原 VJP 保持。实际小容量两板三步 RGFormer，分别注入第一级 Encoder 空间注意力 V 投影权重方向和首个 Decoder 历史注意力 V 投影权重方向，FP32/BF16 均通过完整编码、固定记忆、增量缓存、预测头、匹配及唯一总样本损失；各步 geometry_raw、EOS logits 方向有限非零，日志无 dual，JVP 与该次原值 VJP 点积吻合（BF16 使用明确近似容差）。测试使用包内人工数据库及小的非零预测头末层权重以暴露真实参数方向，不代表学习质量。直接回归含全键数学、padding 隔离、原生 RNG、原有 mask 布局、历史关系、跨步梯度、普通及冻结 Decoder 非重入 checkpoint 训练反向等价和 EC-225 真实样本监督。解释器的无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告未影响测试退出码。

新增功能专项：

- `tests.observation_encoder.TestSpatialAttention.test_sdpa_native_math_forward_ad`
- `tests.observation_encoder.TestSpatialAttention.test_spatial_attention_live_forward_ad`
- `tests.set_supervision.TestRealSampleSupervision.test_real_attention_parameter_forward_ad_reaches_sample_objective`

直接相关历史回归：

- `tests.observation_encoder.TestSpatialAttention.test_direct_full_key_and_gradient`
- `tests.observation_encoder.TestSpatialAttention.test_invalid_spatial_edges_do_not_contaminate_backward`
- `tests.observation_encoder.TestSpatialAttention.test_inactive_query_projection_matches_removed_rows`
- `tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention`
- `tests.observation_encoder.TestSpatialAttention.test_uncached_static_attention_real_forward_backward_and_rng`
- `tests.observation_encoder.TestSpatialAttention.test_spatial_bias_final_mask_deferral_real_attention`
- `tests.observation_encoder.TestSpatialAttention.test_spatial_sdpa_mask_owned_layout_and_derivatives`
- `tests.incremental_decoder.TestDecoderMath.test_relation_direction_and_direct_attention`
- `tests.incremental_decoder.TestDecoderMath.test_history_relation_stable_forward_ad`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence_frozen_decoder`
- `tests.set_supervision.TestRealSampleSupervision.test_real_joint_plate_eos_forward_ad_reaches_sample_objective`

### 边界与累计待验

本轮自主选择原生 math 后端路由，而非另写 attention、强制所有训练使用 math 或尝试 fused 后端失败后重放。math SDPA 与 fused SDPA 的归约顺序、BF16 内部累计和 Dropout RNG 映射可能不同，仅保证同一次 math 调用的原值/方向一致，不保证与 fused 原值逐位一致；不承诺极端切向正确舍入。仅实测不启用 checkpoint 的真实 forward_ad，普通非 dual checkpoint 训练反向回归通过；不宣称任意参数/坐标整网方向、torch.func/vmap、非重入 checkpoint 的 forward AD 或任意高阶 AD 已验收。math SDPA 在真实 dual 时可能显式形成当前 query 块×全部 key 的注意力权重和额外梯度工作区，不保证 fused 后端的资源效率；目标 CUDA 后端支持、BF16/FTZ、显存、长历史吞吐及多线程后端作用域并发安全仍待实测。普通训练不强制 math，只有少量公开 unpack_dual 查询；不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、正式默认容量、长序列、真实工业数据学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5 和未运行的全量 test_core、监督模块及 CLI 集中待验。P0–P5 既有状态与 EC-01 至 EC-226 全部历史有效待验保持，不要求逐轮分散验证。

## EC-226 · 公开逐对 Plate 代价角点与厚度方向联合精确归约

**状态：** 源码施工完成；定向 CPU 功能通过，目标实机验收待执行。输入 v4.1.225 / Git `070393274211d673feee34b3e5329e1ae8d62f17`；输入 ZIP SHA256 `8378994e211fdeeecbc4d68b5facb42b5e08e834bb6e9c95c4941c4d618cc77c`。

### 缺陷与生产实现

EC-226 自主选择 EC-225 明确保留的公开 per-pair `PlateCostTerms.total` 跨分支方向范围缺口（DESIGN §5.2–§5.3、§6.1、§8.3）。实际单板同形 x 平移0.25、厚度差0.25、h0=1：beta=0.5、厚度权重1、中心与厚度方向各为2**-149时，旧两个方向均舍入为0，总方向错误为0；新总方向为2**-149，原 primal=0.125 保持。beta=0.125、厚度权重2、中心方向 FP32_MAX、厚度方向 -FP32_MAX 时，旧分量分别为 FP32_MAX 与 -Inf、总方向 -Inf，新总方向为有限 -FP32_MAX，原 primal=0.5625 保持。`rgformer/losses.py` 在实际同时 corner/thickness dual 且厚度权重非零时记录私有逐对系数，公开 total 按需复用固定 D4 所选物理向量和厚度差的实际存储方向；抽取共享块级角点/厚度未舍入有符号分子和联合 Plate 最终舍入函数。每对独立使用 C·h0²/4+H·w 的公共分子、h0²·beta 公共分母，沿用 68-limb radix-2**30 及 2**-1100 工作单位、整数尾数乘法、符号扩展、carry、精确除法和 sticky，最后一次 RN-even FP32 回写。每块最多341对（4092角点坐标），不跨对抵消；真实非有限因子仅所在行回退原分量方向传播，无新增主机同步或 FP64 设备运算。保留原已补偿 primal、两分量和三字段 tuple 接口、原训练 VJP、普通 live mixed AD 图、关闭厚度损失及单分支方向、tuple replacement/厚度 detach/dual level 结束后的行为。正式阶段和样本方向仍使用各自原有未舍入分子路径，不先调用公共逐对 total JVP。不改变 D4/Hungarian 匹配、配置、损失数学、参数、状态、权重 schema 或外部依赖。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，CUDA 不可用。两次定向 unittest 分别6项（2.696秒）和7项（10.268秒）全部通过，退出码均0；共12项不同测试（2项新增、10项既有，公开 API 新专项在补充 tiny-primal 场景后重复执行），13次测试执行，0失败、0错误、0跳过。独立 Fraction 与整数 FP32 最近偶数编码核对正负半/1.5最小次正规、负零、真零、有限宽范围中间溢出、真实最终 Inf、非二次幂系数、宽角点、极端 beta/h0/weight、非连续输入、跨块及非有限行隔离；真实 reversed Hungarian 和 D4 等价表示，CPU BF16 autocast、带图/no_grad、直接 matched_plate_cost、真实 primal tiny recovery、原训练 VJP 逐值不变、正常 mixed AD、关闭厚度、tuple replacement/detach 及 dual 退出。原 EC-144 tiny joint primal、EC-221/222/223/224/225 的定向功能回归，以及实际两板三步 EC-224/225 样本监督继续通过。解释器无关 spreadsheet runtime warmup 和 Torch JIT 弃用警告未影响 unittest 退出码。

新增专项：

- `tests.set_supervision.TestPlateSetMath.test_joint_plate_pair_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_public_matched_plate_total_joint_forward_ad`

直接相关历史回归：

- `tests.set_supervision.TestPlateSetMath.test_joint_plate_stage_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_joint_plate_direction_recovers_cross_term_range`
- `tests.set_supervision.TestPlateSetMath.test_sample_joint_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_sample_joint_direction_preserves_primal_and_reverse`
- `tests.set_supervision.TestPlateSetMath.test_joint_tiny_corner_thickness_cost_preserves_matching`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_matched_corner_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestPlateSetMath.test_matched_thickness_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_joint_plate_eos_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_joint_plate_forward_ad_reaches_sample_objective`

### 边界与累计待验

本轮只扩展公开逐对 matched Plate 总代价的真实同时双分支方向。对实际存储因子的有理数方向联合精确归约；非单轴线性径向归一化系数仍沿用 EC-223 近似，不承诺无理数全域正确舍入。上游四项角点切向、厚度差、BF16/FTZ 已丢失位不恢复；真实最终溢出和非有限方向保留传播，离散 D4/Hungarian 与 abs 零点保持原合约。不处理跨样本/优化窗口方向归约，不承诺任意极端 mixed/high-order AD、完整整网任意参数 forward AD、torch.func/vmap 或非重入 checkpoint forward AD。按需每次读取同时 dual 的 total 会执行逐对整数归约；块预算并非全局显存上限，不宣称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、int64 scatter/carry/division、实际资源与长序列吞吐、真实工业数据学习、正式默认容量、实际 TensorBoard、第三方 PLY、正常 EOS 与完整 P5 集中待验；未重跑全量 tests.set_supervision、test_core 或 CLI。P0–P5 状态及 EC-01 至 EC-225 所有历史有效待验保持。不要求用户逐轮分散验证。

## EC-225 · 正式样本 Plate + EOS 跨分支方向联合精确归约

**状态：** 源码施工完成；CPU 功能专项和直接相关回归通过，目标实机验收待执行。输入 v4.1.224 / Git `7705beda05e2f39b12f178c8ca8ad1c17e51eebc`；输入 ZIP SHA256 `7ca31a56bd7f360049a1dca036e941cceb7ea3a8238d895eff05b27818947aca`。

### 缺陷与生产实现

EC-225 自主选择 EC-224 明确保留的最终 Plate+EOS 样本方向跨分支范围缺口（DESIGN §5.2–§5.5、§6.1、§8.3）。在实际两板 reversed Hungarian 匹配、同形 x 平移0.25、beta=0.125、h0=1、厚度权重0、lambda_p=4、lambda_e=16、中心 x 方向 [FP32_MAX,1]、三个 EOS logits=[0,0,0]、方向 [-FP32_MAX,0,0] 时，旧分支分别为 +Inf/-Inf，原总损失 primal=11.840354919433594、JVP=NaN；新原值完全相同、JVP=2。单板 beta=0.5、中心和 ADD-logit 各有最小次正规方向、lambda_p=1、lambda_e=2 时，旧切向分别舍入为零；新联合切向恢复正/负 2**-149。rgformer/losses.py 抽出 EOS 未加权平衡分子 E（ADD sum + N×signed terminal），复用 EC-222/223 的厚度分子 H 和角点分子 C。对真实同时几何与 EOS dual，按正式目标 λp·C/(4Nβ)+λp·w·H/(Nh0²β)+λe·E/(2N)，将实际存储 FP32 阶段系数和几何系数写为整数尾数×二进制幂，使用公共整数分母 N·hi·hi·bi、按系数指数确定共同二进制单位及足够的 radix-2**30 limbs，对实际参与项执行符号扩展、精确左移、逐次尾数乘法与 carry，最后才精确整数除法并合并 remainder sticky，一次 RN-even 回写 FP32。共同单位不高于2**-150，保留全部参与源银行及额外进位/舍入空间；源银行仍按既有最多4096坐标/方向工作块归约（角点块4092）。`_reduce_sample_objective` 实际接入 `sample_training_loss`，只有成功获得联合方向时才延迟两个阶段 reducer 各自的 JVP；完整原 primal/VJP（含原总损失 tiny recovery）、单分支 JVP、指标分离、D4/Hungarian 决策和 N+1 全部保留。真实非有限因子回退原分支传播，不有限化；普通 live 解析图负责正常尺度 mixed AD。没有增加模型参数、状态、损失项、配置字段、板数限制、FP64 设备计算或外部依赖。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，CUDA 不可用。新增3项功能专项全部通过（8.173秒）；另外12项直接相关历史回归全部通过（21.193秒），两次 unittest 退出码0，共15通过、0失败、0错误、0跳过。独立 Fraction 及整数 FP32 最近偶数编码核对角点-only+EOS、厚度-only+EOS、三项同时、异号宽范围相消、正负半/1.5 最小次正规单位、真实最终 Inf、非二次幂系数、宽角点、极端 beta/h0/weights、4097项跨块归约；EOS 精确测试选 signed logits=0 或 >20，另以非恒定 sigmoid 测普通 mixed AD。实际 reversed Hungarian/D4 在带图/no_grad、CPU BF16 autocast、collect_total_units 开/关对照原 primal、指标与原训练 VJP 逐值一致，真实非有限方向保留传播。实际小容量 RGFormer 两板三步，FP32 普通权重及 CPU BF16 极小 Plate/EOS 阶段权重，同时参考中心/extent/厚度方向及最终 EOS affine bias 方向贯通总样本损失，与独立 FP64 固定匹配及 balanced EOS 参考一致；全部日志分离，center/thickness/EOS head 原训练梯度有限且普通权重下非零。未重跑完整监督模块、全量 test_core 或 CLI。解释器启动的非工程 spreadsheet runtime warmup 警告、Torch JIT 弃用警告未影响上述实际测试退出码。

新增专项：

- `tests.set_supervision.TestPlateSetMath.test_sample_joint_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_sample_joint_direction_preserves_primal_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_joint_plate_eos_forward_ad_reaches_sample_objective`

直接相关历史回归：

- `tests.set_supervision.TestPlateSetMath.test_joint_plate_stage_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_joint_plate_direction_recovers_cross_term_range`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_forward_ad_preserves_reverse_and_mixed_graph`
- `tests.set_supervision.TestPlateSetMath.test_joint_tiny_sample_loss_before_final_rounding`
- `tests.set_supervision.TestPlateSetMath.test_matched_corner_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestPlateSetMath.test_matched_thickness_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_joint_plate_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_corner_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_thickness_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_eos_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_joint_tiny_plate_cost_reaches_training_loss`

### 边界与累计待验

本轮只解决正式单样本总目标中已选几何方向与 EOS 方向的联合范围/舍入，不改变训练损失定义。当时公开 per-pair PlateCostTerms.total 仍为各已舍入方向之和（EC-226 已接续修复）；上游四项角点切向、厚度差或 BF16/FTZ 已丢失的位不恢复，不处理优化窗口跨样本方向归约。非单轴线性径向系数和 EOS 超越斜率沿用 EC-223/221 的归一化 FP32 近似（含上侧补数、极负尾部近似及<-400截断），仅承诺对实际存储因子所构成的有理数方向精确联合归约，不宣称无理数/超越函数全域正确舍入或任意极端 mixed/high-order AD。真实最终溢出保留 Inf，离散 D4/Hungarian 与绝对差零点保持旧合约。未承诺模型任意参数方向经过完整自回归历史、torch.func/vmap、非重入 checkpoint forward AD。联合路径只在真实同时 dual 时新增有限性标量读取、按系数确定的设备内整数工作银行及 carry/除法；目标 CUDA 同步、int64 scatter/除法、FTZ、实际显存和吞吐待实测，不声称训练加速。普通无 dual 的原数值与训练 VJP 保持；原 P0–P5 状态、EC-01至EC-224全部有效历史待验保持。目标 Windows/Python3.11/CUDA FP32/BF16、实际 TensorBoard/第三方 PLY、正式容量长序列、真实数据学习、正常 EOS、完整 P5 及尚未运行的回归由用户具备环境后统一验证，不要求逐轮单独验证。

## EC-224 · 匹配后角点与厚度阶段方向联合精确归约

**状态：** 源码施工完成；直接相关 CPU 功能通过，目标实机验收待执行。输入 v4.1.223 / Git `80f96c23cbd25e4c14a281dabc01574ab6456755`；输入 ZIP SHA256 `f05aea507a0ca5e2aeb4520a86e42b0052abf49473594deebcf12e7de47dccc1`。

### 缺陷与生产实现

EC-224 自主选择 EC-223 明确保留的同时角点/厚度阶段 JVP 跨分支范围缺口（DESIGN §5.2–§5.5、§6.1、§8.3）。基线在实际两块板、同形平移 0.25、厚度差 0.25、beta=0.125、h0=1、厚度权重1、阶段权重4、中心 x 方向 [FP32_MAX,1]、厚度方向 [-FP32_MAX,0] 的 Hungarian/D4 监督中，原 primal=1.5、切向=NaN（两支先得到 +Inf/-Inf）；新 primal=1.5、切向=2，符合独立数学参考。原先两个恰好半个 FP32 最小次正规量也分别归零，本轮在阶段联合归约后恢复正/负最小次正规量。rgformer/losses.py 保留原完整 primal/VJP 和单分支路径，仅实际 simultaneous corner/thickness dual 且厚度权重非零时接入 `_joint_plate_stage_direction`。复用 EC-222/223 原有限因子有符号银行，提取尚未除以板数、beta、h0 或乘阶段权重的角点分子 C、厚度分子 H；按原目标的方向 λ·(C·h0²/4+H·w)/(N·h0²·beta)，将两分子对齐到 2**-1100 单位的 68 个 radix-2**30 limbs，使用实际存储 FP32 标量整数尾数、正负银行扩展、准确二进制移位、逐次 carry。合并之后才乘阶段权重尾数、对 N/hi/hi/bi 做精确整数除法、合并余数 sticky，并一次 RN-even FP32 回写，避免单独舍入的方向先溢出、下溢或丢失相消残差。块级归约仍复用既有工作预算；不新增 FP64 设备运算、外部依赖、参数、状态、板数上限或损失项。普通 live 角点/厚度解析图提供正常尺度 mixed AD，真实非有限方向显式回退到原各分支传播。保持正式配置、公开 PlateCostTerms 三字段、匹配决策、指标分离、N+1、模型参数和原 checkpoint 训练反向语义。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，CUDA 不可用。最终实际 `tests.set_supervision` 定向运行 17 项（新增3项、旧相关回归14项，17通过、0失败、0错误、0跳过，unittest 耗时 15.391 秒）。新增测试以独立 Fraction 和整数最近偶数 FP32 位编码覆盖符号相消、分别溢出/下溢而联合结果可表示、正负最小次正规与半 ULP、真实最终 Inf、非二次幂系数、单轴线性/二次区、八分之一单位、极端 h0/beta/weight、4097项跨块归约；正常 mixed AD 与独立解析参考一致，真实非有限保留原传播。实际一/两板 reversed Hungarian/D4、带图/no_grad、CPU BF16 autocast 比较原 primal/VJP 逐值一致。实际两板三步 RGFormer sample_training_loss 在 FP32 普通 stage 与 CPU BF16 极小 stage 上同时注入参考中心、extent、厚度方向，固定实际匹配的独立 FP64 参考一致，日志分离，原 center/thickness/EOS head 训练反向有限且正常权重下非零。未重跑全模块、全量 test_core 或 CLI。

新增专项入口：

- `tests.set_supervision.TestPlateSetMath.test_joint_plate_stage_direction_exact_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_joint_plate_direction_recovers_cross_term_range`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_joint_plate_forward_ad_reaches_sample_objective`

直接相关旧回归：

- `tests.set_supervision.TestPlateSetMath.test_selected_corner_direction_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_corner_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestPlateSetMath.test_weighted_thickness_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_thickness_stage_exact_signed_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_matched_thickness_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestPlateSetMath.test_joint_tiny_sample_loss_before_final_rounding`
- `tests.set_supervision.TestPlateSetMath.test_joint_tiny_corner_thickness_cost_preserves_matching`
- `tests.set_supervision.TestPlateSetMath.test_stage_corner_vjp_preserves_subnormal_coefficients`
- `tests.set_supervision.TestPlateSetMath.test_stage_mean_thickness_vjp_preserves_tiny_coefficient`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_forward_ad_preserves_reverse_and_mixed_graph`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_corner_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_thickness_forward_ad_reaches_sample_objective`
- `tests.set_supervision.TestRealSampleSupervision.test_real_joint_tiny_plate_cost_reaches_training_loss`

### 边界与累计待验

本轮仅完成同一匹配后 Plate 阶段内角点与厚度的联合方向一次舍入。公开 per-pair total 及最终 Plate+EOS 仍为已舍入方向之和；不恢复上游已超 FP32 的四项角点切向或已丢失的 BF16/FTZ 位。非单轴线性径向系数继续使用 EC-223 的归一化 FP32 近似，不宣称所有无理数或极端 mixed/high-order AD 的全域正确舍入；绝对差零点和离散匹配/排列选择沿用原合约。不承诺模型任意参数方向经完整自回归历史、torch.func/vmap 或非重入 checkpoint forward AD。联合路径新增一次有限性标量读取、68-limb 共用工作银行及整数运算，目标 CUDA 同步、int64 scatter/carry/除法、FTZ、资源及实际吞吐待实测，不声称加速。普通无 dual 训练及单分支保留原公式。目标 Windows/Python3.11/CUDA FP32/BF16、真实 TensorBoard/第三方 PLY、正式容量长序列、真实数据学习、正常 EOS、完整 P5 及未运行回归仍集中待验。保留 EC-01 至 EC-223 全部有效历史待验，不要求逐轮分散验证。

## EC-223 · 匹配后 D4 角点稳定 JVP 与阶段监督

**状态：** 源码施工完成；CPU 专项通过，目标实机验收待执行。输入 v4.1.222 / Git `d0f37810540afeb65b86ccbd7e3d77e811e15853`；输入 ZIP SHA256 `8c86dc1dc8aaa45c16e0d6cefac4a07fb52bbd614b299890f442b5f20365505a`。

### 缺陷与生产实现

EC-223 自主选择 EC-222 明确保留的 selected corner forward AD 缺口（DESIGN §5.2–§5.5、§6.1、§8.3）。在真实 dual 路径中，于补偿角点差内核之前解包中心与相对角点的 primal/direction，仅原值进入既有几何补偿、宽向量、D4 与 joint cost 选择；保留原 first-minimum/Hungarian 决策、原训练 VJP、原 forward 数值和公开三字段 PlateCostTerms。使用同一选中排列收集 pred/ref 中心及相对角点的四项实际存储方向，以 `_exact_four_term_sum` 一次舍入，保留正常尺度 mixed AD live 图。普通和宽几何均以原选中向量（宽向量为 1/8 单位，方向仍为物理单位）计算 radial SmoothL1 的方向，不从已经舍入的 per-pair loss 反推导数。二次区使用 beta 公分母，线性区使用归一化 beta/物理范数的共享 FP32 系数，单轴线性精确为 ±1；采用 2**-640 单位的 40 个 radix-2**30 有符号 limbs，在每块最多 4092 个坐标产品中，将三个实际存储 FP32 因子的 72 位尾数乘积分拆后精确累加。stage 路径跨块共用银行，乘实际 stage 权重尾数，除以真实板数与 beta 尾数，合并 remainder sticky，再恢复 1/4 与二进制指数并一次 RN-even 写回。避免逐坐标、逐角点、逐板方向提前舍入或溢出。`_reduce_matched_plate` 复用完整原 primal/VJP，并支持角点-only、厚度-only 与同时几何方向；角点与厚度阶段 action 各自舍入后相加，未承诺跨分支一次舍入。无新增 FP64 生产设备算子、外部依赖、持久参数或板数上限。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程 2。新增三项功能专项通过（3.718 秒）。完整 `tests.set_supervision` 模块 75 项（74 通过、1 跳过、0 失败、0 错误，79.859 秒，退出码 0）。 新增测试覆盖宽指数有符号抵消、跨块归约、真实 D4/Hungarian 与普通/极小阶段权重、原 primal 及训练 VJP、no_grad 与正常尺度 mixed AD、实际两板三步 FP32/BF16 样本参考角点方向至总损失。首次新增专项的 BF16 极小 stage 样本方向真实舍入为零，因此将独立参考方向统一乘 32 以覆盖可表示非零的极小结果；未改变生产损失或阈值。

- `tests.set_supervision.TestPlateSetMath.test_selected_corner_direction_signed_reduction`
- `tests.set_supervision.TestPlateSetMath.test_matched_corner_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_corner_forward_ad_reaches_sample_objective`

### 适用边界与待验

本轮范围为已选择 D4 后角点局部 forward AD 及实际 N+1 样本参考角点方向；不承诺预测头任意参数方向经全自回归模型的 forward AD、torch.func/vmap、非重入 checkpoint forward AD 或极端高阶 AD。四项方向先形成实际存储 FP32 角点方向，若其真实和已经超 FP32，后续不恢复该已丢失方向。二次区和单轴线性以实际存储因子精确归约；非单轴线性范数及共享系数仍为归一化 FP32 近似，不宣称无理数径向斜率全域正确舍入。离散匹配/排列/分支边界不求导。真实非有限方向按普通公式传播。角点与厚度及 EOS 不作跨分支一次舍入；若分别舍入后抵消或先超范围，仍待后续实证处理。无目标 CUDA BF16/FTZ、长序列资源或真实工业数据验收；普通无 dual 路径保留原数学但未实测目标开销。累计历史待验不取消。

## EC-222 · 加权厚度稳定 JVP 与匹配后阶段监督

**状态：** 正式源码施工完成，直接相关 CPU 功能已通过；目标设备及累计实测待验证。输入 v4.1.221 / Git `3e2af3fefe8f67f846cb0e8542a6ffb55fb487fa`；输入 ZIP SHA256 `a1a879c4a56818ea4ec63a6d3339527e4f0fb77b047d7ba8f2fd14517b7f2c63`。

### 缺陷与生产实现

EC-222 自主选择 EC-221 明确保留的 Plate 监督 forward AD 缺口中的加权归一化厚度分支（DESIGN §5.2–§5.5、§6.1、§8.3）。基线 v4.1.221 的实际 `_weighted_thickness_rho` 在带反向图的 dual 输入上抛出 NotImplementedError；no_grad 下实际 FP32 x=2**-100、dx=2**100、beta=2**-149、h0=2**100、w=2**127 的方向错误为 Inf，独立数学参考为 2**76，新实现返回约 7.5558e22。`rgformer/losses.py` 将既有 `_WeightedThicknessRho.backward` 的解析 action 原算术抽出复用，只对真实 dual 解包原值、保留原 primal/VJP 并附加局部方向；保持原普通路径和稳定二进制范围保护。Hungarian 代价矩阵显式分离全部几何输入的 reverse/forward AD，匹配仍由原 FP32 代价和 CPU 求解器决定；匹配后原值恢复、D4 次序、极小联合 corner/thickness per-pair total 及阶段单位元数据保持，恢复值不吞掉 live 厚度切向。阶段厚度-only 入口以原值运行完整既有 `_reduce_matched_plate_primal`（包括原 joint VJP），对实际存储绝对差 x、方向 d 独立计算 λw·[Σ_quad d·x+Σ_lin d·h0·beta]/(N·h0²·beta)。正系数 h0·beta 的精确二进制乘积用 host scalar 比较阈值并向上取 FP32 存储字，设备按字比较严格二次/线性分支；复用上一轮的整数方向乘积工具与 radix 除法，2**-900 单位、50 limbs radix-2**30、每块4096项的有符号银行，两项系数存储尾数和实际整数 N、h0²、beta 的整数尾数共同处理，逐次精确整数除法的 remainder 合并为 sticky 并只在末端最近偶数舍入；避免 per-pair 方向、均值、阶段权重及跨二次/线性组提前舍入、Inf-Inf 或下溢。普通 live 解析图保留正常尺度 mixed AD，真实非有限方向沿用原解析传播，禁用厚度不计算归一化比值；训练指标和 stage 单位不携带 dual。原正式监督/网络数学、配置、模型参数、权重 schema、checkpoint 训练反向和正式 N+1 语义保持，无新增 FP64 设备算子、依赖、持久状态或板数上限。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；新增4项功能专项最终全部通过（4.564秒）。随后完整 `tests.set_supervision` 模块72项（71通过、1目标CUDA BF16跳过、0失败、0错误，50.972秒，退出码0）。 局部测试覆盖非连续实际 FP32 存储、带图/no_grad、CPU BF16 autocast、零/边界/线性、宽范围 ratio/乘积恢复、正负最小次正规、真实 Inf、原 primal/VJP 逐值一致及普通 mixed AD。阶段专项以独立 Fraction 与独立 nearest-even 整数 FP32 位编码核对跨二次/线性组、4097项跨块相消、单项先溢出/下溢而联合结果可表示、真实最终 Inf、正负次正规及精确半 ULP、非 FP32 可表示 h0·beta 阈值邻字、两项极小系数和普通非二次幂系数；实际三板 reversed Hungarian 匹配在不同 plate 权重/启用或禁用 thickness 下保持匹配和 VJP，同时对 pred/target thickness 注入方向，真实极小联合 per-pair 前向恢复仍保留切向。实际小容量 RGFormer 两板三步 sample_training_loss 以 FP32 正常权重及 CPU BF16 极小 stage/大厚度系数，在参考 thickness-only 方向下从真实匹配到总目标与独立 FP64 固定匹配方向一致，所有日志分离且原 thickness/EOS head 的训练反向非零有限。CUDA 不可用；解释器启动的非工程 spreadsheet runtime warmup 警告不影响 unittest 退出码。

专项入口：

- `tests.set_supervision.TestPlateSetMath.test_weighted_thickness_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_thickness_stage_exact_signed_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_matched_thickness_forward_ad_preserves_assignment_and_reverse`
- `tests.set_supervision.TestRealSampleSupervision.test_real_target_thickness_forward_ad_reaches_sample_objective`

### 边界与累计待验

本轮自主范围为加权归一化厚度的局部 `torch.autograd.forward_ad`、固定匹配/固定 midplane 下 pred 或 target thickness-only 方向及真实 N+1 样本的参考厚度方向（不启用 checkpoint）；不宣称模型 thickness 参数方向通过自回归历史后的整网 JVP。同时携带 corner/厚度方向的 stage 入口不静默丢弃 corner 方向，显式拒绝尚无 selected corner JVP 合约的组合；radial、mixed-unit corner、extended selected corner 与 joint stage corner 等 forward AD 仍需按真实缺陷独立施工。局部 action 复用既有 FP32 近似/范围边界，不承诺全域正确舍入；阶段整数路径对有限的实际存储 x、d、beta、h0、w、lambda 与实际 N 计算所述有理数方向并单次 FP32 最近偶数舍入，不恢复 abs/difference、上游 BF16 或 FTZ 已丢失位，不保证离散 Hungarian/D4 分支边界的经典导数，绝对差零点沿用 abs 的零次梯度。真实非有限方向保留普通解析传播而不有限化，真实最终溢出保留 Inf。普通 live 图负责正常尺度 mixed AD，不保证极端 mixed/high-order AD 或 `torch.func.jvp`、vmap、非重入 checkpoint forward AD。Plate+EOS 末端仍为已计算两分支切向之和；不新修复跨分支方向范围。整数 JVP 路径包含按块的产品 scatter/carry、50-limb 归约和四次整数除法；目标 GPU 资源、同步、核启动开销与次正规/FTZ 未实测，局部工作预算不是全局内存上限，不声称加速。无 dual 的普通训练仍走原数值公式，增加少量 unpack_dual 查询和匹配输入 detach 视图。目标 Windows/Python3.11/CUDA FP32/BF16、正式容量及长序列、真实 TensorBoard、第三方 PLY、全量 test_core/CLI、真实数据学习、正常 EOS 与完整 P5 统一待验。EC-01 至 EC-221 全部历史有效待验（含 EC-200 未完成扩展28项）继续保留；不要求用户逐轮分散验证。下一轮若存在真实施工价值，优先定位 selected corner 监督 JVP 缺口。

目标设备复用上述独立参考及真实匹配，将 primal、direction、参考板件和真实模型放在 CUDA；重点核对 h0·beta 阈值的实际 FP32 字、signed scatter/carry、50-limb 末端 midpoint/多重整数除法、真实正负次正规/FTZ、极端系数、4096项块边界、原反向和实际 FP32/BF16 N+1 监督，以及 no-dual 普通训练、JVP 实际工作区和耗时。CPU 专项不是目标验收。其余直接相关回归见 CONSTRUCTION_REPORT.md；保留历史有效待验。

## EC-221 · 平衡 EOS 稳定 JVP 与真实 N+1 样本监督链路

**状态：** 生产源码施工完成，直接相关 CPU 监督模块通过，目标设备及累计验收待验证。输入 v4.1.220 / Git `06499360fe2cc96c04ae4236548c35dc198f5481`；输入 ZIP SHA256 `0eadf254f0fc5546f09f5a8103ccef949c575d1463c0e86c38ad3198dc0cdde9`。

### 缺陷与生产实现

EC-221 自主选择 EC-220 明确保留的监督 forward AD 缺口中的 EOS 分支（DESIGN §5.4、§5.5、§6.1、§8.3）。基线 v4.1.220 对实际三项 FP32 EOS logits=[0,0,0]、方向=[1,1,-1]，普通权重1及极小权重5×2**-149，带反向图的局部 dual 均抛出 NotImplementedError；no_grad 原路径还将方向带入本应分离的 EOS metric。rgformer/losses.py 在 _reduce_balanced_eos 的真实 dual 入口解包 primal，以原完整数值恢复及 VJP 计算 value、metric 和 tiny_units，独立计算 λ/2·[Σ sigmoid(s_i)·ds_i/N − sigmoid(−s_N)·ds_N] 并重新附加方向。保留 Softplus 的 x>20 线性分支、x∈[8,20] 的 1−complement 和 x<−80 的指数工作单位；有限方向使用 36-limb radix-2**30、2**-832 单位的有符号产品银行，每块最多4096项，在 ADD 和 N×终止 EOS 共同分子中精确归约存储 FP32 方向×归一化 FP32 斜率因子；实际整数 ADD count、存储阶段权重的整数尾数与半权重共同处理，最终最近偶数舍入，避免单项、均值、stage 或跨组提前溢出/下溢/抵消。原解析 Softplus 方向图通过 _RecoveredForwardValue 保留普通 mixed AD；真实非有限因子保留普通传播。_combine_sample_loss 在已有 tiny_units 的补偿分支中分离 primal 元数据并保留两项已计算的切向之和。普通非 dual 损失前向及原 _StageEOSVJP、D4/Hungarian/Plate、N+1 步、日志、模型参数、配置、权重 schema 与 checkpoint 反向语义不变，无新 FP64 生产算子、依赖、持久状态或板数上限。

### 本轮实际功能与回归证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；新增3项功能专项首次全部通过（2.163秒），随后完整 tests.set_supervision 模块68项（67通过、1目标 CUDA BF16 跳过、0失败、0错误，46.048秒，退出码0）。覆盖非连续 FP32 logits/方向、CPU BF16 autocast、带图/no_grad、primal 与旧 value/metric 逐值一致、metric/tiny_units 不携带 dual、最小次正规及极小阶段权重、宽指数/跨组/4096项边界抵消、上侧 sigmoid 补数、极负尾乘积先溢出/下溢而最终可表示、真实最终 Inf、真实非有限方向、独立240位 Decimal 参考、普通 mixed AD 的独立 FP64 参考及原 primal VJP 逐值对照。实际两板 RGFormer 三步监督分别以 FP32 普通权重和 CPU BF16 autocast 极小权重验证最终 EOS bias 方向到真实样本 total loss，所有三步 logits 保留方向，几何历史无 EOS 方向，原 EOS 及 center head 反向仍连通。完整监督回归含既有真实 FP32/BF16 checkpoint、匹配、D4、厚度、阶段及总损失、N+1 语义。CUDA 不可用；解释器启动时无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

新增专项入口：

- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_stable_forward_ad`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_forward_ad_preserves_reverse_and_mixed_graph`
- `tests.set_supervision.TestRealSampleSupervision.test_real_eos_forward_ad_reaches_sample_objective`

完整直接相关回归执行：`python -m unittest -v tests.set_supervision`（实际启动包装将 Torch CPU 线程数设为2）。未执行全量 test_core、目标设备或真实工业数据训练。

### 实现边界与统一待验

本轮自主范围为公开 balanced_eos_bce、阶段 EOS 归约和实际 RGFormer EOS-only 最终 FP32 affine bias 方向，仅用不启用 checkpoint 的完整小容量 N+1 样本链路；Plate 其余自定义监督算子的 forward AD、任意整网/坐标采样方向、torch.func.jvp、vmap、非重入 checkpoint 的 forward AD 与极端 mixed/high-order AD 仍未验收。斜率来自 FP32 sigmoid 或上侧补数及 x/8 指数尾部近似，整数归约对这些存储近似因子及实际整数 N 和存储 λ 执行精确产品/归约/一次末端舍入，不是所有真实超越函数值的全域正确舍入；−400 以下尾项自主截为零（有限 FP32 方向和阶段权重下单项幅度低于2**-321），不保证任意精确中点的最终方向符号/末位。真实非有限或不可表示的最终方向不有限化，不恢复上游 BF16/FTZ 已丢失位。ordinary live 解析图承担普通 mixed AD；不保证极端范围混合导数的正确舍入。最终 Plate+EOS 仅保留已计算切向之和，不新修复两分支切向各自舍入或跨分支范围问题。新 EOS dual 路径为每样本 O(N) 工作及有界归约块，整数核次数、目标设备 int64 scatter/carry/除法、FTZ 和吞吐未实测，不声称加速；普通无 dual 路径增加 unpack_dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、真实 TensorBoard、第三方 PLY、正式容量长序列、全量 test_core/CLI、真实数据学习及正常 EOS、完整 P5 统一待验，EC-01 至 EC-220 所有历史有效待验（含 EC-200 未完成扩展28项）保留。后续若存在真实施工价值，优先定位 Plate 监督 custom Function 及相关数值补偿的实际方向缺陷；不以轮数替代功能。

---

## EC-220 · 角点稳定 JVP 与真实历史编码链路

**状态：** 生产源码施工完成，直接相关 CPU 专项通过，目标设备及累计验收待验证。输入 v4.1.219 / Git `7aa502a47376899cf2d0a27170d0ffe2ed834aea`；输入 ZIP SHA256 `8b0e08ba954d9cf95c81e0a14b117333517658531d4af2db5568b2a4a27ed51d`。

### 缺陷与生产实现

EC-220 自主选择 EC-219 明确保留的角点 forward AD 缺口（DESIGN §1.1、§4.1、§5.2、§8.3）。基线 v4.1.219 实际 45° 旋转、extent=[1,1]、dextent=[2,0]、相对 (+,+) 角点的 x 方向：带反向图错误为 1.4142135381698608，no_grad 为 0.7071067690849304，独立双线性数学参考为后者。原 `_corner_diagonals` 的 `no_grad` 不会禁用 forward AD，导致 primal 数值补偿和 live−detach 锚各传播一次方向。`rgformer/geometry.py` 将相对/世界中面角点及实体角点原前向抽成 value 路径；仅真实相关 dual 进入 `_CornerForwardAD`，以解包 primal 的原训练图计算坐标，反向只向该 value 回传，不改变原普通非 dual 前向、VJP、高阶普通训练图或 D4 角点次序。`_corner_direction` 直接从实际 FP32 全 extent、thickness、rotation 及各方向构造 dc+1/2 Σ s_j(de_j R_j+e_j dR_j)，相对角点忽略中心，实体角点含正负法向。普通方向按轴成对归约；有限风险坐标以 2dc 作同一产品银行的一项、共享21-limb radix-2**30 精确累加（最多7项）并以 2**-299 物理单位直接最近偶数舍入，避免先减半丢位、单项溢出、跨中心/厚度抵消或半次正规项各自归零。`_SelectedGradientValues` 保留活的普通解析混合导数；无相关方向不制造零乘积，不从数值补偿反推导数。不改变正式几何定义、角点排序、网络数学、正式配置、模型参数、权重 schema 或 checkpoint 训练反向语义；无新增 FP64 生产算子、持久状态或依赖。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增3项功能专项首次全部通过（0.886秒），随后最终源码与42项直接相关既有回归同次全部通过（45项，15.791秒，0失败、0错误、0跳过，退出码0）。覆盖实际非连续 FP32 输入和 CPU BF16 autocast、带图/no_grad、相对/世界/实体角点、原 primal 逐值一致、中心/厚度单方向、无关中心方向、空板件、真实非有限、正负最小次正规、精确宽指数相消、未减半中间值超范围而末端可表示、真实最终 Inf、跨候选小分块、D4 交换与符号及独立 Fraction 最近偶数参考。普通 mixed AD 和原 primal VJP 与独立 FP64 或原普通图一致。真实 HistoryEncoder 合法线性 corner/history 投影通过近抵消角点的唯一学习 max 特征传递方向，FP32/BF16 输出与独立数学参考一致，带图/no_grad 一致、原训练反向有限。完整 TestPlateGeometry、旧历史角点池化/D4/真实学习投影、历史关系 JVP 与投影 VJP、增量 Decoder 跨步梯度、共享历史关系 checkpoint、启用/冻结 Decoder checkpoint 等价回归通过。CUDA 不可用；解释器启动时的无关 spreadsheet runtime warmup 警告未影响 unittest 退出码。

本轮新增测试入口：

- `tests.foundation_geometry.TestPlateGeometry.test_corner_stable_forward_ad`
- `tests.foundation_geometry.TestPlateGeometry.test_corner_forward_ad_preserves_reverse_and_mixed_graph`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_stable_forward_ad`

45项同次回归入口（CPU 线程2，unittest）：

```text
tests.foundation_geometry.TestPlateGeometry
tests.incremental_decoder.TestDecoderMath.test_d4_history_and_odd_position
tests.incremental_decoder.TestDecoderMath.test_history_corner_stable_forward_ad
tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent
tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection
tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad
tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient
tests.incremental_decoder.TestDecoderMath.test_history_relation_stable_forward_ad
tests.incremental_decoder.TestDecoderMath.test_history_projection_vjp_in_actual_incremental_relation_bias
tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients
tests.incremental_decoder.TestIncrementalIntegration.test_shared_history_relation_checkpoint_full_sequence
tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence
tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence_frozen_decoder
```

### 范围与待验

本轮自主范围为三类角点的局部 `torch.autograd.forward_ad` 及真实 HistoryEncoder 合法线性投影、固定唯一 max 分支（不启用 checkpoint）的实际 extent 方向；独立 Plate 字段方向测试不表示所有任意旋转矩阵方向均为物理可实现旋转。普通非候选 JVP 仍为 FP32 近似；候选选择自主沿用相对抵消（物理 |result|≤未减半 mass/6）、非零微小乘积（≤2×FP32 tiny）、极小末端、非有限中间结果及上 binade 判据。仅选中有限实际存储因子承诺上述角点方向数学的单次 FP32 舍入；不有限化真实非有限或不可表示最终值，不恢复上游 BF16/FTZ 已丢失位。原角点 primal、VJP 的既有数值边界保持不变；本轮不宣称新修复 primal/VJP 极端范围、所有高阶 AD、torch.func.jvp、vmap、非重入 checkpoint forward AD、默认完整 HistoryEncoder/整网或监督/采样方向已验收。新 dual 路径含展开产品银行、候选 nonzero（CUDA 可能同步）、有界整数回写及 primal 输出 clone；65536项局部工作预算不是全局内存上限，不声称加速；普通无 dual 路径新增相关字段公开 unpack_dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际整数 scatter/reduction 与半单位中点、候选资源、真实正式容量/长序列吞吐、全量 test_core/CLI、完整训练、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 均待最终集中验证。EC-01 至 EC-219 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。后续施工仍需按真实缺陷处理监督自定义算子的 forward AD 等独立范围。

---

## EC-219 · 空间范数与三维投影稳定 JVP 及 Decoder 历史关系

**状态：** 生产源码施工完成，直接相关 CPU 专项通过，目标设备及累计验收待验证。输入 v4.1.218 / Git `554a76ad4783ed86435136ebc0599beb2df84255`；输入 ZIP SHA256 `5cb422ddbc101bcc35929c6080359059861a842f8c24f4bca361ac2e22b323a9`。

### 缺陷与生产实现

EC-219 自主选择 EC-218 明确保留的空间 norm/dot 前向自动微分缺口。基线 v4.1.218 实际 dual 测试中，`spatial_norm` 和 `spatial_norm_half_units` 带反向图时报 NotImplementedError；no_grad 下 x=[1,1,1]、dx=[2**100,1,-2**100] 的范数方向错误为0（应为1/√3），`spatial_dot3(x,[1,1,1])` 的方向也错误为0（应为1）。`rgformer/geometry.py` 为普通范数与半单位范数补充解析 JVP 及真实 dual 分流，普通方向沿用原缩放范数和极小分量 VJP 算术，候选行从实际 FP32 存储因子累计 C=Σ(x·dx)、Q=Σ(x²)，复用21-limb radix-2**30 整数累加、平方比 midpoint 比较及最近偶数舍入，直接恢复 C/√Q 或选中半单位 C/(2√Q)，避免先舍入点积、方向、溢出或提前减半。三维投影新增 dual 专用解析分支，联合 da·b+a·db 的最多六个带符号乘积，复用原有选中整数乘积和恢复；普通非 dual 投影与训练 VJP 保持原图。历史中心差 low word 明确由 primal 产生并 detach，继续仅作 primal 数值修复元数据，不作为新增可微输入；JVP 与原双线性 VJP 一致。正式七维历史关系、模型参数、配置、权重 schema、几何定义、监督公式及原非重入 checkpoint 训练语义不变，无新增 FP64 生产算子、持久状态或新依赖。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增3项功能专项首次全部通过（0.881秒），随后与44项直接相关既有回归同次全部通过（47项，4.814秒，0失败、0错误、0跳过，退出码0）。范数覆盖实际非连续 FP32 输入、带图/no_grad、真实零、正负最小次正规、宽指数相消、有限输入真实最终 Inf、半单位保留可表示结果及独立240位 Decimal 数学参考；混合导数对独立 FP64 正常尺度公式通过。三维投影覆盖双方向乘积联合抵消、两个半次正规乘积联合恢复、单方向、标量和广播、分离元数据、真实非有限和真实最终溢出，并核对正常尺度 mixed AD 及 dual primal VJP。真实 Decoder 层 `HistoryAttention.relation_mask` 从实际 6D 参数化板件法向、历史中心 dual 经七维 `history_relations` 及其学习关系 MLP 得到距离和法向投影方向，FP32/BF16 偏置输出均保留正确方向；BOS 与自身关系保持零方向，原训练反向有限。完整 TestPlateGeometry、既有历史近共面与中心差尾字补偿、宽/极小点积、稀疏候选工作区、实际增量关系偏置、跨步训练梯度及 checkpoint 等价回归通过。CUDA 不可用；解释器启动时与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

本轮新增测试入口：

- `tests.foundation_geometry.TestPlateGeometry.test_spatial_norm_stable_forward_ad`
- `tests.foundation_geometry.TestPlateGeometry.test_spatial_dot_stable_forward_ad`
- `tests.incremental_decoder.TestDecoderMath.test_history_relation_stable_forward_ad`

47项同次回归入口（CPU 线程2，unittest）：

```text
tests.foundation_geometry.TestPlateGeometry
tests.incremental_decoder.TestDecoderMath.test_history_relation_stable_forward_ad
tests.incremental_decoder.TestDecoderMath.test_history_relation_near_plane_and_orthogonal_projections
tests.incremental_decoder.TestDecoderMath.test_history_projection_vjp_in_actual_incremental_relation_bias
tests.incremental_decoder.TestDecoderMath.test_history_center_subtraction_tail_and_joint_product_cancellation
tests.incremental_decoder.TestDecoderMath.test_history_center_subtraction_tail_in_actual_incremental_relation_bias
tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_preserves_exact_pair_residual
tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_in_actual_incremental_relation_bias
tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_recovers_unequal_product_tails
tests.incremental_decoder.TestDecoderMath.test_wide_center_tail_joint_projection
tests.incremental_decoder.TestDecoderMath.test_tiny_history_projection_rounds_joint_products_once
tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_nonopposite_high_words
tests.incremental_decoder.TestDecoderMath.test_sparse_history_projection_skips_ordinary_and_nonfinite_rows
tests.incremental_decoder.TestDecoderMath.test_sparse_history_projection_bounds_mixed_broadcast_workspace
tests.incremental_decoder.TestDecoderMath.test_relation_direction_and_direct_attention
tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients
tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence
```

### 边界与累计待验

本轮自主范围为共享空间范数（含三维半单位范数）和三维点积的局部 `torch.autograd.forward_ad`，以及真实 Decoder 历史关系到实际层 relation_mask 输出的链路（不启用 checkpoint），并非完整 SDPA、整网、全部监督或坐标采样方向的 forward AD 验收；不宣称 `torch.func.jvp`、vmap、非重入 checkpoint 的 forward AD 或极端高阶导数正确舍入。数值恢复仅针对选中的有限实际存储因子：相对抵消 |result|≤mass/3、非零微小项、非有限中间结果、上 binade，范数另检查丢失的 norm；选择阈值为本轮自主的保守实现细节，未选普通行维持 FP32 近似。零向量沿用原零次梯度约定，半单位标志由 primal 固定；真实非有限和不可表示最终结果不有限化，不恢复上游 BF16/FTZ 已丢失位，不改变原中心差、角点及 primal 投影数值修复范围。selected-value 修复仅保证选中有限因子的一次舍入，普通解析图仍承担 mixed AD；风险行内部的整数平方比比较、候选 nonzero 和可能的设备同步、临时张量及性能尚未目标实测，65536项分块预算不是全局内存上限；不声称加速。角点构造、监督自定义算子及其他整网 forward AD 缺口保留后续独立处理。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际整数归约与半单位中点、候选资源、正式容量和长序列吞吐、全量 test_core/CLI、完整训练、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 尚待最终集中验证。EC-01 至 EC-218 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

## EC-218 · 6D 旋转稳定局部 JVP 与实际板件预测 Head

**状态：** 生产源码施工完成，直接相关 CPU 专项通过，目标设备及累计验收待验证。输入 v4.1.217 / Git `d165547b71c852c9fe1bcdf995dae53ecfd36e1f`；输入 ZIP SHA256 `3c3a7b02ec682cb7a68126037acea839bc8c51b3e3c7c35c961c03700aa5eb5d`。

### 缺陷与生产实现

EC-218 自主选择 EC-217 明确保留的几何自定义算子 forward AD 缺口中的 6D 旋转参数化（DESIGN §1.1、§4.4、§8.3）。基线 v4.1.217 的实际 `rotation_6d_to_matrix` 在带反向图的 dual 调用抛出 `NotImplementedError`。`rgformer/geometry.py` 为 `_ScaledUnitize` 和 `_RotationCross` 增加 `jvp` 与真实 dual 分流（含 no_grad、无反向图）。单位化的对称 Jacobian action 复用原 `_unitize_vjp` 的三维配对行列式、近径向残差补偿及二进制物理指数回写，不从已经舍入的单位向量反推导数；原 EPS 严格退化判据和最不平行坐标轴选择仅依赖 primal，分支选定后的实际输入/可微 fallback 进入解析图。`_cross_direction` 对 `da×b+a×db` 的最多四个带符号存储 FP32 乘积联合选择，复用共享 21-limb radix-2**30 有界整数累加及 FP32 最近偶数舍入，避免两个叉积分别舍入、提前 Inf-Inf 或半次正规乘积各自归零。原普通 primal、原训练 VJP、正式旋转列轴、模型数学、配置、参数名、权重 schema 和既有 checkpoint 训练语义保持。无新增 FP64 生产算子、模型参数或持久状态。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；两项新增功能专项与33项直接相关旧回归同次全部通过（35项，4.101秒，0失败、0错误、0跳过，退出码0）。局部测试覆盖实际 FP32 非连续存储、带图/no_grad/无反向图、单方向及双方向、正负宽指数抵消、真实最终 Inf、真实非有限、正负最小次正规存储字、真实径向零、近径向 `[1,±2**-80,0]` 在 `[2**100,0,0]` 方向保留第一分量 `2**-60`、第二分量 `∓2**20`，可微 fallback、普通混合导数及独立 Fraction/FP64 参考。真实 `PredictionHeads` 使用合法无隐藏层的学习投影配置，FP32/BF16 实际输入经独立输出 Head 与 `parameterize_plate` 得到旋转矩阵，普通/平行/零 raw 的 JVP 与独立 FP64（按实际 FP32 轴选择）参考一致，带图/no_grad 逐值一致，原训练反向有限。全 `TestPlateGeometry`、增量 Decoder 的真实跨步梯度及 checkpoint 等价、预测 Head 初始化、EC-217 的 GC 两项 JVP 和 EC-215 共享激活 JVP 保持通过。解释器启动的非工程 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告未影响 unittest 退出码。CUDA 不可用。

实际同次运行入口（完整 TestPlateGeometry 包含两项新增测试）：

- `tests.foundation_geometry.TestPlateGeometry`
- `tests.incremental_decoder.TestDecoderMath.test_prediction_head_initialization_and_fp32`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_gc_normalization_forward_ad_real_grouped_messages`
- `tests.geometry_convolution.TestComponents.test_shared_activation_stable_forward_ad`

新增专项入口：

- `tests.foundation_geometry.TestPlateGeometry.test_rotation_local_stable_forward_ad`
- `tests.foundation_geometry.TestPlateGeometry.test_rotation_prediction_head_forward_ad`

### 边界与待验

本轮自主范围仅为 6D 旋转的局部 `torch.autograd.forward_ad` 及真实 PredictionHeads 小容量合法线性 Head 的固定分支方向；不宣称全部默认隐藏层/整网/任意几何或监督算子 forward AD、`torch.func.jvp`、vmap、非重入 checkpoint forward AD、离散分支边界的经典导数或任意极端高阶数值。单位化复用原 FP32 近似及行列式补偿边界，不承诺全域正确舍入；叉积 JVP 在非有限中间值、非零微小乘积、结果绝对值≥2**127 或相对抵消（|result|≤mass/3，自主采用对应原成对近抵消范围的保守阈值）时选择精确乘积联合恢复，仅入选有限因子承诺单次 FP32 舍入，未选普通结果保留 FP32 近似。真实非有限和真实最终溢出不有限化，不恢复上游 BF16/FTZ 已丢失位；原 primal 叉积的数值恢复范围保持不变；角点、空间 norm/dot、监督、后续几何及跨模块累积的 forward AD 尚需独立处理。叉积 JVP 新增临时产品银行、候选 nonzero（CUDA 同步可能）与复用的65536项整数分块工作预算；预算不是全局内存上限，不声称加速。无 dual 的普通无反向图路径增加公开 dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际叉积/单位化存储字、整数 scatter/reduction、候选及实际工作区、正式容量资源、长序列吞吐、真实数据学习及正常 EOS、真实 TensorBoard、第三方 PLY、P5、全量 test_core/CLI/完整训练集中待验。EC-01 至 EC-217 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

## EC-217 · GC 含 ε 邻边权重归一化稳定 JVP 与真实分组消息

**状态：** 生产源码施工完成，直接相关 CPU 专项通过，目标设备及累计验收待验证。输入 v4.1.216 / Git `c4d29334bd8936224844f4ec76be3a54a1c4e15d`；输入 ZIP SHA256 `890c15806bb91228367d4c29dba6d3d121b432656306dd371bf7327083c98858`。

### 缺陷与生产实现

EC-217 自主选择 EC-216 明确保留的 GC 含 ε 权重归一化 forward AD 缺口（DESIGN §3.2、§8.3）。基线实测 `_normalize_gc_weights` 的真实 dual 在有反向图时抛出 `NotImplementedError`；no_grad 时 w=[1,0,0]、dw=[1,0,0] 的主边方向为 9.5367431640625e-7，未保留正确 ε 残余。`rgformer/convolution.py` 为 `_GCWeightNormalization` 增加 JVP 与实际 dual 分流，保持普通前向及既有 VJP 不变。归一化雅可比非对称：JVP 为 `(dw-p*sum(dw))/D`，不能直接复用 VJP 的加权 upstream 点积。普通局部方向保留活的解析图；有限宽方向用 2**-96 工作单位控制中间范围。对选中的有限风险行，从实际存储因子共享累计 W=sum(w)、T=sum(dw)，按 `dw_i*(W+EPS)-w_i*T` 在 2**-298 整数单位构造精确有符号分子，复用既有 EPS 拆字、存储 FP32 D=EPS+sum(w)、radix-2**30 累加及除 D**2 最近偶数舍入。W/T 分别使用10/12 limb 有界质量，22 limb 分子容纳最宽方向和安全 scatter 下标；按原65536项工作预算分行与分邻边块，无 K×K Jacobian 或新增 FP64 生产算子。修复值与解析图分离，普通 mixed AD 保持两因子依赖；无效方向先 mask，真实非有限不进入整数恢复。主边 JVP 恢复为约 9.99998e-7，宽方向相消和方向和超范围也保留可表示最终结果。原正式公式、配置、模型参数、权重 schema、训练 VJP 与 checkpoint 语义不变。同时发现输入包 VERSION 为4.1.216、`rgformer.__version__` 仍为4.1.215，本轮两处同步为4.1.217。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2，新增2项功能专项及18项直接相关旧回归同次全部通过（20项，2.543秒，0失败、0错误、0跳过，退出码0）。独立 Fraction 最近偶数参考核对选中行实际 FP32 存储值，覆盖正负方向、2**100 宽跨度相消、有限最大值方向和超范围、次正规尾、零权重、无效 NaN 方向、全空行、非连续分组/广播 mask、强制跨行与邻边分块、带图/no_grad/无反向图。独立 FP64 参考验证普通 reverse-on-forward mixed AD 的权重与方向依赖；空轴与真实非有限传播通过。真实分组 GeometryConvolution 经学习 edge logit、Sigmoid、含 ε 归一化、固定消息、尺度融合与输出投影，在 FP32/BF16、正负方向、两种 chunk、no_grad 与带图模式得到独立 ε 导数参考，NaN padding 与全空样本隔离，普通训练反向有限。旧 GC 精确 VJP、真实分组边梯度、直接公式、GC/CGC 消息及 CPU BF16 和共享加权/Softmax JVP 回归通过。解释器启动时与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_gc_normalization_forward_ad_real_grouped_messages`
- `tests.geometry_convolution.TestComponents.test_gc_selected_quotient_exact_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_exact_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_finite_range_quotient_exact_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_epsilon_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_weak_outlier_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_wide_residual_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_hessian_and_invalid_rows`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestComponents.test_gc_finite_range_quotient_real_grouped_edge_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_real_grouped_edge_vjp`
- `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_signed_message_residual_reaches_output_and_vjp`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_fp32_weighted_sum_bilinear_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_stable_forward_ad`

### 边界与待验

自主范围为 GC 权重归一化和固定几何真实分组 GC 的局部 `torch.autograd.forward_ad` 特征方向（不启用 checkpoint）。选择条件为方向最大幅值≥2**96、方向和或残差相对抵消（32×FP32 epsilon）、非有限中间结果、极小/上界结果及极小竞争项；仅入选且满足有限非负权重、有限方向、有限存储 D 的行承诺上述数学分子的单次舍入。普通未选行仍为 FP32 近似；不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，不承诺宽/极端混合高阶导数正确舍入。现有 VJP 的 `_RepairedGCWeightVJP` 仍无独立 jvp，故不宣称 forward-over-reverse、任意整网 forward AD、几何/监督自定义算子、离散索引微分、非重入 checkpoint forward AD、torch.func.jvp 或 vmap 支持。新增 JVP 候选选择、索引 nonzero（目标设备同步可能）、22 limb 工作区和整行方向/修复银行的实际资源成本待测；65536项为局部工作预算非全局内存上限。无 dual 且无反向图路径新增公开 unpack_dual 查询，不宣称加速。CUDA 不可用；目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数 scatter/reduction、正式容量资源、长序列吞吐、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 实测、全量 test_core/CLI/完整训练均待最终集中验证。EC-01 至 EC-216 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

## EC-216 · 共享 FP32 特征池化稳定 JVP 与实际通道注意力

**状态：** 生产源码施工完成，直接相关 CPU 功能专项通过，目标设备及其他累计验收待验证。输入 v4.1.215 / Git `8816321828ceeef2bff869f7fe434e6481bf9fcb`；输入 ZIP SHA256 `224e0d43b3b4c7522a5dda5442c09650921f7e7901e00809eddaad9a9ad646f1`。

### 缺陷与生产实现

依据 DESIGN §3.2–3.5、§4.2、§8.3 和既有施工约束，不改变网络设计。

EC-216 自主选择 EC-215 明确保留的共享池化 forward AD 缺口。基线 v4.1.215 实测 `masked_mean`、`masked_mean_std`、`four_corner_mean` 在有反向图的实际 dual 调用均报 `NotImplementedError`；在 no_grad 下，对原始特征 [2,-2,0,0] 的全一方向，三种均值方向原返回0（正确值1）。`rgformer/components.py` 为 `_PooledMean` 与 `_PooledMeanStd` 补齐局部 JVP 和实际 dual 分流（含 no_grad），均值方向复用原 FP32 稳定归约、实际 count 和 D4 对角树；标准差方向先按解析式 `sum((x-mean)*dx)/(sqrt(n)*||x-mean||)` 在独立二进制方向工作单位内计算，异常行回读原始存储的特征及方向。`rgformer/_fp32_words.py` 复用原13/21-limb radix-2**30 累加及方差整数构造，流式精确累计 Sx、Sd、Qxx、Qxd，构造 `C=n*Qxd-Sx*Sd` 和 `V=n*Qxx-Sx**2`，用原 VJP 的有符号平方比 midpoint 搜索（抽为共享函数）对 `C/(n*sqrt(V))` 作一次 FP32 最近偶数舍入。真实常值、单 token 和全空行 std 方向为零；真实非有限不进整数恢复；NaN padding 从两银行隔离。通过 `_SelectedGradientValues` 保持活的解析混合导数图；普通前向及现有 VJP 算术、D4 语义、模型数学、配置、参数和权重 schema 保持，无新增 FP64 生产算子或持久状态。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与33项直接相关回归同次全部通过（35项，28.733秒，0失败、0错误、0跳过，退出码0）。独立 Python 整数 midpoint 参考核对实际存储 FP32/BF16 的宽幅混合方向、极小残差、正负次正规及 ties-to-even、原始方差低于 FP32 范围、有限最大值、真常值与全空；非连续分组、实际 mask 孔、强制跨行/term 分块、no_grad/带图/无反向图、GC 形状广播 count、D4 均值方向和普通解析方向均通过。独立 FP64 参考验证实际 mixed AD 依赖两原始银行。真实 ECA 与含 GELU 隐藏层 MLP ChannelAttention 从实际输入 dual 出发，四个 2**100 量级方向抵消后向另一特征通道传递真实 1/3（ECA）及 1/6（MLP）门控导数，FP32/BF16、no_grad、NaN padding 与全空样本均通过，正常训练反向有限。旧独立/联合 std VJP 的逐位测试、真实 CA/GC 门控、四角历史特征、Geometry EMA、既有 checkpoint 训练反向和 Encoder/双记忆/增量 Decoder CPU BF16、观测融合及共享激活 JVP 回归保持通过。CUDA 不可用；解释器启动时与项目无关的 spreadsheet runtime warmup 警告未影响 unittest 退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_saturated_mlp_ca_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_channel_attention_pooling_forward_ad`
- `tests.geometry_convolution.TestComponents.test_pooling_independent_std_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_independent_std_vjp_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_joint_moment_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_joint_moment_vjp_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_exact_upper_and_tiny_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_finite_upper_std_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_wide_centered_gradient_recovery`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_wide_centered_gradient_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`
- `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`
- `tests.geometry_convolution.TestComponents.test_channel_attention_retains_cancelling_mean_in_learned_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_vjp_grouped_extreme_scales_and_padding`
- `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_std_near_mean_gradient_checkpoint`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_eca_pooling_vjp_real_gate`
- `tests.geometry_convolution.TestComponents.test_ca_nonfinite_padding_cannot_contaminate_gate_gradient`
- `tests.geometry_convolution.TestComponents.test_ca_identity_padding_and_zero_variance`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection`
- `tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestGeometryEMA.test_saturated_geometry_ema_gate`
- `tests.observation_encoder.TestObservationPaddingIsolation.test_mlp_ca_and_geometry_ema_ignored_hidden_rows`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.dual_memory.TestObservationMemory.test_hidden_gelu_observation_memory_forward_ad`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_shared_activation_stable_forward_ad`
- `tests.dual_memory.TestObservationMemory.test_multilevel_observation_memory_full_forward_ad`

### 边界及集中待验

本轮自主范围为共享特征池化及真实 CA 的 `torch.autograd.forward_ad` 局部特征方向，非整网任意配置、坐标/离散采样索引、非重入 checkpoint forward AD、`torch.func.jvp` 或 vmap 的验收。其他自定义几何、GC 权重归一化、监督算子仍有局部 JVP 缺口，不宣称整网 forward AD 已支持。std JVP 的候选沿用现行二进制工作单位（绝对 frexp 指数阈值32、范围[-96,96]），并以32×FP32 epsilon 相对抵消、末端极小/上 binade、非有限中间结果或丢失 norm 为自主选择的保守触发；仅入选有限存储因子保证单次正确舍入，未选行维持 FP32 解析近似。不承诺任意极端高阶导数、已丢失 BF16/FTZ 位、极大实际 count 下原 FP32 均值 count 近似或跨模块累计恢复；真实非有限沿解析传播。JVP 增加方向工作银行、候选 nonzero、整数累加和 midpoint 搜索（设备同步可能）；65536项分块是局部工作预算而非全局内存上限，无 dual 路径新增公开 unpack_dual 查询，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、存储字、整数 scatter/reduction、实际方向与设备资源、正式容量与长序列吞吐及真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-215 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。


## EC-215 · 共享稳定激活函数的局部 JVP 与默认 GELU 观测融合

**状态：** 本轮生产源码施工完成，直接相关 CPU 功能专项通过，目标设备及其他累计验收待验证。输入 v4.1.214 / Git `73da04212ce9aea9b7b9738bcb2228597e42d03e`；输入 ZIP SHA256 `1ed04030ab5229ad750e4b86a10d1e195845972a39086fb6143df4d2447ed1bd`。

### 缺陷与生产实现

依据 DESIGN §3.2–3.5、§4.2、§8.3 及现有施工约束，不改变模型设计。

EC-215 自主选择 EC-214 明确记录的默认 GELU 隐藏层 forward AD 阻塞，并同时补齐同一共享逐元素激活接口的五种自定义算子。基线 v4.1.214 实测 `_LearnedGELU`、`_LearnedSiLU`、`_LearnedTanh`、`_LearnedGateSigmoid`、`_FP32Softplus` 在带反向图的实际 dual 调用均抛出 `NotImplementedError`。`rgformer/components.py` 抽取五个局部对角 Jacobian action，原 VJP 与新增 JVP 共用原有解析算术：GELU/SiLU 驻点局部恢复、负尾分解指数、tanh 饱和 sech²、sigmoid 有界平方根因子及 Softplus 默认阈值/上侧补量。每个自定义 Function 保存 forward AD 所需的实际存储输入，不从舍入后的饱和输出反推斜率；共享 `_activation_needs_analytic_ad` 在有真实 dual 时即使无反向图或 no_grad 也走稳定局部导数。普通前向仍使用原 native 算子，普通 VJP 保持原算术和 grad-mode 分支，保持特征 FP32/BF16 边界及显式 FP32 Softplus 语义。原模型数学、正式配置、参数名、权重 schema、采样与训练链路不变，无新参数/持久状态、无新增 FP64 生产算子或 CUDA 主机同步。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，新增2项功能专项与48项直接相关回归同次全部通过（50项，8.524秒，0失败、0错误、0跳过，退出码0）。局部测试使用真实 FP32/BF16 非连续特征、正负大方向、GELU/SiLU 最近驻点存储值、饱和尾部、真实零、非有限传播、native primal 逐值不变、no_grad/无反向图及独立 FP64 mixed AD 参考；原 tanh 在 grad-enabled 与普通 VJP 的良态区使用不同等价公式，初次新增专项的跨模式逐值比较出现约1.52e-7相对差异，改为同一 create_graph 模式逐值比较，独立参考仍保留，未修改原 tanh 数学。真实 `ObservationMemory` 用默认 `fusion_hidden_dims=[128]` 和 `activation=gelu`，从真实 stage 特征 dual 经过独立投影、采样、两点插值、缺失层 mask、GELU(-8/-2) 隐藏层、学习 logits、共享 Softmax/加权融合及可选输出归一化，含 NaN padding 与全空样本；CPU FP32/BF16 对独立解析 GELU 方向和存储精度下的双 bank 参考通过，no_grad 的整段特征 JVP 与带反向图的结果逐值一致，训练反向有限。原 EC-214 的22项回归全部保留通过，另覆盖既有激活驻点/尾部、MLP/SwiGLU、GroupResidualGate、结构记忆参考更新、Decoder 因果缓存、真实 Hungarian 几何及 EOS Softplus 监督与非重入 checkpoint 的训练反向。CUDA 不可用；无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_shared_activation_stable_forward_ad`
- `tests.dual_memory.TestObservationMemory.test_hidden_gelu_observation_memory_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_weighted_sum_bilinear_forward_ad`
- `tests.dual_memory.TestObservationMemory.test_multilevel_observation_memory_full_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.dual_memory.TestObservationMemory.test_peaked_fusion_softmax_preserves_both_level_gradients`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_shared_interpolation_plans_real_encoder_and_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestObservationMemory.test_post_affine_jvp_real_observation_output_norm`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_post_affine_jvp_range`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_learned_gelu_stationary_slope_and_mixed_derivatives`
- `tests.geometry_convolution.TestComponents.test_default_mlp_gelu_stationary_gradient_checkpoint_and_padding`
- `tests.geometry_convolution.TestComponents.test_learned_gelu_range_and_dtype`
- `tests.geometry_convolution.TestComponents.test_learned_gelu_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_default_mlp_gelu_tail_checkpoint_and_padding`
- `tests.geometry_convolution.TestComponents.test_learned_silu_stationary_slope_and_mixed_derivatives`
- `tests.geometry_convolution.TestComponents.test_silu_stationary_gradient_real_swiglu_and_mlp`
- `tests.geometry_convolution.TestComponents.test_learned_silu_range_and_dtype`
- `tests.geometry_convolution.TestComponents.test_learned_silu_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_swiglu_saturated_tail_checkpoint_and_padding`
- `tests.geometry_convolution.TestComponents.test_configurable_mlp_silu_tail`
- `tests.geometry_convolution.TestComponents.test_learned_sigmoid_range_dtype_and_higher_derivatives`
- `tests.geometry_convolution.TestComponents.test_saturated_group_gate_bf16_checkpoint_and_mask`
- `tests.geometry_convolution.TestComponents.test_learned_tanh_range_native_dtype_and_fallback`
- `tests.geometry_convolution.TestComponents.test_learned_tanh_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_configurable_mlp_tanh_checkpoint_padding`
- `tests.geometry_convolution.TestComponents.test_geometric_tanh_saturation_vjp`
- `tests.geometry_convolution.TestComponents.test_geometric_tanh_ordinary_higher_order_and_nonfinite`
- `tests.dual_memory.TestStructureMemory.test_reference_update_saturated_tanh_checkpoint_autocast`
- `tests.incremental_decoder.TestDecoderMath.test_causal_tanh_preserves_gradient_through_cached_input`
- `tests.incremental_decoder.TestDecoderMath.test_causal_gelu_preserves_gradient_through_cached_input`
- `tests.set_supervision.TestPlateSetMath.test_size_softplus_vjp_after_real_hungarian_match`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_softplus_vjp_checkpoint_autocast`
- `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_vjp_full_range`
- `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_positive_tail_vjp_and_curvature`
- `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_ordinary_second_derivative_and_nonfinite`

### 边界及集中待验

本轮的自主范围是五个共享逐元素激活的 `torch.autograd.forward_ad` 局部方向，以及默认隐藏宽度/激活的小容量真实 ObservationMemory 固定几何特征方向（`use_checkpoint=False`）；不是正式全部容量或整网任意配置 forward AD 验收，不宣称 `torch.func.jvp`、vmap、坐标/离散采样索引方向、非重入 checkpoint 的 forward AD 或剩余池化/其他自定义算子已支持。原 VJP 的工作区、指数/驻点阈值、原生前向舍入及有限数值保护边界保持；JVP 复用同一 FP32 近似公式，非全域正确舍入，不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，也不承诺任意极端高阶导数。新增保存是对同一输入的 forward AD 引用，普通无 dual 反向路径短路；无反向图普通前向增加公开 unpack_dual 查询的 Python 开销，未声称性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备激活/erfcx/exp、实际 affine 舍入及默认容量资源、长序列吞吐和真实工业数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-214 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。EC-214 所记五种激活缺少 jvp 及默认 GELU 隐藏融合阻塞在本轮上述范围内解除，其他边界不取消；不要求用户逐轮分散验证。


## EC-214 · 共享 FP32 Softmax 与加权特征融合的稳定局部 JVP

**状态：** 本轮正式生产源码整改完成，直接相关 CPU 功能测试通过；目标设备、正式默认完整 forward AD、真实数据集中待验。输入 v4.1.213 / Git `50156af5ab501a786b78bb865fd8fe81102d20b3`；输入 ZIP SHA256 `1cf12b5e4de7c85709693ef20738d5902ffb9e889760bf1be9de3a86ad95e4f0`。

### 缺陷与生产实现

依据 DESIGN §3.2–3.5（特别是 §3.4 层级编码与观测记忆）、§4.2 及原施工质量原则；不改变正式网络设计。

EC-214 自主选择 EC-213 已记录的 Observation Memory 前向自动微分阻塞。基线 v4.1.213 在带反向图的实际 `fp32_softmax` 和 `fp32_weighted_sum` 上分别触发 `NotImplementedError`（未实现 `jvp`）。`rgformer/components.py` 抽取 `_softmax_jacobian_action`，使原 VJP 与新增 JVP 共用同一个对称 Softmax 雅可比动作，保持原生 FP32 概率、中心化、宽范围、微小竞争、整数残差及选中值写回规则；补齐原生支持的标量轴行为。加权特征聚合新增 `_weighted_sum_direction`，按 `sum_k(dw_k*m_k+w_k*dm_k)` 实现双线性 JVP：单方向复用原精确异常归约，双方向对实际存储的两个因子对联合选择并复用有界整数分块累加，避免分别舍入、提前溢出或半次正规乘积丢失。不物化未传入的方向，保留静态插值权重语义；真实非有限因子沿原表达式传播。两个包装器识别实际 dual，故无反向图或 no_grad 时也能正确执行局部 JVP；无 dual 的普通前向、已有训练反向及 checkpoint VJP、模型结构、数学、正式配置和权重 schema 均不变。没有新增 FP64 生产设备算子、持久状态或新参数。

### 实际验证

实际 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、Torch CPU 线程2：新增3项功能测试与19项直接相关旧回归同次全部通过（22项，7.397秒，0失败、0错误、0跳过，退出码0）。基线 `[0,-40]` Softmax 在切向 `[1,-1]` 时异常，现恢复交替约 ±8.4967e-18；联合加权 JVP 的两个有限因子乘积可单独超 FP32，实际例 `w=[.5,.5]`、`dw=[2**40,-2**40]`、`m=[[2**100,2**60],[2**100,2**60]]`、`dm=[[1,-2],[1,-4]]` 的真实结果 `[1,-3]` 已逐值恢复。两项各为半个最小次正规数的乘积联合恢复正负最小次正规 FP32 存储字。覆盖非末轴、非连续布局、实际 FP32/BF16 Softmax、零权重、空轴、真非有限、no_grad、live 混合导数及真实双 bank。真实 `ObservationMemory` 测试从编码器特征银行注入 dual，经实际采样、两点插值、缺失层 mask、饱和学习融合、独立粗投影、可选 output LayerNorm 得到实际细粗输出；有 NaN padding 与全空样本，CPU FP32/BF16 对独立 FP64 公式通过，普通训练反向也保持有限。该测试使用合法 `fusion_hidden_dims=[]`、`use_checkpoint=False`。首次22项回归有1项旧测试导入基线已不存在的 `_ExactSoftmaxGradient`，将其改为现行 `_SelectedGradientValues` 后，原 Fraction 参考、分块与 AD 断言全部保留且通过。原有 Encoder、双记忆、增量 Decoder BF16 训练回归及 checkpoint 回归通过。解释器无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告不影响最终 unittest 退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_fp32_softmax_stable_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_weighted_sum_bilinear_forward_ad`
- `tests.dual_memory.TestObservationMemory.test_multilevel_observation_memory_full_forward_ad`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.dual_memory.TestObservationMemory.test_peaked_fusion_softmax_preserves_both_level_gradients`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_shared_interpolation_plans_real_encoder_and_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestObservationMemory.test_post_affine_jvp_real_observation_output_norm`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_post_affine_jvp_range`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮范围为两个共享显式 FP32 算子的 `torch.autograd.forward_ad` 局部 JVP 与合法线性 fusion 的真实 Observation Memory 特征方向；不宣称正式默认 `fusion_hidden_dims=[128]` / GELU 或整网任意配置已经支持 forward AD。现行 `_LearnedGELU` 等自定义激活、池化及其他算子尚缺局部 JVP，默认隐藏激活路径及更完整 forward AD 需后续按真实缺陷处理；不宣称 `torch.func.jvp`、vmap、坐标/采样索引微分或非重入 checkpoint 的 forward AD 支持。双方向候选沿用共享归约的全微小存储因子与32×FP32 epsilon 相对抵消/非有限中间结果判据；仅入选实际存储因子的一次精确舍入，不是全域精度保证，原 Softmax 的存储概率和各候选边界均沿用，上游 BF16/FTZ 已丢失位、未选残差、任意高阶极端数值、真实最终超范围均不作有限化。新增 JVP 的两个乘积银行、候选索引、65536项分块整数恢复的工作量和可能的 CUDA nonzero 主机同步待实测；分块预算非全局内存上限。无 dual 普通路径增加公开 dual 状态检查的 Python 开销，未宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字、设备整数累加、正式容量 allocator 峰值与长序列吞吐、真实工业数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-213 的全部历史有效待验（含 EC-200 未完成扩展28项回归）保留。EC-213 中 Softmax/加权聚合未实现 jvp 的阻塞由本轮在上述范围内解除，其他历史边界不取消；不要求用户逐轮分散验证。

## EC-213 · 共享 LayerNorm 保护行 affine JVP 物理范围恢复

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中待验。输入 v4.1.212 / Git `efb543214a00fb9ae038ba5eb531ab58b2810d8c`；输入 ZIP SHA256 `141a5a08a77f13d837dffe095f87463ea78d7ab74373597dd6dc14c1568193ac`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1。

基线 v4.1.212 实测 x=[65536]*4、eps=1e-5、dx=[2**125,-2**125,2**125,-2**125]、w=[2**-80]*4 的实际 LayerNorm 局部 forward AD 返回交替 Inf；新版使用等幅正/负及零输出权重的定向反例，恢复前两通道 +1.1126275989045248e16，第三通道真实零，第四通道 w=1 的真实最终 -Inf；独立 Decimal 220位公式前两通道转 FP32 为 +1.1126274915303424e16。另实测非恒值 x=[1e20,-1e20,1e20,-1e20]、dx=[2**-125,2**-125,-2**-125,-2**-125]、w=[2**120]*4 修复后横向幅度 3.124999900829758e-22，与独立参考相同；相同 x、dx=[1,-1,1,-1] 的 epsilon 径向幅度 1.329227947051076e-29，与独立参考相同。最终新增专项对二进制精确非恒值输入和实际 CPU BF16 同样通过。

EC-213 自主选择 EC-212 明确保留的 affine 局部 JVP 后乘范围缺陷。`rgformer/components.py::_layer_norm_post_affine` 在已选保护行的无 affine 裸导数非有限或非正规时，分离有限实际存储 numerator、denominator 与输出学习权重的正常二进制工作单位，组合整数指数后回写物理值。保持 JVP=weight*J(x)*dx 的正确权重位置，不将其误写为 VJP 的 J(x)*(weight*dx)。常值行复用 EC-211/212 有界整数中心化恢复器，将每通道输出权重的存储 mantissa/指数并入末端物理回写，包括混合宽指数中心化及局部非有限权重的原传播；径向恢复在裸物理和不正常时对横向与 epsilon 径向分量分别作输出权重范围保护。保留原生普通行、前向、训练 VJP、学习 affine 参数 VJP、参数切向和 bias 切向的原解析规则、配置、模型数学、权重 schema。未新增 FP64 生产设备算子或持久状态。仅 affine JVP 增加计算，复用原有候选 nonzero。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项与 EC-212 的24项直接相关回归同次全部通过（26项，6.930秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/CPU BF16、正负和零输出权重、真实最终 Inf、非连续特征、常值行混合方向和 CPU 次正规输入、强制跨分块、非恒值横向下溢、epsilon 径向下溢、真实零、非有限方向隔离、普通 native JVP 逐值不变、真实 weight/bias dual 和普通 live 混合导数、实际 Observation Memory 细粗独立学习投影的输出归一化边界局部 JVP 及 NaN padding；既有实际训练反向、非重入 checkpoint/RNG、Encoder/双记忆/增量 Decoder CPU BF16 回归保持通过。CUDA 不可用。解释器启动时出现与项目无关的 spreadsheet runtime warmup 警告，不影响 unittest 退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_post_affine_jvp_range`
- `tests.dual_memory.TestObservationMemory.test_post_affine_jvp_real_observation_output_norm`
- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_near_mean_recovery`
- `tests.dual_memory.TestObservationMemory.test_constant_near_mean_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_mixed_scale_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_constant_mixed_scale_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_tiny_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_tiny_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_radial_epsilon_vjp`
- `tests.dual_memory.TestObservationMemory.test_radial_epsilon_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮只修复 EC-203/204 已选保护行的 affine 局部 JVP 输入导数后乘范围。FP32 正规范围边界和 [-120,120] 正常二进制单位为自主选择，常值整数恢复沿用宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 和65536项分块工作预算；倒数与权重 mantissa 相乘仍为 FP32 近似，不保证全域正确舍入。非候选行的原舍入、非恒值混合方向在工作中心化中已丢失的低位、带外径向抵消、极端 epsilon、径向与横向分别回写后抵消、weight/bias 参数切向间最终加法范围、任意极端高阶导数、前序 BF16/FTZ 已丢失位、native/保护参数梯度合并及跨模块/样本累计不在恢复承诺内。实际端到端 Observation Memory forward AD 探测遇到既有 `_FP32Softmax` 未实现 jvp 的 NotImplementedError，本轮不改另一算子；真实双 bank 专项是在实际投影后 LayerNorm 输入边界注入 dual，不是整网 forward AD。非重入 checkpoint 的训练反向已有回归通过，不宣称 checkpoint 支持 forward AD。目标 Windows/Python3.11/CUDA BF16、FTZ、设备实际存储/回写、整数 scatter/reduction、候选同步与工作区、正式容量资源及长序列吞吐、真实数据学习集中待验；候选分块预算非全局内存上限，不声称加速。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-212 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

## EC-212 · 共享 LayerNorm 保护常值行近均值抵消及 affine 乘积残差恢复

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中待验。输入 v4.1.211 / Git `07b1d8a0db792584a016faa0ab55aab3c25926c9`；输入 ZIP SHA256 `3f49fd69f1897d1fc34475835665aa20a90ea2c28a8a2ca60b8607c1af756b72`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1。

基线 v4.1.211 实测无 affine，x=[65536]*4，g=[2**90,1,2**89,2**89]，原最后两通道 VJP=[0,0]，本轮恢复 [-79.05694580078125,-79.05694580078125]，独立 Decimal 200 位物理公式转 FP32 为 [-79.05693817138672,-79.05693817138672]；全负方向符号反转。有 affine 时 g=[1048576,1048576.125,1048576,1048576]，w=[1,1-2**-23,1,1]，旧整行 VJP 为零，修复后为 [1.178040292870719e-06,-3.534120878612157e-06,1.178040292870719e-06,1.178040292870719e-06]，与独立参考 [1.1780401791838813e-06,-3.5341206512384815e-06,1.1780401791838813e-06,1.1780401791838813e-06] 一致到 FP32 舍入误差。实际 BF16 可存储 g=[128,129,128,128] 与 FP32 学习权重 w=[1,float32(128/129),1,1] 的旧乘积均舍入为128；新 VJP 恢复约 [3.769729e-05,-1.130919e-04,3.769729e-05,3.769729e-05]，并通过真实双 bank 梯度验证。

EC-212 自主选择修复 EC-211 明确记录的同号混合近中心抵消缺陷，并覆盖舍入后看似恒定的 affine 方向。在 `rgformer/components.py::_layer_norm_constant_recovery` 保留 EC-211 异号宽范围候选，新增实际保护常值特征行中的近均值候选：以已经二次中心化的工作 tangent 最小绝对值与同一工作单位的方向峰值比较，阈值为 64×FP32 epsilon；对有 affine 的行检查原始实际存储 g 与 w 是否跨通道变化，不把舍入后的恒定乘积误判为真实恒定方向。继续从原始 FP32 存储因子精确累积 `C*h_i-sum(h)`（h=g 或 g*w），复用 EC-211 的 21-limb radix-2**30 分块及标准差指数/倒数 mantissa 物理回写，通过 `_SelectedGradientValues` 保留原 live 解析图。真实恒定精确乘积保持零，真实超范围保留 Inf，非有限原始因子不恢复。前向、原生普通行、非候选保护行、原有 EC-209/210/211 保护、学习 affine 参数 VJP、配置、模型数学、参数名及权重 schema 不变；没有新增 FP64 生产设备算子、持久状态、候选 nonzero 或主机同步调用。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项及 EC-211 的22项直接相关回归同次通过（24项，14.742秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16（混合精度 FP32 affine）、4/5通道、非连续布局、同号正负宽指数、舍入后恒值的 affine 乘积、真实精确恒定乘积、原始配对乘积超 FP32 且最终部分真实 Inf、强制跨分块、真实零、非有限隔离、普通 native 输入 VJP 逐值不变、no_grad、live 上游混合导数、无 affine 局部 JVP、真实 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及原 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际 unittest 退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_near_mean_recovery`
- `tests.dual_memory.TestObservationMemory.test_constant_near_mean_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_mixed_scale_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_constant_mixed_scale_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_tiny_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_tiny_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_radial_epsilon_vjp`
- `tests.dual_memory.TestObservationMemory.test_radial_epsilon_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

新增候选仅作用于 EC-203/204 已选择的真实常值特征行，64×FP32 epsilon 为自主选择的保守相对抵消判据，沿用 EC-211 宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 及65536项分块工作预算。对入选实际存储因子精确累计整数中心化分子，标准差倒数 mantissa 仍为 FP32 近似；不保证全域正确舍入、带外残差、非恒值行、此前投影/BF16/FTZ 已丢失位、极端 epsilon、任意高阶数值、有 affine 局部 JVP 后乘范围、native/保护参数梯度合并或跨模块/样本累计。增加逐行选择计算并可能扩大既有紧凑候选索引及整数工作区；复用原 nonzero（CUDA 仍可能同步），工作预算非全局内存上限，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备整数 scatter/reduction、实际存储位及 frexp/ldexp、候选同步和工作区、默认容量资源/长序列吞吐、真实整网训练及数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-211 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

## EC-211 · 共享 LayerNorm 保护常值行宽指数混合方向中心化恢复

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中待验。输入 v4.1.210 / Git `c7e032f58a8a97f2ebc28317606e5ec553f4ac9c`；输入 ZIP SHA256 `829868962a7a8dd28695e1618f2ba101965fb60ac51bd1f40af2ec7794000a14`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1。

基线 v4.1.210 实测无 affine RangeSafeLayerNorm(4)，x=[1e8]*4、eps=1e-5、g=[1e30,1,-1e30,0]：旧小通道 VJP 为 [316.227783203125,0]，修复后为 [237.17083740234375,-79.05694580078125]；独立 Decimal 180位物理公式转 FP32 为 [237.1708221435547,-79.05693817138672]，均在正常 FP32 舍入误差内。另实测 g=[2**120,2**-149,-2**120,2**-149] 的两个小通道修复后为 2.214051573633211e-43，与独立参考的 CPU FP32 字相同；两大通道真实超范围仍为正负 Inf。新增专项覆盖 affine 原始配对乘积超 FP32 及混合工作单位丢位后的小通道恢复，未将真实最终超范围裁剪为有限。

EC-211 自主选择修复 EC-210 已记录的混合宽指数方向遗留缺陷，限定在 EC-203/204 已选保护分支的真实常值特征行。共享 `rgformer/components.py::_layer_norm_constant_recovery` 从原始存储 FP32 上游 g（有 affine 时同时读取实际学习权重 w）恢复 h_i=g_i 或 g_i*w_i 的精确带符号整数乘积。利用常值行的解析 Jacobian `(C*h_i-sum(h))/(C*sqrt(eps))`，每行仅精确累计一次 sum(h)，复用21-limb radix-2**30 累加器，在有界 lane 块中构造 C*h_i-sum(h)，将工作标准差的二进制指数与正常 reciprocal mantissa 直接作用于整数分子，避免共同工作单位或中心化先丢失低位，以及先舍入中心化分量再由 epsilon 放大。通过 `_SelectedGradientValues` 保留原 live 解析 VJP/混合导数图。非候选保护行、原生普通行、前向保护选择、EC-209 径向及 EC-210 全微小方向恢复、学习 affine 参数归约均保留，不新增 FP64 生产设备算子、持久状态、配置或参数；共享 Encoder/双记忆/Decoder 调用、数学、参数名及权重 schema 不变。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项功能专项与 EC-210 的20项直接相关 CPU 回归同次全部通过（22项，4.575秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16、4/5通道、非连续布局、正负混合宽指数、原始 affine 因子对、真实最终 Inf、CPU 次正规字、强制跨分块、真实零和非有限隔离、普通 native 行逐值不变、live 上游混合导数、无 affine JVP、实际 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及既有 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响 unittest 结果。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_mixed_scale_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_constant_mixed_scale_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_tiny_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_tiny_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_radial_epsilon_vjp`
- `tests.dual_memory.TestObservationMemory.test_radial_epsilon_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮仅恢复保护分支真实常值行中实际有限工作方向同时含正负且最小幅度不超过峰值 2**-16 的混合范围情形；宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 是自主选定的保守实现边界。整数中心化分子对实际存储原始因子精确；倒数 mantissa 仍为 FP32 近似，不宣称对真实 sqrt(eps) 全域正确舍入。非候选/非恒值行、同号混合近中心抵消、极端 epsilon、前序 BF16/FTZ 已丢失位、任意高阶数值、affine 参数的 native/保护分支合并及跨模块/样本累积不在本轮恢复承诺内。新增逐行选择与一次 nonzero 紧凑索引（CUDA 可能额外同步，即使无候选），使用65536项工作预算的分块整数处理，但候选索引、非连续银行复制、整数 limb 临时量及修复值列表不是全局内存上限。不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及设备整数 scatter/reduction、frexp、候选同步和实际工作区、正式容量与长序列吞吐、真实整网训练和数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-210 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

## EC-210 · 共享 LayerNorm 保护行极小方向工作尺度与中心化梯度恢复

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中待验。输入 v4.1.209 / Git `7398b93f3294849458eabefb54b1cafe203f0138`；输入 ZIP SHA256 `1797e2da4fbb36cf829dbb24ac912ca67e1e8c8087920e29be5df3427d10a1d2`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1。

基线 v4.1.209 实测无 affine LayerNorm，x=[1e8,1e8+128,1e8,1e8+128]，g=[-1e-25,1e-25,-1e-25,1e-25]：旧 VJP 全零；本轮恢复交替正负约 3.814697277721698e-36，与独立 Decimal 180位物理 Jacobian 转 FP32 一致。常值 x=[1e8]*4、g=[2**-149,0,0,0]：旧结果 [4.428103147266422e-43,0,0,0]；修复后 [3.3210773604498165e-43,-1.1070257868166055e-43,-1.1070257868166055e-43,-1.1070257868166055e-43]，与独立参考的 FP32 存储字逐位一致。

EC-210 自主选择修复 EC-209 已明确记录的微小工作方向边界：共享 `_layer_norm_work_direction` 对全微小、非零且有限的实际 FP32 工作方向（frexp 指数≤-64）增加正常二进制工作单位，目标工作指数 -32，最多放大120位；保留 live 方向，先完成中心化、径向投影、逆标准差及 EC-209 epsilon 径向恢复，再组合 affine/方向/特征指数回写。普通方向原计算顺序保持，原生普通行及前向保护选择不变。联合物理指数可低至 -360，使用最多三个正常二进制因子，微小方向延后主要衰减，减少提前次正规舍入。不新增 FP64 生产算子、持久状态或候选主机同步；原共享 Encoder/双记忆/Decoder 调用、模型数学、配置、参数名和权重 schema 保持。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项实际功能测试与 EC-209 的18项直接相关回归同次通过（20项，6.330秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/BF16、非连续布局、正负微小径向及常值中心化、真实零方向、普通 native 行精确不变、真实非有限隔离、no_grad、live 上游混合导数、无 affine JVP、CPU 次正规字、联合三工作单位下的真实零、实际 Observation Memory 细粗独立学习投影、输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，及既有 Encoder、双记忆、增量 Decoder CPU BF16 回归。CUDA 不可用。无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响实际 unittest 结果。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_tiny_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_tiny_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_radial_epsilon_vjp`
- `tests.dual_memory.TestObservationMemory.test_radial_epsilon_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮仅扩展已选保护行的全微小工作方向，-64、-32、120位为自主选定的保守工作边界。不保证混合宽指数方向的小分量、已丢失的 affine 乘积/FTZ 位、极端 epsilon、任意高阶或最后次正规值的全域正确舍入；原 EC-209 候选条件、整数恢复器资源边界及非候选径向残差限制仍有效。增加逐行指数筛选、物理尺度和逐元素乘法，未声称性能提升；目标 Windows/Python3.11/CUDA BF16、FTZ、存储字/frexp/ldexp、实际长序列及正式容量资源、整网训练与真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5。EC-01 至 EC-209 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

## EC-209 · 共享 LayerNorm 保护行近径向抵消与 epsilon 梯度恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中验收。输入 v4.1.208 / Git `eb3a7797c2d4206b88bb19ead47f98288c82e1b1`；输入 ZIP SHA256 `16ba4285094ff9e9dd7a6b95ec9776726690ad4b1ef2dd77239489dd05c80d57`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1。基线 v4.1.208 实测 RangeSafeLayerNorm(4)，x=[1e20,-1e20,1e20,-1e20]，默认 weight=1、bias=0、eps=1e-5，g=[1e38,-1e38,1e38,-1e38]：原输入 VJP 全零；独立解析物理值幅度约 9.999999079059416e-28，现恢复交替正负幅度 9.999998346522067e-28。原归一化方向舍入为 ±1 后，径向投影丢失了非零 epsilon 导数。

EC-209 自主选择修复 EC-208 已记录的保护行近径向抵消缺陷，不扩展 LayerNorm 前向保护行选择。共享 `_layer_norm_work_direction` 保留普通结果，对有限、严重抵消且工作尺度满足边界的行紧凑选择，在实际存储的缩放特征 v 与方向 h 的两个特征极值锚点之间作 h=r+a*v+常数的分解；横向残差分子使用六项带符号存储 FP32 乘积的精确累加与一次 FP32 舍入，复用原分块整数恢复器，保持 live 解析表达式；独立计算 epsilon 径向分量，将 epsilon、特征单位的三次幂、方向单位及 affine 单位的指数联合回写，不以舍入后 1-mean(n*n) 作为真实非零径向因子。原前向、普通 native 路径、非候选保护行、已有 affine 输入/参数 VJP、配置、参数名、权重 schema 与模型数学保持；共享 Encoder、双记忆、Decoder 调用点无需改动，无新增 FP64 生产设备算子或持久状态。

`rgformer/components.py` 的 `_layer_norm_work_moments` 可向共享方向核心返回相同的缩放特征，不改变前向公式。`_layer_norm_radial_recovery` 按行选取最小/最大 v 锚点 v0、v1 及其对应 h0、h1。设 d 为工作标准差，n=(v-mean(v))/d，a=(h1-h0)/(v1-v0)，则 r=h-h0-a*(v-v0)。使用六项 h*v1-h*v0-h0*v1-h1*v+h1*v0+h0*v 的精确存储因子收缩计算 r 的分子；原 live 行列式表达式由 `_SelectedProductReduction` 保留 AD。横向项为 (center(r)-n*mean(n*center(r)))/(unit*d)，径向项为 a*n*eps/(unit**3*d**2)，两项均按原末端中心投影处理并联合工作指数恢复。`_layer_norm_restore_work` 以 mantissa/exponent 分离和两个正常 FP32 幂回写，避免直接形成 unit**3 或先舍入 eps/unit**2；非候选行原输出计算顺序不变。对无 affine 核心的局部 JVP 与学习 affine 输入 VJP 共用修复。原 affine 参数 VJP 保持；有 affine JVP 的后乘范围边界未单独扩展。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-208 的16项直接相关 CPU 回归同次全部通过（18项，3.980秒，0失败、0错误、0跳过，退出码0）。覆盖正负纯径向、非对称多值、近径向非零横向残差、公共偏移、非连续实际 FP32/BF16、真实常方向零、真实非有限隔离、no_grad、live 上游混合导数、无 affine 局部 JVP、实际 Observation Memory 细粗独立投影及学习 affine 梯度、NaN padding、非重入 checkpoint/RNG，以及 EC-203–208、Encoder/双记忆/增量 Decoder CPU BF16 既有回归。CUDA 不可用。与项目无关的 spreadsheet runtime 启动警告和 Torch JIT 弃用警告不影响上述 unittest 结果。

独立 Decimal 180位直接物理 Jacobian 参考用于避免 FP64 本身的 epsilon 抵消；真实 Observation Memory 测试从两独立学习投影的真实存储大 bias 构造对称宽幅特征，使用可表示的上游与源特征，比较实际输入、投影 weight/bias 及归一化 affine 梯度。直接与非重入 checkpoint 同结果，RNG 保持。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_radial_epsilon_vjp`
- `tests.dual_memory.TestObservationMemory.test_radial_epsilon_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮仅恢复 EC-203/204 已选保护行中实际存储工作方向的严重径向抵消；64*FP32 epsilon 相对抵消筛选、中心方向幅度>=2**-64、缩放特征跨度与工作标准差>=2**-16 为自主选择的保守工作边界。六乘积行列式对已存储工作因子精确累加一次舍入，不保证原始未缩放因子的全域精确性、已丢失的 affine/FTZ 位、极端中心化残差、非候选普通行、极端 epsilon、任意高阶方向、物理两分量分别超范围后的抵消或最终次正规一次正确舍入。新增逐行候选选择和一次 nonzero 紧凑索引，CUDA 可能产生主机同步（无候选时亦可能），只在候选中 gather 工作银行并复用65536项预算的整数分块恢复；索引与候选银行不是全局内存上限。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及 frexp/ldexp、实际整数工作区、候选同步、正式容量峰值与长序列吞吐、整网真实训练及全部历史有效待验统一执行，不声称加速。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard 或第三方 PLY；EC-01 至 EC-208 的全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

## EC-208 · 共享 LayerNorm 保护行微小 affine 输入 VJP 范围恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中验收。输入 v4.1.207 / Git `959a721fa903e19bd7561cfa60e4b29d7139f124`；输入 ZIP SHA256 `9a8674f497397e199a0d6f6e395ec157b3df344eff4e534124b02552a02eb6ec`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1，基线 v4.1.207 实测 RangeSafeLayerNorm(4)，x=[1e20]*4，w=[2**-80]*4，g=[2**-70,-2**-70,2**-70,-2**-70]，默认 eps=1e-5：原输入 VJP 为全零。本轮恢复 [±2.2141e-43] 交替符号，CPU FP32 存储正幅度字为158，负幅度字为0x8000009e，与独立 FP64 公式 g*w/sqrt(eps) 转 FP32 的各字一致。

EC-208 自主选择修复 EC-206/207 已记录的保护行输入反向范围遗留问题：有限微小上游 g 与学习 affine 权重 w 的乘积在进入归一化 Jacobian 前下溢，即使真实物理输入 VJP 可表示也会错误清零。保留原前向、保护行选择、普通 native 路径、EC-206 宽乘积保护与 EC-207 参数 VJP。对有限且实际非零配对指数峰值<=-120 的全微小行，在乘积形成前分配正常二进制工作单位放大两个 live 操作数，工作指数目标 -32、总放大最多120位；中心/径向投影及逆标准差完成后才联合回写物理指数。零配对的全部放大分配到零操作数，避免其任意大有限另一因子产生假 0*Inf；真实非有限行不修补。保留原参数名、权重 schema、模型数学、配置及 live 混合导数，不新增 FP64 生产计算、持久状态或额外设备主机同步。

`rgformer/components.py` 修改 `_layer_norm_affine_direction`：对实际存储 FP32 因子用 `_stored_fp32_nonzero` 识别正负零，以低于两最小非零 FP32 frexp 指数和的哨兵 -512 排除零配对；真实全零行及普通行保留工作指数0。原宽乘积指数>128路径保持。全微小候选采用负工作指数 `clamp(peak_exponent+32,-120,0)`，把该指数分配到两个正常二进制除数，按实际配对指数平衡非零 live 因子；零配对单独将全部负指数分配给零操作数，另一操作数除数1。现有 `_layer_norm_work_direction` 在物理指数中直接合并新的负 affine_shift、方向指数与 feature_shift，逆标准差之后才恢复尺度；两正常幂回写仍覆盖最小组合指数 -240。未修改 `_RangeSafeAffineNormalized` 前向、JVP、EC-207 精确参数收缩或普通 native LayerNorm。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-207 的14项直接相关回归同次全部通过（16项，5.349秒，0失败、0错误、0跳过，退出码0）。覆盖原错误零、正负方向、真常值和近常值、非连续布局、实际 FP32/BF16 特征和 affine 存储、零方向、零配对的大有限另一因子、真实非有限上游、普通 native 行前向与输入 VJP 逐值不变、no_grad、live 混合导数，真实 Observation Memory 细粗双 bank 学习型投影的输入/权重/bias 梯度、NaN padding、非重入 checkpoint/RNG、原 EC-203–207 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际测试或退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_tiny_product_vjp`
- `tests.dual_memory.TestObservationMemory.test_tiny_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮仅恢复 EC-203/204 已选保护行中的全微小有限 affine 输入方向；-120、-32 与最多120位是自主选定的保守工作边界，不是全域正确舍入保证。混合大/小配对指数行的极小项、缩放前已被 FTZ 或投影丢失的存储位、极端近中心/径向抵消、次正规末端二次舍入、最终超 dtype 范围、任意高阶方向、极端 epsilon、原 native 与保护分支参数梯度合并及跨模块/样本累积不在本轮恢复承诺内。增加存储非零位判断、带符号工作指数及零配对选择等向量算子和临时量；不新增候选主机同步，但 EC-207 原参数候选同步仍在，目标 Windows/Python3.11/CUDA BF16、FTZ、frexp/ldexp/存储位、设备最终次正规回写、实际投影梯度、正式容量 allocator 峰值和长序列吞吐集中待验，不声称加速。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-207 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中保留，不要求用户逐轮分散验证。

## EC-207 · 共享 LayerNorm 保护分支学习 affine 参数归约范围与抵消恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中验收。输入 v4.1.206 / Git `dc87ba15950762743bbf08edb946d33f818dd605`；输入 ZIP SHA256 `6cb4e4c3fd5052f0507b7bd6253aa503e7da9dea7e0c1389d6f5545e9330d74e`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1，基线 v4.1.206 实测默认 affine、三个相同保护行 x=[3e20,-1e20,-1e20,-1e20]，仅首通道上游按 [FP32_max,1,-FP32_max] 排列：原 weight VJP 首通道 NaN、bias VJP 首通道 0，实际存储归一化因子为 1.7320507764816284；精确存储因子收缩的正确 weight/bias VJP 分别为 1.7320507764816284 和 1.0，本轮生产实测均恢复。顺序 [FP32_max,-FP32_max,1] 的 weight VJP 同样恢复。

`rgformer/components.py` 新增 `_layer_norm_affine_sum_candidates` 和 `_layer_norm_affine_parameter_vjps`，接入 `_RangeSafeAffineNormalized.backward`。保留原先乘后 sum_to_size 的 live 图及原归约布局；仅在 weight 需要梯度时重算 live normalized。weight 和 bias 共用候选索引，对选中通道将实际存储 g/z 转为通道×token 银行，bias 以广播的单位因子复用 `_SelectedProductReduction`、21个 radix-2**30 int64 limb、2**-298 单位的精确带符号产品累加与一次 FP32 nearest-even 回写。选择判断依据原逐项乘积幅度、存储非零位、绝对和与普通结果；不以已溢出或已舍入乘积作为精确因子。共享候选索引允许两路复用，最终分别按各自 mask 回写，不改变未选通道数值。原精确恢复器只替换一阶值并保持原解析图的 AD；无新增 FP64 生产设备运算、参数、持久状态或配置。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-206 的12项直接相关回归同次全部通过（14项，5.769秒，0失败、0错误、0跳过，退出码0）。覆盖有限逐项乘积溢出、有限 bias 抵消、FP32 次正规乘积联合一次舍入、非连续双 token 轴、实际 FP32/BF16、冻结 weight、bias=False、真实非有限和真实最终溢出、普通通道原归约及原生普通行、live 混合导数、真实双 bank 学习参数与独立投影、NaN padding、非重入 checkpoint/RNG、原 EC-203–206 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际测试或退出码。

专项以 Fraction 对实际存储 FP32 因子独立求和；原始正反例及真实 ObservationMemory 独立细粗投影使用有限大 bias 与小源特征，检查 weight/bias 非零残差及投影梯度、padding、checkpoint/RNG。初次 BF16 测试普通通道参考张量布局不同，出现1 ULP 差异；改用同一实际执行路径中原始 product/sum_to_size 表达式作基线对照，未修改生产实现迎合断言。最终14项同次通过。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_affine_parameter_reductions`
- `tests.dual_memory.TestObservationMemory.test_affine_parameter_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

仅对保护分支中选中的有限实际存储 FP32 因子收缩保证一次 nearest-even 舍入；不恢复原归一化因子自身舍入误差、未选普通通道、原 native 与保护分支的独立参数梯度合并、跨模块/跨样本参数累积、输入 VJP 的其他极端方向、任意阶高阶数值或后续 BF16/FTZ 消费。候选为全微小且有非零存储因子对，或多 token 的非有限中间归约/强抵消（32*FP32 epsilon 相对绝对和）；真实非有限因子保留原传播，真实最终超范围保留 Inf。新增逐通道候选判断及一次共享 nonzero 索引提取（CUDA 可能引入设备主机同步，即使无实际候选），有候选才展开 token 银行并复用65536项分块整数累加；此预算非全局内存上限。目标 Windows/Python3.11/CUDA BF16、FTZ、实际设备回写、候选同步/工作区、正式容量资源/吞吐及全部历史有效待验继续集中验收，不声称加速。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-206 的历史有效待验（含 EC-200 未完成的扩展28项回归）保留，不要求用户逐轮分散验证。

## EC-206 · 共享 LayerNorm 保护分支学习 affine 乘积反向范围恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过；目标设备及真实数据集中验收。输入 v4.1.205 / Git `821503b2a2750e78d0d55e3bc0e867c15e21c244`；输入 ZIP SHA256 `18d1773b80c6e019cd8dbecc01bbcb45ba5a9f9527ce81cec1cff8e1df3cf628`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4、§8.3 和 §9.1 的逐 Token LayerNorm 与精度契约，基线 v4.1.205 实测存储 FP32 x=[1e20,-1e20,1e20,-1e20]、w=[1e20,-2e20,1e20,2e20]、bias=0、g=[1e20,1e20,2e20,1e20] 的前向为有限值，学习 weight/bias VJP 均有限，但输入 VJP 为四个 NaN。独立 FP64 公式参考转 FP32 为 [-5.000000100204387e19,-2.0000000400817547e20,5.000000100204387e19,2.0000000400817547e20]；本轮实测恢复值与该参考逐值相等。

`rgformer/components.py` 引入 `_layer_norm_affine_direction` 和 `_RangeSafeAffineNormalized`。按实际存储非零配对 g_i、w_i 的 frexp 指数和 e_i 计算逐行 e_max；仅当整行上游和 affine weight 均有限且 e_max>128 时，取附加二进制工作指数 S=clamp(e_max-64,0,192)。对每通道将 S 按实际操作数指数差平衡分配为两个非负指数（各不超过120），以两个正常 FP32 二进制除数分别缩放 live g 和 w 后才形成乘积。非候选 S=0；不按不同通道的两个独立最大值假造超范围乘积；真实非有限输入保留传播。复用 EC-205 解析中心和径向投影，并在最终物理回写前联合附加指数 S、原方向指数及特征单位指数，按两个正常二进制乘数恢复，不单独构造超 FP32 的 2**S 或物理总乘数。正向恢复倍数不会在真零方向上制造 0*Inf。原 addcmul 或无 bias 乘法、普通行 native LayerNorm、无 affine 保护核心、输入/输出存储 dtype、epsilon、row mask、所有共享调用点及参数和状态名称保持。affine VJP 使用原数学乘积与 broadcast 归约；需学习 weight 时从 live delta 重算 EC-205 保护归一化，保留 weight VJP 对输入的混合梯度；局部 JVP 保持原 affine 微分规则。不新增 FP64 生产设备计算、持久参数、缓存、额外设备主机同步、训练目标或配置。

真实双记忆专项用已有独立细粗投影的大有限 bias 和小源特征产生宽幅存储行，保证真实投影梯度仍可表示，而非以无法表示的参数梯度作为修复标准。覆盖两个投影、学习归一化参数、NaN padding、原 mask、checkpoint 重放及 RNG。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；最终源码新增2项功能专项与 EC-205 的10项直接相关回归同次全部通过（12项，3.976秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16 特征及 affine 存储、有限超范围 g*w、配对指数不同通道、正负公共偏移/宽幅/真常值、总物理指数超过127的真零方向、普通行逐值原生 VJP、bias=False、no_grad、真实非有限、非连续布局、独立 FP64 参考、live 混合导数、局部 JVP、真实细粗双 bank 学习 affine/独立投影权重和 bias、NaN padding、非重入 checkpoint/RNG 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器出现与项目无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告，不影响实际 unittest 结果及退出码。

最终新增的配对算例首次扩展断言误将两个真实零切向通道要求为非零；修正测试输入第四通道的符号后四通道均为非零，并按独立参考重新验证。最终同次12项均通过，未改生产代码来迎合错误断言。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_affine_product_range_vjp`
- `tests.dual_memory.TestObservationMemory.test_affine_product_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮仅恢复 EC-203/204 已选保护行中潜在 FP32 乘积溢出的有限 g*w 输入 VJP；配对指数和>128、工作峰值指数64及各操作数工作指数至120为自主选择的保守范围边界，不保证所有极端指数宽差小项、次正规/FTZ、近径向/中心抵消、先前乘积下溢、affine 参数梯度乘积与归约、未选普通行 native VJP、affine 后乘的极端 JVP、极端 epsilon、任意高阶方向或最终真实超 dtype 的恢复。普通未选行及保护分支前向不变；有限非候选乘积的缩放因子为1，仍使用 EC-205 的方向保护。新增逐通道 frexp/整数工作指数/缩放临时量与重算，CUDA 无新增候选主机同步，但即使全为普通行也有原双分支及新增保护反向算子，实际正式容量 allocator 峰值、训练/推理长序列吞吐仍待测，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备实际存储/回写、局部 forward AD、checkpoint 以及全部历史有效待验集中保留。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-205 全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续保留，不要求用户逐轮分散验证。

## EC-205 · 共享 LayerNorm 保护分支有限宽反向方向的范围恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过；目标设备与整网/真实数据集中验收。输入 v4.1.204 / Git `61b6e86cb5629499c19900861e8f8ac9677060f9`；输入 ZIP SHA256 `0a12a4109c6530e4ad65190b4d6ed8b3df35de1d2ccf73edcf46fd76d98d1bab`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4（逐 token LayerNorm）、§8.3 和 §9.1，本轮自主选择 EC-204 已选宽幅/近常值行的有限方向 VJP 缺陷，而非扩大模型设计。基线 v4.1.204 实测（无 affine 或默认 weight=1、bias=0）：存储 FP32 x=[1e20,-1e20,1e20,-1e20]、上游 g=[1e38,2e38,3e38,1e38] 的原 VJP 为四个 -Inf，独立 FP64 参考转 FP32 为 [-9.999999843e17,4.999999578e17,9.999999843e17,-4.999999578e17]，本轮恢复 [-1.000000053e18,4.999999578e17,1.000000053e18,-4.999999578e17]。同一上游在存储 x=[100000000,100000008,100000016,100000024] 的原 VJP 为四个 NaN，现为 [-6.708204152e36,3.354101442e36,1.341640830e37,-1.006230559e37]，FP64 参考转 FP32 为 [-6.708203518e36,3.354101442e36,1.341640704e37,-1.006230496e37]。原内部方向归约在恢复物理特征工作尺度前已溢出，不能仅靠前向中心化修复。

`rgformer/components.py` 中将原保护分支的缩放总体矩提取为共享 `_layer_norm_work_moments`（原前向表达式、epsilon、特征行选择、单位、affine 和输出 dtype 不变）；引入 `_RangeSafeNormalized` 的对称解析 VJP/JVP。记 feature unit 为 u、原工作坐标中心化后标准差为 s、归一化特征为 z，方向工作单位 v=2**clamp(frexp(max(abs(g))).exponent-64,0,64)。对有限方向先形成 g/v，中心化，去除其与 z 的平均内积径向分量，再执行中心化投影；最后按 (tangent/s)*(v/u) 回到物理输入。v 的阈值由工程自主选定，最大工作方向小于 2**64，保留普通方向 v=1；比值的指数位于 [-120,64]，不会先恢复宽上游再除特征尺度。真实非有限方向不改成有限值。前向保存 live delta 与 detached unit，反向重算同一总体矩以保留输入/上游及学习 affine 的混合高阶图；forward AD 使用同一对称 Jacobian，首通道 pivot 显式 detach 以免极端 tangent 在平移阶段先溢出。普通未选行仍原生 LayerNorm，已有 EC-203/204 前向与逐行隔离保持。所有现有 Encoder、Transition/GRC、Observation/Structure 双记忆、Decoder 的共享实例自动使用该生产实现。不新增 FP64 生产设备计算、模型参数、持久缓存、训练目标、配置或设备主机同步。

- `rgformer/components.py`：同一保护前向，独立方向工作尺度及解析 VJP/JVP；原普通路径及 state_dict 契约保留。
- `tests/geometry_convolution.py`：真实数值、存储字、普通路径、混合高阶及 forward AD 专项。
- `tests/dual_memory.py`：真实 fine/coarse 输出、学习 affine/投影、padding、checkpoint/RNG 专项。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；最终代码新增2项真实功能专项及 EC-204 的8项直接相关回归同次全部通过（10项，3.843秒，0失败、0错误、0跳过，退出码0）。覆盖宽幅/近常值/真常值、正负有限大方向、2**64 附近工作单位、上端特征、真实常数方向、普通行原生输出/VJP、实际存储 FP32/BF16、非连续布局、独立 FP64 参考、live 混合高阶、局部 forward AD、no_grad、真实非有限方向、真实细粗双 bank 学习 affine 与两独立投影权重、NaN padding、非重入 checkpoint/RNG、Encoder/双记忆/增量 Decoder CPU BF16。真实 dual-memory 使用每通道有限直接上游 [1e38,1.5e38,1.5e38,1e38] 而不是不必要的超范围标量 loss；两个 bank 的参数梯度均有限。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告，不影响 unittest 结果及退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_protected_wide_direction_vjp_and_jvp`
- `tests.dual_memory.TestObservationMemory.test_wide_direction_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮仅修复 EC-203/204 已选保护行中，归一化核心所接收的实际有限 FP32 方向在反向归约中提前溢出的缺陷。2**64 是自主选定的保守工作上界，不是全域正确舍入或精确径向/近中心残差保证；方向宽指数分布中极小项、先前 affine 上游乘积 g*weight 已溢出/下溢、affine 参数归约、未选普通行的原生 VJP、极端 epsilon、任意高阶方向、前序 BF16/FTZ 丢失位及最终真实超 dtype 不在恢复承诺内。不改变 native 普通行的舍入；保护行普通方向的解析反向舍入可能不同于旧自动微分。新增重算总体矩及方向缩放/归约临时量；CUDA 无新增候选主机同步，但全为普通行时 CUDA 原双分支仍有额外保护路径反向工作，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、实际设备存储/回写、forward AD、checkpoint、真实正式容量 allocator 峰值和长序列吞吐集中待验。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-204 全部历史有效待验（含 EC-200 未完成的扩展28项回归）集中保留，不要求用户逐轮分散验证。

## EC-204 · 共享 LayerNorm 大公共偏移近常值行的中心化与梯度恢复

**状态：** 本轮生产源码整改完成，直接相关 CPU 功能回归通过；目标设备和整网/真实数据集中验收。输入 v4.1.203 / Git `8d87a7a2319340852a27e8c5f50cf541b0fe4edc`；输入 ZIP SHA256 `622acf3ece7ccaeee3826d0524eba776da1ad216cd6934ef8002b927ba2b5d2f`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4（逐 token LayerNorm）、§8.3 和 §9.1，EC-204 自主选择修复 EC-203 有限宽范围保护之外的实际中心化失真。在基线 CPU FP32 存储行 [100000000,100000008,100000016,100000024]、默认 affine 和上游 [1,2,4,8] 下，原输出为 [-1.78885436,-0.89442718,0,0.89442718]、输入 VJP 为 [-0.25,-0.1875,0,0.4375]；独立 FP64 参考转 FP32 分别为 [-1.34164071,-0.44721356,0.44721356,1.34164071] 与 [0.07826233,-0.06708205,-0.10062303,0.08944276]。在 [10000,10001,10002,10003] 上，原前向已接近参考，反向仍有公共偏移相关误差；因此不能仅依赖原宽范围阈值或只修前向。扩展共享 RangeSafeLayerNorm 的逐行 detached 选择：保留 EC-203 宽幅保护；对真实有限同号行，若 min(abs(x)) >= (63/64)*max(abs(x)) 且 max(abs(x)) >= 64*sqrt(eps)，启用同一恢复分支。该保守条件表示存储行相对跨度不超过约 1/64，且公共偏移相对于 epsilon 工作尺度足够大；不构造可能在异号极值上溢的 hi-lo，BF16 极值先转 FP32 再比较，避免阈值量化。已选近常值行在原生 LayerNorm 之前隔离，先以首个存储通道为 detached pivot 作满足 Sterbenz 的平移，再复用原二进制工作单位、总体方差和原 epsilon 公式；从中心化工作坐标直接构建 live VJP，保留输入、affine 学习和混合高阶图。普通行与真实非有限行仍沿原生路径，EC-203 宽幅异号与同号恢复保持。所有 Encoder/Transition/GRC、Observation/Structure 双记忆及 Decoder 现有共享实例自动获得整改。不增加 FP64 生产设备计算、参数、状态、配置、额外设备主机同步或跨 token 统计；保持原数学、初始化、参数名称、权重 schema、模型结构及 FP32/BF16 dtype 契约。

- `rgformer/components.py`：扩展共享 `RangeSafeLayerNorm` 选择规则及近常值中心化，复用 EC-203 隔离和 FP32 工作尺度分支。
- `tests/geometry_convolution.py`：实际存储字、独立 FP64 参考、原生普通路径及 live 混合导数专项。
- `tests/dual_memory.py`：真实细粗双 bank、投影及归一化学习参数、padding、checkpoint/RNG 专项。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项真实功能专项与 EC-203 的6项直接相关既有回归同次全部通过（8项，10.022秒，0失败、0错误、0跳过，退出码0）。覆盖正负公共偏移、正常及近 epsilon 尺度的有限行、真常值、1/64 选择边界、实际存储 FP32/BF16、非连续布局、普通行 native 逐值相等、输入与 affine VJP、独立 FP64 参考、混合高阶、无 affine、no_grad、真实非有限，及真实 Observation Memory 细粗双 bank 学习输出/两独立投影权重梯度、NaN padding、非重入 checkpoint/RNG、原 EC-203 宽幅保护及 Encoder、双记忆、增量 Decoder CPU BF16 联调。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告，不影响 unittest 结果及退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_common_offset_centering_and_live_vjp`
- `tests.dual_memory.TestObservationMemory.test_common_offset_observation_output_norm_checkpoint`
- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮只对已选近常值/宽幅行实施数值保护；1/64 与 64*sqrt(eps) 是自主选定的保守触发条件，不是全域误差界，未选普通行保留原生舍入；不保证极端上游与 affine 乘积、微小径向/中心残差、任意高阶方向、前序 BF16/FTZ 已丢失位或最终超 dtype 结果的恢复。CUDA 仍无候选主机同步，额外逐行比较和更多近常值行进入原 EC-203 恢复分支，目标 Windows/Python3.11/CUDA BF16、FTZ、实际存储字、autocast、真实正式容量 allocator 峰值、长序列训练/推理吞吐及设备差异集中待验，不声称加速。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-203 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中保留，不要求用户逐轮分散验证。

## EC-203 · 共享 LayerNorm 有限宽特征归一化范围保护

**状态：** 本轮生产源码整改完成，直接相关 CPU 功能回归通过；目标设备和整网/真实数据集中验收。输入 v4.1.202 / Git `475605f60ca6512c168fdd936c4e03e661ace63b`；输入 ZIP SHA256 `59fabcd773edc651caa8fd420278baa225e7e1c1f957e64966bf3272152f84da`。

### 缺陷与生产实现

依据 DESIGN §3.3–3.5、§4（残差与逐 token LayerNorm）、§8.3（混合精度）及 §9.1（初始化），EC-203 自主选择并修复共享 LayerNorm 在有限宽特征上的真实范围缺陷。基线 PyTorch CPU FP32 对存储 [1e20,-1e20,1e20,-1e20]、默认 affine 返回全零及全零输入 VJP；对 [3e38,-3e38,3e38,-3e38] 或同值 [1e20]*4 返回 NaN。新增继承 nn.LayerNorm 的 RangeSafeLayerNorm，并将 Encoder（含 Transition/GRC）、Observation/Structure 双记忆及增量 Decoder 的全部现有一轴 LayerNorm 实例接入共享实现。按每行实际存储有限极值及 sqrt(FP32_max/(16*C)) 保守选择宽幅行；普通及真实非有限行保留原生 LayerNorm。CPU 无候选时直接调用原生实现；CUDA 使用张量级掩码，不为候选判断引入设备主机同步。在原生分支计算前将已选行置零，在恢复分支计算前将非选中行置零，隔离未使用非有限统计及反向 0*Inf。同号且幅度在两倍内的候选先以存储首通道作 detached Sterbenz 平移，再按平移后幅度选择正常二进制工作单位（指数0至120），其余候选不平移；单位及候选与数学梯度隔离，按真实总体方差与原 epsilon 的缩放关系求归一化，将 sqrt(eps)/unit 先求值再平方，避免直接构造 unit**2。真实常值大行工作单位为1，保留 epsilon 及非零方向输入梯度。恢复分支的学习 affine 与前后向均显式 FP32，最终按实际 native 输出 dtype 回写；普通/真实非有限路径仍由 native 自身执行，保持 FP32/BF16 autocast、mask、checkpoint、原参数名称/初始化/state_dict、权重 schema、配置和模型数学。实测首例输出恢复 [1,-1,1,-1]，上游 [1,2,3,4] 的输入 VJP 恢复约 [-1e-20,-1e-20,1e-20,1e-20]；上端有限例恢复正常归一化及 CPU 次正规 VJP；同值行输出为 bias，输入方向梯度保留。不增加 FP64 生产设备计算、持久参数、跨 token 归约或新配置。

- `rgformer/components.py`：共享 RangeSafeLayerNorm，保留普通 native 路径与原 affine 状态；对有限宽行使用独立隔离的 FP32 工作单位、平移及方差公式。
- `rgformer/encoder.py`、`rgformer/memory.py`、`rgformer/structure.py`、`rgformer/decoder.py`：全部已有 LayerNorm 构造接入同一 primitive；不修改模块归属或参数路径。
- `tests/geometry_convolution.py`、`tests/dual_memory.py`：独立公式、真实细粗双记忆输出及可微 checkpoint 专项。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项真实功能专项与4项既有直接相关回归同次全部通过（6项，3.400秒，0失败、0错误、0跳过，退出码0）。覆盖普通行 native 前向逐值相等、宽幅异号/同号近常值/真常值、FP32 上端及次正规方向、非连续布局、实际存储 FP32/BF16 输入和独立 FP64 公式参考、学习 affine 参数和输入 VJP、真实非有限、no_grad、真实 Observation Memory 细粗双 bank 及 padding、非重入 checkpoint、CPU BF16 autocast，以及原 Encoder、双记忆及增量 Decoder CPU BF16 整体组件回归。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告，未影响实际测试及退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_range_safe_layer_norm_wide_rows_and_affine_vjp`
- `tests.dual_memory.TestObservationMemory.test_wide_finite_observation_output_norm_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_fusion_and_normalization_ignore_padding_in_backward`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`

### 适用边界与后续验收

本轮是有限宽输入的 LayerNorm 范围保护，并非普通行舍入整改或全域正确舍入承诺。极端上游与 affine 权重乘积、微小径向/中心残差、前序 BF16/FTZ 已丢失的位、任意高阶方向及最终超 dtype 的真实结果不在恢复承诺内。CUDA 无候选主机同步，但每次 normalizer 需要额外逐行 extrema、掩码、工作单位与向量化恢复分支；即便全为普通行也存在额外设备算子/临时张量及训练图，实际正式容量峰值、长 Decoder 序列吞吐和 CPU/GPU 差异待实测，不宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备 autocast/aminmax/ldexp/次正规回写及权重兼容性继续集中验收。本轮未重新执行全量 test_core/CLI、完整训练、真实工业学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-202 全部历史有效待验（含 EC-200 未完成的扩展28项回归）保留，不要求用户逐轮分散验证。

## EC-202 · 共享 FP32 Softplus 正半轴提前饱和与非线性曲率恢复

**状态：** 本轮生产源码整改完成；目标设备和整网/真实数据集中验收。输入 v4.1.201 / Git `5d468970ae9c5bc78b5fe4231b51ce6dabaf1dad`；输入 ZIP SHA256 `fb58dbfdac3febde16a738c70aa519f5dc87180207fa22fa1015067d8a27e3a9`。

### 缺陷与生产实现

依据 DESIGN §4.4（正尺寸参数化）、§6.1/§8.2（平衡 EOS BCE）及 §8.3 精度契约，EC-202 修复共享 fp32_softplus 的正半轴反向提前饱和。原 native sigmoid 在正半轴先将 1+exp(-x) 舍入，导致仍处于 Softplus 非线性分支的梯度过早变为 1，并在 live 高阶图中令真实非零曲率消失。存储 FP32 x=17、单位上游时，基线 VJP=1、曲率=0；独立 FP64 解析参考转 FP32 与修复值均为 0.9999999403953552、4.139937459513021e-8。x=20 时一阶值仍正确舍入为 1，但曲率由 0 恢复为 2.06115369216775e-9；x>20 的原线性分支仍为梯度 1、曲率 0。保留 PyTorch native Softplus 前向（beta=1, threshold=20）、原普通及 EC-42 负尾反向。在 8<=x<=20 且上游有限时，使用 t=exp(-x)、q=t/(1+t)，以 addcmul(g,g,q,value=-1) 直接计算同一解析 VJP g-g*q，避免先把斜率舍入为 1 再乘上游；q<=exp(-8)，不引入强相消。非活动 lane 先中和，正负零上游使用等价乘积保留符号及混合导数，真实非有限上游沿原路径传播。保持 FP32 几何/损失边界、原 forward/no_grad、尺寸下限、EOS 平衡权重、原模型及配置；不新增 FP64 设备运算、参数、持久状态或设备主机同步。

- `rgformer/components.py`：在 `_FP32Softplus.backward` 内增加非线性上端解析补数路径；保留负尾、原前向及 threshold=20 的线性分支。
- `tests/foundation_geometry.py`：新增正半轴一阶与曲率专项，并经过真实 `parameterize_plate` 的两轴 extent 与 thickness。
- `tests/set_supervision.py`：新增真实平衡 EOS 损失、checkpoint 与曲率专项。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项真实功能专项及4项直接相关原回归同次全部通过（6项，0.816秒，0失败、0错误、0跳过，退出码0）。覆盖原反例、8和20切换边界（含相邻存储字）、非连续布局、正负大上游、signed zero、真实非有限、CPU BF16 autocast 下的显式 FP32、真实两轴尺寸及厚度参数化、真实 ADD/EOS 平衡损失的一阶与二阶导数、非重入 checkpoint，以及原负尾、Hungarian 匹配、Softplus 普通导数与非有限专项。CUDA 不可用。解释器出现与工程无关的 spreadsheet runtime warmup 警告，不影响实际测试与退出码。

实际同次运行入口：

- `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_positive_tail_vjp_and_curvature`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_positive_tail_curvature_checkpoint`
- `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_vjp_full_range`
- `tests.foundation_geometry.TestPlateGeometry.test_size_softplus_ordinary_second_derivative_and_nonfinite`
- `tests.set_supervision.TestPlateSetMath.test_size_softplus_vjp_after_real_hungarian_match`
- `tests.set_supervision.TestPlateSetMath.test_balanced_eos_softplus_vjp_checkpoint_autocast`

### 适用边界与后续验收

本轮仅整改选中正半轴的解析 VJP 与 live 曲率；不承诺 addcmul 在所有设备融合为 FMA、任意次正规最终乘积或全域正确舍入、任意高阶/混合方向精确性。BF16 autocast 下几何与损失仍显式 FP32，不恢复上游投影/FTZ 已丢失的位。额外逐元素 mask、exp、addcmul 和临时张量的目标 CUDA 资源及实际吞吐待测，不声称加速。未重新执行全量 test_core/CLI、完整训练及真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-201 全部历史有效待验（含 EC-200 未完成的扩展28项回归）集中保留，不要求用户逐轮分散验证。


## EC-201 · 共享 SiLU 驻点附近的稳定解析反向

**状态：** 本轮生产源码整改完成，目标设备和整网/真实数据集中验收。输入 v4.1.200 / Git `ea88441db0b33b12787aca77401ed6b061e4be2b`；输入 ZIP SHA256 `698828ca0e033b6dfec3ec91595ad5adeceb2c415621ee61f65ba69aeea8982b`。

### 缺陷与生产实现

依据 DESIGN §3（FFN/SwiGLU）、§9.1（可配置 MLP 激活）及 §8.3 精度契约，EC-201 修复共享 learned_silu 的负半轴驻点反向相消。原 SiLU 斜率的负半轴分子 1+x+exp(x) 在真实驻点 r≈−1.2784645427610737951 附近由 O(1) 项相消；最接近驻点的存储 FP32 输入 −1.2784645557403564、单位上游时，原梯度为 −5.077414488852128e−9，独立 FP64 解析参考为 −2.827039669675503e−9，修复后为 −2.8270394913931796e−9（原相对误差约79.6%，修复后约6.31e−8）。保留原 native SiLU 前向、FP32/BF16 特征存储边界、普通正/负半轴及 EC-45 负尾范围保护。利用 N(r)=1+r+exp(r)=0，在 |x−r_hi|≤1/32 内以 d=(x−r_hi)−r_lo 和 N(x)=d+exp(r)*expm1(d) 评价同一解析分子；r_hi 为最近 FP32 字，r_lo=1.2979282650203141e−8，首减法在局部区间满足 Sterbenz，两个残差项同号，避免直接相消或将驻点错误吸附到一个存储字。非候选 lane 的 expm1 输入先置零，保留原分母、上游乘法、真实非有限语义和 live 混合高阶导数图；不引入 FP64 设备运算、参数、持久状态、配置或额外设备主机同步。真实 SwiGLU 与可配置 SiLU MLP 的学习型门/权重和输入梯度使用同一生产 primitive。正式网络结构、数据、权重、训练目标及前向推理契约保持不变。

- `rgformer/components.py`：在 `_LearnedSiLU.backward` 的原普通负半轴分子内加入局部 root_hi/root_lo 与 expm1 恒等式，保持 native 前向、原普通/尾部反向及 dtype。
- `tests/geometry_convolution.py`：新增两个专项；独立 FP64 解析及 autograd 参考对照，真实 SwiGLU 和 SiLU MLP 学习参数及输入梯度专项。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项和6项直接相关回归同次全部通过（8项，0.895秒，0失败、0错误、0跳过，退出码0）。覆盖驻点邻接 FP32 字、局部区间及切换边界、非连续布局、正负大上游、FP32/CPU BF16 autocast、原生前向、混合高阶、真实 SwiGLU/SiLU MLP 学习权重与输入梯度、无效 mask、非重入 checkpoint/RNG，以及 EC-45 负尾和 EC-200 GELU 专项。CUDA 不可用。解释器有与项目无关的 spreadsheet runtime warmup 警告，未影响实际运行及退出码。

实际同次运行入口：

- `tests.geometry_convolution.TestComponents.test_learned_silu_stationary_slope_and_mixed_derivatives`
- `tests.geometry_convolution.TestComponents.test_silu_stationary_gradient_real_swiglu_and_mlp`
- `tests.geometry_convolution.TestComponents.test_learned_silu_range_and_dtype`
- `tests.geometry_convolution.TestComponents.test_learned_silu_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_swiglu_saturated_tail_checkpoint_and_padding`
- `tests.geometry_convolution.TestComponents.test_configurable_mlp_silu_tail`
- `tests.geometry_convolution.TestComponents.test_learned_gelu_stationary_slope_and_mixed_derivatives`
- `tests.geometry_convolution.TestComponents.test_default_mlp_gelu_stationary_gradient_checkpoint_and_padding`

### 适用边界与后续验收

仅整改 SiLU 驻点附近的解析斜率评价，不承诺全域正确舍入、极端次正规末端乘积或任意阶高阶导数的精确性；BF16 按实际存储因子求值，不恢复先前投影或设备 FTZ 已丢失的位。向量化局部选择和 expm1 增加反向逐元素运算及临时张量，实际 CUDA BF16、FTZ、正式容量峰值显存和训练吞吐待实测；不声称实机加速。本轮未重新执行全量 test_core/CLI、完整训练及真实数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-200 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中验收，不要求用户逐轮分散验证。

## EC-200 · 默认精确 GELU 驻点附近的稳定解析反向

**状态：** 本轮生产源码整改完成，目标环境和未完成回归集中验收。输入 v4.1.199 / Git `6967a429bc045eec9df66eef440d08f1e617aa9f`；输入 ZIP SHA256 `24c325283695e0d34ecc42c3fee96bd52b84a277e888ce49c8918245c52624d7`。

### 缺陷与生产实现

依据 DESIGN §9.1（默认 GELU）/ §8.3 精度契约，EC-200 修复共享默认精确 GELU 反向在负半轴驻点附近的严重相消。原 erfcx 形式在最接近真根的存储 FP32 输入 −0.7517915368080139、单位上游时返回 −8.986290822576848e−8，独立 FP64 解析参考为 −5.227312166455889e−9，本轮恢复为 −5.227312360744918e−9。以真根 r≈−0.75179152469356445746 的 FP32 高字和残差低字计算 d=(x−r_hi)−r_lo，在 |x−r_hi|≤1/32 的局部区间以 6 阶 Horner 多项式评价同一解析导数 Φ(x)+xφ(x)，系数为该导数在 r 处的 1 至 6 阶导数除以阶乘。局部首减法满足 Sterbenz，避免两个 O(1) 项近抵消和把真根错误替换成单一 FP32 字。不活动 lane 先隔离，保留 native 精确 GELU 前向、普通 erfcx/负尾 VJP、真实非有限语义、FP32/BF16 存储边界和 live 混合高阶求导；无 FP64 设备计算、参数、持久状态、配置、训练目标或模型接口变更。作用于真实默认 MLP、因果卷积及其它使用 shared learned_gelu 的生产路径。

- `rgformer/components.py`：新增 `_gelu_stationary_slope`，只在真实负驻点附近替换原斜率计算；保留原 forward、普通与负尾分支。
- `tests/geometry_convolution.py`：新增两项真实功能专项，覆盖驻点两侧相邻存储字、切换边界、非连续、正负大上游、FP32/BF16、混合高阶和真实默认 MLP 学习梯度。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项真实专项及5项直接相关回归同次全部通过（7项，0.849秒，0失败、0错误、0跳过，退出码0）。扩展28项回归运行超过40秒工具时限，未计为通过；本轮不逐项追加大规模验证。解释器出现与项目无关的 spreadsheet runtime warmup 警告，未影响已完成测试及退出码。CUDA 不可用。

实际同次运行的定向回归入口：

- `tests.geometry_convolution.TestComponents.test_learned_gelu_stationary_slope_and_mixed_derivatives`
- `tests.geometry_convolution.TestComponents.test_default_mlp_gelu_stationary_gradient_checkpoint_and_padding`
- `tests.geometry_convolution.TestComponents.test_learned_gelu_range_and_dtype`
- `tests.geometry_convolution.TestComponents.test_learned_gelu_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_default_mlp_gelu_tail_checkpoint_and_padding`
- `tests.incremental_decoder.TestDecoderMath.test_causal_gelu_preserves_gradient_through_cached_input`
- `tests.incremental_decoder.TestDecoderMath.test_incremental_causal_stack_matches_full_and_gradients`

### 适用边界与后续验收

局部多项式是同一 GELU 解析斜率的有限精度评价，不承诺全域正确舍入、所有次正规最终乘积或任意阶高阶导数精确。BF16 在实际已存储输入和上游处求值，不恢复先前投影丢失的信息。向量化局部判断与 Horner 会增加反向临时张量和运算，不新增设备主机同步、整数搜索或持久缓存；实际目标 GPU 工作区、吞吐和 FTZ/BF16 行为待实测。其余全量 test_core/CLI、真实 TensorBoard、第三方 PLY、真实工业学习、正常 EOS/P5及 EC-01 至 EC-199 全部历史有效待验统一保留。

## EC-199 · 共享 FP32 独立总体标准差 VJP 的精确一次舍入

**状态：** 本轮生产源码整改完成，目标环境与真实数据待统一验收。输入 v4.1.198 / Git `bfa586442482ceb012d51c88487b7df147915a3e`；输入 ZIP SHA256 `d73f1c4d0d8d153d7e3118920cdcb05e51e6d2d98cf3a35427f23b5b2d331847`。

### 缺陷与生产实现

依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-199 修复独立总体标准差反向原 FP32 norm、系数与末端乘法多次舍入，及 EC-196 近均值整数中心分子之后的 FP32 尾数路径误差。基线实测有效 token [0,0,3]、上游 H=7417047*2**-149 时，第三个梯度的 FP32 字为3496430，独立精确参考与本轮结果均为3496429；[0,1,2]、H=5505827*2**-149 亦出现1 ULP偏差。将无 mean 上游和实际存储 mean 上游为正/负零的行统一视为独立 std VJP（真实 MLP CA 会传入后一种）。对原近均值带、微小最终乘积、上端/非有限中间值、潜在丢失的零 norm 候选，按实际存储 FP32 token 和有效 int64 count 分块累计共享 S、Q、V=n*Q-S**2，以最小次正规为整数单位令 C=n*X_i-S，独立 VJP 为 H*C/(n*sqrt(V))。先确定 H*C 的符号，非零方向用 (2*H*C)**2 与 n**2*V*(2*T)**2 比较相邻 FP32 字中点 T；每 lane 的平方分子与分母在搜索前计算一次，复用已有两 limb 中点乘数及位移比较，原估计仅用于局部 bracket，必要时完整字域搜索，一次 nearest-even 舍入。精确零中心与真常值不执行平方搜索，零 norm 独立行先检查真实存储 token 差异；真实非有限因子不修补，无效 mask 保持隔离。保留 EC-198 真正联合 VJP 的选择规则和 EC-196 对非零 mean 上游行的中间 std 修复；独立行不再重复旧尾数修复。共享 13/21-limb 行矩、24-limb 方差及最大48-limb 比较银行，按现有分块工作预算限制单次 token 与 lane 银行，不新增 FP64 设备计算、K×K 张量、参数、持久状态或配置。紧凑写回只修正一阶数值，原 live 解析图保留混合高阶求导；真实 MLP CA 权重和输入梯度、CPU BF16 autocast、checkpoint/RNG 相关回归通过。原正式数学、数据、权重及配置契约保持。

- `rgformer/_fp32_words.py`：新增独立 std 精确平方比舍入，以共享整数总体矩、固定符号、两 limb 中点比较与局部/完整字域搜索恢复已选梯度；精确零方向不进入搜索。
- `rgformer/components.py`：区分真正联合与独立 std 行（包括实际正负零 mean 上游）；统一流式行矩、按 lane 分配专用求解器，保持既有联合路径及 live VJP。
- `tests/geometry_convolution.py`：新增独立 host 任意精度整数参考及实际 MLP CA 学习门测试；验证次正规位模式、精确中点、宽指数、分组非连续及 mask 空洞、真常值/单 token/全空、真非有限、混合上游、checkpoint/RNG 和高阶图。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终生产实现新增2项专项与前轮36项直接相关功能回归同次全部通过（38项，31.524秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

初次使用通用联合求解器试验扩大回归超过工具单次时限，未计为通过；改为独立平方比求解器后最终38项同次通过。解释器出现与项目无关的 spreadsheet runtime warmup 警告，未影响测试和退出码。

实际同次运行的定向回归入口：

- `tests.geometry_convolution.TestComponents.test_pooling_independent_std_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_independent_std_vjp_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_joint_moment_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_joint_moment_vjp_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_exact_upper_and_tiny_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_finite_upper_std_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_wide_centered_gradient_recovery`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_wide_centered_gradient_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`
- `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`
- `tests.geometry_convolution.TestComponents.test_channel_attention_retains_cancelling_mean_in_learned_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_vjp_grouped_extreme_scales_and_padding`
- `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_std_near_mean_gradient_checkpoint`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_eca_pooling_vjp_real_gate`
- `tests.geometry_convolution.TestComponents.test_scaled_masked_token_statistics_and_gradients`
- `tests.geometry_convolution.TestComponents.test_ca_nonfinite_padding_cannot_contaminate_gate_gradient`
- `tests.geometry_convolution.TestComponents.test_ca_identity_padding_and_zero_variance`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.incremental_decoder.TestDecoderMath.test_d4_history_and_odd_position`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection`
- `tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`

### 边界与后续

适用边界：仅对已选有限独立 std 一阶 VJP（mean 上游缺失或存储零、std 上游有限非零、实际有效 count>1）以存储因子和真实总体方差保证一次 nearest-even 舍入；EC-198 已选联合路径保持。普通未选 lane、独立 mean-only、真实非有限、高阶 live 图极端数值、上游已丢失的位及后续 BF16/FTZ 消费不在本轮恢复承诺内。增加的候选形成、行矩、lane 分组、整数平方及中点搜索可能增加资源代价；65536仅约束单次 token 工作块及每个48-limb 比较银行，不是完整索引/输出 clone/并存银行或全局显存上限。目标 Windows/CUDA BF16、FTZ、正式容量资源/吞吐、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、真实 TensorBoard、第三方 PLY 与全部历史有效待验继续统一验收。

后续施工边界：EC-198 记录的独立 std-only 尾数/norm 路径的已选异常梯度本轮已整改；后续仍须以正式规范及可复现生产问题选择单一 EC，不把候选外普通舍入误差自动视为另一个缺陷，不设固定总轮数。

---

## EC-198 · 共享 FP32 mean/std 联合 VJP 的精确一次舍入

**状态：** 本轮生产源码整改完成，目标环境与真实数据待统一验收。输入 v4.1.197 / Git `766656c8a2d4ed12040964a1f9493bd7ff8b7929`；输入 ZIP SHA256 `0c77f162550123eb6b93f584dbcd1bd725b91056fadf59ea8d043d4c50f22d0e`。

### 缺陷与生产实现

依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-198 修复共享 mean/std 两个输出的联合反向在分别舍入、近抵消与范围边界下丢失可表示梯度的问题。原 x=[-1,1]、g_mean=g_std=2**-149，实际基线梯度字为 [0,0]；现恢复为 [0,1]（即 [0,2**-149]），负向同样恢复。保留既有前向及 EC-196/197 的标准差恢复、独立 mean-only/std-only 路径和普通 live FP32 VJP。仅当实际存储两路上游均有限非零、有效 count>1，且联合结果处于微小区、强抵消区、上端量程、非有限中间值或可能丢失的 native 零 norm 时，选择有效 lane 恢复。对零 norm 且无其他异常的候选先分块检查真实有效 token 存储位，普通常值行不做整数方差与搜索。按实际存储 FP32 token 分块累计精确 S=sum(X)、Q=sum(X**2)，n 为实际有效 int64 count，V=n*Q-S**2，C=n*X_i-S；X、G、H 均以最小次正规 2**-149 为整数单位。联合 VJP 在该单位内为 (G+H*C/sqrt(V))/n。针对 FP32 相邻字的中点 T，先判符号，再比较 (2*G-2*n*T)**2*V 与 (2*H*C)**2 的整数大小，实现有理/无理联合梯度一次 nearest-even 舍入，精确处理符号、负零、次正规及中点 sticky；真常值行沿零 std 子梯度约定。原 native 结果只作为搜索种子，精确中点建立局部 bracket，必要时完整字域搜索。行共享 13/21-limb 累加与 24-limb 方差；每个比较 lane 最大单个整数银行为48个 radix-2**30 int64 limb，分块限制 token 工作项及每个 lane 银行，无 FP64 设备计算、无 K×K 张量。紧凑恢复值覆盖旧联合梯度的一阶数值；原 live 图保留混合高阶导数和 checkpoint/RNG。真实 MLP CA 的学习型均值/std 权重联合梯度恢复，实际 FP32 与 CPU BF16 autocast、有效 mask 及无效 padding 保持；不修改正式数学、参数布局、数据、权重或配置。

- `rgformer/_fp32_words.py`：共享实际存储整数总体矩；新增有限 FP32 字解包、符号优先的整数根式比较、真实联合 VJP 中点判定与完整有限/Inf 字域 bracket 搜索。原 EC-197 前向标准差复用同一矩构造，保留原比较和舍入逻辑。
- `rgformer/components.py`：仅在两路上游均存在并符合有限异常候选时，从有效原始 token 重算每行矩，分块恢复被选联合梯度并在原 live VJP 的出口紧凑写回；保留独立分支、普通常值、原 mask 和混合高阶图。
- `tests/geometry_convolution.py`：新增独立 host 任意精度整数参考及真实 MLP CA 学习门控测试，覆盖原反例、负向、signed zero、midpoint、无理方向、宽指数高精度抵消、非连续布局、真实 count、异常 seed、真实非有限、CPU BF16 与 checkpoint/RNG、高阶图。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项与前轮34项直接相关功能回归同次全部通过（36项，22.112秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

实际同次执行的定向回归入口：

- `tests.geometry_convolution.TestComponents.test_pooling_joint_moment_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_joint_moment_vjp_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_exact_upper_and_tiny_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_finite_upper_std_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_wide_centered_gradient_recovery`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_wide_centered_gradient_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`
- `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`
- `tests.geometry_convolution.TestComponents.test_channel_attention_retains_cancelling_mean_in_learned_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_vjp_grouped_extreme_scales_and_padding`
- `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_std_near_mean_gradient_checkpoint`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_eca_pooling_vjp_real_gate`
- `tests.geometry_convolution.TestComponents.test_scaled_masked_token_statistics_and_gradients`
- `tests.geometry_convolution.TestComponents.test_ca_nonfinite_padding_cannot_contaminate_gate_gradient`
- `tests.geometry_convolution.TestComponents.test_ca_identity_padding_and_zero_variance`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.incremental_decoder.TestDecoderMath.test_d4_history_and_odd_position`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection`
- `tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`

测试解释器启动出现与 RGFormer 无关的电子表格 runtime warmup 警告，未影响 unittest 执行及退出码。未重跑全量 test_core、完整训练 CLI 或目标 GPU。

### 边界与后续

适用边界：仅保证已选有限存储 token、两路有限非零存储上游、实际有效 count>1 的联合一阶 VJP 按真实总体方差一次 nearest-even 舍入；原未选普通 lane、独立 mean-only/std-only 分支、真实非有限因子、高阶 live 图的极端数值、上游已丢失的位和后续 BF16/FTZ 消费不在恢复承诺内。新增 row/lane 候选、非零索引同步、整数平方/进位与多次中点比较可能增加设备资源代价；65536仅限制单次 token 工作块及每个48-limb 比较银行，不是全部索引、完整结果 clone、并存整数银行或全局峰值上限。目标 Windows/CUDA BF16、FTZ、实际默认容量资源/吞吐、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、真实 TensorBoard、第三方 PLY 及全部历史有效待验集中验收。

后续施工边界：EC-197 记载的联合 VJP 缺陷本轮已整改。独立 std-only 的 EC-196 尾数/norm 路径和未选普通联合 lane 尚不承诺全域正确舍入；后续按正式规范继续定位可复现的真实生产缺陷，不把本轮扩大为第二个 EC。

---

## EC-197 · 共享 FP32 总体标准差池化上端量程与次正规中点精确舍入

**状态：** 本轮生产源码整改完成，目标环境与真实数据待统一验收。输入 v4.1.196 / Git `e6aadd205f84ca225341da56943fd513d535f81b`；输入 ZIP SHA256 `b5fa6a93d535ef618dd4bd79a7131503e470b085c5efc114f1b729d5ef1e7f9e`。

### 缺陷与生产实现

依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-197 修复共享总体标准差前向在 FP32 上端量程和次正规中点处的多重舍入缺陷。原 8 个正负交替最大有限 FP32 token 的总体标准差错误返回 Inf；真实 6.5 个最小次正规单位的标准差可能错误舍入为 7 单位。保持普通缩放 vector_norm、均值池化和 EC-196 解析反向及其近均值恢复。对上端 binade、非有限结果及微小标准差候选，从有效原始存储 FP32 token 分块累计精确带符号和 S、平方和 Q，以最小次正规单位计算 4*(n*Q-S*S)，n 为实际有效 int64 count；用 radix-2**30 int64 limb 对相邻正 FP32 字的平方中点作精确比较，按 nearest-even 直接返回位模式。先验证原估计附近的搜索区间，必要时回退完整有限正 FP32 字域搜索；不采用结果裁剪、FP64 设备运算或 K×K 张量。真实非有限 token 保留 native 结果，有限单 token、常值行、正负零和全空 padding 保持原语义；仅在零 norm 候选内分块比较存储 token 位，普通 CA 路径不构造全 token-bank 位掩码。保留 checkpoint、RNG、普通与混合高阶导数图、参数布局、训练目标、数据、权重及正式配置；高阶重算不重复标准差值的整数修复。实际最大有限端点恢复为 3.4028234663852886e38，次正规精确中点 6.5 单位恢复为偶数 6 单位，真实 MLP CA 门控与输入/权重梯度有限。

- `rgformer/_fp32_words.py`：增加有限非负 limb 乘积、平方中点精确比较、已选标准差正确舍入；位宽覆盖有限 FP32 与合法 int64 有效计数，非有限输入在调用前排除。
- `rgformer/components.py`：在原 native 标准差之后修复范围候选；逐行真实计数，分块矩累加、真常值识别、非有限保留。高阶反向重算保留原图并跳过前向整数值修复。
- `tests/geometry_convolution.py`：两项功能专项分别检验独立 Fraction 中点参考、最大端点/次正规中点、分组非连续/变长 padding/真非有限/分片、全域搜索回退及真实 MLP CA 学习门与 checkpoint。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项及前轮32项直接相关功能回归同次全部通过（34项，15.662秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

直接相关回归入口（实际同次运行）：

- `tests.geometry_convolution.TestComponents.test_pooling_std_exact_upper_and_tiny_rounding`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_finite_upper_std_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_std_wide_centered_gradient_recovery`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_wide_centered_gradient_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`
- `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`
- `tests.geometry_convolution.TestComponents.test_channel_attention_retains_cancelling_mean_in_learned_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_vjp_grouped_extreme_scales_and_padding`
- `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_std_near_mean_gradient_checkpoint`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_eca_pooling_vjp_real_gate`
- `tests.geometry_convolution.TestComponents.test_scaled_masked_token_statistics_and_gradients`
- `tests.geometry_convolution.TestComponents.test_ca_nonfinite_padding_cannot_contaminate_gate_gradient`
- `tests.geometry_convolution.TestComponents.test_ca_identity_padding_and_zero_variance`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.incremental_decoder.TestDecoderMath.test_d4_history_and_odd_position`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection`
- `tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`

测试解释器启动出现与 RGFormer 无关的电子表格 runtime warmup 警告，未影响测试执行及退出码。未重跑全量 test_core、完整训练 CLI 或目标 GPU。

### 边界与后续

适用边界：仅对已选有限存储 token 的总体标准差前向保证精确 nearest-even 舍入，以真实有效 count 为分母；原未选普通行、EC-196 的 norm/尾数 VJP 及高阶方向、极端真实 count 的旧 FP32 反向计数、上游 FTZ/投影丢失和 BF16 后续消费不在该承诺内。13/21-limb 分块矩、24-limb 方差分子与26-limb比较空间、候选索引及额外整数平方/中点搜索开销须在目标 GPU 正式容量实测；65536约束工作块而非全局内存。目标 Windows/CUDA BF16、FTZ、实际默认容量资源/吞吐、真实工业学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard、第三方 PLY 及全部历史有效待验集中验收。

后续明确生产问题（本轮不混入第二个 EC）：共享 mean/std 合并 VJP 仍先分别舍入。基线实测 x=[-1,1]、两项上游均为 FP32 最小次正规 2**-149，正确联合梯度为 [0,2**-149]，旧合并路径返回 [0,0]。EC-197 仅修复标准差前向，保留该问题供下一次实际施工复现和整改。

---

## EC-196 · 共享 FP32 标准差池化近均值中心残差与宽指数反向恢复

**状态：** 正式生产源码整改完成，目标设备与真实数据待统一验收。输入 v4.1.195 / Git `ac54fc350287a774324499fe65caabff6076448d`；输入 ZIP SHA256 `7033a79964822fc8e22a4f1805e3842734a72f280836610cffd526aec3080f03`。

### 缺陷与生产实现

依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-196 修复 EC-195 后共享总体标准差 VJP 的真实缺陷：工作单位转换、舍入中心以及归一化方向可能先将有效近均值残差归零，后续有限上游再大也无法恢复。保留原 FP32 mean/std 前向、近常值 Sterbenz 平移、原解析普通 VJP、mask 和零方差约定。仅对有效、非恒定、有限范数和有限非零上游的近均值 lane，从原始存储 FP32 token 以21个 radix-2**30 int64 limb、2**-298 单位分块累计一次每行的 -sum(x_j)，再独立加入 count*x_i，得到精确整数中心分子 N_i。将 N_i 的有符号 FP32 尾数与整数指数分离，和实际存储 upstream、count、sqrt(count)、scaled length、scale 的正常尾数相乘相除，合并指数并最终分两步正常量程 ldexp，避免中间方向下溢或乘除溢出。保留原 live 解析高阶图，修复只替换选中的一阶梯度数值，不新增 FP64 设备运算、参数、配置、持久状态或模型数学。原四键 [2**100,2**-100,-2**100,0] 在上游 2**100 下两个错误零梯度恢复为约 +2.0917835e-31 与 -6.9726111e-32；独立 Decimal 参考分别为 +2.0917833e-31 与 -6.9726111e-32。真实双通道 MLP CA 学习门控、FP32/CPU BF16、输入/权重梯度、非重入 checkpoint、RNG、分组/非连续及无效 padding 专项均通过。

- `rgformer/_fp32_words.py`：新增精确有符号 radix 整数到正常 FP32 尾数及独立指数的转换，不先将宽量程分子写为可能溢出/归零的 FP32 数值。
- `rgformer/components.py`：共享标准差反向增加近均值候选、一次行共享整数和、分块 lane 中心分子、存储位尾数/指数运算及紧凑值写回；复用一般化的 `_SelectedGradientValues`，原 Softmax 用法保持。仅额外保存行尺度，原前向不变。
- `tests/geometry_convolution.py`：两项实际专项以独立 Decimal 参考检验宽指数、次正规、真零、恒定行、真实非有限、mask、非连续分组、超宽分片及真实 MLP CA 参数/输入梯度和 checkpoint/RNG。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与前轮30项直接相关功能回归同次全部通过（32项，21.400秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

直接相关回归入口（实际同次运行）：

- `tests.geometry_convolution.TestComponents.test_pooling_std_wide_centered_gradient_recovery`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_wide_centered_gradient_reaches_real_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`
- `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`
- `tests.geometry_convolution.TestComponents.test_channel_attention_retains_cancelling_mean_in_learned_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_vjp_grouped_extreme_scales_and_padding`
- `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_std_near_mean_gradient_checkpoint`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_eca_pooling_vjp_real_gate`
- `tests.geometry_convolution.TestComponents.test_scaled_masked_token_statistics_and_gradients`
- `tests.geometry_convolution.TestComponents.test_ca_nonfinite_padding_cannot_contaminate_gate_gradient`
- `tests.geometry_convolution.TestComponents.test_ca_identity_padding_and_zero_variance`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.incremental_decoder.TestDecoderMath.test_d4_history_and_odd_position`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection`
- `tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`

测试解释器启动时出现与 RGFormer 无关的电子表格 runtime warmup 警告；unittest 正常执行并返回0。未运行全量 test_core、完整训练 CLI 或目标 GPU。

### 边界与累计待验

适用边界：中心整数分子对实际存储 FP32 token 和 count 精确，之后的尾数乘除、sqrt(count) 和原 norm 仍为 FP32，不声明总体标准差或 VJP 全域正确舍入；原未选普通 lane、mean/std 合并梯度舍入、真实 count 转 FP32 之前的精度、前序 FTZ/投影丢失及后续 BF16 消费不在恢复承诺内。保留原 live 高阶导数图，不保证极端近均值方向的高阶数值准确或整网 forward AD。65536仅限制单次整数 term/lane 工作块，完整近均值 mask、行索引、紧凑值及结果 clone 另计；额外候选判断、nonzero 同步、21-limb 工作区及实机吞吐须测量，不承诺加速。Windows/CUDA BF16、FTZ、真实默认容量资源、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard、第三方 PLY 以及全部历史有效待验继续集中验收。

## EC-195 · 共享 FP32 均值池化宽指数残差与精确商恢复

**状态：** 正式生产源码整改完成，目标设备与真实数据待统一验收。输入 v4.1.194 / Git `520c7ef28fe0739ad6f91a60a55434125698a7ab`；输入 ZIP SHA256 `8b292ffa2eb27a5e85887d1e585f3fc8b42852a2b8c9b5c23efd956906a11dca`。

### 缺陷与生产实现

依据 DESIGN §3.2、§3.3（Channel Attention）、§4.1 / §8.3，本轮修复共享 FP32 均值池化的生产缺陷：原缩放工作单位可能在求和前吞掉小特征，原双字修复对宽指数行回退，最终除法与缩回还可能发生二次舍入。保留普通缩放均值、四角 opposite-pair 顺序、实际有效 count 及原解析均值 VJP；对强抵消、微小最终结果（含非零存储因子误归零）、上端 binade 和非有限中间归约候选，从原始存储 FP32 token 而非已缩放 token 重新累计带符号整数。使用13个 radix-2**30 int64 limb、2**-174 单位分块累加，按存储 count 的整数 significand 长除，通过 guard/sticky 一次 nearest-even FP32 舍入，保留正负次正规和有符号零；真实非有限输入保持原结果、结构零不进入微小恢复。共享 masked_mean、masked_mean_std 的均值输出、GC 可选无权均值及四角均值；std 的工作单位中心均值亦沿用修复后的共享均值，但不声称 std 本身全域精确。原四键 [2**100,2**-100,-2**100,0] 的均值由0恢复为2**-102；五个最大有限 FP32 同号值的均值恢复为该端点。真实 ECA/MLP CA 门控、双组 GC 输出与输入/权重梯度、CPU BF16 autocast 和 checkpoint 通过。不新增 FP64 设备计算、参数、配置、持久状态或修改正式数学、数据、权重契约。

- `rgformer/_fp32_words.py`：增加存储 FP32 加项的精确累加与整数 count 商舍入。累加器可容纳合法 int64 轴长度的有限 FP32 项总和，13 个 limb，25 个低位在最小次正规单位以下；除数为24-bit significand，逐 limb 长除的被除数小于2**54。最终余数仅作为 sticky，不先把总和舍入到 FP32。
- `rgformer/components.py`：共享均值保留普通路径和 D4 opposite-pair 顺序；对有限候选从未缩放的原始 token 流式恢复，mask 与静态 count 保持，解析 VJP 不随修复选择变化。`masked_mean_std` 的均值输出从原始 token 恢复，std 内部仍在原有工作单位与中心方向中计算。
- `tests/geometry_convolution.py`：新增两个真实功能专项，使用独立 Fraction nearest-even 位模式，涵盖宽指数、正常/次正规中点、sticky、有符号零、最大有限端点、非连续分组、奇数 count、无效 mask、真正非有限、跨块、D4 及混合导数。更新 EC-86 原宽指数回退预期。真实 ECA/MLP CA 权重及双组 GC 输入/输出权重梯度在 FP32/CPU BF16 与 checkpoint 下通过。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与28项直接相关 CPU 功能回归同次全部通过（30项，14.891秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

实际专项及直接相关回归：

- `tests.geometry_convolution.TestComponents.test_pooling_exact_stored_mean_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_wide_span_mean_reaches_real_ca_and_gc`
- `tests.geometry_convolution.TestComponents.test_pooling_preserves_signed_mean_and_std_center`
- `tests.geometry_convolution.TestComponents.test_channel_attention_retains_cancelling_mean_in_learned_gate`
- `tests.geometry_convolution.TestComponents.test_pooling_vjp_grouped_extreme_scales_and_padding`
- `tests.geometry_convolution.TestComponents.test_pooling_std_retains_near_mean_mixed_sign_token`
- `tests.geometry_convolution.TestComponents.test_mlp_ca_std_near_mean_gradient_checkpoint`
- `tests.geometry_convolution.TestComponents.test_pooling_gc_mean_layout_and_higher_order`
- `tests.geometry_convolution.TestComponents.test_eca_pooling_vjp_real_gate`
- `tests.geometry_convolution.TestComponents.test_scaled_masked_token_statistics_and_gradients`
- `tests.geometry_convolution.TestComponents.test_ca_nonfinite_padding_cannot_contaminate_gate_gradient`
- `tests.geometry_convolution.TestComponents.test_ca_identity_padding_and_zero_variance`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.incremental_decoder.TestDecoderMath.test_d4_history_and_odd_position`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_mean_finite_and_d4_consistent`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_signed_mean_reaches_real_history_projection`
- `tests.incremental_decoder.TestDecoderMath.test_four_corner_mean_vjp_and_no_grad`
- `tests.incremental_decoder.TestDecoderMath.test_history_corner_pool_real_geometry_gradient`
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients`
- `tests.incremental_decoder.TestIncrementalIntegration.test_checkpoint_equivalence`
- `tests.incremental_decoder.TestIncrementalIntegration.test_cpu_bf16`
- `tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.observation_encoder.TestObservationHierarchy.test_cpu_bf16`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.dual_memory.TestDualMemoryIntegration.test_cpu_bf16`

一次初始新增测试发现五个最大有限 FP32 同号值的原普通均值少1 ULP，已将上端 binade 纳入同一精确商恢复。最终上述30项全部通过。无实机学习、目标 GPU 性能或全量测试结论。

### 适用边界与累计待验

只对选中的有限存储 FP32 均值（原存储 count>=1）保证一次 nearest-even 舍入；普通未选行、原 count 转 FP32 之前的精度、上游投影/设备 FTZ 已丢失的位、后续 BF16 消费及总体标准差的极端中心方向/高阶数值不属于全域恢复承诺。每次整数累加工作块至多65536项，超宽行按项分片并带符号进位；候选索引、原始张量、结果及每行13-limb长除等资源另计。正常路径新增存储位掩码、候选判断与同步，实际目标资源及吞吐须实测。保留目标 Windows/CUDA BF16、FTZ、实际默认容量资源、真实数据学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard/第三方 PLY 与全部历史有效待验。

---

# 历史施工证据 · v4.1.194 / EC-194

## EC-194 · GC ε 权重归一化有限范围异常行的精确商 VJP 恢复

**状态：** 本轮正式生产源码整改完成，目标设备及真实数据待统一验收。输入 v4.1.193 / Git `4c58f21e283f3576097979b56fd08ee7bdfaf4b6`；输入 ZIP SHA256 `3c132f60f5bf8785fdcb760ea07222e75dcb41f5ed1dac3aa4f8b890d9e8b17d`。

### 缺陷与生产实现

依据 DESIGN §3.2 / §8.3，本轮修复 GC ε 权重归一化在有限大幅值上游下，原小 D 合并分子、有限宽中心差、宽残差及中间非有限归约路径丢失真实梯度的缺陷。保留原 native 前向 D=EPS+sum(w)、p=w/D，普通路径及 EC-192/193 原候选；当有限非负权重、有效有限上游、正有限存储 D 的行触发原 wide、wide_delta、wide_residual，或 estimate/dot/任一有效梯度非有限时，将该行全部有效 lane（含合法零权重）纳入既有精确商恢复。使用实际存储 FP32 因子的 N_i=g_i*sum(w_j)-sum(w_j*g_j)+EPS*g_i，以原存储 D 平方一次 nearest-even 舍入；不生成 K×K 张量，不引入 FP64 设备运算、参数或持久状态。保留原 live 解析图以支持混合高阶导数，原 mask、组共享、checkpoint、正式配置、训练目标、权重及数据契约不变。实际四键 w=[.125]*4、g=[0,2**126,2**60,-2**126] 的目标 lane 从0恢复为−5.764584158412145e17；其他有效 lane 亦按 Fraction 参考逐位核对。真实双组 GC 的学习型边权梯度通过独立参考验证。

- `rgformer/convolution.py`：有限输入条件独立于原近根/all-tiny 条件；补充范围行选择，整行复用原21-limb精确点积、10-limb权重质量及15-bit长除商舍入。原宽差半尺度及小 D 合并分子仍提供 live 解析图。非有限输入/非有限分母不进入整数恢复。
- 原小 D 反例：实际 D=0.5000010132789612，旧目标梯度0，精确 FP32 参考与新结果均为−5.764584158412145e17；同一行微弱上游的梯度由2.305838336289276e18修正为1.7293799204480614e18。将上游正负大项换为 FP32 最大有限值时，真实溢出 lane 保持正负 Inf，但其他有限 lane 仍恢复。
- `tests/geometry_convolution.py`：两项新增功能专项以独立 Fraction 构造实际存储分子/分母；覆盖小 D 宽范围、宽中心差与残差、非有限中心估计、合法零权重、极大 D/次正规结果、正负、非连续组、分片、无效 NaN、真实非有限、原混合上游导数，以及实际双组 GC 归一化 VJP、学习型边权参数梯度、CPU BF16 与非重入 checkpoint。原设计数学及正式模型配置不变；不以合成极端数值代表实际数据发生率或学习收益。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与前轮65项相关功能回归同次全部通过（67项，24.661秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

执行 `python -m unittest -v` 加以下测试名（OMP/MKL/OpenBLAS 线程数均为1）：

- `tests.geometry_convolution.TestComponents.test_gc_finite_range_quotient_exact_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_finite_range_quotient_real_grouped_edge_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_exact_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_real_grouped_edge_vjp`
- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`
- `tests.observation_encoder.TestGeometryEMA.test_two_branch_tiny_fusion_keeps_actual_feature`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_all_tiny_retains_geometry_gradient`
- `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_finite_range_reaches_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_gc_selected_quotient_exact_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_wide_span_quotient_reaches_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_epsilon_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_weak_outlier_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_wide_residual_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_hessian_and_invalid_rows`
- `tests.geometry_convolution.TestConvolutions.test_gc_cancelling_neighbor_vjp_reaches_learned_weight`
- `tests.geometry_convolution.TestConvolutions.test_gc_equal_messages_retain_epsilon_weight_gradient`

### 适用边界与累计待验

只对已选有限范围行及既有已选近根/all-tiny lane 保证存储因子分子除以存储 D 平方的一次 FP32 舍入。未选路径、真实未舍入分母、非有限 D、上游已丢失信息、设备 FTZ 不属于恢复承诺；真实不可表示梯度保留有符号 Inf。原 wide/live 解析图保持高阶求导能力，但极端范围行或非有限中间归约的高阶值并不保证有限或正确舍入，不承诺整网 forward AD。选中整行增加整数归约、长除及候选存储，65536 只约束单次乘积工作块，不限制总候选索引、clone 或全局 allocator 峰值。目标 Windows/CUDA BF16、FTZ、实际资源/吞吐、真实工业学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard/第三方 PLY 和全部历史有效待验继续集中验收。

---

# 历史施工证据 · v4.1.193 / EC-193

## EC-193 · GC ε 权重归一化全微小乘积反向的一次精确舍入

**状态：** 本轮正式生产源码整改完成，目标设备及真实数据待统一验收。输入 v4.1.192 / Git `424ead1cd3958c8000b8127349600c596975025f`；输入 ZIP SHA256 `0960c98b5bd014740becfde28fd541f181b49aa9c844603ccd4228a4b91c31d1`。

### 缺陷与修复

依据 DESIGN §3.2 / §8.3，本轮修复 GC 含 ε 权重归一化的全微小乘积反向在缩放、乘积和归约多次舍入中丢失可表示梯度的缺陷。原 native 前向 D=EPS+sum(w)、p=w/D、宽差路径及 EC-192 近根候选保持。当原中心化加权乘积绝对值最大值小于 FP32 tiny、存储非零有效上游存在，并有真实非零权重竞争或极小上游/EPS 公共项风险时，对有限非负权重行的全部有效 lane（含合法零权重）复用 EC-192 的精确分子 N_i=g_i*sum(w_j)-sum(w_j*g_j)+EPS*g_i 与原存储 FP32 D 平方的一次 nearest-even 商舍入。覆盖 D<1 放大路径、D>=1 未放大路径和单键微小 EPS 导数；结构零和无竞争且无微小风险的普通常值行不选中。存储 FP32 位比较识别次正规上游与有符号零，并用于相同上游的商复用。保留原 live 解析 VJP 的高阶求导图、mask、组共享、原归约与 checkpoint；不新增 FP64 设备运算、K×K 张量、参数、持久状态或配置。原四键例 w=[.125,2**-129,2**-129,2**-129]，g=[0,1,2**-25,-1]，基线目标 lane 为0，修复后为−2*2**-149（精确 FP32 位）。真实双组 GC 的实际权重归一化 VJP 通过独立有理数位模式核对，包含 FP32/CPU BF16、非重入 checkpoint 和无效边隔离。不改变正式模型数学、参数布局、训练目标、权重文件或数据契约。

- `rgformer/convolution.py`：在原近根选择之外，增加全微小乘积行的精确恢复；所有有效 lane 使用同一存储权重质量与存储加权上游的精确累加。原放大路径作为 live 导数图保留，不把整数修复当作新的解析函数。
- `tests/geometry_convolution.py`：新增两项真实功能测试，覆盖非零次正规竞争、正负零、合法零权重、单键 EPS、宽指数抵消、分块、非连续组、无效边、真非有限、原 live 混合导数及真实 GC FP32/CPU BF16/非重入 checkpoint。
- 独立参考采用 Fraction 构造精确存储分子和存储分母平方，逐位核对 FP32 nearest-even；不以已舍入的原权重概率作为分子参考。
- 原四键反例修复前输出为0，修复后精确为负两个最小 FP32 次正规单位；此为 CPU 合成数值证据，不外推为工业数据上的学习提升。

### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项及前轮63项定向功能回归全部通过（65项，29.674秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。

执行 `python -m unittest -v` 加以下测试名（OMP/MKL/OpenBLAS 线程数均为 1）：

- `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_exact_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_all_tiny_quotient_real_grouped_edge_vjp`
- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`
- `tests.observation_encoder.TestGeometryEMA.test_two_branch_tiny_fusion_keeps_actual_feature`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_all_tiny_retains_geometry_gradient`
- `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_finite_range_reaches_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_gc_selected_quotient_exact_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_wide_span_quotient_reaches_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_epsilon_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_weak_outlier_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_wide_residual_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_hessian_and_invalid_rows`
- `tests.geometry_convolution.TestConvolutions.test_gc_cancelling_neighbor_vjp_reaches_learned_weight`
- `tests.geometry_convolution.TestConvolutions.test_gc_equal_messages_retain_epsilon_weight_gradient`

### 尚待验收及边界

仅对选中有限 all-tiny lane 与 EC-192 原近根 lane 保证以存储 D 为分母的精确分子一次 FP32 舍入，不保证未选普通/宽差路径、真实未舍入分母、设备前序 FTZ 或 BF16 投影后续消费。原缩放 live 图保留高阶导数；极端主导 lane 的混合高阶仍有 FP32 近抵消误差，不承诺全域高阶精确舍入或整网 forward AD。新增位掩码和候选整行/全部有效 lane 的精确恢复可能增加资源代价，65536仅约束单次乘积工作块；真实候选比例、整数长除、同步和实际 allocator/吞吐须实测。目标 Windows/CUDA BF16、FTZ、真实默认容量、正常 EOS/P5、整网真实工业学习、完整 test_core/CLI 与全部历史有效待验继续集中验收。

---

# 历史施工证据 · v4.1.192 / EC-192

## EC-192 · GC ε 权重归一化近根宽指数残差与最终商的一次精确舍入

**状态：** 正式生产源码本轮整改完成，目标设备与真实数据待统一验收。输入 v4.1.191 / Git `73a70b6e1d97a7d9f5d1c146bb1a0e039e61bf11`；输入 ZIP SHA256 `c780a609264ec456b71e4e7851fd2895107ea752f8cf47a8fa3e486134e2f10c`。自主选定原 GC 近根 VJP 的实际缺陷，未改变正式数学与模型结构。

### 生产缺陷与修复

依据 DESIGN §3.2 / §8.3，EC-192 修复 GC 含 ε 权重归一化原近根补偿在宽指数跨度时拒绝恢复、以及共享指数尾量和两次浮点除法的舍入缺陷。保留原 native 前向 D=EPS+sum(w) 与 p=w/D、普通/宽差/微小放大分支及原近根候选，仅对已选有限非负权重行的 lane，以21个 radix-2**30 int64 limb 在 2**-298 单位内累计实际存储 w*g，另保留 2**-149 单位十个 limb 的未舍入权重质量；共享每行的两个累加器及首个相同上游的商，构造精确分子 N_i=g_i*sum(w_j)-sum(w_j*g_j)+EPS*g_i。EPS 按原 host 存储标量精确拆成 FP32 字（当前两字）。保持原存储 FP32 分母 D：解包 24-bit significand，对其平方作 radix-2**15 整数长除，余数进入 sticky，直接 nearest-even 舍入 N_i/D**2，保留负零、次正规及真实溢出。无 FP64 设备运算、无 K×K 张量、无新增参数或持久状态；保留原解析 live VJP 的混合高阶导数、有效 mask、组共享、FP32/CPU BF16、checkpoint 与 RNG 行为。乘积工作块上限仍为65536项，候选索引、完整输出 clone、整数长除及总内存另计。实际四键 w=.5，g=[0,1,2**-100,-1]，目标 lane 由0恢复为约−9.8607519113e-32；真实双组 GC 独立学习型边权梯度得到正确非零符号和幅值。不修改网络参数布局、正式配置、训练目标、权重或数据契约。

- 原 `rgformer/convolution.py` 的 `_gc_pairwise_vjp` 先形成差的高低字、使用共同指数并在跨度超限时直接回退；真实四键 w=[.5,.5,.5,.5]，g=[0,1,2**-100,-1] 的 lane 0 实测为0，精确分子除以存储 D 平方的 Fraction 参考约−9.860751911314567e-32；新实现为−9.860751911307841e-32（正确 FP32 位模式）。
- 每个已选行只累计一次 weighted-upstream 和 weight mass。相同首个上游复用对应商，其他已选 lane 复制该行累加器后补质量乘积及 EPS 项，不生成 K×K 配对矩阵。当前 EPS 恰由两个已存储 FP32 字精确表示；不声称此前的 EPS 分解本身有误。
- `rgformer/_fp32_words.py` 复用有符号 radix magnitude 规范化，增加 `_round_fp32_radix_divide_square`；分母的平方在 int64 中不足48位。15-bit 长除的中间值严格小于2**63；保留末余数 sticky，覆盖正负中点、最低正规边界、普通中点和最高量程中点。每个商至多21个30-bit limb、42次整数 div，实际 GPU 代价待测。原共享整数求和及 Softmax 最终乘积舍入行为不变。
- `rgformer/components.py` 共享质量乘积内核仅更新适用范围说明，原 Softmax 路径代码不改。
- 两个新增专项包括独立 Fraction 任意有理数位模式参考、180组精确中点及其整数邻居的直接除法算例、实际 GC 归一化正负/结构零/真实非有限/次正规/非连续/分块/原分母/混合高阶、CPU BF16、非重入 checkpoint，以及真实双组 GC 学习边权和无效边隔离。这里的合成例只验证数值功能，不代表生产分布或学习质量。

### 实际功能测试

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与原61项直接相关定向功能测试同次全部通过（63项，23.930秒，0失败/错误/跳过，退出码0），CUDA 不可用。 OMP_NUM_THREADS=1、MKL_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1；宿主无关 spreadsheet warmup 与 Torch JIT 弃用提示不影响本次 unittest，实际退出0。以下为本轮同次运行入口：

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`
- `tests.observation_encoder.TestGeometryEMA.test_two_branch_tiny_fusion_keeps_actual_feature`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_all_tiny_retains_geometry_gradient`
- `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_finite_range_reaches_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_gc_selected_quotient_exact_wide_span_and_rounding`
- `tests.geometry_convolution.TestComponents.test_gc_wide_span_quotient_reaches_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_epsilon_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_weak_outlier_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_wide_residual_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_normalization_hessian_and_invalid_rows`
- `tests.geometry_convolution.TestConvolutions.test_gc_cancelling_neighbor_vjp_reaches_learned_weight`
- `tests.geometry_convolution.TestConvolutions.test_gc_equal_messages_retain_epsilon_weight_gradient`

### 边界

仅保证已选有限近根 lane 的精确存储分子除以原存储 FP32 D 的平方后一次 FP32 舍入；不声称使用未舍入的真实分母，也不扩大候选到原 all-tiny/放大、宽差、未选普通路径；不恢复前序投影或设备 FTZ 已丢失的位。混合高阶仍沿原 live 解析图，不承诺全域高阶精确舍入或整网 forward AD。目标 Windows/CUDA BF16、FTZ、int64 除法后端、真实默认容量资源/吞吐、整网工业学习、正常 EOS/P5、完整 test_core/CLI 及全部历史有效待验仍集中验收。

---

## 历史施工证据

## EC-191 · 共享 FP32 Softmax 有限宽差与概率质量的成对 VJP 精确恢复

**状态：** 本轮正式生产代码整改完成，目标环境统一待验。输入 v4.1.190 / Git `99863163486731a061d30b28a660303a7c7272e8`；输入 ZIP SHA256 `117b27140e3a0ecf3710f495a9b8d21c3414af6182280e8e4275d760ba64b707`。自主选定已复现的共享 Softmax 范围异常竞争梯度缺陷，不改变技术设计。

### 生产缺陷与修复

依据 DESIGN §3.2–3.5 / §8.3，EC-191 修复共享 FP32 Softmax 在有限上游中心差或最终残差溢出、以及加权中心点积非有限时，分布式乘减舍入丢失有效竞争梯度或返回假 Inf/NaN 的缺陷。保留 native 概率、原中心选择、普通/近均值/全微小候选及真实非有限语义；仅对非全微小的范围异常行，按实际存储概率选择非零概率 lane，中心点积非有限时兼顾零概率 lane。由于存储概率的精确总和未必为1，范围异常采用原点无关的成对等价式 `p_i*(g_i*sum_j(p_j)-sum_j(p_j*g_j))`，防止大公共偏移与微小概率质量误差产生假梯度。复用21-limb、2**-298 单位精确点积，每行另累计一次未舍入概率质量（2**-149 单位、有效8-limb），选中 lane 用整数 significand 乘移及23-limb 最终概率乘积，一次 nearest-even 舍入。保持65536项乘积工作块、非末轴与分片、真实非有限因子拒绝补偿、原 live 解析图和分布式宽差路径，不修改模型参数、配置、训练目标、数据或权重契约。实际三键 p=[1/2,1/4,1/4] 梯度从0恢复为2**98；实际 CGC 普通特征与有限大上游下，几何偏置/参考坐标梯度由0恢复为反号的±3*2**96。真实非均匀有限因子中心点积溢出算例由全 Inf 恢复为有限结果；相等强概率、反号上游、微弱第三键的严格零梯度继续保持。

- 三键实际 logits `[ln2,0,0]`、存储概率 `[1/2,1/4,1/4]`，上游 `[2**127,-2**127,float32(2**127/3)]`。原中心差溢出，第三键梯度为0；精确成对值与修复结果均为 `2**98`（3.1691265005705735e29）。反号对称。
- 实际 CGC：单组四键、普通特征 `[0,1,-1,float32(2/7)]`、实际连续坐标基向量、已学习几何偏置、query 0 存储 p=`[1/8,1/2,1/4,1/8]`，有限上游 `2**127`。原几何 z 偏置及对应参考 z 梯度均0；修复分别 `+3*2**96`、`-3*2**96`（±2.37684487542793e29），其他实际参数与输入梯度有限；反号、分块1/3、非重入 checkpoint 保持。
- 有限非均匀存储概率和反号 FP32.max 上游的原分布式中心点积出现 Inf，原 VJP 全 Inf。修复采用成对残差，恢复全部有限值；由 Fraction 计算实际存储概率的精确成对参考逐位核对。含零概率键。
- 第一次相关回归暴露仅将范围中心化表达式精确化会给 `[FP32.max,-FP32.max,0]`、两强概率相等且第三概率非零的行制造假梯度（744921497600.0）；原参考为严格0。最终范围修复单独采用概率质量成对公式，严格零梯度与反号强键通过；未放宽或删除既有测试。
- 生产 `rgformer/components.py`：复用 `_ExactSoftmaxResidual`、`_product_row_digits`、`_round_scaled_fp32_radix`；新增 `_accumulate_probability_mass_product`，按 native 概率位模式（包含存储次正规）累加质量。每个范围行点积和质量分别只计算一次；所有候选 lane 不逐键重算整行点积。有效质量8个 radix-2**30 limb、21个 residual limb，最终23个 limb。保持分片、原 analytic VJP/JVP 透传和真实非有限传播。普通/近均值/全微小候选仍走既有中心化公式。
- 新增两个功能专项：存储 FP32 的 Fraction 独立位模式、正负范围、非末轴和非连续、跨块、零概率及真实非有限、原 analytic 混合梯度、CPU BF16 autocast 和实际 CGC 参数/参考梯度、checkpoint。

### 实际功能测试

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终55项定向功能回归同次通过（22.269秒，0失败/错误/跳过，退出码0），CUDA 不可用。 初次55项回归中原 `test_fp32_softmax_centered_vjp_and_native_forward` 的4个子例暴露概率质量假梯度；完成成对公式整改后全部通过。环境启动时无关 spreadsheet warmup 警告未影响测试。OMP_NUM_THREADS=1、MKL_NUM_THREADS=1。实际入口：

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`
- `tests.observation_encoder.TestGeometryEMA.test_two_branch_tiny_fusion_keeps_actual_feature`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_all_tiny_retains_geometry_gradient`
- `tests.geometry_convolution.TestComponents.test_softmax_finite_range_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_finite_range_reaches_bias_and_reference`

### 边界

本轮仅声明选中范围行的一阶存储成对 VJP 一次 FP32 舍入；原普通、近均值、全微小路径继续使用既有中心化约定，未重新定义 native 概率或其解析 Jacobian。不承诺此前投影或设备 FTZ 已丢失信息、未选路径的全域正确舍入；原 live 图保留混合高阶求导能力，但极端范围（特别是原中心点积 Inf）的全部高阶数值与整网 forward AD 不作保证。目标 Windows/CUDA BF16、真实资源/学习、正常 EOS/P5、完整 test_core/CLI 与历史有效待验继续统一验收。

---

本文件记录现行施工证据及关键历史实测。EC-189 及更早记录保留；历史策略以各轮当时实现为准。

## EC-190 · 共享 FP32 Softmax 全微小竞争梯度的一次精确舍入

**状态：** 正式生产代码整改完成。输入 v4.1.189 / Git `0d27f8365d55efa8c601048e94d6c8e8b8adbc7e`；输入 ZIP SHA256 `3b8f230e834f4362958858133a9e564178ffdeb5f706acc57eff14c52de1629b`。自主选择已在生产 Softmax 与真实 CGC 中复现的缺陷，保持正式设计。

### 生产缺陷与修复

依据 DESIGN §3.2–3.5 / §8.3，EC-190 修复共享 FP32 Softmax VJP 全微小行原 2**24 放大、FP32 乘积/归约、缩回路径的抵消与二次舍入缺陷。保留实际 native 概率、中心选择、原普通/宽差及近均值候选；全微小行仅在存储非零概率键存在不同于中心的已存储上游值时选中，正负零视为相同，真实零概率宽差键保持隔离。复用 EC-187/188 的每行一次21-limb、2**-298 单位精确点积、lane 残差和23-limb 概率乘积，对已选非零概率 lane 的完整中心化 VJP 一次 nearest-even 舍入；真实非有限因子不修补，保留 unscaled live 解析图、已修正残差与紧凑值写回、非末轴、混合高阶反向、FP32/CPU BF16 autocast、mask、非重入 checkpoint/RNG。实际均匀四键梯度由负零恢复为−2**-149，真实八键双组 CGC 学习偏置及共享参考坐标梯度由0恢复为反号的±2**-148。新增2项及原51项直接相关 CPU 功能回归同次通过（53项，34.315秒，0失败/错误/跳过）。不改模型参数、正式数学、权重/data schema、配置或训练目标。候选带外、上游已丢失位、未选零概率 lane 的高阶数值、整网高阶全域正确舍入和目标 CUDA/FTZ/资源/真实学习不作保证；全部历史有效待验保留。

- 四键原版/新版直接对照：native uniform p=1/4，上游 `[0,A,9*m,-A]`，`A=2**-125,m=2**-149`。精确中心化 lane 0 VJP 为 `-9*m/16`，原版 FP32 位 `0x80000000`，新版 `0x80000001`。8*m 为精确中点，7*m 为中点以下，正负方向均由 Fraction 独立参考核验。
- 实际非均匀 native 两键概率：原版可在 `logit≈-64.9749984741211`、弱键 p≈6.0494615e-29、上游≈1.1582010e-17 时将严格高于半最小次正规数的强键梯度误归零；专项根据实际存储概率构造相邻上游值，并对包括 `logit=-103` 的 CPU 次正规概率作独立位模式比较。
- `rgformer/components.py`：删除 all-tiny 浮点放大/缩回路径。比较存储上游位（对 lazy negative view resolve_neg），仅全微小且存在有效竞争的行选中存储非零概率 lane；正负零相等。保留普通 dot 修复、原 near 选择，合并 tiny 与 near 候选进入现有 `_repair_softmax_residual(...,weighted=True)`，不增加新的整数实现或参数。原未缩放解析图及已修复残差供高阶，有限零概率宽差的分布乘积在 tiny 行独立屏蔽；真实非有限不修复。原有整数工作块与完整索引/clone 边界保持。
- 真实双组八键 CGC：`p=1/8`，上游 `[0,0,2**-124,33*m,-2**-124,0,0,0]`，key 1 有非零几何距离和学习偏置。单组该键精确 VJP 为 `-33*m/64`，原版负零，新版 `-m`；两组共享学习偏置、参考坐标梯度原0，新版分别 `-2*m`、`+2*m`（反号例对称），真实 chunk 1/3 和非重入 checkpoint 通过。
- 新增两项功能测试覆盖实际概率、Fraction 位模式、正负中点、非连续/非末轴、原 mask/非有限、混合高阶、lazy negative view、真实参数/参考坐标梯度及 checkpoint；旧专项全部保留。

### 实际功能测试

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA 不可用。新增2项初次通过（1.639秒）。最终53项定向回归同次全部通过（34.315秒，0失败/错误/跳过，退出码0），OMP_NUM_THREADS=1、MKL_NUM_THREADS=1。环境启动时无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告不影响 unittest。未执行全量 `test_core`，目标验证集中保留。实际入口：

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`
- `tests.observation_encoder.TestGeometryEMA.test_two_branch_tiny_fusion_keeps_actual_feature`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output`
- `tests.geometry_convolution.TestComponents.test_softmax_all_tiny_vjp_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_all_tiny_retains_geometry_gradient`

### 边界

仅修复已选有限全微小竞争/既有近均值的完整 FP32 中心化 VJP；不声明所有 softmax 结果/高阶导数正确舍入、设备 FTZ 恢复或整网 forward AD。资源与真实数据按 DEFERRED_VALIDATION.md 集中验证。

## EC-189 · 共享加权特征聚合全微小乘积的一次精确舍入

**状态：** 本轮正式生产代码整改完成。输入 v4.1.188 / Git `20cc4e6c2dcf3829473601557f4b28003015a17c`；输入 ZIP SHA256 `c399cbe5a7ad34863b603a694529cac38dc0e32b22296fa7bba1004d4de07f45`。自主选择已在真实生产函数及实际 CGC 复现的缺陷，未改变正式设计。

### 生产缺陷与修复

依据 DESIGN §3.2–3.5 / §8.3，EC-189 修复共享 FP32 加权特征聚合前向及权重 VJP 原 all-tiny 路径的二次舍入和抵消丢失。当单个已存储乘积的精确值略高于半最小次正规数时，旧 2**24 放大、FP32 乘法及缩回会误归零；多个带符号微小乘积也会在放大后的归约中丢失尾量。统一前向 item 归约与权重 VJP channel 归约：普通路径为原生乘积和，全部乘积落入微小范围且至少存在一个存储非零因子对的 lane 复用 EC-186 的21-limb、2**-298 单位精确整数累加、nearest-even 一次舍入。以同尺寸 int32 位视图识别存储非零因子（排除正负零），不将结构零 lane 送入精确累加；保留原有限强抵消、宽范围/非有限候选与真正 NaN/Inf 传播。去除两条原 all-tiny 浮点放大/缩回支路，保持原解析双线性 VJP、广播归约、局部修复 JVP、混合高阶反向、FP32/BF16 autocast 接口、mask、checkpoint/RNG；单次整数乘积工作块仍至多65536项。实际单项前向和零权重 VJP 由0恢复为2**-149，实际双组 CGC 输出由两个0恢复为正负2**-149，特征梯度保持原解析值。新增2项与原49项直接相关 CPU 回归同次通过（51项，23.190秒，0失败/错误/跳过）。不改参数、模型公式、训练目标、权重/data schema 或正式配置。候选带外的普通求和、上游投影、独立 Softmax all-tiny 路径及设备 FTZ 后续消费不作全域正确舍入保证；目标设备/资源/真实学习与全部历史有效待验集中保留。

- 原版单项复现：实际 FP32 存储 `a=2**-75*(1+2**-23)`、`b=2**-75*(1-2**-24)`，精确乘积为 `2**-150*(1+2**-24-2**-47)`，严格高于最小次正规中点。原 all-tiny 前向与有效零权重 VJP 均为0，新版为 `2**-149`（int32位1）。反号、中点、真零及跨回正规范围测试由独立 Fraction 参考直接核验。
- `rgformer/components.py`：新增 `_stored_fp32_nonzero`、`_weighted_product_reduction`，两种归约统一调用。用原生乘积和作为 live 表达式，候选元数据不入微分；使用存储位检查跳过无非零因子对的 tiny lane。原有21-limb helper 分块收集、真实非有限拒绝修复、精确带符号进位和单次舍入保持，未引入设备 FP64 或持久状态。真实空 reduction axis 返回 native 空和。旧浮点放大支路删除，因此不再把放大/缩回系数带入权重 VJP 的混合高阶导数。
- 实际双组 CGC：单尺度、8键、核偏置20、恒等源投影、零位置/动态权重与真实连续参考，组内邻居特征 `[0,A,5*m,-A,0,0,0,0]`，`A=2**-124,m=2**-149`，另一组取反。native 权重均为1/8，独立精确聚合为±0.625*m；输入版本两个输出均为0，新版本为±m。两种 chunk、真实非重入 checkpoint 及反向通过；查询源通道梯度为-.875，其他键为.125，实际参数/参考梯度有限。CPU FP32 极小算例不意味着 BF16 可存储最小 FP32 次正规数。
- `tests/geometry_convolution.py`：新增两项真实专项，覆盖非连续/广播、正负中点、全微小/普通/空轴、真非有限、零权重双线性 VJP、独立整数 Fraction 参考、工作预算小于轴、局部 JVP、混合高阶及实际 CGC 输出/梯度。原 EC-188 和全部历史测试保留。

### 实际功能测试

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用。新增2项初次通过（1.001秒）；最后51项定向回归同次全部通过（23.190秒，0失败/错误/跳过，退出码0）。OMP_NUM_THREADS=1、MKL_NUM_THREADS=1。Python 启动时环境中无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest；未运行全量 `test_core`。真实执行入口：

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_cgc_tiny_channel_weight_gradient_checkpoint`
- `tests.dual_memory.TestObservationMemory.test_tiny_interpolation_preserves_selected_feature_sum`
- `tests.dual_memory.TestObservationMemory.test_tiny_multilevel_fusion_retains_interpolated_features_checkpoint`
- `tests.observation_encoder.TestGeometryEMA.test_tiny_channel_scores_retain_gate_scale_gradient`
- `tests.observation_encoder.TestGeometryEMA.test_two_branch_tiny_fusion_keeps_actual_feature`
- `tests.geometry_convolution.TestComponents.test_weighted_all_tiny_contractions_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_all_tiny_contraction_reaches_real_output`

### 边界与累计待验

整数恢复只对全部 native 乘积小于 FP32.tiny 且至少存在一个存储非零因子对的 lane、既有强抵消/宽范围候选生效。不保证普通未选中归约、原投影或独立 Softmax all-tiny 路径全域正确舍入。位检查不依赖浮点非零比较，但设备已丢失的输入位、选中值写回后消费的 FTZ、跨边/广播梯度累加仍需目标实测。精确路径工作块上限65536乘积，不含完整候选索引、完整结果 clone、普通乘积与整块位掩码/布尔筛选。删除浮点放大支路不构成实机加速或显存下降保证。目标 Windows/CUDA BF16、真实 TensorBoard/PLY、真实工业数据、正常 EOS、整网学习/吞吐及 P5 与全部历史有效待验继续累计。

## EC-188 · Softmax 近均值完整 VJP 的一次精确舍入

**状态：** 本轮生产代码整改完成。输入 v4.1.187 / Git `347bd033510f9a2a38dab2fe2bb9bf510cda08d4`；输入 ZIP SHA256 `6666e3bc5aeb75b7b1bbbf9e220e9b66a5884f90f3dd2d85d88fe58d84855d93`。自主选择真实可复现的末端舍入缺陷，不改变正式设计。

### 生产缺陷与修复

依据 DESIGN §3.2–3.5 / §8.3，EC-188 修复共享 FP32 Softmax 已选有限近均值残差先舍入、再乘实际存储概率 p_i 引发的二次舍入和假零。沿用 EC-187 每行一次的 21-limb radix-2**30 精确点积及残差候选，不重复归约；每个已选 lane 将未舍入残差整数先带符号进位，再乘 p_i 的存储整数 significand，以逐行二进制单位吸收指数，扩展2个高 limb（23个）直接 nearest-even 舍入完整 p_i*((g_i-a)-sum_j p_j*(g_j-a))。通过紧凑有限候选索引/值，在原 live 解析乘法图之后独立写回；仍保留已修复 residual 对高阶乘法导数的贡献，保留局部 VJP/JVP、native 概率、中心、mask、普通/all-tiny/wide 未选路径和真实非有限传播。输入 v4.1.187 的实际均匀四键例梯度由有符号零恢复为±2**-149；非均匀真实概率例修正1 ULP；真实双组 CGC 学习几何偏置/参考坐标梯度分别恢复为反号的±2**-148。新增2项与原42项直接相关 CPU 功能回归同次通过（44项，19.676秒，0失败/错误/跳过）。保持单次乘积工作块65536项与原分片，新增紧凑候选值/索引及完整结果克隆另计。不改模型参数、数据、权重、配置、训练目标或前向数学，不承诺未选路径、设备 FTZ 或全网全域正确舍入；目标实机及全部累计待验保留。

- 基线实际 `fp32_softmax`：四个相同 logits 的 native p 均为 0.25，取 m=2**-149、A=2**-125，g=[0,A,A+2*m,2*A+8*m]。lane 1 精确 residual=-2.5*m，旧残差舍入=-2*m，再乘 0.25 得 -0；实际完整 VJP=-0.625*m，正确舍入为 -m（int32 位模式 -2147483647）。反号得到 +m。非均匀 logits 与上游存储因子见新增专项；基线 lane 1 位模式 832323755，独立 Fraction 参考 832323756，本轮修复。
- `rgformer/_fp32_words.py`：新增 `_round_scaled_fp32_radix`，归一化自有 signed limb 后以实际存储 significand 乘未舍入整数，每 limb 乘积最多54位；指数保留为逐行单位，复用 `_round_fp32_radix` 做 guard/sticky/tie-to-even，含正负次正规数、精确零和真实溢出，不引入设备 FP64。两额外高 limb 保障乘积及邻接舍入位，不改变既有普通点积。
- `rgformer/components.py`：原 `_ExactSoftmaxResidual` 可选择同时返回紧凑的有限候选完整 VJP 位值；不复制整行点积、不对真实非有限行写回。`_ExactSoftmaxGradient` 在 live `p*centered` 等原分支形成后只纠正有限候选值，恒等 VJP/JVP；保留之前 residual 的 live 修复图，避免对高阶导数使用未修复残差或把整数工作当导数。
- `tests/geometry_convolution.py`：扩展独立 Fraction 位模式参考以支持三因子精确值；新增真实均匀/非均匀概率、正负半最小次正规中点、宽指数、存储次正规概率、多 lane、非末轴、非连续、块预算小于轴、真非有限、混合高阶和局部 JVP；新增真实双组 CGC +x learned bias 与 -d**2 恰抵消场景，FP32/两种 chunk/非重入 checkpoint 的参数与参考坐标梯度分别为 ±2*m，符号相反。保留原 EC-187 BF16 和全部其他直接相关测试。

### 实际测试

Linux x86_64 / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA 不可用。新增2项与既有近均值2项独立执行共4项通过（1.313秒）；最终以下44项同次通过（19.676秒，0失败/错误/跳过，退出码0）。外部 Python spreadsheet warmup 警告非 RGFormer 测试错误。使用 OMP_NUM_THREADS=1、MKL_NUM_THREADS=1；执行 `python -m unittest -v` 及以下实际入口。

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`
- `tests.geometry_convolution.TestComponents.test_softmax_final_product_single_rounding`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_product_retains_subnormal_geometry_gradient`

### 仍待验证

保留全部历史有效待验。目标 Windows/CUDA BF16、FTZ、实际精确整数/紧凑写回工作区与同步、峰值和吞吐、完整 test_core/CLI、真实 TensorBoard/PLY、真实数据学习及正常 EOS 尚待统一验收。仅对原已选有限近均值完整 VJP 提供一次舍入，不覆盖未选普通/all-tiny/wide 分支、原有概率/上游投影舍入或目标设备已经冲刷的低位。实际 BF16 梯度转换仍按原契约，不承诺 FP32 最小次正规可由 BF16 存储。参见 DEFERRED_VALIDATION.md。


## EC-187 · Softmax 最终近均值残差的行共享精确累加

**状态：** 本轮生产缺陷整改完成；42项直接相关 CPU 功能回归同次通过。输入 v4.1.186 / Git `01af7ca10933e0a6018c65df64a336252e6c21ae`；输入 ZIP SHA256 `51d178bc7a0f4bf8c49bd013b637a7bd64ef0f684d46dbd710425bf365d2e5ad`。按实际可复现的 Softmax/CGC 生产梯度缺陷自主选定 EC-187，不修改正式规范。

### 缺陷与生产实现

依据 DESIGN §3.2–3.5 / §8.3，EC-187 修复共享 FP32 Softmax VJP 最终近均值残差在宽指数和舍入中点处的假零/错误舍入。保留原真实 native 概率、中心选择、近均值候选、ordinary/all-tiny/wide 分支与解析 VJP；对原选中的有限候选，将 sum(p*g)-sum(p*a) 以 21-limb radix-2**30 int64 设备内累加一次保留未舍入整数，每个选中 lane 仅复制该行累加器并加入实际存储 g_i-a 两项，直接 nearest-even 舍入完整残差，避免按 lane 重复整行点积或在共同指数中丢失尾字。共享 EC-186 乘积累加与块间带符号进位；单次乘积工作块至多65536项，合法超宽轴分片，选中 lane 工作区按两项/每 lane 分片，候选索引和输出克隆另计。真实非有限因子保留原结果，局部值修复透传原 live 表达式 VJP/JVP，不改模型参数、配置、正式权重/数据契约、概率或训练目标。真实 CGC 单组几何偏置及参考坐标梯度由0恢复为相反符号的2**-46，双组共享梯度为±2**-45；新增2项专项、更新1项旧 fallback 断言，42项直接相关 CPU 功能回归全部通过（24.404秒，0失败/错误/跳过）。仅修复选中残差的一次 FP32 舍入，最终 p_i*residual 原 native 乘法及其它未选路径不宣称全域正确舍入，目标 Windows/CUDA/FTZ、实际性能、完整整网与真实数据继续累计待验。

- 基线实测：native 概率 `[.5,.125,.125,.125,.125]`，上游 `g=[0,2**80,3*2**80,4*2**80,2**-40]`。中心为0，真实 dot 为 `2**80+2**-43`，中间 FP32 dot 舍入至 `2**80`。第二 lane 真正残差 `-2**-43`、VJP `-2**-46`，v4.1.186 返回0。旧 `_compensated_softmax_residual` 在实际宽指数超出对齐限制时退回已错误的普通残差。现行路径恢复 `-1.4210854715202004e-14`。
- 实际 CGC：8个 source，query 0 的 key 1 位移 x=1，learned 几何偏置 +x 与 `-d**2` 正好抵消，native 权重均为1/8；消息 `[0,A,2*A,A,2*A,2*A,2**-40,0]`、`A=2**60`。单组输出始终为 A；输入基线 FP32 和 CPU BF16 checkpoint 下几何偏置参数及 key 1 参考坐标梯度均为0；新实现分别为 `-2**-46` 与 `+2**-46`。双组共享同一 learned 偏置与实际连续参考时，分别恢复 `-2**-45` 与 `+2**-45`。测试覆盖正负、FP32/CPU BF16、query chunk=1/3 与非重入 checkpoint。
- `rgformer/components.py`：抽取原 EC-186 的 `_product_row_digits` 共用整数累加方法；既有 `_SelectedProductReduction` 仍以原两阶段方法计算。新增 `_ExactSoftmaxResidual` 替换旧有界共同指数双字残差函数；每选中行一次累计 `sum(p*g)-sum(p*a)`，选中 lane 对其未舍入 21-limb 整数取反并加入 `g_i` 与 `-a`，直接舍入完整残差。对真实非有限行保留原始结果；对普通未选中 lane 不做写回。独立结果只沿普通 live 残差导数返回 VJP/JVP，不用整数位算术作为代理导数，不改前向或归一化公式。保持原 all-tiny/wide 及最终 FP32 乘法。
- `tests/geometry_convolution.py`：新增独立 Fraction 位模式、近均值多 lane、正/负中点/sticky、次正规/精确零、非零 anchor、非末轴、分块预算小于实际归约轴、真实非有限、FP32/CPU BF16、checkpoint、混合高阶与局部 JVP 专项，新增实际双组 CGC 偏置和参考坐标梯度测试。旧 fallback 断言更新为独立精确值 `-2**-113`，不放宽容差。

### 实际测试

Linux x86_64 / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA unavailable。新增2项与原近均值专项同次3项通过（1.347秒）。以下42项在最终同一进程通过（24.404秒，0失败、0错误、0跳过，退出码0）。Python 启动的外部 spreadsheet runtime warmup 警告与 RGFormer 无关。

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`
- `tests.geometry_convolution.TestComponents.test_softmax_final_residual_exact_wide_span_streamed`
- `tests.geometry_convolution.TestComponents.test_cgc_softmax_final_residual_reaches_geometry_bias_and_reference`
- `tests.geometry_convolution.TestComponents.test_masked_softmax_all_empty`
- `tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_neighbor_aggregate_shared_groups_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_multiscale_tiny_fusion_shared_groups_checkpoint`

### 仍待验证

保留全部历史有效待验。目标 CUDA BF16/FTZ、目标 Windows、精确整数工作区和 CUDA 同步/吞吐、完整 test_core/CLI、真实 TensorBoard/PLY 及真实数据学习/正常 EOS 待统一验收。本轮不承诺普通未选中路径、末端乘法或整网的全域正确舍入；不以合成 CPU 梯度测试作为真实工业学习或性能收益证据。参见 DEFERRED_VALIDATION.md 的 EC-187 条目。

## EC-186 · 共享加权归约与 Softmax 中心点积的宽指数精确乘积累加

**状态：** 本轮生产缺陷整改完成，36项直接相关 CPU 功能回归同次全部通过。输入 v4.1.185 / Git `8460d2caac9c39502220416d0551e3363a20b889`；输入 ZIP SHA256 `f8f947ab43b9e1e05da4b1c3968932e131f7ee0d43d7476b1fca809b731456d0`。按恢复施工要求自主选择具有可复现真实 CGC 缺陷的一项 EC；不修改技术规范。

### 缺陷与生产实现

依据 DESIGN §3.2–3.5 / §8.3，EC-186 修复共享 FP32 加权聚合及其权重 VJP、Softmax VJP 中心点积在强抵消/宽范围时丢失仍可表示的存储乘积残差。原普通及 all-tiny 路径保留；对原选中近抵消候选及共享加权归约非有限绝对和候选，按实际存储 FP32 因子，以 21 个 radix-2**30 int64 limb、2**-298 单位累计并一次 nearest-even 舍入，真实非有限因子保持原结果，真实溢出保留有符号 Inf。中心点积按 p*g-p*anchor 两个乘积和联合归约；不改原生 softmax 概率或中心选择。每个乘积工作块至多65536项，合法超宽轴按项分片，块间有符号进位；候选总索引与输出存储不受该数字限制。共享纠正函数通过独立输出及 native 表达式恒等 VJP/JVP 保留原解析导数、广播归约和混合高阶反向，不新增参数、持久状态、FP64 设备计算、配置或数据/权重字段。真实双组 CGC 合成例输出 0→2**-103，动态权重梯度 0→-2**-105；新增2项专项及34项直接相关 CPU 回归同次全部通过（36项，15.834秒，0失败/错误/跳过）。未选中普通路径、原 all-tiny 缩放和独立 Softmax 最终近均值残差补偿不承诺全域正确舍入；目标 CUDA/FTZ、实际候选比例/资源、真实数据与全部历史有效待验集中保留。

- 基线实测：四个权重 .25、消息 `[1,2**-100,-1,0]` 的生产共享加权和为0，独立 Fraction 参考为2**-102。实际共享双组 CGC、8个重合参考、特征 `[0,1,2**-100,-1,0,0,0,0]` 的第一个 query 输出为0，独立参考2**-103；标记独立零消息 source 的真实动态权重梯度为0，参考 -2**-105。修复后的真实模型输出和权重梯度逐值一致；正负、FP32/CPU BF16、query 分块与非重入 checkpoint 均测试。
- `rgformer/_fp32_words.py`：复用原六项精确乘积和的 FP32 位解码、整数乘积、radix 散加及末端舍入；抽取共享累加和块间进位函数，保持原19-limb六项接口不变。新通用归约使用21 limbs，存储有限 FP32 乘积最多554位，两个合法 signed-int64 轴长的绝对和最多618位，630位空间包含末端舍入相邻字。每块原始散加最多65536×(2**30−1)，进位保持低 limb 有界，最高 limb 保持有符号，避免负部分和被误解释为正。
- `rgformer/components.py`：共享加权 item 归约及其 channel weight VJP 从选中实际因子一次舍入；去除原仅支持有界指数跨度的 fallback 与原宽 VJP 的独立缩放。Softmax VJP 的既有正常近抵消中心点积也用同一内核累计两个带符号的乘积和，消除旧指数跨度限制；最终近均值 residual 仍保留旧补偿策略。未选普通及原 all-tiny 路径、真实概率和 learned 参数均保持。整数选择不进入梯度图，独立结果传递原 native 表达式导数。
- `tests/geometry_convolution.py`：独立 Fraction nearest-even 位参考，含正/负宽残差、sticky、次正规、真实溢出、非有限、分片工作预算小于实际归约轴、广播与混合高阶导数、局部 JVP、真实双组 CGC；三个原断言从明确依赖旧宽跨度 fallback 改为独立精确值，不放宽容差。初次回归的唯一失败是旧 Softmax fallback 断言，改为 2**-112 后完整定向回归通过。

### 实际测试

Linux x86_64 / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA unavailable。新增两项独立运行通过（1.374秒）；以下36项在最终同一进程通过（15.834秒，0失败、0错误、0跳过，退出码0）。Python 启动的外部 spreadsheet runtime warmup 警告与 RGFormer 无关。

- `tests.geometry_convolution.TestConvolutions.test_gc_tiny_weighted_products_retain_accumulated_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_small_denominator_retains_near_root_feature_gradient`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_equal_messages_have_no_weight_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_wide_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_channel_weight_vjp`
- `tests.geometry_convolution.TestComponents.test_selected_weighted_reduction_wide_span_streamed_exact`
- `tests.geometry_convolution.TestComponents.test_cgc_wide_span_residual_reaches_real_output_and_dynamic_weight`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_cancelling_product_and_reduction_tails`
- `tests.geometry_convolution.TestComponents.test_weighted_message_sum_tiny_products_and_bilinear_vjp`
- `tests.geometry_convolution.TestComponents.test_gc_weight_vjp_preserves_pairwise_cancellation_and_epsilon`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_amplifies_tiny_weighted_products`
- `tests.geometry_convolution.TestComponents.test_gc_small_denominator_centered_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_vjp_and_native_forward`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_null_direction_and_wide_range`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_tiny_competition_vjp`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_diffuse_weak_opposing_messages`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_masks_higher_derivatives_and_nonfinite`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_centered_dot_preserves_signed_tails`
- `tests.geometry_convolution.TestComponents.test_fp32_softmax_final_residual_retains_near_mean_gradient`
- `tests.dual_memory.TestObservationMemory.test_interpolation_retains_cancelling_weighted_feature_residual`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`

### 边界与集中待验

本轮不宣称任意输入全域正确舍入；保留独立 all-tiny 路径、Softmax 最终近均值残差补偿及普通未选中路径，也不修复上游投影和原概率舍入。候选索引、输出 clone、每个乘积块的21-limb累加/进位实际资源、CUDA scatter/carry/FTZ、真实数据学习与正常 EOS 均待实机测量。未重跑全量 test_core、CLI 或目标 Windows/CUDA。历史所有有效待验保持，按 DEFERRED_VALIDATION.md 统一验收。

## EC-185 · CGC 连续核公共分数偏移与精确最大键相对分数恢复

**状态：** 本轮生产缺陷整改完成，21项直接相关 CPU 功能回归同次全部通过。输入 v4.1.184 / Git `15e2f7266264eb90800e3d60d27586454c97987b`；输入 ZIP SHA256 `0c5fa639cd94650f59b0d97cb28d9ca6173397a4bcf45a00ca4e653729c119c8`。原包未指定固定 EC-185 选题，依据恢复施工要求自主选择真实 CGC 前向缺陷；不修改技术规范。

### 缺陷与生产实现

依据 DESIGN §3.5 / §8.3，EC-185 修复连续几何卷积在 FP32 学习偏置与距离核分数相加时，公共大偏移吞掉真实邻居竞争差异的生产缺陷。普通路径保留原 `-squared_distance + bias`；仅对有限行最大分数绝对值不小于 2**8 的候选，读取存储 primal 并保留非有限学习偏置整行的原生语义。在舍入后并列最大键中，按绝对值有序的 FastTwoSum 恢复低字、选择精确最大参考键，再将每个有限键相对该参考的四个已存储 FP32 操作数送入既有10-limb整数求和，一次舍入得到相对分数，保持有限偏置与正无穷距离的饱和零权重。普通行和真实非有限行不修补；不把零权重或饱和距离当作有效有限距离重建。通过独立输出存储和 native 加法图恒等 VJP/JVP 保留共享几何广播归约、独立尺度、FP32/BF16 既有投影、checkpoint/RNG、原生 fp32_softmax、消息聚合及正式配置、权重、数据契约。不新增参数、状态、FP64 设备运算或可训练偏置项。整数恢复块至多65536项，合法超宽行按键分片；完整候选行收集及总索引不受此数字限制。新增2项专项和19项相关既有 CPU 功能回归同次全部通过（21项，16.674秒，0失败/错误/跳过）。未选中的普通行和原有投影/距离自身舍入不作全域精确承诺，目标 CUDA/FTZ、资源、真实数据与历史有效待验集中保留。

- 真实失败机制：公共偏置 `2**100` 与有限距离平方 `[2**70,4,1,0]` 的 native FP32 加法得到同一个舍入分数，随后 softmax 无法区分距离惩罚；即使选择第一个舍入最大键进行重新中心化，也可能在极大参考差上吞掉真正竞争键的差异。选中行按 FastTwoSum 低字先恢复正确最大参考键，再以原 bias、distance、参考 bias、参考 distance 四项精确求和；不直接从已经舍入的分数中减去最大值。
- `rgformer/convolution.py`：新增私有 `_cgc_log_weights` / `_CenteredCGCLogits`，接在实际 `ContinuousGeometryConvolution` 每尺度偏置计算与原 `fp32_softmax` 之间。候选只读 primal，非有限学习偏置行保持原始输出；选中合法行按行及键分块写入单次独立克隆。原加法图向 bias/distance 的 VJP/JVP 保持不变；参考选择只为数值坐标，不引入新的梯度项或模型参数。
- `tests/geometry_convolution.py`：新增独立 Fraction 对照的相对分数与导数测试、真实共享组独立尺度 CGC 正负大偏置与零公共偏置等价测试；覆盖 FP32/CPU BF16、极端有限分数、舍入并列及相邻 bin、原生非有限语义、分块、真实投影、几何梯度及 checkpoint。保持原有 GC/CGC 与 Structure 回归。

### 实际测试

Linux x86_64 / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA unavailable。以下21项同进程通过（16.674秒，0失败、0错误、0跳过）；两项新增用例的独立先行运行亦通过。环境启动的 spreadsheet runtime warmup 警告属于外部工具启动，与 RGFormer 测试无关；该进程退出码0。

- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_exact_max_and_derivatives`
- `tests.geometry_convolution.TestConvolutions.test_cgc_common_logit_offset_real_grouped_scales_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references`
- `tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast`
- `tests.geometry_convolution.TestConvolutions.test_cgc_tiny_competition_retains_reference_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_diffuse_weak_opposing_message_retains_strong_gradient`
- `tests.geometry_convolution.TestConvolutions.test_cgc_signed_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_near_mean_competition_reaches_dynamic_edge_weight`
- `tests.geometry_convolution.TestConvolutions.test_cgc_peaked_softmax_weight_gradient_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_upper_range_rounding_and_forward_ad`
- `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_upper_range_real_projection_and_checkpoint`
- `tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc`
- `tests.geometry_convolution.TestConvolutions.test_message_range_boundary_real_gc_cgc`
- `tests.geometry_convolution.TestConvolutions.test_message_range_boundary_bf16_midpoint_real_cgc`
- `tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct`
- `tests.geometry_convolution.TestConvolutions.test_cpu_bf16`
- `tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks`
- `tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint`
- `tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer`
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`

### 边界与集中待验

本轮不宣称任意 FP32 分数全域正确舍入，也不恢复既有动态偏置、距离平方及其上游投影本身的舍入误差。FastTwoSum 的目标 FTZ 行为、真实 CUDA BF16 投影、候选发生率和资源影响、完整工业学习及正常 EOS 尚未验收。新增每个分块的候选归约/索引与整数修复会产生额外工作，不能仅凭 CPU 测试承诺 GPU 性能。未重跑全量 test_core、CLI、真实工业数据或目标 Windows/CUDA；所有历史有效待验及本轮补充按 `DEFERRED_VALIDATION.md` 集中执行。

## EC-184 · GC/CGC 动态权重分解仿射 FP32 上限舍入与局部 JVP 恢复

**状态：** 本轮生产缺陷整改完成，26项直接相关 CPU 功能回归全部通过。输入 v4.1.183 / Git `ee086e228d1301bcd9e33ca201cc7d7d3852fae2`；输入 ZIP SHA256 `46c998202871caa0958e3f8001b88940598beb4f0241f1326ce44d0e89be40c8`。依据原包恢复施工指令自主选择该真实缺陷；无预设 EC-184 固定选题，不修改技术规范。

### 缺陷与生产实现

依据 DESIGN §3.2 / §3.5 / §8.3，EC-184 修复 GC/CGC 共用 DynamicEdgeMLP 四项分解仿射求和在 FP32 上限附近连续舍入导致真实溢出误判为有限值的缺陷，并恢复既有精确补偿路径的局部 forward AD。保留原普通四项加法、强抵消及中间溢出候选；新增 abs(ordinary) >= FP32.max - 2**105 的保守上限候选（两个最高 binade ULP），仅对真实边且四个已存储操作数均有限时复用原65536项分块、10-limb 精确整数累加与一次 FP32 舍入，允许真实溢出返回有符号 Inf，不掩盖真实非有限输入。候选只读 primal；自定义 Function 内一次独立结果拷贝并分块写回，VJP/JVP 沿原 native 加法及广播归约，保留混合高阶反向、原 mask、参数布局、FP32/BF16 投影、独立尺度/共享组、checkpoint/RNG、配置与数据/权重契约。未选中项保持原舍入，不承诺先前投影或全域正确舍入。

- 基线实测：令 `f=FP32.max, u=2**104`，四个有限存储操作数 `(f,u/4,u/4,u/4)` 的原输出为 f，精确一次舍入为 +Inf；反号为 -Inf。`(f-u,u/2,u/2,u/2)` 的原输出甚至低于 f 一个 ULP，精确和达到溢出中点。`(f,u/2,-u/4,0)` 则从中间溢出恢复为 f（原恢复能力保留）。旧选中强抵消路径的 forward AD 实际抛出 NotImplementedError；新版对相同输入返回原 native 加法的切向量。均已在真实生产 `_sum_edge_affine` 上先复现后修复。
- 采用上限候选 `FP32.max - 2**105`：三次有限 FP32 加法在最高 binade 各至多半个 ULP 的绝对舍入误差；保守纳入距 max 两个 ULP 的有限结果。若中间已经溢出，仍使用原非有限 ordinary 候选。对所有四项有限且真实边有效的选中项，精确结果可为有限值或有符号 Inf；不再用原有限结果代替精确真溢出。真正非有限投影、无效边和未选中普通路径保持原含义。
- `rgformer/convolution.py`：离散判断读取 detach 的存储 primal（no_grad 并不能禁止 forward AD），选中索引按原块上限处理。释放候选临时量后在 `_EdgeAffineForward.forward` 中只克隆一次 ordinary 并直接分块写入精确值，不返回 detached 参数的别名；既有 VJP 和新增 JVP 仅通过 native 四项加法图，保持其广播归约和原 tangent 舍入次序。既无额外持久状态，亦无全量 FP64 计算。沿用原10-limb 整数内核，不改变投影本身、权重参数和模型数学。
- 新增两项专项：第一项覆盖正负最高 binade、两种误判、精确溢出中点及 sticky、普通项、真实非有限输入、无效边、强制小块、inference_mode、非连续广播、局部 JVP、native VJP 与混合高阶；第二项在实际 DynamicEdgeMLP 点投影、几何 Linear、FP32 bias 上验证 FP32 与 CPU BF16 存储操作数的精确结果，并通过非重入 checkpoint 对照输入/权重/偏置原生梯度，FP32 实际投影局部 JVP 对照。原 EC-179/180、EC-181/182/183、实际 GC/CGC、Encoder/GRC 和 Structure 回归保留。

### 实际功能验证

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable；OMP/MKL/OpenBLAS=2。新增2项专项单独通过（2.041秒）。最终26项直接相关功能回归同次通过（31.925秒，0失败、0错误、0跳过，退出码0），实际执行：

```text
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_upper_range_rounding_and_forward_ad
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_upper_range_real_projection_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_message_range_boundary_exact_rounding_and_vjp
tests.geometry_convolution.TestConvolutions.test_message_range_boundary_real_gc_cgc
tests.geometry_convolution.TestConvolutions.test_message_range_boundary_bf16_midpoint_real_cgc
tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_exact_rounding_and_vjp
tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_real_gc_cgc
tests.geometry_convolution.TestConvolutions.test_wide_message_finite_forward_and_native_derivatives
tests.geometry_convolution.TestConvolutions.test_wide_message_real_gc_cgc_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_narrow_midpoint_sticky_rounding
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay
tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint
tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer
```

解释器启动出现与工程无关的 spreadsheet runtime warmup 警告及既有 TorchScript 弃用警告；实际 unittest 退出0。未重跑全量 test_core、完整 CLI 或真实训练。

### 交付与剩余边界

仅修改本 EC 对应生产模块及专项测试，工程版本/记录同步；原技术、数据、施工规范、正式和 smoke YAML、原网络参数、权重 schema、人工联调材料、全部历史实现及有效待验保持。额外上限比较、候选索引和整数恢复的目标设备实际资源、FTZ、投影位模式及真实数据学习待验证。局部 JVP 支持不是整个网络的 forward AD 支持声明；不承诺候选外普通求和、各投影自身或后续聚合的全域正确舍入，不宣称目标 CUDA 加速。所有有效待验统一按 README §7 / DESIGN §11.2 执行。

---

## EC-183 · GC/CGC 消息 FP32 量程边界与 BF16 中点舍入恢复

**状态：** 生产缺陷整改完成，24项定向 CPU 功能回归通过。输入 v4.1.182 / Git `6e7bfac0d855bee08ab4c5b7e735f6063106a364`；输入 ZIP SHA256 `08fba3ae335dbf6ca91d2c8c2f5fa1762204366ef111a57aa6ea3e132dc1985f`。自主选题：原包无预定 EC-183 任务，依据现行规范和直接复现的生产数学缺陷，限定为单一消息计算量程边界整改。

### 缺陷、实现与实际证据

依据 DESIGN §3.2 / §3.5 / §8.3，EC-183 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 中有限 FP32 差的预舍入导致微小消息跨越次正规中点、最低正规 binade 舍入错误及有限/溢出边界误分类的缺陷。保留 EC-182 原强抵消、宽差判定及 native addcmul；将有限端点、核、位置和有限非零差/核的候选扩展至 `abs(message) <= 2*FP32.tiny` 或 `abs(message) >= FP32.max`，后者含 native infinity。真实边 mask 独立约束候选；原宽差在乘加前隔离，实际非有限操作数不修复。复用原65536项分块、19-limb 精确乘积和及一次舍入、解析核 VJP、特征/位置 VJP、混合高阶反向和局部 JVP，不改模型数学、参数、FP32/BF16 投影、尺度/组共享、数据/权重契约、配置、缓存、checkpoint 或 RNG。独立 Fraction 对照恢复正负最小次正规位、误溢出及误有限；真实 CPU GC/CGC FP32 聚合与反向、CGC BF16 正规量程输出中点均通过。新增3项专项及原21项直接相关回归同次全部通过（24项，25.279秒，0失败/错误/跳过）。目标 Windows/CUDA BF16、FTZ、实际候选比例、资源与整网学习继续累计待验；不承诺候选带外、先前投影或跨边归约的全域正确舍入，不承诺实机加速。

- 低端：原 `_edge_message` 对全部正常存储 FP32 操作数 `c=-2**-50, n=2**-25, k=2**-125, p=0` 的有限差先舍入，真实乘积略高于半个最小次正规单位，原输出0，精确结果为 `2**-149`；反号原 -0，精确结果为 `-2**-149`。另外原近奇数中点结果2u恢复为1u（u=2**-149）。无需非零位置项才能触发修复。
- 高端：`c=2**102, n=FP32.max, k=1, p=2**103` 的原 native addcmul 输出 Inf，原存储端点公式的一次舍入为 FP32.max；`c=-2**102, n=FP32.max, k=1, p=2**102` 则由旧 native max 修正为真实 Inf。正负、真溢出和非有限操作数都必须保持正确区分；不截断真实溢出。
- 真实 FP32 GC/CGC：实际瓶颈、tanh 核、位置 MLP、动态权重和投影，共享组不同端点残差；低端第一组的输出由丢失的消息恢复为 `±2**-49`（最终投影权重2**100用于观察），另一组保持0；高端恢复有限卷积输出（CPU GC 约1.28470263e38，CGC 约9.15160170e37），输入和核参数 VJP 有限且匹配解析参考。包含 GC padding、查询分块、GC 分块及 CGC 非重入 checkpoint。
- 真实 CPU BF16 CGC：源投影存储 c=2**-24、n=1.5，核为 `(129/128)*2**-126`。原 FP32 乘加在 BF16 中点，后续输出舍入为 `194*2**-133`；精确端点消息位于中点下方一个 FP32 ULP，真实 BF16 输出为 `193*2**-133`（约1.77242508e-38），反向边取反。实际分块与 checkpoint、输入和核参数梯度通过。该场景不是依靠 BF16 不能存储的次正规 FP32 结果；所修复输出处于 BF16 正规范围。
- 候选筛选复用单一 bool mask，量程两端以普通乘加已计算的 magnitude 判断，不预先另算一份完整 `k*delta`。只在非零差/核且所有原存储操作数有限、真实边有效时修复；原已选宽差逻辑不变。精确整数路径、解析梯度、自有结果写回和普通未选行的 native 舍入不变。新增两次量程比较及其候选集合会增加某些真实块的开销，实际比例和资源需测量。若设备原投影或减法/比较已将非零值冲刷为零，候选并非对该情况的全域恢复；不改变正式精度及 FTZ 设置。

### 本轮实际测试

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA unavailable。定向24项同次执行，25.279秒，0失败、0错误、0跳过。测试范围：

```text
tests.geometry_convolution.TestConvolutions.test_message_range_boundary_exact_rounding_and_vjp
tests.geometry_convolution.TestConvolutions.test_message_range_boundary_real_gc_cgc
tests.geometry_convolution.TestConvolutions.test_message_range_boundary_bf16_midpoint_real_cgc
tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_exact_rounding_and_vjp
tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_real_gc_cgc
tests.geometry_convolution.TestConvolutions.test_wide_message_finite_forward_and_native_derivatives
tests.geometry_convolution.TestConvolutions.test_wide_message_real_gc_cgc_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_narrow_midpoint_sticky_rounding
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay
tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint
tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer
```

新增三个专项覆盖独立 Fraction 位模式、正负次正规/tie、最低正规 binade、误有限与误溢出、真实非有限、普通和无效边、强制小块、核 VJP、解析特征/位置 VJP、混合高阶反向；实际 GC/CGC 共享组、FP32 与 CPU BF16 真实模块、checkpoint 及不同分块。既有 EC-182 局部 forward AD、宽差、动态权重、GRC/Structure 与 checkpoint/RNG 回归均通过。解释器启动有与 RGFormer 无关的 spreadsheet runtime warmup 警告及既有 TorchScript 弃用警告，实际 unittest 退出0。

### 交付与剩余边界

本轮仅修改 `rgformer/convolution.py` 生产逻辑及 `tests/geometry_convolution.py` 专项，更新工程版本/记录；不改变正式技术/数据/施工规范或默认 YAML，不引入 FP64 设备计算、新依赖或持久状态。完整保留历史 Git、现有源码、测试、例程及 EC-01 至 EC-182 全部有效待验。EC-183 目标设备及真实数据/性能待验追加至 DEFERRED_VALIDATION.md；不将本轮定向 CPU 证据当作真实工业学习、默认 CUDA 资源或全部工程验收。完整 test_core / CLI 未重跑。按 README §7 / DESIGN §11.2 最终统一验收。

---

## EC-182 · GC/CGC 消息端点低位残差与选中核 VJP 精确舍入

**状态：** 生产缺陷整改完成，直接相关 CPU 功能回归通过。输入基线 v4.1.181 / Git `cd7a3557d1153e361af9486edd42ed65765506ca`；输入 ZIP SHA256 `0ccd496095fbecd7ce3a32f52c5d125e11a0251784239bb35365d17ce2f4efef`。根据 DESIGN §3.2 / §3.5 / §8.3、EC-93 及 EC-181 自主选择消息计算的实际残余缺陷。只完成本 EC，不修改正式规范或其他模型模块。

### 缺陷与生产实现

依据 DESIGN §3.2 / §3.5 / §8.3，EC-182 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 在有限差或 EC-181 半尺度宽差舍入后发生强抵消、丢失真实端点低位的缺陷。保留普通 native FP32 addcmul 及原 bank 宽差风险判定；仅对原有限宽差及位置项非零、原消息绝对值不超过 |p|×2**-8 的有效有限非零乘积候选，复用既有19个 radix-2**30 int64 limb 的精确乘积和内核，按原存储端点、核及位置项一次舍入。原宽差仍在 native 乘加前隔离；选中消息解析 feature/position VJP 不变，核 VJP 按 g*v_j-g*v_i 一次舍入，保留混合高阶反向和选中消息局部 forward AD。未选中普通路径、真实非有限传播、原 mask、广播组、独立尺度、FP32/BF16 投影、checkpoint、RNG、参数、配置、缓存、数据及权重契约保持。新增2项功能专项，21项直接相关 CPU 回归全部通过（21.390秒，0失败/错误/跳过）。新普通候选筛选与整数工作区、CUDA/FTZ、真实整网资源及工业学习继续累计待验；不承诺未选中项的全域正确舍入或整网加速。

- 旧实际 `_edge_message`：存储 FP32 `center=1, neighbor=2**25, k=.5, p=-2**24`，因差先舍入得到0；独立数学参考和当前实际结果为 -0.5；相反符号为 +0.5。有限差 `center=3, neighbor=2**25, k=.5, p=-2**24` 的消息恢复为 -1.5，核上游 .75 的精确舍入 VJP 为25165822。EC-181 实际半尺度宽差 `center=-2**127, neighbor=2**127+2**104, k=.25, p=-2**126` 产生0，真实结果为 `2**102`（约 5.0706024e30）；本轮独立 Fraction 测试恢复该残差及反号。定向构造只证明生产数学边界缺陷，不等于实际工业数据中已知发生率。
- `rgformer/convolution.py`：`_edge_message` 保留原 2**127 bank 风险判定以及 native addcmul。宽差在普通乘加前以有限端点/核/位置及真实边条件屏蔽；原普通消息有限且满足位置项非零、差及核非零、`abs(message) <= abs(position)*2**-8` 时选中有限真实边。候选阈值为本轮沿用 EC-180 强抵消尺度的内部工程选择，非新增正式配置。真实边 mask 从 `_ScaleMessages.message` 显式传入。按原65536项上限收集候选，每次计算复用既有 `_exact_six_product_sum`（19个 radix-2**30 limbs）；`_SelectedEdgeMessage` 对三个存储项 `k*n`, `-k*c`, `p*1` 一次精确舍入。普通未选边保留 native 关联、舍入和 VJP。真实不可表示结果仍为 Inf，非有限操作数不修复；不将真实异常变为有限值。
- `_SelectedDifferenceProduct` 以两个存储 FP32 乘积精确求和计算核 VJP `g*n-g*c`，特征 VJP 仍为 `±g*k`，位置 VJP 为 `g`。非有限上游沿原 IEEE 表达式传播。解析混合反向不穿过整数计算；选中消息局部 JVP 对有限切向量累加原微分的五项，真实非有限切向量走原表达式。自有消息工作区一次 index copy，非连续保留多维写入；无改写源操作数或 descriptor/cache。普通路径保持原 FP32 投影后舍入、权重归约和完整反向。
- 未增加 FP64 设备算术、可训练参数、持久状态、权重 schema、配置字段或新依赖。普通块新增候选筛选与 `nonzero`；整数候选工作区按块限制但全部索引、pieces、反向保存总量不由65536限制。实际 GPU 同步、吞吐及峰值待测。局部正确舍入仅针对已选有限存储操作数与有限核上游；不修复先前 BF16/FP32 投影或跨边/组梯度累加的误差。

### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA unavailable；OMP/MKL/OpenBLAS=1。

新增 `test_message_endpoint_residual_exact_rounding_and_vjp`、`test_message_endpoint_residual_real_gc_cgc`，与 EC-181 两项专项合计4项先行通过（1.112秒）。最终同次21项定向 CPU 回归全部通过（21.390秒，0失败、0错误、0跳过）。

- 独立 `Fraction` 精确乘积和及相邻 FP32 格点判定覆盖正负普通/宽差、真零、最小次正规中点与 sticky、实际不可表示输出、有限被拒绝宽差、普通边、强制分块；验证前向位模式、核梯度位模式、特征/位置 VJP、混合二阶导数和局部 forward-mode tangent。旧 EC-181 的共享组、非连续、非有限传播、零核、冻结及宽上游测试保持。
- 真正 GC 和 CGC 各使用原瓶颈投影、实际 tanh kernel（raw=20、存储核为1）、原位置 MLP、动态权重和输出投影。两个共享组的中心特征为1和3，邻居为2**25，位置项抵消大端点；真实聚合保持各组 -1/-3 消息，反向边保持相反符号。FP32/CPU BF16、真实 padding、不同 query chunk、GC 分块及 CGC 非重入 checkpoint、原 source VJP 和饱和 tanh 核参数梯度与独立参考一致。其他参数冻结仅用于隔离此缺陷。
- 最终执行范围（各项均为实际功能测试，而非仅包检查）：

```text
tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_exact_rounding_and_vjp
tests.geometry_convolution.TestConvolutions.test_message_endpoint_residual_real_gc_cgc
tests.geometry_convolution.TestConvolutions.test_wide_message_finite_forward_and_native_derivatives
tests.geometry_convolution.TestConvolutions.test_wide_message_real_gc_cgc_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_narrow_midpoint_sticky_rounding
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay
tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
tests.dual_memory.TestStructureMemory.test_layer_geometry_reuse_real_gradients_rng_and_checkpoint
tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer
```

未重跑全量 test_core、完整 CLI、真实学习、TensorBoard 或第三方 PLY。运行解释器曾输出无关 spreadsheet runtime startup 警告及 TorchScript 弃用警告；unittest 实际退出0，工程不依赖该 spreadsheet runtime。

### 交付及剩余边界

完整保留输入包的 Git 历史、正式技术/数据/施工规范、配置、例程、既有源码及测试。版本递增 v4.1.182，当前轮 EC-182。全部 EC-01 至 EC-181 历史有效待验继续保留；EC-182 新目标设备/资源/真实数据项目已累计登记在 DEFERRED_VALIDATION.md。依 README §7 / DESIGN §11.2 统一实机验收。不以定向算例或 CPU 功能测试替代工业学习或资源结论。

---

## EC-181 · GC/CGC 有限宽特征差的消息前向与解析反向范围保护

**状态：** 生产缺陷整改完成；直接相关 CPU 功能回归通过。输入基线 v4.1.180 / Git `9c5f7e27d0a8b58b231ba957edd647c68002bcf4`，输入 ZIP SHA256 `c0f6527cbb15d36a85cc5ea58b4e6e354980d366881695e893891c4c91e2f757`。依据正式数学与既有 EC-93 fused 消息路径自主选题，在真实旧生产消息计算中复现前向与反向的有限范围缺陷；不将定向极端算例视为已证实的工业训练故障。

### 缺陷与生产实现

依据 DESIGN §3.2 / §3.5 / §8.3，EC-181 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 中有限反号特征的 FP32 差先溢出、但真实消息或 VJP 仍可表示的缺陷。每个源点瓶颈 bank 只做一次 2**127 幅值风险判定；普通 bank/边保留原 FP32 addcmul。仅在有风险的块内筛选已溢出且中心、邻居、核和位置均有限的真实边，使用半尺度位移与两倍核进行原生 FP32 乘加；普通分支在乘加前隔离已选宽差，选中项使用原解析 feature/kernel/position VJP，避免反向中间溢出或 0*Inf。广播组、FP32/BF16 投影、独立尺度、mask、缓存、checkpoint、RNG、原动态权重路径、模型参数及正式配置/权重/数据契约不变。新增2项实际功能测试，21项定向 CPU 回归全部通过（12.152秒，0失败/错误/跳过）。目标 CUDA/FTZ、同步及实际资源与学习质量继续累计待验；不声称任意宽差精确舍入或实机加速。

- 旧真实 `addcmul(p,k,n-c)`：存储 FP32 `c=-Fmax, n=Fmax, k=.25, p=-Fmax/4`，得到 Inf；有限数学参考和当前结果均为 `8.5070586659632215e37`。上游 `.25` 下旧核 VJP 为 Inf，新核 VJP 为 `1.7014117331926443e38`；feature VJP 为 `-.0625` / `.0625`，position VJP `.25`，均与独立参考一致。零核场景旧 `0*Inf` 产生 NaN，当前有限宽差路径恢复原位置项。
- `rgformer/convolution.py`：增加源点 bank 风险判定 `_may_have_wide_message_difference`，FP32/BF16 精确阈值 2**127，不用每个普通块再次遍历边。GC 保留原 `_aggregate_chunk` 最后三个分块参数语义，风险 flag 随原 checkpoint 输入传递；CGC 同样在所有尺度和块共用一个判定。普通路径仍以 native addcmul 计算原已屏蔽差。
- `_edge_message` 仅选中有限操作数的实际溢出差，先从普通 addcmul 中隔离这些差，避免其 backward 保存 Inf；以广播 view 收集异常项，每块最多65536行。`_WideEdgeMessage` 在 FP32 中计算 `(n*.5-c*.5)`、`2*k` 及 native addcmul，解析反向直接使用 `g*k`、`-(g*k)`、`(g*half_delta)*2`、`g`。避免例如冻结单位核且最大有限上游时，中间 `g*(2*k)` 溢出。高阶混合反向重建 live 端点差。一次索引写入新消息结果；普通边保持原 VJP，异常项经 live gather 和广播归约。真实非有限操作数不选中；无效边先屏蔽，不重新启用。
- 不修改 DynamicEdgeMLP/EC-180、几何描述符、缓存预算、网络拓扑、权重/配置 schema、训练或生成策略；不引入 FP64 设备生产算术。半尺度差仍以 FP32 舍入，不是精确实数差或全域正确舍入保证；真实消息溢出、真实非有限和不可表示的逐边/归约梯度不伪造成有限值。大批异常项的总索引/图存储仍可能增长，65536仅限制每块收集/计算；不承诺资源或吞吐改善。

### 实际功能证据

- 新 `test_wide_message_finite_forward_and_native_derivatives` 使用独立 binary64 原公式和 VJP，涵盖正负宽差、零核、普通边、真实 Inf/NaN、NaN padding、拒绝的真实有限宽差、非连续输入、共享组/位置、强制小块、冻结单位核与最大上游、混合二阶导数及 FP32/BF16 阈值。
- 新 `test_wide_message_real_gc_cgc_and_checkpoint` 以实际 GC/CGC 模块、原瓶颈投影、tanh kernel、径向/学习权重和完整输出投影，使用精确可表示的 ±2**127 特征及两个共享组，原分支产生非有限，现行 FP32/CPU BF16 各分块与非重入 checkpoint 输出、核/源特征 VJP 与独立参考一致；GC 包含真实 padding。其他极端参数冻结以隔离消息缺陷。
- 环境：Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；CUDA unavailable，OMP/MKL/OpenBLAS=1。最终同次21项定向 CPU 功能回归全部通过（12.152秒，0失败、0错误、0跳过，退出0）。初次扩展回归发现私有 chunk 尾部参数位置变化与 strided 测试构造错误，已修正后重新执行，未降低旧断言。解释器附带非项目 spreadsheet warmup warning 和 torch.jit deprecation warning 未影响最终 unittest。

```text
tests.geometry_convolution.TestConvolutions.test_wide_message_finite_forward_and_native_derivatives
tests.geometry_convolution.TestConvolutions.test_wide_message_real_gc_cgc_and_checkpoint
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_narrow_midpoint_sticky_rounding
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_cgc_forward_backward_and_references
tests.geometry_convolution.TestConvolutions.test_gc_rejected_edge_hidden_and_message_gradients
tests.geometry_convolution.TestConvolutions.test_gc_padding_anchor_does_not_read_safe_index_feature
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean
tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
```

### 边界与累计待验

保留 EC-01 至 EC-180 全部有效待验。目标 Windows/Python3.11/CUDA BF16、FTZ、索引/共享归约、额外源 bank 判定同步及异常工作区、真实工业数据学习和默认容量资源待集中验证；本轮未重跑全量 test_core、整模块 CLI 或真实训练。所有原技术/数据/施工规范、配置、人工联调材料及 Git 历史保持。详见 DEFERRED_VALIDATION.md。

## EC-180 · GC/CGC 动态权重首层选中抵消项的一次精确舍入

**状态：** 生产缺陷整改完成，定向 CPU 功能回归通过。输入基线 v4.1.179 / Git `393456c6f09ad93e38215a4619f1a8845ebe035b`，输入 ZIP SHA256 `dbe2c166d12b06a49a9e1ba638cbb7bfcfaa34f1a53cf97a440cb348859847d7`。本轮自主选题，依据 EC-179 保留的窄跨度双字补偿边界，在旧生产函数中直接复现 FP32 舍入错误并修复；未将其认定为已发生的工业训练故障。

### 缺陷与生产实现

依据 DESIGN §3.2 / §3.5 / §8.3，EC-180 修复 EC-179 仍保留的窄指数双字补偿在 FP32 舍入中点附近丢失 sticky 残差的真实缺口。保留原普通四项加法、候选条件、真实边 mask、原65536项分块与不可表示结果策略；全部已选有限候选统一使用既有10个 radix-2**30 int64 limb 精确累加四个存储 FP32 投影项并一次舍入，删除原窄跨度双字补偿和宽跨度二次筛选。不恢复各投影自身的舍入，不修改参数、配置、缓存、权重/数据契约、FP32/BF16 投影、原 additive VJP、共享组/几何广播归约、checkpoint 或 RNG。3456行独立整数参考定向语料全部有效时原 EC-179 位模式错误960行，EC-180 为0；新增窄指数中点/实际 DynamicEdgeMLP FP32/CPU BF16 与 checkpoint 专项，并保持真实 GC/CGC/GRC 回归，16项定向 CPU 测试全部通过（10.995秒，0失败/错误/跳过）。整数路径扩大到全部已选候选的实际 CUDA/FTZ、工作区、吞吐及真实数据学习与累计待验统一完成；不承诺普通未选中项正确舍入或实际加速。

- 真实原函数输入四个有限 FP32 存储项 `[1, -1+2**-24, 2**-48, 2**-80]`，指数跨度80。精确和为 `2**-24 + 2**-48 + 2**-80`，第三项正好位于前两个大项残差对应的 FP32 中点；第四项使正确结果应向上舍入。旧结果 `5.960464477539063e-08` / `0x33800000`，现结果 `5.960465188081798e-08` / `0x33800001`。并非投影精度损失或非法输入。双字表示即使没有指数下溢，也可能在合并残差时把决定中点方向的第三个字丢掉。
- `rgformer/convolution.py` 保留 `ordinary = left + right + geometric + bias`、原有限/强抵消或中间非有限候选、真实边 mask、索引及广播 view、原 clone 与候选分块，直接在每个已选块调用 EC-179 已有的 `_exact_four_term_sum`。原窄/宽指数两套补偿与宽子集的额外 nonzero 删除，现行每个选中有限项均在整数表示中完成加法和唯一的 FP32 舍入；只有恢复结果有限才写回。`_fp32_words.py` 的精确 helper 与公共 rounding routine 保持原实现，不新增第二套整数舍入器。
- 保留 `_EdgeAffineForward` 的原生 additive VJP 连接和广播累加；数值修复与候选选择不进入反向图；原源点/几何/bias 的投影计算、BF16 舍入、无效边后续屏蔽、隐藏层、各尺度独立权重及 checkpoint 均不改。普通未选中项保留原舍入；不尝试恢复 `F.linear` 或参数差自身的低位，不将真正不可表示的结果伪造成有限值。
- 资源边界：整数工作区从原宽子集扩展到所有选中候选，但每块仍最多65536行；删除原 frexp/指数跨度/双字和/宽子集索引的计算。原全块候选 mask/索引和必要的修复输出 clone 不变。目标设备实际 kernel、分配及同步代价待实测，不能由代码路径数量断言整体快慢。

### 实际功能证据

- 独立 Fraction 和 Python 整数一次舍入参考不通过 binary64 浮点中转。3456行刻意构造的窄跨度中点语料，含6种尺度、4种大项残差、正负中点、零及正负 sticky、全部四项排列；全部有效对照 EC-179 有960行位模式不一致，EC-180 为0。该数字是定向语料的比较，不代表真实训练发生率。
- 新 `test_dynamic_affine_narrow_midpoint_sticky_rounding` 还验证71行小块、每7行之一为 rejected edge 的普通路径及全部有效边位模式；实际 `DynamicEdgeMLP` 的 `project_points` / geometry Linear / bias / 非重入 checkpoint，FP32 和 CPU BF16 的相邻投影残差、输出位模式、实际输入与参数 VJP。原宽指数测试、广播 VJP/高阶方向、真实 GC/CGC 及 Encoder/GRC 的原测试保持。
- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL/OpenBLAS=1。最终同次16项 CPU 定向回归全部通过（10.995秒，0失败、0错误、0跳过，退出0）；3项预跑不重复计数。解释器附带非项目 spreadsheet runtime warmup warning 未影响 unittest。

```text
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_narrow_midpoint_sticky_rounding
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_gc_rejected_edge_hidden_and_message_gradients
tests.geometry_convolution.TestConvolutions.test_gc_padding_anchor_does_not_read_safe_index_feature
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
```

### 边界与累计待验

本轮只保证原候选中有限且恢复可表示的四个存储 FP32 投影项按精确和一次舍入，未选中的普通路径不作全域正确舍入承诺。未重跑完整 test_core、完整 CLI、目标 Windows/Python3.11/CUDA BF16 或真实数据学习。保留 EC-01 至 EC-179 所有有效待验，旧 EC-179 宽/窄分流描述仅为历史；EC-180 实际目标 CUDA 位模式、FTZ、全部候选整数工作区和吞吐按 DEFERRED_VALIDATION.md 集中验证。原正式技术/数据/施工规范、正式及诊断配置、模型/权重 schema、人工数据、Git 历史全部继承。

## EC-179 · GC/CGC 动态权重首层宽指数抵消精确恢复

**状态：** 生产缺陷整改完成，定向 CPU 功能回归通过。输入基线 v4.1.178 / Git `6a7c8f6a3f87b701f3164e95e5a754247db51626`，输入 ZIP SHA256 `abcd138018bca44b85080a2e7e89864ed33e9ee7626aa69211378c55136da524`。本轮依据已有宽指数回退边界自主选题，直接复现现有真实生产函数的有限投影和错误，并修复；并非已证实的工业学习故障。

### 缺陷与生产实现

依据 DESIGN §3.2 / §3.5 / §8.3，EC-179 修复 GC/CGC 共用 DynamicEdgeMLP 的 FP32 分解首层仿射求和在有限输入宽指数抵消时丢失残差的真实缺口。保留原普通四项加法、原候选条件、100 指数跨度内的原双字补偿及真实非有限传播；仅对已经选中的跨度超过100的有限候选，在原65536项分块内通过10个 radix-2**30 的 int64 limb 精确累加四个已存储 FP32 投影项并一次舍入到 FP32（含次正规数、tie-to-even、宽有限中间溢出）；只有恢复结果有限才写回。保持原加法 VJP、共享组及几何广播归约、padding/半径屏蔽、独立各尺度参数、BF16 投影舍入、原 checkpoint、RNG、缓存及全部模型/配置/权重契约。不引入 FP64 设备计算或持久状态。新增一项独立精确舍入/屏蔽/VJP 专项，扩展两项已有数值与真实 GC/CGC 前后向测试；15项直接相关 CPU 功能回归全部通过（9.633秒，0失败/错误/跳过）。目标 CUDA 次正规与 FTZ、整数 scatter/carry 工作区及实际同步/吞吐、真实数据学习和历史待验统一完成。

- 旧 `_sum_edge_affine` 对已经选中的有限候选使用共享指数单位及双字和；当任一非零项相对最大项的指数差超过100，直接保留旧的普通结果，即使大项正负抵消后小项才是整个合法结果。实际 EC-178 / EC-179 CPU 对照（四项均为存储 FP32 值）：

| 四项投影 | EC-178 | EC-179 |
| --- | --- | --- |
| 2^120, 2^-20, -2^120, 0 | 0 | 2^-20 |
| 2^127, 2^-149, -2^127, 0 | 0 | 2^-149 |
| -2^127, -2^-149, 2^127, 0 | 0 | -2^-149 |
| 2^120, 2^-25, -2^120, 2^-26 | 2^-26 | 3×2^-26 |
| 2^127, 2^127, -2^127, 2^-100 | Inf | 2^127 |

- `rgformer/_fp32_words.py` 增加内部 `_exact_four_term_sum`：从存储 float32 的位模式拆出符号、24位以内的整数有效数及指数，使用 2^-150 作为整数单位。任一有限数占最多278位，四项有符号和占最多280位，10个30位 limb 足以容纳；每个项只写两个相邻 limb，int64 进位和 scatter 累加范围有界。复用已有 `_round_fp32_radix` 完成最近偶数一次舍入；不改已有产品和或 EMA 的舍入器。以 2^-150 为单位特意保留最小 FP32 次正规数下方的 guard bit。
- `rgformer/convolution.py` 在原选中候选块内，只将原 `~safe` 宽指数子集送入精确 helper。其他候选使用原双字补偿，普通/无效/非有限输入选择与真不可表示结果策略不变。精确分支不参加数值补偿本身的梯度，沿原 `_EdgeAffineForward` 保留 native additive VJP 及 upstream 高阶方向；不尝试恢复 BF16/FP32 三个投影已损失的低位，不改变第一层参数分解、逐组/逐尺度共享规则或 MLP 后续掩码。

### 实际功能证据

- 新 `test_dynamic_affine_wide_exponent_exact_rounding_and_mask`：704个定向四项有限输入，含四项排列、宽指数正负抵消、正负最小次正规数、精确零、中间溢出以及大值 midpoint 两侧的极小 sticky 项；使用独立 Fraction / Python 整数到 FP32 位模式参考，实际 helper 逐位一致；生产候选按原策略对照通过。使用29项小块覆盖分块、真实广播 valid mask、共享组/几何/偏置 VJP 与 upstream 二阶方向。
- 更新 `test_dynamic_affine_finite_cancellation_and_native_vjp` 的原 out-of-span 失败预期；其普通、拒绝、真非有限与既有2048组定向语料保留。扩展 `test_dynamic_affine_residual_reaches_real_gc_and_cgc`：实际 GC、CGC 权重分解的 2^24 与 2^120 近抵消、实际 FP32/CPU BF16、两种原查询块和 non-reentrant checkpoint、输出与独立 sigmoid/softmax 参考、真实参数梯度。全部通过。
- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL/OpenBLAS=1。最终同次15项 CPU 定向功能回归：9.633秒，0失败、0错误、0跳过，退出0（另有3项预跑，不重复统计）。解释器有不相关的 spreadsheet runtime warmup warning，未影响 unittest。相关范围：

```text
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_wide_exponent_exact_rounding_and_mask
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_finite_cancellation_and_native_vjp
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_gc_rejected_edge_hidden_and_message_gradients
tests.geometry_convolution.TestConvolutions.test_gc_padding_anchor_does_not_read_safe_index_feature
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_cgc_saturated_distance_kernel_checkpoint_autocast
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
```

### 边界与累计待验

本轮不声称所有四项加法均正确舍入：原候选筛选以及100指数跨度内的双字补偿保持；真实非有限输入或真不可表示的结果保持既有策略。宽分支需要每个已有候选块内额外 nonzero 选择及有界整数工作区，可能产生设备同步、scatter/carry 开销；在目标 CUDA 实测其占比、峰值及吞吐，不能用 CPU 定向复现推断训练速度、真实学习质量。完整 test_core、CLI、目标 Windows/Python3.11/CUDA BF16 与真实数据未在本轮重跑。保留历史全部有效待验，按 DEFERRED_VALIDATION.md 统一验收。

## EC-178 · GC 五通道几何描述符直接构造与原始边工作区复用

**状态：** 生产实现完成，定向 CPU 功能回归通过。输入基线 v4.1.177 / Git `969bcb0482cecd90f2be535dbfb6ce64fb13ea10`，输入 ZIP SHA256 `87ac94265860411edf910538ac67216066cd7dbe37392905643b2e3e8e6d4104`。本轮自主选题：消除真实 GC 邻域描述符生产端的确定性重复整块分配，并保持可微及静态路径的边界；不是已证实的工业学习缺陷。

### 生产实现

依据 DESIGN §3.2 / §8.3 / §9.2，EC-178 在 EC-177 消费端直读的基础上优化真实 GC 几何生产端：对无反向梯度、无 forward-mode tangent 的标准形状静态逐边描述符，将位移、距离及 log(RMS+EPS) 直接写入独立连续 FP32 五通道最终存储，在除法前屏蔽 radius-rejected 真实边与 padding，再完成原最终五通道屏蔽；不改写跨尺度共享 raw edges、RMS、mask 或缓存。可微坐标/距离/RMS 保留原防御性 operand mask、除法和 cat，仅对连续自有 cat 结果原位最终屏蔽，非连续结果保留原 out-of-place 路径。raw_edges 也仅对连续自有减法结果原位屏蔽，保持稳定 spatial_norm、refined physical distance 恢复及非连续布局回退。现有静态消息缓存额外排除 forward dual，缓存预算、KNN、全尺度和径向权重、独立学习分支、FP32 关键算术、autocast、完整梯度、checkpoint/RNG、CGC 原路径与全部权重/配置/数据契约保持。新增两项专项及直接相关16项 CPU 功能回归同次全部通过（9.204秒，0失败/错误/跳过）；目标 Windows/CUDA BF16、真实整网资源及学习和全部历史有效待验集中完成。

- `rgformer/neighborhood.py`：新增内部 `_plain_geometry` 检查反向梯度和 forward AD tangent，不依赖 detach/no_grad 获得静态资格；仅标准 `delta[...,3]`、`distance`、`mask` 与逐 query 单通道 RMS 的形状进入静态路径。新建 FP32 五通道连续张量，其前三通道及第四通道的互不重叠视图依次 copy、真实 scale mask 原位隔离、原 FP32 除法；第五通道直接复制原 `log(rms+EPS)`。最终 mask 仍清除全部无效通道。共享 raw geometry、缓存、源坐标、RMS、mask 全部只读。不能只在最终屏蔽，因为可微路径必须在除法前隔离被拒绝的非有限操作数，避免其进入 RMS 的 VJP。
- 非标准形状或任一 live 输入保留原 masked operands、div、cat 的可微计算；连续 cat 为自有新存储且 CatBackward 不保存其输出，最终原位 mask 保留原生 VJP、二阶与 forward tangent。非连续 cat 保持旧 mask 的输出布局。`raw_edges` 同样仅对连续新减法结果原位屏蔽，先于 stable spatial_norm；原 `refined_distance_mask`/`distances` 恢复语义不变。静态消息缓存的入口及发布检查排除 forward dual；未修改缓存身份、预算、尺度或读取策略。不宣称整个 cdist/KNN/GC 支持 forward AD。
- 标准静态 FP32 每边旧路径显式分配 masked delta 3、masked distance 1、除法结果 4、cat 5、final mask 5 个 FP32 元素，新路径仅显式构造最终5通道，差13个 FP32元素，即52 B/边（不计逐 query 的 log/RMS 和布尔 mask）。连续 live cat 省5个 FP32 元素即20 B/边；连续 raw delta 省3个即12 B/原始边。raw pass 在原最大K前缀内跨尺度共享，不能把同一 raw pass 按尺度重复累加。这是形状上的显式中间分配，不代表实际 GPU allocator 峰值、速度或端到端训练收益。stride=5 视图操作可能有额外调度/布局成本。

### 实际功能证据

- `test_observation_descriptor_owned_storage_and_live_derivatives`：独立 EC-177 原 descriptor 公式，连续及转置非连续源、FP32/BF16/FP64 转 FP32、signed zero、NaN/Inf 无效边及全空行，位模式/独立 backing storage、源值不修改；任一或所有 delta/distance/RMS live 的 VJP、二阶 VJP 和局部 forward dual 对照零容差通过。
- `test_gc_descriptor_direct_construction_real_replay`：以实际 EC-177 descriptor 和 raw_edges 对照真实多尺度 grouped GC；FP32/CPU BF16、静态缓存与流式、radius-rejected 真实边、NaN padding、全空 bank、不同 chunk 与短尾、Dropout、checkpoint、独立参数梯度、live 坐标梯度及 RNG；实际几何和 radial FP32 位模式、全部输出和梯度零容差一致。
- 新增2项预跑1.258秒通过；最终含这2项的同次16项定向回归9.204秒，0失败、0错误、0跳过，退出0。重叠运行不重复统计。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL threads=1；解释器启动存在无关 spreadsheet runtime warning、已有 torch.jit deprecation warning，未影响测试执行。

```text
python -m unittest -v \
  tests.geometry_convolution.TestConvolutions.test_observation_descriptor_owned_storage_and_live_derivatives \
  tests.geometry_convolution.TestConvolutions.test_gc_descriptor_direct_construction_real_replay \
  tests.geometry_convolution.TestNeighborhood.test_rounded_tie_restores_physical_radius_and_raw_edges \
  tests.geometry_convolution.TestNeighborhood.test_wide_finite_knn_recovers_before_topk_and_gc \
  tests.geometry_convolution.TestNeighborhood.test_global_radius_and_statistics \
  tests.geometry_convolution.TestNeighborhood.test_overlapping_scale_cache_and_independent_gc_parameters \
  tests.geometry_convolution.TestNeighborhood.test_large_finite_neighborhood_rms_and_radius \
  tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives \
  tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward \
  tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct \
  tests.geometry_convolution.TestConvolutions.test_gc_rejected_edge_hidden_and_message_gradients \
  tests.geometry_convolution.TestConvolutions.test_gc_padding_anchor_does_not_read_safe_index_feature \
  tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding \
  tests.geometry_convolution.TestConvolutions.test_cpu_bf16 \
  tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual \
  tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
```

### 验收边界

本轮不重跑完整 test_core、完整 CLI 或真实训练；目标 Windows/Python3.11/CUDA BF16 的 strided copy/div、真实设备舍入/FTZ、实际资源、学习质量与正常 EOS 仍待验。全部累计有效待验保留，统一见 DEFERRED_VALIDATION.md；正式技术、数据、配置和权重文件契约未更改。

## EC-177 · GC 已屏蔽描述符共享与逐边消息工作区复用

**状态：** 生产实现完成，定向 CPU 功能回归通过。输入基线 v4.1.176 / Git `9d87ddc98d53782b462f521dccd4024993d75faa`，输入 ZIP SHA256 `58590ca590894f466debc302acf3c3c62192d940fdddb51dd16719c0f3f2e116`。本轮自主选题：GC 的真实逐邻边消息高频路径中已知重复分配及无必要的自有工作区复制；不是已证实的真实工业学习缺陷。

### 生产实现

依据 DESIGN §3.2 / §3.5 / §8.3 / §9.2，EC-177 将 GC 的真实邻域逐尺度、逐块已屏蔽 FP32 五通道描述符直接共享给独立 kernel 与 position MLP 首层，不再各自重复生成 input masked copy；只有明确的 Neighborhood 生产入口启用该私有提示，隐藏及最终 affine 屏蔽保持。对本次减法、addcmul 消息及 radial×sigmoid 权重乘积的连续自有结果原位屏蔽，非连续结果保留原 out-of-place mask 和布局；不修改任何操作数、源特征/坐标、缓存描述符或 learned module 的直接输出。保留全邻域、各组独立动态权重、EPS 归一化、可选无权均值、FP32 数值补偿、原生 autocast、Dropout、checkpoint、RNG、完整梯度和 CGC 原路径。无参数、配置、缓存预算、持久状态、数据/权重 schema 改动。共享 live 描述符的上游几何梯度累加顺序可能有末位差异。两个新增专项及直接相关16项 CPU 回归全部通过（12项1.581秒、4项17.373秒，0失败/错误/跳过）；目标 Windows/CUDA BF16、真实整网资源、真实数据和全部历史有效待验集中完成。

- `rgformer/convolution.py`：`GeometryConvolution._aggregate_chunk` 的 `eta` 直接来自 `Neighborhood.iter_message_geometry`；每次流式构造和原缓存对象均由 `observation_descriptor` 按当前 scale mask 完成最终五通道屏蔽。`_ScaleMessages.message` 私有 `_eta_masked` 默认关闭，仅这一明确生产调用置 True；复用现有 MLP `_input_masked` 入口，kernel 与 position 首层读取同一个实际对象。两套权重仍独立，隐藏及最终 affine 屏蔽和激活/Dropout 不变。动态权重几何投影本来直接读取 eta，不改公式。CGC 无 mask 路径保持。
- `_mask_owned_edges` 仅用于本次新建的 `neighbor-center`、`torch.addcmul` 和 `radial*learned_gate_sigmoid` 三类算术结果。若连续，则 `masked_fill_` 直接作用于自有结果；否则保留原 `masked_fill` 输出布局。三个原屏蔽节点仍存在，尤其在乘法、归一化和可选无权均值之前，未以“理论应为零”代替实际屏蔽。不在源操作数、缓存、任何 Linear/activation 的直接输出或视图上原位修改。不用 detach、no_grad 或 out= 避开 live 梯度；保持原生 autograd 与 forward AD 局部语义。
- 每个 B×Q×K 的 FP32 描述符为20 B/边，两套首层输入的重复副本共40 B/边必然不再显式物化。若三个自有算术结果均连续，另可避免 G×(2d+1)×4 B/边的 masked copy（G为组数，d为组内 bottleneck）。例如正式 stem d=32、G=1、B=1、Q=256、K=64 时，描述符副本655360 B，三个自有结果副本条件上限4259840 B，合计4915200 B（4.6875 MiB）。这是一个尺度、一个块的显式分配形状推导，不是实际 allocator 峰值、端到端速度或 GPU 实测；非连续结果不计为节省。共享 descriptor 可能延长同一 backing storage 的持有时间，live 几何累加顺序可能改变末位；后端 cast/工作区另行实测。

### 实际功能证据

- `tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives`：真实三类算术、连续/转置非连续结果 storage identity、原 stride 与值、源不修改、一二阶 VJP、forward dual primal/tangent 对照。
- `test_gc_shared_masked_descriptor_real_forward_backward`：真实多尺度 grouped GC、不同 K/短尾、真实 kernel/position 首层 pre-hook 对象身份、原静态缓存对象重读、live 坐标不缓存、NaN padding、全空 bank、独立学习参数、零/多隐藏层、FP32/CPU BF16、Dropout、冻结及 chunk checkpoint。原 EC-176 mask/copy 路径作为对照，输出、特征及全部参与的参数梯度、RNG 零容差一致；live 坐标 VJP 使用 rtol=2e-5 / atol=2e-7 的明确容差。无非有限梯度。
- 直接相关的12项 GC/CGC 定向测试与4项实际 Encoder/GC/GRC checkpoint、缓存回归分两组通过，分别1.581秒、17.373秒，共16项，0失败/错误/跳过；两项新增测试在该统计中只计一次。新增专项单独预跑2项1.309秒通过。
- 环境：Linux CPU，Python 3.13.5，PyTorch CPU/BF16 autocast 实际执行，OMP/MKL threads=1。解释器启动有无关 spreadsheet runtime warning，unittest 退出0；已有 torch.jit deprecation warning 不影响执行。目标 Windows/Python3.11/CUDA BF16 未执行，本轮没有重新执行完整 test_core 或实际真实数据训练。

实际执行的 unittest 范围（分为前12项、后4项）：

```text
tests.geometry_convolution.TestConvolutions.test_fused_message_residual_reaches_real_gc_cgc_and_gradients
tests.geometry_convolution.TestConvolutions.test_dynamic_affine_residual_reaches_real_gc_and_cgc
tests.geometry_convolution.TestConvolutions.test_gc_rejected_edge_hidden_and_message_gradients
tests.geometry_convolution.TestConvolutions.test_gc_padding_anchor_does_not_read_safe_index_feature
tests.geometry_convolution.TestConvolutions.test_gc_forward_backward_direct
tests.geometry_convolution.TestConvolutions.test_gc_unweighted_mean_retains_signed_message_tail
tests.geometry_convolution.TestConvolutions.test_finite_large_gc_normalized_and_optional_mean
tests.geometry_convolution.TestConvolutions.test_shared_groups_and_chunks
tests.geometry_convolution.TestConvolutions.test_empty_neighborhood_and_invalid_padding
tests.geometry_convolution.TestConvolutions.test_cpu_bf16
tests.geometry_convolution.TestConvolutions.test_gc_owned_edge_mask_arithmetic_and_derivatives
tests.geometry_convolution.TestConvolutions.test_gc_shared_masked_descriptor_real_forward_backward
tests.observation_encoder.TestObservationHierarchy.test_static_message_geometry_reuse_real_encoder_gradients
tests.observation_encoder.TestObservationHierarchy.test_gc_residual_chunk_checkpoint_matches_whole_residual
tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints
tests.observation_encoder.TestObservationHierarchy.test_grc_chunk_checkpoint_single_chunk_and_live_geometry_fallback
```

### 边界及累计待验

目标设备真实 contiguous/strided 分流、FP32/FTZ、native autocast 与 mask backward、实际 checkpoint 保存/重放、不同 B/G/K/d 和默认容量的 allocator 峰值及吞吐统一验证；未承诺目标设备加速或学习改善。全部 EC-01 至 EC-176 有效待验保留，正式配置、设计、数据、权重文件契约及 Git 历史延续。

## EC-176 · 空间 Attention 最终偏置屏蔽与 SDPA 原生布局直接构造

**状态：** 生产实现完成，定向 CPU 功能回归通过。输入基线 v4.1.175 / Git `591a18d41e6ad9990cd9240a022ca7af0954ae08`，输入 ZIP SHA256 `209c4edc7b5334eb2ee3b9197408f21ba60f43e257229a1679c1146bbb3f9ee8`。本轮自主选题：消除现行空间偏置 MLP 的最终屏蔽及 native SDPA dtype/layout 转换之间可确定的重复整块分配，保留正式网络数学；不声称有已证实的真实工业学习缺陷。

### 生产实现

依据 DESIGN §3.3 / §3.5 / §4.4 / §8.3 / §9.2，EC-176 将空间偏置 MLP 的最后一次 affine 无效边屏蔽延后到紧接的 SDPA 可加掩码构造；每个隐藏 affine 仍在激活与 Dropout 前屏蔽，普通 MLP 保持默认输入/输出防御性屏蔽。最终 FP32 affine 通过一次显式独立 dtype/layout copy 生成原生 Q/K/V dtype 的连续 [B,H,Q,K] 掩码，先原位清除所有 unreal edge，再将 unsafe key 置为 -inf；全空 bank 的 dummy key 保留严格零偏置。源 affine 和描述符不改写，反向及 forward AD 仍经原生算子。保留独立 learned bias/Q/K/V、全 key、原 query_chunk、FP32 几何、静态缓存预算、autocast、Dropout/DropPath、两类非重入 checkpoint 及完整跨步梯度；不修改参数、配置、持久状态或数据/权重 schema。默认 Fine B=1 Q=128 K=1024 H=4，每块显式避免 2,097,152 B FP32 最终 masked copy；BF16 另避免 1,048,576 B head-last cast 中间量，共 3,145,728 B（3 MiB）。这是按原显式张量形状计算的局部独立分配量，非 CUDA allocator 峰值、吞吐或学习收益；布局/dtype copy 后端内部工作区和两次原位屏蔽的实际代价待验。注意内部私有 deferred 调用的 bias MLP forward hook 现在观察到尚未屏蔽的最终 affine；实际 SDPA 输入及普通 MLP 默认输出仍按原语义隔离。

- `rgformer/components.py`：为 MLP `forward/after_first` 增加默认关闭的私有 `_defer_final_mask`；隐藏 affine 仍逐次按 real-edge mask 在激活和 Dropout 前清零，并在同一次 MLP 中复用布尔反掩码。零隐藏层仅有一次最终 affine，可在该私有调用中直接交给 SDPA mask builder。既有 GC 及其他 MLP 入口保持默认全部屏蔽，不跳过隐藏隔离。私有调用的 MLP forward hook 会观察 raw affine（可能非有限的无效行）；其他默认调用和最终 SDPA 语义不变。
- `rgformer/attention.py`：`_spatial_sdpa_mask` 对 raw FP32 `[B,Q,K,H]` 先 permute，再以 `to(dtype=..., memory_format=torch.contiguous_format, copy=True)` 直接生成独立 `[B,H,Q,K]`；明确 copy 即使单头/FP32 也不修改 Linear 输出、hook 返回视图或源描述符。先对不真实的 pair 原位置零，再对 unsafe keys 原位置负无穷。原本安全 dummy key 只在全空 bank 存在，其 bias 为0，不是 -inf。两次 masked_fill_ 都在新副本上且早于 SDPA 保存，无 detach/no_grad 规避，不改变有效边、符号零、真实边的反向屏蔽及原 autocast。直接保持 key stride=1（单例维也检验），避免意外引入 head-last strided mask、改变后端资格。
- 对默认 Fine B=1 Q=128 K=1024 H=4，每块元素数为524288。原显式最后 FP32 屏蔽输出2,097,152 B，原 BF16 head-last cast 1,048,576 B，最终 SDPA 布局掩码仍需持有。新路径不显式物化上述中间量：FP32 每块减少2 MiB，BF16每块减少3 MiB。实际布局转换内部可能存在后端工作区；两次原位写的 kernel 代价、真实峰值及整网吞吐不能由形状推导。不改变缓存预算或现有 learned bias 的 dense MLP 计算量。

### 实际功能证据

- `tests.observation_encoder.TestSpatialAttention.test_spatial_sdpa_mask_owned_layout_and_derivatives`：比较实际旧 FP32 final mask→permute→cast→masked_fill 与新 builder，包含多头、单头、单 query/key、NaN/Inf 无效 raw affine、signed zero、混合非空/全空 bank；FP32/BF16 的位模式、完整 stride、独立 backing storage、未修改 raw、非零无效边上游 VJP 与 forward dual primal/tangent 零容差一致。
- `test_spatial_bias_final_mask_deferral_real_attention`：实际旧 MLP 默认屏蔽/原 SDPA mask 与新路径，对零、单、多隐藏层、静态/live 坐标、FP32/CPU BF16、Dropout、checkpoint 的输出、全部模型参数及输入梯度、前后向 RNG 零容差一致；实际 hook 核对新 MLP 返回最后 affine 原 storage，未被 mask builder 修改，旧 MLP 最终屏蔽仍单独分配。原大隐藏值无效边隔离、全部静态缓存及 EC-175 直读专项继续通过。
- EC-175 对照的 legacy wrapper 接收本轮私有参数但仍执行原输入/输出屏蔽；既有测试未删除。
- 新增2项实际测试0.935秒均通过；最终包含这2项在内的30项同次定向回归13.333秒，0失败、0错误、0跳过，退出0，不将两次重叠运行加总。

环境：Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL threads=1。Python 启动出现无关 spreadsheet runtime 警告，不是项目依赖且未影响 unittest；既有 torch.jit deprecation warning 不影响结果。

```text
python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_key_layout_reuse_in_formal_multiplate_training tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients
```

### 未完成验收及边界

本轮未执行完整 test_core、observation_encoder/training_engine 整模块或完整 CLI 流程。目标 Windows/Python3.11/CUDA BF16 的 copy/stride/SDPA dispatcher、实际设备 FTZ/梯度、allocator 与资源代价、真实工业数据及学习质量未实测；不能据 CPU 一致性或局部形状证据宣称整网 GPU 性能提高。正式规范、配置、参数、文件契约与全部旧待验保持，按 README §7 / DESIGN §11.2 集中完成。


## EC-175 · 空间 Attention 可微位移工作区与已屏蔽描述符直读

**状态：** 生产实现完成，定向 CPU 功能回归通过。输入基线 v4.1.174 / Git `5e31530be0a91a8f1ec570f560f1343bb74fa8c2`，输入 ZIP SHA256 `2ae0f3927be4572c431a9e3b2e823cfd7d47f86d9db071f9502ff47975170dfa`。本轮自主选题：减少实际可微 Attention 及所有空间偏置读路径中已明确存在的重复屏蔽分配，不修改模型数学，不宣称真实工业学习缺陷或已证实的学习收益。

### 生产实现

依据 DESIGN §3.3 / §3.5 / §4.4 / §8.3 / §9.2，EC-175 在 EC-174 静态描述符直写基础上，将普通可微空间 Attention 的连续自有减法结果直接原位屏蔽；非连续减法结果保留原 out-of-place 连续化路径，避免改变原范数归约布局。所有现有静态/可微、完整/普通距离/紧凑/镜像/无缓存描述符均在构造时将无效四通道边清零，空间偏置 MLP 直接读取该已屏蔽输入，不再构造相同的整块 descriptor masked copy；每层 affine 输出仍按真实边 mask 屏蔽，普通 MLP 调用保持原防御性输入 mask。保留有向位移、稳定 FP32 norm、真实边和 dummy key 隔离、全 key SDPA、逐层独立 learned bias/Q/K/V、原生 autocast、Dropout/DropPath、两类非重入 checkpoint、完整跨步梯度及1 MiB单集合缓存预算。不通过 detach 或关闭梯度复用工作区，不改源坐标、参数、配置、持久状态、数据/权重 schema。仅在内部生产者已保证输入 mask 及 VJP 隔离时启用 MLP 私有直读提示，不修改其他 MLP 入口。

- `rgformer/attention.py`：`_spatial_edge_delta` 对减法新拥有的连续张量执行 `masked_fill_`，在任何 norm/MLP 保存前完成。SubBackward 不需要原未屏蔽结果；原位 mask 自身仍有 autograd 及 forward AD 规则。初次对照中发现非连续输入产生的减法结果 stride `(60,5,1,20)`，EC-174 普通可微路径的 out-of-place mask 返回 `(60,15,3,1)`，直接原位保留非连续 layout 使一处 FP32 norm 差异为 2.384185791015625e-7。因此最终在非连续减法结果时保留原 out-of-place mask；实际 prepare_attention_keys/zero_invalid 常规位置返回连续张量。没有以减小容差掩盖初次失败。静态 descriptor 的最终四通道 out= 路径及静态资格检查仍保持 EC-174。
- `rgformer/components.py`：MLP 的私有 `_input_masked` 默认 False，只有生产者保证无效输入严格零且有 mask VJP 时可跳过输入 masked copy。`SpatialAttention._attend_chunk` 只对由现有构建器获得的四通道 descriptor 启用；真实边 mask 仍传入 `after_first` 并屏蔽每次 affine 输出（不是仅屏蔽最终输出）。不改变其他 MLP 的默认语义，不绕过 module forward hooks，不合并不同层或改变独立权重。
- 按实际张量形状，默认 Fine B=1 Q=128 K=1024 的每次 bias 首层输入可避免额外 2,097,152 B FP32 四通道 descriptor 分配；在连续 live 路径另避免 12 B/边的位移 masked copy（例如 B=1 Q=1 K=512 的 Decoder Observation read 为6,144 B，其四通道首层输入另为8,192 B）。此为局部独立分配及实际 storage 直读证据，并非 CUDA allocator 峰值、吞吐或学习改善实测；共享原 descriptor 可能改变持有生命周期。

### 实际功能证据

- `tests.observation_encoder.TestSpatialAttention.test_live_attention_owned_displacement_preserves_autograd`：分别使用真实旧 out-of-place 参考与新路径，对单侧、双侧 live 及连续/非连续源进行实际 backing storage、源坐标位模式、NaN padding/空 bank、FP32 descriptor、VJP、二阶导数和 forward dual primal/tangent 对照；最终两种 layout 均以零容差通过，invalid 行梯度为零。
- `test_attention_bias_uses_owned_masked_descriptor`：真实独立投影的 static/live cross-read、完整/普通距离/紧凑/空缺镜像同集合缓存，核查缓存类型、实际首层 Linear 输入与 descriptor 的 backing storage、无效边为零、每块独立 bias、FP32/CPU BF16、checkpoint 重放、输入和全部参数 VJP、前后向 RNG、输出等价。原路径仍由实际 MLP 默认 mask 与显式旧位移计算执行。
- 既有 `test_static_distance_preparation_masks_owned_displacement` 的旧参考改为显式 out-of-place 减法及 mask（不再依赖被删除的 private static 参数），原实际 storage/位模式检查保持。
- 初次定向3项运行有4个 subtest/断言失败（非连续 norm 末位）；增加非连续回退后3项通过（1.256秒）。最终扩大静态缓存对照后，以下28项定向 unittest 同次运行通过（25.393秒，退出0，无失败、错误、跳过）。两次运行存在重叠，不能加总为31项。

Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL threads=1。环境自带 spreadsheet startup 警告不属于工程依赖，未影响实际结果。

```text
python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_key_layout_reuse_in_formal_multiplate_training tests.incremental_decoder.TestIncrementalIntegration.test_fixed_kv_history_and_cross_step_gradients
```

### 未完成验收及边界

未重跑完整 test_core、完整 observation_encoder/training_engine 或训练部署 CLI。实际目标 CUDA BF16、内核布局/FTZ、原位 mask 与首层保存的真实显存/吞吐、目标平台真实工业数据学习和正常 EOS 尚无实测。现行配置、技术及数据规范未变；本轮仅局部张量证据，不能承诺整网显存、性能或学习收益。全部累计有效待验按 README §7 / DESIGN §11.2 最后统一完成。


## EC-174 · 静态流式 Attention 描述符直写与距离工作区复用

**状态：** 生产实现完成，相关 CPU 功能测试通过。输入基线 v4.1.173 / Git `81a0bc35b38c3cb9c42c11e4f6524768f775b0e9`，输入 ZIP SHA256 `622dd81c06f521cfdcddef7b4441959667cfe57e247d0bf1d5b982db0e560a02`。本轮自主选择 EC-173 尚未覆盖的实际几何临时分配路径；不改变模型数学，不宣称存在已证实的工业数据学习缺陷。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，EC-174 补齐 EC-173 的静态几何工作路径：普通流式 Attention（包括未缓存的同集合及独立 query/key 记忆）在两侧坐标均无反向梯度且无 forward-mode tangent 时，直接写最终连续 FP32 四通道描述符；完整、普通距离、镜像与紧凑缓存沿用原选择及消费逻辑。距离缓存准备中的普通整行、镜像缺口和紧凑矩形改为对本次减法新分配的三通道位移原地屏蔽，不再保留独立 masked copy。真实边 mask、FP32 稳定 spatial_norm、全 key SDPA、逐层独立 learned bias、Q/K/V、autocast、Dropout/DropPath、两类非重入 checkpoint 与 RNG、1 MiB 单集合缓存预算均保持。任一侧可微坐标保留原 out-of-place 计算图；forward dual 也不允许静态缓存及 out= 直写，不 detach。不修改参数、配置、持久状态及文件字段。默认 Fine 局部 B=1 Q=128 K=1024 的 CPU profiler 正 self 分配累计：普通流式描述符 10747904→7602176 B；距离准备的位移与 mask 子步骤 3407872→1835008 B。这仅是局部累计分配而非 allocator 峰值、整网速度或 CUDA 显存实测。新增3项 CPU 功能专项，最终26项相关 CPU 测试全部通过（17.752秒，0失败/错误）；目标 Windows/CUDA BF16、真实数据学习及全部旧待验统一完成。

- `rgformer/attention.py`：`_attend_chunk` 的普通流式分支显式允许静态描述符直写，不依赖缓存命中，也不以同集合身份推断不同 query/key 可共享缓存。`_static_positions` 同时检查 `requires_grad` 和 `torch.autograd.forward_ad.unpack_dual(...).tangent`；只有普通静态位置才走 out=。`_prepare_static_attention_pairs` 拒绝带前向微分 tangent 的位置，避免静态化连续坐标。任一侧 live 时保留 `_spatial_edge_delta` 的非原位屏蔽和原 `spatial_norm` 可微图；没有通过 detach、禁用梯度或临时改变训练模式获得资格。只针对现有 eager 实现，不新增 torch.func/vmap/compile 支持承诺。
- `_spatial_edge_delta(..., static=True)` 在确认静态时对本次减法自有三通道存储执行 `masked_fill_`。`_prepare_dense_distance` 的整行和镜像缺口以及紧凑矩形的距离准备使用该路径。不会修改输入位置、mask、其他缓存或持久张量；有效距离及独立 FP32 缓存 backing storage 保持，未更换范数算法。其余普通可微调用默认路径保持原样。
- 无缓存流式路径通过 EC-173 的四通道最终存储直接构造；原 query_chunk、全 key、real-edge mask、空间偏置及 SDPA 调用保持。静态判定与缓存身份/预算资格独立；异源集合仅可独立构造，不获得同集合缓存复用资格。

### 功能证据

- `tests.observation_encoder.TestSpatialAttention.test_uncached_static_attention_direct_geometry_and_live_fallback`：非连续异源坐标、独立掩码、宽尺度和次正规、signed zero、空 bank、NaN padding、实际 out 与最终 descriptor 同 backing storage；CPU BF16 autocast/inference_mode；一侧 live 的实际 VJP、无效行零梯度及前向 dual 的 primal/tangent 保持，并拒绝 dual cache。
- `test_uncached_static_attention_real_forward_backward_and_rng`：独立真实 K/V 投影和跨记忆 Attention，无缓存的三块原分区，每块全7 key；实际 FP32/CPU BF16 checkpoint、Dropout、输出、Q/K 输入及全部参数 VJP、空 bank、原 RNG。对照保留 EC-173 普通流式构造；3次直接写入（checkpoint 含重放6次）。
- `test_static_distance_preparation_masks_owned_displacement`：普通首距、镜像缺口、紧凑矩形及完整短尾策略；比较原 out-of-place 路径，实际 mask 原位写入和返回位移 storage 同一，缓存类型、字节、FP32 位模式与真实边 mask 一致，输入未改写。

Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL threads=1。新增3项定向测试 1.331秒，全部通过；最终包含该3项及此前相关回归的26项测试 17.752秒，退出0，无失败、错误或跳过。两次运行不是两组不重叠的测试数。环境内置 spreadsheet warmup 启动警告与工程无关，不影响实际测试。

最终回归入口：

```text
python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation
```

### 局部资源证据及边界

CPU profiler `profile_memory=True`，对各 `prof.events()` 正 `self_cpu_memory_usage` 求和。原 EC-173 与新路径以相同 B=1、Q=128、K=1024 及尾24 key padding 的随机坐标形状分别执行局部函数（未固定跨进程随机坐标；分配形状相同）。独立功能测试在同一具体输入上验证位模式、输出与梯度。

| 子步骤 | EC-173 | EC-174 | 减少字节 |
| --- | ---: | ---: | ---: |
| 无缓存 descriptor（含 spatial_norm，不含 MLP/SDPA） | 10747904 | 7602176 | 3145728 |
| 距离缓存准备的位移 + mask（不含 norm） | 3407872 | 1835008 | 1572864 |

不把两个不同子步骤的数字相加视作每个 Attention 块的节省；不等同于实际 allocator 峰值或整网加速。streamed norm 输入为末维3、边 stride=4 的视图，设备后端和 FTZ 可能存在不同舍入或代价。最终 descriptor 大小、缓存预算和学习路径不变；完整最终分配发生在 norm 前，不能承诺各场景峰值都下降。未重跑完整 test_core、训练/部署 CLI 或整个 observation_encoder 模块。目标 Windows/Python3.11/CUDA BF16、真实数据及此前全部有效待验统一保留。


## EC-173 · Encoder 静态 Attention 描述符最终存储直接构造

**状态：** 生产局部资源优化完成。输入基线 v4.1.172 / Git `4e469a15eb8476fb445648a7d61386ca57ec4edb`，输入 ZIP SHA256 `c8abbaca032c602d3231d86b7111822e5ba8db240ae22c58c83af7fc1b1eb417`。本轮自主选择实际存在的静态描述符重复分配及复制，不改变数学定义或声称存在已证实的真实数据学习缺陷。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，EC-173 将静态 Attention 已缓存/镜像距离路径及完整缓存构建中的有向 Δxyz 直接写入最终连续 FP32 四通道描述符的前三通道视图，使用 out= 减法与原地有效边屏蔽，距离写入第四通道；不再分配独立三通道位移及其 masked copy，也不再拼接/复制独立位移。仅由现有静态缓存构建或距离/镜像消费入口启用，且 query/key 坐标均不需要反向梯度；普通流式/live 坐标保持原可微构造。保留 EC-167–172 缓存选择、1 MiB 单集合 backing storage 预算、原 FP32 有向位移/稳定范数、真实边 mask、全 key SDPA、独立 learned bias/Q/K/V、原生 autocast、Dropout/DropPath、两类非重入 checkpoint 与 RNG。无模型参数、配置、持久状态或文件字段变化。实际默认 Fine 局部 B=1 Q=128 K=1024 的已缓存距离消费（不含距离准备、MLP/SDPA、整网），CPU profiler 的正 self_cpu_memory_usage 累计分配 5505024→2359296 B，减少3145728 B（3 MiB）；四通道输出2048 KiB及 mask 逐位一致，cache storage 不变。全/镜像缓存在计算范数时读取步长4的前三通道视图；局部累计分配减少不等于 allocator 峰值或实际吞吐改善，尤其完整新建描述符会在范数归约前分配第四通道，目标布局代价待测。22项既有相关 CPU 回归（13.270秒）及新增1项专项（0.020秒）分别通过，共23项，0失败/错误；目标 Windows/CUDA BF16、真实工业数据及全部累计待验集中完成。

- `rgformer/attention.py`：`_spatial_edge_features` 增加私有 `static` 提示，完整静态缓存准备显式传入；已有独立距离或镜像消费也可直接构造。静态条件仍检查 query/key `requires_grad`，不以 detach 获取资格。分配独立连续 `[B,Q,K,4]` FP32 descriptor 后，`torch.sub(...,out=features[...,:3])` 直接计算原方向坐标差，`masked_fill_` 按真实边 mask 清零；完整/普通距离写入第四通道，镜像/紧凑距离使用原来源视图、分段范数与 copy。不会向真实坐标、缓存距离或原 mask 写入。未启用或 live 路径维持原 `_spatial_edge_delta` 和 `torch.cat`；不改距离缓存准备或选型、原始分块及逐层偏置。最终输出为原连续四通道布局，只有内部 norm 输入视图的边 stride 可能从3变4。
- 新增 `tests.observation_encoder.TestSpatialAttention.test_static_descriptor_writes_final_storage_without_delta_copy`：通过现有完整、普通距离、镜像空缺、紧凑含短尾的真实缓存策略，确认减法 out 与最终 descriptor 的 backing storage 相同，不调用原独立位移构造；核查 FP32 int32 位模式、signed zero、次正规/宽尺度、重复点、NaN padding、全空样本、真实边 mask、连续性及实际 storage；CPU BF16 autocast 与 inference_mode；显式静态提示也不能让 live 坐标使用 out=，query/key VJP 与流式原路径相同。
- CPU 局部实测：用上传源文件的 EC-172 原函数与当前函数，固定同一已准备的 `[1,128,1024,1]` 距离张量及同一位置/mask，CPU profiler `profile_memory=True`，对 `prof.events()` 的正 `self_cpu_memory_usage` 求和。EC-172 `aten::sub` 1572864 B、mask 后独立存储 `aten::empty` 1572864 B、`aten::cat` 2097152 B；EC-173 `aten::sub` 0 B、最终 `aten::empty` 2097152 B，无独立 clone/cat。两版其余真实边 mask 等分配计入总量。

| 已缓存距离消费，B=1 Q=128 K=1024 | EC-172 | EC-173 |
| --- | ---: | ---: |
| 正 self CPU 分配字节累计 | 5505024 | 2359296 |
| 最终 FP32 descriptor backing storage | 2097152 | 2097152 |
| 减少的独立位移分配 | — | 3145728 |

该局部证据不是 CPU allocator 实际峰值、CUDA profiler、整网显存或吞吐；测量不含缓存准备及后续 learned bias/SDPA。两版 descriptor FP32 位模式和 mask 完全一致。完整新建/镜像未覆盖距离的 norm 输入布局发生变化，存在非连续读取、kernel 行为和额外第四通道早分配的权衡，目标设备待验。未改变正式 eager 后端，不新增训练/推理 API。

### 实际 CPU 功能证据

Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable；OMP/MKL threads=1。先对原22项相关 unittest 实际运行（13.270秒，退出0）；新增专项单独实际运行（0.020秒，退出0）。合计23项通过，未把两次执行称作单次全量回归。CPU profiler 独立对照退出0。环境内置 spreadsheet warmup 警告非工程依赖。

- 原22项：`python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation`（新增测试写入前）。
- 新增专项：`python -m unittest -v tests.observation_encoder.TestSpatialAttention.test_static_descriptor_writes_final_storage_without_delta_copy`。

### 未完成验收

目标 Windows/Python3.11/CUDA BF16 不可用；完整 `test_core`、完整 observation_encoder、training_engine、训练部署 CLI、真实数据、正常 EOS 与 P5 未重跑/未验。实际设备 stride=4 输出/输入内核、FP32 norm/FTZ、缓存预算和总 allocator 峰值、真实前后向/推理吞吐及全部历史有效待验统一保留至 DEFERRED_VALIDATION.md，按 README §7 / DESIGN §11.2 验证。不要求用户本轮分散验证。


## EC-172 · Encoder 静态同集合 Attention 缓存构建阶段反向边距离复用

**状态：** 生产资源优化完成。输入基线 v4.1.171 / Git `113832fb02b55a17bb7adc74b79a7a4091fb7333`，输入 ZIP SHA256 `cf48185284434f090f8e84857d662b2acd737505a4f20087224bb5ca98e35ac8`。本轮自主选择缓存构建阶段仍存在的反向边重复计算问题；不是模型数学错误或已证实的工业学习缺陷。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，EC-172 将 EC-169–171 的静态同集合反向边距离复用前移到完整描述符及普通 FP32 距离缓存的构建阶段。缓存构建按原两级优先级、预算和 query_chunk 选择同样的槽位；在不超过8个原查询块时，已建立的完整或普通距离行（包括独立完整短尾）为后续块提供反向距离视图，缺失区间才调用原稳定 spatial_norm。完整块仍按原方向生成 Δxyz 及真实边 mask，普通距离块仅对缺失区间构造位移，直接写入独立连续 FP32 距离张量。无来源、超过8块、live 坐标、异源集合保留原有路径，EC-171 紧凑矩形和消费策略不变。不新增模型参数、持久状态、配置或文件字段，不修改学习型 bias、独立 Q/K/V、全 key SDPA、原生 autocast、Dropout/DropPath、checkpoint 和跨步梯度。单集合 backing storage 预算仍为1 MiB，新增路径不改变缓存类型、覆盖或实际保留字节。真实三层 EncoderStage B=2、M=10、Q=3 下，全完整缓存的前向及含重放范数向量均200→128（3400 B）；EC-171 紧凑策略134→128（1576 B），原普通混合策略前向194→164、含重放248→218（1600 B）。默认 Fine 的实际静态几何缓存构建 B=1、M=1024、Q=128、1 MiB 普通距离两行，范数向量262144→245760，缓存字节不变。FP32/CPU BF16 前向、梯度、RNG、真实 backing storage 和极端坐标的 FP32 位模式对照通过。直接相关22项 CPU 测试全部通过（12.124秒，0失败、0错误）；目标 Windows/CUDA BF16、真实数据与全部旧待验统一完成。

- `rgformer/attention.py`：抽取共享反向距离读取 `_reverse_distance`；新增构建局部 `_preparation_mirror`，基于当前尚未填充的槽位和原查询区间生成镜像计划，复用原有 `_prepare_mirror_segments` 的连续空缺合并及至多8块边界。首块及无来源时仍为原直接计算，计划不作为新增缓存持久化。
- `_prepare_dense_distance`：普通距离行保持独立连续 `[B,Q,K,1]` FP32 backing storage；只对没有反向来源的 key 区间构造原方向位移并调用原 `spatial_norm`，其他区间从已建完整/距离行的对应列转置复制。完整描述符走原 `_spatial_edge_features` 镜像路径，始终独立重建有向位移和真实边 mask，不复用方向向量或 learned bias。
- `_prepare_static_attention_pairs`：按原分块预置空槽，完整优先选择和二级/紧凑策略均保持；前一轮的紧凑矩形本身不再额外拆分。本轮不变更缓存分配预算或消费路径，新增反向视图仅在准备时使用，静态坐标资格保持。
- 实际局部对照（相同输入、模型与预算）：

| 场景 | 原准备/前向范数向量数 | 新准备/前向范数向量数 | 保留字节 |
| --- | ---: | ---: | ---: |
| 三层 EncoderStage 全完整，B=2 M=10 Q=3 | 200 | 128 | 3400 |
| 三层 EncoderStage EC-171 紧凑短尾 | 134 | 128 | 1576 |
| 三层 EncoderStage 普通混合 | 194 | 164 | 1600 |
| 默认 Fine 几何构建 B=1 M=1024 Q=128（非整网） | 262144 | 245760 | 1048576 |

普通混合含 checkpoint 重放由248→218，其余前两个三层场景全部缓存，重放不再计算范数。全完整缓存中的跨块方向距离不再重复求范数，块内仍按原矩形计算。分段读取、FP32 norm 张量形状变化及 copy 启动有额外成本，实际 CUDA 位模式、allocator 峰值和吞吐须实测；计数下降不等于整体耗时或显存按同比例下降。

### 实际 CPU 功能证据

Python 3.13.5 / PyTorch 2.10.0+cpu（CUDA unavailable），OMP/MKL threads=1。首轮3项定向测试通过（1.623秒）；最终22项相关 unittest 全部通过（12.124秒，退出0，无失败或错误）。环境内置 spreadsheet warmup 提示与工程无关，不影响测试执行。

- 新增 `tests.observation_encoder.TestSpatialAttention.test_dense_cache_preparation_reuses_reverse_edges_without_storage_change`：完整/普通/紧凑缓存及短尾、>8块回退、真实 backing storage、默认 Fine 局部容量，原与新独立对照；有限宽尺度、次正规、signed zero、重复点、NaN padding、全空样本；FP32 描述符逐位及真实边 mask 一致。
- 扩展 `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint`：实际三层 EncoderStage 增加 EC-171 原策略与新策略显式对照，以及全完整缓存组；保持原测试输出/VJP/RNG、全部参数梯度、前后向 norm 计数、槽位及预算断言。原 compact 阶段回归同步更新实际准备工作量，保留原覆盖比较。
- 最终回归：`python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation`。

### 未完成验收

本轮未重跑完整 `test_core`、observation_encoder 整模块、training_engine 或完整训练部署 CLI；无目标 Windows/CUDA BF16 和真实工业数据。设备 norm/FTZ、实际缓存构建资源、整网性能与真实学习及先前全部有效待验，继续记录在 DEFERRED_VALIDATION.md，按 README §7 / DESIGN §11.2 统一验证。不要求用户本轮分散验证。


## EC-171 · Encoder 静态同集合 Attention 不等长尾块双侧距离压缩复用

**状态：** 生产资源优化完成。输入基线 v4.1.170 / Git `24d756bb0265459878dfc78cd9496f582e36d2ce`，输入 ZIP SHA256 `a032a7f8ae5bd221982fe6ba9b529b4454e00b5f15f4787d292b745120a3d3e6`。本轮自主选择合法不等长分块的对称距离重复存储/计算问题；不是模型数学错误或已证明的工业学习缺陷。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，EC-171 将 EC-170 的对称距离压缩从等长查询分块推广到末尾短块。保留原完整描述符优先策略；已缓存的普通前缀和独立完整短尾两侧都可作为反向边来源。在剩余连续空缺区间中按原顺序选择紧凑距离矩形，只保留本行及后续空缺区间的 FP32 距离，按实际长短块成本与旧贪心整距策略比较，仅严格增加已缓存查询块数时启用。未覆盖的查询块仍走原有界镜像/流式路径；超过8个原块、无增益、非静态或异源集合保留原路径。每次消费仍重建原方向 Δxyz 与真实边 mask，保持完整 key 集合、独立 Q/K/V 和 learned bias、原 query_chunk、FP32 几何、原生 autocast、Dropout/DropPath、RNG、live 坐标 VJP 及非重入 checkpoint；单集合 backing storage 预算仍为1 MiB，不新增模型参数、配置、持久状态或文件字段。实际三层 EncoderStage B=2、M=10、chunk=3、1600字节预算的原3/3/3/1查询块，EC-170 的1个完整前块+1整距+1空缺+1完整短尾（1600字节）变为两端完整+中间两紧凑矩形（1576字节），覆盖3→4块，含准备范数向量数前向194→134、含完整 residual checkpoint 重放248→134。FP32/CPU BF16 输出逐元素一致，输入/参数 VJP 与 RNG 按原容差对照通过。新增1项专项、扩展原三层专项并保留历史对照，21项定向 CPU 测试全部通过（14.099秒）。正式默认等长分块的缓存类型、预算及工作量保持 EC-170；本轮资源证据为小容量真实模块与定向几何，不承诺整网显存、吞吐或真实学习收益。目标 Windows/CUDA BF16 和全部累计待验统一完成。

- `rgformer/attention.py`：`_compact_distance_span` 定位完整优先选择后的连续空缺；普通等成本块形成前缀，较短末块可以单独完整缓存。`_compact_distance_count` 用整数逐块模拟原距离贪心（包含短尾独立选择），并计算连续空缺前缀的紧凑代价 `B*实际查询长度*(key_end-start)*4`。只在覆盖严格增加时启用，保留原完整块、原预算和不超过8块的重建限制。若出现非连续空缺、无法扩展覆盖或超出块限制，沿用既有路径。
- 紧凑矩形按实际 `[start:end] × [start:key_end]` 直接计算，不分配整行再切片。`_AttentionSuffixDistanceChunk` 保持原单 tensor 结构，其距离形状编码实际末列；`_prepared_static_chunk` 选择矩形前后的已缓存来源。`_spatial_edge_features` 从来源对应列转置读 FP32 标量距离，直接写当前原始四通道描述符的对应区间。矩形外均由既有来源完整覆盖；空缺只在缺失区间重算。两端的完整四通道描述符仍独立原样消费，镜像视图不额外占用 backing storage。方向位移和真实边 mask 仍直接计算，不复用学习型偏置、不变更 SDPA query partition。
- 实际 B=2、M=10、Q=3 的合法短尾结构：完整前块 1020 B、完整尾块 340 B，原剩余240 B只够1整距；新中间矩形分别144 B、72 B，合计1576 B，等于精确预算阈值；1575 B只缓存一个中间矩形。仅完整尾块时，首个紧凑矩形从 key=0 开始且排除尾列，仍正确使用镜像来源。B=2、M=11、Q=4、648 B 无完整块时，原选择首距及尾距，新保存三个距离矩形（含短尾）。覆盖不增加的短尾独立选择仍保持。
- 现有默认 B=1、M=1024/384/128、Q=128 均为等长分块，原路径不变。紧凑策略仍按覆盖而不是最小字节选择，其他合法短尾形状可能增加实际占用（预算内）与 copy 次数；1 MiB 不是整网 allocator 峰值或临时工作区上限。

### 实际 CPU 功能证据

Python 3.13.5 / PyTorch 2.10.0+cpu，CPU FP32/BF16，OMP/MKL threads=1。最终21项定向 unittest 通过，0失败、0错误，14.099秒，进程退出0。解释器启动的环境内置 spreadsheet warmup 警告不属于工程依赖，不影响测试结论。

- `tests.observation_encoder.TestSpatialAttention.test_ragged_compact_static_distance_geometry_and_replay`：原3/3/3/1与4/4/3查询分区，完整短尾单独入选、两端完整、部分/全部紧凑、精确预算与一字节不足、仅距离与无覆盖增益回退。真实 backing storage、实际分段计算的范数向量数、宽尺度/次正规/signed zero/重合点、NaN padding/全空样本的四通道 FP32 int32 位模式及真实边 mask 与直接构造一致。独立 SpatialAttention 的直接 query-block checkpoint、原全 key、learned bias、FP32/CPU BF16、输出、VJP、RNG及异源/alias/mask/partition、live 坐标隔离对照通过。
- 扩展 `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint`：同真实三层模块独立比较 stream、EC-167 full、EC-168 mixed、EC-169/170 mixed 和 EC-171 compact。旧路径明确关闭新紧凑策略，保留原计数和存储断言；新路径在1600 B预算下实际使用1576 B，所有4查询块缓存，范数调用前向6→4、含重放9→4，向量数194→134及248→134。原特征与参数 VJP、RNG、全空和 padding 隔离均通过；未改变 stage 权重或配置。
- 完整 `TestSpatialAttention` 与六项定向 `TestObservationHierarchy`（mixed、compact、partial、static pair reuse、hierarchy layout reuse、live coordinates/isolation）全部实际通过；旧镜像测试显式保留 EC-169 策略，默认等长预算测试继续通过。

### 未完成验收

未重跑完整 `test_core`、observation_encoder 整模块、training_engine 或完整 CLI。无目标 Windows/CUDA BF16 或实际工业数据库；目标设备 norm 形状相关舍入、FTZ、原 SDPA 后端、反向、实际 CUDA copy、峰值显存及真实学习按 `DEFERRED_VALIDATION.md`、README §7 / DESIGN §11.2 统一验证。不要求用户本轮分散验证。


## EC-170 · Encoder 静态同集合 Attention 对称距离后缀压缩复用

**状态：** 生产功能优化完成。输入基线 v4.1.169 / Git `fd45bbd124628151c689b67971c3a1f8d3d7b29e`；输入 ZIP SHA256 `826822ed2ea30a1f9b214fa35b9ef72d4020adaeca2e293d6cd1ecc75d7ff42f`。本轮自主选择默认中间观测集合的重复对称距离存储问题；不是模型公式变化或已证明的真实学习缺陷。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，EC-170 在 EC-169 反向边复用基础上，针对等长原查询块且块数不超过8的静态同一有序锚点集合，保留完整描述符优先选择，仅当能够比原距离缓存覆盖更多查询块时启用对称距离后缀压缩。第 i 个已选距离块仅独立保存自身及后续 key 的 FP32 距离矩形，前缀由更早已缓存行的反向边恢复，缺失块仍按原镜像区间复用/重算。各块直接重建原方向 Δxyz 和真实边 mask，保持全 key SDPA、独立 Q/K/V 和 learned bias、原 query_chunk、原生 autocast、Dropout/DropPath、RNG、live 坐标 VJP、padding、非重入 checkpoint 及单集合1 MiB backing storage 上限；不规则尾块、超过8块、覆盖无增益等保留 EC-169 路径。默认 B=1、M=384、chunk=128 的缓存由1完整+1距离+1空缺变为1完整+2距离后缀，实际缓存存储仍为1032192字节；M=1024/128 路径保持。实际三层 EncoderStage B=2、M=12、chunk=4、2016字节缓存中，EC-169→170 范数向量数前向288→192、含完整 residual checkpoint 重放384→192，FP32/CPU BF16 输出逐元素一致、输入/参数 VJP 与 RNG 对照通过。新增2项专项、扩展原预算专项，最终20项定向 CPU 测试全部通过（13.629秒）。未改变正式参数、配置、模型/数据文件契约；减少范数向量不等于整体加速或显存改善，目标 Windows/CUDA BF16、真实工业数据及累计待验集中完成。

- `rgformer/attention.py`：新增 `_AttentionSuffixDistanceChunk`（独立连续 FP32 距离存储 `[B,Q,K-start,1]`），原 `_AttentionDistanceSegment` 记录其实际 key 起点，`_AttentionMirroredChunk` 可持有当前行的后缀。`_compact_distance_count` 在完整优先选择后以主机整数计算原完整距离行数与对称后缀方案可覆盖行数；仅当规则等长分块数2–8、严格新增覆盖时使用后者。完整块优先保证已缓存行前缀连续；每个紧凑块只直接计算真实后缀，不先分配完整距离再切片。缓存视图和镜像计划不增加 backing storage。整行距离从前缀源的相应列区间转置恢复，局部偏移 `start-key_start` 正确；本行后缀直接复制，空缺仅在未覆盖 key 区间调用原 norm。原有几何方向、mask、MLP、SDPA 与原完整查询 partition 不变。
- `_prepared_static_chunk` 统一解析完整/原距离/后缀/空缺槽；显式把同一 immutable plan 交给原非重入 checkpoint。紧凑路径全缓存时仍保留前缀来源描述（无额外几何 tensor），无缓存或旧全缓存保持旧路径。原静态身份、live 回退、多消费者资格及每次 encode 生命周期保持。
- 正式默认 B=1、M=384、Q=128：原1完整块835584字节、1整距196608字节；现1完整块835584、后缀128×256×4=131072、后缀128×128×4=65536，合计1032192字节，原3块均有距离来源。准备 norm 向量总数98304；含三层前向由 EC-169 的147456降至98304，含三层全部重放理论196608→98304。默认 B=1 M=1024/128 策略不变（分别两整距和一完整），范数向量数与 EC-169 相同。实际 CPU 核对默认形状的缓存类型和 backing storage，以上默认工作量是形状推导，不是默认整网运行或 CUDA 性能实测。选择标准是覆盖增加而非总字节必然下降；其他合法形状可能在原预算内持有更多字节。镜像复制/非连续访存与 descriptor 重建仍有成本。

### 实际 CPU 证据

Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL threads=1。首轮6项定向测试通过；扩展默认容量预算验证后，最终 `unittest -v` 20项（0失败、0错误，13.629秒，进程退出0）。解释器启动的容器内置 spreadsheet warmup 提示与模型无关，测试实际执行且通过。

- `tests.observation_encoder.TestSpatialAttention.test_compact_static_distance_suffix_geometry_and_replay`：B=2、M=12、Q=4，多个精确预算和一字节不足、只距离、混合完整/后缀、空缺/全缓存、±1e30、次正规、signed zero、重复点、NaN padding、全空样本；重建的四通道逐位和真实 mask 与直接 FP32 一致，actual backing storage 精确，缺失区间范数计数正确。实际独立 SpatialAttention 的全流式、EC-169、EC-170 FP32/CPU BF16 前向、梯度和 RNG 对照通过（含原 query block checkpoint），并核对不同对象/alias/mask/partition 和 live 坐标回退。
- `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint`：真实三层 EncoderStage，B=2 M=12 Q=4，2016字节同预算，原完整+整距+空缺对比新完整+两后缀。三种生产路径流式/EC-169/EC-170 范数向量数前向864/288/192、含完整 residual checkpoint 重放1728/384/192。输出逐元素一致；全参数和输入梯度按原容差一致、空样本/padding 零、RNG 一致，同一次 layout 跨三层及重放复用。
- 最终回归入口：`python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_compact_static_distance_suffix_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation`。原预算测试扩展默认1024/384/128形状及紧凑类型计数，旧不规则/碎片路径专项保持。

### 未完成验收

未重跑完整 `test_core`、observation_encoder 整模块、training_engine、CLI。目标 Windows/Python3.11/CUDA BF16、真实数据与 P5 未提供，设备 norm 不同布局的末位/FTZ、实际额外 copy 与同步、目标吞吐/峰值以及真实学习不能用 CPU 对照代替。全部待验累积至 DEFERRED_VALIDATION.md，按 README §7 / DESIGN §11.2 统一完成，不要求用户本轮分散验证。


## EC-169 · Encoder 静态同集合 Attention 反向边距离复用

**状态：** 生产功能优化完成。输入基线 v4.1.168 / Git `026aa74cb14e31319dd929730b0c64e13d7ca417`，输入 ZIP SHA256 `2c7388d92aa7106869209a69b50aca02f5022b42b2c49f297a732d641ee46aa0`。
本轮自主选取 EC-168 在实际同集合 Attention 未缓存查询块中重复计算已缓存反向边距离的问题。属于不改变模型数学的有界资源优化，不是新的网络或已证明的工业训练缺陷。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，EC-169 保持 EC-168 原有完整块优先、独立 FP32 距离二级缓存和单集合 1 MiB 预算。对尚未入选的原 query_chunk，使用同一静态有序锚点集合已缓存查询行的反向边距离：欧氏距离对称，但仍直接重建原方向 Δxyz 与真实边 mask，仅对没有缓存来源的 key 区间计算原稳定 FP32 spatial_norm。完整缓存的距离通道只建立已预算存储的视图，独立距离缓存直接引用，不新增持久张量存储；连续空缺合并为区间，计划超过8个区间则回退 EC-168 原整块范数，避免合法极小 query_chunk 引入无界零散复制。原四通道描述符按当前块一次构造，所有 key、独立 learned bias、Q/K/V、SDPA、autocast、Dropout/DropPath、RNG、live 坐标 VJP、padding 和非重入 checkpoint 保持，不修改参数、配置、模型文件或数据 schema。真实三层 EncoderStage B=2、M=10、chunk=3、1600字节缓存的 EC-168→EC-169 稳定范数向量数前向320→194，含完整 residual checkpoint 重放500→248；CPU FP32/BF16 前向一致，输入及参数梯度、RNG 对照通过。新增直接几何与存储专项一项，扩展真实三层专项并保留既有回归；本轮最终定向 CPU 11项全部通过（15.314秒）。向量数减少不等于时间或峰值显存改善；目标 Windows/CUDA BF16、真实数据及全部原有效待验集中完成。

- `rgformer/attention.py`：新增私有 `_AttentionDistanceSegment` / `_AttentionMirroredChunk`，在原缓存选择之后建立同一 key 顺序的镜像距离区间计划。缓存拥有的 tensor 保持不变，full 行的 `features[...,3:4]` 仅是已有 backing storage 视图；缺失行连续区间合并。计划超过8个区间则保留既有完整/距离缓存、缺失块回退整块范数；全缓存或无缓存时不建立镜像计划。只有原静态同集合、坐标/mask/partition 身份条件成立时才消费。每个缺失块直接按原方向生成 `delta` 和真实边 mask，一次分配当前块四通道输出；从已有反向边取标量距离，未知区间使用原 `spatial_norm`，逐段写入对应 key 位置。禁止把反向位移取负作为原位移的替代；live 坐标不 detach、不使用镜像，保留原连续 VJP。
- 原 `SpatialAttention` 只为合格空缺块将不可变镜像计划作为显式 checkpoint 参数；缓存行已有引用，不新增持久几何数组。不改变 Encoder 的作用域、缓存字节策略或其他模块的数学和接口。缓存仅供静态坐标，切片 copy 与临时 FP32 描述符在该块内消费。
- `tests/observation_encoder.py`：新增 `test_static_mirrored_distances_exact_directed_geometry_and_storage`，扩展 `test_encoder_stage_mixed_static_distance_chunks_with_checkpoint`，以仅禁用镜像计划的 EC-168 生产路径为独立对照（原两个缓存 tier 完全相同）。

### 实际 CPU 证据

Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable；OMP/MKL threads=1。最终 `unittest -v` 11项通过、0失败、0错误（15.314秒）。首次扩展测试运行中 EC-168 对照 patch 未接入 `with`，导致对照仍执行新实现并报告194≠320；修正测试接线后全组通过，未修改生产逻辑来迎合错误期望。之后补齐碎片化计划防御和直接测试，最终再次执行11项全部通过。解释器启动的环境内置 spreadsheet warmup 提示与模型无关，测试进程实际退出0。

- 直接几何：预算0/80/340/1360/1600/3400字节，覆盖无缓存、短尾 distance/full、非相邻完整缓存、混合缓存、全缓存；±1e30、次正规、签名零、重复点、NaN padding、全空样本，镜像重建四通道 FP32 与原直接构造按 int32 位模式一致，真实边 mask 一致；镜像引用的 storage 地址均属于原有缓存，未增加 backing storage。B=1、M=33、chunk=1、10块完整缓存的碎片化计划触发回退，原缓存不丢弃。
- 真实三层 EncoderStage B=2、M=10、chunk=3、混合缓存1600字节，原 query 分区 3/3/3/1。完整块0、3，距离块1，缺失块2；原缓存准备计算140个向量，缺失块原来每层60个，现仅未缓存3个 key×3个 query×B=2，即18个。前向含准备 320→194，完整 residual checkpoint 前向+重放 500→248；稳定范数调用次数分别保持6和9（变化是每次工作量）。同一 cache storage、相同层独立 learned bias、输出逐元素一致，原输入及参数 VJP 按原正式测试容差、RNG 均通过；该小容量真实模块不是默认整网性能测量。
- 直接相关测试实际列表：
  - `tests.observation_encoder.TestSpatialAttention.test_static_mirrored_distances_exact_directed_geometry_and_storage`：PASS
  - `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint`：PASS
  - `tests.observation_encoder.TestSpatialAttention.test_static_distance_chunks_exact_storage_identity_and_fallback`：PASS
  - `tests.observation_encoder.TestSpatialAttention.test_partial_static_pairs_preserve_partition_rng_and_backward`：PASS
  - `tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint`：PASS
  - `tests.observation_encoder.TestSpatialAttention.test_static_attention_pairs_budget_identity_and_live_fallback`：PASS
  - `tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse`：PASS
  - `tests.observation_encoder.TestSpatialAttention.test_same_set_attention_requires_identity_not_storage_or_equal_masks`：PASS
  - `tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention`：PASS
  - `tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy`：PASS
  - `tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation`：PASS

### 资源边界与目标待验

原默认 B=1、chunk=128、M=1024/384/128、深度2/3/4 的缓存内容保持 EC-168 的2距离块/1完整+1距离块/全部1完整块，实际预算仍为1048576/1032192/278528字节。按原形状推导含准备前向范数向量数 EC-168→EC-169 分别为1835008→1441792、245760→147456、16384→16384。此处为理论工作量而非真实默认整网运行、耗时或显存证据。镜像转置读取、非连续 delta 切片、多个 copy 及最终特征初始化均有资源成本，可能抵消局部范数节省；8区间上限是内部工程策略、并非正式容量或精度限制。设备 norm 后端及 FTZ、非连续访存与 allocator、原生 SDPA、实际学习仍须目标设备实测。

未重跑完整 `test_core`、完整 `observation_encoder`、训练/部署 CLI；无目标 CUDA、真实工业数据或目标 Windows 环境。原设计/数据/整体施工规范、正式和 smoke 配置、全部历史有效待验及实际证据保留；按 `DEFERRED_VALIDATION.md` 和 README §7 统一完成，不要求用户本轮分散验证。

## EC-168 · Encoder 静态同集合 Attention FP32 距离二级有界复用

**状态：** 生产优化完成。输入基线 v4.1.167 / Git `9c3c3afa04fb86a00e10e00882c4573a775e445f`，输入 ZIP SHA256 `431fb98648193cc0d79e1dddf5cbda9ece28afde00e8116be959e4c1465e1164`。
原 EC-167 在完整查询块超预算时重建全部几何。本 EC 自主选择该实际资源机会；不是设计数学错误或新增网络算法，依据 DESIGN §3.3 / §8.3 / §9.2。

### 生产实现

- `rgformer/attention.py` 新增内部 `_AttentionDistanceChunk`，沿用 `_StaticAttentionPairs` 的原分块槽位与现有 `AttentionKeyLayout` 字段。先按 EC-167 的完整块策略（每边 17 字节）分配，再对空槽按原查询顺序选取可容纳的完整 FP32 距离块（每边4字节）。两级均允许短尾独立入选；即使最短距离块也超预算，完全沿用流式路径。不重新切 SDPA query，不裁剪 key，不以 FP16/BF16 替代 FP32 距离。策略优先保留已有完整缓存，不声称对任意后端和容量最优。
- 提取 `_spatial_edge_delta`，保持原 FP32 位移表达式、真实边 mask、无效位置在范数前归零。距离层仅直接保留 `spatial_norm(delta, keepdim=True)` 的独立新结果，不创建完整描述符再切片，避免因视图持有四通道存储。消费端仅重建原 delta/mask、拼接原距离，然后走独立 learned bias、全 key SDPA、原投影及 dropout。完整块与流式块保留原路径。
- 仍严格要求相同 xyz/mask 对象、原已准备 key 位置对象、相同 query_chunk、无 live 可微坐标；不 detach。Encoder 仍只为至少两个启用空间偏置消费者懒准备；原运行时 layout 随非重入 checkpoint 显式传递，距离块重放不再计算范数，不增加模型级或跨 encode 状态。参数、buffer、配置、state_dict、checkpoint、JSON/PLY schema 均未修改。

### 实际 CPU 功能证据

1. `test_static_distance_chunks_exact_storage_identity_and_fallback`：B=2、M=7、chunk=3、预算224，仅距离槽 `[distance, None, distance]`；实际 storage 224 字节（含 padding），与原描述符 FP32 位模式相等。预算56仅尾块，55完全流式；真实 SDPA key 容量/原 query 分块、FP32/CPU BF16、dropout/RNG、输入与参数 VJP、混合 NaN padding/重复点/全空样本、inference_mode、异源查询/mask/partition 回退、live 坐标反向通过。
2. `test_encoder_stage_mixed_static_distance_chunks_with_checkpoint`：真实三 GRC Block EncoderStage，B=2、M=10、chunk=3、人工预算1600。EC-167 等价布局 `[full, None, None, full]` 实占1360字节；EC-168 `[full, distance, None, full]` 实占1600。实际 patch 原 `spatial_norm` 计数（含准备）全流式 / EC-167 等价 / EC-168 前向 `12 / 8 / 6`，完整残差 checkpoint 前向和重放 `24 / 14 / 9`。FP32/CPU BF16 输出逐元素一致，参数/输入梯度按原专项容差一致，Dropout/DropPath RNG 相同，同一 layout 贯穿重放；真实 mask/重复点/NaN padding/空样本隔离通过。
3. 原预算专项更新为同时检查完整/距离/流式槽及实际 backing storage，保留 EC-166/167 原几何、分块、身份及梯度测试。Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS threads=1，以下 10 项定向 CPU 回归同一进程全部通过，0失败/错误（7.148秒）；启动时有与 RGFormer 无关的 spreadsheet runtime 警告，退出码0。

```text
tests.observation_encoder.TestSpatialAttention.test_static_distance_chunks_exact_storage_identity_and_fallback
tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_mixed_static_distance_chunks_with_checkpoint
tests.observation_encoder.TestSpatialAttention.test_static_attention_pairs_budget_identity_and_live_fallback
tests.observation_encoder.TestSpatialAttention.test_partial_static_pairs_preserve_partition_rng_and_backward
tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint
tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention
tests.observation_encoder.TestSpatialAttention.test_invalid_spatial_edges_do_not_contaminate_backward
tests.observation_encoder.TestSpatialAttention.test_same_set_attention_requires_identity_not_storage_or_equal_masks
tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse
tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation
Ran 10 tests in 7.148s: OK
```

### 默认容量局部证据及边界

使用实际 CPU 独立 SpatialAttention（B=1、宽度8、heads=2、head_dim=4、query_chunk=128、实际默认 bias hidden 配置），各容量使用与默认 GRC 深度相同的独立消费者数量、NaN padding 与重复点。三个路径逐元素输出相同；下表总次数为实际消费 `spatial_norm` 调用数加一次性缓存准备块数（EC-167 等价布局由新布局去掉距离块获得，保留原完整块选择）。

| M / 读者数 | 全流式范数次数 | EC-167 等价 | EC-168 | 新缓存实际 storage |
| --- | ---: | ---: | ---: | --- |
| 1024 / 2 | 16 | 16 | 14 | 1048576 字节，前2个距离块 |
| 384 / 3 | 9 | 7 | 5 | 1032192 字节，首完整块835584+次距离块196608 |
| 128 / 4 | 4 | 1 | 1 | 278528 字节，完整块 |

这不是正式默认宽度完整 Encoder、训练吞吐或峰值显存测量。距离路径仅免原稳定范数，仍重建位移/mask 与完整描述符；新增常驻距离存储可能抵消重算收益，预算不包含计算临时工作区、Python元数据、allocator 对齐及其他集合累计持有。目标 GPU 不承诺加速，不将调用减少当作学习质量证据。

本轮未重跑全量 `test_core`、完整 `tests.observation_encoder`、完整 training_engine/CLI、TensorBoard/第三方 PLY 或真实工业数据库。目标 Windows/Python3.11/CUDA BF16、实际默认容量/allocator/吞吐、真实训练与正常 EOS 及 EC-01～167 全部有效待验保留至 `DEFERRED_VALIDATION.md`；此前 CPU 历史证据不是本轮重跑结果。未产生训练权重。


## EC-167 · Encoder 静态同集合 Attention 原查询块有界部分复用

**状态：** 生产优化完成。源版本 v4.1.166、Git `104d4548c54e9fb89d0b98d494c6229645847092`，输入 ZIP SHA256 `041987c3759371d180f0d7640a0b7e94036f06a12022aaf82d42115fe1a10369`。依 DESIGN §3.3 / §8.3 / §9.2 保留原空间 Attention 数学及合法配置；EC-166 原整集合缓存超预算时一律放弃，本轮将该性能机会限定为完整查询块的预算内部分重用。不是新算法分支，也不宣称旧实现数学错误。

### 生产实现与资源界限

- `rgformer/attention.py`：`_prepare_static_attention_pairs` 对原 query_chunk 切分中每一块按 `B×当前Q×K×(4×4+1)` 字节计算真实 FP32 几何描述符及 bool 有效边占用；按查询顺序缓存能装进剩余 1 MiB 的完整块，未缓存位置保留 `None`，末尾较短的块允许在前方完整块超预算时单独缓存。即使满集合超预算，也不创建新的 SDPA 子块、不裁掉 key、不改变查询次序或最终 dropout 消费。整块不可容纳时仍完全流式；缓存部分仅作被动显式输入，没有模型级或跨 encode 持久状态。
- `SpatialAttention.attend_projected` 按原分块索引读取非空缓存块；缓存缺口照常运行 `_spatial_edge_features`；两种路径共用原 FP32 描述符构造、真实边屏蔽、独立 learned bias MLP、SDPA、原生 autocast、投影与 Dropout/DropPath。仍必须满足同一 xyz/mask 对象、原 key 位置与 mask 身份、完全相同 query_chunk，且不允许缓存 live 可微坐标；非重入 checkpoint 显式携带被缓存的块，不捕获可变 holder。原 `AttentionKeyLayout` 字段数量、所有配置与 state_dict/checkpoint/JSON/PLY schema 不变。
- 真实原/新 CPU 3块同集合 EncoderStage（B=2、M=7、chunk=3、人工 1000 字节预算，分别缓存第0及末尾第2块）中，静态几何调用前向 `9→5`、完整残差 checkpoint 前向和反向重算 `18→8`。两项新增专项覆盖实际 FP32/CPU BF16 输出、模型和输入 VJP、padding NaN、空样本、重复点、逐块 SDPA/RNG、动态部分回退、查询/掩码对象与 partition 身份、合法预算及短尾块独立入选；原测试同步维护整/部分/全回退预算断言。数值逐元素对照与功能回归通过。
- 正式 B=1、M=384、query_chunk=128 单块占 `1×128×384×17=835584` 字节，1 MiB 预算可保留首块。另以真实 CPU B=1、M=384、宽度8、3个独立 SpatialAttention 调用，同一组静态 xyz/mask 实际观测原/新构造 `9→7` 次，缓存槽位 `[True, False, False]`，3组输出逐位相同，缓存实占835584字节；这不是正式默认宽度192的完整 Encoder/训练性能测试。默认3个 GRC 偏置块采用相同形状时理论构造次数同为 `9→7`。M=1024 同块需2228224字节，不能装入预算，保持全流式；M=128 描述符与 mask 共278528字节，仍整集合共享。多个 stage/集合的累计持有量、临时工作区及 CUDA 设备 allocator 不在单集合上限内；实际吞吐/峰值是否受益须实机测量，不承诺加速。

### 本轮实际 CPU 回归及未完成项

Linux CPU / PyTorch 2.10.0+cpu，`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`。以下10项定向真实测试在一个 unittest 进程中全部通过、0失败/错误（20.218s）：

```text
tests.observation_encoder.TestSpatialAttention.test_static_attention_pairs_budget_identity_and_live_fallback
tests.observation_encoder.TestSpatialAttention.test_partial_static_pairs_preserve_partition_rng_and_backward  [新增]
tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse
tests.observation_encoder.TestObservationHierarchy.test_encoder_stage_partial_attention_pairs_with_checkpoint  [新增]
tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy
tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation
tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention
tests.observation_encoder.TestSpatialAttention.test_invalid_spatial_edges_do_not_contaminate_backward
tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_formal_supervision
tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks
Ran 10 tests in 20.218s: OK
```

进一步尝试整个 `tests.observation_encoder` 模块，已逐项输出的早期测试均通过，`test_cuda_bf16` 因无目标设备跳过；执行在既有 `test_static_message_geometry_reuse_real_encoder_gradients` 附近超过本地命令时间限制，整个模块**未完成**，不将其标记为通过或视作新代码失败。未重跑完整 `test_core`、整套训练 CLI、TensorBoard/PLY 第三方读回及真实数据库。未产生/修改模型训练权重。目标 Windows/CUDA BF16、实机 allocator/峰值、缓存显存和实际性能、真实工业训练、正常 EOS 及 EC-01～166 所有有效待验继续集中保留。


## EC-166 · Encoder 静态同集合空间注意力逐边几何有界复用

**状态：** 生产功能优化已实施，两个新增专项及直接相关回归通过。本 EC 由上一轮已建立的同集合 key 布局机制接续，针对实际重复构造的静态逐边几何；不是新的模型数学或技术规范变更。

输入 v4.1.165 / Git `0b676ff3923b30e30801073dd5750d6115316361`，输入 ZIP SHA256 `8c06b0d86c7131be1ba62c3b453589686feefbce086c125779c82b4b57b5f6fe`。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，在 EC-165 key 布局复用基础上，仅对一次 Encoder 编码中同一有序静态 xyz/mask 集合、至少两个启用空间偏置的 GRC Block，以原 attention_query_chunk 划分共享 FP32 Δxyz、距离及真实边 bool mask。按完整分配容量 B×M×M×17 字节判定单集合 1 MiB 缓存预算（含 padding）；超限、live 坐标、无偏置及单偏置消费者保留原流式计算，不通过 detach 获取资格。每块独立 Q/K/V、学习型偏置 MLP、全 key SDPA、Dropout/DropPath、无效边隔离及原生 autocast 保持。不可变描述符显式传入原 checkpoint 帧，不在 module、跨集合或跨 encode 保存，不增加参数、buffer 或配置；AttentionKeyLayout 仅增加一个带默认 None 的运行时字段，权重及文件 schema 不变。真实五 stage 六块小容量对照中逐边准备按集合 16/8/4 分别由 8/2/2 降至 4/2/1（总12→7），缓存集合 checkpoint 反向不再构造；FP32/CPU BF16 前向逐元素一致，梯度及 RNG 对照通过。正式 B=1 默认容量1024/384/128、深度2/3/4、query_chunk=128 时，前两级超预算保留流式，第三级逐边准备由4次降至1次，静态描述符与掩码共278528字节（272 KiB）；该结论为路径与张量大小推导，不是默认整网吞吐或显存实测。缓存可能延长几何持有生命周期，1 MiB 是单集合描述符上限，不是累计显存或临时算子上限。

- `rgformer/attention.py`：将原来的 FP32 位移、距离及真实边 mask 构造抽成同一个内部实现；静态有界准备与原流式路径共用它。`_StaticAttentionPairs` 只保存同一布局的 positions/mask 身份、原 query 分块及只读的描述符 tuple。`SpatialAttention` 仅在 query/key 坐标与 mask 身份、布局 positions/mask 身份及分块一致时读取缓存；逐块原有的 MLP、SDPA 和投影独立执行。dummy key 始终不是真实几何边；NaN padding 在原来的位置清零。
- `rgformer/encoder.py`：构造阶段规划每个连续容量组中真正启用空间偏置的消费者数。单次 forward 的 `_SharedEncoderAttention` 在第一个偏置消费者处尝试一次有界准备；同组多个偏置块共享，关闭偏置的块只拿 mask-only 布局。不同降采样集合重新建立 holder；独立 EncoderStage 同样支持本 stage 多块。训练 checkpoint 显式接收不可变布局或对应 query chunk，重放不捕获可变缓存。live 坐标保留原 autograd 路径。
- `tests/observation_encoder.py`：新增 `test_encoder_static_attention_pair_geometry_reuse` 和 `test_static_attention_pairs_budget_identity_and_live_fallback`；比较保留 EC-165 key 布局但关闭本轮逐边复用的真实生产路径。覆盖有重复点、padding 及全空样本的 Stem/Encoder，多同容量 stage、不同通道宽度与混合偏置、独立降采样、单偏置消费者、FP32/CPU BF16、全残差及分块 checkpoint；直接验证完整预算、不同 query/mask 身份和分块回退、live 坐标及梯度。

### 实际 CPU 证据

环境：Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False；`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。两组 `python -m unittest -v ...` 共 11 项通过、0 失败、0 错误（8 项 13.482 秒，3 项 14.287 秒；合计 unittest 计时 27.769 秒）。解释器启动时环境自带 spreadsheet warmup 报出无关提示，实际两组测试均以退出码 0 完成；未改变模型实现或以该提示代替测试结论。

直接专项与原注意力回归：
- `tests.observation_encoder.TestObservationHierarchy.test_encoder_static_attention_pair_geometry_reuse`：PASS
- `tests.observation_encoder.TestSpatialAttention.test_static_attention_pairs_budget_identity_and_live_fallback`：PASS
- `tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy`：PASS
- `tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation`：PASS
- `tests.observation_encoder.TestSpatialAttention.test_direct_full_key_and_gradient`：PASS
- `tests.observation_encoder.TestSpatialAttention.test_invalid_spatial_edges_do_not_contaminate_backward`：PASS
- `tests.observation_encoder.TestSpatialAttention.test_attention_query_checkpoint_matches_whole_attention`：PASS
- `tests.observation_encoder.TestSpatialAttention.test_same_set_attention_requires_identity_not_storage_or_equal_masks`：PASS

双记忆与正式多板监督回归：
- `tests.dual_memory.TestDualMemoryIntegration.test_checkpoint_rng_gradients_and_chunks`：PASS
- `tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_formal_supervision`：PASS
- `tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_key_layout_reuse_in_formal_multiplate_training`：PASS

### 边界与继续验收

这不是已证明的默认整网速度提升；缓存以额外持有的静态几何换取重复计算消除。预算仅对描述符和真实边 mask 生效，多个集合的累计保存及 learned MLP/SDPA 中间张量另计。正式 Windows/CUDA BF16、不同容量及批量、默认整网峰值显存/吞吐、真实数据学习、正常 EOS、真实 TensorBoard/第三方 PLY 等集中保留在 DEFERRED_VALIDATION.md。未重跑全部 test_core 或完整 CLI/training_engine。原技术设计、数据契约、整体施工方案和正式/smoke YAML 不变。


## EC-165 · Encoder 同一有序观测集合的空间注意力 key 布局跨 GRC Block 复用

**状态：** 生产功能改进已实施，两个新增专项及直接相关回归通过。原正式施工方案未指定本 EC；基于当前实际 Encoder 路径选择重复静态输入消除，不声明旧路径存在数学错误。
输入 v4.1.164 / Git `de9d8d5782e4c2a735b8db2d76099aa72ca68ea9`，输入 ZIP SHA256 `c31ba8754489aa662530da1d2e73bea50d54c1988d02f21a0d4ea267eb695928`。

### 生产实现

依据 DESIGN §3.3 / §8.3 / §9.2，Encoder 在一次前向内按连续同容量且实际保留同一 xyz/mask 对象的 stage 组，仅为至少两个全局 Attention 消费者准备一份 key 有效性、安全掩码及按需 FP32 屏蔽坐标。跨容量采样切换新布局；独立单块、无 Attention、全组关闭空间偏置均保留必要的最小路径。混合空间偏置按组内启用消费者的并集准备坐标，关闭偏置的块只接收 mask 布局。各块独立的特征、Q/K/V、空间偏置 MLP、全 key SDPA、真实边 mask、Dropout/DropPath、分块和原生 autocast 不变；非重入 checkpoint 显式接收原 live 布局，不闭包捕获可变 holder，不 detach 连续坐标。无模型参数、buffer、配置或文件 schema 改动，不缓存完整逐边几何或注意力矩阵，不跨 encode 保留布局。实际七块四 stage、三有序集合 CPU 专项的布局准备由7次降至3次，checkpoint 反向不增加共享准备次数；正式默认九块三容量按路径推导为9→3（非默认容量实测）。布局持有周期改变及共享节点梯度累加舍入可能影响实际资源和末位精度，不承诺整网峰值、吞吐或学习收益。本轮新增两项专项，直接相关9项 CPU 测试全部通过（30.877秒，0失败/错误）。

- `rgformer/encoder.py`：新增仅供单次编码编排的 `_SharedEncoderAttention`；第一次真实使用时才建立布局，检查原始 xyz/mask 对象身份，按需要提供带/不带坐标的两个共享视图。`Encoder` 构造时只记录各连续容量组的实际注意力消费者数与空间偏置需求，forward 在首次 stage 或跨容量采样时建立新组；`EncoderStage` 独立调用同样支持本 stage 多块复用。`GRCBlock` 将不可变 `AttentionKeyLayout` 传入现有全局 residual、独立 attention checkpoint 或分块 checkpoint 路径，参数、学习型投影及计算顺序保持。无新增跨样本 cache。
- `tests/observation_encoder.py`：真实 Stem/Encoder 4 stage、7 GRC，含相同容量不同宽度、混合偏置、全组关闭偏置、重复点、NaN padding、FP32 及 CPU BF16 checkpoint；与关闭共享的原生产路径比较各级输出、输入及全部参数梯度、RNG、实际准备次数与布局身份。另一专项验证独立 Encoder 的 live FP32 坐标与特征、冻结参数、全空样本、禁用 attention stage、无/单消费者、inference_mode 及新 encode。初次测试误将 stage depth=0 作为正式输入，被原配置验证正确拒绝；将测试改为合法 depth=1 且关闭全局 Attention，无生产配置变更。
- 正式默认 stage 深度2/3/4，容量1024/384/128，理论 key 准备次数9→3；本轮仅测小容量路径，不作默认模型性能结论。共享仅为 O(BM) 布局，不改变每块逐边计算或增加 O(BM²) 持久缓存。

### 实际回归

```text
python -m unittest -v \\
  tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_reuse_real_hierarchy \\
  tests.observation_encoder.TestObservationHierarchy.test_encoder_attention_layout_live_coordinates_and_isolation \\
  tests.observation_encoder.TestObservationHierarchy.test_max_k_source_identity_and_fixed_capacity \\
  tests.observation_encoder.TestObservationHierarchy.test_grc_chunk_checkpoint_single_chunk_and_live_geometry_fallback \\
  tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints \\
  tests.observation_encoder.TestObservationHierarchy.test_checkpoint_and_runtime_chunks \\
  tests.observation_encoder.TestSpatialAttention.test_same_set_attention_shares_live_preparation_and_replay \\
  tests.observation_encoder.TestSpatialAttention.test_same_set_attention_requires_identity_not_storage_or_equal_masks \\
  tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_formal_supervision
Ran 9 tests in 30.877s
OK
```

本轮未重跑完整 test_core、training_engine 或 CLI；目标 CUDA BF16、默认容量实际资源、完整训练学习及旧待验保留于 DEFERRED_VALIDATION.md。测试环境为本次 Linux CPU 诊断环境，不替代正式目标环境验收。

## EC-164 · Structure Encoder 与 Decoder 同源 Observation Memory 输入跨模块复用

**状态：** 生产实现完成；两项新增专项及直接相关回归通过。原正式整体方案未预设本 EC 的具体内容；本轮依据真实生产编码路径选择重复准备消除，不声明旧实现存在数学错误。
输入 v4.1.163 / Git `0d8a740a17a8b1948695336135e6212c5a8cbd8e`，输入 ZIP SHA256 `511970a266ceb90007260ffc94c9b74e2ca347e030f112e78609da98d0cc72bc`。

### 生产实现

依据 DESIGN §3.5 / §4.4 / §8.3，RGFormer.encode 对同一次构建的 Observation Memory 在两个注意力消费者之前仅准备一份保留原 dtype 与 autograd 的屏蔽特征，以及一份 key 有效性与安全掩码。FP32 屏蔽坐标按两侧空间偏置需求的并集准备，关闭偏置的一侧不持有坐标；两侧均关闭时不构造坐标。Structure 的动态 U、Decoder 的逐步查询、每层独立 Q/K/V 与偏置、原生 autocast、真实边 mask、空记忆隔离、checkpoint 与完整跨步梯度均保留。共享仅在本次 encode 内，由明确的同一 MemoryBank 来源建立，不按数值或存储地址判断，不新增持久状态、模型参数、配置或文件 schema。正式默认多层配置中原两个模块各自准备一次，合为一次；默认 FP32 512×256 观测特征少构造一份 512 KiB 局部输入，另有必要的 512×3 FP32 坐标与 mask 准备复用。共享节点可能改变低位梯度累加顺序，更长的特征持有生命周期与实际 autocast、checkpoint 保存/重算策略可能抵消资源收益；不承诺整网峰值或加速。

- `rgformer/model.py`：将观测级构建抽为 `_encode_observation`，保留 `encode_memories` 独立双 bank 接口；`RGFormer.encode` 在实际 observation 生成后用 `_shared_observation_inputs` 产生本次编码私有的两侧 key layout 和一份 live 屏蔽特征，显式传给 Structure 与 Decoder。混合偏置时仅建立必要的坐标，关闭偏置的一侧的 layout 不保留坐标；没有额外的持久状态或 device/host 同步。
- `rgformer/structure.py`：接收可选的原 bank 专用准备输入，单层也可消费外层共享准备；独立调用保留原本多层局部共享和单层自包含路径。连续 U、独立 K/V 和 checkpoint 显式输入保持。
- `rgformer/decoder.py`：复用外层 Observation layout 和特征，Structure Memory 仍独立构建其准备输入。仅收到本次 bank 专用 prepared 输入才使用；通用独立调用保留原 EC-159/160 行为。Memory 仍持有原 bank 与逐层独立 K/V，不新增屏蔽特征字段。
- `tests/incremental_decoder.py`：实际双板正式 N+1 训练，比较独立两模块准备与生产共享路径；两层 Structure、两层 Decoder 的独立8个 Observation K/V Linear 输入对象由2份→1份，反向重放保持相同对象，FP32/CPU BF16、冻结两模块、正式损失、原 observation feature VJP、首板 raw VJP、全部参数梯度和 RNG 对照通过。混合非空/padding、全空样本、NaN 无效行、两侧空间偏置四种组合、单层、连续观测坐标及特征 VJP、独立模块零层防御路径、inference_mode 与新 bank 生命周期通过。更新原 EC-159/160 测试的实际准备计数所有者，保留独立参考路径与原断言价值。

### 实际回归

```text
python -m unittest -v \\
  tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_formal_supervision \\
  tests.incremental_decoder.TestIncrementalIntegration.test_cross_module_observation_inputs_bias_padding_and_lifetime \\
  tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_key_layout_reuse_in_formal_multiplate_training \\
  tests.incremental_decoder.TestIncrementalIntegration.test_shared_fixed_projection_inputs_in_formal_supervision \\
  tests.dual_memory.TestStructureMemory.test_fixed_observation_inputs_shared_across_structure_layers \\
  tests.dual_memory.TestStructureMemory.test_fixed_observation_inputs_disabled_bias_single_and_inference \\
  tests.incremental_decoder.TestIncrementalIntegration.test_fixed_memory_projection_checkpoint_formal_supervision
Ran 7 tests in 29.971s
OK
```

Linux CPU 实际7项通过。首轮四项回归中新增边界测试曾直接用零层构造完整 RGFormer，被正式 ConfigError 正确拒绝；已修正为独立零层 StructureEncoder 防御边界测试，没有放宽配置，最终上述7项通过。宿主解释器启动报告无关 spreadsheet runtime warmup 异常，实际测试进程返回0。未重跑全量 test_core、CLI/training_engine，未实测 CUDA、目标资源或实际工业学习。所有原有效待验及本轮专项统一登记于 DEFERRED_VALIDATION.md。

## EC-163 · 观测记忆同源跨级静态插值计划复用

**状态：** 生产实现完成；两项新增专项及 ObservationMemory 相关 CPU 回归全部通过。原整体施工计划未预设 EC-163 的具体内容，本轮依据真实 Encoder 同源级布局选取可消除的重复几何计算，不声明旧实现存在数值错误。
输入 v4.1.162 / Git `38156b3fc03eb5249a15bbb603d29e87898b1ee1`，输入 ZIP SHA256 `fede699a7e02eb3ece68b5d32b71e07dbbb21b044d12e4e7df0ffd3c84e947b3`。

### 生产实现与边界

依据 DESIGN §3.4 / §8.3，ObservationMemory 在单次构建内按有序源坐标与 mask 的对象身份复用静态插值计划。相同容量的 Encoder stage 可以保留同一 xyz/mask 对象，因此重复的 KNN、精确距离修复、FP32 逆距离权重和有效级布局只准备一次。细源级仍使用采样索引直接 gather；其他级即使与细源级共用坐标，也仍按原插值规则处理。各级独立投影、特征张量、融合权重和梯度保持不变，不按数值相等、存储地址或形状合并不同源，不跨构建保存计划，不新增模型参数、配置或文件字段。真实同容量 Encoder 专项中插值计划构造由2次降至1次，checkpoint 反向不再查询；独立源布局、重复点、空样本、padding、FP32/CPU BF16 与反向对照通过。正式默认不同源容量不因此减少 KNN 次数；目标 GPU 性能及整网学习仍待验。直接相关 CPU 回归16项全部通过（4.877秒）。

- `rgformer/memory.py`：新增 `_prepare_interpolation_plans`，按 `(id(stage.xyz), id(stage.mask))` 在当前构建中共享计划，保持逐级计划元组及 checkpoint 输入语义。细源级固定为 `None`；计划使用现有 `prepare_interpolation`，不重新实现 KNN、权重或数值修复。
- `tests/dual_memory.py`：新增 `test_shared_interpolation_plans_real_encoder_and_checkpoint`、`test_shared_interpolation_plans_identity_fine_source_and_lifetime`。真实同容量 Encoder 前后向与独立计划参考路径对照；覆盖同源身份、别名及同值不同对象、mask 区分、细源级独立 gather、跨 forward 生命周期、真实特征梯度及 checkpoint。

### 实测

`python -m unittest -v tests.dual_memory.TestObservationMemory`：16 项通过，0 失败/错误，4.877 秒，Linux CPU。包含两项本轮新增测试；未重跑全量 test_core、训练 CLI 或目标 CUDA。宿主 Python 启动阶段曾报告 spreadsheet runtime warmup 异常（非 RGFormer 依赖），测试进程退出码为0，不作为项目故障或目标环境验收证据。

### 后续

在目标 Windows/CUDA BF16、真实数据和合法同容量 stage 配置下核查 KNN 计划实际构造次数、分配/峰值、checkpoint、整网梯度和吞吐；默认不同源容量没有计划复用收益，不宣称整网加速或学习改善。保留全部原有效待验和技术规范。

## EC-162 · 同集合 SpatialAttention 的 Q/K/V 输入与 FP32 坐标共享

**状态：** 正式源码整改完成，两项新增专项及真实相关功能回归通过。自主选题依据 DESIGN §3.3 / §3.5 / §8.3 / §9.2。
输入 v4.1.161 / Git `77a2f46dc91ca2ddd0f4ef0f01e5690231079e0d`，输入 ZIP SHA256 `998a490253197735ec22e55d784229cecbfd15edd0c76e013cd601586f9580ff`。

### 原问题与生产实现

真实同集合自注意力原来在 K/V 投影前屏蔽一次特征，在 Q 投影前再独立屏蔽一次相同特征；query/key 的 FP32 坐标同样分别屏蔽。两侧 mask 相同，则每个有效 query 本身就是一个有效 key；全空样本的 query 全部无效。因此原独立屏蔽数学正确，但重复构造相同的输入和 VJP 图。GRC 全局自注意力及 Structure 自注意力均直接使用 SpatialAttention 的同集合接口。

- `rgformer/attention.py`：严格以原特征及 mask 的 Python 对象身份选择共享 Q/K/V 输入，复用 EC-160/161 的 live sanitized features；坐标及 mask 同对象时复用 key layout 的 live FP32 positions。同一 mask 时 active 直接使用原 mask，安全 dummy key 与真实边 mask 仍分别维护。不同对象即使同存储地址或同数值也不合并；不同 mask 不共享两侧准备。外部预投影 K/V 仍由其独立输入决定，不能推断 Q 特征身份。
- 独立学习型 Q/K/V、原生 autocast、所有输出屏蔽、空间 bias MLP、全键 SDPA、分块边界、Dropout/RNG 及原 checkpoint 策略均保持。无 detach、额外持久 cache、参数、buffer、配置、Memory/权重 schema 或模型结构变化。
- 局部专项通过 Linear pre-hook 与实际 attention chunk 参数验证相同特征输入存储2→1、相同坐标存储2→1；原独立路径以不同但同值 mask 对象触发，保持同一原始特征及坐标叶子。默认 Fine GRC 1024×96，单个 batch 每次少构造一份特征及坐标，FP32 特征时按形状393216+12288=405504字节，BF16 特征时196608+12288=208896字节。此为局部准备量估计，不是 saved-tensors/allocator/整网峰值测量；原生 autocast 可能独立转换输入。推理时新共享特征可能保留至整个读操作结束。共享 VJP 可能改变 FP32/BF16 梯度加法舍入，不承诺全域逐位一致或加速。

### 功能证据

- `test_same_set_attention_shares_live_preparation_and_replay`：真实 SpatialAttention，非连续输入、混合 NaN padding、全空样本、重合坐标、完整7键与3/3/1查询块、FP32/CPU BF16、空间偏置开关、冻结、直接/整层/块级 checkpoint；观察 Q/K/V 实际输入身份、相对坐标 live 共享存储、参数/特征/坐标梯度、输出清零及 RNG；CPU 前向逐位一致，梯度按数值容差比较。
- `test_same_set_attention_requires_identity_not_storage_or_equal_masks`：同存储独立 leaf 梯度、相同输入不同 mask、独立预投影 K/V、外部合法 prepared features/layout、inference_mode；真实前向及反向通过。
- 最终源码实际相关回归范围：

```text
python -m unittest -v tests.observation_encoder.TestSpatialAttention tests.observation_encoder.TestObservationHierarchy.test_grc_residual_checkpoints_match_whole_block tests.observation_encoder.TestObservationHierarchy.test_grc_static_chunk_replay_matches_residual_checkpoints tests.observation_encoder.TestObservationHierarchy.test_checkpoint_and_runtime_chunks tests.dual_memory.TestStructureMemory.test_fixed_observation_inputs_shared_across_structure_layers tests.dual_memory.TestStructureMemory.test_structure_residual_checkpoint_matches_whole_layer tests.dual_memory.TestDualMemoryIntegration tests.set_supervision.TestRealSampleSupervision.test_cpu_bf16_checkpoint
Ran 18 tests in 23.932s
OK (skipped=1)
```

17项通过、1项目标 CUDA BF16 跳过，0失败、0错误。包含实际空间 Attention、GRC 整块/分段与静态块重算、观测层级、Structure 固定观测共享及分段重算、双记忆整网 FP32/BF16 和正式 N+1 监督反向。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU 线程2；解释器启动的无关 spreadsheet runtime warmup 警告不影响测试，项目无该依赖。未重跑全量 test_core、完整 CLI/training_engine；目标 Windows/CUDA、真实学习/正常 EOS、TensorBoard/PLY 兼容及实际默认容量资源均继续待验。

## EC-161 · Structure Encoder 固定 Observation Memory 输入跨层复用

**状态：** 已完成正式生产代码，两项新增 CPU 功能专项通过。自主选题依据 DESIGN §3.5 / §8.3。
输入 v4.1.160 / Git `42fb6fea35b74d657dbddc8ef9a1b15a9cc7973e`，输入 ZIP SHA256 `dd94b23f85f3ef8b7a462a5ccf905634a895f77d28f0f07183011a6b7f037fbf`。

### 生产问题及修复

原结构编码各层在读取固定 Observation Memory 时重复屏蔽原始特征、计算 key 有效性/安全掩码及 FP32 key 坐标，每层独立 K/V 投影原本正确。三层真实模型以独立调用原 `StructureLayer` 对照，两个投影共享该层内一份特征，但三层分别产生3份独立存储。原 checkpoint 还会在重放时重复固定输入准备。

- `rgformer/attention.py`：通用 `SpatialAttention.forward` 可接收固定 bank 的 live prepared features/key layout，缺省仍执行原自包含准备；继续每层独立 K/V、输出 mask、原生 autocast、全 key SDPA 和动态 query bias。
- `rgformer/structure.py`：至少两层时在编码开始准备一次观测输入。整层及分段非重入 checkpoint 均显式传入共享张量；不闭包引用变化状态，不改变 CGC 或 Geometry EMA。每层仍根据自身当前 U 计算 query 位置及相对几何、自注意力和最终参考更新，所有梯度保留；空观测分支沿用原有 mask/gate 隔离。零层、单层以及独立 `StructureLayer` 保留原路径。无持久 cache、参数、buffer、Memory schema、配置或正式数学变化。
- 局部形状估算：默认4层、观测512×256 的 FP32 特征输入，每份524288字节，独立屏蔽输入4→1。关闭 checkpoint 时可减少重复保存；启用时需要保留原可重算的共享输入及布局。此估算不是整网峰值/加速测量，实际保存策略、dtype/冻结状态及后端需实测；共享 mask VJP 可能改变 FP32/BF16 的末位加法顺序。

### 功能证据

- `test_fixed_observation_inputs_shared_across_structure_layers`：实际三层 Structure Encoder，独立宽度和显式 head_dim；对照原逐层独立准备。验证每层 K/V 前向仅各一次、共用准备对象及重放身份，原各层 query U 实际更新，输出/损失、观测特征/坐标梯度、参考更新及独立投影参数梯度、全部参数梯度、RNG；含 CPU FP32、CPU BF16、分段和整层重算（含冻结）、混合 NaN padding 与空观测。CPU 输出和损失逐位一致，梯度按原精度容差比较。
- `test_fixed_observation_inputs_disabled_bias_single_and_inference`：零/单/三层及空间偏置开关，实际 inference_mode，无 checkpoint；原独立层路径与新输出逐位一致。两个新增测试共 7.887 秒，通过。
- 直接相关回归实际执行：

```text
python -m unittest -v tests.dual_memory tests.memory_residuals tests.observation_encoder tests.incremental_decoder.TestIncrementalIntegration tests.set_supervision.TestRealSampleSupervision
Ran 89 tests in 151.740s
OK (skipped=4)
```

85项通过、4项目标 CUDA BF16 跳过、0失败/错误。包含双记忆、空记忆残差、Observation Encoder、空间 Attention、Decoder 增量集成和真实 N+1 样本监督/预测头反向。目标 Windows/CUDA、实际资源和真实工业学习未测，全部历史待验保留。环境 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，无 CUDA。

## EC-160 · Decoder 固定双记忆投影输入跨层复用

**状态：** 正式生产源码施工完成；两项新增专项及直接相关 CPU 功能回归通过。自主选题依据 DESIGN §4.4 / §8.3。
输入 v4.1.159 / Git `3496cbe5eb466445a271d47390430793f3bfcf85`，输入 ZIP SHA256 `e210a7d6103aa19f96cf17e2ee57e2e2184012a98592fb70c42396ea84f51742`。

### 原问题与生产实现

EC-159 已把固定双记忆的 key 坐标布局移到序列开始时，但 `MemoryRead.project` 仍在每层独立 `SpatialAttention.project_kv` 内对同一原始记忆特征执行输入 `zero_invalid`。原基线两层实际调用观察到 structure/observation 输入屏蔽各2次。多层训练在关闭 checkpoint 时，相同的特征内容被各层独立 Linear 反向重复持有；启用 checkpoint 时，每层前向与投影重放各自重建此掩码结果。原数学正确，但存在实际重复工作。

- `rgformer/attention.py`：明确分离保持原 dtype 和 autograd 的输入 padding 屏蔽与独立学习型 K/V 投影；通用 `project_kv` 仍为自包含入口。输出 mask 保留（含 Linear bias），不把无效 key 当作有效输入，不修改投影权重或 autocast。
- `rgformer/decoder.py`：在至少两层 Decoder 的 `prepare_memory` 内准备两份 live sanitized features，各层传入相同对象；每层独立 K/V 的非重入 checkpoint 显式接收准备后特征和原 bool mask。梯度经共享 mask 回到原 bank；单层、直接调用、通用注意力及原无图跳过策略保持。不将临时特征增加到 `Memory` 字段，不新增参数、buffer、网络结构/训练配置、文件 schema 或生成上限。保持 EC-159 的 key layout、原历史及监督。
- 共享只针对输入屏蔽，原生 K/V Linear、BF16 autocast 转换和每层不同参数仍各自执行。没有手工转精度、绕过 padding 或 detach。

### 局部资源证据与权衡

使用正式默认六层 Decoder、合成 FP32 observation `[1,512,256]`、structure `[1,64,256]`，在 CPU 上直接执行原逐层投影及新共享路径。Linear forward pre-hook 按存储地址识别独立已屏蔽输入，saved-tensors hook 核对其中实际被 autograd 保存的输入存储（不含其它状态、autocast 转换、权重、K/V 或布局）。

| 固定投影路径 | 独立输入存储数 | 独立输入存储总字节 | 其中保存字节 |
| --- | ---: | ---: | ---: |
| 原逐层，不启用 checkpoint | 12 | 3,538,944 | 3,538,944 |
| 新共享，不启用 checkpoint | 2 | 589,824 | 589,824 |
| 原逐层，启用 checkpoint | 12 | 3,538,944 | 0 |
| 新共享，启用 checkpoint | 2 | 589,824 | 589,824 |

不启用 checkpoint 时局部保存输入减少2,949,120字节；启用 checkpoint 时，新路径需要保留两份原先可重算的输入（合计576 KiB），以避免前后向重复屏蔽。推理模式不将准备输入持有于 Memory。上述实际局部存储证据不是 allocator 峰值或整网显存，也不是目标 CUDA/耗时/学习实测；实际 dtype、冻结、不同模型容量可能改变权衡。

### 功能证据

- `test_shared_fixed_projection_inputs_in_formal_supervision`：真实 RGFormer 三板 N+1 正式监督，CPU FP32、BF16（含不启用/启用 checkpoint）、冻结 Decoder；原每层独立屏蔽参考与新生产路径比较 metrics、全部 raw/EOS、固定 K/V、两份原特征和连续结构坐标/早期预测 VJP、全部参数梯度与 CPU RNG；前向每个独立 K/V Linear 仅一次，所有层及投影重放的输入身份一致，不重复输入屏蔽。
- `test_shared_fixed_projection_inputs_padding_and_frozen_paths`：真实两层固定投影，NaN padding、部分/完全空记忆，FP32/CPU BF16、参数或输入单侧可微、全冻结、checkpoint、推理及单层路径；前后向有效值有限，无效输出及特征梯度为零，独立 K/V 参数梯度保持。EC-115 原 checkpoint 观察测试同时识别新生产投影 frame，其他原测试内容保留。
- 新增两项专项实际通过（8.371秒）。直接相关回归实际执行：

```text
python -m unittest -v tests.incremental_decoder.TestIncrementalIntegration tests.memory_residuals tests.observation_encoder tests.generation
Ran 62 tests in 68.113s
OK (skipped=3)
```

59项通过、3项目标 CUDA BF16 跳过、0失败、0错误，退出码0。Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2。解释器启动出现与工程无关的 spreadsheet runtime warmup 警告，功能测试实际完成并通过；RGFormer 不依赖该运行时。

### 边界及累计待验

共享特征屏蔽节点可改变原 bank 的梯度加法顺序及末位舍入，不承诺所有平台逐位一致。checkpoint 新增局部持有输入及重算/实际性能权衡，需目标 Windows/Python3.11/CUDA BF16、默认容量及真实数据实测。没有运行完整 `test_core`、完整 CLI/training_engine、真实 TensorBoard、第三方 PLY、工业数据训练、正常 EOS/P5/整网资源验收。全部 EC-01 至 EC-159 有效待验继续保留，具体见 DEFERRED_VALIDATION.md。正式技术/数据/整体施工规范及正式与 smoke YAML 原字节保留。

## EC-159 · Decoder 双记忆固定 key 布局跨层跨步复用

**状态：** 正式生产源码施工完成；直接相关 CPU 功能回归通过。自主选题依据 DESIGN §4.4 / §8.3。
输入 v4.1.158 / Git `05c8211c8d5acf975e6ed96a09181c1d71e571b3`，输入 ZIP SHA256 `997210a81a322c47f41949d16ee7f75295f008cf17900f6235ce9421a5d04d72`。

### 真实问题与生产修复

原固定双记忆 K/V 已每层每序列投影一次，但每次 Decoder 读取仍重新归约 key 有效性、构建空记忆安全 key 掩码、屏蔽 FP32 key 坐标。固定记忆在各层、各步与反向重算间不发生变化，此工作可移出逐查询路径，减少重复计算和临时张量，保持正式注意力数学。

- `rgformer/attention.py`：新增 `AttentionKeyLayout` 和 `prepare_attention_keys`，持有 has_key、safe_keys、可选 live FP32 屏蔽 key 坐标。普通 SpatialAttention 在未提供布局时仍按原数学准备；空记忆 dummy key 不进入真实几何边，实际无效 query/key 继续隔离前后向。关闭空间偏置时不准备坐标。
- `rgformer/memory.py`：不可变 Memory 新增两个可选内部布局字段，直接三参数构造仍可用；原始双记忆及各层独立 K/V 保持。Memory 与布局为序列局部对象，不新增持久状态或权重文件字段。
- `rgformer/decoder.py`：编码末准备 Observation/Structure 两份布局；各层和各步显式接收它们，pre-norm、参考 MLP、SDPA 共享同一 key 有效性，反向非重入 checkpoint 接收原布局而非重建。连续结构坐标及原双记忆/历史跨步计算图保持 live；不改变 query 参考、几何偏置、独立学习型 K/V、历史状态、监督、EOS 或配置。
- 两层、三板、N+1=4 的实际正式监督中，原逐读路径16次布局准备，生产新路径2次，反向 checkpoint 不再准备布局。默认6层、100板对应101步，布局准备次数理论上1212→2。这是重复工作次数，不是整网速度倍率或峰值显存测量。

### 功能证据

- `test_fixed_memory_key_layout_reuse_in_formal_multiplate_training`：真实 RGFormer 三板正式 N+1 监督，FP32、CPU BF16 checkpoint、冻结 Decoder；非共享逐读参考与共享生产路径的 loss/metrics、raw/EOS、连续结构坐标/双记忆特征/前序预测梯度、全部参数梯度、RNG 及布局次数核对。
- `test_fixed_memory_key_layout_mixed_empty_and_disabled_geometry`：实际多层增量 Decoder，独立双记忆有效/无效边、空记忆、padding NaN、真实安全 key mask、空间偏置启停、反向 checkpoint、inference_mode；前向与非共享参考一致，有效梯度非零、无效梯度为零。
- 新增两项专项实际通过（7.404秒）。直接相关回归实际执行：

```text
python -m unittest -v tests.incremental_decoder tests.memory_residuals tests.observation_encoder tests.generation tests.set_supervision.TestRealSampleSupervision
Ran 107 tests in 95.375s
OK (skipped=4)
```

103项通过、4项目标 CUDA BF16 跳过，0失败、0错误，退出码0。Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS 线程2。首次回归命令的监督测试类名选择错误，及时终止并更正为实际 `TestRealSampleSupervision` 后执行上述完整回归；不是生产代码故障。解释器启动可能出现无关 spreadsheet runtime 警告，工程不依赖该运行时。

### 边界及累计待验

共享坐标屏蔽节点可改变 FP32 梯度累加次序及末位舍入，不能承诺全部平台逐位一致。两份布局在完整序列期间持有，不能把局部布局次数减少解释为 CUDA/整网峰值显存或实际训练/推理加速。未执行目标 Windows/Python3.11/CUDA BF16、完整 test_core/CLI、真实 TensorBoard、第三方 PLY、工业数据训练及正常 EOS/P5/默认容量资源验收。全部 EC-01 至 EC-158 有效待验继续保留；本轮目标实测项目见 DEFERRED_VALIDATION.md。正式技术/数据/整体施工规范及正式与 smoke YAML 原字节保留。

## EC-158 · 阶段余弦退火末端精度与极小学习率范围保护

**状态：** 正式生产源码施工完成；完整训练引擎 CPU 回归通过。自主选题依据 DESIGN §8.4。
输入 v4.1.157 / Git `d096d4a980661023454d7d37692c2ea291a794e5`，输入 ZIP SHA256 `e27d322929af9a64708f285b5cff39f1cba1976420186536a7c64a94dfd73585`。

### 真实问题与生产修复

EC-158 修复 DESIGN §8.4 阶段余弦退火中 1+cos(πu) 在末端消减有效位、以及先计算半个学习率范围引起的提前下溢。实际 ηmax=.02、U=10**9、W=0、k=U-1、min_lr_ratio=0，旧值为0，新值约4.9348022104e-20；合法极小 host 学习率的部分可表示结果也不再被半范围提前舍入消除。正式调度按整数 elapsed/duration 与 remaining/duration 分段计算半角正弦平方，在接近峰值处保留下降量，在接近下限处保留剩余量；先计算无量纲系数再乘 ηmax。准确保留峰值、阶段末下限、单 update、warmup、模块倍率及实际成功 update 编号，准确中点使用存储 binary64 标量的有理数计算，一阶段至多一次。不改变 AdamW、FP32 参数/状态、Weight EMA、正式配置、网络与文件 schema。新增2项功能测试；完整 tests.training_engine 51项（50通过、1目标CUDA BF16跳过、0失败/错误，18.053秒），含真实小容量多阶段训练及冻结/解冻 EMA。长预算末端测试直接进入原生 AdamW 的单次真实参数更新，并非实际执行十亿次 update。普通调度的末位舍入可不同；不承诺所有 host 极端输入正确舍入或设备原生 AdamW 对任意极小 LR 的可表示性。目标 Windows/CUDA、真实工业学习及所有既有待验集中完成。

`rgformer/optimization.py::stage_learning_rate` 原计算 `minimum + 0.5*(maximum-minimum)*(1+cos(pi*u))`。
长阶段尾部 `cos(pi*u)` 可能先舍入成 -1，导致实际非末次更新提前使用零 LR；
若先把 `maximum-minimum` 减半，合法的最小 binary64 学习率也可能在最终可表示结果之前消失。
采用与正式数学公式等价的半角恒等式，并从整数更新计数直接构造剩余比例，
避免从舍入后的 u 做 `1-u`。峰值附近使用下降比例，尾部使用保留比例，
在最终一步乘以 LR 量纲。准确中点以标准库 `Fraction` 处理有理系数，
包括极小正 ratio 决定半单位舍入方向的边界。原 warmup 计数及执行、U=1、末次下限保持。
不新增依赖、持久状态、设备 FP64 张量或全模型额外工作区。

| 输入（ηmax=.02，W=0，ratio=0，k=U-1） | v4.1.157 | 稳定公式参考 |
| --- | ---: | ---: |
| U=10000 | 4.935789266191648e-10 | 4.935789268445236e-10 |
| U=100000000 | 4.440892098500626e-18 | 4.934802299240724e-18 |
| U=1000000000 | 0 | 4.934802210414284e-20 |

这些是调度器实际复现输入，不代表正式训练预算；默认 YAML 仍为 3000/7000 updates。
原调度的单个公式结果未被用作新算法的唯一参考。

### 功能证据

- `test_cosine_schedule_preserves_long_tail_and_tiny_range`：独立 Decimal 余弦级数参考与有理数精确端点/中点；普通预算、10**9、超过2**53的整数预算、warmup、非零下限、ratio=1、最小 binary64 和极小正 ratio，确认末端非负、单调及正确边界。
- `test_cosine_tail_reaches_native_adamw_group_update`：模拟合法长阶段末次之前的编号，将实际修复后 LR 传入原 `adamw_window_step`；模块倍率、冻结参数、非零 FP32 实际更新、AdamW step 状态均核对。这里只执行一次真实更新，并未运行长阶段全预算。
- 实际运行 `python -m unittest -v tests.training_engine`：51项，50通过、1跳过、0失败、0错误，18.053秒。Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2。含实际 RGFormer 多阶段、冻结/解冻 EMA 及旧 AdamW/EMA 回归。
- 首次专项运行发现独立 Decimal 参考在最小 binary64 的准确半单位上受自身有限精度影响，改用有理数端点/中点参考，并补强生产中点计算后完整模块通过。解释器启动有无关 spreadsheet runtime 警告，测试进程最终退出0；工程不依赖该运行时。

### 边界及累计待验

只修复 host 调度器的消减与提前缩放边界，不承诺全域超越函数正确舍入，
不改变实际原生 AdamW 可表示范围、梯度累积和 EMA 算术。正常预算的计算末位可能改变。
目标 Windows/Python3.11/CUDA BF16 下的实际参数更新、跨阶段调度和训练资源仍待验；
未运行完整 test_core、完整 CLI、真实 TensorBoard、第三方 PLY、工业数据及目标整网性能。
旧 EC-01 至 EC-157 的有效待验与历史证据全部保留。

## EC-157 · Weight EMA 有限恒值免写回与精确归约前置分流

**状态：** 生产源码施工完成，直接相关 CPU 功能回归通过。输入 v4.1.156 / Git `10ba18701083fd44119f9cbd4904477f2d58bf2f`，输入 ZIP SHA256 `006ea22827fcdfdea6b4bab7f4dad6614bf9f15fcec8ed52c47f83555ef30873`。根据 DESIGN §8.3 的 FP32 Weight EMA 与资源契约，选择 EC-153–156 全域精确舍入之后仍对每个正常系数 tile 执行完整原生浮点插值、候选压缩及写回的重复工作。此为数值路径及训练状态资源优化，并非网络数学或配置修订。

### 正式生产实现

- `rgformer/optimization.py`：`_blend_weight_ema_tile_` 先根据 FP32 存储 int32 位模式判断有限、两端合并幅值非零、端点不同及原生例外。位模式相同的有限非零端点数学凸组合等于原端点；+0/+0 保留 +0。完全无差异且无例外的块直接返回，不调用 lerp、整数归约或 shadow.copy_。不依赖 FP32 比较识别次正规数。
- 正常系数下，普通有限不同端点从 shadow 位模式初始化结果，再由原有同指数、同号跨指数、异号局部、宽指数 radix 互斥分流精确写回。没有提前舍入浮点插值，也不跳过一端为零的真实更新。整数内核、工作块、原 binary64 系数和 FP32 目标存储保持。
- NaN/Inf 以及两端均为零且至少一端为 -0 的例外，保留原 tile 形状的原生 `lerp`/乘加及 `where` 选择，再按 int32 位模式选取例外结果；不将例外压缩到另一形状后重新计算，以避免 PyTorch 标量/向量化后端的符号零差别。原极端主系数路径及 decay=0 复制保持。混合例外 tile 仍可能执行原生全形状运算。
- 两个 tile 判定量以 `stack(...).tolist()` 合并主机读取；无候选的正常恒值 tile 不再执行旧4个候选压缩。活跃 tile 增加此前置判定与同步，实际 CUDA 代价需实测。工作区限于 EC-156 外层上限262144元素；没有新增设备 FP64、持久状态或配置字段。
- 私有 tile/wrapper 返回是否需要消费结果；wrapper 不短路后续 tile，完全恒值的 pack 不将临时 shadow_pack 回写到 owned shadow。返回 True 不保证每个舍入结果都不同。raw 不改变，影子对象和存储不替换；冻结状态仍比较实际 raw/EMA，而非按 requires_grad 跳过。warmup、非浮点 buffer、全局更新编号、频率、独立快照、原失败终止及 checkpoint schema 不变。

### 实际功能及局部 CPU 证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2，CUDA不可用。新增 `test_weight_ema_finite_tile_skips_native_blend_and_inert_write` 与 `test_weight_ema_inert_packs_and_lagged_frozen_state`，覆盖原始位模式（含次正规、极大有限、正零）、正常系数 .1/.5/.999、无原生计算的有限混合路径、独立 Fraction 最近偶数参考、同形状原生非有限及符号零、非连续存储、原位身份、完全恒值 pack 免写回、冻结影子追赶、原全局调度和跨 tile 不短路。目标 CUDA 可用时包括实际设备及跨设备分支。既有真实默认 EMA 多阶段冻结/解冻通过。

实际执行：
```text
tests.training_engine.TestOptimization
tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
```
41项通过、0跳过、0失败、0错误，unittest 10.269秒。首次新增测试的 mock 在调用结束后观察到已清空的可变 pack 列表，修正为调用时记录长度；非生产实现缺陷，修正后完整上述回归通过。运行时一次无关 spreadsheet startup 警告不影响结果，退出0。

局部对照：固定 seed=157 的合成 FP32 1024×256 权重块，decay=.999，CPU 两线程，预热后8次配对交错测量，排除输入 clone 的计时；三组均与 EC-156 输出位模式一致：

| 输入 | EC-156 局部中位 ms | EC-157 局部中位 ms |
| --- | ---: | ---: |
| 两端完全相同 | 8.345 | 1.899 |
| 全部近距离扰动（合成） | 21.277 | 17.314 |
| 每8元素仅1元素扰动 | 8.601 | 7.970 |

这是局部合成状态的实测，不是正式训练、真实参数变化比例、GPU 加速或 allocator 峰值。混合例外 tile、主机同步及打包成本可能抵消收益；未优化极端系数的原始预筛。完全恒值的 pack 仍需构造临时 pack 与跨设备传输后才能比较，未承诺免除传输。

### 边界及累计待验

目标 Windows/Python3.11/CUDA BF16、实际 GPU FTZ 与符号零、正常活跃及稀疏活跃 tile 的额外前置同步和例外比例、跨设备传输、实际默认容量训练吞吐/峰值、真实数据学习、完整 test_core/CLI、真实 TensorBoard 和第三方 PLY 均集中待验。当前环境无 CUDA、TensorBoard、plyfile；不降低正式精度或改变正式配置。不宣称所有平台逐位相同或全域资源收益。全部 EC-01 至 EC-156 的有效待验保留；原正式设计/数据/施工方案、YAML、模型参数、训练监督、几何评价、部署规则、依赖和已有测试不变。

## EC-156 · Weight EMA 大状态全链路有界分块

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.3 的 FP32 Weight EMA 状态及资源契约。本轮自主选择上一轮全区间精确舍入之后尚未限制的完整状态分类与设备转换工作量。输入 Git `8707f3abffeb1a0cdbe5f378a78d10911391db7b`，输入 ZIP SHA256 `8b910f68fc1b90803a7425269829130df8d1e9583b370a93db39ced252365120`。

**生产修复。** EC-156 将 Weight EMA 的分类掩码、候选索引、原生浮点中间量及跨设备/异精度 raw 转换纳入独立的 262144 元素外层工作块；原同指数/局部跨指数/精确 radix 工作块保持不变。连续状态使用一维视图分片，非连续状态沿逻辑维递归 narrow，不复制完整状态、不替换 shadow 存储。有限输入仍按实际 binary64 decay 和存储 FP32 端点执行原精确舍入，保留非有限传播、符号零、warmup、更新频率、整数 buffer、pack 和独立快照语义。默认网络 33642375 参数，没有单个状态超过外层上限，因此不声称默认容量提速。实际合法扩宽构造 decoder.ffn.hidden_dim=2048 含18个524288元素状态，共9437184元素；真实首层 gate.weight 的单次外层工作范围524288→262144（两个块），合成 raw 扰动下与原未分块数值内核逐位一致。新增2项 CPU 功能测试，直接相关39项全部通过（8.891秒），含实际默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、跨设备传输、FTZ、分块同步与实际峰值/吞吐、真实工业训练和全部累计待验统一完成。

### 生产实现及功能边界

- `rgformer/optimization.py`：将原完整状态数值函数提取为 `_blend_weight_ema_tile_`，保留其原舍入、候选筛选和原生非有限/零对计算；外层 `_blend_weight_ema_` 在相同形状、独立 shadow/raw 状态上按 `_EMA_STATE_CHUNK=262144` 迭代。合法浮点状态大小不受该限额限制。
- `_ema_state_tiles` 对双连续张量取匹配的平坦 view 分片；对任意非连续布局沿非单例逻辑维 narrow，必要时递归拆分大 slab。每次递归减少维度长度，保持逻辑坐标及 shadow 原始存储，不整体 flatten 复制；标量与空张量单独保留正常语义。
- 直接大状态及异精度 raw 不再预先整体 `.to()`；在 tile 内先转换到 shadow 设备/FP32，再调用原核。单个小状态或既有小状态 pack 的数值和调度不变，多状态 pack 自身仍有旧元素与张量数上限。转换临时引用在下一 tile 前释放。无设备 FP64 数值运算、持久临时状态、新配置或网络参数。
- 限制的是完整状态分类和转换的单次元素数，不是所有 allocator、跨设备传输 staging、持久权重、完整训练或整网显存。分块不是加速保证；大状态会增加多次候选压缩、kernel 启动及设备同步。原地 EMA 更新失败仍由训练引擎终止，不新增重试/回滚功能。

### 实际生产场景及数值证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu（Torch CPU 线程2）。

| 实际构造 | 参数总数 | 大于262144元素的浮点状态数 | 相关证据 |
| --- | ---: | ---: | --- |
| 正式默认结构 | 33,642,375 | 0 | 原 pack/工作范围已不超过外层上限，无新增外层拆分 |
| 诊断合法扩宽 decoder.ffn.hidden_dim=2048 | 38,373,255 | 18 | 这些状态均524288元素，合计9,437,184元素 |

取扩宽模型 `decoder.layers.0.ffn.gate.weight`（2048×256），以实际初始化权重及合成 raw `shadow*1.001+1e-6` 为输入。旧未分块数值核处理524288行；新函数记录为262144、262144两块，FP32 存储位模式全部一致。仅为真实模型形状和实际代码的局部对照，非真实工业训练或显存实测。

新增 `test_weight_ema_outer_tiles_preserve_exact_and_native_lanes` 和 `test_weight_ema_large_state_tiled_transfer_and_schedule`。前者以小块强制覆盖正常/极端 decay、同异号、宽指数、细网格抵消、次正规、真零、非有限、独立 Fraction、连续与递归非连续视图、短尾及原位写回；后者使用实际 WeightEMA 对浮点参数、异精度浮点 buffer、标量、空/整数 buffer 做 warmup、计划更新、跳过、状态身份和快照检查。CUDA 存在时包含跨设备分支，本次未执行。

### 实际功能证据

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
Ran 39 tests in 8.891s
OK
```

39通过、0失败、0错误、0跳过；新增2项单独运行0.238秒通过。上述回归包含实际小容量 RGFormer 默认 EMA 多阶段冻结/解冻训练、EC-147–155 的全部原直接相关舍入测试。解释器启动出现无关 spreadsheet runtime 警告，unittest 退出0，工程不依赖该运行时。

### 累计待验

未执行目标 Windows/CUDA BF16、跨设备 tile 传输及 FTZ、真实宽结构峰值/吞吐和同步分析、全量 test_core、完整 CLI、真实工业数据训练。目标默认容量无本轮外层额外拆分，实际吞吐仍须统一测量。EC-01 至 EC-155 全部有效待验、P5 及 v4.1.111 历史学习证据保留。正式技术/数据/施工规范与配置保持原字节。

## EC-155 · Weight EMA 异号全区间精确舍入

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.3–8.5 的 FP32 Weight EMA 凸组合、成功更新及部署契约。本轮自主选择 EC-154 仍保留的异号普通乘加误舍入，不改变网络结构或优化公式。输入 Git `dc56edba06ec2e81603cc0ad07434fe90cca0484`，输入 ZIP SHA256 `e53fb6d35e1e55af90f15e18cdc484ab3109a8f9495dae2d2da51e97c414edd7`。

**生产修复。** EC-155 补齐正常 decay 下异号 FP32 凸组合的全区间舍入缺口。实际默认 decay=.999、shadow/raw 位模式0x173cd541/0x9498fdfb 时旧结果0x173ca3b1，新值及独立参考0x173ca3b0；另一默认算例0x45c66d56/0xcab13046 从0x44064cef恢复为0x44064cf3。异号有效指数差≤8的有限非零端点对（允许一端为零）复用两字整数乘积和共享最终格点舍入，对齐后距离为两端幅值之和，严格小于2**33；先判定跨零方向、精确幅值下界及分数 half/sticky，再一次 nearest-even 写回。真正抵消为+0，非零残差舍入为零保留其符号。若抵消后需低于局部正规网格的更细格点，则由原端点的精确 radix 归约恢复；有效指数差>8的异号行与原宽同号行共享原4096行通用 radix 工作块，局部工作块最多65536行。移除原异号近抵消/极小结果候选带的依赖，保留同号、极端主系数、非有限传播、零对原约定及 decay=0 直接复制。不增加设备 FP64、持久状态、配置或部署 schema，不改正式 EMA 公式、AdamW、原位影子、pack、调度及独立快照。新增2项专项，37项直接相关 CPU 功能回归全部通过（6.253秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、跨设备、异号候选及 finer 回退工作区和同步、整网资源、真实工业学习与全部累计待验统一完成。

### 数值实现与范围

- `rgformer/optimization.py`：正常系数分支将全部有限异号且至少一端实际存储非零的行纳入精确舍入，而非只修复原近抵消及极小结果带。保留同号同指数及跨指数修复，极端主系数的严格半间距预筛、非有限传播、两端零的原生约定和 decay=0 原复制路径。按实际 Python binary64 decay 及数学补数解释公式，不以十进制理想化系数替代。
- 局部异号有效指数差≤8；两端24位有效尾数对齐至较小指数 E，`D=n+f < (2**8+1)*2**24 < 2**33`，与30位系数低字相乘严格小于 signed int64 上限；跨度9可能超过该界，走通用 radix。复用 `_ema_lattice_quotient` 的整数商及 half/sticky。令 `D*t=i+r`，相对主端符号的结果为 `n-i-r`；若 `n-i-(r!=0)<0` 则已经跨零，幅值为 `i-n+r`，否则幅值为 `n-i-(r!=0)+(1-r)`（r=0 时余量为0）。符号由未舍入的精确方向决定，真零为+0，非零残差舍入为零保留其符号。
- 抽出共享 `_ema_aligned_magnitudes`、`_round_ema_magnitude_floor`，同号跨指数和异号局部路径共享最终输出网格选择、粗格点 sticky、奇偶与进位逻辑。若抵消产生低于局部正常 binade 的非零幅值（`base>1` 且幅值下界<2**23），仅这些 finer 行以原存储端点重新执行 `_exact_weight_ema_blend`；绝不使用已量化占位值推导细网格。交换 near/far 后的较小系数对 decay>1/2 是精确的 binary64 `1-decay`（Sterbenz），故数学结果不变。局部块最多65536行，内层及宽指数通用 radix 最多4096行。原同指数262144行工作块、非连续写回与 pack 保留。
- 取消原异号正常候选带并移除不再需要的 `_EMA_TINY_RESULT_LIMIT`；历史测试对旧风险带使用显式阈值。原测试中曾把普通异号原生乘加当作期望值的两处改为独立精确有理数参考，不放宽误差、不取消原非有限/零对及早期修复回归。未改 `_fp32_words.py`、AdamW、数据、模型、监督、正式 YAML 或规范。

### 实际缺陷与独立参考

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2。下列为实际旧生产函数与新生产函数的存储位模式，独立参考按 `Fraction` 实际 binary64 decay 和已存储 FP32 两端，比较相邻 FP32 的精确距离及偶数位。

| decay | shadow | raw | v4.1.154 CPU | v4.1.155 CPU / 独立参考 |
| --- | --- | --- | --- | --- |
| .999 | 0x4ac90689 | 0xd2ea9adb | 0xcded18f9 | 0xcded18f8 |
| .999 | 0x45c66d56 | 0xcab13046 | 0x44064cef | 0x44064cf3 |
| .999 | 0x173cd541 | 0x9498fdfb | 0x173ca3b1 | 0x173ca3b0 |
| .99 | 0x631147b6 | 0xdfb71cdf | 0x630fd021 | 0x630fd022 |
| .9 | 0x698585a5 | 0xeaa17002 | 0x68de611a | 0x68de611c |
| .1 | 0x46550dcf | 0xcb883db0 | 0xcb753682 | 0xcb753683 |
| .123456789 | 0x7754b946 | 0xfcab3b0e | 0xfc96140a | 0xfc961409 |

另外，固定 seed=155 的 8 种正常系数各2000行混合指数和两种异号方向的 CPU 定向语料，新实现对独立相邻格点 Fraction 参考16000行均一致；非穷举或真实数据分布。新增 `test_weight_ema_opposite_sign_all_update_distances` 与 `test_weight_ema_opposite_sign_real_scheduled_state`，覆盖实际旧失败、局部跨度上界/宽回退、finer 行数量独立参考、精确抵消和符号零、最低正规和最大有限端点、非连续及强制小工作块、raw 隔离、pack/调度/快照。

### 实际功能证据

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
Ran 37 tests in 6.253s
OK
```

37通过、0失败、0错误、0跳过；新增测试的 CUDA 条件分支未执行。原实际小容量 RGFormer 训练、两阶段冻结/解冻、默认 decay EMA 状态检查通过。解释器启动出现无关 spreadsheet runtime 警告，unittest 退出0，工程不依赖该运行时。未重跑全量 test_core、完整 CLI、目标 Windows/CUDA BF16、真实数据或性能基准。

### 边界及累计待验

局部、finer 及宽指数异号行增加整数算术和压缩工作，finer 每局部块另有动态索引及可能的设备同步。局部工作块不是整网显存上限。目标 CUDA 位模式、FTZ、跨设备及默认容量实际代价未测；不将 CPU 定向数学证据解释为全域设备保证、加速或学习收益。EC-01 至 EC-154 全部原有效待验、P5 及 v4.1.111 历史学习证据继续保留，依 README §7 / DESIGN §11.2 集中验收。正式技术/数据/施工规范和配置保持原字节。

## EC-154 · Weight EMA 同号跨指数全区间精确舍入

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.3–8.5 的 FP32 Weight EMA 凸组合、成功更新及部署契约。本轮自主选择同号跨指数普通更新的实际误舍入，避免继续仅修复单个相邻格点。输入 Git `85677174b785c39b10f7cb24bd102aa874c81e22`，输入 ZIP SHA256 `9d596b37611b9c81f64c0b7fca3553b3c81b40bd5f5f6147806d0b79504be8e6`。

**生产修复。** EC-154 将 EC-153 尚存的同号跨 binade 首次相邻更新修复推广至全部跨指数有限端点。实际默认 decay=.999、shadow/raw 位模式0x3c059ffb/0x3cdf5d23 时旧结果0x3c05f023，新值及独立参考0x3c05f022；跨9及10个有效指数的默认 decay 算例亦修复。有效指数差≤9的行以较小指数为局部整数单位，对齐24位尾数，复用两字 radix-2**30 精确乘积、整数商及分数 half/sticky；下降方向保留1-r，按最终指数选择输出格点并一次 nearest-even 写回，包括次正规/正规过渡、进位和正负方向。更宽指数行复用原精确 radix 核。局部跨指数整数工作块最多65536行、宽指数及原异号候选最多4096行；原同指数262144行工作块、极端主系数、非有限传播及零对约定保留，不重复归约已修复行。不新增设备 FP64 或持久状态，不改变正式 EMA 凸组合、原位影子、pack、调度、独立快照、AdamW、配置或部署 schema。新增2项专项，35项直接相关 CPU 功能回归全部通过（8.383秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、跨设备、额外候选压缩/工作区和整网资源、真实工业学习及全部累计待验统一完成。

### 数值实现与范围

- `rgformer/optimization.py`：正常系数分支将所有有限同号且存储指数不同的非零端点对纳入精确处理（其中可包含一个零端点）。有效指数定义为 `max(1, stored_exponent)`，次正规与最低正规共享物理单位。有效指数差≤9时，把两端尾数对齐到较小有效指数 E 的单位 `2**(E-150)`；对齐后 n、f 和距离 D=abs(f-n) 均小于2**33。实际较小系数 t=p/2**k，p最多53位、1≤k≤77；复用 `_ema_lattice_quotient` 的两字 radix-2**30 精确乘积及进位，单字乘积严格小于2**63，得到整数商、分数高于半格/等于半格及非零 sticky 判定。跨指数局部算术不需要设备浮点修正量或通用大整数矩阵。
- 若 f≥n，精确局部值为 `n+integer+r`；若 f<n 且 r≠0，则整数下界为 `n-integer-1`，余量为 `1-r`。原方向相反的半格比较必须反转，真零余量不反转成1。依据精确整数下界确定最终格点；细格点直接使用分数半格和奇偶；粗格点使用整数低位的半格判定，若其恰在中点，任何非零分数均为正 sticky。最后一次 nearest-even，处理进位至下一指数、次正规/最低正规边界及负向符号。不先把插值或修正量舍入到细格点，从而避免双重舍入。
- 同存储指数继续使用 EC-153 原格点公式，仅提取共享整数商辅助函数。局部跨指数独立按65536行分块，宽指数候选（有效指数差>9）与原异号近抵消/极小候选合并，复用原4096行 `_exact_weight_ema_blend`；不重复对局部已完成行调用通用 radix。所有写回保持原影子状态、原形状/布局及 raw 隔离；极端主系数的原 EC-151 分支不变。未修改 `_fp32_words.py`、AdamW、正式模型/损失/数据/配置、EMA 调度、部署契约。

### 实际缺陷与独立参考

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2。下列均直接执行输入 ZIP 中的旧生产函数与本轮新生产函数，参考为 `Fraction` 真实存储 FP32 端点和实际 binary64 decay 的精确有理数，比较相邻 FP32 的精确距离及偶数位。表中均为存储位模式，不是十进制近似比较。

| decay | shadow | raw | v4.1.153 CPU | v4.1.154 CPU / 独立参考 |
| --- | --- | --- | --- | --- |
| .999 | 0x3c059ffb | 0x3cdf5d23 | 0x3c05f023 | 0x3c05f022 |
| .999 | 0x3c578635 | 0x408bbba4 | 0x3c8f6d0f | 0x3c8f6d0e |
| .999 | 0x3c3079fc | 0x4171448d | 0x3cd3addb | 0x3cd3adda |
| .99 | 0x3f7f7a80 | 0x3f80a04d | 0x3f7f7f0a | 0x3f7f7f0b |
| .9 | 0x3f7fa275 | 0x3f804726 | 0x3f7fba0b | 0x3f7fba0a |

新增 `TestOptimization.test_weight_ema_cross_binade_all_update_distances` 与 `test_weight_ema_cross_binade_real_scheduled_state`。覆盖默认及多种合法正常系数、双向/双符号、局部有效指数差0/1/2/9与宽指数10至253、最大有限端点、零/次正规/最低正规、精确粗格点中点和下方 sticky、进位、极小正常系数及较宽分母、独立 Fraction 最近偶数参考、分块归约行数、非连续原地存储和 raw 不变。实际 WeightEMA 冻结参数、浮点/整数 buffer、标量、pack、warmup、跳过与连续调度及独立快照回归通过。另在实际生产函数上使用固定种子生成32组共65536行跨指数随机存储端点（8种系数、指数跨度1/9/10/253），与原通用精确整数核位模式一致；此对照复用原核，不是独立有理数 oracle，也不代表工业分布或完整输入域的实测。

新增2项独立运行通过（0.376秒）；随后实际执行等价于：

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
Ran 35 tests in 8.383s
OK
```

含真实 RGFormer 默认 EMA 多阶段冻结/解冻训练更新；35通过、0失败、0错误、0跳过。目标 CUDA 不可用，测试中的目标设备/跨设备条件分支未执行。

### 边界与累计待验

- 正常系数有限同号端点对（至少一个非零）由同指数、局部跨指数及宽指数三条精确路径覆盖。普通异号非候选仍保留原舍入路径；不宣称全部 EMA 输入域正确舍入、任意目标后端 FTZ 行为或训练收益。保留非有限及零对原传播/符号约定。
- 65536/262144/4096 分块仅限制相应整数算术工作区，不限制完整候选索引或整网峰值。新增局部掩码及压缩可能增加设备同步；宽指数行增多时通用 radix 成本亦可能提高。未实测目标默认容量资源/吞吐，不宣称性能加速。目标 CUDA int64 位移、实际 bitcast、FTZ 和跨设备状态实测待完成。
- 未重跑全量 test_core、完整 CLI、真实 TensorBoard、第三方 PLY、目标 Windows/Python3.11/CUDA BF16、工业数据学习或正常 EOS。原有效待验及 v4.1.111 历史学习证据全部保留，统一按 DEFERRED_VALIDATION.md、README §7、DESIGN §11.2 完成。本轮未新增工程性校验工具。

## EC-153 · Weight EMA 同号同指数全格点精确舍入

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.3–8.5 的 FP32 Weight EMA 凸组合、成功更新及部署契约，本轮自主选择 EC-152 只覆盖首次更新后的实际多格点误舍入，完成同指数区间整体恢复，而非逐个格点修补。输入 Git `d09ab4f3eaaa6dbff414732167d829ef0372aa3e`，输入 ZIP SHA256 `a364b39124c00eea3aa2d8b88e36fa7df4272e95d5f50335d13d12eb384940b4`。

**生产修复。** EC-153 将 EC-152 的同号同 binade 首格点修复推广至全部合法更新距离。实际 decay=.99、shadow=1、raw=1+150*2**-23 时旧位模式0x3f800001，正确及新值0x3f800002；decay=.9、raw=1+15*2**-23 时旧0x3f800002、新0x3f800001。使用实际 binary64 较小系数的精确整数比、FP32 存储格点距离与两字 radix-2**30 乘积，联合整数商、guard/sticky 和最终格点奇偶，一次 nearest-even 写回正常及次正规同指数行。按需压缩并分块，每个整数算术工作块最多262144行，不对同指数已修复行再次执行原4096行精确 radix 核；跨 binade 首格点、原近抵消/极小、极端主系数、非有限传播与零对语义保留。保持正式 EMA 凸组合、FP32 原位状态、pack、调度、独立快照及部署 schema，不新增设备 FP64 或持久状态。新增2项专项，直接相关33项 CPU 测试全部通过（4.900秒），含实际 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、额外压缩/索引及实际资源、真实工业学习与全部累计待验统一完成。

**数值实现。** 同号同存储指数的 FP32 端点位于均匀格点上（包括次正规指数0）。令主端点位模式为 n，另一端为 f，D=abs(f-n)，实际较小系数 t=p/2**k。对正常系数分支，t>2**-25 且 t<=1/2，k<=77，D<=2**23-1，p最多53位。D*p 最多76位，采用 radix-2**30 低字乘积及带进位高字完整保存。k<=30 时直接用一个 int64 乘积；k>30 时，从高字取整数商及中点余数，低字为 sticky。精确中点选择 n±整数商的偶数格点，不对修正量单独舍入。位模式原位写回，正负及双向对称；不存在浮点修正乘积或设备 FP64。正常系数下同指数非零行精确舍入，常量行仅在原结果变更位模式时恢复；真零对保留原 native 语义。主系数舍入为1的分支保持 EC-151 数学预筛/精确核。跨指数原首格点及原异号近抵消/极小候选沿用现有核，同指数已处理行不重复归约。

**实测证据（Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL 2线程）。**

| decay | 主端点位模式 | 远端格点距离（正向） | v4.1.152 CPU | v4.1.153 CPU / 精确参考 |
| --- | --- | --- | --- | --- |
| .99 | 0x3f800000 | 150 | 0x3f800001 | 0x3f800002 |
| .99 | 0x3f800000 | 250 | 0x3f800002 | 0x3f800003 |
| .9 | 0x3f800000 | 15 | 0x3f800002 | 0x3f800001 |
| .9 | 0x3f800000 | 25 | 0x3f800003 | 0x3f800002 |

新增 `TestOptimization.test_weight_ema_common_binade_all_update_distances` 与 `test_weight_ema_common_binade_real_scheduled_state`。独立 Fraction 全格点最近偶数参考、15种正常系数、真实中点/低字、两符号与双方向、6种存储指数、跨小块非连续存储、无需通用 radix 的同指数行、真实 WeightEMA 冻结参数及浮点/整数 buffer、warmup、跳过与连续调度、原位和快照。原 EC-152 测试保留，普通同指数行的期望值从旧 native 路径调整为独立有理数参考；非有限/异号普通路径仍按原值核对。

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
Ran 33 tests in 4.900s
OK
```

**边界与待验。** 本轮只完成同号同存储指数非零端点的全格点精确恢复；不宣称其余普通跨指数/异号插值全域正确舍入。新增同指数候选压缩、完整索引数组及每262144行固定整数工作块，块上限不是全状态内存峰值。额外 nonzero 及设备同步、工作区、默认容量真实资源与耗时未测，不宣称性能或学习收益。CUDA 不可用；Windows/Python3.11/CUDA BF16、FTZ、跨设备、完整 test_core/CLI、工业数据及正常 EOS 尚需统一验证。原有效待验及 v4.1.111 历史学习证据全部保留。本轮不新增工程性验证工具。宿主 spreadsheet warmup 启动警告与项目无关，最终测试进程退出码0。

## EC-152 · Weight EMA 同号局部首次可表示更新的舍入边界恢复

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.3–8.5 的 FP32 Weight EMA 凸组合、成功更新及部署契约。本轮自主选择正常同号局部更新的真实误舍入问题，而非增加验证工具或更改正式公式。输入 Git `9162d679a6b78aca20b4be9398a0915d719adf0b`，输入 ZIP SHA256 `524b5aee8c7cb668119de324b76cdb3d6cc315489a298e5d53a3306b6eff914e`。

**实际缺陷与修复。** EC-152 修复正常 decay 下同号 FP32 插值的首次半间距误判：decay=.99、shadow=1、raw=1+50*2**-23，旧结果1，新结果1+2**-23；decay=.9、shadow=1、raw=1+5*2**-23，旧结果1+2**-23，新结果1。跨 binade 算例 decay=.99、shadow 位模式0x3f7ffff4、raw 0x3f800013，旧结果0x3f7ffff4、新结果0x3f7ffff5。正常系数路径对有限同号同 binade、精确修正量不超过一个格点间距的行，利用实际 binary64 较小系数的整数比与 FP32 存储尾数距离，直接判定半间距及 nearest-even 奇偶，按位恢复主端点或朝远端的相邻值。跨 binade 且原结果在主端点一相邻值内的有限同号候选，并入原近抵消/极小结果掩码，复用每块至多4096行的精确 radix 核。同 binade 正常局部修复不需要 radix 或浮点乘积；原极小路径仍可复用精确核。其余非候选、原 EC-151 特殊端点、非有限传播、正式 EMA 公式、FP32 影子原地存储、pack、调度及部署 schema 保持；不增加设备 FP64 或持久状态。新增2项专项，直接相关31项 CPU 回归全部通过（5.940秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、实际候选率/工作区及真实工业学习与全部累计待验统一完成。

**整数判定。** 对同号且存储指数相同的两个有限端点，以主端点绝对值位模式为 n，远端为 f，整数格点距离 k=abs(f-n)，较小的实际 binary64 系数 t=p/q（`as_integer_ratio`）。当 0<k 且 k*p<=q，结果必为主端点或向远端的一个相邻格点；若 2*k*p>q 则移动，若 2*k*p<q 则保持；等号按主端点最低位奇偶选择偶数。host 预先算 `divmod(q,2*p)` 及 `q//p`，设备侧只比较存储整数距离并写回位模式，避免设备浮点系数舍入、FMA/非 FMA 差异及中间乘积的额外舍入。相同存储指数的次正规格点同样等距，既有极小结果候选保持。不同指数时邻距可不均匀，使用原 native 结果位模式在主端点相邻范围的候选并入既有精确写回。两种路径均不修改原 raw。不存在新增持久状态、配置字段、设备 FP64 或重复候选压缩。

**实测证据（Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL 2线程）。**

| 真实调用输入 | v4.1.151 CPU | v4.1.152 CPU / 独立 Fraction nearest-even |
| --- | --- | --- |
| .99, 1, 1+50*2**-23 | 0x3f800000 | 0x3f800001 |
| .9, 1, 1+5*2**-23 | 0x3f800001 | 0x3f800000 |
| .99, 0x3f7ffff4, 0x3f800013 | 0x3f7ffff4 | 0x3f7ffff5 |
| .9, 0x3f7fffff, 0x3f800002 | 0x3f800000 | 0x3f7fffff |

新增 `TestOptimization.test_weight_ema_same_sign_first_update_rounding`、`test_weight_ema_first_update_cross_binade_real_state`：以独立 Fraction 邻值距离比较检查同 binade 及跨 binade、实际 .99/.9/.999 等系数、正负方向、奇偶、中点、正常至次正规尺度、非连续存储、正常行隔离、实际 WeightEMA 参数/缓冲 pack、warmup、调度、独立快照与原地存储。新专项2项独立执行通过。随后执行：

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
Ran 31 tests in 5.940s
OK
```

**边界与待验。** 本轮只恢复同 binade 的首格点范围及 native 结果在主端点一相邻值内的跨 binade 候选，不宣称其余普通插值的全域正确舍入或学习收益。新增全状态整数比较与临时张量的实际资源、跨 binade 候选率、Windows/Python 3.11/CUDA BF16、FTZ、目标设备位模式与跨设备 pack、完整 test_core/CLI/真实工业学习及正常 EOS 尚未实测。原有效待验及 v4.1.111 历史学习证据全部保持，按 DEFERRED_VALIDATION.md 统一验证。本轮未将工程性校验作为主要施工内容。

## EC-151 · Weight EMA 主系数舍入为 1 的对称端点更新恢复

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.3–8.5 的 FP32 Weight EMA 凸组合、成功更新与部署契约；本轮自主选择 EC-150 近抵消带之外、可实际复现的主系数舍入缺口。输入 Git `c2d25cf6886cad12ec3f4dd2696f2e0c6e093be9`，输入 ZIP SHA256 `0d88115a270a892666032b3824502717006116990a48cb9612f6e7373fa69021`。

### 生产实现

EC-151 修复合法 decay 接近 0 或 1 时，原 FP32 主系数舍入为 1、正常量级凸组合丢失可表示更新的问题。decay=2**-25、shadow=-1、raw=1，以及 decay=1-2**-25、shadow=1、raw=-1，旧值均为1，正确值及新值均为1-2**-24（0.9999999403953552）；负向对称。以实际 host 主系数是否达到 FP32 的 1 舍入中点选择异常路径，覆盖 binary64 补数本身舍入到中点的窄区间。将 EC-147 极小 decay 预筛对称推广至两个主端点，使用实际存储 FP32 指数及严格相邻半间距界保留可证明不变的行；在较小系数不超过2**-25时额外排除同号同 binade 或较小远端的必然不变行。剩余有限候选由原 binary64 系数/FP32 端点 radix 核一次 nearest-even 写回，每块至多4096行。同步修复该核在部分分母位数和最大端点指数下第三 scatter 地址越界（即使第三字为零也必须合法）；分配同时满足值域及地址上界，最宽仍47个 limb。默认 decay=.999、原普通路径、非有限传播、FP32 影子存储、pack、调度及部署 schema 不变，不新增设备 FP64 或持久状态。新增2项 CPU 功能测试，直接相关29项全部通过（含真实默认 EMA 多阶段网络回归，4.296秒）。目标 Windows/CUDA、FTZ、实际候选及资源、真实工业学习与全部累计待验统一完成。

- `rgformer/optimization.py`：以 Python binary64 实际主系数比较 `1-2**-25`，不把系数先转 FP32；保留 decay=0 的原复制行为。低 decay 选择 raw 为主端点，高 decay 选择 shadow 为主端点。对有限行先保留主端点，再基于指数上界和相邻最小半间距筛选，只有无法证明正确保留的行进入既有整数核；零主端点、符号及实际端点位模式参与选择。精确核调用仍使用原始 shadow/raw 顺序及实际 decay。对于 host 补数双重舍入窄区间，禁用仅适用于 fraction<=2**-25 的同号稳定证明，防止主端点为二次幂、远端为零时错误跨过中点。
- `rgformer/_fp32_words.py`：原 limb 数按数值位容量向上取整后加一；当 k=53 或 78 等分母指数、FP32 端点指数为254时，源项最大 shift=253+k 的 `index+2` 可能恰好等于旧 count。实际新增专项初次运行在两个临界 decay 下报出 scatter index 越界，修复后通过。新 count 同时取原数值位容量界和 `(k+253)//30+3` 的最大值；高系数字只在 k>=31 时存在，故修正项地址亦受此界约束。最大 k=1074 时仍47 limb；不修改共享点积核的算法、整数舍入或存储布局。
- 对异常主系数范围内的有限 FP32 存储端点，保留行由严格误差界/同号数学条件证明，候选行执行既有精确舍入。非候选普通 decay 保持 EC-150 的数值语义，不宣称整个 EMA 输入域正确舍入。真实 CUDA FTZ、后端位模式与工作区性能尚未验证。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，torch CPU 线程2；CUDA 不可用。最终执行等价于：

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
Ran 29 tests in 4.296s
OK
```

新增 `test_weight_ema_unit_rounded_major_coefficient`、`test_weight_ema_unit_rounded_coefficient_real_state` 两项均通过。前者覆盖独立 Fraction 最近偶数位模式、两侧系数、边界相邻 binary64、主系数补数双重舍入、正负、正常和次正规、最大有限端点、同号/零端点、原非有限传播、稳定候选排除、非连续存储与强制小块；后者覆盖实际 WeightEMA 参数及浮点/整数 buffer、单项/pack、warmup、跳过、连续调度、原位状态、raw 隔离及独立快照。已有完整 TestOptimization 及真实默认 EMA 多阶段网络回归通过。

未重跑全量 test_core、完整 CLI、目标 Windows/CUDA、工业数据或默认容量资源验收。保留全部历史记录与有效待验，不把本轮合成边界功能回归等同于真实学习或性能收益。

## EC-150 · Weight EMA 近抵消候选统一精确归约

**状态：** 正式生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.4 / §8.5，不改变 EMA 定义和部署契约。自主选题：上一轮保留的双字补偿安全分支仍存在可复现舍入错误，避免继续叠加局部启发式修补。
输入 Git `816cb76937f3dbdc8e3af182ef2e9976adbd3708`，输入 ZIP SHA256 `9f4d1a89da1fea4645a838eab6dccf413a32744094ee3928912decbb2bc1777d`。

### 生产实现与实际缺陷

EC-150 修复原双字补偿即使通过公共指数跨度检查，仍可能因第三个低位被舍弃而错误选择正常 FP32 中点邻值的问题。在 decay=2**-72*(1+2**-25+2**-48)、shadow=2**72、raw=-1+2**-24 时，原结果为3*2**-25（8.940696716308594e-8），正确值为3*2**-25+2**-47（8.94069742685133e-8）；负向对称，2**-73 至 2**-75 的系数亦复现。将原有限近抵消候选及极小结果候选统一交给 EC-147 的精确 binary64 系数/FP32 存储端点 radix 整数归约，一次 nearest-even 恢复；合并候选压缩，精确工作块上限4096行，移除旧 EMA 私有双字系数拆分和近抵消近似归约路径；极小 decay 预筛复用相同候选写回入口。普通 lerp/乘加、非有限传播、候选带、正式配置、FP32 影子存储、原地状态、调度及 pack 不变；无设备 FP64 或持久状态增加。新增2项，直接相关27项 CPU 测试全部通过（unittest 4.815秒），含真实默认 EMA 多阶段网络回归。目标 Windows/CUDA、FTZ、候选率和实际资源、真实工业学习及全部累计待验集中完成。

- 原 EC-149 实际执行：power=72、73、74、75 的 `decay=2**-power*(1+2**-25+2**-48)`，`shadow=2**power`、`raw=-1+2**-24`；旧 `_ema_cancelling_pair` 对正负输入均返回 `safe=True`，但旧 `_blend_weight_ema_` 的物理 FP32 写回为 ±8.940696716308594e-8；共享精确整数核给出 ±8.94069742685133e-8。这个风险不是公共指数跨度不安全，而是两字归约丢失决定最后舍入的尾部；再扩大/缩小单一跨度阈值不能证明所有选中行正确。
- `rgformer/optimization.py`：普通 decay 的候选仍使用旧 `candidates | tiny_result`，直接把真实 shadow/raw 与原 binary64 decay 交给 `_exact_weight_ema_blend`；保留单次全状态候选压缩，每块不超过 `_EMA_EXACT_CHUNK=4096`，无第二次候选分流。极小 decay 使用原严格预筛和同一写回函数。删除不再使用的 EMA 私有双字辅助函数，不改共享 `_fp32_words.py` 整数数学或其他调用方。原正规结果候选由双字近似改为精确整数工作区；成本取舍由目标实测确认，不宣称更快。
- 仅保证被选入精确核的有限存储 FP32 端点及合法 decay 凸组合的一次最近偶数舍入，不承诺原候选带以外的全域正确舍入、FTZ 后端完整行为或学习收益。
- `VERSION` 与 `rgformer.__version__` 均更新为 4.1.150；输入包的后者仍为 4.1.148，此次一并消除版本元数据不一致。正式设计、数据、配置、网络、优化器公式、损失和生成策略未改变。

### 实测

环境：Linux CPU，Python 3.13.5，PyTorch 2.10.0+cpu，OMP/MKL 线程2，CUDA 不可用。

`python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema`

实际 27 项全部通过、0失败、0错误、0跳过，unittest 4.815秒（含解释器启动的墙钟约11.567秒）。启动时宿主 artifact_tool spreadsheet warmup 输出一个无关的宿主警告；RGFormer 测试进程退出码0。新增：
- `test_weight_ema_safe_word_cancellation_rounds_sticky_once`：独立 Fraction/相邻 FP32 oracle，四个系数尺度、符号反转、4100 个实际候选跨4096行块、普通行隔离、非连续原地存储与 raw 不变。
- `test_weight_ema_safe_word_cancellation_real_scheduled_state`：实际 WeightEMA 参数与浮点/整数 buffer、warmup、跳过步、调度、原存储、独立快照。保留原25项测试，私有块常量更名时同步旧测试入口。
- 未重跑全量 test_core、完整 CLI、CUDA 或真实训练；未进行默认容量资源基准。全部旧待验保留，详见 DEFERRED_VALIDATION.md。

## EC-149 · Weight EMA 正常结果的宽指数近抵消精确回退

**状态：** 正式生产源码整改完成，直接相关 CPU 功能测试通过。依据 DESIGN §8.4 / §8.5，不调整既有 EMA 凸组合、FP32 影子状态或部署契约。本轮自主选择 EC-148 补偿安全检查失败的生产缺口。输入 Git `78e2ccb7dfd52ecd2535f2fedb7cd56be0ae24aa`，输入 ZIP SHA256 `539b727454ec1b12def6a04059471099cd73775082c8d0b7c510b70460e4cb42`。

### 生产实现与实际缺陷

- EC-149 修复正常 decay 的异号近抵消候选在既有公共指数跨度保护失败时，错误退回原舍入乘加的问题。实际 decay=2**-100*(1+2**-25)、shadow=2**100、raw=-1+2**-24 时，旧值2**-24、新值3*2**-25（约5.96046448e-8→8.94069672e-8）；当系数再含2**-48 尾项时，极远补偿项决定正常 FP32 中点的舍入方向，新结果3*2**-25+2**-47。仅对原有限近抵消候选且既有双字补偿未通过安全检查的行（以及原 EC-148 极小结果候选）复用精确 binary64 系数、FP32 端点位模式和 radix 整数归约，一次 nearest-even 写回；保留原候选带、普通路径、通过安全检查的非极小双字补偿、极小 decay 专用路径、非有限传播、状态调度与 pack。共用原候选压缩及最多4096行精确工作块，不增加设备 FP64 或持久状态。新增2项、直接相关25项 CPU 测试全部通过（5.405秒），含真实默认 EMA 多阶段网络回归。目标 Windows/CUDA、FTZ、资源、真实工业学习及累计待验统一完成。
- `rgformer/optimization.py`：`_repair_ema_candidates` 在原非极小近抵消候选的双字补偿返回 `safe=False`（公共单位跨度过宽或恢复结果非有限）时，直接加入现有 exact 行集合；以同一 `decay` 和原始 shadow/raw 端点调用 `_exact_weight_ema_blend`，不依赖已经截断的产品、恢复值或 FP32 互补系数。候选分流仍限于原压缩工作块；按原4096行子块计算。未改共享整数内核。原正常 decay 的最宽工作区17个 radix limb，原极小 decay 最宽47个 limb；无新持久状态或全状态掩码。
- 旧路径 `torch.where(safe, recovered, direct)` 在 unsafe 且普通结果不在极小值带内时保留 direct；复现指数80、100、126，正负方向及系数尾项。上例旧值相对精确结果约低33.3%。中点例使用实际存储 FP32 端点、实际 binary64 decay，独立 Fraction 最近邻与偶数规则确认极远项的 sticky 位；不能用 binary64 再转换 FP32 代替该参考。

### 功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch 线程2；直接相关25项（25通过、0失败、0错误、0跳过；5.405秒）。实际执行等价于：

```text
python -m unittest -v tests.training_engine.TestOptimization tests.training_engine.TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema
```

新增 `test_weight_ema_wide_normal_cancellation_exact_fallback` 和 `test_weight_ema_wide_normal_cancellation_real_state`，定向2项通过（0.050秒）。独立有理数参考、正常正负残差、中点/远端 sticky、正常与极小路径分流、4100个真实精确候选跨4096边界、非连续、普通行不进入整数核、实际 WeightEMA parameter/buffer/pack、warmup/跳过/调度、整数复制、原位存储、raw 不变和独立快照。实际小容量 RGFormer 默认 decay 多阶段真实 AdamW 更新、冻结与解冻及 CPU BF16 通过。初次测试启动时新增测试代码的续行语法笔误已修复，最终运行使用当前 Python 解释器的 unittest，全部通过；无未解决的该项错误。

### 边界与待验

- 保留原候选带，不宣称全输入正确舍入；通过安全检查的非极小补偿与原带外普通路径均不变。不能用极端合成指数和测试结果推断真实模型发生率、学习或性能收益。原非有限值按旧路径传播，真实设备 FTZ 以及候选识别仍需实机核对。
- 目标 Windows/Python3.11/CUDA BF16、跨设备 EMA、int64 scatter/carry、实际工作区与同步、默认容量整网、真实工业训练和正常 EOS；全量 test_core、完整 CLI 与所有既有待验保留。历史 v4.1.111 学习证据原样保留。

## EC-148 · 正常 decay 下 Weight EMA 极小凸组合的联合精确舍入

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.4、§8.5 的 FP32 影子状态与凸组合契约；用户要求每轮一个 EC，本轮自主选择实际复现的正常系数极小结果缺陷。输入 Git `f7c4e34c10313e43dd6e23a8ce6ecda863587d84`，输入 ZIP SHA256 `e9c46df22ee3a85c30bfa1fc38c1929cfd90c17bc6b8743fc5a6ec5b37df5a73`。

### 生产实现

- EC-148 修复正常 decay 下 Weight EMA 极小凸组合的物理 FP32 提前舍入。令 u=2**-149，decay=.3、shadow=-10u、raw=5u 时旧结果0、新结果u；默认 decay=.999、shadow=-8089677u、raw=14443881u 时旧结果-8067144u、新结果-8067143u。对初始或既有补偿后绝对值不大于2**-125的有限候选，复用 EC-147 的精确 binary64 系数与 FP32 位模式整数归约，一次 nearest-even 写回。原正常尺度 lerp、异号补偿、非有限传播、极小 decay 路径、调度及影子存储保持；原全状态候选压缩合并，候选内分流，精确工作块最多4096行；不增加设备 FP64 或持久状态。新增2项，直接相关23项 CPU 测试全部通过（22项优化器2.677秒，1项真实网络9.716秒）。CUDA/FTZ、实际资源、真实工业学习和全部旧待验集中验证。
- `rgformer/_fp32_words.py` 将原私有 `_exact_small_decay_ema` 通用化为 `_exact_weight_ema_blend`，合法范围为 0<decay<1；原整数比、radix-2**30、guard/sticky、一次舍入实现保持。正常 decay 的最大整数比分母指数不超过178，最多17个 limb；极小 decay 的原47个 limb 上界不变。
- `rgformer/optimization.py` 从原 lerp/direct 输出和实际存储位模式选择有限、非全零且结果/端点位模式不全相同的极小候选；与原异号近抵消候选共用一次全状态 nonzero。原补偿对其余候选继续执行；补偿发现的极小残差也进入精确归约。候选内额外分流与同步、逐4096行精确归约、原位更新；普通非候选数学路径、非有限传播、公开 decay=0 复制、整数 buffer、跨设备状态和原 pack 上界保持。
- 初始结果或安全补偿结果的绝对值带为2**-125（含边界），是选择范围，不是全域误差证明。若既有补偿无法发现实际极小结果，或者误差使初始与补偿值均落在带外，不承诺修复；不保证带外普通结果全域正确舍入。未改变 AdamW、网络、训练监督或正式配置。

### 实际证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2；CUDA不可用。
- `test_weight_ema_normal_decay_tiny_result_exact_blend`：640个端点组合，七种正常 decay，独立 Fraction 最近偶数、存储位模式、同/异号、正负下溢、零端点、最低正规边界、真实非连续输入、跨块、补偿后极小残差、普通路径与非有限。
- `test_weight_ema_normal_decay_tiny_real_state_schedule`：默认 decay=.999 的实际参数与标量 buffer，独立参考、warmup、调度、pack、存储地址与 raw/EMA 快照隔离。
- 新增2项通过（0.213秒）；完整 TestOptimization 22项通过（2.677秒），TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema 1项通过（9.716秒），合计23项，无失败/错误。额外5000组默认 decay 小值随机对照，旧556组不符、新0组不符（参考使用最小次正规单位的有理数最近偶数）。
- 子进程启动出现环境自身 spreadsheet runtime warmup 警告，工程不依赖该运行时，相关测试均退出0。未重跑全量 test_core、完整 CLI、真实数据学习或目标实机；未测资源或性能。

### 集中待验

目标 Windows/Python3.11/CUDA BF16、跨设备 EMA、int64 scatter/carry、次正规位模式及 FTZ、实际候选率/候选内 compaction/额外掩码成本、全量回归和实际学习。保留 EC-01 至 EC-147 全部有效待验及 v4.1.111 历史学习证据，按原统一流程验收。

## EC-147 · Weight EMA 极小 decay 的有限权重贡献恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能回归通过。依据 DESIGN §8.4、§8.5、§9 的 Weight EMA FP32 状态及 decay∈[0,1) 契约；本轮自主选择实际复现的合法配置范围缺陷。输入 Git `a728acbc5deadda6425665d7671e1b7ba07b3331`；输入 ZIP SHA256 `ef56cb0314119085874243b294613b01f16744a91f06c3bfa7d03775ae82cff7`。

### 实际缺陷及实现

- EC-147 修复合法极小 Weight EMA decay 在转换为 FP32 标量时提前下溢、使可表示的历史权重贡献错误丢失的问题。实际输入 decay=2**-160、shadow=2**100、raw=0，旧结果0，新结果2**-60。仅当 0<decay<2**-126 时启用异常路径；以已存储 FP32 位模式和实际 Python binary64 配置系数的精确整数比，在设备内计算 raw+decay*(shadow-raw)，最后一次 nearest-even 恢复 FP32。利用指数与最小相邻 FP32 半间距的严格界排除无舍入影响的非零 raw，仅对剩余有限候选每4096行处理；复用共享 radix-2**30 舍入内核，最多47个 limb，不增加设备 FP64、持久状态、网络参数或配置。默认 decay=0.999、正常系数、原非有限传播、warmup/全局调度、整数 buffer 复制、原地影子存储及独立 raw/EMA 快照保持。新增2项专项，实际优化器和真实模型 EMA 相关21项 CPU 测试全部通过。目标 Windows/CUDA、FTZ、实际资源、真实学习及全部既有待验集中验证。
- `rgformer/_fp32_words.py`：从原 `_exact_six_product_sum` 提取共用 `_round_fp32_radix`，以工作单位指数表达正规/次正规舍入边界；旧调用继续使用2**-298，原整数乘积和及输出公式等价。新增 `_exact_small_decay_ema`，利用 decay 的精确 `as_integer_ratio()`；每个 FP32 端点为 signed M*2**(E-150)，在2**(-149-k)单位累加 raw、decay*shadow、-decay*raw。53位系数分为两个30位字，与24位端点乘积均安全落在 int64；按有界 limb scatter、进位、guard/sticky/nearest-even 一次构造 FP32。最大 k=1074，最多47个 limb；真实零及有限凸组合不会引入非有限值。
- `rgformer/optimization.py`：异常分支仅由 host decay 范围启用，原默认路径不增加候选扫描或同步。对非零 raw，以 stored exponent E 推出 `|decay*(shadow-raw)| < 2**(max(Ea,Eb)-125+frexp(decay).exponent)`，而 raw 的较小相邻半间距至少为 `2**max(-150,Eb-152)`。仅在严格保证不跨舍入边界时直接保留 raw；等位模式直接保留，零 raw 保留候选以处理符号。非有限输入沿原 native 传播；每4096候选处理，不改变 pack 边界或状态所有权。此异常工作区仅在极小配置下出现，非默认训练建议。
- 保留 AdamW 原生更新、完整损失、原模型、训练阶段、全局更新编号、warmup/调度、整数 buffer、CPU/GPU EMA 设备归属、正式配置、技术及数据规范。没有改变正式目标。

### 本轮实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU 线程2；CUDA不可用。

- `tests.training_engine.TestOptimization.test_weight_ema_subnormal_decay_exact_finite_blend`：七种合法极小系数（包含最小正 binary64），正常非零恢复、正负、真正舍入中点及远处 sticky、最大有限端点、次正规、原普通路径与非有限传播；独立 Fraction 比较相邻 FP32 数值，强制小块及 strided 真实内核。
- `tests.training_engine.TestOptimization.test_weight_ema_subnormal_decay_real_state_schedule`：实际 WeightEMA 参数、标量及空/整数 buffer、独立快照、warmup、scheduled/unscheduled、原地存储及真实多项 pack。
- 完整 TestOptimization 与 TestTrainingEngine.test_real_default_decay_frozen_then_unfrozen_ema 合计 **21项全部通过**（4.676秒，退出0）。另外直接独立 Fraction 对共用六乘积舍入内核的128组随机位模式中58组有限可表示结果全部一致；其他70组未在该对照中断言。子进程启动有无关 spreadsheet runtime warmup 警告，工程不依赖该运行时；测试实际退出0。
- 目标 CUDA 分支未执行。未重跑全量 test_core、完整训练/CLI、默认容量性能或真实工业学习；不将合成参数范围诊断当作真实学习效果证据。

### 待验与边界

- 目标 Windows/Python3.11/CUDA BF16 验证 int64 scatter/carry/位模式转换及次正规值存储、不同 EMA 设备/pack 与实际峰值耗时；目标 CUDA 可能存在 FTZ 或后续算术差异，需如实记录。异常路径只修复极小 decay 的有限端点凸组合，不宣称正常 decay 全域正确舍入、后续训练数值或真实数据性能。
- 共用六项乘积归约的整网 Decoder 历史关系专项及此前全部待验集中验证。保留 EC-01 至 EC-146 的有效待验及 v4.1.111 历史学习证据。

## EC-146 · 极小阶段 Plate/EOS 总损失联合归约恢复

**状态：** 生产源码整改完成，直接专项及完整监督模块 CPU 回归通过。依据 DESIGN §5.5、§6.1、§8.3；本轮自主选择已由 EC-145 实际整网回归暴露的总损失舍入缺口，不改变设计公式。输入 Git `2ea398ac7adecf2b1fe701c6dd9333593c62afb4`；输入 ZIP SHA256 `19995592e218df84511f404c8c9fd9b6c8f52d091e7f73371ef07116799796bf`。

### 实际缺陷与生产修复

- EC-146 修复已加权 Plate 与 EOS 分别恢复为物理 FP32 后再相加造成的假零或额外量化单位。在原 EC-145 的真实双板 N+1 算例中，Plate 实际样本贡献为0.625u，EOS 贡献为ln(2)u（u=2**-149），旧总损失2u，按联合归约应为1u；另一单板算例的0.25u与Softplus(-1)u分别舍入为0，联合后恢复为u。新版利用原 Hungarian CPU 已选代价及实际存储阶段 Plate 权重预筛，仅对可能处于极小总损失带的样本，保留两项独立的2**-160工作单位并在总和后一次恢复FP32。单板单位权重也可收集私有工作值；EOS 极负尾部复用原二进制恢复，普通未加权指标与小阶段权重的乘积先在工作单位形成。原公开组件/未加权样本日志、匹配矩阵、D4/Hungarian、N+1 自身历史、解析 VJP、正常样本和非有限拒绝保持。新增1项独立专项并更新原真实网络回归；完整监督模块64项（63通过、1目标CUDA BF16跳过、0失败/错误）。目标设备、真实工业学习及全部既有待验集中验证。
- `rgformer/losses.py`：新增私有 `_LossReduction`，从原 Plate 选中重算、普通阶段乘法及 EOS 尾部恢复提取 detached 标量工作值；原两值 helper 接口保留。`_match_plate_set` 利用原已同步 CPU 选中代价均值和阶段权重进行保守预筛，无额外设备同步；普通样本不执行最终工作单位恢复。单板单位阶段权重的独立指标保持原公开 pair cost，另收集总和所需的未舍入贡献。
- `_combine_sample_loss` 在有限非负且原总损失低于原风险带时共同恢复，保留原两条 live 梯度边（`_RecoveredForwardValue`），不保存恢复张量供 backward。无新增 FP64 设备训练计算、网络参数、配置或持久状态。普通数值、非有限失败以及公开匹配接口仍按原路径。
- 独立指标与日志仍按各自定义舍入；极小区 `loss` 不必等于已舍入的两个阶段分项之和。既有 EC-145 双板整网回归的 `2u` 预期是上一版本历史结果，现按实际存储参数独立 binary64 公式修正为 `1u`；其 Plate 指标仍为 `u`，中心预测头梯度不变。

### 本轮实际验证

- Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU 线程 2；CUDA 不可用。
- `tests.set_supervision.TestPlateSetMath.test_joint_tiny_sample_loss_before_final_rounding`：六组真实 FP32 板件与实际匹配、普通/极负 EOS logits、两项分别为零、正常 Plate 值乘极小阶段权重、真零、普通预筛及非有限保护；独立 binary64 参考、CPU BF16 autocast 非重入 checkpoint、原分项值与解析 VJP 逐位一致。
- `tests.set_supervision.TestRealSampleSupervision.test_real_selected_plate_mean_at_unit_stage_weight`：复用真实 RGFormer 双板 N+1 FP32/CPU BF16 checkpoint 测试，验证正确总 loss、独立 Plate 指标、终端候选排除及原中心 head 反向。以上两项专项合计通过（3.345秒）。
- 完整 `tests.set_supervision` 分两组实际执行：数学组 45 项（15.007秒）；训练序列与真实模型组 19 项（26.909秒）；共 64 项、63通过、1目标CUDA BF16跳过、0失败/错误。未重跑全量 `test_core`、`tests.training_engine`、完整 CLI 或正式工业学习。

### 边界与待验证

- 修复只覆盖最终小损失风险带内的联合物理恢复，不承诺 FP32 全域/精确舍入中点正确舍入，不修复更早的已存储几何、乘积、分项计算、非候选或后续梯度累积量化；不宣称真实工业数据的发生率、速度或学习收益。
- 目标设备 `frexp/ldexp`、FTZ、CPU 预筛的实际保守性、极小分项及整网真实梯度/资源仍需统一验证。全部旧待验保留。

## EC-145 · 匹配后极小 Plate 样本均值与阶段权重的联合恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能测试通过。以 DESIGN §5.1–5.5、§6.1、§8.3 为准，自主选择已复现的匹配后样本均值提前舍入缺陷。输入 Git `7b65dc2ae1056f2d82837bfc766f135b64adae53`；输入 ZIP SHA256 `d8e05c2c1dc091841fd657196921fd6ec2d44167b6d437b43439fc9e70143c86`。

### 实际缺陷与生产修复

- 正常尺寸双板、beta=1、h0=.01、关闭厚度损失，法向中心差分别为2**-75、2**-74。独立 binary64 参考的代价为0.25u、1u（u=2**-149）；真实 FP32 矩阵对应匹配项为[0,u]，原归约为0。实际阶段权重1及.9的旧生产加权值均为0，独立参考分别为u、u。权重.75的正确加权值仍为0；权重2的正确加权值为u。另以法向差.75、1.25倍2**-74制造1.0625u的样本均值，原逐板存储[u,2u]后均值2u，实际应为u。单板.5625u成本、阶段权重.75，原加权为u而数学参考为0。这些是范围边界合成诊断，不代表真实工业数据发生频率或推荐训练参数。
- `rgformer/losses.py` 中 `sample_training_loss` 将原匹配后阶段工作区启用条件从存储阶段权重>1扩展至多板或非单位阶段权重；沿用 `_match_plate_set` 已有 CPU 匹配结果预筛，不新增设备主机同步、矩阵候选图或持久模型状态。普通样本预筛仍跳过工作区。
- `_weighted_matched_plate_reduction` 在原2**-160共同工作单位内合并选中板的角点和厚度代价；无有效恢复的伴随项继续使用原存储 FP32 值。仅对有限非负、原均值在既有极小风险带且选中恢复有效的样本，先形成共同工作单位的样本均值，再独立恢复未加权样本均值及阶段加权值。不会以已舍入日志指标再次乘阶段系数。单板未加权指标保持原公开匹配代价，单板单位权重仍直接返回原值。多板极小 `loss_plate` 指标现反映恢复后的样本均值，可能不同于公开物理 FP32 矩阵选中元素的逐板舍入均值；这是对同一数学目标的精度整改，不改变匹配目标或新增损失。
- 公开 `plate_cost_matrix`、`matched_plate_terms/cost`、`match_plate_set`、D4 选择、Hungarian 全局求解、组件日志、阶段角点/厚度 VJP 及 `_RecoveredForwardValue` 的原 live 反向保持；不改变模型、配置、权重格式、EOS、自身历史、跨步梯度或优化器。
- 新增 `test_selected_plate_mean_before_physical_rounding`：真实双板/单板、D4 等价、逆序目标、pair tile 1/8192、不同阶段权重、角点与厚度联合、真零、普通跳过路径、CPU BF16 非重入 checkpoint 和 no_grad，独立 binary64 值与中心 VJP。更新原两项回归中的多板未加权指标断言为独立实际几何参考，保留单板公开指标断言及原梯度验证。
- 新增 `test_real_selected_plate_mean_at_unit_stage_weight`：真实小容量 RGFormer 双板 N+1，FP32/CPU BF16 checkpoint，校准预测头生成确定性板件，实际公开矩阵[0,u]每行不变，未加权 `loss_plate` 恢复u，EOS 加权值u，实际总损失2u，中心预测头梯度及末端未使用几何无梯度通过。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU 线程2，CUDA不可用。新增两项定向通过（3.812秒）；完整 `tests.set_supervision` 按类分两组运行：`TestPlateSetMath` 44项通过（15.000秒），`TestTrainingSequence` 与 `TestRealSampleSupervision` 19项（18通过、1目标CUDA BF16跳过，28.459秒）。合计63项（62通过、1跳过、0失败/错误），均退出0。Python 子进程启动出现与工程无关的环境 spreadsheet runtime warmup 警告，不影响测试退出结果；工程不依赖该运行时。

### 边界与累计待验

- 保留原 FP32 矩阵舍入及允许的 D4/Hungarian 并列；不恢复更早已丢失的几何差值、非候选成本或后续全图梯度量化。原工作单位/尾数算法不保证全域严格正确舍入。联合 stage VJP 的既有作用范围不扩展。未改变 EOS 或最后 Plate+EOS 相加的其他极端舍入边界。
- 目标 Windows/Python3.11/CUDA BF16、FTZ、实际多板近重合分布、恢复候选率及匹配后 O(N) 工作区、实际整网资源和学习集中待验。未重跑全量 test_core、training_engine、完整 CLI；未做性能或真实学习基准。EC-01至EC-144 的原有效待验及 v4.1.111 历史学习证据完整保留，按 README §7 / DESIGN §11.2 统一完成。

## EC-144 · D4/Hungarian 极小角点与厚度联合代价整改

**状态：** 生产源码整改完成，直接相关 CPU 监督模块通过。自主选择已实际复现的匹配代价提前舍入缺陷，依据 DESIGN §5.1–5.5、§6.1、§8.3；不改变正式训练目标、网络结构、匹配算法或计算精度。输入 Git `2c215a277bec002b9e5ae32a035e08818513a00d`；输入 ZIP SHA256 `4a3465ab979ddf045b14cfa81d9356769096ce0f601042db5c0475525f229ab1`。

### 实际缺陷与生产修复

- 实际两个轴对齐板件，正常 .8×.35 完整尺寸、beta=.02、h0=.01、厚度 .04/.0436、厚度权重 u=2**-149。两板中心法向差取 sqrt(2*beta*.35*u)，参考顺序与预测交换。独立 binary64 按实际存储 FP32 参数计算非对应的角点与厚度代价分别为约 0.3500000211u 和 0.3500001418u，分别写回均为0，原生产矩阵全零，Hungarian 错配 [0,1]。数学联合成本约 .7000001629u，一次写回为1u；新版生产矩阵 [[1,0],[0,1]]u、实际正确配对 [1,0]。另有两项约 .55u 的实际错误2u→1u 算例。此为合成范围诊断，不是推荐的训练参数或真实工业学习证据。
- `rgformer/losses.py`：原 `_repair_tiny_d4_means` 的 compact 候选、4096工作块、原角点差与 opposite-pair 归约保持。厚度开启且存在已选 tiny 角点候选时，复用实际已存储绝对厚度差、已有 `_weighted_thickness_binary_value`，按每板对在共同 2**-126 工作单位计算有限正的极小厚度代价，与原未物理舍入的四角均值相加后一次恢复物理 FP32。只对有限正的两项、各自原物理值低于2**-125的候选恢复；零贡献、禁用项、普通及真实非有限路径保留。没有第二次 `nonzero` 或新增设备主机标量同步、FP64设备计算、持久模型状态；新增临时 detached 工作区按原 pair tile 约束，复用联合候选缓冲区执行最小选择。
- `_select_d4_mean` 保留原严格角点 FP32 最小；原角点并列内仅在联合成本能区分时选择较小联合成本，联合仍并列保留首最小。D4 等价小正方形的原角点全零并列可因此恢复正确零角点梯度。普通与 extended 路径共用该选择，矩阵及匹配后重算一致，仍是一次全局 Hungarian，不使用贪心或新的匹配目标。
- `PlateCostTerms` 保留原三个 tuple 字段、解包、字段替换及独立物理组件。新增私有 detached 联合值（仅在候选路径），`total` 属性通过既有 `_RecoveredForwardValue` 以原 live 角点+厚度导数传回；一般 `_replace` 不携带已失效的私有恢复值，内部仅 detach 厚度导数时显式保留同一前向。阶段 EC-139/140 数值恢复与 EC-141/143 解析 VJP 接线保持。联合 Plate 指标可以与两个已量化的独立组件指标之和不同，这是已修复的提前舍入，不另增损失。
- 正式设计、数据契约、施工方案、配置、权重 schema、模型参数、N+1 自身历史、跨步梯度、EOS 和优化器均不改。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2。新增两项通过（3.797秒）。最终完整 `tests.set_supervision` 分两组执行：
- `TestPlateSetMath`：43项通过，13.556秒。
- `TestTrainingSequence` 与 `TestRealSampleSupervision`：18项，17通过、1目标 CUDA BF16跳过，25.445秒。
- 合计61项（60通过、1跳过、0失败/错误），两组实际进程退出0。子进程有无关 spreadsheet runtime warmup 警告，unittest 实际正常退出，工程不依赖该运行时。

新增实际功能测试：
- `TestPlateSetMath.test_joint_tiny_corner_thickness_cost_preserves_matching`：真实两板 Hungarian 交换顺序、假零/假非零、厚度二次及线性分支、正常和宽 h0、正常及极小厚度权重、独立 binary64 实际存储参考、D4 八等价、三种 pair tile、三个公开字段与联合 total、原中心/厚度 VJP、内部厚度 detach 保持同一前向、宽中心 extended 路径、CPU BF16 非重入 checkpoint/no_grad、小正方形真实 D4 并列及非有限/禁用项。
- `TestRealSampleSupervision.test_real_joint_tiny_plate_cost_reaches_training_loss`：包内双板扫描 fixture 和真实小容量 RGFormer，FP32 与 CPU BF16 checkpoint。仅校准实际最终 affine 以构造确定几何；完整 N+1 自身历史、实际匹配和原 Plate/EOS 损失不替换。实际联合匹配矩阵全部为1u，两个独立物理组件指标均为0，未加权 Plate 指标为1u；阶段权重2**100时按独立未舍入参考恢复实际加权损失，两个 ADD 的中心/厚度输出 VJP、实际 FP32 预测头偏置及终止几何排除均通过。不是工业学习验收。

### 边界及累计待验

- 本轮范围是原 tiny D4 候选中有限正角点与厚度两项联合求和的 FP32 舍入；不宣称全域 nearest-even、任意中点、已丢失的更早角点/厚度差、非候选混合尺度、单项自身舍入或所有后续阶段梯度均已恢复。现行三字段接口的联合 total 与组件之和在修复区不保证逐位相等；一般字段替换后不复用原私有联合值。实际存储极小权重仅为诊断条件。
- 目标 Windows/Python3.11/CUDA BF16 需检查真实 FTZ、frexp/ldexp、原有候选 `nonzero` 与新工作区、CUDA scatter/gather 和 `where(out=...)`、D4 并列、实际预测头与 checkpoint。若设备冲刷，记录真实失败阶段，不降低正式精度。新增候选资源为原 tile 内临时工作区，不增加生成或匹配板数限制；未测目标性能、峰值资源或真实学习。
- 未重跑全量 test_core、training_engine、完整 CLI、真实工业训练或目标设备验收。EC-01 至 EC-143 全部原有效待验、真实 TensorBoard/第三方 PLY、正常 EOS、P5、默认容量和 v4.1.111 历史学习证据保持，按 README §7 / DESIGN §11.2 最后统一验证。

## EC-143 · 阶段 Plate 极小四角系数的联合解析反向恢复

**状态：** 生产源码整改完成，直接相关 CPU 监督模块通过。自主选择真实复现的阶段 Plate 四角系数 VJP 范围缺陷，依据 DESIGN §5.2–5.5、§6.1、§8.3；未变更正式训练目标、匹配规则或计算精度。输入 Git `104bd18110d391a11a27ea11ec373d31a8f8ddba`；输入 ZIP SHA256 `3c321252444e6b04fce5b4adfdfd1ca001a450af31301855692a34f4398c7df2`。

### 实际缺陷与生产修复

- 两块实际轴对齐板，中心分别沿法向偏移 +.1、-.1（新增回归改用±.2），beta=.02，禁用厚度项，合法阶段权重5u，u=2**-149。旧真实匹配 `[0,1]`、每板角点代价约.09；原阶段/均值 VJP 依次将 5u/2 舍入为2u、2u/4 舍入为0，全部中心梯度为0。数学上每个选中线性段角点差的 VJP 为±5u/8，单次 FP32 存储为±u；新版中心梯度为±4u。注意±4u是四个实际 FP32 角点 VJP 经原几何图累加的结果，不是把整个中心解析导数一次舍入的值。另有单板法向偏移.012、beta=.02、权重3u，旧每角梯度约为u而数学参考单次舍入为0；新版消除该假非零。
- `rgformer/losses.py`：仅正式加权训练入口传入 `corner_stage_weight`，以实际存储阶段权重/(4N) 的主机已知阈值选择候选。原矩阵 tile、全局 Hungarian 和 D4 首最小保持不变；只在匹配后有梯度的候选路径保留原 live 四角差，宽范围路径保留选中 eighth-unit 向量和掩码，关闭重复的普通角点反向链。
- 私有 `_StageCornerVJP` 将上游、阶段权重、板数、四角1/4、实际存储分量及 `max(beta, ||delta||)` 分解为尾数/指数，避免提前形成次正规阶段系数、径向斜率或溢出物理范数，最后用 `_restore_fp32_units` 写回各角点差 FP32 梯度。零向量维持零梯度；非有限输入/上游不伪造成有限值。宽单位只用于求方向和物理范数，梯度仍返回原 delta 边，不向同一几何重复传导。普通系数、冻结/无梯度、公用未加权匹配接口及原 forward 路径不变。
- 与 EC-141 厚度联合 VJP 独立共存；未改变阶段 Plate 前向值、已有 EC-139/140 前向数值恢复、未加权日志、EOS、N+1 历史、数据规范、参数布局或配置。匹配后新增候选工作区为 O(N)，不增加矩阵计算、设备主机标量同步、设备 FP64 生产计算或持久状态。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2。新增2项定向测试通过（3.378秒）。完整 `tests.set_supervision` 分两组运行：
- `TestPlateSetMath`：42项通过，11.869秒。
- `TestTrainingSequence` 与 `TestRealSampleSupervision`：17项（16通过、1目标 CUDA BF16跳过），22.033秒。
- 合计59项，58通过、1跳过、0失败、0错误，两次进程退出0。Python 子进程出现无关 spreadsheet runtime warmup 警告；unittest 实际正常退出，工程不依赖该运行时。

新增实际功能测试：
- `TestPlateSetMath.test_stage_corner_vjp_preserves_subnormal_coefficients`：实际单/多板 Hungarian、不同 D4 表示及 tile；独立 binary64 存储角点差解析参考；假零、假非零、正负零和大上游、正常阶段、二次/线性/零向量、普通与宽物理范数及溢出角点分量、预测和参考中心 live VJP、非有限上游传播、CPU BF16 非重入 checkpoint/no_grad、联合厚度边。
- `TestRealSampleSupervision.test_real_subnormal_stage_corner_vjp_reaches_fp32_head`：包内真实双板样本的扫描输入与实际小容量 RGFormer；只校准真实最终 affine，构造基于实际预测的合成监督偏移，完整 N+1 自身历史、真实匹配、正式损失。两次 ADD 的 FP32 中心梯度各为[0,0,-4u]，中心最终 FP32 bias 梯度[0,0,-8u]，终止几何无梯度；FP32 和 CPU BF16 checkpoint 均通过。此为定向功能算例，不是工业数据学习证据。

### 边界及累计待验

- 本轮保证范围修复的目标是选中物理角点差的一阶 VJP，不声称全域 nearest-even、任意高阶导数、已丢失的更早角点差分量、正常阶段系数下任意上游，以及后续几何或网络/优化器梯度和均值的次正规正确舍入。尤其真实中心/旋转/尺寸 Jacobian 的 FP32 汇合及设备 FTZ 仍需统一验证；合成极小权重不是推荐训练参数。
- 未重跑全量 test_core、training_engine、完整 CLI、真实学习、目标 Windows/CUDA BF16 或资源基准；全部 EC-01 至 EC-142 原有效待验与 v4.1.111 历史学习证据保持。目标设备需测量该分支的 frexp/ldexp、wide 单位与 FP32 预测头、checkpoint、实际候选率和长序列资源；不宣称整网加速或学习收益。

## EC-142 · 平衡 EOS 极小组系数的解析反向恢复

**状态：** 生产源码整改完成，相关 CPU 监督模块通过。自主选择已复现的平衡 EOS 阶段加权 VJP 缺陷，依据 DESIGN §6.1 及原 FP32/Softplus 契约。输入 Git `5357cdc91959c2e94bb57da6a9d6b4f9ca53e0e2`；输入 ZIP SHA256 `bcf4521a68dc6a0e4ee63826d97b9e51f80012599896d67a2bb80c7ac62c4de6`。

### 实际缺陷与修复

- 令 u=2**-149，实际 FP32 logits [0,0,0]（两次 ADD、一次 EOS），合法 EOS 阶段权重5u，上游1。原链在 stage×0.5 及 ADD 组除以2时提前舍入，得到 logits 梯度 [0,0,-u]；独立 binary64 公式给出每项 [5u/8,5u/8,-5u/4]，各自写回 FP32 为 [u,u,-u]。新生产实现恢复该梯度。原前向加权损失3u、未加权日志 log(2) 不变。另有实际存储 logits [.4054651,.4054651,-.4054651]、权重3u 的原 ADD 假非零梯度恢复为零；负值及混合尾部案例覆盖。
- `rgformer/losses.py`：在 `_balanced_eos_values` 入口依据 host 已知实际 FP32 阶段权重/(2N)、梯度状态选择联合路径；普通阶段系数沿用原 live graph。仅在候选路径去除旧 EOS 反向链，保持原有前向 BCE、尾部数值恢复及日志计算。`_StageEOSVJP` 保存 logits，在 backward 中将实际上游、阶段权重、ADD 数、两个组的 1/2、既有 FP32 Softplus 斜率联合分解为尾数/指数；极负输入保留 exp(x/4) 的四次乘积工作单位，最后使用 `_restore_fp32_units` 恢复 FP32，终止 EOS 符号独立处理。非有限输入/上游使用原传播表达式，正式样本有限性检查不放松。
- 不修改 Plate 损失、D4/Hungarian、N+1 展开、自身预测历史、模型参数或配置。新增路径的工作量为 O(N)，没有新增设备 host scalar 同步、FP64 设备计算或持久状态。普通路径仅有 host 判定。前向损失及日志接口不变。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2。新增两项定向测试通过（2.606秒）；完整 `tests.set_supervision` 57项（56通过、1目标 CUDA BF16 跳过、0失败/错误，30.622秒，退出0）。

- `TestPlateSetMath.test_balanced_eos_stage_vjp_preserves_subnormal_group_coefficients`：独立 binary64 参考，实际存储 FP32 logits、阶段权重及上游；单/多 ADD、假零/假非零、正负/零上游、大/小有限上游、负尾、线性阈值、普通阶段精确对照、no_grad 与非重入 checkpoint、非有限传播。
- `TestRealSampleSupervision.test_real_subnormal_eos_group_vjp_reaches_fp32_head`：包内真实小容量 RGFormer 与实际双板 fixture，FP32 和 CPU BF16 checkpoint；仅校准实际 EOS 最终 affine 为零 logits，正式训练仍执行完整预测历史、匹配和总 loss。核对三步输出 VJP [u,u,-u]、实际 FP32 EOS 预测头 bias +u、普通 Plate 分支 live 梯度和原前向。未以替代模型或替代损失通过测试。
- Python 子进程有无关 spreadsheet runtime warmup 警告；unittest 正常退出0，工程不依赖该运行时。未重跑全量 test_core、training_engine、完整 CLI、真实工业训练或目标设备验收。

### 边界及待验

- 本轮是极小阶段 EOS 组系数的一阶 VJP 范围修复，不宣称所有近中点正确舍入、任意高阶导数、正常阶段系数下任意极端上游或后续网络/优化器次正规乘加均已恢复；不改变正常阶段路径，也不将合成极小权重当作推荐训练超参数。
- 目标 Windows/CUDA BF16 的次正规数、FTZ、frexp/ldexp、最终 FP32 head、实际 backward/checkpoint、默认容量资源及真实数据学习待统一验证；本轮无性能或学习基准。EC-01 至 EC-141 全部原有效待验和 v4.1.111 学习证据继续保留。

## EC-141 · 阶段 Plate 极小均值系数的厚度解析反向恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能测试通过。自主选择已实际复现的阶段加权厚度 VJP 缺陷，依据 DESIGN §5.1–5.3、§6.1、§8.3；保持原匹配、正式目标和精度。输入 Git `a223e3cf7af5e4c1eb8bb19ee89dacaf991f3193`；输入 ZIP SHA256 `e0f36d3096847413350a034a472f7e35b4729a8e90a7f8c6e0c2069a17d639a7`。

### 实际缺陷与修复

- 两块轴对齐板，中心 x=0/2，参考厚度 .04，预测 .05/.03，合法有效 Plate 权重 2**-149、h0=2**-70、beta=.02、厚度权重1。旧生产 `match_plate_set` 实际匹配 [0,1]，物理成本 [1.1805918142314578e19,1.1805915943291322e19]，实际加权 loss 1.654361342202596e-26；但阶段权重除以2在 FP32 反向先舍入为0，导致厚度梯度 [0,0]，数学参考 [8.271806125530277e-25,-8.271806125530277e-25]。本轮恢复为参考值，前向 loss 不变。正常 h0=.02 与较大合法厚度权重也可复现同类缺陷；不是实际工业超参数推荐。
- `rgformer/losses.py`：在正式 `sample_training_loss` 的匹配后归约传入已有 beta/h0/thickness_weight。仅在 host 可知的实际存储阶段系数 / N 低于 FP32 tiny、厚度开启且 live 厚度差有梯度时，替换该厚度项的原梯度边。复用同一物理前向及 EC-135/139/140 恢复，角点等原 live graph 仍接收原 grad_output；由 `_StageThicknessVJP` 从实际选中 `abs_h` 联合归约 `g*lambda/N*w/h0*min(abs_h/(h0*beta),1)`，借用既有 `_thickness_binary_parts` 和 `_restore_fp32_units`，保留符号由原 abs/相减图传回，不重复累积旧厚度梯度。真零、禁用、冻结、no_grad 与非有限上游按原语义。
- 新增数值工作仅在匹配后的反向 O(N)，不增加成本矩阵计算、额外设备同步、FP64 设备算术或持久缓存。公开 `PlateCostTerms`/`PlateMatch`、匹配/重算、正式模型、配置、推理及评价不变。普通权重路径仅增加 host 条件检查，不替换其原图。

### 实际功能证据

Linux CPU / PyTorch 2.10.0+cpu，CPU线程2。最终新增2项通过（3.458秒）；完整 `tests.set_supervision` 55项（54通过、1目标CUDA BF16跳过、0失败/错误，29.004秒，退出0）。

- `TestPlateSetMath.test_stage_mean_thickness_vjp_preserves_tiny_coefficient`：实际 D4/Hungarian、普通及小 h0、不同实际阶段权重和板数、线性/二次、正负/真零、两种 tile、参考厚度反向、外部正负及零上游、CPU BF16 非重入 checkpoint、no_grad。核对原前向逐位相同、独立 binary64 VJP、原角点 VJP、普通路径、禁用/冻结与非有限上游。
- `TestRealSampleSupervision.test_real_tiny_stage_mean_thickness_vjp_reaches_head`：包内真实小容量 RGFormer FP32/CPU BF16 checkpoint、实际数据库 fixture 的 h0、双板自身预测历史及 N+1 正式监督，正常 h0、阶段权重2**-149、厚度权重2**100，核对独立加权 loss、两次 ADD 实际厚度梯度、终止步厚度排除、厚度预测头 bias/weight 反向。校准头权重隔离直接 VJP，不宣称真实学习或已测任意跨步梯度数值。
- Python 子进程存在无关 spreadsheet runtime warmup 警告，unittest 正常退出0；工程不依赖该运行时。未重跑全量 test_core、training_engine、完整 CLI、真实工业训练或目标设备验收。

### 边界及待验

- 只针对阶段权重/N 的次正规风险修复选中厚度解析一阶 VJP；不修改角点或 EOS 的阶段梯度、已丢失的原厚度差、正常系数下任意极端上游、后续参数化/特征乘加的下溢或真正不可表示的结果。不保证全域正确舍入、任意高阶导数或实际 FTZ。
- 目标 Windows/CUDA BF16 的 `frexp/ldexp`、实际设备存储值、次正规数、反向与 checkpoint、O(N) 反向工作区、时延/整网显存及实际数据学习集中实测。本轮无性能或学习基准，不承诺加速或真实学习改善。EC-01 至 EC-140 全部原有效待验与 v4.1.111 学习证据保留。

## EC-140 · 选中厚度极小代价与阶段 Plate 权重联合恢复

**状态：** 生产源码整改完成，直接相关 CPU 监督模块通过。自主选题依据 DESIGN §5.1–5.3、§6.1、§8.3；只修复匹配后极小厚度项进入阶段 Plate 权重的数值断点，不修改正式损失、匹配、几何、网络或配置。输入 Git `4f385c1f7809fd8f31205823783c69271dfd92ba`，输入 ZIP SHA256 `ef76f6864c1a8fc0f70f27a4b1807b449663ecdaff123a0820b5682c7017d4a4`。

### 真实缺陷与生产实现

- 单板真实几何，板厚参考 .04、预测 .0425、h0=.01、beta=.02、厚度权重 u=2**-149（均按实际 FP32 存储值），阶段 Plate 权重2**100。旧生产矩阵及物理 matched 成本合法舍入为0，EC-139 阶段值仍为0；独立 binary64 参考约4.263258900072961e-16，本轮实际匹配加权值约4.263259230945151e-16，原/新厚度 VJP 均为1.7763568394002505e-13。这是合成数值范围诊断，不是推荐超参数或实际工业学习证据。
- `rgformer/losses.py`：从现有 `_weighted_thickness_forward` 抽取 `_weighted_thickness_binary_value`，保持公开物理厚度成本的原普通及范围保护算法和操作顺序。二次区直接保存 w*r²/(2*beta) 的尾数与指数，线性区保存 w*r*(1-beta/(2*r))；不先恢复 normalized ratio、radial 或未加权物理厚度成本。仅在原 EC-139 匹配后 stage-only 请求中，从有限正的已存储 FP32 绝对厚度差、有限且小于2**-125 的非负存储厚度成本恢复2**-160工作单位，拒绝非有限或无效修复。
- 私有 `_PlateStageUnits` 独立保存角点与厚度的工作值和有效掩码；只有至少一项可恢复的行才分项合并，未恢复伴随项以原存储物理值转换到相同单位，普通行保留原存储总成本。整样本有限非负且原均值处于原风险带时，工作单位均值与实际存储 FP32 阶段权重合并后一次恢复物理量。禁用厚度不计算其工作区。公开 `PlateCostTerms`、`PlateMatch`、D4 首最小、global Hungarian、矩阵并列、未加权日志和旧普通路径均不变。
- 仍采用已同步 CPU 匹配选中值保守预筛，仅实际阶段 Plate 权重>1 的小均值样本进入；不在 N×N tile 新增计算或 host-device 同步。工作区为匹配后 O(N)，无新增 autograd 保存；`_RecoveredForwardValue` 继续传递原 live VJP，不修改原厚度解析反向、原角点反向、完整跨步梯度、EOS 或优化器。已有 EC-139 厚度伴随项的加权目标参考更新为独立未舍入厚度公式，公开物理成本/metric断言保留。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2。新增2项及调整后的 EC-139 伴随项用例定向3项通过（7.301秒）。最终完整 `tests.set_supervision` 53项（52通过、1目标CUDA BF16跳过、0失败/错误，26.158秒）。

- `tests.set_supervision.TestPlateSetMath.test_stage_weight_recovers_unrounded_selected_thickness`：单板、多板、正负厚度差、真零、正常 beta 的线性/二次、极小有效厚度权重、宽 h0 的小归一化量、角点/厚度共同恢复、D4八等价、三种 pair tile、原 public 矩阵/配对及物理日志、独立 binary64 参考、厚度/中心 VJP、CPU BF16 非重入 checkpoint/no_grad、禁用项及普通预筛。
- `tests.set_supervision.TestRealSampleSupervision.test_real_stage_weight_recovers_zero_stored_thickness`：实际小容量 RGFormer 双板 N+1 FP32/CPU BF16 checkpoint、自身预测历史、相同存储几何与实际不同厚度参考，二次和线性项均合法舍入为0；实际矩阵全零，匹配并列不变，真实阶段加权 Plate 及总 loss 非零，厚度输出/厚度预测头偏置梯度及非零有限权重梯度通过。未用替代模型或额外监督。
- 本轮只执行直接相关功能回归，不重跑全量 test_core、training_engine、完整 CLI 或真实工业训练。

### 边界及待验

- 只恢复匹配后候选的前向数值，从已存储 FP32 厚度差及原已恢复角点差出发；不恢复更早的原始参数/差值舍入、矩阵中分别量化的角点和厚度或普通非候选成本。不改变原匹配并列与 D4 首最小；没有全域正确舍入证明。公共单位近中点、真实次正规/FTZ、原有梯度/非有限及不可表示边界仍存在。只在实际有效阶段权重>1 时收集工作区。
- 目标 Windows/CUDA BF16 的 `frexp/ldexp`、位模式与实际 FTZ、真实权重/候选率、O(N) 匹配后临时工作区及实际整网训练资源仍待验。未测性能，不承诺提速或学习收益。所有 EC-01–EC-139 原有效待验和 v4.1.111 历史学习证据保持，按 README §7 / DESIGN §11.2 最后统一验证，无需用户本轮逐项验证。

## EC-139 · D4 选中角点极小代价的阶段权重联合恢复

**状态：** 生产源码整改完成，直接相关 CPU 监督模块通过。自主选题依据 DESIGN §5.1–5.3、§6.1、§8.3；本轮只修复已选极小角点代价进入正式阶段 Plate 权重的数值断点，不修改设计公式、模型结构、数据契约、两项监督或配置。输入 Git `84c0afb77c0fdf5ae51708a047f83585b46e9a97`，输入 ZIP SHA256 `aabb4c4918222a230ce54dc3f98a499143446768c375e8a6ab9378e765c92413`。

### 真实缺陷与生产实现

- 用正常板件尺寸及 beta=.02（以实际 FP32 存储值为准），构造中心 z 偏移使四角径向代价约为 0.25u，u=2**-149。原 EC-138 矩阵及匹配后物理代价均合法舍入为0；当有效阶段 Plate 权重为2**100，原生产加权项仍为0，而独立 binary64 参考为4.440891569105034e-16。本轮实际 `match_plate_set` 同一生产匹配内核和阶段归约恢复至该参考值；中心 VJP 原/新均为 [0,0,237265648]。该范围诊断不是推荐的超参数或真实学习证据。
- `rgformer/losses.py` 保留原 public `PlateCostTerms`、`PlateMatch`、`plate_cost_matrix`、`matched_plate_terms`、`match_plate_set` 等接口及原物理 FP32 数值。普通、extended D4 选择走同一已有 EC-138 物理值修复，首最小与全局 Hungarian 不变；内部匹配结果仅在需要时携带 `_CornerStageUnits`。实际已同步至 CPU 的选中矩阵代价均值以两倍风险带为保守预筛，最终以匹配后 live 物理均值判定。有效存储 FP32 权重不大于1或普通样本不进入 stage-only 计算。没有新增 host-device 同步、矩阵排列或持久缓存。
- 对已选有限普通四角差，复用 `_corner_radial_work_units`，以2**-160 为阶段工作单位，在二次区由工作坐标平方和与存储 beta 尾数/指数计算，线性区在工作尺度扣除半 beta；保留 opposite-pair D4 归约。`_weighted_matched_plate_values` 仅在实际有限非负 matched 样本未加权均值小于2**-125时，将选中 tiny corner 工作均值与原已存储的 weighted thickness、其他普通行的存储总成本共同归约，乘实际存储阶段权重后恢复物理量。避免仅用已经舍入的 corner/样本日志重建训练 loss。没有新增 FP64 设备计算；CPU 的预筛不是生产几何精度路径。
- 原 EC-135 `_weighted_plate_values` 的普通与仅存储成本回退仍保留；校正通过原 `_RecoveredForwardValue` 传回原 live loss VJP，不改变选中匹配、角点差图、厚度 VJP、历史图、EOS 或优化器。冻结几何路径也可计算前向数值。新工作单位仅参与候选样本的匹配后 O(N) 局部计算，不增加全排列工作量或额外 autograd 保存。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2。旧输入 Git 源码直接加载与新生产代码最小算例比较如上。新增两项及上一轮三项直接相关回归先实际执行（5项通过，8.447秒）；最终完整 `tests.set_supervision` 51项（50通过、1目标CUDA BF16跳过、0失败/错误，19.327秒）。

- `tests.set_supervision.TestPlateSetMath.test_stage_weight_recovers_unrounded_selected_corner_mean`：正常 beta 和板件尺寸、单板/多板、真实 D4 八种表示、两种 pair tile、公开三字段 terms 与真实匹配不变、零/非零次正规混合、独立 binary64 几何与 VJP、非重入 checkpoint、CPU autocast/no_grad、极小 beta 的二次/线性、宽中心但普通选中差、已存储厚度项及普通路径。
- `tests.set_supervision.TestRealSampleSupervision.test_real_stage_weight_recovers_zero_stored_corner_mean`：实际 RGFormer FP32 和 CPU BF16 checkpoint、包内真实代码的双板 N+1 监督、自身预测历史，实际存储中心/旋转及长宽构造参考。四角径向代价约[.15,.15,.35,.35]u，全部匹配代价及未加权 metric 均为0，实际加权 Plate 项为非零；真实总 loss、中心/旋转 live VJP 与两预测头偏置梯度对照通过。
- 原 EC-135、137、138 的真实网络测试保留原矩阵/匹配/metric/VJP 断言；仅将已选 tiny corner 的**加权 loss** 参考更新为实际存储几何在径向均值舍入之前的独立 binary64 公式。这是 EC-139 的明确修复，不再要求旧的先物理舍入再加权值。EC-137 的0.75u径向项不再先量化成1u进入加权；EC-138 的约0.99u 同理。完整既有监督模块回归实际通过。

### 边界及待验

- FP32 存储矩阵仍可能出现舍入并列；本轮不利用 stage-only 工作单位重新排序候选、改变 Hungarian 或 D4 首最小。未加权指标仍按原 FP32 物理匹配成本定义，允许为0而实际加权项非零。本轮不恢复更早角点差、已量化的厚度项或其他非候选中间值，不保证全域最近偶数正确舍入、次正规/FTZ 或任意上游梯度的范围恢复。
- 仅有效存储权重>1且原样本均值处于风险带时启用；权重<=1、普通样本、非有限或不可用候选保持原路径。真实不可表示值的原数值失败语义不变。原候选选中差仍以存储 FP32 为基准；极端低位不是实际工业学习收益证据。
- 目标 Windows/CUDA BF16、`frexp/ldexp` 和次正规/FTZ、实际矩阵与匹配后普通/宽路径候选、真实板数和候选率、O(N) 工作区及实际训练峰值/耗时仍待实测；本轮未重跑全量 test_core、training_engine、完整 CLI 或真实训练，不承诺性能或学习改善。全部此前待验及 v4.1.111 学习证据保持，按 README §7 / DESIGN §11.2 集中验证，无需本轮用户逐项验证。

## EC-138 · D4 极小径向代价的四角联合归约恢复

**状态：** 生产源码整改完成，直接相关 CPU 功能测试通过。自主选题依据 DESIGN §5.1–5.3、§6.1、§8.3；不改变几何参数化、D4/Hungarian、两项监督、正式精度与配置。输入 Git `a8681adc373168bcbd0f51026b80d1ae80123a4b`，输入 ZIP SHA256 `104d6ae26a9fde0c9b69a3d5bc7ef71c9e0f8b58f05077246897fbf6a853d74f`。

### 真实生产缺陷与修复

- 最小复现采用板长宽 .3/.2、厚度 .01、beta=.02（以实际 FP32 存储值计算）、极小的 x 轴旋转与 z 平移，禁用厚度监督。令 u=2**-149，四个径向代价约 [.49,.49,1.49,1.49]u；独立 binary64 参考均值约 .99u，写回 FP32 为1u。EC-137 仍先将四个物理径向项分别舍入为 [0,0,1,1]u，四角均值落在0.5u并舍入为0。实际 `plate_cost_matrix` 与 `matched_plate_terms` 旧值均为0。本轮恢复为1.401298464324817e-45。两个不同板件互为预测/参考倒序的矩阵由全零恢复为 [[u,0],[0,u]]，不再因假零发生错误对角匹配。
- `rgformer/losses.py`：保留原 4×4 径向代价及 opposite-pair 八种 D4 均值；仅对原有限非负候选均值小于2**-125，压缩原 pair/permutation 行号并每4096候选读取其四条已修复的角点差。选中行从实际存储分量取二进制单位，二次区从工作坐标平方和与 beta 尾数/指数直接得到公共2**-126工作单位的径向值，线性区在工作坐标先扣半 beta；四角归约后一次恢复物理单位。排除非有限、真零（保留原值）及非有限修复结果；不使用 FP64 生产计算。原宽分量路径仅修复有限普通角点组成的候选，不将宽路径非有限 sentinel 转为有限输入。
- 普通与 extended D4 选择均在求最小值之前应用同一修复。选中 matched 重算使用已有 `_RecoveredForwardValue` 返回修复后的选择值，反向仍走原四角 live 图及 EC-137/既有解析 VJP；不增加持久状态、额外 autograd 保存、裁剪或匹配约束。
- 两项新功能测试覆盖正常 beta/长宽、D4 八等价、pair_chunk=1/3/8192、实际全局 Hungarian、非零匹配项中心/旋转梯度、CPU BF16 autocast/非重入 checkpoint、极小 beta 下混合线性/二次角点。实际两板 RGFormer 的 FP32 与 CPU BF16 checkpoint 运行真实 N+1 监督，实际存储预测板构造独立参考；原每角舍入导致 Plate 加权贡献为0，本轮与 EC-135 配合恢复为 u×2**100/2=2**-50，未加权 metric 仍合法舍入为0；中心与旋转头反向与独立参考一致。合成极端诊断不是实际工业数据的学习证据。

### 实际测试

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，新增2项（3.190秒），完整 `tests.set_supervision` 49项（48通过、1目标 CUDA BF16 跳过、0失败/错误，20.040秒）。 执行 `python -m unittest -v tests.set_supervision`（CPU线程2）。新增 `test_tiny_d4_mean_recovers_before_physical_rounding` 和 `test_real_tiny_d4_mean_reaches_prediction_heads` 均通过。既有宽角点、近抵消、EC-137、厚度、EOS、普通与实际小容量整网监督回归通过。Python 子进程有无关的 spreadsheet runtime warmup 警告，unittest 正常退出0；项目不依赖该运行时。

### 边界及待验

- 修复仍从已存储的角点差出发，不能恢复更早的参数/角点差舍入；不是任意 FP32 输入的正确舍入证明。公共单位中的平方和/分支/平均仍有正常 FP32 舍入，极小相对项、精确中点附近、非有限宽角点与后续权重/梯度表示存在原边界。不宣称真实训练学习收益或加速。
- 候选 mask/`nonzero` 每原 pair tile 一次，可能引入 CUDA 同步；候选索引随 tile 容量，四角工作区最多4096候选。未测目标 GPU 峰值显存、耗时、真实近重合分布或 FTZ。现行正式与 smoke YAML、所有模型参数、数据/技术/施工规范、生成、评价、依赖及既有学习证据不变。全量 test_core、training_engine、CLI、目标设备、真实数据及全部 EC-01–EC-137 待验保留。

## EC-137 · D4 次正规角点径向代价与解析梯度恢复

**状态：** 生产代码完成，直接相关 CPU 功能测试通过。自主选择已复现的 D4/SmoothL1 数学偏差，依据 DESIGN §5.1–5.3、§6.1、§8.3；保持正式几何、匹配、两项损失、FP32 网络关键路径及配置。输入 Git `868523acb25b1d77348acf3fdbe1e7124dab7d14`，输入 ZIP SHA256 `13f88009d925e2d745353532a2a48be4279c69dc5fd5a573958998eda5bea402`。

### 已复现生产缺陷

- 令 u=2**-149，两个实际板件的第一块对应角点中心差为 (u,u,u)，第二块完全重合，正常板长宽、轴对齐、参考顺序倒置，禁用厚度项。实际范数为 sqrt(3)*u，而旧物理 FP32 范数已先舍入为 2u。beta=2u 时，旧矩阵/匹配后代价为1u，但旧中心 VJP 为每轴0.5773502588272095，独立解析二次区参考为0.5；修复后值仍为1u，梯度为0.5。beta=3u 时旧匹配代价为1u、中心 VJP 为每轴0.38490018248558044；实际二次代价恰为0.5u，应最近偶数舍入为0，修复后代价0、梯度0.3333333432674408。beta=4u 时旧梯度0.28867512941360474，修复后0.25。上述为正常板件尺寸、极小中心偏移及极小合法 beta 的范围诊断，并非真实数据分布或推荐超参数。
- 线性区同样不能先对物理范数与半 beta 单独进行次正规舍入。beta=u、原中心差三分量各为 u 时，修复后的对应四角代价为1u，方向 VJP 为1/sqrt(3)。

### 生产实现

- `rgformer/losses.py` 新增 `_tiny_corner_mask`、`_tiny_corner_work`、`_tiny_corner_forward`、`_tiny_corner_vjp` 和 `_TinyCornerRadial`。风险带为原物理距离严格低于2**-125的有限非零普通单位向量；排除 half/wide 输入和真零。将实际 FP32 分量除以2**-126，令非零分量进入正常工作尺度；二次区直接对工作向量平方和除以实际存储 beta 的尾数并恢复二进制指数，避免平方已舍入的范数；线性区先在共同单位扣除半 beta，再恢复物理值。`_radial_corner_terms` 仍是矩阵及匹配后重算的共用入口；`_ExtendedSelectedCornerMean.backward` 也对同一选中宽行中的普通极小向量复用直接 VJP。
- 对匹配后选中角点，在二次区直接用 `g*delta/beta`，复用现有小斜率指数恢复；线性区使用工作单位方向 `g*delta/||delta||`。自定义函数将校正梯度直接交还原 live delta，仅非候选将上游传回原 norm/rho 图；不对选择掩码求导，不 detach 中心/旋转/尺寸，不改变 D4 首最小、Hungarian、原四角均值、真实非有限传播或跨步训练。
- 当 beta > 2**-100，风险带内所有对应二次代价必舍入为零，故无梯度矩阵保持原计算，不新增本轮候选扫描；匹配后活图仍执行候选筛选及直接 VJP。其他合法 beta 的矩阵在现有 tile 中使用设备内掩码和 FP32 工作单位，无额外 host scalar 决策、不新增持久缓存、FP64 网络运算或依赖。普通 forward、half/wide 路径及既有修复保持。该实现是局部 FP32 范围恢复而非全域精确平方和/开方、比值及最近偶数舍入保证；四角及样本均值仍保留原存储代价边界。

### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，torch CPU 两线程。新增两项定向测试实际通过（3.118秒）；最终完整 `tests.set_supervision` 47项（46通过、1 CUDA BF16 跳过、0失败/错误，15.881秒）。

```text
tests.set_supervision.TestPlateSetMath.test_subnormal_corner_norm_uses_unrounded_radial_and_vjp
tests.set_supervision.TestRealSampleSupervision.test_real_subnormal_corner_radius_reaches_center_head
tests.set_supervision
```

测试涵盖实际两板矩阵/反序 Hungarian、D4八等价、不同 pair tile、次正规 beta 的线性/二次分支、精确半单位中点、符号与真零、普通 beta 大上游下的极小分量 VJP、FP32/CPU BF16 非重入 checkpoint；独立参考来自实际存储分量的 binary64 平方和及解析方向，而非调用被测损失。真实两板 RGFormer 使用包内点云、完整 N+1 自身历史、实际 FP32 最后预测 Linear、实际参数化和目标中心校准；一个目标偏移、另一个完全匹配，配合既有 EC-135 多板非单位权重修复，未加权 Plate metric=0 而实际加权 Plate=2**-50，两个 ADD 中心 VJP 之和与最终中心偏置梯度为 (+,-,+)2**98。FP32 与 CPU BF16 checkpoint 两路实际总损失和反向均通过。固定几何头及极端参数仅为诊断，不是工业学习结果。

### 边界与累计待验

本轮未执行目标 Windows/CUDA BF16、FTZ、默认容量及真实数据/训练资源实测，未重跑全量 test_core、training_engine 或完整 CLI。原 FP32 相减及位模式在 FTZ 后端可能已冲刷；三项平方和、平方根和比值在工作单位仍有常规舍入，近中点、后续均值、极小上游梯度和非候选舍入不宣称全域修复。普通 beta 不增加无梯度矩阵额外计算，但匹配后活图增加候选掩码/局部 VJP 运算；极小 beta 矩阵也增加 tile 内工作区。未测性能，不承诺训练吞吐、学习或正常 EOS 改善。全部 EC-01 至 EC-136 原有效待验与历史 v4.1.111 学习证据保持，按 README §7 / DESIGN §11.2 集中完成，无需用户本轮单独验证。

## EC-136 · D4 薄板角点差原始乘积残差恢复

**状态：** 生产实现完成，直接相关 CPU 功能测试通过。依据 DESIGN §1.1、§5.2–5.3、§6.1 的原几何、D4/Hungarian 与两项监督；本轮自主选题为已复现的正常归一化尺寸薄板几何差异丢失。输入 Git `62de8089c87b297f39369d9ff911db576d444791`，输入 ZIP SHA256 `d81d93818203617c26164aade3fab311573f94bfb92d5d083beb0b7c5d9c5bcc`。

### 真实缺陷与生产实现

- 实际正交45°旋转、长1、宽约1e-5 的矩形中面，宽度从9.999999747378752e-6变为1.0000000656873453e-5（相差一个 FP32 ULP，即9.094947017729282e-13）。原生产相对四角逐位相同；D4/Hungarian 匹配代价为0，宽度 VJP 为0。beta=.01、禁用厚度项；独立实际存储几何参考约1.0339757302998019e-23（以 Python .01 为 beta）。本轮修复后实际代价1.033975686805194e-23，宽度 VJP -2.2737367544323206e-11。两板同中心、三种相邻宽度组成的矩阵旧四个代价均为0，无法区分宽度；修复后代价比例符合独立解析参考，Hungarian 列顺序为[1,0]而非平局默认[0,1]。
- `rgformer/losses.py` 新增 `_CornerProducts`、`_prepare_corner_products`、`_recover_corner_products`。每集合构造一次原半尺寸、旋转列轴、局部乘积尺度及有效性；按现有 pair_chunk 切片，匹配后实际配对使用同一内核。只对有限原中心/旋转/正尺寸、精确半尺寸、最大局部乘积至少最低正规且原角点差绝对值不超过8倍 FP32 epsilon×该尺度的风险分量恢复。结构上精确的单一单位轴/零轴局部项及同角点完全相同因素可略过。筛选依据原局部乘积，不使用大的共同世界中心扩大候选。
- 以原行号压缩标量分量，在每个最多4096分量的工作块中，从实际存储中心、两块板各自有符号的旋转列轴和原半尺寸构造六个乘积；复用 `_exact_six_product_sum` 原设备内整数实现，按 nearest-even 一次写回 FP32。原低字角点差、D4 宽分量恢复、非候选路径及原非有限传播不变。共同数值选择器 `_RecoveredForwardValue`（原 `_RecoveredLossValue`）直接返回校正值并传递原 live VJP；后续距离和 D4 选择使用实际校正值，匹配后仍对原 center/rotation/extent 可微。没有新增模型参数、持久缓存、依赖、FP64 网络后端、损失或生成限制；正式与 smoke YAML 不变。
- 本轮只处理已识别的局部乘积及相对角点舍入风险；并非全域精确 D4。半尺寸不能精确表示、局部尺度全次正规、已非有限角点、非候选常规舍入及后续范数/损失/梯度的 FP32 边界保留现有路径。候选 nonzero 每个 pair tile 有可能引入目标 CUDA 同步，且多候选有整数工作区开销；4096是单工作块的分量数，不是板数限制或整网显存保证。

### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，OMP/MKL 线程2。新增2项定向通过（2.827秒），随后最终完整 `tests.set_supervision` 45项：44通过、1 CUDA BF16 跳过、0失败/错误（13.422秒）。同模块在添加专项前的43项也通过（42通过、1跳过、12.057秒）。

```text
tests.set_supervision.TestPlateSetMath.test_narrow_rotated_corner_products_preserve_hungarian_and_vjp
tests.set_supervision.TestRealSampleSupervision.test_real_narrow_rotated_width_residual_reaches_prediction_head
tests.set_supervision
```

实际两板矩阵/Hungarian、D4八等价、不同 pair_chunk、强制小修复块、真零、原存储中心和四项乘积的独立 Fraction 残差、FP32/CPU BF16 checkpoint 及一阶/高阶 VJP 均核对。真实双板 RGFormer 通过实际预测头参数化产生旋转窄板，以实际预测为精度诊断参考、仅令一个目标宽度增加一 ULP；完整 N+1 自身预测、匹配、总损失及反向均执行，两个 ADD 的宽度梯度和与独立解析参考一致，预测头宽度偏置梯度为负。固定头校准和人工近等宽板是诊断手段，不是真实工业学习证据。运行子进程有无关 spreadsheet runtime warmup 警告；unittest 退出0，工程不依赖该运行时。

### 边界与累计待验

未测试目标 Windows/CUDA 整数位模式、候选压缩同步、FTZ、默认容量实际矩阵/匹配反向资源及真实薄板分布；未重跑全量 test_core、training_engine、CLI、实际训练。本轮不承诺吞吐/峰值显存或学习改善。原 EC-01 至 EC-135 的全部有效待验、P5 与历史 v4.1.111 学习证据保持。

## EC-135 · 匹配后 Plate 均值与阶段权重范围保护

**状态：** 正式生产源码完成，直接相关 CPU 功能测试通过。自主选题依据 DESIGN §5.3、§6.1、§8.3 的无序匹配、样本均值、阶段加权两项监督及 FP32 路径。输入 Git HEAD `1f2a9ce4542fc0c4adfc6e554584ca62460dfb3d`。

### 真实缺陷与生产实现

- 实际 D4/Hungarian 两板算例：第一块中心法向偏移约5.2939559203393774e-24，beta=.01，第二块完全重合，禁用厚度项。实际匹配代价的 FP32 位模式 [1,0]。旧 `_mean_nonnegative(costs,0)*2**100` 将半个最小次正规单位提前舍入为0；独立 binary64 按实际存储代价先均值再乘权重的参考为8.881784197001252e-16。旧中心 z 梯度为-335544320，前向丢失目标贡献而 VJP 非零。
- `rgformer/losses.py` 新增 `_weighted_plate_values`：保留 `_mean_nonnegative` 日志与原 live 加权图；对多板、非单位实际 FP32 权重、有限正峰值且原均值低于 FP32 最低正规值的候选，以峰值 `frexp` 二进制指数建立工作单位。两段正常范围 `ldexp` 缩放匹配代价，归约非负均值，合并权重尾数/指数，再复用原厚度恢复原语 `_restore_fp32_units`。单板、单位权重、正常均值、真零及非有限值保留原路径。恢复计算在 no_grad、当前设备 FP32，候选判断不新增主机同步。
- 原 EOS 数值选择 Function 更名为共用 `_RecoveredLossValue`，VJP 不变；`sample_training_loss` 实际总损失使用 recovered weighted Plate + weighted EOS。日志 `loss_plate` 仍是原舍入的未加权均值，可为0而实际加权贡献非零。匹配矩阵、配对代价、D4、梯度公式、两项监督和阶段配置语义保持；旧/新中心 VJP 逐位一致。
- 不恢复角点、厚度、单板代价或匹配中已丢失的信息，不宣称任意舍入中点正确舍入、目标设备 FTZ 或上游极小梯度已解决。不新增持久状态、模型参数或依赖，正式与 smoke YAML 不变。

### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA unavailable，Torch CPU 线程2。最终定向两项通过（2.680秒）。完整 `tests.set_supervision` 43项：42通过、1目标 CUDA BF16 跳过、0失败/错误（11.067秒）。

```text
tests.set_supervision.TestPlateSetMath.test_weighted_plate_mean_preserves_subnormal_matched_cost
tests.set_supervision.TestRealSampleSupervision.test_real_weighted_plate_tail_reaches_training_loss
tests.set_supervision
```

实际匹配、三/四板混合正常与次正规代价、非单位系数小于1和大于1、单位权重、单板、真零、普通/宽值、非有限传播、无梯度值与旧 live VJP 均核对。实际双板 RGFormer 使用包内点云、阶段解析器、完整 N+1 自身预测/匹配/两项监督，在 FP32 及 CPU BF16 非重入 checkpoint 下由实时训练路径的几何输出构造极小偏移参考，核对总损失、中心输出与最终线性层反向。首次新测试以 no_grad 校准，原生路径与 live 训练出现舍入差异而失败；修正为同一 live/checkpoint 前向、分离目标、释放校准图及恢复 RNG，最终两项与完整模块通过，未修改生产网络以使测试通过。人为近精确参考是精度诊断，不是实际工业学习证据。子进程有无关 spreadsheet runtime startup 警告；最终 unittest 退出0，工程不依赖该运行时。

### 边界与累计待验

仅未加权次正规均值候选，采用有界 FP32 尾数/指数而非精确有理归约；近舍入中点、CUDA/FTZ、已舍入代价及其源、普通和超范围乘积、真实训练资源仍有原边界。非单位权重且多板时增加设备内 O(N) 候选扫描及局部工作单位计算；单位权重（默认）和单板保持原快速路径。未测性能，不承诺加速、显存或学习改善。未重跑全量 test_core、完整 training_engine、完整 CLI、实际训练或 Windows/CUDA。原 EC-01 至 EC-134 的全部有效待验、P5 与历史 v4.1.111 学习证据保留。

## EC-134 · 平衡 EOS BCE 极小组归约与阶段权重范围保护

基线 v4.1.133 / Git `edc1223420ceec38281d978da8bcd4d58a22aa21`。输入 ZIP SHA256 `467efe0754e238b705718fd18f676f1fec6b43c282b3751eb1e5bb12c71b2289`。依据 DESIGN §6.1、§8.3、§8.4，选择复现的正式训练监督计算缺口，不改变损失定义、模型参数、数据、配置或生成逻辑。

### 已复现生产缺陷

- 原 `_balanced_eos` 对 ADD 均值及 EOS 损失分别乘0.5再相加。实际存储 FP32 logits `[-103.5,+103.5]`，原 BCE 为0，独立 binary64 参考舍入 FP32 为最小次正规 `2**-149`。这是两个组提前分别舍入，不是理论损失为0。
- 原 `sample_training_loss` 再对已舍入的 EOS 日志值乘阶段 `lambda_eos`。定向 `[-110,+110]`、合法权重 `1e30` 时原加权项为0，独立参考约 `1.688912e-18`；原 VJP 已能产生约 `±8.44456e-19` 的梯度，导致报告损失值与实际监督 VJP 的范围不一致。`[-150,-145,+150]`、权重1e30 的原加权项同样为0，参考约 `2.716010e-34`。这些是合成饱和 logit 和权重的范围诊断，不代表工业训练发生率、学习效果或推荐权重。

### 生产实现

- `rgformer/losses.py::_balanced_eos_values` 复用既有 `fp32_softplus`、稳定非负均值及分组半权重；普通前向、宽有限值及非有限传播不变。仅当全部带符号 BCE logits 有限且严格小于-80，且未加权或加权原值不超过4倍 FP32 最低正规值时，在 no_grad 下选择恢复值。
- 在此负尾部 `softplus(x)` 与 `exp(x)` 的差异远低于 FP32 相对精度。以最大带符号 logit `p` 为公共参考，先按原 ADD/EOS 平衡权重归约 `exp(x-p)`，再用 `exp(p/4)` 的二进制 mantissa 与 exponent 表示公共尺度。分组均值和阶段权重的 FP32 存储系数在正常工作单位内合成，分两级二进制缩放恢复物理值，避免先把小组或无权重值舍入到次正规/零再放大。未加权日志与加权训练值各自恢复，不从已舍入日志反算加权监督。
- `_BalancedEOSValue` 数值选择前向直接返回选定值；反向将上游原样交还原 live Softplus/非负均值/权重图，不保存恢复张量，不改变解析 VJP 或原跨步历史图。保持训练的实际 N+1、自身预测历史、终端候选排除、D4/Hungarian、原两个损失、正阶段权重、错误传播、日志字段及精度范围。不增加 FP64 设备路径、参数、依赖或候选 host scalar 决策；普通路径也执行中性筛选和局部恢复算子，未测实际开销。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，Torch CPU 两线程，CUDA unavailable。

- 新增 `test_balanced_eos_joint_tail_and_stage_weight`：10组直接生产算例，包括次正规双组、不同 ADD 数、加权恢复、真正舍入零、普通/宽有限、NaN/Inf、no_grad、非重入 checkpoint 和原解析 VJP。定向案例 `[-103.5,+103.5]` 恢复为最小次正规；`[-110,+110]` 权重1e30 的实际新值 `1.6889118355093593e-18`，binary64 参考转 FP32 约 `1.6889119389069359e-18`。`[-150,-145,+150]` 新值 `2.716010232877368e-34`，参考约 `2.7160100032886274e-34`。
- 新增 `test_real_weighted_eos_tail_reaches_training_loss`：真实 smoke RGFormer 与实际两板参考，使用实际三步 token 特征仅校准 EOS 末层，使 ADD logits<-105、终端>105 且绝对值<120；完整 FP32 和 CPU BF16 checkpoint 正式训练路径、真实匹配、加权总损失与逐步 logit VJP、EOS 末层参数梯度通过。未加权日志为0时真实权重1e30 的 EOS 项仍非零。校准首次运行中 BF16 no_grad 与 live checkpoint 特征略异，实际 logits 与校准目标最大偏差0.569；测试改为核对饱和区间而非要求校准目标逐值一致，独立参考及数值/梯度断言均使用实际存储 logits，未放宽真实 loss/VJP 比较容差。最终新增2项全部通过（3.169秒）。
- 完整 `tests.set_supervision`：41项，40通过、1目标 CUDA BF16 跳过、0失败/错误（12.777秒，退出0）。含全部 D4/厚度/匹配、原 VJP、高阶路径既有测试、真实小容量 FP32/CPU BF16、packed finite guard、自回归和训练样本适配。宿主启动出现与本工程无关的 spreadsheet warmup 警告，未影响测试退出码。未重跑全量 test_core、training_engine、完整 CLI 或实际学习训练。

### 边界及累计待验

选择范围为全部有限负尾及上述低值风险带，不覆盖任意混合尺度、任意 stage 权重/Plate 损失的全范围舍入，也不保证接近次正规舍入中点的逐位正确性。已有 VJP 本身的 FP32 舍入、极小系数及 FTZ 行为不改；恢复值的指数计算仍依赖 FP32 后端。CUDA 及目标 BF16/FTZ、真实训练日志（加权总损失不一定可从舍入后的未加权日志重建）、增加的局部指数/归约/数值选择算子实际开销及学习集中待验。所有 EC-01 至 EC-133 既有待验、正式/烟测 YAML、三份技术/数据/施工规范、模型参数、依赖及人工样例保持。v4.1.111 历史学习证据原样保留，非本轮重新训练。


## EC-133 · Decoder 历史法向投影候选压缩与有界补偿工作区

基线 v4.1.132 / Git `8f40931cf860db16a9de83b20c494a7a57120c4d`。输入 ZIP SHA256 `764d66312f68173ffc263f8137fc495342667e3b934c58d94fe4fc829e7b8407`。依据 DESIGN §4.2、§8.3 的七维历史关系、FP32 几何和完整跨步梯度，以及整体施工方案的真实资源可用性要求。原 A–C 源码闭环已实施，本轮选择直接测得的历史投影工作区与重复无效计算问题，而非新增数学、模型参数或任务。

### 基线观察与生产整改

- 原 `rgformer/geometry.py::spatial_dot3` 对全部三项点积行运行 mantissa TwoProduct、TwoSum、共同单位、中心低字组合、宽跨度恢复及筛选临时张量，即使当前全部行普通或精确自关系，没有任何需要补偿的候选。既有精确整数回退虽限4096行，但前面的稠密补偿未分块。历史每步重用这一计算，长前缀存在不必要的全行工作区及 CPU 开销。
- 新实现先执行原 native live FP32 点积与原有限混合、微小乘积、中心尾字候选判定。只有 `finite_mixed | (finite_inputs & tiny_risk)` 行进入补偿。无候选直接返回原 live 结果；既有非有限算术仍传播，不将异常行静默置零。
- `_recover_spatial_dot_candidates` 仅对按原扁平行号压缩的最多4096行执行 EC-73/127–132 原数学。保留有界 TwoProduct/TwoSum、主导对精确抵消和正常低字证明、有效中心尾字、次正规、宽跨度联合精确候选。按原行号回写独立结果；在所有块上汇总精确回退标记，最多再执行一次候选压缩，再按最多4096行执行原 `_exact_six_product_sum`。不是逐块增加 host scalar 判定。
- `_dot_candidate_rows` 对同形连续输入按行索引；其他广播/非连续输入使用展开视图及原坐标索引，只 gather 所选行，不将广播后的全部操作数 reshape 复制。全前缀普通点积、筛选掩码、候选索引及输出仍为线性规模；4096只约束补偿及整数 limb 的单工作块，不是整网显存或历史长度上限。
- 数值选择不接入反向图； `_SpatialDotValue` 直接返回已经保留普通行的修正结果，VJP 将上游梯度原样交给原 live 双线性点积，不保存额外张量或对修正结果做浮点零加法。无候选则不创建该自定义节点。保持原 FP32 autocast 边界、原全历史图、七维关系、固定 K/V、模型参数、监督、EOS、训练配置、评价和数据规范。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU 两线程；CUDA unavailable。

- 新增 `test_sparse_history_projection_skips_ordinary_and_nonfinite_rows` 和 `test_sparse_history_projection_bounds_mixed_broadcast_workspace` 两项，实际通过（0.158秒）。实际 65 板平行法向/自关系不进入补偿且中心 VJP 正确；空输入、Inf/NaN 传播、非连续广播、普通/有界/宽跨度中点/中心低字/微小乘积混合，2×9600行输入中12000候选仅以<=4096行工作块处理；精确回退跨块；独立 Fraction 最近偶数参考、原 native 双线性一二阶 VJP 和 no_grad 位模式通过。首次编辑测试的行续接符有语法错误，已修正；最终两项及下述新进程回归实际通过。
- 在新解释器执行直接相关23项全部通过（29.499秒，0失败、0错误、0跳过，退出0），涵盖 EC-73/127–132 投影与真实关系 MLP、D4 历史池化、直接注意力、固定 K/V 跨步梯度、共享历史 checkpoint、实际多板正式监督 endpoint 与固定记忆投影 checkpoint。宿主出现与本项目无关的 spreadsheet warmup 警告，不影响 unittest 退出码。未重跑完整 incremental_decoder、set_supervision、generation、test_core、独立 CLI 或实际学习训练。
- 独立对比从输入包直接读取原 EC-132 函数，在同一进程调用实际 `history_relations`，使用固定种子133的随机存储 FP32 中心和实际 `rotation_6d_to_matrix` 法向。6个合成序列长度的全部七维输出位模式一致。另比较普通/宽跨度/中心尾字、2维广播、展开非连续视图、标量结果和空行，原/新位模式一致。该对比不是所有可能输入或目标设备上的逐位保证。

### 实际局部 CPU 时间

同进程两线程、`torch.no_grad()`，实际 `history_relations`（包含中心差、三项投影和距离），每侧2次热身、7次交替计时取中位数；旧函数通过临时替换 Decoder 生产调用点执行，原/新输入完全相同。不是整网前反向时间、GPU 显存或工业板数分布实测。表中候选数为原有限混合候选数（该随机普通尺度输入），投影总行为 3t。

| 前缀板数 | 有限混合候选/全部投影行 | EC-132 ms | EC-133 ms | 中位耗时下降 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0/3 | 1.125 | 0.276 | +75.5% |
| 16 | 9/48 | 1.501 | 1.633 | -8.7% |
| 128 | 59/384 | 1.601 | 1.398 | +12.7% |
| 1024 | 731/3072 | 3.943 | 2.829 | +28.3% |
| 8192 | 3680/24576 | 13.032 | 6.233 | +52.2% |
| 32768 | 17124/98304 | 44.918 | 23.808 | +47.0% |

### 边界及累计待验

短前缀有候选时额外索引/压缩可能变慢（16板样本实际略增）；密集候选需多个补偿工作块。原版每次投影在精确候选判断时有一次 nonzero 压缩；新版无候选一次、有候选最多两次，CUDA 实际 host-device 同步可能抵消计算节省。未测量目标 GPU allocator 峰值、CUDA kernel 调度或完整模型吞吐；不宣称加速全部前缀或固定显存比例，不保证任意后端 FTZ/舍入行为完全相同。旧数值选择的适用边界及 FP32/BF16 表示限制不变，既有 EC-01 至 EC-132 待验全部保留。原正式/烟测 YAML、三份技术/数据/施工规范、模型结构、依赖与人工样例不改。v4.1.111 历史学习证据非本轮重新训练。


## EC-132 · Decoder 历史法向投影宽跨度非互抵主导乘积的联合精确归约

基线 v4.1.131 / Git `4065f879c43f8097462630d58f761cea67e2fe84`。输入 ZIP SHA256 `226d0d291b46641ee73fb31ec76da4b45b5efa126b547b038c0fd22270304a4c`。依据 DESIGN §4.2、§8.3；整体方案 A–C 的源码闭环已实施，本轮自主选择复现的生产精度缺口。不改正式数学、数据、参数、训练、评价或配置。

### 已复现生产缺陷

`rotation_6d_to_matrix([2,0,-1,2**-95,1,2**-95])` 在当前 CPU 生成法向 `[0.4472135901451111,-3.3867775989337815e-29,0.8944271802902222]`。中心差 `[0.8944270610809326,0.5,-0.4472135901451111]`（所有坐标为正常 FP32）产生三个异号有限乘积，第三项超原共同单位跨度。两个主导乘积的舍入高字不恰好互抵，EC-128/129 快捷恢复不适用，旧版最终回退普通点积：-2.9802322387695312e-8；真实存储操作数的独立 Fraction 最近偶数参考为 -5.331201435865296e-8。新生产点积恢复为该参考；两条 history_relations 法向距离绝对值随之修正。旧值相对参考误差约44.10%。以实际法向第三分量相邻的17个 FP32 值形成中心差的定向语料，新结果全部与独立有理数正确舍入一致。

另一个独立诊断：`[1,1-2**-24,2**-100]` 与 `[1,-(1-2**-24),±1]`。两主导乘积的精确和 `2**-23 - 2**-48` 恰位于相邻 FP32 值中点。第三项的符号决定应舍入到哪一个邻值；旧普通点积对两行都返回 `2**-23`，新返回对应位模式 872415231、872415232。此处先把精确值转 float64 再转 FP32 会丢掉中点扰动，故独立参考通过 Fraction 距离及最低位奇偶直接选择 FP32 邻值，而非以 float64 舍入充当真值。以上是合成数学诊断，不代表实际工业数据缺陷发生率或学习收益。

### 生产实现

- `rgformer/geometry.py::spatial_dot3` 在既有 `finite_mixed`、至少一个乘积 `small`（共同单位位移小于-78）且原 `wide_exact`/`wide_residual` 快捷路径均未证明结果的有限输入行，选择 EC-130/131 设备内整数精确归约。仍使用原输入三项，提供中心差低字时联合六项。微小第三项不可因主导残差非零而丢弃；在原操作数格点累积后一次 nearest-even 舍入。
- 与既有中心低字及极小乘积回退共用一次 `nonzero` 候选压缩、每块最多4096行、原 `_exact_six_product_sum` 及 `_SpatialDotValue`。不新增同步点、持久缓存、模型参数、依赖或 FP64 设备几何路径；新候选可能增加已有工作区与计算量。普通、原有界补偿、已证明的宽跨度快捷路径和真实非有限传播保持。仍以原 live 普通双线性点积为一二阶 VJP，整数元数据不接入 autograd；正式七维关系、缓存、监督和注意力精度不变。
- 边界：只扩展现有有限混合近抵消的宽跨度候选，不保证未选普通行、非有限中间值、原有界补偿中的任意舍入或其他 FTZ/梯度路径全域正确。实际存储中心相减与法向表示之前已丢失的信息不可恢复。未测新增候选的实际工业频率、GPU 时延、显存与真实学习。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU 两线程，CUDA unavailable。

- 新增 `test_wide_history_projection_nonopposite_high_words` 与 `test_wide_nonopposite_products_in_actual_incremental_relation_bias` 两项，通过（1.066秒）。覆盖真实6D法向的相邻中心值、独立 Fraction 最近偶数、精确中点及其两侧、符号与轴置换、零/有效中心低字、非连续输入、广播及跨4096候选分块，live 双线性一二阶 VJP、无梯度路径及真实 BOS/两次 ADD、两头关系 MLP 的 FP32 输出、中心与旋转 VJP、FP32/CPU BF16 checkpoint、固定缓存长度及有限输出。
- 新解释器直接相关21项全部通过（12.146秒，0失败、0错误、0跳过，退出0）。包含两项新增测试、既有 EC-73/127–131 关系投影与实际偏置、历史池化、直接注意力、固定 K/V 跨步梯度、全序列共享历史 checkpoint 与 skip 路径。宿主启动出现与项目无关的 spreadsheet runtime warmup 警告，unittest 实际退出0。
- 未执行完整 incremental_decoder、set_supervision、generation、test_core、实际训练及目标设备验收。全部旧待验继续保留，见 DEFERRED_VALIDATION.md；历史 v4.1.111 学习证据不是本轮重新训练。


## EC-131 · Decoder 历史法向投影极小乘积联合一次舍入

基线 v4.1.130 / Git `0053fef0ebab49eed4226b0f428ea036dfc8551e`。输入 ZIP SHA256 `27a6329e27d3c0bfeff02b8bd17fd54bd90b9ed0881eda8b2b442d708e6f39d8`。依据 DESIGN §4.2 和 §8.3。原整体方案 A–C 源码闭环已实施，本轮自主选择可复现的精度缺陷；不新增正式数学、参数、数据契约、配置、训练目标或生成机制。

### 已复现生产缺陷

实际 `rotation_6d_to_matrix([1,0,-2**-100,0,1,-2**-100])` 法向为 `[2**-100,2**-100,1]`。历史中心 `[2**-50,2**-50,0]`、当前中心零，两个非零乘积都恰为 `2**-150`，各自 nearest-even 舍入为零，但联合精确和 `2**-149 = 1.401298464324817e-45` 是可表示 FP32。旧 `history_relations` 两条绝对法向距离均为零，中心梯度全零。新版两条距离均恢复为 `2**-149`，合计中心梯度历史为 `[2**-99,2**-99,2]`、当前为其相反数。真实6D法向 `[0.4082482755,0.4082482755,0.8164965510]` 与历史中心 `[2**-149,2**-149,0]` 亦由假零恢复为最小次正规。另有独立乘积舍入导致真实零误成非零（如 `[.375,.375,-.75]` 与三项最小次正规）和错误非零量值。均为极端合成数学诊断，不代表实际工业数据发生率。

### 生产实现

- `rgformer/geometry.py::spatial_dot3`：在原普通点积和补偿路径之外，以 FP32 存储位模式识别非零因子，避免仅依赖已舍入乘积的正负号。原和有限且所有相关操作数有限时，物理乘积不大于最低正规数并且原和绝对值不超过4倍最低正规数或进入原混合近抵消候选的行进入精确归约；有效中心尾字的小和、浮点比较漏检的有效尾字近抵消候选同样处理。已选补偿结果落在2倍最低正规数及以下、且实际活跃乘积指数不大于-77的行直接按存储乘积舍入，避免公共单位恢复时的双舍入。指数阈值来自48位精确 mantissa product 格点，不是几何容差或配置。
- 与 EC-130 的原六项中心尾字回退共享一次 `nonzero` 压缩及 `_exact_six_product_sum`；无尾字使用三项，传入尾字使用六项，最多4096候选每整数工作块。没有新 FP64 设备运算、新依赖、新持久缓存或参数。普通和其余原补偿分支仍保留。
- `_SpatialDotValue` 自定义数值选择：前向直接 `where` 选择值，不再对修正值执行浮点零加法；反向向原 live dot 直接传递 grad_output，不保存额外张量，保持双线性一阶与高阶 VJP。右中心尾字仍是无梯度数值元数据。不改变中心差、法向、历史顺序、七维关系、缓存、监督或注意力精度。
- 边界：未选中的宽跨度和普通行、源中心相减/旋转已丢失的位、不可表示数值以及其他 FTZ/梯度乘积问题仍受原约束。最小 FP32 次正规不能在 BF16 attention mask 中表示；实际测试的 FP32 关系 MLP 输出与 VJP 不能替代目标 CUDA/SDPA 或学习验收。原 nonzero 同步仍在；无尾字通用调用新增压缩，实际历史已有压缩。位模式检查在非连续输入可能复制，候选扩展 reshape 可能复制广播视图，索引和整数工作区资源实测待验，不宣称加速。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU 两线程，CUDA unavailable。
- 新增 `test_tiny_history_projection_rounds_joint_products_once`、`test_tiny_joint_projection_reaches_actual_history_relation_bias`。覆盖独立 Fraction 参考、正常及次正规存储因子、正负/轴置换、真零/假零、最近偶数中点与最低正规、中心尾字、无尾字、普通非有限传播、非连续广播、跨4096候选分块、无梯度及双线性一二阶 VJP。实际 Decoder BOS/两次 ADD、两个关系偏置、CPU FP32/BF16 checkpoint、中心及旋转 VJP、缓存长度和有限输出均通过。另独立 CPU FTZ 局部探针，正常因子半次正规联合输出位模式1（有/无梯度均相同）；恢复原默认渐进下溢设置。未验证 FTZ 下完整 abs/MLP/梯度。
- 直接相关18项在新解释器实际运行，全部通过（18.308秒，0失败、0错误、0跳过），包含新增2项、原 EC-73/127/128/129/130 投影与真实关系偏置、历史池化、固定 K/V 跨步梯度和共享历史 checkpoint 两条实际路径。宿主启动出现与本工程无关的 spreadsheet runtime warmup 警告，unittest 实际退出码0。
- 未执行完整 incremental_decoder、set_supervision、generation、test_core 或实际训练；目标 Windows/CUDA、真实工业学习/正常 EOS、默认容量资源及全部累计待验见 DEFERRED_VALIDATION.md。历史 v4.1.111 单板学习证据原样保留，不是本轮重新训练。


## EC-130 · Decoder 历史法向投影宽跨度中心差低字的联合精确归约

基线 v4.1.129 / Git `28e664f2a252390728b7b028bf333ca6107af4ed`。输入 ZIP SHA256 `75c98ba17e92d8d079a19393ee383ef05fba40ef9cd30a5782946a7b7e81b2b6`。依据 DESIGN §4.2 和 §8.3；本轮仅一项生产功能整改，不改变模型结构、正式技术/数据/整体施工规范、配置、训练损失、匹配或生成语义。

### 已复现生产缺陷

实际 `rotation_6d_to_matrix([1,-1,0,0,0,-1])` 的法向两非零分量相等（约0.70710677）；历史中心 `[1,-1,0]` 与当前中心 `[0,2**-100,0]` 的 FP32 差高字 `[1,-1,0]`，第二分量低字 `-2**-100`。高字法向投影精确互抵，但低字与法向的非零乘积超出 EC-127 安全共同单位跨度。EC-129 的独立宽跨度恢复又明确禁止有效中心低字。实际旧 `history_relations` 两条法向距离均为0，中心 VJP 为全零。独立 Fraction 对存储 FP32 法向及原存储中心的精确投影为约 -5.578088859482432e-31。新实际关系两条法向距离均恢复为该绝对值，二者合计的中心 VJP 为 `[[-1.4142135,-1.4142135,0],[1.4142135,1.4142135,0]]`（显示近似）；实际两头关系 MLP 的中心及旋转 VJP 恢复。

### 生产实现

- `rgformer/_fp32_words.py` 增加内部 `_exact_six_product_sum`，仅针对有限存储 FP32 的最多六项乘积。按位读取 24 位 significand、符号和有效指数；以 2**-298 为整数单位，用19个 radix-2**30 limb 累积。每项拆成最多三个有界 radix digit；int64 scatter 和逐 limb 进位不溢出。整数符号、最高位、guard/sticky/tie-even 决定一次 FP32 位模式写回；包含正常、次正规、零及实际溢出舍入，不依赖 FP64 设备运算、CPU 几何运算或新的持久状态。
- `rgformer/geometry.py::spatial_dot3`：仅原 `finite_mixed` 近抵消候选中、有实际中心低字贡献、操作数及低字有限且原有界联合归约不可用的行触发精确六项联合归约。高字和尾字按同一精确物理单位相加后再舍入，避免先舍弃远小项再发生主项抵消。候选压缩后每块最多4096行；原普通点积、EC-127 有界联合、EC-128/129 无有效尾字宽跨度恢复不变。前向数值选择在 no_grad，沿用原 live 双线性 VJP 及 abs 符号；不把整数状态纳入 autograd、不 detach 原历史。
- 范围：仅修复上述候选，非候选（包括原乘积或原和非有限、不能被原浮点候选识别的极端 FTZ 行）保留旧边界；不宣称所有几何或梯度均正确舍入。原 VJP 语义仍使用原 live FP32 高字。`nonzero` 对传入 right_tail 的路径可能引入 CUDA host-device 同步，即使没有候选；稀有候选的整数 scatter/carry 与索引缓冲的实际资源和长历史耗时尚未测量，不宣称加速或实际学习增益。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU 两线程，CUDA unavailable。
- 新增 `tests.incremental_decoder.TestDecoderMath.test_wide_center_tail_joint_projection` 与 `test_wide_center_tail_in_actual_incremental_relation_bias`。两项首次定向回归均通过（0.953秒），覆盖符号、轴置换、主/尾联合真零、非零残差、次正规及舍入中点、普通/原有界/无尾字路径、原双线性 VJP、实际 BOS/两次 ADD 的两头 MLP 及 FP32/CPU BF16 checkpoint、中心和旋转 VJP。
- 独立诊断：固定种子1500组有限 FP32 六乘积（前500组含刻意互抵）对照 Python Fraction，并以精确有理数距离选择 nearest-even FP32 位模式；另5个边界算例；均0不一致。此为本轮实际运行的局部数学证据，不代表 CUDA 或任意输入的整体模型验收。
- 直接相关15项 unittest 全部通过（11.435秒，0失败/错误、0跳过），涵盖新增2项、既有 EC-73/127/128/129 历史投影/实际偏置、历史池化、固定 K/V 跨步梯度及完整序列关系 checkpoint、skip 路径。未重跑完整 incremental_decoder、set_supervision、generation、test_core 或实际训练。运行宿主 Python 启动时有与项目无关的 spreadsheet runtime warmup 警告，unittest 实际退出码0。
- 目标 Windows/CUDA、真实工业学习/正常 EOS、默认容量、全部旧待验集中于 DEFERRED_VALIDATION.md。v4.1.111 历史学习证据原样保留，非本轮重新训练。


## EC-129 · Decoder 历史法向投影宽指数下不等乘积尾字恢复

基线 v4.1.128 / Git `28d8fbddb0d85cc739d3770769b2d32e836bc72c`。输入 ZIP SHA256 `5dafc361f9faf6d9afa1ba552dace45405d8b0433725eb7d886c1b6c032fc507`。依据 DESIGN §4.2 历史七维关系与 §8.3 FP32 关键几何和完整跨步梯度。只完成一个 EC，不改变正式技术、数据、施工规范、模型参数、训练监督、评价及正式/smoke YAML。

### 已复现生产缺陷

原 `rgformer/geometry.py::spatial_dot3` 的 EC-128 宽跨度特殊分支要求两主导乘积的高字与低字都精确互抵。实际 6D 原始旋转 `[2, 0, -1, 2**-95, 1, 2**-95]` 生成存储法向 `[0.4472135901451111, -3.3867775989337815e-29, 0.8944271802902222]`。历史中心差 `[0.8944271206855774, 0.5, -0.4472135901451111]` 完全在正常尺度内。两主导 FP32 乘积舍入后互抵；第三项超原共同单位安全跨度。旧生产 `spatial_dot3` 返回 0，独立 Fraction 对实际存储值的精确和为约 -2.665600717932648e-8。七维历史两条法向距离因此假零，abs 选中零次梯度。修复后实际 signed 投影 -2.665600717932648e-8，与参考的 FP32 舍入一致，中心 VJP 恢复为有符号法向；实际 `history_relations` 两条距离均恢复。

### 生产实现

- 保留有限、异号、近抵消候选、原普通点积、共同单位内的补偿、EC-127 联合中心低字、EC-128 精确抵消第三项及原非有限传播。
- 仅宽跨度且恰一项超出安全共同单位、另两个主导高字精确互为相反数时，用原 TwoProduct 的两个已安全缩放的低字求和。主导产品尾数指数同阶时尾字为 2**-48 的倍数且残差不超过 2**-24；相邻阶且高字相等时公共高字绝对值低于 0.5，尾字为 2**-49 的倍数且残差不超过 2**-25。故非零低字和在公共单位内可精确表示。超跨度第三项小于 2**-79，不能改变该非零正规残差的 FP32 舍入。
- 按原两段 ldexp 恢复物理单位；只有有限且绝对值严格大于 FP32 最低正规值才启用不等低字恢复，避免把次正规及最低正规边界的缩放舍入误作精确。两主导高低字皆抵消仍保留 EC-128 的唯一第三项物理乘积。有效 `right_tail` 贡献或非有限尾字仍禁止独立宽恢复。
- 数值选择全部在 no_grad；原 live 点积的双线性 VJP、历史中心相减、法向、abs、BOS、自关系、层级 K/V、注意力、N+1 监督及跨步梯度均不改变。新增局部张量和逐元素操作，不新增持久缓存、外部依赖、CPU 同步、FP64 网络几何或配置。未测长历史实际资源，不能宣称加速。

### 本轮实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU 两线程，CUDA 不可用。

新增 `tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_recovers_unequal_product_tails` 及 `test_wide_unequal_product_tails_in_actual_incremental_relation_bias`。前者独立 Fraction 对照真实法向、符号、轴置换、2**±20 尺度、真实精确互抵、不等低字、相邻指数、有效中心低字隔离、FP32/BF16 外层及双线性 VJP。后者实际 Decoder BOS/两次 ADD，两个独立关系偏置输出，FP32 与 CPU BF16 checkpoint 开启路径，检查中心/原 6D 旋转梯度及历史形状。原测试保留。

首次新增2项运行中，真实 Decoder 用例通过，数学用例的一个人工因子对未满足主导高字互抵的前提，导致18/90对照失败。以实际 FP32 高字相等、相邻指数且不等尾字的因子对替换错误样例，并显式检查前提。随后模块回归 `python -m unittest -v tests.incremental_decoder` 触及40秒子进程时限，未完成，不能视作通过。最终在当前 Python 进程中以相同生产源码执行以下7项：

```text
test_wide_history_projection_recovers_unequal_product_tails (tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_recovers_unequal_product_tails) ... ok
test_wide_unequal_product_tails_in_actual_incremental_relation_bias (tests.incremental_decoder.TestDecoderMath.test_wide_unequal_product_tails_in_actual_incremental_relation_bias) ... ok
test_wide_history_projection_preserves_exact_pair_residual (tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_preserves_exact_pair_residual) ... ok
test_wide_history_projection_in_actual_incremental_relation_bias (tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_in_actual_incremental_relation_bias) ... ok
test_history_center_subtraction_tail_and_joint_product_cancellation (tests.incremental_decoder.TestDecoderMath.test_history_center_subtraction_tail_and_joint_product_cancellation) ... ok
test_history_center_subtraction_tail_in_actual_incremental_relation_bias (tests.incremental_decoder.TestDecoderMath.test_history_center_subtraction_tail_in_actual_incremental_relation_bias) ... ok
test_relation_direction_and_direct_attention (tests.incremental_decoder.TestDecoderMath.test_relation_direction_and_direct_attention) ... ok

----------------------------------------------------------------------
Ran 7 tests in 1.661s

OK
```

7通过、0失败/错误/跳过，包含新增2项、EC-127/128 既有定向及普通关系直接注意力。未重跑完整 set_supervision、generation 或 test_core。完整相关回归、目标设备、真实学习和资源验证集中登记，不伪造通过。

### 边界及累计待验

非等高字的宽指数主导乘积、有效中心差低字的宽指数组合、不可表示/次正规及最低正规边界的非零主导残差、真实 FTZ、普通 VJP 乘积舍入仍受原边界限制；不宣称全域正确舍入或真实学习收益。新场景是合成但使用真实 6D 法向和正常尺度中心的生产路径复现，不代表工业数据发生率。全部原待验（包含 EC-113 未完成联合回归）保持。v4.1.111 历史学习证据原样保留，非本轮重跑。

## EC-128 · Decoder 历史法向投影宽指数精确抵消残差恢复

基线 v4.1.127 / Git `9685305072718dc9d1cea89bb05c1609a2bc1634`。输入 ZIP SHA256 `6f408582d339917ce9b290048038f4a5ddf03402d61b619f7ac7b24ce4002cea`。依据 DESIGN §4.2 历史七维关系及 §8.3 完整跨步梯度，选择已有 FP32 三维点积在宽指数跨度下可复现的假零，本轮仅完成 EC-128。技术、数据、施工规范、训练监督、评价公式、正式和 smoke 配置保持原样。

### 缺陷及生产修复

旧 `rgformer/geometry.py::spatial_dot3` 对异号近抵消行使用 TwoProduct/TwoSum 及共同二进制单位；任一非零乘积指数比最大值低超过78时，为避免在共同单位丢失低字，整行回退普通点积。即便另两个主导乘积在实际存储 FP32 操作数下完全抵消，第三项仍可能被原求和顺序丢掉。这会造成历史法向距离的 `abs` 误选零次梯度。

- 保留普通点积、原有限异号候选、原安全跨度补偿、EC-127 中心差低字联合补偿及原非有限传播。有限近抵消行的原乘积指数元数据也覆盖可能存在的次正规第三项。
- 仅当恰有一个实际非零操作数乘积超出共同安全跨度时，分别检查其余两个主导乘积在安全共同单位内的 TwoProduct 高字、低字之和是否都为零。两个词分别互为相反数才证明真实精确抵消，不能仅凭已舍入乘积相等。
- 对该证明成立且不存在实际非零 `right_tail` 乘积的行，直接保留唯一剩余原物理单位 FP32 乘积。避免将第三项先缩至主导项的单位，CPU 渐进下溢可保留可表示次正规乘积；尾字与零左操作数的乘积不构成贡献。若有有效尾字、两大项未精确抵消、两个超跨度项或未选中候选，保留原路径。
- 修复是无梯度的前向数值选择；选中行与原补偿路径一样通过原 live 点积传递双线性 VJP，`abs` 使用恢复后的真实符号。无新依赖、模型参数、持久缓存、主机同步、配置或几何容差。

### 实际功能证据

以实际 6D raw `[1,0,-1,2**-80,1,2**-80]` 生成法向 `(0.7071067690849304,-1.16981002078413e-24,0.7071067690849304)`，历史中心 `(.5,.5,-.5)`，最新中心 `(0,0,0)`。主导乘积恰好抵消，第三项是正规 FP32 值，中心坐标处于普通归一化尺度。独立 `Fraction` 直接按存储操作数计算有符号投影为 `-5.84905010392065e-25`（依赖逐项顺序的普通 FP64 求和也会丢失该残差）。

| 实际生产关系 | EC-127 | EC-128 / 独立参考 |
| --- | --- | --- |
| 历史两条绝对法向距离 | 0 | 5.84905010392065e-25 |
| 最新法向距离对历史中心的 VJP | (0,0,0) | (-0.7071067690849304,1.16981002078413e-24,-0.7071067690849304) |

新增 `tests.incremental_decoder.TestDecoderMath.test_wide_history_projection_preserves_exact_pair_residual` 以及 `test_wide_history_projection_in_actual_incremental_relation_bias`。直接测试六种轴置换、正负、不同主导乘积分解、真零、CPU 可表示次正规第三项、无效输入、不误认为低字不同的主导项精确抵消、存在有效中心差尾字时不误启用仅第三项恢复、实际两条法向距离的中心和法向 VJP 及法向翻转。实际一层 Decoder、双记忆、BOS 与两个 ADD、两头真实关系 MLP 在 CPU FP32 和 CPU BF16 非重入 checkpoint 下验证前向及 raw 6D/中心反向。保留全部原测试及断言。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU线程2，CUDA不可用。两项新增测试实际通过（1.039s）。相关回归：实际执行 `python -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation`，87项：84通过、3目标 CUDA BF16 跳过、0失败、0错误，38.351s，退出0。未执行全量 test_core。子进程出现与本工程无关的 spreadsheet runtime 启动警告，未影响测试。

### 边界与累计待验

仅修复主导乘积精确抵消且第三项宽指数分离的候选；不能将两个近似相等但未精确抵消的主导项视为相消。存在额外非零中心差低字贡献的宽指数行、两个超跨度项、超表示范围、真实目标 CUDA FTZ、普通未选中舍入及 VJP 自身乘积/归约舍入均保持原边界。不声称全域正确舍入或真实工业学习收益。每个当前历史块增加少量候选掩码、两词精确判定及物理项归约，没有新增持久状态或 CPU 同步；目标 GPU 长历史前向/反向/重算代价、默认容量及实际触发率尚未测量，不承诺加速。保留 EC-113 联合回归、全量 test_core、目标 Windows/CUDA BF16、真实工业学习、正常 EOS、真实 TensorBoard 与第三方 PLY 等全部原有效待验及 v4.1.111 历史学习证据；用户无需本轮逐项验证。

## EC-127 · Decoder 历史中心差低字与法向投影联合补偿

基线 v4.1.126 / Git `cb384e09b30916d11b8809fa4fb5c7c9e6e697bd`。输入 ZIP SHA256 `a10be6a873d3620db522a92b681c02e70df76227c7fa72123570d48a03d9efd5`。依据 DESIGN §4.2 的历史板件七维相对关系及 §8.3 跨步完整梯度，自主选择现行生产 Decoder 中可直接复现的 FP32 中心相减舍入缺陷；本轮仅完成 EC-127，版本递增，不改正式设计、训练目标、评价或配置。

### 缺陷及生产修复

原 `history_relations` 先将 `c_j-c_i` 舍入为 FP32，再将差输入 EC-73 的 `spatial_dot3`。两个存储中心均有限且尺度正常时，差值仍可能丢失小分量，之后再精确补偿乘积也无法恢复中心差的低字。在近共面情形，两个相反的法向分量抵消，真实非零投影变成零，`abs` 将反向梯度置零；若已有非零乘积残差，则也可能误判符号。原实现可通过真实 6D 参数化法向复现，而非仅极端次正规量。

- `rgformer/decoder.py`：在 FP32、no_grad 内对有限中心差的两个幅值有序操作数恢复 FastTwoSum 低字。原 live 差值用于前三维、原 `spatial_norm` 及双线性 VJP；低字只作为投影的数值元数据，与三个 signed dot 的原输入对齐，法向夹角投影的尾字恒为零，两个法向距离分别使用 ±尾字。
- `rgformer/geometry.py`：`spatial_dot3` 可选 `right_tail`（与 right 同形）。原近抵消选择和安全指数区间、旧补偿前向和普通 bilinear VJP 保留；尾字存在且通过有限与共同指数筛选时，用相同 `_mantissa_product_parts` 生成尾字乘积两字，以 `sum_words`、`add_words` 将原点积的 `value/f4`、其余四个残差及尾字乘积在共同单位内归约，再恢复物理 FP32 投影。选中有限合并结果后才取 abs；没有独立舍入两个物理点积后直接相加，也没有通过 detach 切断实际中心梯度。原无尾字调用和不选中行保持原输出。无新增依赖、参数、状态、主机同步或配置项。

### 实际功能证据

| 合成存储 FP32 历史输入 | EC-126 | EC-127 / 独立参考 |
| --- | ---: | ---: |
| 同法向 (n_x=n_y≈0.70710677)，历史中心 (2^-26,0,0)，最新 (-.5,.5,0)，两条法向距离 | 0 | 1.053671194739536e-8 |
| 上例最新法向距离对历史中心梯度 | (0,0,0) | (0.70710677,0.70710677,0) |
| EC-73 实际 6D 法向与旧高差的联合抵消例（历史 x=-1.339656918730725e-8），取 abs 前最新法向点积 | -3.971516449041701e-9 | +1.4495793634043035e-16 |

第一例正负低字、真零、自关系、普通位移、独立法向翻转及 no_grad 均覆盖。第三例原 EC-73 已能恢复乘积误差，但差低字使原非零符号反转；新例用独立 Fraction 直接从实际存储中心及法向计算，不引用新补偿原语。两条关系距离的中心 VJP 与法向 VJP 均对照。另一个测试实际构造一层 Decoder、双记忆、BOS 和两个历史 ADD，以真实 relation MLP 两个输出头分别观测特征 5/6，并用真实参数化 raw 6D 的 VJP 对照；普通 CPU FP32 与 CPU BF16 autocast + 非重入 checkpoint 均通过。保留既有全部测试断言。

环境：Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；无 CUDA。新增2项通过（1.359s）。

直接相关回归实际执行：

```text
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest -v tests.incremental_decoder tests.set_supervision tests.generation
Ran 85 tests in 50.148s
OK (skipped=3)
```

82 通过、3 CUDA 跳过、0 失败、0 错误，退出码 0。未重跑全量 test_core；CPU 完整多板监督、冻结/重算、历史 K/V 与生成相关既有测试保留并通过本次相关回归。

### 剩余边界与后续

本次只修复现有候选内的中心差低字联合抵消。非候选、原高差下溢/溢出、宽指数跨度、最终 FP32 表示范围和普通 VJP 舍入仍受原精度限制，不宣称全域精确或所有高阶导数改进。没有测真实工业训练效果、Windows/CUDA、长历史开销和默认容量性能；额外临时补偿存在成本。所有未验证事项（含 EC-113 未完成联合回归）集中保留在 DEFERRED_VALIDATION.md，v4.1.111 的历史学习证据原样保留。用户无需逐轮独立实机验证。

## EC-126 · CPU float64 三轴次正规欧氏距离一次舍入

基线 v4.1.125 / Git `b384df18718b44ec501131fa483c91c98d57109d`。输入 ZIP SHA256 `65c060920382927185abd9bbe2a57b61e1cd617e7c54144576b533af150a56b5`。依据 DESIGN §7.1 的有限矩形中面欧氏距离及参考最大角点距离定义，自主选择共享 `_norm3` 可复现的两级范数舍入问题。本轮仅完成 EC-126；正式技术、数据、整体施工规范、网络、训练监督、评分阈值、积分及配置保持不变。

### 缺陷及生产修复

原 `rgformer/metrics.py::_norm3` 使用 `hypot(hypot(x,y),z)` 避免平方溢出/下溢，但二轴中间量会先舍入。当三轴距离均接近最小正 float64 次正规量 u=2**-1074 时，(u,u,u) 的旧距离为 u、正确一次舍入为 2u；(2u,2u,2u) 的旧距离为 4u、正确一次舍入为 3u。误差既可能造成虚假覆盖，也可能改变参考直径及派生评价容差。

共享生产内核保留原向量化 `hypot`；仅当原结果正且小于最低正规 binade 上界 2×tiny、三轴均非零时，取绝对值的 binary64 位模式作为 u 的精确整数倍，使用 Python 内置整数平方和与 `math.isqrt`。整数余量大于整数根时向上舍入（等价于比较精确平方根与半整数中点，整数平方和不可能与半整数平方相等）；最终 `ldexp` 一次恢复物理单位。候选元素的整数结果可精确转换，零轴路径及普通尺度仍保持旧运算。该实现仅针对当前块内候选，不新增依赖、几何容差、持久缓存或任何模型状态。共享中面距离和参考直径实际使用修复；原板级/点 tile 保守筛选及角点块上界的向外舍入、取消规则保持。

### 实际功能证据

| 实际生产诊断 | EC-125 | EC-126 / 独立参考 |
| --- | ---: | ---: |
| 三轴距离 (u,u,u) | u | 2u |
| 三轴距离 (2u,2u,2u) | 4u | 3u |
| 正常尺寸板件、g=1，两个盒面及法向各差 u，中面 Q（epsilon=u） | 1 | 0 |
| 两块尺寸 (2u,2u,2u)、法向中心相差 2u，参考直径及 ratio=1 的容差 | 4u | 3u |

中面例使用参考中心 (-u,-u,0)、尺寸 (1,1,.25)，预测中心 (.5,.5,u)、尺寸 (.25,.25,.25)，共享单位旋转。此前中心/盒面低字已恢复三个 u 残差；本轮只改欧氏范数。两板参考直径例的半尺寸恰好可表示，隔离范数舍入缺陷。正负方向及不同分块复测。直径测试包含80角点的重复板集合，覆盖真实三角块搜索的剪枝/不剪枝路径；重复板不改变最大距离。

新增 `TestSurfaceMetrics.test_tiny_three_axis_norm_rounds_once_in_surface_scoring` 与 `test_tiny_reference_diameter_rounds_once_with_block_pruning`。独立 Decimal 高精度平方根在最小次正规整数单位中舍入，覆盖 512 组小整数三元组、128 组固定随机整数三元组及2组最低正规 binade 邻近向量，并保留符号、普通/零轴路径、标量和空块。既有测试断言未改。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU线程2，无 CUDA。新增2项通过（0.073s）。相关回归实际执行：

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation tests.inference_exports
Ran 81 tests in 14.646s
OK (skipped=1)
```

80通过、1目标 CUDA BF16 跳过、0失败、0错误，退出0。包含原几何数学、固定评价和真实小容量 CPU 训练评价、独立 JSON/推理和导出。宿主子进程出现与项目无关的 spreadsheet runtime 启动警告，不影响 unittest。未重跑全量 test_core。无本轮性能基准。

### 边界与累计待验

这是对实际存储 float64 三轴残差的特定范围修复；非候选的普通舍入、此前坐标变换/局部采样/半尺寸的已发生舍入、源参数精度、无法表示的几何及其他范数边界不保证全域正确舍入。极端次正规算例只用于独立 CPU FP64 评价的数学诊断，不代表真实工业尺度、学习质量或实际发生率。新增每块候选判定和极少数极小候选的 Python 整数运算，真实候选密度、CPU RSS 与评分耗时尚待实测；不宣称加速。全部目标 Windows/CUDA BF16、真实 TensorBoard/第三方 PLY、真实工业学习与正常 EOS、默认容量、EC-113 未完成联合回归及既有累计待验保持。v4.1.111 历史学习证据原样继承，不是本轮重跑。

## EC-125 · CPU float64 PLY 完整世界角点抵消与次正规恢复

基线 v4.1.124 / Git `187fd2ac21ddec1c1d6d43dec505608442f7205a`。输入 ZIP SHA256 `ec80b062fd8b3036a974d9aa9c1428d163c027eba6f3dbc10bca86dc7835c679`。依据 DESIGN §10.2 的完整实体/中面角点公式，自主选择原导出路径可复现的坐标舍入缺口。本轮仅完成 EC-125，技术、数据、整体施工方案、正式及 smoke 配置不变。

### 缺陷及生产修复

原 `rgformer/export.py::_vertices` 先计算已舍入的两个切向投影及中心和，再把半厚度法向位移加到该中面。若中心与切向投影近抵消，原乘积/求和低位可能大于真实厚度偏移，从而使实际 PLY 角点位于错误的坐标一侧。次正规完整尺寸先除2也可能提前丢失贡献。

新 `rgformer/_fp64_words.py::exact_dyadic_dot` 抽出 EC-124 已有精确二进制整数归约原语，`metrics.py` 保留原私有函数名及原默认归约语义，未改变评价候选、筛选或积分。原语支持对乘积施加精确二进制指数因子，导出采用 -1（乘1/2）而不是先舍入半尺寸。`export.py::_restore_vertex_coordinates` 在原 float64 向量化普通顶点之后，以实际中心和原旋转系数×完整尺寸的最大绝对值构造保守近抵消候选带（16个 float64 eps），并选择有效次正规坐标和非有限中间结果。仅对选中的单坐标，从原存储的中心、完整尺寸、有符号列轴联合归约并一次舍入；不再使用已舍入的中面作为实体顶点的精确输入。真实不可表示坐标仍抛出 FloatingPointError，不裁剪。每个导出块独立处理，无新依赖、配置、模型参数、持久缓存或几何容差。原二进制 PLY、顶点顺序、三角面、颜色、独占写入、板件 JSON、训练和评价规则不变。

### 实际功能证据

实际存储右手旋转矩阵 R=[[.6,0,.8],[0,1,0],[-.8,0,.6]]，中心 x=-.36，L=1.2，W=.7，h=1e-17；通过生产 `write_plate_ply` 生成并用独立 struct 解析实际文件。以实际存储 float64 参数的 Fraction 角点表达式为参考，而非理想十进制参数。+u 两个中面角点及四个对应实体角点的 x：

| 实际 PLY 坐标 | EC-124 | EC-125 / 独立 Fraction |
| --- | ---: | ---: |
| 中面 | 0 | -1.3322676295501878e-17 |
| 实体 -n | -4e-18 | -1.7322676295501878e-17 |
| 实体 +n | 4e-18 | -9.322676295501878e-18 |

原 +n 角点在错误一侧，新值恢复真实负号。最小正次正规量 u=2**-1074 的独立盒体诊断中，原 u±u/2 均由提前舍入得到 u，新实际 PLY 输出分别为 2u、0。真正超 float64 范围的角点保持拒绝。该合成薄厚度/次正规例用于定位算术缺陷，不是现实工业尺寸或学习性能证据。

新增 `tests.inference_exports.TestPLYGeometry.test_complete_corner_cancellation_survives_ply_export`、`test_vertex_range_recovery_and_true_overflow`，覆盖符号反转、实际中面/实体二进制读回、多个板件及分块、顶点及面索引/着色、次正规半尺寸和真实不可表示角点。既有测试断言未改。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU线程2，无 CUDA。新增两项通过（0.006s）。执行：

```text
python -m unittest -v tests.inference_exports tests.geometry_metrics tests.fixed_evaluation
Ran 79 tests in 13.885s
OK (skipped=1)
```

78通过、1目标 CUDA BF16 跳过、0失败、0错误，退出0。包括真实独立推理/失败部分导出/参考 JSON CLI、EC-124及历史几何专项、正式小容量 CPU 训练评价事务。子进程环境自带 spreadsheet runtime 启动警告，不影响 unittest；工程不依赖该运行时。未重跑全量 test_core 或目标环境。无本轮性能基准。

### 边界与累计待验

内部候选带不是几何容差；普通非候选保持旧 float64 运算及其舍入，不承诺所有坐标全域正确舍入。绝对世界坐标若自身不足以分辨两个真实顶点，PLY 的 double 表示仍不可避免地合并它们；本轮不改变坐标系、文件格式或几何修复策略，也不恢复源参数已经丢失的信息。真正超范围不伪造有限结果。新增每块候选掩码及索引、选中坐标 Python 整数归约有 CPU 资源代价，目标真实分布下测导出耗时及 RSS。全部原真实工业学习/正常 EOS、目标 Windows/CUDA BF16、默认容量、TensorBoard/第三方 PLY、EC-113 未完成联合回归及其他累计待验保留；v4.1.111 历史学习证据原样继承，不是本轮重跑。

## EC-124 · CPU float64 宽指数补偿的精确二进制归约回退

基线 v4.1.123 / Git `ba3253ff88701f058beb9d120502fa389d0c6264`。输入 ZIP SHA256 `439fb1b9a3b01b36444f2feb6c7ac49f5381754fde7e9c2b36dea125e248a4bc`。依据 DESIGN §7.1–7.3，自主选择 EC-123 之后共享补偿内核仍可实际复现的宽指数范围问题。本轮只完成该 EC，技术/数据/施工规范、网络、训练监督、评价规则及配置保持不变。

### 缺陷及生产修复

EC-123 在指数跨度超过900时将补偿乘积高低字分别恢复到物理 float64 单位。若大项随后抵消，已经舍入成零的两个半最小次正规乘积不能再合并为一个最小次正规量。即使跨度不宽，将共同尺度中的 53 位归约结果再缩至次正规区，也可能发生双舍入。另有同号极小乘积在已有候选中被原异号门控跳过的问题。

`rgformer/metrics.py` 增加私有 `_exact_dyadic_dot`，使用有限存储操作数的 `as_integer_ratio` 和二进制分母指数对齐，以 Python 内置整数合并乘积及有符号加项，再将单一比例一次舍入至 float64。`_restore_dot_tails` 对跨度>900 的候选使用该回退；原共同单位 TwoProduct / fsum 路径继续负责其余候选，若其最终结果落在次正规及最小正规边界且非零缩放和需要再次舍入，则使用精确回退。已选次正规候选允许同号极小项归约；普通非竞争正常项不改。无新依赖、配置、全局缓存或模型参数；输入数组不被修改。无法表示的恢复结果不覆盖为虚假有限值。

### 实际功能证据

以最小正 float64 次正规量 u=2**-1074 构造实际存储的右手旋转矩阵、中心差低字及板件；独立 Fraction 使用实际存储坐标、旋转和积分样本。

| 合成实际生产评分 | EC-123 | EC-124 |
| --- | ---: | ---: |
| 共享补偿 1−1+u/2+u/2 | 0 | u |
| 完整中面 Q（g=2，epsilon=u） | 0.5 | 0.25 |
| 材料 IoU（PCG64 seed=46，每板1点） | 2.1e-322 | 0 |

中面两处法向残差分别为 1.5u 和 .5u，独立 float64 舍入为 2u 和0；旧版都取 u。材料预测积分点真实法向坐标为 2u，参考半厚度 u，严格在参考外；原补偿将盒面残差算为0，新版恢复为 u。实际完整积分确认无交集。原两方向均值等较大量级指标在该诊断中保持不变。上述为极端独立 FP64 评分诊断，不代表 FP32 训练可表示尺寸或真实工业发生率。

新增 `test_wide_exponent_compensation_preserves_subnormal_surface_gap`、`test_wide_exponent_compensation_preserves_material_first_cover`：独立 Fraction、正负方向、宽指数和普通路径、同号次正规及双舍入、完整中点和实际 PCG64 样本、有序首覆盖、多个分块及相同板 IoU=1。既有测试断言不修改。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5；CPU线程2。新增两项通过（0.065s）。实际执行 `python -m unittest -v tests.geometry_metrics tests.fixed_evaluation`：70项，69通过、1目标 CUDA BF16 跳过、0失败、0错误，8.921秒，退出0。包含正式小容量 CPU 训练评价集成。子进程曾出现环境自带的 spreadsheet runtime 启动警告，未影响 unittest 结果，并非项目依赖。未重跑全量 test_core。

### 边界及累计待验

仅在已有补偿候选内提供精确短向量归约，非候选、不可表示原始中心差/距离、已经舍入的采样坐标/两字变换、极端盒尺寸与后续 float64 距离舍入仍存在数值边界。Python 整数计算成本及真实候选频率尚未实测，不宣称性能提升。目标 Windows/Python3.11/NumPy、CUDA BF16、真实工业数据学习/正常 EOS、默认容量、TensorBoard/第三方 PLY、EC-113 未完成联合回归及全部旧有效待验继续保留。v4.1.111 历史学习证据保持原字节，不是本轮重新学习验证。

## EC-123 · CPU float64 相对旋转残差字贯通中面与材料窄相位

基线 v4.1.122 / Git `0d73e44f01a5296a9b52b0833c30d847200e8170`。输入 ZIP SHA256 `c8b0cb68a7c76905f70a91825ac57f82ba3fe88d5db582c4f076b811f80c564a`。依据 DESIGN §7.1–7.3，自主选择 EC-122 单边补偿之后有实际复现证据的生产评价问题。正式技术/数据/施工规范、模型结构、训练监督、阈值及配置不变。

### 缺陷与生产修复

EC-122 已保留中心投影残差，但非共享轴的相对旋转点积仍仅传递一个 float64 高字。若真实点投影与中心抵消，缺失相对旋转低字会让补偿后的法向坐标产生虚假非零间隙，亦可能误判材料盒内外。固定存储的两组 y 轴旋转、局部点 x=0.5、中心取源轴的 -0.5 倍可构成精确抵消；原实际距离约 1.88922e-19，独立有理数参考为零。

`rgformer/metrics.py` 保留原 `_relative_frame` 高字及共享/反向轴精确身份，仅在生产 `with_tails` 路径按目标块为非共享轴计算实际三项乘积减去高字的残差。中心两字、相对旋转两字及实际局部点统一进入既有补偿和；盒面按实际符号归约，跨零时重算反向面。候选筛选纳入旋转残差乘积上界；板级及点 tile 保守界覆盖高字及高低两字结果，块缓存、目标筛选和材料成员查询同步传递两字。保留原积分点、PCG64 消耗次序、首覆盖、共享轴身份、普通非候选路径及纯坐标诊断接口。不是新增容差、旋转拟合或替代几何公式。

### 实际证据

| 合成生产评分 | EC-122 | EC-123 |
| --- | ---: | ---: |
| 真实接触法向距离 | 约 1.88922e-19 | 0 |
| 中面 Q（g=2） | 0 | 0.5 |
| 材料 IoU（独立 PCG64 seed=42, 每板1点） | 0 | 0.005013995964805758 |

中面算例 C/F 与双向平均距离不变。材料算例独立 Fraction 直接计算实际存储坐标和旋转，确认预测积分点同时属于参考盒，参考积分点在预测盒外；按材料首覆盖体积权重独立得到上述 IoU。单点配置仅用于稳定复现，不替代正式积分配置，不代表真实工业样本发生率或模型学习收益。

新增 `TestSurfaceMetrics.test_relative_rotation_residual_reaches_surface_narrow_phase` 与 `TestVolumeMetrics.test_relative_rotation_residual_reaches_material_first_cover`，覆盖正负方向、2**±300 尺度、真实接触、共享轴、独立有理数和实际 PCG64 成员计数及不同分块。既有剪枝专项更新为与当前补偿窄相位的完整不剪枝结果逐点比较，同时保留对原高字诊断下界的检查；点 tile 实际非共享旋转块保持逐点一致。首次回归发现旧剪枝对照仍使用高字结果（18 个子用例比较失败），修正对照后完整相关回归实际通过。

运行 `python -m unittest -v tests.geometry_metrics tests.fixed_evaluation`（OMP/MKL/OPENBLAS threads=2），Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5：68项，67通过、1 CUDA跳过、0失败、0错误，8.874秒，退出0。包含真实小容量 CPU 正式训练集成。未重跑全量 test_core；无目标 CUDA、真实工业数据及资源基准。

### 边界与待验

相对旋转按每目标额外 9 个 float64（72字节）缓存，非共享轴增加一次补偿准备；实际候选还可能增加乘积项与临时数组。尚未测真实分布的运行时、CPU RSS、整体训练评价时间。两字有限精度、已舍入采样坐标、非候选及极端范围不保证全域正确舍入。全部原有效待验保留，集中记录在 DEFERRED_VALIDATION.md；不将历史证据冒充本轮重跑。

## EC-122 · CPU float64 中心投影残差字贯通中面与材料窄相位

基线 v4.1.121 / Git `98501f13123ddc924158d938dc44105e80d0e38c`。输入 ZIP SHA256 `af6f9cf5bc0dac71e503a225432f49786388dd190f76d72841ed761f304ebc00`。依据 DESIGN §7.1–7.3 自主选择上一轮尚未覆盖的已复现评分缺陷；正式技术/数据/施工规范、网络、监督、配置均不变。

### 缺陷与生产修复

在共同轴框架中，源窄板中心 (1,0,0)，参考宽板中心 (-2**-58,0,0)，窄板完整尺寸 (2**-59,1,.25)，宽板完整尺寸 (2,1,.25)。真实窄板整板在宽板正面之外，最小法向于该盒面方向的间隙为 2**-58−2**-60>0。原非抵消中心差舍入为1；其后局部坐标和盒面补偿未见原中心低字，产生伪接触。g=1、容差比例2**-65、K=513、SMALL 点块3/板块1 的实际完整评分：

| 指标 | EC-121 | EC-122 |
| --- | ---: | ---: |
| Q | 1 | 0 |
| C / F | 0 / 0 | 0 / 0 |
| mean_distance | 0.5 | 0.5 |
| volume_iou | 4.345262508051067e-19 | 0 |

双向平均距离在此算例由反向大距离主导，舍入后不变。独立 Fraction 的实际存储中心和采样点验证两板材料严格分离，不能把旧非零 IoU 当成真实重合。另用实际旋转系数乘积的舍入尾字构造共享轴置换下的局部中点法向间隙，非零参考距离得到恢复。

- `rgformer/metrics.py`：保留 EC-121 原投影高字。新增 `_center_projection_tail`，从原始中心按幅值有序 FastTwoSum 恢复每轴相减余量；有符号单位轴直接取对应低字，其余以原差高/低字的实际旋转乘积与负投影高字一次补偿和，得到该高字的残差字。每个目标块仅保存一个额外 `[B,3]` float64 数组，复用原中心变换与相对旋转。坐标诊断的旧双数组接口保留，实际评分使用 `with_tails=True`。
- `_restore_local_residuals` 将中心残差字并入局部投影与有符号盒面半尺寸的共同补偿和，包括原仅有单位系数或零点投影的候选。候选带还包括中心残差的实际绝对幅值；若残差是唯一同号非零贡献也允许补偿，正确处理修正后坐标跨零的另一侧。非候选维持原高字路径；不引入几何容差、拟合或修改样本。
- `_SurfaceDistance`、`_surface_block_minimum`、`_material_block` 及 `_MaterialMembership` 在原种子选择、目标块缓存及布尔切片中同步携带残差字，板级下界及 tile 区间保守向外扩展，包含原高字及高低两字的候选结果，保持首覆盖顺序、严格筛选及取消。无全局点板矩阵或新容量限制。
- `tests/geometry_metrics.py`：新增 `test_center_projection_residual_reaches_surface_narrow_phase` 与 `test_center_projection_residual_reaches_material_first_cover`，含双符号、宽二进制尺度、真实接触/内外、独立 Fraction 参考、旋转非单位中心乘积及共享轴置换、实际局部中点、目标块选择/筛选、PCG64 首覆盖和重合对照。原监测测试同步转发残差字；原最小值、工作计数和取消断言保留，穷举参考也使用新完整变换。首次组合回归发现一个测试内部四元组解包未更新，修复测试适配后完整相关回归通过。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL 线程2，CUDA 不可用。新增两项定向测试实际2/2通过。最后一轮实际执行：

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation
Ran 66 tests in 8.457s
OK (skipped=1)
```

65 通过、1 目标 CUDA BF16 跳过、0失败、0错误，退出0。包括实际独立 JSON CLI、保守筛选/取消、真实 CPU 小容量正式训练及固定评价恢复。未重跑全量 test_core。环境子进程启动的 spreadsheet runtime 警告与本工程无关。

### 边界与累计待验

本轮采用一字高投影和一字残差的有界候选补偿，不是任意精度几何；非候选、不可表示中心差、超宽/次正规及已舍入相对旋转或原局部采样点仍受原数值边界限制。不承诺所有输入正确舍入。实际中心残差准备对非单位旋转增加每块候选数组、补偿归约和额外每目标24字节缓存；点/板块及最多4096点候选组的原资源界保留。未测性能，不宣称加速；人为极端尺度不能代替真实工业数据或学习证据。目标 Windows/Python3.11/NumPy、CUDA BF16、真实工业学习及正常 EOS、默认容量、真实 TensorBoard/第三方 PLY、EC-113 联合回归及所有原有效待验保持。v4.1.111 外层学习证据保留原字节，非本轮重跑。

## EC-121 · CPU float64 中心坐标相减低字与近抵消投影联合恢复

基线 v4.1.120 / Git `ae56c9007f2c69ea1c88d4c15c2f2ddd69a76fc9`。输入 ZIP SHA256 `81f8d972b8b91c2a00f4f361f6ced8ef230bad18c29a95134634015ae2cf61d7`。依据 DESIGN §7.1–7.3，自主选择共享评价中心位移变换的实证精度缺陷；正式技术、数据、施工规范、网络、训练目标与 YAML 保持不变。

### 缺陷与实际生产修复

两块共享右手旋转框架的薄板，中心分别 (1,0,1) 与 (2**-60,0,0)，法向 (sqrt(.5),0,-sqrt(.5))，完整切向尺寸4、厚度2**-64。旧中心差先舍入为 (1,0,1)，随后再补偿投影也无法恢复已丢失的负低字。独立 Fraction 使用实际存储中心及旋转系数，真实法向间隙 6.133173666733497e-19，大于两板半厚度之和及实际评价容差。原/新完整 `evaluate_geometry`（g=1、surface_tolerance_ratio=2**-65、K=513、seed=3、点块37）：

| 指标 | EC-120 | EC-121 |
| --- | ---: | ---: |
| C/Q/F | 1/1/1 | 0/0/0 |
| mean_distance | 0 | 6.133173666733497e-19 |
| mean_normalized_distance | 0 | 1.0842021724855044e-19 |
| volume_iou | 0.49854651162790703 | 0 |

- `rgformer/metrics.py`：共享 `_local_transform` 将原中心操作数传入 `_center_projection`。原候选带仍为中心差最大分量乘16个 float64 eps，不是几何容差。仅在候选中以按绝对值有序的 FastTwoSum 从原始两中心恢复逐轴相减低字，扩展尾数 TwoProduct / `math.fsum` 共用内核以联合处理中心差高字、低字及实际旋转系数的最多六项乘积。零低字候选保持 EC-118 三乘积路径，普通非候选及共享旋转轴精确身份不变。
- 原参考直径、积分采样、点/板分块、保守筛选及取消、材料首覆盖、距离和选优规则均保持。新增工作限于当前目标块内的至多三轴候选，不增加持久状态、模型参数或依赖，不修改原输入数组。
- `tests/geometry_metrics.py`：新增 `test_center_subtraction_tails_preserve_normal_gap` 与 `test_center_subtraction_tails_preserve_disjoint_material`。独立 Fraction 参考，双向/正负号、2**±300尺度、2**-1000宽指数、共同平移、乘积尾字联合抵消、零尾字与普通路径、共享轴身份、不同点/板块、完整中面 C/Q/F 及真实有序 PCG64 材料首覆盖。解析法向间隙大于两个半厚度之和，证明所有采样点不可能在另一盒中；重合对照 IoU=1。原测试断言未删、未放宽。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL/OpenBLAS 线程2，CUDA 不可用。实际运行：

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation
Ran 64 tests in 8.519s
OK (skipped=1)
```

新增两项通过；63 通过、1 目标 CUDA BF16 跳过、0 失败/错误，退出0。包括原几何解析、实际保守筛选及取消、独立 JSON CLI、真实 CPU 小容量正式训练与固定评价恢复。子进程启动曾产生无关 spreadsheet runtime warmup 警告，未阻止运行，不是本工程依赖。未重跑全量 test_core。

### 边界与累计待验

算例为人为构造的薄轴数值诊断，不代表真实工业数据分布或实际学习改善。仅恢复近抵消中心投影内的原始中心相减低字；不把投影结果以两字延续到后续局部采样/盒面，不承诺非候选、不可表示中心差、极端次正规或超宽指数下的全域正确舍入。新增候选临时数组及补偿调度存在 CPU 成本，本轮未测性能，不宣称加速。目标 Windows/Python3.11/NumPy、目标 CUDA BF16、真实数据/正常EOS、默认容量、EC-113 未完成联合回归及全部历史待验保持。v4.1.111 历史学习证据原字节保留，非本轮重跑。

## EC-120 · CPU float64 局部采样点投影与盒面组合残差低字恢复

基线 v4.1.119 / Git `8e3990b124009d924d87e267a4d42469588737bc`。输入 ZIP SHA256 `6d82995c659a17b49e830cedfe15bc4e69fe8947c82473aa83229fd49ce66347`。依据 DESIGN §7.1–7.3，自主选择共享几何评价窄相位的实际投影精度缺陷；正式技术、数据、施工规范、网络、训练监督与 YAML 保持不变。

### 缺陷与实际生产修复

以下均为人工构造的真实生产几何评分算例，原/新使用相同输入、配置和采样规则：

| 算例 | EC-119 | EC-120 |
| --- | ---: | ---: |
| 局部点积 .6×1.1−.8×.825（存储操作数） | 0 | 2.7755575615628914e-17 |
| 法向平移抵消，单点间隙绝对值 | 0 | 2.220446049250315e-18 |
| 同一旋转薄板完整中面评分 Q（g=2，容差比例2**-64） | 0.5 | 0 |
| 同平面旋转薄矩形真实双侧边缘 Q（g=2，容差比例2**-63） | 1 | 0 |
| 实际有序材料首覆盖 IoU（K=1，固定PCG64） | 0.1208791208791209 | 0 |

第一算例两项存储乘积均舍入为.66，但独立 Fraction 参考差非零；第二算例源板中心 z=−round(1.1×.6)，法向真实间隙非零。第三、第四算例的反向距离支配双向 mean_distance，原、新双向均值未改变；C/F也未变。材料算例的第一个 PCG64 样本真实法向间隙约5.094519343929813e-17，超过目标半厚度2**-66；独立两次源序样本的 Fraction 包含关系均为外部，真实首覆盖交集为零。K=1专为复现单一确定性积分样本，不是正式积分配置或真实性能证据。

- `rgformer/metrics.py`：将原 `_restore_dot_tails` 的尾数 TwoProduct、二进制共同单位及 math.fsum 扩展为可选存储标量加项，原 EC-118/119 三项调用数学和共享轴身份不变。新增 `_restore_local_residuals`，仅非平凡投影按逐点最大幅值和逐轴系数上界筛出近零法向/近盒面残差，再用实际三项乘积和中心/半尺寸规模紧化候选。内部选择带16个float64 eps，不是几何容差。对候选以统一补偿和处理三个实际投影乘积及存储中心位移，盒面还合并−half；按 q 符号选择有符号表达式，若恢复后跨过坐标零点则直接重算相反侧，避免先舍入投影再计算距离/成员。无非平凡乘积的共享轴路径保持 EC-117 的最终加法低字处理；普通非候选不变。
- 保留原先的中心投影、相对旋转、真实样本、保守范围筛选、精确点最小值、材料首覆盖、取消与错误语义。每轴筛选工作空间受当前点×目标块约束，紧凑补偿按最多4096候选计算；不新增持久缓存、依赖、配置、板数/坐标上限或模型参数。
- `tests/geometry_metrics.py`：新增 `test_local_projection_tails_preserve_normal_and_face_distances`、`test_local_projection_tails_preserve_material_first_cover`。独立 Fraction 验证纯点积、中心抵消、实际法向正负残差、极薄材料面的符号翻转、正负平面盒面及共享轴身份；2**±300宽尺度、不同点/板块、实际 C/Q/F 和 PCG64 首覆盖。独立哈希派生种子、两个实际源序样本与解析包含关系；未删改既有测试断言。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL/OpenBLAS线程2，CUDA 不可用。两项新增定向测试实际2/2通过（0.153s）。直接相关回归：

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation
Ran 62 tests in 8.479s
OK (skipped=1)
```

61 通过、1 目标 CUDA BF16 跳过、0 失败/错误，退出码0。覆盖原几何解析、保守筛选/取消、独立 JSON CLI、真实小容量正式训练及固定评价恢复；子进程曾输出无关 spreadsheet runtime warmup 警告，不影响测试退出码，非项目依赖。未重新执行全量 test_core。

### 边界与累计待验

本轮仅恢复存储局部坐标、已计算相对系数及中心位移的组合低字，不逆推此前中心相减/旋转/采样坐标已丢失的精度，不承诺非候选、超宽指数物理单位低字下溢、极端次正规或最终舍入的全域正确舍入。近零候选可能增加真实评价的 CPU 时间和临时数组，筛选工作空间随原点×板块大小增长，候选补偿分组限制4096但候选索引数组仍可覆盖整块。未测本轮性能，不宣称加速或真实学习改善。目标 Windows/Python3.11/NumPy、目标 CUDA BF16、真实数据/正常EOS、默认容量、EC-113未完成联合回归及全部历史待验保持。v4.1.111历史学习证据原字节保留，非本轮重跑。

## EC-119 · CPU float64 非共享相对旋转轴近抵消低字恢复

基线 v4.1.118 / Git `cd6389ccbee32d6dabdbd84f7534dc09f8a03f56`。输入 ZIP SHA256 `f9a376c21274dc65d5bb24862cd370202df493dc28d226ec38c147e1177292f8`。自主选择 DESIGN §7.1–7.3 中共享的相对旋转矩阵作为一个评价功能闭环；没有改变正式技术、数据、施工规范、模型或训练监督。

### 缺陷及实际生产修复

源旋转轴 x=(0.5,sqrt(0.5),0.5)，目标法向 n=(sqrt(0.5),2**-60,-sqrt(0.5))，二者不属于完全共享或相反轴。旧 `np.einsum` 将实际存储 float64 操作数的非零点积舍入为0；独立 Fraction 参考为 6.133173666733497e-19。源板完整尺寸 (4,2**-65,2**-65)，目标完整尺寸 (8,8,2**-64)，两板中心重合，g=2，surface_tolerance_ratio=2**-68，K=513。原、新实际生产评分：

| 指标 | EC-118 | EC-119 |
| --- | ---: | ---: |
| C | 0 | 0 |
| Q | 1 | 0 |
| F | 0 | 0 |
| 预测→参考单向平均距离 | 6.776263578034403e-21 | 6.133173666733497e-19 |
| 双向 mean_distance | 0.9142135623730951 | 0.9142135623730951 |
| volume_iou | 8.470329472543003e-22 | 2.6418181590777397e-23 |

双向均值被更大的反向距离支配，正常 float64 舍入使其保持不变。另一个真实相邻角的 sin/cos 存储系数算例，两个单独舍入的乘积相等但精确差为 -2.722930049026085e-17，现恢复此符号与数值。上述为人工构造薄轴数值诊断，不代表工业数据出现率或实际学习收益。

- `rgformer/metrics.py`：将 EC-118 的候选异号过滤、frexp 尾数 Dekker TwoProduct、跨度<=900 的共同二进制单位/超宽跨度物理单位及 `math.fsum` 提取为私有 `_restore_dot_tails`，不改变已有中心投影普通路径或其补偿数学。`_relative_frame` 原始 einsum 后首先识别原有完全共享/相反轴关系，仅对不受该身份约束的小有限候选（绝对值不超过源轴最大分量×16 float64 eps）提取对应三项实际乘数，恢复有限点积的高低字。共享轴身份最后优先写回，保持原精确 ±1/0，不将近似轴当作共享轴，也不拟合 SO(3)。非候选及不确定范围仍保留原值，输入数组不修改。
- 相对系数在原 `_local_transform` 中统一供中面、材料、保守范围与窄相位使用；原点/板块、局部坐标、EC-117/118、真实样本顺序、PCG64首覆盖、面积/体积权重、best、取消与错误语义保持。只在目标板块上分配候选数组，最多每目标九个三项点积；没有逐点扩大补偿计算，不新增持久状态、外部依赖、模型参数或配置。
- 新增 `test_relative_rotation_cancellation_preserves_thin_axis_coupling` 与 `test_relative_rotation_cancellation_preserves_material_first_cover`：独立 Fraction 乘积/求和、±号、2**-60/-450/-1000、共享轴及 D4 置换、相邻角乘积尾字、正常大系数、原输入不变、实际单向距离与完整 C/Q/F、几何二进制尺度2**±300、不同块大小；独立 PCG64实际样本和 Fraction 三轴包含关系，16/513 个小板点命中，大板点均未命中小板，完整首覆盖 IoU 与解析体积比例一致。首次新增测试中对置换后的零轴位置作了错误假定，实际材料测试通过；将零轴断言改为实际置换系数的独立 Fraction 参考后，两项及原完整相关回归全部通过。未修改任何既有测试断言。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，OMP/MKL线程2，CUDA 不可用。

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation
Ran 60 tests in 7.877s
OK (skipped=1)
```

59 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误，退出0。包含原几何解析、筛选/取消、独立 JSON CLI、实际小容量正式训练及固定评价恢复。子进程启动时有无关 spreadsheet runtime warmup 警告，不影响实际 unittest 执行；不是本工程依赖。未重跑全量 test_core 或实际学习试验。

### 边界与累计待验

恢复的是非共享相对轴的存储系数点积，并不恢复后续源局部样本投影的内部舍入、中心相减误差、近最终次正规范围或任意宽指数正确舍入；精确共享轴仍依原几何契约而不是直接存储点积。额外候选筛选及补偿数组/标量 fsum 调度存在 CPU 成本，未做真实性能测量，不承诺加速。目标 Windows/Python3.11/NumPy、目标 CUDA BF16、真实数据与正常 EOS、默认容量、EC-113未完成联合回归及全部原有待验保持。历史 v4.1.111 学习证据原字节保留，非本轮重跑。

## EC-118 · CPU float64 中心位移投影近抵消低字恢复

基线 v4.1.117 / Git `a0d60ab3ec5949eb4a2eae7f35721db403138069`。自主选择 DESIGN §7.1–7.3 的共享几何评价中心位移变换；只整改一个实际评分缺陷，不修改正式技术、数据、整体施工规范、网络或训练损失。

### 缺陷与生产实现

- 两块相同右手旋转框架薄板，法向 n=(0.5,sqrt(0.5),-0.5)，中心差 (1,2**-60,1)，两个切向完整尺寸4，完整厚度为真实法向间隙的一半。原 `np.einsum` 三项相消，误将非零间隙舍入到零；两个中心的投影都落在对方有限矩形范围内，材料法向区间严格不相交。独立参考为实际存储 float64 操作数的点积，而非旋转重拟合。实际原/新完整 `evaluate_geometry`，g=1、epsilon=gap/2、K=513：

  | 指标 | EC-117 | EC-118 |
  | --- | ---: | ---: |
  | C | 1 | 0 |
  | Q | 1 | 0 |
  | F | 1 | 0 |
  | mean_distance | 0 | 6.133173666733497e-19 |
  | mean_normalized_distance | 0 | 1.0842021724855044e-19 |
  | volume_iou | 0.49255952380952384 | 0 |

- `rgformer/metrics.py`：增加共享 `_center_projection(delta, rotation)`，在原 `einsum` 后以中心差最大幅值×16个float64 eps选出小投影，仅补偿有异号非零乘积的轴。保持原中心相减和相对旋转；以 `frexp` 将乘数尾数限定在安全范围，Dekker TwoProduct 保留精确乘积的高低字；当实际乘积指数跨度<=900时用共同二进制工作单位，否则在物理单位恢复各字以尽量保留超宽小项；`math.fsum` 合并六字并恢复物理尺度。仅有限恢复值回写，原非有限及不确定范围不伪造成功。普通候选带外维持原 einsum。额外数组不超当前目标板块的三个轴/三个乘积；原局部点分块、参考角点直径、EC-117盒面低字、保守筛选、中面/材料积分、固定集合、best 规则均保留。
- 新增两项功能测试：独立 Fraction 参考检验两类真实旋转相消（包括乘积本身舍入）、正负方向、2**±450尺度、1+2**-1000项宽跨度、普通大切向投影未变；检验完整中面有限距离、两方向 C/Q/F、正常材料分离、符号与 D4 轴置换、不同点/板块。原几何及评价测试断言未删、未跳过、未放宽。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CPU线程环境2，CUDA 不可用。两项新增专项通过（0.049s）；最终相关回归实际执行：

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation
Ran 58 tests in 9.775s
OK (skipped=1)
```

57通过、1目标CUDA BF16跳过、0失败/错误，退出码0。包含独立 JSON CLI、真实 CPU 小容量正式训练、固定评价状态恢复、原筛选工作计数及取消等。Python子进程启动时一次环境自带的 spreadsheet runtime warmup 警告不影响 unittest，非本工程依赖。未重新执行全量 test_core。

### 边界与累计待验

上述算例为故意构造的极薄宽尺度诊断，并非真实工业数据收益。只修复已舍入中心差的近抵消点积，不修复中心相减、相对旋转及源点投影的内部舍入；极端次正规、宽指数物理字下溢及最终舍入不承诺全域正确舍入。新增每目标块候选判断、尾数临时数组、fsum 调度有额外 CPU 时间和空间开销；未测实际资源或性能，不宣称加速。原目标 Windows/Python3.11/NumPy、CUDA BF16、真实数据学习/正常 EOS、默认容量、EC-113未完成联合回归与所有既有待验保持，详见 DEFERRED_VALIDATION.md。v4.1.111历史学习证据在ZIP外层原字节保留，非本轮重跑。

## EC-117 · CPU float64 盒面伪接触的最终加法低字恢复

基线 v4.1.116 / Git `b04fc801c3c34faf4fd89f9f5da2a21d4bdbf6fd`。自主选择 DESIGN §7.1–7.3 的共享评价窄相位，保持正式网络、监督、训练、生成及数据契约。此轮为单一评价功能整改，不新增数学损失或评价阈值。

### 缺陷与生产实现

- 真实源板中心位于目标单位半尺寸的正面，源板完整三维尺寸 2**-56。一个边缘外中面采样的实际源局部偏移 2**-58（约 3.469446951953614e-18），旧代码把 `1 + 2**-58` 舍入到 1，进而误报零距离。实际 `evaluate_geometry`（g=2、surface_tolerance_ratio=.01）旧 C=1.0，新 C=0.5；实际单方向平均距离恢复到 2**-59。反向尺度很大时整组双向平均可能仍因 float64 正常舍入保持相同；不声称全部指标均变化。
- `rgformer/metrics.py` 增加 `_local_box_residual`：保留原 `np.einsum` 局部投影及原中心位移，原位写回目标局部面残差；仅对已舍入绝对坐标与半尺寸完全相等的轴，按两个操作数的幅值选 major/minor，用 FastTwoSum `minor-(high-major)` 恢复最终加法的低字。负向面反转低字，零残差仍是包含边界；中面将负残差截为0并保持正常方向，材料使用三轴 residual<=0。普通非相等残差、相对旋转、坐标系、原有限性拒绝、点序/板序、参考直径、保守剪枝、面积归约及积分规则保持。
- 在实际 K=513 材料首覆盖积分（小预测盒在大参考盒边缘）中，旧/新 `volume_iou` 分别为 3.3409558876152446e-52 与 1.6737342360957464e-52，独立 PCG64 计数及解析体积参考吻合。该例的极小尺寸是专门构造的数值诊断，不代表真实工业对象比例或实际指标收益。
- 两项新增定向真实功能测试覆盖正负面、共享/相对置换轴、不同二进制尺度、两种操作数幅值次序、真正接触、单方向及完整 C、全部三轴材料包含、真实有序首覆盖/PCG64、块大小和下界。4项既有工作计数/取消测试的 instrumentation 入口从旧 `_apply_local_transform` 改为实际 `_local_box_residual`；所有原计数、取消与功能断言不变。首次几何回归两项新增均通过，但4项旧观测器因调用点切换未计数而失败；重新接线后实际功能及计数均通过，没有跳过或放宽原断言。

### 实际功能证据

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CPU线程2，CUDA 不可用。

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation
Ran 56 tests in 7.641s
OK (skipped=1)
```

55 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误、退出0。实际含独立 JSON CLI、全部既有中面/IoU/直径筛选/取消专项、真实固定评价及小容量正式训练集成。解释器启动的无关 spreadsheet runtime warmup 警告不影响实际 unittest。未重跑全量 test_core，未重跑历史学习实验。

### 边界与剩余验收

本修复只恢复两个已计算 float64 变换项的最终加法低字，不修复它们各自内部投影/减法的舍入；已舍入但不等于面的非零残差仍采用普通 float64。没有新增几何容差，也不承诺任意有限输入的全部运算正确舍入。共享窄相位需额外保留一份投影、边界布尔量和候选索引/向量；工作量受原点/板块及实际候选数量约束，候选密集时有临时数组开销。未测真实速度或内存收益，目标 NumPy/Windows 与默认容量真实评价继续待验。正式规范、正式及 smoke YAML、依赖、历史学习证据和全部原累计待验保留。

## EC-116 · D4 有限宽角点差范围保护与物理 VJP

**输入与依据。** 输入包 `RGFormer_Construction_115_v4.1.115.zip`（上传名称含前缀），SHA256 `7c3d2c14aaa388da64d35a0d27c8d8e3daabdc39be5c53d716432485ffdb6ebf`，Git HEAD `de4f579088cdf782f07f6b1228b86e3fc940af3f`。依据 DESIGN §5.2–5.3、§8.3。原 EC-65 只保护有限分量向量的范数上溢，EC-66/112 只保护原 FP32 差值及补偿中间量的有限范围。实际 EC-115 生产 `plate_cost_matrix` 对中心为0、长宽均 .9×FP32_MAX、45°旋转的同一有限板件返回 NaN：非最优的相对角点对存在超过 FP32_MAX 的分量，范数的 Inf/Inf 污染八种候选 min；对中心差 .75×FP32_MAX、长度 .9/.1×FP32_MAX、等宽轴向板的可表示四角平均同样返回 NaN。这是极端诊断中的真实数学缺陷，不代表默认归一化数据出现该幅度。

**生产代码。** `rgformer/losses.py` 保持原相对角点构造、TwoDiff 补偿、常规及半单位径向代价、D4 首最小值、Hungarian 一次全局匹配、配对厚度项和所有训练接口。每次矩阵构造/匹配后重算在 O(N+M) 已构造中心及相对角点上检查一次保守范围（绝对值 > FP32_MAX/8）。正常范围直接走原 4×4 路径；宽范围才对有限板对的非有限角点向量使用四个操作数先除8、原补偿差值、原有限分量的 1/8 表示。四个有限 FP32 分量之和在该尺度的绝对值上界为 FP32_MAX/2，三维长度也可表示。真实非有限操作数不恢复。若恢复后物理距离可表示，采用原 beta 和径向 SmoothL1；否则采用同一线性段的 1/8 代价。只在含扩展角点的候选中将普通、半单位和八分之一单位统一后进行原对角成对平均，最后恢复物理单位。无扩展角点的候选保持原归约，真实超范围最终代价仍为 Inf 并由原匹配拒绝。

选中角点仍从原 live delta 按同一离散索引读取，宽向量同时读取 live 缩放几何；仅实际含宽角点的选中行进入 `_ExtendedSelectedCornerMean`。解析反向使用每角物理上游 g/4、原径向斜率与方向，在未缩放线性相对角点差图上返回物理梯度，避免先将 g 乘8再除4而溢出；缩放几何供方向及高阶依赖，不重复返回第一阶梯度。其余选中行保留原径向/混合单位 VJP。整个生产路径无 FP64 设备计算、无新参数或配置、无板数限制、不改变 N+1、自身历史、EOS 或监督目标；正式配置与规范保持原字节。

**实际功能证据。** Linux/Python 3.13.5/PyTorch 2.10.0+cpu，CPU 两线程，无 CUDA。原两个 NaN 算例分别恢复为 0 和约 2.5521e38，后一例中心梯度 [1,0,0]。额外实测非共线两板，选中四角中两角原分量溢出，生产代价/FP32_MAX = 0.754565760765419，独立 float64 八排列物理参考 = 0.7545657466373189；所有预测/参考板中心、旋转、长宽、厚度梯度有限，最大非零字段相对最大参考误差约 3.13e-7。中心差本身溢出的 .9×FP32_MAX beta 算例亦恢复约 2.5521e38，中心梯度 [1,0,0]。中心大上游及高阶方向 VJP、同板 D4 八种等价表示、普通/扩展混合行、真实 Hungarian、不同 pair_chunk、不可表示结果和实际非有限拒绝均覆盖。

```text
python -m unittest -v tests.set_supervision
Ran 39 tests in 8.137s
OK (skipped=1)
```

38 通过、1 CUDA BF16 跳过、0 失败/错误；两项新增专项独立执行 2/2 通过（0.411s）。既有真实小容量 N+1 CPU FP32/BF16 checkpoint、D4/Hungarian、梯度、厚度/EOS 监督均实际通过。新增专项含 CUDA 可用分支，未在本环境运行。子进程有无关 spreadsheet runtime warmup 警告，未影响 unittest 退出码0。

**边界及剩余验证。** 范围分支只恢复由有限相对角点操作数造成的非有限角点差，不修复已发生的非有限原板参数/角点、所有有限中间量舍入问题或任意极端组合正确舍入。八分之一尺度可能使原极小分量进一步下溢，设备 FTZ、跨极端指数跨度及近最终 FP32_MAX 舍入边界仍需实测；不将宽范围保护宣称为任意输入的数值保证。每次矩阵构造和匹配重算各增加一次按集合的设备标量读取及 O(N+M) 检查；异常范围的 tile 有额外缩放、补偿及候选工作区，选中行压缩有动态索引。未做 GPU/整网性能测量，不宣称加速。未重跑全量 test_core；保留 EC-113 未完成联合回归、所有目标 Windows/CUDA、真实 TensorBoard/PLY、真实工业学习、正常 EOS、默认容量及 v4.1.111 合成单板历史证据。按 DEFERRED_VALIDATION.md 集中实测。

## EC-115 · Decoder 固定双记忆 K/V 投影激活重算

**依据与施工原因。** DESIGN §4.4、§8.3（分块与激活检查点）、§11.2。原 EC-114 的 `encode` 中每层两份固定记忆投影始终直接执行，即使 decoder checkpoint 已开启；原生 Linear 反向保存独立掩码后的特征/低精度副本及 autocast 权重，所有自回归步共用输出却一直持有这些额外激活至样本反向。正式六层、256 通道、Observation 512 / Structure 64 Token 的独立投影实测存在约 6.39 MiB BF16 额外保存存储（见下表）。这是已观察到的局部资源优化机会，不是错误数学或已发生的 GPU OOM。

**实际生产变更。** `RGFormer.encode` 将已有 decoder checkpoint 的训练运行判定传给 `Decoder.prepare_memory` → `DecoderBlock.project_memory` → `MemoryRead.project`。对独立 `SpatialAttention.project_kv` 调用 `checkpoint(use_reentrant=False, preserve_rng_state=True)`，显式传入原 live bank.features 与 bool mask，仍使用原 K/V 投影、输入/输出 padding 隔离及外层 autocast。前向每层每份记忆仅执行一次投影，输出 K/V 仍由原 immutable Memory 存储并被全部步骤共用；只在真正需要反向的投影帧中重放内部操作，保持 live K/V 到双记忆和投影参数的梯度。关闭选项、no_grad/inference_mode、输入及 K/V 参数都不需要梯度时直接执行（其他 query/out/reference 参数不触发无用重算）。冻结 Decoder 时若 bank 仍需梯度则保留重算，不能 detach。每层/两记忆的独立参数、FP32 权重、历史、缓存增长、EOS、训练损失、默认容量、模型 state_dict/schema、正式 YAML 与技术数据规范均不改变；不新增配置、持久缓存、模型结构或生成限制。EC-103/114 原重算继续生效。

**实际局部保存状态测量。** Linux/Python 3.13.5/PyTorch 2.10.0+cpu，两线程，使用正式 `config.yaml` 的 Decoder（6 层、256 维，512+64 个记忆 Token，B=1，含 padding），同一模型/输入，仅切换新 K/V 重算；FP32 和 BF16 各先一次测量，再交错执行各路径三次。外层 `saved_tensors_hooks` 按实际存储身份去重，排除原有 FP32 参数、原输入 bank 和最终 K/V 存储后统计额外保存字节。额外计数不包括仍然必须存在的输入/最终 K/V、临时工作区、计算图元数据或 allocator 保留内存；所有输出与特征/全部参数梯度 SHA256 在同一精度内一致。

| 局部指标 | 原直接投影 | EC-115 重算 |
| --- | ---: | ---: |
| FP32 额外保存存储 | 3,549,312 B | 0 B |
| BF16 额外保存存储 | 6,695,040 B | 0 B |
| FP32 全部可观察非原参数保存存储（含原输入） | 3,549,312 B | 590,400 B |
| BF16 全部可观察非原参数保存存储（含原输入） | 6,695,040 B | 590,400 B |
| FP32 前向 / 反向中位 ms（局部） | 11.376 / 35.055 | 17.133 / 45.024 |
| BF16 前向 / 反向中位 ms（局部） | 7.875 / 12.040 | 11.723 / 29.170 |

上述计时含 hook/检查点运行开销、反向只用局部 K/V 平方均值诊断目标，不是正式整网损失计时；每路径仅三次，同进程，CPU 时间有波动。重算以计算时间交换保存状态，不宣称加速；不可将该局部存储数字直接相加到 EC-114 的节省或作为 GPU peak allocated/reserved 保证。

**实际功能验证。** 两项新增测试均通过（6.433s），完整相关回归如下：

```text
python -m unittest -v tests.incremental_decoder tests.set_supervision.TestRealSampleSupervision
Ran 32 tests in 33.333s
OK (skipped=2)
```

30 通过、2 CUDA 跳过、0 失败/错误；跳过 `test_cuda_bf16` 与 `test_cuda_bf16_checkpoint`。`test_fixed_memory_projection_checkpoint_formal_supervision` 仅切换新投影重算帧，其他检查点保持原策略，真实小容量四板 N+1 正式 D4/Hungarian + Plate/EOS 监督分别检查 CPU FP32、BF16、冻结 Decoder 的 BF16：单次 prepare_memory，每层四个独立投影 forward pre-hook 在前向各一次，实际 backward 重放而不创建新 Memory/候选；原 K/V 及 bank 存储值不变；全部候选 raw/EOS、指标、双记忆与每层 K/V 梯度、全参数梯度以及 RNG 逐位一致。`test_fixed_memory_projection_checkpoint_parameter_only_and_skip` 覆盖仅 K/V 参数需要梯度、部分和全空 key、NaN padding、FP32/BF16、no_grad/inference_mode、关闭选项及其他参数仍 trainable 但投影完全冻结的跳过路径。新增测试均保留 CUDA FP32/BF16 分支。原完整跨步梯度、历史关系/头重算、完整监督 CPU 回归通过。子进程启动时出现环境附带的 spreadsheet runtime warmup 警告，unittest 正常执行且退出码 0，与 RGFormer 无关。

**待验与继承。** 未重跑全量 test_core、默认容量整网 GPU 或实际多板训练；目标 Windows/CUDA 下重验重放、autocast/SDPA、冻结/解冻、K/V 一次前向与完整梯度，以及实际峰值和整网时间取舍。EC-113 未完成联合回归、真实 TensorBoard、PLY/真实工业学习及全部累计待验保持。包外层 v4.1.111 学习证据逐字节继承，不视为本轮重跑。

## EC-114 · 自回归历史编码及预测头学习型激活重算

输入包 `RGFormer_Construction_113_v4.1.113.zip`，SHA256 `bf3f704db712a9fc6759ae625df2262474bb299194b40064e8df3a90931f3363`，Git HEAD `46618eed684fa2154916b64d207c78b6d6dc9286`。依据 DESIGN §4.1、§4.3–4.4、§6.1、§8.3。正式技术 v4.1.1、数据 v1.1.1、整体施工 v3.1、正式与 smoke 配置、训练目标及生成行为保持。

**生产实现。** 原 decoder checkpoint 已覆盖各层和共享历史关系，但每一步历史板件编码及五预测头的直接调用仍为反向保留中间量。本轮选择同一自回归链路的两个端点作为一个资源改进闭环：

- `rgformer/decoder.py`：`HistoryEncoder` 将原 FP32 固定几何、相对角点、corner MLP、对称 mean/max pooling 与后续特征 MLP 封装为 `_encode_fields`。已 ADD 的 center/rotation/extent/thickness 四个 live 张量作为显式输入，在原 `use_checkpoint` 且梯度启用、有输入或参数梯度需求时执行 `checkpoint(use_reentrant=False, preserve_rng_state=True)`；没有 detach，不使用参考几何，BOS 不运行历史编码，原中心/法向追加及关系构造在外。直接路径使用完全相同的函数。
- 同文件 `PredictionHeads` 将原 shared 与 center/rotation/extent/thickness/EOS 独立学习型头封装为 `_predict_raw`，保留原特征 autocast 及各最终 Linear FP32。检查点仅重算该函数，保留 raw12 及 EOS 输出，原 `parameterize_plate` 在外直接运行并使用原解析梯度。终端候选几何、ADD/EOS 判定、训练有限值检查与 loss 语义不变。
- `rgformer/model.py`：`decode_step` 将原 `train.checkpoint.decoder` 开关解析一次并传给 Decoder 及 PredictionHeads；无新配置、无参数/buffer/schema 变化，冻结模块只要仍有输入梯度需求就重算，参数独立需梯度时也重算。关闭选项、无梯度及端点无梯度需求时直接执行。回放不重新追加 cache、调用外部 `decode_step`、重做编码/匹配或生成新动作。原随机数消耗和跨步梯度不截断。将预测头学习型计算纳入原 decoder 检查点属于本轮自主选择的资源执行范围，不改变预测头参数组或冻结/LR 归属。

**真实生产路径对照。** Linux/Python 3.13.5/PyTorch 2.10.0+cpu，CPU 两线程，无 CUDA。采用现行 smoke 诊断网络及正式预测头宽度（history encoder 原宽度保留），仅诊断副本将历史/Decoder/预测头 dropout 设 .1；固定 24 个合成输入点、12 块轴向合成参考板、N+1=13 步、CPU BF16，种子 11401/11402/11403。正式 `sample_training_loss` 执行实际编码、增量自身预测、D4/Hungarian、Plate/EOS 和完整 backward。原策略对照只在实际 checkpoint 调用点直接执行两个新端点函数，其余所有原 checkpoint 完全相同；两次使用同一网络权重、输入与 RNG 初值。没有替换模型或损失，无实际优化器更新，不是学习验收。

| 指标 | 原 checkpoint 策略 | EC-114 |
| --- | ---: | ---: |
| 反向前可观察去重非参数保存存储（字节） | 1,335,655 | 226,359 |
| 上述唯一存储数 | 1,262 | 665 |
| 反向前仍存活的外层 saved-tensor payload 数 | 1,905 | 911 |
| 总损失 | 0.545180082321 | 0.545180082321 |
| Plate loss | 0.432468682528 | 0.432468682528 |
| EOS loss | 1.12711429596 | 1.12711429596 |

所有正式日志标量、全部参数梯度（含 None 状态）、forward/backward RNG 逐位一致，实际梯度均有限。12 个历史编码及 13 个预测头调用点符合正式展开长度。测量通过 `saved_tensors_hooks` 对外层 pack 的 detached payload 仅保存 weakref，在正式 loss 前向结束时统计仍存活的张量，按实际 storage data_ptr 去重、取 storage.nbytes，排除原参数及 buffer 存储（因此可能含 autocast 权重副本、输入/cache 等非原权重存储）。可观察范围内减少 1,109,296 字节（83.05%），不是全部计算图、分配器峰值、CPU RSS、显存或整个模型所节省的独立净内存；只统计外层 hook 可见保存状态。单次含 hook CPU 前向/反向时间分别为 0.798/1.281s 与 0.601/1.371s，测量次数不足，不声明速度收益。检查点反向重算增加计算，目标默认容量与 CUDA 实际取舍待测。

**实际功能回归。** 当前 Linux CPU 两线程进程，分组执行完整 `tests.incremental_decoder`（17 个 math + 9 个 integration）和 `tests.set_supervision.TestRealSampleSupervision`（4 项），共 30 项，28 通过、2 跳过、0 失败、0 错误。两项新增测试为 `test_decoder_endpoint_checkpoint_preserves_formal_multiplate_gradients`、`test_decoder_endpoint_checkpoint_parameter_only_and_no_grad`，2/2 通过（13.274s）。实际五块合成参考板 N+1 完整监督的旧/新策略对照覆盖 CPU FP32、CPU BF16、冻结 Decoder/PredictionHeads 的 CPU BF16；检查实际回放、显式张量输入、raw/EOS/参数化输出、终端 EOS 到首块 ADD raw 的独立 VJP、正式 backward 及全部参数梯度、冻结状态、结构编码器梯度、RNG，CPU 对照逐位一致。终端未使用 raw 几何没有梯度；重算不触发新的外部预测头 forward hook。另覆盖仅参数需要梯度、关闭选项、no_grad、inference_mode、全冻结且输入不需梯度。原共享历史关系检查点、完整增量/固定 K/V、真实数据库 fixture 多板监督及 BF16 测试通过。跳过的两项为 `TestIncrementalIntegration.test_cuda_bf16` 和 `TestRealSampleSupervision.test_cuda_bf16_checkpoint`，无目标 CUDA BF16；新增测试的 CUDA 分支亦未执行。未重跑全量 test_core、真实多板学习或正式默认容量峰值；EC-113 的联合回归未完成项与原累计待验继续保留。原 v4.1.111 学习证据逐字节继承。

## EC-113 · 大 CPU 点云先抽占用网格、后稳定排序所选完整点段

输入包 `RGFormer_Construction_112_v4.1.112.zip`，SHA256 `86749d44b8a3a3628423833cf1c3add508a79ae251ed4e7afcda0c290edad12d`，Git HEAD `f50a5db77236750c34d32d341b6d6c07182b3dbf`。依据 DESIGN §2.3、DATA_SPEC 及原施工方案。正式技术 v4.1.1、数据 v1.1.1、整体施工 v3.1、模型、训练/推理公式与所有配置保持。

**定位与实施。** EC-95 已避免在未选网格上计算代表点，EC-108 已实现精确有界混合基数 int64 网格键；但实际 `spatial_sample` 对超容量占用网格仍先对全部有效点执行三次稳定 XYZ 排序及网格键排序，然后才抽网格。大型 CPU 扫描中，大部分已排序点可能不进入任何选中网格。本轮在 `rgformer/data.py` 新增 `_cpu_select_over_capacity`，复用现有精确非负 int64 网格键，对有界键空间使用 NumPy intp 占用计数。先获得按网格字典序排列的占用键，调用原设备独立 `torch.Generator`、同种子 `randperm` 及排序选取网格序号，再按原有效点源顺序收集所选网格的**全部**记录；在该子集上按原稳定 XYZ 次序、网格键排序，交给原 `_grid_representatives`（原 FP32 距离/补偿、近距离及源索引并列处理）。全部选中网格均为单点时保持原无距离捷径。输入有效性、全量 FP32 网格计算、输出顺序、重复点、mask、源索引、随机补足规则和全局模型 RNG 隔离不变。不修改 CUDA 路径或训练采样缓存语义。

**边界与自主工程选择。** 仅 CPU、有效点数至少原阈值 8192 且超点容量时尝试；观察到的键空间必须小于 min(2^20, 4×有效点数)，计数表最大约 8 MiB（64 位 CPU，另有子集/占用键/布尔表临时量），所选记录数超过有效点的 75% 时回退。网格不足/等于容量、键不可编码或宽稀疏、容量或占用分布不适合、小输入、GPU 均保留原完整排序及补足。阈值是优化启用策略，不是新的点数/坐标/容量限制。局部试抽使用独立生成器，不消费外部 RNG；回退重新使用原同种子路径。未改变参考读取、数据增强、归一化、网络、监督、训练或导出。

**实际原/新对照。** Linux/Python 3.13.5/PyTorch 2.10.0+cpu，CPU 两线程，无 CUDA。直接载入输入包原 `data.py` 和本轮生产实现，同一进程预热后交替各 3 次调用实际 `spatial_sample`，每次检查全部源索引、mask 及 FP32 点位模式逐位一致。合成 500,000 点，点随机种子 11301、采样种子 11302、分辨率 32；未计 TXT、DataLoader、网络或 GPU 时间。各场景记录如下。

| 场景 | 占用网格 | 容量 | 抽中网格内点数 | 原耗时中位 ms | 新耗时中位 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 三维体分布 | 32,768 | 8,192 | 125,233 | 342.99 | 119.85 |
| 同点平面化 | 1,024 | 8,192 | 不适用，原补足 | 325.54 | 350.75 |
| 三维、接近网格数容量 | 32,768 | 30,000 | 457,969，回退 | 315.82 | 336.77 |

- 三维体分布原/新 3 次 ms：333.04, 402.78, 342.99 / 119.85, 118.14, 122.96；源索引 SHA256 `3397649a0f3d5ec26cdb440a72b53a337fb03752575169aa11e1206954ee3244`。
- 平面原/新 3 次 ms：327.99, 283.89, 325.54 / 350.75, 355.07, 257.55；源索引 SHA256 `5be078f6687d35245bf6482bdc0fae9424e8010f67fabc8eea99f1e06139fb1e`。
- 近网格容量原/新 3 次 ms：320.66, 315.82, 304.25 / 401.22, 336.77, 322.11；源索引 SHA256 `16c889bed0d7d3fb0a926c7214f229304ed960b1c5f4fa709ef9e081eae505ff`。

三维适合场景实际排序记录减少约 74.95%，本次 CPU 采样中位耗时减少约 65.06%；两种回退场景耗时中位增加，测量次数少且有波动，不宣称普遍性能改善。未测 CPU 峰值、目标 Windows 计数/排序吞吐、DataLoader 并发、真实工业数据分布及端到端影响。

**测试证据。** 实际执行 `python -m unittest -v tests.foundation_data.TestSampling`，12 项全部通过（0.347 s，unittest exit 0），含新增 `test_cpu_occupancy_presort_preserves_exact_selected_runs` 和 `test_cpu_occupancy_selected_singletons_and_wide_box_fallback`；验证真实所选完整点段才进入稳定排序、近/等距、重复、有符号零、源索引及位模式、mask、RNG 隔离、容量回退、单点捷径和宽键空间不分配无界计数。原全部定向采样测试保留且本次通过。尝试联合执行 `tests.foundation_data tests.observation_encoder tests.fixed_evaluation tests.inference_exports`，触及本环境 subprocess 40 秒执行限制，进程未完成；不计通过，尚需完整重跑。无 CUDA，未执行目标设备或真实数据训练，本轮未重跑 `test_core`。上一轮学习证据原样保留，不将历史学习结果认作本轮。

## EC-112 · D4角点差补偿私有工作空间复用

输入包 `RGFormer_v4.1.111_Full_Candidate_with_Learning_Evidence.zip`，SHA256 `62ea385bb324d9cb0b7815beebf56b7a83838ef89f8dad052645dc3c2e9028a0`，Git HEAD `81c4569c09c94edeccc60feb4c4c481384144a9a`。上一轮独立合成单板80 update学习诊断不改生产版本，本轮基线仍EC-111。依据 DESIGN §5.3、§8.3、§11.2，完整集合监督与资源分块规则保持。正式技术、数据、整体施工方案、YAML、网络/训练/生成规则不变。

**生产优化。** `rgformer/losses.py` 原 `_difference_roundoff` 为有限FP32 subtraction的TwoDiff低位补偿，仅由 `_corner_delta` 在no_grad区域调用，内部连续分配5次减/加输出。EC-112 在完全相同的运算顺序中保留两个私有scratch `virtual_right=left-difference` 和 `virtual_left=difference+virtual_right`，使用 `torch.sub(...,out=private_tensor)` 完成 `left-virtual_left` 和 `right-virtual_right`，再用 `sub_` 求低位差，不以neg/add替换减法，不写入输入或广播视图。helper显式no_grad。`_corner_delta` 复用私有cancellation mask，在最后使用后提前释放a/b、offset_delta和低位暂存，低位合并后将私有offset_low原位取负供尾部TwoDiff，低/尾项共用rejected mask并原位清零。无梯度delta直接按原顺序加low、tail；实际有梯度的delta保留原两次非原位加法，原完整加法图和高阶导数不变。原有限近抵消判据、TwoDiff条件、低尾补偿、非有限行为及范围边界保持。没有新增精度、同步、持久缓存、分块或板数限制，没有修改匹配公式、D4候选、Hungarian选择、可微重算、EOS或网络。仅为大集合代价矩阵减少重复scratch分配及工作区存活时间的局部优化，不宣称核心网络缺陷修复或已测GPU收益。

**实际原/新对照。** 首先试验私有TwoDiff存储复用及无梯度delta复用，实际64/256/512板完整代价矩阵逐位一致；初步CPU各3次交替观察时延均下降（非最终独立进程基准）。最终直接加载EC-111原losses.py与最终EC-112生产模块，seed11202，CPU两线程，32×32实际矩阵预热，生成512预测/512目标：中心均匀[-1,1]、实际rotation_6d_to_matrix、尺寸.03至.93、厚度.005至.025，正式beta=.02,h0=.02,thickness_weight=.02,pair_chunk8192。预测中心、6D旋转原始量、extent、thickness均为live可微张量。独立进程old/new/new/old，每进程先真实完整 `plate_cost_matrix`，再真实 `match_plate_set`（包含再次构造矩阵、CPU Hungarian及可微重算）与mean loss backward。检查全部262144矩阵元素、分配索引、mean loss和四类输入梯度，全部字节SHA256一致且有限。不是整网训练或真实工业数据。

| 次序 | 版本 | 预热后进程累计峰值MiB | 完整矩阵ms | 矩阵后累计峰值MiB | 完整匹配与反向ms | 最终累计峰值MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | old | 292.125 | 729.310 | 310.445 | 496.428 | 311.301 |
| 2 | new | 291.500 | 496.808 | 300.375 | 627.384 | 301.898 |
| 3 | new | 291.375 | 658.142 | 301.309 | 444.014 | 302.219 |
| 4 | old | 291.750 | 532.136 | 310.887 | 507.379 | 311.844 |

各版两次中位：矩阵630.723→577.475ms，矩阵后进程累计峰值310.666→300.842MiB；完整匹配/反向501.904→535.699ms，最终累计峰值311.572→302.059MiB，约9.514MiB降低。两次观测数少，时延有波动，完整匹配反向未获时间收益。不推断普遍加速或整体训练峰值降低；CPU进程RSS包括解释器/库/分配器/实际输入等，非CUDA allocator显存。真实目标设备及板数分布资源收益待验。实际mean loss 0.34338364005088806。
矩阵 SHA256 `c3d4ba5a0d42ea3ef2023a1da317dd2ba0eb9e2cee67f04be9e189996f543a64`；分配 SHA256 `533e2c4cf76f746e4f57f2a78074e117c62b3e6485bed4c747be458ee02abda9`；四类预测输入梯度SHA256（中心/6D旋转原始量/尺寸/厚度）：
- `945a2fe8562d7697c3a494b51cd5cb3f125ca2817370ee7fe6d12c460aff3f87`
- `5602611b3d76d1e11b8390dc4e3db08e2010e73ed0b8b6314b92559d6f68851f`
- `e8987045693843edf65d97a879116a9c939f0967f86ddfa435174b06f448adec`
- `8f6d6b23807c94a49c657669b9177bdff8d9dffb371c9ecd64d903f48c7ce895`

**功能专项。** 新增 `tests.set_supervision.TestPlateSetMath.test_corner_delta_private_scratch_preserves_value_and_vjp`，保留独立原TwoDiff及corner_delta表达式，验证3×5广播非连续输入、signed zero、近抵消、宽指数、NaN/Inf传播、原输入位模式不改、no_grad/inference_mode的精确值、实际live VJP及非重入checkpoint/BF16外层作用域下的一二阶导数对照。实际CPU通过（0.829s），CUDA分支待验。既有真实D4/Hungarian、低尾补偿、宽距离、匹配与完整自回归监督专项保持。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.set_supervision tests.training_engine tests.full_workflow
Ran 65 tests in 34.699s
OK (skipped=2)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=151 JSON_F=0.0
```

相关三模块65项（63通过、2跳过、0失败、0错误），含新增1项。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'

实际短工作流2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD151块、无best、JSON F=0，仅证明实际训练/部署链路执行，ADD数由墙钟保护而非板数上限。前一轮v4.1.111独立合成单板80 update学习诊断真实完成、40/60/80 update自主1 ADD+EOS且F=1，原始 `LEARNING_EVIDENCE.md` 和 `.json` 作为包外层历史证据逐字节继承（不是本轮重跑）；真实工业学习与变长多板验收尚未完成。当前宿主spreadsheet runtime启动警告不影响实际测试退出码，不是项目依赖。目标Windows/CUDA、原FP32范围、实际匹配显存和完整吞吐、所有累计待验保留。后续优先真实数据/目标资源验收，不把局部CPU峰值改善等同正式模型质量提升。

## EC-111 · AdamW 实际写入状态的有限更新边界

输入包 `RGFormer_Construction_110_v4.1.110.zip`，SHA256 `424e4066ab0dff594c1bd94d73a0613b545720cf0bd1c777ed450a0fe68e85df`，Git HEAD `89debb5d95ea717ea38b346324219536a12d4c92`。依据 DESIGN §6.1、§8.3 的有限梯度、原生AdamW、成功更新计数及EMA/评价规则。正式技术、数据、整体施工方案、YAML、模型结构、监督和生成规则保持。

**真实缺陷复现。** 原 `adamw_window_step` 完成有限梯度归约/裁剪后只以 `optimizer.step()`正常返回判断成功。原生FP32 AdamW对有限但过大的梯度仍可写入非有限二阶矩，并正常返回，参数甚至仍有限；后续正常梯度更新可能被无穷二阶矩抑制。直接用EC-110真实函数、SixModules小参数fixture、grad_clip=1e30、所有有限梯度1e21、LR=.001，返回全局梯度范数2.4494897918731013e21且exp_avg_sq=Inf。另设全部参数10、有限梯度.1、LR=1e19、weight_decay=1e19、grad_clip=1，原函数正常返回，六参数均为-Inf。这两个极端但当前标量范围允许的诊断案例不是默认配置已损坏的证据。

**生产修复。** `rgformer/optimization.py` 增加 `_require_finite_adamw_update`。原窗口平均/学习率/全局L2裁剪/原生AdamW调用保持。step返回后检查本次实际参与更新的参数及实际state中的exp_avg/exp_avg_sq/step，按(device,dtype)分组调用公开 `torch.nn.utils.get_total_norm` 的无穷范数（最大绝对值），避免平方和伪溢出，有限FP32最大值也合法。正常每组一次标量读取，CPU step与GPU参数分开；无全量拼接副本、无持久缓存、无每参数主机同步、不改变实际参数或矩值。非有限时检查字段定位并抛FloatingPointError。原TrainingEngine仅在函数成功返回之后推进计数、EMA及后续评价，因此失败仍经现有run异常退出并清除梯度，不需另改引擎。原参数对象、冻结/无梯度状态、优化器继承及重置逻辑保持。原生step已原位写入，发现异常不是事务回滚；失败run不可继续/重试/发布本次更新，已成功文件不因本次未进入评价而替换。此修复拒绝非有限实际写入，不修改原生AdamW公式、缩减梯度或强行恢复不可表示的状态。

**实际端到端复现与修复。** 直接加载EC-110原optimization.py，仅在对照脚本切换真实 `training.adamw_window_step` 的原/新入口；均使用同一实际smoke RGFormer、真实fixture SQLite及严格数据、正式N+1自身预测、实际Hungarian及唯一Plate/EOS损失、真实逐样本反向、原生AdamW。独立诊断配置仅prediction_heads可训练、loss_scale.eos=1e23、grad_clip=1e30、CPU FP32、1样本/1次更新预算。有效EOS权重1e22。没有故障注入、替换损失或人工改写真实梯度。原/新均完成1次draw及backward并产生2个非有限二阶矩张量；原版错误计数并进入评价回调（此对照只观察回调是否到达，不宣称实际发布了坏checkpoint），新版在成功边界抛错，EMA及计数不推进，无评价回调。

| 版本 | run状态 | draws | backward | update | EMA编号 | 评价回调编号 | 非有限矩/step张量数(exp_avg, exp_avg_sq, step) | 参数有限 | 梯度已清理 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| old | completed | 1 | 1 | 1 | 1 | [1] | [0, 2, 0] | True | True |
| new | failed | 1 | 1 | 0 | 0 | [] | [0, 2, 0] | True | True |

新版实际错误：`FloatingPointError: non-finite AdamW exp_avg_sq after step; update not committed; training must stop`。

**新增功能专项。** `test_native_adamw_nonfinite_written_state_rejects_update` 在原生AdamW已建立有限历史后，分别以有限大梯度和极端衰减造成二阶矩/参数溢出，验证实际只执行一次step、已发生原位写入及明确失败；`test_adamw_finite_result_guard_preserves_range_and_frozen_state` 覆盖最大有限FP32、真实NaN/正负Inf四类状态、分组归约、参数身份和冻结矩状态、无梯度参数不创建状态；上述两项含CUDA可用时设备分支，目前CPU。`test_real_finite_loss_adamw_overflow_aborts_before_ema_and_evaluation` 使用上述真实合法极端诊断训练配置，不改梯度，验证run失败、未推进stage/global update/EMA、未评价、梯度清理、状态确有非有限矩、禁止重试。三个专项实际通过（1.265s）。保留既有原生正常AdamW对照、梯度/裁剪范围、阶段冻结和EMA专项。

**资源取舍。** 每次成功step后须读取实际更新的参数及一/二阶矩，并执行按组标量同步；这是生产成功边界而非速度优化。正式config构造实际33642375参数/4177参数张量，以有限常量梯度执行原生AdamW分配全部实际状态，CPU两线程，seed11101，预热后单独计时只读guard五次（毫秒）：228.802, 239.608, 451.058, 238.192, 244.564；中位239.608ms。实际完整参数和两阶矩共403708500字节有效载荷（约385.01MiB），另有step及原生归约资源。不构造完整模型副本。计时与功能回归并发、有CPU竞争，不是稳定吞吐基准；目标CUDA额外资源和每步代价须实测，不保证整网加速。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.training_engine tests.set_supervision tests.fixed_evaluation tests.checkpoint_files tests.full_workflow
Ran 86 tests in 52.703s
OK (skipped=3)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=153 JSON_F=0.0
```

相关五模块86项（83通过、3跳过、0失败、0错误），含新增3项。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'

实际正常小容量工作流2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD153块，无best、JSON F=0。仅证明真实功能链路执行，不是正常EOS或真实学习验收；ADD数由墙钟保护影响而非板数上限。宿主spreadsheet runtime启动警告不影响测试退出码，不是项目依赖。目标CUDA native无穷范数后端、状态检查资源、真实学习/正常EOS及所有历史待验保留。核心代码链路已实施，后续优先P5真实数据/目标设备验收，以真实缺陷或实机证据驱动后续生产EC。

## EC-110 · 有限矩形中面评价精确局部点tile筛选

输入包 `RGFormer_Construction_109_v4.1.109.zip`，SHA256 `25a2940a454791924ca5033974bdf8c49a2303b72ccc4505b8124e3633c59528`，Git HEAD `a3b040183cf2d4cd41e71348d949645469055c7e`。依据 DESIGN §7.1–7.3 的 CPU float64 有限矩形精确距离、固定中点积分、面积权重及统一评价。正式技术、数据、整体施工方案、YAML、网络/训练/生成规则不变。

**生产改进。** 原 `_SurfaceDistance` 为每源板构造实际相对局部变换及整板保守下界，真实种子距离收紧点级上界，并按目标块排除无法改善最小距离的板。大源板与细分小板的对应中，整板下界常无法排除远离单个中点的目标。EC-110 在 `rgformer/metrics.py` 增加 `_surface_tile_lower`、`_surface_block_minimum`，保留原整板筛选及种子，只对已经筛选的块进一步处理。内部准入：点板对至少8192、点数多于32、至少32目标、实际source-local中面点z=0、局部点跨度有限且至少半数候选最大半尺寸小于最大局部点跨度的1/8。小块或非合适几何直接沿用原完整narrow phase。阈值是工程资源策略，不增加模型或评价配置、不限制输入板数。

按局部最大跨度轴稳定排序，以最多32个原采样点构成tile。对原实际相对变换的两个非零局部坐标乘积分别取区间并向外舍入，和与原中心位移继续向外舍入。该区间包围原narrow phase坐标；取每轴最小可能绝对值、减目标半尺寸并向下舍入、夹至0，最大轴残差再向0舍入即欧氏距离保守下界。区间运算使用原浮点64系数，不构造绝对世界坐标，不修正旋转、不引入容差。检查全部区间及保守坐标范数上界的有限性，范围不确定时整tile执行原完整精确距离，不以新筛选隐藏潜在溢出。对确定区间，仅排除严格高于当前点级距离最大值的下界；取最小下界的真实目标作为tile种子，计算原 `_surface_distances` 更新上界后，再计算所有仍可能改善的目标，零点保持原已解决规则。最小值写回原点索引；不重新排列最终积分或改变原FP64归约。tile循环及种子后检查取消。参考直径、原全中点网格、原C/Q/F、双向及归一化距离、可选材料IoU、失败状态和best均不改。新增区间工作空间受原目标块限制，局部tile只改变距离工作量和访问顺序；额外排序/区间/调用可能抵消节省。

**实际性能证据。** 直接从EC-109原 `metrics.py` 加载实际旧生产实现，对照最终EC-110代码。CPU两线程环境、NumPy float64，seed11001，合成大板尺寸2×.5，32×8共256块细分板（归一化尺寸.06×.06、真实缝隙及.002至.0026法向偏移、目标板顺序打乱）；128块同尺寸近邻重叠板（小位移及两轴旋转）；24块分离板（对应板法向偏移.001）。正式surface grid16、原容差、IoU关闭。两版每个场景按old/new/new/old/old/new执行；每组先运行一次真实完整评价计数（包括正反向全部 `_surface_distances` 点板对及调用数），随后12次无计数instrumentation完整评价取每次平均耗时，三组取中位数。全部实际指标原/新逐项完全一致。没有替换参考直径、积分或评分内核。

| 场景 | EC-109精确点板对 | EC-110精确点板对 | EC-109中位ms | EC-110中位ms |
| --- | ---: | ---: | ---: | ---: |
| split_merge | 131072 | 81824 | 35.113 | 32.564 |
| dense_overlap | 65536 | 65536 | 17.929 | 16.492 |
| separated | 12288 | 12288 | 9.725 | 11.575 |

| 场景 | 组 | 版本 | 精确点板对 | 精确距离调用 | 每次完整评价ms |
| --- | ---: | --- | ---: | ---: | ---: |
| split_merge | 1 | old | 131072 | 259 | 33.903 |
| split_merge | 2 | new | 81824 | 289 | 32.564 |
| split_merge | 3 | new | 81824 | 289 | 31.335 |
| split_merge | 4 | old | 131072 | 259 | 35.408 |
| split_merge | 5 | old | 131072 | 259 | 35.113 |
| split_merge | 6 | new | 81824 | 289 | 33.169 |
| dense_overlap | 1 | old | 65536 | 130 | 17.082 |
| dense_overlap | 2 | new | 65536 | 130 | 15.790 |
| dense_overlap | 3 | new | 65536 | 130 | 16.492 |
| dense_overlap | 4 | old | 65536 | 130 | 17.929 |
| dense_overlap | 5 | old | 65536 | 130 | 19.516 |
| dense_overlap | 6 | new | 65536 | 130 | 27.898 |
| separated | 1 | old | 12288 | 48 | 9.725 |
| separated | 2 | new | 12288 | 48 | 9.739 |
| separated | 3 | new | 12288 | 48 | 11.575 |
| separated | 4 | old | 12288 | 48 | 11.060 |
| separated | 5 | old | 12288 | 48 | 9.083 |
| separated | 6 | new | 12288 | 48 | 14.541 |

拆合板精确对数减少37.57%，完整评价中位35.113→32.564ms（7.26%降低）。增加tile调用（259→289），所以完整时间改善明显小于对数降低。拆合板 C=Q=F=1，平均距离0.0024201907720158913，归一化距离0.0011739649631960789，原/新所有字段一致。重叠及分离场景保持原精确对数；部分计时与功能回归存在CPU竞争，时间明显波动，不将其视为稳定加速或退化证据。合成场景不代表真实工业数据，不外推整网吞吐。内部准入启发式保持保守，实际不同几何分布和目标CPU资源净收益待验。

**功能专项。** 新增 `test_surface_tile_bounds_and_full_minimum`：真实局部变换的区间下界与原逐点距离比较，旋转/共享轴、公共大平移及二进制指数-1020/-450/0/450，直接真实tile分支的旋转目标、零和非零最小值及原点序，对实际拆合板完整评价、精确距离对数、全部逐点最小值和不同外部分块进行直接/细分精确对照。新增 `test_surface_tile_uncertain_ranges_and_cancel`：float64最大边界导致区间不确定但原距离有限时必须执行全部精确对；实际溢出不能被筛选隐藏，实际种子计算后取消必须中断。初次两项实际通过（0.302s），随后增加真实旋转tile/混合零与非零最小值并纳入最终回归。原中面距离、材料IoU、参考直径、极值、失败状态和正式评价事务专项保持。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA available=False。

```text
python -m unittest -v tests.geometry_metrics tests.fixed_evaluation tests.full_workflow
Ran 55 tests in 21.865s
OK (skipped=1)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=124 JSON_F=0.0
```

相关三模块55项（54通过、1跳过、0失败、0错误），含新增2项。未重跑全量 test_core。实际跳过项：
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'

实际小容量工作流完成2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD124块，无best，JSON F=0。仅证明实际训练/评价/推理/部署链路运行，不是正常EOS或真实学习验收；ADD数由墙钟保护影响，不是板数限制。宿主spreadsheet runtime启动警告未影响实际测试退出码，不是项目依赖。目标Windows/NumPy精确区间、真实工业评价资源、真实学习、正常EOS、目标CUDA及全部累计待验仍保留。至本版核心功能链路已实施，现阶段更需要P5真实数据及目标设备证据，不应继续仅为递增版本而细化微优化。

## EC-109 · 训练固定大扫描采样的进程独立有界LRU

输入包 `RGFormer_Construction_108_v4.1.108.zip`，SHA256 `ca3c3dc2e124f78f0ed851620629e5da5ffc592e20faa827046739b9d4264cb8`，Git HEAD `f0bad1b657ed9f8a256a64ae843f3a0e99716cb6`。依据 DESIGN §2.1、§2.3、§11.2 与 DATA_SPEC §5.4–5.5 的固定快照、主键查询、确定性采样及按需有界缓存许可。正式技术、数据、整体施工方案、YAML、模型参数和训练/生成规则保持不变。

**生产优化。** EC-107/108 已测量百万点文本读取及原固定空间采样成本；旧PlateDataset每次均重新处理扫描，即使相同路径、同一不可变快照及完全相同采样配置。EC-109 在 `rgformer/data.py` 增加私有 `_TrainingScanCache` 与 `_training_scan`。`read_xyz` 和训练miss统一通过 `_read_xyz_stream` 使用原严格三列ASCII语法、float64到FP32转换、错误行号、原np.fromiter；不改变点序、重复点和采样实现。训练每次 `__getitem__` 仍先执行原SQLite主键查询，再打开实际扫描文件。仅普通文件且至少1MiB、采样points/mask容量满足缓存预算时，检查同一打开文件的fstat签名（st_dev/st_ino/st_size/st_mtime_ns/st_ctime_ns）；缓存键为路径、num_points、grid_resolution、input_seed，允许不同合法索引记录引用同一扫描，但身份及参考每次独立读取。未命中、状态变化或不符合准入条件时走完整严格读取及原 `spatial_sample`；文件解析前后签名不同时不发布缓存。命中省略原始扫描读取和固定采样，只返回私有points/mask的clone。缓存首次存入也clone，确保返回给DataLoader或调用方的张量与缓存不共享存储。打开或解析失败删除对应旧项并保留原错误路径；参考JSON和训练张量每次读取，不能用缓存参考掩盖失败。不缓存源索引、原始全量点、学习特征、参考或网络结果。EvaluationDataset与独立推理保持原直接读取。

缓存由每个PlateDataset/进程拥有，LRU按访问顺序淘汰；最多64项且最多8MiB张量有效载荷，两者独立生效。默认8192×(3×4+1)=106496字节/项，64项共6.5MiB；默认4 worker全部填满为26MiB有效载荷，非整个主机内存上限，另有Python对象、分配器、返回副本及prefetch/pin_memory开销。小文件或单项超过预算不缓存、不拒绝数据。Windows spawn序列化不带缓存，PID不符时清空，close清空，新stage Dataset独立；原worker关闭和索引身份规则不变。1MiB准入及64项/8MiB是本轮内部工程选择，无新增配置、输入容量或抽样限制。固定快照必须不可变，fstat只作低成本失效检查而非强内容校验；命中不重读文件全部内容，不能保证发现保留签名的改写或底层潜在读错误，不提供运行中修改数据库/数据的支持。

**实际供数性能证据。** 本地 seed=10901 生成100万点三列TXT，`%.9g`，实际文件 37499239 字节（35.762MiB）。临时复制fixture数据库后令第0、1记录共享该扫描，各保留自身参考和sample_id。直接加载EC-108原data.py及EC-109现行生产代码，CPU两线程，固定capacity8192/grid32/sampling_seed10902；同一进程old/new/new/old顺序，每次建立独立SnapshotIndex/PlateDataset，连续按0,1,0,1真实读样本并关闭。每次检查实际输出points的FP32位模式、mask、sample_index/sample_id、全部参考训练张量、全局Torch RNG；均完全一致。未替换SQLite/解析/采样/参考实现。

| 次序 | 版本 | 第1次ms | 第2次ms | 第3次ms | 第4次ms | 四次合计ms | 缓存张量字节 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | old | 2537.264 | 2242.878 | 2180.558 | 2198.944 | 9159.644 | 0 |
| 2 | new | 2224.387 | 0.365 | 0.197 | 0.186 | 2225.135 | 106496 |
| 3 | new | 2178.629 | 0.318 | 0.210 | 0.189 | 2179.347 | 106496 |
| 4 | old | 2185.138 | 2203.567 | 2217.915 | 2144.678 | 8751.297 | 0 |

首次读取中位 2361.201→2201.508ms；后续重复读取（每版6次）中位 2201.255→0.204ms；四次累计时间中位 8955.470→2202.241ms，减少75.41%。新路径每个实例结束时1项106496字节缓存。首次耗时差受波动/文件缓存影响，不宣称冷读加速。合成固定重复访问命中场景的性能收益明确，但真实大库的命中率、不同worker分配、CPU峰值及整网训练吞吐未知；miss仍完整处理，额外签名与clone存在成本。临时合成数据及日志不交付。

**功能专项。** 新增 `test_training_scan_cache_reuses_only_fixed_scan`：真实SQLite不同记录共享扫描、严格解析与采样实际调用次数、每次主键与参考读取、不同参考板数、miss/hit返回存储隔离、全局RNG、参考文件缺失及扫描变化/解析错误/缺失不被旧缓存掩盖。新增 `test_training_scan_cache_budget_settings_and_process_scope`：实际LRU命中提升优先级及淘汰、独立字节/条目预算、配置变化、pickle无缓存与索引连接、PID变化与close清空、单项超预算和小文件直读、评价直读。新增 `test_training_scan_cache_spawned_loader_owns_samples`：实际超过1MiB的重复点文件，预热父dataset后用Linux真实spawn DataLoader重复取样，修改首个返回样本不污染其余样本或父缓存，worker正常结束。三项初次实际通过（6.488s）；随后补充独立字节预算及小文件准入检查并纳入最终相关功能回归。原严格XYZ、整数网格排序、SQLite快照、随机抽样、失败不重抽等专项保持。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.foundation_data tests.training_engine tests.fixed_evaluation tests.generation tests.full_workflow
Ran 87 tests in 49.745s
OK (skipped=3)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=143 JSON_F=0.0
```

相关五模块87项（84通过、3跳过、0失败、0错误），新增3项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.generation.TestRealGeneration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'

实际小容量工作流2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD143块、无best、JSON F=0。仅证明实际训练/评价/推理/部署路径执行，不证明正常EOS或真实学习，ADD数受墙钟保护而非板数上限。宿主spreadsheet runtime启动警告未影响测试退出码，不是项目依赖。目标Windows spawn、文件状态检查、默认多worker/pinned生命周期、实际工业库缓存命中率、主机资源、真实训练吞吐及原全部待验继续保留。核心链路已实现，后续以真实生产缺陷或目标验收证据驱动，不能把缓存命中测试当作模型学习验收。

## EC-108 · 大CPU点云稳定网格排序

输入包 `RGFormer_Construction_107_v4.1.107.zip`，SHA256 `f9d913645440c58052ca90165a7a570cf52460756839b02222ab4d859e6711b6`，Git HEAD `ae1809d75bd750a87da535c5436f622d858312a3`。依据 DESIGN §2.3 的原网格稳定字典序、代表点与固定随机采样，及 §2.1、§11.2 的真实数据供给资源规则。正式技术、数据、整体施工方案、YAML、网络参数及训练/生成规则不变。

**生产优化及数值证明。** 原 `spatial_sample` 对已验证的有效点执行XYZ三次、整数网格三次稳定排序。EC-108 在 `rgformer/data.py` 提取 `_stable_point_order` 和 `_cpu_grid_rank`。保留三次XYZ稳定排序；至少8192个有效CPU点时，计算每轴实际整数网格下界与上界，转为Python整数后计算 span=hi-lo+1。仅当每轴span<=2^63-1且三轴乘积<=2^63时，构造 rank=((gx-lox)*span_y+(gy-loy))*span_z+(gz-loz)。各偏移、乘数、部分积及最终rank均在非负signed int64范围内；最大可能rank为乘积减1。混合进制的唯一性及顺序性保证一个rank稳定排序与三个网格键稳定排序完全等价，而非哈希、截断或近似。保留原XYZ及重复记录源索引顺序。跨度检查发生在整数张量减法之前，不能安全编码就不构造rank；小CPU输入及所有非CPU设备（包括CUDA）走原六次排序，无CUDA额外主机同步、无新依赖。原FP32网格计算、int64范围拒绝、最近中心距离及补偿排序、原EC-95超容量选择、随机补足、设备独立生成器和最终输出均不修改。内部8192阈值及保守跨度限制是资源实现选择，非模型配置或数据容量限制。额外min/max和rank临时数组可能增加部分CPU开销。

**实际性能证据。** 先对比原稳定排序与NumPy lexsort：百万点排序中位数549.276→568.250ms，无稳定收益，未采用。随后实际严格混合进制Torch序号预实验，百万均匀点排序525.382→453.776ms、百万平面点436.076→340.183ms（各三次交替），排序源索引一致。最终直接加载EC-107原data.py与EC-108实际生产模块，测量完整 `spatial_sample` 而非单独排序。CPU两线程，seed=10803构造合成均匀100万点、平面100万点（z=.01）、密集30万点（坐标乘.075）；每103点设置真实重复记录，每137点标为无效并填NaN。正式capacity8192、grid32、采样seed10804。各输入old/new/new/old/old/new六次交替。每次检查实际返回points的FP32 int32位模式、mask、源indices、全局Torch RNG均一致；没有替换距离、采样或其他生产步骤。

| 分布 | 分配点数 | 有效点数 | EC-107中位ms | EC-108中位ms | 耗时降低 |
| --- | ---: | ---: | ---: | ---: | ---: |
| uniform | 1000000 | 992700 | 626.285 | 549.501 | 12.26% |
| planar | 1000000 | 992700 | 546.261 | 500.814 | 8.32% |
| clustered | 300000 | 297810 | 153.669 | 156.388 | -1.77% |

| 分布 | 次序 | 版本 | 完整采样ms |
| --- | ---: | --- | ---: |
| uniform | 1 | old | 1022.297 |
| uniform | 2 | new | 642.736 |
| uniform | 3 | new | 549.501 |
| uniform | 4 | old | 626.285 |
| uniform | 5 | old | 596.434 |
| uniform | 6 | new | 526.529 |
| planar | 1 | old | 528.782 |
| planar | 2 | new | 500.814 |
| planar | 3 | new | 474.231 |
| planar | 4 | old | 547.948 |
| planar | 5 | old | 546.261 |
| planar | 6 | new | 522.740 |
| clustered | 1 | old | 153.669 |
| clustered | 2 | new | 156.388 |
| clustered | 3 | new | 150.596 |
| clustered | 4 | old | 153.495 |
| clustered | 5 | old | 169.186 |
| clustered | 6 | new | 161.166 |

百万点均匀及平面完整采样耗时降低12.26%、8.32%，30万密集分布增加1.77%；密集分布未获益，局部测量存在运行波动。额外rank范围检查与整数数组不能保证任意数据分布都获益。当前只是合成数据CPU局部实测，不是实际工业数据或整网训练性能；未测目标机器线程、worker并发、CPU峰值内存、真实数据等待或CUDA资源。本轮保留同一Torch采样算法，不采用NumPy替代排序或跨设备数据处理。

**功能专项。** 新增 `tests.foundation_data.TestSampling.test_cpu_grid_rank_exact_order_and_overflow_fallback`：实际有符号int64两端的坐标偏移、重复网格、三轴跨度乘积恰好2^63及最大rank、单轴跨度/乘积越界时回退，使用Python任意精度整数参考比较rank及稳定字典序；验证不使用压缩键时与原排序一致。新增 `test_cpu_rank_sampler_preserves_source_indices_and_rng`：8231点、重复、signed zero、相邻FP32值、NaN padding、平面和宽整数网格，四种容量（超容量代表选择、随机补足、全点与padding）比较实际原六次排序与新策略；源索引、mask、FP32位模式及全局RNG精确一致。小输入不得构造rank；含CUDA可用时不使用CPU rank的检查，目前未运行该设备分支。两项实际通过（0.086s）。正式内部阈值保持8192，专项使用patch强制覆盖新旧路径而不改变采样数学。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.foundation_data tests.observation_encoder tests.generation tests.fixed_evaluation tests.training_engine tests.full_workflow
Ran 113 tests in 66.487s
OK (skipped=4)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=154 JSON_F=0.0
```

相关六模块113项（109通过、4跳过、0失败、0错误），新增2项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.generation.TestRealGeneration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'

实际小容量工作流完成2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD154块，无best，JSON F=0。仅证明实际功能链路执行，不代表真实学习或正常EOS；ADD数受墙钟保护影响而非板数上限。宿主spreadsheet runtime启动警告未影响实际unittest退出码，不是项目依赖。目标Windows/CUDA、真实CPU点云分布、多worker主机内存及供数、真实学习/正常EOS和全部历史待验继续保留。后续由真实生产缺陷及实机验收证据驱动，不继续仅为轮次增加而开展细小排序优化。

## EC-107 · 严格XYZ解析及数据供给优化

输入包 `RGFormer_Construction_106_v4.1.106.zip`，SHA256 `82eddfdeb792580c36b831b6ea8bc1827c87d18528fb93dc018ade8132c9d93a`，Git HEAD `1f6ead264811af7f8fb93d40a537142af9630f82`。依据 DESIGN §2.1、§2.3、§11.2 与 DATA_SPEC 的严格XYZ、原始归一化数据、只读索引及实际供数资源规则。正式技术、数据、整体施工方案、YAML、模型和训练/生成规则均保持。

**实际生产优化。** `rgformer/data.py` 的 `_xyz_values` 原逐行调用相同三列ASCII十进制正则，使用生成器构建三值元组，再逐值 `math.isfinite`/绝对值范围判断及 `yield from`。大规模TXT中这些Python对象与迭代开销重复百万次。EC-107 使用 `x,y,z=map(float,match.groups())`，三个有序的 `-max_fp32 <= value <= max_fp32` 判断和三个直接yield，消除原转换/校验生成器与不必要的函数调用。上下界的有序比较同样拒绝NaN和无穷，同时在FP32转换前拒绝超过有限FP32最大值的float64输入（包括转换后可能舍入回有限最大值的值）。保留原regex、二进制逐行读取、LF/CRLF/末行处理、Python float转换语义、异常类型/文字/行号、np.fromiter连续FP32缓冲、原点顺序、重复点和有符号零。不采用宽松批量文本解析、额外缓存、预读整个数据库、在线数据改造或采样变更。原训练、固定评价与独立推理统一调用此reader；正式配置及全部网络代码不改。本轮选用低复杂度的等价标量实现而非引入新解析器依赖。

**实际大点云数据路径对照。** 本地 seed=10701 生成均匀[-1,1]的100万行三列TXT，`%.9g`十进制文本，文件37499824字节（35.76262MiB）。非真实工业点云。初步对比原读取与新等价标量循环各三次，读取中位数2218.254→1554.505ms，全部FP32位模式一致。随后直接加载EC-106原data.py与实际EC-107生产模块，将临时fixture SQLite快照的第0号扫描替换为合成百万点TXT，其它索引/参考保持，实际SnapshotIndex及PlateDataset[0]，capacity8192、grid32、sampling seed10702（内部正常派生），CPU两线程，同一进程old/new/new/old/old/new顺序。每次先独立read_xyz，再实际dataset查索引、读扫描、空间采样、读参考及训练张量转换。原/新均为真实代码路径，不替换采样或参考计算；每次对比完整输入FP32 int32位模式、最终8192有效采样点、掩码、样本身份及所有参考训练张量，均完全一致。

| 次序 | 版本 | TXT读取ms | Dataset读取采样ms | 有效采样点 |
| ---: | --- | ---: | ---: | ---: |
| 1 | old | 2319.343 | 3375.929 | 8192 |
| 2 | new | 1615.774 | 2299.360 | 8192 |
| 3 | new | 1592.616 | 2305.575 | 8192 |
| 4 | old | 2161.865 | 3045.951 | 8192 |
| 5 | old | 2266.098 | 2917.479 | 8192 |
| 6 | new | 1536.796 | 2169.916 | 8192 |

TXT读取中位数 2266.098→1592.616ms，降低29.72%；实际Dataset中位数 3045.951→2299.360ms，降低24.51%。这是合成单样本、CPU局部供数路径实测；同一文件重复读取会受OS文件缓存影响，未测目标实际磁盘冷读、多worker竞争、训练重叠及完整GPU吞吐。临时合成点云、数据库副本和日志不随工程包交付。无需额外依赖或配置。

**功能专项。** 新增 `tests.foundation_data.TestStrictData.test_xyz_scalar_range_and_decimal_conversion`，保留原全部TXT和数据契约专项。新增用17类明确数值字段及4096个seed=10703随机十进制字段组成4113行，验证有符号零、极小下溢、次正规/最小正常值、float32中点、最大正负有限值、科学计数法、前导零、巨大指数零、CRLF及无换行末行的实际FP32位模式；与Python float→NumPy FP32独立参考精确一致。分别在三个字段放入正负相邻越界float64、正负巨大指数溢出和3.5e38，确认在准确末行以原范围错误拒绝；另核对孤立CR、额外列、NaN/Inf字面、NUL及准确行号。初次专项测试构造 `repr(np.float64(...))` 在当前NumPy产生带类型包装的非法字段，已改为Python float repr以测试真实合法十进制越界，不涉及生产代码缺陷；最终严格数据9项实际通过（0.394s）。实际百万点及Dataset路径全值对照亦通过。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，CUDA available=False。

```text
python -m unittest -v tests.foundation_data tests.generation tests.fixed_evaluation tests.inference_exports tests.training_engine tests.full_workflow
Ran 89 tests in 49.377s
OK (skipped=3)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=138 JSON_F=0.0
```

相关六模块89项（86通过、3跳过、0失败、0错误），新增1项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.generation.TestRealGeneration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'

实际小容量工作流完成2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD138块，无best，JSON F=0。只证明实际训练/评价/推理/部署链路执行，不证明真实学习或正常EOS；ADD数受墙钟保护影响并非板数上限。目标Windows/Python3.11、实际大规模数据及多worker供数性能、真实学习、正常EOS、CUDA资源和全部累计待验仍保留于 DEFERRED_VALIDATION.md。后续以真实生产问题或实机验收证据驱动，不以新增轮数代替质量改进。

## EC-106 · 观测空间Attention原查询块独立重算

输入包 `RGFormer_Construction_105_v4.1.105.zip`，SHA256 `6da48ca2e0011b5e75a0898c4da69347e8c8e2028f75c531c1edec4884ce3c2b`，Git HEAD `f65fb5faf89a548f2f19d1c44c198308a8d39673`。依据 DESIGN §3.3、§8.3、§11.2 的全键查询分块、完整可微计算及激活检查点规则。正式技术、数据、整体施工方案、YAML、参数及训练/生成规则不变。

**生产改进。** EC-105 的全局细分分支将全键SpatialAttention作为独立整体checkpoint；其中多个查询块的空间bias/SDPA中间状态仍可在同一次反向重放集中重建。EC-106 在 `rgformer/attention.py` 提取原 `_attend_chunk`，保留 query-key 差、原 FP32 spatial_norm、有效pair mask、FP32 bias MLP、空记忆dummy key、原全键SDPA及无效查询隔离。`attend_projected` 与 `forward` 增加默认False的可选 `checkpoint_chunks`，仅梯度开启且 query_count>query_chunk 时以各原查询块独立 `checkpoint(use_reentrant=False,preserve_rng_state=True)`；显式传入当前Q块、同一完整可微K/V、可微位置块/位置库及原mask。Q/K/V投影、位置隔离和原输出Linear/projection dropout留在重算边界外，前向仍各执行一次，只有Token输出按原轴拼接；不保存学习型边缓存、不引入近似或detach。`rgformer/encoder.py` 仅在原EC-105静态多GC查询块的全局细分分支且Attention有多个查询块时启用，单Attention块仍使用原整Attention checkpoint，其他单GC块/live坐标/无GC分支保持原残差策略，无外层嵌套重算。关闭/no_grad原直接路径不变。Structure/Decoder的调用默认不启用新选项，保持其原策略、固定KV与完整梯度。额外可微投影图持有及checkpoint元数据为本轮内部资源取舍。

**实际正式Fine资源对照。** 直接加载 EC-105 原 attention.py/encoder.py，旧路径使用原整Attention checkpoint（或实际原GRC），新路径使用实际EC-106。正式Fine 1024 Token/96通道/4头，attention chunk128，GRC原GC chunk256及共享EMA。B=1、1007有效点、17 NaN padding，CPU两线程，seed=10601初始化和输入、seed=10602训练随机态，BF16 autocast前向及退出autocast后的真实加权特征诊断损失反向；GRC DropPath=.02，原配置随机层。单Attention/完整GRC各执行old/new/new/old四个独立进程。共同初始化及GRC初始KNN不计入计时，Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss`记录进程累计峰值RSS（KiB）。

| 模块 | 版本 | 前向前峰值 KiB | 前向后峰值 KiB | 前后向总峰值 KiB | 前向ms | 反向ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| attention | old | 270336 | 366740 | 592984 | 1079.733 | 1137.720 |
| attention | new | 270720 | 365492 | 436724 | 1130.182 | 781.138 |
| attention | new | 270976 | 367488 | 435240 | 1000.926 | 837.164 |
| attention | old | 270592 | 368508 | 591300 | 841.289 | 1253.272 |
| grc | old | 278272 | 478816 | 650776 | 2260.845 | 5790.707 |
| grc | new | 277376 | 480376 | 648868 | 2326.642 | 5527.793 |
| grc | new | 277632 | 480116 | 643660 | 2381.719 | 5269.591 |
| grc | old | 277760 | 479232 | 651984 | 1818.313 | 5551.636 |

独立Attention峰值RSS中位数 578.26367→425.76367 MiB，降低 26.37%，绝对减少152.50 MiB；其损失 -0.0002434695343254134、输入梯度L2 4.332885509938933e-05 在四次运行一致。完整GRC峰值中位数 636.11328→631.11719 MiB，降低仅 0.79%，可能属于测量波动；损失 0.00043754043872468174、输入梯度L2 0.001530856708995998 一致。八次实际前后向完成，全部输出及实际参数/输入梯度有限。正式容量只核对这些标量和有限性，不声称所有梯度逐位一致。独立Attention局部内存收益明确，整GRC峰值并未获得同等改善，不能据此承诺整网显存节省。CPU RSS包含运行时、分配器、模型及其它进程内开销，不是实际CUDA峰值。每版仅两次测量，部分GRC运行与小容量专项存在CPU竞争，时间只作参考，不宣称稳定加速。

**功能专项。** 新增 `test_attention_query_checkpoint_matches_whole_attention`：真实B=2、7查询/9键、3/3/1查询块、query_dim8/key_dim6/head_dim3，FP32/BF16、偏置开关、训练或冻结、可微坐标、重合点、NaN padding、第二样本空记忆、真实SDPA及输出dropout。原整Attention与新查询块checkpoint共享相同参数/输入/RNG；检查真实非重入及RNG参数，确认各块读取同一完整可微K/V、Q/K/V投影调用旧2新1（含重放）。CPU输出/损失逐位一致，全部输入/坐标/参数梯度与None状态按同后端容差对照通过，未使用坐标保持无梯度，padding/空记忆梯度为零，冻结时保留输入梯度，前后向RNG一致。专项含CUDA可用时设备分支，目前未执行。新增 `test_attention_query_checkpoint_inactive_paths` 核对单块及no_grad不增加查询块checkpoint；扩展EC-105真实GRC对照观察各Attention查询块及完整键共享，单Attention块保留原整模块checkpoint。四项专项实际通过（8.596s）。保留原直接数学参考、无效边隔离、双记忆及完整自回归梯度等既有测试。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.full_workflow
Ran 214 tests in 75.975s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=140 JSON_F=0.0
```

相关六模块214项（209通过、5跳过、0失败、0错误），新增2项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.geometry_convolution.TestConvolutions.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'

实际小容量工作流完成2次update、4次draw；固定评价K=5均timeout，独立推理timeout、已ADD140块，无best，JSON F=0。仅证明实际功能链路运行，不证明学习或正常EOS，ADD数受墙钟保护影响而非板数上限。宿主 spreadsheet runtime 启动警告未影响实际测试退出码，不是项目依赖。

**边界。** 目标CUDA SDPA自动后端、实际空间bias/QKV图生命周期、分块重放、冻结及整网资源和吞吐仍需真实设备统一测量；整GRC峰值仅0.79%变化，不外推为实际整网收益。正式规范、真实学习/正常EOS、原全部待验保持于 DEFERRED_VALIDATION.md。后续生产整改以真实缺陷或实机证据驱动。

## EC-105 · 观测 GRC 静态多分块 GC 及独立 Attention 重算

输入包 `RGFormer_Construction_104_v4.1.104.zip`，SHA256 `ee2d68ba8e5f448165672ea7de3e0bcab033b0140589c71faea1d2c1b07831b7`，Git HEAD `73121f5da9dc96772f67250e86d176ae3aa75353`。依据 DESIGN §3.2–3.3、§8.3、§11.2 的原几何分块、完整有效Token池化、独立学习和激活检查点规则。正式技术、数据、整体施工方案、YAML、网络参数、损失和生成规则不变。

**生产优化。** EC-101 将原 GRC 整块 checkpoint 细化为三个残差边界，EC-104 进一步为 Stem/Transition 提供原 GC 查询块独立重算。观测 GRC 的局部和全局残差仍可能在同一次反向重放中集中重建多个 GC 和 Attention 的中间状态。EC-105 在 `rgformer/encoder.py` 提取共用 `_checkpoint_static_chunks` 条件，与原GCResidual策略一致：原checkpoint开启、梯度启用、几何存在且源/锚坐标均静态、anchor_count大于message_chunk。GRC中有实际GC的局部或全局分支满足该条件时，直接执行原残差主体，各GC使用EC-104 `_aggregate_chunk` 的独立非重入checkpoint。局部 CA、Geometry EMA、局部gate与残差仍遵循原顺序；全局 Pre-GC、全键Attention、Post-GC、global gate与残差仍遵循原顺序，全键Attention整体单独checkpoint，避免与前后GC集中重放。FFN保留原checkpoint。每个实际GC保留原一次可微源投影及各尺度动态权重首层源投影，所有原查询块显式接收同一live投影并计算完整邻域/全部尺度；仅拼接Token结果。无需重复源投影或detach。

`rgformer/geometry_ema.py` 为观测GRC调用增加可选 `checkpoint_chunks=False`，原共享组一次向量化GC及独立组各自GC都可消费EC-104路径。原组内点变换、完整有效Token池化、FP32 softmax/加权归约/组门、融合及输出投影不分割、不改变公式。CGC调用默认不启用此选项，保持原接口和现行StructureLayer策略。无外层整局部/整全局checkpoint嵌套上述细分支。单块、live坐标、无GC的局部或全局分支保留EC-101原残差级checkpoint；关闭/no_grad直接执行原数学。保留完整源、全部学习参数、mask/邻域、几何缓存、残差及随机调用顺序。没有新增参数、配置、数据规则、近似Attention或历史截断。源投影、完整Token小型图及更多checkpoint元数据持有和调度增加一定成本。检查点粒度为实际资源问题选择的内部实现，不保证所有规模都获益。

**实际正式 Fine 单 GRC CPU 资源对照。** 直接加载EC-104原 `encoder.py` 的GRCBlock，旧路径原局部/全局/FFN残差checkpoint；EC-105使用实际新策略。共用EC-104查询块GC计算（本轮convolution.py未改）；GeometryEMA默认关闭新分块选项时执行原行为。正式config.yaml Fine 1024 Token/96通道、16/32/64邻域、原geometry chunk256及attention chunk128、原共享EMA，B=1、1007有效点及17非有限padding。CPU两线程，seed=10501初始化和输入、seed=10502训练随机态，DropPath=.02，原配置Dropout，BF16 autocast前向、退出autocast后实际加权特征诊断目标反向（非新增正式损失）。相同静态邻域缓存688128个FP32值，初始KNN在计时前完成。old/new/new/old各版两个独立进程；Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 记录进程累计峰值RSS（KiB）。

| 版本 | 前向前峰值 KiB | 前向后峰值 KiB | 前后向总峰值 KiB | 前向ms | 反向ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| old | 277376 | 477204 | 1030460 | 2219.720 | 4796.234 |
| new | 276992 | 479756 | 658608 | 2121.349 | 5099.229 |
| new | 278272 | 479416 | 652176 | 2098.087 | 5708.599 |
| old | 277248 | 480588 | 1041568 | 1816.002 | 5235.784 |

峰值RSS中位数 1011.73242→640.03125 MiB，相对降低 36.74%，绝对减少 371.70 MiB。四次真实前后向均完成，诊断损失均 -0.0004591656324919313，输入梯度L2均 0.0015308294678106904，所有输出及实际输入/参数梯度有限。正式容量只比较这些标量及有限性，不宣称全部梯度逐位一致。反向时间中位数约 5016.009→5403.914ms，部分资源运行与小容量专项有CPU竞争，四次局部计时非稳定吞吐基准，不能宣称完整训练的加速或减速比例。RSS包含CPU运行时、模型、分配器等实际进程占用，不等于激活字节数、目标显存或完整训练峰值。当前资源证据支持降低集中重算压力，目标整网实际时间/空间取舍仍待测。

**功能专项。** 新增 `test_grc_static_chunk_replay_matches_residual_checkpoints`：真实GRC，B=2、11点，4/4/3查询块、共享/独立EMA、训练/冻结权重、局部无GC或全局无GC的配置、重复坐标、NaN padding、可选未加权均值、训练Dropout/DropPath/SDPA dropout。CPU FP32/BF16比较原残差级策略与实际新分块策略，观察所有实际GC的查询块checkpoint、独立Attention边界及回退残差边界，原non-reentrant/preserve_rng_state=True；各GC源投影调用次数含重放旧2新1，共用live源和尺度点投影不复制不detach。CPU输出与诊断损失精确一致，所有输入/参数梯度按原同后端容差比较通过，padding输入梯度为零、冻结输入梯度非零而冻结参数无梯度；前后向CPU RNG一致。含CUDA可用时设备分支，当前未执行。新增 `test_grc_chunk_checkpoint_single_chunk_and_live_geometry_fallback`：单块或live坐标保留原局部/全局/FFN三个残差checkpoint、真实输入及可微坐标反向，静态多块no_grad不调用任何checkpoint，直接值一致。原EC-101整块/残差专项固定原残差策略，保留原回归意义；初次三项合计11.131s全部通过，随后完善静态多块no_grad场景并纳入最终回归。保留所有旧GC/CGC数值、组共享、连续结构几何、完整自回归和实际训练部署专项。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.full_workflow
Ran 212 tests in 78.385s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=153 JSON_F=0.0
```

相关六模块212项（207通过、5跳过、0失败、0错误），新增2项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.geometry_convolution.TestConvolutions.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'

真实小容量工作流2次update、4次draw、固定评价K=5均timeout，独立推理timeout、已ADD153块、无best、JSON F=0。仅证明实际训练/评价/推理/部署链路执行，不代表正常EOS或真实学习；ADD数受墙钟保护影响，不是板数上限。宿主 spreadsheet runtime 启动警告未影响实际测试退出码，不是项目依赖。

**边界及待验。** 目标CUDA GRC各阶段实际查询块、共享/独立EMA及独立Attention重放、完整梯度和随机态、源投影及小型图生命周期、allocator峰值与训练吞吐待统一实测。局部36.74% CPU RSS节省非目标显存保证；原冻结、单块/可微/无GC配置与checkpoint-off的资源取舍仍需真实数据验证。正式规范和全部历史待验保持。真实学习、正常EOS及目标资源为后续核心验收，之后生产EC应由具体缺陷或实机证据驱动，不虚增施工轮次。

## EC-104 · Stem/Transition 静态多分块 GCResidual 激活重算

输入包 `RGFormer_Construction_103_v4.1.103.zip`，SHA256 `3c440a6bbb16a217ef4e343380cb7df63a1ead211449a694087abbb71b0f3327`，Git HEAD `ab4cc04f68b9cd6bd5a99b4eea0789feb20dc49e`。依据 DESIGN §3.2–3.3、§8.3、§11.2 的原消息分块、独立学习、完整梯度及检查点资源规则。正式技术、数据、整体施工方案、YAML、网络参数、损失和生成规则不变。

**实际生产优化。** 原 Stem 和 EncoderStage 的 GCResidual 使用 `_run` 包住整个残差单元，尽管 GC 前向按查询锚点分块，整残差 checkpoint 的反向重放仍可能集中重建多块边消息、权重及归约激活，且重放源点瓶颈与各尺度动态首层源投影。EC-104 在 `rgformer/convolution.py` 提取原每块全部尺度/消息/聚合/输出投影的共用 `_aggregate_chunk`，保留原逐块计算顺序、mask、统计、源身份、FP32 归一化、EPS、补偿归约、动态学习参数、多尺度门及可选未加权均值。`GeometryConvolution.forward` 保留原一次 `prepare`、源点投影、真实锚点中心投影及各尺度 `project_points`；可选 `checkpoint_chunks` 在梯度启用时把每个原查询块独立置于 `checkpoint(use_reentrant=False,preserve_rng_state=True)`，显式输入 live v、center_v、projected、geometry、prepared、start/end/maxK。各块仍读取完整原邻域前缀，执行全部尺度并输出 Token；仅沿原轴拼接输出，无近似、稀疏替代、历史截断或 detach。共享源投影及其可微计算图在重算边界之外保持，不重建源投影，不复制学习型投影给每个查询块。原静态几何缓存规则保持，无新增学习型边缓存。

`rgformer/encoder.py` 将原 GCResidual 内容整理为 `_residual`，`Stem` 的 first/rest 和 `EncoderStage` 跨集合 transition/rest 显式传入原 `use_checkpoint`。仅当原 checkpoint 开启、梯度启用、静态源及锚坐标、anchor_count 大于 message_chunk 时启用独立分块重算；单块或可微坐标沿用原整残差 checkpoint。关闭 checkpoint 或 no_grad 采用原直接计算。冻结权重仍支持输入梯度。GRC 的原残差级策略、CGC/Structure/Decoder 的现行检查点策略、参数结构及配置保持。检查点粒度为内部资源实现选择；源投影图常驻、多个检查点元数据和调度可能产生额外成本，不将局部收益视为整网普适收益。

**实际正式 Stem 首层 CPU 资源对照。** 直接从 EC-103 原 convolution.py、encoder.py 加载实际 GCResidual 与 GC 实现，旧路径采用原整残差 checkpoint，新路径执行实际 EC-104 静态多分块逻辑。正式 config.yaml 的8192输入点、1024锚点、输入通道32/输出64、邻域16/32/64、原 query chunk=256；B=1，8175有效输入点与17个NaN padding，真实空间采样及 KNN。相同模型初始化/输入 seed=10401、采样 seed=10402、训练随机态 seed=10403，CPU两线程、BF16 autocast 前向，退出 autocast 后对实际加权特征诊断目标反向（不是新增正式损失）。原/新各两个独立进程，old/new/new/old 顺序。共同采样、KNN 及输入构造在计时前完成；以 Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 记录累计进程峰值 RSS（KiB）。

| 版本 | 前向前峰值 KiB | 前向后峰值 KiB | 前后向总峰值 KiB | 前向ms | 反向ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| old | 296256 | 372004 | 523428 | 911.978 | 847.702 |
| new | 296228 | 373052 | 426972 | 838.705 | 859.189 |
| new | 296360 | 373912 | 427596 | 864.181 | 872.100 |
| old | 296148 | 371812 | 522672 | 878.708 | 813.249 |

峰值RSS中位数 510.79102→417.26953 MiB，相对减少 18.31%，绝对减少 93.52 MiB。四次实际前后向均完成，诊断损失均 -0.0020038438960909843，输入梯度 L2 范数均 0.001049469574354589，输出及输入和现有参数梯度全部有限。正式容量仅对照这些实际标量，不宣称全部梯度逐位一致；小容量专项另核对全部梯度。RSS包含运行时、CPU分配器、模型及其它进程内占用；不是实际CUDA峰值或激活字节数，不是整Stem/整网训练。两次独立进程/版的计时仅参考，不能保证加速。

**功能专项。** 新增 `test_gc_residual_chunk_checkpoint_matches_whole_residual`：实际GCResidual，B=2、11源点、同集合或7跨集合锚点、3/尾部分块、三尺度2/5/7，真实重复坐标的源身份、padding NaN、训练Dropout、可选未加权均值，CPU FP32/BF16、训练权重或冻结权重。对比现行等价数学整残差 checkpoint 与实际新分块路径；观察真实独立块及其非重入/RNG参数，确认各块显式传入同一 live 源投影、各尺度点投影对象，源 Linear 前向执行次数旧2新1（含重放）。输出、诊断损失、全部输入/参数梯度按同后端容差（CPU输出精确）对照通过，padding 输入梯度为零，冻结输入梯度非零，冻结参数无梯度；前后向RNG一致。包含CUDA可用时设备分支，目前未执行。新增 `test_gc_residual_checkpoint_fallback_and_no_grad`：真实单块及可微坐标多块保持整残差checkpoint，实际反向至输入/可微坐标；no_grad不调用checkpoint且直接值一致。两项实际通过（2.095s）。原 GC/CGC 数值与梯度、组共享、GRC、跨层几何及完整自回归训练专项均保留。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.full_workflow
Ran 210 tests in 70.753s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=127 JSON_F=0.0
```

相关六模块210项（205通过、5跳过、0失败、0错误），新增2项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.geometry_convolution.TestConvolutions.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'

真实小容量工作流2次update、4次draw、固定评价K=5均timeout，独立推理timeout、已ADD127块、无best、JSON F=0。证明实际训练/评价/推理/部署链路执行，不证明真实学习或正常EOS；ADD数由墙钟保护影响并非板数上限。宿主 spreadsheet runtime 启动警告未影响 unittest 退出码，不是项目依赖。

**待验边界。** 目标CUDA分块checkpoint重放、可微源投影及其共享反向图的实际生命周期、BF16舍入、冻结/可微回退、CUDA peak allocated/reserved、各Transition及完整真实样本吞吐尚待统一实测。保留的源投影图及新checkpoint调度存在额外成本，局部18.31% CPU RSS节省不是整网显存保证。原正式规范、真实学习/正常EOS及全部历史待验保留在 DEFERRED_VALIDATION.md；后续施工以明确生产问题及实机证据驱动。

## EC-103 · Decoder 共享历史关系独立激活检查点

输入包 `RGFormer_Construction_102_v4.1.102.zip`，SHA256 `5293fb183c210a3aaf9e7bdf5e546f391c512890ec47f941031f96da64bf2b62`，Git HEAD `76e28145a42e124c83d32f04f6af4fa94aef172c`。依据 DESIGN §4.2、§4.4、§8.3、§11.2 的历史关系、完整增量前缀、全可微计算及检查点资源规则。正式技术、数据、整体施工方案、YAML、网络参数、损失及训练/生成规则保持不变。

**实际生产问题与整改。** 原 Decoder.forward 在每个非BOS位置追加真实中心/法向历史，执行原 FP32 `history_relations`，再进入各学习层的 checkpoint。关系函数的可微 dot/norm/abs 状态在层checkpoint之外保存，随完整前缀长度累积。EC-103 只修改 `rgformer/decoder.py` 中这一调用：关系启用、原 `use_checkpoint` 为真、梯度启用且中心或法向需要梯度时，使用 `checkpoint(history_relations, centers, normals, use_reentrant=False, preserve_rng_state=True)`；否则保持原直接路径。显式传入两份完整历史，仍在各学习层外构造共享七维关系一次；反向需要时独立重算其内部张量。保留原补偿 FP32 点积、范数VJP、绝对值、几何方向、关系顺序、BOS专用偏置及各层独立关系MLP。原可微历史、真实预测板、双记忆、函数式K/V追加、因果卷积缓存及完整自回归梯度均不detach；不做截断、近似或原位写入。BOS、关系禁用、不可微历史、checkpoint-off/no_grad及正式推理保持原行为，不新增阈值、容量限制或配置项。关系输出和历史前缀仍须保留，各层历史K/V亦不变；不是消除所有二次增长的历史资源。该优化为现有激活重算模式内的内存/时间取舍，短序列额外 checkpoint 元数据及调度可能无净内存收益。

**实际长前缀子图资源证据。** CPU两线程，seed=10301，按原 `parameterize_plate` 从真实FP32 raw 构造32/128/512/1024块板，以其中心及法向为可微叶张量，按真实前缀函数式cat逐步追加，对原生产 `history_relations` 直接计算及独立非重入checkpoint进行实际对照。这里两条路径使用完全相同的函数（EC-103未改该函数），只改变生产调用的重算边界；使用所有关系输出的平方均值诊断目标并执行中心/法向反向，不是新增正式损失。`saved_tensors_hooks` 仅记录关系前向保存调用逻辑字节（numel×element_size；可能重复存储，不含后续诊断损失），不是唯一存储或实际峰值。四种规模原/新损失和两类完整输入梯度精确一致。

| 前缀步数 | 保存调用原→新 | 原逻辑字节 | 新逻辑字节 | 前向ms原→新 | 反向ms原→新 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 288→96 | 64416 | 12672 | 13.628→765.969 | 9.320→29.158 |
| 128 | 1152→384 | 1007232 | 198144 | 73.732→86.566 | 41.159→117.657 |
| 512 | 4608→1536 | 16022016 | 3151872 | 378.221→376.902 | 201.119→564.645 |
| 1024 | 9216→3072 | 64025600 | 12595200 | 966.019→966.085 | 472.637→1387.073 |

1024步逻辑字节64025600→12595200，减少80.33%；其它测试规模比例一致。32步的首次checkpoint运行包含运行时冷启动，计时仅用于展示重算取舍而非稳定性能基准。

另使用 seed=10302、2048步完整前缀，同一生产函数及真实前后向，在两个版本各两个独立进程（old/new/new/old）实际测量 Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss`。两种模式均提前初始化checkpoint运行时；前向RSS含诊断目标。前后向不包含整个网络、关系MLP/Attention或真实整网训练；部分运行与小容量专项同时执行，耗时受CPU竞争影响。

| 版本 | 前向前峰值 KiB | 前向后峰值 KiB | 前后向总峰值 KiB | 前向ms | 反向ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| old | 329856 | 743808 | 816000 | 2380.097 | 1039.683 |
| new | 330624 | 535808 | 608512 | 2995.180 | 3313.748 |
| new | 330368 | 535680 | 608384 | 2901.557 | 3551.045 |
| old | 330240 | 743552 | 815744 | 2590.666 | 1266.013 |

峰值RSS中位数 796.75000→594.18750 MiB，降低 25.42%，减少 202.56 MiB。四次诊断损失均 2.326948404312134，中心/法向梯度L2均 [0.06560830771923065, 0.04322420433163643]，所有实际输入梯度有限。反向时间中位数约 1152.848→3432.397ms，有明确额外重算成本；不是完整训练变慢倍数。RSS包含运行时、分配器和其它进程内状态，不等于GPU峰值；2048步是实际关系子图扩展负载而非2048板整网学习。实际整网及目标CUDA净收益未知。

**功能专项。** 新增 `test_shared_history_relation_checkpoint_full_sequence`：真实 RGFormer 小容量七步完整自回归（B=2），各层与编码原checkpoint均开启，仅通过实际调用边界直接/重算历史关系比较旧行为与新行为。FP32/BF16、冻结Decoder或训练Decoder、真实早期预测反馈、两记忆、Dropout/RNG及完整上游。观察每个非BOS位置只构造一次共享关系和新路径反向各一次重放，输入为真实FP32可微中心/法向前缀；核对每步原始几何/EOS、最终中心/法向历史、仅末步损失对早期raw、双记忆/结构参考、首个历史前缀及所有参数的梯度/None，CPU两精度及冻结场景精确一致，前后向CPU RNG一致。CUDA可用时包含设备分支，目前未执行。新增 `test_shared_history_relation_checkpoint_skip_paths`：真实不可微历史仍训练学习层但不重算关系、禁用关系时真实可微板也不构造关系、no_grad不建立checkpoint；BOS原语义保持。两项实际通过（9.210s）。保留原近抵消历史法向投影、真实关系偏置VJP、D4历史编码、因果卷积、固定KV及完整跨步梯度专项。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.incremental_decoder tests.set_supervision tests.training_engine tests.generation tests.fixed_evaluation tests.full_workflow
Ran 116 tests in 51.763s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=154 JSON_F=0.0
```

相关六模块116项（111通过、5跳过、0失败、0错误），含新增2项专项。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.generation.TestRealGeneration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'

小容量真实工作流2次update、4次draw、固定评价K=5均timeout，独立推理timeout、已ADD154块、无best、JSON F=0。只表示实际链路执行，不证明正常EOS或真实学习，ADD数受墙钟保护影响并非板数上限。宿主 spreadsheet runtime 启动警告未影响实际unittest退出码，不是项目依赖。

**边界。** 本轮无新增模型算法；保留所有正式数学、参数、精度及既有优化。目标CUDA实际重算开销、共享关系图生命周期、FP32补偿/舍入、完整长序列梯度及真实默认容量训练资源/吞吐须统一实测。检查点开启时以内存优先，短序列可能得不偿失；不能把局部80.33%逻辑字节或25.42%RSS下降视作整网显存节省，或声称推理/训练加速。真实数据学习、正常EOS及全部历史待验继续保留在 DEFERRED_VALIDATION.md。后续EC以明确生产问题及实机验收证据驱动。

## EC-102 · 结构层可微几何独立检查点及残差级重算

输入包 `RGFormer_Construction_101_v4.1.101.zip`，SHA256 `d3a9a22ba912b3a087779574d25355835b7ecec5a3007e47c078ee01cf84fc75`，Git HEAD `25dd4a74bd02a93fe761e86bbb92272e093d08ad`。依据 DESIGN §3.5、§8.3、§11.2 的结构层连续参考、独立残差、完整梯度及检查点资源规则。正式技术、数据、整体施工方案、YAML、网络参数、损失和生成规则均保持。

**实际生产优化。** 原 StructureEncoder 对每个 StructureLayer 执行整层 non-reentrant checkpoint。EC-99 的层局部连续几何复用可节省相同 U 的重复构造，但整层重算仍可能集中持有多个独立残差的中间状态。可微 U 不能直接沿用 EC-101 观测静态几何的处理方式；将原 lazy 可变几何 cache 跨 checkpoint 边界使用会引入重放依赖。EC-102 在 `rgformer/neighborhood.py` 增加私有 `_PreparedContinuousGeometry` NamedTuple 和 `_prepare_continuous_checkpoint_geometry`，预算内由独立 checkpoint 按原查询分块、尺度和同一 live U 构造原 FP32 eta、固定平方距离核；原可变 cache 在构造结束后释放，返回只读约定的不可变容器，内部仍是真实可微张量。不同 residual checkpoint 显式接收同一几何容器而不写入或清空它，几何构造需要反向重放时新建对象。无新的学习特征或权重缓存；不进行 detach、历史截断或跨层共享。意外不同分区/尺度走原 live 流式路径。

`rgformer/structure.py` 把原数学顺序组织为 `_local_residual`（CGC/CA/EMA/门/残差）、`_cross_residual`（观测读）、`_self_residual`（前后 CGC/自注意力/门/残差）、`_ffn_and_reference`（FFN 残差及 FP32 参考更新）。`StructureEncoder` 将现有 use_checkpoint 传入层；梯度启用且原 `_reuse_continuous_geometry` 与原262144元素预算均满足时，先独立 checkpoint 几何，再 checkpoint 已启用的原分支，均 `use_reentrant=False,preserve_rng_state=True`。同层真实 geometry bank 及 U 显式传递；跨分支梯度继续汇合至真实参考及上游，前后向随机状态遵循原顺序。超预算或没有多个几何消费者时保留整层 checkpoint（原流式或原按需几何逻辑）；关闭 checkpoint 或 no_grad 走同一原数学的整层直接路径。无新的配置项、容量上限或数学规则。几何预算只约束可见数组，额外 residual 输入、几何张量和 checkpoint 元数据可能增加其它持有开销。保持 EC-101 观测 GRC、Decoder 等其余模块不变。

**实际默认容量 CPU 资源对照。** 从 EC-101 原 `structure.py` 加载 StructureLayer，使用原外部整层 checkpoint；EC-102 真实生产层采用 `use_checkpoint=True`。正式 config.yaml 的64结构Token、512观测Token、256通道，B=1，495有效观测位置及17个NaN padding；原 geometry_message_chunk 和 attention_query_chunk、原共享EMA、Dropout与门。CPU两线程，seed=10201 初始化和输入，seed=10202 训练随机态，BF16 autocast 前向、退出 autocast 后实际加权特征损失+0.1坐标平方诊断目标反向（仅用于局部资源诊断，不是新正式损失）。每次独立进程，old/new/new/old 顺序；实际执行全部层内学习计算及四类输入、参数梯度。Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 记录整个进程累计峰值RSS（KiB）。

| 版本 | 前向前峰值 KiB | 前向后峰值 KiB | 前后向总峰值 KiB | 前向ms | 反向ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| old | 277888 | 374228 | 543000 | 1144.765 | 906.411 |
| new | 278016 | 374792 | 500744 | 1003.037 | 786.444 |
| new | 277888 | 376496 | 497704 | 855.448 | 841.018 |
| old | 277760 | 378168 | 544776 | 784.273 | 851.186 |

峰值RSS中位数 531.14062→487.52344 MiB，相对减少 8.21%，绝对减少 43.62 MiB。四次损失均0.02944275364279747，z/U/观测特征/观测坐标四组输入梯度L2均为 [0.0038719954900443554, 0.007747896481305361, 2.9142645416868618e-06, 6.603120255022077e-07]，所有输出和实际梯度有限。仅这些正式单层标量比较不证明全部梯度逐位一致。小容量全梯度对照另见专项。RSS包括运行时、CPU allocator、模型和其它进程内实际占用，不是单独激活字节数、目标CUDA显存或整网训练。两进程/版不是稳定吞吐基准，计时有波动，实际分支调度/几何持有的代价及收益须目标设备验证。默认几何数组按原预算规则为73728 FP32值，不修改预算。

**功能专项。** 新增 `test_structure_residual_checkpoint_matches_whole_layer`：同一真实层及参数比较原整层 checkpoint 组织和新生产分支组织，CPU FP32/BF16、共享/独立 EMA、冻结但输入可微、含空观测和非有限padding、B=2、5个连续参考含重合点、2/2/1分块、实际 Dropout/SDPA dropout，检查真实分支checkpoint边界、原非重入/RNG参数、各消费者共用同一不可变几何对象、各尺度真实 FP32 可微张量；比较输出、目标、全部参数及四类输入梯度（同后端容差，允许共享图梯度合并次序差异）和前后向 RNG，验证冻结参数无梯度、输入仍有梯度、观测padding梯度零及参考更新权重非零梯度。含CUDA可用时设备分支，目前CPU执行。新增 `test_structure_checkpoint_budget_fallback_and_no_grad`：强制超预算，确认仅整层 checkpoint 并真实反向至 learned U；no_grad 禁止调用checkpoint且输出一致。两项实际通过（5.227s）。保留 EC-99 原多层、共享几何梯度及 cache 预算/重放专项和旧数值/真实整网回归。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.dual_memory tests.geometry_convolution tests.incremental_decoder tests.set_supervision tests.training_engine tests.full_workflow
Ran 207 tests in 62.658s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=134 JSON_F=0.0
```

相关六模块207项（202通过、5跳过、0失败、0错误），新增专项计入总数。未重跑全量 test_core。实际跳过项：
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.geometry_convolution.TestConvolutions.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'

真实小容量工作流2次update、4次draw、固定评价K=5均timeout，独立推理timeout、已ADD134块、无best、JSON F=0。仅证明实际链路执行，不代表正常EOS或真实学习，ADD数受墙钟保护影响并非生成上限。宿主 spreadsheet runtime 启动警告未影响 unittest 退出码，不是项目依赖。

**待验边界。** 目标CUDA实际几何checkpoint的生命周期、共享可微图的数值/梯度（含EC-99极端范围）、allocator峰值、重算时间/调度、冻结与大容量流式回退、真实整网性能和学习质量仍须统一实测。现行预算及残差边界为工程实现选择，不承诺任意配置或GPU获得8.21%固定节省或加速。原累计待验和正式规范保留。见 DEFERRED_VALIDATION.md。

## EC-101 · 观测编码 GRC 残差级激活检查点

输入包 `RGFormer_Construction_100_v4.1.100.zip`，SHA256 `978b3d7d456879f9c64b729f5b71eab5f9664099f3ce316aa4a886997da4bebf`，Git HEAD `e94111c1053f1483b4aea0623d314aa99aaac91d`。依据 DESIGN §3.3、§8.3、§11.2 的 GRC 三分支残差、可微非重入checkpoint及实际资源规则。正式技术、数据、整体施工方案、YAML、模型架构、参数结构、损失及训练/生成规则保持。

**实际问题及生产优化。** 原 `EncoderStage` 调用 `_run(block,...,enabled=use_checkpoint)` 将 GRCBlock 整体置于非重入 checkpoint 中。反向请求早期保存张量时，整块重算需逐次执行局部 GC/CA/EMA、Attention 前后 GC、全键 Attention、FFN，可能集中重新持有多个分支的中间状态。EC-101 在 `rgformer/encoder.py` 将原三段逐语句等价整理为 `_local_residual`、`_global_residual`、`_ffn_residual`；外层 `forward` 先执行原 padding 隔离，再按原分支顺序分别调用 `_run`。`EncoderStage` 显式传递原 `use_checkpoint` 到真实 GRCBlock，不再套外层整块检查点。各启用分支采用原 `checkpoint(use_reentrant=False,preserve_rng_state=True)`，输入为完整可微 residual、原 mask/xyz/Neighborhood 和 chunk，闭包不捕获后续变化状态。关闭局部/全局分支不构造其检查点；关闭 checkpoint 或 no_grad 时沿相同顺序直接执行。保留全部 learned parameters、独立 GC、Geometry EMA、Attention、门控、Dropout/DropPath 的原调用顺序，原静态缓存只属于当前编码，可用于重放；冻结权重仍传播上游梯度。无新增 detach、近似注意力、数据筛选、历史截断、容量限制或训练配置项。Stem 和 Transition 的 GCResidual、观测融合、结构记忆及 Decoder 仍使用原检查点。分支边界需额外保存小型 residual 输入与 checkpoint/RNG 元数据，不保证更快。

**实际默认容量 CPU 资源对照。** 对 EC-100 原 `encoder.py` 中的真实 GRCBlock 使用原外层整块 checkpoint，对 EC-101 实际 GRCBlock 使用 `use_checkpoint=True`。正式 config.yaml 的 Fine 1024 Token、96通道、16/32/64 邻域及原 compute 分块，B=1，1007有效点、17非有限padding。相同 CPU 两线程、seed=10101 初始化与输入、seed=10102 训练态随机源，DropPath=.02、原配置 Dropout，BF16 autocast，仅前向位于 autocast，实际加权特征损失及全参数/输入反向。每次独立进程，按 old/new/new/old 顺序执行四次；KNN 初始构造在计时前完成，两版静态缓存一致，688128个FP32元素。使用 Linux `resource.getrusage(RUSAGE_SELF).ru_maxrss` 测量进程累计峰值 RSS（KiB），不使用 autograd 保存字节数代替实际内存。表中前向与反向墙钟不含共同初始 KNN；部分运行与小容量专项有 CPU 竞争，计时仅作参考，不宣称速度收益。

| 版本 | 前向前峰值 KiB | 前向后峰值 KiB | 前后向总峰值 KiB | 前向ms | 反向ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| old | 277760 | 481144 | 1413196 | 1901.209 | 5371.819 |
| new | 277888 | 476116 | 1042468 | 2367.415 | 7262.937 |
| new | 278144 | 475816 | 1034868 | 2197.025 | 5650.468 |
| old | 277504 | 480300 | 1414676 | 1914.820 | 6618.067 |

两版峰值中位数分别 1380.79688 MiB、1014.32422 MiB，相对降低 26.54%，约减少 366.47 MiB。四次均实际完成前后向，全部输出/输入及存在的参数梯度有限；相同加权特征损失 -0.0006796109373681247，输入梯度L2 0.0015308659058064222。该正式单块对照只比较这些标量与有限性，不据此声称正式单块全部梯度逐位一致。RSS包含运行时、模型、CPU分配器及其他实际进程占用，不等于激活字节数、目标GPU显存或全网训练。前后向耗时存在分支检查点调度成本、环境波动；无加速承诺。

**功能专项。** 新增 `test_grc_residual_checkpoints_match_whole_block`，真实 GRC 同参数同输入使用新等价分支实现的整块checkpoint参考与生产残差级checkpoint，对 FP32/BF16 两精度、全分支/只全局/只局部/仅FFN、冻结但输入可微、含NaN padding 的 B=2 非整除分块执行真实前后向。观察真实 checkpoint 调用的分支、non-reentrant 和 RNG 保留参数，核对所有特征、损失、输入梯度、参数梯度/None及前后向随机状态；当前 CPU 全部逐位一致，冻结输入梯度非零且冻结参数无梯度。CUDA 可用时包含设备分支及同后端容差，未在当前环境执行。新增 `test_grc_checkpoint_no_grad_does_not_replay` 验证显式 use_checkpoint=True 但 no_grad 不调用 checkpoint 且与直接路径相同。两项专项实际通过，4.082s。保留原真实 Stem/Encoder checkpoint、静态消息缓存、各级参数梯度、冻结/解冻、完整自回归训练和部署测试。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.training_engine tests.full_workflow
Ran 129 tests in 65.114s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=140 JSON_F=0.0
```

相关六模块129项（124通过、5跳过、0失败、0错误），新增专项计入总数。未重跑全量 test_core。跳过项：
- test_cuda_bf16 (tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'

真实小容量完整链路2次update、4次draw、固定评价K=5均timeout，独立推理timeout、已ADD140块，无best，JSON F=0。功能链路实际执行，不代表真实学习与正常EOS验收；ADD数受墙钟保护影响，不是生成上限。宿主 spreadsheet runtime 启动警告未影响 unittest 退出码，不是项目依赖。

**待验边界。** 目标CUDA实际峰值allocated/reserved、checkpoint重算时延、kernel调度、非确定性/精度、冻结解冻及静态缓存生命周期，须在真实默认容量整网对照验证。当前CPU真实局部资源降低，不等于目标显存固定降低26.54%。额外调度开销需结合目标资源实测权衡。原正式配置和全部累计待验保留。核心代码已接通，后续应由明确生产缺陷和真实学习/正常EOS/目标设备证据驱动。见 DEFERRED_VALIDATION.md。

## EC-100 · 观测编码同集合静态消息几何有界复用

输入包 `RGFormer_Construction_99_v4.1.99.zip`，SHA256 `8920dad320957469977121a32fab57baa1c7834ca2f9bd1feeab711dd1d3c058`，Git HEAD `30e4b037e55cdd22cc33945202014b60ab5a666d`。依据 DESIGN §3.2 的同源点/锚点原始几何按需复用、尺度独立学习及分块规则、§3.3 和 §11.2。正式技术、数据、整体施工方案、YAML、模型架构及监督规则不变。

**实际问题与生产整改。** 原同集合 Neighborhood 已共享最大K邻域、全局半径、有效mask、局部RMS和统计量，但各 GC 仍在相同查询块内重建相同相对坐标/物理距离，并对各尺度重复构造 eta 与固定径向核 exp(-0.5*eta[...,3].square())。EC-100 在 `rgformer/neighborhood.py` 新增有界 `iter_message_geometry`，每块未命中尺度共用原最大K raw_edges；按原准备尺度对象的 mask/RMS 生成描述与径向因子，保留恢复物理距离、无效边零描述和原FP32计算。只有 encoder `_same_geometry` 创建的当前静态同集合对象显式启用缓存，原跨集合、普通独立对象、可微坐标及不匹配 inference mode 使用流式重算。缓存以实际由该对象拥有的 ScaleGeometry 身份、start/end 和截断原始最大K 为键，避免不同半径、统计模式、K或分块的错误复用。`GeometryConvolution` 使用相同源索引前缀并消费 eta/radial；独立 kernel/position/dynamic MLP、源投影、权重、EPS归一化、多尺度门、可选未加权均值及全部参数/特征梯度不改。保留全部既有数值补偿和非有限处理。缓存只属于一次编码的不可变静态邻域，可被checkpoint保持至反向结束；不在模块/全局持久化，不跨样本。每对象缓存数值元素预算1048576（4MiB FP32逻辑数组）是本次工程内部选择；预算不容纳的块/尺度沿用流式计算，部分命中仍合法。多个对象、原特征反向状态及临时分配另计，不是总显存上限或容量限制。EC-99可微连续结构几何复用路径不变。

**实际默认容量局部对照。** CPU两线程，seed=10001，按正式 config.yaml 的 Fine 配置（1024 Token、96通道、16/32/64邻域，geometry chunk=256、attention chunk=128）构造两个独立真实 GRCBlock，eval/inference_mode，1007有效点及17个非有限padding，依次运行相同几何对象上的两块。以生产 `cache_static_messages=False/True` 隔离复用（不宣称是整版训练计时）；首次静态prepare计入，初始共同KNN不计时。实际 hook 计数：

| 项目 | 不复用 | EC-100 |
| --- | ---: | ---: |
| raw_edges（含prepare） | 36 | 8 |
| observation_descriptor | 96 | 12 |
| 固定径向核 | 96 | 12 |
| 缓存数组元素 | 0 | 688128 |
| 缓存条目 | 0 | 12 |
| 两块前向时间中位数 ms | 2632.896 | 2311.998 |

输出完全一致。三组交替计时原始值（ms）：不复用 [2468.731,2669.057,2632.896]；复用 [2311.998,2259.675,2552.157]。96→12 的实际 descriptor 调用对应87.5%减少，固定径向核为一一对应生产公式的计算次数；缓存为688128×4B=2.625MiB。CPU局部耗时减少约12.2%，不是完整训练或目标 CUDA 性能证据，不承诺净显存降低。缓存饱和可能增加局部重算，单消费者可能不获益。

**原生产实现独立比较。** 从EC-99原始neighborhood.py、convolution.py、encoder.py加载实际生产类和编排，对相同小容量 Stem/Encoder 严格加载同一状态，使用相同B=2的20点样本（20/3有效点、重复记录和非有限padding）、相同参数、固定seed=10004/10005、训练Dropout、非整除分块5/5/7，实际执行CPU FP32普通路径及BF16非重入checkpoint。两场景所有TokenSet的特征、坐标、mask、源/原始索引、损失、897个参数梯度条目（含None状态）、最终CPU RNG均逐位一致。此为真实编码子系统参考，不声称所有真实数据/设备的完整训练轨迹必然一致。

**功能专项。** 新增 `test_static_message_geometry_reuse_real_encoder_gradients`：实际同集合Stem/Encoder跨多个GC、独立EMA组及不同K列表、源身份、非有限padding、Dropout和RNG；预算禁用/启用的FP32及BF16 checkpoint、全部参数梯度和完整编码输出精确比较；真实记录原始边/描述的前向及含重放次数，核查每对象预算、实际缓存FP32无梯度、跨集合不缓存。包含目标CUDA可用时的真实设备分支，当前CPU执行。新增 `test_static_message_geometry_budget_and_scale_identity`：24元素预算恰好首块、剩余流式，半径/统计/最大K/分区隔离、padding eta零和径向1、inference mode隔离、可微坐标显式 opt-in 仍不缓存并执行实际backward。两项专项实际通过，9.774s。旧GC、CGC、KNN、恢复距离、数值/梯度补偿及真实模型测试全部保留。

**实际相关功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。

```text
python -m unittest -v tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.full_workflow
Ran 202 tests in 54.206s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=157 JSON_F=0.0
```

相关六模块202项（197通过、5跳过、0失败、0错误），新增2项专项计入总数。未重跑全量 test_core。跳过项：
- test_cuda_bf16 (tests.geometry_convolution.TestConvolutions.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'

真实小容量训练/评价/部署闭环完成2次update、4次draw、固定评价K=5均timeout、独立推理timeout、已ADD157块、未生成best、JSON F=0。该结果证明功能链路执行，未证明真实学习或正常EOS，ADD数受墙钟保护影响并非上限。宿主 spreadsheet runtime 启动警告未影响 unittest 实际退出码，不是项目依赖。

**边界与施工收束。** 目标 Windows/CUDA 的静态 cache 使用、真实同后端梯度/舍入、checkpoint 生命周期、多邻域并存显存与实际性能仍待测。各对象4MiB缓存预算并非总资源上限；新增缓存可能在单消费者或特定配置无净收益。累计未完成验证均保留在 DEFERRED_VALIDATION.md。当前正式设计的核心源码和完整功能路径已经实现，后续优先以真实目标数据、正常 EOS、训练收敛、默认资源测量和明确缺陷驱动整改，而不是无条件无限递增 EC。尚未宣称完成目标环境或真实数据验收。

## EC-99 · 结构层内连续几何的有界可微复用

输入包 `RGFormer_Construction_98_v4.1.98.zip`，SHA256 `a8395222df43a6c7e6b7bf08bc3a09121128b909aa8e033cefcb891a7cc0706a`，Git HEAD `0a02b3ffa996cb8c16fc0be4fd5cbeac2828b682`。依据 DESIGN §3.2 的连续 U 同层复用规则、§3.5 结构编码层分支、§8.3 和 §11.2。正式技术、数据及施工方案、YAML、模型参数与数学规则保持不变。

**实际问题及生产优化。** 原 StructureLayer 的局部CGC、Geometry EMA、Attention 前CGC和后CGC均获得同一个 ContinuousGeometry(U)，但各自对相同分块重复执行 raw_edges（相对坐标/稳定范数）、各尺度描述和固定平方距离。EC-99 在 `rgformer/neighborhood.py` 为普通无状态 ContinuousGeometry 新增 `iter_scale_geometry`，每块共用原始边，按尺度产生原 FP32 eta 及 `(eta[..., :3]*eta[..., :3]).sum(-1)`，保留原乘积式距离核 VJP。私有 `_LayerContinuousGeometry` 在单次结构层调用内仅对完全相同尺度列表、查询块分区和执行模式复用这些坐标数组；不缓存或共享独立核/位置/动态偏置 MLP、源投影、门、特征、学习权重或 softmax。`ContinuousGeometryConvolution.forward` 消费同一数学规则的 eta 和 squared_distance；`StructureLayer` 按实际启用的局部/前后 CGC 和共享或独立 EMA 组消费者数决定是否复用，最后一个 CGC 后释放缓存。每次 layer、参考更新后的下一层及非重入 checkpoint replay 新建对象。普通 ContinuousGeometry 仍可跨独立前后向调用，无持久图缓存。

有界条件为 `B*M*M*S*6 <= 262144` 个 FP32 数值（每边每尺度5项描述及1项固定平方距离），且存在多个消费者。上限1MiB为工程内部选择，仅约束可见的缓存几何数组；不是总显存、可训练 Token/生成板数上限。超预算或单一消费者、不同模式/尺度/分区时使用原逐块流式计算。缓存保留真实可微 U，无 detach 或额外主机同步；全部独立学习与随机调用顺序不变。共享中间图改变 U 梯度汇合位置及 FP32 加法次序，普通舍入差异允许，极端范围的跨分支梯度累加并非任意精度。

**实际 CPU 单层复用对照。** 按未修改 smoke.yaml/config.yaml 构造真实 StructureLayer 与实际 StructureEncoder 初始化的 z/U，B=1，分别4结构/12观测及64结构/512观测 Token；CPU两线程，seed=9901，相同 eval 状态参数、输入、上游，梯度开启。通过实际生产层 `_reuse_continuous_geometry=False/True` 隔离复用路径（不是完整两版训练计时），真实观察原始边和描述调用。每次描述同时计算对应固定平方距离。`saved_tensors_hooks` 记录保存调用的逻辑字节数（numel×element_size，重复保存按调用计数，不是独占存储/allocator峰值），另5组交替运行取前反向时间中位数。

| 场景 | raw_edges 原→新 | 描述/距离核 原→新（各） | 保存张量次数 原→新 | 保存逻辑字节 原→新 | 前向ms 原→新 | 反向ms 原→新 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke | 4→1 | 12→3 | 663→615 | 1349412→1344348 | 20.648→18.869 | 32.276→29.678 |
| 正式默认 | 4→1 | 12→3 | 663→615 | 206771096→205493072 | 125.158→94.581 | 364.979→364.496 |

两容量 forward 完全一致，全部梯度满足同一普通数值容差；各有一个梯度张量非逐位一致，最大绝对差分别1.1920928955078125e-7及2.384185791015625e-7。前向收益仅是当前CPU局部计时；首次仅缓存eta的试验曾出现默认反向变慢，最终版同时复用固定距离核后的实际结果如表，不能保证所有后端/规模加速。默认层64×64×3×6缓存数组为73728元素、294912字节；不包括消费者保存张量、其他临时空间或完整模型。反向仍由全部实际分支参与。

**原生产源代码独立对照。** 另从 EC-98 原始 neighborhood.py、convolution.py、structure.py 加载实际 ContinuousGeometry/CGC/StructureLayer，并严格将其状态加载到 EC-99 同容量层；相同随机输入、含非有限 padding 的观测位置、相同训练态参数、Dropout RNG seed=9905（初始化 seed=9904）和上游，分别真实执行 CPU FP32/BF16 前后向。两容量两精度的 forward 与最终 CPU RNG 均完全一致；所有层参数及 z、观测特征、观测坐标梯度逐位一致，只有 U 梯度发生普通浮点累加舍入变化：

| 场景 | U梯度最大绝对差 |
| --- | ---: |
| smoke FP32 | 2.384185791015625e-7 |
| smoke BF16 | 1.1920928955078125e-7 |
| 默认 FP32 | 2.384185791015625e-7 |
| 默认 BF16 | 4.76837158203125e-7 |

这是实际结构层对照，不声称完整整网优化轨迹逐位相等。

**功能验证。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。新增 `test_layer_geometry_reuse_real_gradients_rng_and_checkpoint` 使用实际两层 StructureEncoder、B=2、5结构Token、2/2/1分块、共享及四独立EMA组、训练 Dropout、FP32普通与BF16非重入checkpoint，对比预算关闭/启用。验证实际 raw_edges/descriptor 次数、相邻层不同可微 U、最后CGC后缓存清空、checkpoint新对象、所有参数及输入/参考梯度、padding隔离、旧状态键和前后向RNG。含CUDA可用时的设备分支，目前CPU执行。新增 `test_layer_geometry_cache_budget_modes_and_standalone` 验证恰好预算/少一个元素的回退、不同分块/尺度/no_grad模式、真实相同张量复用、释放及普通无状态对象的两次独立 backward。两项专项均通过（5.906s）。保留旧 GC/CGC 范围与补偿、真实双记忆、参考更新和完整跨步梯度专项。

```text
python -m unittest -v tests.geometry_convolution tests.dual_memory tests.incremental_decoder tests.set_supervision tests.full_workflow
Ran 181 tests in 44.081s
OK (skipped=4)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=140 JSON_F=0.0
```

实际相关五模块181项（177通过、4跳过、0失败、0错误），新增专项计入总数。未重跑全量 test_core。跳过项：
- test_cuda_bf16 (tests.geometry_convolution.TestConvolutions.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'

真实小容量闭环完成2次update、4次draw、固定评价K=5均timeout，独立推理timeout、已ADD140块、未生成best、JSON F=0。仅证明训练、评价、权重、独立推理及导出路径执行，不代表真实学习或正常EOS通过，ADD数受墙钟保护影响并非上限。宿主 spreadsheet runtime 启动警告未影响 unittest 退出码，不是项目依赖。

**边界与累计待验。** 目标 CUDA 同/跨分支几何图、BF16舍入/FTZ、极端范围多分支有限梯度汇合、实际显存/性能及整网真实学习待验。共享图不保证任意 FP32 极端梯度与旧逐分支 VJP 完全一致；真实默认容量和目标设备仍按既有统一验收流程实测。所有历史待验保留，见 DEFERRED_VALIDATION.md。

## EC-98 · D4 最优排列径向计算图优化

输入包 `RGFormer_Construction_97_v4.1.97.zip`，SHA256 `bb5d31b9c49bd908f9fd310ecfd7e179276b0b697b57f2c05057f27d0df16e94`，Git HEAD `03522f813e3d33a99405ffcd1f7382ec0c461cd6`。依据 DESIGN §5.1–5.3、§6.1、§8.3、§11.2 以及整体施工方案阶段 B。正式技术、数据、施工方案、YAML、模型架构和监督公式不变。

**实际问题与生产优化。** 原匹配后 `_d4_corner_cost` 构造全部4×4角点差的可微范数及径向代价，索引八种排列并以 `min` 选择最优项。尽管非最优排列不贡献数学梯度，原反向仍持有全部16组径向中间状态及8×4混合单位选择状态。EC-98 提取共用 `_radial_corner_terms`（原FP32 `spatial_norm_half_units`、原径向SmoothL1与混合单位修正）。仍以完整4×4、八种排列、原对角配对一致归约及 `min` 首个并列项规则完成离散选优；选优过程 no_grad。无梯度代价矩阵直接返回原完整选择结果，保持原二维分块和每样本一次CPU全局Hungarian。匹配后的可微路径仅按选中排列从原live delta索引四组角点差，重新执行同一径向公式与 `_MixedUnitCornerMean`。选优不需要梯度，实际选中角点差仍保留原中心、旋转、尺寸梯度以及既有抵消低位修正，厚度项和EOS原样保留。释放离散选择临时引用后重建所选径向图，无新增主机同步、辅助损失、近似匹配、板数限制或整网detach。全量角点差仍被计算；优化仅针对匹配后径向可微计算，未缩小完整 N×N 匹配矩阵。

**实际新旧生产实现 CPU 对照。** 同一进程从 EC-97 原 `losses.py` 加载完整生产实现，与 EC-98 现行实现比较；torch.Generator seed=9801，CPU两线程，实际 `parameterize_plate` 构建归一化随机板，四个预测板参数为可微叶张量，beta=.02、h0=.05、thickness_weight=.02，使用同一随机上游梯度。`saved_tensors_hooks` 记录每次保存张量的逻辑字节数（numel×element_size，重复保存按调用计数；不等于唯一存储或实际 allocator 峰值）。另七组交替计时，各取前向与反向中位数；计时仅包含匹配后损失及其四参数VJP，不包含整网训练或全局匹配开销。

| 已匹配板件数 | 原保存逻辑字节 | 新保存逻辑字节 | 原前向ms | 新前向ms | 原反向ms | 新反向ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 5904 | 2032 | 1.346 | 1.488 | 0.853 | 0.783 |
| 64 | 45104 | 15920 | 1.706 | 1.956 | 1.196 | 0.972 |
| 256 | 179504 | 63536 | 2.451 | 2.611 | 1.449 | 1.069 |
| 1024 | 717104 | 254000 | 3.858 | 4.123 | 2.519 | 1.677 |
| 4096 | 2867504 | 1015856 | 10.598 | 11.048 | 7.075 | 3.785 |

五种规模每组原/新损失值和四组参数梯度逐项完全一致，4096板保存逻辑字节减少约64.57%。另外真实64×64全局Hungarian（pair_chunk=64）新旧索引、所有配对代价及梯度完全一致。该优化有额外径向前向重算，小规模总耗时未必更低；当前未验证目标CUDA实际峰值或完整训练加速。4096板测试是已经配对的几何损失，不是4096板完整解码、全局匹配或训练。

**实际功能验证。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。新增 `test_selected_d4_radial_graph_all_permutations_ties_and_units`：八种唯一最优、精确并列首项、宽及混合单位选择；真实观察16角点对无梯度径向选择及4角点对可微重算；与EC-97完整径向图参考精确比较值、梯度、未选梯度支持和非重入checkpoint，普通二阶导数对照。新增 `test_selected_d4_real_hungarian_and_matched_gradients`：真实24×24全局匹配、重复参考、FP32/BF16 autocast、二维分块、仅一次CPU求解、匹配索引、板参数和代价对照。两项专项当前CPU均通过（0.916s）；含CUDA可用时分支，未在当前环境执行。既有独立FP64几何参考、D4不变性、近抵消、半单位、真非有限拒绝、真实FP32/BF16 checkpoint N+1训练和跨步梯度测试不删除。

```text
python -m unittest -v tests.foundation_geometry tests.set_supervision tests.incremental_decoder tests.training_engine tests.fixed_evaluation tests.full_workflow
Ran 124 tests in 44.372s
OK (skipped=4)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=136 JSON_F=0.0
```

实际相关六模块共124项，120通过、4跳过、0失败、0错误，新增专项包含在总数；未重跑全量 test_core。跳过项：
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16 (tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'

真实小容量训练、正式评价、last加载推理、导出与独立JSON评价闭环：2次update、4次draw，固定评价K=5均timeout，独立推理timeout、已ADD136块，未生成best，JSON F=0。证明功能链路执行，不代表正常EOS或真实学习，ADD数受墙钟保护影响并非上限。宿主 spreadsheet runtime 启动警告未影响实际unittest退出码，不是项目依赖。

**待验边界。** 目标CUDA的不同kernel布局舍入、索引反向、次正规数、实际默认容量资源、额外重算与前后向性能尚未验证；无梯度选优和可微重算使用相同数学及单位规则，不承诺任意输入在所有后端逐位一致。仍需真实数据库学习/正常EOS与原全部目标环境待验。详见 DEFERRED_VALIDATION.md。

## EC-97 · 长序列训练监督有界 FP32 合并检查

输入包 `RGFormer_Construction_96_v4.1.96.zip`，SHA256 `2a518c887e91c10052cbc3b48d06d415f23c5e4fbd978cfa8902220e98c5593c`，Git HEAD `e0cf7bd8128caf3c2cdeaac7535da8c834992932`。依据 DESIGN §4.3、§5、§6.1、§8.3、§11.2 的增量自回归、训练有限性保护、完整可微匹配和实际资源要求。正式技术、数据、施工方案、YAML、模型结构、损失公式及训练算法均保持不变。

**实际问题及生产优化。** 旧 `require_finite_predictions` 在 N+1 步解码后，对 N 个 raw、N 块板的四个参数张量以及 N+1 个 EOS logit 分别运行 isfinite/all，再合并所有标量并一次 item 主机判定。虽然没有逐板 host 同步，却需 6N+1 次有限性算子和相应小规约。EC-97 在 `rgformer/geometry.py` 保留原函数接口、调用位置及所有检查数据，逐步按 B=1 FP32 契约核查 raw [1,12]、单板四参数及单元素 logit 的形状/dtype/device，再将有效字段以原值 flatten/cat 为 FP32 pack，每块最多256步（全 ADD 块7168值，28 KiB）。仅对各块执行 isfinite/all，最终合并每块布尔标量并保持全序列一次主机 item；即使先前块有无效值也检查其余块。无额外算术、dtype提升或异常清洗；终止未采用几何不进入检查，最后 EOS logit 仍检查。元数据错误明确拒绝，raw/parameterized/logit 真实非有限仍报原 FloatingPointError。检查在 no_grad、autocast disabled 中，仅检查用临时张量不参与图；原可微 plate、raw、eos 和历史缓存不修改，后续堆叠、D4/Hungarian、配对重算、Plate/EOS、AdamW/EMA 与完整 N+1 梯度不变。256步为内部 scratch 选择，不是 N/生成板数上限。单样本契约不接受异常形状/设备/精度。

**真实新旧 CPU 生产代码对照。** 同一进程加载 EC-96 原 `geometry.py` 和 EC-97 现行函数，CPU 两线程、torch.manual_seed(97)。按原 smoke.yaml 真实构造 RGFormer、从人工索引读取 sample[1] 和 h0，真实单次编码与连续129次 decode_step（128次 ADD 历史反馈，另收最后 logit），诊断固定步长不代表自主正常 EOS。捕获真实 FP32 网络输出，在其前缀2/32/128板及重复扩展至512/2048板的 guard 测试中保持同一输入；后两项仅扩展检查负载，不声称实际完成512/2048板训练。真实 CPU profiler 记录 `aten::isfinite`、`aten::all`、`aten::cat`、`aten::item` 等算子调用；预运行后九组交替计时中位数如下，计时仅涵盖检查函数，非网络前后向或匹配吞吐。

| 监督板数 N | 原 isfinite | 新 isfinite | 原 all | 新 all | 原 CPU ms | 新 CPU ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 13 | 1 | 14 | 2 | 0.0772 | 0.0332 |
| 32 | 193 | 1 | 194 | 2 | 1.0803 | 0.2683 |
| 128 | 769 | 1 | 770 | 2 | 5.4241 | 1.4248 |
| 512 | 3073 | 3 | 3074 | 4 | 19.2762 | 4.1338 |
| 2048 | 12289 | 9 | 12290 | 10 | 71.4895 | 14.5807 |

新旧主机 item 均1次。新路径额外包含 per-field reshape 与合并 cat（CPU profiler 含最终布尔 stack 的 cat，N=128时2次，N=2048时10次）；计数并非目标 GPU kernel 数/物理同步次数。性能数据只代表当前 CPU 局部测试，不承诺目标 CUDA 或完整训练加速。

**实际功能测试。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。新增 `test_packed_prediction_guard_boundaries_and_all_fields` 实际513板参数化、非连续旋转、三块7168/7168/29元素 FP32 pack、AMP、每种原始/参数化几何及不同块的 EOS 非有限故障、raw -inf 经 Softplus 映射有限仍拒绝、终止 logit、所有块均完成检查、未修改原预测及可微梯度；CUDA 可用时包含实际目标设备分支。新增 `test_packed_prediction_guard_rejects_bad_metadata_before_promotion` 核查异常 raw/plate/logit 形状/dtype及序列长度，保留 scalar logit/空 ADD helper 边界。新增 `test_real_loss_and_gradients_unchanged_by_packed_guard` 使用同一真实 smoke 模型、fixture sample[1]、相同 RNG/参数、原逐张量检查参考和新生产函数（强制1步分块），实际 FP32 不用 checkpoint 和 BF16 启用 checkpoint 的完整 sample_training_loss/backward；全部8项 metrics、每个模型参数的梯度及 None 位置精确一致，存在非零梯度。新增3项专项均通过（3.830s）。保留原 D4、匹配、终止候选排除、真实网络前后向与完整跨步梯度测试。

```text
python -m unittest -v tests.foundation_geometry tests.set_supervision tests.training_engine tests.fixed_evaluation tests.checkpoint_files tests.performance_diagnostics tests.full_workflow
Ran 111 tests in 56.437s
OK (skipped=4)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=128 JSON_F=0.0
```

相关七模块共111项（107通过、4跳过、0失败、0错误），包含新增专项；未重跑全量 test_core。实际跳过项：
- test_cuda_bf16_checkpoint (tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_bf16_real_update (tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_real_formal_training (tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training) ... skipped 'target CUDA BF16 device unavailable'
- test_cuda_actual_timing_and_peaks (tests.performance_diagnostics.TestPerformanceDiagnostics.test_cuda_actual_timing_and_peaks) ... skipped 'target CUDA unavailable'

真实小容量训练/评价/独立加载推理/导出/JSON评价闭环完成2次 update、4次 draw，固定评价K=5均timeout、独立推理timeout、已ADD128块、无best、JSON F=0；只表示功能链路已执行，不代表真实学习及正常EOS，ADD数量受墙钟保护影响并非上限。宿主 spreadsheet runtime 启动警告未影响相关 unittest 退出码，不是本项目依赖。

**待验边界。** 当前 CPU 证明实际监督功能、梯度一致性和局部 guard 调用/耗时改善；目标设备 CUDA FP32/BF16、非连续布局的 cat/reshape、异步错误、真实 kernel/同步成本及实际默认容量整网资源仍待实测。单块 pack 仅限制检查数据长度，整体峰值还包括临时张量、排队工作与原预测/缓存。此轮未修改既有 D4/Hungarian 数值公式，不新增辅助损失，不将有限检查视为几何质量判定。所有累计目标环境、真实学习和正常EOS待验保留于 DEFERRED_VALIDATION.md。

## EC-96 · Weight EMA 有界状态打包与元数据预检

输入包 `RGFormer_Construction_95_v4.1.95.zip`，SHA256 `8f38fa33a6281041bc9c55a3598e9cabd407efc9b8c3161ce411d8678cc0a5bc`，Git HEAD `fafae01f8a941b5fd856007548dc92d1b5bdd6b3`。依据 DESIGN §8.3 的 FP32 Weight EMA、更新频率与状态规则、§8.5 权重语义、§11.2 实际性能及整体施工方案阶段 B。正式设计、数据规范、施工方案、YAML、模型架构、训练损失及 AdamW 算法不修改。

**实际问题。** 原 WeightEMA 每个浮点状态单独调用 `_blend_weight_ema_`，EC-90 的有限/符号检查、候选筛选及 `nonzero` 动态压缩逐状态执行。实际按正式 config 构造网络并执行头部初始化得到 33,642,375 个参数元素、4177 个浮点状态张量（最大单张量262144元素，3645个张量不超过4096元素）。默认 EMA 每次成功 update 均执行平滑；逐状态算子调用及候选压缩对大量小张量具有显著开销。目标 CUDA 同步代价仍须实测。

**生产整改。** 在 `rgformer/optimization.py` 新增 `_blend_ema_pack_` 及有界 pack 组织：按现有 state_dict 顺序，在同源设备 FP32 条目中最多聚合262144个元素且128个张量，暂时 flatten/cat raw 和独立 shadow，整个 pack 调用原 `_blend_weight_ema_`，再拆分并 `copy_` 回各自原 shadow。跨设备时同源 raw pack 合并传输；单条组、超组元素上限、空张量和非 FP32 源保持直接计算/转换。每条原 shadow 对象、存储、布局、shape/dtype 独立保持，无持久全模型 flat 副本，不修改 raw 或模型参数。原逐元素同号 lerp、异号凸组合、EC-90 精确候选修复及65536候选补偿分块原样保留。非浮点 buffer、warmup、decay=0 仍为直接复制，未调度 update 不读取/修改状态，全局步编号保持。状态 key 和 shape 在任何写入前预检；不承诺资源异常时全量事务回滚。

**实际新旧生产 EMA 性能对照。** 在同一进程加载 EC-95 的完整原 `optimization.py` 与 EC-96 现行模块；CPU 两线程，torch.manual_seed(96)，分别从正式 smoke.yaml 和 config.yaml 构造真实 RGFormer，h0=0.02 初始化，使用各自 EMA decay，device=cpu、warmup=0、update_every=1。两个 EMA 实例从同一个初始化后的模型构造；每轮给实际 raw 参数增加同一组 `torch.randn_like(p)*1e-4` 有限扰动，非梯度学习实验。首次更新记录实际 `_repair_ema_cancellation` 调用次数，比较全部状态；其后5次交替执行新旧实际 update，取各自墙钟中位数，第6次后再比较全部状态。两配置首次和末次所有 shadow 张量 torch.equal 均成立。

| 容量 | 浮点状态张量 | EC-95候选压缩调用 | EC-96候选压缩调用 | EC-95 EMA ms | EC-96 EMA ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| smoke | 1387 | 1387 | 11 | 118.15 | 32.67 |
| 默认正式 | 4177 | 4177 | 180 | 601.16 | 331.37 |

计数记录的是生产候选修复例程调用（每次含候选 `nonzero`），不等于目标 CUDA kernel 数或实际物理同步数量。时间不包括网络前后向、AdamW、文件、评价或真实学习；CPU 环境实际局部结果，不承诺训练整体/目标设备同幅加速。两个 pack 上限由本次工程选择（单个 flat pack 最大1MiB FP32，源/目标设备转换、cat、reshape 与数值补偿另有临时张量），不是 EMA 整体显存上限。

**实际验证。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。新增 `test_weight_ema_bounded_packs_preserve_state_and_repair` 强制较小组上限及两项补偿块，真实观察打包数量、元素/张量上限、源设备与 dtype；覆盖标量、非连续参数、非浮点和浮点 buffer、超组/空/FP64源、非有限值、独立有理数相消参考、per-state 原路径对照、未调度步、原对象和 storage、raw未改及独立快照；CUDA可用时含同/跨设备和混合源设备分支。新增 `test_weight_ema_shape_mismatch_preflight_keeps_shadow` 验证实际状态形状不合法时在写入前拒绝，原 shadow 与步数不变。保留所有 EC-90、EC-91 及实际冻结/解冻、AdamW、真实多阶段更新测试。单独 TestOptimization 16项通过（1.425s）。

```text
python -m unittest -v tests.training_engine tests.fixed_evaluation tests.checkpoint_files tests.training_cli tests.performance_diagnostics tests.full_workflow
Ran 57 tests in 55.959s
OK (skipped=4)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=155 JSON_F=0.0
```

相关六模块共57项（53通过、4跳过、0失败、0错误），专项已含于总数，未重跑全量 test_core。跳过：真实训练CUDA BF16、正式训练评价CUDA BF16、实际CUDA诊断、真实TensorBoard事件读回（未安装）。宿主 spreadsheet runtime 启动警告与项目无关，未影响 unittest。真实小容量完整闭环2次 update、4次 draw，固定评价K=5全timeout，独立推理timeout、已ADD155块，未产生best，JSON F=0。仅证明功能及状态链路，不代表正常EOS或真实学习，ADD数不构成固定上限。

**待验边界。** 当前 CPU 两种容量的普通状态精确一致、实际专项相消/范围测试通过；打包可能改变原生 kernel 布局，不能保证跨设备或所有输入下最后舍入位一致。目标 CUDA/CPU 跨设备实际传输、候选密度、FTZ、kernel调度和同步、显存峰值、端到端训练仍待统一测量。没有修改 EMA 数学规则、全局节奏、存储精度或正式配置；所有历史待验保留，见 DEFERRED_VALIDATION.md。

## EC-95 · 容量感知空间均衡采样

输入包 `RGFormer_Construction_94_v4.1.94.zip`，SHA256 `c994259cc56bb1c93ea662482f738e3066199f960fa584f495f0fdef31a2646a`，Git HEAD `cdcee4d57a1b5484f528e4e9ccd39d31fb1e04d3`。依据 DESIGN §2.3、§11.2、DATA_SPEC 采样契约及整体施工方案阶段 B；技术、数据、整体施工规范、正式和诊断 YAML、模型数学和结构均不变。

**实际问题与生产优化。** 原 `spatial_sample` 在占用网格数大于容量时先对全部网格计算最近中心代表点（含 EC-74 近距离精算），之后才用局部 Generator 无放回抽取网格序号。未被抽中网格的代表点不参与结果。EC-95 在全量有效点的原 FP32 网格键、整数范围/有限性检查、原稳定六键排序完成后，通过连续网格起始偏移确定占用网格数。过容量先用同一个设备、同一种子及原 `randperm` 抽取网格序号，将选中序号排序，再展开各自连续点段；不为全部输入构造逐点组映射，紧凑组号仅用于选中点段，原 `_grid_representatives` 算法及精算不变。代表点映射回原稳定排序位置和源索引。所有占用网格为单点时直接按原随机序号取点；仅被选网格为单点时也免距离计算。网格不足容量仍需要全部原代表点和相同稳定剩余人口，随机补足不变；等容量、全保留及 padding/mask 不变。不新增缓存、数据筛选、去重、重抽、CPU/GPU 后端分叉或网络梯度变化。

**实际 CPU 新旧生产实现对照。** 在同一进程加载 EC-94 原始 `data.py`（未简化的实际原生产函数）与 EC-95 现行函数。固定 CPU 局部 RNG，240 组不同点数/网格分辨率/容量/范围（含大坐标）、重复记录和 mask 的实际比较，三项返回值 points/mask/indices 全部精确相等。另用合成大点云、默认容量 8192、分辨率32，相同输入/seed=95、重复记录及约千分之一无效 mask（单点网格例不加重复），确认输出精确相等；实际记录代表点例程输入点数/网格数。CPU 两线程，预执行两版后七组交替计时取中位数，计时不包含 TXT/JSON 解析、完整网络、数据加载预取或整网训练。

| 场景 | EC-94 代表点例程输入 点/网格 | EC-95 代表点例程输入 点/网格 | EC-94 ms | EC-95 ms |
| --- | ---: | ---: | ---: | ---: |
| 100000点均匀 | 99899/31197 | 26046/8192 | 50.06 | 42.36 |
| 500000点均匀 | 499498/32768 | 123511/8192 | 292.47 | 270.44 |
| 1000000点均匀 | 998996/32768 | 246858/8192 | 748.32 | 667.39 |
| 500000点集中 | 499498/512 | 499498/512 | 290.70 | 285.10 |
| 32768个单点网格 | 32735/32735 | 不调用 | 8.89 | 5.96 |

百万点例中代表点例程涉及点数降低约75.29%；该比例不包含全量排序等仍必要的计算，不等同于总运算量/峰值显存或训练速度改善。早期重复计时中集中分布亦有变慢，CPU 测量波动存在，不承诺普遍加速。

**实际功能验证。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用。新增两项采样专项：真实默认容量双记录网格的所选点段范围/紧凑组号与独立代表点源索引参考；不规则点段、近距离并列、重复记录、全部/仅所选网格单点快速路径、不同容量随机补足和模型随机源隔离。保留所有既有采样测试（含 EC-74 近距离精算、跨 Dataset/推理/GPU 锚点适配）；单独 TestSampling 8 项通过，0.153s。两项新增测试均包含目标 CUDA 可用时的实际设备分支，当前未执行该分支。

```text
python -m unittest -v tests.foundation_data tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.training_engine tests.generation tests.fixed_evaluation tests.full_workflow
Ran 174 tests in 63.062s
OK (skipped=7)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=153 JSON_F=0.0
```

相关九模块共174项（167通过、7跳过、0失败、0错误），专项包含在总数中，未重跑全量 test_core。跳过为观测编码、双记忆、增量 Decoder、正式监督 checkpoint、真实训练更新、真实生成和正式训练评价的7个 CUDA BF16 用例。宿主 spreadsheet runtime 启动警告与项目无关，未影响 unittest 执行。真实小容量闭环完成2次 update、4次 draw；K=5固定评价全部 timeout，独立推理 timeout、已 ADD153块、未生成 best、JSON F=0；这是功能闭环，不是正常 EOS 或实际学习通过，ADD 数不是固定上限。

**实机边界。** 全量网格分组、稳定排序及必要的数据读取仍保留；过容量仅优化代表点相关计算。动态 `nonzero`/`repeat_interleave`、索引与选中点段分配可能影响目标 CUDA 工作区及同步，实际默认容量、DataLoader 等待、GPU锚点耗时及资源须实测。不宣称 CPU/GPU 随机序列跨设备相等。累计目标环境、真实数据和学习待验见 DEFERRED_VALIDATION.md。

## EC-94 · 统一生成 ADD 几何合并传输与独立快照

输入包 `RGFormer_Construction_93_v4.1.93.zip`，SHA256 `2db603a593dc206e8b23389b6a4487cce1893898e9579ff6a636b19fc61020e0`，Git HEAD `79883bcd2c6701ddfa715581dde692ec13ea7aae`。依据 DESIGN §6.2、§11.2 及整体施工方案阶段 B 的统一生成、资源和同步成本要求，正式技术、数据、施工方案、模型配置均不修改。

**实际问题与生产实现。** 原 `generate` 在每步读取 EOS logit 后，对 ADD 候选运行 GPU 原始/参数化几何有限性检查并读回标量，再分别阻塞复制 center、rotation、extent、thickness。每个 ADD 在 CUDA 路径有六个显式阻塞读回边界（含 logit）。现仅在 ADD 时验证 raw 的 FP32 [1,12] 和单板全部参数的 FP32 形状及设备，以一次 `torch.cat` 组成 27 个原值并阻塞传至 CPU。CPU 单次完整 `isfinite` 检查后复查保护，独立复制后15项并以不重叠视图恢复四个参数形状，复查保护后提交 ADD。每块独立存储60字节的板参数，不以视图保留原始12项或27项临时缓冲；仅当前原 GPU plate 回馈解码，不改变缓存、板数、阈值、EOS 或失败评分。EOS 不访问未采用几何。真实 CUDA 路径显式读回边界从六处减为两处，不将该结构变化等同于实际物理同步或性能提升。

**实际 CPU 算子对照。** 同一随机种子94、同一 smoke 模型、同一 sample_002 的真实 BOS 解码输出，分别在 EC-93/EC-94 执行32次 ADD 有限性检查及独立快照构造，用 PyTorch CPU profiler 统计；不计编码、解码或 EOS 读取。无 CUDA，不能从这些算子统计推断物理 D2H 次数或目标吞吐。

| 算子 | EC-93 | EC-94 |
| --- | ---: | ---: |
| aten::isfinite | 160 | 32 |
| aten::_to_copy | 288 | 32 |
| aten::copy_ | 320 | 64 |
| aten::cat | 32 | 32 |
| aten::item | 32 | 32 |

新路径在 CPU 另有32次 `aten::clone`，用于隔离15项接受参数；不留原始缓冲。诊断保留 `infer.logit_sync`、`infer.snapshot_sync`（现为合并打包传输）及 `infer.geometry_sync`（现为CPU有限检查），增加 `infer.snapshot_commit`（CPU独立快照）。分项含义变化已同步 README。

**实际功能回归。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA available=False。新增三项测试：原值/非连续旋转/有符号零/独立存储及元数据拒绝；每项原始/参数化几何的非有限故障、每 ADD 一次传输及终止几何不访问；第二次传输失败/取消保留首块结果。原保护测试扩展覆盖合并传输、CPU有限检查、快照三个边界；真实模型 FP32/BF16 的两块 ADD 全部板参数逐位对照原候选，而非仅中心。保留513块长序列、阈值、一次编码及真实模型训练/评价/部署测试。单独 `tests.generation` 实际16项（15通过、1 CUDA BF16跳过，1.708s）。

```text
python -m unittest -v tests.generation tests.fixed_evaluation tests.inference_exports tests.checkpoint_files tests.performance_diagnostics tests.full_workflow
Ran 50 tests in 43.527s
OK (skipped=3)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=142 JSON_F=0.0
```

相关六模块共50项（47通过、3跳过、0失败、0错误），专项包含在总数中。跳过为真实生成 CUDA BF16、正式训练 CUDA BF16、CUDA 性能诊断。未重跑全量 test_core。宿主 spreadsheet runtime 启动警告未影响执行，项目不依赖该运行时。真实小容量完成2次 update、4次 draw、固定K=5全部timeout、独立推理timeout、已ADD142块、未产生best、JSON F=0。这是功能、状态、失败输出及严格加载闭环，不是学习质量或正常EOS验收，ADD数受运行保护时间影响且不构成固定上限。

**范围与待验。** 合并传输以原 FP32 存储值进行完整检查，不改精度或原网络参数；错误的 raw 形状/dtype/device 在打包前显式拒绝。运行保护仍在 logit 后、完整几何检查后及最终提交前复查；传输已合并，实际墙钟停止位置可变化。未测 CUDA 真实同步、异步错误传播、默认容量资源或净性能收益；打包仍需小型设备操作，CPU 还需快照复制，性能必须实测。旧待验全部保留，见 DEFERRED_VALIDATION.md。

## EC-93 · GC/CGC 几何消息原生 FP32 乘加

输入包 `RGFormer_Construction_92_v4.1.92.zip`，SHA256 `d6333cbf259d5e4f32d5291cb144105b1a5eafaf056a8110cbd6cfdf5705c881`，Git HEAD `38a4d5a718a66bbb44b7641c27dd13f3af879679`。本轮依据 DESIGN §3.2 / §3.5 的共用几何消息公式 `m = k * (v_j-v_i) + phi_p(eta)`，不修改正式技术、数据、整体施工方案、YAML 或模型参数布局。

**复现与生产修复。** 原 `_ScaleMessages.message` 在关闭 autocast 的 FP32 路径先形成乘积再相加，乘积的独立舍入会抹去几何核消息与位置消息的有限近抵消残差。在实际模块中，FP32 核约 0.5005202293、特征差 1.0000001192、位置项约 -0.5005202889，原消息为零，独立 binary64 计算存储操作数得到约 6.201617e-11。BF16 投影情况下，实际 FP32 核约 0.9878048897、特征差 1.28125、位置项 -1.265625，原消息为零，实际残差约 1.490116e-8。这些操作数都处于正常尺度。

| 真实算子与精度 | 原输出 | 修复后输出 | 独立参考 |
| --- | ---: | ---: | ---: |
| GC FP32 | 0 | 2.34135974497e-11 | 2.34135971414e-11 |
| GC BF16 | 0 | 5.61703927815e-9 | 5.62578735935e-9 |
| CGC FP32 | 0 | 1.66787174349e-11 | 1.66787169016e-11 |
| CGC BF16 | 0 | 4.01632860303e-9 | 4.00753947154e-9 |

在生产共用消息路径以 `torch.addcmul(position.float()[:, None], kernel, difference)` 替代显式乘积张量与加法，保持 FP32 上下文、核/位置 MLP、原特征差、无效边提前隔离、共享组广播和原生 autograd VJP。CPU 实际乘加保留乘积尾部，无额外逐边候选筛选、设备同步或 FP64 网络路径；EC-92 动态边权仿射和补偿及其他既有实现不变。

**实际验证。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，无 CUDA。新增 `test_fused_message_residual_reaches_real_gc_cgc_and_gradients` 在 CPU 八组实际子场景（两类卷积 × FP32/BF16 × 两种 chunk/检查点设置）通过。每组包含两个共享几何与权重的实际特征组；GC 包含非有限 padding 并核查输出和梯度清零；CGC 保留真实连续参考梯度。独立公式核查非零消息、学习型核、位置投影、动态边权、输出投影和源特征梯度。专项单独运行 1 项通过（0.762s）。

```text
python -m unittest -v tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision tests.full_workflow
Ran 195 tests in 38.647s
OK (skipped=5)
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=155 JSON_F=0.0
```

本轮相关六模块回归 195 项（190 通过、5 CUDA BF16 跳过、0 失败、0 错误）；专项已包含于该总数，不重复累计。真实小容量工作流仍为 2 次 update、4 次 draw、固定评价 5 个样本均 timeout、独立推理 timeout、未产生 best。实际 ADD 数 155，不是固定上限；JSON F=0。功能链路通过不代表真实学习或正常 EOS。未重跑全量 `test_core`；历史恢复基线记录仍保留。宿主 spreadsheet runtime 启动警告未影响 unittest 退出码，与项目依赖无关。

**边界与待验。** 乘加使用现有 PyTorch 原生算子，在本次 CPU 环境实测恢复；不宣称各后端都提供同样的融合/单舍入或次正规行为，不恢复上游投影或 FP32 特征差已经丢失的数值，也不改变真实非有限失败语义。目标 Windows/CUDA FP32/BF16、FTZ、实际资源和学习质量仍待验证；实际默认容量显存与吞吐不作未测量承诺。累计待验见 DEFERRED_VALIDATION.md。

## EC-92 · GC/CGC 动态边权首层四项 FP32 仿射和补偿

输入包 `RGFormer_Construction_91_v4.1.91_ResumeReady.zip`，SHA256 `975773fa173b206d2f585fd555face85423100f296c3c7291ae052410a916003`，Git HEAD `0864100567b51b1e80e87e48afbfaf2563421a02`。本轮依据 DESIGN §3.2 / §3.5 的动态第一层等价分解与 FP32 关键归约要求；未更改正式技术、数据、施工方案、YAML 或模型参数布局。

**复现及实际生产整改。** 原 `DynamicEdgeMLP.from_projections` 顺序执行四项 FP32 加法，可能在相消前舍入低位、或发生中间溢出而丢失可表示结果。原实际模块算例 `(2^24,1,-2^24,0)` 得到 0 而数学值为 1；`(1,2^-25,-1,0)` 得到 0；`(2^127,2^127,-2^127,0)` 得到 inf，真实结果为 `2^127`。新增共享 `_sum_edge_affine`：原投影及原加法图保留；有限强近抵消或中间非有限候选以每块最多 65536 项执行公共二进制单位两字补偿，单次恢复物理 FP32 值，保留原广播 VJP 和高阶梯度；GC 无效边不修复，原掩码仍负责清零；真实非有限及不能表示的结果不清洗。原普通非候选路径不变；未引入额外参数或 FP64 网络计算。真实 GC/CGC 同坐标不同特征专项中，第一 query 的有效 logits 由原 `[0,0]` 恢复为 `[0,1]`，CGC 聚合由 0.5 恢复至约 0.731059（FP32），GC 含 EPS 归一化聚合由约 0.4999995 恢复至约 0.593845；独立公式验证实际边权梯度。

**实际验证。** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；无 CUDA。新增两项专项均通过（0.828s）：2053 个有界精确参考行、分块、正常与非有限路径、被掩码行、范围外回退、CPU 可表示次正规残差、广播/高阶 VJP、真实动态 MLP 中间溢出及几何梯度；真实 GC/CGC FP32/BF16、两种 chunk 与非重入 checkpoint，核对独立输出与学习型边权梯度。

```text
python -m unittest -v tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder tests.set_supervision
Ran 193 tests in 22.893s
OK (skipped=5)

python -m unittest -v tests.full_workflow
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=150 JSON_F=0.0
Ran 1 test in 16.003s
OK
```

两组共 194 项（189 通过、5 CUDA BF16 跳过、0 失败、0 错误）；新增两项已经包含于相关回归，不重复累计。相关五个跳过项为 Convolutions、ObservationHierarchy、DualMemoryIntegration、IncrementalIntegration 和 RealSampleSupervision 的 CUDA BF16 用例。宿主 spreadsheet runtime 启动警告未影响 unittest 退出码。未重跑全量 test_core；历史 v4.1.91 全量记录保持。小容量真实工作流完成 2 次 update、4 次 draw，固定评价 K=5 全 timeout、独立推理 timeout、已 ADD 150 块、未生成 best；这是训练、保存、加载及失败导出/评分链路通过，不是实际学习/正常 EOS 通过，ADD 数也不是固定上限。

**边界与待验。** 候选采用有限项且原和绝对值不超过最大项的 2^-8，或原和非有限；非零项指数跨度大于 100 保留原值，恢复非有限也保留原值。两字方法不承诺任意四项正确舍入，不逆转投影本身合法 BF16/FP32 舍入及范围损失。默认容量候选比例、设备同步、索引与工作区资源及真实性能未测；目标设备 FTZ、CUDA BF16、真实数据学习等统一登记 `DEFERRED_VALIDATION.md`，旧待验均保留。

## 恢复施工基线实测（v4.1.91，不计入 EC）

输入为上传的精简包 `RGFormer_Construction_91_v4.1.91_Compact.zip`，基线 Git `3b85310a0fbf8854d09d15bf11d8bd009c6c26cc`。原包 CRC、96 项 SHA256、Git clean/fsck、5 组人工数据库及 6 组几何样例核验通过。执行回归时全部生产源码、测试、规范和配置与该输入包逐字节一致。

实际环境：Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3；OMP/MKL/OpenBLAS=2；无 CUDA，TensorBoard 和 plyfile 未安装。

实际执行：
```text
python -m unittest -v test_core
Ran 376 tests in 97.858s
OK (skipped=10)
```

结果：**366 通过、10 跳过、0 失败、0 错误；退出码 0。** 全量测试入口已实际执行；9 个 CUDA（含 8 个 BF16）和 1 个真实 TensorBoard 用例跳过，不计为通过。宿主 spreadsheet runtime 启动附带警告未导致 unittest 失败，项目不依赖该运行时。

跳过的具体用例：

- `tests.geometry_convolution.TestConvolutions.test_cuda_bf16`：target CUDA BF16 device unavailable
- `tests.observation_encoder.TestObservationHierarchy.test_cuda_bf16`：target CUDA BF16 device unavailable
- `tests.dual_memory.TestDualMemoryIntegration.test_cuda_bf16`：target CUDA BF16 device unavailable
- `tests.incremental_decoder.TestIncrementalIntegration.test_cuda_bf16`：target CUDA BF16 device unavailable
- `tests.set_supervision.TestRealSampleSupervision.test_cuda_bf16_checkpoint`：target CUDA BF16 device unavailable
- `tests.training_engine.TestTrainingEngine.test_cuda_bf16_real_update`：target CUDA BF16 device unavailable
- `tests.generation.TestRealGeneration.test_cuda_bf16`：target CUDA BF16 device unavailable
- `tests.fixed_evaluation.TestFormalTrainingIntegration.test_cuda_real_formal_training`：target CUDA BF16 device unavailable
- `tests.training_cli.TestTrainingCLI.test_actual_tensorboard_event_readback`：TensorBoard not installed
- `tests.performance_diagnostics.TestPerformanceDiagnostics.test_cuda_actual_timing_and_peaks`：target CUDA unavailable

完整小容量工作流实际输出：
```text
EC-14 workflow: updates=2 draws=4 K=5 best=False fixed={'timeout': 5} inference=timeout plates=153 JSON_F=0.0
```
2 次真实 update、4 次 draw、固定评价 K=5 全部 timeout；产生实际 last、未产生 best。独立推理 timeout，已 ADD 153 块，独立 JSON F=0.0。该测试通过的是功能链路、严格加载、失败语义与真实导出/评分，不是模型正常 EOS、学习质量或正式训练验收；ADD 数受运行保护墙钟影响，不是固定上限。

本轮未增加生产修复、不改变工程版本。下次正式施工从 EC-92 继续。目标 Windows/CUDA、真实 TensorBoard/第三方 PLY、默认容量资源、真实学习及所有原专项待验仍按 DEFERRED_VALIDATION.md、README §7 与 DESIGN §11.2 执行。

## 已有成果概览

| 范围 | 现行工程成果 |
| --- | --- |
| EC-01–EC-14 | 数据、完整网络、监督、训练、统一生成、评价、权重、独立推理与导出、小容量 CPU 完整链路 |
| EC-15–EC-20 | 大型 TXT 与静态邻域、真实性能诊断、配置及数值契约、状态事务、原整体施工方案源码收口 |
| EC-21–EC-35 | 固定数据身份、无效 token/邻边梯度隔离、D4 与几何评价、保守积分与剪枝 |
| EC-36–EC-63 | FP32 距离、池化、激活、Softmax、GC 含 EPS 归一化及加权消息前后向 |
| EC-64–EC-83 | 厚度、D4 角点、EMA/裁剪、6D 旋转、采样/KNN、插值与协方差 |
| EC-84–EC-91 | 有限近抵消的加权聚合、权重 VJP、均值/标准差、Softmax/GC、Weight EMA 和 L2 裁剪 |

源码、原测试、正式及诊断 YAML、技术/数据/整体施工规范、依赖和样例全部保留。当前验证边界见 CONSTRUCTION_CHECKLIST.md 和 DEFERRED_VALIDATION.md；具体模块职责见 PROJECT_STATUS.md。

## 关键历史实测证据

以下为原施工报告保留的实测记录，不是本次整理重新测得。旧轮次的环境与基线编号属于当时记录。


### EC-14 / v4.1.14：A10 完整功能链路与评价恢复边界

基线提交 `68ccd3c33c7ec8d2fdb6c73ac3ba6dcf89825b35`。仅完成本轮 A10，未改正式设计 v4.1.1、数据契约 v1.1.1、施工方案 v3.1、AGENTS 或正式/烟雾 YAML。

#### 实际代码施工

- 三个 CLI 统一 `rgformer.cli.report_failure`，将正式后端导入也置于运行异常边界，保留异常类型、附注和取消/失败退出码；移除不再使用的未实现异常脚手架。没有增加生产 CPU CLI 或其他推理后端。
- `generate` 统一提供协作取消及超时原因，正式/独立固定评价和推理共用失败信息。仍仅以有限 EOS 为正常结束，不设板件上限。
- 评价事务覆盖 CPU 快照、EMA 加载、raw 和 RNG 恢复边界：尝试恢复所有 RNG，保留原异常与附加恢复错误；在恢复失败或取消时，仅保留已实际获得的样本行作为中止诊断，不允许发布可选优结果。checkpoint 与独立评价的中止日志保留异常附注。独立固定评价输出补充实际 device、amp 和 timeout_seconds。
- `tests/full_workflow.py` 串联现有真实生产后端，使用正式 smoke 网络结构、训练预算和完整固定集合；训练 CLI、真实 AdamW/EMA、正式评价、last 文件、移动/改名后的严格加载、独立 checkpoint 评价、独立推理、实际生成 JSON 再评价及 PLY 均实际执行。没有控制预测动作或构造训练权重。只在测试中替代缺失 TensorBoard 的 writer，不改变生产日志依赖。

#### 实际结果

Linux / Python 3.13.5 / CPU，缺少 CUDA、TensorBoard 和 plyfile。诊断配置副本明确将 train.device 和 train.ema.device 设 CPU，生成/评价运行保护设为 1 秒（原两份 YAML 不改）；其余训练与模型配置、采样及固定集合保持。原 smoke 2 update / 4 样本，实际全部完成；固定集合 K=5，产生真实 last，未产生 best。独立评价 EMA 的 5 个样本均实际 timeout；独立推理 timeout 前实际接受 215 个 ADD 板（受墙钟影响，不是固定数量），输出 patches.json、run.json 和 PLY；独立 JSON 评价实际读取该预测，F=0，距离 null。此结果是功能闭环证据，不是模型学习效果。

实际相关回归：
`python -m unittest -v tests.full_workflow tests.fixed_evaluation tests.generation tests.inference_exports test_core.TestCLIContracts`
38 项，36 通过，2 个目标 CUDA 用例跳过；另单独运行新增 `tests.fixed_evaluation.TestFixedEvaluation.test_restore_failure_preserves_diagnostic_rows` 1 项通过，验证恢复失败保留诊断但不产生可发布报告。合计 39 项执行结果，37 通过、2 跳过。宿主电子表格预热报错为环境启动附带信息，unittest 实际退出码均 0。未重复运行全部核心套件。

#### 当时的剩余边界

真实 TensorBoard event 文件、原生 Windows/CUDA CLI 完整链路、GPU BF16 与第三方 PLY 读回、实际数据和学习/资源验收继续累计待验；不能用 CPU 诊断替代。

### EC-15 / v4.1.15：阶段 B 数据读取、邻域静态复用与 FP32 数值完善

基线提交 `4f1df35497010ac78e0c6c9cf29cf3dd3b692c11`。本轮选择数据和观测邻域实际资源/数值问题作为一个功能闭环；正式技术 v4.1.1、数据 v1.1.1、施工方案 v3.1、AGENTS、正式与 smoke YAML 不改。无需新增正式配置、网络参数、训练损失或替代后端。

#### 核心施工

- `rgformer/data.py` 的共享 TXT 读取：原实现为每个点保留 Python tuple 和三个 float，读完后再一次性转换为 FP32。改为 `_xyz_values` 逐行执行同一 ASCII 正则、十进制/科学计数法转换及范围检查，`np.fromiter(dtype=np.float32)` 紧凑增长，最终 `torch.from_numpy` 共享连续 `[M,3]` 缓冲区。每行仅保留当前解析对象；原换行、错误行号、原始顺序、重复点、符号零和 FP32 舍入语义保持，不计数二次读文件、不容忍非法字段、不做提前截断。原采样、数据库及导出调用点不改。
- `rgformer/neighborhood.py`：原静态缓存仅按整组 K 列表命中；GRC/EMA/Stem 等同一邻域但有部分重叠尺度时，重算相同半径、mask、RMS、统计并分别持有。现在使用每尺度键 `(configured K, radius_factor, use_eigenvalues)`，整组 `PreparedNeighborhood` 仅为按调用顺序的共享尺度引用。只缺失的尺度构造共享最大前缀；全部新增尺度完成后再发布。保留 configured K 而不是截断后的 K（密度不同），保持重复 K 原位置与独立学习型尺度参数，半径因子或统计模式不同不误共享。每个 Neighborhood 的生命周期仍为一次编码内对应有序空间集合，静态 prepare 明确 no_grad，不缓存学习型输出或 CGC 连续参考；不改变网络参数、固定容量、KNN 模式或全样本半径定义。
- 原 RMS 先求距离向量 L2 范数再除 sqrt(count)：个别距离有限且真实 RMS 可表示时，中间平方和仍可能溢出。改为用最大有效距离缩放，归一距离的 L2 范数除 sqrt(count)，最后恢复尺度、clamp_min(EPS)；比例上限1只约束浮点舍入，数学等价且全程 FP32，零邻域/全零有安全除数。允许普通 FP32 舍入差异；不声称可处理任何超出 FP32 KNN 距离范围的输入。非有限半径显式 `FloatingPointError`（每批新增尺度一次标量同步），不静默扩大邻域；已有缓存不受失败的新尺度影响。
- 在已有 `tests.foundation_data` 和 `tests.geometry_convolution` 加入三项直接回归，覆盖完整 FP32 字节（含符号零、次正规、科学计数、重复行）、后段非法行、重叠/重复 K、不同半径/统计、相同截断长度但不同密度、实际 GC 独立学习参数和梯度，以及个别距离有限而原 RMS 溢出的情况。测试仍由原 test_core 入口加载，无额外通用校验框架。

#### 实际 CPU 对比与相关回归

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，OMP/MKL/OpenBLAS 线程1；无 CUDA。用基线 Git 源码与当前源码分别读取同一 500,000 行、7,750,000 字节人工 TXT（4种记录循环）。独立进程在导入后计时单次 `read_xyz`；Linux `ru_maxrss` 读取前后的高水位增量并非绝对进程内存或逐点分配精确值。实际：旧 1.4235 s、峰值增量 100.39 MiB；新 0.9545 s、8.38 MiB。两侧 FP32 输出 SHA256 完全相同 `a1052c32570f74b73d26ff7441e0f1767c5156c473ea3154d7731d62871ff68f`。此为一次 CPU 文件读取对比，不是重复统计或整库吞吐承诺。

静态邻域比较：固定同一随机种子123，1×1024个 FP32 点，全有效，最大 K64，KNN query chunk256，消息 chunk128，半径因子3，无特征值；只计已有 KNN 后依次准备 [16,32,64]、[8,16,32]、[32,64] 的耗时（8次独立准备，前2次热身，余6次中位数）。旧 0.024556 s，新 0.013673 s；按不同张量 data_ptr 去重后的 radius/mask/RMS/stats 总字节数旧696,352，新335,888。该数不含 KNN、Python 对象、学习型特征、计算工作区或整个网络峰值；只证明有重叠配置时该实际静态路径收益，不能推广到默认全部网络或目标 GPU。

真实相关回归：

```text
python -m unittest -v tests.foundation_data tests.geometry_convolution tests.observation_encoder tests.dual_memory tests.incremental_decoder
Ran 60 tests in 9.061s
OK (skipped=4)

python -m unittest -v tests.set_supervision.TestRealSampleSupervision tests.training_engine.TestTrainingEngine.test_real_multistage_updates
Ran 4 tests in 4.586s
OK (skipped=1)
```

64项合计59通过、5 CUDA 跳过。实际覆盖 strict TXT、SQLite/CPU spawn、采样、GC/CGC 直接数学与前后向、Geometry EMA、SDPA、观测层级、双记忆、整网增量与检查点等价、CPU BF16、真实 Plate/EOS N+1/反向及多阶段 AdamW/EMA 更新。未重复执行全量 test_core。没有生成训练成果权重或临时输出随包交付。

#### 当时的剩余边界

本轮不宣称真实工业文件/并行预取、Windows、CUDA BF16、目标 GPU 资源/同步成本或学习质量已经验收；旧有全部待验及本轮新增项累计在 DEFERRED_VALIDATION.md。

### EC-16 / v4.1.16：阶段 B 独立整网性能诊断及资源生命周期

基线提交 `a3f31cba91928f58e70ac50fdfb950b8b2a765c5`。选择真实整网测量为本轮单一 EC，完成 `diagnose.py train/infer`、独立测量上下文、生产调用点接线及阶段 loader 清理边界；不修改正式 DESIGN、DATA_SPEC、整体施工方案、AGENTS 或两份正式/诊断 YAML。

#### 功能施工

- `rgformer/measurement.py` 使用独立 ContextVar 作用域和 opt-in phase；无 collector 的原有路径不增加 CUDA events、额外同步或 profiler。用 perf_counter 记录实际主机经过时间，用 CUDA events 记录模型当前 stream 的实际经过时间，区间末完成同步/回收与 allocator 峰值；待完成 event 上限2048，只有诊断中可能为背压同步，次数有记录。父子区间、CPU等待和设备执行可能重叠，不作为可加和分项。非 reentrant checkpoint 内部提前停止记为 interrupted，未完整结束的 event 不伪造耗时。
- 真实 DataLoader 启动/交付、输入传输、编码/GC/CGC/每层固定 K/V、完整 N+1/增量单步、有限值同步、D4 代价矩阵、CPU 传输、Hungarian、匹配后可微重算、Plate/EOS 归约、反向、AdamW/EMA 均已接线；真实生成编码、增量步、logit/几何有限性/CPU 快照阻塞亦接线。不改变计算、梯度、动作、缓存或同步顺序。`--profile-sdpa` 使用真实 CPU dispatcher profiler，采集实际观察到的 SDPA 算子名/次数；首个训练窗口各指定阶段首次调用及推理首次编码/解码；没有测到的后端不猜测。Profiler 会显著扰动速度与时间保护，建议与无 profiler 基准分别执行。
- `rgformer/diagnostics.py` 的训练诊断复用正式 TrainingEngine 初始化、stage 设置、真实 bounded loader 和完整 `_window`；诊断只执行所选阶段的预算前缀，保持原始 U 和实际 LR 公式，所选阶段从新模型/optimizer/EMA 开始，不假装继承前阶段。没有正式评价、best、训练恢复、额外损失或权重保存。默认以最后实际抽到的对象和基础推理配置进行 raw 自主生成；允许指定主键或关闭生成。释放 optimizer/EMA 后使用 live model；不把保留 allocator cache 当作当前 allocated。独立 infer 模式复用严格 checkpoint 加载、TXT、共享采样和生成，不读取训练库/参考。
- 每次独立输出 `performance.json`，记录实际环境/配置/权重来源、六组参数量、实际样本/计数、各阶段时间、模型设备 allocator baseline/peak/end、SDPA 算子、真实终止/错误。CPU 的 CUDA 指标为 null；不同 EMA 设备/进程总显存不冒充模型设备 allocator。取消/错误保留已完成行与部分证据；不可恢复执行异常不继续同步潜在故障 GPU；非 EOS 是失败退出，不增加任何板件上限。
- `_stage_batches` 的 worker shutdown / dataset.close 均覆盖 BaseException，尽力完成两项清理并保留原异常及附注，不让清理取消覆盖实际失败原因。其余已经正确的增量缓存、完整跨步图、匹配矩阵生命周期等不为未经测量的收益而重写。

#### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0；OMP/MKL/OpenBLAS 线程1，CUDA 不可用。新增4项诊断专项，真实 update 测量关闭/开启对比的权重、EMA、各指标及 Torch RNG 逐值一致；实际 stage prefix 和正常空 EOS、严格 checkpoint 独立加载及真实 timeout、结果不覆盖；测试用正 EOS bias/诊断 checkpoint 只作为明确测试条件，未改变原正式 YAML、未提交权重。目标 CUDA 峰值专项明确跳过。

```text
python -m unittest -v tests.performance_diagnostics tests.set_supervision tests.training_engine tests.generation
Ran 40 tests in 9.516s
OK (skipped=4)
```

36 项通过，4 项 CUDA 设备相关跳过。未重复执行全量 test_core。

原样 smoke 配置的独立无 profiler CPU 诊断（显式 `--device cpu --ema-device cpu --updates 1 --timeout-seconds 0.5`）实际完成 1 update、2 micro-batches、2 draws、2 次反向，真实模型参数量 995,171。首个真实窗口墙钟 0.716216s，DataLoader 等待 0.007524s、编码 0.181487s（含 GC 0.127278s / CGC 0.018804s）、N+1 解码 0.041856s、匹配 0.002062s、反向 0.406949s、AdamW 0.053399s、EMA 0.013508s。真实自主生成在 0.501630s 的墙钟保护后 timeout，111 次尝试、110 块已 ADD，退出码1；无伪造 EOS，不代表实际学习。无 profiler 诊断采集结果为单次 CPU 时间，不是统计均值或目标 GPU 性能，区间可能重叠。

另一次显式 `--profile-sdpa` CPU 诊断真实完成相同 1 update / 2 draws，实际记录训练编码 `aten::_scaled_dot_product_attention_math` 6 次、解码 12 次、反向重算 18 次；推理编码 `aten::_scaled_dot_product_flash_attention_for_cpu` 6 次。该次 profiler 扰动使 0.5s 保护在编码后实际 timeout、未进入解码，不能由此推断推理解码后端或 CUDA 后端。该次测量在本轮加入更细单步/KV 子区间前执行，属于同一后端的实际 profiler 证据；最终源码另有无 profiler 真正测量及回归。宿主电子表格启动预热错误为非项目环境附带信息，unittest 实际退出码0。

#### 当时的剩余边界

目标 Windows/Python3.11、CUDA BF16、真实 TensorBoard、真实数据与学习质量、默认容量 CUDA event/allocator 峰值、SDPA 后端和时间保护的实际同步成本尚未验收，累计到 DEFERRED_VALIDATION.md。未宣称实际 GPU 性能收益。本轮完成阶段 B 主要诊断入口，不要求用户现在协助验证，不将真实数据/目标设备实测替换成自动工程校验。

### EC-20 · 阶段 C 最后综合功能整改与交付整理（工程 v4.1.20）

基线 Git：`ba41dafd0eb6328a5fb831a06791f6f1b7e7f1ac`（EC-19）。本轮集中于实际监督数学、长几何评价的取消边界与最终功能闭环，不增加独立模型路线、训练损失、板数上限或工程性门禁。

#### 实际发现及修复

1. 合法 FP32 径向 SmoothL1 的中间平方可能溢出，而最终二次项可表示；原始测试示例 x=1e20、beta=1e30 得到 inf。共享 `_rho` 先隔离线性分支，二次项用 `x*(0.5*(x/beta))`，标量除数使用同 dtype 张量，避免反向先形成不必要的倒数。D4 无梯度匹配与可微重算保持同一公式，真实不可表示的结果仍不冒充有限代价。
2. 厚度权重为零时，不再计算可能溢出的厚度比值，避免 `0*inf` 产生 NaN；保留原始绝对误差诊断与零梯度连接。非零权重仍遵从 h0 归一化和原公式。实际 EOS logits `[2e38,2e38,-2e38]` 的旧等权归约溢出；改为两组先乘半权再加。非负均值仅在可能中间求和溢出时使用二进制缩放，缩放控制量不引入无意义梯度。普通值允许 FP32 舍入差异。
3. CPU 几何转换、参考直径、双向中面评分及材料积分分块支持协作取消。若生成已真实 EOS，保留生成终态及板数，评分取消作为诊断，整组固定评价不可发布完整指标或参与 best。未改变生成超时定义、积分采样、评分公式或参考身份。
4. 按“两侧板数已知且正常完成”的板数统计契约，正常空 EOS 计入有效板数比较及少板；仍保持零几何分数、无距离、非空完成率不增加、不能由全空 EOS 单独产生 best。非 EOS、未知板数或评分失败不参与有效板数比较。checkpoint 诊断事件写入的二次异常不掩盖原始失败/取消。
5. 保留正式设计 v4.1.1、数据规范 v1.1.1、施工方案 v3.1、AGENTS、正式及 smoke YAML 原字节；网络参数布局、D4/Hungarian、N+1 自身历史、Plate/EOS 监督、冻结/解冻、checkpoint 和几何 schema 不变。

#### 实际验证

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；OMP/MKL/OpenBLAS=2。无 CUDA、TensorBoard、plyfile。新增三项定向功能测试（极端可表示的监督值与梯度、真实 CPU 评分取消、真实材料积分分块取消），并更新空 EOS 板数统计预期。中间专项回归 52 项，50 通过、2 CUDA 跳过。进一步完善缩放后，首次全量回归发现单元素 `squeeze` 视图在 no_grad 中仍保留 requires_grad，导致训练日志拒绝；修复为真实均值归约，未放宽梯度隔离要求。对最终源码重新运行：

```text
python -m unittest -v test_core
Ran 193 tests in 62.834s
OK (skipped=10)
```

183 项通过、9 项 CUDA（其中 8 项要求 BF16）、1 项真实 TensorBoard 事件读回跳过，退出码0。小容量真实训练/固定评价/权重载入/独立推理/JSON 评价串联实际运行：2 update、4 draws、K=5、5 个固定评价样本均 timeout、未产生 best；独立推理 timeout，已 ADD 199 板，独立 JSON F=0.0。这里的 timeout 是真实诊断结果，不是学习质量通过，也未将部分预测当作正常 EOS。PLY 内置导出及自有字节读取回归通过，第三方 plyfile 尚未安装验证。

#### 交付与剩余验收

原计划阶段 A、B、C 的源码建设及本轮综合整改收口；保留完整源码、Git 历史、规范、配置、联调材料、测试及施工记录。不包含临时运行结果和测试权重。README §7 给出统一实机验证顺序；DEFERRED_VALIDATION.md 保留全部累计项目。目标 Windows/CUDA BF16、真实 TensorBoard 和第三方 PLY、真实数据学习及默认容量资源/性能仍待实测，不能以本次 CPU 回归替代。下一步为统一实机验证，依据实际缺陷决定是否追加整改 EC，不机械增加施工轮数。

### EC-90 · Weight EMA 异号凸组合跨零残差补偿（工程 v4.1.90）

基线 v4.1.89 / Git `c6f8353e25cf338e447b5394aa5296e330f739b3`。原整体方案 EC-20 已源码收口；本轮自主选择 EC-68 已记录的异号路径边界，依据 DESIGN §8.3 的 FP32 Weight EMA 公式与成功 update 规则。EC-89 的 GC 修复及其他原代码不变。

#### 缺陷与生产实现

- `rgformer/optimization.py` 保留 EC-68 有限同号插值及普通异号乘加；仅有限异号非零端点的近抵消候选及极小乘积候选，按较小原配置系数及其数学补数的 FP32 多字尾数、TwoProduct、TwoSum 重新计算。先合并主乘积并重新选择残余二进制工作单位，再加系数修正，避免真抵消后较小的有效修正被原主项指数排除；结果只写回 EMA shadow。按最多65536个候选元素分块，普通行及真实非有限传播不改。不引入 FP64 设备运算或持久状态，不改配置、网络参数、权重文件 schema、warmup、update_every、raw/EMA 评价及阶段继承。
- 默认 decay=.999，FP32 存储端点 [.001,-.999] 的原异号计算为约 -2.04416e-11，独立 Fraction 公式参考及修复后为约 +3.45753e-11；`decay=.9, shadow=1, raw=-9` 从约 -3.72529e-8 恢复为 +2.220446e-16。原系数语义为 Python 存储的 binary64 decay 与数学补数 1-decay，不把 .999 当成精确有理数 999/1000。近端点精确主项抵消例 `decay=2**-100, shadow=2**100, raw=-1` 恢复 +2**-100。真实非有限不伪造有限值。
- 六组各4096个定向存储 FP32 端点（固定 seed=9001，decay=.999/.9/.1/.123456789/2**-30/1-2**-30；最近及相邻 FP32 根）中，旧乘加共有4955个非零参考符号不一致（含误归零），24576个与 Fraction 参考转 FP32 不等；修复后同语料两项均为0。这是刻意构造的近抵消语料，不代表实际训练发生率、全输入正确舍入或学习收益。
- 新增两项实际功能测试覆盖真实 WeightEMA 参数/浮点及整数 buffer、标量/非连续布局、调度、存储身份、raw 不变、独立快照、候选分块、正负根/真零、普通路径、最大有限值、CPU 次正规数及宽系数精确主项抵消；目标 CUDA 存在时测试包含实际 CUDA 分支。

#### 实际功能证据

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，直接相关 22 项：21 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误（16.760s）。 执行等价于以下 unittest 范围（当前解释器直接执行，Torch CPU 线程2）：

```text
tests.training_engine
tests.checkpoint_files.TestCheckpointFiles.test_real_update_publication_and_detached_model_roundtrip
tests.fixed_evaluation.TestFixedEvaluation.test_raw_selection_and_independent_snapshots
```

新增 `test_weight_ema_cross_zero_coefficient_and_product_tails`、`test_weight_ema_cross_zero_boundaries_and_ordinary_path` 两项通过（0.210s）。已有真实小容量多阶段更新、冻结/解冻、CPU BF16、实际权重发布与独立加载、评价 raw/EMA 状态选择通过。不以定向算例或已有小容量随机模型代替实机学习验收；未重跑全量 test_core、完整 CLI 工作流、TensorBoard/PLY 第三方读回或目标 Windows/CUDA。

#### 边界与累计待验

- 边界：有限候选带与两阶段76指数跨度保护不保证任意宽差、任意强相消及任意次正规数正确舍入；超范围或非有限恢复保留原值。未改变原同号极端系数及普通非候选计算。候选布尔判断、每个浮点状态的 `nonzero` 可能引起 CUDA 同步，候选索引总量不限于单块，双字临时计算按块约束；实际默认容量 GPU/CPU shadow 开销、设备 FTZ、真实数据训练及学习质量集中待验，不宣称加速。

原技术/数据/整体施工规范、正式与 smoke YAML、依赖、人工样例和 Git 历史保留。全部 EC-01 至 EC-89 累计待验继续保留。

## EC-91 · 全局 L2 梯度裁剪有限系数与小范数范围保护（工程 v4.1.91）

**状态：** 正式源码整改完成，直接相关 CPU 功能测试通过。以 `24e3b2f41a14c98e64b1c8d45974f009e60a373b` 为本轮基线。自主选择 EC-69 原生有限范数路径的范围缺口；依据 DESIGN §8.3 原全局 L2 裁剪公式，不调整正式模型和训练算法。

### 缺陷与生产实现

- `rgformer/optimization.py`：扩展 EC-69 的全局 L2 范围保护。普通 FP32 范数及裁剪系数仍使用原生 `get_total_norm` / `clip_grads_with_norm_`；只有原生范数非有限、落入平方下溢风险带（`sqrt(FP32 tiny × 实际梯度元素数)`）、正裁剪系数低于 FP32 正规范围或配置阈值超出 FP32 正规范围时，才按原公式逐参数使用 FP64 临时范数、全局范数、主机标量系数及一次最终 FP32 回写。NaN 与真实 Inf 在 AdamW 前拒绝；不改变梯度存储、实际样本数平均、EPS=1e-6、全局系数上限1、优化器、状态或模型配置。
- 实际 CPU 原生算例：存储 FP32 梯度约 `1e18`、合法裁剪阈值 `1e-30` 时原系数下溢导致梯度为0，而数学裁剪参考为约 `1e-30`；阈值 `1e-22` 时原结果约 `9.999946e-23`，参考为约 `1.00000003e-22`。五个 `1e-23` 存储梯度的原生 L2 为0，独立 FP64 参考约 `2.236067977e-23`。新版功能测试覆盖多元素梯度和跨参数组范数、实际逐样本反向及累积、正负和零、极小系数及阈值、超 FP32 阈值、真实 AdamW 参数和矩、原位梯度身份。
- 两项新增实际功能测试通过；Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，直接相关 24 项：23 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误（16.929s）。
- 普通路径仍保留原生舍入；低范数风险带是保守候选而非对任意混合幅值归约的精确误差界。异常路径使用逐参数 FP64 临时计算及额外全局归约，未新增持久 FP64 状态；目标 CUDA/FTZ、默认容量资源及真实数据库学习继续累计待验。未重跑全量 `test_core` 或完整 CLI 工作流。

### 实际功能证据

执行 `tests.training_engine` 全模块及以下已有真实功能测试（Torch CPU 线程2）：

```text
tests.checkpoint_files.TestCheckpointFiles.test_real_update_publication_and_detached_model_roundtrip
tests.fixed_evaluation.TestFixedEvaluation.test_raw_selection_and_independent_snapshots
```

新增 `test_finite_norm_clipping_preserves_tiny_coefficient_products` 和 `test_small_global_gradient_norm_recovers_squared_reduction` 两项通过（1.103s）。相关回归：Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu，直接相关 24 项：23 通过、1 目标 CUDA BF16 跳过、0 失败、0 错误（16.929s）。 既有真实小容量训练、多阶段冻结与解冻、非有限梯度拒绝、实际 EMA 与权重发布/独立加载通过。未重跑全量 test_core、完整 CLI 工作流或真实数据学习。测试进程的一次无关 spreadsheet runtime startup 警告未影响 unittest，退出0；工程不依赖该运行时。

### 边界与累计待验

低范数带依据 FP32 正常平方阈值和实际梯度元素数选择，不能证明带外混合幅值归约完全没有下溢或舍入误差；实际样本数 FP32 平均之前已经溢出/下溢的累积量也不能由本修复恢复。异常路径的 FP64 临时张量最大仍按单参数大小（非固定小块）约束，另有每参数范数与全局归约、设备同步；目标 GPU 的实际代价及 FTZ 继续待验。保持 native AdamW 的矩与参数精度及其自身范围边界，不声称任意超范围配置都能正常训练、学习或加速。

原技术/数据/整体施工规范、AGENTS、正式与 smoke YAML、依赖、人工样例及全部既有生产实现和测试保持。EC-01 至 EC-90 有效待验要求集中保留；原完整历史见原始 ZIP。

## 既有数值专项定位索引（原施工标题）

用于定位当前源码和待验场景；完整原始报告保存在原 EC-91 ZIP。

### EC-21–EC-35

- EC-21 · 固定数据库快照重连与评价身份整改
- EC-22 · FP32 特征归约与 CA 无效 token 梯度整改
- EC-23 · GC 无效邻边、动态权重及锚点反向隔离
- EC-24 · 空记忆、无效查询及空间偏置/参考 MLP 的反向隔离
- EC-25 · 观测编码与记忆融合无效 token 的反向隔离
- EC-26 · 双记忆空 key 的外层归一化与残差门控隔离
- EC-27 · D4 角点监督公共平移精度整改
- EC-28 · CPU float64 几何评价的公共平移精度整改
- EC-29 · CPU float64 面积/体积权重与 F 值稳定归约
- EC-30 · CPU float64 旋转薄板局部参考系精度整改
- EC-31 · CPU float64 中面距离积分与固定集合稳定均值
- EC-32 · CPU float64 材料 IoU 首覆盖积分等价短路
- EC-33 · CPU float64 材料 IoU 保守局部区间候选筛选与变换复用
- EC-34 · CPU float64 双向中面最短距离的保守剪枝与变换复用
- EC-35 · CPU float64 参考中面角点直径的保守上界剪枝

### EC-36–EC-63

- EC-36 · FP32 欧氏距离反向稳定性
- EC-37 · FP32 特征池化解析反向
- EC-38 · FP32 径向 SmoothL1 与非负监督均值解析反向
- EC-39 · FP32 欧氏距离极小方向分量的反向精度
- EC-40 · Decoder 历史四角 FP32 稳定均值与 D4 一致归约
- EC-41 · CGC 饱和距离核的连续参考梯度整改
- EC-42 · 正尺寸与 EOS 的共享 FP32 Softplus 稳定反向
- EC-43 — FP32 几何 tanh 饱和区梯度保留
- EC-44 · FP32/BF16 学习型 Sigmoid 门控稳定反向
- EC-45 · SwiGLU 与可配置 SiLU 的负尾稳定反向
- EC-46 · 默认精确 GELU 稳定解析反向
- EC-47 · 显式 FP32 Softmax 的主权重饱和稳定反向
- EC-48 · 可配置 FP32/BF16 特征 Tanh 的饱和反向整改
- EC-49 · 6D 安全旋转单位化的稳定切向反向
- EC-50 · 显式 FP32 Softmax 非主导行公共方向反向
- EC-51 · GC 含 ε 邻边权重归一化的解析反向
- EC-52 · GC 弱权重异消息的中心化解析反向
- EC-53 · 显式 FP32 Softmax 非主导行弱反向消息的中心化 VJP
- EC-54 · GC ε 权重归一化宽差反向
- EC-55 · GC 小分母下近抵消梯度方向整改
- EC-56 · GC 小分母极小加权项反向
- EC-57 · GC/CGC 邻边极小加权消息前向聚合
- EC-58 · GC/CGC 多尺度与观测记忆稳定加权融合
- EC-59 · 共享加权特征归约的权重反向通道点积
- EC-60 · 共享加权归约权重反向宽动态范围
- EC-61 · Geometry EMA 稳定通道得分与双分支融合
- EC-62 · 显式 FP32 Softmax 极小竞争梯度
- EC-63 · MLP Channel Attention 总体标准差的近均值梯度整改

### EC-64–EC-83

- EC-64 · 加权归一化厚度监督的 FP32 范围保护
- EC-65 · D4 角点监督的有限宽距离与候选均值范围保护
- EC-66 · D4 角点监督近抵消差向量的 FP32 补偿
- EC-67 · D4 等价板件非零监督代价的一致归约
- EC-68 · Weight EMA 的恒值保持与同号稳定凸组合
- EC-69 · 全局 L2 梯度裁剪有限宽范数保护
- EC-70 · 旋转板件角点构造的 FP32 近抵消补偿
- EC-71 · 6D 旋转叉积的 FP32 近抵消补偿及严格回退精度
- EC-72 · 6D 旋转单位化近径向切向梯度的 FP32 行列式补偿
- EC-73 · Decoder 历史关系近共面与近正交投影的 FP32 补偿
- EC-74 · 空间均衡采样近距离候选的 FP32 补偿排序
- EC-75 · 近重合点 KNN 与跨级插值的 FP32 距离恢复
- EC-76 · 观测 KNN 与跨级插值有限宽距离的范围保护
- EC-77 · 观测 GC 局部总体协方差的 FP32 精度隔离与残余再中心化
- EC-78 · 观测 KNN 非零距离伪并列与跨级插值邻居排序
- EC-79 · 观测 KNN 非并列近距离反序与物理距离同步
- EC-80 · 同值 KNN 候选物理距离恢复与下游一致消费
- EC-81 · GC 局部协方差二进制工作尺度与薄轴几何精度
- EC-82 · GC 局部跨轴总体协方差抵消补偿
- EC-83 · GC 局部均值近抵消补偿

### EC-84–EC-89

- EC-84 · 共享 FP32 加权特征聚合近抵消补偿
- EC-85 · 共享 FP32 加权特征聚合权重 VJP 近抵消补偿
- EC-86 · 共享 FP32 特征均值与总体标准差中心化近抵消补偿
- EC-87 · 共享 FP32 Softmax 中心化竞争项近抵消补偿
- EC-88 · 共享 FP32 Softmax 最终中心化残差近抵消补偿
- EC-89 · GC 含 EPS 权重归一化近抵消 VJP 补偿
