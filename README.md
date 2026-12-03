# RGFormer 工程 v4.1.221 · 技术 v4.1.1 / 数据 v1.1.1 / 施工 v3.1

**当前状态：EC-221 源码施工交付候选。** 原整体方案阶段 A–C 的数据、网络、监督、训练、评价、权重、统一生成、导出及诊断链路已接通，EC-21 至 EC-221 的数值与工程整改均保留于当前源码和测试。小容量 CPU 功能已联调；目标 Windows/Python 3.11/CUDA BF16、真实 TensorBoard、第三方 PLY 读回、真实数据学习、正常 EOS 与默认容量性能尚未完整验收。本包不是已训练模型产品，不含真实工业数据库或预训练权重。

本包在 v4.1.220 / EC-220 基线上完成 EC-221，工程版本递增为 v4.1.221；技术、数据、整体施工规范和配置保持不变。以 `RGFormer_CONSTRUCTION_PLAN_ONE_PASS_v3.1.md` 为正式施工方案；继续施工以 `AGENTS.md`、当前源码、`CONSTRUCTION_CHECKLIST.md` 和 `DEFERRED_VALIDATION.md` 为准。用户仍按实际需要逐轮推进，交付完整 ZIP。

本地 Git main 延续上一精简包的 Git 基线，本次追加 EC-221 平衡 EOS 稳定 JVP 与真实 N+1 样本监督链路提交，不恢复精简前的旧施工提交、reflog 或历史对象。原 EC-91 Git HEAD 为 `2e4a9c4712c9e384c9180202eaf8b500a85c6a07`；原始 ZIP 是完整历史备份。已存在远端历史时不得用此整理版强制覆盖，详见 `GITHUB_SETUP.md`。

EC-221 自主选择 EC-220 明确保留的监督 forward AD 缺口中的 EOS 分支（DESIGN §5.4、§5.5、§6.1、§8.3）。基线 v4.1.220 对实际三项 FP32 EOS logits=[0,0,0]、方向=[1,1,-1]，普通权重1及极小权重5×2**-149，带反向图的局部 dual 均抛出 NotImplementedError；no_grad 原路径还将方向带入本应分离的 EOS metric。rgformer/losses.py 在 _reduce_balanced_eos 的真实 dual 入口解包 primal，以原完整数值恢复及 VJP 计算 value、metric 和 tiny_units，独立计算 λ/2·[Σ sigmoid(s_i)·ds_i/N − sigmoid(−s_N)·ds_N] 并重新附加方向。保留 Softplus 的 x>20 线性分支、x∈[8,20] 的 1−complement 和 x<−80 的指数工作单位；有限方向使用 36-limb radix-2**30、2**-832 单位的有符号产品银行，每块最多4096项，在 ADD 和 N×终止 EOS 共同分子中精确归约存储 FP32 方向×归一化 FP32 斜率因子；实际整数 ADD count、存储阶段权重的整数尾数与半权重共同处理，最终最近偶数舍入，避免单项、均值、stage 或跨组提前溢出/下溢/抵消。原解析 Softplus 方向图通过 _RecoveredForwardValue 保留普通 mixed AD；真实非有限因子保留普通传播。_combine_sample_loss 在已有 tiny_units 的补偿分支中分离 primal 元数据并保留两项已计算的切向之和。普通非 dual 损失前向及原 _StageEOSVJP、D4/Hungarian/Plate、N+1 步、日志、模型参数、配置、权重 schema 与 checkpoint 反向语义不变，无新 FP64 生产算子、依赖、持久状态或板数上限。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；新增3项功能专项首次全部通过（2.163秒），随后完整 tests.set_supervision 模块68项（67通过、1目标 CUDA BF16 跳过、0失败、0错误，46.048秒，退出码0）。覆盖非连续 FP32 logits/方向、CPU BF16 autocast、带图/no_grad、primal 与旧 value/metric 逐值一致、metric/tiny_units 不携带 dual、最小次正规及极小阶段权重、宽指数/跨组/4096项边界抵消、上侧 sigmoid 补数、极负尾乘积先溢出/下溢而最终可表示、真实最终 Inf、真实非有限方向、独立240位 Decimal 参考、普通 mixed AD 的独立 FP64 参考及原 primal VJP 逐值对照。实际两板 RGFormer 三步监督分别以 FP32 普通权重和 CPU BF16 autocast 极小权重验证最终 EOS bias 方向到真实样本 total loss，所有三步 logits 保留方向，几何历史无 EOS 方向，原 EOS 及 center head 反向仍连通。完整监督回归含既有真实 FP32/BF16 checkpoint、匹配、D4、厚度、阶段及总损失、N+1 语义。CUDA 不可用；解释器启动时无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响测试退出码。

本轮自主范围为公开 balanced_eos_bce、阶段 EOS 归约和实际 RGFormer EOS-only 最终 FP32 affine bias 方向，仅用不启用 checkpoint 的完整小容量 N+1 样本链路；Plate 其余自定义监督算子的 forward AD、任意整网/坐标采样方向、torch.func.jvp、vmap、非重入 checkpoint 的 forward AD 与极端 mixed/high-order AD 仍未验收。斜率来自 FP32 sigmoid 或上侧补数及 x/8 指数尾部近似，整数归约对这些存储近似因子及实际整数 N 和存储 λ 执行精确产品/归约/一次末端舍入，不是所有真实超越函数值的全域正确舍入；−400 以下尾项自主截为零（有限 FP32 方向和阶段权重下单项幅度低于2**-321），不保证任意精确中点的最终方向符号/末位。真实非有限或不可表示的最终方向不有限化，不恢复上游 BF16/FTZ 已丢失位。ordinary live 解析图承担普通 mixed AD；不保证极端范围混合导数的正确舍入。最终 Plate+EOS 仅保留已计算切向之和，不新修复两分支切向各自舍入或跨分支范围问题。新 EOS dual 路径为每样本 O(N) 工作及有界归约块，整数核次数、目标设备 int64 scatter/carry/除法、FTZ 和吞吐未实测，不声称加速；普通无 dual 路径增加 unpack_dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、真实 TensorBoard、第三方 PLY、正式容量长序列、全量 test_core/CLI、真实数据学习及正常 EOS、完整 P5 统一待验，EC-01 至 EC-220 所有历史有效待验（含 EC-200 未完成扩展28项）保留。后续若存在真实施工价值，优先定位 Plate 监督 custom Function 及相关数值补偿的实际方向缺陷；不以轮数替代功能。

历史 EC-220（保留）：EC-220 自主选择 EC-219 明确保留的角点 forward AD 缺口（DESIGN §1.1、§4.1、§5.2、§8.3）。基线 v4.1.219 实际 45° 旋转、extent=[1,1]、dextent=[2,0]、相对 (+,+) 角点的 x 方向：带反向图错误为 1.4142135381698608，no_grad 为 0.7071067690849304，独立双线性数学参考为后者。原 `_corner_diagonals` 的 `no_grad` 不会禁用 forward AD，导致 primal 数值补偿和 live−detach 锚各传播一次方向。`rgformer/geometry.py` 将相对/世界中面角点及实体角点原前向抽成 value 路径；仅真实相关 dual 进入 `_CornerForwardAD`，以解包 primal 的原训练图计算坐标，反向只向该 value 回传，不改变原普通非 dual 前向、VJP、高阶普通训练图或 D4 角点次序。`_corner_direction` 直接从实际 FP32 全 extent、thickness、rotation 及各方向构造 dc+1/2 Σ s_j(de_j R_j+e_j dR_j)，相对角点忽略中心，实体角点含正负法向。普通方向按轴成对归约；有限风险坐标以 2dc 作同一产品银行的一项、共享21-limb radix-2**30 精确累加（最多7项）并以 2**-299 物理单位直接最近偶数舍入，避免先减半丢位、单项溢出、跨中心/厚度抵消或半次正规项各自归零。`_SelectedGradientValues` 保留活的普通解析混合导数；无相关方向不制造零乘积，不从数值补偿反推导数。不改变正式几何定义、角点排序、网络数学、正式配置、模型参数、权重 schema 或 checkpoint 训练反向语义；无新增 FP64 生产算子、持久状态或依赖。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增3项功能专项首次全部通过（0.886秒），随后最终源码与42项直接相关既有回归同次全部通过（45项，15.791秒，0失败、0错误、0跳过，退出码0）。覆盖实际非连续 FP32 输入和 CPU BF16 autocast、带图/no_grad、相对/世界/实体角点、原 primal 逐值一致、中心/厚度单方向、无关中心方向、空板件、真实非有限、正负最小次正规、精确宽指数相消、未减半中间值超范围而末端可表示、真实最终 Inf、跨候选小分块、D4 交换与符号及独立 Fraction 最近偶数参考。普通 mixed AD 和原 primal VJP 与独立 FP64 或原普通图一致。真实 HistoryEncoder 合法线性 corner/history 投影通过近抵消角点的唯一学习 max 特征传递方向，FP32/BF16 输出与独立数学参考一致，带图/no_grad 一致、原训练反向有限。完整 TestPlateGeometry、旧历史角点池化/D4/真实学习投影、历史关系 JVP 与投影 VJP、增量 Decoder 跨步梯度、共享历史关系 checkpoint、启用/冻结 Decoder checkpoint 等价回归通过。CUDA 不可用；解释器启动时的无关 spreadsheet runtime warmup 警告未影响 unittest 退出码。

本轮自主范围为三类角点的局部 `torch.autograd.forward_ad` 及真实 HistoryEncoder 合法线性投影、固定唯一 max 分支（不启用 checkpoint）的实际 extent 方向；独立 Plate 字段方向测试不表示所有任意旋转矩阵方向均为物理可实现旋转。普通非候选 JVP 仍为 FP32 近似；候选选择自主沿用相对抵消（物理 |result|≤未减半 mass/6）、非零微小乘积（≤2×FP32 tiny）、极小末端、非有限中间结果及上 binade 判据。仅选中有限实际存储因子承诺上述角点方向数学的单次 FP32 舍入；不有限化真实非有限或不可表示最终值，不恢复上游 BF16/FTZ 已丢失位。原角点 primal、VJP 的既有数值边界保持不变；本轮不宣称新修复 primal/VJP 极端范围、所有高阶 AD、torch.func.jvp、vmap、非重入 checkpoint forward AD、默认完整 HistoryEncoder/整网或监督/采样方向已验收。新 dual 路径含展开产品银行、候选 nonzero（CUDA 可能同步）、有界整数回写及 primal 输出 clone；65536项局部工作预算不是全局内存上限，不声称加速；普通无 dual 路径新增相关字段公开 unpack_dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际整数 scatter/reduction 与半单位中点、候选资源、真实正式容量/长序列吞吐、全量 test_core/CLI、完整训练、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 均待最终集中验证。EC-01 至 EC-219 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。后续施工仍需按真实缺陷处理监督自定义算子的 forward AD 等独立范围。

历史 EC-219（保留）：EC-219 自主选择 EC-218 明确保留的空间 norm/dot 前向自动微分缺口。基线 v4.1.218 实际 dual 测试中，`spatial_norm` 和 `spatial_norm_half_units` 带反向图时报 NotImplementedError；no_grad 下 x=[1,1,1]、dx=[2**100,1,-2**100] 的范数方向错误为0（应为1/√3），`spatial_dot3(x,[1,1,1])` 的方向也错误为0（应为1）。`rgformer/geometry.py` 为普通范数与半单位范数补充解析 JVP 及真实 dual 分流，普通方向沿用原缩放范数和极小分量 VJP 算术，候选行从实际 FP32 存储因子累计 C=Σ(x·dx)、Q=Σ(x²)，复用21-limb radix-2**30 整数累加、平方比 midpoint 比较及最近偶数舍入，直接恢复 C/√Q 或选中半单位 C/(2√Q)，避免先舍入点积、方向、溢出或提前减半。三维投影新增 dual 专用解析分支，联合 da·b+a·db 的最多六个带符号乘积，复用原有选中整数乘积和恢复；普通非 dual 投影与训练 VJP 保持原图。历史中心差 low word 明确由 primal 产生并 detach，继续仅作 primal 数值修复元数据，不作为新增可微输入；JVP 与原双线性 VJP 一致。正式七维历史关系、模型参数、配置、权重 schema、几何定义、监督公式及原非重入 checkpoint 训练语义不变，无新增 FP64 生产算子、持久状态或新依赖。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增3项功能专项首次全部通过（0.881秒），随后与44项直接相关既有回归同次全部通过（47项，4.814秒，0失败、0错误、0跳过，退出码0）。范数覆盖实际非连续 FP32 输入、带图/no_grad、真实零、正负最小次正规、宽指数相消、有限输入真实最终 Inf、半单位保留可表示结果及独立240位 Decimal 数学参考；混合导数对独立 FP64 正常尺度公式通过。三维投影覆盖双方向乘积联合抵消、两个半次正规乘积联合恢复、单方向、标量和广播、分离元数据、真实非有限和真实最终溢出，并核对正常尺度 mixed AD 及 dual primal VJP。真实 Decoder 层 `HistoryAttention.relation_mask` 从实际 6D 参数化板件法向、历史中心 dual 经七维 `history_relations` 及其学习关系 MLP 得到距离和法向投影方向，FP32/BF16 偏置输出均保留正确方向；BOS 与自身关系保持零方向，原训练反向有限。完整 TestPlateGeometry、既有历史近共面与中心差尾字补偿、宽/极小点积、稀疏候选工作区、实际增量关系偏置、跨步训练梯度及 checkpoint 等价回归通过。CUDA 不可用；解释器启动时与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

本轮自主范围为共享空间范数（含三维半单位范数）和三维点积的局部 `torch.autograd.forward_ad`，以及真实 Decoder 历史关系到实际层 relation_mask 输出的链路（不启用 checkpoint），并非完整 SDPA、整网、全部监督或坐标采样方向的 forward AD 验收；不宣称 `torch.func.jvp`、vmap、非重入 checkpoint 的 forward AD 或极端高阶导数正确舍入。数值恢复仅针对选中的有限实际存储因子：相对抵消 |result|≤mass/3、非零微小项、非有限中间结果、上 binade，范数另检查丢失的 norm；选择阈值为本轮自主的保守实现细节，未选普通行维持 FP32 近似。零向量沿用原零次梯度约定，半单位标志由 primal 固定；真实非有限和不可表示最终结果不有限化，不恢复上游 BF16/FTZ 已丢失位，不改变原中心差、角点及 primal 投影数值修复范围。selected-value 修复仅保证选中有限因子的一次舍入，普通解析图仍承担 mixed AD；风险行内部的整数平方比比较、候选 nonzero 和可能的设备同步、临时张量及性能尚未目标实测，65536项分块预算不是全局内存上限；不声称加速。角点构造、监督自定义算子及其他整网 forward AD 缺口保留后续独立处理。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际整数归约与半单位中点、候选资源、正式容量和长序列吞吐、全量 test_core/CLI、完整训练、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 尚待最终集中验证。EC-01 至 EC-218 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

历史 EC-218（保留）：EC-218 自主选择 EC-217 明确保留的几何自定义算子 forward AD 缺口中的 6D 旋转参数化（DESIGN §1.1、§4.4、§8.3）。基线 v4.1.217 的实际 `rotation_6d_to_matrix` 在带反向图的 dual 调用抛出 `NotImplementedError`。`rgformer/geometry.py` 为 `_ScaledUnitize` 和 `_RotationCross` 增加 `jvp` 与真实 dual 分流（含 no_grad、无反向图）。单位化的对称 Jacobian action 复用原 `_unitize_vjp` 的三维配对行列式、近径向残差补偿及二进制物理指数回写，不从已经舍入的单位向量反推导数；原 EPS 严格退化判据和最不平行坐标轴选择仅依赖 primal，分支选定后的实际输入/可微 fallback 进入解析图。`_cross_direction` 对 `da×b+a×db` 的最多四个带符号存储 FP32 乘积联合选择，复用共享 21-limb radix-2**30 有界整数累加及 FP32 最近偶数舍入，避免两个叉积分别舍入、提前 Inf-Inf 或半次正规乘积各自归零。原普通 primal、原训练 VJP、正式旋转列轴、模型数学、配置、参数名、权重 schema 和既有 checkpoint 训练语义保持。无新增 FP64 生产算子、模型参数或持久状态。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；两项新增功能专项与33项直接相关旧回归同次全部通过（35项，4.101秒，0失败、0错误、0跳过，退出码0）。局部测试覆盖实际 FP32 非连续存储、带图/no_grad/无反向图、单方向及双方向、正负宽指数抵消、真实最终 Inf、真实非有限、正负最小次正规存储字、真实径向零、近径向 `[1,±2**-80,0]` 在 `[2**100,0,0]` 方向保留第一分量 `2**-60`、第二分量 `∓2**20`，可微 fallback、普通混合导数及独立 Fraction/FP64 参考。真实 `PredictionHeads` 使用合法无隐藏层的学习投影配置，FP32/BF16 实际输入经独立输出 Head 与 `parameterize_plate` 得到旋转矩阵，普通/平行/零 raw 的 JVP 与独立 FP64（按实际 FP32 轴选择）参考一致，带图/no_grad 逐值一致，原训练反向有限。全 `TestPlateGeometry`、增量 Decoder 的真实跨步梯度及 checkpoint 等价、预测 Head 初始化、EC-217 的 GC 两项 JVP 和 EC-215 共享激活 JVP 保持通过。解释器启动的非工程 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告未影响 unittest 退出码。CUDA 不可用。

本轮自主范围仅为 6D 旋转的局部 `torch.autograd.forward_ad` 及真实 PredictionHeads 小容量合法线性 Head 的固定分支方向；不宣称全部默认隐藏层/整网/任意几何或监督算子 forward AD、`torch.func.jvp`、vmap、非重入 checkpoint forward AD、离散分支边界的经典导数或任意极端高阶数值。单位化复用原 FP32 近似及行列式补偿边界，不承诺全域正确舍入；叉积 JVP 在非有限中间值、非零微小乘积、结果绝对值≥2**127 或相对抵消（|result|≤mass/3，自主采用对应原成对近抵消范围的保守阈值）时选择精确乘积联合恢复，仅入选有限因子承诺单次 FP32 舍入，未选普通结果保留 FP32 近似。真实非有限和真实最终溢出不有限化，不恢复上游 BF16/FTZ 已丢失位；原 primal 叉积的数值恢复范围保持不变；角点、空间 norm/dot、监督、后续几何及跨模块累积的 forward AD 尚需独立处理。叉积 JVP 新增临时产品银行、候选 nonzero（CUDA 同步可能）与复用的65536项整数分块工作预算；预算不是全局内存上限，不声称加速。无 dual 的普通无反向图路径增加公开 dual 查询。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、实际叉积/单位化存储字、整数 scatter/reduction、候选及实际工作区、正式容量资源、长序列吞吐、真实数据学习及正常 EOS、真实 TensorBoard、第三方 PLY、P5、全量 test_core/CLI/完整训练集中待验。EC-01 至 EC-217 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

历史 EC-217（保留）：EC-217 自主选择 EC-216 明确保留的 GC 含 ε 权重归一化 forward AD 缺口（DESIGN §3.2、§8.3）。基线实测 `_normalize_gc_weights` 的真实 dual 在有反向图时抛出 `NotImplementedError`；no_grad 时 w=[1,0,0]、dw=[1,0,0] 的主边方向为 9.5367431640625e-7，未保留正确 ε 残余。`rgformer/convolution.py` 为 `_GCWeightNormalization` 增加 JVP 与实际 dual 分流，保持普通前向及既有 VJP 不变。归一化雅可比非对称：JVP 为 `(dw-p*sum(dw))/D`，不能直接复用 VJP 的加权 upstream 点积。普通局部方向保留活的解析图；有限宽方向用 2**-96 工作单位控制中间范围。对选中的有限风险行，从实际存储因子共享累计 W=sum(w)、T=sum(dw)，按 `dw_i*(W+EPS)-w_i*T` 在 2**-298 整数单位构造精确有符号分子，复用既有 EPS 拆字、存储 FP32 D=EPS+sum(w)、radix-2**30 累加及除 D**2 最近偶数舍入。W/T 分别使用10/12 limb 有界质量，22 limb 分子容纳最宽方向和安全 scatter 下标；按原65536项工作预算分行与分邻边块，无 K×K Jacobian 或新增 FP64 生产算子。修复值与解析图分离，普通 mixed AD 保持两因子依赖；无效方向先 mask，真实非有限不进入整数恢复。主边 JVP 恢复为约 9.99998e-7，宽方向相消和方向和超范围也保留可表示最终结果。原正式公式、配置、模型参数、权重 schema、训练 VJP 与 checkpoint 语义不变。同时发现输入包 VERSION 为4.1.216、`rgformer.__version__` 仍为4.1.215，本轮两处同步为4.1.217。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CPU线程2，新增2项功能专项及18项直接相关旧回归同次全部通过（20项，2.543秒，0失败、0错误、0跳过，退出码0）。独立 Fraction 最近偶数参考核对选中行实际 FP32 存储值，覆盖正负方向、2**100 宽跨度相消、有限最大值方向和超范围、次正规尾、零权重、无效 NaN 方向、全空行、非连续分组/广播 mask、强制跨行与邻边分块、带图/no_grad/无反向图。独立 FP64 参考验证普通 reverse-on-forward mixed AD 的权重与方向依赖；空轴与真实非有限传播通过。真实分组 GeometryConvolution 经学习 edge logit、Sigmoid、含 ε 归一化、固定消息、尺度融合与输出投影，在 FP32/BF16、正负方向、两种 chunk、no_grad 与带图模式得到独立 ε 导数参考，NaN padding 与全空样本隔离，普通训练反向有限。旧 GC 精确 VJP、真实分组边梯度、直接公式、GC/CGC 消息及 CPU BF16 和共享加权/Softmax JVP 回归通过。解释器启动时与工程无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响 unittest 退出码。

自主范围为 GC 权重归一化和固定几何真实分组 GC 的局部 `torch.autograd.forward_ad` 特征方向（不启用 checkpoint）。选择条件为方向最大幅值≥2**96、方向和或残差相对抵消（32×FP32 epsilon）、非有限中间结果、极小/上界结果及极小竞争项；仅入选且满足有限非负权重、有限方向、有限存储 D 的行承诺上述数学分子的单次舍入。普通未选行仍为 FP32 近似；不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，不承诺宽/极端混合高阶导数正确舍入。现有 VJP 的 `_RepairedGCWeightVJP` 仍无独立 jvp，故不宣称 forward-over-reverse、任意整网 forward AD、几何/监督自定义算子、离散索引微分、非重入 checkpoint forward AD、torch.func.jvp 或 vmap 支持。新增 JVP 候选选择、索引 nonzero（目标设备同步可能）、22 limb 工作区和整行方向/修复银行的实际资源成本待测；65536项为局部工作预算非全局内存上限。无 dual 且无反向图路径新增公开 unpack_dual 查询，不宣称加速。CUDA 不可用；目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、整数 scatter/reduction、正式容量资源、长序列吞吐、真实数据学习与正常 EOS、真实 TensorBoard、第三方 PLY、P5 实测、全量 test_core/CLI/完整训练均待最终集中验证。EC-01 至 EC-216 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留；不要求用户逐轮分散验证。

历史 EC-216（保留）：EC-216 自主选择 EC-215 明确保留的共享池化 forward AD 缺口。基线 v4.1.215 实测 `masked_mean`、`masked_mean_std`、`four_corner_mean` 在有反向图的实际 dual 调用均报 `NotImplementedError`；在 no_grad 下，对原始特征 [2,-2,0,0] 的全一方向，三种均值方向原返回0（正确值1）。`rgformer/components.py` 为 `_PooledMean` 与 `_PooledMeanStd` 补齐局部 JVP 和实际 dual 分流（含 no_grad），均值方向复用原 FP32 稳定归约、实际 count 和 D4 对角树；标准差方向先按解析式 `sum((x-mean)*dx)/(sqrt(n)*||x-mean||)` 在独立二进制方向工作单位内计算，异常行回读原始存储的特征及方向。`rgformer/_fp32_words.py` 复用原13/21-limb radix-2**30 累加及方差整数构造，流式精确累计 Sx、Sd、Qxx、Qxd，构造 `C=n*Qxd-Sx*Sd` 和 `V=n*Qxx-Sx**2`，用原 VJP 的有符号平方比 midpoint 搜索（抽为共享函数）对 `C/(n*sqrt(V))` 作一次 FP32 最近偶数舍入。真实常值、单 token 和全空行 std 方向为零；真实非有限不进整数恢复；NaN padding 从两银行隔离。通过 `_SelectedGradientValues` 保持活的解析混合导数图；普通前向及现有 VJP 算术、D4 语义、模型数学、配置、参数和权重 schema 保持，无新增 FP64 生产算子或持久状态。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与33项直接相关回归同次全部通过（35项，28.733秒，0失败、0错误、0跳过，退出码0）。独立 Python 整数 midpoint 参考核对实际存储 FP32/BF16 的宽幅混合方向、极小残差、正负次正规及 ties-to-even、原始方差低于 FP32 范围、有限最大值、真常值与全空；非连续分组、实际 mask 孔、强制跨行/term 分块、no_grad/带图/无反向图、GC 形状广播 count、D4 均值方向和普通解析方向均通过。独立 FP64 参考验证实际 mixed AD 依赖两原始银行。真实 ECA 与含 GELU 隐藏层 MLP ChannelAttention 从实际输入 dual 出发，四个 2**100 量级方向抵消后向另一特征通道传递真实 1/3（ECA）及 1/6（MLP）门控导数，FP32/BF16、no_grad、NaN padding 与全空样本均通过，正常训练反向有限。旧独立/联合 std VJP 的逐位测试、真实 CA/GC 门控、四角历史特征、Geometry EMA、既有 checkpoint 训练反向和 Encoder/双记忆/增量 Decoder CPU BF16、观测融合及共享激活 JVP 回归保持通过。CUDA 不可用；解释器启动时与项目无关的 spreadsheet runtime warmup 警告未影响 unittest 退出码。

本轮自主范围为共享特征池化及真实 CA 的 `torch.autograd.forward_ad` 局部特征方向，非整网任意配置、坐标/离散采样索引、非重入 checkpoint forward AD、`torch.func.jvp` 或 vmap 的验收。其他自定义几何、GC 权重归一化、监督算子仍有局部 JVP 缺口，不宣称整网 forward AD 已支持。std JVP 的候选沿用现行二进制工作单位（绝对 frexp 指数阈值32、范围[-96,96]），并以32×FP32 epsilon 相对抵消、末端极小/上 binade、非有限中间结果或丢失 norm 为自主选择的保守触发；仅入选有限存储因子保证单次正确舍入，未选行维持 FP32 解析近似。不承诺任意极端高阶导数、已丢失 BF16/FTZ 位、极大实际 count 下原 FP32 均值 count 近似或跨模块累计恢复；真实非有限沿解析传播。JVP 增加方向工作银行、候选 nonzero、整数累加和 midpoint 搜索（设备同步可能）；65536项分块是局部工作预算而非全局内存上限，无 dual 路径新增公开 unpack_dual 查询，不声称加速。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、存储字、整数 scatter/reduction、实际方向与设备资源、正式容量与长序列吞吐及真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-215 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

历史 EC-215（保留）：EC-215 自主选择 EC-214 明确记录的默认 GELU 隐藏层 forward AD 阻塞，并同时补齐同一共享逐元素激活接口的五种自定义算子。基线 v4.1.214 实测 `_LearnedGELU`、`_LearnedSiLU`、`_LearnedTanh`、`_LearnedGateSigmoid`、`_FP32Softplus` 在带反向图的实际 dual 调用均抛出 `NotImplementedError`。`rgformer/components.py` 抽取五个局部对角 Jacobian action，原 VJP 与新增 JVP 共用原有解析算术：GELU/SiLU 驻点局部恢复、负尾分解指数、tanh 饱和 sech²、sigmoid 有界平方根因子及 Softplus 默认阈值/上侧补量。每个自定义 Function 保存 forward AD 所需的实际存储输入，不从舍入后的饱和输出反推斜率；共享 `_activation_needs_analytic_ad` 在有真实 dual 时即使无反向图或 no_grad 也走稳定局部导数。普通前向仍使用原 native 算子，普通 VJP 保持原算术和 grad-mode 分支，保持特征 FP32/BF16 边界及显式 FP32 Softplus 语义。原模型数学、正式配置、参数名、权重 schema、采样与训练链路不变，无新参数/持久状态、无新增 FP64 生产算子或 CUDA 主机同步。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，新增2项功能专项与48项直接相关回归同次全部通过（50项，8.524秒，0失败、0错误、0跳过，退出码0）。局部测试使用真实 FP32/BF16 非连续特征、正负大方向、GELU/SiLU 最近驻点存储值、饱和尾部、真实零、非有限传播、native primal 逐值不变、no_grad/无反向图及独立 FP64 mixed AD 参考；原 tanh 在 grad-enabled 与普通 VJP 的良态区使用不同等价公式，初次新增专项的跨模式逐值比较出现约1.52e-7相对差异，改为同一 create_graph 模式逐值比较，独立参考仍保留，未修改原 tanh 数学。真实 `ObservationMemory` 用默认 `fusion_hidden_dims=[128]` 和 `activation=gelu`，从真实 stage 特征 dual 经过独立投影、采样、两点插值、缺失层 mask、GELU(-8/-2) 隐藏层、学习 logits、共享 Softmax/加权融合及可选输出归一化，含 NaN padding 与全空样本；CPU FP32/BF16 对独立解析 GELU 方向和存储精度下的双 bank 参考通过，no_grad 的整段特征 JVP 与带反向图的结果逐值一致，训练反向有限。原 EC-214 的22项回归全部保留通过，另覆盖既有激活驻点/尾部、MLP/SwiGLU、GroupResidualGate、结构记忆参考更新、Decoder 因果缓存、真实 Hungarian 几何及 EOS Softplus 监督与非重入 checkpoint 的训练反向。CUDA 不可用；无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响退出码。

本轮的自主范围是五个共享逐元素激活的 `torch.autograd.forward_ad` 局部方向，以及默认隐藏宽度/激活的小容量真实 ObservationMemory 固定几何特征方向（`use_checkpoint=False`）；不是正式全部容量或整网任意配置 forward AD 验收，不宣称 `torch.func.jvp`、vmap、坐标/离散采样索引方向、非重入 checkpoint 的 forward AD 或剩余池化/其他自定义算子已支持。原 VJP 的工作区、指数/驻点阈值、原生前向舍入及有限数值保护边界保持；JVP 复用同一 FP32 近似公式，非全域正确舍入，不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，也不承诺任意极端高阶导数。新增保存是对同一输入的 forward AD 引用，普通无 dual 反向路径短路；无反向图普通前向增加公开 unpack_dual 查询的 Python 开销，未声称性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备激活/erfcx/exp、实际 affine 舍入及默认容量资源、长序列吞吐和真实工业数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-214 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。EC-214 所记五种激活缺少 jvp 及默认 GELU 隐藏融合阻塞在本轮上述范围内解除，其他边界不取消；不要求用户逐轮分散验证。

历史 EC-214（保留）：EC-214 自主选择 EC-213 已记录的 Observation Memory 前向自动微分阻塞。基线 v4.1.213 在带反向图的实际 `fp32_softmax` 和 `fp32_weighted_sum` 上分别触发 `NotImplementedError`（未实现 `jvp`）。`rgformer/components.py` 抽取 `_softmax_jacobian_action`，使原 VJP 与新增 JVP 共用同一个对称 Softmax 雅可比动作，保持原生 FP32 概率、中心化、宽范围、微小竞争、整数残差及选中值写回规则；补齐原生支持的标量轴行为。加权特征聚合新增 `_weighted_sum_direction`，按 `sum_k(dw_k*m_k+w_k*dm_k)` 实现双线性 JVP：单方向复用原精确异常归约，双方向对实际存储的两个因子对联合选择并复用有界整数分块累加，避免分别舍入、提前溢出或半次正规乘积丢失。不物化未传入的方向，保留静态插值权重语义；真实非有限因子沿原表达式传播。两个包装器识别实际 dual，故无反向图或 no_grad 时也能正确执行局部 JVP；无 dual 的普通前向、已有训练反向及 checkpoint VJP、模型结构、数学、正式配置和权重 schema 均不变。没有新增 FP64 生产设备算子、持久状态或新参数。

实际 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、Torch CPU 线程2：新增3项功能测试与19项直接相关旧回归同次全部通过（22项，7.397秒，0失败、0错误、0跳过，退出码0）。基线 `[0,-40]` Softmax 在切向 `[1,-1]` 时异常，现恢复交替约 ±8.4967e-18；联合加权 JVP 的两个有限因子乘积可单独超 FP32，实际例 `w=[.5,.5]`、`dw=[2**40,-2**40]`、`m=[[2**100,2**60],[2**100,2**60]]`、`dm=[[1,-2],[1,-4]]` 的真实结果 `[1,-3]` 已逐值恢复。两项各为半个最小次正规数的乘积联合恢复正负最小次正规 FP32 存储字。覆盖非末轴、非连续布局、实际 FP32/BF16 Softmax、零权重、空轴、真非有限、no_grad、live 混合导数及真实双 bank。真实 `ObservationMemory` 测试从编码器特征银行注入 dual，经实际采样、两点插值、缺失层 mask、饱和学习融合、独立粗投影、可选 output LayerNorm 得到实际细粗输出；有 NaN padding 与全空样本，CPU FP32/BF16 对独立 FP64 公式通过，普通训练反向也保持有限。该测试使用合法 `fusion_hidden_dims=[]`、`use_checkpoint=False`。首次22项回归有1项旧测试导入基线已不存在的 `_ExactSoftmaxGradient`，将其改为现行 `_SelectedGradientValues` 后，原 Fraction 参考、分块与 AD 断言全部保留且通过。原有 Encoder、双记忆、增量 Decoder BF16 训练回归及 checkpoint 回归通过。解释器无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告不影响最终 unittest 退出码。

本轮范围为两个共享显式 FP32 算子的 `torch.autograd.forward_ad` 局部 JVP 与合法线性 fusion 的真实 Observation Memory 特征方向；不宣称正式默认 `fusion_hidden_dims=[128]` / GELU 或整网任意配置已经支持 forward AD。现行 `_LearnedGELU` 等自定义激活、池化及其他算子尚缺局部 JVP，默认隐藏激活路径及更完整 forward AD 需后续按真实缺陷处理；不宣称 `torch.func.jvp`、vmap、坐标/采样索引微分或非重入 checkpoint 的 forward AD 支持。双方向候选沿用共享归约的全微小存储因子与32×FP32 epsilon 相对抵消/非有限中间结果判据；仅入选实际存储因子的一次精确舍入，不是全域精度保证，原 Softmax 的存储概率和各候选边界均沿用，上游 BF16/FTZ 已丢失位、未选残差、任意高阶极端数值、真实最终超范围均不作有限化。新增 JVP 的两个乘积银行、候选索引、65536项分块整数恢复的工作量和可能的 CUDA nonzero 主机同步待实测；分块预算非全局内存上限。无 dual 普通路径增加公开 dual 状态检查的 Python 开销，未宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字、设备整数累加、正式容量 allocator 峰值与长序列吞吐、真实工业数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-213 的全部历史有效待验（含 EC-200 未完成扩展28项回归）保留。EC-213 中 Softmax/加权聚合未实现 jvp 的阻塞由本轮在上述范围内解除，其他历史边界不取消；不要求用户逐轮分散验证。

历史 EC-213（保留）：EC-213 自主选择 EC-212 明确保留的 affine 局部 JVP 后乘范围缺陷。`rgformer/components.py::_layer_norm_post_affine` 在已选保护行的无 affine 裸导数非有限或非正规时，分离有限实际存储 numerator、denominator 与输出学习权重的正常二进制工作单位，组合整数指数后回写物理值。保持 JVP=weight*J(x)*dx 的正确权重位置，不将其误写为 VJP 的 J(x)*(weight*dx)。常值行复用 EC-211/212 有界整数中心化恢复器，将每通道输出权重的存储 mantissa/指数并入末端物理回写，包括混合宽指数中心化及局部非有限权重的原传播；径向恢复在裸物理和不正常时对横向与 epsilon 径向分量分别作输出权重范围保护。保留原生普通行、前向、训练 VJP、学习 affine 参数 VJP、参数切向和 bias 切向的原解析规则、配置、模型数学、权重 schema。未新增 FP64 生产设备算子或持久状态。仅 affine JVP 增加计算，复用原有候选 nonzero。

基线 v4.1.212 实测 x=[65536]*4、eps=1e-5、dx=[2**125,-2**125,2**125,-2**125]、w=[2**-80]*4 的实际 LayerNorm 局部 forward AD 返回交替 Inf；新版使用等幅正/负及零输出权重的定向反例，恢复前两通道 +1.1126275989045248e16，第三通道真实零，第四通道 w=1 的真实最终 -Inf；独立 Decimal 220位公式前两通道转 FP32 为 +1.1126274915303424e16。另实测非恒值 x=[1e20,-1e20,1e20,-1e20]、dx=[2**-125,2**-125,-2**-125,-2**-125]、w=[2**120]*4 修复后横向幅度 3.124999900829758e-22，与独立参考相同；相同 x、dx=[1,-1,1,-1] 的 epsilon 径向幅度 1.329227947051076e-29，与独立参考相同。最终新增专项对二进制精确非恒值输入和实际 CPU BF16 同样通过。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项与 EC-212 的24项直接相关回归同次全部通过（26项，6.930秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/CPU BF16、正负和零输出权重、真实最终 Inf、非连续特征、常值行混合方向和 CPU 次正规输入、强制跨分块、非恒值横向下溢、epsilon 径向下溢、真实零、非有限方向隔离、普通 native JVP 逐值不变、真实 weight/bias dual 和普通 live 混合导数、实际 Observation Memory 细粗独立学习投影的输出归一化边界局部 JVP 及 NaN padding；既有实际训练反向、非重入 checkpoint/RNG、Encoder/双记忆/增量 Decoder CPU BF16 回归保持通过。CUDA 不可用。解释器启动时出现与项目无关的 spreadsheet runtime warmup 警告，不影响 unittest 退出码。

本轮只修复 EC-203/204 已选保护行的 affine 局部 JVP 输入导数后乘范围。FP32 正规范围边界和 [-120,120] 正常二进制单位为自主选择，常值整数恢复沿用宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 和65536项分块工作预算；倒数与权重 mantissa 相乘仍为 FP32 近似，不保证全域正确舍入。非候选行的原舍入、非恒值混合方向在工作中心化中已丢失的低位、带外径向抵消、极端 epsilon、径向与横向分别回写后抵消、weight/bias 参数切向间最终加法范围、任意极端高阶导数、前序 BF16/FTZ 已丢失位、native/保护参数梯度合并及跨模块/样本累计不在恢复承诺内。实际端到端 Observation Memory forward AD 探测遇到既有 `_FP32Softmax` 未实现 jvp 的 NotImplementedError，本轮不改另一算子；真实双 bank 专项是在实际投影后 LayerNorm 输入边界注入 dual，不是整网 forward AD。非重入 checkpoint 的训练反向已有回归通过，不宣称 checkpoint 支持 forward AD。目标 Windows/Python3.11/CUDA BF16、FTZ、设备实际存储/回写、整数 scatter/reduction、候选同步与工作区、正式容量资源及长序列吞吐、真实数据学习集中待验；候选分块预算非全局内存上限，不声称加速。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-212 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

历史 EC-212（保留）：EC-212 自主选择修复 EC-211 明确记录的同号混合近中心抵消缺陷，并覆盖舍入后看似恒定的 affine 方向。在 `rgformer/components.py::_layer_norm_constant_recovery` 保留 EC-211 异号宽范围候选，新增实际保护常值特征行中的近均值候选：以已经二次中心化的工作 tangent 最小绝对值与同一工作单位的方向峰值比较，阈值为 64×FP32 epsilon；对有 affine 的行检查原始实际存储 g 与 w 是否跨通道变化，不把舍入后的恒定乘积误判为真实恒定方向。继续从原始 FP32 存储因子精确累积 `C*h_i-sum(h)`（h=g 或 g*w），复用 EC-211 的 21-limb radix-2**30 分块及标准差指数/倒数 mantissa 物理回写，通过 `_SelectedGradientValues` 保留原 live 解析图。真实恒定精确乘积保持零，真实超范围保留 Inf，非有限原始因子不恢复。前向、原生普通行、非候选保护行、原有 EC-209/210/211 保护、学习 affine 参数 VJP、配置、模型数学、参数名及权重 schema 不变；没有新增 FP64 生产设备算子、持久状态、候选 nonzero 或主机同步调用。

基线 v4.1.211 实测无 affine，x=[65536]*4，g=[2**90,1,2**89,2**89]，原最后两通道 VJP=[0,0]，本轮恢复 [-79.05694580078125,-79.05694580078125]，独立 Decimal 200 位物理公式转 FP32 为 [-79.05693817138672,-79.05693817138672]；全负方向符号反转。有 affine 时 g=[1048576,1048576.125,1048576,1048576]，w=[1,1-2**-23,1,1]，旧整行 VJP 为零，修复后为 [1.178040292870719e-06,-3.534120878612157e-06,1.178040292870719e-06,1.178040292870719e-06]，与独立参考 [1.1780401791838813e-06,-3.5341206512384815e-06,1.1780401791838813e-06,1.1780401791838813e-06] 一致到 FP32 舍入误差。实际 BF16 可存储 g=[128,129,128,128] 与 FP32 学习权重 w=[1,float32(128/129),1,1] 的旧乘积均舍入为128；新 VJP 恢复约 [3.769729e-05,-1.130919e-04,3.769729e-05,3.769729e-05]，并通过真实双 bank 梯度验证。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项及 EC-211 的22项直接相关回归同次通过（24项，14.742秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16（混合精度 FP32 affine）、4/5通道、非连续布局、同号正负宽指数、舍入后恒值的 affine 乘积、真实精确恒定乘积、原始配对乘积超 FP32 且最终部分真实 Inf、强制跨分块、真实零、非有限隔离、普通 native 输入 VJP 逐值不变、no_grad、live 上游混合导数、无 affine 局部 JVP、真实 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及原 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际 unittest 退出码。

新增候选仅作用于 EC-203/204 已选择的真实常值特征行，64×FP32 epsilon 为自主选择的保守相对抵消判据，沿用 EC-211 宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 及65536项分块工作预算。对入选实际存储因子精确累计整数中心化分子，标准差倒数 mantissa 仍为 FP32 近似；不保证全域正确舍入、带外残差、非恒值行、此前投影/BF16/FTZ 已丢失位、极端 epsilon、任意高阶数值、有 affine 局部 JVP 后乘范围、native/保护参数梯度合并或跨模块/样本累计。增加逐行选择计算并可能扩大既有紧凑候选索引及整数工作区；复用原 nonzero（CUDA 仍可能同步），工作预算非全局内存上限，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备整数 scatter/reduction、实际存储位及 frexp/ldexp、候选同步和工作区、默认容量资源/长序列吞吐、真实整网训练及数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-211 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

历史 EC-211（保留）：EC-211 自主选择修复 EC-210 已记录的混合宽指数方向遗留缺陷，限定在 EC-203/204 已选保护分支的真实常值特征行。共享 `rgformer/components.py::_layer_norm_constant_recovery` 从原始存储 FP32 上游 g（有 affine 时同时读取实际学习权重 w）恢复 h_i=g_i 或 g_i*w_i 的精确带符号整数乘积。利用常值行的解析 Jacobian `(C*h_i-sum(h))/(C*sqrt(eps))`，每行仅精确累计一次 sum(h)，复用21-limb radix-2**30 累加器，在有界 lane 块中构造 C*h_i-sum(h)，将工作标准差的二进制指数与正常 reciprocal mantissa 直接作用于整数分子，避免共同工作单位或中心化先丢失低位，以及先舍入中心化分量再由 epsilon 放大。通过 `_SelectedGradientValues` 保留原 live 解析 VJP/混合导数图。非候选保护行、原生普通行、前向保护选择、EC-209 径向及 EC-210 全微小方向恢复、学习 affine 参数归约均保留，不新增 FP64 生产设备算子、持久状态、配置或参数；共享 Encoder/双记忆/Decoder 调用、数学、参数名及权重 schema 不变。

基线 v4.1.210 实测无 affine RangeSafeLayerNorm(4)，x=[1e8]*4、eps=1e-5、g=[1e30,1,-1e30,0]：旧小通道 VJP 为 [316.227783203125,0]，修复后为 [237.17083740234375,-79.05694580078125]；独立 Decimal 180位物理公式转 FP32 为 [237.1708221435547,-79.05693817138672]，均在正常 FP32 舍入误差内。另实测 g=[2**120,2**-149,-2**120,2**-149] 的两个小通道修复后为 2.214051573633211e-43，与独立参考的 CPU FP32 字相同；两大通道真实超范围仍为正负 Inf。新增专项覆盖 affine 原始配对乘积超 FP32 及混合工作单位丢位后的小通道恢复，未将真实最终超范围裁剪为有限。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项功能专项与 EC-210 的20项直接相关 CPU 回归同次全部通过（22项，4.575秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16、4/5通道、非连续布局、正负混合宽指数、原始 affine 因子对、真实最终 Inf、CPU 次正规字、强制跨分块、真实零和非有限隔离、普通 native 行逐值不变、live 上游混合导数、无 affine JVP、实际 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及既有 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响 unittest 结果。

本轮仅恢复保护分支真实常值行中实际有限工作方向同时含正负且最小幅度不超过峰值 2**-16 的混合范围情形；宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 是自主选定的保守实现边界。整数中心化分子对实际存储原始因子精确；倒数 mantissa 仍为 FP32 近似，不宣称对真实 sqrt(eps) 全域正确舍入。非候选/非恒值行、同号混合近中心抵消、极端 epsilon、前序 BF16/FTZ 已丢失位、任意高阶数值、affine 参数的 native/保护分支合并及跨模块/样本累积不在本轮恢复承诺内。新增逐行选择与一次 nonzero 紧凑索引（CUDA 可能额外同步，即使无候选），使用65536项工作预算的分块整数处理，但候选索引、非连续银行复制、整数 limb 临时量及修复值列表不是全局内存上限。不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及设备整数 scatter/reduction、frexp、候选同步和实际工作区、正式容量与长序列吞吐、真实整网训练和数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-210 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

历史 EC-210（保留）：EC-210 自主选择修复 EC-209 已明确记录的微小工作方向边界：共享 `_layer_norm_work_direction` 对全微小、非零且有限的实际 FP32 工作方向（frexp 指数≤-64）增加正常二进制工作单位，目标工作指数 -32，最多放大120位；保留 live 方向，先完成中心化、径向投影、逆标准差及 EC-209 epsilon 径向恢复，再组合 affine/方向/特征指数回写。普通方向原计算顺序保持，原生普通行及前向保护选择不变。联合物理指数可低至 -360，使用最多三个正常二进制因子，微小方向延后主要衰减，减少提前次正规舍入。不新增 FP64 生产算子、持久状态或候选主机同步；原共享 Encoder/双记忆/Decoder 调用、模型数学、配置、参数名和权重 schema 保持。

基线 v4.1.209 实测无 affine LayerNorm，x=[1e8,1e8+128,1e8,1e8+128]，g=[-1e-25,1e-25,-1e-25,1e-25]：旧 VJP 全零；本轮恢复交替正负约 3.814697277721698e-36，与独立 Decimal 180位物理 Jacobian 转 FP32 一致。常值 x=[1e8]*4、g=[2**-149,0,0,0]：旧结果 [4.428103147266422e-43,0,0,0]；修复后 [3.3210773604498165e-43,-1.1070257868166055e-43,-1.1070257868166055e-43,-1.1070257868166055e-43]，与独立参考的 FP32 存储字逐位一致。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项实际功能测试与 EC-209 的18项直接相关回归同次通过（20项，6.330秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/BF16、非连续布局、正负微小径向及常值中心化、真实零方向、普通 native 行精确不变、真实非有限隔离、no_grad、live 上游混合导数、无 affine JVP、CPU 次正规字、联合三工作单位下的真实零、实际 Observation Memory 细粗独立学习投影、输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，及既有 Encoder、双记忆、增量 Decoder CPU BF16 回归。CUDA 不可用。无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响实际 unittest 结果。

本轮仅扩展已选保护行的全微小工作方向，-64、-32、120位为自主选定的保守工作边界。不保证混合宽指数方向的小分量、已丢失的 affine 乘积/FTZ 位、极端 epsilon、任意高阶或最后次正规值的全域正确舍入；原 EC-209 候选条件、整数恢复器资源边界及非候选径向残差限制仍有效。增加逐行指数筛选、物理尺度和逐元素乘法，未声称性能提升；目标 Windows/Python3.11/CUDA BF16、FTZ、存储字/frexp/ldexp、实际长序列及正式容量资源、整网训练与真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5。EC-01 至 EC-209 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

历史 EC-209（保留）：EC-209 自主选择修复 EC-208 已记录的保护行近径向抵消缺陷，不扩展 LayerNorm 前向保护行选择。共享 `_layer_norm_work_direction` 保留普通结果，对有限、严重抵消且工作尺度满足边界的行紧凑选择，在实际存储的缩放特征 v 与方向 h 的两个特征极值锚点之间作 h=r+a*v+常数的分解；横向残差分子使用六项带符号存储 FP32 乘积的精确累加与一次 FP32 舍入，复用原分块整数恢复器，保持 live 解析表达式；独立计算 epsilon 径向分量，将 epsilon、特征单位的三次幂、方向单位及 affine 单位的指数联合回写，不以舍入后 1-mean(n*n) 作为真实非零径向因子。原前向、普通 native 路径、非候选保护行、已有 affine 输入/参数 VJP、配置、参数名、权重 schema 与模型数学保持；共享 Encoder、双记忆、Decoder 调用点无需改动，无新增 FP64 生产设备算子或持久状态。

基线 v4.1.208 实测 RangeSafeLayerNorm(4)，x=[1e20,-1e20,1e20,-1e20]，默认 weight=1、bias=0、eps=1e-5，g=[1e38,-1e38,1e38,-1e38]：原输入 VJP 全零；独立解析物理值幅度约 9.999999079059416e-28，现恢复交替正负幅度 9.999998346522067e-28。原归一化方向舍入为 ±1 后，径向投影丢失了非零 epsilon 导数。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-208 的16项直接相关 CPU 回归同次全部通过（18项，3.980秒，0失败、0错误、0跳过，退出码0）。覆盖正负纯径向、非对称多值、近径向非零横向残差、公共偏移、非连续实际 FP32/BF16、真实常方向零、真实非有限隔离、no_grad、live 上游混合导数、无 affine 局部 JVP、实际 Observation Memory 细粗独立投影及学习 affine 梯度、NaN padding、非重入 checkpoint/RNG，以及 EC-203–208、Encoder/双记忆/增量 Decoder CPU BF16 既有回归。CUDA 不可用。与项目无关的 spreadsheet runtime 启动警告和 Torch JIT 弃用警告不影响上述 unittest 结果。

本轮仅恢复 EC-203/204 已选保护行中实际存储工作方向的严重径向抵消；64*FP32 epsilon 相对抵消筛选、中心方向幅度>=2**-64、缩放特征跨度与工作标准差>=2**-16 为自主选择的保守工作边界。六乘积行列式对已存储工作因子精确累加一次舍入，不保证原始未缩放因子的全域精确性、已丢失的 affine/FTZ 位、极端中心化残差、非候选普通行、极端 epsilon、任意高阶方向、物理两分量分别超范围后的抵消或最终次正规一次正确舍入。新增逐行候选选择和一次 nonzero 紧凑索引，CUDA 可能产生主机同步（无候选时亦可能），只在候选中 gather 工作银行并复用65536项预算的整数分块恢复；索引与候选银行不是全局内存上限。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及 frexp/ldexp、实际整数工作区、候选同步、正式容量峰值与长序列吞吐、整网真实训练及全部历史有效待验统一执行，不声称加速。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard 或第三方 PLY；EC-01 至 EC-208 的全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

历史 EC-208（保留）：EC-208 自主选择修复 EC-206/207 已记录的保护行输入反向范围遗留问题：有限微小上游 g 与学习 affine 权重 w 的乘积在进入归一化 Jacobian 前下溢，即使真实物理输入 VJP 可表示也会错误清零。保留原前向、保护行选择、普通 native 路径、EC-206 宽乘积保护与 EC-207 参数 VJP。对有限且实际非零配对指数峰值<=-120 的全微小行，在乘积形成前分配正常二进制工作单位放大两个 live 操作数，工作指数目标 -32、总放大最多120位；中心/径向投影及逆标准差完成后才联合回写物理指数。零配对的全部放大分配到零操作数，避免其任意大有限另一因子产生假 0*Inf；真实非有限行不修补。保留原参数名、权重 schema、模型数学、配置及 live 混合导数，不新增 FP64 生产计算、持久状态或额外设备主机同步。

基线 v4.1.207 实测 RangeSafeLayerNorm(4)，x=[1e20]*4，w=[2**-80]*4，g=[2**-70,-2**-70,2**-70,-2**-70]，默认 eps=1e-5：原输入 VJP 为全零。本轮恢复 [±2.2141e-43] 交替符号，CPU FP32 存储正幅度字为158，负幅度字为0x8000009e，与独立 FP64 公式 g*w/sqrt(eps) 转 FP32 的各字一致。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-207 的14项直接相关回归同次全部通过（16项，5.349秒，0失败、0错误、0跳过，退出码0）。覆盖原错误零、正负方向、真常值和近常值、非连续布局、实际 FP32/BF16 特征和 affine 存储、零方向、零配对的大有限另一因子、真实非有限上游、普通 native 行前向与输入 VJP 逐值不变、no_grad、live 混合导数，真实 Observation Memory 细粗双 bank 学习型投影的输入/权重/bias 梯度、NaN padding、非重入 checkpoint/RNG、原 EC-203–207 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际测试或退出码。

本轮仅恢复 EC-203/204 已选保护行中的全微小有限 affine 输入方向；-120、-32 与最多120位是自主选定的保守工作边界，不是全域正确舍入保证。混合大/小配对指数行的极小项、缩放前已被 FTZ 或投影丢失的存储位、极端近中心/径向抵消、次正规末端二次舍入、最终超 dtype 范围、任意高阶方向、极端 epsilon、原 native 与保护分支参数梯度合并及跨模块/样本累积不在本轮恢复承诺内。增加存储非零位判断、带符号工作指数及零配对选择等向量算子和临时量；不新增候选主机同步，但 EC-207 原参数候选同步仍在，目标 Windows/Python3.11/CUDA BF16、FTZ、frexp/ldexp/存储位、设备最终次正规回写、实际投影梯度、正式容量 allocator 峰值和长序列吞吐集中待验，不声称加速。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-207 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中保留，不要求用户逐轮分散验证。

历史 EC-207（保留）：EC-207 自主选择修复 EC-206 已记录的保护分支学习 affine 参数 VJP 缺陷：有限上游与归一化特征的逐项乘积、token 归约可提前溢出、下溢或吞掉抵消残差。保留原前向、逐行选择、输入 VJP、局部 JVP、普通 native 路径及原 affine 参数名；对选中异常通道从实际存储 FP32 上游和归一化因子复用21-limb有符号精确乘积累加与一次 nearest-even 舍入，bias 使用单位因子。保留未选通道原 product/sum_to_size 归约顺序及 live 混合导数图；正式数学、模型、配置及权重 schema 不变。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项功能专项与 EC-206 的12项直接相关回归同次全部通过（14项，5.769秒，0失败、0错误、0跳过，退出码0）。覆盖有限逐项乘积溢出、有限 bias 抵消、FP32 次正规乘积联合一次舍入、非连续双 token 轴、实际 FP32/BF16、冻结 weight、bias=False、真实非有限和真实最终溢出、普通通道原归约及原生普通行、live 混合导数、真实双 bank 学习参数与独立投影、NaN padding、非重入 checkpoint/RNG、原 EC-203–206 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际测试或退出码。

仅对保护分支中选中的有限实际存储 FP32 因子收缩保证一次 nearest-even 舍入；不恢复原归一化因子自身舍入误差、未选普通通道、原 native 与保护分支的独立参数梯度合并、跨模块/跨样本参数累积、输入 VJP 的其他极端方向、任意阶高阶数值或后续 BF16/FTZ 消费。候选为全微小且有非零存储因子对，或多 token 的非有限中间归约/强抵消（32*FP32 epsilon 相对绝对和）；真实非有限因子保留原传播，真实最终超范围保留 Inf。新增逐通道候选判断及一次共享 nonzero 索引提取（CUDA 可能引入设备主机同步，即使无实际候选），有候选才展开 token 银行并复用65536项分块整数累加；此预算非全局内存上限。目标 Windows/Python3.11/CUDA BF16、FTZ、实际设备回写、候选同步/工作区、正式容量资源/吞吐及全部历史有效待验继续集中验收，不声称加速。本轮未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-206 的历史有效待验（含 EC-200 未完成的扩展28项回归）保留，不要求用户逐轮分散验证。

历史 EC-206（保留）：EC-206 自主选择修复 EC-205 已记录的保护行中有限上游 g 与学习 affine 权重 w 的乘积提前溢出缺陷。保持原前向、逐行选择、普通 native 路径、原 epsilon 和 affine 参数名；按实际配对指数选择候选，在形成乘积前以分配到两个 live 操作数的二进制工作单位缩放，完成中心/径向投影后联合恢复物理指数，避免先形成超 FP32 的 g*w 或总工作乘数。保留学习参数 VJP、局部 JVP 和混合高阶图；原正式数学、模型结构、配置及权重 schema 不变。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；最终源码新增2项功能专项与 EC-205 的10项直接相关回归同次全部通过（12项，3.976秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16 特征及 affine 存储、有限超范围 g*w、配对指数不同通道、正负公共偏移/宽幅/真常值、总物理指数超过127的真零方向、普通行逐值原生 VJP、bias=False、no_grad、真实非有限、非连续布局、独立 FP64 参考、live 混合导数、局部 JVP、真实细粗双 bank 学习 affine/独立投影权重和 bias、NaN padding、非重入 checkpoint/RNG 及 Encoder/双记忆/增量 Decoder CPU BF16。CUDA 不可用。解释器出现与项目无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告，不影响实际 unittest 结果及退出码。

历史 EC-205（保留）：EC-205 自主选择修复 EC-203/204 已选保护行的有限大方向反向范围缺陷。保持原 LayerNorm 前向与逐行选择，在共享保护核心中使用独立二进制方向工作单位、中心/径向投影和物理尺度联合回写，避免原内部归约先溢出；live VJP、局部 JVP、学习 affine、原生普通行、参数名及正式数学和配置保持。实际反例、生产实现、测试入口及范围边界详见 CONSTRUCTION_REPORT.md。

Linux CPU / Python 3.13.5 / PyTorch 2.10.0+cpu：新增2项及8项既有直接相关功能回归同次全部通过（10项，3.843秒，退出码0）；CUDA 不可用。目标设备、资源与整网真实数据待验集中保留。

历史 EC-204（保留）：依据 DESIGN §3.3–3.5、§4（逐 token LayerNorm）、§8.3 和 §9.1，EC-204 自主选择修复 EC-203 有限宽范围保护之外的实际中心化失真。在基线 CPU FP32 存储行 [100000000,100000008,100000016,100000024]、默认 affine 和上游 [1,2,4,8] 下，原输出为 [-1.78885436,-0.89442718,0,0.89442718]、输入 VJP 为 [-0.25,-0.1875,0,0.4375]；独立 FP64 参考转 FP32 分别为 [-1.34164071,-0.44721356,0.44721356,1.34164071] 与 [0.07826233,-0.06708205,-0.10062303,0.08944276]。在 [10000,10001,10002,10003] 上，原前向已接近参考，反向仍有公共偏移相关误差；因此不能仅依赖原宽范围阈值或只修前向。扩展共享 RangeSafeLayerNorm 的逐行 detached 选择：保留 EC-203 宽幅保护；对真实有限同号行，若 min(abs(x)) >= (63/64)*max(abs(x)) 且 max(abs(x)) >= 64*sqrt(eps)，启用同一恢复分支。该保守条件表示存储行相对跨度不超过约 1/64，且公共偏移相对于 epsilon 工作尺度足够大；不构造可能在异号极值上溢的 hi-lo，BF16 极值先转 FP32 再比较，避免阈值量化。已选近常值行在原生 LayerNorm 之前隔离，先以首个存储通道为 detached pivot 作满足 Sterbenz 的平移，再复用原二进制工作单位、总体方差和原 epsilon 公式；从中心化工作坐标直接构建 live VJP，保留输入、affine 学习和混合高阶图。普通行与真实非有限行仍沿原生路径，EC-203 宽幅异号与同号恢复保持。所有 Encoder/Transition/GRC、Observation/Structure 双记忆及 Decoder 现有共享实例自动获得整改。不增加 FP64 生产设备计算、参数、状态、配置、额外设备主机同步或跨 token 统计；保持原数学、初始化、参数名称、权重 schema、模型结构及 FP32/BF16 dtype 契约。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项真实功能专项与 EC-203 的6项直接相关既有回归同次全部通过（8项，10.022秒，0失败、0错误、0跳过，退出码0）。覆盖正负公共偏移、正常及近 epsilon 尺度的有限行、真常值、1/64 选择边界、实际存储 FP32/BF16、非连续布局、普通行 native 逐值相等、输入与 affine VJP、独立 FP64 参考、混合高阶、无 affine、no_grad、真实非有限，及真实 Observation Memory 细粗双 bank 学习输出/两独立投影权重梯度、NaN padding、非重入 checkpoint/RNG、原 EC-203 宽幅保护及 Encoder、双记忆、增量 Decoder CPU BF16 联调。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告，不影响 unittest 结果及退出码。
本轮只对已选近常值/宽幅行实施数值保护；1/64 与 64*sqrt(eps) 是自主选定的保守触发条件，不是全域误差界，未选普通行保留原生舍入；不保证极端上游与 affine 乘积、微小径向/中心残差、任意高阶方向、前序 BF16/FTZ 已丢失位或最终超 dtype 结果的恢复。CUDA 仍无候选主机同步，额外逐行比较和更多近常值行进入原 EC-203 恢复分支，目标 Windows/Python3.11/CUDA BF16、FTZ、实际存储字、autocast、真实正式容量 allocator 峰值、长序列训练/推理吞吐及设备差异集中待验，不声称加速。未重跑全量 test_core/CLI、完整训练、真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-203 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中保留，不要求用户逐轮分散验证。

历史 EC-203（保留）：依据 DESIGN §3.3–3.5、§4（残差与逐 token LayerNorm）、§8.3（混合精度）及 §9.1（初始化），EC-203 自主选择并修复共享 LayerNorm 在有限宽特征上的真实范围缺陷。基线 PyTorch CPU FP32 对存储 [1e20,-1e20,1e20,-1e20]、默认 affine 返回全零及全零输入 VJP；对 [3e38,-3e38,3e38,-3e38] 或同值 [1e20]*4 返回 NaN。新增继承 nn.LayerNorm 的 RangeSafeLayerNorm，并将 Encoder（含 Transition/GRC）、Observation/Structure 双记忆及增量 Decoder 的全部现有一轴 LayerNorm 实例接入共享实现。按每行实际存储有限极值及 sqrt(FP32_max/(16*C)) 保守选择宽幅行；普通及真实非有限行保留原生 LayerNorm。CPU 无候选时直接调用原生实现；CUDA 使用张量级掩码，不为候选判断引入设备主机同步。在原生分支计算前将已选行置零，在恢复分支计算前将非选中行置零，隔离未使用非有限统计及反向 0*Inf。同号且幅度在两倍内的候选先以存储首通道作 detached Sterbenz 平移，再按平移后幅度选择正常二进制工作单位（指数0至120），其余候选不平移；单位及候选与数学梯度隔离，按真实总体方差与原 epsilon 的缩放关系求归一化，将 sqrt(eps)/unit 先求值再平方，避免直接构造 unit**2。真实常值大行工作单位为1，保留 epsilon 及非零方向输入梯度。恢复分支的学习 affine 与前后向均显式 FP32，最终按实际 native 输出 dtype 回写；普通/真实非有限路径仍由 native 自身执行，保持 FP32/BF16 autocast、mask、checkpoint、原参数名称/初始化/state_dict、权重 schema、配置和模型数学。实测首例输出恢复 [1,-1,1,-1]，上游 [1,2,3,4] 的输入 VJP 恢复约 [-1e-20,-1e-20,1e-20,1e-20]；上端有限例恢复正常归一化及 CPU 次正规 VJP；同值行输出为 bias，输入方向梯度保留。不增加 FP64 生产设备计算、持久参数、跨 token 归约或新配置。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项真实功能专项与4项既有直接相关回归同次全部通过（6项，3.400秒，0失败、0错误、0跳过，退出码0）。覆盖普通行 native 前向逐值相等、宽幅异号/同号近常值/真常值、FP32 上端及次正规方向、非连续布局、实际存储 FP32/BF16 输入和独立 FP64 公式参考、学习 affine 参数和输入 VJP、真实非有限、no_grad、真实 Observation Memory 细粗双 bank 及 padding、非重入 checkpoint、CPU BF16 autocast，以及原 Encoder、双记忆及增量 Decoder CPU BF16 整体组件回归。CUDA 不可用。解释器有与工程无关的 spreadsheet runtime warmup 警告，未影响实际测试及退出码。
本轮是有限宽输入的 LayerNorm 范围保护，并非普通行舍入整改或全域正确舍入承诺。极端上游与 affine 权重乘积、微小径向/中心残差、前序 BF16/FTZ 已丢失的位、任意高阶方向及最终超 dtype 的真实结果不在恢复承诺内。CUDA 无候选主机同步，但每次 normalizer 需要额外逐行 extrema、掩码、工作单位与向量化恢复分支；即便全为普通行也存在额外设备算子/临时张量及训练图，实际正式容量峰值、长 Decoder 序列吞吐和 CPU/GPU 差异待实测，不宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备 autocast/aminmax/ldexp/次正规回写及权重兼容性继续集中验收。本轮未重新执行全量 test_core/CLI、完整训练、真实工业学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-202 全部历史有效待验（含 EC-200 未完成的扩展28项回归）保留，不要求用户逐轮分散验证。

历史 EC-202（保留）：依据 DESIGN §4.4（正尺寸参数化）、§6.1/§8.2（平衡 EOS BCE）及 §8.3 精度契约，EC-202 修复共享 fp32_softplus 的正半轴反向提前饱和。原 native sigmoid 在正半轴先将 1+exp(-x) 舍入，导致仍处于 Softplus 非线性分支的梯度过早变为 1，并在 live 高阶图中令真实非零曲率消失。存储 FP32 x=17、单位上游时，基线 VJP=1、曲率=0；独立 FP64 解析参考转 FP32 与修复值均为 0.9999999403953552、4.139937459513021e-8。x=20 时一阶值仍正确舍入为 1，但曲率由 0 恢复为 2.06115369216775e-9；x>20 的原线性分支仍为梯度 1、曲率 0。保留 PyTorch native Softplus 前向（beta=1, threshold=20）、原普通及 EC-42 负尾反向。在 8<=x<=20 且上游有限时，使用 t=exp(-x)、q=t/(1+t)，以 addcmul(g,g,q,value=-1) 直接计算同一解析 VJP g-g*q，避免先把斜率舍入为 1 再乘上游；q<=exp(-8)，不引入强相消。非活动 lane 先中和，正负零上游使用等价乘积保留符号及混合导数，真实非有限上游沿原路径传播。保持 FP32 几何/损失边界、原 forward/no_grad、尺寸下限、EOS 平衡权重、原模型及配置；不新增 FP64 设备运算、参数、持久状态或设备主机同步。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项真实功能专项及4项直接相关原回归同次全部通过（6项，0.816秒，0失败、0错误、0跳过，退出码0）。覆盖原反例、8和20切换边界（含相邻存储字）、非连续布局、正负大上游、signed zero、真实非有限、CPU BF16 autocast 下的显式 FP32、真实两轴尺寸及厚度参数化、真实 ADD/EOS 平衡损失的一阶与二阶导数、非重入 checkpoint，以及原负尾、Hungarian 匹配、Softplus 普通导数与非有限专项。CUDA 不可用。解释器出现与工程无关的 spreadsheet runtime warmup 警告，不影响实际测试与退出码。
本轮仅整改选中正半轴的解析 VJP 与 live 曲率；不承诺 addcmul 在所有设备融合为 FMA、任意次正规最终乘积或全域正确舍入、任意高阶/混合方向精确性。BF16 autocast 下几何与损失仍显式 FP32，不恢复上游投影/FTZ 已丢失的位。额外逐元素 mask、exp、addcmul 和临时张量的目标 CUDA 资源及实际吞吐待测，不声称加速。未重新执行全量 test_core/CLI、完整训练及真实工业数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-201 全部历史有效待验（含 EC-200 未完成的扩展28项回归）集中保留，不要求用户逐轮分散验证。

历史 EC-201（保留）：依据 DESIGN §3（FFN/SwiGLU）、§9.1（可配置 MLP 激活）及 §8.3 精度契约，EC-201 修复共享 learned_silu 的负半轴驻点反向相消。原 SiLU 斜率的负半轴分子 1+x+exp(x) 在真实驻点 r≈−1.2784645427610737951 附近由 O(1) 项相消；最接近驻点的存储 FP32 输入 −1.2784645557403564、单位上游时，原梯度为 −5.077414488852128e−9，独立 FP64 解析参考为 −2.827039669675503e−9，修复后为 −2.8270394913931796e−9（原相对误差约79.6%，修复后约6.31e−8）。保留原 native SiLU 前向、FP32/BF16 特征存储边界、普通正/负半轴及 EC-45 负尾范围保护。利用 N(r)=1+r+exp(r)=0，在 |x−r_hi|≤1/32 内以 d=(x−r_hi)−r_lo 和 N(x)=d+exp(r)*expm1(d) 评价同一解析分子；r_hi 为最近 FP32 字，r_lo=1.2979282650203141e−8，首减法在局部区间满足 Sterbenz，两个残差项同号，避免直接相消或将驻点错误吸附到一个存储字。非候选 lane 的 expm1 输入先置零，保留原分母、上游乘法、真实非有限语义和 live 混合高阶导数图；不引入 FP64 设备运算、参数、持久状态、配置或额外设备主机同步。真实 SwiGLU 与可配置 SiLU MLP 的学习型门/权重和输入梯度使用同一生产 primitive。正式网络结构、数据、权重、训练目标及前向推理契约保持不变。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项和6项直接相关回归同次全部通过（8项，0.895秒，0失败、0错误、0跳过，退出码0）。覆盖驻点邻接 FP32 字、局部区间及切换边界、非连续布局、正负大上游、FP32/CPU BF16 autocast、原生前向、混合高阶、真实 SwiGLU/SiLU MLP 学习权重与输入梯度、无效 mask、非重入 checkpoint/RNG，以及 EC-45 负尾和 EC-200 GELU 专项。CUDA 不可用。解释器有与项目无关的 spreadsheet runtime warmup 警告，未影响实际运行及退出码。
仅整改 SiLU 驻点附近的解析斜率评价，不承诺全域正确舍入、极端次正规末端乘积或任意阶高阶导数的精确性；BF16 按实际存储因子求值，不恢复先前投影或设备 FTZ 已丢失的位。向量化局部选择和 expm1 增加反向逐元素运算及临时张量，实际 CUDA BF16、FTZ、正式容量峰值显存和训练吞吐待实测；不声称实机加速。本轮未重新执行全量 test_core/CLI、完整训练及真实数据学习、正常 EOS/P5、真实 TensorBoard、第三方 PLY；EC-01 至 EC-200 的全部历史有效待验（含 EC-200 未完成的扩展28项回归）继续集中验收，不要求用户逐轮分散验证。

历史 EC-200：依据 DESIGN §9.1（默认 GELU）/ §8.3 精度契约，EC-200 修复共享默认精确 GELU 反向在负半轴驻点附近的严重相消。原 erfcx 形式在最接近真根的存储 FP32 输入 −0.7517915368080139、单位上游时返回 −8.986290822576848e−8，独立 FP64 解析参考为 −5.227312166455889e−9，本轮恢复为 −5.227312360744918e−9。以真根 r≈−0.75179152469356445746 的 FP32 高字和残差低字计算 d=(x−r_hi)−r_lo，在 |x−r_hi|≤1/32 的局部区间以 6 阶 Horner 多项式评价同一解析导数 Φ(x)+xφ(x)，系数为该导数在 r 处的 1 至 6 阶导数除以阶乘。局部首减法满足 Sterbenz，避免两个 O(1) 项近抵消和把真根错误替换成单一 FP32 字。不活动 lane 先隔离，保留 native 精确 GELU 前向、普通 erfcx/负尾 VJP、真实非有限语义、FP32/BF16 存储边界和 live 混合高阶求导；无 FP64 设备计算、参数、持久状态、配置、训练目标或模型接口变更。作用于真实默认 MLP、因果卷积及其它使用 shared learned_gelu 的生产路径。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项真实专项及5项直接相关回归同次全部通过（7项，0.849秒，0失败、0错误、0跳过，退出码0）。扩展28项回归运行超过40秒工具时限，未计为通过；本轮不逐项追加大规模验证。解释器出现与项目无关的 spreadsheet runtime warmup 警告，未影响已完成测试及退出码。CUDA 不可用。
适用边界：局部多项式是同一 GELU 解析斜率的有限精度评价，不承诺全域正确舍入、所有次正规最终乘积或任意阶高阶导数精确。BF16 在实际已存储输入和上游处求值，不恢复先前投影丢失的信息。向量化局部判断与 Horner 会增加反向临时张量和运算，不新增设备主机同步、整数搜索或持久缓存；实际目标 GPU 工作区、吞吐和 FTZ/BF16 行为待实测。其余全量 test_core/CLI、真实 TensorBoard、第三方 PLY、真实工业学习、正常 EOS/P5及 EC-01 至 EC-199 全部历史有效待验统一保留。

历史 EC-199：依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-199 修复独立总体标准差反向原 FP32 norm、系数与末端乘法多次舍入，及 EC-196 近均值整数中心分子之后的 FP32 尾数路径误差。基线实测有效 token [0,0,3]、上游 H=7417047*2**-149 时，第三个梯度的 FP32 字为3496430，独立精确参考与本轮结果均为3496429；[0,1,2]、H=5505827*2**-149 亦出现1 ULP偏差。将无 mean 上游和实际存储 mean 上游为正/负零的行统一视为独立 std VJP（真实 MLP CA 会传入后一种）。对原近均值带、微小最终乘积、上端/非有限中间值、潜在丢失的零 norm 候选，按实际存储 FP32 token 和有效 int64 count 分块累计共享 S、Q、V=n*Q-S**2，以最小次正规为整数单位令 C=n*X_i-S，独立 VJP 为 H*C/(n*sqrt(V))。先确定 H*C 的符号，非零方向用 (2*H*C)**2 与 n**2*V*(2*T)**2 比较相邻 FP32 字中点 T；每 lane 的平方分子与分母在搜索前计算一次，复用已有两 limb 中点乘数及位移比较，原估计仅用于局部 bracket，必要时完整字域搜索，一次 nearest-even 舍入。精确零中心与真常值不执行平方搜索，零 norm 独立行先检查真实存储 token 差异；真实非有限因子不修补，无效 mask 保持隔离。保留 EC-198 真正联合 VJP 的选择规则和 EC-196 对非零 mean 上游行的中间 std 修复；独立行不再重复旧尾数修复。共享 13/21-limb 行矩、24-limb 方差及最大48-limb 比较银行，按现有分块工作预算限制单次 token 与 lane 银行，不新增 FP64 设备计算、K×K 张量、参数、持久状态或配置。紧凑写回只修正一阶数值，原 live 解析图保留混合高阶求导；真实 MLP CA 权重和输入梯度、CPU BF16 autocast、checkpoint/RNG 相关回归通过。原正式数学、数据、权重及配置契约保持。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终生产实现新增2项专项与前轮36项直接相关功能回归同次全部通过（38项，31.524秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
适用边界：仅对已选有限独立 std 一阶 VJP（mean 上游缺失或存储零、std 上游有限非零、实际有效 count>1）以存储因子和真实总体方差保证一次 nearest-even 舍入；EC-198 已选联合路径保持。普通未选 lane、独立 mean-only、真实非有限、高阶 live 图极端数值、上游已丢失的位及后续 BF16/FTZ 消费不在本轮恢复承诺内。增加的候选形成、行矩、lane 分组、整数平方及中点搜索可能增加资源代价；65536仅约束单次 token 工作块及每个48-limb 比较银行，不是完整索引/输出 clone/并存银行或全局显存上限。目标 Windows/CUDA BF16、FTZ、正式容量资源/吞吐、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、真实 TensorBoard、第三方 PLY 与全部历史有效待验继续统一验收。

后续施工边界：EC-198 记录的独立 std-only 尾数/norm 路径的已选异常梯度本轮已整改；后续仍须以正式规范及可复现生产问题选择单一 EC，不把候选外普通舍入误差自动视为另一个缺陷，不设固定总轮数。

历史 EC-198（当时的适用边界，独立 std 已由 EC-199 扩展）：依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-198 修复共享 mean/std 两个输出的联合反向在分别舍入、近抵消与范围边界下丢失可表示梯度的问题。原 x=[-1,1]、g_mean=g_std=2**-149，实际基线梯度字为 [0,0]；现恢复为 [0,1]（即 [0,2**-149]），负向同样恢复。保留既有前向及 EC-196/197 的标准差恢复、独立 mean-only/std-only 路径和普通 live FP32 VJP。仅当实际存储两路上游均有限非零、有效 count>1，且联合结果处于微小区、强抵消区、上端量程、非有限中间值或可能丢失的 native 零 norm 时，选择有效 lane 恢复。对零 norm 且无其他异常的候选先分块检查真实有效 token 存储位，普通常值行不做整数方差与搜索。按实际存储 FP32 token 分块累计精确 S=sum(X)、Q=sum(X**2)，n 为实际有效 int64 count，V=n*Q-S**2，C=n*X_i-S；X、G、H 均以最小次正规 2**-149 为整数单位。联合 VJP 在该单位内为 (G+H*C/sqrt(V))/n。针对 FP32 相邻字的中点 T，先判符号，再比较 (2*G-2*n*T)**2*V 与 (2*H*C)**2 的整数大小，实现有理/无理联合梯度一次 nearest-even 舍入，精确处理符号、负零、次正规及中点 sticky；真常值行沿零 std 子梯度约定。原 native 结果只作为搜索种子，精确中点建立局部 bracket，必要时完整字域搜索。行共享 13/21-limb 累加与 24-limb 方差；每个比较 lane 最大单个整数银行为48个 radix-2**30 int64 limb，分块限制 token 工作项及每个 lane 银行，无 FP64 设备计算、无 K×K 张量。紧凑恢复值覆盖旧联合梯度的一阶数值；原 live 图保留混合高阶导数和 checkpoint/RNG。真实 MLP CA 的学习型均值/std 权重联合梯度恢复，实际 FP32 与 CPU BF16 autocast、有效 mask 及无效 padding 保持；不修改正式数学、参数布局、数据、权重或配置。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项与前轮34项直接相关功能回归同次全部通过（36项，22.112秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
适用边界：仅保证已选有限存储 token、两路有限非零存储上游、实际有效 count>1 的联合一阶 VJP 按真实总体方差一次 nearest-even 舍入；原未选普通 lane、独立 mean-only/std-only 分支、真实非有限因子、高阶 live 图的极端数值、上游已丢失的位和后续 BF16/FTZ 消费不在恢复承诺内。新增 row/lane 候选、非零索引同步、整数平方/进位与多次中点比较可能增加设备资源代价；65536仅限制单次 token 工作块及每个48-limb 比较银行，不是全部索引、完整结果 clone、并存整数银行或全局峰值上限。目标 Windows/CUDA BF16、FTZ、实际默认容量资源/吞吐、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、真实 TensorBoard、第三方 PLY 及全部历史有效待验集中验收。

后续施工边界：EC-197 记载的联合 VJP 缺陷本轮已整改。独立 std-only 的 EC-196 尾数/norm 路径和未选普通联合 lane 尚不承诺全域正确舍入；后续按正式规范继续定位可复现的真实生产缺陷，不把本轮扩大为第二个 EC。

历史 EC-197：依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-197 修复共享总体标准差前向在 FP32 上端量程和次正规中点处的多重舍入缺陷。原 8 个正负交替最大有限 FP32 token 的总体标准差错误返回 Inf；真实 6.5 个最小次正规单位的标准差可能错误舍入为 7 单位。保持普通缩放 vector_norm、均值池化和 EC-196 解析反向及其近均值恢复。对上端 binade、非有限结果及微小标准差候选，从有效原始存储 FP32 token 分块累计精确带符号和 S、平方和 Q，以最小次正规单位计算 4*(n*Q-S*S)，n 为实际有效 int64 count；用 radix-2**30 int64 limb 对相邻正 FP32 字的平方中点作精确比较，按 nearest-even 直接返回位模式。先验证原估计附近的搜索区间，必要时回退完整有限正 FP32 字域搜索；不采用结果裁剪、FP64 设备运算或 K×K 张量。真实非有限 token 保留 native 结果，有限单 token、常值行、正负零和全空 padding 保持原语义；仅在零 norm 候选内分块比较存储 token 位，普通 CA 路径不构造全 token-bank 位掩码。保留 checkpoint、RNG、普通与混合高阶导数图、参数布局、训练目标、数据、权重及正式配置；高阶重算不重复标准差值的整数修复。实际最大有限端点恢复为 3.4028234663852886e38，次正规精确中点 6.5 单位恢复为偶数 6 单位，真实 MLP CA 门控与输入/权重梯度有限。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项及前轮32项直接相关功能回归同次全部通过（34项，15.662秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
适用边界：仅对已选有限存储 token 的总体标准差前向保证精确 nearest-even 舍入，以真实有效 count 为分母；原未选普通行、EC-196 的 norm/尾数 VJP 及高阶方向、极端真实 count 的旧 FP32 反向计数、上游 FTZ/投影丢失和 BF16 后续消费不在该承诺内。13/21-limb 分块矩、24-limb 方差分子与26-limb比较空间、候选索引及额外整数平方/中点搜索开销须在目标 GPU 正式容量实测；65536约束工作块而非全局内存。目标 Windows/CUDA BF16、FTZ、实际默认容量资源/吞吐、真实工业学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard、第三方 PLY 及全部历史有效待验集中验收。

历史 EC-196：依据 DESIGN §3.3（MLP Channel Attention）/ §8.3，EC-196 修复 EC-195 后共享总体标准差 VJP 的真实缺陷：工作单位转换、舍入中心以及归一化方向可能先将有效近均值残差归零，后续有限上游再大也无法恢复。保留原 FP32 mean/std 前向、近常值 Sterbenz 平移、原解析普通 VJP、mask 和零方差约定。仅对有效、非恒定、有限范数和有限非零上游的近均值 lane，从原始存储 FP32 token 以21个 radix-2**30 int64 limb、2**-298 单位分块累计一次每行的 -sum(x_j)，再独立加入 count*x_i，得到精确整数中心分子 N_i。将 N_i 的有符号 FP32 尾数与整数指数分离，和实际存储 upstream、count、sqrt(count)、scaled length、scale 的正常尾数相乘相除，合并指数并最终分两步正常量程 ldexp，避免中间方向下溢或乘除溢出。保留原 live 解析高阶图，修复只替换选中的一阶梯度数值，不新增 FP64 设备运算、参数、配置、持久状态或模型数学。原四键 [2**100,2**-100,-2**100,0] 在上游 2**100 下两个错误零梯度恢复为约 +2.0917835e-31 与 -6.9726111e-32；独立 Decimal 参考分别为 +2.0917833e-31 与 -6.9726111e-32。真实双通道 MLP CA 学习门控、FP32/CPU BF16、输入/权重梯度、非重入 checkpoint、RNG、分组/非连续及无效 padding 专项均通过。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与前轮30项直接相关功能回归同次全部通过（32项，21.400秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
适用边界：中心整数分子对实际存储 FP32 token 和 count 精确，之后的尾数乘除、sqrt(count) 和原 norm 仍为 FP32，不声明总体标准差或 VJP 全域正确舍入；原未选普通 lane、mean/std 合并梯度舍入、真实 count 转 FP32 之前的精度、前序 FTZ/投影丢失及后续 BF16 消费不在恢复承诺内。保留原 live 高阶导数图，不保证极端近均值方向的高阶数值准确或整网 forward AD。65536仅限制单次整数 term/lane 工作块，完整近均值 mask、行索引、紧凑值及结果 clone 另计；额外候选判断、nonzero 同步、21-limb 工作区及实机吞吐须测量，不承诺加速。Windows/CUDA BF16、FTZ、真实默认容量资源、真实工业数据学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard、第三方 PLY 以及全部历史有效待验继续集中验收。

历史 EC-195：依据 DESIGN §3.2、§3.3（Channel Attention）、§4.1 / §8.3，本轮修复共享 FP32 均值池化的生产缺陷：原缩放工作单位可能在求和前吞掉小特征，原双字修复对宽指数行回退，最终除法与缩回还可能发生二次舍入。保留普通缩放均值、四角 opposite-pair 顺序、实际有效 count 及原解析均值 VJP；对强抵消、微小最终结果（含非零存储因子误归零）、上端 binade 和非有限中间归约候选，从原始存储 FP32 token 而非已缩放 token 重新累计带符号整数。使用13个 radix-2**30 int64 limb、2**-174 单位分块累加，按存储 count 的整数 significand 长除，通过 guard/sticky 一次 nearest-even FP32 舍入，保留正负次正规和有符号零；真实非有限输入保持原结果、结构零不进入微小恢复。共享 masked_mean、masked_mean_std 的均值输出、GC 可选无权均值及四角均值；std 的工作单位中心均值亦沿用修复后的共享均值，但不声称 std 本身全域精确。原四键 [2**100,2**-100,-2**100,0] 的均值由0恢复为2**-102；五个最大有限 FP32 同号值的均值恢复为该端点。真实 ECA/MLP CA 门控、双组 GC 输出与输入/权重梯度、CPU BF16 autocast 和 checkpoint 通过。不新增 FP64 设备计算、参数、配置、持久状态或修改正式数学、数据、权重契约。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与28项直接相关 CPU 功能回归同次全部通过（30项，14.891秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
只对选中的有限存储 FP32 均值（原存储 count>=1）保证一次 nearest-even 舍入；普通未选行、原 count 转 FP32 之前的精度、上游投影/设备 FTZ 已丢失的位、后续 BF16 消费及总体标准差的极端中心方向/高阶数值不属于全域恢复承诺。每次整数累加工作块至多65536项，超宽行按项分片并带符号进位；候选索引、原始张量、结果及每行13-limb长除等资源另计。正常路径新增存储位掩码、候选判断与同步，实际目标资源及吞吐须实测。保留目标 Windows/CUDA BF16、FTZ、实际默认容量资源、真实数据学习、正常 EOS/P5、完整 test_core/CLI、TensorBoard/第三方 PLY 与全部历史有效待验。

历史 EC-193：依据 DESIGN §3.2 / §8.3，本轮修复 GC 含 ε 权重归一化的全微小乘积反向在缩放、乘积和归约多次舍入中丢失可表示梯度的缺陷。原 native 前向 D=EPS+sum(w)、p=w/D、宽差路径及 EC-192 近根候选保持。当原中心化加权乘积绝对值最大值小于 FP32 tiny、存储非零有效上游存在，并有真实非零权重竞争或极小上游/EPS 公共项风险时，对有限非负权重行的全部有效 lane（含合法零权重）复用 EC-192 的精确分子 N_i=g_i*sum(w_j)-sum(w_j*g_j)+EPS*g_i 与原存储 FP32 D 平方的一次 nearest-even 商舍入。覆盖 D<1 放大路径、D>=1 未放大路径和单键微小 EPS 导数；结构零和无竞争且无微小风险的普通常值行不选中。存储 FP32 位比较识别次正规上游与有符号零，并用于相同上游的商复用。保留原 live 解析 VJP 的高阶求导图、mask、组共享、原归约与 checkpoint；不新增 FP64 设备运算、K×K 张量、参数、持久状态或配置。原四键例 w=[.125,2**-129,2**-129,2**-129]，g=[0,1,2**-25,-1]，基线目标 lane 为0，修复后为−2*2**-149（精确 FP32 位）。真实双组 GC 的实际权重归一化 VJP 通过独立有理数位模式核对，包含 FP32/CPU BF16、非重入 checkpoint 和无效边隔离。不改变正式模型数学、参数布局、训练目标、权重文件或数据契约。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项及前轮63项定向功能回归全部通过（65项，29.674秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
仅对选中有限 all-tiny lane 与 EC-192 原近根 lane 保证以存储 D 为分母的精确分子一次 FP32 舍入，不保证未选普通/宽差路径、真实未舍入分母、设备前序 FTZ 或 BF16 投影后续消费。原缩放 live 图保留高阶导数；极端主导 lane 的混合高阶仍有 FP32 近抵消误差，不承诺全域高阶精确舍入或整网 forward AD。新增位掩码和候选整行/全部有效 lane 的精确恢复可能增加资源代价，65536仅约束单次乘积工作块；真实候选比例、整数长除、同步和实际 allocator/吞吐须实测。目标 Windows/CUDA BF16、FTZ、真实默认容量、正常 EOS/P5、整网真实工业学习、完整 test_core/CLI 与全部历史有效待验继续集中验收。

历史 EC-192：依据 DESIGN §3.2 / §8.3，EC-192 修复 GC 含 ε 权重归一化原近根补偿在宽指数跨度时拒绝恢复、以及共享指数尾量和两次浮点除法的舍入缺陷。保留原 native 前向 D=EPS+sum(w) 与 p=w/D、普通/宽差/微小放大分支及原近根候选，仅对已选有限非负权重行的 lane，以21个 radix-2**30 int64 limb 在 2**-298 单位内累计实际存储 w*g，另保留 2**-149 单位十个 limb 的未舍入权重质量；共享每行的两个累加器及首个相同上游的商，构造精确分子 N_i=g_i*sum(w_j)-sum(w_j*g_j)+EPS*g_i。EPS 按原 host 存储标量精确拆成 FP32 字（当前两字）。保持原存储 FP32 分母 D：解包 24-bit significand，对其平方作 radix-2**15 整数长除，余数进入 sticky，直接 nearest-even 舍入 N_i/D**2，保留负零、次正规及真实溢出。无 FP64 设备运算、无 K×K 张量、无新增参数或持久状态；保留原解析 live VJP 的混合高阶导数、有效 mask、组共享、FP32/CPU BF16、checkpoint 与 RNG 行为。乘积工作块上限仍为65536项，候选索引、完整输出 clone、整数长除及总内存另计。实际四键 w=.5，g=[0,1,2**-100,-1]，目标 lane 由0恢复为约−9.8607519113e-32；真实双组 GC 独立学习型边权梯度得到正确非零符号和幅值。不修改网络参数布局、正式配置、训练目标、权重或数据契约。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项与原61项直接相关定向功能测试同次全部通过（63项，23.930秒，0失败/错误/跳过，退出码0），CUDA 不可用。仅保证已选有限近根 lane 的精确存储分子除以原存储 FP32 D 的平方后一次 FP32 舍入；不声称使用未舍入的真实分母，也不扩大候选到原 all-tiny/放大、宽差、未选普通路径；不恢复前序投影或设备 FTZ 已丢失的位。混合高阶仍沿原 live 解析图，不承诺全域高阶精确舍入或整网 forward AD。目标 Windows/CUDA BF16、FTZ、int64 除法后端、真实默认容量资源/吞吐、整网工业学习、正常 EOS/P5、完整 test_core/CLI 及全部历史有效待验仍集中验收。

历史 EC-191：依据 DESIGN §3.2–3.5 / §8.3，EC-191 修复共享 FP32 Softmax 在有限上游中心差或最终残差溢出、以及加权中心点积非有限时，分布式乘减舍入丢失有效竞争梯度或返回假 Inf/NaN 的缺陷。保留 native 概率、原中心选择、普通/近均值/全微小候选及真实非有限语义；仅对非全微小的范围异常行，按实际存储概率选择非零概率 lane，中心点积非有限时兼顾零概率 lane。由于存储概率的精确总和未必为1，范围异常采用原点无关的成对等价式 `p_i*(g_i*sum_j(p_j)-sum_j(p_j*g_j))`，防止大公共偏移与微小概率质量误差产生假梯度。复用21-limb、2**-298 单位精确点积，每行另累计一次未舍入概率质量（2**-149 单位、有效8-limb），选中 lane 用整数 significand 乘移及23-limb 最终概率乘积，一次 nearest-even 舍入。保持65536项乘积工作块、非末轴与分片、真实非有限因子拒绝补偿、原 live 解析图和分布式宽差路径，不修改模型参数、配置、训练目标、数据或权重契约。实际三键 p=[1/2,1/4,1/4] 梯度从0恢复为2**98；实际 CGC 普通特征与有限大上游下，几何偏置/参考坐标梯度由0恢复为反号的±3*2**96。真实非均匀有限因子中心点积溢出算例由全 Inf 恢复为有限结果；相等强概率、反号上游、微弱第三键的严格零梯度继续保持。Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终55项定向功能回归同次通过（22.269秒，0失败/错误/跳过，退出码0），CUDA 不可用。 本轮仅声明选中范围行的一阶存储成对 VJP 一次 FP32 舍入；原普通、近均值、全微小路径继续使用既有中心化约定，未重新定义 native 概率或其解析 Jacobian。不承诺此前投影或设备 FTZ 已丢失信息、未选路径的全域正确舍入；原 live 图保留混合高阶求导能力，但极端范围（特别是原中心点积 Inf）的全部高阶数值与整网 forward AD 不作保证。目标 Windows/CUDA BF16、真实资源/学习、正常 EOS/P5、完整 test_core/CLI 与历史有效待验继续统一验收。

历史 EC-189：依据 DESIGN §3.2–3.5 / §8.3，EC-189 修复共享 FP32 加权特征聚合前向及权重 VJP 原 all-tiny 路径的二次舍入和抵消丢失。当单个已存储乘积的精确值略高于半最小次正规数时，旧 2**24 放大、FP32 乘法及缩回会误归零；多个带符号微小乘积也会在放大后的归约中丢失尾量。统一前向 item 归约与权重 VJP channel 归约：普通路径为原生乘积和，全部乘积落入微小范围且至少存在一个存储非零因子对的 lane 复用 EC-186 的21-limb、2**-298 单位精确整数累加、nearest-even 一次舍入。以同尺寸 int32 位视图识别存储非零因子（排除正负零），不将结构零 lane 送入精确累加；保留原有限强抵消、宽范围/非有限候选与真正 NaN/Inf 传播。去除两条原 all-tiny 浮点放大/缩回支路，保持原解析双线性 VJP、广播归约、局部修复 JVP、混合高阶反向、FP32/BF16 autocast 接口、mask、checkpoint/RNG；单次整数乘积工作块仍至多65536项。实际单项前向和零权重 VJP 由0恢复为2**-149，实际双组 CGC 输出由两个0恢复为正负2**-149，特征梯度保持原解析值。新增2项与原49项直接相关 CPU 回归同次通过（51项，23.190秒，0失败/错误/跳过）。不改参数、模型公式、训练目标、权重/data schema 或正式配置。候选带外的普通求和、上游投影、独立 Softmax all-tiny 路径及设备 FTZ 后续消费不作全域正确舍入保证；目标设备/资源/真实学习与全部历史有效待验集中保留。

历史 EC-187：依据 DESIGN §3.2–3.5 / §8.3，EC-187 修复共享 FP32 Softmax VJP 最终近均值残差在宽指数和舍入中点处的假零/错误舍入。保留原真实 native 概率、中心选择、近均值候选、ordinary/all-tiny/wide 分支与解析 VJP；对原选中的有限候选，将 sum(p*g)-sum(p*a) 以 21-limb radix-2**30 int64 设备内累加一次保留未舍入整数，每个选中 lane 仅复制该行累加器并加入实际存储 g_i-a 两项，直接 nearest-even 舍入完整残差，避免按 lane 重复整行点积或在共同指数中丢失尾字。共享 EC-186 乘积累加与块间带符号进位；单次乘积工作块至多65536项，合法超宽轴分片，选中 lane 工作区按两项/每 lane 分片，候选索引和输出克隆另计。真实非有限因子保留原结果，局部值修复透传原 live 表达式 VJP/JVP，不改模型参数、配置、正式权重/数据契约、概率或训练目标。真实 CGC 单组几何偏置及参考坐标梯度由0恢复为相反符号的2**-46，双组共享梯度为±2**-45；新增2项专项、更新1项旧 fallback 断言，42项直接相关 CPU 功能回归全部通过（24.404秒，0失败/错误/跳过）。仅修复选中残差的一次 FP32 舍入，最终 p_i*residual 原 native 乘法及其它未选路径不宣称全域正确舍入，目标 Windows/CUDA/FTZ、实际性能、完整整网与真实数据继续累计待验。

历史 EC-186：依据 DESIGN §3.2–3.5 / §8.3，EC-186 修复共享 FP32 加权聚合及其权重 VJP、Softmax VJP 中心点积在强抵消/宽范围时丢失仍可表示的存储乘积残差。原普通及 all-tiny 路径保留；对原选中近抵消候选及共享加权归约非有限绝对和候选，按实际存储 FP32 因子，以 21 个 radix-2**30 int64 limb、2**-298 单位累计并一次 nearest-even 舍入，真实非有限因子保持原结果，真实溢出保留有符号 Inf。中心点积按 p*g-p*anchor 两个乘积和联合归约；不改原生 softmax 概率或中心选择。每个乘积工作块至多65536项，合法超宽轴按项分片，块间有符号进位；候选总索引与输出存储不受该数字限制。共享纠正函数通过独立输出及 native 表达式恒等 VJP/JVP 保留原解析导数、广播归约和混合高阶反向，不新增参数、持久状态、FP64 设备计算、配置或数据/权重字段。真实双组 CGC 合成例输出 0→2**-103，动态权重梯度 0→-2**-105；新增2项专项及34项直接相关 CPU 回归同次全部通过（36项，15.834秒，0失败/错误/跳过）。未选中普通路径、原 all-tiny 缩放和独立 Softmax 最终近均值残差补偿不承诺全域正确舍入；目标 CUDA/FTZ、实际候选比例/资源、真实数据与全部历史有效待验集中保留。

历史 EC-184：依据 DESIGN §3.2 / §3.5 / §8.3，EC-184 修复 GC/CGC 共用 DynamicEdgeMLP 四项分解仿射求和在 FP32 上限附近连续舍入导致真实溢出误判为有限值的缺陷，并恢复既有精确补偿路径的局部 forward AD。保留原普通四项加法、强抵消及中间溢出候选；新增 abs(ordinary) >= FP32.max - 2**105 的保守上限候选（两个最高 binade ULP），仅对真实边且四个已存储操作数均有限时复用原65536项分块、10-limb 精确整数累加与一次 FP32 舍入，允许真实溢出返回有符号 Inf，不掩盖真实非有限输入。候选只读 primal；自定义 Function 内一次独立结果拷贝并分块写回，VJP/JVP 沿原 native 加法及广播归约，保留混合高阶反向、原 mask、参数布局、FP32/BF16 投影、独立尺度/共享组、checkpoint/RNG、配置与数据/权重契约。未选中项保持原舍入，不承诺先前投影或全域正确舍入。新增2项专项与原24项直接相关 CPU 功能回归同次全部通过（26项，31.925秒，0失败/错误/跳过）。目标 CUDA、Windows、真实数据和资源验证继续累计。

历史 EC-183：依据 DESIGN §3.2 / §3.5 / §8.3，EC-183 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 中有限 FP32 差的预舍入导致微小消息跨越次正规中点、最低正规 binade 舍入错误及有限/溢出边界误分类的缺陷。保留 EC-182 原强抵消、宽差判定及 native addcmul；将有限端点、核、位置和有限非零差/核的候选扩展至 `abs(message) <= 2*FP32.tiny` 或 `abs(message) >= FP32.max`，后者含 native infinity。真实边 mask 独立约束候选；原宽差在乘加前隔离，实际非有限操作数不修复。复用原65536项分块、19-limb 精确乘积和及一次舍入、解析核 VJP、特征/位置 VJP、混合高阶反向和局部 JVP，不改模型数学、参数、FP32/BF16 投影、尺度/组共享、数据/权重契约、配置、缓存、checkpoint 或 RNG。独立 Fraction 对照恢复正负最小次正规位、误溢出及误有限；真实 CPU GC/CGC FP32 聚合与反向、CGC BF16 正规量程输出中点均通过。新增3项专项及原21项直接相关回归同次全部通过（24项，25.279秒，0失败/错误/跳过）。目标 Windows/CUDA BF16、FTZ、实际候选比例、资源与整网学习继续累计待验；不承诺候选带外、先前投影或跨边归约的全域正确舍入，不承诺实机加速。

历史 EC-182：依据 DESIGN §3.2 / §3.5 / §8.3，EC-182 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 在有限差或 EC-181 半尺度宽差舍入后发生强抵消、丢失真实端点低位的缺陷。保留普通 native FP32 addcmul 及原 bank 宽差风险判定；仅对原有限宽差及位置项非零、原消息绝对值不超过 |p|×2**-8 的有效有限非零乘积候选，复用既有19个 radix-2**30 int64 limb 的精确乘积和内核，按原存储端点、核及位置项一次舍入。原宽差仍在 native 乘加前隔离；选中消息解析 feature/position VJP 不变，核 VJP 按 g*v_j-g*v_i 一次舍入，保留混合高阶反向和选中消息局部 forward AD。未选中普通路径、真实非有限传播、原 mask、广播组、独立尺度、FP32/BF16 投影、checkpoint、RNG、参数、配置、缓存、数据及权重契约保持。新增2项功能专项，21项直接相关 CPU 回归全部通过（21.390秒，0失败/错误/跳过）。新普通候选筛选与整数工作区、CUDA/FTZ、真实整网资源及工业学习继续累计待验；不承诺未选中项的全域正确舍入或整网加速。

历史 EC-181：依据 DESIGN §3.2 / §3.5 / §8.3，EC-181 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 中有限反号特征的 FP32 差先溢出、但真实消息或 VJP 仍可表示的缺陷。每个源点瓶颈 bank 只做一次 2**127 幅值风险判定；普通 bank/边保留原 FP32 addcmul。仅在有风险的块内筛选已溢出且中心、邻居、核和位置均有限的真实边，使用半尺度位移与两倍核进行原生 FP32 乘加；普通分支在乘加前隔离已选宽差，选中项使用原解析 feature/kernel/position VJP，避免反向中间溢出或 0*Inf。广播组、FP32/BF16 投影、独立尺度、mask、缓存、checkpoint、RNG、原动态权重路径、模型参数及正式配置/权重/数据契约不变。新增2项实际功能测试，21项定向 CPU 回归全部通过（12.152秒，0失败/错误/跳过）。目标 CUDA/FTZ、同步及实际资源与学习质量继续累计待验；不声称任意宽差精确舍入或实机加速。

历史 EC-180：依据 DESIGN §3.2 / §3.5 / §8.3，EC-180 修复 EC-179 仍保留的窄指数双字补偿在 FP32 舍入中点附近丢失 sticky 残差的真实缺口。保留原普通四项加法、候选条件、真实边 mask、原65536项分块与不可表示结果策略；全部已选有限候选统一使用既有10个 radix-2**30 int64 limb 精确累加四个存储 FP32 投影项并一次舍入，删除原窄跨度双字补偿和宽跨度二次筛选。不恢复各投影自身的舍入，不修改参数、配置、缓存、权重/数据契约、FP32/BF16 投影、原 additive VJP、共享组/几何广播归约、checkpoint 或 RNG。3456行独立整数参考定向语料全部有效时原 EC-179 位模式错误960行，EC-180 为0；新增窄指数中点/实际 DynamicEdgeMLP FP32/CPU BF16 与 checkpoint 专项，并保持真实 GC/CGC/GRC 回归，16项定向 CPU 测试全部通过（10.995秒，0失败/错误/跳过）。整数路径扩大到全部已选候选的实际 CUDA/FTZ、工作区、吞吐及真实数据学习与累计待验统一完成；不承诺普通未选中项正确舍入或实际加速。

历史 EC-179：依据 DESIGN §3.2 / §3.5 / §8.3，EC-179 修复 GC/CGC 共用 DynamicEdgeMLP 的 FP32 分解首层仿射求和在有限输入宽指数抵消时丢失残差的真实缺口。保留原普通四项加法、原候选条件、100 指数跨度内的原双字补偿及真实非有限传播；仅对已经选中的跨度超过100的有限候选，在原65536项分块内通过10个 radix-2**30 的 int64 limb 精确累加四个已存储 FP32 投影项并一次舍入到 FP32（含次正规数、tie-to-even、宽有限中间溢出）；只有恢复结果有限才写回。保持原加法 VJP、共享组及几何广播归约、padding/半径屏蔽、独立各尺度参数、BF16 投影舍入、原 checkpoint、RNG、缓存及全部模型/配置/权重契约。不引入 FP64 设备计算或持久状态。新增一项独立精确舍入/屏蔽/VJP 专项，扩展两项已有数值与真实 GC/CGC 前后向测试；15项直接相关 CPU 功能回归全部通过（9.633秒，0失败/错误/跳过）。目标 CUDA 次正规与 FTZ、整数 scatter/carry 工作区及实际同步/吞吐、真实数据学习和历史待验统一完成。

历史 EC-178：依据 DESIGN §3.2 / §8.3 / §9.2，EC-178 在 EC-177 消费端直读的基础上优化真实 GC 几何生产端：对无反向梯度、无 forward-mode tangent 的标准形状静态逐边描述符，将位移、距离及 log(RMS+EPS) 直接写入独立连续 FP32 五通道最终存储，在除法前屏蔽 radius-rejected 真实边与 padding，再完成原最终五通道屏蔽；不改写跨尺度共享 raw edges、RMS、mask 或缓存。可微坐标/距离/RMS 保留原防御性 operand mask、除法和 cat，仅对连续自有 cat 结果原位最终屏蔽，非连续结果保留原 out-of-place 路径。raw_edges 也仅对连续自有减法结果原位屏蔽，保持稳定 spatial_norm、refined physical distance 恢复及非连续布局回退。现有静态消息缓存额外排除 forward dual，缓存预算、KNN、全尺度和径向权重、独立学习分支、FP32 关键算术、autocast、完整梯度、checkpoint/RNG、CGC 原路径与全部权重/配置/数据契约保持。新增两项专项及直接相关16项 CPU 功能回归同次全部通过（9.204秒，0失败/错误/跳过）；目标 Windows/CUDA BF16、真实整网资源及学习和全部历史有效待验集中完成。

历史 EC-177：依据 DESIGN §3.2 / §3.5 / §8.3 / §9.2，EC-177 将 GC 的真实邻域逐尺度、逐块已屏蔽 FP32 五通道描述符直接共享给独立 kernel 与 position MLP 首层，不再各自重复生成 input masked copy；只有明确的 Neighborhood 生产入口启用该私有提示，隐藏及最终 affine 屏蔽保持。对本次减法、addcmul 消息及 radial×sigmoid 权重乘积的连续自有结果原位屏蔽，非连续结果保留原 out-of-place mask 和布局；不修改任何操作数、源特征/坐标、缓存描述符或 learned module 的直接输出。保留全邻域、各组独立动态权重、EPS 归一化、可选无权均值、FP32 数值补偿、原生 autocast、Dropout、checkpoint、RNG、完整梯度和 CGC 原路径。无参数、配置、缓存预算、持久状态、数据/权重 schema 改动。共享 live 描述符的上游几何梯度累加顺序可能有末位差异。两个新增专项及直接相关16项 CPU 回归全部通过（12项1.581秒、4项17.373秒，0失败/错误/跳过）；目标 Windows/CUDA BF16、真实整网资源、真实数据和全部历史有效待验集中完成。

历史 EC-176：依据 DESIGN §3.3 / §3.5 / §4.4 / §8.3 / §9.2，EC-176 将空间偏置 MLP 的最后一次 affine 无效边屏蔽延后到紧接的 SDPA 可加掩码构造；每个隐藏 affine 仍在激活与 Dropout 前屏蔽，普通 MLP 保持默认输入/输出防御性屏蔽。最终 FP32 affine 通过一次显式独立 dtype/layout copy 生成原生 Q/K/V dtype 的连续 [B,H,Q,K] 掩码，先原位清除所有 unreal edge，再将 unsafe key 置为 -inf；全空 bank 的 dummy key 保留严格零偏置。源 affine 和描述符不改写，反向及 forward AD 仍经原生算子。保留独立 learned bias/Q/K/V、全 key、原 query_chunk、FP32 几何、静态缓存预算、autocast、Dropout/DropPath、两类非重入 checkpoint 及完整跨步梯度；不修改参数、配置、持久状态或数据/权重 schema。默认 Fine B=1 Q=128 K=1024 H=4，每块显式避免 2,097,152 B FP32 最终 masked copy；BF16 另避免 1,048,576 B head-last cast 中间量，共 3,145,728 B（3 MiB）。这是按原显式张量形状计算的局部独立分配量，非 CUDA allocator 峰值、吞吐或学习收益；布局/dtype copy 后端内部工作区和两次原位屏蔽的实际代价待验。注意内部私有 deferred 调用的 bias MLP forward hook 现在观察到尚未屏蔽的最终 affine；实际 SDPA 输入及普通 MLP 默认输出仍按原语义隔离。 最终定向 CPU 回归30项全部通过（13.333秒，0失败、0错误、0跳过），含两项新增专项、既有静态/可微 Attention、真实 Encoder/Structure 及完整多板 Decoder 梯度。目标 Windows/Python3.11/CUDA BF16、实际依赖、真实数据与全部历史有效待验集中完成。

历史 EC-175：依据 DESIGN §3.3 / §3.5 / §4.4 / §8.3 / §9.2，EC-175 在 EC-174 静态描述符直写基础上，将普通可微空间 Attention 的连续自有减法结果直接原位屏蔽；非连续减法结果保留原 out-of-place 连续化路径，避免改变原范数归约布局。所有现有静态/可微、完整/普通距离/紧凑/镜像/无缓存描述符均在构造时将无效四通道边清零，空间偏置 MLP 直接读取该已屏蔽输入，不再构造相同的整块 descriptor masked copy；每层 affine 输出仍按真实边 mask 屏蔽，普通 MLP 调用保持原防御性输入 mask。保留有向位移、稳定 FP32 norm、真实边和 dummy key 隔离、全 key SDPA、逐层独立 learned bias/Q/K/V、原生 autocast、Dropout/DropPath、两类非重入 checkpoint、完整跨步梯度及1 MiB单集合缓存预算。不通过 detach 或关闭梯度复用工作区，不改源坐标、参数、配置、持久状态、数据/权重 schema。仅在内部生产者已保证输入 mask 及 VJP 隔离时启用 MLP 私有直读提示，不修改其他 MLP 入口。 按实际张量形状，默认 Fine B=1 Q=128 K=1024 的每次 bias 首层输入可避免额外 2,097,152 B FP32 四通道 descriptor 分配；在连续 live 路径另避免 12 B/边的位移 masked copy（例如 B=1 Q=1 K=512 的 Decoder Observation read 为6,144 B，其四通道首层输入另为8,192 B）。此为局部独立分配及实际 storage 直读证据，并非 CUDA allocator 峰值、吞吐或学习改善实测；共享原 descriptor 可能改变持有生命周期。 最终定向 CPU 回归28项全部通过（25.393秒，0失败、0错误、0跳过），包含两项新增专项、既有 Attention、真实 Encoder/Structure 与完整多板 Decoder 训练梯度。目标 Windows/Python3.11/CUDA BF16、真实数据和所有历史有效待验集中验收。

历史 EC-174：依据 DESIGN §3.3 / §8.3 / §9.2，EC-174 补齐 EC-173 的静态几何工作路径：普通流式 Attention（包括未缓存的同集合及独立 query/key 记忆）在两侧坐标均无反向梯度且无 forward-mode tangent 时，直接写最终连续 FP32 四通道描述符；完整、普通距离、镜像与紧凑缓存沿用原选择及消费逻辑。距离缓存准备中的普通整行、镜像缺口和紧凑矩形改为对本次减法新分配的三通道位移原地屏蔽，不再保留独立 masked copy。真实边 mask、FP32 稳定 spatial_norm、全 key SDPA、逐层独立 learned bias、Q/K/V、autocast、Dropout/DropPath、两类非重入 checkpoint 与 RNG、1 MiB 单集合缓存预算均保持。任一侧可微坐标保留原 out-of-place 计算图；forward dual 也不允许静态缓存及 out= 直写，不 detach。不修改参数、配置、持久状态及文件字段。默认 Fine 局部 B=1 Q=128 K=1024 的 CPU profiler 正 self 分配累计：普通流式描述符 10747904→7602176 B；距离准备的位移与 mask 子步骤 3407872→1835008 B。这仅是局部累计分配而非 allocator 峰值、整网速度或 CUDA 显存实测。新增3项 CPU 功能专项，最终26项相关 CPU 测试全部通过（17.752秒，0失败/错误）；目标 Windows/CUDA BF16、真实数据学习及全部旧待验统一完成。

历史 EC-172：依据 DESIGN §3.3 / §8.3 / §9.2，EC-172 将 EC-169–171 的静态同集合反向边距离复用前移到完整描述符及普通 FP32 距离缓存的构建阶段。缓存构建按原两级优先级、预算和 query_chunk 选择同样的槽位；在不超过8个原查询块时，已建立的完整或普通距离行（包括独立完整短尾）为后续块提供反向距离视图，缺失区间才调用原稳定 spatial_norm。完整块仍按原方向生成 Δxyz 及真实边 mask，普通距离块仅对缺失区间构造位移，直接写入独立连续 FP32 距离张量。无来源、超过8块、live 坐标、异源集合保留原有路径，EC-171 紧凑矩形和消费策略不变。不新增模型参数、持久状态、配置或文件字段，不修改学习型 bias、独立 Q/K/V、全 key SDPA、原生 autocast、Dropout/DropPath、checkpoint 和跨步梯度。单集合 backing storage 预算仍为1 MiB，新增路径不改变缓存类型、覆盖或实际保留字节。真实三层 EncoderStage B=2、M=10、Q=3 下，全完整缓存的前向及含重放范数向量均200→128（3400 B）；EC-171 紧凑策略134→128（1576 B），原普通混合策略前向194→164、含重放248→218（1600 B）。默认 Fine 的实际静态几何缓存构建 B=1、M=1024、Q=128、1 MiB 普通距离两行，范数向量262144→245760，缓存字节不变。FP32/CPU BF16 前向、梯度、RNG、真实 backing storage 和极端坐标的 FP32 位模式对照通过。直接相关22项 CPU 测试全部通过（12.124秒，0失败、0错误）；目标 Windows/CUDA BF16、真实数据与全部旧待验统一完成。

历史 EC-171：依据 DESIGN §3.3 / §8.3 / §9.2，EC-171 将 EC-170 的对称距离压缩从等长查询分块推广到末尾短块。保留原完整描述符优先策略；已缓存的普通前缀和独立完整短尾两侧都可作为反向边来源。在剩余连续空缺区间中按原顺序选择紧凑距离矩形，只保留本行及后续空缺区间的 FP32 距离，按实际长短块成本与旧贪心整距策略比较，仅严格增加已缓存查询块数时启用。未覆盖的查询块仍走原有界镜像/流式路径；超过8个原块、无增益、非静态或异源集合保留原路径。每次消费仍重建原方向 Δxyz 与真实边 mask，保持完整 key 集合、独立 Q/K/V 和 learned bias、原 query_chunk、FP32 几何、原生 autocast、Dropout/DropPath、RNG、live 坐标 VJP 及非重入 checkpoint；单集合 backing storage 预算仍为1 MiB，不新增模型参数、配置、持久状态或文件字段。实际三层 EncoderStage B=2、M=10、chunk=3、1600字节预算的原3/3/3/1查询块，EC-170 的1个完整前块+1整距+1空缺+1完整短尾（1600字节）变为两端完整+中间两紧凑矩形（1576字节），覆盖3→4块，含准备范数向量数前向194→134、含完整 residual checkpoint 重放248→134。FP32/CPU BF16 输出逐元素一致，输入/参数 VJP 与 RNG 按原容差对照通过。新增1项专项、扩展原三层专项并保留历史对照，21项定向 CPU 测试全部通过（14.099秒）。正式默认等长分块的缓存类型、预算及工作量保持 EC-170；本轮资源证据为小容量真实模块与定向几何，不承诺整网显存、吞吐或真实学习收益。目标 Windows/CUDA BF16 和全部累计待验统一完成。

历史 EC-170 依据 DESIGN §3.3 / §8.3 / §9.2，EC-170 在 EC-169 反向边复用基础上，针对等长原查询块且块数不超过8的静态同一有序锚点集合，保留完整描述符优先选择，仅当能够比原距离缓存覆盖更多查询块时启用对称距离后缀压缩。第 i 个已选距离块仅独立保存自身及后续 key 的 FP32 距离矩形，前缀由更早已缓存行的反向边恢复，缺失块仍按原镜像区间复用/重算。各块直接重建原方向 Δxyz 和真实边 mask，保持全 key SDPA、独立 Q/K/V 和 learned bias、原 query_chunk、原生 autocast、Dropout/DropPath、RNG、live 坐标 VJP、padding、非重入 checkpoint 及单集合1 MiB backing storage 上限；不规则尾块、超过8块、覆盖无增益等保留 EC-169 路径。默认 B=1、M=384、chunk=128 的缓存由1完整+1距离+1空缺变为1完整+2距离后缀，实际缓存存储仍为1032192字节；M=1024/128 路径保持。实际三层 EncoderStage B=2、M=12、chunk=4、2016字节缓存中，EC-169→170 范数向量数前向288→192、含完整 residual checkpoint 重放384→192，FP32/CPU BF16 输出逐元素一致、输入/参数 VJP 与 RNG 对照通过。新增2项专项、扩展原预算专项，最终20项定向 CPU 测试全部通过（13.629秒）。未改变正式参数、配置、模型/数据文件契约；减少范数向量不等于整体加速或显存改善，目标 Windows/CUDA BF16、真实工业数据及累计待验集中完成。

历史 EC-167 依据 DESIGN §3.3 / §8.3 / §9.2，在 EC-166 原静态同集合空间注意力逐边缓存上，支持原 query_chunk 分块的部分有界重用。整集合超1 MiB 时，能放进剩余预算的完整查询块保存 FP32 Δxyz/距离/有效边 bool，超预算块流式重算，较短末尾查询块可独立入选，严格不改变 SDPA 分块、所有 key、学习型偏置、mask、dropout/RNG、反向与 checkpoint。真实三层 EncoderStage FP32/CPU BF16 前后向与 RNG 对照通过，几何准备前向9→5、checkpoint 前后向18→8（含缓存准备）；默认 B=1、M=384、chunk=128 可保存1块835584字节，三层理论9→7；M=1024 原单块超预算仍流式。新增两项专项、相关10项 CPU 回归通过；整模块测试尝试超时，未视为通过；CUDA 与实际整网性能待验。不改原 DESIGN/DATA_SPEC、正式 YAML、模型/权重和生成/评分语义。

历史 EC-166 依据 DESIGN §3.3 / §8.3 / §9.2，在 EC-165 key 布局复用基础上，仅对一次 Encoder 编码中同一有序静态 xyz/mask 集合、至少两个启用空间偏置的 GRC Block，以原 attention_query_chunk 划分共享 FP32 Δxyz、距离及真实边 bool mask。按完整分配容量 B×M×M×17 字节判定单集合 1 MiB 缓存预算（含 padding）；超限、live 坐标、无偏置及单偏置消费者保留原流式计算，不通过 detach 获取资格。每块独立 Q/K/V、学习型偏置 MLP、全 key SDPA、Dropout/DropPath、无效边隔离及原生 autocast 保持。不可变描述符显式传入原 checkpoint 帧，不在 module、跨集合或跨 encode 保存，不增加参数、buffer 或配置；AttentionKeyLayout 仅增加一个带默认 None 的运行时字段，权重及文件 schema 不变。真实五 stage 六块小容量对照中逐边准备按集合 16/8/4 分别由 8/2/2 降至 4/2/1（总12→7），缓存集合 checkpoint 反向不再构造；FP32/CPU BF16 前向逐元素一致，梯度及 RNG 对照通过。正式 B=1 默认容量1024/384/128、深度2/3/4、query_chunk=128 时，前两级超预算保留流式，第三级逐边准备由4次降至1次，静态描述符与掩码共278528字节（272 KiB）；该结论为路径与张量大小推导，不是默认整网吞吐或显存实测。缓存可能延长几何持有生命周期，1 MiB 是单集合描述符上限，不是累计显存或临时算子上限。

历史 EC-165 依据 DESIGN §3.3 / §8.3 / §9.2，Encoder 在一次前向内按连续同容量且实际保留同一 xyz/mask 对象的 stage 组，仅为至少两个全局 Attention 消费者准备一份 key 有效性、安全掩码及按需 FP32 屏蔽坐标。跨容量采样切换新布局；独立单块、无 Attention、全组关闭空间偏置均保留必要的最小路径。混合空间偏置按组内启用消费者的并集准备坐标，关闭偏置的块只接收 mask 布局。各块独立的特征、Q/K/V、空间偏置 MLP、全 key SDPA、真实边 mask、Dropout/DropPath、分块和原生 autocast 不变；非重入 checkpoint 显式接收原 live 布局，不闭包捕获可变 holder，不 detach 连续坐标。无模型参数、buffer、配置或文件 schema 改动，不缓存完整逐边几何或注意力矩阵，不跨 encode 保留布局。实际七块四 stage、三有序集合 CPU 专项的布局准备由7次降至3次，checkpoint 反向不增加共享准备次数；正式默认九块三容量按路径推导为9→3（非默认容量实测）。布局持有周期改变及共享节点梯度累加舍入可能影响实际资源和末位精度，不承诺整网峰值、吞吐或学习收益。本轮新增两项专项，直接相关9项 CPU 测试全部通过（30.877秒，0失败/错误）。

历史 EC-164 依据 DESIGN §3.5 / §4.4 / §8.3，RGFormer.encode 对同一次构建的 Observation Memory 在两个注意力消费者之前仅准备一份保留原 dtype 与 autograd 的屏蔽特征，以及一份 key 有效性与安全掩码。FP32 屏蔽坐标按两侧空间偏置需求的并集准备，关闭偏置的一侧不持有坐标；两侧均关闭时不构造坐标。Structure 的动态 U、Decoder 的逐步查询、每层独立 Q/K/V 与偏置、原生 autocast、真实边 mask、空记忆隔离、checkpoint 与完整跨步梯度均保留。共享仅在本次 encode 内，由明确的同一 MemoryBank 来源建立，不按数值或存储地址判断，不新增持久状态、模型参数、配置或文件 schema。正式默认多层配置中原两个模块各自准备一次，合为一次；默认 FP32 512×256 观测特征少构造一份 512 KiB 局部输入，另有必要的 512×3 FP32 坐标与 mask 准备复用。共享节点可能改变低位梯度累加顺序，更长的特征持有生命周期与实际 autocast、checkpoint 保存/重算策略可能抵消资源收益；不承诺整网峰值或加速。本轮新增两项专项，直接相关7项 CPU 测试全部通过（29.971秒，0失败/错误）。

历史 EC-163 依据 DESIGN §3.4 / §8.3，ObservationMemory 在单次构建内按有序源坐标与 mask 的对象身份复用静态插值计划。相同容量的 Encoder stage 可以保留同一 xyz/mask 对象，因此重复的 KNN、精确距离修复、FP32 逆距离权重和有效级布局只准备一次。细源级仍使用采样索引直接 gather；其他级即使与细源级共用坐标，也仍按原插值规则处理。各级独立投影、特征张量、融合权重和梯度保持不变，不按数值相等、存储地址或形状合并不同源，不跨构建保存计划，不新增模型参数、配置或文件字段。真实同容量 Encoder 专项中插值计划构造由2次降至1次，checkpoint 反向不再查询；独立源布局、重复点、空样本、padding、FP32/CPU BF16 与反向对照通过。正式默认不同源容量不因此减少 KNN 次数；目标 GPU 性能及整网学习仍待验。直接相关 CPU 回归16项全部通过（4.877秒）。

历史 EC-162 依据 DESIGN §3.3 / §3.5 / §8.3 / §9.2，将 GRC 全局自注意力及 Structure Encoder 自注意力中相同对象、相同 mask 的 Q/K/V 投影前特征屏蔽合并为一份 live 输入；相同坐标对象及 mask 复用已屏蔽的 FP32 key 坐标作为 query 坐标。同一 mask 的有效 query 必然具有有效 key，直接使用原 mask；全空样本仍经原 dummy key 和输出清零隔离。严格按对象身份判断，不凭数值相等、形状或存储地址合并；不同图来源、不同 mask、通用固定记忆投影保留独立准备。独立 Q/K/V 权重、原生 autocast、全部 key、动态空间偏置、Dropout、分块及整层 checkpoint、无效边梯度隔离保持，不新增持久状态、参数、配置或 schema。专项实际观察同集合特征存储2→1、坐标存储2→1；默认 Fine 1024×96 的 FP32 局部每次准备少一份特征及坐标，按形状为405504字节（BF16 特征时208896字节），非 allocator/整网峰值。共享 VJP 可改变 FP32/BF16 累加舍入；推理时共享特征可能持有至读完全部块，真实设备资源/性能及学习统一待验。 直接相关回归18项（17通过、1目标CUDA BF16跳过、0失败/错误，23.932秒）。

历史 EC-161 依据 DESIGN §3.5 / §8.3，在至少两层 Structure Encoder 的每次编码中仅准备一次固定 Observation Memory 的特征屏蔽、key 有效性和安全掩码、FP32 屏蔽坐标；各层及 checkpoint 重放显式复用同一份 live 输入。每层独立 K/V、原生 autocast、动态 U 查询与每层空间偏置、结构自注意力、输出掩码及空记忆梯度隔离保持不变。零/单层保留原路径，不新增参数、buffer、配置或文件字段。三层实际 Cross-Attention 的 K/V 输入存储由3份变为1份；两项 CPU 专项通过，含 FP32/CPU BF16、分段及整层 checkpoint、冻结、NaN padding、空记忆、随机状态和动态 U。共享节点可能改变梯度加法末位；关闭 checkpoint 时减少重复输入保存，启用时需保留原可重算的准备输入。目标 CUDA 资源、实际学习及全部旧待验集中完成。 直接相关回归89项（85通过、4目标CUDA BF16跳过、0失败/错误，151.740秒）。

历史 EC-160 依据 DESIGN §4.4 / §8.3，将至少两层 Decoder 的固定 Observation/Structure 特征输入屏蔽移到每序列一次的准备阶段。共享两份保留原 dtype 和 autograd 的 sanitized features，独立层 K/V 权重、输出 padding mask、原生 autocast、EC-159 坐标布局及每步读取保持不变；checkpoint 显式使用相同输入，反向不再重复该输入屏蔽。单层及通用 SpatialAttention 保留原自包含路径，不修改 Memory 字段、参数/buffer、训练配置、历史、生成或文件 schema。真实两层三板 N+1 监督对照和混合 NaN padding/冻结/推理两项 CPU 专项通过。按默认六层、512/64×256 的合成 FP32 固定记忆投影，独立输入存储12→2，无 checkpoint 的该输入保存存储3,538,944→589,824字节；checkpoint 下原输入屏蔽可重算，新路径额外保存589,824字节，换取共享计算。这是局部存储证据，非 CUDA/整网峰值、加速或学习收益。共享输入节点可改变梯度加法末位；目标 Windows/CUDA 和实际资源、全部旧待验集中完成。 直接相关 CPU 回归62项（59通过、3目标CUDA BF16跳过、0失败/错误，68.113秒）。

历史 EC-159 依据 DESIGN §4.4 / §8.3，将固定 Observation/Structure 记忆的 key 有效性归约、空记忆 SDPA 安全掩码和 FP32 屏蔽坐标移到每序列一次的准备阶段。各层与各步共享这两份不可变布局，反向 checkpoint 显式接收原布局，不重建；每层独立 K/V、逐查询参考和关系偏置、原始真实边 mask、空记忆的零输出及无效边梯度隔离保持。结构连续坐标仍有 live FP32 梯度，不 detach，不新增参数/buffer/文件字段、训练配置或生成上限。实际两层三板 N+1 监督原逐读路径需16次 key 布局准备，新路径为2次，反向重算不增加；默认六层、100板的101步理论布局次数1212→2（非整网耗时或峰值显存实测）。两项新增 CPU 功能测试通过；直接相关回归107项（103通过、4目标CUDA BF16跳过、0失败/错误，95.375秒）。含 FP32、CPU BF16 checkpoint、冻结 Decoder 的真实监督、混合空/非空记忆、关闭空间偏置、推理及梯度隔离。共享坐标屏蔽节点可能改变 FP32 梯度加法末位，不承诺所有设备逐位一致或加速；目标 Windows/CUDA、实际资源及全部旧待验统一完成。

历史 EC-158 修复 DESIGN §8.4 阶段余弦退火中 1+cos(πu) 在末端消减有效位、以及先计算半个学习率范围引起的提前下溢。实际 ηmax=.02、U=10**9、W=0、k=U-1、min_lr_ratio=0，旧值为0，新值约4.9348022104e-20；合法极小 host 学习率的部分可表示结果也不再被半范围提前舍入消除。正式调度按整数 elapsed/duration 与 remaining/duration 分段计算半角正弦平方，在接近峰值处保留下降量，在接近下限处保留剩余量；先计算无量纲系数再乘 ηmax。准确保留峰值、阶段末下限、单 update、warmup、模块倍率及实际成功 update 编号，准确中点使用存储 binary64 标量的有理数计算，一阶段至多一次。不改变 AdamW、FP32 参数/状态、Weight EMA、正式配置、网络与文件 schema。新增2项功能测试；完整 tests.training_engine 51项（50通过、1目标CUDA BF16跳过、0失败/错误，18.053秒），含真实小容量多阶段训练及冻结/解冻 EMA。长预算末端测试直接进入原生 AdamW 的单次真实参数更新，并非实际执行十亿次 update。普通调度的末位舍入可不同；不承诺所有 host 极端输入正确舍入或设备原生 AdamW 对任意极小 LR 的可表示性。目标 Windows/CUDA、真实工业学习及所有既有待验集中完成。

历史 EC-157 将正常系数 Weight EMA 的 FP32 存储位模式判定前置：完全相同的有限非零端点及 +0/+0 工作块直接返回，不构造浮点插值、不压缩整数候选、不写回；有限不同且至少一端非零的行直接走原同指数、跨指数、异号局部及精确 radix 内核。只有存在 NaN/Inf 或含 -0 的零对时才保留原完整工作块形状的原生 lerp/乘加，按位选取例外值，避免改变标量/向量化后端的符号零行为。独立大状态依然逐 tile 遍历，完全恒值的多状态 pack 不回写 owned shadow；冻结但 raw 与 shadow 不同的行继续按真实全局调度更新，不按 requires_grad 跳过。极端主系数、decay=0、warmup、非浮点 buffer、既有精确算术及外层262144元素工作块不变。新增2项功能测试，41项直接相关 CPU 回归全部通过（10.269秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。同一262144元素合成权重块 CPU 配对中位耗时（ms，旧→新）：恒值 8.345→1.899，全部近距离扰动 21.277→17.314，每8行1行扰动 8.601→7.970；三组新旧位模式一致。仅为局部合成 CPU 输入，不代表整网、CUDA 或真实学习收益。目标设备前置判定的额外同步、例外比例、跨设备打包与默认容量资源/真实工业训练统一待验。

历史 EC-156 将 Weight EMA 的分类掩码、候选索引、原生浮点中间量及跨设备/异精度 raw 转换纳入独立的 262144 元素外层工作块；原同指数/局部跨指数/精确 radix 工作块保持不变。连续状态使用一维视图分片，非连续状态沿逻辑维递归 narrow，不复制完整状态、不替换 shadow 存储。有限输入仍按实际 binary64 decay 和存储 FP32 端点执行原精确舍入，保留非有限传播、符号零、warmup、更新频率、整数 buffer、pack 和独立快照语义。默认网络 33642375 参数，没有单个状态超过外层上限，因此不声称默认容量提速。实际合法扩宽构造 decoder.ffn.hidden_dim=2048 含18个524288元素状态，共9437184元素；真实首层 gate.weight 的单次外层工作范围524288→262144（两个块），合成 raw 扰动下与原未分块数值内核逐位一致。新增2项 CPU 功能测试，直接相关39项全部通过（8.891秒），含实际默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、跨设备传输、FTZ、分块同步与实际峰值/吞吐、真实工业训练和全部累计待验统一完成。

历史 EC-155 补齐正常 decay 下异号 FP32 凸组合的全区间舍入缺口。实际默认 decay=.999、shadow/raw 位模式0x173cd541/0x9498fdfb 时旧结果0x173ca3b1，新值及独立参考0x173ca3b0；另一默认算例0x45c66d56/0xcab13046 从0x44064cef恢复为0x44064cf3。异号有效指数差≤8的有限非零端点对（允许一端为零）复用两字整数乘积和共享最终格点舍入，对齐后距离为两端幅值之和，严格小于2**33；先判定跨零方向、精确幅值下界及分数 half/sticky，再一次 nearest-even 写回。真正抵消为+0，非零残差舍入为零保留其符号。若抵消后需低于局部正规网格的更细格点，则由原端点的精确 radix 归约恢复；有效指数差>8的异号行与原宽同号行共享原4096行通用 radix 工作块，局部工作块最多65536行。移除原异号近抵消/极小结果候选带的依赖，保留同号、极端主系数、非有限传播、零对原约定及 decay=0 直接复制。不增加设备 FP64、持久状态、配置或部署 schema，不改正式 EMA 公式、AdamW、原位影子、pack、调度及独立快照。新增2项专项，37项直接相关 CPU 功能回归全部通过（6.253秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、跨设备、异号候选及 finer 回退工作区和同步、整网资源、真实工业学习与全部累计待验统一完成。

历史 EC-154 将 EC-153 尚存的同号跨 binade 首次相邻更新修复推广至全部跨指数有限端点。实际默认 decay=.999、shadow/raw 位模式0x3c059ffb/0x3cdf5d23 时旧结果0x3c05f023，新值及独立参考0x3c05f022；跨9及10个有效指数的默认 decay 算例亦修复。有效指数差≤9的行以较小指数为局部整数单位，对齐24位尾数，复用两字 radix-2**30 精确乘积、整数商及分数 half/sticky；下降方向保留1-r，按最终指数选择输出格点并一次 nearest-even 写回，包括次正规/正规过渡、进位和正负方向。更宽指数行复用原精确 radix 核。局部跨指数整数工作块最多65536行、宽指数及原异号候选最多4096行；原同指数262144行工作块、极端主系数、非有限传播及零对约定保留，不重复归约已修复行。不新增设备 FP64 或持久状态，不改变正式 EMA 凸组合、原位影子、pack、调度、独立快照、AdamW、配置或部署 schema。新增2项专项，35项直接相关 CPU 功能回归全部通过（8.383秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、跨设备、额外候选压缩/工作区和整网资源、真实工业学习及全部累计待验统一完成。

历史 EC-153 将 EC-152 的同号同 binade 首格点修复推广至全部合法更新距离。实际 decay=.99、shadow=1、raw=1+150*2**-23 时旧位模式0x3f800001，正确及新值0x3f800002；decay=.9、raw=1+15*2**-23 时旧0x3f800002、新0x3f800001。使用实际 binary64 较小系数的精确整数比、FP32 存储格点距离与两字 radix-2**30 乘积，联合整数商、guard/sticky 和最终格点奇偶，一次 nearest-even 写回正常及次正规同指数行。按需压缩并分块，每个整数算术工作块最多262144行，不对同指数已修复行再次执行原4096行精确 radix 核；跨 binade 首格点、原近抵消/极小、极端主系数、非有限传播与零对语义保留。保持正式 EMA 凸组合、FP32 原位状态、pack、调度、独立快照及部署 schema，不新增设备 FP64 或持久状态。新增2项专项，直接相关33项 CPU 测试全部通过（4.900秒），含实际 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、额外压缩/索引及实际资源、真实工业学习与全部累计待验统一完成。

历史 EC-151 修复合法 decay 接近 0 或 1 时，原 FP32 主系数舍入为 1、正常量级凸组合丢失可表示更新的问题。decay=2**-25、shadow=-1、raw=1，以及 decay=1-2**-25、shadow=1、raw=-1，旧值均为1，正确值及新值均为1-2**-24（0.9999999403953552）；负向对称。以实际 host 主系数是否达到 FP32 的 1 舍入中点选择异常路径，覆盖 binary64 补数本身舍入到中点的窄区间。将 EC-147 极小 decay 预筛对称推广至两个主端点，使用实际存储 FP32 指数及严格相邻半间距界保留可证明不变的行；在较小系数不超过2**-25时额外排除同号同 binade 或较小远端的必然不变行。剩余有限候选由原 binary64 系数/FP32 端点 radix 核一次 nearest-even 写回，每块至多4096行。同步修复该核在部分分母位数和最大端点指数下第三 scatter 地址越界（即使第三字为零也必须合法）；分配同时满足值域及地址上界，最宽仍47个 limb。默认 decay=.999、原普通路径、非有限传播、FP32 影子存储、pack、调度及部署 schema 不变，不新增设备 FP64 或持久状态。新增2项 CPU 功能测试，直接相关29项全部通过（含真实默认 EMA 多阶段网络回归，4.296秒）。目标 Windows/CUDA、FTZ、实际候选及资源、真实工业学习与全部累计待验统一完成。

历史 EC-150 修复原双字补偿即使通过公共指数跨度检查，仍可能因第三个低位被舍弃而错误选择正常 FP32 中点邻值的问题。在 decay=2**-72*(1+2**-25+2**-48)、shadow=2**72、raw=-1+2**-24 时，原结果为3*2**-25（8.940696716308594e-8），正确值为3*2**-25+2**-47（8.94069742685133e-8）；负向对称，2**-73 至 2**-75 的系数亦复现。将原有限近抵消候选及极小结果候选统一交给 EC-147 的精确 binary64 系数/FP32 存储端点 radix 整数归约，一次 nearest-even 恢复；合并候选压缩，精确工作块上限4096行，移除旧 EMA 私有双字系数拆分和近抵消近似归约路径；极小 decay 预筛复用相同候选写回入口。普通 lerp/乘加、非有限传播、候选带、正式配置、FP32 影子存储、原地状态、调度及 pack 不变；无设备 FP64 或持久状态增加。新增2项，直接相关27项 CPU 测试全部通过（unittest 4.815秒），含真实默认 EMA 多阶段网络回归。目标 Windows/CUDA、FTZ、候选率和实际资源、真实工业学习及全部累计待验集中完成。

历史 EC-149 修复正常 decay 的异号近抵消候选在既有公共指数跨度保护失败时，错误退回原舍入乘加的问题。实际 decay=2**-100*(1+2**-25)、shadow=2**100、raw=-1+2**-24 时，旧值2**-24、新值3*2**-25（约5.96046448e-8→8.94069672e-8）；当系数再含2**-48 尾项时，极远补偿项决定正常 FP32 中点的舍入方向，新结果3*2**-25+2**-47。仅对原有限近抵消候选且既有双字补偿未通过安全检查的行（以及原 EC-148 极小结果候选）复用精确 binary64 系数、FP32 端点位模式和 radix 整数归约，一次 nearest-even 写回；保留原候选带、普通路径、通过安全检查的非极小双字补偿、极小 decay 专用路径、非有限传播、状态调度与 pack。共用原候选压缩及最多4096行精确工作块，不增加设备 FP64 或持久状态。新增2项、直接相关25项 CPU 测试全部通过（5.405秒），含真实默认 EMA 多阶段网络回归。目标 Windows/CUDA、FTZ、资源、真实工业学习及累计待验统一完成。

历史 EC-148 修复正常 decay 下 Weight EMA 极小凸组合的物理 FP32 提前舍入。令 u=2**-149，decay=.3、shadow=-10u、raw=5u 时旧结果0、新结果u；默认 decay=.999、shadow=-8089677u、raw=14443881u 时旧结果-8067144u、新结果-8067143u。对初始或既有补偿后绝对值不大于2**-125的有限候选，复用 EC-147 的精确 binary64 系数与 FP32 位模式整数归约，一次 nearest-even 写回。原正常尺度 lerp、异号补偿、非有限传播、极小 decay 路径、调度及影子存储保持；原全状态候选压缩合并，候选内分流，精确工作块最多4096行；不增加设备 FP64 或持久状态。新增2项，直接相关23项 CPU 测试全部通过（22项优化器2.677秒，1项真实网络9.716秒）。CUDA/FTZ、实际资源、真实工业学习和全部旧待验集中验证。

EC-147 修复合法极小 Weight EMA decay 在转换为 FP32 标量时提前下溢、使可表示的历史权重贡献错误丢失的问题。实际输入 decay=2**-160、shadow=2**100、raw=0，旧结果0，新结果2**-60。仅当 0<decay<2**-126 时启用异常路径；以已存储 FP32 位模式和实际 Python binary64 配置系数的精确整数比，在设备内计算 raw+decay*(shadow-raw)，最后一次 nearest-even 恢复 FP32。利用指数与最小相邻 FP32 半间距的严格界排除无舍入影响的非零 raw，仅对剩余有限候选每4096行处理；复用共享 radix-2**30 舍入内核，最多47个 limb，不增加设备 FP64、持久状态、网络参数或配置。默认 decay=0.999、正常系数、原非有限传播、warmup/全局调度、整数 buffer 复制、原地影子存储及独立 raw/EMA 快照保持。新增2项专项，实际优化器和真实模型 EMA 相关21项 CPU 测试全部通过。目标 Windows/CUDA、FTZ、实际资源、真实学习及全部既有待验集中验证。

历史 EC-146 修复已加权 Plate 与 EOS 分别恢复为物理 FP32 后再相加造成的假零或额外量化单位。在原 EC-145 的真实双板 N+1 算例中，Plate 实际样本贡献为0.625u，EOS 贡献为ln(2)u（u=2**-149），旧总损失2u，按联合归约应为1u；另一单板算例的0.25u与Softplus(-1)u分别舍入为0，联合后恢复为u。新版利用原 Hungarian CPU 已选代价及实际存储阶段 Plate 权重预筛，仅对可能处于极小总损失带的样本，保留两项独立的2**-160工作单位并在总和后一次恢复FP32。单板单位权重也可收集私有工作值；EOS 极负尾部复用原二进制恢复，普通未加权指标与小阶段权重的乘积先在工作单位形成。原公开组件/未加权样本日志、匹配矩阵、D4/Hungarian、N+1 自身历史、解析 VJP、正常样本和非有限拒绝保持。新增1项独立专项并更新原真实网络回归；完整监督模块64项（63通过、1目标CUDA BF16跳过、0失败/错误）。目标设备、真实工业学习及全部既有待验集中验证。

历史 EC-145 修复选中板件代价先按物理 FP32 逐板舍入、再求样本均值造成的假零或额外量化单位。默认阶段 Plate 权重1.0 的双板算例中，实际代价分别为0.25u、1u（u=2**-149），旧逐板存储[0,u]的均值为0，正确样本均值0.625u应舍入为u；新版在原匹配后2**-160工作单位内先归约选中角点与厚度项，再独立恢复未加权样本指标和阶段加权值。多板样本及单板非单位阶段权重均可经原 CPU 预筛进入恢复；普通样本、单板公开指标、FP32 匹配矩阵、D4/Hungarian 选择、各公开组件代价、原解析 VJP 和完整自身历史不变。新增2项通过，完整监督模块63项（62通过、1目标CUDA BF16跳过、0失败/错误）。目标设备、真实数据及全部旧待验集中验证。

历史 EC-144 修复实际 D4/Hungarian 板件匹配中极小角点代价与厚度代价分别舍入再求和引起的假零、假非零和错误配对。复用 EC-138 已有候选压缩与四角二进制工作均值，在 2**-126 工作单位内合并由实际存储厚度差及 beta/h0/厚度权重计算的径向代价，最后恢复联合 FP32 代价。仅有限正贡献且两项物理代价均低于原 2**-125 风险带的候选进入；原严格 D4 角点最小不变，原角点 FP32 并列时仅在并列中比较联合代价，联合仍并列保留首最小。原矩阵分块、全局 Hungarian、三字段组件指标、既有解析 VJP、阶段权重、完整 N+1 自身历史、模型和配置不变。两块实际正常尺寸板件的非对应代价约 .35u+.35u（u=2**-149），旧矩阵全零恢复为对角1u、非对角0，真实匹配 [0,1]→[1,0]；另 .55u+.55u 从错误2u恢复1u。真实双板 FP32/CPU BF16 checkpoint 的两个独立组件指标均0、联合 Plate 指标恢复1u，原未舍入阶段加权值与中心/厚度预测头梯度通过。新增2项通过，完整 tests.set_supervision 分组61项（60通过、1目标CUDA BF16跳过、0失败/错误；13.556+25.445秒）。不宣称全域正确舍入、真实工业发生率或性能收益，目标设备及全部旧待验统一验证。

历史 EC-143 修复合法极小阶段 Plate 权重经过 N 板均值及四角均值时提前舍入、使选中角点径向梯度出现假零或假非零的问题。仅当实际存储 FP32 阶段权重/(4N)低于最低正规值且选中几何存在梯度时，保留原 D4 选中的 live 角点差和已有宽范围工作单位，在二进制尾数/指数中联合计算上游、阶段权重、板数、四角权重及径向方向，最后一次恢复各物理角点差的 FP32 VJP。前向、未加权日志、D4 首最小、Hungarian、既有厚度联合 VJP、自身预测历史、网络和配置不变。两板法向偏移±.2、阶段权重5u（u=2**-149）时，每角原梯度0恢复为±u，经原 FP32 角点求和的中心梯度为±4u；单板偏移.012、beta=.02、阶段权重3u时，原每角假非零梯度恢复为0。真实双板 RGFormer 的 FP32 中心预测头偏置梯度恢复为-8u，FP32 与 CPU BF16 checkpoint 均通过。新增2项通过，完整 tests.set_supervision 分两组执行59项（58通过、1目标CUDA BF16跳过、0失败/错误；11.869+22.033秒）。不宣称整个几何/网络梯度在次正规区正确舍入；后续 FP32 求和、FTZ、真实数据学习和实机资源集中待验。

EC-142 修复合法极小阶段 EOS 权重在 ADD 组均值及 EOS 半权重反向中提前舍入的问题。仅当实际存储 FP32 EOS 权重/(2N) 低于最低正规值且 logits 有梯度时，在二进制工作单位联合计算上游、阶段权重、组系数和既有 Softplus 斜率，最后恢复 FP32 梯度。保持平衡 BCE 前向、原阶段加权值、未加权日志、Plate/D4/Hungarian、自身预测历史和默认配置不变。两个 ADD 和终止 EOS 的零 logits、阶段权重5u（u=2**-149）时，原 logits VJP [0,0,-u] 恢复为 [u,u,-u]；实际双板 RGFormer 的 FP32 EOS 预测头偏置梯度为 +u，CPU BF16 checkpoint 同样通过。新增2项通过，完整 tests.set_supervision 57项（56通过、1目标CUDA BF16跳过、0失败/错误，30.622秒）。目标设备次正规/FTZ、完整实机与真实数据学习集中验证。

历史 EC-141 修复合法极小阶段 Plate 权重在多板均值反向中提前下溢、后续厚度归一化本可恢复的梯度被错误归零的问题。仅当实际存储 FP32 阶段权重/板数低于 FP32 最低正规值、厚度项启用且选中厚度差有梯度时，通过私有解析 VJP 在二进制工作单位中联合计算上游梯度、阶段权重、板数、厚度权重、h0 与径向斜率，最后恢复物理梯度。原前向加权 loss、未加权日志、D4/Hungarian、公开匹配接口、角点 VJP、原自身预测历史及跨步图保持；普通权重与禁用/冻结厚度仍走原路径。两板实际匹配的厚度 VJP 从 [0,0] 恢复至 [±8.271806125530277e-25]，前向加权值 1.654361342202596e-26 不变。新增2项通过，完整 tests.set_supervision 55项（54通过、1目标CUDA BF16跳过），包括真实双板 RGFormer FP32/CPU BF16 checkpoint 与厚度预测头反向。目标设备FTZ、资源、真实工业学习及全部累计待验集中验证。

历史 EC-140 修复 EC-139 仍使用已舍入厚度代价进入阶段 Plate 权重的数值缺口。保持公开 FP32 代价矩阵、全局 Hungarian、D4 首最小、匹配后物理代价及未加权日志；仅复用有效存储 FP32 阶段 Plate 权重>1、原样本均值处于极小风险带的匹配后工作区，将实际存储厚度差、h0、beta 与厚度权重的二进制尾数/指数直接恢复至2**-160工作单位，与原角点工作单位或未恢复伴随项合并，样本均值及阶段乘法后一次恢复物理量。未增加矩阵计算、设备同步、FP64 生产运算或持久状态；原解析厚度与角点 VJP、完整跨步梯度不变。普通板厚 .04/.0425、h0=.01、beta=.02、厚度权重2**-149、阶段 Plate 权重2**100 的实际单板旧加权项0→约4.2632592e-16，独立 binary64 参考约4.2632589e-16，原/新厚度 VJP 均约1.7763568e-13。新增2项通过，完整 tests.set_supervision 53项（52通过、1目标CUDA BF16跳过），包含真实双板 RGFormer FP32/CPU BF16 checkpoint 的全零存储匹配成本、非零实际加权 loss 与厚度头梯度。目标设备FTZ、资源及真实工业学习和全部累计待验集中验证。

历史 EC-139 修复 EC-138 恢复后的极小 D4 角点均值仍可能在阶段 Plate 权重之前舍入为零或丢失有效位的问题。保持公开 FP32 代价矩阵、Hungarian、D4 首最小、匹配后 per-pair 代价及未加权日志不变；仅当有效存储 FP32 阶段权重>1、选中样本代价均值处于原极小风险带时，从原已恢复的选中四角差保留 2**-160 工作单位，合并已有存储厚度代价、样本均值和阶段权重后恢复物理量。利用已传至 CPU 的 Hungarian 选中代价作保守预筛，不新增设备同步；工作量限于匹配后 O(N)，原 live VJP 与完整跨步梯度不变。普通 beta=.02、单板真实几何的旧加权项0→4.440891569105034e-16，与独立存储参数参考一致，中心 VJP 原/新相同。真实双板 RGFormer FP32/CPU BF16 checkpoint 的全部存储匹配代价为0时，恢复实际非零 Plate 加权损失及原中心/旋转预测头梯度。新增2项通过，完整 tests.set_supervision 51项（50通过、1目标CUDA BF16跳过）。目标设备FTZ、实际资源、真实数据学习和全部累计待验集中验证。

历史 EC-138 修复 D4 四角径向 SmoothL1 代价在物理 FP32 次正规范围内先逐角舍入再平均产生的假零或错误末位。对原均值低于2**-125的有限非零候选，按原已恢复的角点差和存储 beta，以二进制工作单位计算各径向项，按原 opposite-pair D4 顺序归约后一次恢复物理量；匹配矩阵、选中重算共用校正值，原 live VJP 不变。正常长宽及默认 beta=.02 的极小旋转/平移合成例中，四角真实代价约[.49,.49,1.49,1.49]u，旧均值0→1u（u=2**-149），两板 Hungarian 从错误对角配对恢复正确交叉配对；真实双板 RGFormer 的加权 Plate 项0→2**-50，中心/旋转预测头梯度通过。新增2项通过，完整 tests.set_supervision 49项（48通过、1目标CUDA BF16跳过）。目标设备FTZ、近舍入中点、候选同步与资源、真实数据及全部累计待验集中验证。

历史 EC-136 修复 D4/Hungarian 中相对角点提前舍入造成的薄板几何差异丢失。对有限、半尺寸可精确表示、原局部乘积尺度为正常 FP32 的近零角点差分量，从实际存储中心及四项有符号旋转轴×半尺寸联合精确归约，一次舍入至 FP32；普通、同一局部因素同角点、轴对齐精确局部项及既有宽分量路径保留。实际45°旋转薄板宽度约1e-5、相差9.094947017729282e-13，匹配代价0→1.033975686805194e-23，宽度 VJP 0→-2.2737367544323206e-11；两板错配恢复为正确全局配对。矩阵及匹配后重算共用内核，原解析梯度和正式 D4/Hungarian/Plate/EOS 定义保持。新增2项通过，完整 tests.set_supervision 45项（44通过、1目标 CUDA BF16 跳过）；含真实双板 RGFormer FP32/CPU BF16 checkpoint 训练损失和预测头梯度。目标设备及全部旧待验统一验证。

历史 EC-135 修复匹配后 Plate 样本均值在阶段权重前的提前下溢。多板、非单位有效 FP32 权重、有限正峰值且原均值低于 FP32 最低正规值时，将实际匹配代价转换到二进制工作单位，先归约均值并乘阶段权重，最后恢复物理单位；原未加权日志、普通路径、匹配与解析 VJP 不变。真实 D4/Hungarian 两板代价 [2**-149,0]、权重 2**100 的加权项 0→8.881784197001252e-16，中心 VJP 与旧 live 图逐位一致。新增2项通过，完整 tests.set_supervision 43项（42通过、1 CUDA跳过），包括实际双板 RGFormer FP32/CPU BF16 checkpoint 的总损失和反向。目标环境及全部旧待验统一验证。

历史 EC-134 修复平衡 EOS BCE 的极小组均值及阶段权重提前下溢。全部带符号 BCE logits < -80 且未加权或加权值处于4倍 FP32 最低正规值以下时，以最大带符号 logit 为公共参考，归约相对指数并保留二进制工作单位；分别恢复未加权日志与真实加权 EOS 项，不再对已舍入为零的日志值乘阶段权重。普通路径、原解析 VJP、ADD/EOS 平衡、Hungarian、Plate/EOS 两项监督及完整跨步梯度保持。合成 [-103.5,+103.5] 的未加权 BCE 从0恢复至2**-149；[-110,+110]、权重1e30 的 EOS 监督从0恢复至约1.688912e-18。新增2项测试通过，完整 tests.set_supervision 41项（40通过、1目标 CUDA BF16 跳过），含实际两板 RGFormer FP32/CPU BF16 checkpoint 的阶段加权 loss 和反向。目标设备 FTZ、极端舍入边界、实际资源和全部旧待验统一验证。

历史 EC-133 将历史关系的 FP32 投影补偿从整段历史的稠密计算改为候选筛选、按原行号压缩及最多4096行的补偿工作块；无候选直接返回原 live 点积，精确三/六乘积回退跨块仅再压缩一次。保留 EC-73/127–132 的候选判定、TwoProduct/TwoSum、宽跨度与次正规一次舍入、非有限传播、原双线性 VJP、正式七维关系和完整跨步梯度。实际合成历史6个长度的原/新七维输出逐位一致；8192、32768板前缀局部 CPU 中位耗时分别13.032→6.233ms、44.918→23.808ms，16板1.501→1.633ms略慢。新增2项、直接相关23项 CPU 功能测试全部通过（29.499秒）。目标 CUDA 候选压缩同步、峰值资源与实际吞吐/学习、全量回归集中待验，不承诺整网加速。

历史 EC-132 修复 Decoder 历史法向投影在有限异号近抵消、第三项超共同单位跨度且既有主导乘积互抵快捷路径不能证明结果时退回普通点积的问题。复用 EC-130/131 设备内三/六项精确二进制归约与4096行分块，不丢弃决定最近偶数舍入的微小第三项。实际6D法向与正常尺度中心构成的两条法向距离约 2.98023224e-8→5.33120144e-8，与独立 Fraction 最近偶数参考一致；新增2项、直接相关21项 CPU 测试全部通过（12.146秒）。保留普通和既有已证明的快捷路径、原 live 双线性 VJP、正式七维关系、模型参数、训练监督、生成、评价与配置。目标 CUDA/FTZ、长历史资源、全量回归及真实学习集中待验。

历史 EC-131 修复 Decoder 历史法向投影中多个独立 FP32 乘积下溢、错误舍入及假零：在有限小和/原异号近抵消候选中识别实际存储非零因子与最低正规边界乘积，并在已选补偿结果接近次正规边界且乘积格点足够细时，复用 EC-130 设备内整数精确归约，将三项或含中心尾字的六项共同一次 nearest-even 舍入。统一候选压缩与4096行工作块；通过无保存张量的数值选择 VJP 直接传递原 live 双线性导数，避免校正结果再加浮点零。实际6D法向及正常FP32中心分量构成的合成算例，两条历史法向距离 0→2**-149，中心 z 合计梯度 0→±2；新增2项、直接相关18项 CPU 测试全部通过（18.308秒）。正式七维关系、参数、监督、生成、评价与配置保持。CUDA、后续 abs/MLP/SDPA 的 FTZ 与 BF16 表示边界、全量回归及真实数据/资源集中待验。

历史 EC-130 修复 Decoder 历史法向投影在有效中心差低字超出原共同单位跨度时的假零和错误残差：对原有限异号近抵消、有效中心尾字且有界联合补偿不可用的候选，按实际存储 FP32 位模式在设备内用 19 个 radix-2**30 整数 limb 精确归约六项乘积，按 nearest-even 一次写回 FP32；每块最多4096候选，普通/有界联合/无尾字宽跨度原路径、live 双线性 VJP 和正式七维关系保持。实际6D法向、历史中心差两条投影 0→5.578088859482432e-31，中心梯度恢复；新增2项、相关15项 CPU 定向测试全部通过，另有1500组独立有理数位模式对照及5组边界算例一致。CUDA 不可用，候选 nonzero 引入设备同步的实际代价、次正规/FTZ、真实长历史与全量回归集中待验；全部旧待验保留。正式技术/数据/施工规范、模型参数、训练监督、评价及配置不变。

历史 EC-129 见 CONSTRUCTION_REPORT.md；历史 EC-128 修复 Decoder 历史三维法向点积在宽指数跨度下的假零：对于已有有限异号近抵消候选，仅当恰有一个非零乘积超出原共同单位的安全指数跨度，并且另两个主导乘积的高字、低字分别精确互为相反数时，直接保留第三个乘积的原物理单位 FP32 值；存在有效 EC-127 中心差低字贡献时不启用该独立恢复。真实 6D 法向与正常尺度中心构成的两条法向距离从0恢复为5.84905010392065e-25，中心 VJP 从0恢复为有符号法向。独立 Fraction、轴置换、正负、真零、CPU 次正规第三项、真实 BOS/ADD 两头关系 MLP 与 FP32/CPU BF16 checkpoint 通过。新增2项通过，相关87项（84通过、3 CUDA跳过）。正式七维关系、模型参数、训练监督、评价和配置不变；全部累计待验保持。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-127 修复 Decoder 历史关系中 FP32 中心相减的舍入低字丢失：保留原 live 中心差、距离及法向夹角特征，幅值有序 FastTwoSum 恢复差值低字；仅在现有近抵消安全候选内，将低字的法向乘积与高字点积的补偿余量在共同二进制单位内合并，再恢复物理量并取 abs。原实际关系特征 0→1.053671194739536e-8，零中心梯度恢复为有符号法向；另一合成例中已补偿点积 -3.971516449041701e-9 的符号修正为 +1.4495793634043035e-16。独立 Fraction 参考及实际 BOS/ADD、FP32/CPU BF16 checkpoint 的两头关系 MLP 梯度通过。新增2项通过，直接相关85项（82通过、3 CUDA跳过）。正式七维关系、模型参数、训练监督、评价及配置不变；全部累计待验保持。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-125 修复 CPU float64 PLY 中面及实体角点的完整世界坐标抵消：原向量化导出保留为普通路径；对近抵消、次正规及非有限中间结果的候选坐标，按原存储中心、旋转列轴和完整尺寸（精确乘1/2）联合二进制整数归约，一次舍入。实际二进制 PLY 中面 x=0→-1.3322676295501878e-17，实体 +n 一侧 x=4e-18→-9.322676295501878e-18，与独立 Fraction 参考一致。新增2项通过，直接相关79项（78通过、1 CUDA跳过）。保持原网格顶点/面索引、着色、JSON、模型、训练和评价规则；全部累计待验保持。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-124 修复共享 float64 补偿内核在宽指数跨度及最终次正规舍入时提前丢失乘积低位的问题。仅对已选风险候选，使用有限 float64 操作数的精确二进制整数归约并一次舍入；通常尺度仍用原 TwoProduct 与 fsum。实际合成完整中面 Q=0.5→0.25，材料 IoU=2.1e-322→0，与独立 Fraction 参考一致。新增2项通过，直接相关70项（69通过、1 CUDA跳过）。正式模型、训练监督、评价公式、积分规则及配置不变；真实数据与全部累计待验保持。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

EC-123 修复 CPU float64 评价相对旋转系数的舍入余量在窄相位丢失的问题：按目标块保留非共享轴的相对旋转高字和残差字，精确共享/反向轴身份不变；近残差候选把实际局部点与相对旋转两字的乘积、中心投影两字及有符号半尺寸联合补偿归约。板级、点 tile 下界保守包含两字，筛选/分块同步保留。实际合成真实接触中面 Q=0→0.5，PCG64 材料首覆盖 IoU=0→0.005013995964805758，与独立 Fraction 参考一致。新增2项通过，相关68项（67通过、1 CUDA跳过）。正式模型、训练监督、评价规则及配置不变；目标资源、真实数据和全部历史待验保留。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-121 修复 CPU float64 评价源/目标中心坐标相减的低字丢失：共享 `_local_transform` 在近抵消中心投影候选内，以幅值有序 FastTwoSum 恢复原中心差的带符号低字，与高字的实际旋转乘积共同补偿归约；零尾字和普通非候选保留原路径。实际合成薄板 C/Q/F=1→0、mean_distance=0→6.133173666733497e-19、材料 IoU=0.49854651162790703→0，与独立 Fraction 参考一致。新增两项通过，相关64项（63通过、1 CUDA跳过）。正式模型、训练监督、评价规则、配置及既有积分保持不变，目标环境与资源代价待验。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-119 修复 CPU float64 相对旋转矩阵的近抵消低字丢失：非共享轴的小有限异号乘积点积复用 EC-118 的尾数 TwoProduct、二进制工作单位及 math.fsum，完全共享/相反轴的原精确身份优先，普通系数不变。实际合成旋转极薄板 Q=1→0，单向平均距离约 6.776263578034403e-21→6.133173666733497e-19，材料 IoU=8.470329472543003e-22→2.6418181590777397e-23，与独立 Fraction/PCG64 参考一致。原 C/F 及双向均值在该算例中不变。新增两项 CPU 专项通过，相关60项（59通过、1 CUDA跳过）；不修改正式模型、训练目标、几何阈值、积分或剪枝规则。未测目标环境、真实数据及实际资源成本。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-118 修复 CPU float64 中心位移投影的近抵消残差丢失：共享 `_center_projection` 保留普通 einsum，仅对小投影且有异号非零乘积的轴使用有界尾数 TwoProduct、二进制工作单位及 `math.fsum` 恢复乘积和求和低字。实际合成旋转薄板的法向间隙约 6.133173666733497e-19，原完整 C/Q/F=1、平均距离=0、材料 IoU≈0.49255952380952384；修复后 C/Q/F=0、平均距离恢复为真实间隙、材料 IoU=0。原相对旋转、最终盒面低字修复、保守筛选、面积与材料积分、模型和配置不变。仅修复已舍入中心差的点积，未恢复中心相减或相对旋转/点投影内部舍入；目标资源及实机待验。 实际相关58项（57通过、1 CUDA跳过），新增两项通过。 详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

历史 EC-117 修复 CPU float64 有限矩形中面和材料盒边界的伪接触：共享 `_local_box_residual` 保留原投影与中心位移，仅在舍入后的绝对坐标恰等于目标半尺寸时，用按幅值排序的 FastTwoSum 恢复最终加法低字，区分真实边界、内侧及外侧。原完整评价 C=1.0→0.5，真实材料首覆盖积分 3.3409558876152446e-52→1.6737342360957464e-52，与独立 PCG64 计数及解析体积一致。普通非边界残差、旋转系数、保守筛选、积分与采样顺序不变。实际相关56项（55通过、1目标CUDA跳过）；新增长短边界、符号轴及材料首覆盖两项通过。未测目标 Windows、真实工业数据及新增临时数组的实际资源成本，不保证修复投影阶段本身或所有非零边界残差的舍入。 EC-116 D4 宽差、EC-115 固定 K/V 投影、EC-114 历史与预测头重算及全部既有实现、历史学习证据与累计待验保留。详见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。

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
| `FINAL_PACKAGE_CHECK.txt` | 本次施工及交付核验结果（非模型验收报告） |
| `CONSTRUCTION_REPORT.md` | 当前施工证据、关键历史实测及最新 EC-212 记录 |
| `DEFERRED_VALIDATION.md` | 累计环境待验证事项及后续联调要求 |
| `VERSION` | 工程交付版本（独立于技术规范版本） |
| `SHA256SUMS.txt` | 当前施工快照完整性清单 |

DESIGN 是模型、训练与推理规范；DATA_SPEC 是交付数据格式和几何契约。两者应同时遵守。若发现真实冲突，先报告具体条款，不擅自重构网络或扩大范围。`config.yaml` 与 DESIGN 的默认 YAML 一致，辅助配置仅用于独立诊断。

## 2. 解压后的第一步

在 Windows 11 x64 原生环境，进入解压后的 `RGFormer` 目录：

```powershell
py -3.11 tools/check_package.py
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

> 以本包 v4.1.208 / EC-208 为当前基线接续施工。通读 AGENTS.md、DESIGN、DATA_SPEC、整体施工方案、当前状态、最新实测证据及待验事项；继承全部现有实现，按正式规范选择一个有明确证据、实际价值的工程问题必要时完成下一项有明确证据的 EC。先复现再修复，执行真实相关回归，保留设计、配置、数据契约、完整跨步梯度、统一生成及既有测试。记录实际结果和边界；完成生产修复后同步工程版本并交付完整精简 ZIP。若仅完成诊断、尚无真实修复或环境受限，如实记录，不虚增 EC。目标设备和真实数据库实测按 DESIGN §11.2 统一推进。

当前训练优化执行引擎、自主生成、几何评分、固定集合正式评价及权重文件闭环已实现。训练、独立 JSON、checkpoint 评价及推理 CLI 均已接通正式后端；失败路径以非零退出码结束，不生成虚假的模型、预测或指标。包内不包含预训练权重或真实数据。

安装第3节依赖后可执行当前真实基础测试：

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_core
.\.venv\Scripts\python.exe train.py --help
.\.venv\Scripts\python.exe evaluate.py --help
.\.venv\Scripts\python.exe infer.py --help
```

现有统一测试入口覆盖数据、几何、各级网络及缓存、完整跨步梯度、正式监督、训练优化、评价事务、权重、推理、导出、日志和诊断，并保留截至 EC-178 的全部专项回归代码。正式模型测试应依据 DESIGN §11 和验收清单完整补齐；目标设备/真实数据未测项与未完成代码须明确区分。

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

有效待验要求集中在 DEFERRED_VALIDATION.md；关键历史实测及最新 EC-221 证据见 CONSTRUCTION_REPORT.md。完整历史详见原始 ZIP。正式配置未被调整为 CPU 或缩减容量；实际依赖版本与驱动兼容性在目标设备确认后记录。
