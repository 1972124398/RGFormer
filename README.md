# RGFormer 工程 v4.1.182 · 技术 v4.1.1 / 数据 v1.1.1 / 施工 v3.1

**当前状态：EC-182 源码施工交付候选。** 原整体方案阶段 A–C 的数据、网络、监督、训练、评价、权重、统一生成、导出及诊断链路已接通，EC-21 至 EC-182 的数值与工程整改均保留于当前源码和测试。小容量 CPU 功能已联调；目标 Windows/Python 3.11/CUDA BF16、真实 TensorBoard、第三方 PLY 读回、真实数据学习、正常 EOS 与默认容量性能尚未完整验收。本包不是已训练模型产品，不含真实工业数据库或预训练权重。

本包在 v4.1.181 / EC-181 基线上完成 EC-182，工程版本递增为 v4.1.182；技术、数据、整体施工规范和配置保持不变。以 `RGFormer_CONSTRUCTION_PLAN_ONE_PASS_v3.1.md` 为正式施工方案；继续施工以 `AGENTS.md`、当前源码、`CONSTRUCTION_CHECKLIST.md` 和 `DEFERRED_VALIDATION.md` 为准。用户仍按实际需要逐轮推进，交付完整 ZIP。

本地 Git main 延续上一精简包的 Git 基线，本次追加 EC-182 GC/CGC 消息端点低位残差与选中核 VJP 精确舍入提交，不恢复精简前的旧施工提交、reflog 或历史对象。原 EC-91 Git HEAD 为 `2e4a9c4712c9e384c9180202eaf8b500a85c6a07`；原始 ZIP 是完整历史备份。已存在远端历史时不得用此整理版强制覆盖，详见 `GITHUB_SETUP.md`。

依据 DESIGN §3.2 / §3.5 / §8.3，EC-182 修复 GC/CGC 共用消息 `k*(v_j-v_i)+p` 在有限差或 EC-181 半尺度宽差舍入后发生强抵消、丢失真实端点低位的缺陷。保留普通 native FP32 addcmul 及原 bank 宽差风险判定；仅对原有限宽差及位置项非零、原消息绝对值不超过 |p|×2**-8 的有效有限非零乘积候选，复用既有19个 radix-2**30 int64 limb 的精确乘积和内核，按原存储端点、核及位置项一次舍入。原宽差仍在 native 乘加前隔离；选中消息解析 feature/position VJP 不变，核 VJP 按 g*v_j-g*v_i 一次舍入，保留混合高阶反向和选中消息局部 forward AD。未选中普通路径、真实非有限传播、原 mask、广播组、独立尺度、FP32/BF16 投影、checkpoint、RNG、参数、配置、缓存、数据及权重契约保持。新增2项功能专项，21项直接相关 CPU 回归全部通过（21.390秒，0失败/错误/跳过）。新普通候选筛选与整数工作区、CUDA/FTZ、真实整网资源及工业学习继续累计待验；不承诺未选中项的全域正确舍入或整网加速。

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
| `CONSTRUCTION_REPORT.md` | 当前施工证据、关键历史实测及最新 EC-182 记录 |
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

> 以本包 v4.1.182 / EC-182 为当前基线接续施工。通读 AGENTS.md、DESIGN、DATA_SPEC、整体施工方案、当前状态、最新实测证据及待验事项；继承全部现有实现，按正式规范选择一个有明确证据、实际价值的工程问题必要时完成下一项 EC-183。先复现再修复，执行真实相关回归，保留设计、配置、数据契约、完整跨步梯度、统一生成及既有测试。记录实际结果和边界；完成生产修复后同步工程版本并交付完整精简 ZIP。若仅完成诊断、尚无真实修复或环境受限，如实记录，不虚增 EC。目标设备和真实数据库实测按 DESIGN §11.2 统一推进。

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

有效待验要求集中在 DEFERRED_VALIDATION.md；关键历史实测及最新 EC-178 证据见 CONSTRUCTION_REPORT.md。完整历史详见原始 ZIP。正式配置未被调整为 CPU 或缩减容量；实际依赖版本与驱动兼容性在目标设备确认后记录。
