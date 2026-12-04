# RGFormer 当前工程状态

## 当前基线

| 项目 | 状态 |
|---|---|
| 工程版本 | `4.1.423` |
| 当前生产基线 | `EC-423` |
| 本轮输入 Git commit | `e8cf7854e8f6bc354fc894fad217b9e0a4e2add5` |
| 最近完成 | `R73 / EC-423 / v4.1.423`（删除历史数学后端与失效依赖） |
| 下一轮计划 | `R74 / EC-424 / v4.1.424` |
| 唯一施工计划 | `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md` |
| 正式技术规范 | `RGFormer_DESIGN_v4.1.1.md` |
| 正式数据规范 | `RGFormer_DATA_SPEC_v1.1.1.md` |

R01 建立真实 CPU smoke optimizer-update 基线；R24 完成正式 N+1 监督闭环与剩余 loss 专用辅助清理，结束 R17–R24 损失阶段。实际 FP32/BF16 checkpoint 自身历史梯度及 CPU smoke AdamW/Weight EMA update 完成。R25 完成固定六组、冻结/解冻、原生 AdamW 构造与继承/重置；实际多阶段训练及 CPU smoke 完成。R26 完成真实样本平均及原生 FP32 全局 L2 裁剪，native norm 非有限直接拒绝；实际不同 micro-batch 划分的 FP32/BF16 更新与 CPU smoke 完成。R27 取消 AdamW 每步状态扫描，保留原生异常停止及成功 update/EMA 边界，实际 CPU smoke 与失败窗口功能用例通过。R28 将 Weight EMA 恢复为原生 FP32 lerp，保留 cadence、独立 shadow/设备、冻结/解冻和评价快照；CPU smoke、相关真实训练及权重往返通过。R29 完成阶段学习率、实际更新预算与窗口指标累积。R30 完成逐样本/批次/窗口资源生命周期及 stage loader 清理，9 项 CPU 相关用例及真实 smoke 通过。R31 完成固定运行配置与阶段配置收敛、共享初始化/运行资源清理、真实多阶段继承与 reset；22 项 CPU 相关用例及实际 smoke 通过。R32 完成训练热路径收尾及首次 S=1 人工样本 raw 学习、自主非空 EOS 和实际几何评分。R33 完成严格 TXT 行语法与原生流式 FP32 读取、分块有限性检查，真实 smoke update 完成。R34 统一参考、预测及训练的严格 JSON 读取与 ID 校验，保留有实际资源价值的流式 FP32/FP64 数值块及失败预测计数，实际 smoke update 完成。R35 完成直接稳定数值网格/XYZ 排序、原生距离代表点与有界长 run 处理，真实 smoke update 完成。R36 完成共享容量选择、独立设备 RNG、稳定 complement 补点和直接批量 padding，保留大 CPU 扫描有界工作区，真实 smoke update 完成。R37 共用训练扫描与参考的文件打开、轻量签名、LRU 准入/读写和错误处理，缓存自身负责 spawn 空缓存与进程隔离；保留原 8 MiB/4 MiB、各 64 项及独立副本。大型 CPU 稀疏网格边界直接合并两个有序请求流，代表点按块直接写结果，仅保留跨块 run 的标量最小距离。23 项直接 CPU 功能用例和一次真实 smoke AdamW/EMA update 完成，loss/grad_norm 与 EC-386 一致。目标 Windows/CUDA 与实际工业供数资源仍待统一联调。R38 统一首次及重新打开的 SQLite 连接，首次元数据读取的实际只读连接直接服务主键查询；固定评价使用绑定原快照、初始无连接的独立 reader，按实际连接校验一次 metadata，不重复建立身份集合。训练和评价 Dataset 仅共用固定采样设置与读取适配，评价不创建训练缓存、保留 FP64 参考；训练坏路径及读取异常携带实际样本身份。保留有放回精确预算、固定无放回评价、不补抽、独立 RNG、list collate 和 worker 连接/缓存隔离。24 项直接相关 CPU 功能用例最终通过，实际 CPU smoke update 与 EC-387 loss/grad_norm 一致。目标 Windows/CUDA 和真实工业供数继续待验。版本递增仅标识计划内施工完成，不代表模型已经从真实工业数据学会或收敛。

R39 将 GC/Observation 共用的静态 KNN 查询恢复为分块原生 FP32 cdist/topk：默认 direct 无近距预扫描、补偿排序或距离恢复；可选 mm/auto 仅保留普通近重合消差保护，以有界候选块直接计算坐标差范数，仍只执行一次原生 topk。保留源/目标 mask、真实索引、最大 K 前缀、跨集合查询、非有限真实距离拒绝及零 padding；GC 相对几何和 Observation 插值由最终索引重算实际 FP32 距离。移除无消费者的两字距离 key 和恢复函数；并列按原生 topk 任取。20 项相关 CPU 功能测试最终通过，真实 smoke AdamW/Weight EMA update 的 loss/grad_norm 与 EC-388 一致。目标 Windows/CUDA、正式容量及工业数据仍待统一验收。

R40 将局部距离 RMS、归一化相对坐标均值及总体协方差恢复为原生 FP32 运算：在原有 anchor chunk 内使用带 mask 的 vector_norm、有效数归一化与六项独立标量矩；保留样本级 Kth 中位数半径、最大 K 前缀、inclusive radius mask、12/15 维次序及同一协方差矩阵的 eigvalsh。空邻域 RMS 为 EPS、统计为零；有效重合点正常保留。移除二进制单位、补偿均值/交叉矩及二次残差修复，保留有实际资源价值的静态描述缓存。21 项直接相关 CPU 功能用例和原 SQLite 双样本真实 AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-389 一致。

R41 恢复 GC/CGC 动态权重 MLP 的原生分解仿射：原 FP32 权重视图、W1−W2 的 FP32 差、两次源点预投影、分块几何投影及 FP32 三项和加一次 bias 保留；删除动态仿射候选扫描、精确四项恢复与自定义 AD。共享组广播、GC 无效边隔离、空隐藏列表直接输出、原 MLP 激活/Dropout 顺序与 checkpoint live 点 bank 均保持。9 项直接 CPU 功能测试通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-390 loss/grad_norm 一致。目标 CUDA/BF16 和正式容量资源继续待统一实测。

R42 将 GC/CGC 共用消息核恢复为原生 FP32 `tanh(kernel)×(v_j−v_i)+position`；保留原生 addcmul 的单结果分配、共享组空间 MLP 广播、无效差分乘前清零、输出归约前 mask、点级动态权重 bank 和分块 checkpoint。删除点 bank 极端幅度预扫描、异常通道精确差积恢复和专用 AD。14 项直接相关 CPU 功能测试通过，实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-391 loss/grad_norm 一致。目标 CUDA/BF16、正式容量和工业学习仍待统一验收。

R43 将 GC 距离权重归一化恢复为原生 FP32：沿用共享描述中的 `exp(-0.5*(d/r)^2)`、学习 sigmoid、真实 mask 与 `EPS+Σw`，用原生除法及乘积归约实现 `Σ(wm)/(EPS+Σw)`。保留归一化先于消息乘积、组广播、空邻域/零权重区别和实际梯度；移除整数商、极端 VJP/JVP 与专用 AD。14 项直接相关 CPU 功能测试通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-392 loss/grad_norm 一致。目标 CUDA/BF16、正式容量和工业学习仍待统一验收。

R44 将 GC 多尺度融合恢复为原生 FP32 masked softmax 与普通乘权求和，复用同一尺度门处理可选未加权均值；gate 输入复用消息 view，静态邻居计数服务统计、均值和尺度有效性，移除完整尺度组合 wrapper 缓存及重复归约，固定尺度描述可在重叠 K 列表间复用。全空有效锚点仍保留中心与输出 bias，padding 输出清零；原参数、独立尺度 MLP、分块/checkpoint 和全样本半径不变。29 项直接相关 CPU 功能测试通过，实际双样本 AdamW/Weight EMA update 与 EC-393 loss/grad_norm 一致。目标 CUDA/BF16、正式容量及工业学习仍待统一验收。

R45 将同层 CGC 连续参考几何收敛为原生 FP32 的分块 `delta=U_key-U_query`、`vector_norm(delta)`、`eta=[delta/r,d/r,log(r+EPS)]` 与 `sum((delta/r)^2)`。固定半径和对数每层仅构造一次（独立几何按块构造），保留配置尺度顺序与重复半径的独立学习参数。小容量沿用 1 MiB 可见几何预算内的 live 同层复用；大容量按 query chunk 流式构造，分段 checkpoint 直接生成不可变几何 bank 并显式传给残差，不再先填充一份临时 lazy 缓存。组间共享几何、参考 U 的普通梯度、下一层重算、参数和正式配置不变。12 项直接相关 CPU 功能测试通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-394 loss/grad_norm 一致。目标 CUDA/BF16、正式容量及工业学习仍待统一验收，CGC 学习权重和融合迁移留 R46。

R46 将 CGC 邻边 softmax、加权消息求和及尺度 softmax 融合恢复为原生 FP32 运算，尺度 gate 输入复用聚合消息 view；保留全对连续几何、共享/独立组、独立尺度参数、等价偏置分解、query chunk 和可微 U。移除 CGC 专用极端 logit/方向/contraction 补偿；剩余共享 contraction 的清理由 R48 按调用方完成。15 项直接相关 CPU 功能用例最终通过，实际双样本 AdamW/Weight EMA update 与 EC-395 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量和工业学习仍待统一验收。

R47 将 Geometry EMA 按 DESIGN §3.3 恢复为原生 FP32 masked mean、通道 softmax、交叉内积、独立组 sigmoid 与互补融合；A/B 分支先清零无效 token，有效数共用，避免重复掩码池化。统一输出投影保持 feature autocast；共享/独立组、组内瓶颈、各层独立参数、零层 B 恒等、disabled 整体恒等、GC 分块 checkpoint 和 CGC live U 梯度不变。移除 EMA 私有复合 VJP、精确门参数字和极端融合修复，保留普通原生一阶梯度。11 项直接相关 CPU 功能方法通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-396 loss/grad_norm 一致。Observation Memory 的剩余 contraction 及共享辅助物理退役留 R48；目标 Windows/CUDA BF16、正式容量和工业学习仍待统一验收。

R48 将 Observation Memory 按 DESIGN §3.4 恢复为原生 FP32 masked softmax 与乘权求和，复用融合 MLP 的 stage 顺序拼接作为级别消息 view，不再分配重复 FP32 stack。细源真实索引、其他级逆距离/零距离插值、缺失级 mask、全空处理、独立粗源投影、层级嵌入、可选 LayerNorm、采样与 KNN plan 复用和非重入 checkpoint 保持。物理删除最后调用方已迁移的 `_softmax_contraction.py`，清除 `components.py` 中无调用的联合 softmax、消息与门控 JVP/VJP 补偿；仍服务 Decoder spatial-dot tail 的选定乘积恢复保留至对应后续轮。21 项直接相关 CPU 功能方法通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-397 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R49 将空间 Attention 恢复为直接分块 FP32 `[q−k, ||q−k||]`，静态同集合仅缓存原 query 分块的 FP32 距离，保留每锚点集合 1 MiB 距离张量预算和独立短尾准入；删除完整描述/距离多级选择、镜像反向距离、矩形后缀及区段拼接。静态流式描述直接写入最终四通道张量，可微坐标采用原生差值、mask、范数与拼接，不缓存或 detach live U。固定 key layout、原 K/V、各层独立偏置、全 key 读取、空 bank dummy/mask、query 分块及非重入 checkpoint 保持。20 项直接相关 CPU 功能方法最终通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-398 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量及工业学习仍待统一验收。

R50 将空间 Attention 与 Decoder 增量历史统一到一个原生 SDPA 调用，删除仅为特殊 forward AD 选择 math backend 的逐调用 dual 检查，统一 train/eval dropout_p（eval=0）与 is_causal=False。FP32 学习空间偏置在进入 SDPA 时转换为 Q/K/V dtype，保持拥有独立存储的 head-major mask、真实边偏置隔离、全空 bank dummy、无空间偏置的 bool key mask、无效 query 输出及梯度隔离。SpatialAttention.project_kv 统一常规及固定 bank 的预掩码、独立 K/V 投影与可选非重入 checkpoint；共享输入准备移至投影重放之外，MemoryRead 仅委托该入口。每序列每层两组 K/V 前向各投影一次，后续全部 step 复用；必要的反向 checkpoint 重算不是重新编码或新建 Memory。保留冻结权重的输入梯度、全 key query 分块、静态距离缓存、live U 与完整跨步图。29 项相关 CPU 功能方法最终通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-399 的 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量及工业学习仍待统一验收。

R51 将 Stem/Transition/Encoder/GRC 的最大 K、Attention 与 spatial-bias 消费计数统一为每个连续同容量锚点集合的不可变计划，由实际注册的 GC/EMA、local gate 和 Attention 分支确定。减少逐 Block checkpoint 条件重复、逐 stage 最大 K 检查、Stem 投影后的重复 padding mask 及恒等 Transition 的重复 mask；local gate 只准备其公式所需的最大 K 密度/RMS，gate-only 分支不构造无用小尺度统计。保留 GC→CA→EMA、局部 sigmoid、全局 GC→SDPA→GC/分组门、FFN、Dropout/DropPath/LayerScale 的顺序、同容量锚点身份、降容量真实采样及非重入 replay；正式配置及 YAML stage depth≥1 约束不改，模块零 Block 路径仍可用。实际 CPU 双样本 AdamW/Weight EMA update 与 EC-400 loss/grad_norm 一致。

R52 将 Observation Memory 插值计划改为按实际 query block 直接写入最终索引、FP32 权重与有效级 mask，共用 R39 的 KNN 并按最终选中源坐标重算距离。真实零距离仅选零距离候选（等权），普通正距离用 min(d)/d，归一化分母仅对空行取 1，不添加 epsilon。细源与粗源共用精确采样索引 gather 后的 mask 语义，细源先 gather 再执行逐 token Linear，避免投影未选源点；其他级仍逐级独立投影与插值。分块消息只 gather 所需特征和真实源 mask，在 FP32 加权前清除无效/零权重邻居，不复制整个投影 bank。细粗独立采样种子、同对象跨级 plan 复用、输出坐标与 mask 在 checkpoint 外一次构造、类型嵌入和可选 LayerNorm 均保持。22 项相关 CPU 功能方法通过，1 CUDA 跳过；实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-401 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R53 将 StructureLayer 的普通执行与分段 checkpoint 收敛到同一条局部 CGC→CA→Geometry EMA、观测 Cross-Attention、结构 pre-CGC→Self-Attention→post-CGC、FFN、FP32 reference update 层序。按实际注册的 CGC/EMA bank 计算几何消费者数量，无 CGC 时不构造半径或描述缓存；单消费者/大几何沿用整层流式 replay，小容量多消费者沿用同层不可变 live U 几何复用。StructureEncoder 对任意正层数在 replay 外准备一次观测 key layout 与有效特征，复用于初始 masked mean、各层独立 K/V 及模型提供的跨模块共享输入；共用 cross_active mask，LayerNorm 前保留必要隔离，删除其后重复清零。零层仅构造初始 Z/U，关闭 local 分支不添加恒等残差，零深度 CA/EMA 仍可运行。不改变正式公式、参数注册、state_dict schema、配置及完整参考梯度。14 项直接相关 CPU 功能方法全部通过；真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-402 的 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R54 按 DESIGN §4.1–4.2 将历史关系恢复为直接 FP32 七维公式：当前中心差、原生 vector_norm、三个绝对法向投影；删除中心相减 low-word、投影恢复及无消费者的 FP32 精确字模块。四角共享 MLP/mean/max、固定 12 维特征、池化后 Dropout、动态奇数位置编码、独立 BOS 和每层独立关系 MLP 保持。关系在每步构造一次、完整 live 前缀跨层共享，checkpoint 仍可重算；关闭关系偏置不构造关系。23 项相关 CPU 功能方法通过，真实 SQLite 双样本 AdamW/Weight EMA update 的 loss/grad_norm 与 EC-403 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R55 将增量 Decoder 的固定缓存布局在构造时解析一次，外部 step 边界统一检查位置、BOS/ADD、FP32 历史几何、K/V 和卷积缓存必要元数据；不再逐层访问卷积模块重建检查布局。BOS 用原生左填充，后续因果卷积函数式 cat 并保留独立 live 输入后缀，width1 真空缓存。每步在 replay 外共享 Structure/Observation key layout 和分支有效 mask，保留 PreNorm 前隔离，删除消费者已执行的重复 norm 后 mask；六残差、固定 K/V、全合法历史及原参数/Dropout 顺序保持。23 项直接 CPU 功能用例通过，实际 SQLite 双样本 AdamW/Weight EMA update 的 loss/grad_norm 与 EC-404 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R56 将独立双记忆编码与正式 RGFormer.encode 合并至同一 `encode_memories` 路径，共享一次 FP32 点云/布尔 mask 入口检查、Stem/Encoder/Observation/Structure 及按需 Decoder 固定 K/V 投影；仅双消费者存在时共享 live Observation 掩码、坐标与特征，空间 bias 不对称时仅为禁用者提供 mask-only layout。runtime 复用正式配置的完整字段/标量校验，独立拥有两份浅层 scalar mapping，失败更新不覆盖既有设置；三个 checkpoint 开关仍独立，root 训练状态允许冻结子模块的 live 输入重放。五 Head 保持各自独立参数、原始注册/初始化顺序、四组 12 维几何 raw 与独立 EOS，末层均为 FP32。18 项直接 CPU 功能方法最终通过、1 CUDA 跳过；EC-405 小容量 state_dict 严格加载全部 1387 项，默认模型实际构造 33,642,375 参数。真实双样本 AdamW/Weight EMA update 与 EC-405 loss/grad_norm 一致；复用 R32 的独立 S=1 人工样本完成 100 次真实更新，第 40/60/80/100 次 raw 自主生成均为一板正常 EOS、C/Q/F=1，末次平均距离 1.500736103e-05（R32 为 1.501513878e-05），未见该诊断的明显退化。目标 Windows/CUDA BF16、正式容量实际运行、真实工业学习及部署仍待统一验收。

R57 统一 CPU 评价四字段形状定义，保留原始 FP64 reference、生成 CPU FP32 snapshot 的逐 ADD 直接提升、独立最终数组及原合法性/取消边界。参考直径恢复为原生 FP64 相对中面四角、中心差与局部角点差相加、nested hypot 和真实最大值；厚度不参与尺度。移除层次 bounds、双路径角点排序/流式重建及直径专用 tiny norm 恢复；保留一次线性 offset bank、稳定空间排序、简单保守的分块上界筛选、实际端点块 lower bound 和不超过 65,536 对的直接搜索块，每行上界最多 256 块，角点准备每次最多 4096 板。真实非有限或非正直径仍拒绝，未改变表面/材料积分或评价分母。26 项直接 CPU 功能方法通过；700 块一般旋转板的独立全角点对照与 4099 块解析板件、固定评价和独立 JSON 调用完成。同环境三组合成参考的 EC-406/407 直径一致；实际工业超大参考的线性 bank RSS、flat broad-phase 与总评价时间待统一实测。


## R73 / EC-423 · 删除历史数学后端与失效依赖

**生产变化：** 完成已迁移后端的最终遗漏清理：`_fp32_words.py`、`_fp64_words.py`、`_softmax_contraction.py` 已由前序 EC 移除，本轮不重建或另设 legacy 分支。删除 `components.py` 中无人消费的 `fp32_softplus`、`learned_tanh`、`learned_gate_sigmoid`、`learned_silu`、`learned_gelu`、`RangeSafeLayerNorm`、`fp32_gate_affine` 和 `fp32_complementary_gate_fusion`（后一旧壳含已无意义的 no_grad 装饰器），以及 `geometry.py` 中 `_spatial_squared_norm`、`spatial_dot3`。Attention/Neighborhood 静态缓存资格仅检查普通反向图的 requires_grad；退役 forward AD dual 专用探测，但保留真实 source/anchor/scale/块身份、原有缓存预算、live 几何、mask 与 checkpoint 的普通梯度路径。不改变已迁移的原生激活/LayerNorm、几何、监督、AdamW/EMA 算法、参数注册、正式 YAML、CLI、checkpoint 或输出 schema。删除直接依赖已退役接口的旧测试，激活测试直接走现有 activation 工厂；其余核心测试/文档减法留给 R74。

**保留项：** 保留项及理由：`fp32_geometry_tanh`、`spatial_norm`、`_rotation_cross`、共享 mask/归约/FP32 上下文有正式生产调用；`geometry_is_finite` 是 DESIGN 约定的公开 ADD 检查，局部/世界坐标变换、角点及独立匹配/损失接口仍提供实际独立几何/监督功能。`numeric_contract` 的有限 FP32 标量范围检查不是次正规数学补偿，仍防止隐式转换为零或无穷；旋转尺度化和普通稳定损失公式保留。FP64 评价的 nextafter 保守筛选仍服务真实几何候选，不是退役精确算术后端，不破坏 R57–R62 的搜索正确性。`optimization.py` 已无旧精确 EMA 后端，保持原 native lerp 和 AdamW。`requirements.txt` 保留 NumPy、SciPy（Hungarian）、PyYAML、TensorBoard 和独立 PLY 读回的 plyfile，无确认失效的第三方依赖；不因当前环境缺包删除有效依赖。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。直接相关 12 项 unittest 通过、0 失败（7.381 s），涉及真实 GC descriptor 静态/反向及 checkpoint、live 注意力坐标与静态缓存身份、实际 Geometry EMA 的 GC/CGC 双分支、真实 Encoder 静态几何复用、激活与 MLP/SwiGLU、旋转预测头和 CPU BF16 checkpoint 样本监督。使用 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` 在工程根目录实际执行 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，最终 4.1.423 报告 status=completed、退出码 0；原 sample_004/005 两次抽样、两次 backward、1 次 AdamW global_update、Weight EMA 已更新。loss=0.4004482924938202、loss_plate=0.2877392992377281、loss_eos=1.127090036869049、grad_norm=0.28040751814842224，与 R71 记录的相同 smoke 数值一致；未运行自主生成。宿主无关 spreadsheet warmup 警告不影响实际退出码。

**边界与待验：** 本轮只确认计划内清理、直接功能及普通 CPU 训练路径；没有逐一组合验证所有正式开关，没有重跑全部历史测试，没有声称提高速度、默认容量就绪或学习收敛。目标 Windows/CUDA BF16、真实工业数据库、默认容量、学习/自主 EOS、实际 TensorBoard event、第三方 PLY 读回及已有 R11 必要项继续集中到后续实机联调。已退役内部旧符号、极端最后一位恢复、专门 forward AD/高阶 AD 不再作为待验项目。

**下一轮：** R74 / EC-424 / v4.1.424：核心测试与文档减法，按唯一施工方案继续，不提前施工 R75。

## R72 / EC-422 · 运行入口、依赖及路径体验

**生产变化：** 统一四入口的标准库参数构造、有限概率/正秒数/诊断整数解析、--help/--version、依赖失败提示、实际评价/推理/诊断结果路径提示。保留旧参数、默认值、正式 infer/checkpoint evaluate 的 cuda:0、训练 YAML device/AMP/EMA、diagnose 的显式 device/EMA 及原退出码和失败前缀；不增加正式设备 override 或自动 CPU 回退。仅在实际 import/read/device/open 失败后提供相关建议；无需 startup 扫描、网络下载或额外 CUDA 初始化。YAML 读取支持 UTF-8 BOM，路径解析错误带字段与原值；拒绝空白路径但不裁剪实际文件名，CLI 相对工作目录、YAML data.database/train.output 相对 YAML 目录、显式 output 优先，原正式 config.yaml 不改。共用设备解析增加无 CUDA build/GPU driver/索引/原生 BF16 的具体提示；数据库只读打开失败直接指明路径及 data.database。requirements 仍由 README 单独安装官方 torch 2.10.0 wheel，保留原设计的依赖（plyfile 独立读回，TensorBoard 正式日志）。README 收敛成可复制的 PowerShell 安装、数据、人工小容量/单样本、正式默认容量、训练、固定评价、独立推理与 CPU 诊断指南；历史记录继续在 Git 和状态/报告中。没有改变网络数学、参数结构、训练/生成规则、评价、checkpoint/schema 或结果发布。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 / PyYAML 6.0.3。实际执行 `python -m unittest -q test_core.TestCLIContracts test_core.TestCLIUsage tests.foundation_config tests.performance_diagnostics.TestPerformanceDiagnostics.test_training_cli_prefix_and_real_generation`，27 项通过、0 失败（10.175 s）。包括正式参数分派、模式互斥、非法阈值/时间拒绝、四入口在 `python -S` 下真实 `--version`、诊断子入口 help、独立工作目录的带 UTF-8 BOM YAML/中文空格路径解析、CLI 显式 output 优先、实际 CPU JSON 评价 F=1/mean_distance=0 与参考 PLY、真实二样本一次 AdamW/Weight EMA 更新和受控空 EOS。另实际执行 `tests.full_workflow.TestFullWorkflow.test_real_small_capacity_deployment_roundtrip` 及 `tests.inference_exports.TestRealInference.test_failure_exit_codes_and_preparation_diagnostics` 两项，均通过（18.047 s）。完整小容量真实训练 2 updates/4 draws，实际 last 写入、跨目录严格 EMA 加载、固定 K=5 评价、无需原训练 YAML 的独立生成与 JSON/PLY 导出，以及实际推理 JSON 再评价；这次 1 s guard 下固定评价 5 次 timeout、独立推理 timeout（155 个已接受板，数量为该次机器实际结果而非上限）、JSON F=0，未产生 best，正确保留失败前缀与状态；不构成自主 EOS 或学习证据。完整 workflow 以 RecordingWriter 替代缺少的 TensorBoard。另在 `python -S` 下真实执行 train，缺 torch 时退出 1 并明确指出安装来源，未建立输出目录。共 29 项直接相关功能方法通过；宿主无关 spreadsheet warmup 警告未影响两个 unittest 退出码。

**边界与待验：** 当前没有目标 Windows/CUDA GPU、真实工业数据库、TensorBoard 或 plyfile。Linux 实际中文空格路径、BOM 和 CPU 真实链路通过不等于 Windows/PowerShell 或 CUDA 实测。最终统一联调按新版 README 从含空格/中文的工程/数据/输出路径安装官方 cu128 wheel 与其余依赖，真实运行 GPU 小容量诊断、正式训练与固定评价/独立推理，核对配置相对路径、实际错误提示、正式容量 BF16、真实 TensorBoard event/PLY 读回和工业学习、资源。CPU 测试替身不作为 TensorBoard 通过；本轮没有重跑全部历史测试，不新设独立审计轮。既有 R11、正式容量及真实工业学习、自主 EOS、工业评价/导出等待验继续开放。

**下一轮：** R73 / EC-423 / v4.1.423，删除历史数学后端与失效依赖，按原计划仅清除仍无生产消费者的遗留项。

## R71 / EC-421 · 性能诊断收敛

**生产变化：** R71 将独立性能诊断收敛为真实完整 update、样本级编码/N+1 解码/反向、数据等待与传输、完整匹配代价（含所有阻塞 D2H 和 host 组装）、Hungarian、匹配后重算、AdamW、Weight EMA；自主生成仅按完整编码与守卫解码循环计时，实际尝试步数和已提交 ADD 数仍由原生成结果报告。移除 GC/CGC 包装、固定 K/V 子计时、逐 token CUDA Event、逐 tile D2H 计时及重复 loader/setup 子计时。loader 启停以 CPU interval 记录，不重置 CUDA 峰值或同步 GPU。默认无 collector、无额外 CUDA 同步或 profiler；--profile-sdpa 显式采集首个实际 decode step 及首个选定 encode/backward 的真实 CPU dispatcher SDPA 算子，不对长序列逐步开启 profiler。保留 CUDA interval 峰值/基线与粗粒度 current-stream elapsed、异常时部分 host 记录和不可用值 null；device elapsed 含可能的 host/idle 间隙，不是 kernel 总时间。保持 train/infer/learn 参数、原 stage LR 前缀、真实权重加载、匹配及学习数学、生成 guard/终止、正式配置、checkpoint/schema 和结果无覆盖语义不变。诊断 performance.json 保留顶层 schema 1，内部 timings 名称/粒度有意调整，并添加 measurement_device 与清晰测量契约。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。实际执行 `python -m unittest -v tests.performance_diagnostics`：4 通过、1 CUDA 跳过、0 失败（22.025 s）；`python -m unittest -q tests.generation`：18 通过、1 CUDA 跳过、0 失败（1.129 s）。合计 22 个直接相关方法通过、2 跳过；包括真实有/无计时训练 UpdateRecord、模型 state、EMA state 和 CPU RNG 完全相同，真实 opt-in SDPA 算子、checkpoint 独立诊断、正常空 EOS/真实 timeout、长 ADD 序列及生成停止边界。额外执行原 `diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation`（使用工程外独立临时 output），退出码 0，status=completed；sample_004（index=3，64/64 点，1 板）与 sample_005（index=4，3/64 有效点，2 板），2 micro-batches/2 draws/2 backward、1 global_update，EMA 已更新。base_lr=0.0002，loss=0.4004482924938202，loss_plate=0.2877392992377281，loss_eos=1.127090036869049，grad_norm=0.28040751814842224。本次 CPU 测得完整 update 6.0044 s，数据等待 0.01715 s，encode 1.67658 s，decode 0.44126 s，match 0.00661 s（含 cost 0.00117 s / Hungarian 0.00348 s / recompute 0.00182 s），backward 3.54426 s；仅为本机小容量单次有测量运行，不用于正式吞吐或 GPU 加速结论；generation 在此 smoke 命令中显式跳过。宿主无关 spreadsheet warmup 警告与 opt-in profiler 说明未影响退出码 0。

**边界与待验：** 目标 Windows/CUDA BF16、正式容量、真实工业数据库与训练/自主 EOS 尚未验证。在 R78 及最终统一实机联调中，用现有 diagnose train/infer（默认无 --profile-sdpa）读取实际 wall_seconds、data_wait、encode/decode、cost_matrix/Hungarian/recompute、backward、optimizer/EMA 和 model-device allocator baseline/peak；按实际问题另起独立目录使用 --profile-sdpa 获取首个真实算子路径；比较相同配置与测量设置，不叠加重叠时间。CUDA timing/peak 与后端算子实测缺失，CPU 的 cuda_memory/device_stream_seconds 为 null，loader interval 也是 CPU-only；未宣称 GPU 速度、显存提升或工业收敛。既有 TensorBoard event、第三方 PLY、目标部署及 R11 等必要待验保持开放。未运行完整历史测试，无新增独立审计轮。

**下一轮：** R72 / EC-422 / v4.1.422，运行入口、依赖及路径体验。按原计划继续，不提前修改后续功能。

## R70 / EC-420 · 训练日志精简

**生产变化：** R70 将训练日志收敛为一次 JSONL 事件持久化与共用 CSV/TensorBoard 标量投影；每个实际标量事件仅刷新发生变化的 CSV 与 TensorBoard，JSONL 仍逐事件刷新。正式 CLI 直接显示 run/输出目录、阶段预算、实际 global_update/总更新数、loss/loss_plate/loss_eos、grad_norm、base LR、最近评价步及 F、当次 C/Q/F 和距离、真实提交后的 last/best 路径和终止状态。普通输出不再重复打印 run_start 整棵配置或 stage_complete 明细；机器可读事件、字段、顺序和配置快照继续保留。使用原 log_every_updates 与阶段末更新频率，正式评价独立按实际更新边界记录；评价距离和 grad_norm 保留 EC-348 一致 double scalar，null 不生成伪零，真实零保留。训练计数直接转为事件字段，无事件消费者时不复制评价样本明细；保留回调快照隔离、真实 checkpoint 提交边界、启动/取消/写出失败及关闭后才记录 run_complete。终端为辅助显示，普通输出流失效不撤销持久日志或已提交权重。网络、训练数学、正式评价、配置、CLI 参数和 checkpoint schema 不变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。实际运行 `python -m unittest -q tests.training_cli` 与 3 项直接 checkpoint 事件发布方法（committed_checkpoint_survives_event_sink_failure、publication_cancel_after_evaluation_event_and_first_sync、publication_cancel_between_best_and_last_keeps_committed_best），合计 14 项，12 通过、2 项因缺少 TensorBoard 跳过、0 失败（unittest 14.233 s，退出码 0）。包括正式 CLI 真实两阶段 AdamW/Weight EMA 更新，实际三次 update 中仅在第 2/3 次记录训练指标、评价在第 1/2/3 次分别产生真实指标与 last；终端显示的最近评价分别为第 1/2 次，CSV、JSONL 与 SummaryWriter 替身的实际步一致。保留真实零/未定义距离及双精度标量、中文输出路径、失败窗口、取消、已有权重保护、已提交权重后的事件失败与标量关闭失败不产生虚假完成。评价采用高 EOS 初始偏置的实际空 EOS 路径，不是自主学习证据。宿主 spreadsheet warmup 警告不影响测试退出码。

**边界与待验：** 当前无 CUDA、目标 Windows、真实工业数据，tensorboard 与 plyfile 未安装。最终目标联调应安装真实依赖，运行短正式训练并用 TensorBoard EventAccumulator/UI 读回 train/loss、loss_plate、loss_eos、lr/*、train/grad_norm 及 evaluation/*，核对实际 global_update、原 DT_DOUBLE 距离/grad_norm、null 缺点与真实零、阶段末/评价独立节奏，并观察真实训练终端及中文路径、评价和模型文件。本轮仅验证实际 CPU 训练与 SummaryWriter 替身，未验证真实 event 文件、UI 曲线、目标 GPU 性能或工业学习；未重跑整仓历史测试。既有 Windows/CUDA BF16、正式容量、真实工业自主 EOS、第三方 PLY、部署、R11 等必要待验继续开放，不额外设立独立工程审计轮。

**下一轮：** R71 / EC-421 / v4.1.421，性能诊断收敛。按原计划处理独立诊断与测量，不提前修改其他生产逻辑。

## R69 / EC-419 · PLY 及导出工作区

**生产变化：** R69 将矩形中面与实体 PLY 顶点统一为原生 NumPy FP64 列轴公式 `c + R @ local_corner`，使用原始半长宽和半厚度、固定循环角点次序及全局板索引；删除顶点候选扫描、低字/精确 dyadic 恢复，并物理移除最后一个消费者已迁移的 `rgformer/_fp64_words.py`。独立 PLY 与联合 JSON/PLY 共用顶点块、面块及 header 构造，无色连续 little-endian FP64 XYZ 直接写入，颜色按板广播至 packed RGB 字段，面模板使用 int32、直接写入 packed 面索引字段，不另建完整 int64 索引块或序列化 bytes 副本。保持 4096 板/点数值分块、联合导出每块 CPU FP32 Plate 仅提升一次、原参考 FP64、原全量 XYZ 的顺序/重复点/已存 FP32 值（包括 signed zero）、真实序列化坐标有限性、8 顶点 12 外向三角面及 4 顶点 2 中面三角面、空网格、可选颜色及可视化、R68 私有暂存/逐文件独占发布及原失败分类。网络、生成、正式评价、JSON schema、配置和 CLI 不变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5。实际执行 `python -m unittest -q tests.inference_exports`，30 项全部通过、0 失败、0 跳过（unittest 13.017 s，进程退出码 0；宿主 spreadsheet warmup 警告未影响结果）。独立 Python struct 实际读回一般非对称三轴旋转、不同长度/宽度/厚度、原角点顺序、外向封闭三角面、全局面索引、颜色跨分块和 palette 周期、空网格、全量 XYZ、后块顶点溢出拒绝及无覆盖、联合/独立文件字节一致和实际独立推理。在同一模型权重下真实执行两次 ADD 后受控 EOS，开关可选中面/输入 PLY 和颜色，预测 JSON 字节、主网格坐标和面索引一致；受控 EOS 不是自主学习证据。

**边界与待验：** 当前无目标 Windows/CUDA，且 `plyfile`、`tensorboard` 未安装；第三方 PLY 读回尚未执行，随最终目标联调使用 plyfile 读回真实 solid/midplanes/input_xyz/reference（含空网格、有色及无色），核对 double/uchar/int 类型、面绕序、完整原始点数/顺序、实际工业模型输出与 JSON/run.json 一致性，并按既有统一验收记录代表性大导出的实际时间/RSS。普通 FP64 舍入允许差异，已退役的极端次正规、精确抵消残差及不可表示中间值恢复不再列为待验；真实非有限输出拒绝保留。不承诺 PLY 性能增益或 GPU 学习。未重跑完整历史测试、训练或正式容量；既有目标 CUDA/BF16、工业数据学习/自主 EOS、权重部署、Windows 文件系统、TensorBoard event 和 R11 等必要待验保持开放。

**下一轮：** R70 / EC-420 / v4.1.420，训练日志精简。按原计划处理 JSONL、CSV、TensorBoard 及真实训练指标，不提前改动本轮之外的生产逻辑。

## R68 / EC-418 · 权重保存与结果目录保护

**生产变化：** R68 新增内部 `_publication.py`，将 checkpoint、单文件 JSON/PLY、暂存全量 XYZ 与联合导出共用唯一的同目录私有文件、flush/fsync/关闭、显式提交及失败释放路径。首次发布及所有独立结果使用 Windows 独占 rename / POSIX 独占 hard-link，自有 last/best 后续更新使用 os.replace；不删除竞争文件，联合导出全部私有文件准备完毕后按顺序逐文件提交。训练与独立评价/推理共用先独占标记、后核对目录的策略：训练永久保留 run_id owner、拒绝非空目录；独立评价和推理保留各自临时命名空间、检查全部保留文件名（含可选文件和悬空链接）、释放标记，不自动夺取遗留标记。正式评价一次验证每个拟保存的实际 schema-2 payload，避免 last 重复校验；best/last 各自提交，真实提交后立即更新所有权、best 排名或 last_update，再发 checkpoint_saved，日志失败不撤销已提交文件。取消检查保留在序列化前与关闭后提交前，未完成评价不得更新 best，已提交的 best 不因后续 last 取消而撤回。正式配置、网络、数学、评价规则、schema、CLI、JSON/PLY 几何内容和训练恢复边界均不改变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。实际执行 11 项 checkpoint/目录/固定评价发布用例（unittest 11.940 s）及 13 项导出/独立推理/目录用例（4.867 s），合计 24 个不同测试方法通过，0 失败、0 跳过。最终将暂存发布入口限定为无参数的独占发布调用后，相关 3 项再次通过（0.834 s），不重复计数。覆盖真实两次 AdamW/Weight EMA 更新后的 last/raw、last/EMA、best 权重读回及独立部署，普通写入/fsync/replace 失败与首次竞争保护、取消于评价事件/私有文件同步/两次提交之间的边界、事件写入失败后已提交 last 状态、训练 owner 的独占和失败释放、独立评价命名空间、联合导出字节一致、全量 XYZ 暂存与释放、独立推理空 EOS、竞争与失败后重试。EOS 决策受控的实际生成证据不代表自主学习。宿主 spreadsheet warmup 启动警告未影响各测试进程退出码 0。

**边界与待验：** 当前为 Linux CPU 环境，缺少目标 Windows/CUDA 与 plyfile、tensorboard。目标联调中的真实工业 last/best 保存、Windows 本地目标文件系统独占 rename 与关闭后 replace、普通目录占用/取消保留旧权重、跨目录部署、完整正式容量与真实学习继续统一验收；真实 TensorBoard event 和第三方 PLY 读回及既有 R11 等必要待验保留。不承诺跨文件事务、断电持久性或非合作外部进程篡改保护；不新增独立工程审计轮。未运行完整历史套件、正式 GPU 容量或真实工业训练；R69 的 PLY 顶点数学与工作区、R70 的日志精简留待后续。

**下一轮：** R69 / EC-419 / v4.1.419，PLY 及导出工作区。

## R67 / EC-417 · Checkpoint schema 与加载

**生产变化：** R67 统一 schema-2 保存与校验的自包含配置字段投影，固定字段继续由类型/范围/结构约束直接验证，取消对完整 config 和来源树的重复通用递归检查，扩展评价指标仍须为有限普通元数据。raw 与 EMA 均验证，EMA 在同一张量遍历内核对 raw 参数名、形状及 dtype；严格加载前仍核对实际网络参数/buffer 形状和 dtype，拒绝 PyTorch 隐式类型转换，普通 dict 不再额外浅复制。保留 CPU weights-only、按序列化类型选择、last 默认 raw/显式 EMA、best 固定 weights、未选状态释放、CPU RNG 隔离、strict=True/assign=False 及不执行 h0 初始化。常规构造函数的独立配置校验保留；不修改模型结构、公式、正式配置、schema、CLI、发布事务或训练恢复。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。15 项配置测试与 6 项直接 Checkpoint 功能测试共 21 项通过，0 失败、0 跳过（unittest 13.646 s）；包括实际两次 AdamW/Weight EMA 更新后的 last/raw、last/EMA、best 权重保存和重载、独立评价来源核对、未选 state 损坏拒绝、整数 dtype 隐式转换拒绝、扩展指标与 OrderedDict 兼容、CPU RNG/设备隔离。另从 Git EC-350（05d1fa1b726ef958742b2fe87722c4c689797bdc）历史源码用相同 smoke 配置真实构造 1387 个 state tensors / 995171 个元素；经 EC-417 strict=True/assign=False 加载、受控阈值实际空 EOS 固定评价、schema-2 保存和再次共用加载，所有名称、形状、dtype 和数值逐项一致。该旧权重仅为未训练构造兼容诊断（计数为诊断 schema 占位），不作为训练权重交付。宿主 spreadsheet warmup 启动警告未影响 Python 测试结果。

**边界与待验：** 目标 Windows/CUDA BF16 正式容量、真实工业训练权重的跨目录部署、真实自主 EOS、TensorBoard/第三方 PLY 及既有 R11 等必要待验继续合并到最终目标联调；本轮未执行完整历史测试或新增正式容量/性能比较。无新增独立工程审计项。

**下一轮：** R68 / EC-418 / v4.1.418，权重保存与结果目录保护。

## R66 / EC-416 · 独立推理和几何 JSON

**生产变化：** R66 将独立推理收敛为单一结果目录作用域内的 checkpoint 加载、严格 TXT 读取、全量输入 PLY 私有准备、共享采样与自主生成、CPU 前缀导出及最后 run.json 发布。显式 timeout override 只转换一次；将运行异常分类和恢复失败的主终止合并到一个处理入口，保留采样/传输/运行设置/生成/恢复阶段、原已接受板件、耗时和 decode_steps，取消优先且恢复失败不可继续。模型与完整输入在不再需要时释放。独立 JSON 与联合 JSON/PLY 共用一个严格 UTF-8 有界批写出器，复用 schema-1 元数据与 patch 字段构造；CPU FP32 Plate 每块仅提升一次至 FP64，预分配 bank 不重复进行 mapping 形状和 dtype 检查，保留必要的有限值与正尺寸验证、全局连续 ADD 编号及空/失败输出。联合导出保持共享同一数值块、原 PLY 算法与逐文件独占发布，完整输入点云保留原顺序和重复点。CLI、schema、训练及生成数学、模型权重选择和配置契约不变；R67–R69 后续职责不提前施工。

**实际功能证据：** Linux / Python 3.13.5 / CPU PyTorch；`python -m unittest -q tests.inference_exports tests.checkpoint_files.TestCheckpointFiles.test_real_update_publication_and_detached_model_roundtrip tests.full_workflow` 实际 31 项全部通过，0 失败、0 跳过（unittest 53.076 s，退出码 0）。直接覆盖严格 JSON 字节/顺序/全局 ADD 编号、空和失败前缀、有界联合数值块、完整原始 XYZ、独占结果发布、采样/恢复异常及 CLI 0/1/130。真实两次 optimizer update 的 last/raw、last/EMA、best/EMA 权重均移出原训练目录，删除原目录后只使用独立复制的中文名 TXT 走实际部署入口，真实编码/几何/ADD/导出，EOS 动作受控；禁止数据库、YAML 与 h0 初始化，读回 JSON 原几何完全一致。另一次真实短训练 updates=2、draws=4、固定 K=5，五个对象均 timeout，未产生 best；独立部署实际 timeout、保留 75 个已接受板件，JSON 评价 F=0.0。受控 EOS 的测试只证明部署行为，不证明自主学习。宿主 spreadsheet warmup 启动警告未影响结果。

**边界与待验：** 目标 Windows/CUDA BF16、真实工业 last/best 迁移部署、正式容量及实际自主 EOS 仍需统一验收；真实第三方 plyfile 读回和 TensorBoard event 依赖缺失，当前 PLY 使用独立 Python struct 实际读回，真实短训练日志使用既有 SummaryWriter 替身。未重跑完整历史测试、真实工业学习或正式容量。继续保留 R11 及既有必要待验，不新增单独工程审计轮。

**下一轮：** R67 / EC-417 / v4.1.417，Checkpoint schema 与加载。

## R65 / EC-415 · 统一自主生成

**生产变化：** R65 将共享自主生成收敛为一次编码/BOS 初始化、每步同步 FP32 EOS logit、仅 ADD 的一次 packed FP32 CPU 传输与有限检查、独立快照及完成边界提交。旧功能式 state 在 decode 后立即释放，候选 next_state 与原 device plate 仅在 ADD 成功提交后供下一步使用。合并 ADD 几何检查与快照之间的重复 guard，保留编码完成、decode 前、logit 同步后和 ADD 完整快照后的停止检查；取消优先于同时到达的超时。无 guard 时由首个 logit 同步依赖编码，不做额外编码同步；有 guard 时保留编码完成的当前 stream 同步。generation_session 按原顺序恢复独立 runtime、逐模块模式和全局精度，使用原共享恢复策略。终端不读取几何、失败保留已提交 CPU 前缀、无隐式最大板数；训练、模型、评价统计、配置及 schema 不变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，`python -m unittest -q tests.generation tests.fixed_evaluation` 最终 36 项中 34 通过、2 项 CUDA BF16 跳过、0 失败（unittest 15.720 s，退出码 0）。覆盖 513 ADD 后 EOS（脚本动作）、真实 FP32/BF16 网络编码/固定 K/V/增量缓存与两步 ADD+EOS（仅 EOS 受控）、空 EOS、终端不用几何、非有限 raw/四字段/logit、真实前缀独立存储、编码/解码/传输/快照边界的取消与超时及同时到达时取消优先、异常分类、runtime/mode/精度恢复、正式固定评价及训练状态恢复。初次测试启动因新增测试的转义语法错误失败，已改为括号式 with，最终整组通过；宿主 spreadsheet runtime 启动警告未影响最终退出码。

**边界与待验：** 目标 Windows/CUDA BF16 的真实当前流编码同步、logit D2H 与 packed ADD D2H、实际长序列缓存资源和取消/超时响应随真实工业自主生成与正式容量统一确认；无 guard 路径在 CUDA 上首个 logit 对前序编码的完成依赖亦待目标实机确认。本轮无 CUDA、未做真实工业自主 EOS 学习、未重跑整仓历史套件或 100 次人工学习；真实 event/PLY、独立部署、工业完整评价及 R11 既有待验继续开放，不额外建立工程审计轮。CPU 控制 EOS 与脚本长序列是功能证据，不代表真实学习、真实长序列资源或 GPU 性能。

**下一轮：** R66 / EC-416 / v4.1.416，独立推理和几何 JSON。

## R64 / EC-414 · 正式评价事务与独立评价

R64 将正式 raw/EMA 与独立已加载权重评价收敛到同一 `_evaluation_transaction`：共享固定槽位执行、RNG、模型 runtime/逐模块模式/matmul precision、独立 reader 与 loader 生命周期；正式边界独立保存 CPU raw/EMA，并在 EMA 部分加载失败、raw 评分或取消时原位恢复 raw，不替换 optimizer 所持参数；独立评价不复制权重。共用 `evaluation_failure` 保留实际诊断行、主异常与恢复附注；任一恢复失败或恢复期间取消均不返回可发布报告。独立 checkpoint 的外部 YAML 仍只选数据库，同 ID 复用固定身份、异 ID 按保存 seed 重选；JSON 保持共享几何公式与独立输出职责。固定 K、指标、best 规则、正式配置、网络、CLI、schema 不变。

**实际功能证据：** Linux / Python 3.13.5 / CPU PyTorch，最终执行 `python -m unittest -q tests.fixed_evaluation tests.checkpoint_files`，31 项中 30 通过、1 项目标 CUDA BF16 跳过、0 失败（unittest 20.656 s，退出码 0）。覆盖实际短训练两次 optimizer update、四个固定样本的真实编码/增量生成和 CPU 几何（仅 EOS logits 受控，不是自主学习证明）、raw/EMA 快照独立性、原位参数和 optimizer 状态、冻结模式/runtime/matmul precision/RNG 恢复、真实部分 EMA 加载中断、raw/RNG 恢复期间取消、恢复失败诊断行、loader 提前结束及输入失败、已有权重保护、真实权重往返、独立同/异数据库及 JSON 输出占用保护。宿主 spreadsheet warmup 警告不影响 RGFormer 测试结果。

**下一轮：** R65 / EC-415 / v4.1.415，统一自主生成。

## R63 / EC-413 · 固定评价集合与统计归约

R63 将固定评价单样本失败记录统一到 `_failed`：输入/传输错误保留已知 reference_count 与未知 prediction_count，非 EOS 保留实际终止及已提交 ADD 数但不评分前缀；CPU 几何异常保留真实 EOS，取消仍使整体评价无效。固定集合严格保留全部 K 个有序身份；loader 提前结束直接中止，不补抽。`reduce_fixed_samples` 一次分类累计实际 EOS、空 EOS、非空成功、少/等/多及成对有效距离，C/Q/逐对象 F/可选 IoU 以固定 K 为分母，距离使用共同有效样本数，真实零保留、未定义为 null。均值直接用标准库 binary64 `math.fsum` 除以分母，删除 `frexp`/`ldexp` 指数补偿；归约非有限或普通求和溢出时整体失败，不发布虚假指标。归约与排序共享完整固定槽位边界；best 仍按 Python round 后 F、非空成功率、负归一化距离依次比较，缺失距离最末、无成功不选优、完全同分不替换，IoU/板数不参与。正式规范、模型、采样、阈值、几何算法、训练配置和公开 schema 保持；R64 的恢复事务未提前迁移。

**实际功能证据：** Linux / Python 3.13.5 / CPU PyTorch，`tests.fixed_evaluation` 16 项中 15 项通过、1 项目标 CUDA BF16 跳过，0 失败（unittest 7.846 s）。真实短训练执行两次优化更新、四个固定样本的真实编码/增量生成及 CPU 几何（仅用 hook 控制 EOS 行为，不能当作自主学习证据）；还覆盖真实缺失扫描、空 EOS、timeout 前缀、EOS 后几何异常、固定分母、未知板数、成对 null/真实零距离、F=0 的成功样本、关闭 IoU、舍入优先级/完全同分、非法次序、伪造完成数、取消及 loader 提前结束。旧最大有限值指数补偿专项按计划退役。 另外两项直接 checkpoint 消费者功能测试通过（真实更新后发布/独立模型往返、全失败及取消不破坏既有文件，10.252 s）；合计 17 通过、1 CUDA 跳过、0 失败。宿主 Python 启动时的 spreadsheet warmup 警告与 RGFormer 无关，两次测试进程均退出 0。

**边界与待验：** 当前无目标 CUDA/BF16、真实工业数据库、`plyfile`/`tensorboard`。未重跑整仓历史专项、100 次人工学习或真实工业评价；R57–R63 在实际工业完整评价中统一确认时间/RSS、真实评分、固定身份/分母、可恢复失败、null/零及 best 选择；目标 Windows/CUDA、正式容量、真实学习/自主 EOS、日志/PLY、部署和 R11 既有待验继续开放。标准 FP64 归约容许正常舍入，求和溢出明确失败；退役极端指数恢复不列为待验。

**下一轮：** R64 / EC-414 / v4.1.414，正式评价事务与独立评价。保留本轮固定集合与归约口径，按计划整理 raw/EMA、RNG、runtime、模型模式、loader 生命周期和同/异数据库独立评价。

## R62 / EC-412 · 可选材料 IoU 积分

**生产变化：**

- `rgformer/metrics.py:_material_size_bank` 按预测在前、参考在后的原始顺序分块填充 FP64 half 和 volume 数组；直接对原 extent/thickness view 执行 `L*W*h`，不再创建每块完整尺寸副本或尾数/指数 bank。每板源采样仍使用原始完整尺寸，不从 half 反推。
- `_volume_integral` 每板累计实际 union/intersection 整数点数（含不等长尾块），以 `volume * (count / K)` 写入两组 FP64 贡献数组并统一 `np.sum(..., dtype=np.float64)`；交并集使用相同归约布局，全覆盖自然为 1，不做 clamp。删除 `_measure_parts`、`_sum_parts`、`_measure_sum`、`_ratio_parts`、`_measure_ratio` 五个已无消费者的旧补偿辅助。
- 原联合板序、每次对象评价的独立 `PCG64(derive_seed(seed, "eval_integral"))`、每板完整 K 个均匀三元组（包括已完全覆盖板）、交并集共用采样点、首覆盖唯一贡献，以及预测板才可能贡献交集的规则均不变。R61 真实三轴 inclusive 成员、保守 AABB、实际点对分块、单源 cache 预算、源板生命周期、取消及失败传播保持。
- 当 `volume_iou=false` 不进入体积准备及积分；空预测或非 EOS 仍按原零分/null 语义。不可表示的正体积或非有限体积和按现有 `GeometryEvaluationError` 路径处理；普通 FP64 舍入不再额外补偿。保留中面 C/Q/F、距离、参考直径和固定评价分母/排序；IoU 仅报告，不参与 best。正式 DESIGN、DATA_SPEC、配置、训练、网络参数、CLI 及公开输出 schema 均未修改。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。运行 `tests.geometry_metrics` 与五项直接固定评价消费者，最终 80 项通过、0 失败、0 跳过（unittest 6.803 s）。保留一般旋转的独立逐点积分 oracle、实际 PCG64 联合序列/首覆盖查询对照、原随机状态不消费、不同点/板块及尾部、重复/重叠/错位/厚度、取消、独立 JSON 和固定评价；旧 scaled parts 内部断言改为直接 FP64 体积及普通公式，新增不等体积共享/独占材料、开关与空 EOS、不可表示的体积及非有限联合体积失败。固定评价排序用例另确认仅改变 mean_volume_iou 不改变排名或同分保留旧 best。宿主的 spreadsheet runtime warmup 警告不影响 RGFormer 测试退出码 0。

**边界与待验：** 本轮只施工 CPU 材料积分，未重跑整仓历史套件、历史训练/学习或真实工业评价，未对实际资源/吞吐作改善承诺。R61 的合成重叠/重复板搜索成本仍需在真实工业模型中统一测量；R57–R62 合并验收完整评价时间/RSS、原始参考直径、双向中面及可选材料结果。当前 CPU-only PyTorch，`plyfile` / `tensorboard` 缺失；目标 Windows/CUDA BF16、正式容量、真实工业学习/自主 EOS、日志/PLY/独立部署及 R11 既有待验继续开放。退役的指数/尾数归约、极端体积比恢复不新增待验证专项。

**下一轮：** R63 / EC-413 / v4.1.413，固定评价集合与统计归约。保留固定 K 分母、实际 EOS/非空成功评分的区别、未知板数与未定义距离 null、三项舍入后的 best 顺序和完全同分不替换，按计划收敛普通 FP64 固定评价归约。

## R61 / EC-411 · 材料盒成员关系

**生产变化：**

- `rgformer/metrics.py` 的 `_material_candidates` 以实际 FP64 源局部 AABB 对目标列轴投影，共用完整源盒和实际点子集筛选。普通 outward `nextafter` 仅用于包围原生三项投影及中心平移；严格分离才排除，等号、可能非有限或不确定区间保留。删除旧 `_local_abs_interval` / `_local_abs_lower` 独立筛选，保留 R58 的原生局部变换及 shared-axis 身份；不以中心距离、世界轴对齐盒、容差或区间证明覆盖代替真实三维盒成员关系。
- `_material_dense_hits` 统一对实际局部坐标残差执行三轴 inclusive `<=0` 与分块 `any`。两轴同时有界，每个真实 point×target 核不超过 65,536 pair；已确认当前实际点区间有限的 bank 使用固定至多 8 目标的小块，真实已命中点可退出后续小块。未确认范围有限的 bank 仍访问全部保留的点对，避免已命中目标掩盖同一到达范围内的坐标失败。没有 prefix/suffix rank、重复筛选未命中后缀、动态 suffix 预算或区间直接判全覆盖。
- `_material_block_hits` 对较大查询复用同一 AABB 筛选；仅多小目标分布在宽源点集时使用稳定空间条带和无递归 flat tile（最多64点），逐 tile 直接写回原始点身份。移除旧递归候选树及继承证书。完整命中/未命中、多个重叠盒和面接触仍由精确核判定。
- `_MaterialMembership` 保留原预测优先、先前范围首覆盖、到达范围与实际取消/失败边界。原预测/参考框架仍分开，仅跨边界范围拼接；统一 `blocks` 字典管理非空和空范围（空用 None），共享 1 MiB 系数与最多128项预算，范围键为真实 `(first,end)`，不再维护单独空范围 LRU 或按采样块数启停的 cache 变体。准入后重复点块复用，未准入范围流式释放，缓存不跨源板。
- `_volume_integral` 仅适配统一 membership 构造；每源 K 个 PCG64 三元组、原板序、真实首覆盖、交并集计数和旧 scaled volume 权重完全保持。R62 的 `_material_size_bank` 和体积积分归约仍未迁移。中面 C/Q/F/距离、参考直径、网络训练、正式配置/规范、CLI 与权重/输出 schema 不改。

**实际功能证据：** 在 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0 执行 `python -m unittest -q tests.geometry_metrics` 加五个直接固定评价消费者方法，最终 77 项通过、0 失败、0 跳过（unittest 4.776 s）。覆盖三轴 inclusive 接触、一般旋转独立 world-frame oracle、共源框架、厚度变化/重复/错位/空集合、多个候选和板序、实际双轴分块与非等长尾、筛选不掩盖到达范围的非有限坐标、取消、单 cache 空/非空复用和资源边界、真实多板 PCG64 首覆盖积分与不同点/目标块及独立 JSON/固定评价消费者。原依赖递归树、rank/suffix、区间全覆盖、独立 LRU 等已退役实现的专项退出活动套件；保留普通功能断言并增加三项直接用例。改进固定目标块之后一个旧断言要求每次尾块必须同时切两轴，实际尾部可容纳全部点；改为确认两轴都在真实工作中得到切分及 65,536 pair/测试小预算，最后通过。宿主 spreadsheet startup 警告不影响 RGFormer unittest 成功退出。

**资源取舍（同机单次合成材料积分，不代表工业基准）：** EC-410 与最终 EC-411 使用相同默认 K=2048、默认点/目标分块、128 块预测及逆序相同参考，三组 IoU 均为 1.0，实际结果一致。

| 合成材料布局 | EC-410 秒 | EC-411 秒 |
|---|---:|---:|
| 分离128板 | 0.114 | 0.153 |
| 密集重叠128板 | 0.642 | 0.800 |
| 完全重复128板 | 0.217 | 0.544 |

初始全到达块穷尽 any 在密集重叠/重复布局分别耗时约 3.55/3.75 s；引入唯一有限范围标志下的固定小块真实短路后降至上表。由于取消了旧专项区间全覆盖和多级规划，最终仍慢于 EC-410，特别是完全重复输入；不宣称全面性能提升。一般稀疏/多小板实际分布、真实 K 与工业板数下的累计耗时及 RSS 随 R62 统一测量，不以增大样本/板件上限或减少正式积分点掩盖资源成本。

**边界与待验：** 本轮只改 CPU 材料评价，无需重跑历史整网训练或单样本学习；未运行完整历史测试或真实工业数据库。当前 CUDA 不可用，`plyfile` / `tensorboard` 缺失；目标 Windows/CUDA BF16、正式容量、真实学习/自主 EOS、日志/PLY/独立部署及 R11 既有待验继续保留。R61 退役的递归证书/缓存专项不列为待验；仅实际评价资源取舍和真实材料/中面结果随 R62 合并验收。

**下一轮：** R62 / EC-412 / v4.1.412，可选材料 IoU 积分。恢复普通 FP64 体积加权及交并集积分归约，保留 R61 真实成员、原始 PCG64 和首覆盖顺序。

## R60 / EC-410 · 面积积分与中面指标

**生产变化：**

- `_surface_direction` 按固定 `g*g` 局部中点逐块求真实最近距离，累计命中整数和普通 FP64 距离和；每板使用 `A=L*W` 乘命中比例及平均距离，再按源板总面积归一化。末尾点块按实际点数贡献，不按块数或板数均权。
- 三个线性 FP64 标量 bank（面积、覆盖面积、距离积分）替代 Python 分块/板级指数列表；面积与覆盖面积采用同样的 NumPy FP64 sum，全覆盖自然为 1，不做最终裁剪。保留 R59 精确最近搜索、单源变换 bank 及分块资源边界，不改采样点数或容差比较 `<=`。
- 删除 `_distance_sum` 和表面路径对 `_measure_parts`、`_sum_parts`、`_ratio_parts` 等二进制指数表示的依赖。两个方向直接返回 FP64 标量；`mean_distance` 为两个面积加权方向的平均，`mean_normalized_distance` 为该均值除以原始 FP64 参考中面直径。F 仍为带零分母保护的等价调和平均。
- 真实正尺寸若在原生 FP64 乘积中失去正面积，或总面积、距离积分等发生非有限算术，则按既有几何评价失败处理；不恢复超出常规 FP64 积分表示范围的结果或独立的次正规相对距离尾字。正常空预测、非 EOS 零分/null、取消和失败传播保持。板件拆合、重复/重叠及厚度无关的中面语义不变。
- 旧指数辅助仍由材料体积积分调用，留至 R62；本轮不改材料成员关系、PCG64、首覆盖、体积加权、固定集合归约、训练、网络、正式规范、配置、CLI 或公开输出字段。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。执行 `python -m unittest -q tests.geometry_metrics` 及五项直接固定评价消费者（同一进程），共 95 项通过，0 失败、0 跳过（unittest 5.213 s）。包含包内解析用例、面积不等及部分覆盖、非等长尾块、旋转、拆合/重复、原始 FP64 参考、参考直径归一化、普通可表示尺度、非有限原生积分失败、默认 g=16 千板方向、材料既有用例及独立 JSON/固定评价失败与取消。旧表面指数恢复专用测试替换为实际普通积分和失败边界用例；保留材料当前实现和相关测试。宿主非项目 spreadsheet startup 警告未影响退出码 0。

**边界与待验：** CUDA 不可用，`plyfile`、`tensorboard` 未安装；本轮不重复整网训练、历史学习诊断或整仓测试。实际工业完整评价时间、RSS、候选分布及材料开关在 R61–R62 后与 R57–R59 统一实测；已退役表面指数及末位恢复不再作为欠验项。目标 Windows/CUDA BF16、正式容量、真实工业学习/自主 EOS 和日志/PLY/独立部署继续按现有清单统一验收。

**下一轮：** R61 / EC-411 / v4.1.411，材料盒成员关系。保留完整 inclusive 成员判定和有界资源，按计划收敛候选、缓存和首覆盖搜索，不提前修改 R62 体积积分。


## R59 / EC-409 · 表面最近距离分块

**生产变化：**

- `_SurfaceDistance` 统一为每源板一次构建的三个 FP64 线性数组 `center_local`、`relative`、`half`；逐目标块调用 R58 共享变换并完成必要有限性检查。变换可在任意 point chunk 间复用，不再持有原 eager/streamed 双路径、全源 bounds 与多级 LRU，也不重复构造目标变换。单源 bank 的显式数组为每目标 14 个 float64（112 字节），随目标数线性增长；跨源释放，不分配全源×全目标 bank。变换和下界准备每批最多 4096 个目标，直接核还受 `chunks.plates` 和 65,536 pair 硬工作区预算约束。
- `_surface_block_minimum` 与 `_surface_dense_minimum` 使用原生 FP64 距离和 `min` 更新真正逐点最小值，点、目标两轴都分块；单目标、较小查询以及非平面内部调用走直接距离。不存在按容差提前判中、按中心近似、仅取最近几块或改变积分点的分支。
- 仅保留一种实际源局部查询 AABB 的保守下界：用目标局部轴的两项投影区间与中心差，普通 FP64 outward `nextafter` 包围坐标，取三轴盒外残差的最大值作为 Euclidean 距离下界；实际矩形 seed 提供逐点上界。只有下界严格大于当前最大上界的目标可排除；等号、无法形成有限区间/范数上界的目标仍实际读取。不恢复旧多轴精确证书、upper/lower rank band、递归点组或中间缓存。宽源面、多小目标情形使用无递归的稳定空间条带/小 tile，同一筛选公式在实际点子集上再次收紧；不改变原点序输出。
- 保留完整目标变换合法性、到达的非有限距离拒绝和分块取消；本轮不改 R58 局部数学、参考直径、面积加权、材料盒成员/首覆盖、体积积分、模型参数、训练、正式配置、CLI 或输出 schema。R60–R62 的积分/材料路径仍按计划施工。

**实际功能与资源证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。最终执行 `python -m unittest -q tests.geometry_metrics` 与五项直接固定评价消费者（同一 unittest 进程），93 项通过，0 失败、0 跳过。保留正常解析、共享框架、旋转、面积/材料及真实 JSON 评价用例；退役依赖候选树、上下界多段切分、缓存层数与位级证书的专项，以普通旋转直接全目标 oracle、尾块、真实千板、非零最小值、bank 复用、晚到非法变换和取消功能用例替代。宿主的非项目 spreadsheet startup 警告未影响 unittest 退出码 0。

同一环境以 EC-408 原 `metrics.py` 与 EC-409 的 `_surface_direction` 比较，默认 g=16、间隔 8、板面 2×2、法向平移 .125：

| 合成方向 | EC-408 wall time (s) | EC-409 wall time (s) | 结果 |
|---|---:|---:|---|
| 256 × 256 板 | 0.159 | 0.144 | coverage=1，mean=.125 |
| 1024 × 1024 板 | 2.147 | 1.533 | coverage=1，mean=.125 |

单源 64×64 宽板对 1024 小板、旋转小板、以及高度重叠的宽目标板，逐点结果与 EC-408 完全一致（256 点的最大差值均为 0）。三组观测时间 EC-408 0.0388/0.0399/0.0262 s，EC-409 0.0314/0.0292/0.0216 s；前两组直接核 pair 数较旧递归筛选增加（135872→178976，143896→203552），第三组均为 262144，说明简单筛选不承诺每种分布都减少窄相 pair；合成当次耗时未见退化。新宽板/一般旋转实际测试亦对比全部目标精确最小值，并确认 pair 块及 target chunk 上限。时间仅为本机单次合成观测，不是统计基准或工业性能保证。

**边界与待验：** 线性 bank 代替大型目标的有界 LRU，是本轮取舍，能避免跨 point chunk 重算但显式 bank 随目标数增长；完整工业输入的候选分布、实际 RSS 和整评价吞吐仍需在 R60–R62 后统一实测。非有限区间不会误作排除；旧多级证书、缓存形态和 rank band 属退役目标而非待验。CUDA 不可用，`plyfile`/`tensorboard` 未安装；未重新执行训练、整仓历史套件或真实工业评价，既有真实学习/目标 Windows/CUDA BF16、正式容量、日志/PLY/部署仍开放。EC-406 训练记录仍为历史证据，不将合成评价等同真实学习。

**下一轮：** R60 / EC-410 / v4.1.410，面积积分与中面指标。恢复固定 g×g 中点及标准 FP64 面积权重求和，保留 C/Q/F、双向距离、参考直径归一化和失败语义；不提前执行 R61 材料成员关系。

## R58 / EC-408 · 局部坐标与有限矩形距离

**生产变化：**

- `_relative_frame`、`_center_projection`、`_local_transform` 仅计算直接 FP64 相对旋转与中心差投影；完全相同或相反的实际存储轴遵循原正交旋转契约，支持同一 FP32 生成框架提升为 FP64、同一法向及带符号轴置换。仅接近的轴不视为相同。源局部点直接映射目标局部框架，不构造可能抹去小偏移的绝对世界点。
- `_apply_local_transform` 共用一个真实 point×target×3 坐标工作区原地加入中心投影；`_local_box_residual` 原地计算有面的轴 `abs(q)-half`。表面仅 x/y 具有面，正平面外残差截断后与 signed q_z 作原生 nested hypot；材料三个轴皆有面，仍以全部残差 `<=0` 判定。表面 tolerance 仍 `distance <= epsilon`，无新增容差、板中心/无限平面近似或参考降精度。
- 删除 `_restore_dot_tails`、`_center_projection_tail`、`_restore_local_residuals`、FastTwoSum 边界补偿与 `_norm3` 的 subnormal 整数恢复；`metrics.py` 不再依赖 `_fp64_words.py`。PLY 导出仍独立使用该模块，按 R69 处理，不能在本轮提前物理删除。
- 表面与材料全部调用方同步迁移为三个对齐的 bank 数组（center_local、relative、half）；现有 eager/streamed cache、真实 seed、点/目标分块、上界与保守筛选使用相同普通 FP64 坐标，不再为旧低字建立额外区间。原 65,536 pair 工作区上限、材料缓存预算及首覆盖、取消/非有限失败、参考直径、积分权重、公开配置、输出 schema 与训练权重键均保持。本轮不提前实施 R59–R62 的搜索与面积/材料积分精简。

**实际验证：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。最终在 v4.1.408 运行 `python -m unittest -q tests.geometry_metrics` 与五个固定评价消费者方法（实际同一 unittest 进程），118 项通过、0 失败、0 跳过。覆盖有限矩形的共面内外、边界、边/角、正负法向、等于 tolerance、一般旋转独立 world 公式、共用 FP32 框架/符号轴置换及大公共平移；材料盒实际三轴 inclusive、一般旋转、首覆盖、PCG64；保留正常分块、保守筛选、取消及失败预测/真实固定评价、独立 JSON 调用。原 18 项精确低字或 subnormal 三轴整数舍入专用测试退出，增加 4 个普通解析/旋转/共源/材料功能测试，其余相关测试同步更新真实 bank 结构；首次全评价测试的 3 项失败是旧测试夹具依赖低字、筛选分支或原五数组 cache 字节成本，改用可表示的真实边界位移及适当板数后全部通过。宿主 Python startup 的非项目 spreadsheet warmup 报错不影响 unittest 退出码 0。

**边界与待验：** 取消的是规范外的位级补偿，不承诺小于 FP64 舍入间距的面间隙恢复、精确抵消或次正规三轴单舍入；正常有限几何和原始参考 FP64 保持。未运行整仓历史套件或再次训练；本轮只改变 CPU 评价，EC-406 的真实 smoke/人工单样本学习是既有证据，不冒充 EC-408 新实测。真实工业板件规模的最近距离/材料查询时间和 RSS 继续随 R59–R62 与目标实际数据统一验收；CUDA 不可用，`plyfile` / `tensorboard` 缺失，既有 Windows/CUDA BF16、正式容量、真实学习、部署/日志待验仍开放。

**下一轮：** R59 / EC-409 / v4.1.409，表面最近距离分块。保留真实最小距离与有界点×目标工作区，按计划收敛复杂候选筛选。


## R57 实际施工结果

**生产变化：**

- `_PlateSet.read` 与 `parameters_from_plates` 共用固定四字段 shape 定义；原始 FP64 reference 仍直接进入评价，CPU FP32 生成 snapshot 逐 ADD 复制提升至一次分配的四个 FP64 bank。保留空预测形状、合法实数/同板数/有限/正尺寸边界，不进行旋转拟合、中心裁剪、尺寸修复或数据重排。
- `_reference_diameter` 直接使用原中面四角的相对偏移与板中心差，计算 `||(o_i-o_j)+(c_i-c_j)||_2` 的原生 FP64 nested hypot 和真实最大值。中心和偏移保持分开，普通大公共平移下的小板对角线不会因构造世界角点而消失。厚度不计入参考中面直径。取消直径调用的 subnormal 三轴整数范数恢复；其他表面/材料调用的旧辅助暂保留至计划 R58–R62。
- 一个线性 offset bank 按最多 4096 板准备，不再维护小/大参考双套物理角点 bank、重复 center 数组、两遍流式排序、角点块 LRU 或多层递归 bounds。正常较大参考以空间跨度轴稳定排序原 board/sign identity，仅以真实首末块对给出下界，再使用同一中心/偏移差公式的简单保守块上界排除不能超过当前最大值的块。上界非有限时仍进行实际计算，不以 bbox 对角线、投影或近似值替代直径。
- 真正搜索块的两轴均最多 256 角点（≤65,536 pair），上界行最多 256 block，不分配全参考角点距离矩阵。小参考直接执行三角分块。常规正有限直径、非有限失败、取消及失败预测也必须得到真实 reference 尺度的语义保留。保留公共配置/接口、C/Q/F、面积/体积、容差比例和 JSON/固定评价调用路径。
- 删除本轮已退役的多级层次证书、流式重建 identity 审计和极端 tiny-norm 专项测试；历史由 EC-406 Git 保留。换成普通解析、一般旋转、D4 等价与重复、打乱板序、较大参考直接全角点对照、真实取消和失败测试。未修改后续 R58–R62 的表面/材料内核。

**实际 CPU 功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。18 项参数银行与表面/直径相关方法，以及 8 项实际固定评价/独立 JSON 消费者方法全部通过（26/26）。700 块随机旋转参考与独立 SciPy cdist 全角点分块 oracle 相符；4099 块打乱的直线布局与解析直径相符，实际 offset 准备、上界行、pair 核均符合上述资源边界。运行 Python 时宿主附带 spreadsheet runtime warmup 输出非项目错误，但两次 unittest 都退出 0；未影响 RGFormer 测试。

**保守剪枝保留依据（同机 CPU、单次合成对照，非正式吞吐基准）：**

| 参考 | EC-406 / EC-407 直径 | 实际角点 pair 核对数 EC-406 → EC-407 | 计时秒 EC-406 → EC-407 |
|---|---:|---:|---:|
| 700 随机旋转板 | 95.4659555679863 / 同 | 2,326,528 → 1,679,360 | 0.1040 → 0.0714 |
| 4099 打乱直线板 | 8197.25003431029 / 同 | 6,144 → 3,072 | 0.0168 → 0.0100 |
| 4099 随机旋转板 | 100.638840732521 / 同 | 38,053,888 → 22,078,464 | 1.7729 → 0.9578 |

以上是原 EC-406 Git 源码与 EC-407 在同一进程、默认 corners=512 请求值、相同合成参考下的实测。不是实际工业规模或真实数据性能承诺。新路径以每板 96 字节 FP64 offset bank、可选每角点一个整数排列和线性块 bounds 换取不再多次重建角点；最坏搜索仍为平方时间，但 pair 临时工作区有界。真实最大板数、CPU RSS、flat 上界扫描及完整评价耗时待统一验收。非有限/非正直径继续失败；不再维护退役的极端末位精确恢复目标。

**未重复执行：** 本轮仅 CPU 评价尺度与 bank，不涉及训练 forward/backward/optimizer，未重复 EC-406 的 100 次学习或 smoke 更新，也未运行完整历史套件。原真实 CPU 学习证据仍为 EC-406；目标 Windows/CUDA BF16、正式容量、工业数据和部署继续待验。未声称 R58–R80 已完成。

**下一轮：** R58 / EC-408 / v4.1.408，局部坐标与有限矩形距离。按计划恢复普通 FP64 局部变换、平面盒外残差与法向距离，不提前修改表面积分或材料成员判定。

## R56 实际施工结果

**生产变化：**

- `model.py:encode_memories` 成为独立双记忆及 `RGFormer.encode` 共用的唯一实际编码实现。统一 FP32 `[B,M,3]` 与同设备 bool mask 入口校验；一次 Stem/Encoder 分级构造、一次 Observation fusion，融合后释放无需继续持有的 levels 容器。Standalone 仍返回 `MemoryBanks`，正式 Decoder 消费者则完成 Structure 后的固定 K/V 并返回 `Memory`；不改变训练/生成调用的 `encode/init_decode_state/decode_step` 接口或 measurement phase。删除重复 `_encode_observation` 包装及两条独立接线。
- `_shared_observation_inputs` 只为真实双消费者准备一次 live Observation features 与 key layout；两者 bias 相同共享同一 layout，不同则共享 has_key/safe_keys，仅禁用者用 mask-only layout。独立/零层路径由实际 reader 自行准备，独立入口不投影 Decoder K/V。保留全部跨模块输入梯度，不 detach、截断历史或持久化样本级 cache。
- `config.py:validate_model_runtime` 复用正式完整字段/标量规则，seed/grid/compute/checkpoint 在替换前验证；runtime 的 compute/checkpoint 仅含不可变标量，取消递归 deepcopy，输入和 snapshot 的两个 mapping shell 各自独立。保留三个可独立选择的 checkpoint 请求、root training 与 no-grad 门、冻结子模块仍可重放 live 输入，外部 autocast/matmul precision/模式及恢复责任不变。
- `PredictionHeads` 以同一固定名称/宽度顺序注册并初始化五个独立 MLP，显式拼接 center(3)/rotation(6)/extent(2)/thickness(1)，EOS 单独返回。共享/隐层 autocast、五末层 FP32、原 softplus floor/旋转参数化、fresh h0 初始化、非重入 RNG-preserving checkpoint 和 raw/geometry 的 live 梯度均保留。参数命名、六组所有权、默认模型容量、正式 YAML、schema2 及 DESIGN/DATA_SPEC 不变。
- 新增实际 standalone/正式 bank 一致性、独立三个 checkpoint 开关的完整序列与最早预测/参数梯度、runtime ownership 和原六组接线功能用例。修正 R55 已将 fallback layout 提升到每步一次后仍按每层计数的旧测试预期（实际 10 而非 18；正式路径仍恰为 2），保留值、全参数梯度、RNG、冻结及真实 N+1 的原对照。未削弱生产检查。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。19 项直接相关功能方法（PredictionHeads、整网共享及固定 K/V、独立 checkpoint、冻结、真实 N+1、CPU BF16、DualMemory 和配置）；18 CPU 通过、1 CUDA 跳过。初次 layout 旧计数断言失败的 3 个子例按 R55 既有实际语义修正后整项复验通过。首次运行前发现签名换行编辑错误，已修复并重新执行训练及测试。另由独立 EC-405 Git snapshot 实际生成小容量 state_dict，EC-406 `strict=True` 加载全部 1387 项成功；正式默认模型实际 CPU 构造 33,642,375 参数、4177 state 项、6 模块组。默认容量未执行完整前后向；本轮未运行完整历史套件。

**真实双样本更新：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立目录>`，退出码 0、`status=completed`，版本 4.1.406；原五样本 SQLite fixture 中 sample_004→sample_005，2 draw / 2 backward / 1 AdamW 与 Weight EMA update。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-405 一致。

**R56 原 R32 学习复验：** `python diagnose.py learn --config configs/single_sample.yaml --device cpu --ema-device cpu --output <独立目录>`。使用原 `rgformer_r32_sample_004_v1`、固定 100 updates、原 loss / LR / EOS 阈值、正式 TrainingEngine 和固定 raw evaluator；100 draw / 100 backward / 100 AdamW updates、`status=completed` / `training_status=completed`。未改配置或用参考板数停止生成。下表 loss 是实际 update 前的监督指标；生成结果和距离是 update 后独立 raw 自主评价。

| 更新数 | Plate loss | EOS loss | 终止 / 预测板数 | C/Q/F | 平均距离 |
|---|---:|---:|---|---|---:|
| 0 | — | — | timeout / 1722 | 0/0/0 | — |
| 20 | 0.0510339662 | 0.830828786 | timeout / 1712 | 0/0/0 | — |
| 40 | 0.00615478493 | 0.167686611 | eos / 1 | 1/1/1 | 7.703709241e-04 |
| 60 | 2.929121256e-04 | 0.0657510087 | eos / 1 | 1/1/1 | 9.505456229e-05 |
| 80 | 2.709927867e-05 | 0.0399752930 | eos / 1 | 1/1/1 | 2.751394509e-05 |
| 100 | 2.519178679e-07 | 0.0311688278 | eos / 1 | 1/1/1 | 1.500736103e-05 |

实际首末 total loss `0.3262568414 → 0.003117134795`，grad_norm `0.2425356209 → 0.02590446174`，末次 matched thickness MAE `3.855675459e-07`。对照 R32：同样在 0/20 timeout、40/60/80/100 自主非空 EOS；末次 Plate `2.519994666e-07`、EOS `0.03116882406`、平均距离 `1.501513878e-05`。普通浮点舍入差异未表现为该人工样本的明显训练退化，不据此宣称工业泛化或加速。超时的失败前缀板数随机器速度变化，不是模型板数限制，也不计成功评价。

**边界：** 本轮仅完成 R56，至此第 7 阶段完成计划内生产施工。目标 Windows/CUDA BF16、实际正式容量资源、真实工业多板/变长训练与自主 EOS、日志/PLY、完整独立部署及 R11 既有待验继续开放。环境无 CUDA、tensorboard、plyfile；独立 strict-load 仅检验小容量旧模型的参数 schema，而非完整部署文件与目标硬件。无额外工程审计轮，不将临时诊断输出或权重打包。

**下一轮：** R57 / EC-407 / v4.1.407，评价参数银行与参考直径。

## R55 实际施工结果

**生产变化：**

- `Decoder` 在构造时解析固定 heads/head_dim、卷积 context 与 pre/post 层数；统一在外部 `_validate_step` 检查位置、BOS/ADD 输入、FP32 中心/法向前缀、各层 K/V 必要 shape/device/dtype、卷积缓存数量及 shape/device。删除 `DecoderBlock.validate_state` 的每层每步模块遍历及重复布局推导。不读取张量数值、不引入设备同步或可信状态旁路；错误缓存仍在进入计算前拒绝。正式各层使用同一配置但参数独立。
- `CausalConvUnit` 在 BOS 直接用原生 `F.pad` 按当前 feature dtype 左填充；后续用 `torch.cat` 追加 live 输入，独立 clone 最近 `dilation*(kernel_size-1)` 输入后缀，不缓存输出；width1 独立真空 tensor 无输入存储或 autograd 边。历史 Attention 继续函数式 K/V cat，读取包括当前 token 的全部合法前缀，`is_causal=False`，BOS 不计几何历史，候选板不提前进入缓存。完整训练图不 detach、不 in-place、不截断 BPTT、不设置历史长度上限。
- `Decoder.forward` 每步解析 checkpoint 开关一次，使用 encode 已准备的固定双记忆 key layout；仅对直接构造且未提供 layout 的 Memory 在 step 外层一次补齐。两组分支有效 mask 从固定 has_key 得到并显式传给所有层和非重入 replay，`MemoryRead` 复用该 mask 处理空间参考 MLP；保留独立直接调用的 fallback。Structure/Observation PreNorm 前仍隔离空读，取消 norm 后重复 mask（reference MLP、Attention Q 与 gate 均在 affine 前自行隔离无效行）。保留 pre-conv/ChannelGate→HistoryAttention/组门→Structure→Observation/组门→post-conv→FFN 六残差、原归一化、LayerScale、Dropout/RNG 次序和固定投影/跨步梯度。
- 新增真正启用六残差、双 pre/post 膨胀 depthwise 卷积、七 token、多头完整前缀与混合空观测的增量/全序列因果公式对照。逐 token 及最终 K/V、各单元输入后缀均比较；仅末 token 监督比较最早输入及原参数梯度。沿用 width1、普通/分组/膨胀卷积、错误缓存拒绝、真实多步预测梯度、空 memory 隔离及 checkpoint/BF16 用例。不改参数注册、state_dict schema、正式容量、CLI、配置、DESIGN/DATA_SPEC 或训练目标。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestDecoderMath` 18 项，`TestEmptyMemoryResiduals.test_decoder_observation_gate_with_mixed_empty_keys` 1 项，`TestIncrementalIntegration` 的固定 K/V 跨步梯度、checkpoint equivalence（含冻结 Decoder）及 CPU BF16 4 项，共 23 项通过、0 失败、0 跳过。完整历史套件及独立旧权重 strict-load 未运行；参数构造未改。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.405。原五样本 SQLite fixture，sample_004（64 有效点/1 板）→sample_005（3 有效点/2 板）；2 draw、2 micro-batch、2 backward、5 decode step、1 次真实 AdamW/Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-404 一致。CPU update 区间 0.764 s，不据单次运行宣称加速或学习。外部 spreadsheet runtime 启动警告未影响测试及诊断成功退出；生成按命令跳过。

**边界：** 本轮只完成 R55。外部保留必要的缓存元数据检查，不以跳过保护或截断训练图为优化。目标 Windows/CUDA BF16 的真实缓存 dtype、原生左填充、全历史和长序列跨步梯度、固定双记忆、checkpoint RNG/冻结路径及正式容量显存吞吐随既定统一验收。当前无 CUDA、tensorboard、plyfile；完整历史套件、独立旧权重 strict-load、真实工业学习、自主 EOS、日志/PLY、独立部署及 R11 已有事项继续开放。不增加独立工程审计，不打包临时训练产物。

**下一轮：** R56 / EC-406 / v4.1.406，整网接口和预测头接线。

## R54 实际施工结果

**生产变化：**

- `rgformer/decoder.py:history_relations` 在同一 FP32 autocast 边界计算 `delta=c_j-c_i`、`torch.linalg.vector_norm(delta)` 及三个直接乘积求和后的绝对投影。末项利用绝对值的对称性直接使用 delta，避免分配负位移前缀；不再堆叠三个三维输入 bank 或计算 detached center subtraction tail。保留零距离原生零梯度、真实非有限值的原生传播、完整历史长度与普通中心/法向梯度。
- 已有 `history_geometry` 的中心、降序长短边、厚度、法向外积六分量及四个相对中面角点继续使用直接 FP32 公式。HistoryEncoder 保留共享角点 MLP、FP32 mean/max、池化后普通 MLP/dropout，删除已是 FP32 的角点重复转换。动态 sinusoidal PE 保持当前索引即时计算、奇数末维为 sin、一次转 token dtype。HistoryAttention 在同一 FP32 边界处理独立 BOS 偏置与各层独立七维关系 MLP，再转为 SDPA dtype；全合法前缀含当前 key，原 dropout 和投影顺序不变。
- 保持 Decoder 原每 ADD 一次的 live relation 构造、非重入 checkpoint 选择、原中心/法向前缀和多层共享几何；关闭关系不构造偏置。没有修改缓存、卷积、六残差次序、训练目标、参数注册、state_dict schema、正式配置、CLI 或 DESIGN/DATA_SPEC。R55 缓存整理留下一轮。
- R12/R48 保留的最后旧 `right_tail` 调用迁移后，移除 `geometry.py` 的旧点积候选修复/专用 AD、`components.py` 的选定乘积精确恢复及 `_fp32_words.py`（无剩余生产调用者）。公共 `spatial_dot3` 保留普通 FP32 广播点积接口，不再接受已退役的 `right_tail` 参数。CPU 评价独立 FP64 路径未动。旧专项精确抵消、低字、次正规修复及其 workspace 测试由普通公式/真实关系偏置测试替换；历史代码仍在 Git。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestDecoderMath` 全类 17 项，及 `TestIncrementalIntegration` 的固定 K/V 跨步梯度、共享关系 checkpoint full-sequence/skip、checkpoint equivalence（含冻结 Decoder）、CPU BF16 共 6 项，合计 23 项通过、0 失败、0 跳过。包括 D4、奇数与大位置、真实四角池化梯度、独立 FP64 七维普通公式及梯度、法向翻转、重合中心、自身、空前缀、真实两层独立 BOS/关系偏置、最早 ADD 的中心和旋转梯度、7 步实际预测历史、冻结输入梯度及 RNG。未运行完整历史套件或独立旧权重 strict-load 对照；参数构造未修改。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.404。原五样本 SQLite fixture，sample_004（64 有效点/1 板）→sample_005（3 有效点/2 板）；2 draw、2 micro-batch、2 backward、5 decode step、1 次实际 AdamW 与 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-403 一致。CPU update 实际区间 1.039 s，不据单次运行宣称加速或真实学习。外部 spreadsheet runtime 启动警告未影响测试或诊断成功退出；生成按命令跳过。

**边界：** 本轮只完成 R54。直接 FP32 关系的普通舍入（含极接近抵消时的原生零值）是计划内行为，不承诺已退役位级恢复。目标 Windows/CUDA BF16 的真实历史几何、各层 bias 到 SDPA dtype、完整长序列前缀和普通跨步梯度、冻结/checkpoint/RNG、正式容量显存吞吐及真实工业学习与自主 EOS 随既定联验。当前无 CUDA、tensorboard、plyfile；完整历史套件、旧权重独立 strict-load、日志/PLY、独立部署及 R11 既有待验继续开放。不增加专项工程审计，不打包临时训练输出或权重。

**下一轮：** R55 / EC-405 / v4.1.405，增量缓存与 Decoder Block。

## R53 实际施工结果

**生产变化：**

- `rgformer/structure.py:StructureLayer` 使用唯一 `_run_layer` 层序，普通、整层流式 replay 和分段 replay 不再各自维护一套残差执行顺序。依次执行已启用的 local CGC→CA→EMA 门控残差、观测全 key cross 门控残差、pre-CGC→结构 self-attention→post-CGC 门控残差、SwiGLU FFN 残差，最后以原 feature MLP 和 FP32 `U + step*tanh(delta)` 更新参考。独立 PreNorm、门、LayerScale、Dropout 及原 RNG 次序保持。
- 从实际注册的 local/pre/post CGC 和 EMA group bank 统计消费者（共享组为一次 batched reader，独立组逐 bank 计算），而不是再按配置推演。无 CGC 时彻底跳过连续几何对象、半径和描述构造；只有 CA 或零深度 EMA 的 local 分支仍执行。单消费者或超预算仍按整层流式非重入 checkpoint；小容量多消费者仍使用 R45 的独立 checkpoint 构造不可变几何输入。普通路径的 lazy cache 只属于当前层，并在 FFN/U 更新前释放；新一层重新使用更新后的 live U。不缓存学习投影或截断全对结构图。
- `StructureEncoder` 对任意正层数（包含单层）在 replay 外一次准备实际 Observation layout/有效特征，使用同一个 live 预掩码 bank 完成初始 FP32 masked mean 与各层独立 K/V 输入；若由 `RGFormer.encode` 提供共享输入则直接沿用。零层只有初始查询及参考构造，不额外准备 attention。一次计算 cross-active mask 并显式传入各层/replay；保留 cross LayerNorm 前清除无效 token，因 attention 与 gate 已在各自 affine 输入处隔离无效行，删除 norm 后重复 mask。真实空观测的 cross residual 和参数梯度为零，初始全局投影的 bias 仍按原公式执行。
- 参数构造、六模块归属、默认配置、CLI、DESIGN/DATA_SPEC 均未修改。保持层间/跨步普通一阶梯度、全 key 读、无观察时的学习结构，以及模块级零层/关闭 local/零深度 CA 和 EMA。新增零层、无 CGC 多种 local 开关、最后有效观测 key 的特征和位置梯度、空样本对 cross 参数的零梯度以及实际 replay 功能覆盖。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestStructureMemory` 全类 11 项，加 `TestIncrementalIntegration` 跨模块 Observation 共享正式监督与 bias/padding/lifetime 2 项，以及 `TestDualMemoryIntegration` CPU checkpoint/RNG/chunk 1 项，合计 14 项通过、0 失败、0 跳过。包括 CPU BF16、冻结输入梯度、真实共享/独立 EMA、整层/分段 replay、初始 Z/U 和层序公式、跨层更新梯度、非有限 padding 与全 key 读。未运行完整历史套件或独立旧权重 strict-load 对照；参数构造未变。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.403。原五样本 SQLite fixture，sample_004（64 有效点/1 板）→sample_005（3 有效点/2 板）；2 draw、2 micro-batch、2 backward、5 decode step、1 次实际 AdamW 与 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-402 一致。CPU update 实际区间 0.786 s，不据单次运行宣称加速或真实学习。外部 spreadsheet runtime 启动警告未影响测试或诊断成功退出；生成按命令跳过。

**边界：** 本轮只完成 R53。目标 CUDA/BF16 真实初始池化共享输入的梯度归约、各层 live U、连续全对/观测全 key、单层与小容量 split/大容量 streaming checkpoint 的正确性及实际显存吞吐，随既定真实工业训练和正式容量统一验收。当前无 CUDA、tensorboard、plyfile；真实工业学习、自主 EOS、日志/PLY、独立部署及 R11 既有待验保持开放。不增设重复工程审计轮，不打包临时训练输出或权重。

**下一轮：** R54 / EC-404 / v4.1.404，历史几何编码与关系偏置。

## R52 实际施工结果

**生产变化：**

- `prepare_interpolation` 继续调用 R39 `_query_knn_chunk`（direct/mm/auto），保留真实距离异常拒绝、K 上限与安全索引，并由最终选中的坐标重算 FP32 距离。各 query block 直接写入预分配的 indices/weights/valid，不再保留完整分块列表后二次拼接。真实零距离先决定候选集合，零距离候选以单位分母等权；其余有效行以 min(d)/d 计算相对逆距离，最大未归一化权重为 1。空行权重全零，归一化分母下限 1 只影响空行，不引入任意 epsilon。
- `interpolate_features` 按原 message chunk gather 所选源特征及其真实 mask，先隔离 safe-index padding 和零权重候选，再以原生 FP32 加权归约。不再为掩码复制整份已投影源 bank；非空行的真实源特征和普通一阶梯度保持 live，缺失级返回零并由融合 softmax mask 排除。
- `ObservationMemory` 仅细源级使用保存索引，不对重合点按坐标重选。细源逐 token Linear 移到 gather 之后，避免计算未选源点；与粗源共享 gather/mask 语义，粗源仍有独立采样和独立 affine。此等价顺序可能改变不同设备 GEMM 的普通舍入或资源取舍，未要求跨设备逐位一致。其他级仍全部独立投影后按配置 K 插值，同一 ordered xyz/mask 对象共享静态 plan，但绝不把另一 stage 当成细源直接 gather。
- 细粗采样各用原独立 seed 标签（即使同一源级、同一容量也不合并随机抽样）。输出 xyz 与 mask 各拼接一次，并将同一个 mask 传给融合与最终 MemoryBank；采样和静态计划留在非重入 checkpoint 外。保持原顺序拼接、学习 fusion MLP、FP32 masked softmax/加权和、层级 embedding、可选 LayerNorm、无效 token 清零及梯度隔离。不改变模块参数注册、配置、正式容量、CLI、DESIGN/DATA_SPEC。
- 新增实际单 stage 同细粗源的超容量重合点采样、独立种子/投影、部分 padding、全空样本、选中身份及普通输入梯度测试，包含 checkpoint。既有多 stage、逆距离/零距离/不足邻居、缺失级、同集合 plan 生命周期、独立 FP64 公式、BF16 与真实模型集成继续覆盖。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。最终生产代码运行 `TestObservationMemory`（18 项）、`TestObservationPaddingIsolation`（2 项）、`TestDualMemoryIntegration`（2 项 CPU、1 CUDA 跳过），合计 22 通过、0 失败、1 跳过。未运行完整历史套件或独立旧权重 strict-load 对照；模块参数构造未改。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，最终退出码 0、`status=completed`、版本 4.1.402。原五样本 SQLite fixture，sample_004（64 有效点/1 板）→sample_005（3 有效点/2 板）；2 draw、2 micro-batch、2 backward、5 decode step、1 次实际 AdamW/Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-401 一致。生成按命令跳过；外部 spreadsheet runtime 启动警告不影响两项命令成功退出。不据 CPU 单次 update 宣称加速或实际学习。

**边界：** 本轮仅完成 R52。目标 CUDA/BF16 的细源 gather-first 实际 GEMM 舍入、分块插值/融合梯度、显存和吞吐仍随正式容量训练实测；缺 CUDA、tensorboard、plyfile，真实工业学习、自主 EOS、日志/PLY、独立部署及 R11 既有待验保持开放。不增加独立工程或极端数值审计轮；不打包临时诊断文件。

**下一轮：** R53 / EC-403 / v4.1.403，Structure Encoder 连续参考与层序。

## R51 实际施工结果

**生产变化：**

- `GRCBlock` 从实际注册的 GeometryConvolution（包含各 EMA group bank）与已启用的 local gate 确定最大 K，并在构造时固定是否存在局部/全局 GC 的 checkpoint 分段条件；删除另一套按配置推演的 `_block_max_k`。局部门只需要最大 K 的密度与 RMS，直接准备该尺度；普通 GC 仍完整计算各配置尺度。保留 local GC→CA→EMA→sigmoid gate、global pre-GC→SDPA→post-GC→分组 gate、SwiGLU 及原 Dropout、DropPath、LayerScale 顺序。
- `EncoderStage` 从实际 Block 及 Transition rest 汇总 K/Attention 消费数。`Encoder` 用 `_AnchorPlan` 统一原三份并行容量映射；同容量共享一个计划及有序 Neighborhood/Attention holder，降容量新建实际采样、cross-set GC 与必要的 same-set Neighborhood。仅在 Encoder 外部 Stem 输入边界检查规划 K，不在内部每 stage 重复；保留 holder 的坐标/mask 身份保护、空间偏置距离预算、无偏置布局隔离与真实 source/input indices。
- `GCResidual` 和 GRC 将整体残差与细粒度 chunk replay 的选择收敛到一次已解析的 checkpoint 开关；不嵌套重复 replay，保持冻结分支的输入梯度、RNG 和 live-coordinate fallback。Stem 原始输入仍在投影前清除 padding，投影后的无效行由第一 GCResidual 统一隔离；恒等宽度 Transition 只 mask 一次，学习 Linear 仍保留前后 mask。归一化、门控、参数注册、正式模型配置、CLI、DESIGN/DATA_SPEC 不改。
- 新增真实多 stage 混合测试：模块级零 Block、恒等/变宽 Transition、gate-only、独立 EMA K、降容量零 Block 与 transition rest、最终 cross-only set、原始输入身份及 padding/普通梯度。首次新测试因正式 YAML 拒绝 stage depth=0 而停止；保留既有配置约束（正深度），在解析合法配置后直接构造模块测试零 Block 路径，最终通过。不是新增 YAML 功能或降低旧配置校验。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。原 `TestObservationHierarchy` 与 `TestObservationPaddingIsolation` 共 19 项通过、1 CUDA 跳过；最后的 local gate 最大 K 改动后重跑 3 项直接相关 gate/真实几何复用功能方法通过，新增混合 stage 用例最终通过。原有 FP32/BF16、实际 checkpoint、冻结梯度、有效/全空 mask、同容量身份及分块 replay 有 CPU 证据。默认 Stem/Encoder 实例的 state_dict 键、shape、dtype 与 EC-400 完全一致，实际 strict=True 加载成功；参数量分别为 120,594 和 11,582,854。完整历史测试、目标 GPU 和默认容量实际训练未执行。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`；退出码 0，`status=completed`，版本 4.1.401。原五样本 SQLite fixture，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板）；2 draw、2 micro-batch、2 backward、5 decode step、1 次 AdamW/Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-400 一致。生成按命令跳过；不宣称性能提升、学习或收敛。外部 spreadsheet runtime 启动警告未影响实际成功退出。

**边界：** 本轮只完成 R51。目标 Windows/CUDA BF16、默认容量/真实数据资源、真实学习、自主 EOS、日志/PLY 及独立部署和 R11 已有事项继续统一验收。保持正式 YAML stage depth>=1 约束；模块零 Block 并不表示 YAML 可以声明零深度。不打包运行输出或私人临时路径。

**下一轮：** R52 / EC-402 / v4.1.402，Observation Memory 采样与插值。

## R50 实际施工结果

**生产变化：**

- `rgformer/attention.py:_attention_sdpa` 统一空间 Attention 和单 token 历史 Attention 的原生 `F.scaled_dot_product_attention` 调用。移除 `forward_ad.unpack_dual` 与 `sdpa_kernel(MATH)` 的专项后端分派；保留 PyTorch 自动后端选择，正常一阶反向使用原生 autograd。调用方传入模块自身 training 状态与配置 dropout，统一在 eval 将 `dropout_p` 设为 0。历史 cache 本身已含完整合法前缀（含当前 token），显式 `is_causal=False` 不错误遮蔽后续合法 key。
- `_spatial_sdpa_mask` 保留有效边 FP32 学习偏置到 Q/K/V dtype 的一次拥有独立存储的 head-major 转换；按真实边清除无效偏置，再屏蔽 unsafe key。全空 bank 仅首 dummy 可读且其 K/V、偏置为 0，所有该样本 query 输出与梯度隔离。关闭 spatial_bias 直接使用可广播 bool mask，不创建学习偏置。query chunk 一律读完整 K/V；显式传递当前块的距离缓存或 None，非重入 replay 保持原 partition 与 RNG。
- `SpatialAttention.project_kv` 统一普通读取和固定 memory 投影入口：接收已有 live 预掩码 bank 或自行准备一次，独立 K/V Linear 后清零 padding；如需 checkpoint，只重放投影与输出 mask，不重放共享输入准备。非 grad/no-grad 或完全无可微输入/投影参数时不创建无意义 checkpoint。`MemoryRead.project` 直接委托，不再分别选择公开/私有投影并维护另一份 replay 判断。`Decoder.prepare_memory` 保持每层独立 Structure/Observation K/V，序列前向各投影一次、多步复用；各层权重、跨步梯度、连续参考、冻结输入梯度、双记忆次序及真实全空隔离不变。保留 R49 的有界静态距离缓存和同集合身份约束。
- 不修改正式参数构造、默认容量、配置、DESIGN/DATA_SPEC、CLI 或权重 schema。专项 SDPA forward AD/math backend 测试退出活动套件；新增原生多头完整 prefix、bool/additive mask、真实 dropout、关闭空间 bias、空 bank 和分块/固定投影的普通前后向功能测试。原有真实多步监督、冻结/参数-only 投影和 checkpoint 测试仍有效，checkpoint 观察位置随投影入口迁移。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestSpatialAttention` 16 项、实际 Decoder math 与固定 K/V/多步监督相关 9 项、Encoder 布局/距离缓存/live U 4 项，共 29 项最终通过（0 失败、0 跳过）。首次新 BF16 分块用例以逐元素误差比较低精度梯度失败；进一步观察确认主要差异来自 K/V 的分块梯度归约，K bias 是所有有效 key 的共同 logit 平移，精确梯度为零，BF16 留下约 0.0013 的小残差。将 BF16 普通梯度判据改为相对张量范数，K bias 用 K weight 梯度尺度检验残差；FP32 仍做逐元素对照，保持 padding 梯度精确为零、独立 FP32 公式、有效最后 key 梯度及实际 replay 检查。未改变生产数学以迁就测试。完整历史套件与独立旧权重 strict-load 对照未运行；参数构造未改。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.400。原五样本 SQLite fixture `rgformer_construction_fixture_v1`；2 draw、2 micro-batch、2 backward、1 次真实 AdamW 和 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-399 一致。生成按命令跳过；不宣称学习或性能提升。外部 spreadsheet runtime 启动警告未影响相关测试和诊断成功退出。

**边界：** 本轮仅完成 R50。特殊 SDPA forward AD 和强制 math 后端路径已按计划退役，不列为待验。目标 Windows/CUDA BF16 的原生 SDPA 实际后端、加性 mask、训练 dropout、全空与分块、固定 K/V replay 及正式容量资源，以及真实数据学习、自主 EOS、日志/PLY 和独立部署等既有事项集中统一验收。没有 CUDA，未运行完整历史测试或正式容量训练；不打包临时诊断输出、权重或私人路径。

**下一轮：** R51 / EC-401 / v4.1.401，Stem、Transition、Encoder 与 GRC。

## R49 实际施工结果

**生产变化：**

- `rgformer/attention.py` 按 DESIGN §3.3/3.5 将空间偏置描述统一为 FP32 `delta=q_pos−k_pos` 和 `vector_norm(delta)`。先按真实 query/key mask 清零无效边再求范数；非有限 padding 与全空 bank 的 dummy 不进入学习几何。静态输入可直接将差值写入新建四通道描述张量；live 输入用原生差值、mask、范数及拼接保留普通一阶梯度，也不对已有 forward dual 采用静态 out= 路径。
- `_StaticAttentionPairs` 仅保留原 query partition 的 FP32 距离块或 `None`。沿用每个有序 anchor set 的 1 MiB 保留距离张量预算，按块顺序准入，独立短尾可利用剩余容量；不保留完整 delta/mask、镜像反向距离、紧凑矩形、区段计划或 learned bias。默认 1024 token、query chunk 128、B=2 的实际准备仅缓存首块 1 MiB；其余块仍按原 partition 读全部 key。此预算仅限保留距离张量，不等于整个模型显存上限。
- `Encoder` 仍仅在同一 forward 的同一有序锚点集合存在多个 biased reader 时构建静态距离 bank，原 mask-only layout 不持有 pair cache。实际消费要求同一 query/key 坐标对象、mask 对象、layout 位置及 query partition，并排除 live 坐标；独立集合/分块回退直接计算。Structure 每层更新的 U 不缓存 pair geometry，固定 Observation/Structure key layout 和 Decoder 固定 K/V 继续复用。缓存只重用标量距离，故较小 stage 不再跳过完整描述重建；选择此单一策略以换取简单可维护实现及默认规模下明确的保留预算，实际吞吐和显存收益待目标实测。
- 保留原学习偏置 MLP、隐藏/最终 mask、SDPA、dropout、各层独立 Q/K/V/out、checkpoint 及参数注册；本轮未改变正式模型、默认配置、state_dict 键/形状、CLI 或 DESIGN/DATA_SPEC。SDPA 与固定 K/V 的进一步整理留 R50。
- `tests/observation_encoder.py` 删除只验证已退役镜像、suffix、精确缓存布局/分配次序的专项，将其替换为独立 FP64 方向/距离/一阶梯度、静态同集合身份与原分块、短尾/实际默认容量、live U 更新、跨集合 mask、真实 Encoder 多 reader 与 checkpoint/dropout 的普通功能测试。保留真实原生 SDPA 和其余 mask 隔离用例。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestSpatialAttention` 全类 16 项和真实 Encoder 布局/部分距离缓存/多 reader/可微位置相关 4 项，共 20 项最终全部通过（0 失败、0 跳过）。首次运行时一项历史 hidden-row mask 用例使用 `2e38` 级有效位移，其原生 FP32 范数溢出；按 R11 已确定的普通 FP32 契约改写为正常位移、真实非有限 padding、独立参考的 mask 隔离及普通梯度对照后通过。未恢复极端范数补偿，也未降低普通公式检查要求。完整历史套件、目标 CUDA 与独立旧权重 strict-load 对照未运行；本轮不修改参数构造。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.399。原五样本 SQLite `rgformer_construction_fixture_v1`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 次实际 AdamW 与 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-398 一致。实际 CPU update 区间 0.831 s，不据单次运行宣称加速。外部 spreadsheet runtime 启动警告未影响功能测试与诊断成功退出。

**边界：** 本轮只完成 R49。镜像段、紧凑距离压缩及旧极端坐标恢复不属于待验。当前 CUDA、tensorboard、plyfile 不可用；目标 Windows/CUDA BF16 的实际同集合/跨集合偏置、live U 梯度、缓存/分块及正式容量的显存/吞吐，与既定真实工业学习、自主 EOS、日志/PLY、部署及 R11 既有事项统一确认。生成跳过，不打包临时训练输出、模型权重或私人路径。

**下一轮：** R50 / EC-400 / v4.1.400，原生 SDPA 与固定 K/V。

## R48 实际施工结果

**生产变化：**

- `rgformer/memory.py:ObservationMemory._fuse` 按 DESIGN §3.4 直接以各级真实 mask 归一化学习 logit，使用共享 `fp32_weighted_sum` 计算 `Σ_s α_s F_s`。原 fine-source gather 和其他级插值已经隔离无效贡献，故以原 MLP 拼接的 `unflatten` view 作为消息 bank，避免重复拼接/FP32 stack。保持普通 feature autocast、FP32 权重/归约、全空行有限零权重及有效级正常一阶梯度；不 detach 学习分支，不隐藏真实有效级的非有限值。
- 保留所有实际 Encoder stage、各自投影、精确细源身份（包括重合点）、跨级逆距离/零距离插值、静态 plan 的对象身份复用、独立粗源采样和投影、层级 embedding、可选输出 LayerNorm 以及 padding 清零。静态 geometry/采样 plan 仍在非重入 checkpoint 之外。未改正式配置、state_dict 键/形状、层序、CLI 或设计/数据规范。
- CGC（R46）、Geometry EMA（R47）和 Observation Memory（R48）的三个生产调用方都已迁移，物理删除 `_softmax_contraction.py`。`components.py` 移除无调用的私有 softmax Jacobian、精确残差、联合门控及 weighted-sum VJP 中间层；公共 weighted sum 收敛为 FP32 原生乘积归约。`geometry.py` 仍调用的 `_repair_selected_product_sum`、`_stored_fp32_nonzero` 及其最小依赖闭包保留到 Decoder spatial-dot tail 迁移，不误删在用几何功能；不留下第二套观测融合后端。
- 将退役的精确抵消、次正规及专用 forward AD 测试移除或改为普通功能测试。新增真实异宽三 stage 投影、隐藏 GELU 融合、独立粗源、类型嵌入、可选 LayerNorm 的逐样本逐 token FP64 公式及全部参数/输入一阶梯度对照；涵盖三个有效级、单有效级、仅粗源、全空样本和全空 batch、实际非重入 checkpoint、CPU BF16、非有限 padding。保留真正近重合、零距离、源身份、实际跨级 plan 复用、真实 Encoder/Structure 和 RNG 用例。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestObservationMemory` 全类 17 项、`TestDualMemoryIntegration` 的 CPU checkpoint/RNG/chunk 与 BF16 2 项、公共 softmax 与全空 mask 2 项，共 21 项最终全部通过（0 失败、0 跳过）。首次运行时改写普通双级门测试遗漏将参考 `exp(-25)` 同步为 `exp(-2)`，导致该方法两个子用例失败；修正测试参考常量后全部通过，未改变生产公式以迎合旧精确契约。没有执行完整历史套件或独立旧权重 strict-load 对照；未修改参数构造。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.398。原五样本 SQLite `rgformer_construction_fixture_v1`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 次真实 AdamW 与 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-397 一致。实际 CPU update 区间 0.738 s，不据单次运行宣称加速。解释器外部 spreadsheet runtime 启动警告未影响最终测试与训练的成功退出。

**边界：** 退役的联合 contraction、精确 softmax/门控残差、次正规与专用 AD 不属于待验。保留 Decoder tail 所需的几何辅助，不提前进行 R49–R56。当前 CUDA、tensorboard、plyfile 不可用；目标 Windows/CUDA BF16 实际观测多级 mask、普通融合/输入梯度、静态 plan/chunk/checkpoint 以及真实显存和吞吐，在既定真实工业学习、正式容量和部署运行中统一确认。生成跳过，真实工业学习、自主 EOS、日志/PLY、部署和 R11 既有待验继续开放。不打包临时训练输出、缓存或模型权重。本轮只完成 R48。

**下一轮：** R49 / EC-399 / v4.1.399，空间 Attention 几何与缓存。

## R47 实际施工结果

**生产变化：**

- `rgformer/geometry_ema.py` 移除 `_GeometryEMAFusedFeatureVJP`、`_geometry_ema_gate_parameter_vjp`、`_gate_parameter_values`、复合反向挂接及其精确字 import。A/B 分支统一在 autocast-disabled FP32 范围内清零 padding，共用有效 token 计数，用原生 masked mean 和通道 softmax 获得各组分布；`score = sum(B*a) + sum(A*b)`，`g = sigmoid(gamma*score+beta)`，`U=(1-g)*A+g*B`。只在 `[B,G,M,C/G]` 上计算，不重建逐边、跨组或整数修复工作区，所有正常反向通过原生 autograd。
- 保留同组瓶颈、共享/独立 A/B 权重、不同层独立参数、每组独立 gamma/beta、原有组拼接顺序及完整通道投影。GC 静态几何、分块 checkpoint 及 CGC 连续几何共享与 live U 保持；B 深度 0 为输入恒等，disabled 返回原输入，不改变配置、参数注册、state_dict 键/形状、CLI 或正式规范。输出投影仍遵循 feature autocast，输出 padding 清零。
- 将 `tests/observation_encoder.py` 里已经退出契约的 Geometry EMA 精确字、极端补偿与专用 AD 测试换成实际 GC/CGC 分支的逐样本逐组 FP64 公式参考、两分支及各参数梯度、真实共享/独立组、BF16、混合/全空 mask、零 token 的零深度路径及 checkpoint 测试。保留普通 gate、真实 GC 共享、CGC reference 梯度、disabled 和 padding 功能用例。原生 FP32 sigmoid 正饱和到 1 时梯度为 0，不再追求旧尾部恢复。
- `_softmax_contraction.py` 仍由 `ObservationMemory` 调用，故本轮不物理删除该共享模块及 `components.py` 的遗留辅助，按计划 R48 一并迁移；Geometry EMA 生产路径已无其依赖。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。11 项直接相关 CPU 功能方法全部通过（0 失败、0 跳过）：`TestGeometryEMA` 全类 8 项、Geometry EMA padding isolation 1 项、Structure residual checkpoint 与层几何复用 2 项。真实 GC/CGC 双分支用实际输出构建独立逐样本/逐组 FP64 交叉公式，对照 A/B 输出、X、全参数和 CGC U 的一阶梯度；GC 混合及空样本、FP32/BF16、共享/独立权重、真实 GC chunk checkpoint，零深度全空/零 token 和非重入 checkpoint 均已覆盖。完整历史套件与新一轮严格旧权重加载对照未运行；构造参数键/形状未修改。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.397。原五样本 SQLite `rgformer_construction_fixture_v1`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、1 真实 AdamW 与 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-396 一致。CPU update 区间 0.826 s，不据单次运行声称加速。外部 spreadsheet runtime 启动警告不影响两个进程的成功退出。

**边界：** Geometry EMA 旧极端精确字、饱和尾部、专用高阶 AD 和复合反向修复按计划退役，不新增待验。当前 CUDA、tensorboard、plyfile 不可用；目标 Windows/CUDA BF16 下实际 GC/CGC 分支与组门正常值、梯度、checkpoint/显存/吞吐，连同真实工业学习、正式容量、生成/EOS、日志/PLY、部署和既有 R11 项目留待统一验收。没有打包临时训练输出、缓存或模型权重。本轮只完成 R47。

**下一轮：** R48 / EC-398 / v4.1.398，观测记忆融合与 contraction 退役。

## R46 实际施工结果

**生产变化：**

- `rgformer/convolution.py` 的 CGC 邻边权重恢复为 FP32 `softmax(bias - squared_distance, dim=-1)`，聚合使用 FP32 原生乘权消息求和。全 key 连续邻接、self/重复 token、每尺度独立 kernel/position/bias MLP、组间共享几何、等价分解偏置和 live U 梯度保持。去除 `_CenteredCGCLogits` 等 CGC 专用巨大共同偏移、极端方向和联合 contraction 修复；不引入 KNN、稀疏化、detach 或第二套后端。
- `ContinuousGeometryConvolution` 继续逐 query chunk、逐尺度构造消息；尺度门输入中的聚合消息复用为 scale view，原生 FP32 softmax 后按尺度求和，保留原输出投影和 dtype 边界。没有重建整张组×尺度×query×key×channel 工作区；不改变参数注册、state_dict 键/形状、配置或正式数学定义。
- `tests/geometry_convolution.py` 将退出契约的 CGC 极端补偿专项替换为普通公式和真实调用方功能测试：独立参考值、参数/输入/U 一阶梯度、多尺度、共享组、非连续输入、self/重合坐标、BF16 与分块 checkpoint。仍服务后续 Geometry EMA/Observation Memory 的共享补偿模块及其相关测试留待 R47/R48，不跨轮修改。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。15 项直接相关 CPU 功能方法最终全部通过（0 失败、0 跳过），涵盖 CGC 独立公式、普通梯度、BF16、真实 GC/CGC 与 Structure checkpoint。首次新增 BF16 一阶梯度检查将共享 source bias 的近零抵消分量按过严的逐元素 FP32 参考误差约束，出现最大绝对差约 0.0260；随后针对该 BF16 累积梯度使用有尺度依据的整体范数误差检查，其他普通梯度对照保留。未通过修改生产公式或重新引入补偿来迎合极端位级精确；最终复测通过。未运行完整历史套件。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.396。原五样本 SQLite `rgformer_construction_fixture_v1`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、1 真实 AdamW 与 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-395 一致。实际 CPU update 0.835 s，不据单次运行声称性能提升。外部 spreadsheet runtime warmup 警告未影响训练成功退出。

**边界：** 普通原生 FP32 舍入和 BF16 特征 affine 误差是当前契约，旧极端补偿不再是 CGC 待验。当前 CUDA、tensorboard、plyfile 不可用；目标 Windows/CUDA BF16 真实多尺度 CGC 值/梯度、正式容量显存与吞吐、真实工业学习、生成/EOS、日志/PLY、部署与既有 R11 待验仍留统一验收。不打包临时训练输出、缓存或权重；仅完成 R46。

**下一轮：** R47 / EC-397 / v4.1.397，Geometry EMA 组门控原生化。

## R45 实际施工结果

**生产变化：**

- `rgformer/neighborhood.py:ContinuousGeometry` 直接采用 FP32 `U_key-U_query` 和 `torch.linalg.vector_norm`，同一 query block 的 raw delta/d 只构造一次；每尺度用同一个 `relative=delta/r` 构造 5 维 eta 与 `relative.square().sum(-1)`，不再通过 eta 切片回算平方距离。零/重合距离使用原生零范数梯度，不添加距离 epsilon 或裁剪；EPS 仅用于规范 log 半径。极端距离位级补偿已在 R11 前序迁移退出，本轮不恢复它。`descriptor` 是内部几何辅助，现直接返回 `(eta, squared_distance)`。
- `_LayerContinuousGeometry` 一次构造同层 FP32 固定半径/对数标量 bank，复用到每个 query block，包括超过预算的流式路径；配置重复半径保持原顺序，不合并独立尺度 MLP。原 262144 FP32 元素（约 1 MiB 可见 eta/d² 数组）预算不变；这不是总激活显存上限。仍只缓存本层 live 坐标描述，不缓存学习结果；不同尺度/执行模式/非标准分块采用正确的流式回退。层结束释放缓存，下一层由更新后的 U 重新构造。
- `_PreparedContinuousGeometry` 及 `_LayerContinuousGeometry` 共用 canonical chunk 判断，`StructureLayer` checkpoint 分流与普通层共用预算规则，不再实例化仅用于判断预算的临时几何对象。小容量分段非重入 checkpoint 直接构建不可变 chunk tuple，避免先填 lazy cache 再清除，local/self 残差仍显式接收 live bank；大容量仍整层 streaming checkpoint，保持 RNG 和普通 U/参数反向。
- `ContinuousGeometryConvolution` 保留全 key、每尺度独立 kernel/position/bias MLP、共享一次源投影和每尺度点 bank，所有 query chunk 复用同一 key feature view，几何不按 G 复制。原 CGC Softmax、学习偏置及消息/尺度融合的旧补偿仍由 R46 统一处理；正式 DESIGN/DATA_SPEC、state_dict 键/形状、配置、CLI、训练目标与层序均未修改。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。12 项直接相关 CPU 功能方法全部通过（8.953 s，0 失败、0 跳过）。包括 BF16 下原生 FP32 5 维 eta 和平方距离独立公式，重合点普通 U 梯度，重复尺度及两组两样本 CGC 与独立 FP64 全对公式的输出/输入/原参数梯度，1/2/3/5 query chunk，参考更新，真实多层 Structure 与共享/独立 EMA，分段/整层 checkpoint、冻结参数、空观测、缓存预算和 RNG。未执行完整历史套件及 CUDA 条件分支，未提前清理或执行 R46 的极端 CGC 权重方向专项。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.395。原五样本 SQLite `rgformer_construction_fixture_v1`，独立抽样 seed `3147289516606765188`；依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 真实 AdamW 与 1 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-394 记录一致。实际 CPU update 区间 0.856 s，不据此推断性能变化。解释器外部 spreadsheet runtime warmup 警告未影响两个进程最终成功退出。

**边界：** 当前 CUDA 不可用，`tensorboard` / `plyfile` 缺失。目标 Windows/CUDA BF16 下连续几何普通梯度、实际正式容量及几何复用/分块显存与吞吐尚未实测；生成跳过，不宣称工业学习、EOS 或模型收敛。R11 既有待验及真实工业数据、日志/PLY、部署保持开放。训练临时输出、权重及日志不打包。仅完成 R45；旧 CGC Softmax/消息归约与尺度门保留给 R46。

**下一轮：** R46 / EC-396 / v4.1.396，CGC Softmax、消息聚合及尺度门。

## R44 实际施工结果

**生产变化：**

- `rgformer/convolution.py:GeometryConvolution._aggregate_chunk` 使用原生 FP32 `masked_softmax` 与 `_weighted_message_sum` 完成尺度消息融合及可选未加权均值融合。两者共用同一组尺度门权重；使用 gate 输入末尾的只读 `[B,G,Q,S,d]` view 复用消息数据，避免额外一次 scale message stack。保留 FP32 中心特征、独立每尺度 kernel/position/weight MLP、共享一次源点 Wv 和每尺度一次 live 点 bank、全邻域前缀及 anchor chunk 内最终投影。GC 不再进入旧 softmax contraction 的极端方向/微小量恢复；CGC 的旧入口保留至 R46。
- `GeometryConvolution` 直接用静态有效数确定尺度 mask 与可选均值分母，不再在每层/组的每个 anchor chunk 对完整邻居 mask 重复 sum/any。尺度门与共享统计 MLP 使用同一个全空条件；MLP 已负责输入、隐藏及最终 affine 的 mask，删除重复统计输出 mask。全空尺度时融合消息、统计、可选均值为零，实际有效锚点仍输出 W_o[v_i,0,0]（可选均值为额外零项）及 bias；只有 padding 锚点的最终输出清零。有效零权重不等于空尺度。
- `rgformer/neighborhood.py:PreparedNeighborhood` 为轻量有序尺度选择，去掉按完整尺度列表缓存 wrapper 的 `_prepared`。单尺度记录按 `(K,radius_factor,use_eigenvalues)` 复用，新增 `[B,M_dst,1]` 的整数有效数（每锚点每尺度 8 字节），由统计阶段的同一次 mask count 生成，既保留精确计数也减少学习层重复归约。保留全样本半径、配置 K 的密度分母、12/15 维统计、重复尺度顺序、同集合/跨集合最大 K 及原有静态有界缓存预算；描述缓存键简化为固定尺度配置与锚点块，不再区分其他尺度的最大 K，通过同一 canonical scale 对象确认所有权。不同半径/统计配置/块或外部传入记录不错误复用，live geometry 仍不缓存可微描述；不缓存任何学习结果。
- 正式 DESIGN/DATA_SPEC、网络、参数归属及 state_dict 键/形状、配置、训练/推理接口均未改变。保留普通 FP32 舍入而非位级精确补偿；两个共享 GC/CGC 旧尺度极端测试仅保留 CGC 分支供 R46，原 GC 未加权均值极端抵消用例改为普通带符号消息及真实梯度；新增独立公式的实际 GC 多尺度用例，验证部分有效尺度、真实中心非零的全空邻域、padding、重复 K、可选均值开/关及分组、统计和全部学习参数梯度。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。29 项直接相关 CPU 功能方法最终全部通过（7.548 s，0 失败、0 跳过）。包括全 TestNeighborhood、独立 FP64 GC 公式和原参数一阶梯度、FP32/BF16、同集合/跨集合、部分/全空尺度、重复 K 与独立参数、单邻居/重复点、零权重、NaN padding、实际多尺度分块 checkpoint、训练模式 dropout/RNG 及真实 Encoder 多层静态描述复用。首次新增用例对独立 Linear 的不同 batch 形状错误要求逐位相等，最大普通舍入差约 2.98e-8；已调整至普通 FP32 容差，未改变生产公式，最终全部通过。未执行完整历史套件和条件 CUDA 分支，未重新执行留待 R46 的旧 CGC 极端专项。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0、`status=completed`、版本 4.1.394。原五样本 SQLite `rgformer_construction_fixture_v1`，独立抽样 seed `3147289516606765188`；依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 真实 AdamW 与 1 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-393 记录一致。实际 CPU update 区间 0.785 s，不据此声称性能提升。解释器外部 spreadsheet runtime warmup 警告未影响测试与训练最终成功退出。

**边界：** 本轮新增整数有效数与缩减静态缓存键是资源取舍；真实工业资源收益及 CUDA/BF16 峰值显存、吞吐仍需实测。普通 FP32 乘积/求和和原生一阶梯度为本轮契约，旧 GC 尺度融合次正规、强抵消及专用 JVP 不再恢复，不列为待验。当前 CUDA 不可用、`tensorboard`/`plyfile` 缺失；实际目标 Windows/CUDA BF16、正式容量、工业学习、自主 EOS、日志/PLY、部署和 R11 既有待验保持开放。本次生成跳过，不宣称模型收敛。训练临时输出、模型权重不打包。

**下一轮：** R45 / EC-395 / v4.1.395，CGC 连续几何构造。仅完成 R44，不提前施工 R45。

## R43 实际施工结果

**生产变化：**

- `rgformer/convolution.py:_normalize_gc_weights` 在禁用 autocast 的 FP32 中对权重先执行 `masked_fill(~valid, 0)`，使用 `EPS + safe.sum(-1, keepdim=True)` 作为分母，原生除法后再次 mask。输入 mask 隔离无效 NaN/Inf 和实际权重贡献，输出 mask 隔离无效位置的上游梯度；实际有效位置非有限值不被伪装为有限值。有效零权重仍有普通可微权重导数，完全空邻域分母为 EPS、输出及无效梯度为零。
- `GeometryConvolution._aggregate_chunk` 沿用 `Neighborhood.iter_message_geometry` 已有的原生 FP32 `radial=exp(-0.5*(d/r)^2)`，r 为既定带 EPS 下限的局部 RMS；按组计算 `radial×sigmoid(logit)`，由统一归一化入口屏蔽无效边。保留先归一化再与已 mask 的消息相乘并沿邻居轴求和（数学等价于 `Σ(wm)/(EPS+Σw)`，避免先形成未归一化分子），直接使用已原生化的 `_weighted_message_sum`，不另设后端、不构造逐边 C×C 权重。有效尺度的全部权重为零不等同于没有邻居；可选 unweighted mean、中心特征、统计、门控、输出投影仍按原定义。半径/尺度统计与静态描述缓存未修改。
- 删除 `_GCWeightNormalization`、`_RepairedGCWeightVJP`、`_repair_gc_weight_vjp`、`_repair_gc_weight_jvp`、`_gc_weight_direction`、`_gc_exact_quotient`、`_gc_epsilon_words`、`_gc_distinct_stored_upstream` 等 GC 专用位级补偿/AD 路径；移除 `_fp32_words.py` 已无消费者的 `_round_fp32_radix_divide_square`。CGC 与其他模块仍有消费者的辅助继续保留。原网络、参数归属、state_dict 键/形状、正式配置、R42 消息核、真实分块/静态缓存/checkpoint、训练与部署接口均保持；R44 多尺度融合和 R45–R46 CGC 独立路径不提前施工。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。14 项直接相关 CPU 功能方法通过（1.580 s，0 失败、0 跳过）。用独立 FP64 原始公式对照普通权重及一阶梯度，覆盖真实重复点不同特征、单邻居、全空邻域、有效零权重、EPS 明显影响的小质量、混合/全空 mask、无效 NaN/Inf、实际有效非有限值可见、共享组广播、FP32/BF16、真实分块及 checkpoint、原始参数梯度、可选无权均值/中心输出、跨集合和未修改 CGC 正常公式。6 项旧 GC-only 极端功能方法和 15 项旧 GC-only 整数商/方向/精确梯度方法由 4 项普通功能方法取代；退役一项旧极端范围归约测试，4 项共享 GC/CGC 极端测试仅保留 CGC 分支留 R46。R44 的尺度融合相关历史测试未修改。未运行完整历史套件或条件 CUDA 分支。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`。首次执行发现清理导入时误删 `_bottleneck` 默认比例分支所需的 `math`；已恢复导入并使用独立目录重新运行，退出码 0、`status=completed`、版本 4.1.393。原五样本 SQLite `rgformer_construction_fixture_v1`，独立抽样 seed `3147289516606765188`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、1 AdamW 与 1 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-392 记录一致。实际 CPU update 区间 0.772 s，不据单次诊断声称性能提升。解释器外部 spreadsheet runtime warmup 警告不影响实际成功退出。

**边界：** 普通 FP32 除法/乘积/求和及其原生一阶梯度为本轮契约；高精度 EPS 微小尾部、强抵消、极端范围、次正规及特殊 VJP/JVP 不再恢复，不列为待验项。当前 CUDA 不可用、`tensorboard`/`plyfile` 未安装，实际目标 Windows/CUDA BF16、工业学习、自主 EOS、正式容量资源、日志/PLY、部署与 R11 既有待验继续开放。生成跳过，未宣称模型收敛。训练临时输出与权重不入包。

**下一轮：** R44 / EC-394 / v4.1.394，GC 多尺度、统计及输出融合。仅完成 R43，不提前施工 R44。

## R42 实际施工结果

**生产变化：**

- `rgformer/convolution.py:_ScaleMessages.message` 在特征 autocast 下保留原独立 kernel/position MLP；在 `fp32` 内将 kernel 输出转 FP32 后原生 tanh、端点特征转 FP32 后相减，再执行 `torch.addcmul(position.float()[:, None], kernel, difference)`，即 DESIGN §3.2/§3.5 的逐通道 `tanh(kernel)×(v_j−v_i)+position`。使用原生 fused multiply-add 避免另外分配稠密逐边乘积，不引入逐边 C×C 权重；空间 MLP 不带组维，共享组由广播和原生梯度归约实现。
- GC 保留 descriptor 的输入及隐藏/末层 mask，真实无效差分在乘积前清零；新鲜 message 和 weight 结果仍在归约前 mask，避免 padding、半径拒绝边和安全索引污染真实邻边或参数梯度。保留 `_mask_owned_edges` 对连续自有算术结果的原地 mask 与非连续 fallback，不修改缓存描述或反向保存的输入。CGC 保留完整 all-pairs 与 live U 路径。
- 删除 `_may_have_wide_message_difference`、`_WIDE_MESSAGE_REPAIR_ITEMS`、`_edge_message`、`_SelectedDifferenceProduct`、`_SelectedEdgeMessage`、`_selected_message_tangent` 和仅此使用的 `_exact_six_product_sum` 导入。GC/CGC 不再扫描点 bank 极端幅度，不为普通边构造异常通道候选、索引/修复工作区或特殊方向；`_aggregate_chunk` 及其 checkpoint 参数不再携带 repair 标志。R41 的每尺度 live 源点投影、真实查询分块、共享/独立尺度参数、Dropout、原 state_dict 键/形状与正式配置保持；GC 归一化、CGC logit/contraction 与尺度融合留原定后续轮次。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。14 项直接相关 CPU 功能方法通过（2.049 s，0 失败、0 跳过）。用独立普通非融合表达式对照共用 message，覆盖组广播、GC 混合/全空 mask、CGC all-pairs、空/非空隐藏层、FP32/BF16 MLP 输出与 FP32 message、端点/几何/两支 MLP 全部参数的普通一阶梯度；无效 NaN/Inf 坐标/特征不污染真实梯度，实际有效非有限差分不伪装为有限值。实际 GC/CGC 直接公式、多尺度/跨集合、空邻域、非连续 owned mask、真实 checkpoint/冻结与 dropout、CPU BF16 和点级动态投影复用通过。8 项旧消息端点精确抵消/极端范围/专用 AD 方法由 2 项直接普通消息方法取代；后续归一化、logit/contraction 专项保留给其计划轮次。未执行完整历史测试或条件 CUDA 分支。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.392；原五样本 SQLite `rgformer_construction_fixture_v1`，独立抽样 seed `3147289516606765188`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 AdamW 与 1 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-391 记录一致。实际 CPU update 区间 0.887 s；不据单次 smoke 宣称提速。解释器外部 spreadsheet runtime warmup 警告未影响成功退出。

**边界：** 允许原生 FP32 差分舍入和普通 addcmul 舍入；旧精确差积、极端上界/低位、专用混合高阶 AD 按计划退役，不是待验契约。未提前重构 R43 权重归一化、R44 多尺度/统计融合或 R45–R46 连续几何/CGC softmax。当前 CUDA 不可用，`tensorboard` 与 `plyfile` 缺失；生成跳过、真实工业数据学习、自主 EOS、正式容量资源、日志/PLY、部署及 R11 既有待验继续开放。临时训练产物及权重不入包。

**下一轮：** R43 / EC-393 / v4.1.393，GC 距离权重与归一化。仅完成 R42，不提前施工 R43。

## R41 实际施工结果

**生产变化：**

- `rgformer/convolution.py:DynamicEdgeMLP` 按 DESIGN §3.2、§3.5 直接执行 `(W1-W2)v_i + W2v_j + W3eta + b`；保留原第一层权重的三个视图，权重差在禁用 autocast 的 FP32 中构造并保留梯度。三个无 bias Linear 沿用特征 autocast，三个投影转 FP32 后依序相加，最后只加一次原 bias。
- 删除 `_EdgeAffineForward`、`_sum_edge_affine`、`_EDGE_AFFINE_REPAIR_ITEMS`、`_EDGE_AFFINE_UPPER_BOUND` 及该路径的幅度/有限性候选扫描、`nonzero`、精确恢复和自定义 AD。普通加法的 VJP 由 PyTorch 原生实现。独立 CGC 中心化 logit 仍消费 `_exact_four_term_sum`，本轮保留该辅助及导入，按后续计划迁移，不误删其他后端。
- GC/CGC 原调用方继续每个尺度一次建立两份 live 源点投影，GC 按真实索引 gather，CGC 广播 all-pairs bank；几何项仅在 query chunk 内投影，保持共享组和原 checkpoint 输入，不回退到逐边拼接 `[v_i,v_j-v_i,eta]`。GC 原预清零 descriptor、`MLP.after_first` 在隐藏激活及后续 affine 前掩码、最终无效 logit 为零的行为不变。隐藏列表为空时直接返回 FP32 分解和，不执行激活/Dropout。原有参数键、参数数量、配置、训练/生成接口、正式规范均未改变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。9 项直接相关测试通过（1.404 s，0 失败、0 跳过）；独立普通 FP32 concat 公式覆盖分组 GC/CGC、非空及空隐藏层、全部/部分无效行、特征/几何/全部 MLP 参数一阶梯度。CPU BF16 对照覆盖三次 BF16 无 bias 投影、FP32 和加一次 bias、后续特征 dtype 与普通梯度误差。实际多尺度 GC/CGC 分块、GC checkpoint 重放、真实学习权重及无效边梯度用例通过。6 项旧动态仿射位级/上界/强抵消/专用 forward AD 测试由 3 项普通功能方法取代；不要求逐位恢复，不运行完整历史套件或 CUDA 条件分支。

**实际训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.391；原五样本 SQLite `rgformer_construction_fixture_v1`，独立抽样 seed `3147289516606765188`，依次 sample_004（64 有效点/1 板）、sample_005（3 有效点/2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 AdamW 与 1 Weight EMA update。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-390 记录一致。实际 CPU update 区间 0.964 s；不据此声称提速。外部 spreadsheet runtime warmup 警告未影响成功退出。

**边界：** 未提前迁移 R42 消息核、R43 归一化、CGC logits/contraction；动态仿射采用普通 FP32 舍入，旧强抵消、极端指数及专用高阶 AD 不是待验契约。当前 CUDA 不可用，实际 CUDA BF16、工业容量资源/学习、正式生成、日志/PLY、部署和既有 R11 待验继续开放。生成在本诊断跳过，不声称 EOS 或收敛。临时训练产物不入包。

**下一轮：** R42 / EC-392 / v4.1.392，GC 消息核与位置消息。

## R40 实际施工结果

**生产变化：**

- `rgformer/neighborhood.py:_scale_statistics` 使用原生 FP32 mask、`vector_norm(d / sqrt(n))` 与 EPS 下限计算 RMS（先除有效数平方根，避免直接累加未归一化距离平方）；归一化相对坐标取有效均值，中心化后按有效数计算总体协方差。三个对角矩和 xy/xz/yz 逐项乘积归约，不构造逐边 3×3 外积、不受 feature matmul precision 影响。trace 为三对角矩之和，可选 `eigvalsh` 复用同一六矩组成的对称矩阵。保留 12/15 维、配置 K 密度分母、非空单邻居/零距离、空邻域统计零与局部 RMS=EPS；无效及半径拒绝边在除法和中心化前后正确清零。
- 删除 `_COVARIANCE_REPAIR_EDGES`、`_covariance_product_words`、`_work_mean_with_cancellation_repair`、`_cross_covariances` 和仅供该路径使用的字运算导入；删除 `frexp/ldexp` 二进制单位、抵消检测、候选重排、双字交叉矩与残差二次中心化。原生普通 FP32 舍入是本轮明确取舍，不再恢复单 ulp 薄轴或近抵消精确残差。没有改变其他模块仍使用的私有辅助。
- 原有 `Neighborhood.prepare` 已符合 DESIGN §3.2，保留全部有效锚点的 midpoint 中位数×radius_factor、少邻居取最远有效距离、完全空样本半径零、`<=` 筛选、非有限半径拒绝、全样本半径先于 message chunk 的语义，以及静态同集合/跨集合最大 K 前缀与匹配尺度复用。`observation_descriptor` 已是直接 FP32 `[delta/r,d/r,log(r+EPS)]`，保留其有实际内存价值的静态最终缓冲写入、live 直接公式及无效边预清零；未提前重构 R44 的缓存所有权或 R41 的动态权重 MLP。保持网络、state_dict 键/形状、正式配置、CLI、损失、DESIGN/DATA_SPEC 不变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。21 项直接相关 CPU 用例通过（3.486 s，0 失败、0 跳过）：全 `TestNeighborhood`、真实 GC 直接公式/描述 checkpoint 重放/全空 padding/CPU BF16、原 SQLite 五样本 loader、精确预算与独立 RNG、真实诊断与普通更新一致性。七项旧均值/协方差精确抵消、二进制单位及单 ulp 薄轴专项按计划退役，替换为独立 FP64 总体协方差参考及普通一阶梯度、混合/空 mask、单邻居、重复点与正常薄轴；保留 512 邻居的真实 stats MLP 参数梯度、不同 matmul precision 及大有限 RMS/半径拒绝用例。未运行完整历史套件和条件 CUDA 分支。

**计划内真实多样本训练：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.390。来自原五样本 SQLite `rgformer_construction_fixture_v1`，独立抽样种子 `3147289516606765188`；顺序为 index 3/sample_004（64/64 有效点、1 板）与 index 4/sample_005（3/64 有效点、2 板），2 draw、2 micro-batch、2 backward、5 个 N+1 decode step、1 AdamW 与 1 Weight EMA update（`ema_updated=true`）。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-389 记录一致。原数据顺序/mask、变长 N 和独立 RNG 由相关实际 loader/训练诊断用例共同覆盖。外部 spreadsheet warmup 警告未影响实际成功退出。

**边界：** 只完成原人工数据库的真实训练更新，生成跳过，不能宣称工业数据学习或收敛；不要求精确抵消或单 ulp 级统计位一致。保留 CUDA/Windows BF16、正式容量、工业数据、日志/PLY、部署及 R11 既有待验，未测实际工业峰值显存与吞吐。CUDA、tensorboard、plyfile 当前不可用。训练临时产物及权重不入包。

**下一轮：** R41 / EC-391 / v4.1.391，动态权重 MLP 等价分解；只完成 R40，不提前施工 R41。

## R39 实际施工结果

**生产变化：**

- `rgformer/neighborhood.py` 用 `_query_knn_chunk` 统一 GC 邻域与 Observation 跨级插值的静态 FP32 查询、真实源/目标 mask、非有限实际 pair 检查、原生升序 `topk`、实际有效性以及安全零索引/零距离。默认 direct 直接执行 `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")`，不做坐标指数范围预扫描、不建近并列分组、不执行第二次 topk、不做位级排序。各 query chunk 仅保留自己的距离矩阵，错误标志跨块汇总；少于 K 个有效点时 mask 缺失项，按 `min(K,M_src)` 保存最大 K 并由尺度共享前缀。并列任取，重复坐标仍是独立源记录；不强求跨硬件/分块的并列身份一致。
- 可选 `mm` 与实际选择矩阵乘法的 `auto` 块，保留普通近重合消差保护：按既有坐标幅度带（highest 为 .01，其他 matmul precision 为 .25）选取可能消差的有效 pair 以及非有限结果，用原始坐标差的原生 FP32 `vector_norm` 重新计算后再做唯一一次 `topk`。候选坐标工作按 65536 pair slots 分块，不为密集重复点另建整个 int64 候选 bank，也不构建 `[B,Q,M,3]` 密集差值，不改变全局 matmul precision。该保护不是精确误差界、近并列排序或极端范围恢复；默认 direct 完全不进入此路径。
- 删除 `_knn_order_*`、`_knn_topk` 旧多次筛选/两字距离精确重排、`refined_distance_mask` 和 `geometry.py` 无剩余消费者的 `spatial_squared_distance_key` / `spatial_distance_from_key`。GC `raw_edges` 按最终真实索引计算带 mask 的相对向量及原生 FP32 范数，保持 live 坐标普通梯度。样本级 Kth 半径仍使用最终查询距离；现有 RMS/总体统计、静态消息缓存及其内部补偿留给 R40 等原定轮次。
- `rgformer/memory.py:prepare_interpolation` 共用 KNN 入口，根据最终选中源坐标重新计算距离；零距离候选等权且排除正距离项，正常正距离沿用等价的 `min(d)/d` 逆距离归一化，不新增 epsilon。缺失源级/目标 padding 不贡献特征；同源级真实索引直取、跨级计划共享、可微特征聚合及其参数保持。CGC、正式配置、CLI、权重 schema、DESIGN/DATA_SPEC、网络结构和损失不变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。最终 20 项直接相关 CPU 功能方法通过（3.086 s，0 失败、0 跳过），包括 direct 与原生 topk 对照（普通正距离舍入并列及 cutoff）、重复记录身份、最大 K 前缀、少邻居、空源和 NaN padding、跨集合相对向量/距离、三模式正常近重合、auto 按 query 长度切换及尾块、非有限实际 pair 在 K 之外的拒绝、样本级半径和真实 GC 前后向/描述重放，以及 Observation 零/逆距离、真实选中特征梯度、同源身份、Encoder/checkpoint 计划共享。首次新增用例的独立 gather 参考存在未定义名称，改为直接 batch 索引后复跑全部通过；不修改生产代码来迁就测试。六项旧精确排序/恢复专项改为四项正常功能用例，退役的精确近并列契约不列入待验。条件 CUDA 分支未执行，未运行完整历史套件。

**实际训练联调：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.389。实际 sample_004（64 有效点、1 板）和 sample_005（3 有效点、2 板），2 次 draw、2 次 micro-batch、2 次 backward、1 次真实 AdamW/Weight EMA update，`ema_updated=true`。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-388 一致。外部 spreadsheet warmup 警告未影响测试/训练成功退出。生成跳过，不新增学习或自主 EOS 结论。

**边界：** 允许普通 FP32 距离舍入及原生 topk 并列任取；直接核平方和的极端下溢/溢出不再恢复，非有限实际距离仍拒绝。可选 MM/auto 的幅度带仅保护普通消差，不保证任意 backend 或极端输入的精确排序。其候选块可能产生多次设备同步；未测真实 CUDA/工业规模吞吐与峰值显存，不宣称性能提升。当前无 CUDA、tensorboard、plyfile；目标 Windows/CUDA BF16、正式容量、真实工业学习、自主 EOS、供数、日志/PLY、部署和 R11 既有待验统一保留。未将训练临时产物或权重打包。

**下一轮：** R40 / EC-390 / v4.1.390，局部半径、RMS 与总体统计原生化及计划规定的真实多样本训练联调；不提前施工 R40。

## R38 实际施工结果

**生产变化：**

- `rgformer/data.py:SnapshotIndex` 的首次打开与重新打开收敛到 `_open_connection`；首次读取元数据的实际只读 SQLite connection 直接保留给当前进程的主键查询，避免启动后首次 lookup 再打开、再解析同一 metadata。绝对路径仅在入口 resolve，保留 `as_uri()+?mode=ro`、相对记录路径以 SQLite 所在目录为基准、绝对记录路径直接使用。新连接只在成功读到合法 metadata、并与已有不可变快照一致时发布；关闭、跨阶段重新打开、spawn 反序列化、fork 进程归属及失败清理保留。未引入全表 SELECT/COUNT、文件遍历、主动监控或 ID 全库校验。`SampleRecord` 字段及只读主键 SQL 不变。
- `rgformer/evaluation.py:_evaluation_batches` 使用 `index.new_reader()`：通过现有连接无关的序列化状态建立共享不可变 metadata 的独立 reader，初始没有连接；实际读取进程首次打开自己的连接时核对原快照，不在评价启动额外创建一次父进程 metadata 连接。原训练 reader/iterator 不被关闭或消耗 RNG。`fixed_evaluation_source` 保留一次按所选 K 个主键查询身份、不解释路径的既有建立/复用逻辑，实际读取仍确认所选 ID；不预读未选记录，不以坏路径或文件重抽。索引身份无法确认仍中止整体评价，已知身份的可恢复读取失败占原槽位。
- 训练/评价仅经 `_SampleDataset` 共用容量、网格、独立 input seed、XYZ 采样及关闭逻辑；保留无缓存 `_sample_scan` 适配与共享 `_sample_xyz`。只有 `PlateDataset` 建立原 R37 两个独立 LRU，`EvaluationDataset` 不再创建无用训练缓存，直接读原始 FP64 参考、无缓存采样；不改变缓存准入限额、独立张量或 FP32 训练目标。实际已知 ID 的非法 SQL 路径现在包含 `sample_index` 与 `sample_id`；训练普通读取错误直接抛出，资源/非预期异常保留原类型与 traceback，并附 draw 身份，不作错误补抽或隐藏。评价资源/数值分类、已读 reference_count 与输入失败语义不变。
- `_loader_options` 只在 `num_workers>0` 设置 worker init、prefetch、persistent workers；单进程保留独立 CPU loader generator，PyTorch 原生默认禁用 worker 选项。训练 `RandomBatchSampler` 已符合规范，保留单独 CPU Generator、逐批 `torch.randint` 均匀有放回、精确 U×A 批 / U×A×B draw、原 seed tag 及 list collate；评价顺序固定、batch_size=1。阶段 worker 生命周期和训练/评价 RNG 隔离保持，未改变正式配置、CLI、schema、网络或数学。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`TestSnapshot`、`TestSampling.test_seed_and_sampler_exact`、实际跨阶段快照拒绝及三项固定评价/一项 checkpoint 关闭失败用例，共 24 个不同方法最终通过。五样本真实 SQLite 18 次 draw（3 updates×2 accum×3 batch）与独立 sampler 一致，变长板件、mask、顺序、评价固定身份和全局 RNG 不变；首次主键查询无重复 metadata，独立 reader 自己仅解析一次，父连接不受影响。覆盖中文/空格路径、10^10 声明记录的按需读取、坏路径身份、旧快照重新打开/真实 Linux spawn 拒绝、真实大文件缓存 spawn、原始 FP64 评价与失败不补抽。初次两个相关用例发现无缓存 `_sample_scan` 适配被移除，已恢复到共享基类；两项实际复跑通过，最终无未解决相关失败。未运行完整历史套件。

**实际训练联调：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.388。原 sample_004（64 有效点、1 板）及 sample_005（3 有效点、2 板），2 次 draw、2 次 micro-batch、2 次 backward、1 次真实 AdamW/Weight EMA update，`ema_updated=true`。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-387 一致。生成跳过，未新增学习或自主 EOS 结论。外部 spreadsheet warmup 警告不影响实际成功退出。

**边界：** 连接首次复用和评价 reader 按需打开依赖 DATA_SPEC 不可变快照契约，不承诺检测任意运行中修改；每个实际新连接仍校验 metadata、每个固定评价槽位仍校验所选 ID。Linux spawn 已实测，不能替代 Windows 真机。当前无 CUDA、tensorboard、plyfile；真实工业供数/worker RSS/吞吐、正式容量、学习、自主 EOS、日志/PLY、部署及 R11 既有待验继续统一验收。未测新的工业性能，不增加单独工程验证轮。训练临时产物与权重不打包。

**下一轮：** R39 / EC-389 / v4.1.389，KNN 原生查询及 Observation 插值共用调用方迁移；本轮不提前施工 R39。

## R37 实际施工结果

**生产变化：**

- `rgformer/data.py:_TrainingTensorCache.load` 统一扫描与参考的进程归属、实际打开文件、轻量签名、LRU 命中/失效/准入和读取失败处理。签名仍是已打开文件的 dev/ino/size/mtime_ns/ctime_ns；命中也打开文件，普通变化、缺失及实际读错不被旧缓存掩盖；未命中完整读取前后比较签名，文件关闭后才准入。扫描在关闭文件后采样，仅缓存固定容量 points/mask（不缓存原始 XYZ 或采样索引）；参考仅缓存完整验证后的 FP32 四字段。评价仍走原始读取与 FP64 参考。超预算按正常路径读取，不额外执行缓存签名检查（扫描可提前知道采样结果字节数），不限制数据容量或改变样本失败处理。仍按原 1 MiB/64 KiB 文件准入门槛、扫描 8 MiB/参考 4 MiB、分别最多 64 项的独立 LRU，命中及插入使用独立 clone；字节限额指缓存张量 payload，不是整个 worker RSS。
- 缓存对象本身通过 `__reduce__` 在 spawn 反序列化时建立空缓存，不由 Dataset 逐个枚举丢弃；fork 后第一次 load 清空继承缓存。SQLite 行查询、每进程连接、阶段 Dataset/loader 生命周期、样本身份错误和相对路径不变；不引入主动监听、哈希或快照修复，不提前施工 R38。
- 大 CPU 稀疏网格边界选择把原 concat/unique/inverse、resolved 和逐请求 block 数组改为直接合并已排序的 start/successor 两个请求流。按所需块定位边界并直接写最终 first/lengths，保留独立随机人口、已选完整 run、零边界/终端边界、跨无变化块及高容量 offset bank。大扫描代表点仅保留多点 run 索引、前缀和最终输出；按块写入赢家，仅携带跨块单个 run 的最小距离标量，跨块并列仍取稳定最早记录。删除多层全选中 run 的 start/size/best_distance/best_position 数组（原生排序与随机 permutation 工作区仍存在），不改距离公式、FP64 有限回退、padding、RNG 或模型数学。
- 扩展实际 spawn 测试使用 270019 行三格 TXT、4096 板件 JSON，核对无缓存读与缓存读、独立返回、真实子进程重复读取；添加 285086 点不均匀长短 run 的稀疏完整格选择案例，保持既有容量、签名、预算、评价和稳定 tie 测试。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`tests.foundation_data.TestSampling` 17 项、`TestSnapshot` 6 项直接相关用例共 23 项（7.761 s，0 失败、0 跳过），包括真实大文件、实际 Linux spawn DataLoader、稳定跨块并列、稀疏/密集容量、LRU 复用、字节/条目预算、超预算正常读取、序列化/进程隔离、签名变化、读取失败、无缓存 FP64 评价。条件 CUDA 路径未执行。未运行完整历史套件。

**实际训练联调：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.387。原 sample_004（64 有效点、1 板）和 sample_005（3 有效点、2 板），2 次 draw、2 次 micro-batch、2 次 backward、1 次真实 AdamW/Weight EMA update，`ema_updated=true`。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-386 一致。解释器外部 spreadsheet warmup 警告不影响测试/训练退出码；生成跳过，不新增学习/EOS 结论。

**边界：** 继续以不可变快照为契约，签名不保证检测任意同签名原地修改；原始缓存限额只约束缓存 tensor payload，不含 DataLoader 队列、解析、排序、返回副本或 Python 对象开销。稀疏边界双流和跨块标量是本轮资源实现取舍；未测实际工业峰值 RSS、速度和缓存命中率，不宣称性能提升。Linux spawn 实测不等同目标 Windows worker；当前无 CUDA、tensorboard、plyfile。真实工业学习、自主变长 EOS、正式容量、真实 event/PLY、部署及 R11 已有事项继续统一待验。临时训练产物与权重不打包。正式 DESIGN/DATA_SPEC、默认配置、网络、loss、CLI、权重 schema 均保持。

**下一轮：** R38 / EC-388 / v4.1.388，按计划整理 SQLite、Dataset 与 DataLoader。

## R36 实际施工结果

**生产变化：**

- `rgformer/data.py` 将 `spatial_sample` 和 `sample_batched` 收敛至 `_sample_into`。无 mask 输入直接使用源记录，不再构造全 true mask、完整 nonzero 索引和额外 XYZ gather；有 mask 时保留有效记录的真实源索引。有效点数不超过容量时全保留，不计算代表点、不构造 Generator；空源或全空 mask 返回全零结果。过容量时仅建立一个输入设备的独立 Generator，选择完整网格 run 后计算代表点；占用格数小于容量才补点，相等不抽样。现有 SHA256 `derive_seed`、固定位置 tag、训练/评价/推理/层级调用接口均保持。
- 大 CPU 输入统一在 `_cpu_sorted_run_selection` 分块发现边界。稀疏输出只暂留 capacity 个边界和每块计数，超容量时定位所选完整 run；高输出容量（capacity > n//4）保留单 offset bank，避免高容量回放的 O(capacity) 额外请求工作区。单点格直接确定代表位置，多点格沿用 R35 有界距离归约及跨块稳定并列。小 CPU/GPU 使用原生 run 分组与同一代表点数学；不引入额外网格编码、排序后端、全量 GPU 拷贝或坐标范围限制。
- `_random_fill` 在 CPU/GPU 共用稳定 complement ordinal 映射（`searchsorted`），无需完整剩余索引 bank；仍按原人口执行相应设备 `randperm` 无放回抽取，其 permutation 自身仍为 O(人口数)。补点后按稳定位置排序，无补点时代表点已按 run 顺序排列。批量结果只预分配一次最终 FP32 points、bool mask 和 long indices，直接逐行写入，不再堆叠各样本的完整输出。padding points/indices 为 0、mask 为 false；重合记录独立，真实索引可安全 gather。模型、损失、配置、CLI、权重 schema 和正式规范不变。
- 迁移旧 CPU 专属补点测试，并添加实际大扫描单点格、非单点格高容量和混合 batch 独立预期测试。保留原稳定 tie、真实 Dataset/推理与双记忆锚点用例。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`tests.foundation_data.TestSampling` 16 项及 `tests.dual_memory.TestObservationMemory.test_sampling_real_anchors_and_empty_source` 1 项，共 17 项（最终 0.526 s，0 失败、0 跳过）。覆盖容量、空源/混合 mask、批量同位置种子、重排、真实源索引、零 padding、补点人口和独立 RNG；294912 点/32768 格低容量、262171 点跨块长 run、262163 点独占格及 262178 点两记录/格高容量。新增高容量补点用例初始预期错误地按反向源索引排列格内两点，修正为正式 XYZ 顺序后全部通过，未改变生产语义以迁就测试。CUDA 条件分支未执行。

**实际训练联调：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，退出码 0，`status=completed`，版本 4.1.386。原 sample_004（64 有效点、1 板）和 sample_005（3 有效点、2 板），2 次 draw、2 次 micro-batch、2 次 backward、1 次真实 AdamW/Weight EMA update，`ema_updated=true`。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-385 一致。外部 spreadsheet warmup 警告未影响测试/训练退出码。生成跳过，不新增学习/EOS 结论。

**边界：** CUDA、tensorboard、plyfile 不可用；完整历史套件、新工业 RSS/吞吐测量及正式容量未运行。高容量单 offset bank、稀疏边界定位、GPU 共用 `searchsorted` 补点及预分配 batch 输出为本轮资源取舍；不声称速度提升，随目标 Windows/CUDA BF16、真实工业长扫描和正式容量统一实测。原随机人口和设备独立 RNG 不变，不要求跨设备逐位一致。真实学习、自主变长 EOS、event/PLY、部署及 R11 既有待验继续开放。训练临时产物和权重不打包。

**下一轮：** R37 / EC-387 / v4.1.387，大文件资源与有界数据缓存；整理 `_TrainingTensorCache`、文件签名与训练扫描/参考缓存，不提前施工 R37。

## R35 实际施工结果

**生产变化：**

- `rgformer/data.py` 的 `_sampling_grid` 采用 FP32 `floor(x*(resolution/2))` 普通网格键，键为整数值而非必须能转换为 signed int64 的编码。分块构造大型 CPU 网格，移除 int64 范围拒绝及复合网格 rank/浮点字编码。仅在有限输入使 FP32 网格键溢出时使用原生 FP64 计算该键，保留普通 FP32 键；真正非有限有效点仍报错。没有新增坐标范围、裁剪或筛选。
- CPU 使用 NumPy 稳定数值 `lexsort`，GPU 使用原生稳定 `argsort`，按 `(grid_x,grid_y,grid_z,x,y,z,source index)` 排列真实记录。保留负坐标 floor、正常网格边界、重合记录和源索引。代表点按普通 FP32 中心及平方距离选择，每格取稳定顺序中第一个最小距离位置；删除原多级近候选 admission、两字精确距离恢复、特殊浮点字排序、复合编码和多套依赖这些实现的 CPU 专用选择分支。有限宽坐标造成普通 FP32 中心/平方距离溢出时，仅对非有限距离使用直接 FP64 算术，不引入精确恢复或人为范围。
- 大型 CPU 扫描保留一个网格数组、一个稳定排序及有界网格边界/代表点工作块（65536 记录）。大规模低输出容量时保留原按占用格数抽取后定位所需完整 run 的有界路径，单点格无需计算距离；长 run 分块累积最小距离，只有严格改善才更新，跨块并列保留先前稳定位置。普通 CPU 排序现在完整数值 lexsort，不再依赖旧 dense/sparse rank 与 near 回放；其真实工业吞吐/RSS 尚未测量，不宣称性能提升。
- 保留原独立设备 Generator、代表点超容量抽取、剩余点补足、稳定输出、源索引和 padding/mask；原 CPU 稳定补点 ordinal 映射及 `sample_batched` 仍在。R36 将专门收敛容量/种子/padding 主流程。本轮同时迁移直接依赖已退役键编码/精确代表点的调用方及旧私有实现专项测试，换为正常采样、真实大扫描、真实平局与共享 Dataset/推理/层级采样功能测试。模型、损失、KNN 数学、配置、CLI 和权重 schema 未改变。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`tests.foundation_data.TestSampling` 的 13 项直接功能测试及 `tests.dual_memory.TestObservationMemory.test_sampling_real_anchors_and_empty_source` 共 14 项（0.327 s），全部通过，0 失败、0 跳过；测试内部仅在 CUDA 可用时执行 CUDA 路径，本机未实际执行。覆盖普通非二次幂 resolution、负坐标/边界、真实平局、重复身份、非有限 mask、宽有限坐标、实际 294912 点/32768 网格/8192 代表点、实际 262171 点跨块长 run 与补点，以及真实训练/评价/推理和层级锚点的共享采样。原环境外部 spreadsheet warmup 警告未影响退出码。未执行完整历史套件。

**实际训练联调：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，`status=completed`，版本 4.1.385。原 sample_004（64 有效点、1 板）及 sample_005（3 有效点、2 板），2 次 draw、2 次 micro-batch、2 次 backward、1 次真实 AdamW/Weight EMA update。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-384 一致。生成跳过，不新增学习/EOS 结论；不重复 R32 学习。

**边界：** CUDA、tensorboard、plyfile 不可用，实际 Windows/CUDA BF16 层级采样与真实工业长扫描的 CPU sort/worker RSS/吞吐、默认容量、真实学习、自主 EOS 和部署仍待统一验收。普通 FP32 近距离可能因舍入变为并列，此时按稳定 XYZ 选择；旧近并列精确补偿与位级编码专项按计划退役，不属于待验。大型 CPU 数值排序使用单一直接排序（NumPy 内部仍有排序工作区），未对比历史特殊路径的工业资源性能；随 R36/R37 和最终统一供数联调观察。训练临时文件与权重不打包。

**下一轮：** R36 / EC-386 / v4.1.386，按计划整理容量、独立种子与 padding，保留实际采样和源索引语义。

## R34 实际施工结果

**生产变化：**

- `rgformer/data.py` 的完整文档读取、精简 FP64 参考/预测读取、独立失败预测及训练 FP32 读取统一经过 `_read_geometry_document` / `_read_geometry_stream`。共享 Python 标准 `JSONDecoder`、单次向前读取、严格键唯一性（含嵌套）、有限数值、metadata、patch schema 和尺寸校验；仅完整公开接口保留原 patches 字典，保留字段顺序和扩展元数据。训练 Dataset 已打开的 UTF-8 stream 直接使用，不重新打开或回读。移除整份 `json.loads` 的平行 geometry 路径。
- `_GeometryJSONStream` 对同读取块完整的自定界值使用标准库快速解码；需要跨块或标量边界时只处理引号、转义和容器结构，完整值交回同一标准解码器。移除专用 float range exception 与按数字异常类型分支的补偿。严格 JSON、普通科学计数法、UTF-8 无 BOM、重复键与非标准数值拒绝保持。`_GeometryPatchIds` 收敛为一个连续闭区间加普通精确集合，保留连续预测 ID 的低内存优势及任意合法整数/缺省 ID/乱序/重复拒绝；多段区间压缩已退役，远离主区间的离散或分段 ID 可能占用 O(N) 集合空间，不引入编号限制或改写。
- 根据历史 EC-311/315/316/319 大参考和失败预测的实际合成资源测量，保留 512 板件数值块（工作尺寸而非板数上限）、训练单块 FP64 暂存后原生 FP32 转换及必要有限性/正尺寸检查、完整合法文档之后逐字段连续组装。公开 `GeometryRecord.training_tensors` 同样产生独立连续 FP32 数组；评价和公开读取保留原始 CPU float64、旋转矩阵原行存储/列轴、厚度与顺序，不做旋转正交性/配准/范围审计，不追加板数上限。参考非空，预测可空；非 EOS 独立评价仍严格验证全部记录并返回真实板数，省略无用评分参数（termination 后置时释放已有块），公开部分几何依然可读取。
- 更新退役的私有多区间表示测试为功能性唯一 ID 用例，新增完整/精简/训练一致性、已有单向打开流（禁止整文件 read、seek 或 reopen）、跨实际数值块以及独立可写目标存储测试。现有原始 FP64、训练 FP32 转换、严格晚发拒绝、真实 Dataset/缓存与独立失败评价相关用例继续通过。其余采样、缓存策略、SQLite、模型、损失、配置、CLI 与权重 schema 保持原样。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`tests.foundation_data.TestStrictData` 与 `tests.geometry_metrics.TestIndependentGeometryCLI` 共 39 项（1.872 s），另 6 项直接相关 `TestSnapshot`（0.204 s）全部通过，合计 45 项，0 失败、0 跳过。涉及正常/空/失败预测、正尺寸、原始 FP64/FP32、跨块 JSON、完整元数据、ID、真实数据集与参考缓存。解释器外部 spreadsheet runtime warmup 警告未影响实际退出码。未进行新内存/速度基准，不把历史合成测量解释为本轮工业吞吐。

**实际训练联调：** `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，`status=completed`，版本 4.1.384。原 sample_004（64 有效点、1 板）及 sample_005（3 有效点、2 板），2 次真实 draw、2 次 micro-batch、2 次 backward、1 次 AdamW/Weight EMA update。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-383 一致。未重复 R32 的 100 次人工单样本训练；本次生成跳过，不新增学习或自主 EOS 结论。

**边界：** 无 CUDA、tensorboard、plyfile；完整历史套件未运行。实际目标 Windows 上大型/乱序真实参考 JSON 的读取、worker RSS 与吞吐、真实数据学习、自主 EOS、正式容量和部署继续并入已有统一验收。单段区间替代多段区间是本轮按精简计划作出的实现取舍；实际碎片 ID 资源需在代表性供数时确认，不新增单独工程审计轮。训练临时产物与权重不打包。

**下一轮：** R35 / EC-385 / v4.1.385，按计划精简空间采样的稳定顺序与代表点，保持稳定 tie、真实源索引与无额外坐标范围限制。

## R33 实际施工结果

**生产变化：**

- `rgformer/data.py` 将原 `_xyz_values` 的逐行 Python `float` 三次解析、三个 FP64→FP32 幅度前置比较与 scalar `np.fromiter` 改为 `_xyz_lines` 的严格字节行格式检查 + 原生 `np.loadtxt(dtype=np.float32, ndmin=2)` 流式数值读取。标准 ASCII 空格/Tab、LF/CRLF、末行无换行、十进制/科学计数法及恰好三列继续有效；BOM、空白数据行、注释、额外列、非 ASCII 分隔/字符、非十进制占位和裸 CR 等明确拒绝。预读仅用于拒绝空文件，不计数、不回读、不缓存整个文本或 Python 点列表。训练缓存、评价与独立推理仍共用原 `read_xyz` / `_read_xyz_stream` 入口。
- NumPy 直接产生连续 `[M,3]` FP32 数值数组，按 65536 行检查转换后的有限性，错误包含源路径与实际行号；不额外复制完整 FP64 点云、不截断错误行、不去重、不裁剪、不重采样。仅采用一次原生转换的有限性契约：可舍入到有限 FP32 的十进制值允许读取，转换成 Inf/NaN 的值拒绝。退役“刚超过 FP32 最大值但仍舍入为有限值也必须拒绝”和旧极端十进制 bit 对照专项；不设置归一化坐标范围或额外数据质量审计。固定样本缓存、采样、数据库、JSON 参考读取和模型数学本轮未改动。

**实际功能证据：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，10 项直接相关 CPU 用例通过（0 失败、0 跳过，0.252 s），包括正常三列、重复点、单点、中文路径和文件缺失、严格行语法、65,604 行真实流式读取/顺序和跨有限检查块后的错误行、原生转换溢出、既有训练 scan cache、训练/评价 dataset。扩充的裸 CR、NUL、空白行、非法字节等语法用例独立复跑通过。初次新增用例的测试字面量转义错误已修正，最终相关测试无失败。解释器外部 spreadsheet warmup 警告不影响测试或实际训练退出码。

**实际训练联调：** 运行 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，`status=completed`，版本 4.1.383；原人工 sample_004（64 有效点、1 板）及 sample_005（3 有效点、2 板）共 2 次真实 draw、2 次 micro-batch、2 次 backward、1 次原生 AdamW/Weight EMA update。`loss=0.4004482925`、`loss_plate=0.2877392992`、`loss_eos=1.1270900369`、`grad_norm=0.2804075181`，与 EC-382 一致。未对真实大型工业文件吞吐作性能断言；本轮不重复 R32 的 100 次学习。

**边界：** 当前无 CUDA，`tensorboard` / `plyfile` 缺失；真实大扫描文件的读入资源、目标 Windows/CUDA BF16、真实工业多样本学习、自主 EOS、默认容量与正式日志/部署继续并入已有最终验收。完整历史套件未运行，不增加逐轮工程审计。正式配置、DATA_SPEC、DESIGN、网络、loss、权重接口及采样规则保持原样。训练产物、权重与临时日志不打包。

**下一轮：** R34 / EC-384 / v4.1.384，按计划精简 JSON 几何读取，保留训练 FP32 和评价原始 float64 区分。

## R32 实际施工结果

**生产变化：**

- `rgformer/losses.py:SampleObjective` 保存已验证、不可变的阶段有效 Plate/EOS 系数、beta、厚度权重及固定数据库 h0，仅为普通 host 标量，不含张量、状态或第二套损失数学。正式阶段入口构造一次；正式训练和原 performance diagnostic 共用 `_window` 内的该对象，独立 sample loss 调用原 Mapping 仍在入口验证。预测合并检查、完整有限代价矩阵检查、live FP32 loss 可微/有限检查、实际原生 grad norm 检查分别保护不同失效阶段；窗口脱图指标 host 检查保留，未把这些独立必要边界误当重复扫描。N+1、D4、完整 Hungarian、终端几何排除和唯一两项 loss 不变。
- `optimization.py` 对实际 `sample_count==1` 的窗口不再做整网除以 1，其他样本数仍原地平均，原生全局裁剪、固定组 LR 和单次 AdamW 不变。`TrainingEngine._window` 将成功记录构造移至梯度清理完成后；step 正常返回→成功全局/阶段计数→EMA→clear grad→成功 update 事件→按原规则评价/发布。异常/取消保持原停止、清理及可行动上下文，不添加 retry、rollback、额外扫描或新的训练控制规则。
- 新增独立 `configs/single_sample.yaml` 与 `examples/single_sample/`：复制原人工 `sample_004` TXT/JSON，不改原五样本库。新 S=1 SQLite `sample_index=0`、`database_id=rgformer_r32_sample_004_v1`、h0=0.025（该库唯一板的实际厚度中位数）；完整 smoke 网络（995171 参数），64 有效观测点、1 块参考板。新 `diagnose.py learn` 复用 `TrainingEngine.run` 及 `evaluate_fixed`：真实训练、训练前与正常评价边界的 raw 自主生成与几何分数，保存全部实际 update 标量及观察结果到独立 `performance.json`，不保存正式权重或 best。诊断强制每次 update 记录与 raw 评价，仅改变观察，不改变实际训练控制/阈值。可恢复失败照正式规则计零，不评分失败前缀；unsafe/cancel 保留不完整观察并终止，不伪报学习成功。

**实际首次人工单样本学习：**

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，2 CPU threads，明确 CPU FP32 与 CPU EMA。执行 `python diagnose.py learn --config configs/single_sample.yaml --output <独立临时目录>`，正式完整 smoke 网络不改宽度/层数/可选模块；seed=42，独立诊断 LR=0.001、原 warmup/cosine（0.05/0.1）、batch_size=1、accum_steps=1、grad_clip=1、Dropout/DropPath 仍为 smoke 的 0，诊断关闭三个 activation checkpoint 以节省 CPU 重算，原 smoke/default YAML 不变；Weight EMA 启用 decay=0.999、每步更新，评价仅 raw，正式阈值 0.5、正式 10 s 样本超时、正式表面网格/容差与 C/Q/F 计算不变。全部 100 次原生 AdamW、100 次实际 draw、100 次完整 N+1 反向及 100 次 EMA 更新完成，`status=completed`、`training_status=completed`。

表中的 Plate/EOS/厚度 MAE 是各编号更新**前**真实匹配后的监督指标；自主生成与 C/Q/F/平均表面距离为该编号更新**后**的固定 raw 评价（编号 0 为初始权重）。厚度 MAE 是归一化坐标中的 matched 训练指标，不把它当成独立自主生成厚度评估；正式评价未额外引入厚度指标。

| 已完成 update | Plate loss | EOS loss | 训练厚度 MAE | 自主结束 / 预测板数 | C/Q/F | 自主平均距离 |
|---:|---:|---:|---:|---|---|---:|
| 0 | — | — | — | timeout / 1423（失败前缀） | 0.0/0.0/0.0 | — |
| 20 | 0.0510339849 | 0.830828786 | 3.91341746e-05 | timeout / 1443（失败前缀） | 0.0/0.0/0.0 | — |
| 40 | 0.00615458237 | 0.167686373 | 5.50597906e-06 | eos / 1 | 1.0/1.0/1.0 | 0.000770345959 |
| 60 | 0.000292918121 | 0.0657509044 | 6.8526715e-06 | eos / 1 | 1.0/1.0/1.0 | 9.50948742e-05 |
| 80 | 2.71036788e-05 | 0.0399752632 | 1.35786831e-06 | eos / 1 | 1.0/1.0/1.0 | 2.7551868e-05 |
| 100 | 2.51999467e-07 | 0.0311688241 | 4.22820449e-07 | eos / 1 | 1.0/1.0/1.0 | 1.50151388e-05 |

实际初末 total loss：`0.3262568414` → `0.003117134329`；裁剪前 grad_norm：`0.2425356358` → `0.02590581216`，中间真实窗口有触发裁剪；首末 base_lr：`0.0002` → `0.0001`。第 40、60、80、100 次观察实际均经 2 次 decode（ADD + 自主 EOS）完成 1 块板，无参考板数停止、teacher forcing、手工权重、附加 loss 或改 EOS 阈值。初始及第 20 次均为真实 timeout，不视为已完成；失败前缀板数依机器速度变化，不是模型板数限制。末次自主平均距离 `1.501513878e-05`，实际正式 C/Q/F 均为 1，说明在同一人工样本上已观察到几何和停止学习；不等同于真实数据泛化、变长多板学习、生产容量收敛或 CUDA 可用。

**必要功能验证：** 最终源码的 8 项直接相关 CPU 用例全部通过（17.021 s；0 失败、0 跳过），覆盖实际样本平均/原生裁剪、窗口指标、真实多阶段、FP32/BF16 累积划分、native step 异常、实际预测/无梯度拒绝、逐样本反向与身份上下文、原诊断与普通真实更新/RNG 一致。既有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>` 完成实际 EC-382 smoke：`status=completed`，2 个 micro-batch、2 次 draw、2 次 backward、1 次 AdamW/EMA；loss `0.4004482925`、Plate `0.2877392992`、EOS `1.127090037`、grad_norm `0.2804075181`，与 EC-381 一致。首次 100 更新学习运行在最后的恒等除法省略及诊断失败信息整理之前也已完成；本表采用最终源码的独立复跑结果。外部解释器 startup 的 spreadsheet warmup 警告与工程无关，实际运行退出码见本记录；不使用该 CPU 时间声称性能收益。

**边界：** 当前人工单样本学习已得到实际证据，未发现普通训练核心阻塞。没有 CUDA，缺 `tensorboard` / `plyfile`；Windows/CUDA BF16、真实工业多样本/变长自主 EOS、默认容量资源、真实 event/PLY、正式 last/best/独立部署和 R11 既有累计项仍待目标机统一验证。未运行完整历史套件，不新增独立工程审计轮；R56/R76 复用同一 S=1 快照与配置判断实际学习退化。原正式 `config.yaml`、`configs/smoke.yaml`、DESIGN/DATA_SPEC、参数键/形状、训练目标、评价规则、原 CLI 及 checkpoint schema 不变。训练输出、权重及临时日志不打包。

**下一轮：** R33 / EC-383 / v4.1.383，TXT 读取精简，按计划保留正确的三列、合法空白、非有限拒绝和有实际资源价值的分块读取。

## R31 实际施工结果

**生产变化：**

- `config.py` 的阶段校验只合并允许变化的 train 字段和 data/loader/compute，不在 YAML 校验过程中复制全部阶段定义及 run 固定 train 字段。`resolve_stages` 仍返回完整、相互独立的阶段配置，固定字段仅在生成完整快照时复制，保留既有配置访问和日志格式；没有引入共享可变配置或第二套配置后端。
- `TrainingEngine` 统一正式训练与诊断的设备解析和初始化路径：base AMP（正式评价/部署）以及所有 stage AMP 共同决定 BF16 资格；诊断已解析的设备直接传入初始化，避免再次检查。Weight EMA 的设备在启用时解析，不修改 base 配置；固定 SQLite 快照、真实 h0、固定评价集合、模型随机种子、一次 FP32 网络构造、head 初始化及其后独立 EMA 复制的顺序不变。
- 阶段切换仍在同一个模型和 EMA 上应用有效 runtime、FP32 matmul precision、冻结/解冻和 AdamW 继承或 reset；阶段设置失败保留尝试进入的 stage identity，阶段计数从零开始，全局成功计数与 EMA 不重置。保留原生 AdamW 参数归属及评价调用边界。
- 正式 `run` 与独立训练诊断共用 `_run_resources`，使用已有 `restore_actions` 尝试释放梯度、关闭数据库和恢复调用前的全局 matmul precision；任一清理失败不阻止其他清理，原训练/取消异常优先保留。窗口和 loader 仍分别拥有自己的清理责任。只有 run 清理及最终事件写入成功后才标记 completed，不引入重试、rollback、额外运行状态或第二套训练后端；保留供调用者检查的内存 model/optimizer/EMA。

**实际验证：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。22 项直接相关 CPU 用例通过（0 失败、0 跳过，18.089 s）：配置完整性、独立阶段快照、真实三个阶段 4 次 AdamW update / 7 次 draw（不同 matmul precision、attention chunk、checkpoint、AMP、冻结、继承与 reset；同一模型、参数和 EMA）、数据库快照更换拒绝、非法 h0 拒绝、评价取消、run 清理失败不误报完成、诊断与普通更新/RNG 一致、CLI scalar close 失败不写成功事件。清理故障注入用例首次通过但在对象析构时重复触发测试注入，随后恢复测试替身并单独重跑通过（2.357 s）。解释器启动存在与工程无关的 spreadsheet runtime warmup 警告，不影响退出码。

实际执行既有 CPU smoke 诊断 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output <独立临时目录>`，版本 `4.1.381`，`status=completed`；h0=0.02，2 个 micro-batch、2 次 draw、2 次 backward、1 次 AdamW/Weight EMA update，base_lr=0.0002，loss=0.4004482925，Plate=0.2877392992，EOS=1.1270900369，grad_norm=0.2804075181，与 EC-380 一致。update interval 1.876 s（2 CPU threads，不用于性能比较）。

**边界：** 正式 YAML、DESIGN/DATA_SPEC、网络数学、参数键/形状、训练目标、固定评价规则、CLI 和 checkpoint schema 均未更改。本轮未增加新的工程审计体系。当前无 CUDA，`tensorboard`、`plyfile` 缺失；目标 Windows/CUDA BF16、跨阶段设备资源与跨设备 EMA、真实 event/PLY、默认容量、真实工业数据训练、自主 EOS 和完整历史套件未验证。评价取消及日志失败用例不等于自主生成已学会；既有累计待验保留。R32 首次单样本真实学习留到下一轮，不提前执行。

**下一轮：** R32 / EC-382 / v4.1.382，训练热路径闭环与首次单样本学习。

## R30 实际施工结果

**生产变化：**

- `backward_training_sample` 保留逐样本 CPU→目标设备传输、原有 sample autocast、完整 N+1 自身历史前向与一次原生 backward；不改变损失、模型或匹配数学。仅返回既有脱图指标；成功或异常退出均及时释放该函数直接持有的输入、目标和 loss 引用。
- `_backward_batch` 按原交付顺序消费 `collate_fn` 返回的独占样本列表，反转后逐个 pop，避免复制样本张量或持有已处理的 CPU 样本；每个样本先完成 backward，再累计脱图指标。失败/取消时清空当前剩余交付样本引用，不跳过、不重抽；交付 draw 与成功 backward 计数仍分别记录。
- `_sample_failure` 保留原异常类型、消息、调用栈及 sample_index/sample_id（同一身份 note 不重复添加），在异常路径用标准库 `traceback.clear_frames` 释放已展开栈帧持有的失败激活局部变量。直接调用及窗口内失败、取消均适用；保留 traceback 的代码位置，但不再承诺失败帧 locals 可供事后逐张量调试。外部 hook/异常链自行持有的引用及 PyTorch 内部资源不在本函数的释放保证范围内。
- `_window` 统一负责本窗口梯度清理，成功、样本/loader/step/EMA 失败及取消退出均执行 `zero_grad(set_to_none=True)`，清理异常不覆盖原始窗口异常；独立诊断直接调用窗口同样获得这一生命周期。完整窗口才调用一次 AdamW，原生 step 正常返回才推进 update 与 EMA；不引入 rollback/retry，不改变预算、学习率、EMA cadence、评价及发布边界。`run()` 的兜底清理仍保留，R31 再处理其自身生命周期。
- `_stage_batches` 用标准 `ExitStack` 统一管理 stage loader：关闭可关闭的消费生成器、显式停止已启动的 PyTorch worker（保留现行 `_shutdown_workers` 兼容入口及诊断 phase）、最后关闭 dataset/SQLite 和缓存；清除底层 loader/iterator 引用，即使调用方仍持有已关闭的消费生成器。正常、提前退出、失败和取消共用清理路径；原始异常仍传播，不增加 worker 重试、额外预取、每样本 `gc.collect`、设备全局 `synchronize` 或 `empty_cache`。

**实际验证：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。9 项直接相关 CPU 用例全部通过（0 失败、0 跳过，47.095 s）：真实第二样本 encode 后取消并保留原异常时释放所观察到的激活引用和未提交梯度、真实 spawn persistent worker 提前正常退出与取消（含预取、保留消费者、worker 实际停止）、真实多阶段、FP32/BF16 不同 micro-batch 划分、失败样本不替换、快照更换拒绝、诊断与普通路径更新/RNG 一致、CLI 取消保留已发布 last、native step 异常保留上一权重及日志。新增测试首次启动有两处行续接拼写错误，已修复，重跑的 9 项均通过；解释器和 spawn worker 启动出现与工程无关的 spreadsheet runtime warmup 警告，不影响退出码。

既有 smoke CPU 诊断实际完成（版本 `4.1.380`，`status=completed`）：2 个 micro-batch、2 个 draw、2 次 backward、1 次 AdamW/Weight EMA update，`base_lr=0.0002`，`loss=0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，`grad_norm=0.2804075181`，与 EC-379 一致。update 区间 2.293 s（2 CPU threads，诊断环境不用于性能比较）。原正式 YAML、技术/数据规范、模型参数、训练目标及 checkpoint schema 未修改。

**边界：** 无已知本轮普通训练代码阻塞；Linux spawn 实测不等同 Windows 原生多 worker/PyTorch cu128/RTX 50 的 pinned memory、non_blocking 传输、CUDA 资源生命周期或显存峰值验收。完整历史测试、自主生成、真实 TensorBoard event/PLY、真实工业数据学习和默认容量仍未执行，按累计待验在最终目标机统一复验，不宣称提速、收敛或正式训练就绪。

**下一轮：** R31 / EC-381 / v4.1.381，初始化、阶段切换与运行状态。

## R29 实际施工结果

**生产变化：**

- `rgformer/optimization.py:stage_learning_rate`：使用 `maximum * (ratio + (1-ratio)*sin(pi/2*remaining)^2)`，其中 `remaining=(U-k)/(U-W)` 或无 warmup 时 `(U-k)/(U-1)`。保留 `W=min(U-1, round(U*warmup_ratio))`、U=1、首步无 warmup、末步精确配置下限及 1-based 阶段成功 update；不使用全局步数或诊断请求前缀替代完整 U。去掉 Fraction 和专门近端/中点分支；正常浮点舍入允许有细微差异。
- `WindowMetrics`：固定八项指标，保留脱图标量、字段检查与 FP64 累加。首行初始化 FP64 累加器，之后直接原地 add_（不显式构造第二个 FP64 row）；窗口末一次整体 CPU 转移、host 等权均值及非有限拒绝。指标和梯度均按实际成功样本计数，不按主键去重或按板数加权；不改变 FP32 loss/backward。
- `StageConfig.micro_batches/draws` 明确 U×A、U×A×B；`TrainingProgress.require_complete_stage` 统一阶段结束预算核对。窗口记录实际 micro-batch 增量，保留交付 draw 和成功 backward 两类计数以解释中断；每批完整性、loader 提前结束、step 成功后推进计数/EMA、不补抽和正式日志频率均不变。取消由完整批次和逐样本循环已保证的重复窗口样本数校验；实际 `metrics.count` 仍用于梯度和指标分母。未提前修改 R30 训练资源生命周期。
- 普通 LR 曲线、正常预算尾端、重复指标均值和原有真实多阶段用例更新；原只证明 host 次正规/精确位级舍入的专项由正常公式用例替代，旧用例可从 Git 恢复。

**实际验证：** 8 项直接相关 CPU 测试通过（0 失败、0 跳过，15.204 s），覆盖普通余弦曲线、首末步与原生组 LR，不同指标/重复值等权及非有限拒绝，真实多阶段训练（7 次 draw、5 个 micro-batch、4 次 update，含重复索引、继承/reset），FP32/BF16 不同累积划分、样本失败与 native step 异常不推进 update/EMA。真实 CPU smoke `status=completed`，版本 4.1.379；sample_004（64 点/1 板）和 sample_005（3 点/2 板），2 次 draw、2 次 backward、1 次 AdamW/Weight EMA update，base_lr=0.0002，loss=0.4004482925，Plate=0.2877392992，EOS=1.1270900369，grad_norm=0.2804075181，与 EC-378 记录一致。CPU update 区间 1.101 s（2 threads，不作性能比较）。

**边界：** 保留每次实际 step 前的有效组 LR/梯度检查、单次成功边界、EMA 全局 cadence、原日志频率、正式 YAML、网络参数、损失、数据及 checkpoint schema。退役 host 次正规 LR 的 Fraction 位级精确舍入专项，不再承诺极端半 ulp 结果；正常尾端仍使用剩余更新数避免 1+cos 抵消。不声称 CUDA 性能收益：本轮仅消除显式重复转换和设备均值运算，原有必要窗口检查/同步仍保留。Linux/Python 3.13.5/PyTorch 2.10.0+cpu；CUDA 不可用，未执行完整历史套件、真实 TensorBoard event、PLY、自主生成、正式容量和真实工业数据学习；按已有待验事项最终统一联调。诊断环境 Python 启动时有与项目无关的 spreadsheet runtime warmup 警告，测试及诊断均退出 0。

**下一轮：** R30 / EC-380 / v4.1.380，训练循环与资源生命周期。

## R28 实际施工结果

**生产变化：**

- `rgformer/optimization.py:WeightEMA.update` 在 `torch.no_grad()` 下以 `shadow.lerp_(source, 1.0 - decay)` 更新 FP32 浮点状态；相同设备/FP32 的 raw 张量直接借用，不同设备/类型逐状态转换，转换临时量限于单个状态张量，不再拼接全模型或构造指数、lattice、候选压缩、精确字工作区。保留 warmup、decay=0、非浮点 buffer 的直接 `copy_`，跳过非调度步且仍推进成功全局编号。保留状态名/形状的写入前检查、独立初始 shadow、借用 state_dict 与独立 snapshot；不改变 raw、参数引用、梯度或阶段冻结逻辑。
- 删除全部 Weight EMA 专用精确计算、packing/tiling、inert-bit 检查与 `_fp32_words.py:_exact_weight_ema_blend`。仍有 Geometry EMA、GC/CGC、contraction 等生产消费者的通用精确字辅助留待对应轮迁移；`Fraction` 在 R29 调度器仍有用途，本轮不删。选择原生 lerp 而非两乘积的原因是直接原地操作、普通相等端点不漂移且同设备无需额外转换。普通浮点结果可因原生 FP32 运算顺序/系数舍入与历史精确结果略异；不再承诺极端指数差、相反符号最大值、次正规、极端 decay 或最后一位精确恢复，不加入另一套回退。单张量跨设备转换的峰值取决于实际最大状态，不宣称已测 GPU 加速。
- `TrainingEngine` 已在成功 optimizer.step 后、全局编号边界更新 EMA，禁用时不分配 shadow，多阶段继承/reset 不重置 EMA；本轮保持该调用关系。评价/权重接口仍使用既有 snapshot 与原 raw 恢复逻辑，无修改 checkpoint schema、配置、网络参数结构、训练目标或 Geometry EMA。
- 将 Weight EMA 旧位级证明、极端 decay/lattice/精确字及 packing 机制专属测试退役（旧实现和用例保留在 Git），保留普通 decay、warmup/cadence、真实冻结/解冻、结构形状拒绝，并以普通参考公式覆盖 FP32 shadow、BF16/FP64 浮点 buffer、非浮点 buffer、非连续/空状态、独立快照、禁用分支及目标跨设备测试；不建立新工程审计体系。

**实际验证：** 12 项直接相关用例运行，11 通过、1 因 CUDA 不可用跳过、0 失败。EMA/训练相关 9 项（8 通过、1 CUDA 跳过，8.223 s），包括普通多步公式、warmup 与全局 cadence、decay=0、浮点/整数/bool/空 buffer、非连续参数、独立存储/快照、禁用真实训练、shape 预检查、真实多阶段及默认 .999 冻结/解冻 FP32/BF16 训练。另 3 项已有评价/保存用例通过（6.591 s），覆盖 raw/EMA 独立快照、真实训练后的评价事务恢复、实际 last/best raw/EMA 权重保存和 strict 加载；评价用例采用已有受控 EOS 或生成替身，不证明自主 EOS 已学习。未运行完整历史套件。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。既有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output runs/diag_r28` 的等价命令（独立临时目录）实际完成：`status=completed`，版本 4.1.378，995171 参数，h0=0.02；sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板），2 次 encode、5 次 decode step、2 次 Hungarian/live 重算、2 次 backward、1 次 AdamW/Weight EMA update（`ema_updated=true`）。总 loss `0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，grad_norm `0.2804075181`，corner `0.2841401994`，加权厚度 `0.0035990886`，归一化厚度 MAE `0.0037496442`，与 EC-377 一致。update interval `1.289 s`（2 CPU threads，与相关测试并行，不用于推导性能收益）。解释器外部 spreadsheet warmup 警告与项目无关，诊断和测试实际退出 0；临时诊断/权重未打包。

**边界：** 本轮无已知普通训练核心阻塞。目标 Windows/CUDA BF16、GPU raw→CPU EMA、CPU raw→GPU EMA、同 GPU EMA 尚未执行（相关用例已保留），需合并到最终目标运行确认 FP32 shadow、设备传输、跨阶段连续性与评价/权重恢复；不要求验证已退役的位级精确舍入。CUDA 不可用，`plyfile` / `tensorboard` 缺失；真实 event/PLY、正式容量、真实数据学习、自主 EOS、完整部署及 R11 既有待验继续开放。不声称 GPU 性能、正式容量或收敛已验证。

**下一轮：** R29 / EC-379 / v4.1.379，学习率、更新预算与指标累积。保留原阶段 warmup/cosine、实际成功 update、实际样本平均和日志契约，收敛累积与重复范围校验；不改变正式学习率调度定义。

## R27 实际施工结果

**生产变化：**

- `rgformer/optimization.py` 完整删除 `_require_finite_adamw_update` 及其对实际更新参数、`exp_avg`、`exp_avg_sq`、`step` 的分组 inf-norm 和异常细节逐项复扫；`adamw_window_step` 仍使用实际样本数平均、固定组 LR、原生 `clip_grad_norm_(..., error_if_nonfinite=True)`，然后仅调用一次原生 `optimizer.step()`。正常返回后直接返回窗口范数与 LR，不读取优化器矩状态，不新增周期扫描、第二套检查后端或自检模块。
- `TrainingEngine._window` 保留原有真实成功边界：只有 step 调用正常返回才推进全局/阶段 update 与 EMA，随后清梯度、构造成功记录、触发评价及 checkpoint；step 本身抛出异常时直接传播给单次使用的 run，已有梯度清理、失败日志及停止语义不变。即使 step 已部分或全部原地写入，失败窗口也不重试、不伪装成成功、不触发 EMA 或新权重发布；内存中的原地写入没有原子回滚。
- 普通前向、预测、匹配、损失及梯度/原生裁剪的非有限拒绝均保留。按 R27 明确取舍，native step 正常返回不是全状态有限的证明，罕见静默参数/矩/计数溢出可能不能在该次 step 内被发现，后续必要数值边界仍生效；若真实故障需要检查优化器，另行诊断，而不在默认热路径恢复扫描。没有改变既定评价规则或 checkpoint schema。R28 Weight EMA 算术及 R29 调度器不提前改动。
- 退役两个仅服务旧 post-step 全状态扫描的极端状态专项，保留普通 native AdamW、冻结、真实累积、裁剪与非有限窗口证据。新增真实模型训练及 CLI 故障用例：原生 AdamW 实际写入后由测试专用 post hook 抛出异常，验证异常不被吞掉、失败窗口不计数/不推进 EMA、不评价或发布、原有 checkpoint 和日志保持；不是在生产路径增加 hook 或状态扫描。

**实际验证：** 7 项直接相关 CPU 功能测试最终全部通过，0 未解决失败、0 跳过（其中 6 项在首轮运行通过，1 项修正测试前提后单独通过）。覆盖普通原生 AdamW 与两矩/计数对照、冻结/无梯度、实际样本平均与原生裁剪、NaN/Inf 与原生范数溢出拒绝、既有状态在梯度异常时保持、真实 FP32/BF16 相同样本序列不同 micro-batch 划分，以及实际第二次 step 抛出异常后内存权重/矩的原地写入仍存在但计数、EMA、评价、成功事件均停留在上次成功 update；CLI 实际前一窗口成功、后一窗口原生 step 异常，last 原字节保持、best 若存在则保持否则不新建、CSV/标量记录不新增。CLI 继续使用已有 SummaryWriter 测试替身。首次测试启动发现新增测试的续行拼写错误，已修复；实际 7 项运行中新增 CLI 用例起初错误假定首次评价必然产生 best.pt，人工配置的首轮空 EOS 评价不满足 best 条件，改为按正式规则核对 last 与条件 best，复测通过。均为测试代码修正，不改变正式评价/保存规则。未运行完整历史套件。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。既有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output runs/diag_r27` 的等价命令（独立临时输出目录）实际完成 EC-377 smoke：`status=completed`，版本 4.1.377，995171 参数，h0=0.02；sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板）。2 次 encode、5 次 decode step、2 次 Hungarian/live 重算、2 次 backward、1 次 AdamW 与 Weight EMA update。总 loss `0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，grad_norm `0.2804075181`，corner `0.2841401994`，加权厚度 `0.0035990886`，归一化厚度 MAE `0.0037496442`，与 EC-376 记录一致；update interval `1.304 s`（2 CPU threads，不据此宣称优化收益）。解释器外部 spreadsheet warmup 有无关警告，诊断及最终相关用例退出 0；临时输出不打包。

**边界：** 无已知本轮普通训练核心阻塞。目标 Windows/CUDA BF16、正式容量与真实训练中合并确认原生 AdamW 正常更新、必要非有限拒绝和实际异常停止/发布边界；不恢复已退役的当步全状态检查，也不要求用户复验极端状态溢出必被当步捕获。CUDA 不可用，`plyfile` / `tensorboard` 缺失，smoke 生成按命令跳过，真实 event/PLY、真实学习、自主 EOS、正式资源、部署及 R11 既有待验保持开放。当前未实测正式容量提速。

**下一轮：** R28 / EC-378 / v4.1.378，Weight EMA 原生化。按计划使用 no_grad 下常规 FP32 lerp_ 或 mul_+add_ 更新浮点状态，删除精确字/lattice 与补偿，保留 warmup、update_every、独立设备、整数 buffer 复制及快照语义。

## R26 实际施工结果

- `rgformer/optimization.py:_clip_window_gradients` 直接调用 `torch.nn.utils.clip_grad_norm_(params, max_norm, norm_type=2.0, error_if_nonfinite=True)`，返回原生裁剪前全局 L2 的 host float。删除专用 FP64 范数重算、低范数区间判定、极小裁剪系数恢复和逐参数 float64 乘积回写；不构造全网展平梯度，也不再为正常窗口先计算一次 norm 再选择另一套裁剪实现。原生 FP32 norm 溢出即使各梯度元素均有限也直接报错，不以清零、宽精度恢复或重试继续训练。
- `adamw_window_step` 保留固定六组中实际 `grad is not None` 的可训练参数集合、冻结参数异常检查、窗口非空检查和实际样本数原地 FP32 除法；同一组参数接受一次原生全局裁剪，再执行一次 AdamW。`TrainingEngine._window` 原来已经使用实际 `metrics.count`（完整 `batch_size × accum_steps`），逐样本反向并在成功 step 后才推进 update/EMA、清梯度，因此无须重写训练循环。梯度允许真实零；未使用与冻结参数仍由 AdamW 跳过，不要求每个参数均有非零梯度。
- 非有限梯度、非有限 norm 和未完整窗口均不 step、不推进成功 update/EMA，不发布该窗口权重；保持已有失败清理与日志、上一次有效 last 权重、原生 AdamW 参数组/阶段 LR 和兼容输出 schema。`grad_norm` 仍记录裁剪前平均梯度的原生范数，现有 JSON/CSV/TensorBoard double 标量投影不改。R27 的 `_require_finite_adamw_update` 仍原样保留（其异常不是原子 rollback），R28 EMA 算术及 R29 调度器不提前施工。
- 相关测试迁移到真实普通样本平均、裁剪触发/不触发/零梯度、未使用/冻结参数与真实原生 AdamW；旧“有限梯度但 norm 超出 FP32 仍成功更新”、极小范数及次正规系数恢复断言按计划退役。真实大 EOS 系数测试现在在裁剪阶段失败而非污染二阶矩；独立普通梯度但 native step 参数溢出测试继续覆盖 R27 现有保护。CLI 第二窗口范数失败验证上一次有效 last 与成功日志保留，实际普通范数日志投影测试保留，不改模型数学、正式配置、数据规范、参数键/形状或训练目标。

**实际验证：** 15 项直接相关测试运行，14 通过、1 项因缺少 TensorBoard 跳过、0 失败（19.026 s）。包括普通 FP32 全局范数与原生 AdamW 两矩/step 对照、多个 batch/accum 组合、真实零梯度、冻结/无 grad、NaN/Inf 及有限元素的 native norm 溢出拒绝、既有 AdamW 状态在失败窗口保持；实际包内数据库 FP32/BF16 采用 `(batch_size, accum_steps)=(2,1)` 与 `(1,2)` 的同样抽样序列，分别完成两次样本反向和一次真实裁剪（阈值 0.05）、AdamW/EMA，对照 loss/grad_norm、raw 权重、两矩/step、EMA 一致；实际多阶段、第二样本失败、真实有限 loss 下范数溢出、CLI 成功日志/last 及第二窗口失败不发布新权重也通过。CLI 使用已有测试 SummaryWriter 替身，真实 event 读回尚未运行。未运行完整历史套件。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。既有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output runs/diag_r26` 的等价命令（独立临时输出目录）实际完成 EC-376 smoke：`status=completed`，版本 4.1.376，995171 参数，h0=0.02；sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板）。2 次 encode、5 次 decode step、2 次 Hungarian/live 重算、2 次 backward、1 次 AdamW/Weight EMA update。总 loss `0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，grad_norm `0.2804075181`，corner `0.2841401994`，加权厚度 `0.0035990886`，归一化厚度 MAE `0.0037496442`，与 EC-375 记录一致。正式 smoke `grad_clip=1.0` 未触发缩放；上面的实际低阈值测试覆盖缩放。update interval `1.366 s`（2 CPU threads，与其他测试并行，不作性能比较）。解释器外部 spreadsheet warmup 警告与工程无关；测试及诊断退出 0，临时输出不打包。

**边界：** 本轮无已知普通训练核心阻塞。目标 Windows/CUDA BF16、正式容量和真实训练中合并确认实际样本平均、原生 FP32 裁剪（含实际触发）、正常梯度与参数更新、非有限拒绝；不要求复验已退役的 FP64/次正规恢复契约。CUDA 不可用，`plyfile` / `tensorboard` 缺失；真实 event/PLY 读回、正式资源、真实学习、自主 EOS、部署及 R11 既有待验保持开放。生成按诊断命令跳过。R27 的更新后全状态扫描、R28 Weight EMA 和 R29 调度器是后续施工，不作为本轮待验。

**下一轮：** R27 / EC-377 / v4.1.377，取消每步全状态防御扫描；保留前向/损失/原生裁剪非有限拒绝、native step 异常及停止语义，不引入另一套周期扫描或原子回滚。

## R25 实际施工结果

- `rgformer/optimization.py` 在首次 AdamW 构造与显式 reset 时直接创建固定顺序六组原生 param_groups，并检查覆盖全部模型 FP32 参数、无重复/遗漏；保留空组与冻结参数，不根据 requires_grad 过滤。普通阶段继承不再重新枚举并比较整网参数身份，只检查原生 AdamW 类型、同一固定 run model（轻量弱引用身份）及六组顺序和 betas；状态仍全部由原生 AdamW 管理，无外部矩状态、重建或复制。前提遵循 DESIGN §8.5：同一 run 不替换网络或其参数；不再支持在继承边界逐参数检测外部擅自改组。
- `apply_stage_freeze` 不再重复构造/验证 optimizer 分组：按实际未冻结参数判定阶段非空，root `train()` 后仅冻结子模块切换 `eval()`，所有组参数设置 requires_grad 与 grad=None；冻结模块前向不加 no_grad，保留上游和自身历史路径。初始化/重置和继承均应用当前有效 stage 的 LR、模块 multiplier（含 0、未覆盖默认 1）、weight_decay；betas 改变必须 reset，reset 只重建优化器并丢弃矩状态，raw/EMA 与全局计数仍由原训练引擎继承。
- 保留实际窗口至少一个 optimizer-owned trainable grad 非 None 的检查及原始失败语义；不要求每个参数都有非零梯度。没有提前修改 R26 梯度裁剪、R27 每步状态扫描、R28 Weight EMA 或 R29 调度器。模型数学、N+1 自身预测、参数键/形状、正式配置、DESIGN/DATA_SPEC、CLI、输出 schema 不变。

**实际验证：** 7 项直接相关 CPU 功能测试全部通过（8.910 s，0 失败、0 跳过），含真实多阶段 FP32/BF16 训练、固定六组/空组/初始冻结、冻结上游梯度、未初始化状态的解冻、已有状态的两矩与 step 继承、reset 时冻结组仍在、参数重复/遗漏/非 FP32 拒绝、跨模型误继承拒绝、阶段 LR/weight decay 覆盖、普通 AdamW 对照及无梯度/非有限拒绝。真实多阶段 4 次 update（含冻结与 reset）及独立冻结→解冻 3 次 update 均实际运行；测试使用已有评价回调边界，不等于正式生成/评价完成。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。`python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output runs/diag_r25` 的等价命令（独立临时输出目录）实际完成 EC-375 CPU smoke：`status=completed`、版本 4.1.375、995171 参数、h0=0.02；sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板）。2 次 encode、5 次 decode step、2 次 Hungarian/live 重算、2 次 backward、1 次 AdamW/Weight EMA update。总 loss `0.4004482925`、Plate `0.2877392992`、EOS `1.1270900369`、grad_norm `0.2804075181`、corner `0.2841401994`、加权厚度 `0.0035990886`、归一化厚度 MAE `0.0037496442`，与 EC-374 记录一致。update interval `1.515 s`（2 CPU threads，不作性能比较）。外部 spreadsheet runtime warmup 有无关警告，测试与诊断退出 0，临时输出不打包。

**边界：** 当前无已发现的 R25 普通训练核心阻塞。目标 Windows/CUDA BF16、正式容量与真实数据训练时统一确认固定组参数更新、冻结/解冻、非默认 LR/weight_decay 和 reset/继承。CUDA 不可用，`plyfile` / `tensorboard` 缺失；生成跳过，完整历史套件未运行。真实学习、自主 EOS、资源、正式评价/部署/日志和 R11 既有待验继续开放。R26–R29 是后续代码施工，不是本轮待验或完成项。

**下一轮：** R26 / EC-376 / v4.1.376，梯度累积与原生裁剪。按计划使用实际样本数归一化和原生 `clip_grad_norm_(..., error_if_nonfinite=True)`，移除特殊 FP64 裁剪回退；本轮不提前施工。

## R24 实际施工结果

- `rgformer/losses.py` 收拢单样本真实监督生命周期：一次编码、N+1 自身预测，只有 N 个 ADD 的原 live Plate/raw 和 N+1 EOS logits 进入监督检查；释放外部终端候选与 cache 引用，再进行有界合并预测检查、FP32 全局 Hungarian 和选中项可微重算。ADD 历史不 detach，终端几何不检查、不参与匹配或 loss，模型自己的 EOS 决策不缩短训练展开。
- `rgformer/geometry.py` 的合并预测检查只打包脱图值，仍先检查原始 shape/dtype/device，再按原有有界块一次同步作出有限性判断；原 live 几何和 logits 留给训练。匹配后同一 FP32 Plate mean 与平衡 EOS 组成唯一 `lambda_p * Plate + lambda_e * EOS`，日志从同一 live 标量或选中项脱图生成，原逐样本 backward、累积窗口与 optimizer 接口保持。
- 删除已无生产消费者的 half-units 范数及其解析 VJP/JVP、`_softplus_jacobian_action`、仅供该范数的整数平方根 midpoint/有符号比率舍入，以及无调用者的 `_round_fp32_radix_divide` 包装；保留卷积、Decoder、双记忆、Geometry EMA、Weight EMA、contraction 等仍使用的共享字运算。R17–R23 已删除的角点/厚度/EOS stage VJP、loss JVP 和补偿工作区未重建。`losses.py` 没有自定义 AD 或第二生产数学后端。
- 正式网络结构、参数键与形状、配置、DESIGN/DATA_SPEC、公开 CLI、输出 schema、分块与 host Hungarian 路径均不变。移除旧 half-units 专项测试，增加实际两板 N+1、FP32/BF16 checkpoint 的终端 EOS 到两步 ADD 原始几何的独立反向及完整五头 AdamW 更新功能测试，不新增极端数值或高阶 AD 契约。

**实际验证：** `python -m unittest tests.foundation_geometry tests.set_supervision` 共 72 项：71 通过、1 CUDA BF16 条件跳过、0 失败（20.002 s）。新增真实两板功能测试分别在 CPU FP32 与 BF16（均启用 Encoder/Structure/Decoder checkpoint）下验证：终端 EOS 单独对前两步 ADD 原始几何具有有限非零梯度，完整唯一损失有图且有限，终端 raw 无梯度，所有 EOS logits 有梯度，日志脱图，五个预测头的实际末层权重完成 AdamW 更新。覆盖实际匹配与阶段系数、合并预测检查的元数据/有限性、异常处理、实际 512 板矩阵及 checkpoint 反向。未运行完整历史工程套件。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。使用既有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output runs/diag_r24` 的等价命令（实际使用独立临时输出目录）真实完成 EC-374 CPU smoke：`status=completed`、版本 4.1.374、995171 参数、h0=0.02；sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板）。实际 2 次 encode、5 次 decode step、2 次全局 Hungarian/live 重算、2 次 backward、1 次 AdamW 与 Weight EMA update。总 loss `0.4004482925`、Plate `0.2877392992`、EOS `1.1270900369`、grad_norm `0.2804075181`、corner `0.2841401994`、加权厚度 `0.0035990886`、归一化厚度 MAE `0.0037496442`，与 EC-373 记录一致。update interval `1.411 s`（2 CPU threads，并行运行相关测试，不作性能比较）。生成按命令跳过。解释器启动存在外部 spreadsheet warmup 警告，与本项目无关；相关测试和诊断均退出 0。临时输出不打包。

**边界：** CUDA 不可用，`plyfile` / `tensorboard` 未安装；目标 Windows/CUDA BF16、真实工业数据、正式容量、真实学习、自主 EOS、资源及部署/日志验收仍开放。结合既定目标训练确认真实变长 N 的完整自身历史梯度、终端几何排除、真实匹配和脱图指标；不再验证已退役的 half-units/极端精确舍入/专用 loss AD。R11 已登记的其余待验事项继续保留。本轮没有发现普通训练核心阻塞，未宣称学习收敛或目标 GPU 性能。

**下一轮：** R25 / EC-375 / v4.1.375，参数组、冻结与 AdamW 构造。

## R23 实际施工结果

- `rgformer/losses.py` 用原生 FP32 `F.softplus(logits[:-1]).mean(dtype=torch.float32)` 和 `F.softplus(-logits[-1])` 实现 DESIGN §5.4：ADD 组与唯一终端 EOS 各占 1/2，组内 ADD 按实际 N 均值。直接用有符号 logits 计算标准 BCE，不先 sigmoid 再 log；保留大而正常的错误类别 logits 的线性损失与正确方向梯度，也保留普通正确类别的 Softplus 小损失。公开 `balanced_eos_bce` 继续检查原 FP32 EOS 元数据，私有共同公式在局部关闭 autocast 下计算。
- `_balanced_eos_values` 由同一个 live EOS 标量返回 detached 原始指标和原生阶段系数乘积；`_reduce_sample_objective` 只加 `lambda_p * Plate + lambda_e * EOS`，保持独立正系数、实际 N、每样本等权及现有日志、EOS/ADD 准确率、非有限和无梯度拒绝。保留完整 N+1 自身历史、终端几何排除、D4/Hungarian 和 R22 live Plate 归约。
- 删除仅供旧 EOS 的 `_StageEOSVJP`、`_RecoveredForwardValue`、`_LossReduction`、`_restore_fp32_units`、`_eos_tail_value`、`_reduce_balanced_eos*`、方向 radix accumulator/除法/联合恢复以及其显式 forward-AD 分流；`losses.py` 不再引入 `_fp32_words` 或激活专用 Jacobian helper，没有新的自定义反向或第二数学后端。仍有其他模块使用的共享辅助不在本轮跨范围删除，R24 按计划收尾。模型参数归属/键/形状、正式配置、DESIGN/DATA_SPEC、CLI 和输出 schema 不变。

**实际验证：** `python -m unittest tests.set_supervision` 最终 49 个方法运行：48 通过、1 CUDA 条件跳过、0 失败（16.725 s）。覆盖 N=1/2/7/33 的 ADD/EOS 组平衡、独立 FP64 BCE 参考和原 logit 一阶梯度、多个非默认阶段系数、非连续 logits、±1000 及正常大错误 logits、正确类别小损失、脱图指标、FP32/BF16 autocast 和 checkpoint、实际一板/两板样本的五头及跨步反向、全局匹配、真实 512 板矩阵和 N+1 终端排除。按计划移除 EOS 极端尾部/次正规 stage VJP/显式方向专项，改用普通公式和真实模型原 logit/FP32 Head 梯度；R21 所记两个历史 EOS 尾部失败方法因此退役并由普通功能测试替代，不再是待验证契约。首次相关套件 47 通过、1 CUDA 跳过、1 失败：一个混合厚度/EOS 测试仍要求 `[2e38,2e38,-2e38]` 原生 mean 不溢出；仅将 EOS 段改为 `[1000,2000,-3000]` 的独立 2250 损失及 [.25,.25,-.5] 梯度断言，保留原厚度检查与正常非有限训练拒绝。复测通过；不再承诺接近 FP32 上限的 mean 中间溢出修复、次正规联合恢复或专用 JVP/高阶 AD。未运行完整历史工程套件。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。使用现有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 实际完成 EC-373 CPU smoke：`status=completed`，版本 4.1.373、995171 参数、h0=0.02；sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板），5 次 decode step、2 次 backward、1 次 AdamW step 与 Weight EMA 更新。总 loss `0.4004482925`、Plate `0.2877392992`、EOS `1.1270900369`、grad_norm `0.2804075181`、corner `0.2841401994`、加权厚度 `0.0035990886`、原尺度厚度 MAE `0.0037496442`，与 EC-372 记录一致。update interval `1.216 s`（2 CPU threads，不作性能比较）；生成跳过。解释器外部 spreadsheet warmup 有无关警告，最终相关套件及诊断进程退出 0；临时输出不打包。

**边界：** CUDA 不可用，`plyfile` / `tensorboard` 未安装；目标 Windows/CUDA BF16、正式容量、真实工业数据/学习、自主 EOS、真实资源、部署/日志及 R11 既有待验仍开放。既定目标训练统一确认实际 N 的普通 FP32 EOS、stage 权重、原 logit/自身历史梯度与脱图日志；不新增独立极端数值或工程审计轮。未发现本轮普通训练核心阻塞；R24 为下一轮正式 N+1 损失闭环及旧辅助清理，不宣称已完成。

## R22 实际施工结果

- `rgformer/losses.py` 的 `_mean_nonnegative` 恢复为直接 `Tensor.mean(dim=..., dtype=torch.float32)`；删除 `_scaled_nonnegative_mean`、`_NonnegativeMean` 自定义反向及集合归约的指数/次正规恢复。`_weighted_plate_values` 只从同一个 live mean 返回脱图原始指标与阶段加权标量；`_reduce_matched_plate` 直接消费 `terms.total`，不再使用私有 `_LossReduction` 对象或独立的 `_reduce_plate_values` 补偿后端。阶段角点/厚度专用 VJP 已在 R17/R19/R21 退役，本轮没有重建。
- 真实训练 `_reduce_sample_objective` 同步使用该 tuple，保持 `lambda_p * mean(selected corner + weighted thickness)` 加独立 EOS 项。日志继续从实际选中项脱图求同一 FP32 mean，保留未加阶段系数的 `loss_plate`、`corner_loss`、`weighted_thickness_loss`、不除 h0 的 `thickness_mae_normalized`；每样本等权、实际 N、阶段 beta、数据库 h0、匹配及自身历史均不变。保留训练损失非有限/无梯度拒绝，不再承诺极端 FP32 集合溢出或次正规乘积恢复。
- `_RecoveredForwardValue`、`_LossReduction` 与 `_restore_fp32_units` 仍由独立 EOS 路径使用，按计划留 R23；共享 mean 已原生化，不提前修改 EOS 专用数学。R24 负责剩余旧辅助清理。模型架构、参数键/形状、配置、公开 CLI 和输出 schema 未改变。

**实际验证：** 15 个直接相关 CPU 测试方法全部通过（7.482 s）。覆盖普通 strided/singleton mean、脱图指标、N=1/N=3 实际全局匹配后 center/rotation/extent/thickness 一阶梯度、不同 stage beta/plate 系数/thickness_weight（含 0）、独立 D4 成本公式、N=1/N=2 完整监督及全部 Plate 日志、终端不监督、非有限拒绝、普通 EOS、真实 FP32/BF16 checkpoint 及 host 匹配路径。两项旧 Plate 极端恢复测试已按 R22 普通 FP32 契约替换；没有放宽正式普通公式或梯度断言。未运行完整历史套件或旧 EOS 极端专项；R21 所记 2 个 EOS 方法的 5 个旧尾部失败留 R23，不伪称本轮已修复。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。现有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 实际完成 EC-372 CPU smoke，`status=completed`，版本 4.1.372、995171 参数、h0=0.02；sample_004（64 点、1 板）、sample_005（3 点、2 板），5 次 decode step、2 次 backward、1 次 AdamW step、Weight EMA 更新。总 loss `0.4004482925`、Plate `0.2877392992`、EOS `1.1270900369`、grad_norm `0.2804075181`、corner `0.2841401994`、加权厚度 `0.0035990886`、原尺度厚度 MAE `0.0037496442`，与 EC-371 记录一致。update interval `1.299 s`（2 CPU threads，不作性能比较）；生成跳过。解释器的外部 spreadsheet warmup 发出无关警告，测试和诊断均退出 0；该环境警告不属于 RGFormer 代码错误。临时诊断文件不打包。

**边界：** CUDA 不可用，`plyfile` / `tensorboard` 未安装；目标 Windows/CUDA BF16、真实工业数据和学习、自主 EOS、正式容量、资源测量、部署/日志及 R11 既有待验仍开放。在既定目标训练中统一确认实际 N 对 live mean、阶段系数、脱图日志和跨步普通梯度，不新增极端精确舍入或工程审计轮。未发现本轮普通训练核心阻塞；R23/R24 仍是代码施工任务，不是已完成任务。

## R21 实际施工结果

- `losses.py` 的 `_pair_terms` 统一 detached 矩阵与 matched live 公式：先以普通 FP32 `(cp-cr)+(op-or)` 计算脱图 4×4 径向表，通过八个 D4 四项均值选最小；已匹配时从原始 live 参考偏移 gather 四角，直接重算四个向量、径向 SmoothL1 与同一四项均值。无须构造 live 全角点对向量或其 gather 反向工作区，保留 center/rotation/extent/thickness 及自身历史的真实梯度；共同平移仍在中心差中消除，不先生成绝对角点。
- 删除配对差值 TwoDiff/low-tail、原轴乘积整数补偿、`_CornerProducts`、配对 corner stage units、`_SelectedCornerDirection` 及对应解析方向/联合角点-EOS 方向、host stage tiny prefilter、跨组件 tiny-unit 交换和最终联合补偿。`PlateCostTerms` 为不可附加私有属性的三字段 NamedTuple，`total` 直接相加；`_matched_plate_terms` 与 `_match_plate_set` 返回单一正式结果，训练调用方同步改为从实际 live total 归约。`_RecoveredForwardValue` 不再参与配对，仍供 R22 独立集合归约及 R23 独立 EOS 使用；这两项其余 legacy 算术留后续计划内施工。
- 保留同一 FP32 代价、D4 八种排列、一次完整 SciPy Hungarian、非有限成本拒绝、二维 `pair_chunk`、512 板 host float64 仅保存 FP32 cost 的工作区、选中原参数梯度、N+1 自回归、终端几何排除、正尺寸、原尺度厚度 MAE、原 beta/h0/阶段系数及两个正式损失。总 loss 为两个阶段加权 live 标量的普通加法。正式规范、默认配置、模型参数名/形状、公开成本接口与 CLI/schema 不改。

直接相关 `python -m unittest tests.set_supervision` 实际运行 51 个测试方法：48 通过、1 CUDA 条件跳过、2 个独立 EOS 极端尾部测试方法出现 5 个子用例失败（20.904 s）。本轮改动的匹配/几何、原始 raw 参数与参考梯度、非连续和广播、D4 八排列和并列、真实 512 板矩阵、矩阵/选中代价、四向量 live 重算、普通 N+1、FP32/BF16 checkpoint 及实际五个 prediction head 梯度均通过。用未修改的 EC-370 ZIP 独立执行 `test_balanced_eos_joint_tail_and_stage_weight` 和 `test_real_weighted_eos_tail_reaches_training_loss`，复现完全相同的 5 个子用例断言失败（5.141 s）；这些依赖旧极端 Softplus 尾部/巨阶段权重梯度恢复，R04 已换普通原生 Softplus，R23 将按普通稳定 EOS 契约统一迁移。未改变其余 EOS 测试预期或容差来隐藏失败，不列为新增目标设备待验。R21 退役的 pair 精确舍入/联合方向测试由普通公式、原参数两侧一阶梯度和真实模型一阶梯度用例替代；不要求专用混合高阶 AD。未运行完整工程历史测试。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。通过现有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 实际完成 EC-371 CPU smoke，`status=completed`，版本 4.1.371，995171 参数，h0=0.02；sample_004（64 点、1 板）、sample_005（3 点、2 板），5 次 decode step、2 次 backward、1 次 AdamW step、Weight EMA 更新。总 loss `0.4004482925`、Plate `0.2877392992`、EOS `1.1270900369`、grad_norm `0.2804075181`、加权厚度 `0.0035990886`、原尺度厚度 MAE `0.0037496442`。loss/Plate/EOS 与 EC-370 按记录精度一致，grad_norm 为普通 FP32 舍入差异。update interval `1.203 s`（2 CPU threads，不作性能比较）。生成跳过，临时输出不打包。

目标 Windows/CUDA BF16、正式容量和真实长序列资源/学习、自主 EOS、真实库、部署/日志及 R11 剩余事项继续统一验收；本环境 CUDA 不可用，`plyfile` / `tensorboard` 未安装。目标运行合并确认选中 D4/匹配的普通 FP32 代价、原参数与跨步梯度及实际显存/吞吐。无需验证已退役的极端补偿和专用高阶 AD。当前未发现本轮普通训练核心阻塞；尚有独立 Plate 集合归约、EOS 后端以及 R24 旧辅助清理任务，不宣称全项目通过或已学习。

## R20 实际施工结果

- `losses.py` 的 `_plate_cost_matrix` 自身使用 `no_grad`，并对 Plate 原字段显式 detach，隔离反向与 forward AD；继续一次构造每组相对角点/原有过渡几何元数据，复用唯一 `_pair_terms` 成本核。公开矩阵为设备 FP32 `[N,M]`，合法矩形矩阵与非整除边界 tile 保持完整；`pair_chunk=8192` 默认与二维 `cols=min(M,pair_chunk)`、`rows=max(1,pair_chunk//cols)` 预算不变。
- 小矩阵完整 FP32 代价只作一次 host transfer；当 `N*N >= 512*512` 时按 EC-350 既有策略逐 tile 将 FP32 代价值写入 C-contiguous CPU float64 SciPy 矩阵，不在 device 保留额外完整矩阵，不用 float64 重算几何/损失。两条路径都在完整矩阵有限值检查后只调用一次全局 `linear_sum_assignment`；随后释放求解矩阵，将行列索引移回原设备，gather 原 live Plate 重算选中 D4 及代价。保留原全量匹配、并列任选、非有限代价拒绝及参数/跨步梯度。
- 将 `_match_plate_set` 原 `collect_stage_units`、`corner_stage_weight`、`collect_total_units` 三个彼此关联的私有请求参数收敛为可选 `stage_plate_weight`；公开匹配不传阶段参数、不做遗留 stage 预筛选。实际训练提供已验证的阶段 Plate 系数，在已选 host FP32 代价上直接判断未加权 tiny band 与加权 total candidate；两项判定与旧生产训练调用等价，无额外设备同步。`_pair_terms` / `_matched_plate_terms` 只返回剩余 corner units，匹配后仅有需要时一次组装 `_PlateStageUnits`，移除空 sentinel 后 `_replace` 的过程。R21–R24 再迁移仍有真实消费者的角点/阶段/EOS 旧辅助；本轮不提前更改阶段数学、EOS、正常训练目标、参数注册、配置、DESIGN/DATA_SPEC、公开 API 或 CLI。

19 项直接相关及过渡 CPU 功能测试最终全部通过（首次 18 通过、1 失败；修正过时断言后该项单独复测通过，0 跳过）。覆盖独立 D4 参考公式、3×5 矩形完整代价、不同 pair_chunk 及边缘 tile、CPU BF16 autocast、私有矩阵反向/forward AD detach、故意制造的局部最近邻冲突及全局最优、真实 512 板默认 host 路径与非整除 tile 的完整 512×512 FP32 成本逐项一致、同一全局最优索引、大小矩阵坏代价在 SciPy 前拒绝、原 live 原始参数梯度、真实 N+1、真实 FP32/BF16 checkpoint 与阶段厚度/角点梯度。首次失败的 `test_stage_weight_recovers_unrounded_selected_corner_mean` 在未修改的 EC-369 Git HEAD 上复现完全相同的数值断言失败（预期约 3.9613e-15、实际约 3.9968e-15），原因是 R19 已退役的独立厚度次正规数恢复仍被旧测试期望；仅将该段期望改为独立原生 FP32 厚度项加保留的角点工作单位，复测通过，不修改生产精度契约。未运行全部历史测试。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。使用现有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 在独立临时目录实际完成 EC-370 CPU smoke：`status=completed`，版本 4.1.370，995171 参数，h0=0.02，抽取 `sample_004`（64 有效点、1 板）、`sample_005`（3 有效点、2 板），5 次 decode step、2 次 backward、1 次 AdamW step 和 Weight EMA 更新。总 loss `0.4004482925`、Plate `0.2877392992`、EOS `1.1270900369`、grad_norm `0.2804075480`、加权厚度 `0.0035990886`、原尺度厚度 MAE `0.0037496442`，按记录精度与 EC-369 一致。update interval `1.518 s`（2 CPU threads，不作性能比较）。生成跳过，临时诊断文件不打包。

目标 Windows/CUDA BF16、正式容量与真实长板序列的显存、tile D2H/Hungarian 时间、端到端吞吐、真实数据库/学习、自主 EOS、部署/日志和 R11 剩余事项继续待统一验收。当前环境 CUDA 不可用，`plyfile` / `tensorboard` 缺失；512 板 CPU 成本与匹配成功不代表目标显存或吞吐验收。目标训练时合并确认普通 FP32 代价与全局匹配、host 路径和原 live 反向，不增加历史极端浮点审计轮。未发现本轮普通训练核心阻塞。

## R19 实际施工结果

- `losses.py` 的 `_weighted_thickness_rho` 直接用 FP32 `thickness_weight × SmoothL1(abs(h-h*)/h0, beta)`，复用 R17 的原生径向分段核。在匹配矩阵与选中 live 重算中使用同一公式；当权重为 0 时直接返回与绝对误差相连的零项，不求无用比值，原 thickness head 的直接零梯度和原 MAE 保留。
- 删除 `_WeightedThicknessRho`、厚度专用指数/整数恢复、`_StageThicknessVJP`、独立厚度 stage units、配对/阶段联合厚度方向及其 metadata；阶段反向直接使用同一 live weighted thickness，不再 detach 后重建解析梯度。`PlateCostTerms` 仍为原三字段 tuple，`total` 为两项直接相加。原生厚度 tangent 如进入过渡阶段接口，仅作普通 mean 和 stage 系数乘法；尚未迁移的角点/EOS-only legacy 方向保留到 R21–R24。
- 保持数据库 metadata 的 `thickness_median_normalized` 与 size floor 所确定的固定 h0、实际阶段 beta/权重、正负误差、原尺度 `thickness_mae_normalized`（不除 h0）、非有限代价拒绝，以及 D4、全局一次 Hungarian、二维分块/host 矩阵、完整 N+1、参数结构和公开接口。未重新估计数据库统计，未修改正式配置、DESIGN 或 DATA_SPEC。
- 旧极端厚度位级、联合次正规补偿和混合高阶 AD 契约按计划退出；不把这些当作新验收任务。正常有限范围内由原生 FP32 舍入和一阶梯度决定结果。

25 项直接相关及过渡 CPU 功能测试全部通过（0 失败、0 跳过，unittest 7.655 s）。覆盖相同厚度、正负误差、quadratic/beta/linear、权重零和原 MAE、厚度区分相同中面的真实 Hungarian、不同 tile、选中 live 预测及参考梯度、非默认阶段系数和 beta、FP32/BF16 checkpoint、实际数据库 h0、真实厚度 head 反向、完整 N+1 和旧角点/EOS-only 方向兼容。首次联调的 3 项真实模型混合 AD 用例各有 FP32/BF16 的 `aten::silu_backward` forward-AD 不支持错误；按 R04 已退出高阶契约，将独立方向检查与普通反向分开后全部通过。未加入新的混合 AD 补偿。完整历史测试未运行。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。使用现有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 在独立临时目录实际完成 EC-369 CPU smoke，`status=completed`，版本 4.1.369，h0=0.02；抽取 `sample_004`（64 有效点、1 板）、`sample_005`（3 有效点、2 板），2 个 micro-batch、2 次 backward、1 次 AdamW step、Weight EMA 更新。总 loss `0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，加权厚度 `0.0035990886`，原尺度厚度 MAE `0.0037496442`，grad_norm `0.2804075480`；总 loss、Plate、EOS 与 grad_norm 按记录精度和 EC-368 一致。update interval `1.171 s`（2 threads，不作性能比较）。生成跳过；原诊断输出未打包。

目标 Windows/CUDA BF16、正式容量、真实数据库供数/学习、真实自主 EOS、部署/日志及 R11 剩余事项仍待统一验收。目标设备运行中合并确认普通厚度匹配/反向、正负误差与实际 h0/阶段 beta、零权重及原 MAE。当前 CUDA 不可用；不声称真实学习、EOS、性能或完整历史套件已通过。

## R18 实际施工结果

- `losses.py` 的 `_d4_corner_result` 在 no_grad 下从原生径向 SmoothL1 形成一次 `[... ,4,4]` 代价表，按八种 D4 列索引读取 `[... ,8,4]` 四项，直接用 FP32 四项均值和 `min(dim=-1)` 选择排列。均值采用对角（相对角）两两相加后乘 1/4 的普通公式，保留循环/反向重编号的相同加法分组，不需要动态缩放、极小值候选筛选、联合厚度排序或特殊 min 梯度。
- `_gather_d4_corners` 按选中排列直接沿参考角点轴 gather 四个原始 live 向量；有反向需求时复用同一个径向核和四项均值重算，无需求时直接返回 detached 最小值。保留相对角点差加中心差、八种 D4、并列任选、原始几何梯度及全局一次 Hungarian、二维 pair_chunk 和 EC-350 host 矩阵资源路径。未创建逐排列八份距离张量或未匹配径向反向图。
- 删除 `_repair_tiny_d4_means`、`_select_d4_mean`、`_JointThicknessInputs`、`_D4CostSelection`、D4 tiny unit 及 D4 的 `_RecoveredForwardValue` 透传。`PlateCostTerms.total` 的实际普通 primal 为 `corner + weighted_thickness`；移除失去唯一生产来源的 `_recovered_total` 以及对应 stage/厚度 detach 转接。保留公共三字段 tuple 及已有普通反向；旧显式 joint forward-AD metadata 仍供后续 R21/R24 迁移。
- 厚度代价、独立 stage tiny 工作单位、角点差值/乘积修复和显式旧方向仍有实际消费者，依 R19–R24 继续移除，不提前改变阶段或 EOS 数学。正式模型参数、配置、数据、CLI 与导出 schema 不变。普通 FP32 舍入允许变化，不再承诺 D4 次正规数或角点与厚度联合的逐位恢复。

26 项直接相关及过渡 CPU 功能测试通过（0 失败、0 跳过，unittest 8.957 s）。覆盖八种等价排列和并列、非对称矩形/参考乱序、独立直接公式及梯度、非连续/空 prefix 的 selected gather、公共三项和、普通/大矩阵 host Hungarian、受控 N+1 以及真实 FP32/BF16 checkpoint、实际阶段 beta/系数与训练梯度。探索性运行中发现并修正一处旧 `_recovered_total` 调用遗留；旧 D4 次正规数/联合舍入专项替换为直接普通功能用例，仍活跃的阶段/厚度/方向测试仅调整已退役的 D4 primal 前提，复测通过。未运行完整历史套件。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0。使用现有 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 在独立临时目录实际完成 EC-368 CPU smoke，`status=completed`，版本 4.1.368、参数量 995171、h0=0.02；抽取 `sample_004`（64 有效点、1 板）、`sample_005`（3 有效点、2 板），5 次 decode、2 次 backward、1 次 AdamW step 和 Weight EMA update。总 loss `0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，grad_norm `0.2804075480`，按记录精度与 EC-367 一致。CPU update interval 1.281 s（2 threads，不作性能比较）。生成跳过，诊断临时产物未打包。

目标 Windows/CUDA BF16、正式容量、真实数据学习、自主 EOS、既有部署/日志及 R11 剩余事项继续待统一验收；本环境 CUDA 不可用，`plyfile` / `tensorboard` 缺失。目标训练/容量中合并确认实际 FP32 D4 的八种正常表示、并列、同一 detached/live 公式、全局匹配及原参数和跨步梯度；不增加位级或工程审计轮。未运行完整历史测试；当前无已知本轮普通训练核心阻塞。

## R17 实际施工结果

- `losses.py` 中 `_rho` 直接使用原生 FP32 非负径向 SmoothL1：在 beta 阈值内先屏蔽非二次区，再计算 `x * (0.5 * (x / beta))`，其余为 `distance - beta/2`。共用 `_rho_forward` 保留现有厚度路径调用，零距离、beta 连续边界、普通非负距离和一阶 autograd 不再经过 `_RadialSmoothL1` 或 `_quadratic_vjp`。
- 实际 `_pair_terms` 的 4×4 detached D4 代价及匹配后四个 live 角点均复用 `_radial_corner_terms`（原生 `spatial_norm` → `_rho`）。保留相对角点+中心差、八种排列、先离散选择再从原几何 gather、反向只保存选中四角的资源策略；删除 half-unit 径向、`_TinyCornerRadial`、混合单位均值自定义反向和 extended/wide 角点径向分支及其 per-set 风险筛选。不再尝试恢复超出普通 FP32 范数中间量范围的距离或次正规径向导数，匹配非有限拒绝仍有效。
- 阶段路径同步去掉 `_SelectedCornerVJP` / `_StageCornerVJP` 及 `collect_stage_vjp` 分流；选中角点的反向直接沿普通径向图乘阶段 Plate 系数，避免训练调用链绕回旧角点解析反向。保留同一次全局 Hungarian、二维 pair_chunk、EC-350 大矩阵 host 路径、N+1 自身历史及必要预测/代价/总损失异常处理。未改模型参数、正式配置、CLI、数据及输出 schema。
- 本轮不提前迁移独立的后续目标：D4 detached tiny mean/joint selection、相对角点差值及乘积修复、用于这些值修复的 `_RecoveredForwardValue` 透传边、stage detached 值工作区、显式旧 forward-AD 方向及厚度/EOS 专用实现仍实际保留，按 R18–R24 退出。新径向普通反向不再进入宽值、微小值或阶段角点解析 VJP；已迁移普通路径不要求旧极端位级/高阶导数契约。

20 项直接相关 CPU 功能测试通过（0 失败、0 跳过），覆盖不同 beta（含实际 stage beta）、阈值两侧、零距离、非连续/空张量、非有限值可见性、八种 D4 选择/并列、只重算 live 四角、独立 FP64 公式与普通梯度、实际 Hungarian、受控 N+1 与终端排除、真实 FP32/BF16 checkpoint 和大矩阵 host 路径的整网训练梯度。另对 8 个仍有后续阶段/D4/厚度功能价值的历史测试进行了针对性契约调整/复测，最终 8 项通过。探索性运行中出现旧径向次正规导数、宽值范围及零点高阶导数断言失败，属于本轮明确退役的契约；替换/移除对应专项及其实际模型极端专用用例，保留独立厚度/EOS 与仍活跃的值修复测试。未执行完整历史套件，未增加专门工程审计。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用。版本同步后，在独立临时目录实际运行 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation`：`status=completed`，版本 4.1.367、参数量 995171、h0=0.02，sample_004（64 有效点、1 板）和 sample_005（3 有效点、2 板）；5 次 decode、2 次 backward、1 次 AdamW step、Weight EMA 已更新。总 loss `0.4004482925`，Plate `0.2877392992`，EOS `1.1270900369`，grad_norm `0.2804075480`。总 loss、EOS 与 grad_norm 按记录精度和 EC-366 一致，Plate 相差约 `7.5e-9`（原记录 `0.2877392918`），不要求历史位级一致。CPU update interval `1.177 s`（2 threads，不作性能比较）。生成跳过，不证明自主 EOS、真实学习或收敛。临时诊断产物未打包。

目标 Windows/CUDA BF16、正式容量、真实数据学习、自主 EOS、既有部署/日志及 R11 剩余专项仍待统一验收；当前 CUDA 不可用，`plyfile` 和 `tensorboard` 缺失。最终目标环境运行合并确认普通 FP32 径向在 BF16 主干下、零距离、阶段 beta 与权重、匹配后原预测参数和跨步梯度；已退役的径向极端恢复/专用高阶 AD 不新增待验轮。完整历史套件未运行；无已知本轮普通训练核心阻塞。

## R16 实际施工结果

- `geometry.py` 将 Plate 的四字段顺序统一用于 `tensors`、mapping、设备迁移、stack/take、Decoder 历史与预测打包。`validate_shapes(count=..., device=...)` 是唯一 Plate 元数据检查：保持 `[N,3] / [N,3,3] / [N,2] / [N,1]`、FP32、同设备，可检查消费方的 N 与设备；空 N 合法。构造与内部张量运算不扫描值，不改变合法非连续张量或原始梯度。
- 训练和生成共用 `prediction_geometry_fields`、`validate_eos_logit`；raw 必须为 FP32 `[N,12]` 且与 Plate 同设备，单样本 EOS 接受 FP32 `[1]` 或标量，不再由 `.float()`、flatten 或 cat 掩盖错误元数据。训练显式使用输入设备，按原 256-step 有界 scratch 合并 N 个 ADD 的 raw12/参数化15 和 N+1 个 logits，最后一次 host finite 判定；只检查实际 ADD，无终端几何访问，也无每字段单独同步。有限真实零、退化回退和 helper 的零 ADD 不误判。
- `generation.py` 每步先校验并读取 EOS，仍保留原取消/超时优先及正常 EOS 规则；仅 ADD 复用 `pack_prediction_geometry` 和统一 packed finite predicate，保留完整 FP32 raw+参数的单次 host transfer，成功后才独立快照并将原始 Plate 传回历史。非有限值为 numerical_error，非法元数据为显式失败；拒绝候选不进入历史，已接受结果保留。终端即使没有可读 geometry 也不影响有限 EOS。
- `losses.py` 公开矩阵、配对代价、全局匹配入口校验 Plate 和 cost 标量；训练入口及序列 guard 已校验实际张量，内部矩阵/匹配/配对重算不重复检查。原完整一次 Hungarian、大小矩阵的有界资源路径、匹配代价非有限拒绝、活几何配对重算及总 loss/梯度的必要异常保护不变。EOS 向量从原 live logits 直接 stack；未改变 Plate/EOS 数学、参数、配置、CLI、正式数据或输出 schema。损失内部仍使用的宽值/half-unit/专用方向算法分支（含其资格筛选）留 R17–R24，不误删其实际依赖。

50 项直接相关 CPU 功能测试通过，0 失败、0 跳过（11.722 s unittest 执行时间）：基础几何与元数据/空轴/跨包 finite guard、受控及真实模型生成、实际 N+1 监督与坏预测拒绝、host Hungarian 非有限保护、普通 FP32/BF16 checkpoint 训练与跨步梯度均通过。新增直接功能覆盖错误 raw/Plate/EOS 的 shape/dtype/device、合法退化与零值、训练及生成终端没有 geometry 的情形。完整历史测试未运行，不把历史专项位级比较扩成额外施工轮。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用。同步版本后在独立临时目录用 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 实际完成 EC-366 的 CPU smoke：`status=completed`，参数量 995171，h0=0.02，sample_004（64 有效点、1 板）、sample_005（3 有效点、2 板）；5 次 decode、2 次 backward、1 次 AdamW step 及 Weight EMA 更新。loss `0.4004482925`，Plate `0.2877392918`，EOS `1.1270900369`，grad_norm `0.2804075480`，与 EC-365 的记录一致。生成在此诊断中跳过，受控 EOS 联调另由相关测试覆盖；不证明自主 EOS 学习或收敛。诊断产物未打包。

目标 Windows/CUDA BF16 与正式容量、真实工业数据学习、自主 EOS、部署和日志仍待统一验收；当前无 CUDA，缺少 `plyfile` 与 `tensorboard`。本轮不增加独立的工程审计或历史位级专项；训练与生成的必要异常处理随目标实机统一确认。R11 未覆盖的专项仍保留其准确待验记录。

## R15 实际施工结果

- `geometry.py` 使用唯一 `_relative_midplane_corners` 原生 FP32 内核：`MIDPLANE_CORNER_SIGNS` 与半长宽广播，沿 R 的前两列作元素乘积并求和；世界中面角点最后加中心，保持 `(-,-),(+,-),(+,+),(-,+)` 顺序。实体下/上四角各沿第三列偏移 `-h/2`、`+h/2`，然后加中心；h 是完整厚度，不是半厚度。元素乘积路径不受 BF16 autocast 或 CUDA matmul 低精度选择影响。支持空 N、非连续张量和正常 autograd；真正参与的非法几何仍可见。
- `history_geometry` 在同一 FP32 上下文复用相对角点内核，固定特征仍按中心 XYZ、降序 L/W、h、nnᵀ 六分量组织；共享 corner MLP、mean/max、历史 token 和跨步 live 梯度不变。保留八种 D4 物理等价性（法向反转交换实体两面）及原顺序。未改变模型参数、配置、数据、CLI、预测 guard 或评价/导出 schema。
- 删除 `_corner_diagonals`、`_recover_product_pair`、`_CornerForwardAD`、角点专用精确 JVP/整数恢复及其独占辅助/import；不删除损失内部的 `_prepare_corner_products`、`_recover_corner_products`、half-units、Hungarian、配对重算等仍使用的实现，按 R17–R24 迁移。损失现在读取普通 FP32 相对角点；不承诺被退役的单角点极端抵消和专用高阶精确恢复。
- 更新相关功能测试：一般旋转非等边厚板、独立 FP64 公式与普通一阶梯度、checkpoint/BF16、八种 D4、真实 history mean/max 与跨步梯度。R12 曾记录的两个 R08 旧极端 history mean 用例在本轮处理：退役溢出/精确极端均值专项，另一项改用普通有符号均值及真实投影/反向，均非继续待验的生产要求。
- 30 项直接相关 CPU 测试通过（22 项基础几何、4 项 Decoder 历史功能、1 项固定 K/V 与跨步梯度、3 项普通 D4/Hungarian 配对及梯度，0 失败、0 跳过）。未运行完整历史套件；仍属于后续损失轮的旧专项不在本轮批量改写。
- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用。同步版本后，在独立临时目录运行 `python diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation`，`status=completed`，版本 4.1.365、参数量 995171、h0=0.02；抽到 `sample_004`（64 有效点、1 板）及 `sample_005`（3 有效点、2 板），5 次 decode step、2 次 backward、1 次 AdamW step、Weight EMA 更新。总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`，与 EC-364 smoke 记录一致。CPU update interval 1.232 s（2 threads，不作性能比较）。生成跳过；不证明自主 EOS 或真实学习/收敛。诊断产物未打包。
- 目标 Windows/CUDA BF16、正式容量、真实数据学习、自主 EOS、既有部署/日志事项仍待统一验证。无需为已退役的角点极端精确恢复或专用高阶 AD 增加专项。

## R14 实际施工结果

- `geometry.positive_size` 直接使用 `F.softplus(raw.float()) + floor`，去掉尺寸路径的嵌套 FP32 上下文与 `_validate_floor` 转接；`parameterize_plate` 对 raw 的最后 3 维一次映射，再拆分 `[B,2]` extent 与 `[B,1]` thickness，不改变中心、旋转、raw 顺序、正下限或无上限语义。保留直接几何调用的一次 host-only floor 检查；配置入口的真实非法值拒绝不变，不增加特殊次正规/极端梯度恢复。
- `PredictionHeads.initialize_for_training` 合并 L/W/h 的 bias 张量，统一检查实际 FP32 初始尺寸，按 `x=(size-floor).clamp_min(floor)`、`x+log(-expm1(-x))` 计算稳定反函数后拆分复制；在改动参数前准备尺寸偏置。默认厚度取 `max(h0,floor)`，显式厚度初值不改变 run 的 h0 损失尺度。各 Head 的最终权重 N(0,0.001²)、Center/Rotation/EOS 初值、参数键/形状、五个最终 FP32 Linear、checkpoint 的原生重算及独立 EOS 不变。部署依然只构造并严格加载，不调用新训练初始化。
- 10 项直接相关 CPU 测试通过：原生 Softplus、所有尺寸的非连续/空输入及 BF16 普通梯度、原始非有限值 guard、旋转预测头、默认/显式/低于 floor 的厚度初始化、带隐藏层的五个真实 FP32 最终 affine 与独立 EOS/尺寸梯度及 checkpoint 重算、配置非法值、非法 metadata h0、实际 checkpoint 严格加载。未运行全部历史测试；保留 R15 角点、R16 有限性检查集中及后续损失任务的范围。
- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0；CUDA 不可用。同步版本后运行现有 `diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation`，`status=completed`，模型版本 4.1.364、参数量 995171、h0=0.02；`sample_004`（64 有效点、1 板）和 `sample_005`（3 有效点、2 板），5 次 decode step、2 次 backward、1 次 AdamW step、Weight EMA 已更新。总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`，与历史 smoke 一致。生成跳过，不构成学习/收敛证据。

## R13 实际施工结果

- `geometry._safe_unitize` 按 DESIGN §4.3 使用 `d = abs(x).amax(...).clamp_min(1e-6)`、`y=x/d`、严格小于 `EPS/d` 的范数判定及回退轴，再对安全向量用原生 `vector_norm` 除法。仅将任意数值尺度 d 从梯度图隔离，归一化及正交化全部使用原生 autograd；正常输入的数学梯度不依赖该尺度选择。零/小向量在除以范数之前回退，不把 NaN/Inf 伪装为合法退化。
- `rotation_6d_to_matrix` 保留 FP32 autocast 边界、a 的 x 轴回退、b 的最不平行坐标轴（argmin 并列取 x/y/z 首项）、叉积范数严格小于 `1e-6` 时替换 b 并重算 q、n0/v 单位化和 n=u×v，最终按列堆叠右手 R。保留任意前缀、非连续张量、空 batch、单位矩阵初始方向及 scale-safe 大有限向量前向；不承诺近阈值极端位级叉积恢复或极端梯度尾部。
- 删除 `_ScaledUnitize`、`_unitize_vjp`、`_unitize_binary_determinant`、`_add_binary_terms`，不动角点仍使用的 `_recover_product_pair`、损失 half-units、Decoder `right_tail` 等待后续迁移的实现。没有改动正尺寸、五个预测头结构、参数键、正式配置、数据及监督目标。
- 23 项 `tests.foundation_geometry` 全部通过，另 4 项 Decoder 真实集成测试通过；其中调整后的非连续输入专项单独复测通过（不重复计数）。覆盖普通旋转/独立 Gram-Schmidt 梯度、零/平行/反平行/严格 epsilon 边界、坐标轴回退、BF16、无效值可见性、预测头输入和参数梯度、真实历史角点及 checkpoint、跨步历史梯度。旧旋转单位化的极端切向/位级恢复专项及专用混合二阶恢复不再作为普通训练契约；实际预测头、历史角点和非法输入用例改为普通功能/一阶梯度测试。未运行全部历史测试。
- Linux / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0，CUDA 不可用。生产改动后、版本元数据同步前实际执行 smoke：`status=completed`，`sample_004`（64 有效点、1 参考板）与 `sample_005`（3 有效点、2 参考板），2 次 backward、1 次 AdamW step、Weight EMA 更新，参数量 995171；总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`，与前轮记录一致。生成跳过。原输入包 Python 版本字段仍是 4.1.361，诊断在版本元数据同步前执行；本轮发布时所有活动版本字段已同步至 4.1.363。
- 本轮没有目标 CUDA BF16、正式容量、真实学习及自主 EOS 的新证据；相关待验集中到 `DEFERRED_VALIDATION.md`。不为已经退役的位级补偿/高阶 AD 另建待验任务。

## R12 实际施工结果

- `geometry.spatial_dot3` 的普通路径恢复为 FP32 `left.float() * right.float()` 后沿末轴 `sum`，不再筛选近抵消行、不分配整数积工作区，也不使用点积专用自定义 VJP/JVP。形状末轴检查、广播、空前缀、BF16 autocast 下 FP32 计算和普通双线性一阶/前向梯度保持。
- `right_tail` 是尚未迁移的 Decoder 历史关系投影所需的旧减法低字元数据。本轮保留其独立 `_spatial_dot3_with_tail` 兼容路径，仅显式传入该参数时进入；新普通几何调用不使用尾部恢复。Decoder 原调用与投影梯度保持，后续按计划迁移。
- `_rotation_cross` 直接使用 FP32 `torch.linalg.cross(..., dim=-1)`，删除叉积的乘积补偿、方向恢复、自定义 VJP/JVP。`local_to_world` / `world_to_local` 明确使用 FP32 `torch.matmul`，保持 R 的列轴约定、中心平移方向及局部/世界往返。没有改动 6D 旋转单位化/退化回退算法（R13）、参数结构、正式配置或训练目标。
- 旧公共点积极端抵消/次正规精确恢复、叉积专用高阶恢复测试退出活动测试集，改为普通 FP32 值、广播、空输入、前向 AD、一阶梯度及列轴投影测试；仍传入 `right_tail` 的 Decoder 真实关系、低字联合投影和普通梯度测试保留。
- 32 项直接相关 CPU 测试通过（24 项 `foundation_geometry`，另 8 项 Decoder/历史投影测试）；覆盖普通 dot/cross 前后向、Forward AD、局部/世界矩阵投影、真实 Decoder tail 路径及历史关系梯度。全量 `incremental_decoder` 未完整运行；探索性运行中，两个依赖 R08 旧极端四角均值行为的历史用例仍失败（`test_history_corner_mean_finite_and_d4_consistent` 与 `test_history_corner_signed_mean_reaches_real_history_projection`），属于既有 R08 原生池化契约的测试清理范围，不归因或改动于本轮。
- 使用 `diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation` 完成真实 CPU smoke：`status=completed`，`sample_004`（64 有效点、1 参考板）与 `sample_005`（3 有效点、2 参考板），2 次 backward、1 次 AdamW update、Weight EMA 更新；总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`。生成按要求跳过。环境为 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，CUDA 不可用。
- R12 普通点积/叉积不再承诺极端取消、次正规数和位级结果恢复；仍带 `right_tail` 的旧 Decoder 路径是明确的过渡保留项。目标 CUDA/BF16、正式容量、真实数据学习及自主 EOS 待统一验证。

## R11 实际施工结果

- `geometry.spatial_norm` 在共享 `fp32` 上下文中直接执行 `torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=keepdim)`；`_spatial_squared_norm` 执行 `delta.float().square().sum(dim=-1)`。保持原末轴归约、keepdim、FP32 输出、可微坐标和正常零距离的原生零梯度；距离不加 epsilon、截断或额外数值恢复，无效 edge 仍由原调用方清零。
- 删除公共 `_SpatialNorm`、`_SpatialSquaredNormForwardAD` 与平方范数专用方向归约分支。仅保留损失仍依赖的 `spatial_norm_half_units`、`_scaled_norm_parts`、`_norm_vjp` 及对应半单位辅助至 R24，公共距离不调用旧路径。普通 FP32 路径不再承诺极端坐标或切向量的位级恢复，也不保证超出 FP32 平方中间量范围时仍可恢复距离。
- CGC 继续用原分块 `ContinuousGeometry` 构造 live U 的相对向量、距离描述与直接平方距离，保持各尺度、缓存和反向图。Attention、Decoder 历史关系、KNN edge 和 Observation 插值通过原接口使用新范数；KNN 配置模式、现有邻居选择与低字 key、mask、半径及统计仍按原逻辑，后续 R39–R40 再迁移。未改变参数注册、权重形状、模型结构、正式配置、损失或数据契约。
- 直接依赖旧公共范数极端 JVP/次正规方向的专项退出；普通 FP32/BF16 数学、重合与近重合、空轴、实际连续参考点梯度、GC/插值、注意力缓存/padding、历史关系及饱和距离核的用例按新契约同步，仍被旧损失和其他后续算子使用的独立专项保留。
- 本轮 Linux 环境的 Python 3.12.16 与系统 Python 3.13.5 均无法导入 `torch`（`ModuleNotFoundError`）。改动 Python 文件的语法编译与 Git diff 检查通过；实际相关单元测试、CPU smoke optimizer update、CUDA/BF16 和整网训练均未运行。R01–R10 历史 CPU 更新结果仍有效于各自版本，不外推至 R11。必要检查与共用诊断命令见 `DEFERRED_VALIDATION.md`，按用户要求后续集中验证。

## R10 实际施工结果

- `fp32_gate_affine` 以显式关闭 autocast 后的 FP32 `score * scale + bias` 实现，保留合法广播与独立 scale/bias 梯度。`fp32_complementary_gate_fusion` 直接使用 FP32 sigmoid 和 `(1-g)*A+g*B`，保留两个特征分支梯度、标量及空 token 轴，不再建立堆叠消息工作区。两个函数保留 `valid` 兼容关键字；真实 padding 仍由原调用方隔离，仿射的 bias 不额外屏蔽。
- 移除公共门控专用 `_GateAffineVJP`、`_ComplementaryGateVJP`、前向 AD 分支、候选选择和专用融合方向整数恢复。仍由 Geometry EMA / contraction 使用的私有参数 VJP、联合 logit VJP 及其低字辅助保留到 R47–R48；新公共路径不调用它们。
- `GroupResidualGate` 保留 MLP、门初值、隐藏宽度、组内 sigmoid 系数、特征 autocast 及原禁用/掩码语义，改用分组 view/broadcast 而非整通道重复 gate；不改变 CA/Decoder 2sigmoid、参数注册、正式配置或损失。
- 11 项直接相关 CPU 测试通过（9 项普通公式与实际集成、2 项留存 Geometry EMA 私有反向的实际集成）。7 项直接要求已退役公共极端精确恢复的历史用例退出活动测试集，新增 3 项普通功能用例。全套历史测试未运行。
- 实际 CPU smoke 完成 1 次 AdamW/Weight EMA update，2 次 backward；总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.28040754795`，与 R01–R09 相同。CUDA 不可用，目标 GPU/BF16、正式容量、真实学习、自主 EOS 待统一验证。

## R09 实际施工结果

- `fp32_weighted_sum` 与 `_weighted_product_reduction` 已回归普通 FP32 广播、乘法和 `sum`；`_FP32WeightedSum` 自定义 autograd 包装及其专用联合 JVP/VJP 计算已删除。输入权重/消息按 FP32 计算，输出为 FP32；保留 `[..., K] × [..., K, C] -> [..., C]`、广播 batch 维、非连续张量、空邻域和普通双线性一阶/前向梯度。调用方仍负责 mask 与无效项占位。
- Geometry EMA 的互补门 VJP 仍通过共享 `_weighted_sum_weight_vjp` 获得普通 FP32 通道点积；其余门控/几何旧辅助不在本轮提前迁移。未改变参数注册、模型结构、正式配置、消息布局或训练目标。
- 新增普通公式测试覆盖 FP32/BF16 输入、输出精度、权重/消息梯度、前向 AD、广播与非连续输入、空 item 轴；`TestComponents` 现存 37 项通过，另 1 项 Structure Memory 禁用门/空观测集成测试通过。12 项只断言旧极端整数积、次正规数尾部或 cancellation recovery 的历史专项已从活动测试集退役，Git 历史仍可追溯。
- CPU smoke 实际完成 1 次 AdamW/Weight EMA update、2 个 micro-batch：loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.28040754795`，与 EC-351–358 记录一致。生成跳过；CUDA 不可用，目标 CUDA/BF16、正式容量、真实数据学习及自主 EOS 仍待统一验证。

## R08 实际施工结果

- `masked_mean`、`zero_masked_mean`、`four_corner_mean` 与 `masked_mean_std` 恢复直接 FP32 原生归约。实际有效数 clamp 到至少 1；无效 token 在归约前清零；标准差按总体中心化范数除以 `sqrt(count)`。空 mask、零长度 token 轴、单 token 和常量行不产生除零，native `vector_norm` 在零方差处提供有限零次梯度。有效位置的 NaN/Inf 不会被伪装成 padding。
- ECA 仍读取 masked mean，MLP CA 仍读取 mean + population std；2sigmoid、valid 行屏蔽、参数键、初始化及组维不变。HistoryEncoder 四角点、Geometry EMA 分组、Structure/Observation 与 GC 邻域池化保持既有调用接口。移除池化专用整数 mean/std 精确舍入、selected VJP/JVP 和联合高阶恢复；保留仍服务几何/softmax/contraction 的 radix 辅助。
- 14 项直接相关 CPU 测试通过，包括普通前后向、BF16 autocast 下 FP32 统计、空 mask/零长度轴/零方差、padding 非有限隔离、count 广播、GC rank-five 和 Geometry EMA grouped pooling、ECA/MLP CA、HistoryEncoder 四角点与真实几何梯度，以及仍被空间范数使用的 radix helper。未运行全部历史测试。
- 真实 CPU smoke 完成 1 次 AdamW/Weight EMA update：`sample_004`（64 有效点、1 参考板）和 `sample_005`（3 有效点、2 参考板），2 次 backward；总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`，与 R01–R07 一致。生成明确跳过。CUDA 不可用；目标 CUDA/BF16、正式容量、真实数据学习与自主 EOS 仍待统一验证。

## R07 实际施工结果

- `components.fp32_softmax` 使用原生 `torch.softmax`、局部 FP32 精度上下文及普通 autograd，移除无其他消费者的 `_FP32Softmax` 自定义反向/JVP 包装。原权重维度、FP32 输出及普通前向概率不变；不再承诺公开普通 Softmax 的极端位级梯度残差恢复。
- `masked_softmax` 先用布尔 mask 隔离非法位置，再将全无效行的 logits 置为有限零值，原生 Softmax 后清零无效权重和梯度。支持实际 GC 分组广播、低秩广播 mask 与非末轴/空 key 轴；使用紧凑 mask 与广播 view，避免为分组先复制整份掩码。真实有效位置的非有限值不被掩盖。`zero_invalid`、`gather_tokens` 已满足原生、安全清零和直接批量索引要求，保留实现并明确调用方的 padding 安全索引责任。
- `_softmax_jacobian_action` 及仍服务 GC/CGC、Geometry EMA、旧 contraction 的私有残差修复暂留相应迁移轮；不改变原生 SDPA、逆距离插值、GC 分母、池化、消息归约或门控数学，不更改参数结构及正式配置。
- 14 项直接相关 CPU 测试通过（10 项普通/实际功能、4 项仍使用的私有辅助测试，无失败、无跳过）；实际 CPU smoke 完成一次 AdamW/Weight EMA 更新，loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`，与 R01–R06 记录一致。本轮未重新执行整网 strict 加载对照或全套历史测试；生产变更未增加或改变参数注册。目标 CUDA/BF16、正式容量、真实学习与自主 EOS 待统一验证。

## R06 实际施工结果

- `components.MLP` 统一普通前向与 GC/CGC 分解首层后的顺序执行；移除每次前向的 ModuleList 切片和 PredictionHeads 另写的隐藏层循环。末层默认线性且无 Dropout；五个预测 Head 构造时明确指定 `final_fp32=True`，包括空隐藏列表的单 Linear，保持 BF16 隐层与 FP32 输出边界。参数注册、初始化、`first`/`last` 和既有权重键不变。
- `feature_stack` 保持空列表恒等；SwiGLU 只保留一套投影、SiLU 乘积、Dropout 和输出投影执行逻辑，保留真实 padding 的输入/双支路/输出隔离。保留 GC 共享首层投影与已掩码几何、Attention 最终 mask 直接构造，避免重复的大尺寸分配。LayerScale 保持独立可学习逐通道比例；DropPath 每次调用按样本独立抽取、存活率缩放，eval/零概率直接恒等，原生 mask 令丢弃分支贡献严格为零。未改变残差顺序、模型架构、正式配置或训练目标。
- 11 项直接相关 CPU 测试通过（0 失败、0 跳过）。EC-355 与 EC-356 同 seed=356 smoke 模型 1387 个 state_dict 键的顺序、形状、dtype、初值一致，995171 个参数，旧权重 strict=True 加载成功。真实 CPU smoke 完成一次 AdamW/Weight EMA 更新，总 loss `0.4004482925`、Plate `0.2877392918`、EOS `1.1270900369`、grad_norm `0.2804075480`，与 R01–R05 一致。
- 未运行全套历史测试；目标 CUDA BF16、正式容量、真实学习及自主 EOS 保留统一验证。

## R05 实际施工结果

- Encoder Stem/Transition GC、GRC、Observation Memory、Structure Encoder/Memory 与增量 Decoder 的归一化全部直接使用 `nn.LayerNorm`；默认 `eps=1e-5`、末轴维度、affine 初始化、`weight`/`bias` 路径、原生 dtype/autocast 与可关闭 output norm 保持。`components.RangeSafeLayerNorm` 仅为兼容导入别名，不再提供第二套归一化实现。
- 删除归一化专属径向/常量行恢复、二进制工作尺度、参数梯度补偿与自定义 VJP/JVP；保留 Encoder、Observation Memory 和跨记忆无有效 key 等路径原有输入/输出 mask。Structure 固定查询均有效；未修改几何 U、残差顺序、缓存、checkpoint、其他旧算子、正式配置或训练目标。
- 直接相关 7 项 CPU 测试通过，包括普通/常量/小方差及可选 affine、FP32/BF16、真实 fine/coarse padding、Encoder/Structure/Decoder 联调及冻结 Decoder。相同 seed=355 的旧/新 smoke 模型 1387 个 state_dict 键、形状、dtype、初值一致，strict 加载成功（31 个原生 LayerNorm）。真实 CPU smoke 完成一次 AdamW/Weight EMA 更新，loss 与 grad_norm 同 R01–R04 一致。
- 旧归一化极端恢复与混合高阶 AD 不是本计划继续提供的契约；22 个直接归一化专项由 2 个普通数学和真实记忆的测试取代，未运行全套历史测试。目标 CUDA BF16、正式容量、真实学习与生成仍待统一验证。

## R04 实际施工结果

- `components.py` 的 Softplus、Tanh、Sigmoid、SiLU 和 exact GELU 回到原生 PyTorch 前向及普通一阶反向；配置激活使用无参数原生 Module。移除五个专用 autograd.Function 及无消费者的 Tanh/SiLU/GELU 补偿函数；兼容函数名仍可用，但不再执行旧补偿。
- GC/CGC 几何核、GC 边权、GRC、GroupResidualGate、CA、Decoder ChannelGate、SwiGLU 和连续 U 更新接入原生激活；正尺寸仍为 FP32 Softplus + floor，EOS 普通 Softplus 路径同样迁移。原有 mask、BF16/FP32 边界、GELU `approximate="none"`、MLP 最后一层、参数初始化和 state_dict 键/形状不变。
- 尚被 EOS direction、Geometry EMA 互补融合以及旧池化/归约使用的私有辅助保留，按相应后续轮迁移；本轮不改变其独立融合、归约或损失数学，不提前实施 R05/R06。原生饱和产生的零导数是本计划预期，不再承诺极端尾部/驻点补偿或混合高阶 AD。
- 17 项直接相关 CPU 测试通过（包括普通/饱和输入、FP32/BF16、真实 GC/CGC/门控、增量缓存、N+1 反向和冻结 Decoder）。相同 seed 的 EC-353/EC-354 smoke 整网初始化逐张量相同，1387 个 state_dict 键严格加载成功。真实 CPU smoke 完成一次 AdamW/Weight EMA 更新；目标 CUDA、正式容量及真实学习待验证。

## R03 实际施工结果

- `_precision.py` 统一每个样本的 BF16/FP32 autocast 与局部关闭 autocast 的边界；训练、生成、几何及模型原有 FP32 操作均使用同一上下文，保持显式 dtype 转换、默认权重缓存与 CPU float64 评价。
- 激活 checkpoint 由整网 training 状态、运行开关与 grad-enabled 控制；退出私有 forward AD level 探测。原生非重入重算与 RNG 保存保持不变，冻结的 eval 子模块仍可在训练根模块下传递输入梯度并按请求重算。独立推理关闭重算。
- 保留分块、固定 K/V、共享结构几何、历史缓存和显式 live 输入。替换两个专门要求 checkpoint+forward AD 的旧用例为普通反向用例；不再承诺 checkpoint 下 JVP/混合高阶 AD。其余历史数学实现留到对应施工轮。
- 7 项直接相关 CPU 测试通过，包括真实 N+1 监督 FP32/BF16、冻结 Decoder、RNG、分块重算、双记忆以及受控 EOS 生成。CPU smoke 一次真实 update 的 loss 与 grad_norm 同 R01/R02 一致；目标 CUDA、正式容量及学习效果仍待验证。

## R02 实际施工结果

- 配置字段的类型与范围检查合并；只在模型配置完成后检查跨字段结构关系，保持本地覆盖规则。
- 阶段解析不再反复验证整网；有效 loss 在阶段解析边界检查，阶段配置互相独立。
- checkpoint 已保存字段必须完整，不补齐部署默认值；正式默认 YAML 与原规范保持不变。
- 15 项配置测试及 2 项相关 checkpoint 测试通过。CPU smoke 实际完成 1 次 AdamW / Weight EMA 更新，总 loss `0.4004482925`，Plate `0.2877392918`，EOS `1.1270900369`，grad_norm `0.2804075480`，与 R01 记录一致。
- 本轮未测试 CUDA、BF16、真实数据或自主生成；未改变正式模型和训练数学。

## R01 实际训练基线

- 命令：`python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"`。
- 环境：Linux x86_64、Python 3.13.5、PyTorch 2.10.0+cpu、NumPy 2.3.5、SciPy 1.17.0；CUDA 不可用。
- 配置：Smoke stage、FP32、batch size 1、accumulation 2、AdamW lr `0.0002`、Weight EMA enabled。
- 数据：人工数据库 `rgformer_construction_fixture_v1`，共 5 条记录；本次抽到 `sample_004`（64 有效点、1 块参考板）和 `sample_005`（3 有效点、2 块参考板）。
- 结果：1 次 global update、2 个 micro-batch、2 次 sample draw；总 loss `0.4004482925`，Plate `0.2877392918`，EOS `1.1270900369`，grad_norm `0.2804075480`（低于 `grad_clip=1.0`，未触发缩放）；`clip_grad_norm_` 调用完成，AdamW step 与 Weight EMA 均已执行。更新区间耗时 `2.414 s`。
- 诊断 `status=completed`。生成按要求跳过；该结果不证明 EOS 学习、收敛、目标 CUDA 或正式容量可用。原始诊断输出保留在本机 ignored `runs/`，不进入施工包。

## 代码功能覆盖

当前源码已包含以下主要功能模块：

- TXT/JSON 与只读 SQLite 数据读取、采样、Dataset/DataLoader。
- 板件几何、旋转参数化、角点和空间邻域计算。
- GC/CGC/GRC、Geometry EMA、层级 Encoder、Observation/Structure 双记忆。
- 增量自回归 Decoder、五个预测 Head 和完整跨步梯度路径。
- D4 等价几何、全局 Hungarian 匹配、Plate/EOS 监督。
- AdamW、梯度累积、Weight EMA、多阶段训练入口。
- 自主生成、固定集合几何评价、best/last checkpoint。
- 独立推理、JSON/PLY 导出和性能诊断入口。

以上表示代码中存在相应实现，不等于所有路径已在目标环境通过，更不等于真实训练已收敛。

## 最近实际证据

| 版本 / EC | 实际结果 | 尚未证明的内容 |
|---|---|---|
| v4.1.401 / EC-401 | Stem/Transition/GRC 的实际分支与同容量计划收敛；真实 CPU AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS 与既有部署 |
| v4.1.408 / EC-408 | 原生 FP64 局部坐标、有限矩形与三轴材料残差、三数组 bank；118 项 CPU 评价功能方法通过 | 真实工业评价 RSS/时间、目标环境与既有部署/学习验收 |
| v4.1.415 / EC-415 | 统一自主生成提交边界、增量状态、同步及取消/超时；34 CPU 通过、2 CUDA 跳过 | 目标 Windows/CUDA、真实长序列及工业自主 EOS、部署 |
| v4.1.421 / EC-421 | 真实 update/生成粗粒度测量与可选 SDPA；22 项直接 CPU 功能通过、2 CUDA 跳过，原 smoke update 完成。 | 目标 CUDA 时序/峰值、正式容量及工业学习 |
| v4.1.423 / EC-423 | 删除无人消费的数学壳、静态几何 forward AD 特判；12 项直接 CPU 功能通过，实际两样本 AdamW/EMA update 完成。 | 目标 Windows/CUDA、正式容量、真实数据/学习及已有部署待验 |
| v4.1.422 / EC-422 | 四入口共用参数/帮助/版本/错误；中文空格路径、真实 CPU 小容量训练、迁移部署/评价导出；29 项直接功能通过。 | 目标 Windows/CUDA、真实依赖安装/事件/读回、正式容量及工业学习 |
| v4.1.420 / EC-420 | 真实小训练日志/终端及共用标量投影；12 项直接功能测试通过、2 TensorBoard 跳过。 | 真实 TensorBoard event、目标 Windows/CUDA 与工业学习 |
| v4.1.419 / EC-419 | 原生 FP64 PLY 顶点、共用有界写入、退役最后精确 dyadic 辅助；30 项直接 CPU 功能方法通过。 | 第三方 PLY、目标 Windows/CUDA、实际工业导出资源与部署 |
| v4.1.418 / EC-418 | 共用私有文件与目录归属、独立原子提交；24 项直接 CPU 功能方法及 3 项最终复测通过。 | 目标 Windows 文件系统、CUDA、工业权重及部署 |
| v4.1.417 / EC-417 | schema-2 配置/状态校验收敛；21 项 CPU 功能测试、EC-350 未训练同结构权重严格往返通过。 | 目标 Windows/CUDA、正式训练权重与工业部署 |
| v4.1.416 / EC-416 | 独立推理主路径、严格共用 JSON、有界联合导出；31 项直接 CPU 功能测试通过，目标实机与工业学习待统一验收。 | 目标 Windows/CUDA、真实工业部署、第三方 PLY |
| v4.1.414 / EC-414 | 统一评价事务、原位 raw 恢复、独立权重评价、取消与诊断边界；30 CPU 通过、1 CUDA 跳过 | 目标 Windows/CUDA、真实工业评价及部署 |
| v4.1.413 / EC-413 | 固定 K 有序槽位、普通 FP64 统计、真实 EOS/非空成功及距离 null、严格 best 顺序；17 CPU 通过、1 CUDA 跳过 | 真实工业整评价及目标环境、正式学习/部署 |
| v4.1.412 / EC-412 | 原生 FP64 完整体积及首覆盖计数加权归约；80 项直接 CPU 评价方法通过；IoU 不参与 best | 真实工业完整评价时间/RSS、目标环境及既有部署学习 |
| v4.1.411 / EC-411 | 原生 FP64 三轴 inclusive 成员、统一 AABB、固定小块 any 与单一有界源缓存；77 项直接 CPU 评价方法通过 | 真实工业材料评价耗时/RSS 与 R62 后统一验收，目标环境/既有部署学习 |
| v4.1.410 / EC-410 | 标准 FP64 中点面积积分、双向距离、原始参考直径归一化与失败边界；95 项直接 CPU 评价方法通过 | 工业完整评价 RSS/时间、目标环境与既有部署/学习验收 |
| v4.1.409 / EC-409 | 统一线性表面变换 bank、保守 AABB、平面 tile 与有界精确最小值；93 项 CPU 评价方法通过，1024 板 g=16 合成方向完成 | 真实工业评价 RSS/时间、目标环境与既有部署/学习验收 |
| v4.1.407 / EC-407 | FP64 参数 bank 与原生参考直径、单层有界保守筛选，26 项直接 CPU 功能方法及 700/4099 板件对照通过 | 真实工业板数/RSS/完整评价时间与既有目标环境验收 |
| v4.1.406 / EC-406 | 整网统一编码、独立 checkpoint 与五 FP32 Head；18 CPU 用例通过，旧权重 strict-load 与默认构造成功，真实双样本 update 和 100 次单样本学习复验 | 目标 CUDA/BF16、正式容量实际运行、工业学习与既有部署 |
| v4.1.405 / EC-405 | BOS 左填充、函数式输入缓存、step 元数据与双记忆 mask 共享；完整六残差/跨步梯度；23 项 CPU 功能用例通过及真实 AdamW/EMA update | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS 与既有部署 |
| v4.1.404 / EC-404 | 历史七维关系直接 FP32、旧 tail 退役、D4/BOS/完整跨步梯度；23 项相关 CPU 功能方法通过，真实 CPU AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS 与既有部署 |
| v4.1.403 / EC-403 | Structure Encoder 单一残差层序、有效几何消费者及 live U/观测输入复用；14 项相关 CPU 功能方法通过，真实 CPU AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS 与既有部署 |
| v4.1.402 / EC-402 | 观测记忆采样、原生分块逆距离/零距离与精确索引投影；真实 CPU AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS 与既有部署 |
| v4.1.384 / EC-384 | 共享严格 JSON、连续区间加精确集合、训练 FP32/评价 FP64 分块；45 项相关 CPU 测试和实际 smoke update 完成 | 真实大型/乱序参考供数、Windows/CUDA、正式容量及真实学习 |
| v4.1.395 / EC-395 | 原生分块 CGC 连续描述、固定尺度 bank、live U 同层复用及不可变 checkpoint 输入；12 项 CPU 用例及真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业学习 |
| v4.1.396 / EC-396 | 原生 FP32 CGC 邻边 softmax、乘权消息及尺度门；15 项 CPU 用例及真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业学习 |
| v4.1.394 / EC-394 | 原生 GC 多尺度门与统计/输出融合、静态有效数与固定描述复用；29 项 CPU 用例及真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业学习 |
| v4.1.393 / EC-393 | 原生 GC Gaussian/sigmoid 权重、EPS 分母与 mask；14 项 CPU 用例及真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业学习 |
| v4.1.392 / EC-392 | 原生 FP32 核/位置消息、无效边隔离、共享组及普通一阶梯度；14 项 CPU 用例和真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业学习 |
| v4.1.391 / EC-391 | 原生动态仿射、点级预投影、BF16/FP32 与普通一阶梯度；9 项 CPU 用例和真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业学习 |
| v4.1.390 / EC-390 | 原生 FP32 局部 RMS 与总体协方差、全样本半径/静态前缀复用；21 项相关 CPU 用例和 SQLite 双样本 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、工业数据及学习 |
| v4.1.389 / EC-389 | 原生分块 FP32 KNN/topk、共享 GC/Observation 查询与真实相对距离；20 项 CPU 功能及真实 smoke update 完成 | 目标 CUDA/BF16、正式容量、工业资源与真实学习 |
| v4.1.388 / EC-388 | 只读 SQLite 首次连接复用与绑定 reader、训练/评价 Dataset 分离、错误身份与独立 DataLoader；24 项相关 CPU 功能及真实 smoke update 完成 | 目标 Windows/CUDA、真实工业供数与 worker RSS/吞吐、正式容量、真实学习 |
| v4.1.387 / EC-387 | 共用训练缓存、spawn 归属、稀疏边界双流及跨块标量；23 项相关 CPU 功能及真实 smoke update 完成 | 目标 Windows/CUDA、真实工业缓存命中与 worker RSS/吞吐、正式容量、真实学习 |
| v4.1.386 / EC-386 | 共享容量/种子/padding、独立设备补点与大 CPU run 路径；17 项相关 CPU 功能及真实 smoke update 完成 | CUDA 补点与层级采样、真实工业扫描资源、正式容量及真实学习 |
| v4.1.385 / EC-385 | 稳定数值排序、普通距离代表点与有界长 run；14 项相关 CPU 功能及真实 smoke update 完成 | 真实工业扫描排序/RSS/吞吐、Windows/CUDA、正式容量及真实学习 |
| v4.1.383 / EC-383 | 原生流式 TXT 读取、严格三列与分块 FP32 有限性检查；10 项相关 CPU 测试通过，实际 smoke update 完成 | 真实大扫描供数、Windows/CUDA、正式容量及真实学习 |
| v4.1.382 / EC-382 | 训练热路径收尾；独立 S=1 人工样本 100 次真实 AdamW/EMA 更新，第 40–100 次观察正常非空自主 EOS，C/Q/F=1/1/1 | 真实工业数据泛化、变长自主 EOS、目标环境和默认容量 |
| v4.1.381 / EC-381 | 阶段配置、单次初始化与共享 run 生命周期；22 项 CPU 相关测试、真实多阶段和 smoke update 完成 | 目标 CUDA/BF16、跨设备 EMA、正式容量、真实学习、自主 EOS、event/PLY、部署 |
| v4.1.380 / EC-380 | 训练资源生命周期；9 项 CPU 功能测试、实际 smoke update 完成 | Windows/CUDA worker/显存、正式容量、真实学习、自主 EOS、event/PLY |
| v4.1.379 / EC-379 | 原生标量 warmup/cosine、实际窗口/阶段计数及 FP64 指标归约；8 项直接相关 CPU 测试及真实 CPU smoke update 完成 | 目标 CUDA、正式容量、真实学习、自主 EOS、event/PLY、部署 |
| v4.1.378 / EC-378 | 原生 FP32 Weight EMA、删除专用整数/极端补偿；11 通过、1 CUDA 跳过，真实 CPU smoke 与评价/权重往返完成 | 跨设备 CUDA EMA、正式容量、真实学习、自主 EOS、event/PLY、部署 |
| v4.1.377 / EC-377 | 删除每步全状态扫描，原生 step 异常不计数/EMA/发布；7 项直接相关 CPU 测试最终通过，实际 CPU smoke update 完成 | 目标 CUDA、正式容量、真实学习、自主 EOS、真实 event/PLY |
| v4.1.376 / EC-376 | 实际样本平均、原生 L2 裁剪及异常不 step；14 项直接相关测试通过、1 TensorBoard 跳过，实际 CPU smoke update 完成 | 目标 CUDA、正式容量、真实学习、自主 EOS、真实 event/PLY |
| v4.1.375 / EC-375 | 原生 AdamW 六组、冻结/解冻及矩状态继承/reset；7 项直接相关测试与实际 CPU smoke update 完成 | 目标 CUDA、正式容量、真实学习、自主 EOS |
| v4.1.374 / EC-374 | 正式 N+1 损失闭环，FP32/BF16 checkpoint 跨步梯度，71 项相关测试通过、1 CUDA 跳过及实际 CPU smoke update | 目标 CUDA、正式容量、真实学习、自主 EOS |
| v4.1.373 / EC-373 | 原生平衡 ADD/EOS、独立 stage 系数与唯一总损失；48 项相关测试通过、1 CUDA 跳过、实际 AdamW/EMA update 完成 | R24 闭环及旧辅助施工；目标 CUDA、正式容量、真实学习、自主 EOS |
| v4.1.372 / EC-372 | 原生 FP32 选中 Plate mean 与阶段系数、脱图指标；15 项相关 CPU 功能测试及一次实际 AdamW/EMA update 完成 | R23–R24 EOS/旧辅助施工；目标 CUDA、正式容量、真实学习、自主 EOS |
| v4.1.371 / EC-371 | 共享普通 FP32 pair/D4，脱图选择及四角 live 重算；48 个相关测试通过，1 CUDA 跳过，2 个 EOS 旧测试方法在原版复现失败；实际 AdamW/EMA update 完成 | R22–R24 独立集合/EOS/旧辅助施工；目标 CUDA、正式容量、真实学习、自主 EOS |
| v4.1.370 / EC-370 | 全局一次 Hungarian、二维有界 FP32 代价、512 板 host float64 存储及阶段工作区收敛；19 项相关 CPU 检查最终通过，实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、真实长序列资源、正式容量、真实学习、自主 EOS；R21–R24 继续损失迁移 |
| v4.1.369 / EC-369 | 共享原生 FP32 厚度代价及 live 阶段反向、真实 h0、权重 0 与原尺度 MAE；25 项相关 CPU 检查及实际 AdamW/EMA update 通过 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；剩余匹配和阶段辅助按 R20–R24 迁移 |
| v4.1.368 / EC-368 | D4 直接四项均值/min、选中 live gather/重算、普通 corner+thickness；26 项相关 CPU 功能/过渡测试及实际 AdamW/EMA update 通过 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；厚度、阶段和旧方向按 R19–R24 迁移 |
| v4.1.367 / EC-367 | 原生 FP32 径向 SmoothL1、实际 D4 live 重算及阶段角点普通反向；20 项直接功能测试、8 项过渡测试及实际 AdamW/EMA update 通过 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；剩余损失辅助按 R18–R24 迁移 |
| v4.1.366 / EC-366 | Plate/预测元数据与有限值 guard 集中；50 项相关 CPU 测试及一次实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；旧损失辅助按 R17–R24 迁移 |
| v4.1.365 / EC-365 | 普通 FP32 中面/完整厚度实体角点、D4 历史几何与 live 梯度；30 项相关 CPU 测试通过、实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；完整历史测试未运行，损失旧辅助按 R17–R24 迁移 |
| v4.1.364 / EC-364 | L/W/h 原生 FP32 合并参数化与稳定尺寸初始化；10 项相关 CPU 测试通过、实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；完整历史测试未运行 |
| v4.1.363 / EC-363 | DESIGN 6D 旋转原生 FP32 单位化/回退/正交化；27 项相关 CPU 测试通过、实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；完整历史测试未运行 |
| v4.1.362 / EC-362 | 原生 FP32 点积、叉积与投影；32 项相关 CPU 测试通过、实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习；Decoder tail 暂留 |
| v4.1.361 / EC-361 | 原生 FP32 欧氏/平方距离及 live 连续参考几何；修改文件语法检查通过，代码完成 | 当前无 PyTorch，相关运行测试、CPU smoke update 未运行；目标 CUDA/BF16、容量、真实学习、自主 EOS 待统一验证 |
| v4.1.360 / EC-360 | 原生 FP32 门控仿射/互补融合及紧凑分组残差门；11 项相关 CPU 测试通过，实际 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实学习、自主 EOS；Geometry EMA 私有反向及 contraction 留 R47–R48 |
| v4.1.359 / EC-359 | 原生 FP32 加权消息乘积归约，删除专用 autograd/JVP/VJP；普通公式前后向/AD 专项通过，真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、真实数据学习、自主 EOS；旧 contraction 内部迁移待后续轮次 |
| v4.1.358 / EC-358 | 原生 FP32 mean/population std/四角池化与 CA；14 项直接相关 CPU 测试通过，真实 AdamW/EMA update 完成 |
| v4.1.357 / EC-357 | 原生 FP32 Softmax、全空与广播 mask；14 项 CPU 相关测试通过，真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、自主 EOS 学习、真实数据 |
| v4.1.356 / EC-356 | 统一 MLP/FFN 与 FP32 预测末层；11 项 CPU 相关测试通过；EC-355 smoke 权重 strict 加载成功，真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、自主 EOS 学习、真实数据 |
| v4.1.355 / EC-355 | 原生 LayerNorm；7 项 CPU 相关测试通过；EC-354 smoke 权重 strict 加载成功，真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、自主 EOS 学习、真实数据 |
| v4.1.354 / EC-354 | 原生激活；17 项 CPU 相关测试通过，旧整网 smoke 权重 strict 加载成功，真实 AdamW/EMA update 完成 | 目标 CUDA/BF16、正式容量、自主 EOS 学习、真实数据 |
| v4.1.353 / EC-353 | 共享精度上下文、普通反向 checkpoint；7 项 CPU 相关测试通过，真实 smoke update 完成 | 目标 CUDA/BF16、正式容量、自主 EOS 学习、真实数据 |
| v4.1.352 / EC-352 | 配置与阶段边界收敛；17 项直接相关测试通过；CPU smoke 再次完成真实 update | 目标 Windows/CUDA、正式容量、真实学习、生成 |
| v4.1.351 / EC-351 | CPU smoke 真实完成 1 次 optimizer update；2 个样本抽取，AdamW 与 Weight EMA 均执行 | 单样本学习、EOS、目标 CUDA、正式容量及真实数据效果 |
| v4.1.350 / EC-350 | CPU 上 512 板件匹配路径对照；相关测试 10 项通过，0 失败、0 跳过 | 目标 CUDA 峰值显存、D2H 开销和真实训练吞吐 |
| v4.1.349 / EC-349 | 合成大参考数据集重复读取实验；相关数据测试 42 项通过 | 真实工业库命中率、DataLoader 供数和端到端吞吐 |
| v4.1.348 / EC-348 | 相关测试 21 项通过、2 项因 TensorBoard 依赖缺失跳过、0 失败 | 真实 TensorBoard event 读回和 UI 曲线 |

详细历史记录保留在 Git 提交历史；活动 `CONSTRUCTION_REPORT.md` 只保留近期结论，不再复制旧 EC 的完整长报告。

## 环境与真实训练状态

R01–R10、R12–R55 的实际 CPU 施工环境为 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，不具备目标 CUDA 验证条件。R11 当轮环境缺少 PyTorch，未执行其全部指定距离验证；R12–R55 已在有 PyTorch 的环境执行各自相关测试和实际 CPU smoke，R11 剩余待验按 `DEFERRED_VALIDATION.md` 合并处理。

目标环境为 Windows 11 / Python 3.11 / PyTorch 2.10.0 官方 cu128 / RTX 50 系列单卡，尚需在实际设备确认安装、CUDA、BF16 和运行兼容性。

当前不能宣称以下事项已经通过：

- 目标 Windows/CUDA 正式训练与默认容量资源验收。
- 真实工业数据库供数、缓存命中率和正式训练吞吐。
- 真实工业单样本是否学会几何与 EOS（R32 已获得独立人工单样本的实际学习证据）。
- 少量真实对象的变长训练、漏板/重复板及厚度质量。
- 真实 TensorBoard event 读回、第三方 PLY 读回和完整独立部署联调。
- 正式随机训练的学习质量、收敛与泛化。

具体必要待验仅保留在 `DEFERRED_VALIDATION.md`。不再把历史极端浮点算例、重复数据审查或全部旧测试数量作为常规验收目标。

## 当前目录整理结果

- 已嵌入唯一施工方案 v4.1，替代活动目录中的旧 v3.1 方案。
- 已将活动状态、近期报告和待验事项压缩为当前有效信息。
- 旧审计清单、重复施工检查报告、旧方案及样例校验脚本退出活动目录；Git 历史仍可追溯。
- 尚有关联的历史测试源码继续保留至后续迁移轮；R08 与 R09 分别将已退役的池化、消息归约极端精确舍入/高阶 AD 专项替换为普通公式与真实调用方测试。
- `VERSION` 与 `rgformer.__version__` 已同步更新为 `4.1.423`；R73 已删除失效数学接口，正式训练和部署契约保持；实际证据见本轮记录，目标实机与工业学习待统一验收。

## 下一步：R74 / EC-424

R74 / EC-424 / v4.1.424：核心测试与文档减法，按唯一施工方案继续，不提前施工 R75。 目标实机与工业数据仍待统一验收。
