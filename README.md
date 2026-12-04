# RGFormer · 训练优先重构版

**当前版本：** `v4.1.421 / EC-421`

**下一轮：** `R72 / EC-422 / v4.1.422`

**施工计划：** `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`

RGFormer 是面向归一化工业点云与配对矩形板件参考模型的训练、评价和独立推理工程。本包以 EC-350 为功能基线，接下来按 80 轮计划精简过度工程化实现，并以真实训练和可用性为目标。

R71 将独立性能诊断收敛为真实完整 update、样本级编码/N+1 解码/反向、数据等待与传输、完整匹配代价（含所有阻塞 D2H 和 host 组装）、Hungarian、匹配后重算、AdamW、Weight EMA；自主生成仅按完整编码与守卫解码循环计时，实际尝试步数和已提交 ADD 数仍由原生成结果报告。移除 GC/CGC 包装、固定 K/V 子计时、逐 token CUDA Event、逐 tile D2H 计时及重复 loader/setup 子计时。loader 启停以 CPU interval 记录，不重置 CUDA 峰值或同步 GPU。默认无 collector、无额外 CUDA 同步或 profiler；--profile-sdpa 显式采集首个实际 decode step 及首个选定 encode/backward 的真实 CPU dispatcher SDPA 算子，不对长序列逐步开启 profiler。保留 CUDA interval 峰值/基线与粗粒度 current-stream elapsed、异常时部分 host 记录和不可用值 null；device elapsed 含可能的 host/idle 间隙，不是 kernel 总时间。保持 train/infer/learn 参数、原 stage LR 前缀、真实权重加载、匹配及学习数学、生成 guard/终止、正式配置、checkpoint/schema 和结果无覆盖语义不变。诊断 performance.json 保留顶层 schema 1，内部 timings 名称/粒度有意调整，并添加 measurement_device 与清晰测量契约。 22 项直接 CPU 功能测试通过、2 CUDA 跳过，原 smoke 完成真实一次更新；目标实机待统一验收。

R70 将训练日志收敛为一次 JSONL 事件持久化与共用 CSV/TensorBoard 标量投影；每个实际标量事件仅刷新发生变化的 CSV 与 TensorBoard，JSONL 仍逐事件刷新。正式 CLI 直接显示 run/输出目录、阶段预算、实际 global_update/总更新数、loss/loss_plate/loss_eos、grad_norm、base LR、最近评价步及 F、当次 C/Q/F 和距离、真实提交后的 last/best 路径和终止状态。普通输出不再重复打印 run_start 整棵配置或 stage_complete 明细；机器可读事件、字段、顺序和配置快照继续保留。使用原 log_every_updates 与阶段末更新频率，正式评价独立按实际更新边界记录；评价距离和 grad_norm 保留 EC-348 一致 double scalar，null 不生成伪零，真实零保留。训练计数直接转为事件字段，无事件消费者时不复制评价样本明细；保留回调快照隔离、真实 checkpoint 提交边界、启动/取消/写出失败及关闭后才记录 run_complete。终端为辅助显示，普通输出流失效不撤销持久日志或已提交权重。网络、训练数学、正式评价、配置、CLI 参数和 checkpoint schema 不变。12 项直接 CPU 功能测试通过，2 项真实 TensorBoard event 读回因缺依赖跳过；目标实机待统一验收。

R69 将矩形中面与实体 PLY 顶点统一为原生 NumPy FP64 列轴公式 `c + R @ local_corner`，使用原始半长宽和半厚度、固定循环角点次序及全局板索引；删除顶点候选扫描、低字/精确 dyadic 恢复，并物理移除最后一个消费者已迁移的 `rgformer/_fp64_words.py`。独立 PLY 与联合 JSON/PLY 共用顶点块、面块及 header 构造，无色连续 little-endian FP64 XYZ 直接写入，颜色按板广播至 packed RGB 字段，面模板使用 int32、直接写入 packed 面索引字段，不另建完整 int64 索引块或序列化 bytes 副本。保持 4096 板/点数值分块、联合导出每块 CPU FP32 Plate 仅提升一次、原参考 FP64、原全量 XYZ 的顺序/重复点/已存 FP32 值（包括 signed zero）、真实序列化坐标有限性、8 顶点 12 外向三角面及 4 顶点 2 中面三角面、空网格、可选颜色及可视化、R68 私有暂存/逐文件独占发布及原失败分类。网络、生成、正式评价、JSON schema、配置和 CLI 不变。30 项直接 CPU 功能方法通过；第三方 PLY 与目标实机待统一验收。

R68 新增内部 `_publication.py`，将 checkpoint、单文件 JSON/PLY、暂存全量 XYZ 与联合导出共用唯一的同目录私有文件、flush/fsync/关闭、显式提交及失败释放路径。首次发布及所有独立结果使用 Windows 独占 rename / POSIX 独占 hard-link，自有 last/best 后续更新使用 os.replace；不删除竞争文件，联合导出全部私有文件准备完毕后按顺序逐文件提交。训练与独立评价/推理共用先独占标记、后核对目录的策略：训练永久保留 run_id owner、拒绝非空目录；独立评价和推理保留各自临时命名空间、检查全部保留文件名（含可选文件和悬空链接）、释放标记，不自动夺取遗留标记。正式评价一次验证每个拟保存的实际 schema-2 payload，避免 last 重复校验；best/last 各自提交，真实提交后立即更新所有权、best 排名或 last_update，再发 checkpoint_saved，日志失败不撤销已提交文件。取消检查保留在序列化前与关闭后提交前，未完成评价不得更新 best，已提交的 best 不因后续 last 取消而撤回。正式配置、网络、数学、评价规则、schema、CLI、JSON/PLY 几何内容和训练恢复边界均不改变。24 项直接 CPU 功能测试通过，3 项最终复测通过；目标 Windows/CUDA 和真实工业训练部署待统一验收。

R67 统一 schema-2 保存与校验的自包含配置字段投影，固定字段继续由类型/范围/结构约束直接验证，取消对完整 config 和来源树的重复通用递归检查，扩展评价指标仍须为有限普通元数据。raw 与 EMA 均验证，EMA 在同一张量遍历内核对 raw 参数名、形状及 dtype；严格加载前仍核对实际网络参数/buffer 形状和 dtype，拒绝 PyTorch 隐式类型转换，普通 dict 不再额外浅复制。保留 CPU weights-only、按序列化类型选择、last 默认 raw/显式 EMA、best 固定 weights、未选状态释放、CPU RNG 隔离、strict=True/assign=False 及不执行 h0 初始化。常规构造函数的独立配置校验保留；不修改模型结构、公式、正式配置、schema、CLI、发布事务或训练恢复。 21 项直接 CPU 功能测试通过；EC-350 未训练构造的真实同结构权重严格保存/加载一致。目标实机与真实工业部署待统一验收。

R66 将独立推理收敛为单一结果目录作用域内的 checkpoint 加载、严格 TXT 读取、全量输入 PLY 私有准备、共享采样与自主生成、CPU 前缀导出及最后 run.json 发布。显式 timeout override 只转换一次；将运行异常分类和恢复失败的主终止合并到一个处理入口，保留采样/传输/运行设置/生成/恢复阶段、原已接受板件、耗时和 decode_steps，取消优先且恢复失败不可继续。模型与完整输入在不再需要时释放。独立 JSON 与联合 JSON/PLY 共用一个严格 UTF-8 有界批写出器，复用 schema-1 元数据与 patch 字段构造；CPU FP32 Plate 每块仅提升一次至 FP64，预分配 bank 不重复进行 mapping 形状和 dtype 检查，保留必要的有限值与正尺寸验证、全局连续 ADD 编号及空/失败输出。联合导出保持共享同一数值块、原 PLY 算法与逐文件独占发布，完整输入点云保留原顺序和重复点。CLI、schema、训练及生成数学、模型权重选择和配置契约不变；R67–R69 后续职责不提前施工。 31 项直接 CPU 功能测试通过，目标实机与工业学习待统一验收。

R65 将共享自主生成收敛为一次编码/BOS 初始化、每步同步 FP32 EOS logit、仅 ADD 的一次 packed FP32 CPU 传输与有限检查、独立快照及完成边界提交。旧功能式 state 在 decode 后立即释放，候选 next_state 与原 device plate 仅在 ADD 成功提交后供下一步使用。合并 ADD 几何检查与快照之间的重复 guard，保留编码完成、decode 前、logit 同步后和 ADD 完整快照后的停止检查；取消优先于同时到达的超时。无 guard 时由首个 logit 同步依赖编码，不做额外编码同步；有 guard 时保留编码完成的当前 stream 同步。generation_session 按原顺序恢复独立 runtime、逐模块模式和全局精度，使用原共享恢复策略。终端不读取几何、失败保留已提交 CPU 前缀、无隐式最大板数；训练、模型、评价统计、配置及 schema 不变。 34 项直接 CPU 功能方法通过、2 CUDA 跳过；目标实机与真实工业自主生成仍待统一验收。

R64 将正式 raw/EMA 与独立已加载权重评价收敛到同一 `_evaluation_transaction`：共享固定槽位执行、RNG、模型 runtime/逐模块模式/matmul precision、独立 reader 与 loader 生命周期；正式边界独立保存 CPU raw/EMA，并在 EMA 部分加载失败、raw 评分或取消时原位恢复 raw，不替换 optimizer 所持参数；独立评价不复制权重。共用 `evaluation_failure` 保留实际诊断行、主异常与恢复附注；任一恢复失败或恢复期间取消均不返回可发布报告。独立 checkpoint 的外部 YAML 仍只选数据库，同 ID 复用固定身份、异 ID 按保存 seed 重选；JSON 保持共享几何公式与独立输出职责。固定 K、指标、best 规则、正式配置、网络、CLI、schema 不变。 30 项直接 CPU 功能方法通过、1 CUDA 跳过；目标环境与真实工业数据仍待统一验收。

R63 将固定评价单样本失败记录统一到 `_failed`：输入/传输错误保留已知 reference_count 与未知 prediction_count，非 EOS 保留实际终止及已提交 ADD 数但不评分前缀；CPU 几何异常保留真实 EOS，取消仍使整体评价无效。固定集合严格保留全部 K 个有序身份；loader 提前结束直接中止，不补抽。`reduce_fixed_samples` 一次分类累计实际 EOS、空 EOS、非空成功、少/等/多及成对有效距离，C/Q/逐对象 F/可选 IoU 以固定 K 为分母，距离使用共同有效样本数，真实零保留、未定义为 null。均值直接用标准库 binary64 `math.fsum` 除以分母，删除 `frexp`/`ldexp` 指数补偿；归约非有限或普通求和溢出时整体失败，不发布虚假指标。归约与排序共享完整固定槽位边界；best 仍按 Python round 后 F、非空成功率、负归一化距离依次比较，缺失距离最末、无成功不选优、完全同分不替换，IoU/板数不参与。正式规范、模型、采样、阈值、几何算法、训练配置和公开 schema 保持；R64 的恢复事务未提前迁移。 固定评价与直接 checkpoint 消费者共 17 项 CPU 通过、1 项 CUDA 跳过；真实工业与目标设备仍待统一验收。

R62 按 DESIGN §7.2 恢复普通 CPU FP64 材料体积积分：逐板块直接计算完整尺寸 L×W×h 与 half bank，累计每板实际首覆盖点数和交集点数，再按固定 K 归一化、乘以各板体积并统一求和。删除剩余五个指数/尾数归约辅助，保留独立 PCG64、预测优先联合板序、每板完整 K 个三元组、交并集共享点、R61 inclusive 盒成员及有界分块/缓存。关闭材料项不准备体积或执行材料采样；相同模型 IoU=1、空预测为0，不参与 best。正体积不可表示或积分非有限时沿既有几何失败路径处理，不裁剪或进行指数补偿。80 项直接 CPU 评价功能方法通过；实际工业整评价资源、目标环境及真实学习/部署仍待统一验收。

R61 将材料盒成员关系收敛为 CPU FP64 三轴 inclusive 局部残差与有界分块 any；共用目标局部 AABB 保守排除，宽源多小目标采用稳定 flat tile，任何命中均来自真实盒内计算。有限坐标区间才允许固定小目标块的已命中点短路，不确定到达 bank 仍执行全部保留对。单源空/非空范围共用 1 MiB/128项 lazy cache，原始板序、跨边界范围、PCG64 和首覆盖保持；旧体积权重归约留至 R62。77 项直接 CPU 评价方法通过；合成积分与 EC-410 一致，简化后的搜索在重叠/重复布局仍慢于旧专项，工业时间/RSS 与 R62 后统一验收。

R60 按 DESIGN §7.1 将中面积分恢复为标准 CPU FP64：每板固定 g×g 局部中点，真实最近有限矩形距离和 inclusive tolerance 保持；每块累计命中数与距离普通求和，每板使用 A=L×W 加权命中比例与平均距离，方向内按总面积归一化，双向距离再平均并除以原始 FP64 参考直径。删除表面距离指数归约和独立末位恢复，保留稳定等价的 F 调和平均及零分母边界，原有点块、目标块及单源变换 bank 不变。全覆盖不需要 clamp，空/非 EOS 零分与 null 不变；不可表示的正面积或非有限积分按几何评价失败，普通 FP64 舍入不再额外补偿。旧指数体积辅助仅供材料路径使用，R61–R62 再迁移；训练、网络、CLI、配置及输出 schema 未改。95 项直接 CPU 评价功能方法通过，包含解析例、非等面积、尾块、旋转、千板、独立 JSON 和固定评价消费者。实际工业整评价资源及目标部署/学习仍待统一验收。

R59 将表面最近距离统一为一个 per-source FP64 三数组线性变换 bank、有界点×目标直接距离块和一种目标局部 AABB 保守下界。全查询以真实矩形 seed 提供逐点上界，严格大于当前最大上界的目标才可排除；宽源面/众多小目标按非递归空间 tile 复用同一下界，保留等号与不确定区间的真实计算。删除递归候选树、多段 upper/lower 规划、eager/streamed 双路径与 LRU，不近似最近板，不改变 R58 几何、`<=` tolerance、面积/材料积分或评价 schema。默认 g=16 的 1024×1024 合成方向、宽板对千板、正常旋转/重叠对照均完成；93 项 CPU 评价功能方法通过。真实工业全评价时间/RSS 及既有目标部署/学习待统一验收。

R58 将 CPU 评价的共享局部变换恢复为原生 FP64：`(c_s-c_t) @ R_t + p @ (R_s.T @ R_t)`，对完全相同/相反的已存轴保留正交框架恒等（不吸附仅近似相等的轴）；源局部偏移不经绝对世界坐标，原始 FP64 reference 不降精度。有限中面距离使用 `max(abs(q_xy)-half_xy, 0)` 与原 signed q_z 的 nested hypot；材料仍使用三轴 `abs(q)-half <= 0`。以独立坐标工作区原地平移、残差和截断，表面/材料候选 bank 仅保留 center_local、relative、half，删除精确 dyadic 点积、中心/系数/面残差低字和三轴极小范数整数恢复。保留既有 outward 分块筛选、最小距离、首覆盖、取消、非有限拒绝、面积/体积积分和评价阈值 `<=`，不提前重构 R59–R62 的搜索及积分策略；PLY 的独立精确字依赖留 R69。113 项几何评价模块与 5 项固定评价消费者 CPU 方法最终全部通过。真实工业评价资源、目标 Windows/CUDA BF16、正式容量、工业学习和部署仍待统一验证。

R57 统一 CPU 评价四字段形状定义，保留原始 FP64 reference、生成 CPU FP32 snapshot 的逐 ADD 直接提升、独立最终数组及原合法性/取消边界。参考直径恢复为原生 FP64 相对中面四角、中心差与局部角点差相加、nested hypot 和真实最大值；厚度不参与尺度。移除层次 bounds、双路径角点排序/流式重建及直径专用 tiny norm 恢复；保留一次线性 offset bank、稳定空间排序、简单保守的分块上界筛选、实际端点块 lower bound 和不超过 65,536 对的直接搜索块，每行上界最多 256 块，角点准备每次最多 4096 板。真实非有限或非正直径仍拒绝，未改变表面/材料积分或评价分母。26 项直接 CPU 功能方法通过；700 块一般旋转板的独立全角点对照与 4099 块解析板件、固定评价和独立 JSON 调用完成。同环境三组合成参考的 EC-406/407 直径一致；实际工业超大参考的线性 bank RSS、flat broad-phase 与总评价时间待统一实测。

R56 将独立双记忆编码与正式 RGFormer.encode 合并至同一 `encode_memories` 路径，共享一次 FP32 点云/布尔 mask 入口检查、Stem/Encoder/Observation/Structure 及按需 Decoder 固定 K/V 投影；仅双消费者存在时共享 live Observation 掩码、坐标与特征，空间 bias 不对称时仅为禁用者提供 mask-only layout。runtime 复用正式配置的完整字段/标量校验，独立拥有两份浅层 scalar mapping，失败更新不覆盖既有设置；三个 checkpoint 开关仍独立，root 训练状态允许冻结子模块的 live 输入重放。五 Head 保持各自独立参数、原始注册/初始化顺序、四组 12 维几何 raw 与独立 EOS，末层均为 FP32。18 项直接 CPU 功能方法最终通过、1 CUDA 跳过；EC-405 小容量 state_dict 严格加载全部 1387 项，默认模型实际构造 33,642,375 参数。真实双样本 AdamW/Weight EMA update 与 EC-405 loss/grad_norm 一致；复用 R32 的独立 S=1 人工样本完成 100 次真实更新，第 40/60/80/100 次 raw 自主生成均为一板正常 EOS、C/Q/F=1，末次平均距离 1.500736103e-05（R32 为 1.501513878e-05），未见该诊断的明显退化。目标 Windows/CUDA BF16、正式容量实际运行、真实工业学习及部署仍待统一验收。

R55 将增量 Decoder 的固定缓存布局在构造时解析一次，外部 step 边界统一检查位置、BOS/ADD、FP32 历史几何、K/V 和卷积缓存必要元数据；不再逐层访问卷积模块重建检查布局。BOS 用原生左填充，后续因果卷积函数式 cat 并保留独立 live 输入后缀，width1 真空缓存。每步在 replay 外共享 Structure/Observation key layout 和分支有效 mask，保留 PreNorm 前隔离，删除消费者已执行的重复 norm 后 mask；六残差、固定 K/V、全合法历史及原参数/Dropout 顺序保持。23 项直接 CPU 功能用例通过，实际 SQLite 双样本 AdamW/Weight EMA update 的 loss/grad_norm 与 EC-404 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R54 按 DESIGN §4.1–4.2 将历史关系恢复为直接 FP32 七维公式：当前中心差、原生 vector_norm、三个绝对法向投影；删除中心相减 low-word、投影恢复及无消费者的 FP32 精确字模块。四角共享 MLP/mean/max、固定 12 维特征、池化后 Dropout、动态奇数位置编码、独立 BOS 和每层独立关系 MLP 保持。关系在每步构造一次、完整 live 前缀跨层共享，checkpoint 仍可重算；关闭关系偏置不构造关系。23 项相关 CPU 功能方法通过，真实 SQLite 双样本 AdamW/Weight EMA update 的 loss/grad_norm 与 EC-403 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R53 将 StructureLayer 的普通执行与分段 checkpoint 收敛到同一条局部 CGC→CA→Geometry EMA、观测 Cross-Attention、结构 pre-CGC→Self-Attention→post-CGC、FFN、FP32 reference update 层序。按实际注册的 CGC/EMA bank 计算几何消费者数量，无 CGC 时不构造半径或描述缓存；单消费者/大几何沿用整层流式 replay，小容量多消费者沿用同层不可变 live U 几何复用。StructureEncoder 对任意正层数在 replay 外准备一次观测 key layout 与有效特征，复用于初始 masked mean、各层独立 K/V 及模型提供的跨模块共享输入；共用 cross_active mask，LayerNorm 前保留必要隔离，删除其后重复清零。零层仅构造初始 Z/U，关闭 local 分支不添加恒等残差，零深度 CA/EMA 仍可运行。不改变正式公式、参数注册、state_dict schema、配置及完整参考梯度。14 项直接相关 CPU 功能方法全部通过；真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-402 的 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R52 将 Observation Memory 插值计划改为按实际 query block 直接写入最终索引、FP32 权重与有效级 mask，共用 R39 的 KNN 并按最终选中源坐标重算距离。真实零距离仅选零距离候选（等权），普通正距离用 min(d)/d，归一化分母仅对空行取 1，不添加 epsilon。细源与粗源共用精确采样索引 gather 后的 mask 语义，细源先 gather 再执行逐 token Linear，避免投影未选源点；其他级仍逐级独立投影与插值。分块消息只 gather 所需特征和真实源 mask，在 FP32 加权前清除无效/零权重邻居，不复制整个投影 bank。细粗独立采样种子、同对象跨级 plan 复用、输出坐标与 mask 在 checkpoint 外一次构造、类型嵌入和可选 LayerNorm 均保持。22 项相关 CPU 功能方法通过，1 CUDA 跳过；实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-401 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R50 将空间 Attention 与 Decoder 增量历史统一到一个原生 SDPA 调用，删除仅为特殊 forward AD 选择 math backend 的逐调用 dual 检查，统一 train/eval dropout_p（eval=0）与 is_causal=False。FP32 学习空间偏置在进入 SDPA 时转换为 Q/K/V dtype，保持拥有独立存储的 head-major mask、真实边偏置隔离、全空 bank dummy、无空间偏置的 bool key mask、无效 query 输出及梯度隔离。SpatialAttention.project_kv 统一常规及固定 bank 的预掩码、独立 K/V 投影与可选非重入 checkpoint；共享输入准备移至投影重放之外，MemoryRead 仅委托该入口。每序列每层两组 K/V 前向各投影一次，后续全部 step 复用；必要的反向 checkpoint 重算不是重新编码或新建 Memory。保留冻结权重的输入梯度、全 key query 分块、静态距离缓存、live U 与完整跨步图。29 项相关 CPU 功能方法最终通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-399 的 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量及工业学习仍待统一验收。

R49 将空间 Attention 恢复为直接分块 FP32 `[q−k, ||q−k||]`，静态同集合仅缓存原 query 分块的 FP32 距离，保留每锚点集合 1 MiB 距离张量预算和独立短尾准入；删除完整描述/距离多级选择、镜像反向距离、矩形后缀及区段拼接。静态流式描述直接写入最终四通道张量，可微坐标采用原生差值、mask、范数与拼接，不缓存或 detach live U。固定 key layout、原 K/V、各层独立偏置、全 key 读取、空 bank dummy/mask、query 分块及非重入 checkpoint 保持。20 项直接相关 CPU 功能方法最终通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-398 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量及工业学习仍待统一验收。

R48 将 Observation Memory 按 DESIGN §3.4 恢复为原生 FP32 masked softmax 与乘权求和，复用融合 MLP 的 stage 顺序拼接作为级别消息 view，不再分配重复 FP32 stack。细源真实索引、其他级逆距离/零距离插值、缺失级 mask、全空处理、独立粗源投影、层级嵌入、可选 LayerNorm、采样与 KNN plan 复用和非重入 checkpoint 保持。物理删除最后调用方已迁移的 `_softmax_contraction.py`，清除 `components.py` 中无调用的联合 softmax、消息与门控 JVP/VJP 补偿；仍服务 Decoder spatial-dot tail 的选定乘积恢复保留至对应后续轮。21 项直接相关 CPU 功能方法通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-397 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量与工业学习仍待统一验收。

R47 将 Geometry EMA 按 DESIGN §3.3 恢复为原生 FP32 masked mean、通道 softmax、交叉内积、独立组 sigmoid 与互补融合；A/B 分支先清零无效 token，有效数共用，避免重复掩码池化。统一输出投影保持 feature autocast；共享/独立组、组内瓶颈、各层独立参数、零层 B 恒等、disabled 整体恒等、GC 分块 checkpoint 和 CGC live U 梯度不变。移除 EMA 私有复合 VJP、精确门参数字和极端融合修复，保留普通原生一阶梯度。11 项直接相关 CPU 功能方法通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-396 loss/grad_norm 一致。Observation Memory 的剩余 contraction 及共享辅助物理退役留 R48；目标 Windows/CUDA BF16、正式容量和工业学习仍待统一验收。

R46 将 CGC 邻边 softmax、加权消息求和及尺度 softmax 融合恢复为原生 FP32 运算，尺度 gate 输入复用聚合消息 view；保留全对连续几何、共享/独立组、独立尺度参数、等价偏置分解、query chunk 和可微 U。移除 CGC 专用极端 logit/方向/contraction 补偿；剩余共享 contraction 的清理由 R48 按调用方完成。15 项直接相关 CPU 功能用例最终通过，实际双样本 AdamW/Weight EMA update 与 EC-395 loss/grad_norm 一致。目标 Windows/CUDA BF16、正式容量和工业学习仍待统一验收。

R45 将同层 CGC 连续参考几何收敛为原生 FP32 的分块 `delta=U_key-U_query`、`vector_norm(delta)`、`eta=[delta/r,d/r,log(r+EPS)]` 与 `sum((delta/r)^2)`。固定半径和对数每层仅构造一次（独立几何按块构造），保留配置尺度顺序与重复半径的独立学习参数。小容量沿用 1 MiB 可见几何预算内的 live 同层复用；大容量按 query chunk 流式构造，分段 checkpoint 直接生成不可变几何 bank 并显式传给残差，不再先填充一份临时 lazy 缓存。组间共享几何、参考 U 的普通梯度、下一层重算、参数和正式配置不变。12 项直接相关 CPU 功能测试通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-394 loss/grad_norm 一致。目标 CUDA/BF16、正式容量及工业学习仍待统一验收，CGC 学习权重和融合迁移留 R46。

R43 将 GC 距离权重归一化恢复为原生 FP32：沿用共享描述中的 `exp(-0.5*(d/r)^2)`、学习 sigmoid、真实 mask 与 `EPS+Σw`，用原生除法及乘积归约实现 `Σ(wm)/(EPS+Σw)`。保留归一化先于消息乘积、组广播、空邻域/零权重区别和实际梯度；移除整数商、极端 VJP/JVP 与专用 AD。14 项直接相关 CPU 功能测试通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-392 loss/grad_norm 一致。目标 CUDA/BF16、正式容量和工业学习仍待统一验收。

R42 将 GC/CGC 共用消息核恢复为原生 FP32 `tanh(kernel)×(v_j−v_i)+position`；保留原生 addcmul 的单结果分配、共享组空间 MLP 广播、无效差分乘前清零、输出归约前 mask、点级动态权重 bank 和分块 checkpoint。删除点 bank 极端幅度预扫描、异常通道精确差积恢复和专用 AD。14 项直接相关 CPU 功能测试通过，实际 SQLite 双样本 AdamW/Weight EMA update 与 EC-391 loss/grad_norm 一致。目标 CUDA/BF16、正式容量和工业学习仍待统一验收。

R41 恢复 GC/CGC 动态权重 MLP 的原生分解仿射：原 FP32 权重视图、W1−W2 的 FP32 差、两次源点预投影、分块几何投影及 FP32 三项和加一次 bias 保留；删除动态仿射候选扫描、精确四项恢复与自定义 AD。共享组广播、GC 无效边隔离、空隐藏列表直接输出、原 MLP 激活/Dropout 顺序与 checkpoint live 点 bank 均保持。9 项直接 CPU 功能测试通过，真实 SQLite 双样本 AdamW/Weight EMA update 与 EC-390 loss/grad_norm 一致。目标 CUDA/BF16 和正式容量资源继续待统一实测。

R40 将局部距离 RMS、归一化相对坐标均值及总体协方差恢复为原生 FP32 运算：在原有 anchor chunk 内使用带 mask 的 vector_norm、有效数归一化与六项独立标量矩；保留样本级 Kth 中位数半径、最大 K 前缀、inclusive radius mask、12/15 维次序及同一协方差矩阵的 eigvalsh。空邻域 RMS 为 EPS、统计为零；有效重合点正常保留。移除二进制单位、补偿均值/交叉矩及二次残差修复，保留有实际资源价值的静态描述缓存。21 项直接相关 CPU 功能用例和原 SQLite 双样本真实 AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-389 一致。

R39 将 GC/Observation 共用的静态 KNN 查询恢复为分块原生 FP32 cdist/topk：默认 direct 无近距预扫描、补偿排序或距离恢复；可选 mm/auto 仅保留普通近重合消差保护，以有界候选块直接计算坐标差范数，仍只执行一次原生 topk。保留源/目标 mask、真实索引、最大 K 前缀、跨集合查询、非有限真实距离拒绝及零 padding；GC 相对几何和 Observation 插值由最终索引重算实际 FP32 距离。移除无消费者的两字距离 key 和恢复函数；并列按原生 topk 任取。20 项相关 CPU 功能测试最终通过，真实 smoke AdamW/Weight EMA update 的 loss/grad_norm 与 EC-388 一致。目标 Windows/CUDA、正式容量及工业数据仍待统一验收。

R38 统一首次及重新打开的 SQLite 连接，首次元数据读取的实际只读连接直接服务主键查询；固定评价使用绑定原快照、初始无连接的独立 reader，按实际连接校验一次 metadata，不重复建立身份集合。训练和评价 Dataset 仅共用固定采样设置与读取适配，评价不创建训练缓存、保留 FP64 参考；训练坏路径及读取异常携带实际样本身份。保留有放回精确预算、固定无放回评价、不补抽、独立 RNG、list collate 和 worker 连接/缓存隔离。24 项直接相关 CPU 功能用例最终通过，实际 CPU smoke update 与 EC-387 loss/grad_norm 一致。目标 Windows/CUDA 和真实工业供数继续待验。

R37 共用训练扫描与参考的文件打开、轻量签名、LRU 准入/读写和错误处理，缓存自身负责 spawn 空缓存与进程隔离；保留原 8 MiB/4 MiB、各 64 项及独立副本。大型 CPU 稀疏网格边界直接合并两个有序请求流，代表点按块直接写结果，仅保留跨块 run 的标量最小距离。23 项直接 CPU 功能用例和一次真实 smoke AdamW/EMA update 完成，loss/grad_norm 与 EC-386 一致。目标 Windows/CUDA 与实际工业供数资源仍待统一联调。

R36 收敛空间采样容量、独立种子和 padding：单/批共用选择及预分配输出，真实点全保留、按格无放回抽取及稳定 complement 补点；大 CPU 共用分块边界发现，稀疏输出定位选中 run，高容量保留单 offset bank。保留稳定顺序、真实索引、零 padding、固定位置 seed tag 和独立设备 RNG。17 项相关 CPU 功能及真实 smoke AdamW/EMA update 完成，与 EC-385 loss/grad_norm 一致；目标 GPU 与真实工业资源仍待统一联调。

R35 精简空间采样稳定顺序与代表点：直接数值 floor 网格、CPU NumPy 稳定 lexsort/GPU 稳定 argsort、普通 FP32 最近中心及稳定最早并列，去除位级编码和近并列恢复。不设额外坐标范围，保留有界大扫描 run 处理、真实索引与既有抽样规则。14 项相关 CPU 功能及真实 smoke update 通过；实际工业扫描排序资源和 CUDA 路径仍待统一联调。

R34 精简参考 JSON 读取：完整/精简 FP64、训练 FP32 和独立失败预测统一标准库解码与严格 schema；ID 使用单连续区间+精确集合，保留有实际资源价值的 512 板件数值分块、训练转换、失败预测真实计数和延迟组装，不做旋转复检或板数/坐标裁剪。45 项相关 CPU 功能测试通过，真实 smoke AdamW/EMA update 与 EC-383 loss/grad_norm 一致；实际大型参考资源与目标环境纳入最终统一联调。

R33 精简 TXT 点云读取：严格三列 ASCII 行语法 + NumPy 流式 FP32 转换 + 65536 行一块的有限性检查。保留重复点、原始行序、中文路径、单点、LF/CRLF 及末行无换行，拒绝坏行、空文件和非有限转换，不另做筛选或裁剪。训练、评价和独立推理沿用同一读取器。10 项直接相关 CPU 用例通过，真实 smoke AdamW/EMA update 与 EC-382 loss/grad_norm 一致；真实大文件供数及目标 Windows 资源随最终联调确认。

R32 收尾正式训练热路径：有效损失系数在阶段入口建立固定标量对象，保留必要预测/代价/损失/梯度拒绝；单样本窗口无需除以 1，成功记录在梯度清理后返回。独立 `configs/single_sample.yaml` 与 `examples/single_sample/` 固定人工 sample_004，100 次真实 CPU AdamW/EMA 更新，raw 权重从超时无 EOS 到第 40 次更新后自主输出一块板并正常 EOS，第 40/60/80/100 次固定评价 C/Q/F 均为 1。已观察到真实人工单样本学习，不等于正式容量或工业数据泛化。第 R56/R76 轮复用该诊断材料。

R31 精简阶段配置覆盖和初始化，共用正式训练与诊断的设备解析、数据库/梯度清理及全局 matmul precision 恢复；保留完整独立阶段配置、同一网络和 EMA、冻结/解冻、AdamW 继承与重置、全局编号及正式评价边界。22 项直接相关 CPU 用例通过，真实三个阶段 4 次 AdamW update 与独立 smoke 1 次 update 完成；smoke loss/grad_norm 与 EC-380 一致。目标 Windows/CUDA 和真实工业数据仍待统一验证；首次人工单样本学习已在 R32 完成。

R30 整理训练循环资源所有权：逐样本传输、完整 N+1 前向与反向后及时释放输入/loss 引用，原序消费批次并释放已处理 CPU 样本；异常/取消保留样本身份及原异常，释放已展开失败帧的激活局部变量。窗口负责成功/失败时的梯度清理；完整窗口仍只执行一次 AdamW，成功后推进 update/EMA。stage loader 统一管理关闭消费者、停止 worker 与 dataset/SQLite 缓存释放，不增加同步、`gc.collect` 或 `empty_cache`。9 项直接相关 CPU 功能测试通过（含真实 spawn worker 清理）；真实 smoke 1 次 update 与 EC-379 的 loss/grad_norm 一致。目标 Windows/CUDA 资源生命周期、真实数据及正式容量按 `DEFERRED_VALIDATION.md` 最终统一复验。

R29 将阶段学习率改为直接的原生标量 half-angle cosine 公式，移除 Fraction 中点精确舍入及分段补偿；保留 DESIGN §8.4 的 warmup、首末步、组倍率和独立阶段进度。窗口指标使用一个固定 FP64 累加向量，后续 FP32 行直接 add_，窗口末一次整体转 host 后按实际样本数求均值并拒绝非有限值。StageConfig 统一阶段 micro-batch/draw 预算，TrainingProgress 在阶段完成边界核对实际计数；日志保留实际重复抽样、已交付批次、完成反向、成功 update 与原字段。 8 项直接相关 CPU 测试通过（0 失败、0 跳过，15.204 s），覆盖普通余弦曲线、首末步与原生组 LR，不同指标/重复值等权及非有限拒绝，真实多阶段训练（7 次 draw、5 个 micro-batch、4 次 update，含重复索引、继承/reset），FP32/BF16 不同累积划分、样本失败与 native step 异常不推进 update/EMA。真实 CPU smoke `status=completed`，版本 4.1.379；sample_004（64 点/1 板）和 sample_005（3 点/2 板），2 次 draw、2 次 backward、1 次 AdamW/Weight EMA update，base_lr=0.0002，loss=0.4004482925，Plate=0.2877392992，EOS=1.1270900369，grad_norm=0.2804075181，与 EC-378 记录一致。CPU update 区间 1.101 s（2 threads，不作性能比较）。 目标 CUDA、真实学习和部署仍按统一待验处理。

R28 将 Weight EMA 恢复为 `no_grad` 下原生 FP32 `lerp_`，移除专用浮点指数、lattice、精确字、packing 及补偿；保持 warmup、成功全局 update 调度、非浮点 buffer 复制、独立设备/快照、跨阶段连续性与禁用语义。普通浮点舍入允许不同于历史位级精确结果；不同设备按单状态张量传输。11 项相关用例通过（含真实训练、评价恢复及权重往返），1 项 CUDA 跨设备用例跳过；真实 CPU smoke update 与 EC-377 的 loss/grad_norm 一致。R29 已完成学习率、实际更新预算与指标累积。目标 CUDA、真实学习、自主 EOS 和正式容量仍需最终统一验证。

R27 删除正常 AdamW step 后的参数、两矩及计数全量扫描和失败复扫，保留前向/损失/原生梯度裁剪拒绝及实际 step 异常终止语义。step 抛出异常的窗口不推进 update/EMA，不评价或发布新权重；已发生的原生原地写入不回滚。正常返回不再保证当步识别所有罕见状态溢出，不引入默认周期扫描。EC-377 实际 CPU smoke update 与 EC-376 的 loss/grad_norm 一致。R28 已完成 Weight EMA 原生化；目标设备、正式容量与真实学习仍待统一验证。

R26 使用实际样本数归一化梯度、原生 `clip_grad_norm_(..., error_if_nonfinite=True)` 完成全局 L2 裁剪，删除 FP64 回退及极小系数恢复。真实 FP32/BF16 不同 micro-batch 划分与普通 AdamW 更新通过，异常 norm 不 step/EMA/发布新权重。14 项直接相关 CPU 测试通过、1 TensorBoard 读回因缺依赖跳过；实际 CPU smoke update 与 EC-375 的 loss/grad_norm 一致。R27 已取消每步全状态扫描；真实 GPU、正式容量和学习仍待统一验收。

R25 统一固定六组原生 AdamW 构造与阶段冻结/解冻，构造/reset 检查全部 FP32 参数归属，继承不再重新扫描参数身份；保留实际空组与冻结参数、上游梯度、组 LR multiplier、两矩及 step 继承、显式 reset。7 项直接相关 CPU 测试（含真实多阶段 FP32/BF16 训练）及一次实际 CPU AdamW/Weight EMA update 完成，loss/grad_norm 与 EC-374 一致。R26 已完成原生梯度累积与裁剪；目标 GPU、真实学习及正式容量仍待统一验证。

R24 收拢正式 N+1 自身历史监督、终端几何排除、脱图合并预测检查、全局 Hungarian/live 重算与唯一总损失，清理无生产消费者的半单位范数、旧 EOS Jacobian 和独立舍入辅助；仍有生产调用者的共享运算保留。真实 FP32/BF16 checkpoint 的跨步梯度、五头参数更新与一次 CPU AdamW/Weight EMA smoke update 完成；相关功能测试 71 通过、1 CUDA 跳过。R25 进入参数组、冻结与 AdamW 构造。

R23 将平衡 EOS 恢复为原生 FP32 signed-logit Softplus：ADD 组按实际 N 均值，与终端 EOS 各占 1/2；总目标只含阶段加权的 Plate 与 EOS，原始 EOS 指标脱图。移除 EOS 专用尾部/阶段 VJP/方向恢复，保持 N+1 自身历史、终端几何排除、模型结构、配置和必要非有限检查。相关监督套件 48 通过、1 CUDA 跳过，真实 CPU AdamW/Weight EMA update 完成；R24 继续 N+1 损失闭环与旧辅助清理。

R22 将实际选中 Plate 总代价归约为原生 FP32 mean，再乘阶段 plate 系数；角点、加权厚度及归一化厚度 MAE 均从同一选中项脱图归约。删除集合均值缩放、自定义反向及阶段次正规恢复，保持全局 Hungarian、D4 live 重算、完整 N+1、配置和模型结构。15 项直接相关 CPU 测试及一次真实 AdamW/Weight EMA update 已完成；R23 已处理独立 EOS，R24 继续清理剩余旧辅助。

> 本包不包含真实工业数据库、训练权重或训练输出。代码功能覆盖不等于模型已经学会；目标 Windows/CUDA、真实数据和实际学习效果仍需实测。

R01 建立真实 CPU smoke update 基线；R02 收敛配置与阶段边界；R03 统一精度上下文和原生非重入普通反向 checkpoint，保留冻结模块输入梯度、RNG 和实际分块。CPU smoke 实际 update 与基线一致，FP32/BF16 反向和受控 EOS 生成联调通过；正式配置及模型结构不变。受控生成不代表自主 EOS 学习或收敛。R04 恢复原生激活函数，保留 FP32 几何/损失边界与原参数结构，真实 CPU smoke update 与基线一致；旧融合/损失/归约的独立辅助仍留对应施工轮。R05 将 Encoder、双记忆与增量 Decoder 的归一化恢复为原生 `nn.LayerNorm`，保留 eps、affine、特征精度及必要 padding mask；旧 smoke 权重严格加载成功，真实 CPU smoke update 与基线一致。 R06 合并普通 MLP、GC/CGC 首层投影续接与预测 Head 的执行逻辑，保留预测末层 FP32、特征堆栈恒等映射、SwiGLU、独立 LayerScale、DropPath 及实际 mask/分块资源策略。EC-355 smoke 权重 strict 加载成功，真实 CPU 更新与历史基线一致。 R07 恢复普通 FP32 Softmax 的原生前后向，安全处理部分/全空及广播 mask，保留直接 padding 清零和 gather；真实 CPU 更新与历史基线一致，旧 contraction 辅助留至对应迁移轮。R08 将有效 token mean、population std、四角点均值和 CA 统计恢复为原生 FP32 池化；保留空 mask 安全分母、padding 隔离、ECA/MLP 参数结构及初始化，移除池化专用整数精确舍入和高阶恢复。HistoryEncoder、Geometry EMA、Structure/Observation 及真实 CA 调用路径完成普通公式验证，真实 CPU smoke update 与历史基线一致。


R10 恢复门控 FP32 仿射与互补融合的原生广播运算及普通梯度；GroupResidualGate 保留特征精度与独立分组，改为紧凑广播，禁用门仍符合原恒等/无门语义。CA 和 Decoder 通道门保留 2sigmoid。Geometry EMA 专用联合反向及 contraction 留 R47–R48；真实 CPU smoke update 与历史基线一致。

R11 完成普通 FP32 距离及平方距离的原生化：`torch.linalg.vector_norm` 和 `delta.square().sum`，保留零点梯度、可微连续参考点、原 mask、分块及缓存。旧损失专用 half-units 留至 R24，KNN key/统计仍按计划在 R39–R40 迁移。未改正式配置或训练目标；本轮环境缺少 PyTorch，相关功能测试和新 CPU smoke update 待统一验证，R01–R10 的实际训练记录仅作历史参照。

R17 将实际 detached 匹配及选中 live 四角的径向 SmoothL1 恢复为原生 FP32 norm + beta 分段，移除径向宽值/微小值解析反向和阶段角点 VJP；全局 Hungarian、相对角点、实际 stage beta、完整 N+1 与参数结构保持。D4 detached 值修复、厚度、stage/EOS 剩余独立辅助按 R18–R24 继续。20 项直接功能测试、8 项保留过渡测试及实际 CPU AdamW/Weight EMA update 完成；目标 CUDA、正式容量、真实学习及自主 EOS 仍待统一验证。

R18 将 D4 恢复为一次 FP32 4×4 径向代价表、八种直接四角均值/min 和选中原始 live 四角重算；移除 D4 tiny/joint 值修复，普通每对代价直接相加角点与加权厚度。保留八种等价表示、全局 Hungarian、原几何梯度、二维分块及 host 资源路径；26 项相关 CPU 功能/过渡测试及一次实际 AdamW/Weight EMA update 完成。厚度与阶段/EOS 剩余辅助按 R19–R24 继续；目标设备和真实训练仍待统一验证。

R19 将实际厚度代价恢复为原生 FP32 `thickness_weight × SmoothL1(abs(h-h*)/h0, beta)`，移除厚度专用值/梯度/方向恢复以及匹配阶段的厚度补偿边；匹配与 live 重算共用同一公式，保留实际数据库 h0、stage beta、权重为零和不除 h0 的原 MAE。25 项相关 CPU 功能/过渡检查和一次实际 AdamW/Weight EMA update 完成；总 loss 与 grad_norm 按记录精度和 EC-368 一致。剩余匹配、角点和 stage/EOS 辅助按 R20–R24 继续，目标 CUDA、正式容量和真实学习仍待统一验收。

R20 收敛全局 Hungarian 匹配调用及遗留阶段工作区；保留一次完整 SciPy 求解、二维 FP32 pair_chunk、512 板阈值后的 host float64 存储路径、非有限拒绝和原 live 重算。19 项相关 CPU 功能/过渡测试最终通过（含真实 512 板、矩形/不同 tile 和两条路径），一次实际 AdamW/Weight EMA update 与 EC-369 指标一致。R21 继续可微配对重算；目标 CUDA、真实长序列资源与学习仍待统一验收。

## 项目入口

建议按以下顺序阅读：

1. `AGENTS.md`：施工原则、边界和续接方式。
2. `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`：唯一的 80 轮施工计划。
3. `RGFormer_DESIGN_v4.1.1.md`：正式模型与训练数学规范。
4. `RGFormer_DATA_SPEC_v1.1.1.md`：数据和数据库契约。
5. `PROJECT_STATUS.md`：当前工程状态。
6. `CONSTRUCTION_REPORT.md`：近期实际施工证据。
7. `DEFERRED_VALIDATION.md`：仍需目标环境或真实数据完成的事项。

## 当前功能范围

现有工程已包含数据读取与采样、板件几何、GC/CGC/GRC、Geometry EMA、双记忆、增量自回归 Decoder、D4/Hungarian 无序监督、Plate/EOS 损失、训练与优化、固定集合评价、checkpoint、统一自主生成、独立推理及 JSON/PLY 导出入口。

这些是代码实现范围，不代表正式容量性能、真实数据收敛或目标 GPU 验收已经通过。准确状态见 `PROJECT_STATUS.md`。

R51 将 Stem/Transition/Encoder/GRC 的最大 K、Attention 与 spatial-bias 消费计数统一为每个连续同容量锚点集合的不可变计划，由实际注册的 GC/EMA、local gate 和 Attention 分支确定。减少逐 Block checkpoint 条件重复、逐 stage 最大 K 检查、Stem 投影后的重复 padding mask 及恒等 Transition 的重复 mask；local gate 只准备其公式所需的最大 K 密度/RMS，gate-only 分支不构造无用小尺度统计。保留 GC→CA→EMA、局部 sigmoid、全局 GC→SDPA→GC/分组门、FFN、Dropout/DropPath/LayerScale 的顺序、同容量锚点身份、降容量真实采样及非重入 replay；正式配置及 YAML stage depth≥1 约束不改，模块零 Block 路径仍可用。实际 CPU 双样本 AdamW/Weight EMA update 与 EC-400 loss/grad_norm 一致。

## 环境准备

目标环境按正式设计为 Windows 11、Python 3.11、PyTorch 2.10.0 官方 cu128 wheel、RTX 50 系列单卡。实际驱动、CUDA、BF16 能力和依赖兼容性必须在目标机器确认。

PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable'); print(torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

`requirements.txt` 保存 Torch 之外的依赖。当前施工环境历史证据为 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；它不能替代目标 Windows/CUDA 验证。

## 数据配置

正式 `config.yaml` 默认使用：

```yaml
data:
  database: data/index.sqlite3
```

将符合 `RGFormer_DATA_SPEC_v1.1.1.md` 的只读 SQLite 快照及其 TXT/JSON 文件放在本机数据目录，或将 `data.database` 改为实际路径。`data/` 已加入 `.gitignore`，真实数据不应提交到 Git 或施工包。

包内 `examples/database/` 与 `examples/geometry/` 仅用于人工联调。`configs/smoke.yaml` 已指向包内人工数据库，可用于小容量诊断；它不是正式模型容量或正式训练配置。

## 真实训练与诊断入口

先建立一个独立诊断目录，明确指定 CPU 时不会自动回退或改变正式配置：

```powershell
.\.venv\Scripts\python.exe diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"
```

该命令执行真实模型前向、N+1 监督、反向、AdamW 和 Weight EMA 更新；不执行生成，也不保存正式 last/best。它用于建立训练基线，不证明模型已经学会。

R71 的 `performance.json` 按完整 update 保存 wall_seconds、实际样本和更新记录；timings 中的 train.encode/train.decode 是样本级完整编码和 N+1 展开，match.cost_matrix 含完整代价构造与 D2H，match.hungarian 和 match.matched_recompute 分别对应求解/配对重算。自主生成报告的 infer.decode 是整个带 guard 的解码循环，实际步数与 ADD 数见 generation。CPU-only interval 不产生虚构显存或设备时间。CUDA stream elapsed 含可能的 host 间隙，不能视为 kernel 总时长或与 host/父子阶段相加。通常不启用 profiler；确需查看 SDPA 路径时以新 output 目录添加 `--profile-sdpa`，仅观测首个选定 encode/backward 和首个实际 decode step，时间会被观测扰动。

### 独立人工单样本学习（R32 / R56 / R76）

包内 `examples/single_sample/index.sqlite3` 是独立 S=1 快照，保留原人工 `sample_004` 配对（64 个采样点、1 块参考板）；`sample_index=0`，`database_id=rgformer_r32_sample_004_v1`，真实小快照厚度中位数 0.025。原五样本库不变。

```powershell
.\.venv\Scripts\python.exe diagnose.py learn --config "configs/single_sample.yaml" --output "runs/learn_r32"
```

`learn` 直接调用正式 `TrainingEngine.run` 和 `evaluate_fixed`，训练前以及配置的评价边界（包括阶段末）以 raw 权重自主生成、评分。默认独立配置为 CPU FP32、完整 smoke 网络、100 次更新、batch/accum=1/1、LR=0.001，保留 Weight EMA 更新但不以 EMA 评价；关闭激活 checkpoint 仅用于小容量诊断，原 smoke 和正式 YAML 不变。可以用 `--device cuda:0 --ema-device cuda:0` 显式指定目标设备，不自动回退。`performance.json` 记录全部实际更新和每次 raw 评价；`status=completed` 只表示诊断训练已完成，是否学会必须查看 `observations` 的实际 `termination`、`prediction_count`、`geometry_status`、C/Q/F 和距离。训练指标来自该次 step 前的自身历史 N+1 监督；评价指标来自对应 step 后的真实自主生成。超时/空 EOS 不伪装成功、不对失败前缀评分；不写正式权重或 best。不需要 TensorBoard 或 PLY 导出即可观察这条学习路径。

配置好真实数据库后，使用正式默认容量启动新的训练 run：

```powershell
.\.venv\Scripts\python.exe train.py --config "config.yaml" --output "runs/production_001"
```

每次使用新的输出目录，不覆盖已有 run。终端按 `train.log_every_updates`（或阶段覆盖值）及阶段末显示实际 update/总预算、loss、loss_plate、loss_eos、grad_norm、LR 与最近一次评价步/F；正式评价按独立评价频率输出 C/Q/F、完成数、距离（未定义为 `null`），实际提交后输出 last/best 路径。`events.jsonl` 保留完整配置、评价样本与失败记录；`updates.csv`、`evaluations.csv` 和 `tensorboard/` 使用同一事件的实际 global_update。缺少 TensorBoard 会明确启动失败，不产生假成功记录。训练标量可用 TensorBoard 查看：

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir "runs/production_001/tensorboard"
```

## 评价与独立推理

有真实 checkpoint 后，可运行固定集合评价：

```powershell
.\.venv\Scripts\python.exe evaluate.py --config "config.yaml" --checkpoint "runs/production_001/last.pt" --output "runs/diagnostics/evaluation_001"
```

独立推理只依赖 checkpoint 与当前 XYZ 输入，不读取训练数据库或参考模型：

```powershell
.\.venv\Scripts\python.exe infer.py --checkpoint "runs/production_001/last.pt" --input "scan.txt" --output "runs/diagnostics/inference_001"
```

推理输出的实际终止状态必须保留。EOS 才是正常结束；timeout、取消或异常不是正常 EOS，也不应被解释为模型完成。

## 测试与施工

`test_core.py` 当前仍汇集历史测试模块。施工期间按每轮实际修改选择相关测试，不要求每轮机械运行全部历史测试。旧专项测试将在相应生产实现迁移后逐步退役，最终按施工方案 R74–R80 收敛到必要核心测试与真实工作流。

每轮以生产功能为中心，缺环境时如实记录，不伪造 GPU 性能、收敛、EOS 或真实数据结果。完整施工包、Git 历史及活动文档的维护方式见 `AGENTS.md`。

R09 将加权消息归约恢复为普通 FP32 广播乘法与求和，删除该路径的自定义 autograd 和专用联合 JVP/VJP；普通权重/消息梯度、forward AD、广播、非连续输入及空邻域通过专项验证，真实 CPU smoke update 与历史基线一致。旧 contraction 内部迁移继续按施工计划推进。

R12 将普通三维点积恢复为 FP32 乘积与末轴求和，叉积恢复为 `torch.linalg.cross`，局部/世界投影明确使用 FP32 `torch.matmul`；普通路径不再执行点积/叉积位级补偿或专用梯度。Decoder 尚需的 `right_tail` 减法低字元计算隔离保留，不影响新普通路径。32 项直接相关 CPU 测试通过，并完成一次真实 CPU smoke AdamW/Weight EMA update；CUDA/BF16 目标设备、正式容量和真实数据仍待统一验证。

R13 按 DESIGN §4.3 恢复 6D 旋转的直接 FP32 尺度保护、单位化、最不平行轴及近共线回退、叉积正交化和原生 autograd；保留 epsilon=1e-6、x/y/z 并列顺序及右手列轴矩阵。移除旋转单位化专用位级行列式/自定义梯度，普通与退化输入、真实预测头和跨步反向通过相关 CPU 测试；一次真实 CPU smoke 更新完成。其他几何补偿消费者按原计划迁移，正式结构及训练目标不变。

R14 将 L/W/h 合并到一次原生 FP32 Softplus + floor，统一三个尺寸的稳定反函数初始化，保留中心不限包围盒、6D 旋转、raw12/EOS 分离、五个独立 FP32 最终 Linear 及严格权重加载不依赖 h0。直接几何调用保留单次 floor 合法性检查，构造期配置检查不变。10 项相关 CPU 测试及一次真实 AdamW/Weight EMA update 完成；CUDA/BF16 目标设备、正式容量和真实学习仍待统一验证。

R15 将相对/世界中面及实体角点恢复为普通 FP32 符号矩阵、半长宽和旋转列轴广播；实体两面各偏移半厚度，保留完整 h 与八种 D4 等价性。历史固定 12 特征及相对四角 mean/max 编码、跨步梯度不变，删除角点专用精确字乘积及自定义 AD，损失自身旧辅助仍按 R17–R24 迁移。30 项相关 CPU 测试及一次真实 AdamW/Weight EMA update 完成；目标 CUDA/BF16、正式容量、真实学习及自主 EOS 待统一验证。

R16 统一 Plate 四字段与 shape/dtype/device 消费边界，训练对 N 个 ADD raw/参数化几何及全部 N+1 EOS 合并一次有限值判定，生成只在 ADD 检查并提交候选，终端几何不读取。去掉内部匹配与重算的重复元数据检查，保留全局 Hungarian、活几何梯度及代价、损失、梯度的真实异常保护。50 项相关 CPU 测试和一次真实 AdamW/Weight EMA update 完成；目标 GPU、正式容量与真实学习仍待统一验证。
