# RGFormer 功能覆盖与验收清单

本清单将 DESIGN §11 转化为现行可核对的工程验收项目。当前基线 v4.1.350 / EC-350。P0–P4 是职责覆盖范围，P5 按 DESIGN §11.2 实测。原 P0–P5 验收条目及原有历史勾选状态全部保留；[x] 仅代表相应明确记录的验证范围，不等于目标 GPU 或真实数据验收完成。专项待验见 DEFERRED_VALIDATION.md；近期历史实测及完整旧记录定位见 CONSTRUCTION_REPORT.md；最近交付核验见 FINAL_PACKAGE_CHECK.txt。本轮直接相关 CPU 回归结果见 FINAL_PACKAGE_CHECK.txt；不改变各专项原有目标实机待验状态。

## P0 · 数据与基础接口

| 验收项 | 应提交的测试证据 |
| --- | --- |
| [x] TXT 读取（CPU 基础验证） | 三列、单点、科学计数法、重复点、空行/非法字段错误；合法点读取为 `[M,3]`；EC-15 紧凑读取 FP32 逐位一致及长文件晚发错误通过 |
| [x] JSON 参数（CPU 基础验证） | 参考字段、正尺寸、行存储列轴、非对称旋转、完整厚度与板件几何 |
| [ ] SQLite（Linux 只读/主键/spawn 已通过，目标 Windows 待验） | 只读主键查询；初始化不枚举整表、不扫描所有几何；相对/绝对路径及中文空格路径；独立 worker |
| [x] 样本与抽样预算（CPU 基础验证） | 有放回重复索引；正常阶段恰有 U×A×B 次取样；固定评价索引；互不消费模型 RNG |
| [ ] 空间均衡采样（CPU 已通过，GPU 待验） | 网格中心、同距排序、稳定顺序、源索引、padding 零值/有效 mask；不截断超出扫描包围盒的参考 |
| [x] 原始精度（CPU 基础验证） | 训练 FP32，评价读取原始参考 float64；不重新归一化或将 FP32 参考反算为 float64 |

包内 `tools/check_package.py` 是现成的人工样例完整性核验工具；以上项目必须另写实际 RGFormer 实现测试。

## P1 · 几何与数值基础

| 验收项 | 应提交的测试证据 |
| --- | --- |
| [x] 6D 旋转/尺寸（CPU 基础验证） | 非退化、近零和近共线输入；右手正交、有限输出及合法梯度；raw 非有限值不能被参数化隐藏 |
| [x] GC/CGC（CPU 直接公式前后向已验证；目标 GPU 待验） | 原始公式及分解动态权重对比；前向与梯度；各尺度独立参数/共享投影；连续参考可微 |
| [x] 邻域/统计（CPU 全局半径、RMS、协方差/特征值已验证；GPU 待验） | 全样本半径对 chunk 一致、最大 K 前缀、零距离/空邻域、协方差与可选特征值、无非法 softmax；EC-15 重叠尺度复用、统计配置隔离与有限大距离 RMS CPU 通过 |
| [ ] CA/Geometry EMA（CA/Geometry EMA 已实施并通过 CPU 测试；结构层联调已通过，目标 GPU 待验） | 组共享/不共享；ECA 初值；组门与残差；零层及关闭行为；padding 一致 |
| [ ] 精度（板件几何、GC/CGC、EMA/Attention/观测 Encoder/双记忆及完整增量网络 CPU autocast 已验证；CUDA 待验） | 在 autocast 中明确验证 FP32 关键路径、BF16 合法舍入及有限梯度，不用空测试或吞异常 |

## P2 · 完整网络与增量解码

| 验收项 | 应提交的测试证据 |
| --- | --- |
| [x] Stem/Transition/GRC（CPU 小容量已通过，CUDA 待验） | 固定容量构造、同容量投影、跨级 GC、各分支独立参数、正确 DropPath 顺序 |
| [x] 双记忆（CPU 两份记忆、参考更新及 Decoder 固定 K/V 已通过；CUDA 待验） | 多级插值、同级直接源索引、重合点零距离处理、结构参考更新、固定 K/V 投影 |
| [x] 历史编码（CPU） | D4 等价表示、长短边及法向外积、四角池化、BOS 及位置索引 |
| [x] Decoder 缓存（CPU） | 单步与同权重因果卷积一致；历史长度、关系偏置方向、每层双记忆读取、卷积缓存边界；EC-18 非法缓存形状/数量拒绝、核宽1真实空缓存 |
| [x] 跨步梯度（真实增量网络及正式 Plate/EOS 损失 CPU 已通过） | 后续板件损失对早期预测板存在梯度路径；检查点开关前后合理一致；不得 detach |
| [x] Head 与动作（训练 N+1、候选入历史与自主生成 CPU 已通过；CUDA 待验） | 12维 raw 几何及1维 EOS；中途 EOS 在训练中忽略；推理未 ADD 候选不入历史 |
| [ ] 结构配置（默认及小容量构造、六参数组已验证；小容量 CPU 完整模型文件严格加载已通过，目标设备待验） | 多个固定容量独立构造；严格权重加载；非法组数/维度/阶段结构覆盖明确拒绝 |

## P3 · 监督、训练与状态文件

| 验收项 | 应提交的测试证据 |
| --- | --- |
| [x] D4/Hungarian（CPU 直接数学、全局匹配、梯度通过；CUDA 待验） | 参考排列不变性、几何等价、代价矩阵与匹配后可微代价同公式，厚度尺度一致 |
| [x] EOS（CPU N+1 自身预测与平衡 BCE 通过；CUDA 待验） | ADD/EOS 平衡 BCE，N+1 步、自身预测历史、无 teacher forcing |
| [x] 梯度累积（CPU 真实窗口、AdamW 与异常注入通过；CUDA 待验） | 逐样本 backward，按实际样本数归约；固定预算；clip 非有限报错且不推进更新 |
| [x] 阶段（CPU 真实三阶段、冻结/解冻、动量继承/重置、Weight EMA、LR 与基础配置隔离通过；正式评价恢复 CPU 已联调；CUDA 待验） | 独立基础配置合并、固定模型、LR 边界 U=1/warmup=0、AdamW/EMA 继承及冻结解冻 |
| [x] 正式评价状态（CPU 真实更新及失败/取消恢复；CUDA、Windows 待验） | 原权重/模式/计算设置/RNG 恢复，失败与取消处理，固定样本不替换；EMA 评价不污染 raw |
| [x] last/best（CPU 实际更新保存、严格往返、故障保留与目录保护已通过；目标 Windows/CUDA 待验） | schema_version=2、CPU 独立快照、原子写入、严格加载、EMA 缺失时报错、目录保护 |
| [ ] 日志（真实训练 CLI、JSONL/CSV 已验证；TensorBoard 实际接口已实现，依赖缺失待真实事件读回） | 实际 update、抽样次数、各损失、准确率、评价指标及错误；记录 h0 与数据库来源 |

## P4 · 统一自主生成与几何评价

| 验收项 | 应提交的测试证据 |
| --- | --- |
| [x] 单一生成函数（CPU 控制流与真实小容量网络 FP32/BF16 已通过；CUDA、正式调用联调待验） | 正常 EOS、空 EOS、提前/延迟 EOS 测试；超时/取消/数值失败；无固定板数上限 |
| [x] 真实网络独立推理（CPU 实际文件加载、无 DB/YAML/h0、统一生成与输出已通过；目标 CUDA CLI 待验） | 只给模型文件和新 TXT，在原数据库不可访问时仍加载与生成；移动模型文件不改变行为 |
| [x] 中面评价（CPU 实际评分、独立 JSON CLI 已通过） | 使用 `examples/geometry/cases.json` 的解析预期；验证面积加权、参考直径、拆合板、空预测 |
| [x] 材料 IoU（CPU 固定 PCG64、独立积分参考及解析案例通过） | 仅启用时报告；重复板、相同与分离体；固定积分位置与并集唯一计数 |
| [x] best 排序（CPU 固定 K 及三量舍入已验证；实际 best 文件写入 CPU 已通过） | 固定样本分母、失败计0、距离 null、同分保留原 best、不完整评价不更新 |
| [x] 导出（CPU 实际 JSON/PLY 字节读回、几何外向绕序、完整 XYZ、部分失败及冲突保护通过；目标 Windows/第三方 PLY 软件待验） | JSON/PLY 对齐、完整厚度、三角面绕序、异常部分结果与输出文件冲突；JSON/PLY 单文件原子不覆盖发布、失败不留残缺最终文件；抽样评价不逐对象导出 |

## P5 · 整网实测（按 DESIGN §11.2 顺序）

| 阶段 | 状态及应留存证据 |
| --- | --- |
| [ ] 小容量整网 | `configs/smoke.yaml`；前向、N+1、匹配、反向、AdamW/EMA 已通过 CPU 诊断；完整评价及 last/best CPU 已联调，独立推理及输出 CPU 已联调，训练 CLI 真实 CPU 更新及 JSONL/CSV 已联调；EC-14 CPU 完整链路已执行（真实 timeout、last、实际 JSON/PLY 再评价）；真实 TensorBoard 与目标 CUDA CLI 待验；随机权重允许生成失败 |
| [ ] 单样本学习 | 独立诊断 run；raw 几何和 EOS 学习曲线、可视化及实际自主结果 |
| [ ] 少量真实对象 | 真实配对联调；变长板件数、漏板/重复板、厚度项、EOS 可靠性 |
| [ ] 默认容量性能 | EC-16 `diagnose.py train` / `diagnose.py infer` 已接通真实后端；小容量 CPU 真实计时与 CPU SDPA 算子已测，目标 Windows/Blackwell GPU 默认容量及真实板数分布、峰值显存、编码/GC/CGC/解码/匹配/反向、数据等待和实际 CUDA SDPA 后端仍待验。 |
| [ ] 正式随机训练 | 用户实际数据库；真实训练预算、固定评价集合与最佳权重来源；不承诺全库覆盖或独立泛化 |

正式训练之前，应通过 P0–P4 的相应测试并完成 P5 前四阶段。模型学习质量和资源验收以目标硬件/真实数据实际结果为准，不能以设计估算或人工样例代替。

当前恢复施工整理不取消任何未完成的验收条款。统一用户验证顺序见 README §7；实测结果与目标依赖/真实数据阻塞继续记录于 DEFERRED_VALIDATION.md。

## 当前恢复基线全量 CPU 核验

- [x] 完整 `python -m unittest -v test_core` 实际执行 686 项：676 通过、10 跳过、0 失败、0 错误，349.549s，退出码 0。 仅为输入 v4.1.243 的历史 CPU 基线（本版未重跑），P0–P5 及历史专项状态不变；跳过用例、环境及真实 workflow 见 FINAL_PACKAGE_CHECK.txt。

## 历史恢复基线及数值专项统一验收

- [x] 历史 EC-91 恢复施工 CPU 全量 `test_core` 已执行：376 项（366 通过、10 跳过、0 失败、0 错误，97.858s），未改变既有 P0–P5 的目标设备验收状态。
- [ ] 9 项 CUDA 与 1 项实际 TensorBoard 用例需在目标环境真实执行；第三方 PLY 兼容性与实际学习/资源仍待验。

- [ ] 在目标 CUDA BF16 执行 `test_core` 及累计待验所列专项，核查真实设备分支、有效/无效边、FP32/BF16 梯度、FTZ、checkpoint 与高阶反向、近抵消和可表示范围、状态及真实资源开销。原专项回归代码全部保留。
- [ ] EC-91：核对有限低范数、极小裁剪系数、超 FP32 正规阈值、非有限拒绝、原位梯度身份、真实 AdamW 及 raw/EMA 状态。历史 CPU 直接相关 24 项（23 通过、1 CUDA 跳过）不替代目标实测。
- [ ] 执行 DEFERRED_VALIDATION.md 其余全部仍有效事项；不要将历史测试、定向算例或短训练 timeout 等同于学习质量或正常 EOS。

- [x] EC-92：CPU 专项两项通过，独立四项精确参考、可表示中间溢出、普通/无效/真实非有限路径、广播和高阶 VJP、实际 GC/CGC FP32/BF16 边权前后向及 checkpoint。
- [ ] EC-92：目标 CUDA FP32/BF16、实际 GC/CGC 与默认容量资源测量（候选同步、临时分块和总体峰值/耗时）待验，具体入口见 DEFERRED_VALIDATION.md。
- [x] EC-92：五模块相关回归 193 项（188 通过、5 CUDA BF16 跳过），真实小容量工作流 1 项通过；未重跑全量。固定评价/推理 timeout 仍为真实学习待验，非正常 EOS。

- [x] EC-93：实际 GC/CGC FP32/BF16 近抵消消息、共享组、两种 chunk、checkpoint、学习型核/位置/边权/输出投影、输入特征及连续参考梯度的独立参考；GC padding 保持隔离，当前 CPU 专项通过。
- [ ] EC-93：目标 CUDA 原生乘加融合、FP32/BF16、FTZ 及默认容量实际资源，统一待验；不承诺各后端舍入一致。
- [x] EC-93：相关六模块 195 项（190 通过、5 CUDA BF16 跳过、0 失败、0 错误）；含真实小容量工作流，未重跑全量；实际 timeout 未视作正常 EOS。

- [x] EC-94：统一生成的 27 项 FP32 合并传输、原始及参数化几何完整有限检查、15 项独立快照、真实模型全部板参数逐位一致、EOS 不读取几何、长 ADD 序列与保护/异常的 CPU 专项通过；旧的几何检查/快照保护测试扩展覆盖合并传输、CPU 检查及最终快照三个边界。
- [ ] EC-94：目标 CUDA 上合并传输的逐位一致性、动作/异常保护、实际逐步同步成本、默认容量性能与显存待验证；具体入口见 DEFERRED_VALIDATION.md。
- [x] EC-94：相关六模块 50 项（47 通过、3 CUDA 跳过、0 失败、0 错误）；真实小容量工作流及独立评价/部署/诊断均执行；未重跑全量，timeout 仍非正常 EOS。

- [x] EC-95：超容量所选网格连续段及代表点独立参考、默认容量、重复点、近距离与精确并列、全部/仅被选网格单点、随机补足、padding/source ID、设备局部随机源隔离；CPU 采样专项8项通过，240组新旧生产实现精确对照一致。
- [ ] EC-95：目标 CUDA 同设备随机序列/采样坐标/源索引一致性、动态 repeat_interleave 工作区与同步成本、真实扫描和 DataLoader/层级采样资源待测。
- [x] EC-95：相关九模块 174 项（167 通过、7 CUDA BF16 跳过、0 失败、0 错误）；真实小容量训练、评价与部署闭环通过，未重跑全量，timeout 非正常 EOS。

- [x] EC-96：实际 Weight EMA bounded pack、同源设备、两类组上限、标量/非连续布局/空/较大张量/FP64 源及非浮点 buffer、原状态存储及快照、近抵消独立有理数参考、非有限传播与结构形状预检；CPU 优化专项 16 项通过，真实默认模型与 smoke 的 6 次 EMA 对照首次及末次全部状态一致。
- [ ] EC-96：目标 CUDA 及跨设备 EMA 状态、原生 kernel rounding/FTZ、打包及候选工作区峰值和实际端到端更新性能待验。
- [x] EC-96：相关六模块 57 项（53 通过、4 跳过、0 失败、0 错误）；真实训练/评价/权重/部署/诊断闭环已执行，未重跑全量，timeout 非正常 EOS。

- [x] EC-97：513块真实参数化板的 FP32 guard 分块与所有字段非有限故障、raw -inf 映射有限参数、终止 EOS logit、非连续布局、元数据、原图梯度；真实小容量 FP32/BF16 checkpoint 监督与原逐张量 guard 全部 loss/metrics/参数梯度完全一致。新增3项专项通过。
- [ ] EC-97：目标 CUDA 同设备 FP32 合并检查、非连续布局与异步错误、实际分块 cat/有限性算子调度及长序列训练峰值/耗时待验。
- [x] EC-97：相关七模块 111 项（107 通过、4 CUDA 跳过、0 失败、0 错误），真实小容量监督/训练/评价/部署工作流；未重跑全量，timeout 不视作正常 EOS。

- [x] EC-98：八种 D4 唯一最优、并列首项、宽范围与混合单位、选中四角径向图及未选梯度支持、checkpoint 和高阶导数；实际24×24 Hungarian 含重复参考与四板参数梯度。新增2项专项通过；实际新旧生产64×64全局匹配及五种配对规模的值/梯度精确一致。
- [ ] EC-98：目标 CUDA D4 离散索引、匹配后径向重算、FTZ/舍入、完整真实 N+1 训练、saved tensors/实际峰值显存与计时待验。
- [x] EC-98：相关六模块 124 项（120 通过、4 CUDA BF16 跳过、0失败、0错误），实际小容量监督/训练/评价/部署闭环；未重跑全量，timeout 不视作正常 EOS。

- [x] EC-99：结构层内各 CGC 的真实连续几何复用、两个结构层的不同参考、共享/独立 EMA 组、非整除分块、训练 Dropout/RNG、FP32/BF16 checkpoint、真实参数与观测/参考梯度、原状态键、预算边界及无状态独立 backward；新增2项 CPU 专项通过。实际 EC-98 原生产层对照两容量及两精度的输出/RNG 精确一致，U 梯度存在普通累加舍入差异。
- [ ] EC-99：目标 CUDA 共享几何图、极端范围分支梯度累加、checkpoint 与真实整网资源/性能待验；缓存预算不是容量或总峰值上限。
- [x] EC-99：相关五模块 181 项（177 通过、4 CUDA BF16 跳过、0失败、0错误），含实际完整小容量训练/评价/部署；未重跑全量，timeout 非正常 EOS。

- [x] EC-100：真实 Stem/Encoder 静态同集合跨 GC 复用、独立 EMA 组、原源索引与非有限 padding、FP32/BF16 checkpoint、Dropout/RNG、全部参数梯度、缓存预算及尺度/块/最大K身份、可微坐标回退；新增2项专项通过。默认 Fine 两实际 GRC 前向输出与不复用路径精确一致；原 EC-99 生产层小容量全部指标、897梯度条目及RNG一致。
- [ ] EC-100：目标 CUDA FP32/BF16 复用/流式与checkpoint、缓存生命周期/峰值、真实整网性能待验；原累计学习与正常EOS待验仍有效。
- [x] EC-100：相关六模块 202 项（197 通过、5 CUDA BF16 跳过、0失败、0错误），含真实完整小容量训练/评价/部署；未重跑全量，timeout 非正常 EOS。

- [x] EC-101：真实 GRC 整块/残差级非重入checkpoint 对照，FP32/BF16、局部/全局关闭、冻结模块输入梯度、非有限 padding、Dropout/DropPath及Attention随机态、所有参数梯度、no_grad不触发重算；新增2项专项通过。正式Fine 1024×96 BF16真实单块CPU各两进程前后向峰值RSS中位数降低26.54%，同损失及输入梯度范数。
- [ ] EC-101：目标CUDA BF16实际峰值显存、残差checkpoint重算时间/调度/allocator、完整训练与冻结状态、共享静态缓存生命周期待验；不保证加速。
- [x] EC-101：相关六模块 129 项（124 通过、5 CUDA BF16 跳过、0失败、0错误），真实小容量完整训练/评价/部署；未重跑全量，timeout 非正常EOS。

- [x] EC-102：实际 StructureLayer 整层/分支 checkpoint 对照，预算内可微几何不可变输入、共享/独立EMA、FP32/BF16、冻结权重、空观测/NaN padding、原随机状态及四类输入和全部参数梯度、预算回退/no_grad；新增2项专项通过。正式64/512 Token、256通道单层BF16 CPU各两独立进程前后向峰值RSS中位数降低8.21%，损失及四类输入梯度范数一致。
- [ ] EC-102：目标CUDA实际重算、几何checkpoint生命周期、极端范围共享梯度、实际整网峰值与性能待验；原预算不变，不保证加速。
- [x] EC-102：相关六模块 207 项（202 通过、5 CUDA BF16 跳过、0失败、0错误），真实小容量训练/评价/部署闭环；未重跑全量，timeout 非正常EOS。

- [x] EC-103：真实7步 RGFormer 自回归，原直接关系/新独立checkpoint、FP32/BF16、冻结Decoder、原每步一次共享构造与反向重放、完整历史、早期预测/双记忆/全部参数梯度和RNG精确对照；BOS、禁用关系、不可微历史/no_grad跳过重算；新增2项专项通过。长前缀关系子图实际保存字节与2048步CPU进程峰值下降，有额外反向时间成本。
- [ ] EC-103：目标CUDA实际共享关系重放、补偿与全历史梯度、不同真实板数的整网峰值/吞吐及checkpoint开关取舍待验；不保证加速或固定显存节省。
- [x] EC-103：相关六模块 116 项（111 通过、5 跳过、0失败、0错误），真实小容量完整训练/评价/部署；未重跑全量，timeout 非正常EOS。

- [x] EC-104：实际 GCResidual 整残差/原查询块 checkpoint 对照，同集合/跨集合、FP32/BF16、冻结权重、非整除分块、重复源点及非有限padding、可微源投影共用、全输入/参数梯度、RNG、单块/可微坐标回退和 no_grad；新增2项专项通过。正式Stem首个8192→1024点BF16跨集合残差，各两独立CPU进程峰值RSS中位数降低18.31%，损失及输入梯度范数一致。
- [ ] EC-104：目标CUDA静态GC分块重算、实际源投影图持有/释放与梯度汇合、allocator峰值及整网吞吐待验；不保证固定显存收益或加速。
- [x] EC-104：相关六模块 210 项（205 通过、5 CUDA BF16 跳过、0失败、0错误），真实小容量训练/评价/部署闭环；未重跑全量，timeout 非正常EOS。

- [x] EC-105：真实GRC原残差/新GC分块及独立Attention重算，FP32/BF16、共享/独立EMA、冻结、无GC分支、重复坐标及非有限padding、源投影一次执行、全梯度及RNG、单块/可微/no_grad回退；新增2项专项通过，保留EC-101原残差级回归。正式Fine单GRC BF16 CPU各两独立进程峰值RSS中位数降低36.74%，损失及输入梯度范数一致。
- [ ] EC-105：目标CUDA实际GRC/EMA/Attention重放、完整梯度与RNG、源投影及小型图持有、不同阶段/冻结配置的整网资源和时间取舍待验；不保证固定显存节省或加速。
- [x] EC-105：相关六模块 212 项（207 通过、5 CUDA BF16 跳过、0失败、0错误），真实小容量训练/评价/部署闭环；未重跑全量，timeout 非正常EOS。

- [x] EC-106：真实空间Attention整模块/原查询块checkpoint，FP32/BF16、偏置开关、冻结、空记忆、可微坐标、NaN padding、完整K/V、Q/K/V投影只执行一次、全部输入/参数梯度与RNG；单块/no_grad和GRC单Attention块回退，原GC分块对照扩展；新增2项专项通过。正式Fine单Attention BF16 CPU峰值RSS中位数降低26.37%，完整GRC仅0.79%。
- [ ] EC-106：目标CUDA SDPA后端、空间偏置与可微投影/坐标图持有、实际峰值allocated/reserved、重放时间及整网吞吐待验；不将局部收益作为整网保证。
- [x] EC-106：相关六模块 214 项（209 通过、5 CUDA BF16 跳过、0失败、0错误），真实小容量训练/评价/部署链路；未重跑全量，timeout 非正常EOS。

- [x] EC-107：严格XYZ原float64→FP32位模式及语法/范围/错误行号保留；新增标量范围及十进制转换专项通过，含4096随机十进制、signed zero、次正规、最大有限值、相邻越界值与三轴非有限检查；百万点TXT及实际Dataset采样对照，原/新全部输入与输出一致，读取和Dataset耗时中位数分别下降29.72%和24.51%。
- [ ] EC-107：目标Windows/Python3.11/NumPy及实际大规模数据、磁盘和多worker供数/训练等待待验；不保证整网加速比例。
- [x] EC-107：相关六模块 89 项（86 通过、3 跳过、0失败、0错误），实际小容量训练/评价/部署链路；未重跑全量，timeout 非正常EOS。

- [x] EC-108：严格混合进制网格序号与原字典序对照，含int64两端、完整2^63可编码箱、重复键、不可编码跨度/乘积回退；实际完整采样的原/新位模式、mask、源索引、RNG一致，覆盖重复点/NaN padding/随机补足/宽网格及小输入回退；新增2项专项通过。百万点均匀及平面CPU采样中位耗时降低12.26%和8.32%，30万密集分布增加1.77%。
- [ ] EC-108：目标Windows/Python3.11/CPU PyTorch int64边界、实际工业点云分布、worker内存/供数与GPU原排序回归待验；不保证任意分布或整网加速。
- [x] EC-108：相关六模块 113 项（109 通过、4 跳过、0失败、0错误），实际小容量训练/评价/部署链路；未重跑全量，timeout 非正常EOS。

- [x] EC-109：训练固定扫描按需LRU，实际主键/参考读取、共享扫描的不同记录、FP32位模式/掩码/RNG、独立返回存储、文件异常及变化、LRU和字节/条目预算、配置隔离、pickle/PID/close与实际Linux spawn DataLoader专项；百万点重复读取CPU四次累计中位8.955→2.202s，完整样本一致。固定评价/独立推理不使用训练缓存。
- [ ] EC-109：目标Windows spawn/pin_memory、多worker缓存生命周期、真实大库命中率与冷读成本、主机内存及完整训练吞吐待验。仍要求不可变数据快照，文件签名非内容校验，不承诺检测同元数据改写或所有底层I/O错误。
- [x] EC-109：相关五模块 87 项（84 通过、3 跳过、0失败、0错误），真实小容量训练/评价/部署链路；未重跑全量，timeout 非正常EOS。

- [x] EC-110：原全中面点及精确矩形距离不变；向外舍入局部tile区间、真实最小值上界/严格下界排除、原点序归位、数值范围不确定完整回退，旋转/零及非零最小值/宽数值范围/取消专项通过。拆合板双向点板对131072→81824；三个实际合成几何场景完整指标一致。相关三模块55项（54通过、1跳过、0失败/错误）；真实小容量链路完成，timeout非正常EOS。
- [ ] EC-110：目标Windows/NumPy精确下界、极值/取消、真实拆合板规模的CPU资源与耗时待验；不承诺全部几何场景加速，不以合成评价代替真实学习。

- [x] EC-111：真实原生AdamW二阶矩及参数溢出、全部实际写入状态非有限拒绝、最大有限FP32不误拒、设备/dtype分组、冻结及未参与参数状态保持；真实小容量正式N+1损失/反向导致二阶矩溢出时update/EMA不推进、未调用评价、清理梯度并停止单次run；新增3项CPU专项通过。
- [ ] EC-111：目标Windows/CUDA原生无穷范数foreach后端的NaN/Inf与最大有限值、设备分组、实际梯度/矩状态、失败边界及每次更新额外资源/吞吐待验；不回滚已失败原位写入、不支持重试。
- [x] EC-111：相关五模块 86 项（83 通过、3 跳过、0失败、0错误），含实际训练失败边界、成功更新、正式评价/权重及部署闭环；未重跑全量，timeout 非正常EOS。

- [x] EC-112：原TwoDiff及原角点差补偿表达式精确对照，广播/非连续输入、signed zero、近抵消、宽指数、非有限传播、输入不修改、no_grad/inference_mode、检查点及一二阶VJP；新增1项CPU专项通过。实际512×512矩阵、Hungarian、损失和四类输入梯度位模式一致；CPU峰值降低，非普遍加速。
- [ ] EC-112：目标Windows/CUDA原位scratch/广播out算子、FP32几何与BF16外层、实际多板规模匹配显存/耗时及完整训练吞吐待验；CPU RSS非GPU显存。此前v4.1.111合成单板80 update正常EOS证据另附，真实P5验收未完成。
- [x] EC-112：实际相关三模块 65 项（63 通过、2 跳过、0失败、0错误），原数学/梯度及完整训练部署短链路；未重跑全量，timeout 非正常EOS。

- [x] EC-113：实际 CPU 采样定向 12 项通过，含先选择完整点段后排序、重复/并列/有符号零、mask、源索引及 FP32 位模式、单点捷径、宽键回退和 RNG 隔离；三类 50 万点输入原/新逐位一致，适合的三维体分布采样明显减时，回退场景未获益。
- [ ] EC-113：四模块联合回归触及环境 40 秒限制，未完成；目标 Windows/NumPy/Torch CPU 工作区、真实数据占用分布、worker 并发与整网吞吐，统一回归和原目标 CUDA/真实学习待验。

- [x] EC-114：原 decoder checkpoint 内历史板编码及 raw/EOS 预测头重算；实际五板 N+1 正式监督、末端 EOS 到首块 ADD 的梯度、冻结模块、CPU FP32/BF16、随机状态、参数独立需梯度及 no_grad 路径等原/新对照通过。相关 30 项：28 通过、2 CUDA 跳过；12 板实测外层 hook 可观察保存状态减少，非整网峰值。
- [ ] EC-114：目标 Windows/CUDA BF16、实际长序列/默认容量显存峰值与重算耗时、真实多板学习和全部既有待验；未重跑全量 test_core。

- [x] EC-115：实际四板 N+1 正式监督中固定记忆前向投影次数、原 K/V 值及双记忆/全参数梯度、FP32/BF16、冻结 Decoder、RNG、实际反向重算、仅参数梯度、NaN padding/空记忆和无梯度直行的对照通过。相关32项（30通过、2 CUDA跳过）；正式 Decoder 独立投影保存状态减少，非整网峰值且有重算开销。
- [ ] EC-115：目标 Windows/CUDA、实际整网峰值及耗时、阶段冻结与真实多板学习、原累计待验和全量 test_core 保持，见 DEFERRED_VALIDATION.md。

- [x] EC-116：同一宽旋转板 D4 八等价、原分量/中心差溢出而实际平均可表示、实际 Hungarian 和混合行、原 beta、独立 float64 代价及全部板参数梯度、大上游中心 VJP、高阶中心方向、真实不可表示/非有限拒绝；新增2项 CPU 通过，完整监督相关39项（38通过、1 CUDA跳过）。
- [ ] EC-116：目标 CUDA/FTZ、宽范围舍入边界、额外范围判定同步及异常工作区、真实整网资源、原累计待验与全量 test_core 保持，见 DEFERRED_VALIDATION.md。

- [x] EC-117：真实跨边缘细板覆盖率 C、正距离与真正接触、负向面、相对轴置换、两种幅值顺序及宽二进制尺度；全部三轴材料包含关系、完整首覆盖 PCG64 计数与 IoU、点/板分块、筛选下界和取消保留。新增两项通过；相关56项（55通过、1 CUDA跳过）。
- [ ] EC-117：目标 Windows/NumPy 同算例、真实几何评价资源与耗时、正式固定评价和独立 JSON 统一回归；不替代累计待验及 P5 学习验收，见 DEFERRED_VALIDATION.md。

- [x] EC-118：实际中心投影和乘积尾字独立 Fraction 参考、符号/轴置换、宽二进制尺度、真实中面间隙及材料分离评分、不同点/板块；新增两项 CPU 通过；相关58项（57通过、1 CUDA跳过）。
- [ ] EC-118：目标 Windows/NumPy 同算例、真实板分布与 CPU 评价时延/资源、固定评价与统一整网回归；原累计待验及 P5 保留。

- [x] EC-119：非共享相对旋转轴近抵消低字、独立 Fraction 乘积尾字、符号/轴置换、共享轴精确身份、宽指数及普通路径、实际中面命中和有序材料首覆盖；新增两项通过；相关60项（59通过、1 CUDA跳过）。
- [ ] EC-119：目标 Windows/NumPy 同算例、真实旋转板分布下 CPU 评分资源/时延、统一固定评价及全量回归；既有累计待验和 P5 学习资源验收保留。

- [x] EC-120：局部投影乘积低字、法向位移抵消、正负盒面与符号翻转、宽尺度、普通/共享轴路径、实际中面命中与PCG64首覆盖；两项专项通过，相关62项（61通过、1 CUDA跳过）。
- [ ] EC-120：目标 Windows/NumPy、真实工业旋转板密度与补偿开销、固定评价及全量回归；累计历史待验不变。

- [x] EC-121：实际中心相减舍入尾字、正负号、双方向、普通/共享轴、2**±300尺度、超宽指数及乘积尾字联合抵消、完整中面与材料首覆盖；新增2项通过，相关64项（63通过、1 CUDA跳过）。
- [ ] EC-121：目标 Windows/NumPy、真实板分布下 CPU 资源和评价时延、全量回归及原累计待验保持。

- [x] EC-122：原中心差及旋转乘积低字、单位/非单位轴、双向及正负面、真实接触和外部、2**±300 尺度、共享轴置换与实际局部中点采样、目标分块/最小值/板级与 tile 下界、独立 Fraction 及实际 PCG64 材料首覆盖；新增2项通过，相关66项（65通过、1 CUDA跳过）。
- [ ] EC-122：目标 Windows/NumPy、真实板分布下中心残差字准备和补偿候选的资源/评分时延、全量回归及原累计待验保持。

- [x] EC-123：非共享旋转系数两字、共享轴精确身份、正负方向及 2**±300 尺度、真实中点接触、独立 Fraction/PCG64 材料首覆盖、目标筛选和点 tile 与不剪枝结果一致；新增2项通过，相关68项（67通过、1 CUDA跳过）。
- [ ] EC-123：目标 Windows/NumPy、真实板分布下相对旋转残差准备、额外缓存及窄相位代价、全量回归；全部历史待验保持。

- [x] EC-124：宽指数抵消、同号极小乘积、最终次正规双舍入、独立 Fraction、真实中点与 PCG64 首覆盖、符号方向及不同分块；新增2项通过，相关70项（69通过、1 CUDA跳过）。
- [ ] EC-124：目标 Windows/NumPy/Python、整数归约回退触发率及真实评价资源、全量回归；全部旧待验保持。

- [x] EC-125：实际 PLY 中面/实体完整角点抵消、符号方向、次正规半尺寸、真实溢出拒绝、分块与拓扑；新增2项通过，相关79项（78通过、1 CUDA跳过）。
- [ ] EC-125：目标 Windows/Python/NumPy、第三方 PLY 读回、真实板件分布下导出资源与耗时；全量回归及全部旧待验保持。

- [x] EC-126：实际中面覆盖及参考直径的三轴次正规距离误差、独立 Decimal 参考、符号、最低正规 binade、普通/零轴路径、标量、空块及分块剪枝；新增2项通过，相关81项（80通过、1 CUDA跳过）。
- [ ] EC-126：目标 Windows/Python/NumPy 的极小范数路径、真实评分 CPU 耗时与内存、统一全量回归；保留全部累计待验。

- [x] EC-127：实际历史七维关系的正负投影、真正零、联合乘积与中心差近抵消、Fraction 参考、法向翻转、两头关系 MLP、BOS/ADD、CPU FP32/BF16 checkpoint 及中心/旋转 VJP；新增2项通过，相关85项（82通过、3 CUDA跳过）。
- [ ] EC-127：目标 Windows/CUDA BF16 下的同类关系输入、跨步完整梯度、长历史开销、真实训练及统一全量回归；全部累计待验保持。

- [x] EC-128：独立 Fraction、正负号、轴置换、实际 6D 法向、真零、可表示次正规第三项、主导乘积低字不等与有效中心低字隔离、两条历史法向关系及真实 BOS/ADD、两头 MLP、CPU FP32/BF16 checkpoint、中心/旋转 VJP；新增2项定向通过，相关87项（84通过、3 CUDA跳过）。
- [ ] EC-128：目标 Windows/CUDA BF16、FTZ 与长历史资源、统一全量回归、真实数据学习及全部旧待验。


- [x] EC-129：新增2项及相关7项定向测试通过（历史本轮证据）；完整模块回归此前超时，保留原待验。
- [ ] EC-129：目标 Windows/CUDA、完整模块与全部旧待验。
- [x] EC-130：实际宽跨度中心差尾字联合真零/非零、独立有理数位模式、整数 nearest-even、符号/轴置换、真实 BOS/两次 ADD、两头关系 MLP、FP32/CPU BF16 checkpoint 与中心/旋转 VJP；新增2项、直接相关15项通过。
- [ ] EC-130：目标 Windows/CUDA FP32/BF16、FTZ、整数路径、实际同步/资源/长历史、全量回归与真实数据学习及全部旧待验。

- [x] EC-131：实际正常FP32因子乘积独立下溢、同号/异号假零与误非零、最低正规边界、中心尾字联合、独立 Fraction、轴置换、非连续广播及超过4096候选分块、原双线性一二阶 VJP、真实 BOS/两次 ADD 与 FP32/CPU BF16 checkpoint 关系 MLP；新增2项、直接相关18项 CPU 测试通过。
- [ ] EC-131：目标 Windows/CUDA 整数位模式、次正规/FTZ、原生 abs/MLP/SDPA 精度、实际长历史资源及完整回归、真实学习与全部旧待验。

- [x] EC-132：有限异号宽跨度非互抵主导乘积、极小第三项决定最近偶数中点、独立 Fraction 精确邻值判定、符号/轴置换、中心低字、非连续广播跨4096候选块、双线性一二阶 VJP、真实 BOS/两次 ADD 两头关系 MLP 与 CPU FP32/BF16 checkpoint；新增2项、直接相关21项 CPU 测试通过。
- [ ] EC-132：目标 Windows/CUDA FP32/BF16、真实候选率/整数归约时延及长历史资源、全量回归、实际工业学习及全部旧待验。

- [x] EC-133：实际平行板/自关系无候选快速路径、普通/非有限传播、空行、非连续广播、原数值补偿及精确回退跨4096行工作块、原双线性一二阶 VJP、实际固定 K/V、历史 checkpoint 与正式多板监督；新增2项、直接相关23项 CPU 测试通过。6个合成真实法向历史长度原/新七维输出逐位一致。
- [ ] EC-133：目标 Windows/CUDA 候选压缩同步、工作区/allocator峰值、实际长历史资源与整网吞吐、全量回归和真实学习；所有既有待验保持。

- [x] EC-134：独立 binary64 参考、极小平衡 BCE、真实阶段权重、普通及非有限路径、原 VJP、完整两板网络 FP32/CPU BF16 checkpoint、实际加权总损失与反向；完整 set_supervision 41项（40通过、1 CUDA跳过）。
- [ ] EC-134：目标 Windows/CUDA BF16、FTZ、接近舍入中点的精度、真实阶段权重与完整训练、实际资源和全量回归；所有既有待验保持。

- [x] EC-135：实际 D4/Hungarian 次正规匹配代价、阶段权重、混合尺度、普通/非有限路径、原 VJP、完整两板 RGFormer FP32/CPU BF16 checkpoint、实际加权总损失与反向；完整 set_supervision 43项（42通过、1 CUDA跳过）。
- [ ] EC-135：目标 Windows/CUDA BF16、FTZ、近舍入中点、真实阶段权重与完整训练、实际资源和全量回归；全部旧待验保持。


- [x] EC-136：实际旋转薄板相邻 FP32 宽度、实际矩阵与 Hungarian、D4八等价、矩阵和修复分块、独立 Fraction 完整中心及原四项乘积、真零、原 live VJP、FP32/CPU BF16 checkpoint、真实两板 N+1 监督和预测头反向；完整 set_supervision 45项（44通过、1 CUDA跳过）。
- [ ] EC-136：目标 Windows/CUDA BF16、整数位模式/FTZ、候选率及每 tile 同步、矩阵/匹配和实际训练资源、全量回归及全部原有效待验保持。

- [x] EC-137：实际 D4/Hungarian 次正规角点距离、二次/线性分支、精确半单位中点、D4八等价、独立存储几何参考、普通 beta 的极小分量 VJP、FP32/CPU BF16 非重入 checkpoint、真实双板 N+1 总损失及中心预测头梯度；完整 set_supervision 47项（46通过、1 CUDA跳过）。
- [ ] EC-137：目标 Windows/CUDA BF16、次正规/FTZ、近中点及混合宽/极小选中角点、实际匹配/训练资源、全量回归与全部原待验统一验证。
- [x] EC-138：正常 beta/尺寸的极小角点径向损失、独立存储参数参考、D4 八等价、多 tile、真实全局 Hungarian 纠错、混合线性/二次角点、非重入 checkpoint 及真实双板 N+1 加权损失和中心/旋转预测头梯度；完整 set_supervision 49项（48通过、1 CUDA跳过）。
- [ ] EC-138：目标 Windows/CUDA BF16、次正规/FTZ、混合尺度与近中点、候选压缩和实际训练资源；全部原待验统一验证。
- [x] EC-139：正常 beta/尺寸的真实单板及多板极小 D4 代价、全零存储成本、D4八等价、真实 Hungarian/不同 pair tile、二次/线性、宽中心、已有厚度项、CPU BF16 checkpoint/no_grad、原 live VJP、真实双板 N+1 与中心/旋转预测头；新增2项通过，完整 set_supervision 51项（50通过、1目标CUDA BF16跳过）。
- [ ] EC-139：目标 Windows/CUDA BF16、次正规/FTZ、工作单位及真实阶段权重、实际匹配和训练资源、全量回归及全部原有效待验统一验证。
- [x] EC-140：实际单/多板极小厚度成本、二次/线性、正负与真零、宽h0、角点联合、D4/Hungarian与三种tile、CPU BF16 checkpoint/no_grad、原VJP、禁用及普通路径、真实双板N+1厚度预测头；新增2项通过，完整 set_supervision 53项（52通过、1目标CUDA BF16跳过）。
- [ ] EC-140：目标 Windows/CUDA BF16、次正规/FTZ、近中点、实际权重及候选率、匹配后资源、全量回归、真实工业学习与全部原有效待验统一验证。
- [x] EC-141：实际匹配后阶段权重/N 下溢的厚度解析 VJP、正常/小 h0、正负、二次/线性、真零、外部上游、原角点 VJP、普通/禁用/冻结、原前向逐位一致及真实双板 N+1 FP32/CPU BF16 checkpoint 厚度预测头；新增2项通过，完整 set_supervision 55项（54通过、1目标CUDA BF16跳过）。
- [ ] EC-141：目标 Windows/CUDA BF16、次正规/FTZ、实际反向与 checkpoint、资源、全量回归及全部旧待验集中完成。

- [x] EC-142：实际极小 EOS 阶段组系数的解析 VJP、假零/假非零、独立 binary64 参考、正常路径与原前向、尾部、非有限上游、真实双板 N+1 FP32/CPU BF16 checkpoint 及 FP32 EOS 预测头；完整 set_supervision 57项（56通过、1目标CUDA BF16跳过）。
- [ ] EC-142：目标 Windows/CUDA BF16、FTZ、实际组系数与 checkpoint、完整实机回归及全部旧待验集中完成。

- [x] EC-143：实际 D4/Hungarian 极小四角阶段系数 VJP、假零/假非零、独立 binary64 参考、普通/宽物理范数及溢出角点分量、原前向、联合厚度边、CPU BF16 checkpoint、真实双板 N+1 FP32 中心预测头；完整 set_supervision 分组59项（58通过、1目标CUDA BF16跳过）。
- [ ] EC-143：目标 Windows/CUDA BF16、FTZ、原角点差与后续几何/网络梯度汇合、实际 checkpoint 和资源、完整实机回归及全部旧待验统一完成。

- [x] EC-144：真实两板极小联合成本、假零/假非零、D4并列与等价、全局 Hungarian、三种 tile、独立 binary64 参考、原组件/联合 total、中心/厚度 VJP、宽中心、CPU BF16 checkpoint/no_grad、真实双板 N+1 与两预测头；完整 set_supervision 61项（60通过、1目标CUDA BF16跳过）。
- [ ] EC-144：目标 Windows/CUDA BF16、次正规/FTZ、实际设备联合成本与 D4 并列、真实 checkpoint、矩阵和整网资源、完整实机回归及全部旧待验统一完成。

- [x] EC-145：匹配后样本均值假零/额外量化单位、单位及非单位阶段权重、单板缩小系数、独立 binary64 参考、角点与厚度联合、D4及逆序Hungarian、两种tile、原组件代价及中心VJP、真实双板N+1 FP32/CPU BF16 checkpoint；完整监督63项（62通过、1目标CUDA BF16跳过）。
- [ ] EC-145：目标 Windows/CUDA BF16、次正规/FTZ、原候选预筛、实际恢复工作区和整网资源、完整实机回归及全部旧待验统一完成。
- [x] EC-146：两阶段分项极小总和、两项假零、普通路径预筛、真零/非有限、原分项与 VJP、真实双板 FP32/CPU BF16 checkpoint；完整监督64项（63通过、1目标CUDA BF16跳过）。
- [ ] EC-146：目标 Windows/CUDA BF16、FTZ、预筛/工作单位、真实工业学习与累计验收统一完成。
- [x] EC-147：极小 decay 精确有限凸组合、正负与中点、最小 binary64、保守预筛、分块、原非有限传播及普通路径、真实 WeightEMA pack/状态/调度；直接相关21项 CPU 测试通过。
- [ ] EC-147：目标 Windows/CUDA、int64 radix/FTZ、跨设备状态、异常工作区及默认容量资源、共享 Decoder 归约和全部累计待验统一完成。
- [x] EC-148：正常 decay 极小结果、同/异号、零端点、补偿后极小残差、独立位模式参考、最低正规边界、非连续/分块、正常路径和非有限、默认 decay 的实际 WeightEMA pack/状态/调度；23项相关 CPU 测试通过。
- [ ] EC-148：目标 Windows/CUDA、FTZ、跨设备、候选分流资源和真实训练、全部累计待验统一完成。
- [x] EC-149：正常 decay 宽指数异号近抵消、补偿安全失败、正常正负残差、中点远端 sticky、独立 Fraction 位模式参考、4100候选跨4096、普通行隔离、实际 WeightEMA pack/调度/快照及真实默认 EMA 网络回归；25项相关 CPU 测试全部通过。
- [ ] EC-149：目标 Windows/CUDA、FTZ、跨设备与整数归约、真实资源和训练、全部累计待验统一完成。
- [x] EC-150：原双字安全分支正常舍入中点、独立 Fraction、四种尺度与两符号、实际4100候选跨4096块、非连续存储、普通行隔离、真实 EMA 状态调度及真实默认 EMA 网络回归；27项相关 CPU 测试全部通过。
- [ ] EC-150：目标 Windows/CUDA、FTZ、跨设备整数归约、候选工作区资源和实际训练、全部累计待验统一完成。
- [x] EC-151：两侧主系数舍入为1、host 补数临界舍入、独立 Fraction 位模式、严格不变行预筛、最大端点 scatter 地址边界、非连续/分块、实际 EMA pack/状态/调度及真实默认 EMA 网络回归；29项相关 CPU 测试全部通过。
- [ ] EC-151：目标 Windows/CUDA、FTZ、跨设备整数归约、极端系数候选率与资源、真实训练及全部累计待验统一完成。
- [x] EC-152：正常同号首次更新半间距、同 binade 整数判定、跨 binade 原精确候选、独立 Fraction、正负方向、奇偶、尺度、非连续/分块、真实 EMA pack/状态/调度及默认 EMA 网络回归；31项直接相关 CPU 测试全部通过。
- [ ] EC-152：目标 Windows/CUDA、FTZ、跨设备与实际位模式、首更新/跨 binade 候选率及实际资源、真实工业训练与全部累计待验统一完成。
- [x] EC-153：实际同 binade 多格点误舍入、全部合法距离整数归约、正负及双方向、格点奇偶、远端 sticky、次正规与最大指数、独立 Fraction、非连续/分块、实际 EMA pack/调度/快照及默认 EMA 网络回归；33项直接相关 CPU 测试全部通过。
- [ ] EC-153：目标 Windows/CUDA、FTZ、跨设备、同指数候选压缩/整数工作区与资源、真实工业训练及全部累计待验统一完成。
- [x] EC-154：默认及多种正常 decay 的实际跨指数多格点误舍入、局部有效指数差≤9与宽指数精确回退、正负/双向、细与粗格点中点及 sticky、次正规/最低正规/最大有限值、独立 Fraction、非连续/分块、真实 WeightEMA pack/调度/快照及真实默认 EMA 多阶段网络回归；35项直接相关 CPU 测试全部通过。
- [ ] EC-154：目标 Windows/CUDA、int64 位移/位模式/FTZ、跨设备、额外局部候选压缩和宽指数 radix 工作区、实际资源、真实工业训练及全部累计待验统一完成。

- [x] EC-155：默认及多种正常 decay 的实际异号普通更新误舍入、有效指数差≤8局部有符号整数计算、跨度9及更宽回退、跨零符号与精确真零、次正规与更细正规网格、独立 Fraction 相邻格点判定、非连续/分块、真实 WeightEMA pack/调度/快照及真实默认 EMA 多阶段网络回归；37项直接相关 CPU 测试全部通过。
- [ ] EC-155：目标 Windows/CUDA、int64 位移/位模式/FTZ、跨设备、局部异号候选及 finer 回退额外同步与工作区、实际整网资源、真实工业训练和全部累计待验统一完成。

- [x] EC-156：连续/非连续大状态外层有界工作、FP32 转换和精确舍入不变、独立 Fraction 参考、原位存储及真实 WeightEMA 调度，合法扩宽的真实 RGFormer 参数状态分块逐位对照；39项直接相关 CPU 测试全部通过。
- [ ] EC-156：目标 Windows/CUDA、跨设备及异精度 tile 传输、FTZ、实际宽结构候选工作区峰值及分块同步/吞吐；默认容量性能、真实工业训练和全部累计待验统一完成。

- [x] EC-157：有限恒值位模式及免写回、正常系数有限不同端点的精确分流、原形状原生例外、独立有理数参考、跨 tile 完整遍历、真实 pack 调度与冻结影子追赶；41项直接相关 CPU 回归全部通过。
- [ ] EC-157：目标 Windows/CUDA、实际 GPU 位模式及 FTZ、原生符号零、前置判定同步及不同活跃比例、跨设备 pack 和真实默认容量/工业学习；不以局部 CPU 计时代替整网实测。

- [x] EC-158：合法长预算末端余弦消减、整数剩余进度、峰值/下限、warmup、非零 ratio、极小 host LR、准确中点、真实原生 AdamW 模块倍率与冻结参数、实际 RGFormer 多阶段 CPU 回归；完整训练引擎51项（50通过、1目标CUDA BF16跳过）。
- [ ] EC-158：目标 Windows/CUDA 下实际调度、原生 AdamW 更新、完整实机回归、默认容量和真实工业学习；不以长预算标量及单次更新测试替代完整训练。

- [x] EC-159：真实三板 N+1、固定双记忆布局每序列一次、反向 checkpoint 无额外布局准备、FP32/CPU BF16 与冻结 Decoder、原 raw/EOS 输出及正式损失、连续结构坐标/特征/前序预测 VJP、RNG、混合空/非空记忆与 padding NaN 隔离、关闭空间偏置及 inference_mode；两项 CPU 专项通过；直接相关回归107项（103通过、4目标CUDA BF16跳过、0失败/错误，95.375秒）。
- [ ] EC-159：目标 Windows/CUDA BF16、共享坐标节点末位梯度差、空 key SDPA 后端、实际长序列训练/生成的内存和耗时、完整实机回归与既有待验统一完成。
- [x] EC-160：真实三板 N+1、共享输入身份和独立 K/V、FP32/CPU BF16、checkpoint 重放、冻结 Decoder、原输出和损失、原 bank/预测及参数梯度、NaN padding/空分支、单侧可微、单层、inference_mode；两项 CPU 功能专项通过；直接相关 CPU 回归62项（59通过、3目标CUDA BF16跳过、0失败/错误，68.113秒）。
- [ ] EC-160：目标 Windows/CUDA BF16、实际保存张量与重算资源权衡、整网实际学习及资源、累计待验统一完成。
- [x] EC-161：三层真实 Structure Encoder 固定 Observation 特征与 key 布局共享、独立 K/V、动态 U、FP32/CPU BF16、分段/整层 checkpoint、冻结、空记忆/NaN padding、RNG、关闭偏置、零/单层及 inference_mode；两项新增 CPU 专项通过；直接相关回归89项（85通过、4目标CUDA BF16跳过、0失败/错误，151.740秒）。
- [ ] EC-161：目标 Windows/CUDA BF16、实际输入保存和重算资源、整网学习及全部既有待验统一完成。

- [x] EC-162：真实同集合 SpatialAttention 特征/坐标共享、不同图来源及 mask 隔离、独立投影、FP32/CPU BF16、NaN padding、空样本、重算、随机状态、冻结和 inference_mode；新增两项专项通过；直接相关回归18项（17通过、1目标CUDA BF16跳过、0失败/错误，23.932秒）。
- [ ] EC-162：目标 Windows/CUDA BF16、实际 autocast/saved tensors、共享输入生命周期、整网资源/学习及全部累计待验，见 DEFERRED_VALIDATION.md。

- [x] EC-163：真实同容量 Encoder 同源计划2→1、细源索引 gather、异源/alias/mask 隔离、重复点、padding/空样本、FP32/CPU BF16、独立投影与梯度、checkpoint 和生命周期；相关16项 CPU 测试全部通过（4.877秒）。
- [ ] EC-163：目标 Windows/CUDA BF16、实际同容量配置资源与整网学习、全部原有效待验统一完成。

- [x] EC-164：实际双板 N+1、跨模块 Observation live 输入2→1、每层独立 K/V、FP32/CPU BF16、checkpoint、冻结、正式损失及跨步梯度、RNG、两侧偏置四组合、混合 padding/空样本、连续坐标 VJP、单层/独立零层、inference_mode 与生命周期；直接相关7项 CPU 全部通过（29.971秒）。
- [ ] EC-164：目标 Windows/CUDA BF16、实际 autocast/资源权衡、真实数据与全部累计待验统一完成。

- [x] EC-165：真实四 stage 七块布局准备7→3；同容量混合偏置、独立降采样、无空间偏置、无/单消费者、FP32/CPU BF16、冻结及 live 坐标/特征 VJP、NaN padding、全空样本、checkpoint、RNG、跨 encode 隔离和正式监督；直接相关9项 CPU 全通过（30.877秒）。
- [ ] EC-165：目标 Windows/CUDA BF16、不同容量及默认整网保存张量、资源、真实数据和累计待验统一完成。

- [x] EC-166：真实五 stage 六块逐边几何准备12→7；静态同集合、混合偏置、独立容量、单偏置消费者、FP32/CPU BF16、NaN padding、空样本、重复点、全 key、梯度、RNG、两种 checkpoint、预算及不同 query/mask/partition/live 坐标回退专项通过。
- [ ] EC-166：目标 Windows/CUDA BF16、不同容量与批量、默认整网显存/吞吐、真实数据学习及历史待验统一完成。

- [x] EC-167：实际三层 EncoderStage 部分缓存，原9→5次前向逐边准备及 checkpoint 18→8次重算合计；FP32/CPU BF16、真实 mask/padding/空样本、逐块 full-key Attention、dropout/RNG、VJP、查询/掩码身份、原分块与预算、短尾缓存及缺口回退。两项新增和合计10项直接相关 CPU 回归通过。
- [ ] EC-167：目标 Windows/CUDA BF16、真实默认 B/M/attention_chunk、SDPA 后端、不同采样集合缓存生命周期、总峰值显存/吞吐、工业学习与累计待验；整模块及完整 test_core 未在本轮跑完。

- [x] EC-168：真实独立 Attention 与三层 EncoderStage，完整优先/距离/流式三路径、原分块/full-key、实际 storage 边界与短尾、FP32/CPU BF16、mask/NaN padding/重复点/空样本、异源与 live 坐标回退、独立 learned bias、参数与输入 VJP、checkpoint、RNG、inference_mode。实际 stage 范数前向12/8/6，含重放24/14/9；新增2项、合计10项定向 CPU 功能测试通过。
- [ ] EC-168：目标 Windows/CUDA BF16、实际设备 backing storage、native SDPA/FTZ、默认容量及不同批量/分块的距离缓存占用与 allocator 峰值、重算及整网吞吐、全量回归和真实工业学习；全部原有效待验保持。

- [x] EC-169：真实静态同集合 Attention 的方向位移、镜像距离、原 key 区间完整覆盖、真实边 mask、原有 storage 复用、两级缓存、尾块、空/全缓存、碎片化回退、极端有限/次正规坐标、NaN padding、FP32/CPU BF16、独立 learned bias、VJP、checkpoint、RNG、异源与 live 坐标回退；真实三层 EncoderStage 范数向量数 EC-168→169 前向320→194，含重放500→248；新增1项及扩展1项专项，最终11项相关CPU测试全通过。
- [ ] EC-169：目标 Windows/CUDA BF16、FP32 向量范数实际设备位模式/FTZ、不同 query_chunk 的镜像/原回退、实际 storage、copy/非连续访存与总 allocator 峰值、真实整网吞吐、学习及累计待验。

- [x] EC-170：原等长查询块且≤8块的静态同集合对称距离后缀压缩；完整块优先、严格扩展覆盖才启用、精确预算/一字节不足、真实 storage、两级混合和仅距离、全/部分缓存、原镜像空缺回退、异源/alias/mask/partition 和 live 坐标隔离、宽/次正规/零距离、NaN padding、全空样本、原 SDPA/learned bias、FP32/CPU BF16、直接分块和 residual checkpoint、VJP/RNG；默认 M=384 原缓存1032192字节内覆盖2→3块，真实三层算例范数向量前向288→192、含重放384→192；20项定向 CPU 测试通过。
- [ ] EC-170：目标 Windows/CUDA BF16 实际 FP32 norm 位模式、FTZ、分段读写/实际 allocator 峰值与吞吐、真实工业学习及原累计待验。

- [x] EC-171：短尾原分块、两端完整及仅距离三角、严格覆盖增加、精确预算/一字节不足、真实 backing storage、紧凑/空缺及旧回退、宽/次正规/零距离、NaN padding/空样本、全 key、FP32/CPU BF16、直接分块及 residual checkpoint、输入与参数 VJP、RNG 和 live/异源身份隔离。实际三层 B=2 M=10 Q=3 范数向量194→134、含重放248→134，实际缓存1600→1576字节，21项定向 CPU 功能测试通过。
- [ ] EC-171：目标 Windows/CUDA BF16、实际设备 FP32 norm 位模式/FTZ、双侧读写与 allocator 峰值、实际吞吐、真实工业学习和全部累计待验。
- [x] EC-172：完整/普通距离/紧凑缓存构建阶段的反向距离复用、原槽位与预算/真实 storage、短尾与空缺、超过8块回退、FP32 位模式、全空及 NaN padding、极宽和次正规坐标、独立 learned bias、FP32/CPU BF16、两类 checkpoint、VJP 与 RNG；22项相关 CPU 测试通过。实际默认 Fine 几何缓存构建范数向量262144→245760；三层全完整缓存200→128，缓存字节均不变。
- [ ] EC-172：目标 Windows/CUDA BF16、FP32 norm 位模式及 FTZ、分段 copy/allocator/实际吞吐、整网真实学习及全部累计待验。

- [x] EC-173：完整缓存准备及普通距离/镜像/紧凑消费直接写最终 FP32 描述符、原真实边 mask、实际 backing storage、位模式、宽/极小坐标、空样本和 padding、live VJP、FP32/CPU BF16、inference_mode、原两类 checkpoint 与 RNG；23项相关 CPU 测试分两次通过。默认 Fine 局部已缓存距离消费正 self CPU 分配累计5505024→2359296 B，最终输出存储保持。
- [ ] EC-173：目标 Windows/CUDA BF16、非连续 stride=4 写入及 norm、实际 FTZ/allocator/吞吐、整网真实数据学习及全部累计待验。

- [x] EC-174：无缓存及异源静态 descriptor 直接写最终存储；普通/镜像缺口/紧凑距离准备原位屏蔽自有位移；实际 backing storage、FP32 位模式、宽/极小、NaN padding、空 bank、单侧 live VJP、forward dual 回退、FP32/CPU BF16、inference_mode、全 key、两类 checkpoint 与 RNG；26项相关 CPU 功能测试全通过。默认 Fine 局部流式描述符与距离位移子步骤正 self CPU 分配累计分别少3145728 B及1572864 B。
- [ ] EC-174：目标 Windows/CUDA BF16、真实 FP32 norm/FTZ、stride=4 非连续读写/判定/分配代价、实际吞吐与整网真实学习及全部累计待验。

- [x] EC-175：连续自有可微位移原位 mask、非连续原布局回退、单侧/双侧 live VJP、二阶导数、forward dual、原源坐标位模式、已屏蔽 descriptor 与首层 Linear 实际 storage 同一、静态/普通/紧凑/镜像/无缓存、真实边隔离、全 key、FP32/CPU BF16、两类 checkpoint、RNG、完整多板梯度；最终28项定向 CPU 回归全部通过。
- [ ] EC-175：目标 Windows/CUDA BF16、真实设备 layout/FTZ、前后向保留量及 allocator 峰值、实际整网吞吐、真实工业学习及全部累计待验。

- [x] EC-176：最终 affine 延后屏蔽、隐藏层隔离、原生连续 SDPA mask、位模式及单例维步长、raw storage 不改写、无效边 VJP 与 forward dual、零/单/多隐藏、FP32/CPU BF16、checkpoint/RNG、真实 Encoder/Structure/Decoder 多板梯度；30项定向 CPU 回归全通过。
- [ ] EC-176：目标 Windows/CUDA BF16、原生 SDPA dispatcher、dtype/layout copy 与 allocator 峰值、实际吞吐、真实工业学习及全部累计待验。

- [x] EC-177：真实 GC/CGC 多尺度、组共享、已屏蔽 descriptor 首层对象身份、静态缓存/流式 live、连续自有差/消息/权重原位屏蔽与非连续回退、NaN padding/全空、可选无权均值、FP32/CPU BF16、冻结、VJP/局部高阶和 forward dual、checkpoint/RNG、真实 Encoder/GRC；16项定向 CPU 回归全部通过。
- [ ] EC-177：目标 Windows/CUDA BF16、实际设备布局/FTZ、共享节点累加、前后向工作区和 allocator 峰值、吞吐、真实工业学习及全部累计待验。
- [x] EC-178：静态 FP32 五通道直接写、连续/非连续输入、BF16/FP64 输入转换、signed zero、NaN/Inf 无效边、全空、独立 backing storage、live 坐标/距离/RMS 一二阶 VJP 与局部 forward dual；真实多尺度 grouped GC、半径排除、原物理距离恢复、缓存/流式、FP32/CPU BF16、Dropout、checkpoint、输入及参数梯度/RNG 和 GRC 残差；16项定向 CPU 回归全部通过。
- [ ] EC-178：目标 CUDA 实际 strided div/copy、FP32/FTZ、原位 mask、缓存和重算生命周期、实际峰值及吞吐，目标设备/真实数据和全部累计待验；不以局部显式分配量或 CPU 一致性代替验收。

- [x] EC-179：GC/CGC 动态权重首层宽指数候选精确求和、正负次正规数、中间溢出、tie-to-even、原屏蔽、广播 VJP/高阶方向、FP32/CPU BF16、实际 GC/CGC 参数梯度、checkpoint 与真实 GRC；15项定向 CPU 功能测试通过。
- [ ] EC-179：目标 Windows/CUDA BF16、真实设备位模式/FTZ、整数 scatter/carry 与额外同步、实际峰值/吞吐、真实数据及全部累计待验。

- [x] EC-180：选中有限四项的精确舍入（窄/宽指数、正负中点与 sticky、精确偶数舍入、原真实边隔离、分块、原 VJP、FP32/CPU BF16、实际 DynamicEdgeMLP、GC/CGC 参数梯度、checkpoint 与 GRC）；16项定向 CPU 功能测试通过。
- [ ] EC-180：目标 Windows/CUDA BF16、存储位模式/FTZ、全部已选候选的整数工作区与实际同步/吞吐、真实数据和全部累计待验。

- [x] EC-181：有限宽特征差的消息前向和解析 VJP（正负宽差、零核、宽上游、共享组、非连续工作区、无效边、真实非有限传播、FP32/CPU BF16、实际 GC/CGC、checkpoint 和 GRC 回归）；21项定向 CPU 功能测试通过。
- [ ] EC-181：目标 Windows/CUDA BF16、FTZ、实际候选和同步/分配/吞吐、真实数据与历史累计待验。

- [x] EC-182：有限普通差和宽差的端点残差、正负抵消、真零及有符号次正规中点、真实溢出、独立 Fraction 位模式、原普通路径、被拒绝宽边、解析核 VJP、混合高阶反向、局部 forward AD、实际共享组 GC/CGC、FP32/CPU BF16、分块与 checkpoint、真实 GRC/Structure；21项直接相关 CPU 功能回归全部通过。
- [ ] EC-182：目标 Windows/CUDA BF16 的位模式、FTZ、整数归约与实际工作区/同步、默认容量及真实工业训练与全部累计待验，见 DEFERRED_VALIDATION.md。

- [x] EC-183：有限差的 FP32 量程两端一次精确舍入、真实次正规与 BF16 中点、误有限/误溢出、核 VJP、真实共享组 GC/CGC 前后向、无效边、分块与 checkpoint；24项直接相关 CPU 功能回归全部通过。
- [ ] EC-183：目标 Windows/CUDA BF16 实际位模式、FTZ、资源和真实数据/全部累计待验，见 DEFERRED_VALIDATION.md。

- [x] EC-184：真实 DynamicEdgeMLP 四项分解仿射上限保护；正负误有限、原中间溢出恢复、最高 binade 及中点 sticky、真实非有限输入、无效边、普通路径、分块、推理模式、广播与非连续输入、局部 forward AD、原 VJP/混合高阶、FP32/CPU BF16、实际投影和 checkpoint；26项直接相关 CPU 功能回归全部通过。
- [ ] EC-184：目标 Windows/CUDA BF16、FTZ、真实投影位模式、资源、真实数据与全部历史有效待验，见 DEFERRED_VALIDATION.md。

- [x] EC-185：真实 CGC 连续权重行大公共偏移修复；正负偏置、舍入并列/相邻分数、精确最大参考、整数四项相对求和、饱和距离、真实非有限行、普通路径、非连续布局、双维分块、共享距离广播、局部 VJP/JVP、真实独立尺度/共享组 FP32/CPU BF16 与 checkpoint；21项定向 CPU 功能回归全部通过。
- [ ] EC-185：Windows/CUDA BF16、FTZ、整数候选与资源、真实数据学习和历史全部有效待验，见 DEFERRED_VALIDATION.md。

- [x] EC-186：新增2项、34项直接相关 CPU 回归全部通过；独立 Fraction 位模式、分片、正负残差、sticky、真实溢出/非有限、广播及高阶导数、局部 JVP、真实 CGC FP32/CPU BF16 checkpoint 与双记忆回归。
- [ ] EC-186：目标 CUDA/FTZ、实际整数工作区、同步/吞吐、真实数据及所有历史有效待验集中执行，见 DEFERRED_VALIDATION.md。
- [x] EC-187：新增2项及相关40项 CPU 功能回归全部通过；Fraction 独立位模式、跨块带符号进位、近均值多 lane、正负中点/sticky/次正规/非有限、非末轴、原生概率、局部 JVP/混合高阶导数、FP32/CPU BF16、真实双组 CGC 几何梯度及 checkpoint/双记忆/GRC 回归。
- [ ] EC-187：目标 Windows/CUDA BF16、FTZ、实际候选工作区、同步/吞吐、真实数据学习及全部历史有效待验集中执行，见 DEFERRED_VALIDATION.md。

- [x] EC-188：新增2项及原42项直接相关 CPU 功能回归全部通过；存储三因子 Fraction 位模式、半次正规中点/真实零/非有限、原候选、多 lane、非末轴、分块、混合高阶、局部 JVP、真实双组 CGC 偏置及参考坐标梯度、CPU BF16 既有专项及双记忆/GRC/checkpoint 回归。
- [ ] EC-188：目标 Windows/CUDA BF16、FTZ、实际整数及紧凑候选工作区、同步/吞吐、真实数据学习及所有历史有效待验集中执行，见 DEFERRED_VALIDATION.md。

- [x] EC-189：新增2项及原49项直接相关 CPU 功能回归同次全部通过；实际存储乘积的 Fraction 位模式、正负中点/结构零/真实非有限、单项及跨块、非连续/共享权重、真实零权重 VJP、局部 JVP/混合高阶、实际双组 CGC FP32 输出/梯度与 checkpoint、原 CPU BF16 及双记忆/EMA/GRC 相关回归。
- [ ] EC-189：目标 Windows/CUDA BF16、存储位/FTZ、实际筛选/整数工作区、同步/吞吐、真实数据学习及所有历史有效待验集中执行，见 DEFERRED_VALIDATION.md。

- [x] EC-190：新增2项及原51项直接相关 CPU 回归同次通过；独立 Fraction 全 VJP 位模式、正负中点/sticky、真实非均匀概率、存储次正规概率、结构常值、非连续/非末轴、lazy negative view、mask 与真实非有限、分块、混合高阶、FP32/CPU BF16 autocast、真实双组 CGC 参数/参考梯度及 checkpoint、双记忆/EMA/GRC 回归。
- [ ] EC-190：目标 Windows/CUDA BF16、实际 FTZ/存储位、候选工作区与吞吐、真实数据及全部历史有效待验见 DEFERRED_VALIDATION.md。

- [x] EC-191：新增2项及原53项相关 CPU 功能回归同次全部通过。存储概率成对 VJP 独立 Fraction 位模式、有限中心差/最终残差/中心点积溢出、严格零竞争、真非有限及零概率、正负、非末轴、分块、混合高阶、真实 CGC 参数/参考梯度与 checkpoint。
- [ ] EC-191：目标 Windows/CUDA BF16、FTZ、范围候选与实际资源、真实数据及全部历史有效待验见 DEFERRED_VALIDATION.md。

- [x] EC-192：新增2项与原61项定向 CPU 回归同次全部通过。真实 GC 近根宽指数残差、存储 D 精确有理数一次舍入、中点与 sticky、正负零及次正规、真实上限、原生前向、mask/非有限、相同上游/分块/非连续、混合高阶、CPU BF16、真实双组 GC 边权梯度及 checkpoint；既有 Softmax、GC/CGC、双记忆/EMA/GRC 专项回归保留。
- [ ] EC-192：目标 Windows/CUDA BF16、实际整数长除/FTZ/位模式、候选与资源、真实工业学习及全部历史有效待验见 DEFERRED_VALIDATION.md。


## EC-193 · GC ε 权重归一化全微小乘积反向的一次精确舍入

- [x] 本轮生产代码及两项新增真实功能测试完成；65 项相关 CPU 功能测试全部通过。保留前轮已验证路径和原有验收条目。
- [ ] 目标 CUDA BF16、FTZ、实际资源/吞吐、真实工业数据及最终整网验证；见 DEFERRED_VALIDATION.md。


## EC-194 · GC ε 权重归一化有限范围异常行的精确商 VJP 恢复

- [x] 两项新增生产功能专项与前轮65项直接相关 CPU 回归全部通过（67项，24.661秒）。独立 Fraction 位模式、有限范围中间异常、真实溢出与合法零权重、分片、混合导数、实际双组 GC 权重梯度、CPU BF16 与 checkpoint。
- [ ] 目标 Windows/CUDA BF16、FTZ、真实资源及工业数据学习、全部历史有效待验统一执行，见 DEFERRED_VALIDATION.md。

## EC-195 · 共享 FP32 均值池化宽指数残差与精确商恢复

- [x] 新增2项真实功能专项及28项直接相关 CPU 回归全部通过（30项，14.891秒）。宽指数、Fraction 位模式、正负中点与 sticky、次正规、有限上端、分块、D4、真实 CA/GC 输出与梯度、CPU BF16、Decoder/双记忆/GRC/checkpoint。
- [ ] 目标 Windows/CUDA BF16、FTZ、整数长除、候选与实际资源、工业数据和全部历史有效待验集中执行，见 DEFERRED_VALIDATION.md。


## EC-196 · 共享 FP32 标准差池化近均值中心残差与宽指数反向恢复

- [x] 存储 FP32 原始中心分子、宽指数梯度恢复、有效零与分组/非连续/屏蔽语义、实际 MLP CA 学习门、CPU BF16 autocast、checkpoint 与 RNG（CPU 定向）。
- [x] 本轮新增2项、合计32项直接相关功能回归通过。
- [ ] 目标 CUDA/FTZ、极端高阶数值、实际资源与吞吐、真实工业数据及其余历史有效待验，统一按 DEFERRED_VALIDATION.md 执行。


## EC-197 · 共享 FP32 总体标准差池化上端量程与次正规中点精确舍入

- [x] 有限上端量程与次正规中点、独立有理数参考、真实有效计数、常值及全空行、真实非有限、非连续分组、分片及全域回退；实际 MLP CA 门控、CPU BF16 autocast、输入/权重梯度与 checkpoint/RNG。
- [x] 新增2项、合计34项直接相关功能回归同次通过。
- [ ] 目标 CUDA/FTZ、实际资源与吞吐、真实工业数据及全部历史有效待验统一按 DEFERRED_VALIDATION.md 执行。

## EC-198 · 共享 FP32 mean/std 联合 VJP 的精确一次舍入

- [x] 共享 mean/std 联合一阶 VJP：原反例从两个零恢复最小 FP32 次正规；独立任意精度整数参考覆盖有理/无理梯度、正负精确中点/负零、宽指数近抵消、上端量程、常值、非连续分组/变长有效 count、非有限输入、无效 mask、分块及完整字域搜索；真实 MLP CA 学习门控与 CPU BF16/checkpoint/RNG、混合高阶图。新增2项实际专项通过。
- [x] Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；新增2项专项与前轮34项直接相关功能回归同次全部通过（36项，22.112秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- [ ] EC-198：目标 CUDA FP32/BF16、FTZ、整数中点搜索及真实资源/吞吐待统一验收；独立 mean-only/std-only 及未选普通 lane 保持原边界，全部累计待验见 DEFERRED_VALIDATION.md。

## EC-199 · 共享 FP32 独立总体标准差 VJP 的精确一次舍入

- [x] 新增两项真实功能专项：独立 std VJP 精确整数参考、次正规中点/宽指数/近均值、零 mean 与真正联合、非连续分组及 mask、真实非有限、实际 MLP CA 学习门、checkpoint/RNG 和混合高阶导数。
- [x] Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；最终生产实现新增2项专项与前轮36项直接相关功能回归同次全部通过（38项，31.524秒，0失败、0错误、0跳过，退出码0）。CUDA 不可用。
- [ ] 目标 CUDA FP32/BF16、FTZ、资源/吞吐与真实工业数据等累计验收，见 DEFERRED_VALIDATION.md。

## EC-200 · 默认精确 GELU 驻点附近的稳定解析反向

- [x] 默认 GELU 驻点导数局部解析求值、真实 FP32/BF16 MLP 权重与输入梯度、非连续布局、混合高阶、原生前向、无效 mask、checkpoint/RNG 与因果卷积；本轮新增2项及相关5项回归通过。
- [ ] 扩展28项回归未完整执行，目标 Windows/CUDA FP32/BF16、FTZ、正式容量资源/吞吐与全部历史有效待验见 DEFERRED_VALIDATION.md。

## EC-201 · 共享 SiLU 驻点附近的稳定解析反向

- [x] 共享 SiLU 驻点解析分子稳定评价，覆盖相邻存储字、区间边界、原生前向、非连续布局、正负大上游、FP32/CPU BF16、混合高阶、真实 SwiGLU 与可配置 MLP 权重/输入梯度、无效 mask、checkpoint/RNG；新增2项专项及6项直接相关回归通过。
- [ ] 目标 Windows/CUDA BF16、FTZ、正式容量资源/吞吐、整网与真实数据及全部历史有效待验见 DEFERRED_VALIDATION.md。

## EC-202 · 共享 FP32 Softplus 正半轴提前饱和与非线性曲率恢复

- [x] 共享 Softplus 正半轴稳定补数 VJP、实际 extent/thickness、实际 ADD/EOS 平衡损失、CPU BF16 autocast、非连续、区间边界、signed zero、非有限与 checkpoint；新增2项专项及4项原直接相关 CPU 回归全部通过（6项，0.816秒）。
- [ ] 目标 Windows/CUDA BF16、FTZ、addcmul 舍入、正式容量资源/吞吐、真实数据及全部历史有效待验见 DEFERRED_VALIDATION.md。

## EC-203 · 共享 LayerNorm 有限宽特征归一化范围保护

- [x] 共享有限宽输入范围保护、原生普通路径与真实双记忆 checkpoint 的两个 CPU 专项通过。
- [x] 四项直接相关既有 CPU 回归通过；参数名、配置和权重 schema 保持。
- [ ] 目标 CUDA BF16/FTZ、实际 allocator 峰值和长序列吞吐，以及累计整体验收待执行（详见 DEFERRED_VALIDATION.md）。


## EC-204 · 共享 LayerNorm 大公共偏移近常值行的中心化与梯度恢复

- [x] 生产共享 LayerNorm 公共偏移保护及两项新增功能专项：正负公共偏移、真常值、1/64 边界、原生普通行、实际存储 FP32/BF16、非连续、输入与 affine VJP、混合高阶、真实双 bank 及投影梯度、NaN padding、checkpoint/RNG。
- [x] 新增2项及 EC-203 的6项直接相关 CPU 功能回归同次全部通过（8项，10.022秒，0失败、0错误、0跳过）。
- [ ] 目标 Windows/CUDA BF16、FTZ、选择边界及设备实际舍入、正式容量资源/吞吐、真实数据和全部历史有效待验，见 DEFERRED_VALIDATION.md。


## EC-205 · 共享 LayerNorm 保护分支有限宽反向方向的范围恢复

- [x] 共享保护核心有限宽方向的解析 VJP/JVP、原前向/普通行、存储 FP32/BF16、独立参考、混合高阶、真实双 bank 学习 affine/两独立投影、NaN padding、checkpoint/RNG。
- [x] 新增2项及 EC-204 的8项直接相关 CPU 功能回归同次全部通过（10项，3.843秒，0失败、0错误、0跳过）。
- [ ] 目标 Windows/CUDA BF16、FTZ、设备实际回写/forward AD、正式容量资源/吞吐、真实数据及全部历史有效待验，见 DEFERRED_VALIDATION.md。

## EC-206 · 共享 LayerNorm 保护分支学习 affine 乘积反向范围恢复

- [x] 保护行有限 affine 超范围乘积输入 VJP 的生产恢复及真实双 bank 独立投影专项；原前向、普通行、参数 schema 保持。
- [x] 新增2项及 EC-205 的10项直接相关 CPU 功能回归同次全部通过（12项，3.976秒，0失败、0错误、0跳过）。
- [ ] 目标 Windows/CUDA BF16、FTZ、设备实际回写/forward AD、正式容量资源与吞吐、真实数据及全部历史有效待验，见 DEFERRED_VALIDATION.md。

## EC-207 · 共享 LayerNorm 保护分支学习 affine 参数归约范围与抵消恢复

- [x] 保护分支有限实际存储因子的异常 weight/bias 参数归约恢复，保留前向、输入 VJP、普通通道、参数 schema 和 live 混合图；真实双 bank 专项。
- [x] 新增2项及 EC-206 的12项直接相关 CPU 功能回归同次全部通过（14项，5.769秒，0失败、0错误、0跳过）。
- [ ] 目标 Windows/CUDA BF16、FTZ、设备回写、候选同步/工作区、正式容量资源与吞吐、真实数据及全部历史有效待验，见 DEFERRED_VALIDATION.md。

## EC-208 · 共享 LayerNorm 保护行微小 affine 输入 VJP 范围恢复

- [x] 已选保护行全微小配对方向在乘积前正常二进制放大、物理指数联合回写、零配对隔离；原错误零反例与独立 FP64 存储字一致（CPU）。
- [x] 实际 Observation Memory 双 bank 学习型投影输入/权重/bias 梯度，FP32/CPU BF16、padding、非重入 checkpoint/RNG；共16项直接相关 CPU 功能回归通过。
- [ ] 目标 CUDA/Windows/BF16/FTZ、实际设备存储/回写、正式容量资源与完整训练统一验收；历史待验不取消。

## EC-209 · 共享 LayerNorm 保护行近径向抵消与 epsilon 梯度恢复

- [x] 已选保护行严重径向抵消：六项实际存储乘积行列式、独立 epsilon 物理指数恢复、原错误零恢复、非对称多值/近径向横向残差、FP32/CPU BF16、无 affine JVP 和 live 混合导数、真实双 bank 学习投影与 checkpoint/RNG。
- [x] 新增2项及原16项直接相关 CPU 功能回归同次全部通过（18项，3.980秒）。
- [ ] 目标 Windows/CUDA BF16、FTZ、设备回写与候选同步/工作区、正式容量资源、整网和真实工业数据及全部历史有效待验，见 DEFERRED_VALIDATION.md。

## EC-210 · 共享 LayerNorm 保护行极小方向工作尺度与中心化梯度恢复

- [x] Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项实际功能测试与 EC-209 的18项直接相关回归同次通过（20项，6.330秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/BF16、非连续布局、正负微小径向及常值中心化、真实零方向、普通 native 行精确不变、真实非有限隔离、no_grad、live 上游混合导数、无 affine JVP、CPU 次正规字、联合三工作单位下的真实零、实际 Observation Memory 细粗独立学习投影、输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，及既有 Encoder、双记忆、增量 Decoder CPU BF16 回归。CUDA 不可用。无关 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告不影响实际 unittest 结果。
- [ ] 本轮仅扩展已选保护行的全微小工作方向，-64、-32、120位为自主选定的保守工作边界。不保证混合宽指数方向的小分量、已丢失的 affine 乘积/FTZ 位、极端 epsilon、任意高阶或最后次正规值的全域正确舍入；原 EC-209 候选条件、整数恢复器资源边界及非候选径向残差限制仍有效。增加逐行指数筛选、物理尺度和逐元素乘法，未声称性能提升；目标 Windows/Python3.11/CUDA BF16、FTZ、存储字/frexp/ldexp、实际长序列及正式容量资源、整网训练与真实数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5。EC-01 至 EC-209 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

## EC-211 · 共享 LayerNorm 保护常值行宽指数混合方向中心化恢复

- [x] 真实常值保护行的混合宽指数中心化分子恢复，复用原始存储因子及有界整数分块；真实双 bank 学习投影专项通过。
- [x] Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU线程2；本轮新增2项功能专项与 EC-210 的20项直接相关 CPU 回归同次全部通过（22项，4.575秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16、4/5通道、非连续布局、正负混合宽指数、原始 affine 因子对、真实最终 Inf、CPU 次正规字、强制跨分块、真实零和非有限隔离、普通 native 行逐值不变、live 上游混合导数、无 affine JVP、实际 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及既有 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。无关 spreadsheet runtime warmup 与 Torch JIT 弃用警告不影响 unittest 结果。
- [ ] 本轮仅恢复保护分支真实常值行中实际有限工作方向同时含正负且最小幅度不超过峰值 2**-16 的混合范围情形；宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 是自主选定的保守实现边界。整数中心化分子对实际存储原始因子精确；倒数 mantissa 仍为 FP32 近似，不宣称对真实 sqrt(eps) 全域正确舍入。非候选/非恒值行、同号混合近中心抵消、极端 epsilon、前序 BF16/FTZ 已丢失位、任意高阶数值、affine 参数的 native/保护分支合并及跨模块/样本累积不在本轮恢复承诺内。新增逐行选择与一次 nonzero 紧凑索引（CUDA 可能额外同步，即使无候选），使用65536项工作预算的分块整数处理，但候选索引、非连续银行复制、整数 limb 临时量及修复值列表不是全局内存上限。不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字及设备整数 scatter/reduction、frexp、候选同步和实际工作区、正式容量与长序列吞吐、真实整网训练和数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-210 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。

## EC-212 · 共享 LayerNorm 保护常值行近均值抵消及 affine 乘积残差恢复

EC-212 自主选择修复 EC-211 明确记录的同号混合近中心抵消缺陷，并覆盖舍入后看似恒定的 affine 方向。在 `rgformer/components.py::_layer_norm_constant_recovery` 保留 EC-211 异号宽范围候选，新增实际保护常值特征行中的近均值候选：以已经二次中心化的工作 tangent 最小绝对值与同一工作单位的方向峰值比较，阈值为 64×FP32 epsilon；对有 affine 的行检查原始实际存储 g 与 w 是否跨通道变化，不把舍入后的恒定乘积误判为真实恒定方向。继续从原始 FP32 存储因子精确累积 `C*h_i-sum(h)`（h=g 或 g*w），复用 EC-211 的 21-limb radix-2**30 分块及标准差指数/倒数 mantissa 物理回写，通过 `_SelectedGradientValues` 保留原 live 解析图。真实恒定精确乘积保持零，真实超范围保留 Inf，非有限原始因子不恢复。前向、原生普通行、非候选保护行、原有 EC-209/210/211 保护、学习 affine 参数 VJP、配置、模型数学、参数名及权重 schema 不变；没有新增 FP64 生产设备算子、持久状态、候选 nonzero 或主机同步调用。

Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项及 EC-211 的22项直接相关回归同次通过（24项，14.742秒，0失败、0错误、0跳过，退出码0）。覆盖实际 FP32/BF16（混合精度 FP32 affine）、4/5通道、非连续布局、同号正负宽指数、舍入后恒值的 affine 乘积、真实精确恒定乘积、原始配对乘积超 FP32 且最终部分真实 Inf、强制跨分块、真实零、非有限隔离、普通 native 输入 VJP 逐值不变、no_grad、live 上游混合导数、无 affine 局部 JVP、真实 Observation Memory 细粗独立学习投影的输入/weight/bias/归一化参数梯度、NaN padding、非重入 checkpoint/RNG，以及原 Encoder、双记忆、增量 Decoder CPU BF16。CUDA 不可用。与项目无关的 spreadsheet runtime warmup 警告及 Torch JIT 弃用警告未影响实际 unittest 退出码。

新增候选仅作用于 EC-203/204 已选择的真实常值特征行，64×FP32 epsilon 为自主选择的保守相对抵消判据，沿用 EC-211 宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 及65536项分块工作预算。对入选实际存储因子精确累计整数中心化分子，标准差倒数 mantissa 仍为 FP32 近似；不保证全域正确舍入、带外残差、非恒值行、此前投影/BF16/FTZ 已丢失位、极端 epsilon、任意高阶数值、有 affine 局部 JVP 后乘范围、native/保护参数梯度合并或跨模块/样本累计。增加逐行选择计算并可能扩大既有紧凑候选索引及整数工作区；复用原 nonzero（CUDA 仍可能同步），工作预算非全局内存上限，不声称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、设备整数 scatter/reduction、实际存储位及 frexp/ldexp、候选同步和工作区、默认容量资源/长序列吞吐、真实整网训练及数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-211 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。

新增专项入口：

- `tests.geometry_convolution.TestComponents.test_layer_norm_constant_near_mean_recovery`
- `tests.dual_memory.TestObservationMemory.test_constant_near_mean_observation_output_norm_checkpoint`


## EC-213 · 共享 LayerNorm 保护行 affine JVP 物理范围恢复

- [x] 已选保护行 affine 局部 JVP：有限物理导数的提前溢出/下溢、常值中心化与非恒值径向/横向范围恢复；原训练 VJP 与原生普通行保留。
- [x] Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2；新增2项实际功能专项与 EC-212 的24项直接相关回归同次全部通过（26项，6.930秒，0失败、0错误、0跳过，退出码0）。覆盖 FP32/CPU BF16、正负和零输出权重、真实最终 Inf、非连续特征、常值行混合方向和 CPU 次正规输入、强制跨分块、非恒值横向下溢、epsilon 径向下溢、真实零、非有限方向隔离、普通 native JVP 逐值不变、真实 weight/bias dual 和普通 live 混合导数、实际 Observation Memory 细粗独立学习投影的输出归一化边界局部 JVP 及 NaN padding；既有实际训练反向、非重入 checkpoint/RNG、Encoder/双记忆/增量 Decoder CPU BF16 回归保持通过。CUDA 不可用。解释器启动时出现与项目无关的 spreadsheet runtime warmup 警告，不影响 unittest 退出码。
- [ ] 本轮只修复 EC-203/204 已选保护行的 affine 局部 JVP 输入导数后乘范围。FP32 正规范围边界和 [-120,120] 正常二进制单位为自主选择，常值整数恢复沿用宽度 2 至 2**24、标准差 frexp 指数 [-64,64] 和65536项分块工作预算；倒数与权重 mantissa 相乘仍为 FP32 近似，不保证全域正确舍入。非候选行的原舍入、非恒值混合方向在工作中心化中已丢失的低位、带外径向抵消、极端 epsilon、径向与横向分别回写后抵消、weight/bias 参数切向间最终加法范围、任意极端高阶导数、前序 BF16/FTZ 已丢失位、native/保护参数梯度合并及跨模块/样本累计不在恢复承诺内。实际端到端 Observation Memory forward AD 探测遇到既有 `_FP32Softmax` 未实现 jvp 的 NotImplementedError，本轮不改另一算子；真实双 bank 专项是在实际投影后 LayerNorm 输入边界注入 dual，不是整网 forward AD。非重入 checkpoint 的训练反向已有回归通过，不宣称 checkpoint 支持 forward AD。目标 Windows/Python3.11/CUDA BF16、FTZ、设备实际存储/回写、整数 scatter/reduction、候选同步与工作区、正式容量资源及长序列吞吐、真实数据学习集中待验；候选分块预算非全局内存上限，不声称加速。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-212 全部历史有效待验（含 EC-200 未完成扩展28项回归）继续保留，不要求用户逐轮分散验证。


## EC-214 · 共享 FP32 Softmax 与加权特征融合的稳定局部 JVP

- [x] CPU 实际共享 Softmax/加权特征局部 forward AD、线性 fine fusion 的多层插值至双记忆完整特征 JVP、相关训练 VJP 回归。实际 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu、Torch CPU 线程2：新增3项功能测试与19项直接相关旧回归同次全部通过（22项，7.397秒，0失败、0错误、0跳过，退出码0）。基线 `[0,-40]` Softmax 在切向 `[1,-1]` 时异常，现恢复交替约 ±8.4967e-18；联合加权 JVP 的两个有限因子乘积可单独超 FP32，实际例 `w=[.5,.5]`、`dw=[2**40,-2**40]`、`m=[[2**100,2**60],[2**100,2**60]]`、`dm=[[1,-2],[1,-4]]` 的真实结果 `[1,-3]` 已逐值恢复。两项各为半个最小次正规数的乘积联合恢复正负最小次正规 FP32 存储字。覆盖非末轴、非连续布局、实际 FP32/BF16 Softmax、零权重、空轴、真非有限、no_grad、live 混合导数及真实双 bank。真实 `ObservationMemory` 测试从编码器特征银行注入 dual，经实际采样、两点插值、缺失层 mask、饱和学习融合、独立粗投影、可选 output LayerNorm 得到实际细粗输出；有 NaN padding 与全空样本，CPU FP32/BF16 对独立 FP64 公式通过，普通训练反向也保持有限。该测试使用合法 `fusion_hidden_dims=[]`、`use_checkpoint=False`。首次22项回归有1项旧测试导入基线已不存在的 `_ExactSoftmaxGradient`，将其改为现行 `_SelectedGradientValues` 后，原 Fraction 参考、分块与 AD 断言全部保留且通过。原有 Encoder、双记忆、增量 Decoder BF16 训练回归及 checkpoint 回归通过。解释器无关的 spreadsheet runtime warmup 警告和 Torch JIT 弃用警告不影响最终 unittest 退出码。
- [ ] 目标设备与正式容量、默认隐藏激活及其余 forward AD 范围：本轮范围为两个共享显式 FP32 算子的 `torch.autograd.forward_ad` 局部 JVP 与合法线性 fusion 的真实 Observation Memory 特征方向；不宣称正式默认 `fusion_hidden_dims=[128]` / GELU 或整网任意配置已经支持 forward AD。现行 `_LearnedGELU` 等自定义激活、池化及其他算子尚缺局部 JVP，默认隐藏激活路径及更完整 forward AD 需后续按真实缺陷处理；不宣称 `torch.func.jvp`、vmap、坐标/采样索引微分或非重入 checkpoint 的 forward AD 支持。双方向候选沿用共享归约的全微小存储因子与32×FP32 epsilon 相对抵消/非有限中间结果判据；仅入选实际存储因子的一次精确舍入，不是全域精度保证，原 Softmax 的存储概率和各候选边界均沿用，上游 BF16/FTZ 已丢失位、未选残差、任意高阶极端数值、真实最终超范围均不作有限化。新增 JVP 的两个乘积银行、候选索引、65536项分块整数恢复的工作量和可能的 CUDA nonzero 主机同步待实测；分块预算非全局内存上限。无 dual 普通路径增加公开 dual 状态检查的 Python 开销，未宣称加速。目标 Windows/Python3.11/CUDA BF16、FTZ、存储字、设备整数累加、正式容量 allocator 峰值与长序列吞吐、真实工业数据学习集中待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-213 的全部历史有效待验（含 EC-200 未完成扩展28项回归）保留。EC-213 中 Softmax/加权聚合未实现 jvp 的阻塞由本轮在上述范围内解除，其他历史边界不取消；不要求用户逐轮分散验证。


## EC-215 · 共享稳定激活函数的局部 JVP 与默认 GELU 观测融合

- [x] EC-215 自主选择 EC-214 明确记录的默认 GELU 隐藏层 forward AD 阻塞，并同时补齐同一共享逐元素激活接口的五种自定义算子。基线 v4.1.214 实测 `_LearnedGELU`、`_LearnedSiLU`、`_LearnedTanh`、`_LearnedGateSigmoid`、`_FP32Softplus` 在带反向图的实际 dual 调用均抛出 `NotImplementedError`。`rgformer/components.py` 抽取五个局部对角 Jacobian action，原 VJP 与新增 JVP 共用原有解析算术：GELU/SiLU 驻点局部恢复、负尾分解指数、tanh 饱和 sech²、sigmoid 有界平方根因子及 Softplus 默认阈值/上侧补量。每个自定义 Function 保存 forward AD 所需的实际存储输入，不从舍入后的饱和输出反推斜率；共享 `_activation_needs_analytic_ad` 在有真实 dual 时即使无反向图或 no_grad 也走稳定局部导数。普通前向仍使用原 native 算子，普通 VJP 保持原算术和 grad-mode 分支，保持特征 FP32/BF16 边界及显式 FP32 Softplus 语义。原模型数学、正式配置、参数名、权重 schema、采样与训练链路不变，无新参数/持久状态、无新增 FP64 生产算子或 CUDA 主机同步。
- [x] Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，Torch CPU 线程2，新增2项功能专项与48项直接相关回归同次全部通过（50项，8.524秒，0失败、0错误、0跳过，退出码0）。局部测试使用真实 FP32/BF16 非连续特征、正负大方向、GELU/SiLU 最近驻点存储值、饱和尾部、真实零、非有限传播、native primal 逐值不变、no_grad/无反向图及独立 FP64 mixed AD 参考；原 tanh 在 grad-enabled 与普通 VJP 的良态区使用不同等价公式，初次新增专项的跨模式逐值比较出现约1.52e-7相对差异，改为同一 create_graph 模式逐值比较，独立参考仍保留，未修改原 tanh 数学。真实 `ObservationMemory` 用默认 `fusion_hidden_dims=[128]` 和 `activation=gelu`，从真实 stage 特征 dual 经过独立投影、采样、两点插值、缺失层 mask、GELU(-8/-2) 隐藏层、学习 logits、共享 Softmax/加权融合及可选输出归一化，含 NaN padding 与全空样本；CPU FP32/BF16 对独立解析 GELU 方向和存储精度下的双 bank 参考通过，no_grad 的整段特征 JVP 与带反向图的结果逐值一致，训练反向有限。原 EC-214 的22项回归全部保留通过，另覆盖既有激活驻点/尾部、MLP/SwiGLU、GroupResidualGate、结构记忆参考更新、Decoder 因果缓存、真实 Hungarian 几何及 EOS Softplus 监督与非重入 checkpoint 的训练反向。CUDA 不可用；无关 spreadsheet runtime warmup 警告与 Torch JIT 弃用警告未影响退出码。
- [ ] 本轮的自主范围是五个共享逐元素激活的 `torch.autograd.forward_ad` 局部方向，以及默认隐藏宽度/激活的小容量真实 ObservationMemory 固定几何特征方向（`use_checkpoint=False`）；不是正式全部容量或整网任意配置 forward AD 验收，不宣称 `torch.func.jvp`、vmap、坐标/离散采样索引方向、非重入 checkpoint 的 forward AD 或剩余池化/其他自定义算子已支持。原 VJP 的工作区、指数/驻点阈值、原生前向舍入及有限数值保护边界保持；JVP 复用同一 FP32 近似公式，非全域正确舍入，不恢复上游 BF16/FTZ 已丢失位，不有限化真实非有限，也不承诺任意极端高阶导数。新增保存是对同一输入的 forward AD 引用，普通无 dual 反向路径短路；无反向图普通前向增加公开 unpack_dual 查询的 Python 开销，未声称性能提升。目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、设备激活/erfcx/exp、实际 affine 舍入及默认容量资源、长序列吞吐和真实工业数据学习统一待验。未重跑全量 test_core/CLI、完整训练、真实 TensorBoard、第三方 PLY、正常 EOS/P5；EC-01 至 EC-214 所有历史有效待验（含 EC-200 未完成扩展28项回归）继续保留。EC-214 所记五种激活缺少 jvp 及默认 GELU 隐藏融合阻塞在本轮上述范围内解除，其他边界不取消；不要求用户逐轮分散验证。


### EC-216 · 共享 FP32 特征池化稳定 JVP 与实际通道注意力

- [x] CPU 实际功能：共享均值、总体标准差 JVP、D4 与 GC 广播计数、真实 ECA/MLP-CA，新增2项及33项直接相关回归通过。
- [ ] 目标设备：按 DEFERRED_VALIDATION.md 的 EC-216 条目统一验证，原 P0–P5 状态不变。


### EC-217 · GC 含 ε 邻边权重归一化稳定 JVP 与真实分组消息

- [x] 实际 GC 权重归一化 JVP、存储因子精确选中行与真实分组 FP32/BF16 GC 方向专项通过；20项直接相关 CPU 回归通过。
- [ ] 目标设备和整网待验按 DEFERRED_VALIDATION.md 的 EC-217 统一验证，原 P0–P5 状态不变。


### EC-218 · 6D 旋转稳定局部 JVP 与实际板件预测 Head

- [x] CPU 实际 6D 旋转单位化/叉积 JVP、选中有限存储因子联合舍入、真实预测 Head FP32/BF16 与原训练梯度；新增2项与33项直接相关回归共35项通过。
- [ ] 目标设备及正式容量、其他几何与整网 forward AD 范围按 DEFERRED_VALIDATION.md 的 EC-218 集中验证，原 P0–P5 状态不变。


### EC-219 · 空间范数与三维投影稳定 JVP 及 Decoder 历史关系

- [x] CPU 实际功能：普通/半单位空间范数、联合三维点积 JVP、真实 Decoder 七维历史关系至实际 FP32/BF16 关系偏置，3项新增专项与44项直接相关回归全部通过。
- [ ] 目标设备及其余 forward AD 范围按 DEFERRED_VALIDATION.md 的 EC-219 集中验证；原 P0–P5 验收状态和历史待验不变。

### EC-220 · 角点稳定 JVP 与真实历史编码链路

- [x] CPU 实际功能：相对/世界/实体角点解析 JVP、有限存储因子联合半单位舍入、实际 HistoryEncoder FP32/BF16 方向与原训练梯度；3项新增专项及42项直接相关回归共45项通过。
- [ ] 目标设备及其余 forward AD 范围按 DEFERRED_VALIDATION.md 的 EC-220 集中验证；原 P0–P5 验收状态和全部历史待验保持。

### EC-221 · 平衡 EOS 稳定 JVP 与真实 N+1 样本监督链路

- [x] CPU 实际功能：平衡 EOS 阶段归约、真实 dual、带图/no_grad、有限存储方向因子联合归约、实际两板三步 FP32/BF16 EOS-only 参数方向到完整样本损失及原训练反向；新增3项专项和完整监督模块68项（67通过、1目标CUDA跳过）。
- [ ] 目标设备及其余 Plate/整网 forward AD 范围、实际资源按 DEFERRED_VALIDATION.md 的 EC-221 集中验证；原 P0–P5 状态和全部历史待验保持。

### EC-222 · 加权厚度稳定 JVP 与匹配后阶段监督

- [x] CPU 实际功能：局部厚度 JVP、固定匹配的 pred/target 厚度方向、极小联合代价、阶段有理数精确符号归约/单次 FP32 舍入、原训练反向以及真实两板三步 FP32/BF16 样本参考厚度方向；新增4项专项。随后完整 `tests.set_supervision` 模块72项（71通过、1目标CUDA BF16跳过、0失败、0错误，50.972秒，退出码0）。
- [ ] 目标设备与 selected corner、同时几何方向、整网 forward AD、实际资源按 DEFERRED_VALIDATION.md 的 EC-222 集中验证；原 P0–P5 状态及历史待验保持。

### EC-223 · 匹配后 D4 角点稳定 JVP 与阶段监督

- [x] CPU 新增三项角点方向专项通过；完整 `tests.set_supervision` 模块 75 项（74 通过、1 跳过、0 失败、0 错误，79.859 秒，退出码 0）。
- [ ] Windows/CUDA BF16/FTZ、整网 forward AD、长序列资源及真实数据按 DEFERRED_VALIDATION.md 统一验证；历史 P0–P5 状态保持。


### EC-224 · 匹配后角点与厚度阶段方向联合精确归约

- [x] CPU 新增三项：角点/厚度有理数阶段方向联合一次舍入、实际 D4/Hungarian 匹配、真实 N+1 FP32/BF16 样本联合参考方向；最终直接相关 17 项全部通过（15.391 秒）。
- [ ] 目标设备、FTZ、联合路径资源及全量回归按 DEFERRED_VALIDATION.md 的 EC-224 集中验证；P0–P5 既有状态及累计待验保持。

### EC-225 · 正式样本 Plate + EOS 跨分支方向联合精确归约

- [x] 实际正式总样本方向跨 Plate/EOS 联合归约；新增3项功能专项及12项直接相关历史回归，共15项 CPU 通过；实际 FP32/BF16 N+1 样本、原训练反向和日志隔离已核对。
- [ ] 目标设备、FTZ、联合方向资源及全量回归按 DEFERRED_VALIDATION.md 的 EC-225 集中验证；P0–P5 既有状态与累计待验保持。

### EC-226 · 公开逐对 Plate 代价角点与厚度方向联合精确归约

- [x] 公开逐对实际角点/厚度双分支方向一次舍入、逐对隔离、原匹配与 primal/VJP、真实 CPU BF16 与 mixed AD；2项新增、10项直接相关旧测试通过（13次执行）。
- [ ] 目标设备及完整回归按 DEFERRED_VALIDATION.md 的 EC-226 集中验证；P0–P5 既有状态及全部累计待验保持。

### EC-227 · SDPA 注意力前向自动微分与真实参数方向贯通

- [x] CPU 三项新增真实功能专项及十三项直接相关既有回归通过；注意力实际双向方向、Dropout 共享随机实现、Encoder/Decoder 参数方向至两板三步样本损失。
- [ ] 目标设备、math SDPA 资源与实际吞吐及其余 forward AD/全量回归按 DEFERRED_VALIDATION.md 的 EC-227 集中验证；P0–P5 既有状态及全部累计待验保持。

### EC-228 · 前向自动微分与梯度检查点执行兼容

- [x] CPU 新增2项实际功能专项、10项直接相关普通训练回归全部通过；覆盖活跃 forward AD level 内独立及顶层执行策略、参数与输入方向、真实两板三步 FP32/BF16、冻结 Decoder、Dropout、退出 level 后 VJP 和普通反向 checkpoint 恢复。
- [ ] 目标 CUDA/Windows、活跃 level 实时图显存与吞吐、依赖升级兼容及其他未完成整网方向和 P5 按 DEFERRED_VALIDATION.md 集中验证；原 P0–P5 及累计待验状态不变。

### EC-229 · CGC 连续平方距离核联合方向精确归约

- [x] 新增2项 CPU 实际功能专项、11项直接相关既有回归全部通过；有限方向中间溢出/抵消、次正规符号、真实分组 CGC 双尺度与缓存、CPU FP32/BF16 及原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、真实容量/长序列资源及后续超范围方向跨算子问题按 DEFERRED_VALIDATION.md 统一验证；原 P0–P5 与累计待验状态不变。

### EC-230 · CGC 动态偏置与平方距离 Softmax 方向联合精确归约

- [x] CPU 新增2项功能专项及7项直接相关回归全部通过；已核对真实联合方向、弱竞争、有限分数切向溢出、次正规、跨块、实际分组多尺度 CGC FP32/BF16 与原训练 VJP。
- [ ] 目标 Windows/CUDA、FTZ、联合方向整数工作区和资源、上游已超范围方向及其它累计待验按 DEFERRED_VALIDATION.md 统一验证；原 P0–P5 状态保持。

### EC-231 · CGC 平方距离超范围方向的 Softmax 联合恢复

- [x] CPU 新增2项实际功能专项及9项直接相关回归全部通过；局部距离方向非有限、有限竞争恢复、真实溢出、饱和零概率、正负次正规、实际分组多尺度 CGC FP32/BF16、缓存、原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、双遍整数工作区及实际资源、未覆盖的上游/后续方向边界及其它累计待验统一按 DEFERRED_VALIDATION.md 执行；原 P0–P5 状态保持。

### EC-232 · CGC 有限平方距离方向的弱竞争残差恢复

- [x] CPU 新增2项实际功能专项及11项直接相关回归全部通过；有限共同方向、单乘积低字、次正规、跨块、实际分组多尺度 CGC FP32/BF16、实时缓存和原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、风险筛选与双遍整数工作区、真实资源和全部累计待验按 DEFERRED_VALIDATION.md 统一验证；原 P0–P5 状态保持。


### EC-233 · CGC 超范围 Softmax 方向的消息聚合联合恢复

- [x] CPU 新增2项实际功能专项及10项直接相关旧回归全部通过；有限源超范围权重方向至有限邻边聚合、真最终 Inf、联合消息方向、次正规、跨键/通道块、实际分组双尺度 FP32/BF16、实时缓存与原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、实际整数工作区与真实资源及全部累计待验按 DEFERRED_VALIDATION.md 集中执行；原 P0–P5 状态不变。


### EC-234 · CGC 下溢及次正规 Softmax 方向的消息聚合联合恢复

- [x] CPU 新增2项功能专项与12项直接相关回归全部通过；有限源权重方向零/次正规、联合消息方向、位参考、跨块、实际双组双尺度 FP32/BF16、缓存及原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、候选比例和实际资源及全部累计待验按 DEFERRED_VALIDATION.md 集中执行；原 P0–P5 状态保持。

### EC-235 · CGC 正常数 Softmax 方向的消息近抵消联合恢复

- [x] CPU 新增2项实际功能专项及14项直接相关回归全部通过；有限正常权重方向近抵消、直接消息方向、三键弱竞争、几何低字、位参考、真 Inf、非有限源隔离、跨块、实际双组双尺度 FP32/BF16、实时缓存及原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、候选筛选与整数工作区的实际资源及全部累计待验按 DEFERRED_VALIDATION.md 集中执行；原 P0–P5 状态保持。

### EC-236 · CGC 正常数 Softmax 方向的消息次正规与上溢舍入边界恢复

- [x] CPU 新增2项实际功能专项与16项直接相关回归全部通过；已核对次正规中点两侧、正常数/次正规转换、真上溢、联合直接项有限上边界、跨通道块、实际双组 CGC FP32/BF16 聚合、CPU FP32 输出与原训练 VJP。
- [ ] 目标 Windows/CUDA、FTZ、整数幅值筛选及实际资源和全部累计待验按 DEFERRED_VALIDATION.md 集中执行；原 P0–P5 状态保持。

### EC-237 · GC/CGC 多尺度 Softmax 门控方向与消息融合联合恢复

- [x] CPU 新增2项实际功能专项与15项直接相关回归全部通过；真实 GC/CGC 多尺度学习门控、联合消息方向、零/次正规与上溢边界、独立组、GC EPS 和可选均值、padding/全空行、CPU FP32/BF16 与原训练 VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、实际资源及全部累计待验按 DEFERRED_VALIDATION.md 统一执行；原 P0–P5 状态保持。

### EC-238 · Observation Memory 与 Geometry EMA Softmax 收缩方向联合恢复

- [x] CPU 新增2项实际功能专项及22项直接相关回归全部通过（24项）；真实多层插值及缺失层 mask、Geometry EMA 两个交叉池化、共享/独立组、CPU FP32/BF16、原 primal/VJP 及无效行隔离已核对。
- [ ] 目标 Windows/CUDA、FTZ、实际候选比例/整数工作区与全部累计待验按 DEFERRED_VALIDATION.md 集中执行；原 P0–P5 状态保持。

### EC-239 · Geometry EMA 双交叉池化得分方向联合恢复

- [x] CPU 新增2项真实功能专项及14项直接相关既有回归全部通过（16项）；双独立概率银行的半 ULP、局部 Inf、次正规及真实分组 Geometry EMA CPU FP32/BF16、原 primal/VJP 已核对。
- [ ] 目标 Windows/CUDA、FTZ、实际候选比例及资源和全部累计待验按 DEFERRED_VALIDATION.md 统一执行；原 P0–P5 状态保持。

### EC-240 · Geometry EMA 门控仿射乘加的前向与方向联合恢复

- [x] CPU 定向：已存储 FP32 仿射前向和三项局部 JVP 的有限风险恢复；真实双组 Geometry EMA、原解析 VJP、实际小容量样本直接相关14项通过。
- [ ] 目标环境：CUDA FP32/BF16、FTZ、候选比例、设备同步与正式容量资源集中待验（不改变 P0–P5 原状态）。

- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_exact_selected_primal_and_direction`
- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_real_geometry_ema`


### EC-241 · Geometry EMA 饱和 Sigmoid 与互补分支融合方向联合恢复

- [x] CPU 定向：真实 Sigmoid 方向零/次正规、远尾指数与互补两分支联合归约、直接项、真实双组 Geometry EMA FP32/BF16 和原 VJP；新增2项及19项直接相关回归共21项通过。
- [ ] 目标设备、FTZ、指数设备差异、候选比例、实际资源及全部累计待验按 DEFERRED_VALIDATION.md 统一验证；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_direction_exact_selected_fusion`
- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_direction_real_geometry_ema`


### EC-242 · Geometry EMA 互补分支通道收缩与 Sigmoid 门控反向联合恢复

- [x] CPU 定向：实际门控 logit 的两分支点积与 Sigmoid 斜率联合 VJP、有限源局部 Inf/NaN、残差、次正规/真 Inf、真实双组 FP32/BF16 参数反向、原 primal/直接分支 VJP 和 EC-241 JVP；新增2项及19项直接相关回归共21项通过。
- [ ] 目标设备、FTZ、指数设备差异、候选比例、工作区与全部累计待验按 DEFERRED_VALIDATION.md 统一验证；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_vjp_exact_selected_rows`
- `tests.observation_encoder.TestGeometryEMA.test_complementary_gate_vjp_real_geometry_ema`

### EC-243 · Geometry EMA 门控仿射跨样本与 token 参数反向归约恢复

- [x] CPU 定向：真实 gate_scale/bias 跨样本/token 梯度、原生局部溢出/抵消、次正规/真 Inf、非连续广播和原直接 score VJP，真实共享/独立双组 FP32/BF16；新增2项通过，最终65项中64通过、1 CUDA BF16 跳过。
- [ ] 目标设备、FTZ、工作区/候选比例与全部历史待验按 DEFERRED_VALIDATION.md 集中执行；P0–P5 原状态保留。

- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_broadcast_vjp_selected_values`
- `tests.observation_encoder.TestGeometryEMA.test_gate_affine_broadcast_vjp_real_geometry_ema`

### EC-244 · Geometry EMA 双交叉池化前向收缩联合舍入恢复

- [x] CPU 定向：两项新增真实功能测试通过；存储因子精确参考、双分支抵消/次正规、真 Inf/NaN、mask、非连续和不同 key 长度、普通 VJP/JVP 与高阶连接、1025行跨工作块、真实双组 FP32/BF16 门控输出及 scale 梯度。
- [ ] 目标设备、实际资源与全部历史待验按 DEFERRED_VALIDATION.md 集中执行；P0–P5 原状态保留。

- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_primal_selected_values`
- `tests.observation_encoder.TestGeometryEMA.test_joint_cross_pool_primal_real_geometry_ema`

### EC-245 · Geometry EMA 交叉池化概率收缩与 Softmax 反向联合恢复

- [x] CPU 定向：新增两项专项、既有 Geometry EMA 及实际两板三步 checkpoint AD 共21项通过；独立存储因子位参考、跨 token 抵消/有限源局部溢出、次正规/真 Inf、单支持键、真实非有限及无效源、跨工作块、普通 VJP/二阶连接和真实共享/独立组 FP32/BF16 已核对。
- [ ] 目标 Windows/CUDA、FTZ、候选比例/资源及全部历史待验按 DEFERRED_VALIDATION.md 集中执行；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_logit_vjp_stored_products`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_logit_vjp_real_geometry_ema`

### EC-246 · Geometry EMA 交叉池化 masked mean 与直接消息反向联合恢复

- [x] CPU 定向：真实私有双池化特征 VJP 的均值分母及另一直接项联合恢复；跨 logit 溢出、非二进制分母残差、正负次正规、真 Inf/NaN、无效 token、跨项/lane 分块、普通二阶连接、真实共享/独立双组 CPU FP32/BF16 及两板三步整网 AD 已核对。新增2项和24项直接相关既有回归全部通过。
- [ ] 目标 Windows/CUDA、FTZ、候选比例/实际资源及全部历史待验按 DEFERRED_VALIDATION.md 集中执行；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_stored_products`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_real_geometry_ema`


### EC-247 · Geometry EMA 交叉池化与互补门控特征梯度最终联合恢复

- [x] Linux CPU 功能证据：3 项新增专项（独立 FP32 位参考/实际共享独立双组 CPU BF16 / 普通输入二阶及参数—输入混合 AD）与既有 Geometry EMA 全类、两板三步 checkpoint forward AD 同批 26 项通过；训练引擎 51 项中 50 通过、1 CUDA 环境跳过。真实反例从 `[0,0]` 恢复为 `[-2**89,+2**89]`。
- [ ] 正式目标 Windows/CUDA/FTZ、长轴候选比例与显存/吞吐、真实数据库学习/正常 EOS、完整 Observation/SpatialAttention/Hierarchy/CLI/全量 test_core 和原全部累计待验仍按 `DEFERRED_VALIDATION.md` 统一执行；本轮52秒时限中断的批次不计完成，P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_fusion_feature_vjp_exact_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_fusion_feature_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_fusion_feature_vjp_ordinary_higher_order`

### EC-248 · Geometry EMA 门控 scale 与双交叉池化特征反向联合恢复

- [x] CPU 定向：新增2项及 Geometry EMA 全类、真实两板三步 checkpoint forward AD 同次28项全部通过；真实 NaN 反例恢复为有限 ±2**127，存储因子位参考与普通高阶图通过。
- [ ] 目标 Windows/Python3.11/CUDA FP32/BF16、FTZ、45-limb 整数进位/长除法、真实候选比例、默认容量及长序列显存/吞吐、真实数据库学习与正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI、完整 Observation/SpatialAttention/Hierarchy 及历史全部有效待验集中执行。EC-01 至 EC-247 的原待验和 P0–P5 状态保持；本轮 CPU 证据不替代目标验收。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_affine_feature_vjp_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_affine_feature_vjp_real_geometry_ema`

### EC-249 · Geometry EMA 通道收缩、Sigmoid 与跨样本/token 门控参数反向联合恢复

- [x] CPU 定向：新增2项和 Geometry EMA 全类、实际两板三步 checkpoint forward AD 同次30项全部通过。真实 scale 下溢、bias 跨 token 次正规累计及冻结特征参数路径局部 Inf/NaN 恢复；独立位参考和既有高阶 AD 保持。
- [ ] 目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54-limb 整数进位、参数候选比例、跨 batch/token 通道重复扫描及实际同步、默认容量和长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 与历史全部有效待验集中执行。EC-01 至 EC-248 原有效待验与 P0–P5 状态保留；CPU 证据不替代目标硬件及真实学习验收。

- `tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_unrounded_token_contractions`
- `tests.observation_encoder.TestGeometryEMA.test_gate_parameter_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### EC-250 · Geometry EMA 门控通道收缩与双交叉池化特征反向联合恢复

- [x] CPU 定向：新增2项和 Geometry EMA 全类、真实两板三步 checkpoint forward AD 同批32项全部通过；真实下溢/NaN 反例、独立存储因子参考、共享/独立 FP32/BF16、非二进制 count 与跨工作块已核对。
- [ ] 目标 Windows/Python3.11/CUDA FP32/BF16、FTZ/次正规、设备指数因子、44/54/62/78-limb 整数进位及长除法、实际候选比例、两次 token 扫描及 A/Z 重扫成本、设备同步、默认容量和长序列显存/吞吐、真实工业数据库学习、正常 EOS、真实 TensorBoard、第三方 PLY、完整 P5、未重跑全量 test_core/CLI/训练引擎/Observation/SpatialAttention/Hierarchy 与历史全部有效待验集中执行。EC-01 至 EC-249 原有效待验及 P0–P5 状态保持；CPU 证据不替代目标验收。

- `tests.observation_encoder.TestGeometryEMA.test_unrounded_gate_feature_vjp_stored_factors`
- `tests.observation_encoder.TestGeometryEMA.test_unrounded_gate_feature_vjp_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

### EC-251 · Geometry EMA 正常范围门控梯度的后续抵消恢复

- [x] 真实 Geometry EMA 正常 dlogit 低位在后续融合/私有 mean 抵消时恢复；独立 Fraction 位参考、共享/独立组 FP32/CPU BF16、真实旧路径反事实、普通及非有限/无效隔离通过。
- [x] 直接相关 CPU 34 项全部通过；调整为非连续 fixture 后新增两项再次通过；实际完整 checkpoint forward AD 回归通过。
- [ ] 目标 CUDA、FTZ、正常抵消候选比例、默认容量、实际显存和吞吐及原累计真实学习与设备验证，见 DEFERRED_VALIDATION.md。


### EC-252 · Geometry EMA 私有均值内部竞争的门控梯度恢复

- [x] 实际生产修复：私有均值内部 token/key 抵消使正常 dlogit 低位丢失；真实共享/独立 Geometry EMA FP32/CPU BF16 点式 bias 梯度方向纠正；宽范围、存储概率、无效和非有限源隔离及独立有理数位参考通过。
- [x] 两项新增专项与直接相关 Geometry EMA 全类及真实 checkpoint forward AD 组合36项全部通过。
- [ ] 目标 CUDA/Windows、指数筛选及整数恢复、候选率和实际资源、真实学习与原全部待验见 DEFERRED_VALIDATION.md；P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_private_mean_competition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_private_mean_competition_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-253 · Geometry EMA 门控特征 VJP 最终上溢边界的精确恢复

- [x] 原生产模块复现错误 Inf；最终上溢候选筛选与现有存储因子精确恢复接续。
- [x] 正负、共享抵消、真实上溢、私有均值及普通输入专项；直接相关 CPU 38 项最终全部通过。
- [x] 保持原设计、配置、前向、JVP、参数 VJP、普通高阶路径及真实溢出语义。
- [ ] 目标 Windows/CUDA、BF16 极端后续表示、容量性能与真实数据验收及未重跑全量回归：见 DEFERRED_VALIDATION.md。

## EC-254 · Geometry EMA 门控特征 VJP 最终下溢边界的精确恢复

- [x] 实际生产修复：正常局部梯度最终下溢误舍入，真实共享/独立双组、私有 mean 与直接池化、独立有理数位参考通过。
- [x] 新增专项2项及直接相关 CPU 40项最终全部通过（17.354s）；保持前向、JVP、参数 VJP、普通高阶图及原设计。
- [ ] 目标设备次正规/FTZ、候选率和资源、真实数据学习与所有累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_lower_range`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_final_lower_range_real_geometry_ema`


## EC-255 · Geometry EMA 无竞争私有均值的精确 VJP 快路径

- [x] 实际生产资源整改：严格无竞争均值跳过全量 token/概率矩/mean bank 与长除法，按 q 支持精确计算 direct/fusion；原竞争均值路径保留。
- [x] 两个固定稀疏行新旧输出逐位一致，去除长除法；独立 Fraction 位参考新增1项通过，直接相关 CPU 41项通过（17.891s）。
- [ ] 目标设备次正规/FTZ、稀疏支持率、同步/显存/吞吐、真实数据与累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_structurally_absent_mean`

## EC-256 · Geometry EMA 稀疏竞争私有均值的精确 VJP 分区恢复

- [x] 生产恢复路径只对实际非零 p 计算 D/概率矩/mean 与长除法；零 p key 按 q 支持精确计算 direct/fusion，复用原两遍 token bank，设计和候选不变。
- [x] 真实新旧恢复三例完整输出逐位一致；新增独立 Fraction/RN-even 参考与直接相关 CPU 42 项全部通过（23.082s）。
- [ ] 目标设备 FTZ、次正规、支持率、密集成本、实际显存/吞吐、真实数据及所有累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_competing_mean`

## EC-257 · Geometry EMA 竞争私有均值的精确商余复用

- [x] 生产路径：竞争均值按实际非零 p key 做一次精确整数长除法，保留有符号 floor 与分数余数；direct/fusion 整位对齐后一次 RN-even；保持原设计、选择、有效性和分块语义。
- [x] 四组新旧恢复逐位相同；新增独立 Fraction 位参考、前两轮资源专项及直接相关 CPU 43 项全部通过。
- [ ] 目标设备长除法/借位/负零/次正规、额外同步和资源，真实数据与原累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态保留。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_mean_quotient_reuse`

## EC-258 · Geometry EMA 门控仿射中间上溢后的有限抵消梯度恢复

- [x] 实际生产修复：有限正常 dlogit 的仿射上溢后有限抵消漏选；按存储 q 尾数/指数构造相对风险参考，复用原精确整行 VJP。
- [x] 实际原模块复现错误、独立 Fraction 位参考和真实共享/独立双组、padding、非有限及普通路径专项2项通过；直接相关 CPU 45 项全部通过（14.852s）。
- [ ] 目标设备次正规/FTZ、候选比例和同步/显存/吞吐、真实数据与全部累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_wide_affine_cancellation`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_wide_affine_cancellation_real_geometry_ema`

## EC-259 · Geometry EMA 竞争私有均值的精确公共项消除

- [x] 生产恢复路径仅对严格公共消息或规范化整数 D 完全相等的支持集合跳过均值；保持原竞争、直接融合、候选及有效性契约。
- [x] 真实双组共享/独立原版与新版前向、所有梯度逐位一致；四个恢复行长除法 key 8→0、token bank 调用8→4（各共享/独立模式）；独立 Fraction 位参考与两项新增专项通过；直接相关 CPU 47 项全部通过（14.114s）。
- [ ] 目标设备、次正规/FTZ、公共行出现率、比较同步和资源、真实学习及全部累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态保持。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_common_mean_recovery`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_common_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-260 · Geometry EMA 精确恢复的零门控 token 分区

- [x] 生产有限恢复路径精确零 h 分区；保留全部有效 count、mean/fusion、非零整数尾数、原分块和索引。
- [x] 真实共享/独立组基线对照四例前向/所比较梯度逐位摘要一致；新增独立位参考与真实模块两项测试通过；直接相关 CPU 49项全部通过（15.900s）。
- [ ] 目标 CUDA/次正规/FTZ、真实稀疏率、分区同步、默认容量资源、学习及全部累计待验见 DEFERRED_VALIDATION.md；P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_exact_zero_token_partition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_tokens_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-261 · Geometry EMA 早期双池化特征 VJP 的精确均值商余复用

- [x] 早期双池化恢复按选中 key 精确长除一次，保留完整概率矩及未选中值。
- [x] 独立数学位参考、真实共享/独立 Geometry EMA 与直接相关 CPU 51 项回归通过。
- [ ] 目标 Windows/CUDA、实际资源与学习质量、P5 集中实测（见 DEFERRED_VALIDATION.md）。

## EC-262 · Geometry EMA 早期双池化 VJP 的非零概率支持与有界精确点积复用

- [x] 共享生产精确残差入口按实际非零 p 支持计算 D；单块复用，宽行原有界两遍流式；原候选和数学不变。
- [x] 真实共享/独立模块新旧逐位一致，独立数学位参考与 FP32/CPU BF16 实际模块测试通过；直接相关 CPU 53 项通过。
- [ ] 目标 Windows/CUDA、实际资源、真实学习与 P5 集中实测见 DEFERRED_VALIDATION.md。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_supported_key_bank`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_residual_bank_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`


## EC-263 · Geometry EMA 早期双池化特征 VJP 的严格零均值分区与直接联合舍入

- [x] 生产早期双池化特征 VJP 严格零均值分区；零项不构造均值商余，direct/fusion 原单位单次 RN-even；非零均值及原候选/概率矩不变。
- [x] 独立精确位参考、真实共享/独立 FP32/CPU BF16 模块及新旧逐位对照通过；直接相关 CPU 55 项通过。
- [ ] 目标 Windows/CUDA、实际资源、真实学习及 P5 统一实测见 DEFERRED_VALIDATION.md。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_exact_zero_mean_partition`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_zero_mean_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_quotient_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-264 · Geometry EMA 早期双池化 VJP 的严格零竞争行短路

- [x] 严格零竞争行的生产短路及两个精确恢复消费者；独立 Fraction/RN-even 位参考、真实共享/独立参数 FP32/CPU BF16 功能与旧版存储字节对照通过。
- [x] 直接相关 CPU 56 项通过，0失败/错误/跳过；详见 CONSTRUCTION_REPORT.md。
- [ ] 目标 Windows/CUDA/BF16、次正规/FTZ、实际候选比例/同步与资源、真实数据及 P5 随 DEFERRED_VALIDATION.md 统一实测。原 P0–P5 验收状态不变。

## EC-265 · Geometry EMA 后期门控特征 VJP 的严格零均值 key 分区

- [x] 生产后期门控特征 VJP 严格零残差 key 分区、紧凑非零均值商余、直接原单位联合舍入；完整 P/W、有效 count、原候选与索引保持。
- [x] 独立 Fraction/RN-even 位参考、真实共享/独立组模块及旧版 FP32/CPU BF16 存储字节对照；直接相关 CPU 58 项通过，0失败/错误/跳过。
- [ ] 目标 Windows/CUDA/BF16、存储次正规/FTZ、混合 key 分区实际资源、真实学习及 P5 统一实测见 DEFERRED_VALIDATION.md；P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_exact_zero_mean_key_partition`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_zero_mean_keys_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_sparse_competing_mean`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_mean_quotient_reuse`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-266 · Geometry EMA 后期门控特征 VJP 非零均值 key 的严格 q 支持分区

- [x] 生产非零均值商余按实际 q 支持分区，严格零 q 跳过宽直接乘积；原均值、fusion、floor/余数、有效 count、原索引和候选保持。
- [x] 独立 Fraction/RN-even 位参考、真实共享/独立组 FP32/CPU BF16 梯度及旧版存储字节对照；直接相关 CPU 60 项通过，0失败/错误/跳过。
- [ ] 目标 Windows/CUDA/BF16、次正规/FTZ、混合支持分区实际资源、真实学习及 P5 随 DEFERRED_VALIDATION.md 统一实测；P0–P5 原状态不变。

- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_nonzero_mean_direct_support`
- `tests.observation_encoder.TestGeometryEMA.test_gate_feature_vjp_direct_support_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-267 · Geometry EMA 后期门控特征 VJP：零上游有效 token 的私有均值复用

- [x] 生产路径复用精确私有均值，保留非局部梯度、有效计数及非零上游完整联合舍入。
- [x] 两项新增独立数学参考/真实模块测试；相关 CPU 回归 62/62，四种真实模块组合新旧输出和梯度逐位一致。
- [ ] 目标 CUDA/BF16、稠密与稀疏真实负载成本、整网学习和 P0–P5 最终实测；保留全部既有待验项。


## EC-268 · Geometry EMA 早期双池化特征 VJP 的严格零局部项均值复用

- [x] 生产早期双池化严格零 direct/fusion lane 的惰性精确均值复用；非零局部贡献继续联合舍入，候选、全量概率矩、count、padding 与原索引不变。
- [x] 独立 Fraction/RN-even 数学参考、真实共享/独立 FP32/CPU BF16 模块、输入版本差分字节一致；直接相关 CPU 64/64 项通过。
- [ ] 目标 Windows/CUDA/BF16、FTZ、真实稀疏/稠密恢复开销、整网训练与 P0–P5 按 DEFERRED_VALIDATION.md 统一实测。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_only_lane_reuse`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_feature_vjp_mean_only_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`

## EC-269 · Geometry EMA 早期双池化 VJP 的紧凑概率支持矩与残差

- [x] 生产 D/W/残差与 logit 舍入贯穿精确非零 p 支持，稀疏块按原 row/key 身份映射，空支持不建立宽银行；独立 direct/fusion、完整 P/W、count、原候选与位级舍入保持。
- [x] 独立 Fraction/RN-even 数学参考、真实共享/独立 FP32/CPU BF16 模块与 EC-268 存储字节差分；直接相关 CPU 66/66 项通过。
- [ ] 目标 Windows/CUDA/BF16、次正规/FTZ、整数 scatter_add/索引设备一致性与资源、真实学习及 P0–P5 按 DEFERRED_VALIDATION.md 统一实测。

- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_compact_moment_and_residual_support`
- `tests.observation_encoder.TestGeometryEMA.test_cross_pool_compact_support_real_geometry_ema`
- `tests.observation_encoder.TestGeometryEMA`
- `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample`


## EC-270 · 大规模 CPU 空间均衡采样的无损双字排序

- [x] 已实施精确双 uint64 排序键与原稳定排序回退；不改距离精化、随机规则或源索引。
- [x] 实际数据模块 36 项 CPU 功能回归全部通过；默认容量人工大扫描旧新结果逐位一致并有计时证据。
- [ ] 目标 Windows/Python3.11/NumPy、denormal/宽 rank、真实扫描冷/热多 worker、RSS、默认容量和 P5 实测统一待验，原全部待验保留。


## EC-271 · 大规模 CPU 空间均衡采样的有界网格 run 代表点计算

- [x] 已实现完整 run 分块、宽键/rank 边界扫描与超大单格全局精化，原随机抽取及稳定源索引保持。
- [x] 新增3项功能测试；数据模块39项实际 CPU 回归全部通过；人工大扫描及单格新旧输出位级一致，独立200万点进程 RSS 对照完成。
- [ ] 目标 Windows/Python3.11、FTZ、真实点云和多 worker 冷热缓存、RSS、数据等待及端到端 P5 统一待验；其余原待验不取消。

## EC-272 · 大规模 CPU 空间均衡采样的有界网格构建与隐式源索引

- [x] 大 CPU 扫描网格构建分块、无显式 mask 隐式源身份、原异常优先级及随机/索引语义已实施。
- [x] 新增3项实际功能回归；数据模块42项全部通过，真实旧源码/新源码200万点输出字节摘要一致，独立进程 RSS 对照完成。
- [ ] 目标 Windows/Python3.11/PyTorch、FTZ、真实点云、多worker 冷热缓存及实际端到端 P5 统一待验；原累计待验继续保留。

## EC-273 · 大规模 CPU 空间均衡采样的隐式剩余总体与精确随机补点

- [x] 隐式剩余总体及右侧边界搜索精确映射、原 randperm/随机源/源索引、重复记录及其他分支保持。
- [x] 新增3项功能测试；数据模块45项实际 CPU 回归全部通过；200万点真实旧新源码位级一致，独立进程 RSS 下降但单次耗时更慢。
- [ ] 目标 Windows/Python3.11/PyTorch、真实分布/worker资源及端到端 P5 统一待验；所有原待验保留。

## EC-274 · 大规模 CPU 稀疏网格的精确整数占用预选择与局部代表点计算

- [x] 精确整数 rank 预选、完整选中 run、稳定源索引及共享代表点内核已实施；原密集、补点和宽键回退保持。
- [x] 新增3项实际功能测试；数据模块48项全部通过；200万点真实旧新源码字节一致，实际排序规模及CPU人工计时对照完成。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ、实际分布/worker/资源及端到端 P5 统一待验；原有效待验保留。

## EC-275 · 大规模 CPU 已选网格的有界最近点候选预筛选

- [x] 完整选中网格分块全局最小值、原近候选带、稳定源身份、重复点保留及稠密回退已实施；不改原随机补点及 CUDA 路径。
- [x] 新增3项实际功能测试；数据模块51项全部通过；150万点实际新旧源码输出位级一致，排序规模及 CPU 人工计时对照完成。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ、候选密度/回退、真实多worker RSS 与数据等待及端到端 P5 统一待验；原有效待验保留。

## EC-276 · 大规模 CPU 已选网格近候选的唯一代表直出与竞争组隔离

- [x] 完整近候选准入后唯一代表按原 rank 直接回填；竞争组沿原稳定排序、精化和有界路径，保留全部原回退及随机源身份。
- [x] 新增2项实际功能回归，既有默认容量回归更新工作量断言；数据模块53项全部通过；150万点真实新旧源码输出位级一致，排序记录8451→518，短计时未证明整体加速。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ、实际候选比例、映射成本、worker资源及端到端 P5 统一待验；原有效待验保留。

## EC-277 · 大规模 CPU 稀疏已选网格的有界完整点段展开

- [x] 生产稀疏完整入选 run 的有界展开；保持稳定源身份、完整选中网格、原随机和后续代表点计算。
- [x] 新增3项实际功能专项及数据模块56项全部通过；160万点默认容量稀疏扫描新旧展开输出位级一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、真实稀疏分布、展开成本与 RSS、多 worker 和 P5 统一待验；原有效待验保留。

- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_block_boundaries`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_real_sampling`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_default_capacity`
- `python -m unittest -v tests.foundation_data`

## EC-278 · 大规模 CPU 密集占用网格的流式完整源记录准入

- [x] 生产密集占用选中源记录分块重放、完整有限距离与原全局准入、近候选成功不生成完整源 bank、过密和门槛完整回退；保持源身份、原抽签、竞争精化及 CUDA 路径。
- [x] 新增4项实际功能测试与数据模块60项全部通过；120万点、默认容量8192人工扫描的源索引、点位模式和 mask 与保留原入口完全一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、真实占用分布、重复扫描成本、RSS、worker 供数及 P5 统一待验；原有效待验保留。

- `tests.foundation_data.TestSampling.test_cpu_dense_selected_source_block_replay`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_default_capacity`
- `python -m unittest -v tests.foundation_data`

## EC-279 · 大规模 CPU 稀疏占用网格的流式完整点段准入

- [x] 稀疏选中完整 run 可重放、全局最小值和有限距离完整扫描、原近候选准入、成功省去完整源 bank；过密/门槛完整恢复及 EC-277 直写、随机/源身份和 CUDA 路径保持。
- [x] 新增2项功能测试并扩展2项 EC-277 测试；直接专项5项及数据模块62项全部实际通过；160万点、默认容量8192的人工稀疏扫描原两种完整展开与流式准入输出位级一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、真实稀疏 run 分布、重复扫描与原排序生命周期成本、RSS、worker 供数及 P5 集中待验；原有效待验保留。

- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_block_boundaries`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_real_sampling`
- `tests.foundation_data.TestSampling.test_cpu_sparse_run_expansion_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

## EC-280 · 大规模 CPU 空间均衡采样的重复近点有界准入恢复

- [x] 原近候选预算溢出后的有界重放与每格首个近点的稳定同坐标副本消除；保留真正竞争者、全局有限检查、原补偿距离、随机总体、源身份及完整回退。
- [x] 新增2项真实功能测试，直接相关7项与数据模块64项实际全部通过；两种160万点、默认容量8192人工扫描与原完整排序输出位级一致，恢复准入不构造完整源 bank。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ、真实重复族分布、重放/回退成本、峰值 RSS、多 worker 供数及 P5 集中待验，原有效待验保留。

- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_preserves_competitors`
- `tests.foundation_data.TestSampling.test_cpu_duplicate_near_recovery_streaming_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_selected_near_sampling_dense_sparse_and_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_sparse_streamed_admission_late_nonfinite`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_and_full_sort_fallback`
- `tests.foundation_data.TestSampling.test_cpu_dense_streamed_admission_late_nonfinite`
- `python -m unittest -v tests.foundation_data`

## EC-281 · 大规模 CPU 空间均衡采样的多族重复近点有界精确准入恢复

- [x] CPU 多族精确重复近点恢复、稳定首源身份、不同坐标竞争、密集/宽 rank 稀疏、默认容量及完整回退功能回归；直接数据模块66项通过，强化新增测试2项再次通过。
- [ ] 目标 CPU/NumPy/FTZ、真实分布、峰值 RSS、多 worker 吞吐及 P5 集中验证；见 DEFERRED_VALIDATION.md。

## EC-282 · 大规模 CPU 空间均衡采样多族近点的分级精确候选库

- [x] CPU 分级精确查重、首源身份、跨组及跨块、精确预算、原完整回退和默认容量直接功能回归9项通过。
- [ ] 目标 CPU/NumPy/FTZ、真实候选分布、查询/合并耗时、峰值 RSS、多 worker 吞吐及 P5 集中验证；见 DEFERRED_VALIDATION.md。


## EC-283 · 大规模 CPU 空间均衡采样分级候选库的精确区间查询裁剪

- [x] 跨 tier 候选库有序区间裁剪：不相交区间跳过、部分交叠仅精确探查交集、原全键相等语义、最早源身份及预算/完整回退保持。
- [x] 新增独立字典参考及10项直接相关 CPU 测试通过；整个 `tests.foundation_data` 68项通过，无失败/跳过；与 EC-282 原函数及原完整排序的差分工况结果相同。
- [ ] 目标 Windows/Python3.11/NumPy 与 FTZ、真实占用分布/区间交叠比例、查询和合并耗时、峰值 RSS、多 worker 吞吐、默认容量及 P5 统一待验；原有效待验不清除。

- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_range_pruning_and_overlap`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_tiered_union_exact_budget`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_exact_source_identity`
- `tests.foundation_data.TestSampling.test_cpu_multi_family_near_recovery_default_capacity`
- `python -m unittest -q tests.foundation_data`

## EC-284 · 大规模 CPU 偏斜占用网格的有界近候选优先准入

- [x] 密集及稀疏偏斜占用先判断原有界准入，成功不全扫描 XYZ 排序、不展开完整入选源 bank；不合条件或预算拒绝保持原完整排序和随机/源身份。
- [x] 新增2项真实功能回归；10项直接相关 CPU 功能测试全部通过。两种409999点默认容量人工扫描，408191条入选记录只保留8193个不同近候选，输出与原完整排序逐位一致；不同坐标过密完整回退已验证。
- [ ] 目标 Windows/CUDA 环境、真实偏斜占用与不同候选分布、回退成本、峰值 RSS、多 worker 吞吐及 P5 集中验证；保留此前全部有效待验。

- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_near_replay_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_skewed_occupancy_replay_rejection_preserves_full_fallback`
- `python -m unittest -v tests.foundation_data`

## EC-285 · 大规模 CPU 空间均衡采样的宽 int64 网格无损排序

- [x] 生产宽 int64 rank 无损三键排序；稳定源身份、原窄键、次正规及不可编码网格回退，原随机补点和近候选预算保持。
- [x] 新增2项专项并扩展原排序/紧凑入选/偏斜回退；最终10项直接 CPU 功能测试全部通过；800000点实际生产补点输出字节一致，短计时中位0.4792s/0.3241s。
- [ ] 目标 Windows/Python3.11/NumPy/FTZ、真实候选分布、峰值 RSS、多 worker 吞吐及 P5 集中验证；原有效待验保留。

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

## EC-286 · 大规模 CPU 空间均衡采样的等容量完整网格有界准入

- [x] 等容量密集与宽稀疏网格完整源序重放；无随机抽取/补点；原有限性、精确准入、稳定代表、源身份和预算拒绝保持。
- [x] 新增3项专项，10项直接相关 CPU 功能测试全部通过；两种400000点默认容量人工扫描前后输出字节一致，短计时中位0.1135s/0.0493s与0.1675s/0.1146s。
- [ ] 目标环境、真实等容量占用分布、候选/拒绝成本、峰值 RSS、多 worker 吞吐、完整 P5 集中待验；保留原有效待验。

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


## EC-287 · 大规模 CPU 空间均衡采样的欠容量精确补点按需排序

- [x] 密集及宽稀疏欠容量小缺口复用完整网格代表准入、按 L-1 精确随机补点序号映射、仅排序实际触及的完整网格，保持原源序、重复身份、局部 RNG 和回退。
- [x] 新增3项专项；最终完整采样类57项 CPU 测试通过，两个400000点默认容量人工场景输出逐字节一致。
- [ ] 目标 Windows/Python3.11/NumPy、FTZ/DAZ、真实欠容量/偏斜分布、补点排序与拒绝成本、峰值 RSS、多 worker 吞吐、完整 P5 集中待验。

- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_exact_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_fallback`
- `python -m unittest -q tests.foundation_data.TestSampling`

## EC-288 · 大规模 CPU 空间均衡采样的有界整数 rank 构建

- [x] 全局 int64 混合基数 rank 有界差值工作区；保留合法全范围、稳定排序及溢出回退。
- [x] 新增2项专项；完整采样类59项 CPU 功能测试通过；4000017条 rank 对照完全一致。
- [ ] 目标 Windows/Python3.11、真实扫描分布、峰值 RSS、多 worker 供数和 P5 集中待验。

- `tests.foundation_data.TestSampling.test_cpu_bounded_rank_build_global_box_and_int64_endpoints`
- `tests.foundation_data.TestSampling.test_cpu_bounded_rank_build_sampling_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`

## EC-289 · 大规模 CPU 空间均衡采样的有界无损排序键构建

- [x] 生产窄/宽无损排序键有界分块构建，原全局稳定顺序、次正规数整体拒绝、源身份及随机语义保持。
- [x] 新增2项专项，完整采样类61项 CPU 功能测试通过；2000017点窄/宽排序排列及600017点默认容量生产采样旧新字节完全一致。
- [ ] 目标 Windows/Python3.11/NumPy、FTZ/DAZ、真实大扫描与完整/紧凑排序成本、回退成本、峰值 RSS、多 worker 供数及 P5 集中待验。

- `tests.foundation_data.TestSampling.test_cpu_bounded_packed_order_complete_keys_and_stability`
- `tests.foundation_data.TestSampling.test_cpu_bounded_packed_order_late_subnormal_rejects_all_keys`
- `tests.foundation_data.TestSampling.test_cpu_packed_large_scan_default_policy`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`


## EC-290 · 大规模 CPU 稀疏占用网格的按需完整 run 边界定位

- [x] 稀疏精确占用计数及按入选序号定位完整 run；原等/欠容量、单点格、稳定身份、局部 RNG 和完整回退保持。
- [x] 新增2项专项；完整采样类63项 CPU 功能测试通过；2000017条整数 rank 原新选段完全一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、真实占用分布、重放成本、峰值 RSS、多 worker 供数和 P5 集中待验。保留所有此前有效待验。

- `tests.foundation_data.TestSampling.test_cpu_sparse_rank_run_selection_exact_ordinals`
- `tests.foundation_data.TestSampling.test_cpu_sparse_rank_run_selection_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`
- `python -m unittest -v tests.foundation_data`
- `python -m unittest -v test_core`

## EC-291 · 大规模 CPU 密集占用网格的有界序号定位与计数银行提前释放

- [x] 大跨度低输出比例密集占用格精确分块计数及按原序号定位；等/欠容量、全占用、小跨度/高容量原路、完整代表与随机补点契约保持。
- [x] 提前释放计数银行；新增2项专项，完整数据模块86项 CPU 通过；1048576格人工银行原新抽样完全一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、实际占用分布、回放/回退时间、峰值 RSS、多 worker 供数、全量整网及 P5 集中待验。保留所有此前有效待验。

## EC-292 · 大规模 CPU 空间采样完整排序回退的有界网格 run 定位

- [x] 完整稳定排序回退复用精确分块 run 定位，支持宽三轴整数键、跨块完整选段、单点格、等/欠容量和原补点 RNG。
- [x] 新增3项专项；最终89项数据模块 CPU 测试通过，实际宽盒及默认容量回退与旧路径位级一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、真实回退分布、峰值 RSS、供数、全量整网及 P5 集中待验。保留所有此前有效待验。

- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_exact_grid_keys`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_dense_rejection_and_fill`
- `python -m unittest -q tests.foundation_data`（本轮实测通过）
- `python -m unittest -v test_core`（未重跑，统一待验）

## EC-293 · 大规模 CPU 空间均衡采样的超宽整数网格无损稳定排序

- [x] 超宽不可编码网格的原三轴整数主键、无损物理坐标位键与全局稳定排序；次正规数全量回退、源身份及随机语义保持；避免重复 rank 检查。
- [x] 新增2项专项、扩展2项既有测试；采样类70项 CPU 功能测试通过，真实宽盒采样对原完整排序基线位级一致。
- [ ] 目标 Windows/Python3.11/NumPy、FTZ/DAZ、实际排序资源与回退成本、多 worker 供数、完整数据模块/整网及 P5 集中待验。保留全部既有待验。

- `tests.foundation_data.TestSampling.test_cpu_packed_unencodable_grid_exact_order`
- `tests.foundation_data.TestSampling.test_cpu_packed_unencodable_grid_late_subnormal_fallback`
- `tests.foundation_data.TestSampling.test_cpu_packed_sampling_preserves_actual_draws`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-294 · 大规模 CPU 超宽整数网格的按需完整入选 run 排序

- [x] 超宽不可编码网格按三轴原整数键发现占用格，完整低密度入选 run 的紧凑格序号与 XYZ 稳定排序；原距离精化、重复源身份、局部 RNG 与回退保持。
- [x] 新增2项实际功能测试，原宽盒完整排序专项保留；采样类72项 CPU 测试通过；350017点人工宽盒原新结果逐位一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用分布与回退成本、峰值RSS、多 worker 供数、全量整网及 P5 集中待验。保留全部既有待验。

- `tests.foundation_data.TestSampling.test_cpu_unencodable_selected_runs_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_full_sort_run_selection_wide_normalized_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-295 · 大规模 CPU 超宽整数网格高密度与等容量的完整 run 分块稳定排序

- [x] 高密度超容量及等容量宽整数网格复用完整整数 run；65536点物理工作块、原稳定源身份与距离精化；欠容量及超长 run 保留原完整回退。
- [x] 新增2项功能专项，相关4项及全部74项 CPU 采样回归通过；两个实际人工大扫描原新源索引一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用/回退分布、多 worker 峰值 RSS、供数、整网及 P5 集中待验。保留全部历史有效待验。

- `tests.foundation_data.TestSampling.test_cpu_unencodable_dense_complete_run_blocks_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_blocks_numeric_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selected_runs_actual_scan`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-296 · 大规模 CPU 超宽整数网格欠容量的完整 run 分块精确补点

- [x] 欠容量宽盒完整 run 物理分块，原 L-1 补点总体及局部随机、重复源身份、代表精度与最终稳定顺序保持；任一超长 run 先拒绝后走原回退。
- [x] 新增2项实际功能专项，直接相关4项及全部76项 CPU 采样回归通过；两个实际人工大扫描原新源索引、FP32 点位和 mask 完全一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用与资源分布、多 worker 供数、全量整网及 P5 集中待验。全部历史有效待验保留。

统一专项入口：

- `tests.foundation_data.TestSampling.test_cpu_unencodable_under_capacity_complete_run_fill_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_complete_run_fill_boundaries_and_rejection`
- `tests.foundation_data.TestSampling.test_cpu_unencodable_selection_rejection_and_compact_numeric_order`
- `tests.foundation_data.TestSampling.test_cpu_sparse_random_fill_exact_complement`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-297 · 大规模 CPU 可编码稀疏整数网格拒绝筛选后的完整 run 分块回退

- [x] 可编码稀疏整数网格高密度、等容量、欠容量近筛选不适用/拒绝复用原完整 run 排列，物理工作块不超过65536点；超长 run 保留原完整回退。
- [x] 新增2项功能专项、六个真实尺寸算例；最终78项CPU采样回归通过，原新源索引、FP32点位及mask一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、近筛选时排列寿命、真实占用/峰值 RSS/吞吐、多 worker 供数、整网及 P5 集中待验。

- `tests.foundation_data.TestSampling.test_cpu_sparse_complete_run_fallback_actual_scan`
- `tests.foundation_data.TestSampling.test_cpu_sparse_complete_run_fallback_overlong_and_under_rejection`
- `tests.foundation_data.TestSampling.test_cpu_packed_wide_rank_sampling_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_under_capacity_near_fill_default_capacity`
- `tests.foundation_data.TestSampling.test_cpu_exact_capacity_near_replay_default_capacity`
- `python -m unittest -q tests.foundation_data.TestSampling`（本轮实测通过）
- `python -m unittest -q tests.foundation_data`（统一待验）
- `python -m unittest -v test_core`（统一待验）

## EC-298 · 大规模 CPU 密集占用网格拒绝筛选后的完整 run 分块回退

- [x] 密集占用高密度超容量、等容量和欠容量在近筛选不适用/拒绝后按既定 rank 和长度延迟定位完整 run，物理工作块至多65536点；成功近候选优先，超长 run 原完整回退。
- [x] 新增2项功能专项，最终80项 CPU 采样回归全部通过；五组实际默认容量扫描原新 indices、FP32 points、mask 一致。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实占用与回退、峰值 RSS、多 worker 吞吐、整网及 P5 集中待验。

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

- [x] 密集/稀疏/宽网格无补点超长完整 run 在近筛选不适用或拒绝后流式求全局 FP32 最小值、近候选共同指数及原两字距离键；近候选按块稳定去重并跨块比较 XYZ/源身份。短 run、成功近候选优先及正补点超长 run 拒绝保持。
- [x] 新增2项生产功能测试；四组实际规模人工扫描原新 indices、FP32 points、mask 哈希一致，整扫描物理排序1→0；最终82项 CPU 采样回归全部通过。
- [ ] 目标 Windows/Python3.11/PyTorch/NumPy、FTZ/DAZ、真实超长 run 分布、重复精化、整数排列寿命、峰值 RSS、多 worker 供数及整网/P5 集中待验。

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

- [x] 密集、稀疏及宽网格欠容量完整 run 回退可处理超长格；原补点总体、代表源、位级点位、随机语义与稳定输出保持。未触及格有界归约，触及格局部完整排序；存储次正规走原数值语义。
- [x] 新增2项真实功能专项，扩展既有专项；7项直接相关测试及84项完整 CPU 采样回归通过。
- [ ] 目标 Windows/CUDA、真实扫描资源、多 worker 供数、整网及 P5 集中待验，保留全部历史有效待验。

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


## EC-301 · 结果文件单文件原子发布

- [x] JSON、实体 PLY、输入 XYZ PLY 统一在同目录唯一临时文件写入；完成 flush/fsync 后以无覆盖方式发布。
- [x] 几何范围错误及写入中异常不在最终文件名留下残缺文件；晚发目标冲突保留对方内容；临时名冲突不删除既有文件。
- [x] `tests.inference_exports` 11项、`tests.geometry_metrics` 57项、`tests.training_cli` 6项直接相关测试执行；TensorBoard 真实事件读回因依赖缺失跳过。
- [ ] Windows rename/no-replace、POSIX 特殊文件系统 hard-link 支持、第三方 PLY 软件及多文件事务边界待统一目标环境验证。

## EC-302 · 训练权重首次原子发布与既有模型保全

- [x] 首次 last/best 完整写入后无覆盖原子发布；晚发竞争文件保全，冲突不登记所有权或保存成功。
- [x] `tests.checkpoint_files` 8项通过，包含实际竞争权重、首次发布、后续替换失败/成功、真实训练与严格加载。
- [ ] Windows no-replace、特殊文件系统、真实并发压力、POSIX 别名清理异常、整网及 P5 集中待验。

## EC-303 · 独立评价共享结果目录的来源一致性保护

- [x] 复现真实两次 JSON 评价交错发布造成不同参考来源的 metrics.json/reference.ply；两种独立评价共享独占标记、取得后重新预检，保全既有文件。
- [x] 两 JSON 评价、JSON/checkpoint 双向竞争、真实 PLY 字节、错误/取消释放与重试、晚发已有指标、孤立参考拒绝的 CPU 功能测试通过；相关80项通过。
- [ ] Windows、特殊文件系统、强制进程终止遗留标记、实际并发压力和清理异常分支待验；完整待验见 DEFERRED_VALIDATION.md。

## EC-304 · 训练 run 目录独占归属与 best/last 来源一致性

- [x] 真实两次训练复现不同 run_id 的 best.pt/last.pt 共存；writer 在计算前独占认领新目录，永久记录 run_id、认领后再查空目录、异常清理自有未成功认领记录。
- [x] 竞争构造及直接回调/CLI 共用归属、晚发外部文件保全、认领 fsync 异常与取消、真实 best/last 同 run、CLI 日志、已有 checkpoint 原子发布与更新均完成直接相关回归：18项，17通过、1项缺 TensorBoard 跳过。
- [ ] Windows 独占创建/特殊文件系统、多进程压力、清理失败、整网及 P5 集中待验；不删除任何历史有效待验。

## EC-305 · 独立推理结果命名空间独占与重复生成阻断

- [x] 复现两次真实推理均完成解码后才竞争文件；在权重读取前独占完整推理结果名、二次预检、导出最后释放；保留独立评价原协议。
- [x] API/CLI 竞争提前拒绝、真实 ADD/EOS、JSON/PLY 回读、晚发结果、异常/取消、旧标记和部分文件保全；直接相关23项通过。
- [ ] Windows、特殊文件系统、实际多进程竞争、标记清理失败、整网与 P5 统一待验；保留全部历史有效待验。


## EC-306 · 大型预测 JSON 流式原子写入

- [x] `write_json_result()` 直接使用 `json.dump()` 向 EC-301 私有同目录临时文件流写入；保持 UTF-8、ensure_ascii=False、allow_nan=False、indent=2、字段顺序和末尾换行。
- [x] 中途序列化遇到 NaN 时不发布正式文件，且清理本次临时文件；旧格式与新格式逐字节一致，禁止整文档 `JSONEncoder.encode` 路径。
- [x] `tests.inference_exports.TestPLYGeometry` 9项通过；`tests.inference_exports tests.geometry_metrics tests.checkpoint_files` 合计87项通过。
- [ ] 目标 Windows/Python3.11、真实超长生成输出、真实进程峰值 RSS/耗时、磁盘满/权限及第三方 JSON 消费端待统一验证；本轮只降低序列化文本副本，不消除预测文档/patches 列表的 O(N) 内存。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_json_result_streams_without_full_encode_and_preserves_bytes`
- `tests.inference_exports.TestPLYGeometry.test_json_stream_failure_cleans_partial_temporary_file`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files`（本轮87项通过）

## EC-307 · 大型预测板件记录有界分批 JSON 原子导出

- [x] 生产推理直接流式生成 Schema-1 记录；最多128条编码批次，严格 JSON、原字节布局、ADD 顺序、所有终止状态、空输出与原子发布保持。
- [x] 新增3项真实导出功能专项，增强既有竞争推理真实 ADD 回读；19项推理/导出测试全部通过；20,000条合成记录逐字节一致及额外 Python 分配峰值降低98.59%。
- [ ] 目标环境、真实超长输出、整流程资源及 P5 集中待验；不消除完整数值参数银行/生成快照内存，不删除历史有效待验。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_prediction_writer_preserves_schema_bytes_and_order`
- `tests.inference_exports.TestPLYGeometry.test_prediction_writer_consumes_bounded_batches`
- `tests.inference_exports.TestPLYGeometry.test_prediction_writer_validation_and_atomic_failure`
- `tests.inference_exports.TestRealInference.test_competing_inferences_rejected_before_model_load`
- `python -m unittest -q tests.inference_exports`（本轮19项通过）

## EC-308 · 独立推理板件快照有界转换与共享批次导出

- [x] 推理直接传递 CPU FP32 `Plate` 快照；最多4096板件转为临时 FP64 参数块，同一块复用于 Schema-1 JSON、实体 PLY 和可选中面 PLY，不构造全量参数银行，不重复转换两种网格。
- [x] 保持 JSON/PLY 输出字节、字段/ADD 顺序、坐标精度、面拓扑与颜色；空输出、非有限/非法几何、写入失败清理、晚发文件名冲突保全及 `run.json` 最后发布均有专项回归。
- [x] 20,000板件合成对比：JSON、实体 PLY、中面 PLY 与旧参数银行路径逐字节一致；tracemalloc 导出阶段 Python 峰值分配降低77.59%。该数据不是 RSS 或目标设备性能。
- [x] `tests.inference_exports tests.geometry_metrics tests.checkpoint_files` 共96项通过，0失败/错误/跳过；推理/导出专项25项通过。
- [ ] Windows/Python3.11、CUDA/BF16、真实超长生成端到端 RSS/耗时、磁盘满/权限、特殊文件系统、第三方 JSON/PLY 消费端及 P5 统一待验；不将本轮 CPU 微测视为目标验收。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_combined_inference_exports_reuse_chunks_and_match_legacy_bytes`
- `tests.inference_exports.TestPLYGeometry.test_combined_inference_export_failure_and_late_conflict`
- `tests.inference_exports.TestRealInference.test_inference_exports_cpu_snapshots_without_full_parameter_bank`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files`（本轮96项通过）


## EC-309 · 固定评价 FP64 参数银行直接构建与评分前快照释放

- [x] 正式评价四字段 FP64 参数银行一次分配、按 ADD 顺序直接写入；保留精确提升、空序列、独立存储、形状验证和逐板取消检查。
- [x] 评分前释放评价器持有的 CPU 生成快照；真实 ADD/EOS 与实际评分生命周期专项通过，非 EOS、取消及诊断规则保持。
- [x] 20,000板件合成转换原新字段逐字节一致，转换阶段 tracemalloc 峰值降低85.47%；103项测试，102通过、1项目标 CUDA BF16 跳过，0失败/错误，45.198s，退出码0。
- [ ] 目标 Windows/Python3.11/CUDA BF16、真实长序列评价 RSS/耗时、整网及 P5 统一待验；完整 FP64 银行仍 O(N)，保留全部历史有效待验。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_snapshot_promotion_direct_bank_preserves_stored_bits`
- `tests.geometry_metrics.TestSurfaceMetrics.test_snapshot_promotion_cancellation_and_invalid_late_plate`
- `tests.fixed_evaluation.TestFixedEvaluation.test_real_eos_snapshots_released_before_scoring`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation tests.inference_exports`


## EC-310 · Schema-1 几何 JSON 参数银行直接构建与生产消费路径精简

- [x] `read_geometry_json()` 按已解析的 patches 数量一次分配四个最终 CPU FP64 数组，逐板严格验证后直接写入对应行，不再构建四份全量 Python 数值列表。新增显式 `retain_patches=False` 供训练 Dataset、固定评价 Dataset 和独立 JSON 评价使用：严格解析并验证全部记录，处理完一块释放其私有 JSON 对象，保留全部非 patches 顶层元数据；默认 API 仍返回原完整 document。保留原 FP64 存储位模式、ADD/参考顺序、patch_id 唯一性、字段/尺寸/重复键/非法数字拒绝和错误定位；训练 FP32 转换、实际 EOS、几何评分和可选参考 PLY 不变。未修改网络、正式配置、数据契约、依赖或板数上限。
- [x] 49项直接相关 CPU 功能测试执行，48通过、1项 CUDA BF16 目标环境跳过，0失败/错误，25.911s，退出码0。新增4项专项通过，覆盖存储位模式（负零、次正规、极宽有限值）、默认完整文档兼容、非 patches 元数据、空预测、晚发非法记录与重复 ID/键/数字的严格拒绝、实际训练/固定评价 Dataset 目标一致，以及独立评价指标/参考 PLY 字节一致。
- [x] 20,000板件、8,575,924字节合成预测 JSON：四字段输出 SHA256 逐项相同；tracemalloc 读取峰值41,833,021→31,300,724字节（降低25.18%），返回时跟踪存量25,128,369→2,416,152字节（降低90.38%）；新默认完整 document 路径峰值同为31,300,724字节、返回时25,123,697字节。旧/新完整/新精简的单次跟踪耗时2.017/1.874/1.735秒。该测量是预加载依赖后的合成文件读取 Python 分配，不是 RSS、真实 worker 吞吐或实际模型学习收益。
- [ ] 标准库 JSON 仍一次读取、解析完整文档；解码峰值、patch_id 去重集合与最终参数银行仍随板数增长，未实现流式解析或恒定总内存。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_json_direct_arrays_and_compact_document`
- `tests.foundation_data.TestStrictData.test_compact_geometry_json_rejects_late_invalid_records`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-311 · Schema-1 几何 JSON 有界流式解码与分块参数构建

- [x] 生产精简读取不再整文档解码，标准库逐值解码、65536字符读取块、512板件数值工作块，完整验证后返回精确形状 FP64 参数银行，默认完整文档接口保持。
- [x] 52项直接相关功能回归，51通过、1项目标 CUDA BF16 跳过，0失败/错误，31.282s，退出码0。新增3项专项通过：逐字符读取、任意顶层字段顺序、跨块引号/反斜杠/Unicode/数字、跨数值块、超读取块单值、晚发非法 UTF-8/重复键/非法数字/容器/尾部拒绝；既有完整文档与精简文档位级一致、真实 Dataset/固定评价及独立 JSON 评价/参考 PLY 测试通过。独立 TestStrictData 14项通过（1.451s）。环境无 CUDA；非项目 spreadsheet runtime startup 警告未影响测试退出。
- [x] 20,000板件、8,916,399字节合成预测 JSON，EC-310 与 EC-311 的四字段 SHA256 逐项相同、非 patches 元数据相同。tracemalloc 读取峰值40,630,724→5,731,408字节（降低85.89%），返回时跟踪存量2,416,433→2,412,771字节；单次跟踪耗时2.079→1.6002秒，未跟踪单次耗时0.2752→0.2876秒。只统计合成文件读取阶段的 Python 跟踪分配，不是进程 RSS 或真实吞吐，不宣称速度提升。
- [ ] 最终 FP64 参数银行、暂存数值块、patch_id 去重集合随板数增长；单个极大板件或非 patches 元数据值仍需完整解码和保留相应值，异常未闭合容器可能扫描至 EOF。普通精简路径不再物化完整板件文档；不保证总内存恒定。多重错误的首次报告顺序可因逐板校验而改变，仍拒绝非法输入，不返回部分结果。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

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

## EC-312 · 独立推理完整 XYZ 私有暂存与全扫描早释放

- [x] 生产实现：输入 XYZ 私有完整 PLY 准备/最终无覆盖发布分离，最多4096顶点分块有限性验证及写出；不保留 writer 的来源数组，采样后释放全扫描，点数记录、已有生成/预测输出语义和原字节格式保持。
- [x] 可用环境的纯 NumPy/标准库源码节点隔离测试5项通过；200万点输出 SHA256 相同，写入额外跟踪分配峰值6,001,191→204,991字节（96.58%下降），不是 RSS 或真实推理性能。改动源码/测试语法编译通过。
- [x] EC-312 当时无 torch；EC-313 实际 CPU 执行完整 `tests.inference_exports` 通过，包含真实推理、底层存储释放、ADD/EOS、准备失败和发布冲突回归。
- [ ] 其余全部共享导出/权重/评价/生成测试及目标设备回归仍集中待验；不以本次局部通过代替全量验收。
- [ ] 目标 Windows/Python3.11/CUDA BF16、真实大扫描采样后生命周期、完整 PLY 暂存期间磁盘压力/失败、特殊文件系统、强制取消与残留文件处置、真实 RSS/端到端用时、完整 test_core/第三方 PLY/P5 集中待验。

专项入口：

- `tests.inference_exports.TestPLYGeometry.test_staged_xyz_preserves_bytes_and_releases_source`
- `tests.inference_exports.TestPLYGeometry.test_staged_xyz_failure_or_abandonment_has_no_partial_publication`
- `tests.inference_exports.TestRealInference.test_inference_releases_full_scan_before_real_generation`
- `tests.inference_exports.TestRealInference.test_input_stage_failure_precedes_generation_and_late_conflict_is_exclusive`
- `tests.inference_exports.TestRealInference.test_failure_exit_codes_and_preparation_diagnostics`
- `tests.inference_exports.TestRealInference.test_inference_reservation_failure_and_group_export_retry`
- `tests.inference_exports.TestPLYGeometry.test_atomic_result_publication_failure_and_late_conflict`
- `python -m unittest -q tests.inference_exports tests.geometry_metrics tests.checkpoint_files tests.generation`（统一待验）


## EC-313 · 几何 JSON 板件 ID 精确区间去重

- [x] 生产实现：完整/精简几何 JSON 读取共用连续 ID 闭区间和精确稀疏集合，保持全部 ID 合法性与重复检查，不改参数、元数据及顺序。
- [x] 本轮真实 CPU 相关 67 项全部通过，包括两项新增专项及上一轮的真实推理测试；50,000 板件完整精简读取结果与基线四字段 SHA256 和非 patches 元数据一致。
- [x] 独立连续 ID 测量峰值 35,230,058→248 字节；整次精简读取跟踪峰值基本不变，未将局部结果外推为 RSS 或端到端加速。
- [ ] 真实长序列（连续、乱序与稀疏 ID 混合）RSS、用时、真实数据库/预测文件以及目标 Windows/CUDA、完整 test_core 和 P5 统一待验。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_patch_id_tracker_preserves_exact_set_semantics`
- `tests.foundation_data.TestStrictData.test_geometry_json_patch_ids_sparse_bridged_and_optional`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.inference_exports`（本轮真实 CPU 已通过；目标环境统一复验）


## EC-314 · 几何 JSON 跨读取块的完整数字判定

- [x] 复现原生产精简读取对两个合法有限科学计数数字的跨块误拒绝；修复后与完整读取一致。
- [x] 原有限数值、整数位数限制、严格语法、重复键/非标准常量拒绝保持；新增3项专项通过，训练/固定评价实际 Dataset 的 FP32/FP64 参数一致。
- [x] 直接相关真实 CPU 回归57项，56通过、1环境跳过、0失败/错误，25.155s，退出码0。
- [ ] 目标 Windows/Python3.11、CUDA BF16、完整 test_core、真实数据库/长序列资源、P5 与历史有效待验保持。

专项入口：

- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_complete_numeric_token_before_range_check`
- `tests.foundation_data.TestStrictData.test_compact_geometry_stream_numeric_retry_still_rejects_invalid_values`
- `tests.foundation_data.TestSnapshot.test_datasets_accept_complete_cross_block_scientific_number`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`

## EC-315 · 训练参考几何 FP32 分块直建

- [x] 训练真实生产入口改为复用单个 FP64 暂存块、精确转换并累计 FP32 目标块；原始 FP64 评价及严格 JSON 契约保持。
- [x] 50,000板件实际原新四字段 SHA256 一致，合成读取+转换跟踪峰值降低49.70%；不外推为真实进程 RSS 或训练吞吐。
- [x] 两项新增与三项既有专项全部通过；直接相关67项真实 CPU 回归65通过、2环境跳过、0失败/错误，50.332s。
- [ ] 训练最终 FP32 银行及拼接前 FP32 分块仍随板数增长；单个大 JSON 值、稀疏 ID、非 patches 元数据仍有原内存成本。仅消除训练完整 FP64 银行与其拼接开销，不宣称总内存固定或真实长序列训练无 OOM。固定/独立评价保持完整 FP64 参数银行。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、实际多 worker RSS/供数、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 及 P5 统一待验；全部历史有效待验保留。

专项入口：

- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `tests.foundation_data.TestSnapshot.test_training_scan_cache_reuses_only_fixed_scan`
- `tests.foundation_data.TestSnapshot.test_datasets_accept_complete_cross_block_scientific_number`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation tests.full_workflow tests.training_cli`
- `python -m unittest -v test_core`（统一待验）


## EC-316 · 几何 JSON 参数银行逐字段组装与晚发校验

- [x] 生产精简参考/预测读取在完整外层 JSON 校验成功后组装最终参数银行，逐字段精确分配和释放源块；训练 FP32 和评价 FP64 保持。
- [x] 新增两项实际生产读取专项通过，严格数据模块22项通过；直接相关真实 CPU 回归69项（67通过、2环境跳过）。
- [x] 50,000板件原新四字段 SHA256 逐项一致；合成训练/评价读取跟踪峰值分别下降20.27%/20.16%，不外推为 RSS 或速度收益。
- [ ] 最终参数及源块仍随板数增长；合并某一字段时该字段的新旧数组短暂共存，最大字段 rotation 为每板9个标量，另有最后未满块、解码缓冲、稀疏 ID 和非 patches 元数据开销。新路径将源块持有到完整外层校验结束；对于很大的尾部元数据，内存改善幅度可能与合成普通文件不同。未宣称总内存固定、读取加速或无 OOM。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker RSS/供数、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-315 全部有效待验。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_bank_finalizes_one_field_at_a_time`
- `tests.foundation_data.TestStrictData.test_geometry_bank_assembly_waits_for_complete_document`
- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation tests.full_workflow tests.training_cli`
- `python -m unittest -v test_core（统一待验）`


## EC-317 · 训练参考 FP32 分块验证与无效银行早释放

- [x] 训练 FP32 实际转换分块验证、无效银行早释放、非有限优先及严格完整原文校验；正常银行精确组装，评价 FP64 保持。
- [x] 两项新增专项及严格数据模块24项通过；直接相关真实 CPU 功能回归63项，62通过、1环境跳过。
- [x] 50,000板件合成实测两类首块失败的组装次数1→0，跟踪峰值均下降约93.17%；合法四字段哈希不变。
- [ ] 仅限制无效 FP32 银行在首次发现失败后的数值存储；失败前已经积累的有效块仍产生相应峰值，合法训练仍需完整 FP32 银行及 EC-316 逐字段组装开销。严格 JSON 仍需读至结束，稀疏 ID、单个大 JSON 值、非 patches 元数据和其他阶段资源不变，不保证固定总内存、真实 RSS 改善或提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-316 全部有效待验。

专项入口：

- `tests.foundation_data.TestStrictData.test_training_geometry_discards_failed_banks_without_early_rejection`
- `tests.foundation_data.TestStrictData.test_training_geometry_failed_conversion_preserves_late_validation`
- `tests.foundation_data.TestStrictData.test_training_geometry_block_promotion_preserves_stored_bits`
- `tests.foundation_data.TestStrictData.test_training_geometry_rejects_late_invalid_records_and_fp32_conversion`
- `tests.foundation_data.TestSnapshot.test_datasets_consume_compact_geometry_without_changing_targets`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-318 · 几何 JSON 多区间精确 ID 去重

- [x] 生产完整/精简/训练读取共用多区间精确去重，附加区间预算外保留精确集合，ID/板件顺序及 FP64/FP32 数值保持。
- [x] 两项新增专项及直接相关实际 CPU 回归65项（64通过、1环境跳过、0失败/错误）。
- [x] 合成101,000个 ID 的去重器额外稀疏记录50,000→0，跟踪峰值3,697,640→496字节；带跟踪耗时增加，不外推 RSS 或吞吐。
- [ ] 附加区间预算为内部实现策略，不是输入限制；大量完全碎片化的 ID 或超出16段预算的非相邻记录仍可能需要线性稀疏存储，稀疏集合部分吸收后可能保留历史容量，直至全部吸收才释放；区间检查和合并有额外 CPU 开销。未改变完整参数银行、JSON 解码、尾部元数据或其他阶段的内存开销，不保证固定总内存、实际 RSS 下降或速度提升。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-317 全部有效待验。

专项入口：

- `tests.foundation_data.TestStrictData.test_geometry_patch_ids_disjoint_runs_and_bounded_fallback`
- `tests.foundation_data.TestStrictData.test_geometry_json_disjoint_runs_keep_order_and_duplicate_rejection`
- `python -m unittest -q tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.geometry_metrics.TestIndependentGeometryCLI tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-319 · 独立 JSON 非 EOS 预测的严格计数与无用参数银行释放

- [x] 独立非 EOS 预测严格逐板校验计数；termination 前置单行暂存、后置释放银行，原参考计算、实际终止及输出不变。
- [x] 新增两项专项通过；首轮67项中65通过、1 CUDA跳过、1参考样例错误，修正测试样例后独立评价11项全部通过；未重跑其余模块或全量 test_core。
- [x] 合成50,000板原新实际读取参数银行6,000,000→0字节，跟踪峰值9,675,417→271,528字节，非 patches 元数据和板数相同。
- [ ] 仅独立 JSON 非 EOS 预测数值存储受益；termination 后置时仍需在读到该字段之前积累原 FP64 块，但不再最终组装并在参考读取前释放。ID 精确去重、单个大 JSON 值、非 patches 元数据、完整严格解析和参考 FP64/直径成本仍存在，不保证固定总内存、真实 RSS 下降或速度提升。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、实际多 worker 供数/RSS、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 与 P5 统一待验；保留 EC-01 至 EC-318 全部有效待验。

专项入口：

- `tests.geometry_metrics.TestIndependentGeometryCLI.test_failed_prediction_discards_only_validated_geometry_bank`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_failed_prediction_still_validates_all_records_and_reference`
- `tests.geometry_metrics.TestIndependentGeometryCLI.test_json_evaluation_uses_compact_documents_and_original_metadata`
- `python -m unittest -v tests.geometry_metrics.TestIndependentGeometryCLI tests.foundation_data.TestStrictData tests.foundation_data.TestSnapshot tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-320 · 参考中面角点直径的多级保守块剪枝

- [x] 共享生产参考直径多级保守块剪枝，保留原浮点64窄相位、真实距离与容差、失败与取消契约。
- [x] 两项新增生产功能专项通过；完整几何评价 CPU 模块67项全部通过，4.904s，退出0。
- [x] 合成4096板、非默认 corners=16：上界元素比较524,800→522，原新直径完全一致，真实窄相位角点对均为256；非实际端到端性能证明。
- [ ] 16叉为内部实现选择，不是板件数量限制。多级区间仍按原排序轴与独立中心/偏移极值构造，稠密重叠、极宽区间或重复极值可能导致多数节点展开，最坏仍为平方级块对搜索，并增加层级构建、递归与取消轮询成本。上界行最多16个节点；所有层级区间总存储为细块数线性级，原角点、排序及实际窄相位工作区不变；不消除全部角点存储，也不宣称固定总内存、任意数据提速或修复此前的极端浮点几何边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长参考及默认 corners=512 的 RSS/耗时、完整 test_core、固定评价/训练链路、真实数据库学习、TensorBoard/第三方 PLY 与 P5 继续集中待验；保留 EC-01 至 EC-319 全部有效待验。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_hierarchy_prunes_broad_phase`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_hierarchy_uncertain_ranges_and_cancel`
- `python -m unittest -v tests.geometry_metrics`
- `python -m unittest -v tests.fixed_evaluation test_core`（目标环境统一待验；本轮未运行）


## EC-321 · 参考中面直径的分块角点索引与工作区及时释放

- [x] 大参考稳定角点索引、原 FP64 精确公式、按块构造及及时释放，保留原多级剪枝与错误/取消行为。
- [x] 三项新增专项通过；完整几何评价 CPU 模块70项全部通过，6.718s，退出0。
- [x] 合成50,000板、默认 corners=512 原新直径一致，跟踪峰值下降59.87%；不宣称端到端提速。
- [ ] 4096板暂存粒度、4块缓存及至少9个细块的准入是内部资源策略，不是板件数上限。仍需完整 FP64 参考参数、单轴全角点键及稳定排序索引（排序期间共存）、线性级多级区间和原精确距离块工作区；角点块可能因缓存淘汰重建，排序及两遍偏移计算增加 CPU 成本。重叠或极宽区间下最坏搜索仍为平方级；小参考及很大的自定义 corners 分块使用原全角点路径。不保证固定总内存、RSS 下降、任意数据提速或修复原角点公式其他极端边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长参考及默认/非默认分块的 RSS/耗时、完整 test_core、固定评价/训练链路、真实数据库学习、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-320 全部有效待验。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_order_and_corner_identity`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_large_workspace_and_release`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_streamed_late_validation_and_cancel`
- `python -m unittest -q tests.geometry_metrics`
- `python -m unittest -v tests.fixed_evaluation test_core`（统一待验）


## EC-322 · 中面最近距离的大目标变换分块缓存与源板工作区释放

- [x] 大目标全部变换原序验证、连续 FP64 下界、独立种子与有限候选变换缓存；源板积分后释放搜索器，原精确距离、评分及取消不变。
- [x] 三项新增真实专项通过；直接相关89项，88通过、1 CUDA BF16条件跳过，0失败/错误，15.506s，退出0。
- [x] 合成50,000目标单源搜索测量，原新256点距离一致，tracemalloc峰值降低95.20%；不是端到端资源或性能证明。
- [ ] 4096目标、超过8个板块的准入及4块缓存为内部资源策略，不是生成或评价板数上限。目标参数及每目标一个 FP64 下界仍需线性空间；单源初始全目标变换仍全部执行。重叠、极宽、旋转或其他粗筛低选择性几何可能重建大量块，多点块查询下缓存淘汰可反复重算；缓存上限不包括独立种子、正在构建的块、候选压缩及原窄相位工作区。小目标和少块大分块使用 eager 路径；不保证固定总内存、RSS 改善或所有数据提速。未重跑完整 test_core、真实长模型/数据库、Windows/Python3.11/PyTorch2.10.0 cu128/CUDA BF16、TensorBoard/第三方 PLY 或 P5；保留 EC-01 至 EC-321 全部有效待验。

专项入口：

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_large_target_bank_and_release`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_rebuild_preserves_exact_point_minimum`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_streamed_late_validation_and_cooperative_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-323 · 材料 IoU 首覆盖积分的有界候选缓存与源板工作区释放

- [x] 材料首覆盖惰性访问、精确空范围复用、非空变换有界复用与及时释放，原随机积分及覆盖判定保持。
- [x] 新增三项实际专项通过；相关92项，91通过、1 CUDA BF16跳过、0失败/错误，11.899s，退出0。
- [x] 合成12,001目标单源两次查询原新结果一致，非空/全分离场景跟踪峰值分别下降57.17%/35.54%；非端到端性能证明。
- [ ] 1MiB/64块是内部复用准入策略，限制的是保留非空变换的逻辑数组字节及条目，而非实际峰值内存；源/目标参数银行、精确空范围集合（随已访问空切片数增长）、当前构建/候选压缩/点板残差工作区及其他评价资源均另计。超预算非空块在后续点块中重复变换，密集重叠或大自定义分块时可能增加 CPU 耗时，最坏搜索复杂度不变；不改变未到达范围的惰性校验，不承诺固定总内存、真实 RSS 降低或任意数据提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、真实材料积分 RSS/耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-322 全部有效待验。

专项入口：

- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_bounds_physical_blocks_and_reuses_empty_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_exact_range_keys_and_lazy_errors`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_cache_integral_preserves_order_rng_and_source_lifetime`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-324 · 材料 IoU 首覆盖积分的三维局部点组保守剪枝

- [x] 材料点组实际三轴保守筛选、补偿尾项、严格分离与范围不确定精确回退；原首覆盖、PCG64 和原样本顺序保持。
- [x] 新增3项实际专项通过；相关95项，94通过、1 CUDA BF16跳过、0失败/错误，11.802s，退出0。
- [x] 合成1024点×128目标实际精确判定对数下降92.77%，未覆盖点原序字节一致；非端到端资源或性能证明。
- [ ] 64点、至少16个目标、至少16,384点板对及较小目标尺寸占比判据均为内部工作选择策略，不是模型板数或积分点上限。点组排序和索引、保守区间工作区、候选压缩、原源/目标变换及缓存另计；密集或低选择性几何可能保留大部分候选并增加排序和筛选成本，小块/非适用范围使用原 dense 路径；最坏复杂度不变。不承诺固定总内存、实际 RSS 降低或任意数据提速。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、材料 IoU 实际 RSS/耗时、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-323 全部有效待验。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_reduce_pairs_without_changing_membership`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_keep_tails_contact_and_uncertain_ranges`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_integral_keeps_first_cover_and_rng`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-325 · 主中面最近距离的自适应二维局部点组

- [x] 正式主中面最近距离分组整改；保留原保守区间、FP64 窄相位、原索引及积分指标。
- [x] 新增2项真实专项通过；直接相关97项，96通过、1项设备跳过、0失败/错误。
- [x] 默认合成网格实际最近距离逐位相同，精确点板对下降32.74%；不等于端到端性能验证。
- [ ] 32点、至少32个候选、至少8192点板对和相对尺寸等均为沿用的内部工作选择策略；新次轴跨度判据及叶组预算是内部空间分组策略，不是生成板数或积分网格上限。稀疏、非均匀、细长或高度重叠几何的选择性因数据而异，递归稳定排序及索引有额外开销，最坏搜索复杂度不变；旧范围不确定及非适用 dense 路径保持，不承诺任意模型提速、固定内存或实际 RSS 降低。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际中面评价耗时/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-324 全部有效待验。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_planar_tiles_reduce_strip_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_planar_tiles_partition_tails_and_narrow_regions`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-326 · 主中面最近距离的多轴保守投影下界

- [x] 已认证局部点组的两轴/三轴保守投影筛选，原实际距离、点组、异常回退及积分保持。
- [x] 新增2项专项通过；99项相关测试，98通过、1设备跳过、0失败/错误。
- [x] 合成默认网格逐点 FP64 最短距离位模式一致，实际精确对数下降93.89%；非实际端到端性能。
- [ ] 新投影仅用于已准入并通过原有限范围检查的局部点组；固定二进制权重是内部保守筛选策略，不是距离近似或几何容差。仅在至少两个轴具有足够共同分离时可能改进下界，单轴主导、次正规、低选择性及 dense 场景可能无收益，额外向量运算存在成本，最坏复杂度不变。浮点裕量依赖目标平台正常 binary64 舍入及原 hypot 实现的常规精度；目标 Windows/NumPy 仍须验证。未承诺普遍提速、实际 RSS 下降或修复此前全部数值边界。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、实际评价时间/RSS、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-325 全部有效待验。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_prunes_exact_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_keeps_bounds_and_range_fallback`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-327 · 主中面最近距离的整板多轴保守候选下界

- [x] 整板多轴保守候选拒绝下界，原单轴种子与逐目标有限上界认证、原精确距离及不确定回退保持。
- [x] 新增2项真实专项与既有局部投影专项通过；直接相关101项，100通过、1设备跳过、0失败/错误。
- [x] 合成同尺寸125目标实际精确点板对32,000→256，256个最短距离逐位一致；非端到端性能验证。
- [ ] 整板投影必须具有足够的多轴共同分离且通过逐目标有限上界认证才可能改善原筛选。重叠、单轴主导、极小尺度或范围不确定时可能无收益，附加向量工作有成本；保守未截断坐标范数上界可能拒绝某些本可安全加强的候选；最坏复杂度不变。保守权重和有限性认证不是距离近似、几何容差、积分网格或板数限制。目标平台正常 binary64 舍入及 hypot 精度、Windows/NumPy、真实板数分布的端到端评价时间和 RSS 仍须验证，不承诺普遍提速或实际 RSS 降低。目标 Windows/Python3.11/PyTorch2.10.0 cu128、CUDA BF16、真实长模型/数据库、完整 test_core、TensorBoard/第三方 PLY 与 P5 集中待验；保留 EC-01 至 EC-326 全部有效待验。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_prunes_same_size_targets`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_whole_source_projection_preserves_seed_and_range_errors`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_diagonal_projection_prunes_exact_pairs`（保留局部投影独立覆盖）
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-328 · 主中面最近距离的实际查询点块保守剪枝

- [x] 原 dense 回退实际点块保守筛选、严格拒绝及补偿字同步压缩；未认证时保留原完整计算。
- [x] 真实 CPU 专项：同尺寸边缘分离、逐位最近距离、部分压缩与混合旋转补偿、相等保留、有限不确定/真溢出、取消与共享评价；3项通过。
- [x] 直接相关103项，102通过、1设备跳过、0失败/错误（12.923s）。
- [ ] 目标环境、真实模型及性能、完整 test_core 与 P5 集中待验；详细边界见 DEFERRED_VALIDATION.md。

## EC-329 · 材料 IoU 实际查询点块的三维保守候选剪枝

- [x] 原材料 IoU 大块 dense 回退实际三维采样点保守筛选；同步保留原五组数组及不确定行、严格接触、异常和首覆盖。
- [x] 新增3项真实 CPU 专项通过；直接相关106项、105通过、1设备跳过、0失败/错误。
- [x] 合成默认块精确点板对131,072→3,072，334个未覆盖点原序及位模式一致；不代表端到端速度。
- [ ] 目标环境、真实模型及资源、完整 test_core 与 P5 集中待验；详细边界见 DEFERRED_VALIDATION.md。

## EC-330 · 材料 IoU 三维点组树的保守候选继承

- [x] 原材料 IoU 小目标三维分组父组候选筛选、共享紧凑银行与安全空子树返回已实施；原精确成员关系与首覆盖保留。
- [x] 新增2项专项及原积分专项全部通过；直接相关108项，107通过、1设备跳过、0失败/错误。
- [x] 合成生产对照区间累计筛选目标行2048→1292，1008个未覆盖点原序、位模式一致；非端到端速度结论。
- [ ] 目标环境、真实模型资源、完整 test_core 与 P5 集中待验；具体适用边界见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_candidate_tree_inherits_compact_target_banks`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_candidate_tree_empty_contact_and_uncertain_subtrees`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_point_tiles_integral_keeps_first_cover_and_rng`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


## EC-331 · 主中面最近距离的平面点组树保守候选继承

- [x] 原主中面小目标平面树父组保守拒绝、同步补偿字与紧凑银行继承已实施；原精确叶组、相等边界与不确定回退保持。
- [x] 新增2项专项通过；直接相关110项，109通过、1设备跳过、0失败/错误。
- [x] 合成生产对照累计区间目标行1024→904，256个精确距离逐位一致；不作为端到端速度结论。
- [ ] 目标环境、真实模型资源、完整 test_core 与 P5 集中待验；具体适用边界见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_inherits_certified_target_banks`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_empty_equal_and_uncertain_subtrees`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


## EC-332 · 主中面最近距离的逐目标有限性认证与混合候选精确回退

- [x] 主中面实际点区间逐目标认证与混合叶组精确回退已实施；保留严格拒绝、未知范围、原补偿字和点序。
- [x] 新增1项专项及3项既有专项通过；相关111项，110通过、1设备跳过、0失败/错误。
- [x] 合成生产对照精确点板对32768→768，256个精确距离逐位一致；不作为端到端速度结论。
- [ ] 目标环境、真实模型资源、完整 test_core 与 P5 集中待验；具体适用边界见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_mixed_certificates_preserve_full_uncertain_leaf`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_query_interval_keeps_compensated_and_uncertain_rows`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_candidate_tree_empty_equal_and_uncertain_subtrees`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_tile_uncertain_ranges_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core（统一待验）`

## EC-333 · 主中面最近距离的已认证逐点上界分层剪枝

- [x] 全认证 dense 与叶组真实上界分层，严格拒绝、补偿字、原序和原精确距离保持；混合不确定回退保持。
- [x] 新增3项真实专项通过；相关114项，113通过、1设备跳过、0失败/错误。
- [x] 合成生产对照精确点板对32768→8576，256个最短距离逐位一致；不作为端到端速度结论。
- [ ] 目标设备、真实长模型资源、完整 test_core 与 P5 集中待验；详细边界见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_dense_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_keep_equal_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-334 · 主中面最近距离的秩计数最优双上界分层

- [x] 全认证分层实现精确点板对最优单次双组分界，原序、严格拒绝、补偿字及未知范围回退保持。
- [x] 新增2项和既有3项专项通过；直接相关116项，115通过、1设备跳过、0失败/错误。
- [x] 合成生产对照精确点板对32768→14624，256个距离逐位一致；不作为端到端速度结论。
- [ ] 目标设备、真实长模型资源、完整 test_core 与 P5 集中待验；详见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_split_uses_rank_counts_not_range_midpoint`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_split_empty_low_bank_and_unselective_fallback`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_dense_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_reduce_leaf_pairs_and_keep_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_certified_upper_bands_keep_equal_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-335 · 主中面最近距离的有界多上界分层

- [x] 全认证路径有界多组细化，严格拒绝、固定组身份、补偿字、原序及混合不确定回退保持。
- [x] 新增2项真实专项通过；直接相关118项，117通过、1设备跳过、0失败/错误。
- [x] 合成实际生产对照精确点板对15200→10912，256个距离逐位一致；不作为端到端速度结论。
- [ ] 目标设备、真实长模型资源、完整 test_core 与 P5 集中待验；详见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_refinement_reduces_staircase_pairs`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_upper_refinement_preserves_compensation_and_cancel`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）


## EC-336 · 主中面最近距离的中等候选银行与短有效点块保守剪枝

- [x] 单次区间筛选与空间树独立准入，中等候选银行及短有效点块保守剪枝，原精确距离、严格拒绝和不确定回退保持。
- [x] 新增2项真实专项通过；直接相关120项，119通过、1设备跳过、0失败/错误。
- [x] 合成实际生产对照精确点板对6144→2400，256个距离逐位一致；仅合成查询测量，不作为端到端性能结论。
- [ ] 目标设备、真实模型资源、完整 test_core 与 P5 集中待验；详见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_moderate_bank_uses_certified_upper_bands`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_short_active_bank_keeps_mixed_ranges_and_dense_fallback`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-337 · 材料 IoU 实际三维点组的保守完整覆盖判定

- [x] 全部当前候选范围认证、严格内部完整覆盖；dense 与空间树原点索引回写，边界与不确定范围保留精确计算。
- [x] 新增3项真实专项通过；直接相关123项，122通过、1设备跳过、0失败/错误。
- [x] 合成生产对照精确点板对131072→0，成员关系与原版和穷举一致；不作为端到端速度结论。
- [ ] 目标设备、真实长模型资源、完整 test_core 与 P5 集中待验；详见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_tile_coverage_skips_dense_and_tree_pairs`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_coverage_keeps_boundary_uncertainty_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_complete_coverage_preserves_ordered_shared_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-338 · 材料 IoU 已认证目标块的有界精确前缀覆盖短路

- [x] 已认证紧凑目标块原序前缀精确短路；全部、部分及零命中、空间树叶组、补偿字、取消及混合范围原精确回退保持。
- [x] 新增4项专项通过；直接相关127项，126通过、1设备跳过、0失败/错误。
- [x] 合成实际生产对照精确点板对131200→4100，成员关系与原版及穷举一致；非端到端速度结论。
- [ ] 目标设备、真实长模型资源、完整 test_core 与 P5 集中待验；详见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_resolves_partial_and_complete_hits`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_keeps_tails_ranges_and_cancel`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_inherits_tree_leaf_banks`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_prefix_preserves_rotated_ordered_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-339 · 材料 IoU 前缀部分命中后实际剩余点的保守后缀再筛选

- [x] 真实已认证前缀部分命中后，实际剩余点保守筛选后缀；全排除、严格完整覆盖和部分命中、原序/五组高低字、取消与原范围回退保持。
- [x] 新增3项专项通过；直接相关130项，129通过、1项条件跳过，0失败/错误；完整积分对照一致。
- [ ] 目标 Windows/NumPy 实测、真实材料 IoU 资源和耗时、完整 test_core、CUDA BF16、实际学习与 P5 继续集中待验。

- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_uses_actual_unresolved_points`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_keeps_contact_and_compensation`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_suffix_rescreen_preserves_spatial_tree_and_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-340 · 材料 IoU 已认证后缀的有界自适应分段精确成员查询

- [x] 全认证后缀自适应有界精确分段，晚命中、部分/全部/零命中、点分片尾块、原序、高低字、取消及原混合范围回退保持。
- [x] 新增3项专项通过；直接相关133项，132通过、1项条件跳过、0失败/错误；完整共享积分一致。
- [x] 合成实际生产精确对数131200→68643，后缀最大单次精确对数127100→32768；非端到端性能结论。
- [ ] 目标设备、真实材料 IoU 资源/耗时、完整 test_core、CUDA BF16、真实学习与 P5 集中待验。

### 专项入口

- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_streams_late_coverage_and_all_misses`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_bounded_slabs_keep_contact_and_uncertainty`
- `tests.geometry_metrics.TestVolumeMetrics.test_material_certified_suffix_preserves_rotated_shared_integral`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-342 · 材料 IoU 普通精确成员查询有界工作区

- [x] CPU 相关回归：138项，137通过、1目标 CUDA BF16 跳过，0失败/错误；默认混合银行、双轴分片、实际成员关系、异常与共享积分专项已覆盖。
- [ ] 目标 Windows/CUDA、真实板件分布及分片耗时/峰值RSS、完整 test_core 和 P5：见 DEFERRED_VALIDATION.md。

## EC-343 · 主中面精确最近距离双轴有界工作区

- [x] 初始种子与各已到达精确距离查询共用有界工作区，原补偿窄相位、点序、距离、异常和取消保持。
- [x] 新增4项专项通过；相关142项，141通过、1设备跳过、0失败/错误。
- [x] 默认合成两种银行原131072点板对单次工作规模降为两次65536对，最短距离逐位一致；非端到端性能结论。
- [ ] 目标环境、真实长模型资源、完整 test_core 与 P5 集中待验；见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_default_workspaces_preserve_reached_minimum`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_two_axis_slabs_keep_late_failures_and_cancel`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_slabs_preserve_single_seed_and_compensated_contacts`
- `tests.geometry_metrics.TestSurfaceMetrics.test_surface_dense_slabs_preserve_shared_rotated_integral`
- `python -m unittest -v tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-344 · 参考中面精确角点直径双轴有界工作区

- [x] 已到达精确块对双轴分片，原角点身份、距离核、完整最大值、层级剪枝和异常/取消保持。
- [x] 新增四项真实专项通过；直接相关146项，145通过、1设备跳过、0失败/错误。
- [x] 默认满块精确核单次262144→65536对，原达到对数与精确结果一致；不作为端到端资源结论。
- [ ] 目标环境、真实长模型资源、完整 test_core 与 P5 集中待验；见 DEFERRED_VALIDATION.md。

### 专项入口

- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_default_exact_workspace`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_keep_relative_words_and_tails`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_keep_late_range_errors_and_cancel`
- `tests.geometry_metrics.TestSurfaceMetrics.test_reference_diameter_exact_tiles_streamed_and_shared_evaluation`
- `python -m unittest -q tests.geometry_metrics tests.fixed_evaluation`
- `python -m unittest -v test_core`（统一待验）

## EC-348 · 正式评价 FP64 距离日志投影

- [x] 实际 CPU 几何评分与固定集合归约；普通值、超 FP32 范围、正距离下溢、真实零与失败 null；JSONL/CSV 读回及双精度标量调用替身通过。
- [ ] 目标 TensorBoard 真实 DT_DOUBLE event 读回及 UI，完整 test_core 与其它原有实机验收集中待验（DEFERRED_VALIDATION.md）。

## EC-349 · 训练参考板件按需有界解析缓存

- [x] 真实 CPU Dataset 四抽参考解析次数 4→1；全部 FP32 字段字节一致；严格读取、独立副本、共享路径、限额、LRU、spawn、文件错误及原 FP64 评价相关 42 项全部通过。
- [ ] 目标 Windows 多 worker/真实数据库命中率、RSS、实际供数/完整训练吞吐、完整 test_core 及其它原累计验收集中待验（DEFERRED_VALIDATION.md）。

## EC-350 · 大型 Hungarian 全局匹配矩阵工作区

- [x] 实际 512 板 CPU 全局匹配，原/新求解成本 FP32 字节摘要、索引及匹配代价一致；真实 N+1 FP32/BF16 checkpoint 训练与全参数梯度对照，原相关匹配及序列回归 10 项通过。
- [ ] 目标 CUDA 大型矩阵传输、峰值显存/主机内存、实际训练吞吐及完整 test_core 集中待验（DEFERRED_VALIDATION.md）。
