# RGFormer 当前工程状态 · v4.1.310 / EC-310

当前基线：v4.1.310 / EC-310；输入 v4.1.309 / `ff68254afb3d06f2791d9a2961226be5c6982eb3`（ZIP SHA256 `5f96fc09cdffa30d685586f66208ee9cd20dc3a79f829fa6aa2c1080b4cd869b`）；下一次有效生产修复为 EC-311。

**本轮生产优化：Schema-1 几何 JSON 参数银行直接构建与生产消费路径精简。** `read_geometry_json()` 按已解析的 patches 数量一次分配四个最终 CPU FP64 数组，逐板严格验证后直接写入对应行，不再构建四份全量 Python 数值列表。新增显式 `retain_patches=False` 供训练 Dataset、固定评价 Dataset 和独立 JSON 评价使用：严格解析并验证全部记录，处理完一块释放其私有 JSON 对象，保留全部非 patches 顶层元数据；默认 API 仍返回原完整 document。保留原 FP64 存储位模式、ADD/参考顺序、patch_id 唯一性、字段/尺寸/重复键/非法数字拒绝和错误定位；训练 FP32 转换、实际 EOS、几何评分和可选参考 PLY 不变。未修改网络、正式配置、数据契约、依赖或板数上限。

**实测：** 20,000板件、8,575,924字节合成预测 JSON：四字段输出 SHA256 逐项相同；tracemalloc 读取峰值41,833,021→31,300,724字节（降低25.18%），返回时跟踪存量25,128,369→2,416,152字节（降低90.38%）；新默认完整 document 路径峰值同为31,300,724字节、返回时25,123,697字节。旧/新完整/新精简的单次跟踪耗时2.017/1.874/1.735秒。该测量是预加载依赖后的合成文件读取 Python 分配，不是 RSS、真实 worker 吞吐或实际模型学习收益。 49项直接相关 CPU 功能测试执行，48通过、1项 CUDA BF16 目标环境跳过，0失败/错误，25.911s，退出码0。新增4项专项通过，覆盖存储位模式（负零、次正规、极宽有限值）、默认完整文档兼容、非 patches 元数据、空预测、晚发非法记录与重复 ID/键/数字的严格拒绝、实际训练/固定评价 Dataset 目标一致，以及独立评价指标/参考 PLY 字节一致。

**剩余边界：** 标准库 JSON 仍一次读取、解析完整文档；解码峰值、patch_id 去重集合与最终参数银行仍随板数增长，未实现流式解析或恒定总内存。目标 Windows/Python3.11、真实大几何 JSON/多 worker 峰值 RSS 与供数、CUDA BF16、真实数据库学习、TensorBoard/第三方 PLY、完整 test_core 和 P5 统一待验；历史有效待验全部保留。

历轮施工证据统一查阅 `CONSTRUCTION_REPORT.md`，全部有效待验查阅 `DEFERRED_VALIDATION.md`，验收状态查阅 `CONSTRUCTION_CHECKLIST.md`。整理前入口文档原文保留在 Git 提交 `d2f9f55563fb46d408998572d47e1f47bae85836`（例如 `git show d2f9f55563fb46d408998572d47e1f47bae85836:AGENTS.md`），不在现行入口反复复制历史记录。

## 已实现

| 模块 | 当前实现 |
| --- | --- |
| `rgformer/config.py`、`_defaults.py` | 安全 YAML、重复键检查、默认值解析、GC 与 stage 覆盖、基础结构/运行配置校验、独立阶段合并、路径、自包含配置提取 |
| `rgformer/data.py` | 严格 TXT/JSON、原始 FP64 参考及 FP32 训练目标、SQLite 元数据/按主键只读查询、进程内连接、确定性空间采样、Dataset、随机 batch sampler、固定评价来源及 loader；EC-74 对不同坐标近最小候选使用分块两字 FP32 补偿距离排序，原网格/种子/真实源索引不变；EC-95 超容量先按原种子抽取网格序号并仅展开所选点段，单点代表无需距离计算，保留原最近点、精算、随机补足及源身份；EC-107 严格TXT逐行转换/范围检查减少Python对象与迭代开销，原数值位模式/语法/行号/采样契约保持；EC-108 大CPU点云有界int64网格唯一字典序编码，原XYZ稳定排序、源身份及随机采样保持；超范围/小输入/CUDA六次原排序；EC-109 训练固定大扫描有界进程独立采样LRU，真实主键/参考读取不跳过，文件打开及状态签名检查，独立返回存储，评价/推理不启用；EC-113 大 CPU 点云有界占用计数先抽网格再稳定排序所选完整点段，原随机序列、代表点和源索引不变，宽/稀疏/高比例/补足及 GPU 原路径；EC-270 大型 CPU 有界 rank 的无损双 uint64 稳定排序，保留完整采样语义和原回退路径；EC-271 大扫描完整网格 run 有界代表点计算，宽键与 rank 分块确定边界，超大单格全局最小/同尺度精化/稳定比较，保留原随机总体和源身份；EC-272 有界 FP32 网格构建、隐式全有效源身份与跨块原错误优先级；EC-273 隐式稳定剩余总体、精确 randperm 前缀补点映射及几何银行生命周期缩短；EC-274 对大规模稀疏可编码网格先按稳定 int64 rank 选择完整入选 run，只排序入选 XYZ，保留原抽样与回退；EC-275 选中完整网格按原 FP32 全局最小值及近候选带有界预筛，候选稀疏时紧凑排序、过密时完整回退，原代表点与随机语义保持；EC-276 成功近候选准入后的唯一候选直接按精确 rank 回填、竞争组稳定排序与原代表点精化，保留原有界路径及回退；EC-277 稀疏完整选中 run 的紧凑前缀偏移分块展开，连续段直接复制，跨间隙只生成局部索引；EC-278 密集占用选中源记录分块重放及流式近候选准入，成功时省去整扫描选择掩码和完整入选源索引 bank，原全量回退及抽样语义保持；EC-279 稀疏选中完整 run 的有界重放及流式近候选准入，成功不展开完整源 bank，保留原直接写入和完整回退；EC-280 近候选预算溢出后按每格最早入带源索引有界去除同坐标副本，保留其它竞争者及完整回退；EC-281 跨块精确多族近坐标去重；EC-282 互斥有序键分级查询和同级合并，保留精确预算与首源身份；EC-283 逐 tier 有序键区间裁剪，只查询可能重叠键并保持完整身份/回退语义；EC-284 偏斜占用先尝试原有界近候选准入，拒绝保持原全扫描排序；EC-285 合法宽 int64 rank 使用无损三键稳定排序，原窄键及次正规/不可编码回退保持；EC-286 等容量完整占用网格源序重放、有限距离及精确近候选准入，成功免完整 XYZ 排序，拒绝及补点原完整回退；EC-287 欠容量小缺口按 L-1 补点总体精确映射、仅实际触及的完整网格排序并保持原源索引与回退；EC-288 大规模 CPU 全局整数 rank 按块直接写入，单轴差值复用至多512KiB，精确编码与原回退保持；EC-289 大规模 CPU 无损窄/宽排序键按块编码直接写入，一次全局稳定排序，原次正规数回退及源身份保持；EC-290 稀疏占用格边界分块计数、仅定位实际入选完整 run，无全占用边界银行，原稳定源身份与局部随机/回退保持；EC-291 大跨度密集占用格按块计数定位实际入选 rank、提前释放 int64 计数银行，保持原局部随机、完整选段与回退；EC-292 完整稳定排序回退复用有界占用 run 定位，支持 int64 rank 与不可编码的三轴整数键，保持完整代表/补点、源身份和原 RNG；EC-293 超宽不可编码网格原三轴 int64 主键和分块 FP32 位键全局稳定排序，避免重复 rank 检查，次正规原路径回退；EC-294 对不可编码宽盒低密度入选格先做整数占用发现、再排序完整入选 XYZ，原完整排序回退及源索引保持；EC-295 高密度与等容量超宽盒复用整数 run 分块物理排序及代表内核，保留原精度、源索引、欠容量和超长 run 回退；EC-296 欠容量宽盒按完整 run 块精确映射原补点总体并保持最终稳定顺序，超长 run 原回退；EC-297 可编码稀疏网格近候选不适用/拒绝复用精确整数排列，超/等/欠容量完整 run 分块回退，原 RNG、源身份与超长 run 回退保持；EC-298 密集占用拒绝后按既定 rank/长度延迟构造稳定整数排列，复用完整 run 分块物理排序及精确补点，成功近候选优先、超长 run 原路；EC-299 无补点超长完整 run 有界全局距离/共同指数/近候选局部稳定去重及跨块物理并列比较；EC-300 正补点超长 run 以原补点序号选择实际触及格并复用索引化无损物理排序、未触及格有界归约，原抽样和源身份保持；EC-310 Schema-1 直接构建最终 FP64 参数数组，生产 Dataset 严格验证后释放私有 patches 文档，默认完整文档读取保持 |
| `rgformer/geometry.py` | Plate、FP32 6D 安全旋转、正尺寸、12维 raw 参数化、角点/坐标变换、D4 索引、历史固定几何、可微拼接/索引及有限值检查；EC-65 为 D4 损失提供有限溢出距离的半单位表示及原坐标解析 VJP，普通空间距离接口不变；EC-72 在安全单位化解析 VJP 的公共二进制单位中恢复近径向行列式乘积低位，保持原前向、回退及正常高阶导数；EC-73 共享三维点积在近抵消区恢复乘积与求和低位，保留双线性 VJP；EC-127 联合中心差低字；EC-128 在主导乘积精确抵消的宽指数候选保留第三项的物理值；EC-129 在高字互抵、低字不等的宽指数候选恢复严格正规残差；EC-97 训练 ADD 与 N+1 EOS 有界 FP32 合并有限检查，每步元数据预检，原单次主机判定及可微预测不变 |
| `rgformer/components.py`（EC-02） | 通用 MLP、激活、显式 FP32 上下文、mask/gather/softmax/mean、LayerScale、DropPath、SwiGLU、分组残差门、ECA/MLP Channel Attention；EC-22 共享稳定 FP32 均值/总体标准差与无效 token 门控梯度隔离；EC-37 共享均值和总体标准差解析 VJP；EC-53 显式 FP32 Softmax 非主导混合行的弱竞争梯度恢复；EC-58 共享 FP32 加权特征归约与按 VJP 需求保存张量；EC-59 权重 VJP 的极小通道乘积稳定点积；EC-60 权重 VJP 的有限宽范围乘积及归约伪溢出保护；EC-62 显式 FP32 Softmax 全微小竞争项的工作单位归约及最终 VJP 单次恢复；EC-63 MLP CA 的总体标准差采用可精确平移判定，保留跨幅值特征的实际近均值梯度；EC-84 共享加权聚合前向有限近抵消补偿；EC-85 共享权重 VJP 有限近抵消通道点积补偿，保留解析双线性及原微小/宽范围路径；EC-86 共享特征均值及总体标准差中心化有限近抵消两字补偿，保留 D4 对称归约和解析 VJP；EC-87 显式 FP32 Softmax 中心化竞争项的减法/乘法/归约低字补偿；EC-88 非零点积与通道 delta 近相等时保留两字至最终中心化残差，保留原生概率及解析高阶 VJP |
| `rgformer/neighborhood.py`（EC-02） | 按 query 分块 FP32 cdist/topk 最大 K，跨分块统一样本级半径、前缀复用、源索引、RMS、12/15维总体统计，静态几何缓存和连续参考分块接口；EC-75 共享配置化 cdist 距离查询，在 topk 前修复有限近零候选，保持真实源索引和尺度前缀；EC-78 共享正有限距离伪并列细化，覆盖 K 截止及内部前缀；EC-79 共享近距非并列反序补偿、条件物理距离重算及重新 topk；EC-80 同值组范数恢复、最终源索引恢复标识与原始边距离一致消费；EC-81 二进制工作单位保留薄轴方差；EC-82 对近抵消跨轴总体协方差修复乘积、归约和残余均值低位；EC-83 对局部 FP32 均值正负抵消候选复用有界 TwoSum 归约，保留归一化均值的带符号低位；EC-99 结构层内同参考及尺度的可微描述/平方距离核有界复用，超预算原流式分块，普通连续几何无状态；EC-100 静态同集合邻域按尺度对象、块及原始最大K复用FP32消息描述/径向核，单对象4MiB逻辑数组预算及超预算/可微回退；EC-102 预算内可微几何独立构造 checkpoint，私有不可变 FP32 描述/距离核输入容器，跨残差重算不写缓存 |
| `rgformer/convolution.py`（EC-02） | 正式 GC/CGC 消息、共享源瓶颈投影、独立尺度 MLP、动态第一层等价分解、FP32 聚合、有效尺度门、可选统计与未加权均值、共享组向量化；CGC 保留 U 梯度；EC-22 GC 先归一化权重再聚合及稳定可选均值；EC-51 GC 含 ε 归一化的稳定解析 VJP；EC-52 按实际权重估计中心以保留低权重异消息下的梯度；EC-54 宽差加权差及半单位商式反向，恢复可表示的梯度；EC-57 GC/CGC 邻边极小消息的二进制工作单位前向归约及双线性 VJP；EC-58 多尺度融合和可选均值融合统一共享归约；EC-89 GC 含 EPS 商式 VJP 近抵消候选按原始权重与上游差进行分块两字分子补偿，保留原前向及解析高阶导数；EC-92 动态边权首层四项 FP32 仿射和有限近抵消/中间溢出补偿（GC/CGC 共用），保留原投影、普通路径及加法 VJP；EC-93 共用消息采用原生 FP32 addcmul 乘加，保留特征差与 mask、共享组及原生 VJP；EC-99 CGC 消费同尺度 FP32 描述及固定平方距离核，原乘积 VJP、各尺度独立学习计算及组共享规则保持；EC-100 GC 消费原始索引及相同尺度描述/固定径向核，独立学习、原mask及可微非静态路径不变；EC-104 原GC查询块内全部尺度/聚合提取共用计算，支持显式可微源投影输入的独立非重入chunk checkpoint；CGC及直接计算数学不变 |
| `rgformer/geometry_ema.py`（EC-03） | 共享/独立组参数、GC/CGC 工厂、FP32 全 token 池化/softmax/组门、统一输出投影、零深度/关闭分支；EC-61 跨分支通道得分及双分支融合统一共享稳定 FP32 加权归约；EC-105 观测GRC显式启用组内GC查询块checkpoint，支持共享/独立组，完整Token池化及CGC接口不变；EC-245 私有两组通道 Softmax 反向与 token 点积联合恢复，保留 EC-239/244 前向与方向；EC-246 从真实双池化直接连到原特征，联合保留 masked mean 分母和另一消息乘积，有限风险 lane 一次舍入 ；EC-247 合并最终互补融合特征 VJP，EC-248 保留 gate logit VJP 与 token-constant scale 至选中双池化/融合最终舍入；EC-249 私有门控参数 VJP 保留通道收缩、斜率及 score 至选中组跨 batch/token 最终舍入；EC-250 选中 batch/group 行将通道收缩及斜率与 scale、双池化、masked mean 和互补直接特征 VJP 联合一次舍入；EC-251 扩展正常 dlogit 的后续直接贡献近抵消选择；EC-252 增加私有均值内部 token/key 竞争尺度筛选，复用原整行精确恢复；EC-253 新增最终特征 VJP 上溢风险与有效支持筛选，复用存储因子精确恢复；EC-254 增加最终下溢风险与实际池化依赖筛选；EC-255 严格无竞争均值行跳过均值 bank 与长除法，按实际 q 支持恢复 direct/fusion，竞争均值原路径不变；EC-256 竞争行仅非零 p 支持建立精确 mean bank 和长除法，零 p key 共享第二遍 token bank 走 direct/fusion 精确分区；EC-257 私有均值按非零 p key 精确长除一次，复用 floor/余数至最终特征 VJP 舍入；EC-258 门控仿射中间上溢时按存储 q 尾数/指数恢复有限弱抵消候选，复用原精确整行 VJP；EC-263 早期双池化特征 VJP 严格零均值走 direct/fusion 原单位联合舍入，非零均值继续精确商余；EC-264 早期双池化共享残差恢复按存储支持证明严格零竞争行并直接跳过 D/P/W/宽整数残差，保留非零竞争、direct/fusion 和原位级舍入；EC-265 后期门控特征 VJP 按规范化残差严格零 key 分区，非零 key 紧凑商余银行、零均值 key 复用原单位 direct/fusion 联合舍入；EC-266 非零均值商余块按实际 q 支持分区，严格零 q 不构造直接乘积，仍联合保留均值与 fusion；EC-267 零上游有效 token 的精确私有均值按 key 复用，保留非局部梯度；EC-268 早期双池化精确特征 VJP 严格零 direct/fusion lane 按 key slot 惰性复用舍入均值，非零局部项保持联合舍入；EC-269 早期双池化 D/W/残差与 logit 舍入贯穿紧凑 p 支持，空支持块无宽整数银行，特征独立 direct/fusion 与原 key/count 保持 |
| `rgformer/attention.py`（EC-03） | 独立 Q/K/V/输出投影、显式或自动 head_dim、FP32 query-key 空间偏置、全 key 分块 SDPA、全空 key 安全处理、固定 K/V 预投影接口；EC-24 无效查询、空记忆、空间 bias MLP 与输出投影反向隔离；EC-106 多查询块独立非重入checkpoint，Q/K/V及坐标显式可微共享，保留完整键、FP32空间偏置、原SDPA及随机顺序 |
| `rgformer/encoder.py`（EC-03） | 正式 Stem、跨/同容量 Transition、GRC 三残差、全序 DropPath、真实锚点源索引、同集合最大 K 复用、运行侧 chunk/seed/checkpoint；Stem 和 Encoder 独立参数组；EC-100 仅当前编码自有静态同集合启用几何缓存，跨集合原路径，checkpoint可安全复用静态数值；EC-101 GRC 原三残差边界分别非重入checkpoint，保留完整残差梯度/随机顺序、冻结传递及原同集合静态几何复用；EC-104 Stem/Transition 静态多块GCResidual改用原查询块checkpoint；源投影保留真实梯度，单块/可微坐标原整残差回退，GRC策略不变；EC-105 观测GRC静态多块局部/全局GC接入原查询块checkpoint，全局Attention独立重算，保留原完整池化、残差、梯度及单块/可微/无GC回退；EC-106 EC-105全局细分路径在多Attention查询块时采用逐块checkpoint，单块与其它原回退策略保持 |
| `rgformer/memory.py`（EC-04） | 细粗真实锚点采样、各级独立投影、同源直接索引、跨级 FP32 逆距离插值与零距离处理、有效级 softmax 融合、独立粗级投影、类型嵌入、输出归一化及 mask；固定双记忆数据结构；EC-58 静态插值和跨级融合共享稳定加权特征归约 |
| `rgformer/structure.py`（EC-04） | 学习查询、全局观测池化、FP32 连续参考、CGC/CA/EMA、固定观测 Cross-Attention、CGC/自注意力/CGC、FFN、各分支独立残差与可微参考更新；EC-99 层局部复用几何，仅多次消费时启用，最后 CGC 后释放，参考更新/新层/checkpoint 重放各建新对象；EC-102 多消费者预算内独立几何及各残差checkpoint，真实 U 显式传递；超预算/单消费者原整层，关闭checkpoint保持原路径 |
| `rgformer/decoder.py`（EC-05） | D4 历史编码、BOS、动态 PE、FP32 关系偏置、逐单元增量因果卷积、历史 Attention、固定双记忆串联读取、门控与六独立残差、SwiGLU、函数式缓存、五 Head 与训练专用初始化；EC-24 无读贡献的 query-reference MLP 逐层隔离；EC-73 三项历史关系投影共用补偿 FP32 点积，保留原绝对值、关系顺序及增量语义；EC-103 独立重算共享 FP32 历史关系；EC-114 在原 decoder checkpoint 选项下历史编码显式四项板参数重算及预测头 raw/EOS MLP 重算，保留完整跨步梯度、dropout/RNG、FP32 参数化及无梯度直接路径；EC-115 固定双记忆各层 K/V 投影激活重算，显式原始 bank 特征/mask，前向仍一次投影 |
| `rgformer/model.py`（EC-05） | 正式 `RGFormer(model, geometry)`，六独立模块参数组；`encode`/`init_decode_state`/`decode_step`；每层固定双记忆 K/V 一次投影，三个独立 checkpoint 开关，外层运行设置及 h0 初始化接口；完整跨步梯度；EC-114 统一传递原 decoder checkpoint 开关到 Decoder 和预测头学习型计算，不新增配置或改变模块归属；EC-115 `encode` 向 `prepare_memory` 传递同一 decoder checkpoint 运行开关 |
| `rgformer/losses.py`（EC-06） | 统一 FP32 4×4 角点距离与 D4 最小代价、h0 厚度 SmoothL1、二维分块无梯度矩阵、每样本一次 CPU Hungarian、原预测参数可微重算、平衡 EOS、N+1 自身预测展开与唯一总损失、有限值保护、脱图逐样本日志；EC-64 共用加权归一化厚度 SmoothL1 的二进制范围保护与整体解析 VJP；EC-65 角点径向代价的候选级混合单位归约与直接平均 VJP；EC-66 有限近抵消中心/角点偏移差的低位补偿及原解析梯度路径；EC-67 四角非负代价采用安全单位的对角配对一致归约，保留半单位 VJP；EC-98 D4 完整离散选优后从原可微角点差重算最优四组径向损失，保留原公式、并列规则及全部匹配/梯度语义；EC-112 私有TwoDiff补偿scratch原位复用、提前释放及无梯度delta存储复用，原运算/匹配/高阶梯度保持；EC-116 有限宽角点差 1/8 单位恢复、D4 候选物理平均及选中宽角点直接物理 VJP，普通行原路径不变 |
| `rgformer/optimization.py`（EC-07） | 六固定 AdamW 参数组、冻结/解冻、状态继承与重置、阶段精确 LR 公式、实际样本数梯度归约与非有限剪裁、独立 FP32 Weight EMA（warmup/全局周期/浮点和非浮点 buffer）、等权窗口日志；EC-68 保持相同有限 raw/shadow 的稳定插值，异号保留原凸组合，修复冻结状态的虚假 EMA 漂移；EC-90 对有限异号近抵消候选保留系数及乘积低字，先主项相消再恢复补数修正；EC-91 扩展全局 L2 裁剪范围保护至有限低范数和极小裁剪系数，保留原普通 FP32 与 AdamW 状态；EC-96 Weight EMA 同源设备小状态有界打包，复用原逐元素补偿，原位写回与形状预检，较大/其他 dtype 直接路径；EC-111 原生AdamW实际写入参数/一二阶矩/step有限性分组归约，失败不推进update/EMA/评价、不回滚重试，原优化数学不变 |
| `rgformer/training.py`（EC-06/07） | `backward_training_sample` 唯一正式逐样本反向；`TrainingEngine` 一次构造固定网络、run 固定 h0 和评价集合、独立模型 RNG、阶段 DataLoader/计算设置/冻结、完整累积窗口、实际 micro-batch/draw/update 计数、严格评价触发与事件日志、异常停止与资源清理；真实正式评价通过 EC-10 回调接口接通，EC-11 已接通权重保存回调及独立 checkpoint 评价；EC-13 已接通训练 CLI 和持久化日志；EC-303 独立 checkpoint 与 JSON 评价共享输出命名空间，拒绝来源混合 |
| `rgformer/generation.py`（EC-08） | 单样本一次编码/固定双记忆、直接 logit 阈值、无限板数 ADD/EOS、单调时钟/协作取消、同步边界保护、有限检查、CPU 独立已 ADD 板快照及异常分类；共用输入采样及 eval/compute/checkpoint 模式作用域；EC-94 ADD 原始12项/参数15项 FP32 合并阻塞读回、CPU 完整有限性检查、独立15项快照，EOS 不读取几何 |
| `rgformer/metrics.py`（EC-09） | CPU float64 有限矩形距离、参考全部中面角点精确分块直径、各板面积权重中点积分 C/Q/F、双向与归一化距离；可选 PCG64 材料并集/交集首覆盖积分；失败/空预测零分及 null；独立 JSON 评价与 CPU 已 ADD Plate 转换共用评分内核；EC-110 大板/小目标候选的原局部中面点tile保守区间筛选，保留真实精确距离、点序/积分/评分，范围不确定完整回退；EC-117 在有限盒面恰舍入相等时恢复最终加法低字，共享中面距离与材料成员判定，原筛选和积分不变；EC-118 共享中心位移投影近抵消低字恢复，中面和材料共用；EC-119 非共享相对旋转轴近抵消点积补偿，保留共享轴原精确身份；EC-120 局部采样点三项投影、中心位移与有符号盒面同和低字补偿，窄相位共用；EC-121 在近抵消中心投影内从原中心恢复相减低字并与高字共用乘积补偿；EC-309 一次分配最终四字段 FP64 参数银行，直接按 ADD 行精确提升，省去每板小数组与全银行拼接；EC-310 独立 JSON 评价仅保留非 patches 顶层元数据及最终参数银行，原评分与参考 PLY 保持 |
| `rgformer/evaluation.py`（EC-10） | 固定身份单样本基础 loader、生成/读取/评分失败保留、K 等权归约、有效距离与板数、舍入字典序 best、raw/EMA 独立 CPU 快照、原位严格权重加载、训练模式/运行设置/Python/NumPy/Torch CPU/CUDA RNG finally 恢复、取消/不可恢复异常仅诊断、不返回可选优报告；同一内核已供独立 checkpoint 评价；EC-309 转换成功并记录终态后先释放评价器持有的 CPU Plate 快照，再进入原评分；非 EOS、取消及失败规则保持 |
| `rgformer/checkpoint.py`（EC-11） | schema2 last/best、首次无覆盖原子发布及已拥有文件的原子替换（EC-302）、run 目录归属永久独占及 best/last 来源一致性（EC-304）、真实正式评价保存回调、严格 weights-only CPU 加载与 raw/EMA 选择、自包含配置及来源校验、模型改名迁移 |
| `rgformer/runtime_errors.py`（EC-10/11） | 输入采样/生成/传输/评分共用执行错误分类；未知 worker/契约错误不吞掉 |
| `rgformer/export.py`、`inference.py`（EC-12） | 统一加载/采样/生成；schema1 预测 JSON、run.json、厚板及可选中面/完整 XYZ、单对象参考 PLY；float64 坐标、三角面外向绕序；EC-301 JSON/PLY 同目录暂存、flush/fsync 后单文件原子不覆盖发布，失败不留残缺最终文件，run.json 最后发布；EC-303 评价结果目录独占标记、计算前双重预检、异常释放及保留已发布文件；EC-305 独立推理独立命名空间预留与加载前拒绝竞争；EC-306 预测 JSON 直接流式序列化至原子临时文件；EC-307 JSON 板件记录有界批次编码；EC-308 独立推理共用一个有界 FP64 数值批次写出 JSON/实体 PLY/可选中面 PLY，避免完整参数银行和重复转换，保持原字节格式及逐文件无覆盖发布 |
| `rgformer/run_logging.py`（EC-13） | 单 run 独占 JSONL、训练/正式评价 CSV、真实 TensorBoard 标量；启动/阶段/实际 update/逐样本评价/保存/失败/完成日志，空值语义及资源关闭 |
| `diagnose.py`、`rgformer/diagnostics.py`、`measurement.py`（EC-16） | 真实 stage-prefix 训练和独立 checkpoint 推理的独立性能诊断；真实 DataLoader/一次编码/固定 K/V/GC/CGC/增量解码/匹配/反向/AdamW/EMA/生成同步、可选实际 SDPA 算子、CUDA allocator 峰值及异常证据；正式路径无 collector，不改变行为。 |
| `test_core.py`、`tests/` | 全部统一测试入口与截至 EC-310 的真实专项测试保留；历史证据见 CONSTRUCTION_REPORT.md，现行待验见 DEFERRED_VALIDATION.md |

## 当前验证和剩余范围

**输入 v4.1.243 历史全量回归（非本版重跑）：** 完整 `python -m unittest -v test_core` 实际执行 686 项：676 通过、10 跳过、0 失败、0 错误，349.549s，退出码 0。 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，NumPy 2.3.5，SciPy 1.17.0，PyYAML 6.0.3；OMP/MKL/OpenBLAS=2。无目标 CUDA；未安装 TensorBoard、plyfile。 真实小容量完整工作流已通过，固定评价和独立推理仍为 timeout（无 best），不代表学习验收。最新证据和跳过清单见 `FINAL_PACKAGE_CHECK.txt`；历史回归仍保留。未改变 P0–P5 目标验收状态。

**EC-246 历史实际回归：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，OMP/MKL/OpenBLAS=2，CUDA 不可用。新增两项专项首次同次运行通过（0.542s）；补充1025 lane 分块并复用共享整数除法后，最终直接相关23项全部通过（7.939s），共享均值3项另外同次通过（1.177s），最终两次运行合计26项，0失败、0错误、0跳过、退出码均0。目标 CUDA 分支因无设备未执行；未重跑全量 test_core 或 CLI。 详见 CONSTRUCTION_REPORT.md。

**EC-243 历史实际回归（原施工证据）：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，`tests.observation_encoder` 全模块及 `tests.set_supervision.TestRealSampleSupervision.test_checkpoint_forward_ad_real_sample` 同次运行 65 项，64 通过、1 目标 CUDA BF16 跳过、0 失败/错误，50.823s，退出码 0。未重跑全量 test_core/CLI、目标设备或真实数据学习；所有累计待验继续保留。

**历史恢复施工实际回归基准：** 对 v4.1.91 原样生产代码执行完整 `test_core`，Linux/Python 3.13.5/PyTorch 2.10.0+cpu，376 项中 366 通过、10 跳过（9 CUDA、1 TensorBoard）、0 失败、0 错误，97.858s，退出码 0。真实小容量链路通过，短训练的固定评价及独立推理仍 timeout，未产生 best。详细证据见 CONSTRUCTION_REPORT.md；所有目标实机、真实数据及学习待验不变。

| 范围 | 状态 |
| --- | --- |
| P0 数据与基础接口 | 已建立；CPU 基础测试、Linux spawn 与人工库联调通过；目标 Windows/GPU 采样待验 |
| P1 几何与数值基础 | 板件几何、KNN/统计、GC/CGC、CA、Geometry EMA、空间 Attention、跨级插值与连续参考已实现；CPU 公式、前后向及 BF16 通过；整网 CPU BF16 已通过，目标 CUDA 待验 |
| P2 完整网络及增量解码 | Stem/Transition/GRC、双记忆、Decoder、每层固定 K/V、五 Head 与完整增量网络已实现；小容量 CPU FP32/BF16、跨步梯度及检查点已通过；小容量 CPU 权重文件往返已通过，目标 CUDA 与正式容量文件待验 |
| P3 监督、训练与权重 | D4/Hungarian、平衡 EOS、N+1 自身预测、实际样本数归约、AdamW/Weight EMA 和阶段执行已实施；真实小容量 CPU FP32/BF16 多阶段更新通过。正式评价恢复及 last/best 实际保存已实现；训练 CLI 与持久化日志已接通；CPU JSONL/CSV 实际验证，TensorBoard 文件读回、目标环境待验 |
| P4 自主推理、评价与导出 | 统一自主生成、CPU float64 几何评分、独立 JSON 指标输出已完成；固定集合正式评价事务、严格权重加载及独立 checkpoint 评价已实现；PLY、独立推理 CLI 和单对象可选参考 PLY 已实施 |
| P5 整网与真实数据实测 | EC-14 小容量完整链路 CPU 诊断；EC-16 性能诊断入口已实施并通过真实 CPU 测量；目标 CUDA CLI、真实 TensorBoard、单样本学习及后续真实数据/默认容量性能待验 |

当前正式网络可执行一次编码、多步增量预测及完整跨步反向，构造时不依赖数据库；`initialize_for_training(h0)` 仅由新训练显式调用。`set_runtime` 接收已派生的空间种子、网格、compute 和三个 checkpoint 运行开关；训练引擎已负责阶段全局 matmul precision、样本 autocast、冻结；部署生成的共用模式/计算设置作用域、逐样本 inference_mode/autocast 与生成动作已实施。固定双记忆及每层 K/V 均留在当前序列，板件历史仅接受显式传入的上一 ADD，Decoder 不判断 EOS、不设板件数量上限。正式默认网络实际 CPU 构造参数量 33,642,375，未执行默认容量前后向性能实测。

独立 JSON 评价和独立 checkpoint 固定评价 CLI 已实际接通。训练更新引擎可执行真实多阶段参数更新，`TrainingEngine.run(on_evaluation=CheckpointWriter(...), on_event=...)` 已完成真实正式评价、best 比较及 last/best 原子保存。`train.py` 已复用该回调及 `RunLog` 执行真实训练；`infer.py` 已接通统一严格加载、采样、生成及真实输出。不生成虚假的训练权重或预测。

`TrainingEngine` 持有同一模型、优化器、Weight EMA、已解析基础/阶段配置、固定评价来源、run_id、h0 及实际计数；成功 step 后递增计数、更新 EMA、清空梯度，再触发评价。阶段末已触发的评价不重复执行；评价异常使 run 停止、不进入下一阶段。`on_event` 返回普通 Python 元数据和脱图标量，checkpoint 保存已接入真实回调；EC-13 已由训练 CLI 持久化。失败情况下，draws 统计实际交付主进程的完整 micro-batch，另记录完成 backward 的样本数，不把 worker 预取计为已消费，也不重抽失败记录。

## EC-08 接线契约（保留）

`rgformer.generation.sample_inference_input(xyz, inference_config)` 使用与训练/评价 Dataset 相同的 CPU 网格采样和 `input` 派生种子。调用者负责读取 TXT、传输采样结果至模型设备、选择权重；生成不读取数据库、参考或 h0。`generation_session(model, inference_config)` 统一使用基础计算/采样配置，关闭全部激活检查点、设置 eval，在 finally 恢复各模块原 training 标志（包括冻结子模块）、模型 runtime 及全局 matmul precision。它不选择或交换权重；正式评价的完整 RNG 恢复由 EC-10 外层事务承担。

`generate(model, points, point_mask, amp=..., eos_threshold=..., timeout_seconds=..., cancelled=...)` 接收已经准备好的 B=1 FP32 XYZ/bool mask。返回 `GenerationResult`，含按 ADD 顺序排列的独立 CPU FP32 `Plate` 元组、`termination`、`elapsed_seconds`、`decode_steps`、错误类型/信息、`recoverable`；`plate_count`、`normal_eos` 为属性。零板 EOS 是正常生成动作（评价时仍计失败）；只有正常 EOS 可以报告正常结束。CPU 快照仅用于输出，GPU 原候选仍作为下一步历史；不做去重、拟合或后处理，不保留全部 GPU 输出或旧缓存。`decode_steps` 统计尝试调用数，含终止或异常步。生成计时从已准备输入的编码前开始，CUDA 编码后同步当前 stream，解码先同步 logit；EC-94 仅 ADD 合并阻塞读回27个 FP32 值并在 CPU 检查有限性，通过保护后只保留独立15项参数快照，最终 ADD 前再次检查保护；不保证中断正在运行的 kernel。

取消（含生成期间 KeyboardInterrupt）及 `recoverable=False` 必须由后续整体评价/CLI 当作停止信号，不能继续形成完整固定评价或更新 best。超时、数值异常、明确 OOM 为可恢复单对象失败；普通 CPU RuntimeError 保留错误并允许继续；未分类 CUDA RuntimeError 及非预期契约异常保守视为不可恢复。错误只存文本，不保留 traceback 和 GPU 图。独立 JSON 非 EOS 部分预测不评分并输出零分/null；独立推理异常部分输出已于 EC-12 完成；正式固定评价失败归约已在 EC-10 接通。

## EC-09 接线契约（保留）

`rgformer.metrics.evaluate_geometry(prediction, reference, rules, *, termination=None, chunks=GeometryChunks())` 接受统一四字段数组 `center[N,3]`、`rotation[N,3,3]`、`extent[N,2]`、`thickness[N,1]`；预测使用 `parameters_from_plates(generation_result.plates)` 显式从 CPU FP32 已 ADD 快照提升到 float64，参考直接使用 `GeometryRecord.parameters`，不得从训练目标反算。`rules` 为已解析 `evaluation` 配置（模型文件中的 `evaluation_config["rules"]` 或基础评价规则）。`termination` 必须使用实际生成结果；None 只用于无终止元数据的纯几何。评分内部不接触扫描、训练、模型或 RNG 全局状态。

返回普通 Python 指标字典：`geometry_status`（scored / empty_prediction / generation_failed）、C/Q/F、mean_distance、mean_normalized_distance、reference_diameter、surface_tolerance，开启材料评价时另含 volume_iou。F=0 也可以是几何已正常计算的结果。非 EOS 与空预测只记录零分、距离 null，不评分已 ADD 部分。非法参考直径、有限值计算失败抛出 `GeometryEvaluationError`；正式评价外层捕获可恢复错误后使用 `failed_geometry_metrics(rules, status=...)` 产生失败指标，实际 termination/板数另行保留，不将评分失败伪装成生成失败。材料 IoU 使用每对象独立 PCG64 `derive_seed(seed, "eval_integral")`，严格先预测后参考、首覆盖并集权重、同一批积分点判断交集，不参与 best。

独立 JSON 命令可实际执行：
`python evaluate.py --config config.yaml --prediction examples/geometry/predictions/identical.json --reference examples/database/references/sample_001.json --output runs/diagnostics/geometry`
仅读取评价规则及两个 JSON，不读取 `data.database` 或模型构造配置。输出 `metrics.json` 含来源、实际终止元数据、两侧板数、规则、指标及必要错误。合法的 timeout/空 EOS 文件评价成功写零分（CLI 0 表示评分执行完成，不是生成正常）；非法 JSON 或配置拒绝；已解析几何的数值失败写诊断并非零退出。预检查 `metrics.json`、未启用的 `reference.ply`；禁止覆盖。可选参考 PLY 由单对象 JSON 评价的显式 `--export-reference` 启用，默认不输出；未新增正式配置字段。

## EC-10 接线契约（保留）

`rgformer.evaluation.evaluate_training_update(engine, update_record, *, cancelled=None)` 是真实训练评价入口，要求当前成功 update、EMA 已推进、梯度已清空且退出训练 autocast。内部 `evaluate_formal(model, index, source, base_config, *, device, ema=None, cancelled=None)` 从 run 的基础配置提取 `inference_config`/`evaluation_config`，独立复制 raw 与已启用 EMA 到 CPU，以 `use_ema` 和实际 EMA 状态决定评价权重。仅用 strict=True、assign=False 原位交换；正式评价后 finally 恢复原 raw（包括 buffer）、全部模块原 training 标志、checkpoint/runtime/matmul precision、主进程 Python/NumPy/Torch CPU/CUDA RNG。不改优化器对象、参数引用、冻结状态、EMA 更新计数或训练 loader/sampler。评价加载器有独立只读索引和固定派生 generator，每次评价重建。

`FormalEvaluation.evaluation` 是完整 `FixedEvaluation`，含 `source`、`rules`、`weights_kind`、实际 `eos_threshold`、按固定顺序的 `samples` 和 `metrics`；`FormalEvaluation.raw`/`.ema` 是独立 CPU Tensor 快照，`.weights` 是实际参与评价的选定快照，直接供 A9 schema2 的 last/best 保存。EMA 关闭时 `.ema` 为 None；启用但正式评价使用 raw 时仍返回 EMA 快照。评价不写任何权重文件、不保存训练恢复状态。A9 仅需在同一 run 内比较完整报告、持久化独立快照及事件。

`evaluate_fixed(model, index, source, inference, config, *, device, weights_kind="raw", eos_threshold=None, cancelled=None)` 接收已选定权重及保存的自包含配置，复用完全相同的固定评价内核。用于后续独立 checkpoint 评价，不交换权重；调用前用 `fixed_evaluation_source(index, count, seed, saved=...)` 建立/核对固定来源。独立阈值覆盖只影响本次报告，不参与训练 best。正式/独立评价都不导出每个对象的 JSON/PLY，不保留全部预测几何。

读取失败保留固定索引/ID；已成功读取参考时保留参考板数，否则 null。评价 Dataset 直接传原始 float64 参考，不再构造无用 FP32 训练目标；训练 Dataset 仍保留严格 FP32 目标与异常停止。非 EOS 部分预测仅记录已 ADD 板数、termination、耗时、错误，直接使用统一零分/null 指标，不再计算该失败前缀的几何；实际 EOS 空预测和非空预测使用 EC-09 几何内核，评分失败保留实际 EOS，不虚构正常完成。EOS 率（含空 EOS）及所有 C/Q/F、启用的 IoU、非空正常完成率以 K 为分母；距离只在可评分的非空正常 EOS 样本集合内统计；EC-20 起板数比较还计入两侧板数已知的正常空 EOS（少板），不计入评分失败、非 EOS 前缀及未知板数。`metrics` 包含规范 schema2 所需字段及 `eos_count`、`empty_eos_count`、`nonempty_completion_count`、`failure_count`、`valid_plate_count`、`prediction_fewer_count`/`prediction_equal_count`/`prediction_more_count`、`termination_counts`、`geometry_status_counts`。

`ranking_key(report)` 使用 Python round 后的 mean_f、nonempty_completion_rate、负 mean_normalized_distance；无非空正常完成样本返回 None。`is_better(candidate, incumbent)` 对固定来源/规则/阈值/权重类型一致的完整报告比较，完全同分保留原 best；不同 run 的报告不由上层混比。距离无有效值时最差排序仅为内部比较量，不写 Infinity。`EvaluationCancelled` 是 KeyboardInterrupt，`EvaluationAborted` 是 RuntimeError；异常只附已记录的普通诊断行（不含可用于保存/选优的 summary），包括恢复阶段协作取消。未知 worker/loader 传输故障和契约异常整体停止，不跳过或补抽。真实 GPU 故障恢复、Windows 多 worker/预取和全量模型权重写读仍待验证。

## EC-11 接线契约

`rgformer.checkpoint.CheckpointWriter(output, run_id, *, on_event=None, cancelled=None)` 在新目录为空或不存在时独占创建永久 `.rgformer-training-owner.json` 并写入实际 run_id；取得后再次检查其他文件，不读取旧 run 权重。已认领目录即使未启动或取消也不允许新 writer 复用。构造后作为 `TrainingEngine.run` 的正式评价回调。它只接受当前 run 且递增的成功 update，调用 `evaluate_training_update` 取得已恢复 raw/RNG 的真实完整报告和独立 CPU 快照，复用原固定集合归约与 `is_better`，完整评价才有保存资格。改善时先保存实际选中权重到 best.pt，再保存本次 raw/EMA 到 last.pt；无有效 best 或同分仍保存 last。每个目标文件独立原子替换，不提供跨文件事务。可选事件回调接收 `evaluation`（汇总、逐样本、来源和阈值）、`checkpoint_saved`（仅成功 replace 后）、`evaluation_aborted`（取消或不完整评价诊断，无汇总）；EC-13 训练 CLI 已持久化上述事件及标量视图。

`atomic_save_checkpoint(path, document)` 仅保存 schema_version=2 的指定普通容器/基础标量和 CPU Tensor；完整配置、来源和指标先校验，再在同目录创建唯一临时文件，torch.save/flush/fsync/关闭文件句柄/replace。失败保留此前有效目标，尝试删除临时文件；若清理也失败给原异常附注。模型文件不包含 optimizer/RNG/采样器、数据库路径、h0 或任何训练恢复状态。

`load_checkpoint_model(path, *, weights=None, device="cuda:0")` 返回 `LoadedModel`（live model、device、保存的推理和评价配置、普通来源 metadata、实际 weights_kind 及绝对文件路径），只使用 `torch.load(map_location="cpu", weights_only=True)`。按 schema 类型而非文件名选择：last 默认 raw，可显式 raw/ema；无 EMA 报错；best 使用自身 weights，禁止 `--weights`。完整配置不补默认字段，保留模块局部 GC/stage 构造覆盖；精度与 Tensor 键/shape/dtype 严格校验，释放完整容器和未选权重后 CPU 构造，不调用 h0 特殊初始化；`strict=True, assign=False`，释放选定权重引用后将唯一 live 网络移至目标设备并 eval。CPU 为明确的内部诊断选项，不是自动 CUDA 回退。模型文件与训练目录、原 YAML、原数据库无关。部署运行设置仍由 `generation_session` 应用。

`rgformer.training.run_checkpoint_evaluation(config=..., checkpoint=..., output=..., weights=None, eos_threshold=None, device="cuda:0", cancelled=None)` 已接通 evaluate.py 的 checkpoint 模式。外部 YAML 只选择 `data.database`；模型内保存配置决定结构、采样、基础 loader/compute/amp、评价规则与时间保护。显式阈值只覆盖当次；同 ID 核对 S/固定索引和 sample_id，不同 ID 重新按保存规则抽取固定集合。输出严格 `metrics.json`，含实际数据库/固定来源、模型与实际权重、stage/update、EOS 阈值、规则/loader、完整汇总和逐样本；不输出逐对象 PLY/JSON、不更新 best。取消或整体不可恢复错误只写诊断行，metrics=null，非零退出；目录已有 metrics.json 则在计算前拒绝。独立 checkpoint CLI 仍默认 CUDA:0；显式 CPU 内部诊断已执行实际模型、生成与评价，不宣称目标 CUDA 已验收。

## EC-12 接线契约

`rgformer.model.run_inference(checkpoint=..., input_path=..., output=..., weights=None, eos_threshold=None, timeout_seconds=None, device="cuda:0", cancelled=None)` 委托 `rgformer.inference.run_inference`。加载严格 schema2、自包含基础设置及实际 raw/EMA/best；只读取当前归一化 TXT。共用原空间采样、generation_session（eval/关闭 activation checkpoint）和 generate（单样本、无限板数、实际 EOS/运行保护）；不接触训练数据库、训练 YAML、参考或 h0。保存配置阈值与 timeout 可单次覆盖，不写回模型文件。仅内部诊断显式 CPU，不静默回退生产 CUDA。

生成结果为 `GenerationResult`；正常含空 EOS 返回 CLI 0，timeout/数值/资源/运行失败返回 1，取消返回 130。生成失败可保留已 ADD 的有限 CPU FP32 参数（不补板、不重判 EOS），写实际终止、错误类型及消息；已成功加载有效模型及 TXT 后的采样、转移和运行作用域错误亦明确分类，失败阶段写入 run.json。模型加载或输入解析错误直接拒绝，不伪造模型。文件写入失败非零退出；独立结果不覆盖、不删除已有文件，run.json 在其他请求输出成功后最后独占写入。

预测 `patches.json` 使用 schema1 及共用几何元数据，ADD 顺序 patch_id=0 起、step=1 起；实际终止状态保留。厚板 model.ply 每板独立8顶点12三角面，外向绕序；可选 midplanes.ply 每板4顶点2三角面沿 +n；无板输出零 vertex/face。二进制 little-endian PLY，坐标 double，face list uchar/int，可选确定性逐板 RGB。按块写入几何，不裁剪、不合并、不恢复尺度；输入 XYZ 以共用读取器的全部 FP32 原始点按输入顺序导出，包括重复点，绝非采样子集。仅 PLY 自身索引表示范围有限，不限制生成。所有推理保留文件名（含禁用的可选文件）计算前检查；独立 JSON 评价显式 `--export-reference` 时用原始 float64 参考参数输出实体 reference.ply，与评分完全独立；不增加正式 YAML 字段，不为推理/抽样评价输出参考。

## EC-13 接线契约

`rgformer.training.run_training(config=..., output=None)` 解析基础 YAML 与全部阶段，路径遵循 `load_training_config`，构造一次 `TrainingEngine`。先构造 `CheckpointWriter` 独占认领空新目录并记录 run_id，再独占创建 `events.jsonl`，接入同一 `RunLog` 作为训练引擎与真实 checkpoint 回调的事件 sink。`RunLog` 不接触模型、数据库、RNG、匹配或指标计算。`run_created` 记录已解析配置/预算，初始化成功后 `run_start` 补充真实 h0、数据库 ID/S、固定来源与采样种子。每阶段保留实际有效配置与 loss、预算和 reset 状态；update 记录以实际成功 step、原等权窗口归约为准。完整评价事件含逐样本、规则、来源、阈值、实际权重与汇总；只有成功替换后记录 `checkpoint_saved`，不完整评价保留 `evaluation_aborted` 诊断。CSV 及 TensorBoard 只消费对应正式标量事件，全部以 global_update 标识，不改变训练日志频率或正式评价频率。

`RunLog` 逐行严格 JSON（有限数值、UTF-8、UTC 时间、run 内序号），每事件 flush；`updates.csv`、`evaluations.csv` 仅记录训练窗口和完整评价的平坦标量视图；`tensorboard/` 通过 `torch.utils.tensorboard.SummaryWriter` 实际写入 `train/`、`lr/`、`progress/`、`evaluation/`。缺失距离不变为0；未启用 IoU 不写 TensorBoard 标量。缺少 TensorBoard 是明确的启动失败，不能假装日志已成功写入。成功完成前先释放训练索引/恢复 matmul precision，再关闭标量日志；失败/取消保留实际 progress，尽可能追加 `run_failed`，不补抽、不恢复训练、不删除已有权重。无跨文件事务；如果底层写入失败，诊断可能不完整。`train.py` 正常退出0，失败1，KeyboardInterrupt/评价取消130；不新增正式 YAML 字段或 CLI 选项。CPU 诊断真实两阶段训练与 JSONL/CSV、取消保留 last 已实测；TensorBoard 实际事件读回因缺依赖跳过，标量适配逻辑通过测试替身，目标环境验证累计登记。

## 当前重点与继续施工

- 从 EC-310 / v4.1.310 基线接续；下一正式施工轮为 EC-311。以 AGENTS.md 的恢复施工入口为准，先复现再修复，不虚增 EC 或工程版本。
- 原 EC-01 至 EC-309 有效待验、历史实测与既有测试均保留，具体见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md 与 CONSTRUCTION_CHECKLIST.md。
- 正式默认网络参数量为历史 CPU 构造实测 33,642,375；目标默认容量前后向、资源与真实数据学习未验收。
- 按 README §7 / DESIGN §11.2 依次完成目标小容量整网、单样本学习、少量真实对象、默认容量性能、正式随机训练及独立部署。待验项不因本轮 CPU 施工删除或视为通过。
