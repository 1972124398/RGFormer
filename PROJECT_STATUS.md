# RGFormer 项目状态 · EC-158

## 当前基线

- 工程交付版本：**v4.1.158**（第一百五十八轮，EC-158）。
- 正式技术设计 **v4.1.1**、数据契约 **v1.1.1**、整体施工方案 **v3.1**、正式与 smoke YAML 均保持原样。工程版本号不是技术规范修订号。
- 原 EC-91 源码提交 `2e4a9c4712c9e384c9180202eaf8b500a85c6a07`。上一精简包重建 Git 单提交基线，恢复整理形成 v4.1.91 接续基线 `0864100567b51b1e80e87e48afbfaf2563421a02`；其后完成 EC-92 至 EC-122；此前由输入包 EC-122 提交 `0d73e44f01a5296a9b52b0833c30d847200e8170` 接续完成 EC-123。随后在 EC-123 提交 `ba3253ff88701f058beb9d120502fa389d0c6264` 上完成 EC-124。本轮在 EC-124 提交 `187fd2ac21ddec1c1d6d43dec505608442f7205a` 上完成 EC-125。本轮从 EC-125 提交 `b384df18718b44ec501131fa483c91c98d57109d` 接续完成 EC-126。随后从 EC-126 提交 `cb384e09b30916d11b8809fa4fb5c7c9e6e697bd` 接续完成 EC-127。本轮在 EC-127 提交 `9685305072718dc9d1cea89bb05c1609a2bc1634` 上完成 EC-128。本轮从 EC-128 提交 `28d8fbddb0d85cc739d3770769b2d32e836bc72c` 接续完成 EC-129。原始 ZIP 保留完整历史。
- EC-130 接续自 EC-129 Git `28e664f2a252390728b7b028bf333ca6107af4ed`。
- EC-131 接续自 EC-130 Git `0053fef0ebab49eed4226b0f428ea036dfc8551e`。
- EC-132 接续自 EC-131 Git `4065f879c43f8097462630d58f761cea67e2fe84`。
- EC-133 接续自 EC-132 Git `8f40931cf860db16a9de83b20c494a7a57120c4d`。
- EC-134 接续自 EC-133 Git `edc1223420ceec38281d978da8bcd4d58a22aa21`。
- EC-135 接续自 EC-134 Git `1f2a9ce4542fc0c4adfc6e554584ca62460dfb3d`。
- EC-136 接续自 EC-135 Git `62de8089c87b297f39369d9ff911db576d444791`。
- EC-137 接续自 EC-136 Git `868523acb25b1d77348acf3fdbe1e7124dab7d14`。
- EC-138 接续自 EC-137 Git `a8681adc373168bcbd0f51026b80d1ae80123a4b`。
- EC-139 接续自 EC-138 Git `84c0afb77c0fdf5ae51708a047f83585b46e9a97`。
- EC-140 接续自 EC-139 Git `4f385c1f7809fd8f31205823783c69271dfd92ba`。
- EC-141 接续自 EC-140 Git `a223e3cf7af5e4c1eb8bb19ee89dacaf991f3193`。
- EC-142 接续自 EC-141 Git `5357cdc91959c2e94bb57da6a9d6b4f9ca53e0e2`。
- EC-143 接续自 EC-142 Git `104bd18110d391a11a27ea11ec373d31a8f8ddba`。
- EC-144 接续自 EC-143 Git `2c215a277bec002b9e5ae32a035e08818513a00d`。
- EC-145 接续自 EC-144 Git `7b65dc2ae1056f2d82837bfc766f135b64adae53`。
- EC-146 接续自 EC-145 Git `2ea398ac7adecf2b1fe701c6dd9333593c62afb4`。
- EC-147 接续自 EC-146 Git `a728acbc5deadda6425665d7671e1b7ba07b3331`。
- EC-148 接续自 EC-147 Git `f7c4e34c10313e43dd6e23a8ce6ecda863587d84`。
- EC-149 接续自 EC-148 Git `78e2ccb7dfd52ecd2535f2fedb7cd56be0ae24aa`。
- EC-150 接续自 EC-149 Git `816cb76937f3dbdc8e3af182ef2e9976adbd3708`。
- EC-151 接续自 EC-150 Git `c2d25cf6886cad12ec3f4dd2696f2e0c6e093be9`。
- EC-152 接续自 EC-151 Git `9162d679a6b78aca20b4be9398a0915d719adf0b`。
- EC-153 接续自 EC-152 Git `d09ab4f3eaaa6dbff414732167d829ef0372aa3e`。
- EC-154 接续自 EC-153 Git `85677174b785c39b10f7cb24bd102aa874c81e22`。
- EC-155 接续自 EC-154 Git `dc56edba06ec2e81603cc0ad07434fe90cca0484`。
- EC-156 接续自 EC-155 Git `8707f3abffeb1a0cdbe5f378a78d10911391db7b`。
- EC-157 接续自 EC-156 Git `10ba18701083fd44119f9cbd4904477f2d58bf2f`。
- EC-158 接续自 EC-157 Git `d096d4a980661023454d7d37692c2ea291a794e5`。
- 用户要求一轮只完成一个 EC，交付完整 ZIP；按实际依赖划定功能闭环，不恢复旧固定轮数制度。未具备的验证集中登记在 `DEFERRED_VALIDATION.md`。

- EC-158 修复 DESIGN §8.4 阶段余弦退火中 1+cos(πu) 在末端消减有效位、以及先计算半个学习率范围引起的提前下溢。实际 ηmax=.02、U=10**9、W=0、k=U-1、min_lr_ratio=0，旧值为0，新值约4.9348022104e-20；合法极小 host 学习率的部分可表示结果也不再被半范围提前舍入消除。正式调度按整数 elapsed/duration 与 remaining/duration 分段计算半角正弦平方，在接近峰值处保留下降量，在接近下限处保留剩余量；先计算无量纲系数再乘 ηmax。准确保留峰值、阶段末下限、单 update、warmup、模块倍率及实际成功 update 编号，准确中点使用存储 binary64 标量的有理数计算，一阶段至多一次。不改变 AdamW、FP32 参数/状态、Weight EMA、正式配置、网络与文件 schema。新增2项功能测试；完整 tests.training_engine 51项（50通过、1目标CUDA BF16跳过、0失败/错误，18.053秒），含真实小容量多阶段训练及冻结/解冻 EMA。长预算末端测试直接进入原生 AdamW 的单次真实参数更新，并非实际执行十亿次 update。普通调度的末位舍入可不同；不承诺所有 host 极端输入正确舍入或设备原生 AdamW 对任意极小 LR 的可表示性。目标 Windows/CUDA、真实工业学习及所有既有待验集中完成。
- 历史 EC-157 将正常系数 Weight EMA 的 FP32 存储位模式判定前置：完全相同的有限非零端点及 +0/+0 工作块直接返回，不构造浮点插值、不压缩整数候选、不写回；有限不同且至少一端非零的行直接走原同指数、跨指数、异号局部及精确 radix 内核。只有存在 NaN/Inf 或含 -0 的零对时才保留原完整工作块形状的原生 lerp/乘加，按位选取例外值，避免改变标量/向量化后端的符号零行为。独立大状态依然逐 tile 遍历，完全恒值的多状态 pack 不回写 owned shadow；冻结但 raw 与 shadow 不同的行继续按真实全局调度更新，不按 requires_grad 跳过。极端主系数、decay=0、warmup、非浮点 buffer、既有精确算术及外层262144元素工作块不变。新增2项功能测试，41项直接相关 CPU 回归全部通过（10.269秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。同一262144元素合成权重块 CPU 配对中位耗时（ms，旧→新）：恒值 8.345→1.899，全部近距离扰动 21.277→17.314，每8行1行扰动 8.601→7.970；三组新旧位模式一致。仅为局部合成 CPU 输入，不代表整网、CUDA 或真实学习收益。目标设备前置判定的额外同步、例外比例、跨设备打包与默认容量资源/真实工业训练统一待验。
- 历史 EC-156 将 Weight EMA 的分类掩码、候选索引、原生浮点中间量及跨设备/异精度 raw 转换纳入独立的 262144 元素外层工作块；原同指数/局部跨指数/精确 radix 工作块保持不变。连续状态使用一维视图分片，非连续状态沿逻辑维递归 narrow，不复制完整状态、不替换 shadow 存储。有限输入仍按实际 binary64 decay 和存储 FP32 端点执行原精确舍入，保留非有限传播、符号零、warmup、更新频率、整数 buffer、pack 和独立快照语义。默认网络 33642375 参数，没有单个状态超过外层上限，因此不声称默认容量提速。实际合法扩宽构造 decoder.ffn.hidden_dim=2048 含18个524288元素状态，共9437184元素；真实首层 gate.weight 的单次外层工作范围524288→262144（两个块），合成 raw 扰动下与原未分块数值内核逐位一致。新增2项 CPU 功能测试，直接相关39项全部通过（8.891秒），含实际默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、跨设备传输、FTZ、分块同步与实际峰值/吞吐、真实工业训练和全部累计待验统一完成。
- 历史 EC-155 补齐正常 decay 下异号 FP32 凸组合的全区间舍入缺口。实际默认 decay=.999、shadow/raw 位模式0x173cd541/0x9498fdfb 时旧结果0x173ca3b1，新值及独立参考0x173ca3b0；另一默认算例0x45c66d56/0xcab13046 从0x44064cef恢复为0x44064cf3。异号有效指数差≤8的有限非零端点对（允许一端为零）复用两字整数乘积和共享最终格点舍入，对齐后距离为两端幅值之和，严格小于2**33；先判定跨零方向、精确幅值下界及分数 half/sticky，再一次 nearest-even 写回。真正抵消为+0，非零残差舍入为零保留其符号。若抵消后需低于局部正规网格的更细格点，则由原端点的精确 radix 归约恢复；有效指数差>8的异号行与原宽同号行共享原4096行通用 radix 工作块，局部工作块最多65536行。移除原异号近抵消/极小结果候选带的依赖，保留同号、极端主系数、非有限传播、零对原约定及 decay=0 直接复制。不增加设备 FP64、持久状态、配置或部署 schema，不改正式 EMA 公式、AdamW、原位影子、pack、调度及独立快照。新增2项专项，37项直接相关 CPU 功能回归全部通过（6.253秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、跨设备、异号候选及 finer 回退工作区和同步、整网资源、真实工业学习与全部累计待验统一完成。
- 历史 EC-154 将 EC-153 尚存的同号跨 binade 首次相邻更新修复推广至全部跨指数有限端点。实际默认 decay=.999、shadow/raw 位模式0x3c059ffb/0x3cdf5d23 时旧结果0x3c05f023，新值及独立参考0x3c05f022；跨9及10个有效指数的默认 decay 算例亦修复。有效指数差≤9的行以较小指数为局部整数单位，对齐24位尾数，复用两字 radix-2**30 精确乘积、整数商及分数 half/sticky；下降方向保留1-r，按最终指数选择输出格点并一次 nearest-even 写回，包括次正规/正规过渡、进位和正负方向。更宽指数行复用原精确 radix 核。局部跨指数整数工作块最多65536行、宽指数及原异号候选最多4096行；原同指数262144行工作块、极端主系数、非有限传播及零对约定保留，不重复归约已修复行。不新增设备 FP64 或持久状态，不改变正式 EMA 凸组合、原位影子、pack、调度、独立快照、AdamW、配置或部署 schema。新增2项专项，35项直接相关 CPU 功能回归全部通过（8.383秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、跨设备、额外候选压缩/工作区和整网资源、真实工业学习及全部累计待验统一完成。
- 历史 EC-153 将 EC-152 的同号同 binade 首格点修复推广至全部合法更新距离。实际 decay=.99、shadow=1、raw=1+150*2**-23 时旧位模式0x3f800001，正确及新值0x3f800002；decay=.9、raw=1+15*2**-23 时旧0x3f800002、新0x3f800001。使用实际 binary64 较小系数的精确整数比、FP32 存储格点距离与两字 radix-2**30 乘积，联合整数商、guard/sticky 和最终格点奇偶，一次 nearest-even 写回正常及次正规同指数行。按需压缩并分块，每个整数算术工作块最多262144行，不对同指数已修复行再次执行原4096行精确 radix 核；跨 binade 首格点、原近抵消/极小、极端主系数、非有限传播与零对语义保留。保持正式 EMA 凸组合、FP32 原位状态、pack、调度、独立快照及部署 schema，不新增设备 FP64 或持久状态。新增2项专项，直接相关33项 CPU 测试全部通过（4.900秒），含实际 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、额外压缩/索引及实际资源、真实工业学习与全部累计待验统一完成。
- 历史 EC-152 修复正常 decay 下同号 FP32 插值的首次半间距误判：decay=.99、shadow=1、raw=1+50*2**-23，旧结果1，新结果1+2**-23；decay=.9、shadow=1、raw=1+5*2**-23，旧结果1+2**-23，新结果1。跨 binade 算例 decay=.99、shadow 位模式0x3f7ffff4、raw 0x3f800013，旧结果0x3f7ffff4、新结果0x3f7ffff5。正常系数路径对有限同号同 binade、精确修正量不超过一个格点间距的行，利用实际 binary64 较小系数的整数比与 FP32 存储尾数距离，直接判定半间距及 nearest-even 奇偶，按位恢复主端点或朝远端的相邻值。跨 binade 且原结果在主端点一相邻值内的有限同号候选，并入原近抵消/极小结果掩码，复用每块至多4096行的精确 radix 核。同 binade 正常局部修复不需要 radix 或浮点乘积；原极小路径仍可复用精确核。其余非候选、原 EC-151 特殊端点、非有限传播、正式 EMA 公式、FP32 影子原地存储、pack、调度及部署 schema 保持；不增加设备 FP64 或持久状态。新增2项专项，直接相关31项 CPU 回归全部通过（5.940秒），含真实 RGFormer 默认 EMA 多阶段冻结/解冻。目标 Windows/CUDA、FTZ、实际候选率/工作区及真实工业学习与全部累计待验统一完成。
- 历史 EC-151 修复合法 decay 接近 0 或 1 时，原 FP32 主系数舍入为 1、正常量级凸组合丢失可表示更新的问题。decay=2**-25、shadow=-1、raw=1，以及 decay=1-2**-25、shadow=1、raw=-1，旧值均为1，正确值及新值均为1-2**-24（0.9999999403953552）；负向对称。以实际 host 主系数是否达到 FP32 的 1 舍入中点选择异常路径，覆盖 binary64 补数本身舍入到中点的窄区间。将 EC-147 极小 decay 预筛对称推广至两个主端点，使用实际存储 FP32 指数及严格相邻半间距界保留可证明不变的行；在较小系数不超过2**-25时额外排除同号同 binade 或较小远端的必然不变行。剩余有限候选由原 binary64 系数/FP32 端点 radix 核一次 nearest-even 写回，每块至多4096行。同步修复该核在部分分母位数和最大端点指数下第三 scatter 地址越界（即使第三字为零也必须合法）；分配同时满足值域及地址上界，最宽仍47个 limb。默认 decay=.999、原普通路径、非有限传播、FP32 影子存储、pack、调度及部署 schema 不变，不新增设备 FP64 或持久状态。新增2项 CPU 功能测试，直接相关29项全部通过（含真实默认 EMA 多阶段网络回归，4.296秒）。目标 Windows/CUDA、FTZ、实际候选及资源、真实工业学习与全部累计待验统一完成。
- 历史 EC-150 修复原双字补偿即使通过公共指数跨度检查，仍可能因第三个低位被舍弃而错误选择正常 FP32 中点邻值的问题。在 decay=2**-72*(1+2**-25+2**-48)、shadow=2**72、raw=-1+2**-24 时，原结果为3*2**-25（8.940696716308594e-8），正确值为3*2**-25+2**-47（8.94069742685133e-8）；负向对称，2**-73 至 2**-75 的系数亦复现。将原有限近抵消候选及极小结果候选统一交给 EC-147 的精确 binary64 系数/FP32 存储端点 radix 整数归约，一次 nearest-even 恢复；合并候选压缩，精确工作块上限4096行，移除旧 EMA 私有双字系数拆分和近抵消近似归约路径；极小 decay 预筛复用相同候选写回入口。普通 lerp/乘加、非有限传播、候选带、正式配置、FP32 影子存储、原地状态、调度及 pack 不变；无设备 FP64 或持久状态增加。新增2项，直接相关27项 CPU 测试全部通过（unittest 4.815秒），含真实默认 EMA 多阶段网络回归。目标 Windows/CUDA、FTZ、候选率和实际资源、真实工业学习及全部累计待验集中完成。
- 历史 EC-149 修复正常 decay 的异号近抵消候选在既有公共指数跨度保护失败时，错误退回原舍入乘加的问题。实际 decay=2**-100*(1+2**-25)、shadow=2**100、raw=-1+2**-24 时，旧值2**-24、新值3*2**-25（约5.96046448e-8→8.94069672e-8）；当系数再含2**-48 尾项时，极远补偿项决定正常 FP32 中点的舍入方向，新结果3*2**-25+2**-47。仅对原有限近抵消候选且既有双字补偿未通过安全检查的行（以及原 EC-148 极小结果候选）复用精确 binary64 系数、FP32 端点位模式和 radix 整数归约，一次 nearest-even 写回；保留原候选带、普通路径、通过安全检查的非极小双字补偿、极小 decay 专用路径、非有限传播、状态调度与 pack。共用原候选压缩及最多4096行精确工作块，不增加设备 FP64 或持久状态。新增2项、直接相关25项 CPU 测试全部通过（5.405秒），含真实默认 EMA 多阶段网络回归。目标 Windows/CUDA、FTZ、资源、真实工业学习及累计待验统一完成。
- EC-148 修复正常 decay 下 Weight EMA 极小凸组合的物理 FP32 提前舍入。令 u=2**-149，decay=.3、shadow=-10u、raw=5u 时旧结果0、新结果u；默认 decay=.999、shadow=-8089677u、raw=14443881u 时旧结果-8067144u、新结果-8067143u。对初始或既有补偿后绝对值不大于2**-125的有限候选，复用 EC-147 的精确 binary64 系数与 FP32 位模式整数归约，一次 nearest-even 写回。原正常尺度 lerp、异号补偿、非有限传播、极小 decay 路径、调度及影子存储保持；原全状态候选压缩合并，候选内分流，精确工作块最多4096行；不增加设备 FP64 或持久状态。新增2项，直接相关23项 CPU 测试全部通过（22项优化器2.677秒，1项真实网络9.716秒）。CUDA/FTZ、实际资源、真实工业学习和全部旧待验集中验证。

- EC-147 修复合法极小 Weight EMA decay 在转换为 FP32 标量时提前下溢、使可表示的历史权重贡献错误丢失的问题。实际输入 decay=2**-160、shadow=2**100、raw=0，旧结果0，新结果2**-60。仅当 0<decay<2**-126 时启用异常路径；以已存储 FP32 位模式和实际 Python binary64 配置系数的精确整数比，在设备内计算 raw+decay*(shadow-raw)，最后一次 nearest-even 恢复 FP32。利用指数与最小相邻 FP32 半间距的严格界排除无舍入影响的非零 raw，仅对剩余有限候选每4096行处理；复用共享 radix-2**30 舍入内核，最多47个 limb，不增加设备 FP64、持久状态、网络参数或配置。默认 decay=0.999、正常系数、原非有限传播、warmup/全局调度、整数 buffer 复制、原地影子存储及独立 raw/EMA 快照保持。新增2项专项，实际优化器和真实模型 EMA 相关21项 CPU 测试全部通过。目标 Windows/CUDA、FTZ、实际资源、真实学习及全部既有待验集中验证。

- EC-146 修复已加权 Plate 与 EOS 分别恢复为物理 FP32 后再相加造成的假零或额外量化单位。在原 EC-145 的真实双板 N+1 算例中，Plate 实际样本贡献为0.625u，EOS 贡献为ln(2)u（u=2**-149），旧总损失2u，按联合归约应为1u；另一单板算例的0.25u与Softplus(-1)u分别舍入为0，联合后恢复为u。新版利用原 Hungarian CPU 已选代价及实际存储阶段 Plate 权重预筛，仅对可能处于极小总损失带的样本，保留两项独立的2**-160工作单位并在总和后一次恢复FP32。单板单位权重也可收集私有工作值；EOS 极负尾部复用原二进制恢复，普通未加权指标与小阶段权重的乘积先在工作单位形成。原公开组件/未加权样本日志、匹配矩阵、D4/Hungarian、N+1 自身历史、解析 VJP、正常样本和非有限拒绝保持。新增1项独立专项并更新原真实网络回归；完整监督模块64项（63通过、1目标CUDA BF16跳过、0失败/错误）。目标设备、真实工业学习及全部既有待验集中验证。

- EC-145 修复选中板件代价先按物理 FP32 逐板舍入、再求样本均值造成的假零或额外量化单位。默认阶段 Plate 权重1.0 的双板算例中，实际代价分别为0.25u、1u（u=2**-149），旧逐板存储[0,u]的均值为0，正确样本均值0.625u应舍入为u；新版在原匹配后2**-160工作单位内先归约选中角点与厚度项，再独立恢复未加权样本指标和阶段加权值。多板样本及单板非单位阶段权重均可经原 CPU 预筛进入恢复；普通样本、单板公开指标、FP32 匹配矩阵、D4/Hungarian 选择、各公开组件代价、原解析 VJP 和完整自身历史不变。新增2项通过，完整监督模块63项（62通过、1目标CUDA BF16跳过、0失败/错误）。目标设备、真实数据及全部旧待验集中验证。
- EC-144 修复实际 D4/Hungarian 板件匹配中极小角点代价与厚度代价分别舍入再求和引起的假零、假非零和错误配对。复用 EC-138 已有候选压缩与四角二进制工作均值，在 2**-126 工作单位内合并由实际存储厚度差及 beta/h0/厚度权重计算的径向代价，最后恢复联合 FP32 代价。仅有限正贡献且两项物理代价均低于原 2**-125 风险带的候选进入；原严格 D4 角点最小不变，原角点 FP32 并列时仅在并列中比较联合代价，联合仍并列保留首最小。原矩阵分块、全局 Hungarian、三字段组件指标、既有解析 VJP、阶段权重、完整 N+1 自身历史、模型和配置不变。两块实际正常尺寸板件的非对应代价约 .35u+.35u（u=2**-149），旧矩阵全零恢复为对角1u、非对角0，真实匹配 [0,1]→[1,0]；另 .55u+.55u 从错误2u恢复1u。真实双板 FP32/CPU BF16 checkpoint 的两个独立组件指标均0、联合 Plate 指标恢复1u，原未舍入阶段加权值与中心/厚度预测头梯度通过。新增2项通过，完整 tests.set_supervision 分组61项（60通过、1目标CUDA BF16跳过、0失败/错误；13.556+25.445秒）。不宣称全域正确舍入、真实工业发生率或性能收益，目标设备及全部旧待验统一验证。

- EC-143 修复合法极小阶段 Plate 权重经过 N 板均值及四角均值时提前舍入、使选中角点径向梯度出现假零或假非零的问题。仅当实际存储 FP32 阶段权重/(4N)低于最低正规值且选中几何存在梯度时，保留原 D4 选中的 live 角点差和已有宽范围工作单位，在二进制尾数/指数中联合计算上游、阶段权重、板数、四角权重及径向方向，最后一次恢复各物理角点差的 FP32 VJP。前向、未加权日志、D4 首最小、Hungarian、既有厚度联合 VJP、自身预测历史、网络和配置不变。两板法向偏移±.2、阶段权重5u（u=2**-149）时，每角原梯度0恢复为±u，经原 FP32 角点求和的中心梯度为±4u；单板偏移.012、beta=.02、阶段权重3u时，原每角假非零梯度恢复为0。真实双板 RGFormer 的 FP32 中心预测头偏置梯度恢复为-8u，FP32 与 CPU BF16 checkpoint 均通过。新增2项通过，完整 tests.set_supervision 分两组执行59项（58通过、1目标CUDA BF16跳过、0失败/错误；11.869+22.033秒）。不宣称整个几何/网络梯度在次正规区正确舍入；后续 FP32 求和、FTZ、真实数据学习和实机资源集中待验。

- EC-142 修复合法极小阶段 EOS 权重在 ADD 组均值及 EOS 半权重反向中提前舍入的问题。仅当实际存储 FP32 EOS 权重/(2N) 低于最低正规值且 logits 有梯度时，在二进制工作单位联合计算上游、阶段权重、组系数和既有 Softplus 斜率，最后恢复 FP32 梯度。保持平衡 BCE 前向、原阶段加权值、未加权日志、Plate/D4/Hungarian、自身预测历史和默认配置不变。两个 ADD 和终止 EOS 的零 logits、阶段权重5u（u=2**-149）时，原 logits VJP [0,0,-u] 恢复为 [u,u,-u]；实际双板 RGFormer 的 FP32 EOS 预测头偏置梯度为 +u，CPU BF16 checkpoint 同样通过。新增2项通过，完整 tests.set_supervision 57项（56通过、1目标CUDA BF16跳过、0失败/错误，30.622秒）。目标设备次正规/FTZ、完整实机与真实数据学习集中验证。

- EC-141 修复合法极小阶段 Plate 权重在多板均值反向中提前下溢、后续厚度归一化本可恢复的梯度被错误归零的问题。仅当实际存储 FP32 阶段权重/板数低于 FP32 最低正规值、厚度项启用且选中厚度差有梯度时，通过私有解析 VJP 在二进制工作单位中联合计算上游梯度、阶段权重、板数、厚度权重、h0 与径向斜率，最后恢复物理梯度。原前向加权 loss、未加权日志、D4/Hungarian、公开匹配接口、角点 VJP、原自身预测历史及跨步图保持；普通权重与禁用/冻结厚度仍走原路径。两板实际匹配的厚度 VJP 从 [0,0] 恢复至 [±8.271806125530277e-25]，前向加权值 1.654361342202596e-26 不变。新增2项通过，完整 tests.set_supervision 55项（54通过、1目标CUDA BF16跳过），包括真实双板 RGFormer FP32/CPU BF16 checkpoint 与厚度预测头反向。目标设备FTZ、资源、真实工业学习及全部累计待验集中验证。

- EC-140 修复 EC-139 仍使用已舍入厚度代价进入阶段 Plate 权重的数值缺口。保持公开 FP32 代价矩阵、全局 Hungarian、D4 首最小、匹配后物理代价及未加权日志；仅复用有效存储 FP32 阶段 Plate 权重>1、原样本均值处于极小风险带的匹配后工作区，将实际存储厚度差、h0、beta 与厚度权重的二进制尾数/指数直接恢复至2**-160工作单位，与原角点工作单位或未恢复伴随项合并，样本均值及阶段乘法后一次恢复物理量。未增加矩阵计算、设备同步、FP64 生产运算或持久状态；原解析厚度与角点 VJP、完整跨步梯度不变。普通板厚 .04/.0425、h0=.01、beta=.02、厚度权重2**-149、阶段 Plate 权重2**100 的实际单板旧加权项0→约4.2632592e-16，独立 binary64 参考约4.2632589e-16，原/新厚度 VJP 均约1.7763568e-13。新增2项通过，完整 tests.set_supervision 53项（52通过、1目标CUDA BF16跳过），包含真实双板 RGFormer FP32/CPU BF16 checkpoint 的全零存储匹配成本、非零实际加权 loss 与厚度头梯度。目标设备FTZ、资源及真实工业学习和全部累计待验集中验证。

- EC-139 修复 EC-138 恢复后的极小 D4 角点均值仍可能在阶段 Plate 权重之前舍入为零或丢失有效位的问题。保持公开 FP32 代价矩阵、Hungarian、D4 首最小、匹配后 per-pair 代价及未加权日志不变；仅当有效存储 FP32 阶段权重>1、选中样本代价均值处于原极小风险带时，从原已恢复的选中四角差保留 2**-160 工作单位，合并已有存储厚度代价、样本均值和阶段权重后恢复物理量。利用已传至 CPU 的 Hungarian 选中代价作保守预筛，不新增设备同步；工作量限于匹配后 O(N)，原 live VJP 与完整跨步梯度不变。普通 beta=.02、单板真实几何的旧加权项0→4.440891569105034e-16，与独立存储参数参考一致，中心 VJP 原/新相同。真实双板 RGFormer FP32/CPU BF16 checkpoint 的全部存储匹配代价为0时，恢复实际非零 Plate 加权损失及原中心/旋转预测头梯度。新增2项通过，完整 tests.set_supervision 51项（50通过、1目标CUDA BF16跳过）。目标设备FTZ、实际资源、真实数据学习和全部累计待验集中验证。

- EC-138 修复 D4 四角径向 SmoothL1 代价在物理 FP32 次正规范围内先逐角舍入再平均产生的假零或错误末位。对原均值低于2**-125的有限非零候选，按原已恢复的角点差和存储 beta，以二进制工作单位计算各径向项，按原 opposite-pair D4 顺序归约后一次恢复物理量；匹配矩阵、选中重算共用校正值，原 live VJP 不变。正常长宽及默认 beta=.02 的极小旋转/平移合成例中，四角真实代价约[.49,.49,1.49,1.49]u，旧均值0→1u（u=2**-149），两板 Hungarian 从错误对角配对恢复正确交叉配对；真实双板 RGFormer 的加权 Plate 项0→2**-50，中心/旋转预测头梯度通过。新增2项通过，完整 tests.set_supervision 49项（48通过、1目标CUDA BF16跳过）。目标设备FTZ、近舍入中点、候选同步与资源、真实数据及全部累计待验集中验证。

- EC-137 修复 D4 角点距离进入 FP32 次正规及最低正规 binade 时先舍入范数再计算径向 SmoothL1 的代价和 VJP 偏差。对有限非零且原距离低于2**-125的候选，使用2**-126公共单位；二次区直接计算三分量平方和/(2 beta)，线性区先在工作单位扣除 beta/2，再恢复物理量。匹配后直接应用 g*delta/beta 或 g*delta/||delta||，保留普通及宽角点路径、原D4/Hungarian/Plate/EOS公式及完整跨步图。实际中心差(u,-u,u)、u=2**-149、beta=2u 时中心梯度绝对值0.5773502588→0.5；beta=3u 时代价1u→0（精确半单位最近偶数舍入），中心梯度绝对值0.3849001825→0.3333333433。新增2项通过，完整 tests.set_supervision 47项（46通过、1目标CUDA BF16跳过），包括真实双板 RGFormer FP32/CPU BF16 checkpoint 的加权总损失及中心头反向。普通 beta 的无梯度矩阵不增加本轮候选计算；目标设备FTZ、资源及全部旧待验统一验证。

- EC-136 修复 D4/Hungarian 中相对角点提前舍入造成的薄板几何差异丢失。对有限、半尺寸可精确表示、原局部乘积尺度为正常 FP32 的近零角点差分量，从实际存储中心及四项有符号旋转轴×半尺寸联合精确归约，一次舍入至 FP32；普通、同一局部因素同角点、轴对齐精确局部项及既有宽分量路径保留。实际45°旋转薄板宽度约1e-5、相差9.094947017729282e-13，匹配代价0→1.033975686805194e-23，宽度 VJP 0→-2.2737367544323206e-11；两板错配恢复为正确全局配对。矩阵及匹配后重算共用内核，原解析梯度和正式 D4/Hungarian/Plate/EOS 定义保持。新增2项通过，完整 tests.set_supervision 45项（44通过、1目标 CUDA BF16 跳过）；含真实双板 RGFormer FP32/CPU BF16 checkpoint 训练损失和预测头梯度。目标设备及全部旧待验统一验证。

- EC-135 修复匹配后 Plate 样本均值在阶段权重前的提前下溢。多板、非单位有效 FP32 权重、有限正峰值且原均值低于 FP32 最低正规值时，将实际匹配代价转换到二进制工作单位，先归约均值并乘阶段权重，最后恢复物理单位；原未加权日志、普通路径、匹配与解析 VJP 不变。真实 D4/Hungarian 两板代价 [2**-149,0]、权重 2**100 的加权项 0→8.881784197001252e-16，中心 VJP 与旧 live 图逐位一致。新增2项通过，完整 tests.set_supervision 43项（42通过、1 CUDA跳过），包括实际双板 RGFormer FP32/CPU BF16 checkpoint 的总损失和反向。目标环境及全部旧待验统一验证。

- EC-134 修复平衡 EOS BCE 的极小组均值及阶段权重提前下溢。全部带符号 BCE logits < -80 且未加权或加权值处于4倍 FP32 最低正规值以下时，以最大带符号 logit 为公共参考，归约相对指数并保留二进制工作单位；分别恢复未加权日志与真实加权 EOS 项，不再对已舍入为零的日志值乘阶段权重。普通路径、原解析 VJP、ADD/EOS 平衡、Hungarian、Plate/EOS 两项监督及完整跨步梯度保持。合成 [-103.5,+103.5] 的未加权 BCE 从0恢复至2**-149；[-110,+110]、权重1e30 的 EOS 监督从0恢复至约1.688912e-18。新增2项测试通过，完整 tests.set_supervision 41项（40通过、1目标 CUDA BF16 跳过），含实际两板 RGFormer FP32/CPU BF16 checkpoint 的阶段加权 loss 和反向。目标设备 FTZ、极端舍入边界、实际资源和全部旧待验统一验证。

- EC-133 将历史关系的 FP32 投影补偿从整段历史的稠密计算改为候选筛选、按原行号压缩及最多4096行的补偿工作块；无候选直接返回原 live 点积，精确三/六乘积回退跨块仅再压缩一次。保留 EC-73/127–132 的候选判定、TwoProduct/TwoSum、宽跨度与次正规一次舍入、非有限传播、原双线性 VJP、正式七维关系和完整跨步梯度。实际合成历史6个长度的原/新七维输出逐位一致；8192、32768板前缀局部 CPU 中位耗时分别13.032→6.233ms、44.918→23.808ms，16板1.501→1.633ms略慢。新增2项、直接相关23项 CPU 功能测试全部通过（29.499秒）。目标 CUDA 候选压缩同步、峰值资源与实际吞吐/学习、全量回归集中待验，不承诺整网加速。

- EC-132 修复 Decoder 历史法向投影在有限异号近抵消、第三项超共同单位跨度且既有主导乘积互抵快捷路径不能证明结果时退回普通点积的问题。复用 EC-130/131 设备内三/六项精确二进制归约与4096行分块，不丢弃决定最近偶数舍入的微小第三项。实际6D法向与正常尺度中心构成的两条法向距离约 2.98023224e-8→5.33120144e-8，与独立 Fraction 最近偶数参考一致；新增2项、直接相关21项 CPU 测试全部通过（12.146秒）。保留普通和既有已证明的快捷路径、原 live 双线性 VJP、正式七维关系、模型参数、训练监督、生成、评价与配置。目标 CUDA/FTZ、长历史资源、全量回归及真实学习集中待验。

- EC-131 修复 Decoder 历史法向投影中多个独立 FP32 乘积下溢、错误舍入及假零：在有限小和/原异号近抵消候选中识别实际存储非零因子与最低正规边界乘积，并在已选补偿结果接近次正规边界且乘积格点足够细时，复用 EC-130 设备内整数精确归约，将三项或含中心尾字的六项共同一次 nearest-even 舍入。统一候选压缩与4096行工作块；通过无保存张量的数值选择 VJP 直接传递原 live 双线性导数，避免校正结果再加浮点零。实际6D法向及正常FP32中心分量构成的合成算例，两条历史法向距离 0→2**-149，中心 z 合计梯度 0→±2；新增2项、直接相关18项 CPU 测试全部通过（18.308秒）。正式七维关系、参数、监督、生成、评价与配置保持。CUDA、后续 abs/MLP/SDPA 的 FTZ 与 BF16 表示边界、全量回归及真实数据/资源集中待验。

- EC-130 修复 Decoder 历史法向投影在有效中心差低字超出原共同单位跨度时的假零和错误残差：对原有限异号近抵消、有效中心尾字且有界联合补偿不可用的候选，按实际存储 FP32 位模式在设备内用 19 个 radix-2**30 整数 limb 精确归约六项乘积，按 nearest-even 一次写回 FP32；每块最多4096候选，普通/有界联合/无尾字宽跨度原路径、live 双线性 VJP 和正式七维关系保持。实际6D法向、历史中心差两条投影 0→5.578088859482432e-31，中心梯度恢复；新增2项、相关15项 CPU 定向测试全部通过，另有1500组独立有理数位模式对照及5组边界算例一致。CUDA 不可用，候选 nonzero 引入设备同步的实际代价、次正规/FTZ、真实长历史与全量回归集中待验；全部旧待验保留。正式技术/数据/施工规范、模型参数、训练监督、评价及配置不变。

- EC-129 修复真实 6D 法向与正常尺度历史中心差中两项主导乘积高字互抵、低字不等，第三项超原安全共同单位跨度时的假零。只在原有限异号候选、恰一项超跨度、主导高字互抵、无有效中心差尾字贡献且恢复结果为严格高于最低正规值的有限 FP32 时使用两主导低字的精确和；第三项不足以改变该正规结果的舍入。实际两条法向关系 0→2.665600717932648e-8，恢复中心与旋转 VJP。新增2项及直接相关5项定向测试全部通过；模块回归触及40秒子进程时限，待统一重跑。正式模型、七维关系、训练监督、评价和配置保持不变；全部累计待验保留。

- EC-128 修复 Decoder 历史三维法向点积在宽指数跨度下的假零：对于已有有限异号近抵消候选，仅当恰有一个非零乘积超出原共同单位的安全指数跨度，并且另两个主导乘积的高字、低字分别精确互为相反数时，直接保留第三个乘积的原物理单位 FP32 值；存在有效 EC-127 中心差低字贡献时不启用该独立恢复。真实 6D 法向与正常尺度中心构成的两条法向距离从0恢复为5.84905010392065e-25，中心 VJP 从0恢复为有符号法向。独立 Fraction、轴置换、正负、真零、CPU 次正规第三项、真实 BOS/ADD 两头关系 MLP 与 FP32/CPU BF16 checkpoint 通过。新增2项通过，相关87项（84通过、3 CUDA跳过）。正式七维关系、模型参数、训练监督、评价和配置不变；全部累计待验保持。
- EC-127 修复 Decoder 历史关系中 FP32 中心相减的舍入低字丢失：保留原 live 中心差、距离及法向夹角特征，幅值有序 FastTwoSum 恢复差值低字；仅在现有近抵消安全候选内，将低字的法向乘积与高字点积的补偿余量在共同二进制单位内合并，再恢复物理量并取 abs。原实际关系特征 0→1.053671194739536e-8，零中心梯度恢复为有符号法向；另一合成例中已补偿点积 -3.971516449041701e-9 的符号修正为 +1.4495793634043035e-16。独立 Fraction 参考及实际 BOS/ADD、FP32/CPU BF16 checkpoint 的两头关系 MLP 梯度通过。新增2项通过，直接相关85项（82通过、3 CUDA跳过）。正式七维关系、模型参数、训练监督、评价及配置不变；全部累计待验保持。
- EC-126 修复 CPU float64 三轴欧氏距离的次正规中间舍入：普通尺度保留原 NumPy hypot；仅对原结果落在次正规或最低正规 binade、且三轴均非零的候选，将实际存储坐标化为最小次正规单位的整数，平方和后整数开方、精确判定舍入方向，一次写回 float64。实际中面 Q=1→0，参考直径及其容差 4u→3u（u=2**-1074）；独立 Decimal 参考及有/无剪枝、分块验证通过。新增2项通过，直接相关81项（80通过、1 CUDA跳过）。正式网络、训练、评分公式及配置不变；全部累计待验保持。
- EC-125 修复 CPU float64 PLY 中面及实体角点的完整世界坐标抵消：原向量化导出保留为普通路径；对近抵消、次正规及非有限中间结果的候选坐标，按原存储中心、旋转列轴和完整尺寸（精确乘1/2）联合二进制整数归约，一次舍入。实际二进制 PLY 中面 x=0→-1.3322676295501878e-17，实体 +n 一侧 x=4e-18→-9.322676295501878e-18，与独立 Fraction 参考一致。新增2项通过，直接相关79项（78通过、1 CUDA跳过）。保持原网格顶点/面索引、着色、JSON、模型、训练和评价规则；全部累计待验保持。
- EC-124 修复共享 float64 补偿内核在宽指数跨度及最终次正规舍入时提前丢失乘积低位的问题。仅对已选风险候选，使用有限 float64 操作数的精确二进制整数归约并一次舍入；通常尺度仍用原 TwoProduct 与 fsum。实际合成完整中面 Q=0.5→0.25，材料 IoU=2.1e-322→0，与独立 Fraction 参考一致。新增2项通过，直接相关70项（69通过、1 CUDA跳过）。正式模型、训练监督、评价公式、积分规则及配置不变；真实数据与全部累计待验保持。
- EC-123 修复 CPU float64 评价相对旋转系数的舍入余量在窄相位丢失的问题：按目标块保留非共享轴的相对旋转高字和残差字，精确共享/反向轴身份不变；近残差候选把实际局部点与相对旋转两字的乘积、中心投影两字及有符号半尺寸联合补偿归约。板级、点 tile 下界保守包含两字，筛选/分块同步保留。实际合成真实接触中面 Q=0→0.5，PCG64 材料首覆盖 IoU=0→0.005013995964805758，与独立 Fraction 参考一致。新增2项通过，相关68项（67通过、1 CUDA跳过）。正式模型、训练监督、评价规则及配置不变；目标资源、真实数据和全部历史待验保留。
- EC-122 修复 CPU float64 中心投影舍入余量未传入窄相位的问题：实际评分按目标块保留原中心投影高字及其残差字；有符号单位轴使用原中心差低字，其他轴联合补偿中心差高/低字的实际旋转乘积减去已存高字。双向中面距离及材料首覆盖近残差候选共同使用中心两字、局部投影及有符号半尺寸，包括原单位轴路径；板级和点 tile 筛选界向外包含该残差，目标筛选/切片同步保留残差字。合成不相交板实际 Q=1→0、材料 IoU=4.345262508051067e-19→0，旋转轴乘积低字及独立 Fraction/PCG64 参考验证通过。新增2项通过，相关66项（65通过、1 CUDA跳过）。正式模型、训练监督、评价规则及配置保持不变；未测目标资源、真实数据及全部历史待验。

- EC-121 修复 CPU float64 评价源/目标中心坐标相减的低字丢失：共享 `_local_transform` 在近抵消中心投影候选内，以幅值有序 FastTwoSum 恢复原中心差的带符号低字，与高字的实际旋转乘积共同补偿归约；零尾字和普通非候选保留原路径。实际合成薄板 C/Q/F=1→0、mean_distance=0→6.133173666733497e-19、材料 IoU=0.49854651162790703→0，与独立 Fraction 参考一致。新增两项通过，相关64项（63通过、1 CUDA跳过）。正式模型、训练监督、评价规则、配置及既有积分保持不变，目标环境与资源代价待验。

- EC-120 修复 CPU float64 评价窄相位中源局部采样点投影及中心/盒面组合近抵消的低字丢失：共享 `_local_box_residual` 对非平凡投影的小残差候选，将实际三项乘积、中心位移及有符号半尺寸放入同一补偿和，保留普通路径及完全共享轴身份。真实合成算例中法向错评 Q=0.5→0，旋转平面盒面错评 Q=1→0，PCG64材料首覆盖 IoU=0.1208791208791209→0；独立 Fraction 参考一致。新增两项通过，相关62项（61通过、1 CUDA跳过）。未修改模型、训练损失、评价阈值、积分及正式配置，目标环境与资源代价待验。

- EC-119 修复 CPU float64 相对旋转矩阵的近抵消低字丢失：非共享轴的小有限异号乘积点积复用 EC-118 的尾数 TwoProduct、二进制工作单位及 math.fsum，完全共享/相反轴的原精确身份优先，普通系数不变。实际合成旋转极薄板 Q=1→0，单向平均距离约 6.776263578034403e-21→6.133173666733497e-19，材料 IoU=8.470329472543003e-22→2.6418181590777397e-23，与独立 Fraction/PCG64 参考一致。原 C/F 及双向均值在该算例中不变。新增两项 CPU 专项通过，相关60项（59通过、1 CUDA跳过）；不修改正式模型、训练目标、几何阈值、积分或剪枝规则。未测目标环境、真实数据及实际资源成本。

- EC-118 修复 CPU float64 中心位移投影的近抵消残差丢失：共享 `_center_projection` 保留普通 einsum，仅对小投影且有异号非零乘积的轴使用有界尾数 TwoProduct、二进制工作单位及 `math.fsum` 恢复乘积和求和低字。实际合成旋转薄板的法向间隙约 6.133173666733497e-19，原完整 C/Q/F=1、平均距离=0、材料 IoU≈0.49255952380952384；修复后 C/Q/F=0、平均距离恢复为真实间隙、材料 IoU=0。原相对旋转、最终盒面低字修复、保守筛选、面积与材料积分、模型和配置不变。仅修复已舍入中心差的点积，未恢复中心相减或相对旋转/点投影内部舍入；目标资源及实机待验。 实际相关58项（57通过、1 CUDA跳过），新增两项通过。

- EC-117 修复 CPU float64 有限矩形中面和材料盒边界的伪接触：共享 `_local_box_residual` 保留原投影与中心位移，仅在舍入后的绝对坐标恰等于目标半尺寸时，用按幅值排序的 FastTwoSum 恢复最终加法低字，区分真实边界、内侧及外侧。原完整评价 C=1.0→0.5，真实材料首覆盖积分 3.3409558876152446e-52→1.6737342360957464e-52，与独立 PCG64 计数及解析体积一致。普通非边界残差、旋转系数、保守筛选、积分与采样顺序不变。实际相关56项（55通过、1目标CUDA跳过）；新增长短边界、符号轴及材料首覆盖两项通过。未测目标 Windows、真实工业数据及新增临时数组的实际资源成本，不保证修复投影阶段本身或所有非零边界残差的舍入。

- EC-116 修复 D4 监督的有限宽角点差中间溢出：正常尺度保持原 FP32 补偿、半单位范数及 D4 归约；仅有限几何的非有限角点差以 1/8 二进制单位重新构造，在每个 D4 候选四角平均后恢复物理单位。匹配后选中宽角点采用物理径向 VJP，普通选中行继续原图。真实非有限和不可表示代价仍拒绝。CPU 原失败同板算例恢复为零，可表示宽角点平均恢复为约 2.5521e38；独立 float64 参考、实际 Hungarian、全部板参数梯度、大上游中心梯度和中心高阶方向验证通过。直接相关39项（38通过、1 CUDA跳过）；两次按集合范围判定标量读取/宽分支资源代价及目标设备仍待验。

- EC-115 在原 `train.checkpoint.decoder` 下为每层独立的 Structure/Observation 固定 K/V 投影增加非重入激活重算；显式传入 live features 和 bool mask。前向每层两份记忆各投影一次，所有解码步复用原 K/V，反向才按需重放投影内部，不重建 Memory 或改变历史。CPU 四板正式 N+1 监督对照（FP32、BF16、冻结 Decoder BF16）的输出、损失、全部参数及双记忆梯度、RNG 逐位一致。正式六层 256 维 Decoder 的独立 K/V 投影，CPU BF16 外层 saved-tensor hook 可观察的额外保存存储（排除原参数、输入和最终 K/V）6,695,040→0 字节；仅为该局部的保存张量证据，非整网峰值；重算增加局部耗时。相关 32 项测试 30 通过、2 CUDA 跳过，未重跑全量。 EC-113 未完成联合回归、真实多板学习与目标设备等原待验保留。

## 已实现

| 模块 | 当前实现 |
| --- | --- |
| `rgformer/config.py`、`_defaults.py` | 安全 YAML、重复键检查、默认值解析、GC 与 stage 覆盖、基础结构/运行配置校验、独立阶段合并、路径、自包含配置提取 |
| `rgformer/data.py` | 严格 TXT/JSON、原始 FP64 参考及 FP32 训练目标、SQLite 元数据/按主键只读查询、进程内连接、确定性空间采样、Dataset、随机 batch sampler、固定评价来源及 loader；EC-74 对不同坐标近最小候选使用分块两字 FP32 补偿距离排序，原网格/种子/真实源索引不变；EC-95 超容量先按原种子抽取网格序号并仅展开所选点段，单点代表无需距离计算，保留原最近点、精算、随机补足及源身份；EC-107 严格TXT逐行转换/范围检查减少Python对象与迭代开销，原数值位模式/语法/行号/采样契约保持；EC-108 大CPU点云有界int64网格唯一字典序编码，原XYZ稳定排序、源身份及随机采样保持；超范围/小输入/CUDA六次原排序；EC-109 训练固定大扫描有界进程独立采样LRU，真实主键/参考读取不跳过，文件打开及状态签名检查，独立返回存储，评价/推理不启用；EC-113 大 CPU 点云有界占用计数先抽网格再稳定排序所选完整点段，原随机序列、代表点和源索引不变，宽/稀疏/高比例/补足及 GPU 原路径 |
| `rgformer/geometry.py` | Plate、FP32 6D 安全旋转、正尺寸、12维 raw 参数化、角点/坐标变换、D4 索引、历史固定几何、可微拼接/索引及有限值检查；EC-65 为 D4 损失提供有限溢出距离的半单位表示及原坐标解析 VJP，普通空间距离接口不变；EC-72 在安全单位化解析 VJP 的公共二进制单位中恢复近径向行列式乘积低位，保持原前向、回退及正常高阶导数；EC-73 共享三维点积在近抵消区恢复乘积与求和低位，保留双线性 VJP；EC-127 联合中心差低字；EC-128 在主导乘积精确抵消的宽指数候选保留第三项的物理值；EC-129 在高字互抵、低字不等的宽指数候选恢复严格正规残差；EC-97 训练 ADD 与 N+1 EOS 有界 FP32 合并有限检查，每步元数据预检，原单次主机判定及可微预测不变 |
| `rgformer/components.py`（EC-02） | 通用 MLP、激活、显式 FP32 上下文、mask/gather/softmax/mean、LayerScale、DropPath、SwiGLU、分组残差门、ECA/MLP Channel Attention；EC-22 共享稳定 FP32 均值/总体标准差与无效 token 门控梯度隔离；EC-37 共享均值和总体标准差解析 VJP；EC-53 显式 FP32 Softmax 非主导混合行的弱竞争梯度恢复；EC-58 共享 FP32 加权特征归约与按 VJP 需求保存张量；EC-59 权重 VJP 的极小通道乘积稳定点积；EC-60 权重 VJP 的有限宽范围乘积及归约伪溢出保护；EC-62 显式 FP32 Softmax 全微小竞争项的工作单位归约及最终 VJP 单次恢复；EC-63 MLP CA 的总体标准差采用可精确平移判定，保留跨幅值特征的实际近均值梯度；EC-84 共享加权聚合前向有限近抵消补偿；EC-85 共享权重 VJP 有限近抵消通道点积补偿，保留解析双线性及原微小/宽范围路径；EC-86 共享特征均值及总体标准差中心化有限近抵消两字补偿，保留 D4 对称归约和解析 VJP；EC-87 显式 FP32 Softmax 中心化竞争项的减法/乘法/归约低字补偿；EC-88 非零点积与通道 delta 近相等时保留两字至最终中心化残差，保留原生概率及解析高阶 VJP |
| `rgformer/neighborhood.py`（EC-02） | 按 query 分块 FP32 cdist/topk 最大 K，跨分块统一样本级半径、前缀复用、源索引、RMS、12/15维总体统计，静态几何缓存和连续参考分块接口；EC-75 共享配置化 cdist 距离查询，在 topk 前修复有限近零候选，保持真实源索引和尺度前缀；EC-78 共享正有限距离伪并列细化，覆盖 K 截止及内部前缀；EC-79 共享近距非并列反序补偿、条件物理距离重算及重新 topk；EC-80 同值组范数恢复、最终源索引恢复标识与原始边距离一致消费；EC-81 二进制工作单位保留薄轴方差；EC-82 对近抵消跨轴总体协方差修复乘积、归约和残余均值低位；EC-83 对局部 FP32 均值正负抵消候选复用有界 TwoSum 归约，保留归一化均值的带符号低位；EC-99 结构层内同参考及尺度的可微描述/平方距离核有界复用，超预算原流式分块，普通连续几何无状态；EC-100 静态同集合邻域按尺度对象、块及原始最大K复用FP32消息描述/径向核，单对象4MiB逻辑数组预算及超预算/可微回退；EC-102 预算内可微几何独立构造 checkpoint，私有不可变 FP32 描述/距离核输入容器，跨残差重算不写缓存 |
| `rgformer/convolution.py`（EC-02） | 正式 GC/CGC 消息、共享源瓶颈投影、独立尺度 MLP、动态第一层等价分解、FP32 聚合、有效尺度门、可选统计与未加权均值、共享组向量化；CGC 保留 U 梯度；EC-22 GC 先归一化权重再聚合及稳定可选均值；EC-51 GC 含 ε 归一化的稳定解析 VJP；EC-52 按实际权重估计中心以保留低权重异消息下的梯度；EC-54 宽差加权差及半单位商式反向，恢复可表示的梯度；EC-57 GC/CGC 邻边极小消息的二进制工作单位前向归约及双线性 VJP；EC-58 多尺度融合和可选均值融合统一共享归约；EC-89 GC 含 EPS 商式 VJP 近抵消候选按原始权重与上游差进行分块两字分子补偿，保留原前向及解析高阶导数；EC-92 动态边权首层四项 FP32 仿射和有限近抵消/中间溢出补偿（GC/CGC 共用），保留原投影、普通路径及加法 VJP；EC-93 共用消息采用原生 FP32 addcmul 乘加，保留特征差与 mask、共享组及原生 VJP；EC-99 CGC 消费同尺度 FP32 描述及固定平方距离核，原乘积 VJP、各尺度独立学习计算及组共享规则保持；EC-100 GC 消费原始索引及相同尺度描述/固定径向核，独立学习、原mask及可微非静态路径不变；EC-104 原GC查询块内全部尺度/聚合提取共用计算，支持显式可微源投影输入的独立非重入chunk checkpoint；CGC及直接计算数学不变 |
| `rgformer/geometry_ema.py`（EC-03） | 共享/独立组参数、GC/CGC 工厂、FP32 全 token 池化/softmax/组门、统一输出投影、零深度/关闭分支；EC-61 跨分支通道得分及双分支融合统一共享稳定 FP32 加权归约；EC-105 观测GRC显式启用组内GC查询块checkpoint，支持共享/独立组，完整Token池化及CGC接口不变 |
| `rgformer/attention.py`（EC-03） | 独立 Q/K/V/输出投影、显式或自动 head_dim、FP32 query-key 空间偏置、全 key 分块 SDPA、全空 key 安全处理、固定 K/V 预投影接口；EC-24 无效查询、空记忆、空间 bias MLP 与输出投影反向隔离；EC-106 多查询块独立非重入checkpoint，Q/K/V及坐标显式可微共享，保留完整键、FP32空间偏置、原SDPA及随机顺序 |
| `rgformer/encoder.py`（EC-03） | 正式 Stem、跨/同容量 Transition、GRC 三残差、全序 DropPath、真实锚点源索引、同集合最大 K 复用、运行侧 chunk/seed/checkpoint；Stem 和 Encoder 独立参数组；EC-100 仅当前编码自有静态同集合启用几何缓存，跨集合原路径，checkpoint可安全复用静态数值；EC-101 GRC 原三残差边界分别非重入checkpoint，保留完整残差梯度/随机顺序、冻结传递及原同集合静态几何复用；EC-104 Stem/Transition 静态多块GCResidual改用原查询块checkpoint；源投影保留真实梯度，单块/可微坐标原整残差回退，GRC策略不变；EC-105 观测GRC静态多块局部/全局GC接入原查询块checkpoint，全局Attention独立重算，保留原完整池化、残差、梯度及单块/可微/无GC回退；EC-106 EC-105全局细分路径在多Attention查询块时采用逐块checkpoint，单块与其它原回退策略保持 |
| `rgformer/memory.py`（EC-04） | 细粗真实锚点采样、各级独立投影、同源直接索引、跨级 FP32 逆距离插值与零距离处理、有效级 softmax 融合、独立粗级投影、类型嵌入、输出归一化及 mask；固定双记忆数据结构；EC-58 静态插值和跨级融合共享稳定加权特征归约 |
| `rgformer/structure.py`（EC-04） | 学习查询、全局观测池化、FP32 连续参考、CGC/CA/EMA、固定观测 Cross-Attention、CGC/自注意力/CGC、FFN、各分支独立残差与可微参考更新；EC-99 层局部复用几何，仅多次消费时启用，最后 CGC 后释放，参考更新/新层/checkpoint 重放各建新对象；EC-102 多消费者预算内独立几何及各残差checkpoint，真实 U 显式传递；超预算/单消费者原整层，关闭checkpoint保持原路径 |
| `rgformer/decoder.py`（EC-05） | D4 历史编码、BOS、动态 PE、FP32 关系偏置、逐单元增量因果卷积、历史 Attention、固定双记忆串联读取、门控与六独立残差、SwiGLU、函数式缓存、五 Head 与训练专用初始化；EC-24 无读贡献的 query-reference MLP 逐层隔离；EC-73 三项历史关系投影共用补偿 FP32 点积，保留原绝对值、关系顺序及增量语义；EC-103 独立重算共享 FP32 历史关系；EC-114 在原 decoder checkpoint 选项下历史编码显式四项板参数重算及预测头 raw/EOS MLP 重算，保留完整跨步梯度、dropout/RNG、FP32 参数化及无梯度直接路径；EC-115 固定双记忆各层 K/V 投影激活重算，显式原始 bank 特征/mask，前向仍一次投影 |
| `rgformer/model.py`（EC-05） | 正式 `RGFormer(model, geometry)`，六独立模块参数组；`encode`/`init_decode_state`/`decode_step`；每层固定双记忆 K/V 一次投影，三个独立 checkpoint 开关，外层运行设置及 h0 初始化接口；完整跨步梯度；EC-114 统一传递原 decoder checkpoint 开关到 Decoder 和预测头学习型计算，不新增配置或改变模块归属；EC-115 `encode` 向 `prepare_memory` 传递同一 decoder checkpoint 运行开关 |
| `rgformer/losses.py`（EC-06） | 统一 FP32 4×4 角点距离与 D4 最小代价、h0 厚度 SmoothL1、二维分块无梯度矩阵、每样本一次 CPU Hungarian、原预测参数可微重算、平衡 EOS、N+1 自身预测展开与唯一总损失、有限值保护、脱图逐样本日志；EC-64 共用加权归一化厚度 SmoothL1 的二进制范围保护与整体解析 VJP；EC-65 角点径向代价的候选级混合单位归约与直接平均 VJP；EC-66 有限近抵消中心/角点偏移差的低位补偿及原解析梯度路径；EC-67 四角非负代价采用安全单位的对角配对一致归约，保留半单位 VJP；EC-98 D4 完整离散选优后从原可微角点差重算最优四组径向损失，保留原公式、并列规则及全部匹配/梯度语义；EC-112 私有TwoDiff补偿scratch原位复用、提前释放及无梯度delta存储复用，原运算/匹配/高阶梯度保持；EC-116 有限宽角点差 1/8 单位恢复、D4 候选物理平均及选中宽角点直接物理 VJP，普通行原路径不变 |
| `rgformer/optimization.py`（EC-07） | 六固定 AdamW 参数组、冻结/解冻、状态继承与重置、阶段精确 LR 公式、实际样本数梯度归约与非有限剪裁、独立 FP32 Weight EMA（warmup/全局周期/浮点和非浮点 buffer）、等权窗口日志；EC-68 保持相同有限 raw/shadow 的稳定插值，异号保留原凸组合，修复冻结状态的虚假 EMA 漂移；EC-90 对有限异号近抵消候选保留系数及乘积低字，先主项相消再恢复补数修正；EC-91 扩展全局 L2 裁剪范围保护至有限低范数和极小裁剪系数，保留原普通 FP32 与 AdamW 状态；EC-96 Weight EMA 同源设备小状态有界打包，复用原逐元素补偿，原位写回与形状预检，较大/其他 dtype 直接路径；EC-111 原生AdamW实际写入参数/一二阶矩/step有限性分组归约，失败不推进update/EMA/评价、不回滚重试，原优化数学不变 |
| `rgformer/training.py`（EC-06/07） | `backward_training_sample` 唯一正式逐样本反向；`TrainingEngine` 一次构造固定网络、run 固定 h0 和评价集合、独立模型 RNG、阶段 DataLoader/计算设置/冻结、完整累积窗口、实际 micro-batch/draw/update 计数、严格评价触发与事件日志、异常停止与资源清理；真实正式评价通过 EC-10 回调接口接通，EC-11 已接通权重保存回调及独立 checkpoint 评价；EC-13 已接通训练 CLI 和持久化日志 |
| `rgformer/generation.py`（EC-08） | 单样本一次编码/固定双记忆、直接 logit 阈值、无限板数 ADD/EOS、单调时钟/协作取消、同步边界保护、有限检查、CPU 独立已 ADD 板快照及异常分类；共用输入采样及 eval/compute/checkpoint 模式作用域；EC-94 ADD 原始12项/参数15项 FP32 合并阻塞读回、CPU 完整有限性检查、独立15项快照，EOS 不读取几何 |
| `rgformer/metrics.py`（EC-09） | CPU float64 有限矩形距离、参考全部中面角点精确分块直径、各板面积权重中点积分 C/Q/F、双向与归一化距离；可选 PCG64 材料并集/交集首覆盖积分；失败/空预测零分及 null；独立 JSON 评价与 CPU 已 ADD Plate 转换共用评分内核；EC-110 大板/小目标候选的原局部中面点tile保守区间筛选，保留真实精确距离、点序/积分/评分，范围不确定完整回退；EC-117 在有限盒面恰舍入相等时恢复最终加法低字，共享中面距离与材料成员判定，原筛选和积分不变；EC-118 共享中心位移投影近抵消低字恢复，中面和材料共用；EC-119 非共享相对旋转轴近抵消点积补偿，保留共享轴原精确身份；EC-120 局部采样点三项投影、中心位移与有符号盒面同和低字补偿，窄相位共用；EC-121 在近抵消中心投影内从原中心恢复相减低字并与高字共用乘积补偿 |
| `rgformer/evaluation.py`（EC-10） | 固定身份单样本基础 loader、生成/读取/评分失败保留、K 等权归约、有效距离与板数、舍入字典序 best、raw/EMA 独立 CPU 快照、原位严格权重加载、训练模式/运行设置/Python/NumPy/Torch CPU/CUDA RNG finally 恢复、取消/不可恢复异常仅诊断、不返回可选优报告；同一内核已供独立 checkpoint 评价 |
| `rgformer/checkpoint.py`（EC-11） | schema2 last/best、同目录原子写入、run 目录保护、真实正式评价保存回调、严格 weights-only CPU 加载与 raw/EMA 选择、自包含配置及来源校验、模型改名迁移 |
| `rgformer/runtime_errors.py`（EC-10/11） | 输入采样/生成/传输/评分共用执行错误分类；未知 worker/契约错误不吞掉 |
| `rgformer/export.py`、`inference.py`（EC-12） | 统一加载/采样/生成；schema1 预测 JSON、run.json、厚板及可选中面/完整 XYZ、单对象参考 PLY；float64 坐标、三角面外向绕序、独占新建及失败部分结果 |
| `rgformer/run_logging.py`（EC-13） | 单 run 独占 JSONL、训练/正式评价 CSV、真实 TensorBoard 标量；启动/阶段/实际 update/逐样本评价/保存/失败/完成日志，空值语义及资源关闭 |
| `diagnose.py`、`rgformer/diagnostics.py`、`measurement.py`（EC-16） | 真实 stage-prefix 训练和独立 checkpoint 推理的独立性能诊断；真实 DataLoader/一次编码/固定 K/V/GC/CGC/增量解码/匹配/反向/AdamW/EMA/生成同步、可选实际 SDPA 算子、CUDA allocator 峰值及异常证据；正式路径无 collector，不改变行为。 |
| `test_core.py`、`tests/` | 全部统一测试入口与截至 EC-91 的真实专项测试保留；历史证据见 CONSTRUCTION_REPORT.md，现行待验见 DEFERRED_VALIDATION.md |

## 当前验证和剩余范围

**EC-138 最新实际回归：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu，新增2项（3.190秒），完整 `tests.set_supervision` 49项（48通过、1目标 CUDA BF16 跳过、0失败/错误，20.040秒）。未重跑完整训练引擎、全量 test_core、CLI 和目标设备；旧待验保持。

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

`rgformer.checkpoint.CheckpointWriter(output, run_id, *, on_event=None, cancelled=None)` 先检查新 run 目录不存在或为空；不读取旧 run 权重。构造后作为 `TrainingEngine.run` 的正式评价回调。它只接受当前 run 且递增的成功 update，调用 `evaluate_training_update` 取得已恢复 raw/RNG 的真实完整报告和独立 CPU 快照，复用原固定集合归约与 `is_better`，完整评价才有保存资格。改善时先保存实际选中权重到 best.pt，再保存本次 raw/EMA 到 last.pt；无有效 best 或同分仍保存 last。每个目标文件独立原子替换，不提供跨文件事务。可选事件回调接收 `evaluation`（汇总、逐样本、来源和阈值）、`checkpoint_saved`（仅成功 replace 后）、`evaluation_aborted`（取消或不完整评价诊断，无汇总）；EC-13 训练 CLI 已持久化上述事件及标量视图。

`atomic_save_checkpoint(path, document)` 仅保存 schema_version=2 的指定普通容器/基础标量和 CPU Tensor；完整配置、来源和指标先校验，再在同目录创建唯一临时文件，torch.save/flush/fsync/关闭文件句柄/replace。失败保留此前有效目标，尝试删除临时文件；若清理也失败给原异常附注。模型文件不包含 optimizer/RNG/采样器、数据库路径、h0 或任何训练恢复状态。

`load_checkpoint_model(path, *, weights=None, device="cuda:0")` 返回 `LoadedModel`（live model、device、保存的推理和评价配置、普通来源 metadata、实际 weights_kind 及绝对文件路径），只使用 `torch.load(map_location="cpu", weights_only=True)`。按 schema 类型而非文件名选择：last 默认 raw，可显式 raw/ema；无 EMA 报错；best 使用自身 weights，禁止 `--weights`。完整配置不补默认字段，保留模块局部 GC/stage 构造覆盖；精度与 Tensor 键/shape/dtype 严格校验，释放完整容器和未选权重后 CPU 构造，不调用 h0 特殊初始化；`strict=True, assign=False`，释放选定权重引用后将唯一 live 网络移至目标设备并 eval。CPU 为明确的内部诊断选项，不是自动 CUDA 回退。模型文件与训练目录、原 YAML、原数据库无关。部署运行设置仍由 `generation_session` 应用。

`rgformer.training.run_checkpoint_evaluation(config=..., checkpoint=..., output=..., weights=None, eos_threshold=None, device="cuda:0", cancelled=None)` 已接通 evaluate.py 的 checkpoint 模式。外部 YAML 只选择 `data.database`；模型内保存配置决定结构、采样、基础 loader/compute/amp、评价规则与时间保护。显式阈值只覆盖当次；同 ID 核对 S/固定索引和 sample_id，不同 ID 重新按保存规则抽取固定集合。输出严格 `metrics.json`，含实际数据库/固定来源、模型与实际权重、stage/update、EOS 阈值、规则/loader、完整汇总和逐样本；不输出逐对象 PLY/JSON、不更新 best。取消或整体不可恢复错误只写诊断行，metrics=null，非零退出；目录已有 metrics.json 则在计算前拒绝。独立 checkpoint CLI 仍默认 CUDA:0；显式 CPU 内部诊断已执行实际模型、生成与评价，不宣称目标 CUDA 已验收。

## EC-12 接线契约

`rgformer.model.run_inference(checkpoint=..., input_path=..., output=..., weights=None, eos_threshold=None, timeout_seconds=None, device="cuda:0", cancelled=None)` 委托 `rgformer.inference.run_inference`。加载严格 schema2、自包含基础设置及实际 raw/EMA/best；只读取当前归一化 TXT。共用原空间采样、generation_session（eval/关闭 activation checkpoint）和 generate（单样本、无限板数、实际 EOS/运行保护）；不接触训练数据库、训练 YAML、参考或 h0。保存配置阈值与 timeout 可单次覆盖，不写回模型文件。仅内部诊断显式 CPU，不静默回退生产 CUDA。

生成结果为 `GenerationResult`；正常含空 EOS 返回 CLI 0，timeout/数值/资源/运行失败返回 1，取消返回 130。生成失败可保留已 ADD 的有限 CPU FP32 参数（不补板、不重判 EOS），写实际终止、错误类型及消息；已成功加载有效模型及 TXT 后的采样、转移和运行作用域错误亦明确分类，失败阶段写入 run.json。模型加载或输入解析错误直接拒绝，不伪造模型。文件写入失败非零退出；独立结果不覆盖、不删除已有文件，run.json 在其他请求输出成功后最后独占写入。

预测 `patches.json` 使用 schema1 及共用几何元数据，ADD 顺序 patch_id=0 起、step=1 起；实际终止状态保留。厚板 model.ply 每板独立8顶点12三角面，外向绕序；可选 midplanes.ply 每板4顶点2三角面沿 +n；无板输出零 vertex/face。二进制 little-endian PLY，坐标 double，face list uchar/int，可选确定性逐板 RGB。按块写入几何，不裁剪、不合并、不恢复尺度；输入 XYZ 以共用读取器的全部 FP32 原始点按输入顺序导出，包括重复点，绝非采样子集。仅 PLY 自身索引表示范围有限，不限制生成。所有推理保留文件名（含禁用的可选文件）计算前检查；独立 JSON 评价显式 `--export-reference` 时用原始 float64 参考参数输出实体 reference.ply，与评分完全独立；不增加正式 YAML 字段，不为推理/抽样评价输出参考。

## EC-13 接线契约

`rgformer.training.run_training(config=..., output=None)` 解析基础 YAML 与全部阶段，路径遵循 `load_training_config`，构造一次 `TrainingEngine`。先在空新目录构造 `CheckpointWriter`，再独占创建 `events.jsonl`，接入同一 `RunLog` 作为训练引擎与真实 checkpoint 回调的事件 sink。`RunLog` 不接触模型、数据库、RNG、匹配或指标计算。`run_created` 记录已解析配置/预算，初始化成功后 `run_start` 补充真实 h0、数据库 ID/S、固定来源与采样种子。每阶段保留实际有效配置与 loss、预算和 reset 状态；update 记录以实际成功 step、原等权窗口归约为准。完整评价事件含逐样本、规则、来源、阈值、实际权重与汇总；只有成功替换后记录 `checkpoint_saved`，不完整评价保留 `evaluation_aborted` 诊断。CSV 及 TensorBoard 只消费对应正式标量事件，全部以 global_update 标识，不改变训练日志频率或正式评价频率。

`RunLog` 逐行严格 JSON（有限数值、UTF-8、UTC 时间、run 内序号），每事件 flush；`updates.csv`、`evaluations.csv` 仅记录训练窗口和完整评价的平坦标量视图；`tensorboard/` 通过 `torch.utils.tensorboard.SummaryWriter` 实际写入 `train/`、`lr/`、`progress/`、`evaluation/`。缺失距离不变为0；未启用 IoU 不写 TensorBoard 标量。缺少 TensorBoard 是明确的启动失败，不能假装日志已成功写入。成功完成前先释放训练索引/恢复 matmul precision，再关闭标量日志；失败/取消保留实际 progress，尽可能追加 `run_failed`，不补抽、不恢复训练、不删除已有权重。无跨文件事务；如果底层写入失败，诊断可能不完整。`train.py` 正常退出0，失败1，KeyboardInterrupt/评价取消130；不新增正式 YAML 字段或 CLI 选项。CPU 诊断真实两阶段训练与 JSONL/CSV、取消保留 last 已实测；TensorBoard 实际事件读回因缺依赖跳过，标量适配逻辑通过测试替身，目标环境验证累计登记。

## 当前重点与继续施工

- EC-112：D4角点差补偿私有临时量复用，512×512原/新实际矩阵、匹配、损失和预测输入梯度同位模式，CPU累计峰值降低约9.5MiB；完整匹配反向未获时间收益，目标CUDA待验，见 CONSTRUCTION_REPORT.md。
- EC-113：大 CPU 输入网格超容量且适合压缩时先按固定种子抽占用网格，再排序选中点段并运行原代表点内核，保留实际原/新采样对照及两项新测试；详细边界与未完成回归见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。
- EC-114：原 decoder checkpoint 内独立历史板编码与 raw/EOS 预测头激活重算，保留真实 N+1 多板监督、末端 EOS 到首板的梯度、冻结模块梯度和随机状态；详细证据及实机边界见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。
- EC-115：固定双记忆 K/V 投影的激活重算，保持原缓存及冻结时上游梯度；详细证据及重算代价见 CONSTRUCTION_REPORT.md、DEFERRED_VALIDATION.md。
- EC-116：有限宽角点差范围保护及物理 VJP，实际旧版 NaN 算例已修复；边界和目标待验见施工报告。
- EC-117：CPU float64 舍入盒面伪接触修复，两项专项及相关56项回归；目标环境及资源待验见施工报告。
- EC-118：CPU float64 中心位移投影近抵消残差恢复；实际中面与材料错评修复，目标环境及资源待验见施工报告。
- EC-119：CPU float64 非共享相对旋转系数低字恢复；实际中面命中及材料首覆盖修复，目标资源待验。
- EC-120：实际局部采样点投影、中心/盒面残差的补偿，真实中面距离与材料首覆盖复现修复；目标资源及实机待验。
- EC-121：中心相减低字和实际旋转乘积联合恢复，真实中面间隙及材料不相交评分修复；目标资源及实机待验。
- EC-123：相对旋转残差字贯通中面/材料窄相位及板级、tile 筛选；真实接触与材料首覆盖修复，目标资源与实机待验。
- EC-122：中心投影残差字贯通中面/材料窄相位、板级及 tile 筛选，实际伪接触修复；目标资源与实机待验。
- EC-124：宽指数及最终次正规舍入的共享补偿归约回退，真实中面与材料错评修复；目标环境和资源待验。
- EC-125：PLY 完整世界角点近抵消与次正规恢复，真实二进制导出读回修复；目标资源及实机待验。
- EC-126：CPU float64 三轴次正规欧氏距离一次舍入，实际中面覆盖及参考直径修复；目标资源及实机待验。
- EC-128：Decoder 历史法向投影宽指数精确抵消残差恢复，实际七维关系和中心/旋转 VJP 定向通过；目标设备与长历史资源待验。
- EC-127：Decoder 历史中心差低字与法向点积联合补偿，实际关系偏置及中心、旋转梯度恢复；目标设备与长历史资源待验。
- EC-21 至 EC-132 的身份、无效边隔离、稳定几何/归约、损失、优化与数值补偿成果保留在当前生产源码和全部测试中。已解决的问题不再逐轮追加到本状态文件。
- 若有明确尚存生产问题，下一次正式施工从 EC-158 接续（下一轮 EC-159），以 AGENTS.md 的恢复施工入口为准；按实际缺陷和正式规范选题，不重新实施已完成功能，不通过增加日志或轮数替代真实整改。
- 正式默认网络参数量为历史 CPU 构造实测 33,642,375；目标默认容量前后向、资源与真实数据学习未验收。
- 按 README §7 / DESIGN §11.2 依次完成目标小容量整网、单样本学习、少量真实对象、默认容量性能、正式随机训练及独立部署。待验项不因本轮 CPU 施工删除或视为通过。
