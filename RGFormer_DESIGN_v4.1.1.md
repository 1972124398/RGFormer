# RGFormer 技术设计与实施规范 v4.1.1

> 适用范围：工业薄板主体结构分解。
>
> 数据接口依据配套文件 `RGFormer_DATA_SPEC_v1.1.1.md`。本版统一 TXT XYZ 输入、离线准备的矩形中面与厚度参考模型、大型数据库随机抽样、基于 update 的训练及抽样评价；网络数学结构、几何监督和自主生成约束沿用 v4.0。

> 施工定版修订：v4.1.1。与 v4.1 相比仅消除接口、数值边界和工程执行歧义；不新增网络模块、监督项、生成限制或数据准备任务。正文及 §9.4 是网络/训练规范，配套 DATA_SPEC 是数据交付规范；工程文件不得另行定义与之冲突的行为。

## 1. 任务定义与设计约束

RGFormer 以归一化的不完整工业 XYZ 点云为输入，输出矩形薄板的变长集合，实现工业对象的主体结构分解。任务范围不包括精细 CAD 几何还原。

**数据与坐标约束**

- 数据方提供已处理完毕、正确、有效且坐标一致的归一化 TXT XYZ、逐板参考模型及离线增强后的配对样本数据库。旋转、平移、等比缩放等增强和归一化全部由数据方离线完成。工程负责按索引随机读取、空间采样、训练、推理与评价，不承担数据质量审查、修复、筛选、分板、在线增强或重新归一化。
- 不划分训练集、验证集和测试集。每个训练 run 从用户指定的数据库快照中有放回均匀随机抽取配对样本，按实际 optimizer update 预算训练，不要求遍历整个数据库；模型选择基于 §7.3 的固定抽样评价集合。数据库全部样本均具有被抽到的机会，评价样本不从训练抽样范围排除。
- 网络输入为归一化 XYZ 及其内部几何特征；输出与输入采用同一坐标系。参考模型仅用于监督和评价。

**网络与生成约束**

- 网络结构由构造期配置确定，在同一训练运行（run）及其部署过程中保持固定。层数、通道、邻域和模块开关等参数的调整仅用于新网络的构造与训练。
- 每条序列仅执行一次空间采样与编码，双记忆在生成期间保持固定。每步根据自身预测历史追加板件（ADD）或结束序列（EOS）；已生成板件不再修改。
- 独立推理仅使用模型权重、自包含推理配置及当前 XYZ。所有对象采用统一生成算法，不预设生成顺序或路径，不依据对象属性、文件位置或参考模型选择专用流程。

**监督与结束约束**

- 参考板件为无序集合。训练按参考板数展开，通过全局一一匹配监督几何参数，并构造 EOS 标签。
- 总损失仅包含板件几何损失与 EOS 损失。不设置扫描拟合、剩余几何、材料占据、独立姿态或尺寸、比例、拓扑及冗余损失。
- 正常结束仅由 EOS 决定，不设置生成板数上限。取消、超时、数值及资源异常按运行失败处理。

正确生成全部参考板件即达到学习目标。允许合理的替代分解及板数差异，不为替代分解另设监督。

### 1.1 薄板参数

薄板以 $P_i=(c_i,R_i,L_i,W_i,h_i)$ 表示，其中：

| 参数 | 定义 |
| --- | --- |
| $c_i$ | 中面中心 |
| $R_i=[u_i,v_i,n_i]\in SO(3)$ | 局部坐标系至输入归一化坐标系的旋转矩阵，列向量为单位轴 |
| $L_i,W_i,h_i>0$ | 完整长度、宽度和厚度 |

薄板占据的空间区域定义为：

$$
V_i=\{c_i+a u_i+b v_i+d n_i:|a|\le L_i/2,\ |b|\le W_i/2,\ |d|\le h_i/2\}.
$$

薄板中面由 $d=0$ 定义。模型 $M=\bigcup_iV_i$ 由各板件构成，允许接触、间隙和合理重叠。等价轴翻转及长宽交换采用相同的几何监督。

材料 IoU 的盒内成员判定为：$q=R_i^\top(x-c_i)$，$|q_1|\le L_i/2,\ |q_2|\le W_i/2,\ |q_3|\le h_i/2$ 时 $x\in V_i$。

## 2. 数据接口与输入预处理

### 2.1 数据契约

#### 输入格式

配对样本由已归一化的 TXT XYZ 点云与同坐标系的矩形中面及完整厚度参考模型组成。TXT 每个数据行固定三列有限实数，空格或 Tab 分隔，无表头、注释或额外属性；参考模型采用 §10.2 的 JSON 参数格式。完整数据字段、几何语义、交付责任与文件格式见配套 `RGFormer_DATA_SPEC_v1.1.1.md`。

#### 数据库随机访问接口

数据方交付只读数据库索引及其指向的 TXT/JSON 文件（完整 SQL schema 及查询约定见配套 DATA_SPEC §5）。接口采用 SQLite 索引（Python 标准库 `sqlite3`，几何文件不要求存入数据库）；数据方可从自身数据库导出索引。数据库位置由 `data.database` 显式指定（相对路径以该 YAML 所在目录为基准）。索引包含：

- 单行 `metadata`：`schema_version=1`、`database_id`、`sample_count=S`、`thickness_median_normalized`。
- `samples`：`sample_index`（主键，连续整数 `0…S−1`）、唯一 `sample_id`、`scan`（TXT 路径）、`model`（参考 JSON 路径）。

路径为绝对路径或相对于 SQLite 文件所在目录的相对路径；每行显式确定配对关系。数据方保证 S≥1、索引完整及配对正确，离线生成所有统计元数据。每个 run 使用固定数据库快照与文件内容，不依赖索引外的文件名、目录类别或对象属性。数据方可为后续独立 run 提供新增或更新后的数据库快照；同一 run 不在运行中更改快照。

工程打开数据库时只读取单行元数据并检查必要字段；正式评价集合另按 §7.3 查询所抽中的 ID，不扫描全部记录或参考模型、不计算全库点数或板数统计、不构造完整样本列表。按主键查询所需记录并加载其文件。训练抽样规则见 §8.2、§8.4；固定抽样评价见 §7.3。

#### 数据责任与使用范围

参考集合为 $\mathcal P^*=\{P_1^*,\ldots,P_N^*\}$，其中 $N\ge1$。各板件符合 §1.1；不完整扫描配对完整主体结构参考，而不是仅可见部分。数据方保证输入有效性及离线增强的同步性。工程仅做接口解析与计算所需检查，不执行独立数据质量审查；读取、解析或计算失败时按实际错误处理，不自动替换数据、重抽或跳过训练样本。

#### 数据缓存

读取与解析结果可使用容量有界的按需缓存。当采样成为 CPU 性能瓶颈时，可在数据库快照及采样配置不变的条件下缓存固定采样结果；不得缓存网络特征，不预加载全部数据库。

### 2.2 坐标约定

XYZ、参考中心与尺寸直接采用数据方提供的归一化值，网络数据以 FP32 表示，旋转遵循 §1.1。数据方负责扫描及参考模型的坐标对齐、归一化和全部离线几何增强：对两者同步应用旋转、平移、正等比缩放，正确更新中心、旋转、完整尺寸和厚度；仅对扫描施加的观测增强不得破坏参考主体结构语义。归一化算法及增强分布由数据方确定，工程不规定额外 AABB 公式、不裁剪超出观测范围的参考板件。独立推理 XYZ 也由调用方按相容的归一化约定准备。工程不执行额外坐标变换、物理单位换算或尺度恢复，不向网络提供对象尺度条件。训练、推理、评价及导出使用同一坐标系。

### 2.3 空间均衡采样

CPU 输入采样与 GPU 层级锚点选择采用统一的网格均衡采样规则：

1. 对有效点以 FP32 按 `floor(x*grid_resolution/2)` 逐轴分组，网格宽度为 `2/grid_resolution`，整数网格坐标 k 的中心为 `(k+0.5)*2/grid_resolution`。网格按三轴整数键、组内按 XYZ 稳定字典序排列；每格选最近网格中心的真实点，距离并列按该顺序选择。完全重合的点保留独立记录，其最后并列可按源索引排列，不要求重合点的身份在任意重排下相同。
2. 代表点超容量时，以固定种子无放回均匀抽取；不足时从稳定排序的剩余点无放回补足。空间采样种子由 `train.seed` 按 §8.2 确定性派生并保存至 `inference_config`。各层级种子仅由该种子及固定采样位置标识派生，与样本身份、文件位置、点序、worker、update、阶段及数据库抽样 RNG 无关。抽取在相应设备用独立的 `torch.Generator` 及该位置派生种子完成（例如对候选序号执行 `randperm` 后取前缀），不消费模型/数据库抽样 RNG；选中点最终按上述稳定顺序输出，并保留源索引。
3. 有效点数不超过配置容量时保留全部有效点（同一稳定顺序），不足处补零并标为无效；mask 仅区分真实点与填充位置，不用于数据质量筛选。GPU 锚点取自前级真实点，保留跨集合源索引；padding 的索引使用安全占位0，gather 后按目标 mask 清零。不同采样位置可选中相同真实点；前级有效点少于目标配置容量时正常 padding，不改变网络结构。同一配置容量而按 §3.2 复用锚点的级别不重复采样。

每条序列仅构造一次采样结果及各空间集合的 KNN。实际源容量可小于目标配置容量（例如较少输入点到 Stem），此时按真实点数量选择并 padding；Encoder stage 自身的配置容量仍遵守 §9.2 的非递增规则。训练、评价与推理共用 XYZ 读取及采样函数；配对与参考数据加载由训练、评价外层负责。KNN 距离并列时不另行排序，不要求跨硬件逐位一致。

## 3. 网络架构

**总体数据流**

```mermaid
flowchart TD
    X["Normalized XYZ"] --> P["Fixed Sampling"]
    P --> S["Geometry Stem"]
    S --> E1["Fine GRC Stage"]
    E1 --> E2["Regional GRC Stage"]
    E2 --> E3["Global GRC Stage"]
    E1 --> F["Multi-level Fusion"]
    E2 --> F
    E3 --> F
    F --> O["Observation Memory"]
    O --> Z["Structure Memory"]
    Z --> D["Incremental AR Decoder"]
    O --> D
    H["BOS / Last Plate + Cache"] --> D
    D --> A{"ADD / EOS"}
    A -- ADD --> H
    A -- EOS --> M["Thin-plate Model"]
```

$(F_1,\ldots,F_S)=E(X)$，$F_o=\operatorname{Fusion}(F_1,\ldots,F_S)$，$Z=E_s(F_o)$。固定双记忆 $\mathcal F=(F_o,Z)$；增量 Decoder 根据最新历史板与缓存输出候选板和 EOS logit。

### 3.1 默认结构容量

| 模块 | Token 数 | 通道 | 层数 |
| --- | ---: | ---: | ---: |
| XYZ | 8192 | 3 | — |
| Stem | 1024 | 64 | 3 GC |
| Fine | 1024 | 96 | 2 GRC |
| Regional | 384 | 192 | 3 GRC |
| Global | 128 | 256 | 4 GRC |
| Observation memory | 512 | 256 | 多级融合 |
| Structure memory | 64 | 256 | 4 blocks |
| AR Decoder | BOS + 动态历史 | 256 | 6 blocks |
| Heads | 每步 1 候选 | 12 几何 + 1 EOS | 独立 MLP |

各模块容量及子层参数见 §9。

### 3.2 真实空间邻域与几何卷积（Geometry Convolution）

#### 输入输出与层级连接

Geometry Convolution（GC）接收源特征 `[B,M_src,C_in]`、源点及锚点的 XYZ 与有效掩码（mask），以及锚点对应的源索引，输出 `[B,M_dst,C_out]`。中心特征通过索引取得，GC 本体不包含残差连接。

- Stem：XYZ 逐点投影（32维），首 GC 聚合完整采样集合至 Stem 锚点（64维）；主路投影中心，PreNorm GC 分支经独立 LayerScale 相加。后续同集合、同通道 PreNorm 残差。
- Transition：构造时依据前级与目标 stage 的配置 Token 容量确定类型，不依据单个样本的有效点数切换结构。目标配置容量减小时，首 GC 从完整前级集合聚合至目标锚点，主路按源索引取得中心特征并投影至目标通道。设前级特征为 $X$，其锚点索引为 $I$，首层输出为 $Y=W_{\rm skip}X_I+\gamma\odot\operatorname{GC}(\operatorname{LN}(X))$，其中 GC 使用前级源点、目标锚点及相应 mask，$\gamma$ 为目标通道的独立 LayerScale。额外 GC 在新集合内采用同通道 PreNorm、独立 LayerScale 残差；各层输出清零 padding。GC、邻域及 LayerScale 使用目标 stage 的有效配置。`encoder.transition_conv_layers`（默认1）含首 GC，目标 stage 可覆盖。配置容量相同时复用锚点，通道不同时执行 Linear 投影，通道相同时为恒等映射，不构造 Transition GC。
- GRC/Structure 内 GC/CGC 顺序堆叠，保持通道，各内部输出清零 padding；PreNorm/LayerScale/残差由外部分支管理。

#### 邻域构造与局部几何

采用分块 FP32 `torch.cdist`（默认非矩阵乘法模式）及 `topk` 查询最大 K，按距离升序排列的前缀供各尺度复用；跨集合邻域独立查询。屏蔽无效源，$k_s=\min(K_s,M_{src})$，有效邻居不足用 mask，允许自邻居。先完成全部有效锚点的最大 KNN 查询，收集各尺度第 $K_s$ 邻居距离（有效邻居不足时取最远有效距离）。每样本每尺度半径取全部有效锚点上述距离的中位数×`radius_factor`；偶数项中位数取中间两项均值。半径在消息分块前统一确定并在各分块复用，禁止按分块分别计算中位数。最终 mask 合并源/目标有效及半径条件（距离 `<=` 样本级半径）。各尺度前缀长度取 `min(K_s,M_src)`；第 K_s 距离在有效邻居不足时取最远有效距离，完全无有效邻居时该锚点不参加半径统计；无任何有效统计锚点时半径取0。

统一确定样本级半径后，在同一锚点分块内按解析后的最大 K 一次构造原始相对坐标、距离及源有效掩码；各尺度复用升序邻域前缀，独立执行半径筛选、RMS、归一化描述和统计。不同半径/尺度不得共享已归一化的几何描述或独立学习型 MLP。

对锚点 i 和邻居 j：

$$
\delta_{ij}=x_j-a_i,\quad d_{ij}=\|\delta_{ij}\|,\quad
\eta_{ij}=[\delta_{ij}/r_i,d_{ij}/r_i,\log(r_i+\epsilon)].
$$

$r_i$ 为筛选后有效距离 RMS，下限 $\epsilon=10^{-6}$（GC/CGC 共用）；可用 `vector_norm` 除以有效数平方根（分母至少1）后 clamp；无邻居取 $\epsilon$。无效位置先替换有限零值，再 mask，不以 inf 参与统计/聚合。

每尺度 FP32 统计12维，顺序：有效数/配置 $K_s$、$r_i$、$\delta_{ij}/r_i$ 均值3、协方差(xx,yy,zz,xy,xz,yz)、trace；可选3个协方差特征值（FP32 `eigvalsh`，由小到大，追加在每尺度12维统计之后）。均值及协方差均基于有效邻居的归一化相对坐标 $\delta_{ij}/r_i$；协方差先减去有效邻居均值，再以有效邻居数为分母计算总体协方差（非样本协方差），trace 为对角线之和。空邻域统计置零。各尺度拼接经 `stats_hidden_dims` MLP 投影瓶颈维得 $\operatorname{Stats}_i$。局部门取最大配置尺度的有效比例与局部尺度。

#### 消息计算与参数共享

$v_i=W_vf_i$ 为源点瓶颈投影。同一 GC 的各尺度共享 $W_v$，源点只投影一次，中心特征通过索引取得。瓶颈取 `bottleneck_dim`，否则 $\max(1,\lfloor C_{\rm out}\cdot\text{bottleneck\_ratio}\rfloor)$；分组时 $C_{\rm out}$ 为组内通道。各尺度独立计算消息及权重：

$$
k_{ij}=\tanh(\phi_k(\eta_{ij})),\quad
m_{ij}=k_{ij}\odot(v_j-v_i)+\phi_p(\eta_{ij}),
$$

$$
w_{ij}=\mu_{ij}\exp(-d_{ij}^2/(2r_i^2))
\,\sigma(\phi_w([v_i,v_j-v_i,\eta_{ij}])),
$$

$$
u_i^{(s)}=\frac{\sum_jw_{ij}m_{ij}}{\epsilon+\sum_jw_{ij}}.
$$

$\mu_{ij}$ 为邻域 mask。核/位置 MLP 输出瓶颈维，权重输出标量，三者按尺度独立建参；统计融合 MLP、尺度门（输出尺度数）及输出投影为同一 GC 各自一份，不按尺度复制。先点投影再 gather，无逐边 C×C 矩阵；未加权均值可选，默认关闭。

#### 动态权重的等价计算

将权重 MLP 第一层 Linear 的输入权重按 $[v_i,v_j-v_i,\eta_{ij}]$ 分为 $W_1,W_2,W_3$：

$$
W_1v_i+W_2(v_j-v_i)+W_3\eta_{ij}+b
=(W_1-W_2)v_i+W_2v_j+W_3\eta_{ij}+b.
$$

按右式预投影源点 $(W_1-W_2)v$、$W_2v$ 后索引，几何项分块。原 FP32 权重拆为视图，权重差关闭 autocast 并保留梯度；三个无 bias Linear 可用 BF16，转 FP32，关闭 autocast 后相加并加一次 bias，再按原 MLP 顺序执行激活、Dropout 及后续层；若隐藏列表为空，被分解的第一层即最终 Linear，分解求和后直接输出，不添加激活或 Dropout。CGC 同理；共享组向量化、坐标项广播。不同 GC 实例参数独立（Geometry EMA 的组共享按 §3.3），尺度共享规则如上；实数公式及参数量不变，存在 BF16 舍入误差。

同源点/锚点集合复用最大 K 的 KNN 索引及原始几何前缀；仅需保留计算全局半径所需距离及邻域索引，不必保留全量边特征。K/半径/统计配置一致时复用对应 mask、局部尺度与统计。原始几何按需分块重建或复用，不要求保存全量边张量；学习型核/消息/投影/权重逐层计算（组共享见 §3.3）。U 可微，同层复用、更新后重算，不 detach/no_grad。按锚点分块，块内含全部邻域和尺度并完成聚合、融合及投影，仅拼接 Token；Geometry EMA 在完整有效 Token 上池化。

#### 多尺度融合

多尺度门控定义为：

$$
\alpha_i=\operatorname{softmax}_s(\phi_s([v_i,u_i^{(1)},\ldots,u_i^{(S)}])),
$$

$$
\operatorname{GC}(F)_i=W_o[v_i,\sum_s\alpha_i^{(s)}u_i^{(s)},\operatorname{Stats}_i].
$$

尺度门屏蔽无效尺度；全空时融合消息及 $\operatorname{Stats}_i$ 置零，输出 $W_o[v_i,0,0]$（含 bias）。可选未加权均值为每尺度有效邻居消息 $m_{ij}$ 的算术均值（分母为有效邻居数，空为0），使用同一尺度门融合后追加至输出投影输入 `[v_i, gated_message, Stats_i, gated_unweighted_mean]`；全空时附加项为0。无效锚点清零；统计/Attention 排除 padding，不对全无效 key 做 softmax。

### 3.3 GRC Block

#### 残差分支

GRC Block 由局部几何、全局 Attention 和 FFN 三个独立残差分支组成：

$$
X_1=X+\gamma_l\operatorname{DropPath}(g_l\odot\mathcal L(\operatorname{LN}_l X)),
$$

$$
A=\mathcal A(\operatorname{LN}_a X_1),\quad
g_a=\sigma(\phi_a([\operatorname{LN}_aX_1,A])),
$$

$$
X_2=X_1+\gamma_a\operatorname{DropPath}(g_a\odot A),\qquad
X_3=X_2+\gamma_f\operatorname{DropPath}(\operatorname{FFN}(\operatorname{LN}_fX_2)).
$$

$\gamma$ 为独立通道 LayerScale（默认0.1）；$\mathcal L$ = Local GC → CA → Geometry EMA。$g_l$ 由 PreNorm 中心特征、有效比例、局部尺度（按此顺序拼接，取本 Block 主邻域的最大配置 K）经 MLP/Sigmoid 输出标量；$g_a$ 按组广播。PreNorm 每分支复用，门仅作用更新量。各 GC 堆栈顺序执行，深度0为恒等映射。Local GC 深度0而 CA 或 EMA 启用时，仍执行启用的子层；若局部门启用，其几何输入由当前 Block 有效邻域直接计算，不额外执行 GC。全部局部子层关闭时跳过局部残差。FFN 内部乘性门；残差后清零 padding。

#### Channel Attention

Channel Attention（CA）默认采用 ECA，可选 MLP CA。$U\in\mathbb R^{B\times M\times C}$，mask $m_i$，FP32 masked mean：

$$
s_c=\frac{\sum_i m_i U_{ic}}{\max(1,\sum_i m_i)}.
$$

ECA 沿通道轴卷积，输入 `[B,1,C]`，使用 `Conv1d(1,1,k,padding=(k-1)//2,bias=False)`：

$$
g_c=2\sigma(\operatorname{Conv1d}_k(s)_c),\qquad U_c=U\odot g.
$$

ECA 奇数核（默认3），卷积权重初始化为0，使初始门值为1；门值广播至有效 Token，输出清零 padding。MLP CA：$g=2\sigma(\phi_c([\operatorname{Mean}U,\operatorname{Std}U]))$；$M_v=\max(1,\sum_i m_i)$，总体标准差：

$$
\sigma_c=\frac{\|m_i(U_{ic}-s_c)\|_{2,i}}{\sqrt{M_v}}.
$$

FP32 屏蔽无效位置，中心化后沿 Token 维用 `vector_norm` 归约；避免零方差 `var.sqrt()`。压缩比/宽度/深度仅用于 MLP CA；Structure 同接口，Decoder 不跨历史池化。

#### Geometry EMA

将 C 个通道划分为 G 组，$A_g$ 为逐点 MLP 分支，$B_g$ 为 GC/CGC 分支。默认逐点 MLP 与几何卷积均在组间共享参数，每组独立计算特征与门控：

$$
a_g=\operatorname{softmax}_{C/G}(\operatorname{Mean}_M A_g),\quad
b_g=\operatorname{softmax}_{C/G}(\operatorname{Mean}_M B_g),
$$

$$
g_{ig}=\sigma(\gamma_g(\langle B_{ig},a_g\rangle+\langle A_{ig},b_g\rangle)+\beta_g),
$$

$$
U_{ig}=(1-g_{ig})A_{ig}+g_{ig}B_{ig}.
$$

$\operatorname{Mean}_M$ 为 masked mean。`share_group_weights=true` 时 A 分支逐点 MLP 与 B 分支 GC/CGC 各自组间共享；false 时两分支均按组独立建参。同一堆栈的不同层不共享参数。门控 $\gamma_g,\beta_g$ 为每组独立可学习标量，分别按 `gate_scale_init`、`gate_bias_init` 初始化；组输出拼接后采用完整通道的一次统一输出投影。

组维采用 `[B,G,M,C/G]` 向量化，共享邻域及静态统计。共享参数时同尺度空间核及位置消息计算一次并广播，动态权重逐组计算；不共享仍复用几何。瓶颈按组内通道，`pointwise_hidden_dims: []` 为单层 Linear。

观测 GRC 中，`geometry_ema.neighbors: null` 继承所属 Encoder stage 的有效邻域，显式列表则使用指定邻域；Structure Geometry EMA 使用本层连续核配置。`geometry_conv_layers=0` 时 B 分支为组内输入恒等映射，仍执行 A 分支、门控融合及统一输出投影；`enabled=false` 时整个 Geometry EMA 为恒等映射，不执行内部计算。

#### 全局 Attention

Pre-GC 后投影 Q/K/V（每头维度为 $d_h$），以 $[a_i-a_j,\|a_i-a_j\|]$ 经 MLP 生成每头几何偏置。空间 Attention 统一使用 query 位置减 key 位置及欧氏距离，各模块独立学习偏置参数。历史关系见 §4.2。Attention 权重为：

$$
A_{ij}=\operatorname{softmax}_j(q_i^\top k_j/\sqrt{d_h}+b_{ij}^{geo}+m_{ij}^{key}).
$$

SDPA：Q/K/V `[B,H,M,d_h]`，几何偏置与 key mask 合并；显式 mask 用 `is_causal=False`，eval dropout=0。query 分块读全部 key，仅拼接输出 Token，不拼接完整逐边特征/注意力矩阵；自动后端，允许 math。输出投影后接 Post-GC。

#### FFN 与残差正则化

SwiGLU FFN 定义为：

$$
\operatorname{FFN}(X)=W_o[\operatorname{SiLU}(W_gX)\odot W_vX].
$$

默认 LayerNorm，FFN 隐层取 `hidden_dim` 或 `expansion`。CA/EMA 关闭为恒等，Attention 关闭跳过整个分支，门关闭系数1；Local GC=0 且 CA/EMA 关闭时跳过局部残差。Dropout：GC/CGC 及普通 MLP 隐层；FFN 乘积后、输出投影前；Attention 权重及 `projection_dropout` 输出投影后；Block 在门控后、LayerScale/DropPath 前。各字段不重复，MLP 末层默认线性、无 dropout。

DropPath 按全部观测 GRC 的执行顺序分配。令 Block 编号为 $i=0,\ldots,B_g-1$：

$$
p_i=p_{\max}\frac{i}{\max(1,B_g-1)}.
$$

`encoder.drop_path_max` 默认0.05，按固定网络的全部观测 GRC 深度分配。分支按样本广播，训练按存活率缩放，eval 关闭；Stem、Structure、Decoder 无 DropPath。

### 3.4 层级编码与观测记忆

从 `memory.fine_source_stage` 均衡选细锚点（默认384），保留源索引。细粒度记忆融合全部 Encoder stage 的输出（默认 Fine、Regional、Global），不单独融合 Stem 输出。各 stage 特征分别投影至 D；细锚点所属源级通过已保存索引直接 gather 对应有效特征，不查询或插值。同一源级存在重合坐标时仍以实际选中点的索引为准。其他级按有效近邻逆距离归一化插值（默认3，不足按实际数）；所选有效近邻含零距离时，仅对其中零距离候选特征取均值，不执行零距离除法；按 Encoder stage 执行顺序拼接后，`fusion_hidden_dims` MLP 输出每个 stage 的融合 logit，以有效级别 mask 执行 softmax 并加权求和。`coarse_source_stage` 均衡采样 `coarse_tokens`（末级128），不足 padding/mask，独立投影；细粗各加层级嵌入。

按 `memory.output_norm` 逐 Token LayerNorm(D)，清零 padding；输出 $F_o\in\mathbb R^{B\times M_o\times D}$、位置 $A_o$ 及 mask。$M_o$ 为细粗容量之和（默认512）。

### 3.5 结构编码与结构记忆

#### 结构查询及空间参考

结构 Token 为潜在结构特征，不直接对应板件或补全点。观测特征经 masked mean 得到 g，并结合学习查询 $Q_l$ 构造初始结构特征与空间参考：

$$
Z_l^0=Q_l+W_g g,\qquad
U_l^0=U_l^{learn}+\phi_{\rm init}(Z_l^0).
$$

$U^{learn}$ 为可学习三维位置，按 `reference_init_scale` 对称区间均匀初始化，可超观测范围。CGC 对全部结构 Token 使用连续核，无离散 KNN。

#### Continuous Geometry Convolution

Continuous Geometry Convolution（CGC）使用固定可配的连续核尺度 $r_s>0$：

$$
\Delta_{lm}=U_m-U_l,\quad d_{lm}=\|\Delta_{lm}\|_2,\quad
\eta_{lm}^{(s)}=[\Delta_{lm}/r_s,d_{lm}/r_s,\log(r_s+\epsilon)].
$$

沿用普通 GC 的瓶颈和逐元素消息形式：

$$
v_l=W_vZ_l,\quad
m_{lm}^{(s)}=\tanh(\phi_k(\eta_{lm}^{(s)}))\odot(v_m-v_l)+\phi_p(\eta_{lm}^{(s)}).
$$

连续权重直接用距离核和一个轻量学习偏置：

$$
b_{lm}^{(s)}=\phi_b([v_l,v_m-v_l,\eta_{lm}^{(s)}]),\qquad
w_{lm}^{(s)}=\operatorname{softmax}_m(-d_{lm}^2/r_s^2+b_{lm}^{(s)}),
$$

$$
u_l^{(s)}=\sum_m w_{lm}^{(s)}m_{lm}^{(s)},\quad
\alpha_l=\operatorname{softmax}_s(\phi_s([v_l,u_l^{(1)},\ldots,u_l^{(S)}])),
$$

$$
\operatorname{CGC}(Z,U)_l=W_o[v_l,\sum_s\alpha_l^{(s)}u_l^{(s)}].
$$

`continuous_bias_hidden_dims` 为标量偏置 MLP，替代 GC 权重 MLP。CGC 沿用 §3.2 的尺度参数归属（共享源投影、尺度门及输出投影，核/位置/偏置 MLP 按尺度独立），与普通 GC 不共享参数。连续核尺度固定可配，无观测密度/协方差统计。

#### 结构编码层

同一层内各分支使用当前参考位置 $U^l$，执行顺序如下：

1. 连续 GC → CA → Geometry EMA，PreNorm 门控残差。`geometry_conv_layers=0` 时连续 GC 为恒等，继续执行已启用的 CA/EMA；三者均关闭时，跳过整个局部残差分支，不将恒等映射再加至主路。
2. 读取固定 Observation Memory 的 Cross-Attention，query 空间参考为 $U^l$，key 为实际锚点位置 $A_o$；每头偏置以 $[U_i^l-A_{o,j},\|U_i^l-A_{o,j}\|_2]$ 为输入，门控残差。
3. 前置连续 GC → Structure Self-Attention → 后置连续 GC；相对几何偏置以 $[U_i^l-U_j^l,\|U_i^l-U_j^l\|_2]$ 为输入，门控残差。
4. SwiGLU FFN 残差，采用独立 PreNorm 与 LayerScale，不使用额外 Sigmoid 门。设前三分支的输出为 $T$，本分支输出为 $T+\gamma_f\odot\operatorname{Dropout}(\operatorname{FFN}(\operatorname{LN}_f T))$；Dropout 位置遵循 §3.3，不使用 DropPath。
5. 参考更新 $U^{l+1}=U^l+\rho_l\tanh(\phi_u(Z^{l+1}))$。

前三个启用的分支分别使用独立 PreNorm、LayerScale 及 `structure_encoder.gate` 分组 Sigmoid 门（关闭门时系数1），门输入为归一化特征与分支输出。Block Dropout 位于门控后、LayerScale 前。第四分支的 PreNorm 和 LayerScale 同样独立；各 LayerScale 按 `layer_scale_init` 初始化。Cross-Attention 的 Q 来自结构、K/V 来自观测，独立投影至内部维度，输出回结构通道。EMA 同 §3.3；$\rho_l$=`reference_step`（默认0.25）。

最终 Z 按 `structure_encoder.output_norm` 执行逐 Token LayerNorm，U 不归一化。参考 MLP 输出转 FP32 后与位置相加。输出 Z/U（默认64×256、64×3），通过 Plate/EOS 端到端学习。

## 4. 自回归 Decoder

### 4.1 历史几何编码

历史几何编码按以下顺序拼接：归一化中心 XYZ、面内长边与短边（降序）、厚度、$nn^\top$ 的6个独立分量（xx,yy,zz,xy,xz,yz）、四个相对中心的中面角点的池化编码（mean 后 max）。共享角点 MLP：3→`corner_hidden_dims`（默认32→64），末维 $C_c$；空列表直接取3维。角点 MLP 不使用 Dropout，四角 mean/max 拼接为 $2C_c$ 维；全部输入（默认140维）经 `history_encoder.hidden_dims` 及最终 Linear 输出 `decoder.dim`。`history_encoder.dropout` 仅作用于池化后的普通历史编码 MLP 隐层，不作用于逐角点特征。BOS 为独立学习向量。几何计算采用 FP32。等价板件表示在相同网络状态及池化后随机掩码下对应相同历史编码（允许浮点舍入差异）。

历史 `[BOS,P1,...,Pt]` 的末位置预测下一板或 EOS。

### 4.2 Decoder Block

#### 层内执行顺序

每层采用 PreNorm 及独立 LayerScale，按以下顺序执行残差更新：

1. 前置因果 Conv1d 堆栈、逐 Token 通道门控。
2. 带板件关系偏置的历史 Self-Attention，门控残差。
3. Structure Cross-Attention，独立残差。
4. Observation Cross-Attention，门控残差。
5. 后置因果 Conv1d。
6. SwiGLU FFN。

前/后卷积各为一个残差分支，顺序单元 Conv1d→激活→逐 Token MLP/Linear（空 `pointwise_hidden_dims` 为单层 Linear），输出 Decoder 宽度。左填充 `dilation*(kernel_size-1)`，stride=1、内部 padding=0、默认 depthwise；卷积 dropout 在单元输出，深度0跳过分支。前置输出经当前 Token 的 `channel_gate`（$2\sigma$）门控，不跨历史池化。该门控末层 Linear 权重采用 N(0,0.001²) 初始化、bias=0，使初始门值接近1。Self-Attention 分组 Sigmoid 门输入为 PreNorm 与分支输出拼接，按组广播。前置通道门输入为前置卷积堆栈当前 Token 的输出，输出逐通道乘回该更新量。Decoder 的 `dropout` 作为各启用残差分支的 Block Dropout，位于门控（若有）之后、LayerScale 之前；与 `causal_conv.dropout`、`attention_dropout`（Attention 权重）、`ffn.dropout` 的作用位置独立。不增加 DropPath 或额外输出归一化。以下双记忆残差公式省略仅训练时生效的 Block Dropout。

#### 历史关系与位置编码

当前板件 i 相对于历史板件 j 的关系特征为：$c_j-c_i$、距离、$|n_i^\top n_j|$、$|n_i^\top(c_j-c_i)|$、$|n_j^\top(c_i-c_j)|$。每新增位置构造一次原始向量，各层 MLP 独立输出每头偏置，含自身。涉及 BOS 的关系（含 BOS 自身）使用各层一份独立的每头学习偏置（初始化0），不设几何；`relation_bias.enabled=false` 跳过关系构造及偏置。

生成位置编码按历史索引 t 动态计算标准 sinusoidal encoding：

$$
PE(t,2j)=\sin(t/10000^{2j/D}),\quad PE(t,2j+1)=\cos(t/10000^{2j/D}).
$$

D=`decoder.dim`，BOS 索引0，每 ADD 加1；即时计算，无长度表，奇数末维取 sin。每步将 PE(t) 以 FP32 计算、转至当前 Token 的 dtype，在进入第一层 Decoder Block 前与 BOS/历史板编码相加一次；后续各层不重复添加，已缓存历史不再编码。

#### 双记忆交叉注意力

结构记忆与观测记忆采用串联残差：

$$
H_s=H+\gamma_s\operatorname{CrossAttn}(\operatorname{LN}_sH,Z),
$$

$$
Y_o=\operatorname{CrossAttn}(\operatorname{LN}_oH_s,F_o),\quad
H'=H_s+\gamma_o\sigma(\phi_g([\operatorname{LN}_oH_s,Y_o]))\odot Y_o.
$$

各分支 PreNorm 特征经 `reference_hidden_dims` MLP 预测 query 三维位置 $p_q$，以 $[p_q-p_k,\|p_q-p_k\|_2]$ 经 `bias_hidden_dims` MLP 输出每头偏置，其中 key 位置 $p_k$ 分别取结构记忆 U 或观测记忆 $A_o$。Q 取 Decoder，K/V 取对应记忆，各自投影，输出 Decoder 通道。观测读取结构更新后的状态；`memory_gate` 仅门控观测分支，按组广播，关闭系数1。记忆只读。`spatial_bias=false` 跳过位置预测（若有）及偏置。

### 4.3 板件预测头与参数初始化

最终特征经 `prediction_heads.shared_hidden_dims` 投影（末项为共享输出宽度，空列表恒等）；各 Head 经配置隐层及最终 Linear 输出：

| Head | 原始维度 | 参数化 |
| --- | ---: | --- |
| Center | 3 | 归一化中心，线性输出 |
| Rotation | 6 | 单位方向及叉积正交化生成 $R=[u,v,n]$ |
| Extents | 2 | Softplus + 必要正下限 |
| Thickness | 1 | 归一化正厚度 |
| EOS | 1 | ADD/EOS 二分类 logit |

各尺寸 $s=\epsilon_{\rm size}+\operatorname{softplus}(z_s)$（$s\in\{L,W,h\}$），下限默认 $10^{-6}$，无厚度上限/比例限制。仅全新训练时厚度初值默认 $h_0$（§5.2）；严格加载完整权重时不需要 $h_0$ 来构造网络，初始化规则见 §8.5；各尺寸初始偏置 $\operatorname{softplus}^{-1}(\max(s_{\rm init}-\epsilon_{\rm size},\epsilon_{\rm size}))$，显式初值不改变损失尺度。中心不限包围盒。最终 Linear/旋转/尺寸 FP32（§8.3）。

各 Head 最后 Linear 权重初始化为 N(0,0.001²)；Center bias=0，Rotation bias=`[1,0,0,0,1,0]`，尺寸偏置按上式，EOS bias 按配置（默认−2）。不覆盖加载权重。6D 旋转由两个三维向量 $a,b$ 生成：

$$
u=\operatorname{normalize}(a),\qquad
\hat b=\operatorname{normalize}(b),\qquad
q=u\times\hat b,\quad
n_0=\operatorname{normalize}(q),\quad
v=\operatorname{normalize}(n_0\times u),\quad n=u\times v.
$$

安全单位化：$\epsilon=10^{-6}$，$s=\max_k|x_k|$，$d=\max(s,\epsilon)$，$y=x/d$。若 $\|y\|_2<\epsilon/d$，先替换安全单位轴，再除以范数；a 取 x 轴，b 取与 u 最不平行的坐标轴。若 $\|u\times\hat b\|_2<10^{-6}$，同样替换 $\hat b$ 并重算叉积。用 `vector_norm`，除法前保护分母/回退，禁止事后 where 掩盖非法除法。第二轴再单位化，重建 n，按列拼成右手 R。非退化时等价 Gram-Schmidt；回退路径不保证有效梯度。

保留参数化前的12维 FP32 几何输出（顺序 `center[3], rotation_a_b[6], extent_L_W[2], thickness[1]`）及 EOS logit，防止 Softplus/旋转回退掩盖非有限值。初始化使用数值稳定的 Softplus 反函数（例如对正值 x 使用 `x + log(-expm1(-x))`）；最不平行坐标轴并列时按 x/y/z 顺序。

### 4.4 增量解码接口与缓存

训练与推理共用增量接口（§6），只传入归一化 XYZ 与有效掩码。数据对象定义如下：

| 对象 | 字段与形状 |
| --- | --- |
| Memory | 观测特征 F_o、位置 A_o、mask；结构特征 Z、位置 U；每层两份记忆的预投影 K/V |
| Plate | 归一化 FP32：`center[B,3]`、`rotation[B,3,3]`、`extent[B,2]`、`thickness[B,1]` |
| DecodeState | 每层历史 Self-Attention K/V、各因果卷积输入缓存、历史板中心 `[B,t,3]`、法向 `[B,t,3]`、下一位置索引 |

`model.encode` 构造固定 Memory，`model.init_decode_state` 初始化空缓存及位置索引0。首次调用 `model.decode_step` 时传入 `prev_plate=None`，处理 BOS；后续调用处理最新 ADD 板件，追加中心及法向并更新关系和缓存。`decode_step` 返回 `(out,new_state)`：`out.geometry_raw[B,12]`、`out.plate`、`out.eos_logits[B]`。候选板未 ADD 不入历史；BOS 仅计位置及特征缓存。处理 BOS 后下一位置索引为1、历史板中心/法向长度为0、每层历史 K/V 长度为1；处理第 t 块已 ADD 的板后下一位置索引为 t+1、板历史长度 t、K/V 长度 t+1。训练和推理均只传最近一次 ADD 的板，下一候选不提前进入缓存。

双记忆 K/V 每层每序列仅投影一次（`[B,H_l,M,d_{h,l}]`）。历史编码及原始关系每新增板计算一次，不存完整关系矩阵；各层关系 MLP 独立。Self-Attention 函数式 `torch.cat` 追加 K/V，单步读含当前 Token 的合法历史（`is_causal=False` 配 mask）。每卷积单元缓存最近 `dilation*(kernel_size-1)` 输入，初始左零填充，核宽1为空。仅持当前 state；autograd 可能保留旧前缀，训练显存不等于最终缓存。Checkpoint 输入旧缓存及当前 Token、返回新缓存，外部更新，不修改共享对象。

训练过程中，预测板件、关系特征及缓存均保留计算图，不执行 detach，支持完整跨步反向传播。

## 5. 无序板件直接监督与 EOS

### 5.1 归一化几何监督

归一化几何监督采用 SmoothL1 函数，与几何评价容差相互独立：

$$
\rho_\beta(z)=
\begin{cases}
z^2/(2\beta),&|z|<\beta,\\
|z|-\beta/2,&\text{otherwise}.
\end{cases}
$$

`loss.smooth_l1_beta` 默认0.02，阶段 `train.smooth_l1_beta_multiplier` 调整稳健区间。

### 5.2 预测板与参考板的几何代价

本节所有中心、角点、长度、宽度和厚度均为用户提供坐标系下的归一化值。每板四个循环排列的中面角点：

$$
a_{i,k}=c_i+\alpha_k L_i u_i/2+\beta_k W_i v_i/2,\quad
(\alpha_k,\beta_k)\in\{(-1,-1),(1,-1),(1,1),(-1,1)\}.
$$

参考角点同理。$\mathcal D_4$ 为八种循环/反向排列，用于消除等价矩形参数歧义。预测板 i 与参考板 j 的几何代价：

$$
C_{ij}=\min_{\pi\in\mathcal D_4}
\frac14\sum_{k=1}^{4}\rho_\beta\left(\|a_{i,k}-a_{j,\pi(k)}^*\|_2\right)
+w_h\rho_\beta\left(\frac{|h_i-h_j^*|}{h_0}\right).
$$

厚度损失平衡量定义为：

$$
h_0=\operatorname{median}_{s\in\mathcal D,\,j}(h_{s,j}^*).
$$

$\mathcal D$ 为本 run 所用数据库快照中的全部配对记录，$h_{s,j}^*$ 为归一化参考厚度。数据库准备方在离线制作索引时计算所有参考板厚度的全局中位数（每块参考板等权，偶数项取中间两项均值，离线增强记录按独立样本计入），写入 `metadata.thickness_median_normalized`。工程启动时只读取该元数据，不为计算 $h_0$ 遍历数据库。$h_0$ 取该中位数与 `geometry.size_floor_normalized` 的较大值，在同一 run 内固定，仅用于训练损失及新网络预测头初始化，并记录在训练日志或 run 元数据；不作为模型独立推理依赖。

$w_h$=`loss.thickness_weight`（0.02）。匹配与可微损失共用 $h_0,w_h,\beta$，阶段 beta 倍率同时作用两项。日志记录未加权角点项、加权厚度项及匹配后平均绝对归一化厚度误差。

### 5.3 无序集合一一匹配

训练时，具有 N 块参考板件的样本自主生成 N 块预测板件；依据 §5.2 构造 N×N 代价矩阵，并求解全局一一匹配：

$$
\pi^*=\operatorname{argmin}_{\pi\in S_N}
\sum_{i=1}^N C_{i,\pi(i)},\qquad
L_{\rm plate}=\frac1N\sum_{i=1}^NC_{i,\pi^*(i)}.
$$

每对板件先计算4×4角点代价 `D[k,l] = SmoothL1(norm(a[k]-a_ref[l]), beta)`，再按八种 D4 排列读取对应四项求均值并取最小值，最后加厚度项。匹配矩阵与匹配后的可微代价共用此实现；可按板件对分块，避免全量逐排列距离张量。等价最小项允许任选，匹配后从原预测张量重算并保留梯度。每样本执行一次 `scipy.optimize.linear_sum_assignment`：

- GPU FP32 no_grad 构造矩阵，CPU 匹配；按索引重算 N 组可微代价，同公式/参数，无未匹配反向图。
- 一一匹配全部参考，不改变历史。
- 参考排列不影响最优损失；并列最小项允许任选。

### 5.4 EOS 监督

读取 t 块自身历史后输出 EOS logit $s_t$，BOS 对应 t=0。参考目标 N>=1：

$$
y_t=0\quad(0\le t<N),\qquad y_N=1.
$$

每样本平衡 ADD 和 EOS 的标准二分类交叉熵：

$$
L_{\rm eos}=\frac12\left[
\frac1N\sum_{t=0}^{N-1}\operatorname{softplus}(s_t)
+\operatorname{softplus}(-s_N)
\right].
$$

ADD 与 EOS 分别归约，Sigmoid 输出不视为已校准概率。EOS 表示序列完成，不代表几何合格。监督范围为 t=0…N，超过参考板数的生成状态不受直接监督。

### 5.5 总训练目标

$$
\boxed{L=\lambda_pL_{\rm plate}+\lambda_eL_{\rm eos}.}
$$

$\lambda_p,\lambda_e>0$，默认1、0.1；所有阶段均启用。损失逐样本归约，再按实际累计样本平均。

## 6. 变长自回归训练与推理

### 6.1 自回归训练

训练外层依据参考板件数 N 展开 N+1 个生成步骤。展开过程忽略中途 EOS 判定，历史始终使用自身预测。`beta`、`lambda_p/e`、`amp` 取阶段有效值。`sample_autocast(amp)` 为独立 `torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(amp=="bf16"))`，范围见 §8.3。

```python
with sample_autocast(amp):
    memory = model.encode(points, point_mask)
    state = model.init_decode_state(memory)
    prev = None
    pred_plates, pred_geometry_raw, eos_logits = [], [], []
    for t in range(N + 1):  # 仅外层监督过程知道 N
        out, state = model.decode_step(memory, state, prev_plate=prev)
        eos_logits.append(out.eos_logits)
        if t < N:
            prev = out.plate
            pred_plates.append(prev)
            pred_geometry_raw.append(out.geometry_raw)

# 合并检查所有 EOS logits 及实际 ADD 的原始/参数化几何；
# 未使用的终端候选几何不纳入检查。
require_finite_predictions(pred_geometry_raw, pred_plates, eos_logits)
pred_plates = stack_plates(pred_plates)  # 按 §8.2 沿板件维拼接，保持梯度

# 两处使用同一 FP32 几何公式、beta、h0 与 thickness_weight。
with torch.no_grad():
    C = plate_cost_matrix(pred_plates, target_plates, beta, h0, thickness_weight)
    C_cpu = C.cpu().numpy()
    if not np.isfinite(C_cpu).all():
        raise FloatingPointError("non-finite matching cost")
    row, col = linear_sum_assignment(C_cpu)
row_idx = torch.as_tensor(row, device=C.device, dtype=torch.long)
col_idx = torch.as_tensor(col, device=C.device, dtype=torch.long)
# take_plates 对原始参数张量索引，不切断预测历史梯度。
loss_plate = matched_plate_cost(
    take_plates(pred_plates, row_idx),
    take_plates(target_plates, col_idx),
    beta, h0, thickness_weight,
).mean()
loss_eos = balanced_eos_bce(eos_logits)
loss = lambda_p * loss_plate + lambda_e * loss_eos
if not torch.isfinite(loss).item():
    raise FloatingPointError("non-finite training loss")
if not loss.requires_grad:
    raise RuntimeError("training loss has no gradient path")
loss.backward()  # 单样本未缩放损失，窗口末按实际样本数归约梯度
```

`require_finite_predictions` 在无梯度模式下合并检查实际 ADD 的原始及参数化几何，以及全部 EOS logit。预测、代价、损失或梯度出现非有限值时，报错并停止训练。每个样本独立执行前向、匹配和反向传播，随后释放计算图；每个 DataLoader batch 计为一个 micro-batch，梯度按实际累计样本数归约（§8.3）。

### 6.2 统一自主推理

统一生成函数接收已加载的网络、采样后的归一化 XYZ、有效掩码及运行参数，返回板件集合与终止状态。正式抽样评价、独立 checkpoint 评价和独立推理均调用该函数。参考模型及参考板数不参与生成。统一生成函数采用单样本 B=1；不在 decode_step 内部读取运行保护或判断 EOS，动作决策由统一生成函数负责。

独立推理按 §8.5 加载模型权重及 `inference_config`，按 §2 读取、采样当前 TXT XYZ，再执行统一生成函数。不得初始化训练 Dataset、连接训练数据库、加载训练统计或读取参考模型。

```python
# 调用前设置 model.eval()；amp 取部署/正式评价配置。
eos_logit_threshold = math.log(eos_threshold) - math.log1p(-eos_threshold)
guard = runtime_guard(timeout_seconds)  # 使用单样本生成时间
with torch.inference_mode(), sample_autocast(amp):
    memory = model.encode(points, point_mask)
    state = model.init_decode_state(memory)
    prev, plates = None, []
    termination = None
    while True:
        termination = guard.check()  # None / "timeout" / "cancelled"
        if termination is not None:
            break
        out, state = model.decode_step(memory, state, prev_plate=prev)
        logit = out.eos_logits.float().item()  # 已同步本步 GPU 输出
        termination = guard.check()
        if termination is not None:
            break
        if not math.isfinite(logit):
            termination = "numerical_error"
            break
        if logit >= eos_logit_threshold:
            termination = "eos"
            break
        if not geometry_is_finite(out.geometry_raw, out.plate):
            termination = "numerical_error"
            break
        termination = guard.check()
        if termination is not None:
            break
        prev = out.plate
        plates.append(prev)
```

`infer.eos_threshold` 默认0.5，取值范围为(0,1)，正式评价固定；独立推理可显式覆盖。EOS 仅检查动作 logit；ADD 合并检查原始及参数化几何（`geometry_is_finite`）。非有限值记 `numerical_error`；空 EOS 计评价失败。

运行保护采用单样本生成墙钟时间（单调时钟，包含 GPU 编码/记忆构造及各解码步；不含文件读取和 CPU 评价）。进入编码前先检查取消/超时；若已触发，直接返回空板集合及相应失败状态。上方伪代码展示进入编码之后的正常循环；外层负责将可恢复数值/资源/运行异常转换为明确失败状态并保留已 ADD 的有限板，不能将异常当 EOS。正式抽样评价和独立 checkpoint 评价均使用 `evaluation.sample_timeout_seconds`（默认120秒），超时样本记为失败后继续评价。独立推理采用模型内保存的 `runtime.sample_timeout_seconds`（默认 null），可显式覆盖，并支持取消。运行保护不保证中断执行中的 GPU kernel；资源及计算异常由外层记录，必要时终止运行。

### 6.3 训练期间的固定抽样评价

训练日志分别记录 Plate、EOS 损失及 ADD、EOS 准确率（训练日志以 logit>=0 为 EOS、否则 ADD；ADD 在每样本前 N 步归约，EOS 为第 N 步是否正确，再对窗口内样本等权平均；不影响训练或正式评价阈值）。正式评价对 §7.3 确定的固定随机抽样集合逐个执行自主生成，记录正常 EOS 结束率、非空正常完成率、几何质量，以及预测板数少于、等于和多于参考板数的情况。不得使用参考板数或最佳前缀控制评价生成。正式评价频率见 §8.4；不要求扫描或生成数据库中的其余样本。

## 7. 模型几何评价

模型评价仅使用预测及参考板件集合，不使用扫描点，不要求逐板对应，也不参与训练。预测板件和参考板件均在用户提供的归一化坐标系直接比较；参考直接读取原始归一化 JSON 参数，不从 FP32 训练目标反算。几何计算采用 CPU float64，不执行坐标或单位转换。独立 JSON 评价与正式抽样评价共用几何接口，终止状态处理见 §7.3。

主要评价指标为有限矩形中面的几何质量。材料 IoU 为可选辅助指标，默认关闭。

### 7.1 主要板面几何质量

设板集合的中面为 $S_i$，面积 $A_i=L_iW_i$。点 x 到有限矩形中面的精确距离：

$$
q=R_i^\top(x-c_i),\quad
d(x,S_i)=\sqrt{\max(|q_1|-L_i/2,0)^2+\max(|q_2|-W_i/2,0)^2+q_3^2}.
$$

点到另一模型全部中面集合的距离为 $d(x,\mathcal S)=\min_i d(x,S_i)$。使用 CPU float64 和普通分块 NumPy 或 PyTorch 运算计算有限矩形距离。

每板采用局部 $g\times g$ 均匀中点面积积分，权重 $A_i/g^2$。两个局部轴坐标分别为 $((k+0.5)/g-0.5)L_i$ 与 $((l+0.5)/g-0.5)W_i$，$k,l=0,\ldots,g-1$，法向坐标0；距离按源板面积积分加权，不按板数平均。$\mathcal S^*$、$\mathcal S$ 分别为参考、预测中面集合：

$$
C=\frac{\sum_j\int_{S_j^*}\mathbf 1[d(x,\mathcal S)\le\varepsilon]\,dA}{\sum_j A_j^*},
\qquad
Q=\frac{\sum_i\int_{S_i}\mathbf 1[d(x,\mathcal S^*)\le\varepsilon]\,dA}{\sum_i A_i},
$$

$$
F=\frac{2CQ}{C+Q}.
$$

空预测 C=Q=F=0，C+Q=0 时 F=0。报告 C/Q/F、输入坐标系下的双向平均距离 $\bar d$（两方向各按源面积加权，再平均）。$D^*$ 为归一化参考全部中面角点最大两两距离，$\varepsilon=\text{surface\_tolerance\_ratio}\cdot D^*$（默认比例0.01），相对距离 $\bar d_{\rm norm}=\bar d/D^*$。$D^*$ 仅用于几何评价，使用 CPU float64 分块求最大角点两两距离，不构造完整距离矩阵；合法非退化参考应满足有限正 $D^*$，不满足则报告评价失败，不以任意默认尺度替代。g 默认16，正式与独立评价规则一致。空预测的双向距离和相对距离均为未定义（JSON `null`）。

允许拆/合板；各板独立面积计权，重复/重叠可能抬高 Q/F，不去重或惩罚板数。中面指标衡量主要板面几何覆盖及准确性，不衡量板件唯一性或厚度正确性；厚度及材料重合情况可结合 §7.2 辅助观察。

### 7.2 材料 IoU（可选辅助评价）

预测与参考板组成联合列表（先预测后参考，各自保留输入顺序），每板局部盒体内均匀生成固定数量积分位置（默认2048）。每次单对象评价重新以 §8.2 `eval_integral` 派生种子初始化独立 `np.random.Generator(np.random.PCG64(seed))`；按联合列表顺序、每板生成 `[K,3]` 的 `[0,1)` 均匀值，再平移缩放至局部盒体。由列表中最早覆盖该位置的板唯一贡献。有限积分估计可受板件顺序与样本数影响，不宣称为精确 IoU。材料成员关系使用 §1.1 解析盒内判定。

令 $m_{ik}$ 表示位置 $z_{ik}$ 不属于列表中更早的任何板，$o_{ik}$、$o_{ik}^*$ 分别表示属于预测、参考并集，$v_i=L_iW_ih_i$：

$$
\widehat V_\cup=\sum_i v_i\operatorname{Mean}_k(m_{ik}),
\quad
\widehat V_\cap=\sum_i v_i\operatorname{Mean}_k(m_{ik}o_{ik}o_{ik}^*),
\qquad IoU_V=\widehat V_\cap/\widehat V_\cup.
$$

`evaluation.volume_iou` 默认 false，仅报告，不参与 best。交并集共用积分点、CPU 分块，可 AABB 筛选；空预测0，对法向偏移敏感。

### 7.3 模型选择与评价执行

#### 固定抽样评价集合

正式训练开始时，依据 `evaluation.seed` 独立派生评价抽样种子，从本 run 数据库的连续主键 `0…S−1` 中无放回均匀随机抽取 K=`min(evaluation.sample_count,S)` 个不同索引（`sample_count` 默认128），使用独立 Python `random.Random(seed).sample(range(S), K)`，再按索引升序形成固定评价顺序。仅查询所选记录以获取 sample_id，不读取其他记录。记录数据库 ID、S、实际 K、固定索引及其 sample_id；同一 run 所有正式评价使用完全相同的集合及规则。不从训练抽样范围排除这些记录；这不是独立验证集或测试集，也不为评价遍历大型数据库。

#### 最优模型选择规则

best 基于固定抽样评价集合的自主生成结果选取。评价仅反映该数据库抽样集合上的分解表现，不代表全库精确表现或独立泛化能力。排序优先级如下：

1. 评价集合全部 K 个样本的平均中面 F-score 越高越好；
2. 同分时，非空且 EOS 正常完成的样本比例越高越好；
3. 再同分时，非空且正常完成样本的平均归一化双向中面距离越小越好。

`ranking_decimals` 默认4，三个排序量均先以 Python `round(value, ranking_decimals)` 舍入再依次比较（距离越小越优），完全同分保留原 best；距离项的有效样本集合可能不同，仅作辅助。IoU/板数不参与排序。

#### 失败样本与指标归约

非正常终止或空预测的样本计 C=Q=F=0；启用 IoU 时计0，未定义距离记为缺失。平均 F、EOS 正常结束率（含空 EOS）、非空正常完成率均以固定评价集合的实际 K 为分母。记录空预测/超时/数值及其他异常；无非空正常样本不更新 best。读取或解析失败等可恢复的单样本错误按评价失败记录，不补抽替代样本。C/Q/F 及启用的 IoU 均按全部 K 个样本等权平均；距离仅在非空正常完成且几何评价成功的样本上取均值，无有效距离时为 null。生成 EOS 率按实际生成终止状态统计；非空正常完成率仅计终止为 EOS、预测非空且评价可正常计算的样本。读取错误的未知板数记 null，不强行归为少/等/多；板数比较只在两侧板数已知且正常完成的样本上统计并记录该有效样本数。

#### 正式抽样评价与状态恢复

正式评价固定权重类型（`evaluation.use_ema=true` 且 EMA 启用时用 EMA，否则 raw）、基础采样/loader/compute/amp、固定评价样本、EOS 阈值、容差、积分种子及时间保护，不用阶段覆盖。last 的 `weights_kind` 记录实际评价权重类型；独立评价 last 默认 raw，需显式 `--weights ema` 才选择 EMA，不因历史评价使用 EMA 而自动切换。

评价在更新边界（无计算图）执行。退出训练 autocast，保存训练主进程的 Python、NumPy、PyTorch CPU/CUDA RNG 状态及阶段执行设置；切 EMA 前独立 detach/clone 参数及 buffer（可 CPU），`load_state_dict(strict=True,assign=False)` 原位加载，保留优化器参数引用。eval/inference_mode/逐样本 autocast，关闭激活检查点，并调用 §6.2 统一生成函数。以 `try/finally` 在退出上下文后恢复 raw 快照、原模式（含冻结模块）、阶段计算及激活检查点设置、训练 RNG 状态；禁止浅层 state_dict 作为独立快照。评价 DataLoader 使用单样本 batch、固定索引顺序及独立 `torch.Generator`；每次正式/独立评价重建该 generator，使用保存的基础 loader 配置。样本身份在固定集合建立时从索引确认；无法建立集合（数据库元数据/固定索引无效）属于整体失败。评价 Dataset 对可恢复的单样本读取/解析错误返回带 sample_index/sample_id 与错误信息的失败记录，或在单样本迭代外层按对应固定索引记录异常，确保失败也占固定集合一个位置；训练 Dataset 不吞异常。评价抽样及积分也使用各自独立固定种子 RNG，不消费训练随机抽样的 generator，不改变训练后续索引序列。

单样本超时/可恢复数值或资源异常计失败继续；整体评价取消或不可恢复异常不更新 best，部分结果仅供诊断。只有完成固定评价集合全部 K 个样本的正式评价才可更新 best；保存或独立复制实际评价权重后恢复 raw。独立阈值校准结果不参与正式 best 比较。

#### 独立评价

独立 checkpoint 评价通过 `--config` 中的 `data.database` 显式指定待评价数据库，不依赖原训练数据库路径。模型及推理配置、评价抽样数量/种子、几何评价规则、基础评价 loader 配置和时间保护均从模型文件加载（§8.5 的 `evaluation_config`）；外部 YAML 不覆盖这些规则。若数据库 ID 与保存的评价来源一致，要求 S 一致，复用保存的固定索引并核对所选 sample_id；若 ID 不同，按同一评价抽样规则从显式指定的数据库建立独立固定抽样集合。均不遍历整个大型数据库。生成调用 §6.2；参考模型由评价外层读取。last 的 raw/EMA 可用于诊断。允许通过 `--eos-threshold` 独立校准阈值，记录实际数据库 ID、索引、样本、阈值及评价规则，不更新训练 best。输出位置由 `--output` 指定。

仅对当前预测及参考 JSON 进行几何评价时，无需模型 checkpoint 或数据库；文件均由调用者指定。

独立 JSON 评价：`generation=autoregressive` 必须含 `termination`；有终止字段则非 EOS 按失败记分，部分几何仅诊断。无两类元数据的普通模型只报告纯几何指标，不推断 EOS；参考不要求生成元数据。参考 `patches` 必须非空；预测 `patches` 可为空（含 BOS 直接 EOS 或异常），按失败指标处理，纯几何空预测同样 C/Q/F=0、距离 null。JSON 输出统一严格 JSON（禁止 NaN/Infinity，未定义数值用 null）。

## 8. Windows 单卡训练与 CPU/GPU 协同

### 8.1 运行环境

目标运行环境：

| 组件 | 选型 |
| --- | --- |
| 系统 | Windows 11 x64 原生 |
| Python | 3.11.x |
| PyTorch | 2.10.0 官方 cu128 |
| CUDA Runtime | 12.8，随 wheel |
| GPU | RTX 50 / Blackwell / 单卡 |
| 精度 | BF16 主干，FP32 关键几何；CPU 几何评价 float64 |
| 工具 | venv、pip、YAML、TensorBoard/CSV、CloudCompare |

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy scipy plyfile pyyaml tensorboard
```

安装兼容 NVIDIA 驱动；单 GPU、原生 PyTorch eager/内置算子。不依赖 CUDA Toolkit/nvcc、WSL、第三方点云/稀疏卷积/FlashAttention 库、自定义编译算子或训练框架。

### 8.2 数据加载与 CPU/GPU 协同

CPU 负责按索引查询数据库、读取 TXT/JSON、空间采样、预取及每样本一次 Hungarian 匹配；GPU 负责编码、自回归生成、无梯度代价计算、匹配后可微损失、反向传播及参数优化。

Map-style Dataset 持有数据库位置及样本总数 S，`__len__` 返回 S，`__getitem__(sample_index)` 按主键读取一条配对记录，返回由 CPU Tensor 与基础元数据组成的普通字典。SQLite 连接以只读方式在各 worker 或 workers=0 的当前进程内按需建立，不跨 Windows spawn 序列化或共享连接。禁止初始化时枚举所有记录、读取全部 TXT/JSON 或把全部样本载入内存。参考板件数量允许随样本变化，字段定义如下：

| 字段 | 形状与类型 |
| --- | --- |
| `points`, `point_mask` | `[M,3]` FP32，`[M]` bool；M 为当前输入容量 |
| `target_plates` | 字典：`center[N,3]`、`rotation[N,3,3]`、`extent[N,2]`、`thickness[N,1]`，归一化 FP32 |
| `sample_index`, `sample_id` | 主键整数、字符串；评价时附参考模型位置或原始 float64 归一化板参数，供 §7 评价 |

模块顶层定义 `collate_fn(samples): return samples`，直接返回样本列表，不对目标板件集合执行 stack 或 padding。逐样本传 points/mask 及目标至 GPU；输入加 B=1，目标保留 N 维。`stack_plates` 逐字段沿首维 cat 为 N 板，保留梯度。输出直接使用预测的归一化参数。

Windows spawn：Dataset/collate_fn/worker_init 在模块顶层，入口 `if __name__ == "__main__":`。worker 仅 CPU；每 worker 设置 `torch.set_num_threads(loader.worker_threads)`。workers=0 时不传 `prefetch_factor`，且 `persistent_workers=False`（不因默认配置为 true 报错）；无需启动子进程。传输按 `loader.non_blocking`，采样/loader 改变时重建。训练采用下面的固定预算 batch sampler，每个 batch 恰有有效配置的 `train.batch_size` 个独立抽样索引，无数据集尾批、无遍历式 shuffle，默认 loader 见 §9。

#### 数据库随机抽样与随机源隔离

每次抽取在 `0…S−1` 上独立均匀、有放回；允许同一记录在同一 batch、累积窗口或不同 update 中重复出现，不强制覆盖全部样本，不做类别或板数平衡，不重新抽取失败记录。每阶段主进程创建独立 CPU `torch.Generator`，由 `train.seed` 和阶段序号确定性派生；batch sampler 每次 `torch.randint(0,S,(batch_size,),generator=g)` 产生一个 batch 的索引，按 §8.4 的预算有限次逐 batch yield，不创建数据库大小或全部训练预算大小的索引数组。传 `batch_sampler` 给 DataLoader 时不同时传 batch_size/shuffle/sampler/drop_last 等冲突参数。DataLoader 自身 worker 基础种子使用另一独立 generator，不与 batch sampler 共用；使用默认有序返回（`in_order=True`）。worker 仅根据收到的索引加载；预取不改变实际消费的抽样顺序及次数，阶段结束关闭该阶段 iterator，必要时重建 loader。

种子派生统一为 `int.from_bytes(sha256((str(seed)+":"+tag).encode("utf-8")).digest()[:8],"little") & ((1<<63)-1)`，使用非负整数配置种子，不使用 Python hash。`tag` 按用途固定：`space_sampling`、`train_draw/stage/{stage_index}`、`train_loader/stage/{stage_index}`、`eval_draw`、`eval_loader`、`eval_integral`；stage_index 从0开始。空间层级种子在已派生的空间采样种子上再派生，使用稳定位置标签（`input`、`stem`、`encoder/stage/{index}`、`memory/fine`、`memory/coarse`，复用锚点时不重复采样）。采样算法本体遵循 §2.3；不要求跨硬件逐位一致。训练开始时用 `train.seed` 初始化 Python、NumPy、PyTorch CPU/CUDA 模型随机源（NumPy 取 seed 对 $2^{32}$ 的余数）；模型随机源与数据库抽样隔离。评价随机源从 `evaluation.seed` 派生，评价固定索引与模型随机状态独立。评价时不重建或推进训练抽样 generator。

### 8.3 优化执行与计算资源管理

#### 混合精度

网络参数与 AdamW 状态采用 FP32。特征投影、MLP、Attention、FFN 和因果卷积采用 BF16 autocast，不使用 GradScaler；FP32 模式关闭 autocast。每完整样本独立上下文（编码、记忆投影、全部步），退出后 FP32 损失及 backward。不跨样本/更新/raw-EMA/阶段切换；保留默认权重缓存，不在同上下文先 no_grad 缓存参数再可微前向。

关键几何运算须显式关闭 autocast 并将操作数转换为 FP32，而非仅调用 `.float()`：

- KNN、相对坐标、距离、几何统计及邻域/Attention 几何描述；
- GC/CGC 等价分解的权重差及投影结果求和、距离核、权重归一化、消息加权归约、尺度 softmax 与空间参考位置构造/更新；学习型 MLP 的输出转 FP32 后参与这些运算，归约结果按后续特征层要求衔接；
- CA/Geometry EMA 的池化、softmax 及权重统计；几何历史构造、最终预测头 Linear（含 EOS）、旋转、尺寸、角点、匹配代价、BCE 和损失归约。

原生 SDPA 按支持的 dtype/mask 执行。CPU 几何评价采用 float64，FP32 matmul 默认 highest；可微距离用 `torch.linalg.vector_norm`，平方距离 `delta.square().sum(dim=-1)`，避免零点裸 sqrt。

#### 梯度累积与参数更新

累积窗口内逐样本执行反向传播。总损失不存在可微路径时，报错并停止训练。每阶段首个完整累积窗口，在更新前确认优化器所属可训练参数至少一个 grad 非 None（不要求所有参数有梯度或梯度非零）；否则报错，不执行 step、不推进计数。每个窗口消费 `accum_steps` 个完整随机 micro-batch；窗口末按实际样本数除梯度、设 LR、`clip_grad_norm_(...,error_if_nonfinite=True)`、AdamW step、递增全局/阶段 update、更新 EMA、`zero_grad(set_to_none=True)`。正常阶段结束总是在完整累积窗口之后，不存在数据库尾批或尾窗口；取消或异常时不将未完成窗口视为有效 update。非有限梯度报错，不推进 update/EMA。

#### Weight EMA

Weight EMA 与 Geometry EMA 相互独立。参数移动平均定义为：

$$
\theta_{\rm ema}\leftarrow\beta\theta_{\rm ema}+(1-\beta)\theta.
$$

Weight EMA 为 FP32 参数平滑与评价（默认 decay=0.999）；初始直接复制 raw 参数及 buffer。成功 update 的全局编号 k 从1开始；当 `k<=warmup_steps` 时每次复制 raw，之后当 `k % update_every == 0` 时更新（浮点状态 EMA，非浮点 buffer 复制）；不在失败更新、评估或阶段切换时额外推进 EMA。启用状态/decay/update_every/warmup_steps/device 全 run 固定；默认值见 §9。

#### 分块与激活检查点

计算分块遵循 §3。分块限制单次中间张量规模，不保证训练仅保留当前分块的激活。`train.checkpoint` 由训练外层设置，仅控制是否对已构造模块的可微训练计算使用激活检查点，不属于网络结构或权重配置。仅在训练执行且梯度启用时按选项使用 `checkpoint(use_reentrant=False,preserve_rng_state=True)`；冻结模块是否需要保留计算图仍由梯度路径决定。重计算沿用 autocast，显式输入 U/特征/记忆/缓存，不闭包引用变化状态；匹配及外部状态更新在外。正式评价及独立推理关闭全部激活检查点。按实测配置分块聚合 checkpoint，不截断历史。

#### 显存预算

按 §9.4 默认架构估算，网络参数量约为 33.6 M，FP32 网络权重约占 128 MiB。全参数训练时，FP32 权重、梯度、AdamW 一阶与二阶矩及 GPU Weight EMA 合计约占 642 MiB，不含激活、临时张量及 CUDA 运行开销。

双记忆及历史 Attention 在各层 Attention 内部宽度相同且 K/V 为 BF16 时，最终 K/V 缓存容量为 $2L_d(M_o+M_s+N+1)D_d\times 2$ 字节，其中 $L_d$、$D_d$ 为 Decoder 层数及内部 Attention 宽度，$M_o$、$M_s$ 为观测与结构记忆容量，$N$ 为已生成板件数。默认配置下，100 块板对应约 3.97 MiB。训练期间完整计算图及缓存前缀的实际占用不等于最终缓存容量。

默认输入容量为 8192 点，单样本执行，以下以约 100 块板的对象作为资源规划算例：

| 执行方式 | 峰值显存规划预算 |
| --- | ---: |
| BF16 训练，开启激活检查点 | 4–8 GiB |
| BF16 训练，关闭激活检查点 | 6–12 GiB |
| BF16 独立推理 | 1.5–3.5 GiB |

上述范围为基于张量规模及运行余量的工程估算，非实测峰值、最低硬件要求或保证上限。几何卷积消息及动态权重的激活、检查点划分粒度、SDPA 后端、CUDA 工作区和显存分配器均影响实际峰值。资源规划以 16 GiB 单卡为建议起点，24–32 GiB 提供更充分的实施余量；实际需求按 §11.2 测量。梯度累积采用逐样本反向传播，不同时保留多个样本的完整计算图。生成板数不受本预算算例限制。

### 8.4 多阶段训练与学习率退火

`train.stages` 为非空有序列表；`base_config` 为未覆盖全局配置，每阶段独立递归合并 `stage_config`（字典合并、列表替换），不继承上一阶段覆盖。所有阶段复用同一固定网络，模型结构及几何参数化配置不得被阶段覆盖；可覆盖项限于 §9.3。全部板件及 EOS 监督启用；覆盖范围见 §9。

#### 阶段预算与计数

每阶段仅指定正整数 `updates: U`，表示该阶段实际成功完成的 optimizer.step 次数。设 `batch_size=B`、`accum_steps=A`，则正常完成的阶段消费恰好 `U×A` 个 micro-batch、`U×A×B` 次独立数据库抽样（重复索引按实际抽样次数计）。batch sampler 的长度为 `U×A` 个 batch；不依赖数据库大小 S 决定训练周期，不设置按数据集轮次计数，不要求某条记录被抽到。

日志区分抽样次数、micro-batch、阶段及全局 update；板件数 N 不计入优化次数。阶段预算与实际数据库大小独立，学习率按实际 update 进度执行。训练失败时停止，不以补抽、跳过或伪造 update 完成预算。

#### 阶段内学习率退火

每阶段独立执行 warmup 与 cosine annealing，重新开始调度进度，默认继承 AdamW 动量。

初始学习率为 $\eta_{\max}$，最低学习率为 $\eta_{\min}=\eta_{\max}\cdot\text{min\_lr\_ratio}$，warmup 更新数 $W=\min(U-1,\operatorname{round}(U\cdot\text{warmup\_ratio}))$。本阶段更新序号 k 从 1 到 U；在 optimizer.step 之前确定本次 LR：

$$
\eta_k=
\begin{cases}
\eta_{\max}\,k/W,&1\le k\le W,\ W>0,\\
\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi u_k)),&k>W.
\end{cases}
$$

W>0 时 $u_k=(k-W)/(U-W)$，W=0 时 $u_k=(k-1)/(U-1)$；U=1 直接用 $\eta_{\max}$。其余阶段末达下限，模块 LR 乘本次基础 LR。

按阶段成功 update 编号的 `train.eval_every_updates` 正整数倍进行评价（默认1000，0仅阶段末）；阶段末须完成正式评价，已完成则不重复。取消/不可恢复异常停止训练，保留此前有效 checkpoint，不标记阶段完成。

### 8.5 参数状态、阶段切换与 Checkpoint

#### 阶段切换及参数冻结

每个训练 run 仅构建一次网络。EMA 独立复制初始化后的 raw 状态；浮点状态使用 FP32 平滑，非浮点 buffer 直接复制。阶段继承 raw/EMA/AdamW 矩及计数，更新 LR/Weight Decay，重启退火。`reset_optimizer` 覆盖全局默认（false），仅重建 AdamW（丢弃全部参数组的旧优化器状态，保留 raw/EMA 与全局计数）；betas 变化须显式重置。

固定参数组 `stem/encoder/memory/structure_encoder/decoder/prediction_heads` 覆盖全部参数、互不重复；AdamW 首次构造及重置时均按固定组顺序包含全部网络参数（含当前冻结参数），不得按 requires_grad 过滤参数；阶段切换及冻结/解冻不增删参数组。阶段可改 LR 倍率。冻结 requires_grad=False、eval、grad=None，AdamW 不更新；解冻仅在未重置 AdamW 且存在历史状态时恢复动量，否则使用新状态。阶段启动应用冻结配置后须至少有一个可训练参数，否则报错，不进入训练。model.train() 后恢复冻结模块 eval。双记忆 K/V 归属 decoder；按模块冻结，保留上游及未冻结路径梯度，不对整个 encode 使用 no_grad。

#### 模型文件序列化、写入与加载

模型文件采用统一的 `schema_version: 2`、`checkpoint_type: last/best`、`run_id` 元数据；每次独立训练创建唯一 run_id。本版的模型文件用于部署、独立评价及训练结果诊断，只保存权重及必要配置/来源记录，不保存 AdamW、训练 RNG、DataLoader、sampler 或训练进度恢复状态。运行中的多阶段训练在内存中连续执行，保持 §8.5 前述阶段状态继承规则。

模型文件仅包含普通容器、基础标量及 Tensor；`torch.load(path,map_location="cpu",weights_only=True)`，不序列化 Module/Dataset/Generator/ndarray。每个 last/best 在目标同目录写入唯一临时文件，`torch.save` 完成并 flush/fsync、关闭文件后用 `os.replace` 替换目标（Windows 下先关闭文件句柄）。写入或替换失败应报错，保留此前有效目标并清理临时文件；仅成功替换后记录保存成功。分别原子替换，不要求跨文件事务。

网络构造函数仅接收 `model` 与 `geometry`，按配置创建全部模块。计算分块及精度由运行侧设置，训练执行选项由训练外层设置。训练新建网络后读取数据库元数据计算 $h_0$，执行预测头特殊初始化。部署或独立评价直接按保存结构配置构造网络，不执行依赖 $h_0$ 的新头初始化，随后以 `strict=True` 完整覆盖参数及 buffer。加载后不得重新执行特殊初始化。模型结构变化只允许在新训练构造前生效，不修改运行中的网络；模型加载不允许外部结构覆盖、部分加载或权重迁移。

`infer.py` 与 checkpoint 数据集评价共用模型加载函数。校验模型文件 schema_version 与 checkpoint_type，按类型选择权重，不依据文件名或位置：best 使用 `weights` 及 `weights_kind`；last 默认读取 `raw`，显式 `--weights ema` 可选已保存 EMA，不存在时报错。`--weights raw/ema` 仅用于 last 权重选择。所有加载均为严格加载，不修改模型文件。部署优先使用 best，last 用于诊断。独立推理以 `map_location="cpu"` 加载文件，提取所选权重、`inference_config` 及必要来源元数据后释放完整容器及未选权重引用；在 CPU 构造并严格加载网络，释放临时权重引用后仅将网络移至目标 GPU。

#### 自包含推理配置

last 与 best 保存统一的 `inference_config`，由 `base_config` 提取，不使用阶段覆盖。独立推理默认设备为 `cuda:0`。

| 字段 | 内容 |
| --- | --- |
| `model` | 完整、固定的网络构造配置 |
| `geometry` | 几何参数化配置 |
| `data` | 仅 `num_points`、`sampling` |
| `sampling_seed` | 固定空间采样种子 |
| `compute` | 基础分块及计算精度配置 |
| `amp` | 基础 BF16/FP32 模式 |
| `infer` | EOS 阈值及输出选项 |
| `runtime` | 独立推理运行保护默认值 |

推理配置仅包含上表字段。`model`/`geometry` 保存完成默认值解析后的构造配置（保留必要的模块级覆盖和列表，禁止未解析的外部文件引用）。另存 `evaluation_config={"rules": base_config["evaluation"], "loader": base_config["loader"]}`，两者均保存解析后基础配置，且与阶段覆盖隔离。评价规则及固定抽样来源记录独立保存，不作为推理依赖。`run_id` 仅用于训练记录识别。独立推理参数覆盖仅对本次调用生效，不写回模型文件。模型加载与文件名称、存放位置无关。

#### 模型文件内容与保存时机

训练输出位置由 `train.output` 或显式 `--output` 指定；阶段名称必须唯一。新 run 不得静默覆盖非空训练目录；每个 run 初始无有效 best，不查找其他训练目录的模型。文件内容及保存规则如下：

统一模型文件键名（schema_version=2；此表约束序列化接口，不是新增训练状态）：

| 字段 | last | best |
| --- | --- | --- |
| `schema_version`, `checkpoint_type`, `run_id` | 2, `"last"`, 字符串 | 2, `"best"`, 字符串 |
| `inference_config`, `evaluation_config` | 必需 | 必需 |
| `raw` | FP32 raw state_dict | 无 |
| `ema` | EMA state_dict；未启用则 null | 无 |
| `weights` | 无 | 实际评价最佳权重 state_dict |
| `weights_kind` | 本次正式评价使用 `"raw"` 或 `"ema"`（不改变 last 默认加载 raw） | 实际保存权重类型 `"raw"` 或 `"ema"` |
| `stage`, `stage_index`, `global_update`, `stage_update` | 阶段名、从0起序号、成功更新数 | 同左 |
| `evaluation_source` | `{database_id, sample_count, actual_count, sample_indices, sample_ids}`；sample_count=S，actual_count=K，索引与 ID 数组一一对应 | 同左 |
| `evaluation_metrics` | 本次完整正式评价的汇总 | 实际最佳评价的汇总 |

last 是最近一次完成正式评价时的 raw/EMA 权重快照；best 保存实际参与最佳评价的权重。所有 Tensor 保存为独立 CPU 快照（不改变原参数设备）；禁用 EMA 时 last.ema 为 null。`evaluation_metrics` 至少包括 `mean_c`, `mean_q`, `mean_f`, `eos_rate`, `nonempty_completion_rate`, `mean_distance`, `mean_normalized_distance`、`valid_distance_count`、`sample_count`，启用 IoU 时增加 `mean_volume_iou`。失败情况按 §7.3 归约；缺失值为 null。模型权重文件可按其类型独立加载，不能把 `weights_kind` 当成 last 的默认诊断权重选择。
- 按 §8.4 的正式评价频率及阶段末完成正式评价，必要时先写入本次 best，恢复 raw 后写入 last。阶段末若已在同一 update 完成正式评价则不重复评价或写入。异常或取消时保留此前已成功保存的模型文件，不把不完整评价或未完成更新标记为有效结果。
- 日志记录本次基础/有效训练配置、阶段预算、数据库 ID 与 S、$h_0$、实际抽样次数、评价集合及指标；模型文件不保存全库样本列表或数据库路径，也不要求用于部署的机器具有数据库访问权限。

## 9. 配置规范

网络通过 `nn.ModuleList`、`nn.ModuleDict` 及构造函数实现。结构参数由 YAML 在构造期确定；重复层按配置深度创建，同一模块或 Encoder stage 内的重复层采用相同结构、独立参数。权重加载遵循 §8.5。

### 9.1 模块构造与初始化

普通 Linear/Conv1d 使用 PyTorch 默认初始化，未指定的普通 MLP 激活为 GELU、dropout 为0；LayerNorm weight=1、bias=0。Structure 学习查询、BOS 学习向量和细粗记忆类型嵌入使用 N(0,0.02²) 初始化；已明确的空间参考、预测头、LayerScale、ECA 和门控等初始化优先。MLP `layers` 计入最终输出 Linear；显式 `hidden_dims` 决定实际隐藏层列表，优先于由 layers/reduction/ratio 推导的宽度与层数。分组残差门控的隐层宽度以所属模块主残差通道 C 为基准，取 `max(1,floor(C*hidden_ratio))`（不以拼接后的2C为基准），无显式层数时使用一个隐层；输出维为组数。Channel Gate 与 MLP CA 的隐层宽度取 `max(1,floor(C/reduction))`，隐层数为 `layers-1`，输出 C 维。显式隐藏列表可为空。普通 Sigmoid 残差门采用默认 Linear 权重初始化及配置的末层 `bias_init`；特殊 ECA、Channel Gate 与 Geometry EMA 初始化按各自章节执行。末层规则见 §3.3。

### 9.2 固定网络构造规则

- `model.gc` 提供 GC/CGC 公共默认参数；Stem、Encoder Block 及 Structure Encoder 的 `gc` 字典分别覆盖其公共默认值，Encoder stage 可覆盖所属 Block 的公共配置。字典递归合并、列表替换，构造前一次解析完成。
- Encoder 各 stage 使用 `encoder.block` 公共配置与本 stage 的固定参数，`depth` 决定重复 Block 数，同 stage 内重复 Block 的结构相同、参数独立。Stem 至各 Encoder stage 的配置 Token 容量按执行顺序不递增；`encoder.transition_conv_layers` 仅在目标配置 Token 容量小于前级配置容量时生效，可由目标 stage 指定；不按实际有效点数改变结构（§3.2）。DropPath 按全部 GRC 深度分配。
- Structure Encoder 与 Decoder 分别由各自的 `layers`、`dim` 及公共子层配置构造。相同模块中的重复层使用同一结构配置，各层参数独立；历史编码、学习查询、BOS、观测与结构记忆和预测头均在所属模块中构造一次。层数或宽度修改仅在构造前生效。
- 显式 `hidden_dim`/`bottleneck_dim` 优先于比例；`hidden_dims` 仅列隐藏层，输出由接口决定；`history_encoder.corner_hidden_dims` 与 `prediction_heads.shared_hidden_dims` 为特征堆栈宽度列表，末项即输出维，空列表为恒等；末层线性输出。角点 MLP 不使用 Dropout（§4.1）。CA 为 eca/mlp 二选一，ECA 奇数核；MLP CA/门控宽度规则见 §9.1；EMA `pointwise_hidden_dims: []` 为单层投影。GC 瓶颈按 §3.2 取整，至少1维。Stem 卷积深度及已构造跨集合 Transition 的卷积深度至少1，其他卷积子堆栈允许0。
- Attention 自动 head_dim=主残差通道/heads，须整除；空间/关系几何偏置计算用 FP32，传入 SDPA 前按 Q/K/V dtype 转换可加偏置，并以 key mask 屏蔽无效 key；无效 query 输出清零，全部 key 无效时不调用全屏蔽 softmax。显式 head_dim 通过投影衔接。内部宽度为 heads×head_dim，输出回 query 所属模块的残差通道。各记忆与 Decoder 的 dim 可独立指定；每层 K/V 缓存按实际 heads、head_dim 构造。EMA/门控分组须整除对应通道。Conv1d 的 `groups: depthwise` 为输入通道数，否则为可整除通道数的正整数；卷积输出维保持 Decoder 宽度。各比例推导的隐藏宽度向下取整且至少1。
- Structure 使用连续核，`continuous_bias_hidden_dims` 替代 GC 权重 MLP，忽略观测专用半径/统计及未加权均值项；reference_init/update 隐藏列表定义位置 MLP，输出3维。
- 模块开关在构造前解析；关闭的分支不执行。没有开关字段的分支按正文固定执行，不擅自引入额外开关。未指定的 Linear（含 QKV 之外的输出投影）采用默认 bias=True；`qkv_bias` 只控制 Q/K/V。配置通过普通字典与构造函数解析，结构覆盖限于模块及 Encoder stage 级别。

### 9.3 训练阶段覆盖规则

阶段可覆盖 `data.num_points`、`loader`、`compute`，以及 `train` 下 batch_size、accum_steps、amp、optimizer、scheduler、checkpoint、freeze_modules、module_lr_multipliers、loss_scale、smooth_l1_beta_multiplier、eval_every_updates、log_every_updates；其余为 run 级固定项。`loss_scale` 分别乘 plate/eos（缺省1，结果为正）；阶段预算仅使用正整数 updates；stage 顶层 reset_optimizer 覆盖全局默认。

### 9.4 完整默认配置

以下为网络构造及训练运行的完整默认配置。文件位置由用户指定；推理配置按 §8.5 保存。

构造时检查必要字段、维度、容量及取值范围；明确要求正整数的 tokens/dim/heads/邻域 K/积分网格/分块/采样数/阶段预算/梯度累积不得为0，允许0的深度与频率按正文。所有比例、尺寸下限、连续核尺度和损失参数满足相应公式的有限性及正值要求；dropout/DropPath 取 [0,1)，EOS 阈值取 (0,1)，EMA decay 取 [0,1)，种子为 0…2^63−1 的整数。`fine_source_stage`/`coarse_source_stage` 必须解析到现有 Encoder stage（允许 Python 负索引），Encoder stage 列表非空。未知字段或不允许的训练阶段覆盖应明确报错，不得静默忽略。解析仅在构造及训练阶段切换时执行，不在每个样本或生成步骤中重新解析网络结构。正文明确不适用的继承项（如 CGC 的观测统计配置）按相应模块规则处理。

```yaml
data:
  database: data/index.sqlite3
  num_points: 8192
  sampling: {grid_resolution: 32}
loader:
  num_workers: 4
  prefetch_factor: 2
  persistent_workers: true
  pin_memory: true
  non_blocking: true
  worker_threads: 1

model:
  # 输入为用户已归一化的 XYZ，固定3维。
  gc:
    bottleneck_ratio: 0.5
    bottleneck_dim: null
    kernel_hidden_dims: [32, 32]
    position_hidden_dims: [32, 32]
    weight_hidden_dims: [32]  # 第一层等价分解，FP32 求和（§3.2）
    stats_hidden_dims: [32]
    scale_gate_hidden_dims: [64]
    include_unweighted_mean: false
    use_eigenvalues: false
    radius_factor: 3.0
    activation: gelu
    dropout: 0.0
  stem:
    tokens: 1024
    dim: 64
    input_projection_dim: 32
    conv_layers: 3  # GC 单元数
    neighbors: [16, 32, 64]
    layer_scale_init: 0.1
    gc: {}
  encoder:
    drop_path_max: 0.05
    transition_conv_layers: 1  # 目标 stage 可覆盖；仅配置容量减小时使用
    block:
      local_conv_layers: 1
      attention_pre_conv_layers: 1
      attention_post_conv_layers: 1
      ema_groups: 8
      gc: {}
      channel_attention: {enabled: true, type: eca, kernel_size: 3, reduction: 4, layers: 2, hidden_dims: null, activation: gelu}
      geometry_ema:
        enabled: true
        pointwise_hidden_dims: []
        geometry_conv_layers: 1
        neighbors: null
        share_group_weights: true
        gate_scale_init: 1.0
        gate_bias_init: 0.0
      global_attention: {enabled: true, head_dim: null, spatial_bias: true, bias_hidden_dims: [16], qkv_bias: true, dropout: 0.0, projection_dropout: 0.0}
      local_gate: {enabled: true, hidden_dims: [32], bias_init: 0.0}
      global_gate: {enabled: true, groups: 8, hidden_ratio: 0.5, hidden_dims: null, bias_init: 0.0}
      ffn: {expansion: 4, hidden_dim: null, activation: swiglu, dropout: 0.1}
      layer_scale_init: 0.1
      dropout: 0.1
    stages:
      - {tokens: 1024, channels: 96, depth: 2, neighbors: [16, 32, 64], heads: 4}
      - {tokens: 384, channels: 192, depth: 3, neighbors: [16, 32], heads: 6}
      - {tokens: 128, channels: 256, depth: 4, neighbors: [8, 16], heads: 8}
  memory:
    dim: 256
    output_norm: true
    fine_tokens: 384
    coarse_tokens: 128
    fine_source_stage: 0
    coarse_source_stage: -1
    interpolation_neighbors: 3
    fusion_hidden_dims: [128]
    activation: gelu
    dropout: 0.0
  structure_encoder:
    tokens: 64
    dim: 256
    output_norm: true
    layers: 4
    heads: 8
    geometry_conv_layers: 1
    attention_pre_conv_layers: 1
    attention_post_conv_layers: 1
    continuous_kernel_scales: [0.15, 0.4, 0.8]
    continuous_bias_hidden_dims: [32]
    gc: {}
    channel_attention: {enabled: true, type: eca, kernel_size: 3, reduction: 4, layers: 2, hidden_dims: null, activation: gelu}
    ema_groups: 8
    geometry_ema: {enabled: true, pointwise_hidden_dims: [], geometry_conv_layers: 1, share_group_weights: true, gate_scale_init: 1.0, gate_bias_init: 0.0}
    attention: {head_dim: null, spatial_bias: true, bias_hidden_dims: [16], qkv_bias: true, dropout: 0.0, projection_dropout: 0.0}
    gate: {enabled: true, groups: 8, hidden_ratio: 0.5, hidden_dims: null, bias_init: 0.0}
    ffn: {expansion: 4, hidden_dim: null, activation: swiglu, dropout: 0.1}
    reference_init_scale: 0.5
    reference_init_hidden_dims: [128]
    reference_update_hidden_dims: [128]
    reference_step: 0.25
    layer_scale_init: 0.1
    dropout: 0.1
  decoder:
    dim: 256
    layers: 6
    heads: 8
    head_dim: null
    qkv_bias: true
    history_encoder: {hidden_dims: [128, 256], corner_hidden_dims: [32, 64], activation: gelu, dropout: 0.0}
    causal_conv: {pre_layers: 2, post_layers: 1, kernel_size: 3, dilation: 1, groups: depthwise, pointwise_hidden_dims: [], activation: gelu, dropout: 0.0}
    channel_gate: {enabled: true, reduction: 4, layers: 2, hidden_dims: null}
    relation_bias: {enabled: true, hidden_dims: [64, 32]}
    self_attention_gate: {enabled: true, groups: 8, hidden_dims: [128], bias_init: 0.0}
    cross_attention: {spatial_bias: true, bias_hidden_dims: [16], reference_hidden_dims: [128]}
    memory_gate: {enabled: true, groups: 8, hidden_ratio: 0.5, hidden_dims: null, bias_init: 0.0}
    ffn: {expansion: 4, hidden_dim: null, activation: swiglu, dropout: 0.1}
    layer_scale_init: 0.1
    attention_dropout: 0.0
    dropout: 0.1
  prediction_heads:
    shared_hidden_dims: [256]
    activation: gelu
    dropout: 0.0
    center: {hidden_dims: [256, 128]}
    rotation: {hidden_dims: [256, 128]}  # 非退化初始化见 §4.3
    extent: {hidden_dims: [256, 128], init_normalized: [0.6, 0.3]}
    thickness: {hidden_dims: [128, 64], init_normalized: null}
    eos: {hidden_dims: [128, 64], bias_init: -2.0}

geometry:
  size_floor_normalized: 0.000001

loss:
  plate: 1.0
  eos: 0.1
  smooth_l1_beta: 0.02
  thickness_weight: 0.02  # §5.2

train:
  device: cuda:0
  amp: bf16
  batch_size: 1
  accum_steps: 4
  reset_optimizer_default: false
  optimizer: {lr: 0.0002, weight_decay: 0.01, betas: [0.9, 0.999], grad_clip: 1.0}
  scheduler: {name: cosine_annealing, warmup_ratio: 0.05, min_lr_ratio: 0.1}
  checkpoint: {encoder: true, structure: true, decoder: true}
  ema: {enabled: true, decay: 0.999, update_every: 1, warmup_steps: 0, device: cuda:0}
  freeze_modules: []
  module_lr_multipliers: {}
  loss_scale: {}
  smooth_l1_beta_multiplier: 1.0
  eval_every_updates: 1000
  log_every_updates: 20
  seed: 42  # 空间采样与训练样本顺序使用独立派生种子
  output: runs/rgformer
  # updates 为 optimizer.step 次数；以下为示例预算，不由数据库大小推导。
  stages:
    - name: stage_1
      updates: 3000
      data: {num_points: 8192}
      train:
        optimizer: {lr: 0.0002}
        scheduler: {warmup_ratio: 0.05, min_lr_ratio: 0.1}
        smooth_l1_beta_multiplier: 2.0
    - name: stage_2
      updates: 7000
      reset_optimizer: false
      data: {num_points: 8192}
      train:
        optimizer: {lr: 0.0001}
        scheduler: {warmup_ratio: 0.05, min_lr_ratio: 0.1}
        smooth_l1_beta_multiplier: 1.0

compute:
  knn_query_chunk: 256
  geometry_message_chunk: 256
  attention_query_chunk: 128
  knn_distance_mode: direct
  matmul_precision: highest

evaluation:
  use_ema: true
  sample_count: 128  # 同一 run 固定无放回抽样评价；不限制训练样本池。
  surface_grid_size: 16
  surface_tolerance_ratio: 0.01
  volume_iou: false  # 独立辅助报告，不参与 best 排序
  volume_samples_per_plate: 2048
  sample_timeout_seconds: 120
  ranking_decimals: 4
  seed: 42

runtime:
  sample_timeout_seconds: null  # 可选外部运行保护，不是 EOS 或板数限制

infer:
  eos_threshold: 0.5  # 同一 run 正式评价固定
  export_midplanes: true
  export_input_xyz: true
  color_by_patch: true
```

## 10. 工程结构与模型输出

**工程目录与模块职责**

```text
RGFormer/
  RGFormer_DESIGN_v4.1.1.md
  RGFormer_DATA_SPEC_v1.1.1.md
  README.md
  config.yaml
  requirements.txt
  rgformer/
    __init__.py
    data.py
    geometry.py
    encoder.py
    structure.py
    decoder.py
    model.py
    losses.py
    metrics.py
    export.py
    training.py
  train.py
  evaluate.py
  infer.py
  test_core.py
```

各模块职责如下：

| 模块 | 职责 |
| --- | --- |
| `data.py` | 只读数据库按索引查询、TXT/JSON 解析、随机 batch sampler 及空间采样 |
| `geometry.py` | 几何参数化及几何计算 |
| `encoder.py`、`structure.py` | 几何编码及双记忆构造 |
| `decoder.py`、`model.py` | 自回归解码及模型接口 |
| `losses.py` | 无序匹配及训练监督 |
| `metrics.py` | 模型评价 |
| `training.py` | 训练、评价及 checkpoint |
| `export.py` | 模型及诊断结果导出 |

工程采用单模型后端及原生 PyTorch，不包含独立数据准备流程。施工包所附 `config.yaml` 为 §9.4 的原样导出；联调样本、SQL、`configs/smoke.yaml` 和验收工具仅用于施工与测试，不是额外模型后端。数据、权重及输出位置均显式指定。

### 10.1 命令行接口

#### 独立推理

```powershell
python infer.py --checkpoint "model.pt" --input "scan.txt" --output "output"
```

`--checkpoint`、`--input` 和 `--output` 分别指定模型文件、XYZ 输入与结果目录。

| 可选参数 | 定义 |
| --- | --- |
| `--weights raw/ema` | last 的权重选择，默认 raw；best 使用自身部署权重，不指定此参数 |
| `--eos-threshold` | 本次独立推理的 EOS 阈值，范围(0,1)，缺省沿用模型配置 |
| `--timeout-seconds` | 本次单样本运行保护时间（正值，单位秒），缺省沿用模型配置；不作为模型结束条件 |

#### 训练与独立评价

训练与独立评价的命令行调用格式如下。文件位置均由调用者显式指定：

```powershell
python train.py --config "config.yaml"
python train.py --config "config.yaml" --output "training_output"
python evaluate.py --config "config.yaml" --checkpoint "model.pt" --output "evaluation_output"
python evaluate.py --config "config.yaml" --prediction "prediction.json" --reference "reference.json" --output "geometry_evaluation"
```

`--output` 在训练中指定新 run 的输出位置，`train.stages` 按配置顺序在同一进程执行。独立 checkpoint 评价的 `--config` 用于显式提供 `data.database`，按 §7.3 的保存规则抽取或复用固定评价集合，不覆盖模型的 `inference_config`。可用 `--weights raw/ema` 诊断 last 权重，并可显式 `--eos-threshold` 进行阈值校准。评价时间保护使用模型文件保存的 `evaluation.sample_timeout_seconds`。单模型 JSON 评价中的 `--config` 仅提供评价规则，不读取数据库或模型文件，不使用 weights/EOS 阈值。两类独立评价均由用户指定 `--output`，不将输出位置与训练目录绑定。

### 10.2 模型输出

#### 输出职责

| 任务 | 输出 |
| --- | --- |
| 独立推理 | 当前输入对象的 `model.ply`、`patches.json`、`run.json` 及已启用的可选可视化文件 |
| 训练期间抽样评价 | 训练日志中的汇总及逐样本指标、按 §8.5 保存的 last/best；不导出逐对象模型文件 |
| 独立 checkpoint 抽样评价 | 用户指定目录内的 `metrics.json`，包含汇总及逐样本结果，不导出逐对象 PLY 或板件 JSON |
| 独立 JSON 几何评价 | 用户指定目录内的 `metrics.json`；可对显式提供的参考模型作单对象可视化 |

抽样评价在内存中生成板件集合并计算指标，不建立逐对象输出目录。

#### 输出文件定义

| 文件 | 内容 |
| --- | --- |
| `model.ply` | 生成的薄板组合网格 |
| `patches.json` | 板件参数及终止状态 |
| `run.json` | 耗时、板件数量、终止原因、实际模型权重来源、weights_kind、EOS 阈值及运行保护；模型已有 stage/update 时仅作可选来源记录 |
| `input_xyz.ply`、`midplanes.ply` | 可选的当前输入及预测中面可视化 |
| `reference.ply` | 仅单对象 JSON 评价在明确提供参考模型时可选导出；独立推理及抽样评价不导出参考文件 |
| `metrics.json` | 独立评价的几何指标、终止状态及实际评价规则；抽样评价包含数据库及抽样来源、汇总与逐样本结果 |

CLI 中相对路径相对于调用时工作目录；YAML 中 `data.database` 和 `train.output` 相对于该 YAML 所在目录。显式 `--output` 优先于 YAML 训练输出路径。结果写入显式指定的输出目录，目录不存在时可创建。计算前检查本程序定义的全部结果文件名（含未启用的可选输出）；任一已存在即报错。不自动覆盖或删除任何文件。Checkpoint 抽样评价的逐样本记录包含 sample_index、sample_id、实际终止状态、预测/参考板数及 §7 定义的几何指标，汇总记录数据库 ID、S、实际 K、固定索引、权重来源、实际 EOS 阈值、stage/update 和评价规则。独立 JSON 评价记录预测及参考来源。独立输出记录仅供评价与诊断，不参与生成或正式 best 选择。

#### 网格及参数格式

每板八角点（$\alpha,\beta,\gamma\in\{-1,+1\}$）：
$$
v_{\alpha\beta\gamma}=c_i+\alpha L_i u_i/2+\beta W_i v_i/2+\gamma h_i n_i/2.
$$

每板8顶点、6四边面、12三角面（实际 PLY 以三角面写入，不同时重复写四边面），统一外向绕序，PLY 含 vertex/face；中面4顶点、2三角面。可按板着色。主网格为独立板件组合，非实体布尔并集；评价直接读取 JSON。

```json
{
  "schema_version": 1,
  "frame": "normalized_input",
  "primitive_type": "thick_rectangle",
  "target_semantics": "thin_plate_simplification",
  "generation": "autoregressive",
  "termination": "eos",
  "reference_plane": "midplane",
  "rotation_convention": "local_to_world_matrix_columns_u_v_n",
  "size_convention": "full_dimensions",
  "patches": [
    {"patch_id":0,"step":1,"center":[0.1,0.2,0.3],"rotation":[[1,0,0],[0,1,0],[0,0,1]],"length":1.0,"width":0.6,"thickness":0.03}
  ]
}
```

参考 JSON 共用 `schema_version/frame/primitive_type/target_semantics/reference_plane/rotation_convention/size_convention/patches` 及每板 `center/rotation/length/width/thickness` 字段；`patch_id` 可选，仅用于记录，不提供 `generation/termination/step`。参考文件必须符合配套 DATA_SPEC。模型文件 schema_version 与几何 JSON schema_version 独立；几何 JSON 保持版本1。`rotation_convention` 中的 world 指输入归一化坐标系。JSON 与 PLY 均使用该坐标系。单对象评价可导出 `reference.ply`；输入扫描仅用于辅助可视化，不参与几何评价或后处理。

正常推理（含空 EOS）写出 `patches.json`、`run.json` 及网格；空板网格为零 vertex/face。预测 `patch_id` 从0、`step` 从1按 ADD 次序编号。异常终止可导出已生成有限板作为诊断；`termination` 为 `timeout`、`cancelled`、`numerical_error`、`resource_error` 或 `runtime_error`，并在 run/metrics 中记录具体异常类型和信息，非 eos。读取/解析失败可在评价中以 `input_error` 记录；整体不可恢复错误不伪造正常输出。`input_xyz.ply` 在独立推理中导出当前 TXT 的全部原始归一化 XYZ（不是网络采样子集）；不作坐标转换。

## 11. 实施验证

### 11.1 核心功能测试

`test_core.py` 应覆盖以下核心功能：

| 验证对象 | 验证内容 |
| --- | --- |
| 板件几何 | 等价矩形参数、八种角点排列、输入/参考/输出归一化坐标一致性 |
| 无序监督 | 任意参考排列的匹配损失、D4代价矩阵与直接计算的前向/梯度等价、匹配后可微梯度及厚度误差 |
| 数值计算 | Geometry EMA 组共享/独立参数及门控宽度、邻域继承与零层行为、固定容量 Transition 及残差构造、Structure FFN 残差及局部分支关闭、多尺度几何前缀复用、GC/CGC 尺度参数归属与共享投影梯度、跨分块全样本半径一致性、零距离/零方差有限梯度、6D 初始/退化梯度及正交性、FP32 关键路径、GC/CGC 分解前向/梯度及 BF16 误差（含空隐藏列表）、总体协方差、Padding 一致性 |
| 自回归网络 | 固定记忆、入口位置编码与增量索引一致、缓存单步与同权重因果卷积一致、后续几何损失对早期预测板的跨步梯度、不同长度 EOS、原始及参数化几何的非有限预测保护、不同配置独立构造及同结构严格加载；按保存结构严格加载并拒绝外部结构覆盖及不兼容权重；角点等价排列及池化后Dropout |
| 训练工程 | SQLite 只读按索引取样、TXT/JSON 配对解析、无需全库扫描即可启动、有放回均匀随机抽样及重复索引、抽样预算与 update/累积次数一致、训练/评价 RNG 隔离、固定抽样评价集合、变长 collate、逐样本 autocast/累积更新、固定结构构造及阶段结构覆盖拒绝、完整 AdamW 参数组、冻结/解冻及首窗口有效梯度、阶段退火及 AdamW/EMA 继承/重置、安全权重文件往返、run_id 与目录保护及中断写入保护、独立快照及评价取消后模式/权重/执行设置/RNG恢复 |
| 独立推理 | 仅模型文件与任意新归一化 TXT XYZ 可加载及生成；缺少训练数据库、训练配置及 h0 时仍可严格加载；移动或重命名模型/输入不改变生成规则；last/best 统一模型加载与生成；仅选定权重加载至GPU、关闭激活检查点；显式输出及运行参数、结果文件冲突检查 |
| 模型评价与输出 | 原始归一化参考、正式/独立抽样评价及时间保护一致性、同数据库固定索引复用及不同数据库独立抽样、显式预测/参考评价、Encoder stage 融合来源、观测同源锚点直接索引及零距离插值、空间偏置方向、主要中面指标、异常终止 JSON、归一化 PLY 导出及抽样评价不导出逐对象模型 |

### 11.2 整网实施与训练验证

整网验证按以下顺序执行：

1. **小容量整网。** 验证数据加载、双记忆构造、N+1 步自回归训练、Hungarian 匹配、Plate/EOS 损失、完整反向传播、AdamW/EMA 更新及自主推理。使用不同固定结构配置独立构造网络，检查张量形状、跨步梯度、参数更新及状态接口。
2. **单样本学习。** 采用独立诊断 run 和 raw 权重，验证主要板面学习与自主 EOS；必要时降低配置中的 Dropout。
3. **少量真实对象。** 使用结构和板数存在差异的样本验证变长学习与统一推理，检查角点及厚度损失贡献、遗漏与重复板件、跨步梯度及 EOS。诊断实验不更新正式 best。
4. **默认容量性能。** 测量编码、GC/CGC、Decoder、匹配、反向传播及推理的耗时、峰值显存、数据等待、SDPA 后端与逐步同步成本。容量与计算配置调整依据测量结果，结构调整仅在新 run 构造前生效。
5. **数据库随机抽样正式训练与评价。** 按 §5、§6、§7 及 §8 执行基于 update 预算的随机抽样训练与固定抽样集合自主生成评价，不要求遍历全库。根据损失日志、生成结果及性能测量确定后续独立 run 的配置。独立 EOS 阈值校准按 §7.3 执行。

模型质量、计算性能及验收阈值以完整网络的实际实验结果为依据。
