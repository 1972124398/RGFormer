# RGFormer 整体施工方案 v4.1
## 训练优先、代码精简与实用化交付 · 80轮优化重构计划

> **定位：不重新研发 RGFormer，而是把已具备完整功能的工程整理成真正好用、完善、正确、可维护的训练项目。**
>
> 本文件为 v4.0 80轮计划的完整修订版，替代 v4.0 与原开放式 v3.1 施工方案。R01 更新工程内 `AGENTS.md`、README 及续接入口。两份正式技术规范、默认模型与数据契约保持不变。
>
> 输入：RGFormer v4.1.350 / EC-350。新计划：80 个施工轮次（计划 EC-351 至 EC-430），不再执行旧的开放式后续施工。每轮可独立交付可运行完整源码包。最终目标是用户能够开始实际训练，不是取得更多检查通过记录。

---

## 1. 施工基线和问题定义

### 1.1 固定基线

| 项目 | 当前事实 |
|---|---|
| 输入完整包 | `RGFormer_v4.1.350_EC-350.zip` |
| 版本 | `4.1.350` |
| Git HEAD | `05d1fa1b726ef958742b2fe87722c4c689797bdc` |
| ZIP SHA256 | `2d01b09779a9b8b356fca74cadcf2978b0d1693fc30ddbb55b84d69f0797f192` |
| 正式数学与架构 | `RGFormer_DESIGN_v4.1.1.md` |
| 数据契约 | `RGFormer_DATA_SPEC_v1.1.1.md` |
| 正式默认配置 | `config.yaml` |
| 现有联调 | `configs/smoke.yaml`、`examples/database/`、`examples/geometry/` |
| 实际已知环境 | EC-350 历史实际验证环境 Linux / Python 3.13.5 / PyTorch 2.10.0+cpu；目标 Windows 11 / Python 3.11 / 官方 PyTorch 2.10.0 cu128 / RTX 50 系列单卡 |

不回退到某个早期 EC、不新建第二套 RGFormer、不把老代码整体当成正确性标准。EC-350 保留为历史可回退基线；新的数学实现以正式设计公式和普通训练需求为准，原有有效功能及有实际价值的优化继续继承。

### 1.2 本方案的实际依据

以下规模和历史实现情况沿用上传的 v4.0 方案所记录的 EC-350 源码统计。本次修订已重新读取该方案全文，并打开实际 EC-350 ZIP 核对 SHA256、正式设计的历史关系与数据 schema、现有训练诊断入口。未在本次修订中重新运行模型或目标 GPU 训练。统计口径为 `rgformer/*.py` 和 `tests/*.py` 的文本行数（含注释、空行），测试方法数为静态 AST 中 `test_` 方法定义数，不等于本轮实测通过数。

| 范围 | v4.1.350 基线 |
|---|---:|
| 生产 Python 模块 | 34 个 |
| 生产 Python 源码 | 27,237 行 |
| 测试目录 Python 源码 | 53,464 行 |
| 测试方法定义 | 928 个 |
| `components.py` | 3,328 行 |
| `data.py` | 3,353 行 |
| `losses.py` | 3,062 行 |
| `metrics.py` | 2,509 行 |
| `_softmax_contraction.py` | 1,987 行 |
| `geometry.py` | 1,575 行 |
| `convolution.py` | 1,463 行 |
| `_fp32_words.py` | 865 行 |
| `optimization.py` | 894 行 |

这些行数仅用于定位复杂度，不是代码质量评分，更不是后续减行数的 KPI。实际源码存在大量基于浮点字/指数、极小值、舍入恢复、定制 `autograd.Function`、JVP、高阶梯度、复杂候选证书及重复安全检查的实现。一些原本可直接调用 PyTorch 的运算已发展成独立数学后端。正常归一化点云训练是否因此得到收益，目前没有真实目标 GPU/工业库证据。

最近 EC-350 已对大型 Hungarian 代价矩阵工作区作改进并记录相关 10 项 CPU 回归通过；这不等于整个模型已完成真实训练。当前源码中核心网络、训练、评价、权重与部署入口已实现，但真实学习、正常自主 EOS、正式默认容量性能和目标环境依然未得到完整验收。新方案因此不以“补齐尚未建成的网络”为主，而以“去除过度工程、恢复直接实现、让训练闭环实际可用”为主。

### 1.3 相对 v4.0 的关键调整

本次不增加施工轮数，也不追加一套审计制度。80个任务仍覆盖原工程，但在开工前重新排序：

- R01 直接利用现有诊断入口执行一个真实训练 update；不先做几十轮静态检查。
- 将损失与优化器重构提前到 R17–R32，R32 进行首次单样本学习尝试；数据、GC/CGC 和整网重构随后继续。R76 是复验，不是首次尝试。
- 公共数学迁移按真实生产调用闭包完成；旧精确辅助无消费者即删除，不能保留两套永久后端，也不能为了短代码破坏大型输入的实际资源能力。
- 减法裁决只依据正式功能、正常训练稳定性、实际资源和有意义的运行边界。过时测试随生产特性退役，最终只集中验证实际训练与部署。
- 最后保留实际软件阻塞、目标环境未测、学习效果未证实三种不同问题，防止用完成轮数或有限 loss 宣称模型已学会。


## 2. 施工原则与取舍权

**训练目标高于工程自证。** 施工任务是改善生产代码，而不是证明程序能处理所有可表示浮点数、任意坏数据或任意外部系统故障。

1. 以正式数学、真实普通一阶反向、参数更新、学习能力、资源效率与易用性为主要依据。能用 PyTorch/NumPy/SciPy 原生实现的直接采用；不重新开发浮点库、特殊 JVP/高阶反向、位级舍入算法。
2. 数据方按 DATA_SPEC 提供合法固定快照；工程只读取、采样、训练和评价，不做全库检查、质量审核、配对修复、归一化、筛选或错误补抽。不另设“正常坐标/厚度范围”或人为裁剪预测来迁就数值实现。
3. 保留真正必要的稳定性：安全分母、退化旋转、零距离、全空 mask、正尺寸、稳定 BCE、FP32 关键计算与明确失败。稳定数学不是工程性检查，不可粗暴删除。
4. 边界检查集中在配置构造、实际读取、样本预测与 loss、匹配求解、更新梯度和文件载入/发布。可信内部张量按代码结构传递，不逐层重复形状、dtype、isfinite 或状态遍历。
5. 保留正式模型规模、可选配置、数学、训练目标、跨步梯度及生成规则。分块、静态几何复用、K/V、checkpoint、逐样本反向、有界缓存属于真实资源能力；不为减行数牺牲它们。
6. 普通浮点舍入允许变化；以规范公式、代表性输入及可解释误差判断，不以旧精确实现的逐位结果为真值。不任意放宽容差或把真实错误归咎于混合精度。
7. 一个正常执行后端。迁移相互耦合的旧 helper 时完成最小可运行调用闭包；还被旧消费者使用的私有函数暂留，最后消费者迁移即删除。不新增 legacy 切换开关或专用补偿配置。
8. 不以代码删除行数、测试数量、速度百分比或报告篇幅考核施工。实际相关测试是必要工具，不是每轮的独立工作主体；没有实际证据不要承诺加速。
9. 80轮是工作范围和结束边界，不是强制制造80次代码差异。相邻任务可以提前合并；发现真实普通功能错误先修复，再按剩余任务推进。不要自动增加后续 EC 审计轮次。

### 2.1 删除还是保留：一个直接判定

对复杂实现只问四件事：是否由正式规范要求；是否解决正常数据/训练下的具体数值或梯度问题；是否避免有意义的计算/内存开销；是否保护真实用户的数据、模型文件或失败状态。

任一答案为是，保留满足该目的的**最简实现**。均为否，就删除或换成原生算子。不要求先复现一个病态极端算例，才能批准删除过度保护。历史 EC 证据用于避免重复踩真实坑，不是永久保留所有实现的理由。

如果替代实现需要完整点对/板对/历史矩阵、显著更多激活或额外设备同步，先比较实际正常规模或张量工作区，优先保留简单且有效的现有优化。没有 GPU 时只说明可推导的存储规模与未测项，不进行虚假性能验收。


## 3. 不可改变的技术契约

以下是重构红线，精确数学仍以 DESIGN 原文为准；本方案不替代数学规范。原规范中的必要数值稳定和故障处理必须保留。

| 领域 | 保留内容 |
|---|---|
| 数据 | 归一化 TXT XYZ，配对矩形中面、完整厚度；SQLite 只读主键查询、均匀有放回、update 预算；不扫描全库、无训练/验证/测试划分；固定评价集合不排除在训练池外。 |
| 采样 | DESIGN §2.3 网格代表点、稳定顺序、无放回代表/补点、独立派生种子、源索引与 padding/mask；不筛数据。 |
| 模型 | Stem、层级 Encoder、GC/CGC、GRC、Channel Attention、Geometry EMA、Observation/Structure 双记忆、完整增量 Decoder 和五 Head；固定构造配置与参数归属、合法可选分支。 |
| 自回归 | 每序列一次采样和编码、固定记忆 K/V、训练 N+1 步自身预测（中途 EOS 不停）、所有跨步梯度保留，候选未 ADD 不入历史。 |
| 损失 | D4 八排列中面角点距离 SmoothL1+厚度归一化代价、一次完整全局 Hungarian、匹配后原参数可微重算、平衡 EOS BCE，仅 Plate/EOS 两项；h0 来自元数据而非网络输入。 |
| 数值 | 参数与 AdamW 状态 FP32；BF16 特征主干；几何、关键归约、预测末层与 loss FP32（显式关闭 autocast）；CPU float64 评价；不启用 GradScaler；6D 旋转退化回退、尺寸正下限、zero distance/mask/denominator 安全。 |
| 更新 | 完整随机累积窗口、实际样本数归约、原生梯度裁剪、AdamW、六组固定参数、冻结与解冻、阶段 LR 及 optimizer reset 语义；Weight EMA 独立于 Geometry EMA，只在成功 update 按计划执行。 |
| 生成 | 正常结束仅 EOS，不限制板数；超时、取消、数值/资源异常不冒充 EOS，保留真实已接受有限 ADD 前缀。 |
| 评价 | CPU float64 有限矩形最近距离、全部参考角点直径、源面积积分 C/Q/F 与双向距离；可选 PCG64 材料 IoU；失败固定分母、不补抽；F→非空完成率→距离舍入排序，IoU 不参与 best。 |
| 状态 | 评价恢复 raw 权重、原模块模式/冻结、runtime/checkpoint 与训练 RNG；固定评价独立随机源和规则。 |
| 模型文件 | schema2 last/best、严格 weights-only 加载、self-contained 配置、raw/EMA 选择、每文件原子写入、已有结果不覆盖；不支持训练恢复或部分加载。 |
| 部署 | infer/evaluate 共用模型加载及生成；独立推理仅权重与新 XYZ，不读取参考、数据库、原训练 YAML 或 h0。输出原 schema1 JSON、PLY、run/metrics 以及真实终止状态。 |

**兼容要求：** 保持已公开命令行、配置字段、输出 schema 和同结构 state_dict 参数键/形状。优先保留简单的原模块属性名，而非引入权重迁移机制。旧版数值轨迹不要求逐位复现；已保存同结构权重应能够严格加载。如某次真正需要改变设计、字段或数学语义，应单独说明原条款、影响和提议，等待用户决策；不将此类改动偷换成精简。


## 4. 正常训练路径的精简边界

| 默认精简或删除 | 必须保留的最小实现 |
|---|---|
| `_fp32_words.py` 中整数位、指数、精确舍入及大多数依赖；`_fp64_words.py` 精确 dyadic 恢复；联合 Softmax特殊梯度后端 | 原生 FP32/FP64 正常公式；禁止降低 DESIGN 精度要求。共享辅助最后一个生产消费者迁移后再删除。 |
| 为 Softplus/LayerNorm/SiLU/GELU/Sigmoid/Tanh/Softmax 的极端范围重新实现的 custom VJP/JVP；精确矩、权重尾部、超大共同偏置恢复 | 原生稳定算子、合法 mask、空行安全、正常 zero distance/std 的梯度、必要 epsilon。 |
| 几何极端 dot/cross/corner/norm 的浮点低字与精确求和；loss tiny units/half-units、联合 stage 舍入 | 规范 6D 旋转、角点、几何代价、真实可微 matched recompute。 |
| KNN 普通情况下的伪并列修复、精确候选重排；空间采样极端网格编码的多个排序后端 | DESIGN 规定的 direct/mm/auto、稳定采样规则、真实索引和 mask；采样并列规则与 KNN 并列规则不能混淆。 |
| AdamW 每步全参数、全一阶/二阶矩、step 的全面有限值扫描；极端 L2、次正规裁剪补偿；Weight EMA 精确二进制舍入 | 原生 AdamW、梯度按样本数归约、`clip_grad_norm_(...,error_if_nonfinite=True)`，成功更新和 EMA 语义；发现真实非有限立即停止，不用自动修复。 |
| 数据质量预筛、重复数值/几何合理性审核、全库统计、配对内容审计、强一致性文件监控 | 文件可读、格式/schema、必要字段/类型/shape、转换后有限/正尺寸、只读索引及元数据。固定快照是数据方契约。 |
| 常态训练逐算子 `isfinite().item()`、逐层参数/shape 审计、重复全张量检查、冗余 try/except/同步 | 样本合并预测检查、匹配输入、loss、窗口梯度及生成 EOS/ADD 检查；必要的外部入口检查、真实运行错误。 |
| 复杂区间/候选证书、递归剪枝和多层缓存，如果无真实正常规模收益 | CPU 几何评价准确最小值、参考直径、面积和材料积分，有界分块；简单且确实有效的保守筛选可以保留。 |
| 为任意并发/故障注入扩张的文件安全框架、重复目录审计 | strict checkpoint、weights_only、目录不覆盖、临时文件+fsync+原子发布、实际取消与失败状态。 |
| 只服务已退役极端特性的专项测试与历史待验 | 普通数学、一阶梯度、模型结构/配置、实际数据/训练/生成/评价/输出的核心测试。历史 Git 可查，不必在新活动清单重复。 |

说明：不是所有 `torch.no_grad()`、`try/finally`、`isfinite` 或自定义函数都是无用防御。若它承担规范要求、正常训练稳定性、实际资源节省或数据完整性，保留最简单的实现。对正常学习算法所必需的自定义逻辑不强制原生化；禁止按字符串批量删除所有检查。

### 4.1 训练热路径的目标形态

下列是逻辑边界，不是必须逐字替换的代码模板。精简应趋近 DESIGN §6.1、§8.3 的直接写法：

```python
for stage in stages:
    configure_stage(model, optimizer, stage)  # 原固定网络、原阶段语义
    for window in complete_accumulation_windows:
        for sample in window:
            # 逐样本：一次 encode，N+1 自身预测，FP32 D4/Hungarian，
            # 原预测参数可微重算，Plate + balanced EOS。
            loss = sample_training_loss(...)
            loss.backward()                    # 未缩放；随后释放本样本图
        divide_gradients_by_actual_sample_count(...)
        set_stage_learning_rate(...)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters_with_grad, grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        advance_successful_update_and_ema(...)
        optimizer.zero_grad(set_to_none=True)
        # 仅在既有配置的更新边界输出日志、固定评价、保存。
```

`sample_training_loss` 内保留一次合并预测有限性检查、匹配成本有限性检查、最终 loss 有限且可微；不包含重复内部数学审计。生成按真实 EOS/ADD 决定与有限性判定。删除完整 optimizer 后扫后，不再承诺立即发现所有有限输入导致的极端 FP32 优化器状态溢出；如果后续必要边界检测到坏值，停止该 run 并诊断。训练不是可回滚事务，不自动重试已部分执行的 step。

### 4.2 生产检查集中位置（不是新增检查任务）

| 位置 | 正常路径保留 | 不进入默认路径 |
|---|---|---|
| YAML/构造与阶段切换 | 合法字段、维度、正尺度、阶段允许覆盖、设备/精度和可训练参数 | 每次 forward 重验同一配置、极端标量组合审计 |
| 抽到的实际数据 | 文件可读、必要 schema/列数/shape、转换有限、正尺寸、样本上下文 | 全库预检、旋转/配准质量审查、坐标范围过滤、自动跳过与补抽 |
| 样本训练 | 一次合并检查 N 个 ADD raw/plate 与 N+1 个 EOS；匹配代价有限；最终 loss 有限且可微 | 逐层逐算子扫描、检查未使用的终端几何、反复 shape/dtype 审计 |
| 更新窗口 | 实际样本归约、原生 `clip_grad_norm_(error_if_nonfinite=True)`、成功 step 后计数/EMA | 每步扫描全部参数和 AdamW 矩、二进制 norm/EMA 补偿、自动修复梯度 |
| 生成与评价 | EOS 有限、实际 ADD 候选有限、超时/取消、实际失败计分、必要状态恢复 | 板数上限、参考强制结束、逐候选无意义重复同步、评价重抽 |
| 加载与发布 | strict/weights_only、schema、必要状态和路径、同目录原子写入与不覆盖 | 通用事务系统、重复目录遍历、强制文件内容审计 |

检测到实际异常应明确失败，不能使用 `nan_to_num`、自动 clamp 所有参数、吞掉异常或回退到旧精确后端“修好”坏训练。精简默认路径不禁止按真实问题临时启用现有诊断。

### 4.3 资源能力不得回退

- 保持 KNN query chunk、geometry message chunk、attention query chunk、pair_chunk 的实际作用。除 Hungarian 必需的 CPU N×N 求解矩阵，不额外持有无必要的全量板对、角点对、积分点对或边特征工作区。
- 不能把 GC/CGC 等价源投影重新改成大规模逐边特征拼接；不能用保存所有旧缓存替代函数式当前状态，也不能以截断图减显存。
- 大扫描排序及解析可保持简单有界分块；缓存只针对确有收益的重复读取，依赖不可变快照，不预加载全库。
- CPU 几何评价可保留有效 AABB/保守筛选及分块，数学仍为真实最近距离、原面积/材料积分；不可为了精简变成实际不可用的慢路径。真实评估默认耗时也属于训练体验。


## 5. 80轮执行与交付

### 5.1 每轮工作方法

一轮完成一个真实功能范围，以上一完整包为输入。先看本轮对应规范和实际调用点，然后修改生产代码、删除已无用依赖、同步直接受影响的测试与文档；不要每轮重新通读全部历史、全库扫描或重跑几百项旧测试。

默认只做**一个有代表性的相关验证**，必要时增加普通反向、文件往返或模型工作流对照。对已退役特性的测试随实现更新或删除，普通功能的失败不能删。阶段末使用第7节列出的共用诊断，不另建验收框架。R74–R75 集中运行核心回归；R80 对最终变更做必要复测。

缺 CUDA、真实数据或依赖：能完成的生产代码照常完成；明确列出具体未测命令、依赖和影响，在最后集中配合。已发现的实际核心错误不能笼统归入“环境待验”。不伪造测试、权重、EOS、GPU 性能或学习结果。施工中不需要用户逐轮协助。

### 5.2 轮次、版本与文件

- 计划 R01–R80 对应 EC-351–EC-430，工程版本 `4.1.(350+轮号)`。本文修订本身不计为 EC；尚未开始 R01。
- 每轮实际完成后递增版本并交付完整 ZIP；保留 Git 历史、正式规范、现行源码/配置、核心测试和联调样例。只保留必要版本与包完整性确认，最终一次干净解压运行入口。
- 可在同轮完成相互依赖的相邻任务，后续轮次处理尚未完成的实际代码；任务提前完成且无合理剩余改动时不制造空提交或假版本，实际完成号据实记录。EC-430 是计划末轮，不是脱离工作实质的强制发布条件。
- 旧计划、历史报告、极端数值验证记录通过 EC-350 Git 可追溯。活动 `PROJECT_STATUS.md` 记录当前轮和真正阻塞；`CONSTRUCTION_REPORT.md` 简记实际生产改动和结果；`DEFERRED_VALIDATION.md` 只留仍影响训练/部署的未验证事项。不要把全部旧记录继续复制。
- 正式数学及配置、CLI/schema/state_dict 兼容边界由第3节约束；任何实质性设计变更须单独提出，不以重构名义擅自实施。
- 不提交真实用户数据、训练输出、生成权重、临时日志或私有绝对路径；不使用远程仓库操作替代完整打包。

### 5.3 每轮只需这些交付信息

```
当前轮 / EC / 版本：
实际代码改动及删除：
保留的核心行为：
真实相关验证（通过、失败或未运行原因）：
真正阻塞及最后待验：
完整 ZIP / 下一轮：
```

不要另造任务追踪数据库、每函数检查清单、性能分数或验收仪表盘。现有 Git 与上述少量记录已经足够。

---


## 6. 80轮施工任务

下列每轮包含实施范围、实际施工和功能完成条件。范围来自 v4.0 方案中的 EC-350 真实代码符号。前轮重构导致名字变化时，以当前同职责代码为准。不要为了旧符号恢复已删除实现。完成条件是功能方向与最小证据，不是另加测试矩阵。

| 阶段 | 轮次 | 计划 EC | 主要产出 |
|---|---|---|---|
| 1. 基础组件与开工 | 01–08 | 351–358 | 真实训练基线、原生激活函数、norm/mask/池化 |
| 2. 几何数学 | 09–16 | 359–366 | 距离、点积、旋转、角点、几何边界 |
| 3. 无序监督与损失 | 17–24 | 367–374 | 直接 D4/Hungarian/Plate/EOS |
| 4. 训练执行与首次学习 | 25–32 | 375–382 | 原生 AdamW/EMA、训练热路径、单样本学习 |
| 5. 数据供应与空间邻域 | 33–40 | 383–390 | 简洁读取、采样、缓存、KNN/统计 |
| 6. GC/CGC/Geometry EMA | 41–48 | 391–398 | 原生热路径、退役 contraction |
| 7. 完整网络与自回归 | 49–56 | 399–406 | Attention、双记忆、Decoder |
| 8. CPU 几何评价 | 57–64 | 407–414 | 直接 FP64 评分、固定集合与选优 |
| 9. 生成与使用部署 | 65–72 | 415–422 | 统一生成、权重、输出、日志、入口 |
| 10. 收尾与训练就绪 | 73–80 | 423–430 | 退役清理、实际学习复验、默认容量与最终交付 |

### 第1阶段｜基础组件与开工（01–08）

先建立真实 update 参照，再让通用算子恢复标准 PyTorch；不为旧极端测试维持新后端。

#### R01 · EC-351 · 切换施工方案并建立可复用训练基线

**实施范围：** AGENTS.md、README.md、旧施工文档、configs/smoke.yaml、diagnose.py（现有入口）。

**施工：** 启用本 v4.1 方案，停止旧 EC 的开放式缺陷搜索；历史证据由 EC-350 Git 保存，活动待验只保留真实训练相关事项。利用包内人工库和现有诊断入口实际运行一个完整 optimizer update，记录配置、实际样本数、Plate/EOS、梯度范数及完成状态，作为后续共用基线；有 CUDA 才记录 CUDA 性能。不要另造基准框架，也不为基线重跑历史全集。如果基线暴露普通训练阻塞，优先定位并修复；缺依赖时记录后继续。文档与诊断使用说明的实际切换可以作为本轮交付，不冒称生产数学已重构。

**完成条件：** 新的施工入口、下一轮和共用短训练命令明确；有条件时得到真实的一次更新记录，不把随机模型 EOS 失败当作训练失败。两份规范与正式默认配置保持不变。

#### R02 · EC-352 · 配置解析与检查边界收敛

**实施范围：** rgformer/config.py、_defaults.py、numeric_contract.py；tests/foundation_config.py。

**施工：** 配置在读取、合并及构造边界一次校验，归并同义类型/范围检查、重复默认值和重复拷贝；只留下实际决定模块构造、数值可用性、阶段覆盖及运行配置的规则。移除专为极端 FP32 标量构造的重复验证调用，必要的有限/正值及转换可用性仍在配置边界处理。 区分构造期、阶段切换和外部文件的输入校验与逐次 forward 检查；不将 bool/int、维度整除、正尺度等真正构造约束删除，也不引入新的数值审计表。

**完成条件：** 默认 YAML 一致、合法配置及关闭/零层可构造；错误结构与非法阶段覆盖拒绝，正式配置不降级。

#### R03 · EC-353 · 精度上下文与普通反向 checkpoint

**实施范围：** rgformer/_activation_checkpoint.py、components.py:fp32；model.py、encoder.py、structure.py、decoder.py、convolution.py、attention.py、memory.py。

**施工：** 统一 autocast 边界：特征 BF16、关键几何 FP32、每样本独立。取消为 forward AD 私有 level 探测和嵌套 dual 所做的专用 checkpoint 选择，普通训练按 training、grad-enabled、用户开关调用非重入 checkpoint；若尚有旧消费者，兼容壳留至迁移完成。 checkpoint 仍须 preserve_rng_state=True、use_reentrant=False，显式传入可微 U/记忆/缓存；不能仅因模块参数冻结而跳过必要的输入梯度路径。

**完成条件：** FP32/BF16 普通 backward、冻结模块仍传输入梯度、checkpoint 重算保留 RNG；不再承诺专门 JVP/混合高阶能力。

#### R04 · EC-354 · 恢复原生激活函数

**实施范围：** rgformer/components.py:fp32_softplus、learned_tanh、learned_gate_sigmoid、learned_silu、learned_gelu、activation。

**施工：** 把生产前向及普通反向迁移到 F.softplus、torch.tanh、torch.sigmoid、F.silu、F.gelu 或对应 nn.Module；保持原激活参数、GELU approximate 选项、FP32 关键位置和 dtype。停止创建专门饱和尾部导数、驻点恢复、双向 AD 的 Function；仍被 losses 等调用的旧内部辅助仅待后续替换。 已退役辅助不要经由新 wrapper 继续执行；若其仍有旧私有消费者，仅在原位置留存至对应迁移轮，不继续扩大功能。

**完成条件：** 普通输入及实际常见饱和区值/一阶梯度合理，原 MLP 输出形状、参数初始化与现有 state_dict 路径不变。

#### R05 · EC-355 · 恢复标准 LayerNorm

**实施范围：** rgformer/components.py:RangeSafeLayerNorm；encoder.py、memory.py、structure.py、decoder.py。

**施工：** 用 nn.LayerNorm/F.layer_norm 实现原维度、eps、affine 和精度语义，保留已有参数名或严格兼容的轻量封装。移除自定义归一化径向恢复、常量行补偿、工作尺度和参数/输入混合 AD；仅保留真实 padding 在调用方的 mask。 标准 LayerNorm 要保持原 eps、affine、归一化维度及正常 autocast 行为，不改成不同归一化算法。

**完成条件：** 常量、正常小方差及普通输入下有限前后向；同结构模型严格加载，BF16/FP32 特征衔接正确。

#### R06 · EC-356 · 整理 MLP、特征投影与 FFN

**实施范围：** rgformer/components.py:MLP、feature_stack、SwiGLU、LayerScale、DropPath。

**施工：** 合并重复 Linear/activation/dropout 组织，恢复简单顺序执行；保留 MLP 空隐藏列表、最后一层无激活、SwiGLU、独立残差比例及训练/推理 Dropout/DropPath 语义。删去仅服务极端梯度的包装，不改模块权重归属或参数量。

**完成条件：** 典型、空隐藏、关闭 dropout 三类实际配置前后向和权重名可用；不为精简重建模型结构。

#### R07 · EC-357 · Softmax 与无效位置处理

**实施范围：** rgformer/components.py:fp32_softmax、masked_softmax、zero_invalid、gather_tokens。

**施工：** 用原生 softmax 加清晰的有效掩码；在计算前保护全空行及非法除法，输出有效权重、全空零值。移除生产普通 softmax 的位级梯度残差修复，保留仍服务旧 contraction 的私有符号至迁移轮。不要用 NaN×0 作为掩码。 全无效行应先提供安全的 logits/分母，再清零结果；不要对整行 -inf 直接 softmax 后用 where 掩盖 NaN。

**完成条件：** 普通、部分 mask、全空 key/scale 三种情况前后向有限，padding 不改变有效 token，原 FP32 权重计算不变。

#### R08 · EC-358 · 池化与通道统计

**实施范围：** rgformer/components.py:masked_mean、zero_masked_mean、four_corner_mean、masked_mean_std、ChannelAttention。

**施工：** 用有效数 clamp、masked sum/mean 和总体方差实现原池化；零方差用安全原生 norm/有限分母形式保证普通 backward。去掉整数均值、标准差精确舍入和高阶恢复；保留 ECA/MLP CA 的统计、组维与初始化。

**完成条件：** 实际 CA、历史四角点与结构/观测池化对正常参考公式一致，空 mask/零方差有限梯度。完成基础组件小规模 smoke。 在可用环境复用 R01 的小容量样本完成一次实际前后向或一个完整更新，优先验证常规训练而非独立增加专项。

---

### 第2阶段｜几何数学（09–16）

保留正常几何退化保护与精度，切断普通路径对浮点字运算的依赖。

#### R09 · EC-359 · 消息加权归约原生化

**实施范围：** rgformer/components.py:fp32_weighted_sum、_FP32WeightedSum、_weighted_product_reduction。

**施工：** 将普通消息权重乘积和归约改为 FP32 原生广播、乘法、sum 或等价批量矩阵运算；保留 mask、归约轴、合法广播和必要 query chunk。停止通过概率尾部和整数积恢复舍入；旧 contraction 内部调用随后统一迁移。

**完成条件：** 普通随机权重、归一化权重、空邻域和可学习权重/消息一阶梯度与直接公式一致。

#### R10 · EC-360 · 门控仿射与互补融合

**实施范围：** rgformer/components.py:fp32_gate_affine、fp32_complementary_gate_fusion、GroupResidualGate。

**施工：** 恢复规范规定的 gamma×logit+bias、sigmoid 与 (1-g)A+gB 等普通 FP32 运算，移除生产自定义门控梯度、指数及抵消修复。保留门参数初值、分组、2sigmoid 等各类门的实际区别，旧 GeometryEMA 专用辅助待其迁移。

**完成条件：** 组独立参数收到梯度，两个输入分支均可反向，禁用门符合原恒等/无门约定。

#### R11 · EC-361 · 距离与范数原生化

**实施范围：** rgformer/geometry.py:spatial_norm、_spatial_squared_norm、_SpatialNorm。

**施工：** 普通距离使用 torch.linalg.vector_norm，平方距离用 delta.square().sum；去掉默认路径中范数的指数缩放、候选恢复及定制 JVP。对合法零距离保持原生零点梯度；仍供损失使用的 half-units 私有路径只保留至R24（损失迁移完成）。

**完成条件：** 正常坐标、重合点、可微参考点的距离值及普通梯度正确，不通过裸 sqrt(0) 引入 NaN。

#### R12 · EC-362 · 点积、叉积与投影

**实施范围：** rgformer/geometry.py:spatial_dot3、_rotation_cross、local_to_world、world_to_local。

**施工：** 在可确认普通调用方的范围内改为 torch.sum(a*b)、torch.linalg.cross、必要的 matmul；同步迁移普通投影消费者，停止对乘积低字、六项精确和及点积 JVP 做专项修复。对尚有 right_tail/距离排序的旧调用先保留必要接口，待 KNN 与 Decoder 轮迁移。 涉及 right_tail 的旧调用只能在尚未迁移的路径中保留；普通新路径不再调用尾部恢复。

**完成条件：** 矩阵列轴、正负投影及局部/世界坐标往返按规范；一般输入一阶梯度存在。

#### R13 · EC-363 · 6D 旋转参数化

**实施范围：** rgformer/geometry.py:rotation_6d_to_matrix、_safe_unitize、_ScaledUnitize。

**施工：** 按 DESIGN §4.3 重写短而直接的单位化与叉积正交化：epsilon=1e-6、先保护分母、a 的 x 轴回退、b 的最不平行轴回退及近共线回退。删除位级行列式和自定义 VJP，不改为会改变退化行为的随意 normalize。 安全回退发生在归一化和除法之前；重合、近共线、零向量是正常几何边界，不按极端专项退役。

**完成条件：** 初始 [1,0,0,0,1,0]、一般旋转、零向量、平行向量均产生合法右手 R；普通反向有限。

#### R14 · EC-364 · 正尺寸与预测参数

**实施范围：** rgformer/geometry.py:positive_size、size_initial_bias、parameterize_plate；decoder.py:PredictionHeads。

**施工：** 保留 Softplus+size_floor、稳定反函数 x+log(-expm1(-x))、初值及 raw12/EOS 独立输出。移除仅补偿次正规值、极端 bias 或重复标量范围的实现；真实非法配置仍在入口拒绝。

**完成条件：** L/W/h 为正、无上限；h0 仅新训练初始化，严格加载不依赖 h0；普通预测梯度及 FP32 最终 Linear 正确。

#### R15 · EC-365 · 中面角点、实体角点与历史不变特征

**实施范围：** rgformer/geometry.py:midplane_corners、solid_corners、history_geometry、_CornerForwardAD。

**施工：** 使用符号矩阵、半尺寸和列轴广播直接计算相对/世界角点，保留中面与完整厚度语义及角点顺序、D4 历史池化不变性。取消角点精确字乘积恢复和定制 AD；供匹配的旧辅助仅暂留至R24（损失迁移完成）。

**完成条件：** 一般旋转矩形、非对称长度宽度、8 种 D4 表示的角点正确，厚板厚度是完整尺寸；普通几何梯度可用。

#### R16 · EC-366 · 几何结构与有限值检查集中

**实施范围：** rgformer/geometry.py:Plate、require_finite_predictions、geometry_is_finite；decoder.py、losses.py、generation.py。

**施工：** 统一 Plate 结构和必要边界 shape/dtype/device 检查，删除每个私有算子重复的元数据/值扫描。保留训练一次合并检查全部 EOS logits 与实际 N 个 ADD raw/参数化几何，终端不用几何不检查；生成每步检查 EOS、只在 ADD 检查候选。避免每字段单独同步。

**完成条件：** 错误预测确实报错；合法退化、真实零、空终端与正常 N+1 不误判，不以 nan_to_num 掩盖坏预测。 复用共用小容量训练输入确认实际几何、损失和梯度路径；不要求历史位级一致。

---

### 第3阶段｜无序监督与损失（17–24）

提前清理最复杂的训练损失后端，尽早用真实训练证明可微重算与自身历史仍可用。

#### R17 · EC-367 · 径向 SmoothL1 与损失迁移入口

**实施范围：** rgformer/losses.py:_rho、_RadialSmoothL1、_quadratic_vjp。

**施工：** 按 beta 阈值写短的稳定径向 SmoothL1，或对非负距离与0调用原生 F.smooth_l1_loss(reduction='none', beta=...)；普通 FP32、零点安全 norm，去掉宽值/微小值解析 VJP 补偿。 从现有生产 _pair_terms 追到实际调用点，优先替换可独立迁移的径向运算；不能仅增加一个未使用的新 helper。若旧 stage-unit 与自定义反向不可分割，在当前轮迁移最小完整调用闭包，后续轮改为消除剩余实际复杂度。

**完成条件：** 正常距离、0、beta 两侧前后向正确，beta 取阶段实际值。

#### R18 · EC-368 · D4 八种角点排列

**实施范围：** rgformer/losses.py:_d4_corner_result、_gather_d4_corners、_select_d4_mean。

**施工：** 恢复四角×四角距离及8种排列取均值最小值，维度和排列索引清楚；以直接公式替代半单位、极小角点、混合工作单位及特殊 min 梯度。保持相对角点+中心差等价计算，避免不必要的大平移抵消。 D4 离散选择可以在 no_grad 中完成，随后从原预测几何重算选中排列；不要把分配/排列索引的 detach 误用于预测参数。

**完成条件：** 八种等价矩形、参考乱序、非对称矩形及并列任选；值与独立直接计算一致。

#### R19 · EC-369 · 厚度代价

**实施范围：** rgformer/losses.py:_weighted_thickness_rho、_WeightedThicknessRho。

**施工：** 直接计算 thickness_weight×SmoothL1(abs(h-h*)/h0,beta)，使用正 h0 和 FP32；删除指数恢复、整数乘积及专用厚度方向。权重为0按实际公式处理，厚度 MAE 日志仍为原尺度约定。 使用实际数据库元数据得到的 h0，不额外定义正常厚度区间或重新估计正式库厚度。

**完成条件：** 厚度完全相同、误差正负、权重0及正常 h0 的损失/梯度正确，不改变厚度目标。

#### R20 · EC-370 · 全局 Hungarian 及有界矩阵

**实施范围：** rgformer/losses.py:plate_cost_matrix、_plate_cost_matrix、_match_plate_set。

**施工：** 保留二维 pair_chunk、同一成本核、一次 SciPy 全局匹配及非有限代价拒绝；保留 EC-350 的大型矩阵 host 路径作为已实现资源选项，目标测量前不凭理论反复优化。简化 stage tiny-unit prefilter 和私有返回工作区。 明确 host float64 仅保存由 FP32 算出的代价（便于 SciPy 求解），不改变损失精度。保留原 pair_chunk 默认及二维分块；小矩阵仍用简单路径，不扩建新的缓存或自动调参器。

**完成条件：** 不同 tile 及 512 板量级的完整代价/匹配可用，全部参考参与一次全局最优匹配，无近似/截断。

#### R21 · EC-371 · 匹配后的可微重算

**实施范围：** rgformer/losses.py:_pair_terms、_matched_plate_terms、matched_plate_terms、matched_plate_cost、PlateCostTerms。

**施工：** 统一无梯度成本和匹配后 live 代价的共同普通公式；保留仅选中匹配/D4 重算可微角点这一有实际内存价值的实现，删除 recovered_total、stage units、私有方向 metadata 和自定义 Function。 同轮更新 PlateCostTerms 与调用方，避免删掉 forward 私有元数据却仍执行依赖它的 stage VJP；已迁移普通路径不再进入遗留恢复分支。

**完成条件：** 匹配索引无梯度、原 Plate 参数有梯度；最小代价与重算一致，允许规范内并列差异。

#### R22 · EC-372 · Plate 集合归约与阶段权重

**实施范围：** rgformer/losses.py:_mean_nonnegative、_weighted_plate_values、_reduce_matched_plate、_StageCornerVJP、_StageThicknessVJP。

**施工：** 将选中 N 对的 FP32 mean 与阶段 plate 系数直接归约；保留 corner/weighted thickness/MAE 等真实日志，不再对阶段权重与次正规角点联合精确舍入。取消仅供极端数值返回的私有对象。 归约使用同一 live total，指标 detach，不让记录指标持有训练图；不要另建指标计算数学后端。

**完成条件：** N=1/多板、非默认阶段系数及 thickness_weight 下损失与真实普通梯度正确。

#### R23 · EC-373 · 平衡 EOS 与唯一总损失

**实施范围：** rgformer/losses.py:balanced_eos_bce、_balanced_eos_values、_StageEOSVJP、_combine_sample_loss。

**施工：** 用 F.binary_cross_entropy_with_logits 或等价 softplus 实现 0.5×mean ADD BCE+0.5×EOS BCE；总损失 lambda_p×Plate+lambda_e×EOS。删除尾部精确恢复、联合总损失 JVP 及极端乘积归约。 BCE 接受 logits，不先 sigmoid 再取 log；保持 ADD 组与 EOS 组等权，不能改为对 N+1 所有位置简单平均。

**完成条件：** 不同板数的 ADD/EOS 平衡、错误 EOS、大但正常有限 logits、原 logit 梯度和两种系数正确；没有附加损失。

#### R24 · EC-374 · 正式 N+1 损失闭环与旧辅助清理

**实施范围：** rgformer/losses.py:sample_training_loss；geometry.py、components.py、_fp32_words.py 的剩余损失调用。

**施工：** 整理一次编码、N+1 自身预测、终端几何排除、合并预测检查、匹配/可微重算、脱图日志与 backward 接口。删除已不被生产调用的 half-units、角点/厚度 stage VJP 和 loss JVP；仍有其他模块使用的共享字运算留至对应迁移。

**完成条件：** 真实小容量 FP32/BF16+checkpoint 的 Plate/EOS 梯度、早期预测影响后续 loss、终端 raw 不监督且 loss finite/有图；可直接进入 AdamW。 实际完成至少一个完整 optimizer update，确认损失、日志、原参数更新及跨步梯度可用；损失旧自定义反向及 stage 补偿不再是常规执行路径。

---

### 第4阶段｜训练执行与首次学习（25–32）

优先消除每步状态扫描和 EMA 特殊算术，R32 首次实际学习，不等到末期。

#### R25 · EC-375 · 参数组、冻结与 AdamW 构造

**实施范围：** rgformer/optimization.py:_fixed_groups、apply_stage_freeze、configure_adamw、set_optimizer_lr。

**施工：** 统一六模块参数组及原 lr multiplier、冻结/解冻、继承或重置配置。用原生 AdamW 管理状态，去掉重复查验每个参数的工程包装；保留构造时参数归属与阶段首窗口至少一个有效梯度检查。 AdamW 固定六组包括冻结参数；freeze 必须设置 requires_grad、eval 与 grad=None，不能以 no_grad 包裹全部冻结网络。

**完成条件：** 参数组无重复遗漏、冻结不阻断上游梯度、阶段 reset 与继承按规范。

#### R26 · EC-376 · 梯度累积与原生裁剪

**实施范围：** rgformer/optimization.py:_clip_window_gradients、adamw_window_step。

**施工：** 使用实际样本数归一化和 torch.nn.utils.clip_grad_norm_(...,error_if_nonfinite=True)；去掉 FP64 范数回退、极小裁剪系数和逐元素恢复。真实非有限梯度或原生 norm 非有限直接报错，不悄悄缩放/修复异常。 只归约实际有 grad 的参数；采用原生裁剪 API，不构造整网展平梯度。

**完成条件：** 完整 accum_steps、不同 micro-batch 数、剪裁前后正常梯度与 update 一致，异常窗口不 step。

#### R27 · EC-377 · 取消每步全状态防御扫描

**实施范围：** rgformer/optimization.py:_require_finite_adamw_update、adamw_window_step；training.py。

**施工：** 删除正常每次 AdamW step 后对全部 parameter/exp_avg/exp_avg_sq/step 的完整 inf-norm 扫描及失败细节层层复扫；保留前向/损失/裁剪非有限检查、native step 异常和停止 run 的语义。明确不再保证在同一次 step 内发现所有极端状态损坏，普通训练错误会通过后续必要边界报告；如真实故障需查优化器，可单独诊断，不进入默认热路径。 这是明确接受的工程取舍：不再承诺在本次 native step 内识别所有罕见状态溢出，但真实已知失败不允许计入成功或发布已知坏权重。不得用周期性默认全扫描、强制逐参数日志或新的自检模块绕回原问题。

**完成条件：** 正常 step 只执行一次、无新增全参数扫描；非有限梯度与实际 step 异常不递增计数、不更新 EMA；不假装具有原子 optimizer 回滚。

#### R28 · EC-378 · Weight EMA 原生化

**实施范围：** rgformer/optimization.py:WeightEMA、_blend_weight_ema_*、_ema_*lattice；_fp32_words.py:_exact_weight_ema_blend。

**施工：** 用 no_grad 下标准 FP32 lerp_ 或 mul_+add_ 更新浮点状态，支持独立设备和有限分组/单张量传输；warmup 复制 raw、整数 buffer 复制、按 global_update 调度。删除指数对齐、lattice、精确舍入、极端 decay 补偿；选择常规公式并记录普通浮点舍入差。 EMA 公式仍为 decay*ema+(1-decay)*raw；使用原生 FP32 实现，不改变 warmup/update_every、跨设备支持或 buffer 复制语义。

**完成条件：** 普通 decay、warmup、update_every、禁用与跨阶段继承正确；状态独立、无 autograd、评估快照不覆盖 raw。

#### R29 · EC-379 · 学习率、更新预算与指标累积

**实施范围：** rgformer/optimization.py:stage_learning_rate、WindowMetrics；training.py:TrainingProgress。

**施工：** 保留 warmup/cosine 及阶段公式、真实 update 计数、实际样本平均；简化多套累计统计、重复范围校验和不必要 scalar 同步。日志按现有配置输出，不在每个算子记录检查结果。 阶段 LR 与全局计数仍按原设计公式，不为了学习诊断改变正式调度器。

**完成条件：** 首末窗口、阶段切换、重复主键、实际 batch/accum 样本预算与 LR 曲线正确。

#### R30 · EC-380 · 训练循环与资源生命周期

**实施范围：** rgformer/training.py:backward_training_sample、_stage_batches、TrainingEngine._window。

**施工：** 保持逐样本 to(device)/autocast/forward/backward 并释放图，窗口末一次 step；合并重复捕获、上下文和 loader 清理，保留 Windows worker 正常退出。失败报 sample_index/id，不跳过、不重抽、不调用每步 empty_cache。 只在实际计算需要时转换/传输，默认不使用每次 sample 的设备全局 synchronize、gc.collect 或 empty_cache；取消与正常清理仍释放 loader 和 graph。

**完成条件：** 真实多样本、多 micro-batch 更新及中途失败处理正确；无跨样本计算图或无用输出持有。

#### R31 · EC-381 · 初始化、阶段切换与运行状态

**实施范围：** rgformer/training.py:TrainingEngine._initialize、_begin_stage、run；config.py:resolve_stages。

**施工：** 精简一次构造模型、h0 读取、runtime/冻结/优化器/EMA 继承关系，避免每个阶段复制或重新构造网络。保留评价回调在 update 边界及取消停止；普通清理使用 try/finally，不扩展复杂状态机。

**完成条件：** 真实两阶段、不同运行配置、优化器继承/重置、全局编号及 EMA 连续性；训练失败不误报完成。

#### R32 · EC-382 · 训练热路径闭环与首次单样本学习

**实施范围：** rgformer/training.py:run_training、TrainingEngine；optimization.py、losses.py。；现有 configs/smoke.yaml、diagnose.py、人工配对小索引。

**施工：** 合并重复 pred/cost/loss/grad 检查，收敛为规范最小边界；整理真实参数更新和日志事件顺序。只保留可行动错误上下文和必要诊断入口；不添加额外训练控制规则。 将损失和优化器已经简化的工程尽早投入实际学习：按第7节用一条包内人工配对构造独立 S=1 诊断快照和短训练配置，使用原完整模型后端与 raw 权重训练；记录真实 Plate/EOS 趋势及自主生成状态，并尽量取得实际几何评分。不要等待 R76 才发现基本学习问题。已有诊断入口不能输出几何时，使用现有正式保存/加载/生成接口或小容量整网诊断函数，不另造训练后端。发现普通训练错误优先修复；若只是预算不足，记录实际更新数及学习尚未证实。

**完成条件：** 人工库真实累积更新、EMA、loss/grad 可用；首次单样本学习实际尝试或因明确环境限制待验。有限 loss 仅证明运行，不能证明学习；真实非空 EOS 与几何改善单独记录。

---

### 第5阶段｜数据供应与空间邻域（33–40）

信任合法快照，保留实际资源能力，不把数据方自检变成生产筛选。

#### R33 · EC-383 · TXT 读取精简

**实施范围：** rgformer/data.py:read_xyz、_read_xyz_stream、_xyz_values。

**施工：** 使用清晰的标准库/NumPy 分块数值解析实现每行三列、合法空白、FP32 输出。保留大文件按块解析的实际资源价值，删除逐字符极端浮点分类和重复转换审计（若现有批量路径已简洁则保留）。单次必要转换有限性与错误路径上下文即可。 直接解析时仍拒绝列数不符、无有效记录或转换非有限；不要以宽松 np.fromstring 静默截断坏行。已有正常大文件块读取可直接保留。

**完成条件：** 正常、中文路径、重复点、单点、不同点数读入准确；缺失/格式错误/非有限转换明确失败，不过滤、裁剪或重采样。

#### R34 · EC-384 · 参考 JSON 读取精简

**实施范围：** rgformer/data.py:_GeometryJSONStream、_GeometryPatchIds、read_geometry_json、_read_training_geometry、GeometryRecord。

**施工：** 优先标准 json 解码+一次 schema/必要字段验证+连续数值数组转换；保留合法 metadata/patch_id 约定、严格 JSON 和正尺寸，不做旋转质量复检、参考拟合或尺度判断。若大型参考的真实内存需要流式路径，保留一个简洁共享解析器，而非维护多套极端词法实现。 按契约保留必要的唯一字段、patch_id、元数据和参考非空检查。标准 JSON 解析后的一次数值数组验证即可，不把旋转矩阵正交性审计、几何配准和数据质量评估搬进读取器。

**完成条件：** 训练 FP32 与评价原始 float64 区分，参考非空，预测允许空；字段/旋转列轴/厚度/失败终止元数据正确；不为同文件多遍解析。

#### R35 · EC-385 · 空间采样：稳定顺序与代表点

**实施范围：** rgformer/data.py:_sampling_grid、_stable_xyz_order、_stable_point_order、_grid_representatives、CPU 排序辅助。

**施工：** 按 DESIGN §2.3 用 floor 网格、稳定三轴键和 XYZ 顺序实现代表点：每格最近中心的真实点，距离并列按规定顺序。用直接排序/分组替代普通数据下的浮点字比较、极端键编码、近并列候选多级恢复；如需大数组排序可用一个有界分块方案。 代表点选择的距离并列必须服从原稳定顺序，不能用随机 tie-break 或误用 KNN 的任意并列规则。不要通过限制 XYZ 的额外数值区间来简化键。

**完成条件：** 负坐标、重合点、网格边界、正常并列和源索引语义正确；不设坐标裁剪或合法数据范围过滤。

#### R36 · EC-386 · 空间采样：容量、种子与 padding

**实施范围：** rgformer/data.py:spatial_sample、sample_batched、_cpu_*over_capacity、_cpu_*fill。

**施工：** 合并过容量代表点抽取、不足补点与低于容量全保留分支，使用相应设备独立 torch.Generator 和规范派生种子；输出稳定顺序与源索引，padding 0/mask。取消仅针对极端网格编码的多个备选排序后端；正常大扫描仍避免无必要全量 GPU 拷贝。 对长扫描避免为排序保存多套完整索引/坐标副本；保留一个可读的 CPU 大输入路径与相应 GPU 采样实现，不强行统一成内存更差的同一代码。

**完成条件：** 重复抽样固定、模型 RNG 不消费、点序变化满足规范（重合身份例外）、超/低容量均正确；CPU/GPU 允许正常浮点并列差异。

#### R37 · EC-387 · 大文件资源与有界数据缓存

**实施范围：** rgformer/data.py:_TrainingTensorCache、_file_signature、PlateDataset._training_scan、_training_reference。

**施工：** 保留 EC-109/349 有实测依据的按需缓存及独立副本，简化查找/插入/释放，依赖不可变快照契约；签名只作轻量普通变化检查，不升级强哈希或文件一致性监控。减少多层稀疏候选工作区，使用实际大扫描/板件案例确认必要路径。 保留必要的文件读取异常上下文及进程归属；缓存不得复用可修改的返回张量，不需要主动监听快照或计算内容哈希。

**完成条件：** 缓存未命中与命中样本语义一致，容量有界、spawn 不共享缓存，超预算正常读取；不得因缓存改写失败处理。

#### R38 · EC-388 · SQLite、Dataset 与 DataLoader

**实施范围：** rgformer/data.py:SnapshotIndex、SampleRecord、PlateDataset、EvaluationDataset、RandomBatchSampler、make_train_loader、make_eval_loader。

**施工：** 保留只读主键查询、每进程连接、list collate 和准确的有放回预算；减少重复 ID/metadata 解析及过度 worker 防护。固定评价索引按规范建立一次，不扫描全库；训练读错直接报样本 ID，评价可恢复失败不补抽。 不执行 SELECT 全库、COUNT 全表或启动文件遍历来确认数据方已承诺的连续主键；实际随机抽到坏记录才报告。固定评价身份确认仍按所选 K 个索引。

**完成条件：** 同库五样本随机重复、Windows spawn 设计、路径相对数据库、独立抽样 RNG 与固定评价身份成立。

#### R39 · EC-389 · KNN 原生查询

**实施范围：** rgformer/neighborhood.py:_knn_distances、_knn_topk、_knn_order_*；geometry.py:spatial_squared_distance_key；memory.py:prepare_interpolation。

**施工：** 恢复 DESIGN §3.2 分块 FP32 torch.cdist/topk，支持既有 direct/mm/auto 配置；删除正常路径的近距离误差/伪并列精确重排和位级排序恢复。源/目标 mask、真实索引、最大 K 前缀、跨集合查询不变；不新增并列排序（规范允许 KNN 并列任取）。 同轮迁移 memory.py 对私有 KNN 修复函数的导入与结果解包；不要让 R52 开始之前的整网入口失效。 观测插值的已选邻居距离用真实坐标差重新计算，保持零距离均值规则。普通近重合点的必要正确性不能按极端数值处理一概删除。

**完成条件：** 普通距离、重复点、少邻居与 query chunk 一致，近邻相对几何按最终索引；默认 direct 不换精度。

#### R40 · EC-390 · 局部半径、RMS 与总体统计

**实施范围：** rgformer/neighborhood.py:Neighborhood、_median_valid、_scale_statistics、_cross_covariances、observation_descriptor。

**施工：** 直接计算全样本每尺度第 K 距离中位数×radius_factor、mask、距离 RMS 和总体协方差，去掉精确二进制矩/抵消修复。保持12/15维顺序、可选 eigvalsh、空邻域零统计、局部尺度下限；静态邻域/前缀按需合法复用。

**完成条件：** 不同 query chunk 的样本级半径一致、非空/空统计正确、有效邻域零距离有限；真实 GC 输入不受 padding 污染。 从原 SQLite 实际取样并完成一次多样本训练更新，验证数据顺序、mask、变长 N 和独立 RNG。

---

### 第6阶段｜GC/CGC/Geometry EMA（41–48）

保留参数归属、学习消息、真实分块及可微 U；删除特殊乘积、Softmax 和门控补偿。

#### R41 · EC-391 · 动态权重 MLP 等价分解

**实施范围：** rgformer/convolution.py:DynamicEdgeMLP、_sum_edge_affine、_EdgeAffineForward。

**施工：** 保留 W1-W2、W2、W3 三段权重视图及源点预投影，普通 FP32 相加一次 bias，移除抵消补偿和自定义 AD；隐藏列表为空时分解层直接输出。保持 BF16 投影与 FP32 和的规定。 避免把等价分解改回大量逐边 concat 以追求短代码；真实 GPU 激活资源比代码字数重要。

**完成条件：** 对直接 concat 公式的正常 FP32 值/一阶梯度，以及 BF16 合理误差；源投影不重复按边构造。

#### R42 · EC-392 · GC 消息核与位置消息

**实施范围：** rgformer/convolution.py:_ScaleMessages、_edge_message、_SelectedEdgeMessage、GeometryConvolution。

**施工：** 按 tanh(kernel)×(v_j-v_i)+position 直接计算，保留无效位置先清零及共享组广播；去掉极端差分乘积、自定义方向/低位补偿，不构造逐边 C×C 权重。

**完成条件：** 正常局部、多尺度与空邻居前后向；核/位置 MLP 参数正确收到梯度。

#### R43 · EC-393 · GC 距离权重与归一化

**实施范围：** rgformer/convolution.py:_GCWeightNormalization、_normalize_gc_weights、_repair_gc_weight_*。

**施工：** 按 w=mask×exp(-d²/(2r²))×sigmoid(logit)，u=Σ(wm)/(epsilon+Σw)，使用标准 FP32 运算；保留 epsilon 与 mask，删除整数商、次正规、极端 VJP/JVP 恢复。 用 d/r 后平方表达 Gaussian 距离核，r 仍取规范 RMS 下限；只保留普通归一化所需保护。

**完成条件：** 全零权重、单邻居、重复点和普通学习权重结果与公式一致；无效位置梯度不污染有效消息。

#### R44 · EC-394 · GC 多尺度、统计及输出融合

**实施范围：** rgformer/convolution.py:GeometryConvolution；neighborhood.py:PreparedNeighborhood。

**施工：** 整理锚点分块、共享 Wv、独立尺度 MLP、尺度门与 stats/out 投影；原 include_unweighted_mean 与全空尺度语义保留。减少多层缓存对象和重复归约，只保留固定静态复用，不缓存学习结果。 全空尺度的门控消息和统计为零，仍保留输出 W_o[v_i,0,0] 及 bias，不误将有效锚点整行清零。

**完成条件：** 同集合/跨集合、不同尺度与可选均值均接通，分块不改变全局半径和参数归属；普通前后向正确。

#### R45 · EC-395 · CGC 连续几何构造

**实施范围：** rgformer/neighborhood.py:ContinuousGeometry、_LayerContinuousGeometry、_PreparedContinuousGeometry；convolution.py:ContinuousGeometryConvolution。

**施工：** 按同层 U 构造分块 delta/d/eta 与固定连续尺度；用普通 vector_norm 和平方和，移除连续参考极端距离补偿。保留同层必要复用、下一层更新后重算、组间共享几何、梯度与显式 checkpoint 输入。

**完成条件：** 真实连续参考 U 有梯度，更新后使用新坐标，零距离安全，query chunk 对结果合理等价。

#### R46 · EC-396 · CGC Softmax、消息聚合及尺度门

**实施范围：** rgformer/convolution.py:_CenteredCGCLogits、_cgc_geometry_softmax_weights、_cgc_weighted_messages、ContinuousGeometryConvolution。

**施工：** 恢复 FP32 softmax(-d²/r²+b)、乘权消息 sum、尺度 softmax 与输出投影；原生 softmax 自带稳定平移，不另设共同巨大 logit、极端方向、joint contraction 修复。保留偏置等价分解和全对计算，不改为 KNN 或稀疏近似。 可先对 d/r 求平方，使用原生 FP32 softmax；不要重建整张所有组×尺度×query×key×channel 工作区。

**完成条件：** 多尺度/共享及独立组的正常 CGC 值、U/参数梯度与直接公式一致；BF16 误差合理。

#### R47 · EC-397 · Geometry EMA 组门控原生化

**实施范围：** rgformer/geometry_ema.py:GeometryEMA、_GeometryEMAFusedFeatureVJP、_gate_parameter_values。

**施工：** 按 DESIGN §3.3 masked mean→channel softmax→交叉内积→每组 sigmoid→互补融合→统一投影，清除融合梯度修复、门参数精确字和跨组复杂 AD。保留 share_group_weights、组内瓶颈、零层 B 恒等及 disabled 恒等。 交叉池化的 a 来自 A、b 来自 B，点积为 <B,a>+<A,b>；保持两个分支梯度和每组标量，不用 detach 规避复杂反向。

**完成条件：** 共享/独立组、零层、关闭开关、A/B 分支和 gamma/beta 的普通梯度正确；不与 Weight EMA 混淆。

#### R48 · EC-398 · 观测记忆融合与 contraction 退役

**实施范围：** rgformer/memory.py:ObservationMemory；_softmax_contraction.py；components.py。

**施工：** 将观测多级融合和剩余 CGC/EMA contraction 调用迁移为规范规定的 masked softmax 及 FP32 加权求和。梳理所有生产 import 后删除不再使用的联合 Softmax/消息/门控 JVP/VJP 修复；若还有实际调用，随调用方改完再物理删除，不留第二套默认后端。

**完成条件：** 有效级融合权重、缺失级零权重、全空处理正确；阶段小容量 Encoder/Structure forward/backward 真实运行。 CGC、Geometry EMA、ObservationMemory 三个消费者完成普通路径迁移；若无其余调用则物理删除 _softmax_contraction.py。使用实际整网训练样本完成前后向。

---

### 第7阶段｜完整网络与自回归（49–56）

维持正式模型容量与完整历史梯度；R56 复用前期学习诊断发现真实退化。

#### R49 · EC-399 · 空间 Attention 几何与缓存

**实施范围：** rgformer/attention.py:AttentionKeyLayout、_spatial_edge_features、_StaticAttentionPairs、prepare_attention_keys。

**施工：** 用 FP32 相对坐标/距离和直接分块构造偏置输入，优先一个清晰有界的静态距离/位置缓存；删除镜像段、候选拼接和多级距离压缩中缺乏实际收益的路径。固定 bank 复用保持，可微 U 不 detach。 若已存在真实收益的静态复用不妨保留，优先去掉仅服务极端证明的复杂部分；不能每步重算完整固定记忆或将所有 query/key 偏置长期常驻。

**完成条件：** 偏置方向、距离、同集合与跨集合 query/key mask 正确；缓存不保留陈旧 U，默认容量不构造无界工作区。

#### R50 · EC-400 · 原生 SDPA 与固定 K/V

**实施范围：** rgformer/attention.py:_attention_sdpa、_spatial_sdpa_mask、SpatialAttention；decoder.py:MemoryRead。

**施工：** 统一原生 scaled_dot_product_attention、偏置 dtype/mask、dropout 及 query chunk，避免额外手写 attention 后端。对全空 key 与 padding 在边界安全处理，固定记忆的每层两组独立 K/V 一次投影，移除重复内部检查。 SDPA 的 dropout_p 在 eval 必须为0，单步历史使用合法全历史而非错误的 causal mask；保留有意义的空 key 处理。

**完成条件：** 正常、多头、全空 key、关闭 spatial_bias 与 query 分块前后向；不漏读合法 key。

#### R51 · EC-401 · Stem、Transition、Encoder 与 GRC

**实施范围：** rgformer/encoder.py:GCResidual、GRCBlock、Stem、EncoderStage、Encoder。

**施工：** 整理原残差顺序、归一化、CA、Geometry EMA、局部/全局门和 FFN；减少重复几何构造、同义 helper、逐层元数据检查。保留同容量锚点复用、降容量 Transition、零深度及全部配置开关。

**完成条件：** 默认结构参数组与容量不变；小容量多 stage、局部/全局开关及 padding 的真实前后向。

#### R52 · EC-402 · Observation Memory 采样与插值

**实施范围：** rgformer/memory.py:prepare_interpolation、interpolate_features、ObservationMemory。

**施工：** 简化细/粗锚点与跨级三近邻（或配置 k）逆距离插值流程；同源级直接索引，零距离按原规则处理，缺失级 mask；复用已经构造的同一采样和位置。保留类型嵌入和输出归一化。 复用 R39 已迁移的 KNN 入口；逆距离用安全的 min(d)/d 等价形式，真实零距离先分支，不能添加会改变所有普通权重的任意 epsilon。

**完成条件：** 同源重合点特征仍正确，零距离/不足邻居/缺失级及正常融合前后向。

#### R53 · EC-403 · Structure Encoder 连续参考与层序

**实施范围：** rgformer/structure.py:StructureLayer、StructureEncoder。

**施工：** 按原局部 CGC/Geometry EMA、观测读取、结构 self-attention、FFN 与 reference update 顺序组织；合并重复 norm/mask 和 geometry preparation 传递，保留可微参考、层内复用及层间更新。 U 更新采用原 step、MLP、非线性及层序；不得缓存跨层陈旧几何或学习型投影。

**完成条件：** 初始 U、逐层 U 更新、零层/关闭局部与真实参数梯度正确；观测读取全 key，不截断结构参考图。

#### R54 · EC-404 · 历史几何编码与关系偏置

**实施范围：** rgformer/decoder.py:HistoryEncoder、history_relations、sinusoidal_position、HistoryAttention。

**施工：** 直接 FP32 构造历史几何、四角共享 MLP/池化及7维关系（c_j-c_i、距离、|n_i·n_j|、|n_i·(c_j-c_i)|、|n_j·(c_i-c_j)|），取消中心相减 low-word 和投影补偿。保留 BOS 独立偏置、动态位置编码、每层独立关系 MLP，Dropout 顺序不变。

**完成条件：** D4 历史不变、关系方向及 BOS/当前历史长度正确；早期预测中心和法向有真实后续梯度。

#### R55 · EC-405 · 增量缓存与 Decoder Block

**实施范围：** rgformer/decoder.py:CausalConvUnit、LayerState、DecodeState、DecoderBlock、Decoder。

**施工：** 整理函数式 K/V cat 与卷积输入缓存，删除每层每步重复的全面结构校验（外部接口保留必要元数据检查）。保留 pre/post conv、width1 空缓存、当前 token 全历史读取、先 Structure 后 Observation、六残差及逐层参数独立。 完整跨步图是必要成本；不以 in-place 写历史、detach 旧 K/V、截断 BPTT、隐含历史上限来降低显存。

**完成条件：** 增量卷积与全序列因果卷积相符；BOS/N 步缓存长度正确；后续损失回到最早预测，不 detach 或截断。

#### R56 · EC-406 · 整网接口和预测头接线

**实施范围：** rgformer/model.py:RGFormer、encode_memories、_shared_observation_inputs；decoder.py:PredictionHeads。

**施工：** 统一 encode/init_decode_state/decode_step、双记忆共享输入准备、runtime 设置与三个 checkpoint 开关；删去不必要的重复备份、检查和新旧适配包装。保持五 Head、末层 FP32、原模块参数组/权重名，必要重命名须保持严格 schema2 加载兼容。

**完成条件：** 实际小容量 N+1 训练，FP32/BF16、checkpoint 开关、固定 K/V 及跨步梯度正常；默认配置可构造。 用 R01/R32 的同一共用诊断输入重跑真实训练和自主生成，比较普通训练表现，若出现明显退化首先定位本阶段真实错误。

---

### 第8阶段｜CPU 几何评价（57–64）

保留真实距离、积分、失败分母与有意义筛选，去掉极端证书及无用复杂分支。

#### R57 · EC-407 · 评价参数银行与参考直径

**实施范围：** rgformer/metrics.py:_PlateSet、parameters_from_plates、_reference_diameter、_corner_hierarchical_maximum。

**施工：** 保留原 FP64 参数及直接分块全角点直径，优先简单向量化或经过正常数据等价验证的保守剪枝；移除多层证书、精确字和极端直径保护中无实际价值部分。禁止构造完整角点距离矩阵；直径必须有限正，不用随意替代尺度。 默认使用有界角点对块；若已有有效剪枝，按正常规模成本决定保留，严禁为了删代码而构造完整 N² 或引入近似直径。

**完成条件：** 普通解析几何、旋转、板件多时与直接最大距离对照；有界工作区。

#### R58 · EC-408 · 局部坐标与有限矩形距离

**实施范围：** rgformer/metrics.py:_relative_frame、_center_projection、_local_coordinates、_local_box_residual、_restore_local_residuals。

**施工：** 按 CPU float64 q=(x-c)R、平面盒外残差与法向距离公式直接实现，使用 NumPy 广播/批量运算。保留同源局部坐标的合理数值优势，去掉 dyadic 精确点积、尾部低字与极端候选恢复。 评价使用原始 FP64 参考；对普通尺寸和可解释距离比较，不能改为只测板中心距离或无限平面距离。

**完成条件：** 共面内外、边界、法向偏移、一般旋转与已知距离参考一致；容差判断按 <=。

#### R59 · EC-409 · 表面最近距离分块

**实施范围：** rgformer/metrics.py:_SurfaceDistance、_surface_block_minimum、_surface_certified_minimum、_surface_upper_plan。

**施工：** 合并复杂候选证书、upper/lower band、递归点组与多级缓存，保留简洁的点×目标分块最小值；若简单 AABB/下界剪枝对真实规模有价值，仅保留能证明不漏最小值的一种。不能把精确最小值改为近似最近板。 默认 g=16 的每板256个源积分点使实际总成本随板数增长；点块与目标块均须有界。若简单全对明显更慢，先保留现有有价值的分块筛选，删精确证书而非删有效加速。

**完成条件：** 分块与直接全目标小算例一致，实际数百/千板合成资源案例能运行；若直接路径慢需保留有证据的有效剪枝，而非盲删。

#### R60 · EC-410 · 面积积分与中面指标

**实施范围：** rgformer/metrics.py:_surface_direction、_measure_*、_distance_sum、_evaluate_geometry。

**施工：** 恢复固定 g×g 中点及面积权重的 float64 标准求和，移除常规归约中的指数工作单位和末位修复。保持 C/Q/F、双向距离和参考直径归一化；异常按评价失败，空/非 EOS 零分与 null。

**完成条件：** identical/拆合/重复/平移/旋转/空预测解析例正确；不按板数均权，不增加重复板惩罚。

#### R61 · EC-411 · 材料盒成员关系

**实施范围：** rgformer/metrics.py:_MaterialMembership、_material_block_hits、_material_tile_candidates、_material_dense_hits。

**施工：** 使用 CPU float64 直接局部盒体内判定和分块 any；保留必要、简单、安全的 AABB 筛选，合并多级首覆盖证书、rank/suffix 规划、缓存变体及精确尾部修复。完整覆盖判定不近似，避免全点×全板无界分配。

**完成条件：** 相同、重叠、错位、厚度改变、多个候选盒、边界及顺序的成员关系正确。

#### R62 · EC-412 · 可选材料 IoU 积分

**实施范围：** rgformer/metrics.py:_volume_integral、_material_size_bank。

**施工：** 保留 PCG64 独立种子、先预测、后参考的联合列表顺序、每板固定采样、首覆盖唯一贡献及交并集共享样本；以普通 FP64 分块计数/体积加权替换过度复杂的区间证书和浮点精确归约，保留已证实的有界内存。 不减少每板配置积分样本数或改变 PCG64 消费顺序来获得表面性能提升。

**完成条件：** 可选 false 不执行材料积分；启用后相同模型 IoU=1、空预测0、错位合理；IoU 不参与 best。

#### R63 · EC-413 · 固定评价集合与统计归约

**实施范围：** rgformer/evaluation.py:_evaluate_sample、_fixed_evaluation、reduce_fixed_samples、ranking_key、is_better。

**施工：** 整理单样本成功/失败记录、固定 K 分母、有效距离平均与板数统计；去掉极端距离的精确归约补偿但使用 float64/合理求和，未定义值仍为 null。严格保留舍入后三项排序与完全同分保留旧 best。 区分实际 EOS 率和非空成功评分率，未知参考/预测板数保持 null；无有效距离和无有效非空完成不能生成虚假 best。

**完成条件：** 空 EOS、超时、输入失败及正常非空样本的分母/完成率/距离/选优正确；不跳样本或改阈值。

#### R64 · EC-414 · 正式评价事务与独立评价

**实施范围：** rgformer/evaluation.py:_evaluation_rng、_evaluation_batches、_evaluation_transaction、evaluate_fixed、evaluate_formal；training.py:run_checkpoint_evaluation。

**施工：** 用明确 try/finally 管理 raw/EMA 独立快照、模型模式、runtime、RNG 和 loader；合并重复恢复与层层异常包装但保留所有真正需要恢复的状态。独立 checkpoint 和 JSON 评价复用正式规则，取消只记录诊断不更新 best。

**完成条件：** 真实短训练中的完整评价及一次失败/取消后训练状态恢复；同/异数据库来源语义与独立评价正常。 若正式评价取消，已有成功保存文件保留；不假装 raw/EMA/RNG 恢复后能续训外部 run。

---

### 第9阶段｜生成与使用部署（65–72）

精简正常交付路径，必要权重/结果保护保留，不新建事务或监控系统。

#### R65 · EC-415 · 统一自主生成

**实施范围：** rgformer/generation.py:generate、RuntimeGuard、generation_session、_copy_add_geometry。

**施工：** 整理一次编码、BOS、EOS logit 判定、ADD 快照与当前 state；保留最小同步、实际耗时保护及用户取消，合并重复 guard 检查但不得把过时/取消候选作为正常 EOS 或接受未完成 ADD。普通异常报告并保留已接受前缀。 在 decode、EOS/ADD 已完成且将接受状态的边界处理实际取消和超时，不增加逐个张量同步或隐藏最大步数。

**完成条件：** 正常多步 EOS、空 EOS、超时、取消、非有限 ADD/终端不用几何的行为正确；无板数上限且统一生成后端。

#### R66 · EC-416 · 独立推理和几何 JSON

**实施范围：** rgformer/inference.py、export.py:write_prediction_json、prediction_document。

**施工：** 收敛输入、采样、加载、生成、输出和失败处理为一条可读主路径；避免重复转换/验证同一几何，保留严格 JSON、真实 termination、partial 诊断及完整输入职责。不加入参考或 h0 依赖。

**完成条件：** 实际 last/best 权重移动后，仅 checkpoint+新 TXT 可推理；空/失败输出与退出码正确。

#### R67 · EC-417 · Checkpoint schema 与加载

**实施范围：** rgformer/checkpoint.py:validate_checkpoint、load_checkpoint_model；config.py:validate_checkpoint_configs。

**施工：** 保留 schema2、自包含 config、原始参数名/形状严格加载、weights-only、raw/EMA 选择及必要来源核对；合并重复字段树与状态字典遍历，不扫描无关训练数据或加载不使用的 GPU 权重。不新增训练恢复、权重迁移或不安全反序列化。 如果没有旧实际权重，可使用 EC-350 同配置构造得到的真实 state_dict 做兼容测试，明确它不是训练过的权重；不能对外发布伪训练权重。

**完成条件：** 真实权重保存再加载，strict=True、assign=False 用于需要保留参数引用场景；旧 EC-350 同结构权重能严格加载，非法结构明确拒绝。

#### R68 · EC-418 · 权重保存与结果目录保护

**实施范围：** rgformer/checkpoint.py:atomic_save_checkpoint、CheckpointWriter、_claim_training_directory；export.py:reserve_*、_staged_exclusive。

**施工：** 保留新 run 不覆盖、一个清楚的目录归属/冲突策略、同目录唯一临时文件 torch.save→flush/fsync→关闭→os.replace 原子发布 last/best、取消前不发布新结果、成功事件以真实提交为准。精简层叠预检查、重复锁检查和复杂异常注释，避免模拟任意崩溃/竞态的多层框架。 保留普通目录并发冲突保护；分别原子发布 last/best，不保证多文件共同事务。以真实提交为取消边界，不撤销已成功发布的合法旧结果。

**完成条件：** 完整评价后保存；不完整/取消不更新 best；已有结果不误覆盖，普通写入失败保留旧权重。不承诺跨文件或断电的全事务。

#### R69 · EC-419 · PLY 及导出工作区

**实施范围：** rgformer/export.py:_vertices、_restore_vertex_coordinates、write_plate_ply、write_xyz_ply、write_inference_geometry_exports。

**施工：** 直接按原 FP64 矩形角点和面索引分块写出，去掉 exact_dyadic_dot 依赖及极端顶点低字恢复；保留二进制 little-endian PLY、完整厚度、面朝向、可选中面/颜色/全输入点云、空网格、无覆盖。

**完成条件：** 非对称旋转与厚度、8顶点12外向三角面、全部 XYZ 顺序及正常第三方读回；禁用输出不改变生成。

#### R70 · EC-420 · 训练日志精简

**实施范围：** rgformer/run_logging.py:RunLog；training.py、checkpoint.py 的事件调用。

**施工：** 保持 JSONL、updates/evaluations CSV、TensorBoard 的真实指标与 global_update；合并重复格式转换、flush 和冗余事件。保留必要错误/完成事件、距离 null、真实零及 EC-348 双精度标量兼容；避免每步打印内部数学检查。 普通训练日志优先让用户看到 run、阶段、update/总预算、loss、LR、最近评价及输出路径；按原 log_every_updates 刷新，不再逐层打印内部断言或所有历史专项。

**完成条件：** 真实小训练能直接看 loss_plate/loss_eos/grad_norm、LR、评价、模型路径；TensorBoard 可用时实际读回，无假成功记录。

#### R71 · EC-421 · 性能诊断收敛

**实施范围：** rgformer/diagnostics.py、measurement.py、diagnose.py。

**施工：** 保留独立 train/infer 诊断，实际 update、数据等待、编码/解码、匹配/反向、峰值显存、SDPA 可选观测；默认训练不激活 profiler。减少过细 phase、逐算子测量和异常包装，不需要为每个 EC 新增诊断开关。 复用 R01 的既有诊断入口；不新建第二套测量框架，不默认开启逐算子 profiler。只在实测显示瓶颈时收集更细证据。

**完成条件：** 未启用诊断无额外 CUDA 同步；独立诊断报告实际结果，缺少 CUDA 不伪造数据。

#### R72 · EC-422 · 运行入口、依赖及路径体验

**实施范围：** train.py、evaluate.py、infer.py、diagnose.py、rgformer/cli.py、config.py、requirements.txt、README.md。

**施工：** 整理正式三个入口和独立诊断的参数、路径解析、依赖、设备错误及简洁提示；保留已有正式 CLI 兼容。正常用户只需配置数据库/输出目录即可启动；不添加复杂启动审计、自动下载或隐藏 CPU 回退。 把首次启动、单样本/小库诊断、默认容量、正式训练与独立推理写成最短可复制命令；正式 GPU 与显式 CPU 诊断的差别必须清楚。

**完成条件：** 实际 CLI 参数有效、Windows 空格/中文路径可用设计、清晰报告依赖/数据缺失；原正式 YAML 与输出契约保持。

---

### 第10阶段｜收尾与训练就绪（73–80）

以实际软件和训练表现决定完成状态，不把80轮写成自动延长的研究任务。

#### R73 · EC-423 · 删除历史数学后端与失效依赖

**实施范围：** rgformer/_fp32_words.py、_fp64_words.py、_softmax_contraction.py、components.py、geometry.py、losses.py、optimization.py。

**施工：** 在全部调用方迁移后删除只服务位级补偿、次正规、专门 forward AD/高阶 VJP、无用候选证书的代码及废弃 imports/常量/适配壳。必要 wrapper 仅服务现行公共接口；清除重复后端，不留永久 legacy 分支。历史实现由 EC-350 Git commit 保存。 R24 后 loss 专用字辅助、R28 后 EMA 精确辅助、R48 后 contraction、R56 后网络/几何专用低字、R69 后 FP64 dyadic 辅助若无消费者应早已删除。本轮只做遗漏清理，不再重写已经简洁正确的算子。

**完成条件：** 正常生产入口无退役符号依赖；所有正式开关仍有效。若某保留项确有普通训练价值，写清实际理由，不强求删除数或行数目标。

#### R74 · EC-424 · 核心测试与文档减法

**实施范围：** test_core.py、tests/、tools/check_package.py、README.md、CONSTRUCTION_CHECKLIST.md、AUDIT.md。

**施工：** 删除/归档只验证浮点最后一位、极端指数、专门 JVP/高阶 AD、重复边界注入的历史测试；每个保留核心功能有简明直接参考或工作流，测试从默认入口真实运行。旧历史可从 Git 恢复；将旧工程验证清单改为一份训练就绪清单。 按现行公开行为维护 test_core.py 单一核心入口，退役测试通过 Git 可恢复，不另建 legacy 测试矩阵或新审计系统。

**完成条件：** 核心验收覆盖 DESIGN §11.1；普通失败真实报告。旧极端专项、重复文档和失效工具不再进入默认验收。

#### R75 · EC-425 · 正式小容量整网闭环

**实施范围：** configs/smoke.yaml、tests/full_workflow.py、training.py、evaluation.py、checkpoint.py、inference.py。

**施工：** 以真实人工配对库执行原模型完整短训练，实际前后向、累积、AdamW/EMA、固定评价、last 保存/加载、独立生成与 JSON/PLY；处理实际联调发现的代码问题，不再扩展极端数值专题。 复用前面已经实际使用的训练诊断，不重复构造第二套人工数据库或假模型。若 TensorBoard 缺失而内部训练链路可执行，应分别记录 CLI 依赖阻塞与实际模型更新结果。

**完成条件：** 记录真实更新数、有效 loss/grad、参数变化、生成状态和输出路径；随机模型超时或无 best 如实记录，不冒充正常 EOS。

#### R76 · EC-426 · 单样本真实学习复验与收敛诊断

**实施范围：** 独立诊断配置与单样本小索引；原 train/generate/score 实现。

**施工：** 复用 R32 的 S=1 诊断快照和同一正式后端，必要时在独立诊断 YAML 调整学习率、更新预算、Dropout；记录实际配置、初末与趋势、raw 自主 EOS、预测板数和几何结果。若训练不改善，先排查梯度、匹配、初始化、学习率、监督和数据契约等真实原因，不加 teacher forcing、参考板数停止、附加 loss 或改正式阈值来制造通过。CPU 可行时用人工样本完成实际学习；用户真实样本留到最终统一配合。

**完成条件：** 可用环境中已有真实学习证据则记录；损失变化、正常非空 EOS 和几何改善分开评价。预算/设备不足与真实失败分别列明，不能因完成轮次就宣称收敛。

#### R77 · EC-427 · 少量真实对象变长训练

**实施范围：** 独立真实小索引与诊断 YAML；train.py、infer.py、evaluate.py。

**施工：** 准备用户可直接复制的 1–3 个真实配对对象小索引使用说明（实际数据由用户提供），覆盖不同 N、几何、厚度及漏/重复板；仍用同一正式后端，修复实测暴露的接口/梯度/资源问题。 无真实数据时可用原人工库中不同 N 的记录完成同类功能联调，并交付用户实际小库操作说明；不要把人工库替代真实学习验收。

**完成条件：** 真实数据可用时完成实际训练与自主 EOS/可视化；不可用则交付可执行步骤并明确待验，不要求用户修改源码。

#### R78 · EC-428 · 默认容量资源与热路径收尾

**实施范围：** config.yaml、diagnose.py、rgformer/diagnostics.py；必要的核心计算模块。

**施工：** 在目标 Windows/CUDA 或可用设备上用正式默认结构、BF16 与原 checkpoint 开关执行完整 update，测实际数据等待、匹配、反向、显存、耗时。只针对实测瓶颈做必要分块/临时量/缓存调整，不用缩小网络、截断历史或降低精度逃避问题。 以一次完整窗口、实际板数和正式配置作为资源测量单位；profile 只定位瓶颈，不为每个优化新增同步。未测 GPU 不宣称速度提升。

**完成条件：** 目标 GPU 有结果才报告实际显存/速度；缺环境交付准确命令与待测项。若正式容量 OOM 已实测发生，作为真实阻塞修复或明确需要用户决定资源配置。

#### R79 · EC-429 · 短正式训练与部署可用性

**实施范围：** train.py、evaluate.py、infer.py、config.yaml、README.md。

**施工：** 使用正式机制与独立诊断短预算确认训练从新 run 启动、日志更新、评价、原子 last/best 和部署。用户有真实库时完成短随机训练；没有时使用人工库证明入口闭环。汇总尚未通过的学习/环境问题和直接解决办法。 检查评价耗时也可能主导首次训练体验，保留真实完整固定集合和正常失败语义；不能为获得 best 修改选优规则。

**完成条件：** 用户不需补写训练、评价或推理功能；没有已知核心软件阻塞才进入最终发布，不把人工库结果当真实泛化表现。

#### R80 · EC-430 · 最终训练就绪版交付

**实施范围：** 完整 Git 工程、VERSION、rgformer/__init__.py、本施工方案、README.md、最终实测记录。

**施工：** 完成 EC-430 完整源码包；整理失效文件/临时数据/历史报告引用、依赖与唯一使用指南，保留两份正式规范、默认配置、核心测试、人工样例、Git 历史。以当前可执行结果给出明确就绪状态，终止 80 轮计划，不再自动搜索新 EC。 代码就绪、目标实机就绪与存在训练阻塞按第8节分别判定；若提前达到目标不继续制造无意义检查，若尚有实际阻塞则列明，不自动续开新的80轮。

**完成条件：** 必要功能与当前环境核心闭环通过；目标环境/真实数据未测独立列出。若实际仍有软件缺陷，标明未完成并针对真实问题修复，不通过版本号宣布成功。

---

## 7. 实施依赖与共用训练诊断

### 7.1 只保留真正重要的迁移顺序

| 旧体系 | 迁移与退出 |
|---|---|
| `components.py` 特殊激活、norm、归约与 gate | R04–R10 迁移公共普通路径；遗留私有消费者在 R24、R48、R56 分别退出，不再从新路径反向调用旧补偿。 |
| `geometry.py` 范数、点积、角点特殊辅助 | R11–R16 建立常规 FP32 几何；损失 half-units/角点补偿 R24 退出，采样/KNN 在 R35–R40，历史关系及 Attention 在 R49–R56 退出。 |
| `losses.py` 特殊 stage/VJP/JVP | R17–R24 迁移实际成本、匹配和 live loss 的完整调用闭包，不能让新 loss 仍进入旧反向恢复。 |
| `_fp32_words.py` 与 Weight EMA | R28 后退役优化器精确字；其余生产消费者迁移即删除相应符号，R73 只做最后遗漏清理。 |
| `_softmax_contraction.py` | R41–R48 迁移 GC/CGC、Geometry EMA 和观测记忆融合；最后消费者完成后删除。 |
| `_fp64_words.py` | CPU 评价 R57–R62、PLY R69 完成后无消费者则删除。 |
| 训练、评价、生成、checkpoint | 全过程保留公开接口和真实失败/状态语义；生产调用方与相关测试同轮更新。 |

旧 helper 只是过渡依赖，不允许成为独立的第二套生产实现。若单个函数的旧自定义前后向不可分割，先完成其必要调用闭包，再删除；不要制造“临时正常 forward、错误 backward”的中间包。无需在每轮重新生成全仓依赖报告。

### 7.2 一条贯穿施工的实际训练反馈链

使用同一现有模型、人工配对库和诊断入口。共用小容量输入、固定配置与种子用于发现普通重构退化；不是为了逐位对照 EC-350。各轮只在改动需要时运行有关步骤，不必每阶段重复全部项目。

| 节点 | 实际用途 |
|---|---|
| R01 | 真实一个完整 optimizer update 参照；记录实际输入/配置、更新数、loss 和 grad_norm。 |
| R08/R16 | 基础算子和几何完成后，复用实际样本前后向；可用时执行一个完整 update。 |
| R24 | 原生损失与真实 Hungarian、跨步梯度接通后，实际更新而非只测数学函数。 |
| R32 | **首次单样本学习尝试**。及早确认模型能否从实际监督中学习几何与 EOS；不等到全部80轮完成。 |
| R40 | 数据供应完成后的真实多样本/累积更新，确认样本身份、变长目标和 RNG。 |
| R48/R56 | GC/CGC/双记忆/Decoder 完成后的真实模型训练；R56 复用 R32 学习诊断判断明显退化。 |
| R64/R72 | 实际固定评价、真实权重、独立生成与导出，检查使用是否可行。 |
| R75–R80 | 核心整体回归、单样本学习复验、真实小库、默认容量及用户目标环境统一联调，完成后停止。 |

**缺少环境时的规则：** 不为等待 GPU 停止代码施工；CPU 使用明确的诊断路径。可运行的真实短更新优先；不能在当前环境执行的项记录准确原因和最终命令。真实可复现训练缺陷优先于后续精简，不是增加边界审计的理由。

### 7.3 共用操作方式

以下入口已按 EC-422 / R72 实际源码核对。R80 再按最终实现维护。不要开发另一套训练器来跑这些诊断。

```powershell
# 当前机器只有 CPU 时，明确指定训练和 EMA 设备。
# 此命令实际执行原模型、损失、反向、AdamW/EMA；不运行生成。
python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"

# 如果需要从训练后的 raw 权重观察自主生成，去掉 --skip-generation，
# 可指定 --timeout-seconds；它只是运行保护，不是板数上限。
python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --timeout-seconds 10 --output "runs/diag_generation"
```

`diagnose train` 的 `--updates` 是所选阶段更新预算的实际前缀，不改变原阶段 LR 公式，且不得超过配置阶段的预算。它不保存正式 best 或训练权重。其生成报告可用于观察实际 EOS/板数，不能用板数代替几何分数。需要完整几何结果或可部署权重时，用现有 `TrainingEngine` 正式训练/评价/保存接口和 `generate`/`evaluate_geometry`，或直接通过正式 CLI 完成独立诊断 run。不新增第二套训练逻辑。

**单样本学习（R32/R76）：**

1. 从包内人工样本取一条配对记录，制作独立的 S=1 SQLite 小快照，`sample_index=0`，新 `database_id`，`sample_count=1`，`thickness_median_normalized` 为该小快照全部参考板的实际厚度中位数；相对路径可读。仅操作独立诊断材料，不改变真实数据库及其统计。
2. 复制 smoke YAML 作为独立诊断配置，指定小快照、新 run 目录、足够且可解释的实际更新预算；必要时调整诊断学习率/Dropout，明确使用 raw 进行学习观察。不改正式 `config.yaml`、不引入独立网络算法。CPU 用显式 CPU/EMA 设置；正式 CUDA 不静默回退。
3. 训练前后或有意义的更新边界，观察 Plate/EOS loss、梯度、实际 raw 自主生成终止、预测板数与几何评价（C/Q/F、距离、厚度误差）。观察由真实预测得到，不用参考板数结束、不改 EOS 规则、不用手工权重构造成功结果。
4. 如果模型没有改善，先根据正常训练证据定位梯度、匹配、初始化、LR、输入或状态问题。有限 loss 或某个 update 完成并不能证明学会；只降低 loss 也不等同于正常非空 EOS 或几何质量。实际更新预算不足、环境不可用与已发现实现错误要区分。短训练失败不能假造成功，也不自动推导正式模型一定不能收敛。

早期诊断优先使用已有小配置和人工样例；需要真实训练对象时由用户在最终集中提供。施工方只准备清楚可执行的步骤，用户不必补写模型或重新执行历史专项。

---

## 8. 最终训练验收：只看实际可用结果

### 8.1 核心功能与学习分开验收

新默认核心测试以 DESIGN §11.1 的必要行为为依据，不要求此前928个测试方法逐个继承，也不设新增测试数量目标。普通功能、合法配置和真实错误边界随代码保留。保留独立公式参考、必要正常边界和真实工作流测试：

| 关键问题 | 判断方式 |
|---|---|
| 网络和几何是否正确 | 直接小参考、普通 FP32/BF16 前后向、旋转退化/重合点/mask、D4、真实匹配、共享/独立参数组。 |
| 能否进行完整训练 | 实际 N+1、后续损失到早期预测梯度、完整样本/累积/update 预算、真实 AdamW 与 EMA 更新、阶段切换。 |
| 能否自主生成与部署 | 真实训练权重 last/best 严格往返，生成 EOS/失败状态，独立推理无需参考，真实 JSON/PLY 可用。 |
| 评价能否指导选优 | 原 FP64 几何例、固定集合与失败分母、实际 best 比较、原训练状态恢复。 |
| 工程是否好用 | 从新目录正常安装并运行；配置数据库和输出后不需补写源码；异常能定位样本或模块，日志可用于判断训练。 |
| 是否实际学会 | 独立单样本 raw 学习、少量真实对象变长学习、正常自主非空 EOS；不以 scripted model、随机模型或仅 loss 数值有限证明学习。 |
| 是否满足实际资源 | 正式默认容量在目标 GPU 的实际完整 update、显存、时间、数据等待与生成情况。 |

正常数据下真正的错误不得因精简测试而掩盖；已退役极端数值特性原测试不属于失败。没有实际目标环境时标记未运行，不要求为每个历史极端专项再建立新待验任务。

### 8.2 最终由用户统一配合的必要验证（R76–R80）

最终只集中下面四组真正依赖目标环境/真实数据的任务。早期 R32/R56 已尽量完成可用环境的学习诊断，不把所有学习问题推到用户实机。用户无需辅助重做每轮自动校验。

| 项目 | 需要用户提供或运行 | 观察内容 |
|---|---|---|
| 目标环境 | Windows 原生 Python 3.11、官方 torch 2.10.0 cu128、目标 RTX 50 GPU、依赖 | CUDA/BF16 支持、启动/运行是否正常、真实 TensorBoard 和 PLY 读回 |
| 少量真实样本 | 1–3 条配对 TXT/JSON 和小 SQLite 快照 | 单样本几何/EOS 学习、变长对象、漏板/重复板、厚度、输出可视化 |
| 默认容量资源 | 正式配置、代表性真实数据库 | 一次或数次完整累积 update 的峰值显存、训练耗时、数据等待、匹配与生成 |
| 短正式训练 | 已准备的真实固定快照，按原规则设置诊断更新预算、新 run 输出 | loss_plate/loss_eos/grad_norm/LR、完成 update、固定评价 C/Q/F/EOS、last/best 及独立推理 |

运行环境或真实数据暂未到位时，工程方完成代码、人工库真实联调和可直接使用的命令，用户最后统一验证。只有实际测量才可以声称目标环境、性能或学习验收通过。**软件可启动训练与模型已经训练成功是两件事。**

### 8.3 训练开始前的实际操作

以下已按 EC-422 / R72 实际入口核对；R80 再按最终实际源码核对，不允许留下需要用户自行编程的步骤。示例使用 PowerShell，从 RGFormer 根目录执行。安装条件按原 DESIGN，本文未实际验证用户驱动或网络安装。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 检查核心测试（最终已精简的 test_core，不是历史极端全集）
.\.venv\Scripts\python.exe -m unittest -q test_core

# 人工数据真实小容量整网；使用新目录
.\.venv\Scripts\python.exe train.py --config "configs/smoke.yaml" --output "runs/ready_smoke"

# 用上一步实际生成的 last 权重执行独立推理
.\.venv\Scripts\python.exe infer.py --checkpoint "runs/ready_smoke/last.pt" --input "examples/database/scans/sample_001.txt" --output "runs/ready_infer" --timeout-seconds 10

# 固定集合独立 checkpoint 评价；独立 last 默认 raw，若需 EMA 诊断显式指定 --weights ema
.\.venv\Scripts\python.exe evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/ready_smoke/last.pt" --output "runs/ready_eval"

# 正式默认容量性能诊断（先配置真实 data.database）
.\.venv\Scripts\python.exe diagnose.py train --config "config.yaml" --updates 1 --skip-generation --output "runs/ready_perf"

# 配置真实数据库快照后，正式新 run
.\.venv\Scripts\python.exe train.py --config "config.yaml" --output "runs/production_001"

# 查看实际训练标量
.\.venv\Scripts\python.exe -m tensorboard.main --logdir "runs/production_001/tensorboard"
```

正式配置的 `data.database` 指向用户真实 SQLite。根据实际资源及正式设计允许的配置调整独立 run 的更新预算、计算分块、loader 或学习率；不要把 smoke 小模型当成正式容量，也不要改变模型结构来隐藏 OOM。新 run 不能覆盖已有目录。正式默认生成运行保护与评价超时按保存配置；上面 infer 的10秒仅为诊断示例，不是板数上限。若随机模型或预算不足的模型未 EOS，输出失败而不是成功；无有效非空完成时 best 可能不存在，须使用真实已发布 last 诊断。

## 9. 最终交付与结束

最终完整工程应当具有以下状态：

- [ ] 两份正式规范定义的网络、训练、评价、生成、权重和输出功能均保留，无占位、重复后端或已知关键数学错误。
- [ ] 原生 PyTorch/NumPy/SciPy 是正常数学路径；没有为了假想 FP32 极端数值持续维护的浮点字/指数/JVP 修复体系，也没有默认训练的全面重复审计。
- [ ] 必要的稳定旋转、mask、分母、FP32关键计算、预测/损失/梯度检查、数据接口、失败报告、权重与状态安全均保留。
- [ ] 当前施工环境的实际核心测试和小容量训练/评价/权重/独立推理闭环已完成；真实未通过项明确且不会被包装成成功。
- [ ] 完整源码、两份正式规范、默认/诊断配置、依赖、少量核心测试、人工样例、简洁 README 和 Git 历史交付；历史专项及旧方案通过基线可追溯。
- [ ] 用户能够按 README 配好数据库和环境直接启动正式训练，无需补写核心模型代码或完成数百项旧检查。目标 GPU、真实学习和未完成实测清晰列明。

最终报告给出软件就绪状态，并单独记录实际学习是否证实；不得把单次短更新等同于收敛。软件状态只选以下之一：

**A · 代码就绪，目标实机待验证。** 核心软件已完成、当前可执行的必要验证通过；由于目标 Windows/GPU 或真实数据缺失，不能声称正式实训已通过。交付可执行命令，用户可开始实机联调并启动训练。

**B · 目标环境可开始正式训练。** 核心软件条件满足，实际目标环境成功完成必要小容量、真实对象及默认容量训练/资源联调，未发现阻止启动正式 run 的问题。训练收敛、泛化和最终几何质量仍由正式训练实测决定。

**C · 存在实际训练阻塞。** 任何已知核心数学/梯度/接口错误、实际失败的必要工作流、不能解决的正式资源问题，必须明确具体原因和解决办法；不宣称已完成或将软件缺陷交给用户自行修代码。

达到上述实际就绪条件即结束本计划，最迟在计划 R80 给出真实交付状态；若提前完成不制造剩余无效工作。存在实际阻塞时明确具体整改，不以轮次宣称成功，也不自动开展新的80轮。之后只有真实训练中出现的具体缺陷或用户明确提出的功能需求才启动针对性修改。不能再次把极端数值、自定义梯度、形式化安全验证变成新的无终点项目。


## 10. 新开工指令（R01）

将本 MD 与原 v4.1.350 完整 ZIP 同时交给施工方。R01 更新工程内入口、将 v4.0 与旧方案归档；不需要用户再解释原施工方向。

> 取消 EC-350 之后原开放式后续施工和 v4.0 未执行计划。以 RGFormer v4.1.350 / EC-350 为冻结功能基线，按《RGFormer 整体施工方案 v4.1——训练优先、代码精简与实用化交付 · 80轮优化重构计划》从 R01 / EC-351 开始。
>
> 每轮完成实际生产任务，以正常训练、真实普通一阶梯度、学习、效率和易用性为重心。恢复原生 PyTorch/NumPy/SciPy，移除极端浮点补偿、特殊 JVP/高阶 AD、重复数据及运行检查、每步 optimizer 全状态扫描和无用复杂度。保留设计、模型容量、完整历史梯度、监督、EOS、必要数值稳定、真实失败、计算分块、权重/数据接口。
>
> 优先完成实际代码，不为检查编写新的工程体系。R01 使用已有诊断建立一次真实 update 参照，R32 提前进行单样本学习，后续按实际训练反馈推进。缺目标环境时先完成可用代码并集中记录必要待验。每轮递增实际工程版本、保留 Git、发回完整源码包；不虚报验证、不制造无效轮次。最终用户可以配置真实数据及目标设备并开始训练，无需再完成数百项工程检查。

---

**Plan status:** R01–R73 / EC-351–423 are complete at the planned code/task scope. R74–R80 remain pending; next is R74 / EC-424 / v4.1.424. Actual CPU updates and R32's real artificial single-sample learning (nonempty autonomous EOS and geometry) are recorded in `PROJECT_STATUS.md` and `CONSTRUCTION_REPORT.md`. R35 completed direct stable numeric spatial sorting and ordinary grid representatives. R36 shares capacity selection, independent position seeds, stable complement fill and fixed zero-padded output across single and batched sampling, while preserving bounded CPU run processing. Seventeen focused CPU functional cases and a real smoke update passed. R37 shares the training-file cache lifecycle, preserves separate bounded LRU storage and independent tensors, starts spawned caches empty, and reduces sparse CPU run boundary/representative working arrays. Twenty-three focused CPU functional cases (including actual large inputs and Linux spawn) and a real smoke update passed. R38 reuses the initial read-only metadata connection, shares its connection-open validation with reopened readers, and gives evaluation a disconnected reader bound to the original snapshot. Training and evaluation share only sampling settings and adapters; evaluation allocates no training LRU and keeps FP64 references. Selected training read failures retain sample identity. The existing primary-key-only lookup, exact replacement budget, fixed identities, independent RNG, ordered list collate and process-local ownership remain. Twenty-four focused CPU functional cases ultimately passed, including real Linux spawn, and a real EC-387-matching CPU smoke update completed. Target Windows/CUDA and actual industrial data supply remain pending. These results do not establish industrial generalization, real-data learning, production-capacity readiness or target CUDA performance.

R39 restores a shared chunked native FP32 cdist/topk query for GC and Observation interpolation. Default direct uses the native kernel without repair preflight or compensated ordering. Optional MM/auto retains only an ordinary close-distance cancellation guard before native topk, with bounded candidate coordinate work. Final source identities drive relative geometry and interpolation; masks, maximum-K prefixes, cross-set queries and real nonfinite rejection remain. Two-word distance keys and restored distance flags are retired. Twenty focused CPU functional cases ultimately passed and a real EC-388-matching CPU smoke update completed. Target CUDA and industrial capacity remain pending.

R40 uses native FP32 masked RMS, normalized-coordinate means and population covariance. Whole-sample midpoint Kth radius, inclusive masks, maximum-K prefixes, 12/15-channel statistics, EPS floor, eigvalsh and bounded static geometry reuse remain. Binary units and compensated mean/cross-moment repairs are retired. Twenty-one focused CPU cases passed, including real GC/checkpoint/BF16 and data order/RNG; the original SQLite two-sample AdamW/Weight EMA update matched EC-389 loss and grad norm. Target CUDA and industrial capacity/learning remain pending.

R41 restores the native split first affine in GC/CGC dynamic weights. The original weight views, FP32 W1-W2 subtraction, two live point banks per scale, chunked geometry projection, BF16 projections and FP32 additive sum with one bias remain. Dynamic-affine candidate scanning, exact cancellation repair and custom AD are removed. Shared group broadcasting, masked MLP continuation, empty-hidden output and checkpoint bank reuse remain. Nine focused CPU functional tests and an EC-390-matching real two-sample AdamW/Weight EMA update passed. Target CUDA/BF16, actual capacity and industrial learning remain pending.

R42 restores shared GC/CGC native FP32 tanh, masked endpoint difference and addcmul with broadcast spatial MLPs. Wide-difference bank preflight, selected exact products and custom message AD are removed; masks, ordinary first gradients, point-bank reuse, chunking and checkpoint remain. Fourteen focused CPU cases and a real EC-391-matching two-sample AdamW/Weight EMA update passed. Target CUDA/BF16 and industrial capacity/learning remain pending.

R43 restores native FP32 GC weight normalization: the cached exp(-0.5*(d/r)^2), learned sigmoid, real mask and EPS+sum(w) remain; ordinary normalized product-and-sum replaces the integer quotient and custom VJP/JVP repairs. Input and output masks isolate invalid weight lanes, zero-weight valid scales remain distinct from empty neighborhoods, and group broadcasting, chunking and checkpoint behavior are preserved. Fourteen focused CPU functional cases and a real EC-392-matching two-sample AdamW/Weight EMA update passed. Target CUDA/BF16, industrial learning and production capacity remain pending.

R44 restores native FP32 GC scale fusion: masked softmax and the ordinary weighted sum share one gate for the weighted aggregate and optional unweighted mean. The gate input supplies a read-only scale-message view, and the stats MLP's existing masks isolate empty rows without a second output mask. A valid empty-neighborhood anchor keeps its mapped center and output bias. PreparedNeighborhood is an ordered selection rather than a second cache; canonical scale metadata reuses the exact static neighbor count and the bounded descriptor cache is keyed by scale configuration and anchor block, independent of other scales' maximum K. Learned tensors remain live and uncached. Twenty-nine focused CPU functional cases and a real EC-393-matching two-sample AdamW/Weight EMA update passed. Target Windows/CUDA BF16, industrial capacity and learning remain pending. CGC migration remains R45–R46.

R45 consolidates live continuous geometry into chunked native FP32 key-minus-query delta, vector_norm, fixed-radius descriptors and a direct sum of squared normalized components. A single small radius/log bank serves each layer, including streaming fallback; repeated configured radii retain their order and independent learned scale modules. Small live banks retain the existing 1 MiB visible geometry budget; separate non-reentrant residual checkpoints receive an immutable bank built directly, without a temporary lazy geometry cache. Group sharing, updated U per layer, ordinary U gradients, parameters and chunking remain. Twelve focused CPU functional methods and an EC-394-matching real two-sample AdamW/Weight EMA update passed. Target CUDA/BF16, production capacity and industrial learning remain pending; CGC weighting/fusion migration remains R46.

R46 restores native FP32 CGC neighbor softmax over bias minus squared normalized distance, weighted message sum, and scale softmax plus weighted fusion. The scale gate input supplies the scale-message view; all-pairs live geometry, equivalent bias decomposition, group sharing, independent scale parameters, query chunks, output projection and ordinary gradients remain. CGC-specific extreme logit/direction/contraction repair is retired. Shared remaining contraction callers are scheduled for R47/R48. Fifteen focused CPU functional methods passed, including BF16 and checkpoint; a real two-sample AdamW/Weight EMA update matched EC-395. Target CUDA/BF16, production capacity and industrial learning remain pending.

R47 restores native FP32 Geometry EMA: mask-isolated A/B features, one valid-token count, masked mean and channel softmax per group, crossed dot products, independent learned group sigmoid scalars, complementary fusion and the existing full-channel projection. Both live feature branches and gate parameters use native autograd. Shared/independent weights, group bottlenecks, layer identity, zero-depth B identity, disabled identity and GC/CGC checkpoint/geometry interfaces remain. Geometry EMA-specific composite VJP and exact gate parameter recovery are retired; the remaining Observation Memory contraction and shared helper removal are scheduled for R48. Eleven focused CPU functional methods and a real EC-396-matching two-sample AdamW/Weight EMA update passed. Target Windows/CUDA BF16, production capacity and industrial learning remain pending.

R48 restores native FP32 masked softmax and weighted summation in Observation Memory. The fusion MLP's ordered concatenation also supplies the stage-message view. Exact source identity, inverse/zero-distance interpolation, missing/empty masks, independent coarse projection, type embeddings, optional normalization, static plan reuse and checkpointing remain. The last consumer of `_softmax_contraction.py` has migrated; the file and unused joint softmax/message/gate JVP/VJP repairs in `components.py` are deleted. The selected-product helper still used by Decoder spatial-dot tail geometry remains until its planned migration. Twenty-one directly related CPU functional methods passed, including real Encoder/Structure backward, BF16 and checkpoint; a real two-sample AdamW/Weight EMA update matched EC-397. Target CUDA/BF16, production capacity and industrial learning remain pending.

R49 simplifies spatial Attention to direct chunked FP32 query-minus-key displacement and Euclidean norm. A single static same-set distance cache retains complete original query blocks within the existing 1 MiB distance budget per ordered anchor set; an independently fitting short tail remains eligible. Full-descriptor tiers, mirrored segments, suffix rectangles and distance stitching are removed. Static geometry writes into the owned descriptor; live coordinates use native autograd without pair caching or detach. Fixed bank layouts, independent learned bias/K/V, full-key reads, empty-bank masks, query partition and checkpoint remain. Twenty focused CPU functional methods passed, including actual default-sized static distance preparation, live U updates, BF16 and checkpoint. A real two-sample AdamW/Weight EMA update matched EC-398. Target CUDA/BF16, actual capacity and industrial learning remain pending.

R50 uses one native SDPA policy for spatial and incremental history reads, without the special forward-AD math-backend dispatch. Training dropout and zero eval dropout share one call with is_causal=False; the incremental history is already the legal full prefix. Spatial bias dtype/layout, bool key masks, the empty-bank dummy, inactive queries, all-key query chunks, live U and the bounded static distances remain. SpatialAttention.project_kv owns live input masking, independent K/V, and the optional projection-only non-reentrant checkpoint for both ordinary and fixed reads. MemoryRead delegates; shared input preparation stays outside replay, frozen projections retain differentiable inputs, and each layer's two independent fixed banks are projected once per sequence forward and reused across all steps. Twenty-nine focused CPU functional methods passed; a real two-sample AdamW/Weight EMA update matched EC-399. Target CUDA/BF16, production capacity and industrial learning remain pending.

R51 consolidates maximum K and attention consumer counts into one immutable plan per contiguous equal-capacity anchor set, derived from registered GC/EMA, gate and attention branches. The local gate prepares only the largest-K density/RMS, and gate-only blocks do not prepare unused smaller scales. Residual/chunk checkpoint dispatch, repeated stage K checks, and redundant Stem/identity-transition padding masks are simplified without changing residual order, RNG, parameter registration, source identity or the geometry cache boundaries. The public YAML positive stage-depth rule is retained; zero-block behavior is exercised at the module boundary. A real two-sample CPU AdamW/Weight EMA update matched EC-400.

R52 writes each native KNN block directly to the final interpolation index/FP32 weight/validity plan. Final selected coordinates still determine distances. Genuine zero-distance neighbors exclusively share equal weights; positive rows use min(d)/d with no epsilon, and only empty rows need a unit normalization denominator. Fine-source features are gathered by their actual saved identities before their tokenwise affine; coarse sampling remains independently seeded with its own projection. Cross-level message blocks gather only selected features and the actual source mask, excluding zero-weight lanes before the native FP32 weighted sum without copying the whole projected bank. Shared static plans retain exact source-object identity, and the concatenated output positions/mask are constructed once outside replay. Type embeddings, optional LayerNorm, all-stage fusion and parameter registration remain. Twenty-two focused CPU functional methods passed (one CUDA case skipped); a real two-sample AdamW/Weight EMA update matched EC-401 loss and grad norm. Target Windows/CUDA BF16, production capacity and industrial learning remain pending.

R53 unifies eager and split-checkpoint StructureLayer execution in one local CGC/CA/EMA, observation cross-read, pre-CGC/self-attention/post-CGC, FFN and FP32 reference-update order. The registered CGC/EMA banks determine actual geometry consumers; no CGC means no radius or descriptor preparation. Single-consumer and large layers retain whole-layer streaming, and budget-eligible multi-consumer layers retain immutable, live per-layer geometry for split replay. The Structure Encoder prepares fixed observation keys and masked features once for any positive layer count, reuses the latter for the initial FP32 masked mean and the independent K/V affines (including the owning model’s shared input), and passes one cross-active mask across layers and replay. Pre-normalization isolation remains; attention and gate already mask their own affine inputs. Zero-layer initialization and active zero-depth CA/EMA remain legal at the module boundary. Every layer uses its own current U, every observation read covers all keys, and no learned projections, geometry or gradients are cached across changing references. Fourteen focused CPU functional methods passed, and the real two-sample AdamW/Weight EMA update matched EC-402 loss and grad norm. Target CUDA/BF16, production capacity and industrial learning remain pending.

R54 restores the direct native FP32 seven-channel history relation: center displacement, vector_norm, and three absolute normal projections. The last center-subtraction low-word consumer has migrated; the obsolete dot-tail recovery, selected-product AD helpers and _fp32_words.py are removed. The existing fixed 12-channel history geometry, shared corner MLP and mean/max, post-pooling dropout, dynamic odd-width sinusoidal positions, independent BOS and per-layer relation MLPs remain. Each ADD builds one live full-prefix relation shared across layers, with optional non-reentrant replay; the disabled branch builds none. Twenty-three focused CPU functional methods passed, and the real two-sample AdamW/Weight EMA update matched EC-403 loss and grad norm. Target Windows/CUDA BF16, production capacity and industrial learning remain pending.

R55 resolves the fixed incremental cache layout once at Decoder construction and checks necessary caller metadata at the outer step boundary without traversing convolution modules per layer/step. BOS uses native left padding; later causal units concatenate the live input and retain an independent input suffix. Width-one caches remain genuinely empty. Both fixed key layouts and branch-active masks are shared across layers outside checkpoint replay, retaining pre-normalization isolation and removing the redundant post-norm mask already enforced by the consumers. Six residuals, Structure before Observation, independent parameters, full live K/V prefixes, dropout order and complete cross-step gradients remain. Twenty-three focused CPU functional methods passed; a real two-sample AdamW/Weight EMA update matched EC-404 loss and grad norm. Target CUDA/BF16, production capacity and industrial learning remain pending.

R56 unifies standalone and full-model encoding in one encode_memories path, including the FP32 point/bool mask boundary, observation and structure banks, and optional fixed Decoder K/V. The actual two attention consumers share live observation mask metadata, needed FP32 coordinates and sanitized features; a bias-disabled reader receives mask-only metadata. Runtime uses the complete formal configuration validator and owns independent scalar mapping shells. The three checkpoint switches remain independent and frozen children can replay live inputs under the root training mode. Five independently named heads preserve registration, initialization order, FP32 final affines, the 12-channel geometry raw layout and separate EOS. Eighteen focused CPU functional methods ultimately passed (one CUDA skip); the actual EC-405 smoke state strict-loaded all 1,387 entries, and the unchanged default model constructed with 33,642,375 parameters. A real two-sample AdamW/Weight EMA update matched EC-405. The original R32 independent S=1 artificial sample completed 100 real updates and produced one plate with autonomous EOS and C/Q/F=1 at updates 40/60/80/100; final mean distance 1.500736103e-05 versus R32 1.501513878e-05. No material regression was observed in this diagnostic. Target CUDA, default-capacity execution, real industrial learning and deployment remain pending.

R57 retains the original FP64 reference parameters and directly promotes each accepted CPU FP32 ADD into its final independent evaluation bank. The four field shapes are shared. Reference diameter now uses ordinary native FP64 relative midplane offsets, center differences, nested hypot and a bounded actual pair maximum. A single linear offset bank, stable spatial permutation and flat conservative upper-bound rows replace the two corner-bank paths, streamed reconstruction cache and recursive certificates. Pair blocks are capped at 65,536 pairs; upper-bound rows at 256 blocks and offset preparation at 4,096 plates. No approximate diameter or fallback scale is returned; finite positive diameter, thickness exclusion, cancellation and actual errors remain. 26 focused CPU methods passed, including fixed and independent JSON evaluation, rotated direct-oracle and 4,099-plate analytic cases. Three actual synthetic comparisons with EC-406 matched diameter and reduced narrow-phase pair work. The linear bank, flat screening and full evaluator need real industrial RSS/time validation. The retired extreme norm recovery is not a deferred target. The training path was untouched and the EC-406 learning/smoke evidence was not rerun. Surface transforms, nearest distances, area and material integrals remain R58–R62.

R58 restores the shared native FP64 source-local transform (c_s-c_t) @ R_t + p @ (R_s.T @ R_t). Exactly shared/opposite stored axes retain their orthonormal-frame identities without snapping nearby axes. Original FP64 references and local offsets remain separate from absolute world positions. Surface scoring uses clamped planar box residuals and the signed normal with nested hypot; solid membership uses all three signed box residuals <= 0. One coordinate workspace is translated and reused in place. The surface and material banks now contain only center_local, relative and half; dyadic dot recovery, transform/face residual words and integer tiny norm recovery are retired. Existing conservative search policies, pair budgets, area/material integration, failure/cancellation and inclusive tolerance remain; R59–R62 retain their own search and integration tasks and PLY still uses its independent FP64 helper until R69. The full geometry evaluation module (113 CPU methods) and five fixed evaluation consumer methods passed on the final EC-408 code. No training rerun or industrial-capacity claim is made.

R59 uses one per-source linear FP64 transform bank, one conservative target-local AABB lower bound, and bounded exact rectangle-distance slabs. A real seed supplies point-wise upper bounds; only strict non-improvers may be rejected. Large queries with many small rectangles reuse the same screen on disjoint flat spatial tiles. Equality and uncertain ranges remain exact candidates. Recursive candidate trees, upper/lower bands, and eager/streamed LRU variants are retired. The default g=16 1,024-by-1,024 synthetic direction and broad-source/rotated/overlapping comparisons completed; 93 CPU evaluation methods passed. The formal FP64 distances, integration, material search, training, and public interfaces are unchanged. Real industrial end-to-end evaluation time/RSS and target deployment/learning remain pending.

R60 restores standard CPU FP64 midpoint surface quadrature: g*g local points per plate, integer hit counts and native FP64 distance sums per chunk, full-area weighting of plate fractions and means, one area-normalized result per direction, and the symmetric mean divided by the original FP64 reference diameter. The stable algebraic F harmonic mean, inclusive tolerance, exact R59 nearest distances, bounded workspaces, non-EOS/empty zero/null records, and cancellation remain. Surface-only exponent reductions and independently recovered normalized-distance tails are retired; unrepresentable positive areas and non-finite integrals fail geometry evaluation. The remaining scaled measure helpers serve material volume only until R62; R61 material membership is untouched. Ninety-five directly related CPU evaluation methods passed, including analytic cases, unequal areas, point tails, rotations, the 1,024-board direction, independent JSON and fixed-evaluation consumers. No training rerun or target industrial resource/deployment claim is made.

R61 consolidates solid membership into native CPU FP64 three-axis inclusive box tests and one conservative target-local AABB interval screen shared by source boxes and actual point subsets. Disjoint flat tiles may tighten the same screen for many small targets; all hits come from exact local residuals and any, never a coverage certificate. Fixed small target slabs may omit already-hit points only when the actual coordinate interval is finite; uncertain reached banks evaluate every retained pair and retain failure visibility. Both axes obey the 65,536-pair workspace budget. One lazy source-local range cache admits physical banks and empty results under a shared 1 MiB / 128-entry admission budget, preserving exact range keys, first-cover order, cancellation and prediction/reference split geometry. Recursive trees, prefix/suffix plans, interval-derived hits and separate empty LRU/cache variants are retired. PCG64 draws, source order, volume weights, C/Q/F and public interfaces are unchanged. Seventy-seven focused CPU evaluation methods passed, including the independent ordered volume oracle and fixed evaluation consumers. The synthetic separated, overlapping and duplicate 128-board cases preserve the EC-410 integral exactly; the simpler path is slower than the old specialized search on these cases, particularly duplicates. Industrial material evaluation time/RSS remains pending together with R62; no training or target-device claim is made.

R62 restores ordinary CPU FP64 material volume integration: the joint-list half-size bank and full L*W*h weights are built in plate chunks; actual first-cover and intersection counts are accumulated over all K samples, weighted by each plate's volume, and reduced with native FP64 sums. The five remaining scaled-measure helpers are retired. Prediction-first order, independent PCG64 draws (including fully covered boards), shared intersection/union samples, exact inclusive membership, bounded point/plate blocks and the R61 source-local cache remain. Disabled material scoring does not prepare volumes or consume integral samples. Identical geometry yields IoU=1, empty prediction yields 0, and IoU remains excluded from best selection. Nonrepresentable positive volumes and nonfinite integrals fail geometry evaluation rather than receive ratio-only compensation. Eighty directly related CPU evaluation methods passed, including unequal-volume and rotated first-cover oracles, point tails, cancellation, independent JSON and fixed evaluation consumers. Industrial end-to-end evaluation resources and existing target training/deployment validations remain pending.

R63 unifies per-sample zero/null failure records without overwriting the actual generation EOS, known counts or accepted ADD-prefix diagnostics. The fixed ordered K identities remain mandatory; premature loader exhaustion aborts rather than substituting or dropping a sample. One categorical pass accumulates EOS, empty EOS, scored nonempty completions, comparable plate counts and paired valid distances. C/Q/per-object F and optional IoU use K; both distance means use the common valid-distance count, preserving real zero and null. Native binary64 math.fsum divided by the count replaces the frexp/ldexp mean recovery; a nonfinite or overflowing aggregate aborts the evaluation rather than publishing a false report. Reduction and ranking share complete-slot checks, including cancellation and identity; ranking also confirms the completion count against the rows. Python round and the F/completion/negative normalized-distance lexicographic order, missing-distance ordering, exact-tie retention and no-best-without-completion remain. No change to formal geometry, thresholds, sampling, model, schema or the R64 restoration transaction. Seventeen focused CPU methods passed; one CUDA BF16 method was skipped. Industrial full evaluation and existing target validation remain open; R64 is next.

R64 consolidates formal raw/EMA and already-loaded independent evaluation into a single fixed-set transaction. Rows survive loader, runtime, raw and RNG restoration; training takes independent CPU raw/EMA snapshots and restores raw in place even after a partial EMA load. Independent scoring does not snapshot weights. Shared failure conversion retains primary exceptions and cleanup notes; failed cleanup or cancellation prevents report publication. Saved rules and same/different database identity semantics remain; JSON uses the existing shared geometry evaluator. No change to fixed K, metrics, best ranking, model, formal configuration, CLI or schemas. Thirty focused CPU methods passed; one CUDA BF16 method was skipped. R65 is next.

R65 consolidates the shared autonomous loop around one encode/BOS initialization, one synchronized FP32 logit per attempted step and, only for ADD, one packed CPU transfer, finite check and independent snapshot. The old functional state is released after decoding; the candidate state and device plate become the next inputs only after ADD acceptance. A single guard after full snapshot preparation replaces the redundant intermediate check; pre-decode and synchronized-logit checks remain, and cancellation wins over simultaneous timeout. Encoding synchronization is retained when a guard may stop before BOS; otherwise the first logit read synchronizes the dependent eager work. Session restoration retains independent runtime, exact module modes and matmul precision. Terminal geometry remains unused, failed results retain only the accepted CPU prefix, and no plate limit is introduced. 34 focused CPU methods passed and two CUDA BF16 methods were skipped; controlled EOS and scripted long sequence are not learning or CUDA resource evidence. Target validation remains open. R66 is next.

R69 restores the native FP64 column-axis corner formula for both midplanes and solids. The last exact-dyadic consumer is migrated and `_fp64_words.py` is deleted. Standalone and grouped geometry exports share bounded vertex/header/face writers; contiguous uncolored little-endian doubles write directly, per-plate colors broadcast into packed records, and global triangle offsets write directly into int32 face fields. Full thickness, outward winding, independent meshes, original XYZ order, empty meshes, optional visualizations and exclusive publication remain. Thirty focused CPU functional methods passed including independent struct readback and real controlled-EOS generation with optional outputs enabled/disabled. Ordinary FP64 rounding is intentional; third-party plyfile readback and target industrial/Windows deployment remain open. R70 logging is next.

R71 consolidates real performance diagnostics around complete update intervals, sample-level encoding, N+1 decoding, matching (full cost assembly including D2H, Hungarian, and live recompute), backward, AdamW/EMA and guarded autonomous encode/decode. GC/CGC wrappers, fixed-K/V child timing, per-token events and per-tile copy probes are retired. Host-only loader intervals do not touch CUDA. Optional SDPA profiling observes the first actual decode step and first selected encode/backward scope; normal training activates no profiler or extra synchronization. Actual CPU diagnostic and generation tests: 22 passed, 2 CUDA skipped; smoke performed one real two-sample optimizer/EMA update. CUDA timing/allocator peaks, real industrial capacity and learning remain pending; R72 is next.

R72 consolidates the actual CLI entry points and standard-library help/version, numeric options, dependency errors and result messages. The existing current-working-directory CLI and YAML-relative path contract is explicit; YAML accepts a UTF-8 BOM. Device and database errors are reported at actual selection/open, without fallback or startup audits. README now provides copyable CPU, small GPU, single-sample, default-capacity, formal training and independent inference/evaluation commands. No formal YAML, output schema, checkpoint structure or model math changed. R73 is next. Target deployment and real industrial learning/capacity remain pending.

R73 removes the remaining unused activation, LayerNorm, gate and spatial dot/norm compatibility symbols and explicit forward-AD dual detection in static geometry. The previously migrated three backend files remain absent; actual cache ownership, live reverse-mode paths, formal configuration, native math and checkpoints remain. Scalar FP32 range validation, active geometry helpers, conservative FP64 evaluation bounds and real dependencies remain because they serve present behavior. Twelve directly related CPU functional tests and a real two-sample AdamW/Weight EMA update passed with the recorded R71 smoke values. Target CUDA, production capacity and industrial learning/deployment remain pending. R74 is next.
