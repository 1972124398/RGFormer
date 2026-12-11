# RGFormer 训练与推理指南

[返回项目首页](../README.md) · [数据规范](data-spec.md) · [模型设计](design.md) · [验收记录](validation.md)

Python 调用入口按职责划分：新训练和续训使用 `rgformer.training.run_training` / `resume_training`；单件及批量部署使用 `rgformer.inference.run_inference` / `run_batch_inference`；独立 checkpoint 评价使用 `rgformer.evaluation.run_checkpoint_evaluation`，纯 JSON 几何评价使用 `rgformer.metrics.run_json_evaluation`。模型模块负责网络构造和前向接口；部署和独立 checkpoint 评价从上述职责模块直接导入。各正式 CLI 的用法见本指南。推理及诊断共享保存的 EOS/运行超时解释；固定评价独立使用保存的正有限 `evaluation.sample_timeout_seconds`，不继承部署超时覆盖。

## 1. 首次安装（Windows PowerShell）

使用 Windows 11、Python 3.11 和官方 PyTorch 2.10.0 cu128。默认训练需要支持原生 BF16 的 NVIDIA GPU。从已获取的 RGFormer 仓库根目录执行：

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable'); print(torch.cuda.is_bf16_supported(including_emulation=False) if torch.cuda.is_available() else False)"
& $py train.py --version
```

使用同一个 Python 安装依赖并执行命令。正式 GPU 运行需要与 wheel 相容的 NVIDIA 驱动和 CUDA 可用，默认 BF16 配置需要所选设备原生 BF16 支持。工程不依赖 WSL、Docker、CUDA Toolkit/nvcc 或自定义编译算子，无需额外 Runtime 启动器。已有适用 Python 环境时也可把 `$py` 指向该环境的解释器绝对路径。上面的示例检查 GPU 0；如果配置其他 GPU，应检查实际选中的设备，正式入口也会验证它。工程不自动修改系统设置、安装依赖、改变设备或精度。显式 CPU 模式可用于 FP32 和 PyTorch CPU BF16 诊断；CPU BF16 并不要求与 CUDA 相同的硬件原生能力，不能作为目标 GPU 的精度或性能验收。直接 Python 调用同样拒绝不可用设备、不可表示索引、带索引 CPU 及其他加速器，固定评价要求执行设备与模型实际参数设备一致。

**仅 CPU 诊断机器：** 在另一个新虚拟环境中，将 Torch 安装命令替换为 `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`（其中 `python` 使用该虚拟环境的 Python）；然后安装同一份 `requirements.txt`。CPU 不是正式 CUDA 的自动回退。Linux/macOS 使用各自平台可用的官方 wheel，以下示例的 `& $py` 改为虚拟环境的 Python 命令。

`requirements.txt` 中 NumPy、SciPy、PyYAML 是数据/几何/匹配/配置依赖，TensorBoard 用于正式训练日志，plyfile 用于独立 PLY 读回验收。工程自行写 PLY，人工 `diagnose` 不启动正式 TensorBoard 日志。缺少实际所需依赖即报告错误，不自动安装。

**自回归历史及因果注意力契约**：训练从 BOS 出发，每个对象的私有展开过程只接收完整 XYZ、N 及执行参数，参考板坐标/旋转/尺寸、匹配、loss 权重和阈值不进入展开。N 次 ADD 逐步传入上一原始活预测，随后独立执行一次终止 EOS 解码读取最后 ADD，仅保留 logit，不追加/匹配终止候选。预测 EOS 不提前截断训练；相同观测、权重、运行设置及 RNG 的共同前缀不随参考几何或参考板数改变。展开结束后才执行 D4/Hungarian 和板件/EOS 损失，单对象完整反向。独立生成按实际 EOS/ADD 提交推进，后续步不改写已接受的板件。同一历史几何构造返回 Token 所需特征和关系前缀的实际法向，保留所有前序 ADD 的可微路径；关系、Token 边与空间 Attention 几何偏置共享稳定 FP32 范数，不设置人工最小距离。单步自注意力读完整合法历史（含当前），不设滑窗；仅因果卷积按每单元输入保存固定左上下文。双记忆按 Structure→Observation 串联，各层各路固定 K/V 一序列只投影一次，统一有效 query mask 隔离 padding/空银行，保持连续参考及特征梯度。checkpoint 重放不是新增 ADD 或重新接受板件，也不重新选择历史。梯度启用序列保留函数式完整缓存；无梯度 eval 序列使用每层独立的按需倍增 K/V 和几何前缀缓冲，预留槽不参与计算，旧 state 串行分支不会覆盖已发布历史。固定记忆与状态仅在同一序列及权重快照有效；正式生成保持 inference_mode，不跨样本或更新复用。前缀搬运摊还线性，完整历史注意力仍读全前缀。禁止无梯度视图进入梯度路径或共享状态并发追加。不变更正式命令、架构9/schema5 或数据 schema1。最终长序列、Windows/CUDA、BF16 极端距离与工业学习/资源统一验收。

**无序匹配契约**：训练匹配的离散求解内部按参考 FP32 参数字典序排列列，对同一预测集合的精确并列全局最优解提供与原始参考顺序无关的择解。仍仅一次全局 Hungarian 完整匹配，代价不加扰动；索引映射回原始参考行，再从原始活预测及选中参考重算四角径向 D4 最小项与 h0 归一厚度项。矩阵 tile 共用 D4 对角项加法且只取最小值；无需为未匹配项保留 D4 索引或反向图。公开代价矩阵的行列顺序不变。完全相同的参考参数行可互换；旧版精确并列时可能采用不同的有效梯度。此为训练监督规则，独立主体几何评价仍允许合理拆合板。 排序和离散求解不进入 autograd；正式矩阵均使用主机 tile 路径，额外线性键传输及 D4 工作集、实际吞吐待目标设备测量。

**长序列资源行为**：保持完整 N+1 步训练展开、全历史梯度和一次精确 Hungarian。原始预测有限性检查按最多256步归约，满块清除额外 raw 引用，所有 ADD/终止 logit 最后一次同步决定。活 Plate、logit 及所需 autograd 保存状态不裁剪；Decoder checkpoint 覆盖原预测头和内部几何参数化，原 RNG 与输出契约保持。矩阵以最多8192对的默认 pair tile 在模型设备计算 FP32 代价，逐块转 CPU 检查后精确提升写入唯一连续 float64 求解矩阵；不额外分配完整设备代价矩阵或再扫描完整 float64 矩阵。匹配后无梯度 D4 重选也按 pair tile 限制临时工作集。完整矩阵仍需 8N² 字节，注意力与关系仍读取全部历史，训练前缀和保存图可能为二次规模，精确求解时间可能呈三次增长；不能将 tile 或推理前缀倍增视为整体资源保证。不增加配置、板数上限、近似匹配或滑窗。

**原生精度与设备边界**：正式训练、诊断、固定评价及独立生成共享显式样本精度入口；CUDA BF16 只接受所选设备的原生支持，CPU BF16 仅在 PyTorch CPU autocast 可用时使用。FP32 不启用 autocast，BF16 特征作用域只覆盖完整编码与全部解码步，退出后进行 FP32 损失/反向及原生优化更新。直接 Python 调用应从 CPU/CUDA autocast 均未启用的外部作用域进入，不把另一层 autocast 或跨权重缓存传入正式运行。局部几何、归约、6D 正交化及 CPU FP64 匹配/几何评价保持设计规定的精度。三维局部/世界坐标变换采用 FP32 三项乘积归约；配置 `matmul_precision` 的 high/medium 仍是有意选择的内部数值策略，可能影响 GEMM（含 FP32 仿射）及可选 MM KNN，默认 highest/direct，不等同于强制所有算子 IEEE FP32。运行设置通过原生 API 应用及读回，退出恢复先前命名策略；不与独立设置的 backend 精度 API 混用。不支持的运行条件明确失败，不静默切换设备/AMP 或重试。

**完整训练更新与工作量记录**：每次取得一个真实变长微批，逐对象执行完整全点编码、N+1 自身预测历史监督、D4/Hungarian 和反向，不同时保留多个对象的活图。完成全部微批后按实际样本数除梯度，原生裁剪、设本步 LR、AdamW、计数、EMA、清除梯度；不因原始点或板数差异改变样本权重。

每个成功更新的 `UpdateRecord` 同时归约实际完成反向及指标归约的对象规模：`window_input_points`、`window_reference_plates` 为本窗口全部实际抽取对象的原始 XYZ 行数及参考板数之和，`window_max_input_points`、`window_max_reference_plates` 为单对象最大值。重复抽取重复计入，不是唯一记录数、压缩 Token 容量或有效生成板数；这些整数不参与损失权重、分母、梯度或调度。`window_seconds` 是从进入更新窗口到原生 AdamW、计数推进、EMA 与清除梯度正常返回的主机单调时钟耗时，`window_data_wait_seconds` 是其中逐次取得完整微批的 `next` 主机等待之和；不含窗口外 loader 启停、日志写入、固定评价或发布。两者不可相加，无额外 CUDA 同步，不代表精确设备完成时间或独立 GPU 算子时间。普通训练按现有 `log_every_updates` 及阶段末记录，诊断逐完成窗口保留同一结果。JSONL/CSV 保留原始整数与秒值，新增 CSV 列位于旧列之后，TensorBoard 使用 double scalar，终端显示同一来源。完整微批及窗口实际样本数不足、反向/指标归约或更新失败不产生成功窗口记录；原生 AdamW 返回后计数已真实推进，随后 EMA/清理失败则停止运行，不发布该窗口的成功事件或恢复边界，不回滚已发生的原生写入。

**监督数值诊断**：正式训练及 `diagnose train/learn` 使用同一批实际更新记录，`loss` 为阶段加权总目标，`loss_plate`/`loss_eos` 不含外层阶段系数，`corner_loss`/`weighted_thickness_loss` 分别为实际角点 SmoothL1 和已经乘厚度系数的项；`loss_eos_add`/`loss_eos_terminal` 是原有平衡 EOS 损失中两个尚未乘 1/2 的 BCE 分量。无需额外模型前向、匹配或反向。

| 原始误差指标 | 读法 |
| --- | --- |
| `corner_mae_normalized` | 已选 D4 四角平均欧氏距离，归一化坐标单位 |
| `corner_mae_relative` | 每板上述距离除以对应参考中面全对角线，再平均 |
| `thickness_mae_normalized` | 匹配后绝对厚度差，归一化坐标单位 |
| `thickness_mae_relative` | 每板绝对厚度差除以对应参考完整厚度，再平均 |
| `thickness_mae_over_h0` | 绝对厚度误差除以 run 训练库中位数 h0 |

每板等权、再每样本等权，不用总误差除总尺寸或全窗口板数加权；相对量是比值，0.1 对应10%。极薄参考板可能产生很大的真实相对误差；不设分母下限或裁剪，不因关闭厚度损失而隐藏误差。五项原始误差均为已脱离梯度的 FP64 标量，使用已选 FP32 角点差向量与实际参数提升后的计算。`thickness_mae_normalized` 旧日志数值精度由 FP32 升级为 FP64；原损失、阶段系数、D4 选择、梯度与架构不变。窗口末一次主机传输、核对有限值；TensorBoard 原始误差及 `grad_norm` 以 double tensor scalar 存储（旧事件的厚度 MAE 可能是旧式 FP32 scalar）。成功窗口的 `grad_norm` 为实际样本平均后的原生裁剪前 L2，`grad_tensor_count` / `trainable_tensor_count` 是拥有 grad 的可训练参数张量数 / 全部可训练参数张量数；包含零值梯度而非非零元素比例，不将冻结或未连接参数误认为有梯度。诊断仅解释规范分解监督和训练数值，不能替代独立自主生成评价、校准、工业精度或收敛判定。

**EOS 损失、阈值与诊断**：参考数据必须有 N≥1 块板，训练以 $1/(2N)$ 归约每个 ADD 的 BCE，以 $1/2$ 归约最后 EOS 的 BCE；最短 N=1 时也执行两个完整步骤。阶段 EOS 权重作用于损失，不控制历史或动作。训练 `add_accuracy` / `eos_accuracy` 按 run 固定的基础 `infer.eos_threshold`（默认0.5）比较自身预测的前 N 个/最后一个 logit，再对样本等权平均；这些是训练展开上的分类诊断，不是自主终止成功率。该平衡损失的 Sigmoid 分数并非已校准概率。正式评价及 checkpoint 默认部署使用同一固定阈值，独立 `--eos-threshold` 只覆盖本次运行，原保存值及正式 best 不变。阈值选择须结合真实独立验证、几何质量、空 EOS、非正常结束和长度分布；不同阈值需视为不同评价协议。

`eos_diagnostics` 随 `run.json`、`batch.json` 的已发布逐对象记录、固定评价逐样本（包括正式评价 JSONL 与独立 metrics.json）及 `performance.json` 的 raw 生成记录发布。`threshold_logit` 为实际比较值；`bos_logit`、`last_finite_logit` 与 `last_finite_step`（从1起）只记录实际有限读数，后者可来自未提交候选；`max_accepted_add_logit` 仅统计已提交 ADD，`terminal_eos_logit` 仅记录实际提交的 EOS。未得到的值为 null，不将 NaN/Inf 写入 JSON。未进入生成的输入/设置失败没有诊断对象（null）；若 EOS 后恢复失败，保留原终止证据但最终状态仍失败。观察到越阈值的 logit 不意味着已提交 EOS，应以 `termination` 为准。只保存常数数量标量，无额外 GPU 读数，不改变评分、失败分母或 best 排序。

**自主生成与外部保护**：固定评价必须配置有限正 `evaluation.sample_timeout_seconds`（默认120秒），直接 Python 调用也不得禁用该保护；独立推理及 raw 生成诊断共用可选 `runtime.sample_timeout_seconds`（null 表示不设时间限制），CLI 可显式指定有限正 `--timeout-seconds`。计时从有效输入进入生成开始，包含完整编码、固定记忆投影、逐步解码及 ADD 提交，不含输入文件读取和 CPU 评分/导出。外部保护不抢占正在运行的 CUDA 算子，完成工作边界检查时取消优先。失败结果不再接受未提交候选；真实 EOS 后若会话恢复失败，部署及 raw 诊断报告失败并保留 `previous_generation_termination`、`runtime_restore_error`、`failure_phase`，不将失败当正常完成。批次最后一项发布后若观察到取消，清单记录取消但保留已发布单件的真实 EOS/失败状态。固定评价外层恢复失败仍整体中止，不参与选优。

## 2. 真实数据与路径

把符合 [数据规范](data-spec.md) 的 SQLite 快照和它引用的 TXT/JSON 文件放在本机，按数据规范保留原配对和路径。默认配置已给出全部模型与训练参数。将以下字段填入本地完整配置副本。

```yaml
data:
  database: 'D:/工业数据/板件库/index.sqlite3'
  validation_database: 'D:/工业数据/独立验证库/index.sqlite3'  # 未准备时设为 null
train:
  output: 'D:/训练结果/正式运行 001'
```

这是数据来源及输出路径的示意，不是用来替换完整配置的 YAML。默认 `data.database` 是 `data/index.sqlite3`；可直接将数据库放到该位置，或填写真实绝对路径。Windows YAML 路径建议使用 `/` 或单引号，避免双引号将反斜杠解释成转义。`data/` 和 `runs/` 是本地工作目录，不应将真实数据或权重纳入源码提交。也可从工程根目录将 `config.yaml` 复制为 `config.local.yaml` 后修改副本，所有后续正式命令的 `--config` 改为该文件；根目录的 `config.local.yaml`、`config.*.local.yaml` 及 `configs/*.local.yaml` 已加入 Git 忽略规则，避免误提交本机路径。

**正式训练阶段配置：** 每个 `train.stages` 条目从同一基础配置独立合并，不继承上一个阶段的覆盖。阶段顶层仅允许 `name`、正整数 `updates`、可选 `reset_optimizer` 及下列覆盖：

| 可覆盖分组 | 实际职责 |
| --- | --- |
| `loader` | 当前六项 worker、预取、持久 worker、参考搬运及 worker 线程设置 |
| `compute` | 四个工作块；`knn_distance_mode` / `matmul_precision` 是显式数值策略，非纯资源调整 |
| `train` | `batch_size`、`accum_steps`、`amp`、`optimizer`、`scheduler`、`checkpoint`、`freeze_modules`、`module_lr_multipliers`、`loss_scale`、`smooth_l1_beta_multiplier`、`eval_every_updates`、`save_every_updates`、`log_every_updates` |

模型结构及输入数学、`data`、基础 `loss`、`train.device/seed/ema`、固定评价与部署规则不允许阶段覆盖。运行创建后不允许重新改写已解析的计划或基础配置；需要不同模型、输入或 run 级设定时新建运行。FP32/BF16 和数值后端的显式阶段切换可能影响数值与学习，评价始终使用基础冻结设置。无 CUDA 自动回退、静默输入裁剪或自动修改配置。阶段 AdamW betas 变化必须显式 reset（首次创建除外）；`batch_size × accum_steps` 是每成功 update 的样本抽取数，不是数据遍历次数。

**统一训练生命周期：** 训练生命周期以同一个完整更新位置为准：活动阶段的成功更新、已交付微批、已消费抽样和完成反向对象数，与此前已完成阶段的预算共同决定全局计数；完整边界要求全局完成反向数等于全局已消费抽样数。正式训练与恢复读取共用该计数合同，不另设更新游标；从非零阶段开始的独立诊断只计其实际执行的更新和抽样，不补计未运行阶段。固定网络一次构造、一次初始化或严格恢复，所有阶段复用同一对象；已初始化的诊断引擎不能再作为新正式运行重新构造。训练入口要求 PyTorch 的默认设备为 CPU、默认浮点 dtype 为 FP32，实际训练/EMA 设备仍由有效配置明确选择；网络初始构造明确在 CPU，避免外部默认 dtype/device 隐式改变初始化及随机源。活动阶段边界同时要求其原生数值/runtime 设置和六个参数模块的 train/eval 模式一致；正式评价入口与正常返回共用当前计划评价位置、完整更新及清除梯度约束。返回后如状态不一致，停止运行，不继续同步恢复文件或标记阶段完成。原有更新日志频率、阶段末记录、独立定期保存与固定评价频率不变；正常结束后还原调用方 matmul 设置不妨碍已完成状态的独立内存检查。

**阶段调度与优化器恢复组成状态：** 阶段调度没有独立递增的 scheduler 对象：固定阶段预算及有效配置与唯一的实际成功计数 `stage_update` 已完整决定调度位置。阶段入口预设第1步实际 warmup/cosine LR（包含模块倍率），此后每个窗口在读取数据前确定 `k=stage_update+1`；预算耗尽不再读批次或反向。原生 AdamW 正常返回才递增阶段及全局计数；EMA 或清除梯度失败停止运行且不形成可恢复边界。完整窗口及已消费抽样位置一致才可进入下一窗口或导出状态，失败窗口不重入；正式阶段只能顺序进入一次且上一阶段完整结束后才切换，独立资源诊断可显式从选定阶段的全新状态开始，不继承历史且使用原阶段 LR 预算。

**训练权重 EMA 与完整恢复：** 正式接口提供完整 EMA 组成状态的导出和恢复接口（`TrainingEngine.capture_training_ema_state()` / `rgformer.optimization.restore_weight_ema()`），保存独立 CPU shadow、全局已消费更新编号及实际固定策略，关闭时为 null。恢复不从 raw 重置平均值，也不重置 warmup；阶段切换、冻结和 AdamW reset 不改变其全局节奏。正式评价只读取独立快照，last/best 仍是部署文件，不包含完整恢复状态。EMA 已纳入独立 resume 完整状态，正式定期发布及续训命令均已接通。

`TrainingEngine.capture_training_optimizer_state()` 在成功更新、EMA 和清除梯度之后提供实际 `progress` 与原生 `optimizer` 的独立 CPU 快照（直接逐状态 Tensor 拷贝，不构建第二套 GPU 动量银行）；不序列化额外 scheduler 计数。`rgformer.optimization.restore_adamw(model, stage, completed_updates, state)` 要求先按保存有效配置构造并严格恢复同一架构 raw 模型到目标设备，再按保存的活动阶段应用冻结、以固定六组创建 AdamW、核对已完成步的 LR/倍率、betas、weight_decay 和组顺序/长度，最后使用原生 `load_state_dict` 恢复各参数实际步数及一二阶矩。恢复时的 `completed_updates` 来自真实阶段进度，组 LR 保留保存的最后实际更新值，下一步使用 `completed_updates+1`（阶段已完成则先进入下一阶段）。已进入阶段的 reset 标志不得在恢复时再次执行；下一新阶段仍按其继承/重置规则处理。恢复函数接收并接管传入的优化器快照 Tensor 存储（原生加载可能复用 CPU 存储）；如需保留独立历史副本应另作快照。冻结参数无 grad 因此不更新且保留旧矩；LR 倍率为零不是冻结，有 grad 的 AdamW 矩及参数自身步数仍可推进。不以原生单参数 step 推断全局或阶段更新位置。该组件不执行 optimizer.step、EMA 或 RNG 推进。完整状态现已采集这些组成字段；恢复执行仍须恢复 EMA、已消费抽样、模型 RNG（构造/装载之后）、真实数据及正式评价协议和选优，确认阶段末评价/发布是否完成。正式定期发布及完整续训入口均已接通。

**完整训练状态：** `rgformer.resume.capture_resume_state(engine, writer)` 仅在完整成功更新边界、同一 run 及实际输出目录、训练模式及清除梯度条件下采集完整独立 CPU 状态。包括 raw/AdamW 原生组与实际参数名映射、完整 EMA 或 null、全局和活动阶段进度（决定下一 LR）、已消费抽样/模型随机状态、完整有效配置、实际设备/h0、训练与评价快照身份及冻结固定评价协议。`selection.last_update` 和 `selection.best` 仅记录实际已提交的 last 与 best 位置及精确排名指标；不把评价尝试事件当成文件提交。`load_resume_state(path)` 可读取由该状态序列化的独立 resume 文件，不启动训练或改变 RNG；部署加载器明确拒绝 resume，恢复读取器拒绝部署文件。保存/恢复的中断协调合同见 [设计 §8.5](design.md)：正式评价前保存，提交后同步，保留同位置实际提交的更优 incumbent；超出恢复更新或身份冲突的文件不得被静默覆盖。正式新 run 已使用 `CheckpointWriter.save_resume` 自动可靠发布。`train.save_every_updates` 默认500，以阶段内完整成功 update 计数，可阶段覆盖；0 表示关闭常规定期保存，评价前/后强制保存仍生效。与评价频率重合时合并为一次评价前保存，非评价定期保存不会触发评价或关闭/重启 loader。评价前关闭 loader 并保存，评价成功提交 last（及实际改进时的 best）后再同步同一更新号的 `selection`。临时文件与目标同目录，写入后 flush/fsync、关闭句柄再替换；保存失败或提交前取消不主动删除原 `resume.pt`，运行停止且不紧急补写失败窗口。`events.jsonl` 的 `resume_saved` 与终端 `saved resume` 仅在成功提交后出现，记录 `reason=periodic/before_evaluation/after_evaluation`、实际 U、last 与 best 提交位置（无 best 为 null）。若评价或同步失败，保留评价前状态及实际已成功提交的部署文件，恢复粒度以最后成功发布的 `resume.pt` 为准，非日志或当前内存更新号。恢复执行和磁盘协调已接通，不手工改写文件版本或以 last/best 冒充完整恢复。

**中断后继续原运行：**

```powershell
& $py train.py --resume "D:\\RGFormerRuns\\your-run\\resume.pt"
```

将路径替换为此前正式训练输出目录中的 `resume.pt`。不能同时传入 `--config`、`--output`、`--validation-database`、`--device` 或 `--ema-device`，也不要求原启动 YAML 仍存在；不要移动或复制单个 checkpoint 来冒充原运行，不要删除永久 owner 或活动锁文件。原训练/验证数据库路径、完整有效配置、设备、阶段预算及评价协议均取自保存状态，原库身份和固定样本 ID 不一致即失败。若已到评价边界：没有该更新的有效 best/last 提交时，先重做该次正式评价；若 best 已提交但 last 尚未提交，则直接用该真实评价摘要和恢复的 raw/EMA 补写 last，不重跑评价、不覆盖 best；已有该更新的 last 时只同步尚未同步的 selection。补写事件 `checkpoint_saved` 带 `recovered_from_best=true`，不重复写入评价标量或逐对象报告。已经同步的 best 必须完全匹配保存记录。同一正式评价更新号的 last/best 完整摘要必须一致，即使精确排名键相同也不能接管不同摘要；若仅 best 已更新，仍在旧评价位置的 last 必须与旧保存 incumbent 相容，且新 best 对旧有资格结果为严格改善。冲突不改写任何已提交文件。恢复原生 AdamW 时核对其有效默认更新策略；原生 CUDA RNG 状态存在时先确保运行时已初始化再安装，CPU 模型亦不例外，不支持静默丢弃已保存 CUDA 状态。之后才继续下一窗口或阶段，已完成阶段不增加更新。若运行已记录 `run_complete`，拒绝再次续训；需要新预算或新配置时另建新 run（不是本次精确恢复）。从最后成功提交的更新恢复，可能重做上次中断前未持久化的工作；不会从 last/best 重新初始化 AdamW。保持原设备与实际 CUDA 映射/原生实现。真正目标平台的资源和跨设备数值一致性不能由 CPU 小例推断。

`events.jsonl` 在原 run_id 下追加 `resume_attempt_start`、`run_resume`、`stage_resume` 及后续事件，sequence 单调连续；旧失败、未提交尝试和重放记录均保留，可按 `resume_attempt` 与恢复 U 区分。若仅有尾部未完整写出的 JSONL 字节，先保存在 `events.torn-<sequence>.bin` 再接续；已完成但非法行不自动修复。每次续训的标量投影使用 `updates.resume-<attempt>.csv`、`evaluations.resume-<attempt>.csv` 和 `tensorboard-resume-<attempt>/`，其中 attempt 为开始事件 sequence；原 CSV/TensorBoard 不改写，横轴仍是真实全局 update。使用新的尝试目录查看重放后的标量，不将不同尝试重复步数相加。

**运行可追溯性：** `events.jsonl` 已保存完整基础有效配置、实际训练库/评价库身份及固定来源。`run_start.evaluation_execution` 记录解析后的实际 device、参数 dtype、EMA device（关闭为 null）、基础评价 AMP、feature autocast dtype、matmul 与 KNN 距离策略。`stage_start` 只有在实际阶段设置成功后才发布，包含有效配置、有效损失、计划 micro-batch/draw/update 数、`samples_per_update`、`optimizer_action`（created/inherited/reset）、`module_lrs_at_setup` 和阶段 `execution`；真实 update LR 和样本计数以每个 update 事件为准。setup LR 是第1步实际调度值，而不是额外执行的一步。终端 `ready` 显示实际设备和 `eval_amp`，阶段行显示实际设备、训练 AMP、matmul、优化器动作和每更新样本数。记录的是运行策略与成功设置事实，不把配置的资源开关当实测资源或所有张量的 dtype。未启动阶段仍可由 `run_created.config` 重建其计划。保持原 JSONL 连续序号及 last/best 部署格式，完整 resume 的可靠发布和恢复执行已接通；续训的标量投影按尝试隔离。

**抽样与随机状态：** 每阶段仍用独立 CPU generator 在训练快照 `0…S−1` 均匀有放回抽取固定形状 micro-batch；重复对象合法，不以抽取次数判断全库遍历或补抽失败记录。`stage_start.train_draw` 记录 `sqlite-uniform-replacement-torch-cpu-v1`、实际 S、batch_size、阶段序号、基础/派生种子及消费位置；`train_loader_seed` 是独立 worker 基础种子。预取可以提前发出多个任务，但不推进主进程已消费抽样游标；完整送达的批次才推进（后续反向失败仍不算成功 update）。更新事件中的 `stage/global_micro_batches`、`stage/global_draws` 是实际交付计数，成功 update 仍由优化器及完整窗口决定。Python 内部 `TrainingEngine.capture_training_random_state()` 在成功更新边界返回数据库身份、实际位置、抽样及模型 RNG 的独立 CPU 状态；可恢复 `TrainingDrawCursor` 并从已消费位置构建剩余 loader，不必重新读取以前的样本。评价恢复模型随机状态且不改训练抽样游标。此组成接口已纳入独立 resume 完整状态，不能从 last/best 继续 AdamW；正式定期可靠发布及续训 CLI 已接通。相同抽样流依赖相同快照、阶段和原生 RNG 实现，不承诺跨设备、批次形状或随机实现的位级复现。

**正式评价协议：** run 初始化后固定实际验证集合、基础推理/AMP/compute、评价 loader、实际 raw/EMA 权重种类、EOS 阈值、每样本生成时间保护、评价种子、三容差、网格/材料积分精度及五维比较粒度。基础协议在阶段间不重新推导；若调用方隐式修改协议，阶段开始或正式评价/发布时拒绝继续，哪怕尚无 best。模型文件保存 `evaluation_config.fixed_protocol=fixed-k-failure-zero-v1`，旧无标识文件仍可加载，不能追认为新正式协议的 best。训练的评价频率与优化/资源阶段配置不改变正式评价规则。材料关闭仍只作辅助评价，固定失败槽和同分保留规则不变。

**训练中独立验证：** `data.validation_database` 默认为 null，可省略。指定后训练抽样、h0 与训练损失仅依赖 `data.database`；所有正式评价从验证库按 `evaluation.seed` 无放回一次选定 K=min(`evaluation.sample_count`, 验证库总记录数) 个对象，后续评价始终复用有序身份，不换库、不换失败对象。两库必须为不同 `database_id` 的稳定快照，显式验证路径无效、同路径或同 ID 即报错，不回退。数据方确保原始对象及其增强不跨集合，工程不扫描全库证明隔离。`run_start` 记录两个实际路径及训练库身份；`evaluation_source` 的 `source_kind` 为 `independent_validation` 或 `training_internal`，并携带评价库身份及固定对象列表，随 JSONL、模型文件发布；`evaluations.csv` 投影角色和评价库 ID。终端 `ready` / `evaluation_start` 显示来源。未指定验证库的 run 可以选 best，但只代表训练内协议，不是独立泛化。新旧来源、角色和规则不混比；五维排序不变。`diagnose.py learn` 是同一 1–3 训练对象的记忆能力诊断，须将 `data.validation_database` 设为 null；不是独立验证。

**离线评分指定目标：** `evaluate.py --checkpoint` 可直接传 `--database "D:/独立验证库/index.sqlite3"`，无需 YAML；也可传 `--config`，只读取 `data.database` 指向本次评分库，不读取 `data.validation_database` 来替换它。二选一，无自动回退。要复评训练中保存的验证集合，也可创建独立评价 YAML，例如：

```yaml
data:
  database: 'D:/工业数据/独立验证库/index.sqlite3'
```

同 `database_id` 严格复用原固定对象和保存角色；不同 ID 建立新的固定集合并标记 `external`，另记录文件内原评价数据库 ID 和角色。历史 schema5 无角色时保留未标记，不补造。离线结果不修改原 run 的 best；实际规则取 checkpoint，显式阈值覆盖另行记录。

路径规则（训练、评价、推理、诊断入口）：

- CLI 的 `--config`、`--resume`、`--validation-database`、`--checkpoint`、`--input`、`--prediction`、`--reference`、`--output` 相对调用时的工作目录；可使用绝对路径，包含空格或中文时加引号。
- YAML 的 `data.database`、`data.validation_database` 与 `train.output` 相对 YAML 文件所在目录；绝对路径保持绝对。新训练显式 `--validation-database` 和 `--output` 优先且相对工作目录，解析后的绝对路径进入保存配置；不修改 YAML 文件。
- 训练、评价、推理和诊断不自动查找数据库、不更改当前目录、不展开 YAML 中的环境变量、不复制数据。SQLite 内部的文件定位遵循 DATA_SPEC。
- 正式训练使用新的空 run 目录；独立评价、推理与诊断不能覆盖已有同名结果。失败后查看实际报告，需要重试时换一个新目录。
- Windows 若在启动数据 worker 时出现 WinError 1455，需区分系统提交内存不足与 CUDA 显存不足。当前正式训练按评价边界结束训练读取段（含主进程缓存），确认原生 worker 退出后才构建固定评价 loader；评价结束后从已消费抽样位置重建剩余段。非零 worker 局部使用 spawn，不更改全局启动策略。`persistent_workers` 不会跨评价保持进程；频繁评价会增加启动和缓存重建开销。即使读取段不重叠，模型、AdamW、EMA、评价权重快照及原生 allocator 的保留仍需纳入实际联合资源测量。可显式在本地完整 YAML（含实际阶段覆盖）降低 `loader.num_workers` 至 1 或 0；多 worker 时可减少 `prefetch_factor`，必要时显式调整 `pin_memory`、`persistent_workers`。`num_workers: 0` 不创建子进程，worker 专属选项不生效。不要将降低 `data.num_points` 当作正式全点资源解决方式，工程不会自行调整分页文件或重试时改变配置。 终端诊断对明确的 WinError 1455 给出系统提交内存提示，不将其混同 CUDA OOM；旧代码页无法表示的路径字符采用转义显示，后续正常终端输出仍可继续。JSONL、CSV、JSON 等持久化 UTF-8 文本保留原始 Unicode。普通 UNC 数据库路径保留只读 URI 语义，网络文件系统实际可用性及 Windows 长路径/设备路径需独立验证。

完整观测学习资源契约见 [设计 §8.2](design.md#82-数据加载与-cpugpu-协同)。实际 Stem 接收完整 CPU FP32 XYZ，静态布局与局部几何留在 CPU；按 `compute.stem_point_chunk`（默认16384）逐块搬运描述/必要索引并执行完整逐点学习、归约与有界点参数 VJP。完整叶均值以 FP64 求和、完整计数除法后发布 FP32；原生 FP32 块 VJP 的参数贡献以 FP64 累加后返回 FP32，峰值及首胜者规则不变。当前块的 FP64 特征暂存和设备散射代价需实际 CUDA 测量；不改变模型参数 dtype、优化器或外部精度配置。首级有效叶数由实际不同位置数及 Stem 容量确定，坐标保持原始 FP32、真实聚合特征与锚点同序，压缩尾部以布尔 mask 标记并清零。训练、固定评价、独立推理均按单对象使用该同一压缩接口；不要求统一原始输入点数，也不为原始 XYZ 增加 mask。普通 Token 网络的 checkpoint 不控制首级 VJP。 GRC 的静态同集合几何与活坐标残差内复用均不改变学习数学；活 RMS、统计及预算内描述只在当前残差/重放中共享。GC 描述缓存4 MiB是每个相应作用域的可见数组载荷，不是完整反向显存上限。Encoder 空间 Attention 在同一有序集合的重复偏置读取中共享1 MiB预算内完整 FP32 几何描述（含可微位置）或较大静态集合的距离块；活图在该次 forward 保留且各层独立学习偏置，缓存/反向的实际共同峰值需测量。`compute.attention_query_chunk` 只改变 query 工作块，每块读全部有效 key；关闭 attention dropout 时保持同数学，不要求不同分块的随机 dropout 掩码逐位相同。当前首级块传输为阻塞方式；loader.pin_memory/non_blocking 作用于当前训练参考的实际传输，不整批页锁定原始点。固定评价 FP64 参考留在 CPU。实际 Windows/CUDA 大点云、联合资源峰值和训练耗时仍需测量。
训练 loader 内部的完整 XYZ 与 FP32 参考缓存分别使用 64 MiB、8 MiB 总有效载荷预算，各256项，按实际读取进程数等分。默认4 worker 分别获得16 MiB、2 MiB及各64项；workers=0 时由主进程独占这两项预算。扫描/参考文件至少8 KiB/2 KiB才尝试进入缓存；实际完整载荷超预算时正常读取、不缓存、不删点。此内部策略不需要额外 YAML 字段，worker 数变化不扩大一个 loader 的合计缓存预算，但会改变单读取者可容纳对象的大小。训练数据副本、IPC、预取、读取暂存与其他内存资源另计；固定评价保持独立 FP64 参考读取，不复用训练目标缓存。每个完整 CPU XYZ 副本为 12N 字节，当前 Stem 静态布局的成员/边界/锚点索引为 8N+16J+8 字节（N 为原始点数、J 为实际叶数），另有静态几何、排序和解析临时量；worker 不预建此索引。 构造期全部位置不同时复用排序行号而不建立 run 边界；混合重复度时按不同位置数分配边界，成员写入采用有界 gather 和单一叶局部前缀。索引排序、拆分以及主机原生暂存仍是随完整点数增长的实际成本，不能由最终索引字节数推断 RSS/提交内存峰值。预取任务最多通常为 worker 数乘 prefetch_factor 个 batch，受读取段剩余预算限制，并非内存上限。GPU 仍仅按实际工作块传输点描述与索引，模型、压缩网络、长序列历史、优化器及 EMA 等工作集另计。

从其他目录调用同样有效，只需提供脚本和各输入的正确路径，例如 `& $py "D:/工程目录/RGFormer/train.py" --config "D:/工程目录/RGFormer/config.yaml"`（此时 `$py` 必须指向实际 Python 的绝对路径）。

## 3. 先做小容量真实诊断

下列命令都从工程根目录执行。重新打开 PowerShell 后，按所用环境设置 $py。

人工五样本库，明确指定 CPU 和 EMA 设备，一次真实完整 AdamW/Weight EMA 更新，不生成：

```powershell
& $py diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_cpu_001"
```

目标 GPU 同一小容量路径，明确指定 CUDA：

```powershell
& $py diagnose.py train --config "configs/smoke.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output "runs/diag_gpu_001"
```

`configs/smoke.yaml` 使用包内人工五样本库、16 个 Stem Token 的小容量及 FP32（所有原始记录仍进入首级学习），不是正式默认容量。`--stage-index` 从 0 开始；`--updates` 是所选阶段的实际更新前缀，不改变该阶段 LR 预算，也不会继承之前阶段的权重。去掉 `--skip-generation` 可观察训练后 raw 自主生成，必要时显式设置 `--timeout-seconds`（仅为失败保护，不是板数上限）。

### 小容量训练、评价与推理

安装第 1 节依赖后，用原人工五样本库和完整小容量配置执行正式新 run、固定评价和独立推理：

```powershell
& $py train.py --config "configs/smoke.yaml" --output "runs/smoke_train_001"
& $py evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/smoke_train_001/last.pt" --output "runs/smoke_eval_raw_001"
& $py evaluate.py --config "configs/smoke.yaml" --checkpoint "runs/smoke_train_001/last.pt" --weights ema --output "runs/smoke_eval_ema_001"
& $py infer.py --checkpoint "runs/smoke_train_001/last.pt" --input "examples/database/scans/sample_001.txt" --weights ema --output "runs/smoke_infer_001"
& $py evaluate.py --config "configs/smoke.yaml" --prediction "runs/smoke_infer_001/patches.json" --reference "examples/database/references/sample_001.json" --export-reference --output "runs/smoke_geometry_001"
```

该 run 只训练 2 次完整更新（batch=1、accum=2，共 4 次 draw），阶段末固定评价 K=5，每个成功更新定期保存 resume，阶段末强制评价前保存及评价后同步。保留原 FP32、小容量结构、EMA、完整 N+1 和 10 秒单样本超时保护。`last.pt` 默认加载 raw；`--weights ema` 选择实际保存的 EMA。只有正式选优成立才产生 `best.pt`。随机短训可能全部 timeout，独立推理此时退出码为 1，已接受 ADD 前缀仍可用于检查 JSON/PLY，但不能算作正常预测或学习成功；若存在上述导出文件，最后一条 JSON 评价仍可执行并按失败语义计分。

没有 CUDA 时，第 3 节的显式 CPU 诊断可运行真实更新；也可以使用同一份小容量 YAML 启动 CPU 正式训练链路，不修改配置文件：

```powershell
& $py train.py --config "configs/smoke.yaml" --device cpu --ema-device cpu --output "runs/smoke_cpu_001"
```

这里必须同时考虑模型和启用的 EMA 设备，两者互不隐式覆盖；使用 smoke 已设的 FP32，不自动更改 AMP、容量、损失或验证规则。正式 `train.py` 仍需要实际 TensorBoard；缺失时不会静默使用替身。可通过 `evaluate.py --checkpoint ... --device cpu` 和 `infer.py --device cpu` 直接使用同一严格加载、固定评价和完整导出后端；默认仍为 CUDA:0，不自动回退、不改变已保存 AMP。具体命令见 §4.3。

### 人工单样本学习

```powershell
& $py diagnose.py learn --config "configs/single_sample.yaml" --device cpu --ema-device cpu --output "runs/learn_single_001"
```

该独立 S=1 配对为人工 sample_004（100 个原始点、1 板，sample_index=0，厚度中位数 0.025）。配置以 CPU FP32、完整小容量模型、100 次实际更新及每 20 次 raw 固定评价观察真实学习；保留 EMA 更新，但以 raw 评价。`performance.json` 的 `status=completed` 表示诊断训练完成，是否学会应看 `observations` 中正常非空 EOS、板数、C/Q/F 和距离。当前全点实现的实际单样本学习与非空自主 EOS 仍须按真实观察验收；不引用旧架构的学习结果作为当前证据。

`diagnose.py learn` 在初始及每次计划评价完成后输出整个固定集及各对象的 raw 终止原因、板数（超时明确标为失败前缀）、C/Q/F、归一化距离，以及对应最近一次更新的 Plate/EOS、matched 厚度 MAE、裁剪前梯度范数和 LR。`performance.json` 保留所有 `completed_updates` 及固定评价 `observations` 原始记录；每次观察包含 `training_window`（该观察前实际更新区间的均值、末值与梯度范围，初始观察为 null），`learning_summary` 汇总实际首末更新、观察到的有效非空 EOS 更新及最后完整评价位置。训练损失及 matched 厚度 MAE 来自 AdamW 更新前的 N+1 自身预测 Hungarian 监督，不是自主生成几何误差；生成/距离来自更新后的 raw 权重。不要将失败前缀的板数、空 EOS 或单个低 loss 当成学习成功。诊断不保存正式 last/best/权重，不改变 LR、EOS 或生成预算。

### 少量配对对象变长学习

`configs/variable_length.yaml` 是独立诊断配置：复用单样例配置的完整小容量结构、FP32、batch=1、accum=1、seed=42、原 LR/EMA/阈值，360 次实际更新，每 120 次及阶段末 raw 固定评价。`evaluation.sample_count: 3` 可覆盖所有 S=1–3 对象（实际 K=min(3,S)）。该配置的默认路径是 `examples/variable_length/index.sqlite3`，其中三个原人工对象的参考板数分别为 1、2、2，未新增几何文件。

先使用人工配对直接体验变长训练及完整固定集观察：

```powershell
& $py diagnose.py learn --config "configs/variable_length.yaml" --device cpu --ema-device cpu --output "runs/learn_variable_fixture_001"
```

**准备真实小库（实际配对由用户提供，不需修改源码）：** 选择 1–3 条已按 DATA_SPEC 归一化且 TXT/JSON 坐标一致的对象，尽量覆盖不同参考板数、几何布局、厚度；输入必须是真实配对，不能将未配对、漏标或重复标注当成正确参考。漏板和重复预测通过真实生成与几何评价观察。每一条 `--pair` 由样本 ID、TXT、参考 JSON 三个参数组成，使用引号保护中文或空格路径。以下为两条的示例，换成真实文件位置即可；三条时再加一条 `--pair`，单条时删除第二条。

```powershell
& $py prepare_small_database.py --output "data/real_small_001" --pair "object_A" "D:/工业数据/A/scan.txt" "D:/工业数据/A/reference.json" --pair "object_B" "D:/工业数据/B/scan.txt" "D:/工业数据/B/reference.json"
Copy-Item "configs/variable_length.yaml" "configs/variable_length.local.yaml"
```

准备入口创建**不存在的新目录**，逐条原样复制 TXT/JSON 到 `scans/000.txt`、`references/000.json` 等连续索引名；以生产解析器读取复制后的点云、参考几何与 FP32 训练转换，统计所有参考板（而不是先逐对象取中位数）的全局归一化厚度中位数，发布 DATA_SPEC schema-1 的独立 `index.sqlite3`、新唯一 `database_id` 及连续 `sample_index`。不自动匹配、不重新归一化、不修改原大库；不验证物理配对是否正确，配对及坐标语义仍由数据方保证。输出中列出 ID、点数、N 和复制后路径。创建成功后运行期间保持小库不变，新的内容使用新目录重新准备，不复用旧 ID。

在 `configs/variable_length.local.yaml` **只修改相应字段**（不要用下面片段覆盖整个 YAML）：

```yaml
data:
  database: ../data/real_small_001/index.sqlite3
train:
  device: cuda:0
  ema:
    device: cuda:0
  output: ../runs/real_small_train_001
```

真实小库仍默认小容量 FP32，不自动 CPU 回退。所有输入记录均进入首级；可按资源调整 `compute.stem_point_chunk`，按训练计划调整 updates 与评价频率。CPU 诊断显式指定 CPU/EMA CPU；不要以减少有效点数替代资源调节。

```powershell
& $py diagnose.py learn --config "configs/variable_length.local.yaml" --device cuda:0 --ema-device cuda:0 --output "runs/learn_real_small_001"
```

`learn` 要求独立 S=1–3 快照且固定评价覆盖全部对象（`evaluation.sample_count >= S`）；原 S=1 配置不变。固定集使用原 `evaluate_fixed`，不额外抽样、不丢失败对象；JSON 保留每次完整评价和每个样本的身份、板数、生成状态、C/Q/F、距离。`learning_summary` 的原 `observed_nonempty_eos_updates` 表示至少一个对象获得有效非空 EOS（S=1 语义不变），同时记录 `observed_all_nonempty_eos_updates` 以及 `per_sample` 各对象观察历史与末次结果。前者绝不是所有对象学会的证据。终端显示较少/相同/较多预测板数及未成功评分的数量。只有正常 EOS 且可评价的板数才进入正式 count 比较，空 EOS 属于零板，超时前缀不算多板预测。板数相同也可能存在漏板与重复板同时发生，不能仅凭 count 判定；结合 C（覆盖）/Q（质量）、距离和实际几何查看。matched 厚度 MAE 为更新前 N+1 训练匹配误差，不能代替自主生成的厚度精度。

**真实权重与可视化：** `diagnose learn` 不保存权重，也不作为正式选优。安装真实 TensorBoard 后，使用同一独立配置另起正式训练 run（新初始化，不是诊断续训），再由原正式入口逐对象独立推理和 JSON 评价。下方选择 sample_index=0，其余对象将 `000` 换为 `001`/`002`，使用不同的新输出目录；推理退出 1 时若 `patches.json` 已发布，仍可执行几何评价，但失败前缀不评分。

```powershell
& $py train.py --config "configs/variable_length.local.yaml" --output "runs/real_small_train_001"
& $py evaluate.py --config "configs/variable_length.local.yaml" --checkpoint "runs/real_small_train_001/last.pt" --output "runs/real_small_eval_raw_001"
& $py infer.py --checkpoint "runs/real_small_train_001/last.pt" --input "data/real_small_001/scans/000.txt" --output "runs/real_small_infer_000"
& $py evaluate.py --config "configs/variable_length.local.yaml" --prediction "runs/real_small_infer_000/patches.json" --reference "data/real_small_001/references/000.json" --export-reference --output "runs/real_small_geometry_000"
```

`model.ply`、`midplanes.ply`（配置启用时）、`input_xyz.ply`（配置启用时）与 `reference.ply` 可在支持 PLY 的查看器中同坐标系叠加；`patches.json` 给出各预测板长度/宽度/厚度/姿态，参考 JSON 提供相同语义的参数。 板件中心始终是中面中心，长度、宽度和厚度为完整尺寸，旋转按右手列轴保存；评价参考直径与 PLY 使用共享 FP64 角点几何，面内 D4 等价不要求改变原始 JSON 字段顺序或法向。对少量对象的自主板数、漏板、重复板和厚度逐项查看，不把小库拟合当成工业泛化，不为得到 best 修改正式选优规则。真实数据待验事项见 [正式训练前检查](preflight.md)。

### 8 GiB 显卡的大容量训练配置

[大容量配置](../configs/large-8gb.yaml) 有 161,489,756 个参数，约为基础模型的 4.8 倍。Stem 容量为 1024，Encoder 通道为 224/448/576，Observation Memory、Structure Encoder 和 Decoder 的宽度均为 576。训练使用 BF16、batch=1、梯度累积 2、CUDA EMA 与三处激活检查点。`stem_point_chunk: 8192` 控制工作集，全部原始点都进入首级学习。RTX 4060 Laptop GPU 的合成压力实测见 [验证记录](validation.md)。

在仓库根目录执行下列命令。将本地副本留在 `configs/`，保留 YAML 相对路径的基准，再换成代表性 SQLite 快照（相对 `configs/` 或绝对路径）。

~~~powershell
Copy-Item "configs/large-8gb.yaml" "configs/large-8gb.local.yaml"
# 编辑 data.database 为代表性快照路径，train.output 为新的本地 run 目录
& $py diagnose.py train --config "configs/large-8gb.local.yaml" --updates 2 --skip-generation --output "runs/diag_large_001"
~~~

为评估目标设备容量，分别用实际最大点数、最大参考板数及必要的联合极端对象运行至少两次更新，覆盖 AdamW 状态创建及后续更新。记录 PyTorch 已分配/保留峰值、nvidia-smi 整卡占用、CPU/worker 提交内存及耗时；再用同一配置准备短训并实际覆盖评价及后续更新。配置名不保证 8 GiB 可运行。

大容量配置采用两个阶段。第一阶段 2,000 次更新，前 100 次热身至 1.5e-4，再余弦降至 3.75e-5。第二阶段 4,000 次更新，从 3.75e-5 开始，沿用 AdamW 状态并降至 7.5e-6。梯度裁剪为 1.0，weight decay 为 0.01。Weight EMA 在前 100 次跟随 raw，之后每次更新按 0.997 衰减。每 200 次保存恢复点，每 400 次固定评价最多 16 件，单件生成保护 60 秒。全部更新对应 12,000 次有放回抽样，实际训练预算可按真实短训的耗时和指标设定。

[大容量短训模板](../configs/large-pilot.yaml) 使用同一模型和资源配置，24 次更新、每 12 次 raw 固定评价最多 8 件、45 秒单件生成保护；训练仍维护 EMA。短训与长训是独立新运行，不共享权重或优化器状态。按 [真实数据接入](preflight.md) 创建本地副本，配置实际训练/验证快照并根据实测选择容量和预算。

### 正式容量的资源诊断

先按第 2 节把 `config.yaml` 的 `data.database` 指向真实代表性快照。保持原 Token 容量、按实机调整 stem_point_chunk、正式模型、BF16、batch=1、accum=4、checkpoint（encoder/structure/decoder 均启用）及 EMA 设备，不用小容量 YAML 代替资源验收。

```powershell
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output "runs/diag_default_001"
```

这会使用正式 YAML 的真实模型、数据、batch/accum、AMP、checkpoint 和阶段 LR 预算，只运行所选阶段的一个完整更新（默认阶段 0 的 3000-update LR 预算不变）；不保存正式 last/best。终端直接显示所完成窗口的实际 draw、micro-batch、参考 N 范围/总数、原始点数、首级静态几何及点聚合计时、loss/Plate/EOS、角点绝对误差、厚度相对误差、裁剪前 grad_norm、有梯度/可训练参数张量数、LR、EMA 状态、wall time、各阶段 host scope 时间及可用的 CUDA stream/allocator 峰值。各 scope 有重叠，不能相加；CUDA allocator 指被测设备的 PyTorch 分配器，不是整卡占用。 `performance.json` 中的 `training_rollouts` 记录完成数值检查的真实 ADD 数、N+1 解码步数、guard 块数及最大块步数；`assignment_matrices` 记录完成的求解输入的预测/参考数、代价元素数、主机矩阵字节数、tile 数及最大 tile 对数，二者通过 `draw_ordinal` 关联样本，失败时只保留实际完成的阶段。`train.decode` 包含上述完整展开与数值判定，`match.cost_matrix` 包含各 tile 的传输和有限性检查。矩阵字节数只是逻辑载荷，不含 SciPy 内部状态或主机峰值。CPU 不伪造 CUDA 数字。旧架构正式容量的合成输入历史测量见 [验收记录](validation.md)。真实工业点云的耗时、显存与长 N 资源仍需实测。

如需同时观察训练后 raw 自主生成，用新的输出目录去掉 `--skip-generation`，显式提供运行保护（单位秒，不是生成板数上限）：

```powershell
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --timeout-seconds 120 --output "runs/diag_default_generation_001"
```

`train` 诊断的 raw 生成只测真实终止、尝试步数、接受板数与时间，不做几何评分或正式 best。超时/空 EOS 与正常非空 EOS 应区分；生成失败不抹去已经完成的 update 记录，CLI 保持原失败退出码。代表性长 N、真实数据读入、worker RSS/缓存和固定评价资源仍需目标设备实测，见 [验证状态](validation.md) 与 [训练前检查](preflight.md)。

诊断输出为 `performance.json`，记录实际样本、update、wall_seconds、训练/生成结果及粗粒度 timings。`train`/`infer` 终端额外显示每次实际编码的 raw、aggregated、leaves 以及 Stem、各 Encoder stage、观测细/粗记忆和结构记忆的有效数/容量。JSON 各测量区间的 `geometry_encodings` 按 `encoding_ordinal` 区分真实编码，`draw_ordinal` 关联区间的训练 `samples`（自主生成无 draw 为 null）。阅读以下字段可判断覆盖及工作集：
- `stem_layout`：`valid_raw_points` 是接受的完整原始记录数（保留合法重复），`organized_member_count` 为真实分区成员数，`leaf_count`、`leaf_member_count_range`、`singleton_leaves`、`leaf_radius_range` 描述组织规模；`raw_xyz_bytes` 与 `static_layout_geometry_bytes` 仅为实际逻辑张量载荷，不是 CPU 进程 RSS 或 GPU allocator 峰值。
- `point_aggregation`：`aggregated_records` 从真正完成的逐点特征归约工作块逐块计数，`point_chunk`、`work_blocks`、`largest_work_block` 分别为实际使用的配置块长、块数、最大块行数，不计 backward replay。完成编码时应核对原始记录数、组织成员数与实际参与数是否一致；它们不证明每条记录梯度非零或工业学习成功。若失败，尚未完成的布局/归约字段为 null，已完成层保留，`scope=dual_memory` 时 `complete` 只描述 Stem 至双记忆的实际前向；不包括 Decoder 投影、生成或更新，独立层级编码的 `scope=levels` 仅描述 Stem/Encoder。
- `levels`：Stem 后每个实际 Encoder stage（包括零深度、同容量）报告真实 mask 有效数、容量及通道数；降容量 stage 的 `compression` 给出实际成员归约所用有效源数、聚合源数、目标成员范围/单成员目标数；不以 Token 容量或邻居边数代替有效数。需要定位几何时，在原 train 或 infer 命令加 `--geometry-positions`（仍用新的输出目录）；报告额外保存有效 Token 的槽号、归一化 `xyz`、`source_indices` 和 `input_indices`，更新质心与真实原始锚点身份不同；双记忆的可选位置数组见下。
- `observation_memory`：实际融合银行细/粗两段的来源 stage、槽偏移、容量、通道、有效数、有限 XYZ 边界 `[min_xyz,max_xyz]` 和非有限位置 Token 数。细/粗段 `positions.token_slots` 是整个合并银行的真实槽号。
- `structure_memory`：`states` 首项是实际初始化状态（`layer_index=null`），此后为各完成层更新后的真实参考状态；`output` 是最终实际特征银行，记录有效数、通道和非有限有效特征 Token 数，并用 `reference_state_index` 引用最终位置状态。零层时引用初始化。默认只提供摘要；`--geometry-positions` 还输出双记忆有效槽 XYZ，结构槽为潜在查询身份，不带虚构原始行索引，参考可超出观测范围。非有限记忆坐标分量记 null，无有限位置时边界为 null。没有证据时不把位置聚集判定为塌缩；诊断不改变学习。默认无位置数组，不导出原始全点、学习特征数组和 padding。额外统计/D2H 与可选数组均可能扰动时间。

`train`/`infer` 测量区间的 `neighborhoods` 还记录实际新准备的 GC 尺度；每项包含源/锚点容量、区间内零基 `draw_ordinal`（对应 `samples`，独立推理为 null）及每个 batch 对象的尺度行；`encoding_ordinal` 与 `first_consumer` 关联几何编码内首次准备该尺度的 Stem/Encoder stage（同集合可跨层复用；作用域外为 null）。`candidate_count_histogram` 是半径筛选前真实候选数分布，`retained_count_histogram` 是筛选后分布（JSON 对象键为邻居计数）；结合 `short_candidate_anchors`、`radius_pruned_anchors`、`empty_anchors`、`short_retained_anchors`、零距离边数、样本级 `radius`、`farthest_candidate_distance_range` 与 `nonempty_rms_range` 可区分候选源不足、局部密度差异和半径剪除。无有效范围记 null，不把 padding 或空邻域当作密集区域。诊断仅观察实际计算，不重采样、不调半径、不改变正式学习；缓存复用不重复计数。显式测量中的额外统计和 D2H 可能扰动耗时；普通训练、评价及推理不采集，`diagnose learn` 继续只观察学习和固定评价，不启用这套资源采集。`train.encode`、`train.decode` 分别是实际样本编码和完整 N+1 展开，`match.cost_matrix` 含所有阻塞 D2H 与代价组装；`match.hungarian`、`match.matched_recompute` 分别为匹配与重算。`infer.decode` 是完整 guarded decode，实际步数与已接受 ADD 数见 `generation`。CPU 的 CUDA 时间/显存为 null；CUDA stream elapsed 含可能的 host 空隙，不能作为 kernel 总时长。不要累加重叠父子时间。需要观察真实 SDPA operator 时另起目录加 `--profile-sdpa`，它会扰动时间。

## 4. 正式训练、评价与独立推理

**配置及权重兼容说明：** 当前正式 Stem 已统一接管完整 CPU XYZ；旧 `data.num_points` 及阶段 `data` 覆盖已移除，旧 YAML 必须删除这些字段。旧 `data.sampling` 与空间采样种子也已移除；旧 YAML 应删除整个 `data.sampling`。`compute.stem_point_chunk` 控制首级工作集，不控制原始输入点数；允许阶段覆盖，评价/部署使用基础值。网络 Token 容量与原始点数独立。Encoder 降容量由确定性真实中心空间覆盖（AABB 中点近邻起始、贪心最远点选择）及独立全源归属及局部可学习正权重共同形成完整成员特征和 FP32 位置；保留真实中心身份，原多尺度局部 GC 使用更新位置，通过同一成员投影保证有效源特征有贡献路径。真实身份索引不代表质心坐标；位置及选中边的连续几何梯度进入后续编码和记忆。`compute.knn_query_chunk` 同时控制归属查询块，既不限制成员数也不改变候选范围；实际设备浮点归约及整体性能仍待验。

`memory.fine_source_stage` 和 `memory.coarse_source_stage` 分别指定细/粗记忆的几何与完整成员来源。`fine_tokens`/`coarse_tokens` 为可配置槽容量（不是板件数上限）；有效槽为实际源数与容量的较小者，不复制源行。细粗均复用 Encoder 的确定性真实中心选择；同源同容量的中心身份一致，每个有效源由独立完整成员布局进入 FP32 正学习权重归约，特征与质心保持梯度；同一源级供两银行时仍各自独立。若容量足以容纳配置源，不创建无用评分参数。其他 Encoder 级在细银行非空时也将全部有效源按最近有效细质心分组，各自投影至 `memory.dim`，以独立正学习权重做完整 FP32 归约；单成员单位权重，跨级不强制中心自拥有，不更新细质心。仅没有真实成员的细槽对该级执行有限 K 插值（`interpolation_neighbors`），实际按对象及真实空组槽紧凑查询和读值，不在有成员或无效槽保留 K 索引/权重；空级不参与融合，细源为空时不由其他级创建细槽。真零距离只读取选中零距邻居，短邻域按有效数归一，正距权重保持稳定一阶源/细质心坐标伴随。分块与数值修正不新增参数或改变架构7。全源值路径不等于无损表达或任意损失下每条源都有非零最终梯度。训练、固定评价、独立推理均由同一个 Observation Memory 前向消费此数学。

长、宽、厚预测不再使用 `geometry.size_floor_normalized`；旧 `geometry` 段必须从训练 YAML 删除，不能只将其置零。新训练厚度损失尺度直接使用训练库中位数的有限正 FP32 值，默认厚度初始偏置按其稳定逆 Softplus 计算，显式 `model.prediction_heads.*.init_normalized` 同样支持小于旧下限的合法正尺寸且不改变损失尺度。极小正值的设备次正规数、FP32 代价和伴随存在数值限制；发生非有限或非正实际 ADD 时按既有失败语义处理，不修改或过滤参考几何。

当前模型文件为 schema5、architecture_version=9；6D 旋转使用局部 FP64 正交化修复近共线的舍入误差，输入、输出和其余学习精度不变。同代际旧权重仍可严格加载，但旧补丁的近退化姿态输出不保证逐位复现。`best.pt` 保存最佳评价权重，`last.pt` 保存最近一次完整正式评价的 raw/EMA 部署快照，均不是完整续训文件。独立训练状态 `resume.pt` 使用 `checkpoint_type=resume`、独立 schema2 及 architecture_version=9，完整采集、定期可靠发布及读取已实现；恢复执行已接通。schema2 新增必需有效保存频率，拒绝旧 schema1 训练状态；普通 YAML 可省略该字段并继承默认值。旧 schema2/代表点模型、架构2的仅中心降容量残差模型、架构3的等权成员降容量模型、架构4的网格中心选择模型、架构5的指定记忆源中心特征读取模型、架构6的其他级有限 K 融合模型、架构7的细粗网格种子模型及架构8的加性尺寸下限模型不兼容，须使用原软件或重新训练；不要手工修改 checkpoint 版本号、仅凭相同参数形状加载不相容架构，或将新的评价规则与旧 best 直接混比。


正式 best 采用 `object-half-up-local-fraction-v1` 唯一默认协议：先按对象量化主中面 F 与材料 IoU（`ranking_decimals: 2`，FP64 half-up），再按每块参考板的实际网格命中整数独立量化、对象内等权并精确求有理数和，最后比较实际有效非空完成数与额外重复数的负值。五维按字典序越大越优，完全同键保留原 best；条件距离、板数、匹配和尺寸分层不破同分。材料关闭及全失败无 best 资格。默认 g=16、K_v=2048、d=2；不同来源、规则、阈值、权重类型或算法身份不可混比。固定摘要和 schema5 文件保存 `ranking_protocol` 与 `ranking_components`（材料开启时为两个质量整数和及约分局部有理数的分子/分母），CSV 保留精确整数，TensorBoard 继续记录原始指标。历史文件仍可加载但旧 best 不按新协议混比；重新评价明确记录当前与原文件协议身份。有限积分和桶边界不保证所有近似等价分解同分。 正常 EOS、较高 C/Q/F 或已生成 best.pt 不能证明工业厚度、小板或重复生成质量合格。正式数学及边界见 [模型设计 §7](design.md#7-模型几何评价)。 已联合确定的新评价实施路线见 DESIGN §7.0：默认正式材料 IoU、共面并集计权、严格/主/宽三容差、局部完整性、合法匹配和额外重复、固定失败槽及对象/参考板层面比较粒度。中面已接通 D4 规范唯一银行、三档容差及同侧共面 first-cover：有效面积、三档命中与距离使用相同所有权。共面判定独立于覆盖容差，仅扣除更早共面有限矩形实际覆盖的积分点；不改变原始板件。独立与固定评价行新增 `surface_protocol`、`surface_by_tolerance`（严格/主/宽，含 `ratio,tolerance,C,Q,F`），主档完全等于原 C/Q/F；失败及空预测均三档零分，未知容差为 null。固定摘要中各档只含 `ratio,mean_c,mean_q,mean_f`，每档以全部 K 槽归约。JSONL 和模型文件保留摘要，CSV 与 TensorBoard 另投影 `mean_c_strict`、`mean_q_strict`、`mean_f_strict` 及对应 `_wide` 标量；CSV 同时保存协议标识。三档中的主档进入正式排序；当前中面标识为 `midplane-d4-first-cover-v2`。历史无标识及 `midplane-d4-unique-v1` 摘要保留原算法身份，不可直接与本版混比；原 schema5/架构9 权重仍能加载并重新评分。默认材料路径使用完整实体 D4 规范键（含实际厚度）、每侧精确唯一源、预测优先次序及每实体固定 K_v 的 PCG64 局部采样；完整体积与实际命中比例加权，未用全局拒绝采样或厚度下限。当启用材料时，对象行、固定摘要、模型文件和 CSV 记录 `material_protocol=solid-d4-local-volume-v1`，失败/空预测保留该身份及材料零分，固定 K 槽仍等权。历史无标识材料结果不可与本协议混比，兼容旧权重仍可重新评价。所有随包配置及缺省规则已启用材料。显式 `volume_iou: false` 仅用于辅助报告，不生成新 best，训练固定评价仍可保存 last；独立 checkpoint 评价严格使用文件内保存的规则，旧关闭材料的文件不会自动切换为开启。原始板件级匹配已接入同一评分入口：按完整实体规范键稳定排序、D4 对齐，先最大化满足角点与三轴角度门限的合法配对数，再最小化含厚度误差的 minimax 成本；厚度不作硬门限。`plate_match_protocol=raw-d4-max-cardinality-v1` 标识该诊断。对象行 `plate_match` 包含原始零基行号、选中 D4、未匹配行、匹配率与实际误差；正常空 EOS 的匹配率为0、误差 null，失败行整个匹配诊断为 null。固定摘要的匹配率按已评分及空 EOS 对象等权，误差仅按有配对对象等权，并记录有效对象/配对对象/总配对数。JSONL 和 checkpoint 摘要保留嵌套记录；CSV/TensorBoard 展开 `plate_match_*` 标量（误差 double，null 不写事件）。旧权重可以重新评分，历史无匹配标签的记录不自动升级。匹配与原始板数不加入正式 best 排序，允许主体等价拆合。额外整板重复诊断已接通：按完整 D4 规范键稳定访问全部原预测行，精确键相等直接重复；不同键须在同一 D4 下满足主容差的1/10与短边1%的较小角点限值、1°三轴夹角、1%相对厚度差、双方四角法向投影不超过较薄板完整厚度1%。仅与已接受代表比较，记录最早命中的原始代表，不做传递闭包、不删板、不改积分或监督。`duplicate_protocol=raw-d4-greedy-solid-v1` 标识诊断；对象报告 `duplicate_extra_count`、`duplicate_rate`、`duplicate_pairs`，空 EOS 为0/0/空列表，失败为 null；固定摘要 `valid_duplicate_object_count`、`total_duplicate_extra_count`、`mean_duplicate_rate` 仅使用实际有效对象（含空 EOS），未知失败不冒充零重复。JSONL、CSV、TensorBoard 和模型文件摘要同步保存；历史无标签摘要不升级。逐参考板局部覆盖已接通：参考方向每个规范唯一中面查询完整 g² 网格的实际最近有限矩形距离一次，主容差命中整数 H_j 通过同一精确中面键的逆映射恢复全部原始参考行（含 D4 等价/不同厚度的同中面记录）。并集面积及三档命中/距离仍仅用同一 first-cover 所有权，逐板覆盖不套所有权；`reference_plate_coverage` 按原行发布 `hits,coverage`，`reference_equal_coverage=ΣH_j/(N g²)`。对象内面积中位数分层 `reference_size_groups.small/large` 各含 `count,mean_coverage`，空层均值 null；不新增绝对尺寸门限、匹配约束或 YAML。合法空预测逐板零覆盖，失败主质量零且局部明细/分层 null。固定摘要 `mean_reference_equal_coverage` 按全部 K 槽等权，`valid_reference_coverage_object_count` 记录真实有效对象数；同名 `reference_size_groups` 各含 `valid_object_count,total_plate_count,mean_coverage`，仅对有该层的有效对象等权汇总（含正常空 EOS），不按板数跨对象加权。`reference_coverage_protocol=raw-reference-midpoint-main-v1` 随独立/固定评价、JSONL、CSV 和模型文件记录，TensorBoard 与 CSV 投影 `mean_reference_equal_coverage`、有效对象数及 `reference_small_*`/`reference_large_*` 标量。历史无该标签的同代际权重可重新评价，但摘要不自动升级且不能混比。正式排序采用逐板命中整数和额外重复整数，原始诊断均值与分层不直接进入比较。


**评价与实际观测的区别。** `reference_plate_coverage` 是预测对完整参考板中面网格的覆盖，不是输入 XYZ 的观测率；`volume_iou` 与匹配厚度误差反映给定完整参考下的几何结果，不证明扫描可以唯一恢复真实厚度或隐藏板件。点面邻近/密度即便另行计算也只是观测代理；缺少可靠传感器与遮挡信息时本软件不输出可见性标签、不排除所谓不可见参考板，也不改变 K 槽分母。原始点数、正常 EOS 和选优结果均不能证明完整结构可辨识。

失败对象的 `reference_diameter`、`surface_tolerance` 和各档 `surface_by_tolerance[].tolerance` 保留独立完成的有限正参考尺度（即使后续积分/匹配失败）；未知值或不可表示单档为 null，未完成的直径搜索无近似替代。可恢复非 EOS、扫描读取失败但参考已读及预测转换失败仅计算参考尺度，不计算失败前缀几何。若同时发生参考尺度失败，固定行通过 `reference_scale_error` 附记次级原因，原始错误与终止保留；取消及不安全错误仍中止整体固定评价。失败主质量全部为0，距离与匹配、重复及逐板覆盖明细为 null；正常空 EOS 仍保留合法零匹配/重复/覆盖。独立 JSON 在严格合法输入进入评分后发生错误时尽可能保存零/null 和可靠尺度，并返回失败退出状态；无已完成报告不得视为评分成功。尺度仅为逐对象证据，不加入固定汇总或 best 键。

### 4.1 首次短正式训练

先按第 1–3 节完成依赖、数据路径与真实容量窗口诊断。在工程根目录复制完整正式配置（保留 YAML 相对路径基准），准备独立短预算 run，而不是截断已启动的正式 run：

```powershell
Copy-Item "config.yaml" "config.short.local.yaml"
```

在副本中只编辑需要的字段：`data.database` 指向真实代表性快照；保留选定正式模型的 Token 容量、BF16、batch/accum、EMA、checkpoint、损失和 EOS；在 `train.stages` 中保留第一阶段的全部原设置，将其 `updates` 改为例如 20，并删除第二阶段；将 `train.log_every_updates` 改为 1、`train.eval_every_updates` 改为 10、`train.save_every_updates` 改为 5。短 run 使用新预算的正常 warmup/cosine 调度，不是原 3000-update 调度的前 20 步。根据可用时间，在启动前为此独立 run 明确固定 `evaluation.sample_count`（例如 3 或 8）；实际 K=min(设定值,实际评价库的 S_v)，完整固定集合在本 run 内不变，不跳过失败样本。生产原配置不修改。短预算或较小 K 只用于首次联调，不能作为学习、正式资源或泛化结论。

```powershell
& $py train.py --config "config.short.local.yaml" --output "runs/short_formal_001"
& $py evaluate.py --config "config.short.local.yaml" --checkpoint "runs/short_formal_001/last.pt" --output "runs/short_eval_last_001"
# 若正式训练使用独立验证库，改用该库路径及新输出目录：
# & $py evaluate.py --database "D:/独立验证库/index.sqlite3" --checkpoint "runs/short_formal_001/last.pt" --output "runs/short_eval_validation_001"
& $py infer.py --checkpoint "runs/short_formal_001/last.pt" --input "scan.txt" --timeout-seconds 120 --output "runs/short_infer_last_001"
```

将 `scan.txt` 替换为实际符合 DATA_SPEC 的归一化 XYZ 文件；若 `best.pt` 确实存在，可将上述 checkpoint 换成 best 并使用不同输出目录，不指定 `--weights`。如要观察 last 的 EMA，显式加 `--weights ema`（EMA 必须已启用）；last 默认 raw，即使训练正式评价使用 EMA。权重可以移动、改名，不依赖原训练输出目录；固定评价仍需通过 `--database` 或 `--config` 显式提供数据库，推理只需要模型文件与输入。先核对生成终止和几何 C/Q/F、距离、板数与实际可视化，不把有 best 或正常 EOS 解释为几何已学会。

启动 `ready` 行确认实际初始化完成、设备/AMP、数据库与固定 K；每次 `evaluation_start` 表示真正进入完整固定评价，显示 update、权重种类、K 和单对象生成保护。默认 K=128、每对象生成保护 120 秒，若 K=128 且各对象接近超时，仅生成就可能耗时约 4 小时 16 分钟；读入、几何评分、权重快照与恢复另需时间，这不是总耗时上限。独立短 run 可在启动前合理配置 K/评价频率，禁止运行中缩减固定集或用参考 N 停止生成。完成行和 `evaluations.csv`、JSONL、TensorBoard 的 `evaluation/evaluation_seconds` 记录正式评价事务实际 wall time（含权重快照、生成、评分及恢复，不含 checkpoint 发布）；`improved` 显示是否满足正式选优，实际文件只以 `saved` 发布行为准。取消/中止不会伪造完整评价。独立 checkpoint 的 `metrics.json` 顶层 `evaluation_seconds` 记录已加载权重后数据库建立固定集合、评价及关闭的实际时间；CLI 的 `wall_seconds` 还包含加载和结果发布等步骤。固定评价对象行的 `elapsed_seconds` 是生成实际耗时（未进入生成则 null）；`geometry_seconds` 是实际 CPU 几何处理耗时，正常 EOS 含预测快照提升和评分，可恢复输入/生成失败若已知参考则记录仅参考尺度计算耗时，转换失败后参考专用尝试包含在该次几何处理时间内。未执行几何处理为 null，已执行但失败/取消保留真实已耗时间。独立几何 JSON 的 `geometry_seconds` 从完成输入解析后到评分返回或失败，不含输出发布。上述两类对象耗时不等于整个评价事务时间。推理 CLI 分别显示生成时间与整体 wall time。时间记录不进入质量归约、排名、checkpoint schema 或模型计算。协作式生成保护不能抢占正在执行的 CUDA 算子；CPU 评分亦不受生成时间保护硬性截断。

**评价结果与日志：** 正式固定评价与独立 checkpoint 评价共用实际来源、规则、权重种类和结果状态的发布字段，记录固定对象实际分母、失败数、C/Q/F、材料 IoU、逐板等权覆盖、额外重复数、非空完成数及正式选优资格。合法匹配的精确率、召回率、F1、板件数量和匹配误差沿用同一几何归约；无匹配误差为 null，不能填零。正式评价与独立评价的资格有别，独立重评不更新 best。完成、取消、中止的报告均保留验证身份和权重来源；未完成的固定评价不虚构完整汇总或写入 best。 正式训练的完整评价、独立 checkpoint 重评使用统一的固定评价报告上下文；终端展示实际 K、完成/失败、材料、局部覆盖、重复及匹配诊断、验证角色与权重。 `evaluations.csv` 与 TensorBoard 延用现有输出渠道；无值的匹配误差不作为零值标量记录。 取消或中止保留实际已处理槽及错误，未形成完整固定集合时无完整汇总与正式选优资格。

### 4.2 正式生产 run

数据库配置好后启动正式新 run。若已修改 YAML 的 `train.output`，可省略 `--output`；否则用以下方式显式覆盖：

```powershell
& $py train.py --config "config.yaml" --output "runs/production_001"
```

**新运行命令行覆盖与恢复**

正式 `train.py` 支持以下运行固定选项；`--config` 必须明确提供训练库及阶段预算，其他未显式覆盖的设置继续使用 YAML。

| 参数 | 行为 |
| --- | --- |
| `--config PATH` | 创建新 run；与 `--resume` 互斥 |
| `--output DIR` | 覆盖 `train.output`，必须是新建或空目录 |
| `--validation-database PATH` | 覆盖 `data.validation_database`，必须是实际独立的稳定 SQLite 快照，失败不回退 |
| `--device cpu/cuda:N` | 覆盖模型及固定评价的 `train.device`；`cuda` 等价于 `cuda:0` |
| `--ema-device cpu/cuda:N` | 独立覆盖 `train.ema.device`，仅启用 EMA 时执行；不改变 EMA 启用状态 |
| `--resume PATH` | 只允许原运行的完整 `resume.pt`；禁止所有新 run 覆盖项 |

例如将训练 YAML 中的 `data.database` 配好，显式指定独立验证库与目标设备（替换为实际路径与可见 GPU）：

```powershell
& $py train.py --config "config.local.yaml" --validation-database "D:/工业数据/独立验证库/index.sqlite3" --device cuda:0 --ema-device cuda:0 --output "D:/训练结果/正式运行 001"
```

如需在另一 GPU 上启动新的 run，分别明确指定训练及 EMA 设备；如需训练内评价，在 YAML 设 `data.validation_database: null`，且不传 `--validation-database`。CLI 不自动选择 GPU、不调整 AMP、不启用/关闭 EMA，不因 CUDA 不可用自动改为 CPU。日志及 `resume.pt` 保存实际合并后的完整有效配置，启动 YAML 不被改写。训练库仍负责训练抽样及 h0；评价库只负责固定评价和选优。

发生可恢复中断后（且原目录存在已提交的 `resume.pt`）：

```powershell
& $py train.py --resume "D:/训练结果/正式运行 001/resume.pt"
$LASTEXITCODE
```

从原目录及原保存状态继续，不能借续训切换设备、验证库或输出位置；不要把 `last.pt`/`best.pt` 当作完整恢复文件。查看 `--help` / `--version` 无需加载数值依赖。退出码 0 表示运行正常完成，1 表示执行失败，2 表示参数用法错误，130 表示已处理的 Ctrl+C 取消；失败详见 stderr 和已建立的运行目录中实际日志。若没有成功发布的恢复状态，不能用此命令恢复；正常完成的运行也不会重新启动。

实际训练采用合并后的 device、YAML AMP 和 EMA 策略；正式 `config.yaml` 保持设计默认容量。终端显示初始化完成、实际更新、loss、loss_plate、loss_eos、角点绝对误差、厚度相对误差、grad_norm、有梯度/可训练参数张量数、LR、窗口原始点/参考板总数和单对象最大值、窗口/取微批主机耗时、完整固定评价开始/耗时/选优结果和已提交权重路径。`events.jsonl`、`updates.csv`、`evaluations.csv`、`tensorboard/` 记录实际更新/评价步，last/best 只按原正式评价和发布规则保存。查看曲线：

```powershell
& $py -m tensorboard.main --logdir "runs/production_001/tensorboard"
```

已有真实 `last.pt` 后，以其默认 raw 权重做训练库固定集合评价（CUDA:0）；若训练正式评价使用独立验证库，则应显式提供该库的路径并按需选择 EMA，才能复核相同来源与权重类型：

```powershell
& $py evaluate.py --config "config.yaml" --checkpoint "runs/production_001/last.pt" --output "runs/evaluation_001"
```

正式独立推理（CUDA:0），不需要数据库或参考模型：

```powershell
& $py infer.py --checkpoint "runs/production_001/last.pt" --input "scan.txt" --output "runs/inference_001"
```

两者均可对 last 显式指定 `--weights ema`；best 使用其保存的部署权重，不指定 `--weights`。部署输出及诊断包含文件 schema/架构、原训练位置、原评价协议/来源及 `checkpoint_weights_kind`，与实际 `weights_kind` 分开。独立评价报告另含 `checkpoint_evaluation_source` 和 `checkpoint_evaluation_metrics`（保存时的真实摘要，可能来自另一个 bank），本次 `metrics` 才是重新评分结果。已知旧同代际文件保留历史标签/规则；若原 `ranking_decimals` 超出本版支持的 0–15，仍可加载兼容权重推理，但重评在生成前报错，不自动改变保存规则。旧架构/旧 schema 或缺失必需配置必须使用相应版本或重新训练，不做自动权重迁移。`--eos-threshold` 是可选的本次阈值覆盖（0 到 1 之间，不含端点）；infer 另支持 `--timeout-seconds`。固定评价使用 checkpoint 保存的评价规则和 `--database`（或外部 YAML `data.database`）明确提供的数据库，不由外部 YAML 覆盖推理配置。独立 `metrics.json` 中 `protocol_relation=same_saved_protocol` 表示固定来源、实际权重种类、有效阈值及算法/合同/排序身份与保存协议相同；不同则为 `different_protocol`，`protocol_differences` 明列实际差异（例如 last 默认 raw 而正式评价使用 EMA、明确调整阈值、异库、历史无新标签）。这不代表跨设备逐位复现；实际设备、AMP 和 compute 一并记录。所有独立报告均 `formal_best_eligible=false`；不会修改原 run 的 last/best。轻量学习诊断与单对象几何 JSON 也不参与正式选优。若生产训练另设 `data.validation_database`，此处请用 `--database` 或上文独立评价 YAML 明确指向验证库，而不是直接传入含训练库 `data.database` 的配置。`infer.py` 单件与批量均支持 `--export-midplanes` / `--no-export-midplanes`、`--export-input-xyz` / `--no-export-input-xyz`、`--color-by-patch` / `--no-color-by-patch`；不指定时分别继承 checkpoint 保存的布尔设置，仅影响本次文件导出。Python 接口的同名下划线关键字接受 `True`/`False` 或 `None`（继承）。对大型原始点云可直接加 `--no-export-input-xyz`，仍使用完整观测生成且保留 `patches.json` 和 `model.ply`，不会写入原始点云 PLY 临时文件。

### 4.3 显式选择部署设备

两种 checkpoint 命令支持 `--device cpu` 或 `--device cuda:N`（N 为当前进程可见的非负 GPU 索引；`cuda` 等价于 `cuda:0`）。省略时保持原 `cuda:0`。CPU 为显式诊断用途，使用 checkpoint 内保存的 AMP、模型、全点编码、评价规则和原有生成/导出流程；不降低精度、不自动回退。JSON 对 JSON 的几何评价固定为 CPU float64，不接受 `--device`。

例如在已取得真实 checkpoint、但当前机器没有 CUDA 时，用新的输出目录执行：

```powershell
& $py evaluate.py --config "config.yaml" --checkpoint "runs/production_001/last.pt" --device cpu --output "runs/evaluation_cpu_001"
& $py infer.py --checkpoint "runs/production_001/last.pt" --input "scan.txt" --device cpu --timeout-seconds 120 --output "runs/inference_cpu_001"
```

CPU 可能明显慢于 GPU，运行保护仅记录超时失败，并保留已接受的 ADD 前缀；不会改动 EOS 或生成预算。实际设备写入 `metrics.json` / `run.json`；独立推理还记录本次实际 AMP、compute、完整原始解析点数和生成步数。使用其他可见 GPU 时可显式改为 `--device cuda:1`；设备不存在、CUDA 不可用、索引无法表示或保存的 BF16 配置不受支持时明确报错，不改用另一设备。

若只需要独立性能诊断（只报告，不导出完整推理网格），仍使用：

```powershell
& $py diagnose.py infer --checkpoint "runs/production_001/last.pt" --input "scan.txt" --device cpu --output "runs/diag_deploy_cpu_001"
```

`diagnose.py train/learn` 的 `--device` / `--ema-device` 使用与新 run 相同的有效配置加载及标准设备语法；不改动 YAML、AMP 或 EMA 启用状态。`diagnose.py infer` 使用保存权重及实际生成配置，可显式覆盖 EOS 阈值和生成时间保护。直接脚本执行时，第一次 Ctrl+C 请求在工作边界协作取消（检查点加载或输入读取完成后、以及生成的共享停止保护）；生成已发生时，`performance.json` 保留真实终止、实际解码步和已接受 ADD 数及 EOS 证据。诊断仅记录，不导出失败前缀几何，也不写正式 best/last/resume。报告发布完成后的中断不撤销实际结果；第二次 Ctrl+C 或硬杀不保证完整报告。train/learn 仍保留普通 KeyboardInterrupt，诊断不续训。退出码 0/1/2/130 分别对应完成、运行失败、参数错误及取消；正常空 EOS 不代表非空重建质量。

如只需比较几何 JSON，无需 CUDA、模型、训练数据库，使用实际 CPU 几何评价；包内样例可立即运行：

```powershell
& $py evaluate.py --config "configs/smoke.yaml" --prediction "examples/geometry/predictions/identical.json" --reference "examples/database/references/sample_001.json" --output "runs/geometry_001"
```

这对样例的期望 C/Q/F=1，距离为 0（见 `examples/geometry/cases.json`）；JSON 评价不会读取 YAML 中的训练/数据库字段。可选 `--export-reference` 输出 `reference.ply`。

**结果解释：** 正式推理的 `run.json` 记录实际终止、步数、板数和权重来源；`patches.json`、`model.ply` 是板件几何及实体网格，可选输入/中面 PLY。EOS（包括空 EOS）是正常结束，timeout、取消、数值或资源失败不是 EOS；保留失败已接受 ADD 前缀只供诊断。预测 PLY 的 `comment RGFormer termination ...`、`plate_count` 和 `geometry` 表明同一批已接受板件的真实状态、数量及实体/中面类型；输入点 PLY 没有预测终止状态。`run.json` 记录实际 `export_options` 与 `frame=normalized_input`，并在所有要求文件发布后最后写出；没有 `run.json` 不算本对象交付完成。查看器可能忽略 PLY 注释，应同时核对 JSON 和 CLI 退出状态。极薄板叠加大坐标平移可能使双精度绝对顶点无法分辨两面；以未修改的 JSON 完整尺寸为准，不进行厚度放大。固定/JSON 评价输出 `metrics.json`，评价失败或无定义距离不能解释为真实零误差。CLI 参数错误退出码 2，运行失败 1，取消 130，正常完成 0；评价报告完成也不代表所有样本达到非空 EOS。

### 独立评价 CLI 的直接数据库及结果合同

无需训练 YAML 或原训练目录，直接选择已保存的独立验证库：

```powershell
& $py evaluate.py --checkpoint "runs/production_001/best.pt" --database "D:/独立 验证库/index.sqlite3" --output "runs/validation_recheck_001"
& $py evaluate.py --checkpoint "runs/production_001/last.pt" --database "D:/独立 验证库/index.sqlite3" --weights ema --device cuda:0 --output "runs/validation_ema_001"
```

`--database` 与 `--config` 互斥；JSON 模式必须 `--config`、`--prediction`、`--reference`，拒绝数据库、权重、设备和阈值选项。CLI 路径按工作目录解析，YAML 内路径按配置目录解析。checkpoint 模式使用保存的抽样、积分、容差、loader、时间保护及模型数值规则；只允许原有实际权重、EOS 阈值和执行设备选择。独立 JSON 不读取模型或数据库，直接对实际 FP64 原始几何使用同一评价数学。

| 字段 | checkpoint | geometry |
| --- | --- | --- |
| `evaluation_mode` | `checkpoint` | `geometry` |
| `evaluation_protocol` | `fixed-k-failure-zero-v1` | `geometry-pair-v1` |
| `protocol_relation` | `same_saved_protocol` / `different_protocol` | `not_applicable` |
| `status` | `completed` / `aborted` / `cancelled` | 同左 |
| 实际指标 | `metrics` 固定摘要、`samples` 对象行 | 原顶层 C/Q/F、距离、材料、匹配、重复和局部覆盖 |
| `formal_best_eligible` | false | false |

两类报告同时记录实际 `geometry_protocols`、`evaluation_rules`、`device`、`protocol_differences` 和评价事务耗时 `evaluation_seconds`（不含权重加载或几何输入解析和最终 JSON 写出）；几何单对还记录 `geometry_seconds`，`ranking_protocol=null`，不产生固定 K 摘要或复制逐板大数组。独立 geometry 的终端显示实际终止/评分状态、板数、C/Q/F、IoU、局部覆盖、重复及距离；无定义值显示 null。`completed` 表示报告事务完成，不表示所有对象正常 EOS 或高质量。例如已保存 timeout 的预测正常完成失败记分，返回0且 `geometry_status=generation_failed`；实际评分资源/数值错误返回1并尽可能保留零/null和可靠参考尺度。

直接执行脚本的首次 Ctrl+C 与推理共用协作信号策略，传给真实固定生成及几何积分；取消后固定报告保留已记录对象、`metrics=null`，单对报告保留实际终止与已计算参考尺度、`status=cancelled`，退出130。尚未建立合法固定来源/读取合法输入时不生成虚构报告；提交开始后首个协作请求不拆分发布，第二次 Ctrl+C 可立即中断。可选 reference PLY 写出或 metrics.json 发布失败返回1，不宣称成功交付；已有结果不覆盖。原始权重及训练 best 从不由独立评价改写。

### 4.4 单 checkpoint 批量独立推理

当同一部署权重需要处理多个归一化 XYZ 扫描时，把待推理的 TXT 文件放在一个目录，使用 `--input-dir`（与 `--input` 互斥）。不需要数据库、参考 JSON 或训练 YAML；默认 CUDA:0，也可显式指定 `--device cpu` 或 `--device cuda:N`。

```powershell
& $py infer.py --checkpoint "runs/production_001/last.pt" --input-dir "data/normalized scans" --output "runs/batch inference 001" --device cuda:0 --timeout-seconds 120
```

- 一次加载同一 checkpoint、选择同一 raw/EMA 或 best 权重，按文件名稳定排序依次处理直接子文件（`.txt` 后缀不区分大小写，不递归）；每个对象仍独立读取完整 XYZ、编码、初始化增量状态、执行原自主 ADD/EOS，且各自使用完整的运行时间保护。不是并行 batch tensor，也不是一次编码多个对象；不改变模型数学、生成终止或后续 Token 锚点规则。
- 批量输出根必须不存在或真正为空。每个尝试的对象使用固定编号目录 `000001/`、`000002/` 等，避免不同名称、大小写或 Windows 路径产生的命名冲突；完成的对象保留原 `run.json`、`patches.json`、`model.ply` 和配置启用的 `midplanes.ply`、`input_xyz.ply`。编号与源文件的映射见根目录 `batch.json`，不会覆盖已有批次或单对象结果。读取坏文件时不伪造几何结果。
- `batch.json` 是批次完成或可记录中止后的清单，记录 checkpoint/权重/设备/AMP/compute/阈值、每个源文件的状态、相对输出路径、实际生成终止、已取得的完整原始解析点数、板数、步数、生成耗时、失败阶段和错误。未取得的计数和证据为 null。`eos_count` 包括空 EOS，`nonempty_eos_count` 另行记录非空正常 EOS；两者均不表示几何已学会。`input_error` 和可恢复的生成失败后继续下一对象，不安全执行错误、导出失败或取消停止批次；未尝试对象明列为 `not_attempted`，其目录不创建。已成功发布的单对象结果不回滚。若生成后发生文件发布错误，清单仍保留本次生成的 `termination`、`plate_count` 及 EOS 证据，但该对象 `status` 为 aborted/cancelled、`run_json` 为 null、`failure_phase=publication`，原生成错误类型、消息、附注及失败阶段另存 `generation_error`，不计入 `eos_count`。运行会话恢复失败的原始诊断也保留，不把已读到 EOS 的恢复失败当成功。批次根清单记录实际统一 `export_options` 和坐标系。
- 正常处理全部扫描且每个对象正常 EOS 时退出 0；存在任一输入/生成失败或中止退出 1；取消退出 130；参数错误退出 2。`status=completed` 只表示走完清单，不能单独作为全批成功依据。加载/目录等前置失败或无法写出最终清单时命令明确失败；进程被强制终止不保证存在 `batch.json`，已提交的单对象 `run.json` 仍是其完成边界。

**取消与时间保护：** 从终端直接执行 `infer.py` 时，第一次 Ctrl+C 提出协作取消请求，生成在已完成的工作边界检查，避免在 ADD 提交或正式输出中途异步破坏状态；第二次 Ctrl+C 抛出 KeyboardInterrupt，可中断当前操作，此时不保证完整结果或清单。协作请求不抢占 CUDA 算子，也不立即中断模型加载、TXT 解析或导出；已有单件 `run.json` 不被重写。单件已完成 EOS 并完整发布时按真实成功返回；批次在最后对象发布后、最终清单决定前仍观察取消。取消期间可能仍需等待正在执行的工作与已接受前缀的输出，不能将其解释为新的板数上限。直接 Python 调用可传入 `cancelled` 回调，不接管调用方的信号处理。

`--weights`、`--eos-threshold`、`--timeout-seconds` 继承单对象含义。逐对象执行意味着只保留一个已加载模型和当前扫描/当前生成状态；不是同时持有所有扫描和几何。吞吐和目标 GPU 的实际显存与吞吐需实测，不承诺固定加速比例。

## 5. 核心功能回归与最终训练就绪

安装依赖后，从工程根目录执行唯一默认核心测试入口：

```powershell
& $py -m unittest -q test_core
```

该入口实际加载 `tests/` 中的现行核心模块，覆盖 DESIGN §11.1 的几何、监督、网络、训练、独立推理和评价输出。缺 CUDA/BF16 或可选读回依赖的对应测试明确跳过；普通功能失败不隐藏。可按实际受影响模块定位失败，目标平台统一复验时记录真实通过、失败及跳过；不要求 Git 历史或其他测试平台。

真实数据待验见 [正式训练前检查](preflight.md)，本机验收见 [验收记录](validation.md)。小容量人工训练、真实工业学习和正式容量资源是不同验收层次，不能以测试通过或单次 update 声称收敛。正式 last 是部署权重而非断点续训文件；新 run 自动保存独立 resume；可用 `train.py --resume` 恢复完整状态，不能用 `last.pt` 自动续训。

## 6. 常见启动问题与工程记录

- **缺依赖：** 以实际报错模块为准，在运行脚本的同一虚拟环境安装 README 指定的 wheel/requirements。`--help` 和 `--version` 不要求数值依赖已安装。
- **CUDA 不可用、设备索引或 BF16：** 检查第 1 节的实际输出及配置的 train.device/EMA device；infer/checkpoint evaluate 默认 cuda:0，显式 CPU 完整部署请使用 §4.3 的 `--device cpu`，性能测量可使用 diagnose。没有隐藏回退。
- **缺文件/数据库打不开：** 核对错误给出的路径与第 2 节相对路径规则、文件权限及 SQLite 快照配对，不要建立空数据库替代真实快照。
- **输出目录冲突：** 使用新的输出目录，不删除原有权重、报告或占用标记。

各入口参数：`train.py --help`、`evaluate.py --help`、`infer.py --help`、`diagnose.py --help`（以及 `diagnose.py train/learn/infer --help`）、`prepare_small_database.py --help`。

### 公开 Python 接口

除五个 CLI 外，调用方可从实际职责模块导入下列接口。表中的路径参数使用 `pathlib.Path`；相对路径及输出约束与相应入口一致。列出的是主要参数，其他可选参数见函数签名和本指南各节。

| 接口（`rgformer` 包内） | 主要参数与职责 |
| --- | --- |
| `training.run_training` | `config=Path(...)`；可选 `output`、`validation_database`、`device`、`ema_device`；创建新 run |
| `training.resume_training` | `resume=Path(...)`；仅继续原目录完整恢复状态 |
| `checkpoint.load_checkpoint_model` | `path`；可选 `weights`、`device`；严格部署读取，不接受 resume |
| `inference.run_inference` | `checkpoint`、`input_path`、`output`；可选权重、设备、EOS、超时、取消与导出 |
| `inference.run_batch_inference` | `checkpoint`、`input_dir`、`output`；同上，目录直接 TXT 逐对象处理 |
| `evaluation.run_checkpoint_evaluation` | `checkpoint`、`output`，`database` 或 `config` 二选一；可选 `weights`、`eos_threshold`、`device`、`cancelled` |
| `metrics.run_json_evaluation` | `config`、`prediction`、`reference`、`output`；可选 `export_reference`、`cancelled`，固定 CPU 几何数学 |
| `small_database.prepare_small_database` | `output`、`pairs`（1–3 个样本 ID/TXT/参考 JSON 三元组）；建立新的独立索引 |
| `model.RGFormer` | `encode(xyz)`、`init_decode_state(memory)`、`decode_step(memory, state, prev_plate=None)`；模型前向接口，不是正式训练或输出发布包装 |

直接 Python 调用生成与评价时可通过 `cancelled` 回调传入调用方的协作取消请求；终端信号处理属于 CLI。低层调用不应跨序列或权重复用增量缓存，不绕过正式保存、模型精度和设备约定。

正式数学与文件合同见 [模型设计](design.md) 和 [数据规范](data-spec.md)。
