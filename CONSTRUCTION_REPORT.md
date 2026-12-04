# RGFormer 施工记录

## R77 / EC-427 · 少量配对对象变长训练入口与真实人工联调

- 输入：`EC-426 / v4.1.426`，Git `6324376ef8bdd12d75623011b9fbda214e4ec036`。
- 输出：`EC-427 / v4.1.427`。
- 唯一范围 R77；不提前施工 R78–R80。当前没有用户工业真实配对及目标 Windows/CUDA，因此不宣称工业小库拟合或默认容量资源通过。
- 保留正式模型/容量、N+1 自身预测的完整历史梯度、D4/Hungarian、原生 AdamW/Weight EMA、LR 调度公式、正式数据/权重/评价/输出契约及 EOS 阈值/失败语义。不使用 teacher forcing、参考 N 终止、额外 loss 或更改正式选优。

### 本轮生产使用功能

1. 新增根目录 `prepare_small_database.py` 与 `rgformer/small_database.py`。显式接收 1–3 条 `--pair ID SCAN REFERENCE`，新建独立快照，按连续索引安全命名并逐文件原样复制，ID 不作文件名。使用现有生产 TXT/JSON 解析与训练 FP32 转换，按所有参考板等权统计原始归一化 FP64 厚度中位数。写入 DATA_SPEC schema-1 SQLite、连续 sample_index 与新唯一 database_id。已有目标目录不覆盖，失败仅清理本次新建目录，不修改源库。配对正确性及归一化坐标一致性仍由数据方负责，不自动推断配对或进行重新归一化。
2. 新增 `configs/variable_length.yaml` 和 `examples/variable_length/index.sqlite3`：独立小容量诊断，复用原 `sample_004`、`sample_002`、`sample_005` 文件，真实参考 N=1/2/2，全部参考板厚度中位数 0.025，原始点数 100/8/3，64 个采样槽。原五样本人工库及原 S=1 配置不变。最终诊断预算为 360 更新，每 120 次及阶段末 raw 固定评价；这是独立配置选择，非生产模型变更。
3. `diagnose learn` 由只接受 S=1 扩展到 1–3 配对对象，要求既有固定集合实际 K=S，不改变随机训练抽样、生产 evaluator 或正式选优。初始及计划评价保留全部固定对象结果；失败前缀不评分，不丢对象。终端显示完整集合、逐对象 ID/板数/终止/C/Q/F/距离、最近一次真实训练指标。`learning_summary` 保留 S=1 兼容键，新增所有对象有效非空 EOS 的观察更新及各对象独立历史/末次结果；不能把存在一个有效对象或全部 EOS 当成所有对象几何收敛。
4. README 第 3 节给出真实数据从准备快照、复制独立 YAML、CPU/CUDA 显式运行，到原 `train.py`、`evaluate.py`、`infer.py` 的正式权重与真实 PLY/JSON 可视化命令。`diagnose learn` 仍不发布权重或正式 best；真实训练另起新 run。没有修改正式训练、推理、评分入口，因为没有观察到需改动其生产契约的普通接口缺陷。
5. 现有核心数据模块增加一个普通小库功能回归：原样复制、全板中位数、生产 SnapshotIndex 读取以及不覆盖已有快照（本次实际通过）。不新增独立工程性验收体系，不重跑全套核心测试。

### 实际环境与数据准备

Linux、Python 3.13.5、Torch 2.10.0+cpu、NumPy 2.3.5、SciPy 1.17.0，单 Torch CPU 线程，CPU FP32，无 CUDA。缺 TensorBoard/plyfile，本次独立诊断不需要两项依赖。环境的 Python 启动附带 artifact_tool spreadsheet warmup 告警，不是 RGFormer 依赖错误；实际小库命令和两次诊断的结果分别记录，不以告警冒充失败或通过。

本次使用新入口实际从原三条人工配对创建独立快照（工程外 `ec427_runtime/small_snapshot/`），退出 0，S=3、h0=0.025，索引 0/1/2 对应 sample_004/002/005，原始点数 100/8/3，参考板数 1/2/2；数据未合成、未改写。另在完整包内交付引用原数据的独立示范 SQLite，不重复存放几何数据。

固定训练诊断使用 995171 个参数元素，batch=1、accum=1、seed=42、FP32、原小容量 R76 网络、AdamW lr=0.001、5% warmup、cosine、min_lr_ratio=0.1、grad_clip=1.0、EMA decay=0.999、原 EOS threshold=0.5 与 10 秒每对象 guard。没有修改原 R76 配置。以下均是真实运行，不使用替身模型或假结果。

### 初次 120-update 实际联调（较短预算，不是最终配置）

使用新建的小库及独立 120-update / 每 40 更新观察配置，实际退出 0：120 update、120 micro-batch、120 draw、120 sample backward、120 次 EMA 更新。运行在本轮代码完成但版本字符串递增前启动，JSON environment.rgformer 为 4.1.426；源功能为本轮新增小库及多对象诊断，不能将该 metadata 误读为原 EC-426 已支持多对象。

| update | loss | Plate | EOS | matched thickness MAE | grad_norm | base LR |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.473243177 | 0.360532641 | 1.12710547 | 0.00750200031 | 0.51392138 | 0.000166666667 |
| 40 | 0.265895784 | 0.224119604 | 0.417761743 | 0.00045170635 | 4.20257711 | 0.000816505864 |
| 80 | 0.625984669 | 0.576642096 | 0.493426025 | 0.00994817913 | 2.35988879 | 0.000346809989 |
| 120 | 0.344141901 | 0.313687503 | 0.304543883 | 1.74343586e-05 | 5.13376284 | 0.0001 |

| update 区间 | mean Plate | mean EOS | mean matched thickness MAE | grad_norm 范围 |
|---|---:|---:|---:|---|
| 1–40 | 0.418501369 | 0.899884121 | 0.00585141812 | 0.24267152–4.26494932 |
| 41–80 | 0.377024299 | 0.437402887 | 0.00559982001 | 1.08723426–4.34563494 |
| 81–120 | 0.398836111 | 0.422325105 | 0.00653090974 | 1.80085409–5.50560045 |

| update | 样本 | 终止 / 几何状态 | 预测板数/参考 N | C/Q/F | normalized distance |
|---:|---|---|---|---|---:|
| 0 | sample_004 | timeout / generation_failed | 1676（失败前缀）/1 | 0/0/0 | null |
| 0 | sample_002 | timeout / generation_failed | 1754（失败前缀）/2 | 0/0/0 | null |
| 0 | sample_005 | timeout / generation_failed | 1718（失败前缀）/2 | 0/0/0 | null |
| 40 | sample_004 | eos / scored | 1/1 | 0/0/0 | 0.10971747 |
| 40 | sample_002 | eos / scored | 1/2 | 0/0/0 | 0.11735604 |
| 40 | sample_005 | eos / scored | 1/2 | 0/0/0 | 0.19741435 |
| 80 | sample_004 | eos / scored | 1/1 | 0/0/0 | 0.089231189 |
| 80 | sample_002 | eos / scored | 1/2 | 0.0096154/0/0 | 0.11456772 |
| 80 | sample_005 | eos / scored | 1/2 | 0/0/0 | 0.18341337 |
| 120 | sample_004 | eos / scored | 1/1 | 0/0/0 | 0.15155799 |
| 120 | sample_002 | eos / scored | 1/2 | 0/0.015625/0 | 0.086740758 |
| 120 | sample_005 | eos / scored | 1/2 | 0/0/0 | 0.22527305 |

第 40/80/120 次观察全部 3 对象获得正常非空 EOS；初始全部 timeout。三个对象的末次板数均为 1，因此两个双板对象存在少板；F=0，归一化距离没有稳定改善。区间 EOS loss 降低，但 Plate 与厚度未持续改善，属于实际欠拟合。真实变长训练/生成/评分链路已通，不能将执行成功当学习成功。没有据此改变生产数学。延长独立诊断更新预算至 360，验证更长普通训练是否改善。

### 最终配置的真实变长更新前缀

使用已交付 `configs/variable_length.yaml`，执行：

```text
python diagnose.py train --config configs/variable_length.yaml --device cpu --ema-device cpu --updates 6 --skip-generation --output <new_output>
```

真实完成 6 个更新、6 个 micro-batch、6 个 draw、6 个 sample backward 和 6 次 EMA 更新。既有 measurement 记录的实际 draw 顺序为 `sample_005 (N=2), sample_004 (N=1), sample_002 (N=2), sample_004 (N=1), sample_002 (N=2), sample_002 (N=2)`，直接证明原 N+1 后端在不同参考 N 上执行真实前后向与更新；这不是推测的抽样顺序，也不是独立假模型。该前缀保留 360-update 原 LR 预算，不是另一个 6-update 训练配置。不以短前缀测量作 GPU 性能结论。

### 最终交付配置的 360-update 真实变长学习

命令：

```text
python diagnose.py learn --config configs/variable_length.yaml --device cpu --ema-device cpu --output <new_output>
```

真实退出 0，环境版本 4.1.427，360 update、360 micro-batch、360 draw、360 sample backward、360 次 EMA 更新。使用包内原人工三对象独立索引；配置内原 EOS threshold=0.5、10 秒每对象 guard 与正式训练后端保持不变。

| update | loss | Plate | EOS | matched thickness MAE | grad_norm | base LR |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.473243177 | 0.360532641 | 1.12710547 | 0.00750200031 | 0.51392138 | 5.55555556e-05 |
| 120 | 0.0802460164 | 0.0603870265 | 0.198589921 | 0.000198939815 | 2.53454542 | 0.000816505864 |
| 240 | 0.0704945624 | 0.0321969427 | 0.382976204 | 0.00378664164 | 5.05819893 | 0.000346809989 |
| 360 | 0.0371856466 | 0.015489378 | 0.216962695 | 0.00172689138 | 0.591750622 | 0.0001 |

| update 区间 | mean Plate | mean EOS | mean matched thickness MAE | grad_norm 范围 |
|---|---:|---:|---:|---|
| 1–120 | 0.350391119 | 0.61536255 | 0.00600875409 | 0.242566034–5.09724283 |
| 121–240 | 0.170163848 | 0.275585504 | 0.00444504217 | 0.811762452–5.91873693 |
| 241–360 | 0.0308763389 | 0.142383147 | 0.00145737907 | 0.591750622–6.64574862 |

| update | 样本 | 终止 / 几何状态 | 预测板数/参考 N | C/Q/F | normalized distance |
|---:|---|---|---|---|---:|
| 0 | sample_004 | timeout / generation_failed | 1647（失败前缀）/1 | 0/0/0 | null |
| 0 | sample_002 | timeout / generation_failed | 1447（失败前缀）/2 | 0/0/0 | null |
| 0 | sample_005 | timeout / generation_failed | 1053（失败前缀）/2 | 0/0/0 | null |
| 120 | sample_004 | eos / scored | 1/1 | 0.875/1/0.93333 | 0.005568675 |
| 120 | sample_002 | eos / scored | 1/2 | 0.038462/0/0 | 0.1565426 |
| 120 | sample_005 | eos / scored | 1/2 | 0.61538/0.625/0.62016 | 0.12959315 |
| 240 | sample_004 | eos / scored | 1/1 | 1/1/1 | 0.0046242725 |
| 240 | sample_002 | eos / scored | 2/2 | 0.76923/0.5142/0.61638 | 0.021181705 |
| 240 | sample_005 | eos / scored | 1/2 | 0.41346/0.84375/0.55497 | 0.12568497 |
| 360 | sample_004 | eos / scored | 1/1 | 1/1/1 | 0.00036183774 |
| 360 | sample_002 | eos / scored | 2/2 | 1/1/1 | 0.0017827444 |
| 360 | sample_005 | eos / scored | 2/2 | 0.92308/1/0.96 | 0.0018927746 |

第 120 次观察全部正常非空 EOS，但两个双板对象仍少板；第 240 次有一个双板对象获得正确板数；第 360 次三个对象均正常非空 EOS、独立几何评分完成、预测板数等于参考 N（1/2/2），固定集 mean C=0.97435897、Q=1.00000000、F=0.98666667，mean normalized distance=0.00134578558。三段真实更新的 mean Plate、EOS 与 matched 厚度 MAE 总体下降；终末对象 sample_005 的 C 仍低于 1，不能宣称几何完全一致。这里的 matched thickness MAE 是训练自身预测 N+1 的 Hungarian 对应监督指标，不是自主推理厚度准确性的独立验证。

与 120-update 的新初始化短 run 对照，本轮独立预算增加并保持 cosine/warmup 比例，实际几何与板数均改善；因此保留 360-update 诊断配置作为可复现的人工变长入口。不修改正式默认配置或模型，不将人工样本拟合解释为工业泛化或真实数据库可收敛。

### 环境限制与下一轮

- 缺目标 Windows/CUDA、TensorBoard、plyfile 与用户真实工业配对。本轮无实际正式训练日志/权重、第三方 PLY 读回、真实自主厚度或工业可视化证据；README 提供原正式 train/evaluate/infer 的完整操作路径，活动待验统一登记于 `DEFERRED_VALIDATION.md`。
- 当前未发现必须修改正式训练、生成和评价数学的普通功能缺陷。人工三对象代码路径已实际运行；真实复杂对象学习仍需依据实际数据，不提前作结论。
- 下一轮 R78 / EC-428 / v4.1.428：正式默认容量资源与热路径收尾，只处理实测确认的缺陷，不提前施工 R79–R80。
- 本轮运行临时目录与权重不进入源码包。历史 R76 及以前证据保留在 Git 中，当前文档仅记录本轮必要实测结果。
