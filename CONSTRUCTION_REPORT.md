# RGFormer 施工记录

## R79 / EC-429 · 短正式训练与部署可用性

- 输入：`EC-428 / v4.1.428`，Git `38a487408885e0d1e208f61cb54c72a6f5c620ee`。
- 输出：`EC-429 / v4.1.429`；唯一范围 R79，未提前施工 R80。
- 正式 `config.yaml`、两个规范、模型容量、AMP/FP32 几何边界、N+1 全历史梯度、D4/Hungarian、AdamW/Weight EMA、EOS/失败分母、评价排序和 checkpoint schema-2 均保持不变。

### 本轮实际功能

1. `rgformer/checkpoint.py` 在完整固定评价前发布 `evaluation_start`，包含真实 update、选定权重、固定 K 及单对象生成保护；完成或中止事件记录实际 `evaluation_seconds`，使用单调 wall clock，包含正式权重快照、生成、CPU 几何评分及恢复，不含后续 checkpoint 发布。原完整评价/取消/恢复、实际改进判定和原子发布不变；耗时和开始事件不是评分或权重元数据。
2. `rgformer/run_logging.py` 在正式 `run_start` 后报告实际初始化成功、设备/AMP、数据库及 K；评价开始可见，完成报告实际耗时、C/Q/F、正常非空 EOS、失败和 improved；既有 CSV、JSONL、TensorBoard 投影记录 `evaluation_seconds`。仍以实际 `checkpoint_saved` 为发布事实；不增加训练/生成热路径同步、不逐解码记录、不修改计分。
3. `rgformer/training.py` 对独立 checkpoint 评价在 metrics.json 增加实际 `evaluation_seconds`（加载权重后，含建立固定集合、评价和数据库关闭；不含结果发布）；取消/中止不伪造完整结果。`evaluate.py` 与 `infer.py` 明确显示运行入口，成功结果显示整体 wall time，推理还显示生成时间；正式 CUDA:0 与 CPU JSON 评价设备边界及退出码保持不变。
4. README §4.1 提供短正式 run 的独立配置操作、真实 last/best 部署、固定 K 和耗时说明；不引入第二份漂移的默认模型配置。示例短预算与 K 是独立联调设置，不修改原默认生产配置，不将缩短预算误作原 LR 前缀或学习验收。

### 环境与实际执行边界

Linux、Python 3.13.5、Torch 2.10.0+cpu，CPU FP32（1 Torch 计算线程）；无目标 Windows/CUDA、真实工业配对、TensorBoard、plyfile。Python 启动附带工具环境 artifact_tool warmup 告警，并非 RGFormer 依赖错误。
- 实际正式 `train.py --config <short.yaml> --output <new_dir>` 退出 1，ModuleNotFoundError: tensorboard，真实 run_failed、global_update=0；未替换依赖、未伪造 TensorBoard event，也未宣称正式 CLI 训练成功。
- 将实际训练核心直接通过生产 TrainingEngine、CheckpointWriter 调用，使用独立外部临时脚本只记录真实 callback JSONL 及现有终端摘要；不替换网络、优化器、评价、checkpoint 或 EOS，未使用测试替身伪造任何训练指标。该运行证明生产后端实际闭环，不等于正式日志依赖与 CLI 已通过。
- 实际 `evaluate.py --checkpoint` 和 `infer.py` 使用真实发布的 last，均退出 1，明确报告 cuda:0 requires CUDA: this PyTorch build has no CUDA support。没有静默 CPU 回退。显式 CPU 生产接口可完成独立评价和生成/导出。
- 真实 CPU `evaluate.py --prediction ... --reference ... --export-reference` 退出 0（本次实际 CLI wall 1.373 秒）；第三方 PLY 读回仍未实测。

### 真实人工三对象短正式后端

使用 `configs/variable_length.yaml` 的完整独立副本；数据库设为原包内 `examples/variable_length/index.sqlite3` 绝对路径，train/EMA device 明确 CPU，单阶段 120 updates、eval_every_updates=40、log_every_updates=10、独立输出目录；其余原配置保持（seed=42、batch=1/accum=1、FP32、64 采样槽、原模型/EMA、原 LR=0.001 和原 EOS threshold=0.5、每对象生成保护 10 秒、完整 K=3 raw 评价）。这是新的 120-update 调度预算，不是 360-update 学习 run 的截断前缀；不改原 `configs/variable_length.yaml`。

实际完成 120 个 optimizer update、120 micro-batch、120 draw、120 样本反向；训练核心及三个完整正式评价/发布的整体 wall=29.713250 秒（不含 Python 启动和后续独立部署）。更新过程的真实代表记录：

| update | loss | Plate | EOS | grad_norm（裁剪前） | base LR |
|---:|---:|---:|---:|---:|---:|
| 40 | 0.265896 | 0.224120 | 0.417762 | 4.20258 | 0.000816506 |
| 80 | 0.625985 | 0.576642 | 0.493426 | 2.35989 | 0.000346810 |
| 120 | 0.344142 | 0.313687 | 0.304544 | 5.13376 | 0.000100000 |

| update | 固定 K / 非空 EOS / 失败 | mean C | mean Q | mean F | mean normalized distance | evaluation_seconds | improved |
|---:|---|---:|---:|---:|---:|---:|---|
| 40 | 3 / 3 / 0 | 0 | 0 | 0 | 0.141495954 | 0.246975 | true |
| 80 | 3 / 3 / 0 | 0.003205128 | 0 | 0 | 0.129070759 | 0.247080 | true |
| 120 | 3 / 3 / 0 | 0 | 0.005208333 | 0 | 0.154523927 | 0.241920 | false |

三个边界均实际评分 3 个固定对象，没有失败前缀或空 EOS；sample_004、sample_002、sample_005 的预测 N 均为 1，参考 N 为 1/2/2。完整集合 mean F=0、两个对象少板：短预算不足以学好几何。正式 ranking 在相同 F 下允许距离改进，因此 40 和 80 两次真实发布 best，120 未改进；没有降低评价门槛、修改规则或制造 best。实际最后 last@120，best@80。R77 已在同人工三对象的独立 360-update 诊断观察到学习改善，不能据短 run 的 F=0 推断网络完全不能学习，也不能把该诊断等同真实工业学习。

### 实际独立部署

两份实际保存的权重移至另一目录并改名，使用现有 checkpoint loader 严格加载，实际 CPU 独立固定评价同一数据库，使用保存规则和原固定索引；实际推理仅传 checkpoint、原人工 sample_004 TXT、新输出目录及显式 CPU。未在生成时提供参考几何或数据库。

| 权重 | 实际加载 update / kind | 独立 K / F | 独立 evaluation_seconds | 实际自主生成 | 生成秒 |
|---|---|---|---:|---|---:|
| last | 120 / raw | 3 / 0 | 0.211948 | eos / 1 板 | 0.062672 |
| best | 80 / raw | 3 / 0 | 0.193263 | eos / 1 板 | 0.054677 |

两份均真实发布 `patches.json`、`run.json`、`model.ply`、`midplanes.ply`、`input_xyz.ply`。last 的输出另通过 CPU JSON 评价 CLI 比对原 sample_004 参考，正常 scored，C/Q/F=0，normalized distance=0.151557976，真实导出 reference.ply；预测板数正确不代表几何正确。本轮 CPU 微小人工评价耗时不代表工业评价速度。

### 必要回归与剩余边界

针对变更的现有四项回归实际退出 0（4 tests in 6.686s）：正式日志标量投影/评价时间、不同 update 日志频率的评价边界、全部失败及取消保留既有权重、独立固定评价保存规则和数据库身份。其中日志测试使用既有测试记录器，仅验证投影契约，未冒充真实 TensorBoard。未重跑全套核心测试；最终统一清单明确保留目标设备/依赖/真实数据及长 N 等待验项。此前 R76/R77/R78 的真实 CPU 学习/资源证据保留在 Git，本轮未重复其长训练或默认容量测量。

本轮没有发现需要改动模型数学或正式评价规则的核心软件缺陷。实际正式 GPU CLI、真实 TensorBoard、第三方 PLY 读回与真实工业短训尚未通过环境实测。统一见 `DEFERRED_VALIDATION.md`；用户无需现在逐项验证。运行临时脚本、模型权重、输出目录、缓存不进入完整源码包。

下一轮：**R80 / EC-430 / v4.1.430**（最终训练就绪版交付）。按原计划收口，不自动开启新轮次。
