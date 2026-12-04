# RGFormer 施工记录

## R75 / EC-425 · 正式小容量整网闭环

- 输入：`EC-424 / v4.1.424`，Git `823d1a6fc64169ceafbf5e2916cbce58dc048277`。
- 输出：`EC-425 / v4.1.425`。
- 范围：按唯一 80 轮施工计划 R75；不提前施工 R76。沿用原 `configs/smoke.yaml`、原五样本库及真实生产后端。
- 正式模型、默认容量、数据/评价/权重/输出契约、完整 N+1 自回归历史梯度、D4/Hungarian、原生 AdamW/Weight EMA、EOS 阈值与选优逻辑不变；无实际生产功能缺陷时不做无关算法改造。

### 实际施工

1. 复用原训练、固定评价、checkpoint 及独立推理/JSON/PLY 的完整实现；在独立临时 YAML 显式选 CPU/EMA CPU 及原人工库绝对路径。未缩减 smoke 网络、更新预算、点数、固定集合或原 10 秒超时保护。
2. 原 `configs/smoke.yaml` 仅补充用途说明，所有配置值不变。README 补充目标 CUDA 上正式 smoke 训练、raw/EMA 固定评价、独立推理及其实际 JSON 评价命令；明确失败前缀、无 best 和依赖边界。
3. 原 `tests/full_workflow.py` 继续使用真实模型与配对库，补足有限 loss/grad、实际窗口样本数、EMA 更新、JSONL/CSV 一致、last 默认 raw/显式 EMA 及真实参数差异、固定集合/评价元数据和导出 PLY 实际字节/板件中心/全量输入点往返检查。沿用现有独立 PLY reader，不增设平行验收框架。该已有快速用例仅将保护时间设为 1 秒，不改变模型或 EOS 规则。

### 实际原 smoke 运行（CPU FP32）

环境：Python 3.13.5、Torch 2.10.0+cpu，单 Torch 线程，无 CUDA；NumPy/SciPy/PyYAML 可用，TensorBoard 和 plyfile 缺失。

- **真实正式 CLI 启动：** 不替换日志依赖时 `train.main` 返回 1，`events.jsonl` 为 `run_failed` / `ModuleNotFoundError: No module named 'tensorboard'`，global_update=0，无 last。没有静默降低正式依赖。
- **实际训练：** 仅在本次临时内部联调把 `_summary_writer` 替换为既有 `RecordingWriter`；其余全部执行正式训练入口及生产实现，包括真实 SQLite/TXT/JSON 供数、完整 N+1/反向、样本平均、裁剪、AdamW/EMA、评价、原子 last 和持久 JSONL/CSV。未制造 TensorBoard event。
- 人工库 ID `rgformer_construction_fixture_v1`，S=5、64 点、小容量网络共 995171 个参数元素，batch=1、accum=2；2 次实际 optimizer update、4 次 draw，两个窗口分别 2 个样本及 2 个 micro-batch，两次均完成 EMA。实际两次 update 加正式固定评价/保存约 54.11 秒（本 CPU 环境，非资源基准）。
- 更新数值（样本不同，不用两步 loss 差异判定学习）：

| update | 累计 draw | loss | loss_plate | loss_eos | grad_norm（裁剪前） | LR |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.4004482925 | 0.2877392992 | 1.1270900369 | 0.2804075181 | 0.0002 |
| 2 | 4 | 0.4694162011 | 0.3567368686 | 1.1267932653 | 0.5053993464 | 0.00002 |

- 与相同配置、相同 seed、相同数据库 h0 下真实初始化的模型比较：raw 1387/1387 个参数张量发生变化，最大绝对变化 0.0002244711；EMA 1146/1387 个张量发生变化，最大绝对变化 0.000000476837。raw 六个参数模块均有变化，EMA 也覆盖六组。raw/EMA 1387 个张量不同。这证明实际权重更新，不是收敛证明。
- 训练阶段末实际 EMA 固定评价 K=5（sample_001–005，索引 0–4），5 个 timeout，C/Q/F=0/0/0，非空 EOS=0，距离 null，无 best。真实 `last.pt` 发布后移动并重命名为 `portable_last.pt`（8,929,601 bytes）；严格加载默认 raw、显式 EMA，核对原评价集合和 update=2。JSONL/CSV 的更新数、draw、window_samples、loss/Plate/EOS、grad_norm 与评价 F 一致。

- 独立 checkpoint 固定评价：从仅含 `data.database` 的临时 YAML、移动后的真实 last 默认 raw 权重重建模型，使用原保存的固定槽位与规则。实际完成 K=5（约 50.52 秒），5 个 timeout，C/Q/F=0/0/0，距离 null；不依赖训练 run 路径或原训练 YAML。
- 独立部署：删除临时训练及评价 YAML 后，从 `portable_last.pt`、`sample_001.txt` 和显式 EMA/CPU 选择调用正式 `run_inference`。真实 10 秒 guard 到期，`decode_steps=1391`、1390 个已接受 ADD 作为失败前缀；8 个输入点/有效采样点。生成终止 `timeout`，不是正常 EOS。部署与 JSON 几何评价约 10.62 秒；正式 geometry CLI 从实际 `patches.json` 对原 reference 评价，C/Q/F=0/0/0、距离 null、`geometry_status=generation_failed`。实际输出 `patches.json`、`run.json`、`model.ply`、`midplanes.ply`、`input_xyz.ply`、`reference.ply`；复用项目已有独立 PLY 二进制 reader 检查，实体 11120 顶点/16680 三角面，中面 5560 顶点/2780 三角面，输入 8 顶点/0 面，reference 8 顶点/12 面。板件顶点平均中心与 JSON 一致，全量输入 XYZ 与原始读取结果一致；第三方 plyfile 尚未验证。
- 原 10 秒配置的实际闭环进程退出 0（诊断链路完成，不表示生成 EOS）；补强的既有 `python -m unittest -q tests.full_workflow` 实际运行 1 项，16.317 秒，通过。该快速用例的固定 EMA 评价 5 个 timeout、独立生成 timeout/174 个失败前缀板件、JSON F=0.0、无 best。实际读回检查通过。没有重跑完整核心套件；上一轮 541 项清单的证据留在 EC-424，最终统一核心回归按计划进行。
- 以上普通功能联调未观察到新的生产软件失败；依赖缺失和短训未学会正常 EOS 均明确保留。

### 边界与交接

- 当前环境没有目标 Windows/CUDA/BF16、真实 TensorBoard event、第三方 plyfile 和真实工业数据。其余已知实机待验集中在 `DEFERRED_VALIDATION.md`，不要求逐轮跑旧测试。
- 临时训练、权重、推理结果、日志替身和运行脚本均位于工程之外，不进入源码 ZIP。实际运行相对临时目录 `r75_runtime/` 的输出路径：`actual_training/events.jsonl`、`updates.csv`、`evaluations.csv`、`portable_last.pt`、`fixed_raw/metrics.json`、`inference/{patches.json,run.json,model.ply,midplanes.ply,input_xyz.ply}`、`geometry/{metrics.json,reference.ply}`；交付包不声称携带这些临时结果。
- 下一轮：R76 / EC-426 / v4.1.426，按原 `configs/single_sample.yaml` / `examples/single_sample/` / `diagnose.py learn` 复验 100 次真实 raw 学习，分别记录损失、厚度、自主非空 EOS、板数及几何分数。R75 两次短训不替代 R76。

## 历史追溯

EC-424 完整报告及原测试见 Git `823d1a6fc64169ceafbf5e2916cbce58dc048277`；更早 EC 的原始源码、测试及逐轮记录仍在 Git 中。活动文档不复制旧专项。
