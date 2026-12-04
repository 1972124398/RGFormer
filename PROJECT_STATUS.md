# RGFormer 当前工程状态 · v4.1.429 / EC-429

- 当前已完成 R01–R79 / EC-351–429 的可用环境内施工。输入基线 `38a487408885e0d1e208f61cb54c72a6f5c620ee`（EC-428）。
- 下一轮 **R80 / EC-430 / v4.1.430**：最终训练就绪版交付；唯一计划最后一轮。
- 唯一施工计划：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`；正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。

## 当前功能与真实证据

R79 完善正式训练初始化/固定评价开始反馈、实际评价 wall time（JSONL/CSV/TensorBoard 投影）、正式与独立评价/推理的实际耗时提示。原模型、默认配置、正式选优、checkpoint schema 与失败语义不变。正式 train CLI 在缺真实 TensorBoard 环境下明确报错并停在 update=0；不是正式 CLI 全闭环通过。实际用生产 TrainingEngine + CheckpointWriter 直接运行人工三对象独立短预算 CPU FP32（120 update、120 draw/backward、完整 K=3 raw 评价@40/80/120），真实 last@120 与 best@80 发布；两份权重移名后严格加载、CPU 独立固定评价与正常 EOS 推理、真实 JSON/PLY 写出；CPU JSON 评价 CLI 真实退出 0。三次完整固定评价均 3/3 非空 EOS，但 F=0、两个对象少板，短预算欠拟合；不把 best 或 EOS 当学习成功。

- R76 原人工 S=1 100-update CPU 诊断，40/60/80/100 次自主 1 板正常 EOS，C/Q/F=1/1/1。
- R77 人工三对象 360-update CPU 诊断，末次 3/3 非空 EOS、N=1/2/2 全部正确，mean C/Q/F=0.974359/1/0.986667，mean normalized distance=0.001345786；真实少量工业配对入口已经交付，工业学习未测。
- R78 真实原正式 33,642,375 参数、8192 采样槽、BF16、batch=1/accum=4、全部 checkpoint 的 CPU 完整窗口：4 draw/backward、1 AdamW/EMA，35.111 秒，loss=0.424757，grad_norm=0.365355。人工有效点数 3–100、N=1/2，不代表 GPU 资源。
- 本轮实际训练与发布结果、耗时、可复制操作、环境阻塞见 `CONSTRUCTION_REPORT.md`；以前各轮证据保存在 Git。

## 当前边界与统一待验

目标 Windows/CUDA、真实工业配对、实际 TensorBoard、第三方 plyfile 缺失。正式 CUDA CLI、工业几何学习/可视化、默认容量 GPU 与长 N、真实供数/worker RSS/缓存仍待统一实机确认。唯一活动清单 `DEFERRED_VALIDATION.md`，CPU 已实测工作不需用户逐轮重跑。R80 按计划最终判定状态并收口，不自动延展。
