# RGFormer 当前工程状态 · v4.1.428 / EC-428

- 当前已完成 R01–R78 / EC-351–428 的可用环境内施工。输入基线 `937f5646a4249122069f243bfe074b1e9d319df2`（EC-427）。
- 下一轮 **R79 / EC-429 / v4.1.429**：短正式训练与部署可用性；剩余 R79–R80。
- 唯一施工计划：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`；正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。

## 当前功能与真实证据

R78 保持正式 `config.yaml` 与生产数学不变；现有 `diagnose.py train` 增加已发布资源结果的终端摘要，不增加被测计算/同步。最终 EC-428 实际使用 33,642,375 参数的正式默认结构、8192 采样槽、BF16、batch=1/accum=4、原 checkpoint、原 stage_1 LR 预算，在明确 CPU/EMA CPU 的人工五样本库完成 4 draw、4 sample backward、1 AdamW 与 1 Weight EMA 更新，完整窗口 35.111 秒，loss=0.424757，grad_norm=0.365355，退出 0。样本实际有效点 3–100、参考 N=1/2，不能代替目标 GPU、代表性长点云或工业长 N。无已实测需更改生产热路径的异常资源缺陷，不虚报 GPU 显存、加速或收敛。

- R76 原人工 S=1 真实学习已在 100-update CPU 诊断完成，40/60/80/100 次自主 1 板正常 EOS，C/Q/F=1/1/1。
- R77 交付 `prepare_small_database.py`、独立 1–3 配对小库及 `configs/variable_length.yaml`、完整固定集学习诊断。实际 CPU 360-update run 在 120/240/360 次观察 3/3 正常非空 EOS，末次预测 N=1/2/2 全部正确，mean C/Q/F=0.974359/1/0.986667，mean normalized distance=0.001345786；不是工业收敛或所有几何完全一致的证明。该轮详细报告保留在 EC-427 Git 提交。
- 本轮完整更新的 actual draw、loss/grad、资源时序和环境限制见 `CONSTRUCTION_REPORT.md`。

## 当前边界与统一待验

没有目标 Windows/CUDA、真实工业配对、TensorBoard/plyfile；工业小库学习、自主厚度和实际可视化、正式日志/权重/部署、正式 GPU 默认容量资源与长 N、真实数据供数/worker RSS/缓存仍需最终统一配合。CPU 人工学习与默认容量实测无需逐轮重跑。唯一活动清单 `DEFERRED_VALIDATION.md`；历史证据保留于完整 Git。

按 `AGENTS.md` 继续唯一计划；R79 优先实际短正式训练与部署入口，严格记录缺失依赖、真实终止、无 best/失败，不以人工结果代替工业训练。
