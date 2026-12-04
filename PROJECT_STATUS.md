# RGFormer 当前工程状态 · v4.1.427 / EC-427

- 当前已完成 R01–R77 / EC-351–427 的可用环境内施工。输入基线 `6324376ef8bdd12d75623011b9fbda214e4ec036`（EC-426）。
- 下一轮 **R78 / EC-428 / v4.1.428**：默认容量资源与热路径收尾；剩余 R78–R80。
- 唯一施工计划：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`；正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。

## 当前功能与真实证据

R77 新增显式 1–3 配对独立小库准备入口 `prepare_small_database.py`（原始文件复制、生产解析、全板厚度中位数、独立 SQLite）；交付原人工变长索引 `examples/variable_length/index.sqlite3` 与独立 `configs/variable_length.yaml`；`diagnose.py learn` 支持全部固定对象的训练、自治 EOS 和逐对象几何观察，保留 S=1 兼容语义。正式模型容量、N+1 自身预测监督、历史梯度、D4/Hungarian、AdamW、Weight EMA、正式评价与生成契约不变。

- R76 原人工 S=1 真实学习已在 100-update CPU 诊断完成，40/60/80/100 次自主 1 板正常 EOS，C/Q/F=1/1/1。
- R77 实际小库准备成功；6-update 真实前缀覆盖 N=1/2。120-update 短 run 实际欠拟合；最终交付配置的 360-update CPU FP32 run 完成全部 360 次更新、draw、backward 与 EMA 更新。第 120/240/360 次固定观察均 3/3 正常非空 EOS；末次预测 N=1/2/2 全部正确，mean C/Q/F=0.974359/1/0.986667，mean normalized distance=0.001345786。不是工业收敛或所有几何完全一致的证明。具体证据见 `CONSTRUCTION_REPORT.md`。

## 当前边界与统一待验

没有目标 Windows/CUDA、真实工业配对、TensorBoard/plyfile；真实小库学习、自主厚度及正式 train/last/evaluate/infer/PLY 工作流、默认容量和正式真实数据训练仍需最终统一配合。CPU 人工学习和实际变长链路不必逐轮重跑；不将真实缺依赖或失败记录为通过。唯一活动清单 `DEFERRED_VALIDATION.md`，历史原文与完整提交保留于 Git。

按 `AGENTS.md` 继续唯一计划；R78 不降低正式容量、精度或截断历史换取资源通过。无实测依据不做无关工程性检查或改写生产数学。
