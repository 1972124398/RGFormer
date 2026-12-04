# RGFormer 施工入口 · v4.1

- 当前完整包：`v4.1.429 / EC-429`，最近完成 `R79`（短正式训练与部署可用性）。
- 本轮输入 Git HEAD：`38a487408885e0d1e208f61cb54c72a6f5c620ee`（EC-428）。历史功能基线 EC-350：`05d1fa1b726ef958742b2fe87722c4c689797bdc`。
- 下一轮：**R80 / EC-430 / v4.1.430**（最终训练就绪版交付）；唯一计划最后一轮。
- 唯一施工路线：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`；正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。

## 施工规则

1. 每轮只完成一个计划 EC，优先生产功能、普通一阶梯度、实际训练质量、效率及易用性；修复实际功能失败，不增加独立审计框架或无关极端专项。
2. 保持正式模型与容量、完整自回归历史梯度、N+1 自身预测监督、D4/Hungarian、原生 AdamW/Weight EMA、EOS/失败语义、正式数据/评价/权重/输出契约。没有实测依据时不得以缩模型、截断历史、改变 EOS 规则、伪造 best 或静默 CPU 回退换取成功。
3. 通过现有真实训练与部署入口观察功能。默认核心测试为 `python -m unittest -q test_core`；单项调试可直接运行 `tests.<module>`。不保留第二套 legacy 验收或重建已退役补偿/高阶 AD 后端。普通功能失败必须报告和修复。
4. 缺少目标 CUDA/Windows/工业数据/依赖时先完成可做代码，不虚构实测。最终必要待验统一更新 `DEFERRED_VALIDATION.md`，不要求用户逐轮跑历史测试。人工 S=1、变长学习及默认容量 CPU 实测不能外推工业泛化或 GPU 资源。
5. 每轮同步 `VERSION`、`rgformer/__init__.py`、README、施工交接与必要待验。保留完整 Git 历史，提交当前改动，交付含源码、配置、规范、人工数据、测试及 `.git` 的完整 ZIP；不将临时运行、缓存或真实训练权重混入。
6. R80 按唯一计划最终收口：整理当前真正可用的软件、依赖、操作入口和实测/待验边界，明确最终状态 A/B/C；只修实际发现的核心阻塞，不重复人工长训练或创建新的专项。R79 正式 CLI 因缺真实 TensorBoard 在 0 update 明确退出，另用原 TrainingEngine + CheckpointWriter 在 CPU 三人工配对真实完成 120 次更新、3 次完整 raw 固定评价、last@120 与 best@80 的真实发布和移名部署；真实评价 C/Q/F 仍未学好（F=0），不以正常 EOS 或 best 宣称成功学习。目标 CUDA CLI、真实 TensorBoard、第三方 PLY、工业数据仍集中待验。完成 R80 后终止 80 轮计划，不自动开启新 EC。

## 交接入口

- `README.md`：安装、路径、诊断、短正式 run 与正式运行命令。
- `PROJECT_STATUS.md`：当前基线与功能/学习/部署证据边界。
- `CONSTRUCTION_REPORT.md`：本轮改动与实际证据。
- `DEFERRED_VALIDATION.md`：唯一活动训练就绪清单。
- 详细旧记录由 Git 中 EC-428 及各历史 EC 提交恢复。
