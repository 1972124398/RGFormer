# RGFormer 施工入口 · v4.1

- 当前完整包：`v4.1.424 / EC-424`，最近完成 `R74`（核心测试与文档减法）。
- 本轮输入 Git HEAD：`e206067185b07d2f65b15f2aa505e477e76bd4c4`（EC-423）。历史功能基线 EC-350：`05d1fa1b726ef958742b2fe87722c4c689797bdc`。
- 下一轮：**R75 / EC-425 / v4.1.425**（正式小容量整网闭环）。
- 唯一施工路线：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`；正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`。

## 施工规则

1. 每轮只完成一个计划 EC，优先生产功能、普通一阶梯度、实际训练质量、效率及易用性；修复实际功能失败，不增加独立审计框架或无关极端专项。
2. 保持正式模型与容量、完整自回归历史梯度、N+1 自身预测监督、D4/Hungarian、原生 AdamW/Weight EMA、EOS/失败语义、正式数据/评价/权重/输出契约。没有实测依据时不得以缩模型、截断历史、改变 EOS 规则、伪造 best 或静默 CPU 回退换取成功。
3. 通过现有真实训练与部署入口观察功能。默认核心测试为 `python -m unittest -q test_core`；单项调试可直接运行 `tests.<module>`。不保留第二套 legacy 验收或重建已退役补偿/高阶 AD 后端。普通功能失败必须报告和修复。
4. 缺少目标 CUDA/Windows/工业数据/依赖时先完成可做代码，不虚构实测。最终必要待验统一更新 `DEFERRED_VALIDATION.md`，不要求用户逐轮跑历史测试。R32/R56 已有人工 S=1 学习证据；R76 复用原材料进行复验。
5. 每轮同步 `VERSION`、`rgformer/__init__.py`、README、施工交接与必要待验。保留完整 Git 历史，提交当前改动，交付含源码、配置、规范、人工数据、测试及 `.git` 的完整 ZIP；不将临时运行、缓存或真实训练权重混入。
6. R75 继续按计划复用 `configs/smoke.yaml`、`examples/database/`、`tests/full_workflow.py` 与正式训练/评价/推理接口。以实际完整更新、固定评价、真实 last 严格加载、生成和 JSON/PLY 为目标；缺 TensorBoard 时区分真实内部训练与正式 CLI 依赖阻塞。随机模型 timeout 或无 best 如实记录，不以受控 EOS 证明学习。R76–R80 不提前施工。

## 交接入口

- `README.md`：安装、路径、诊断与正式运行命令。
- `PROJECT_STATUS.md`：当前基线与功能/学习/部署证据边界。
- `CONSTRUCTION_REPORT.md`：本轮改动与近期真实证据。
- `DEFERRED_VALIDATION.md`：唯一活动训练就绪清单。
- 详细旧记录由 Git 中 EC-423 及各历史 EC 提交恢复，不再复制到多个活动文档。
