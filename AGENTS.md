# RGFormer 交付入口 · v4.1

- 最终完整包：`v4.1.430 / EC-430`，R80（最终训练就绪版交付）；R01–R80 / EC-351–430 原计划结束。
- 本轮输入 Git HEAD：`bfa83cb1e68a1077da825e4a1154ba6d5853129e`（EC-429）。历史功能基线 EC-350：`05d1fa1b726ef958742b2fe87722c4c689797bdc`。
- 下一步是目标机器和真实工业配对的统一联调，不是 EC-431。最终状态见 `PROJECT_STATUS.md`；唯一活动待验清单为 `DEFERRED_VALIDATION.md`。
- 正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`；已完成的施工路线：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`。

## 后续真实训练问题的处理边界

1. 优先实际功能、普通一阶梯度、真实学习、资源与易用性；只针对实测具体缺陷或用户明确的新功能施工，不再制造新的开放式工程验证计划。
2. 保持正式模型与容量、完整自回归历史梯度、N+1 自身预测监督、D4/Hungarian、原生 AdamW/Weight EMA、EOS/失败语义、数据/评价/权重/输出契约。不以缩模型、截断历史、改变 EOS、伪造 best 或静默 CPU 回退换取成功。
3. 现有核心回归入口 `python -m unittest -q test_core`；具体问题可直接运行相应 `tests.<module>` 或实际训练/部署入口。不新建第二套 legacy 验收或复活退役补偿/高阶 AD 后端。
4. 缺少 Windows/CUDA/工业数据/依赖时如实记录，不虚构实测；人工 S=1、变长学习及默认容量 CPU 证据不外推工业泛化或 GPU 资源。真实未通过项不得计为成功。
5. 若用户后续明确要求新版本，保留完整 Git 历史、源码、规范、配置、样例、现有测试和真实失败边界；更新版本及交接文件，交付完整 ZIP，不混入本地运行、缓存、真实数据或权重。

## 最终交接入口

- `README.md`：唯一使用指南，从安装、真实数据路径、诊断到正式训练、评价、独立推理。
- `PROJECT_STATUS.md`：最终软件状态、已实测功能/学习及边界。
- `CONSTRUCTION_REPORT.md`：R80 实际施工和验证记录；R79 原完整报告保存在输入提交。
- `DEFERRED_VALIDATION.md`：唯一目标环境与真实数据的待验清单。
- 各轮历史功能与实测记录由完整 Git 历史恢复。
