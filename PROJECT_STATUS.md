# RGFormer 当前工程状态

| 项目 | 当前状态 |
|---|---|
| 版本 | `4.1.425` |
| 生产基线 | `EC-425` |
| 本轮输入 Git HEAD | `823d1a6fc64169ceafbf5e2916cbce58dc048277` |
| 已完成 | R01–R75（EC-351–EC-425，可用环境内） |
| 下一轮 | R76 / EC-426 / v4.1.426 · 单样本真实学习复验与收敛诊断 |
| 唯一施工计划 | `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md` |
| 正式技术与数据规范 | `RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md` |

## 本轮状态

R75 已实际完成原 smoke 小容量网络的 CPU FP32 闭环：完整 N+1 前后向、两次 AdamW/EMA 更新、四次 draw，有限 loss/grad，两次 EMA 更新。995171 个参数元素；raw 1387/1387 个参数张量、EMA 1146/1387 个参数张量与同种子初始模型不同。原配置 K=5 EMA 固定评价与独立 raw 固定评价均为五个 timeout；C/Q/F=0/0/0，距离 null，没有 best。真实 last 已保存、移动并严格加载 raw/EMA，独立 EMA 生成 timeout、1390 板失败前缀，实际 JSON/PLY 导出和 geometry 评价已完成，独立二进制 PLY reader 读回一致。不能将这些超时前缀或两次更新当作学习成功。

未改正式模型、默认容量、数学、训练/生成/选优规则；保留原 smoke 配置值，补强既有整网工作流及 README 实际运行入口。补强的单项整网测试实际通过（1 项，16.317 秒）；未重跑整套核心。真实 train CLI 在当前环境因缺 TensorBoard 启动失败（0 update，无 last）；实际内部联调仅替换日志 writer，模型计算、真实更新、评价、checkpoint 与 JSON/PLY 均走生产实现。

## 当前边界

目标 Windows/CUDA BF16、实际 TensorBoard event、第三方 plyfile 读回、正式默认容量资源和真实工业训练仍待统一确认。详见 `CONSTRUCTION_REPORT.md` 与唯一活动 `DEFERRED_VALIDATION.md`。R32/R56 已有人工 S=1 学习证据，R76 仍以原配置复验；不把人工学习外推为工业泛化。无静默 CPU 回退、缩模型、EOS 干预或伪造 best。

## 历史记录

旧逐轮状态/报告/测试保留在完整 Git 历史。输入提交 `823d1a6fc64169ceafbf5e2916cbce58dc048277` 保存 EC-424 的原始记录；活动文件只保留当前状态、必要实际证据与交接。
