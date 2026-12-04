# RGFormer 近期施工记录

本文件只保留当前基线及最近有效 EC 的摘要。EC-347 及此前的完整施工报告、历史检查输出和旧版记录均由 Git 历史追溯，不再持续累积到活动文档。

## R01 / EC-351 - CPU smoke training baseline

**施工范围：** 按 v4.1 方案启用 R01，使用现有 `diagnose.py` 与包内人工 SQLite 样例建立真实 optimizer-update 基线。未增加新的诊断框架，也未修改模型数学、网络结构、正式配置、CLI 或数据契约。

**实际命令：**

```powershell
python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"
```

**实际环境：** Linux x86_64 / Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5 / SciPy 1.17.0；CUDA 不可用。

**实际配置与样本：** Smoke stage、FP32、batch size 1、accumulation 2、AdamW lr `0.0002`、Weight EMA enabled。人工数据库共 5 条记录；本次抽到 `sample_004`（64 valid points、1 reference plate）和 `sample_005`（3 valid points、2 reference plates）。

**实际结果：** `performance.json` 报告 `status=completed`；完成 1 次 global update、2 个 micro-batch、2 次 sample draw。总 loss `0.4004482925`，Plate `0.2877392918`，EOS `1.1270900369`，grad_norm `0.2804075480`（低于 `grad_clip=1.0`，未触发缩放）。`clip_grad_norm_` 调用完成，AdamW step 已执行，Weight EMA 已更新；update interval `2.414 s`。

**边界：** 使用 `--skip-generation`，未验证自主生成或 EOS；单次 smoke update 不代表模型已经学习、收敛或适用于正式容量。目标 Windows/CUDA、真实工业数据和正式容量仍待后续实测。原始诊断输出保留在本机 ignored `runs/diag_r01/`，不打入施工包。

## 本次包整理（非 EC）

- 将完整的 `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md` 嵌入工程根目录，作为唯一施工计划。
- 更新 `AGENTS.md`、`README.md` 和 `PROJECT_STATUS.md`，统一下一轮入口为 R01 / EC-351。
- 将本文件与 `DEFERRED_VALIDATION.md` 改为近期有效摘要。
- 清理旧 v3.1 施工方案、过时审计/验收清单、重复包检查输出和旧 GitHub 样例检查工作流。
- 保留 `.git`、全部可达 Git 历史、生产源码、正式规范、配置、测试和人工联调样例。
- 未修改生产 Python、正式配置、模型数学、数据 schema、CLI 或版本号；未执行训练，不计为 EC。

## EC-350 · 大型 Hungarian 匹配矩阵工作区

**生产变化：** 大型匹配路径逐块计算 FP32 代价并写入连续 CPU float64 求解矩阵，避免额外保留完整设备 FP32 代价矩阵；全局 Hungarian、原 FP32 代价计算和匹配后的可微重算语义保持。小矩阵继续使用原路径。

**实际验证：** Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。真实 512 板件集合的新旧求解输入与匹配索引对照一致；相关测试 10 项通过，0 失败、0 跳过。

**尚未验证：** 目标 CUDA 峰值显存、分块 D2H 同步成本、真实长序列和整网吞吐。CPU 矩阵字节数不代表整网峰值显存下降。

## EC-349 · 训练参考板件缓存

**生产变化：** 增加进程内有界参考板件 LRU 缓存，避免重复抽样同一参考文件时重复解析 JSON；保留数据库主键读取、文件身份检查、独立张量副本和原始 FP64 评价路径。

**实际验证：** 合成 4096 板件参考文件的四次读取中，完整 JSON 解析次数由 4 次降为 1 次；相关数据测试 42 项通过，0 失败、0 跳过。

**尚未验证：** 真实工业库命中率、Windows DataLoader worker、正式训练端到端供数及内存表现。

## EC-348 · FP64 评价距离日志

**生产变化：** 两条评价距离序列改用双精度 TensorBoard 标量投影，保留指标名称和 global_update 步数，不改变评价公式和 best 选优。

**实际验证：** 相关测试 21 项通过、2 项因 TensorBoard 依赖缺失跳过、0 失败。

**尚未验证：** 目标环境真实 TensorBoard event 读回、DT_DOUBLE 事件及 UI 曲线。

## 当前施工判断

EC-350 是当前生产基线。项目已有主要网络、训练、评价、生成和部署模块，但真实学习、目标 GPU、正式容量和真实数据训练尚未完成验收。后续按 v4.1 计划推进代码精简与训练实用化，不以继续扩张专项验证作为目标。
