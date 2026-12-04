# RGFormer 当前工程状态

## 当前基线

| 项目 | 状态 |
|---|---|
| 工程版本 | `4.1.351` |
| 当前生产基线 | `EC-350` |
| 输入 Git commit | `05d1fa1b726ef958742b2fe87722c4c689797bdc` |
| 最近完成 | `R01 / EC-351 / v4.1.351` |
| 下一轮计划 | `R02 / EC-352 / v4.1.352` |
| 唯一施工计划 | `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md` |
| 正式技术规范 | `RGFormer_DESIGN_v4.1.1.md` |
| 正式数据规范 | `RGFormer_DATA_SPEC_v1.1.1.md` |

R01 已完成一次真实 CPU smoke optimizer update。未修改模型数学、网络结构、正式配置、CLI 或数据契约；版本递增用于记录计划内的训练基线施工，不代表模型已经学会。

## R01 实际训练基线

- 命令：`python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"`。
- 环境：Linux x86_64、Python 3.13.5、PyTorch 2.10.0+cpu、NumPy 2.3.5、SciPy 1.17.0；CUDA 不可用。
- 配置：Smoke stage、FP32、batch size 1、accumulation 2、AdamW lr `0.0002`、Weight EMA enabled。
- 数据：人工数据库 `rgformer_construction_fixture_v1`，共 5 条记录；本次抽到 `sample_004`（64 有效点、1 块参考板）和 `sample_005`（3 有效点、2 块参考板）。
- 结果：1 次 global update、2 个 micro-batch、2 次 sample draw；总 loss `0.4004482925`，Plate `0.2877392918`，EOS `1.1270900369`，grad_norm `0.2804075480`（低于 `grad_clip=1.0`，未触发缩放）；`clip_grad_norm_` 调用完成，AdamW step 与 Weight EMA 均已执行。更新区间耗时 `2.414 s`。
- 诊断 `status=completed`。生成按要求跳过；该结果不证明 EOS 学习、收敛、目标 CUDA 或正式容量可用。原始诊断输出保留在本机 ignored `runs/`，不进入施工包。

## 代码功能覆盖

当前源码已包含以下主要功能模块：

- TXT/JSON 与只读 SQLite 数据读取、采样、Dataset/DataLoader。
- 板件几何、旋转参数化、角点和空间邻域计算。
- GC/CGC/GRC、Geometry EMA、层级 Encoder、Observation/Structure 双记忆。
- 增量自回归 Decoder、五个预测 Head 和完整跨步梯度路径。
- D4 等价几何、全局 Hungarian 匹配、Plate/EOS 监督。
- AdamW、梯度累积、Weight EMA、多阶段训练入口。
- 自主生成、固定集合几何评价、best/last checkpoint。
- 独立推理、JSON/PLY 导出和性能诊断入口。

以上表示代码中存在相应实现，不等于所有路径已在目标环境通过，更不等于真实训练已收敛。

## 最近实际证据

| 版本 / EC | 实际结果 | 尚未证明的内容 |
|---|---|---|
| v4.1.351 / EC-351 | CPU smoke 真实完成 1 次 optimizer update；2 个样本抽取，AdamW 与 Weight EMA 均执行 | 单样本学习、EOS、目标 CUDA、正式容量及真实数据效果 |
| v4.1.350 / EC-350 | CPU 上 512 板件匹配路径对照；相关测试 10 项通过，0 失败、0 跳过 | 目标 CUDA 峰值显存、D2H 开销和真实训练吞吐 |
| v4.1.349 / EC-349 | 合成大参考数据集重复读取实验；相关数据测试 42 项通过 | 真实工业库命中率、DataLoader 供数和端到端吞吐 |
| v4.1.348 / EC-348 | 相关测试 21 项通过、2 项因 TensorBoard 依赖缺失跳过、0 失败 | 真实 TensorBoard event 读回和 UI 曲线 |

详细历史记录保留在 Git 提交历史；活动 `CONSTRUCTION_REPORT.md` 只保留近期结论，不再复制旧 EC 的完整长报告。

## 环境与真实训练状态

已知历史施工环境：Linux / Python 3.13.5 / PyTorch 2.10.0+cpu。该环境不具备目标 CUDA 验证条件。

目标环境为 Windows 11 / Python 3.11 / PyTorch 2.10.0 官方 cu128 / RTX 50 系列单卡，尚需在实际设备确认安装、CUDA、BF16 和运行兼容性。

当前不能宣称以下事项已经通过：

- 目标 Windows/CUDA 正式训练与默认容量资源验收。
- 真实工业数据库供数、缓存命中率和正式训练吞吐。
- 单样本真正学会几何与 EOS。
- 少量真实对象的变长训练、漏板/重复板及厚度质量。
- 真实 TensorBoard event 读回、第三方 PLY 读回和完整独立部署联调。
- 正式随机训练的学习质量、收敛与泛化。

具体必要待验仅保留在 `DEFERRED_VALIDATION.md`。不再把历史极端浮点算例、重复数据审查或全部旧测试数量作为常规验收目标。

## 当前目录整理结果

- 已嵌入唯一施工方案 v4.1，替代活动目录中的旧 v3.1 方案。
- 已将活动状态、近期报告和待验事项压缩为当前有效信息。
- 旧审计清单、重复施工检查报告、旧方案及样例校验脚本退出活动目录；Git 历史仍可追溯。
- 现有测试源码暂时保留，待生产实现按 R04–R73 迁移后，在 R74 统一精简，避免提前删除仍有关联的回归依据。
- `VERSION` 与 `rgformer.__version__` 已更新为 `4.1.351`。

## 下一步：R02 / EC-352

按 v4.1 计划精简配置解析与检查边界，范围为 `rgformer/config.py`、`_defaults.py`、`numeric_contract.py` 及直接相关配置测试。只合并配置构造边界上的重复检查，保留真实结构、维度、正尺度、阶段覆盖和设备/精度约束；不引入新审计框架，不改变正式默认配置。
