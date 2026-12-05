# RGFormer

RGFormer 从归一化的 XYZ 点云中自回归重建薄板结构。每个板件由矩形中面、局部坐标轴和完整厚度表示。模型通过 EOS 自主结束生成，命令行支持训练、固定集合评价、单扫描及批量推理。

*RGFormer is a PyTorch project for autoregressive reconstruction of thin rectangular plates from normalized XYZ point clouds.*

当前系列为 **0.1**。仓库提供源码、测试和人工样例。正式数据对接和独立工业验证的状态见 [验收记录](docs/validation.md)。

## 快速开始

Windows PowerShell，Python 3.11，使用 PyTorch 2.10.0。以下命令显式运行 CPU 样例诊断，会读取内置 SQLite 快照并完成一次训练更新。

~~~powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py train.py --version
& $py diagnose.py train --config configs/smoke.yaml --device cpu --ema-device cpu --updates 1 --skip-generation --output runs/quickstart
~~~

诊断结果写入 runs/quickstart/performance.json。重跑时指定新的输出目录。CUDA 安装、BF16 检查和正式训练步骤见 [训练与推理指南](docs/training.md)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [训练与推理指南](docs/training.md) | 环境、命令行、训练配置、评价、权重和 JSON/PLY 输出 |
| [数据规范](docs/data-spec.md) | XYZ TXT、板件 JSON、归一化与 SQLite 快照 |
| [模型设计](docs/design.md) | 数据流、几何网络、自回归解码、损失与训练契约 |
| [验收记录](docs/validation.md) | 回归、Windows CUDA 和样例实测 |
| [正式训练前检查](docs/preflight.md) | 真实小库、容量诊断、短训和独立泛化 |
| [贡献指南](CONTRIBUTING.md) | 测试入口和反馈时需要的信息 |

## 项目结构

| 路径 | 内容 |
| --- | --- |
| rgformer/ | 模型、数据、训练、评价与推理实现 |
| config.yaml、configs/ | 正式配置与样例配置 |
| examples/ | 人工点云、板件参考、SQLite 索引及几何评价示例 |
| test_core.py、tests/ | 完整回归入口和测试模块 |
| docs/ | 设计、数据接口、使用和验收文档 |

根目录的 train.py、evaluate.py、infer.py、diagnose.py 和 prepare_small_database.py 提供命令行入口。使用 python -m unittest -q test_core 运行完整回归。

## 许可证

项目采用 Apache License 2.0。安装的第三方依赖遵循各自许可证。[Apache-2.0 许可证](LICENSE)
