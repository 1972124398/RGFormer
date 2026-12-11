# 贡献指南

通过项目维护者指定的反馈渠道提交可复现的问题；若已托管于 GitHub，也可使用对应仓库的 Issues。请附 Python、PyTorch、操作系统和设备，注明实际命令、使用的配置和观察到的行为。需要附数据时，请使用可公开的匿名或人工样例。训练和推理问题可以用 examples/ 内置样例缩小复现范围。

## 开发与验证

使用 Python 3.11，按 [训练与推理指南](docs/training.md) 安装依赖。从仓库根目录运行：

~~~console
python -m unittest -q test_core
~~~

针对某个模块开发时，可以单独运行相应测试，例如 python -m unittest -q tests.foundation_data。提交改动时说明实际执行过的测试及 GPU 或依赖相关的跳过情况。

调整数据格式、模型输出或训练约定时，同步更新相应的正式文档。将机器专用设置放进 `config.local.yaml`、`config.*.local.yaml` 或 `configs/*.local.yaml`，将运行产物保存在 `runs/`。正式配置、三个内置 SQLite 快照及其 TXT/JSON 引用文件须完整保留；不要提交本地虚拟环境、真实数据、权重、日志或临时文件。提交前检查改动范围和附带文件。

项目贡献遵循 [Apache-2.0 许可证](LICENSE)。
