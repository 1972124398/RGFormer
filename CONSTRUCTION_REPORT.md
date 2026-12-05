# RGFormer 最终施工记录

## R80 / EC-430 · 最终训练就绪版交付

- 输入：`v4.1.429 / EC-429`，Git `bfa83cb1e68a1077da825e4a1154ba6d5853129e`。
- 输出：`v4.1.430 / EC-430`；原80轮计划的最后一轮，不自动开 EC-431。
- **最终软件状态：A · 代码就绪，目标实机待验证**。训练收敛与泛化尚未在真实工业数据上证实。

### 本轮实际施工

1. `VERSION`、`rgformer/__init__.py` 递增到 4.1.430。README 汇总实机启动顺序、原配置/本地副本、正式训练与独立权重部署操作，说明 last 不是断点续训文件；`.gitignore` 忽略 README 所用根目录 `config.*.local.yaml/yml`，避免误提交机器私有路径。
2. `AGENTS.md`、`PROJECT_STATUS.md`、计划文末与唯一活动 `DEFERRED_VALIDATION.md` 收口；修正历史报告引用，保留真实验证/未验边界。无需重复旧 CPU 人工训练或新增专项。
3. R79 增加推理终端耗时后，`test_core.py` 两个旧 CLI dispatch 替身缺真实结果所需的数值 `plate_count`、`elapsed_seconds`。补充替身字段，保持原 CLI 调用断言、生产推理、格式和退出语义，不放宽任何功能测试。
4. 正式两份规范、原生产 `config.yaml`、三份诊断 YAML、数据样例、生产模型/训练/评价/推理数学与 checkpoint schema 均不改。保留完整普通 N+1 自身预测及跨步梯度、D4/Hungarian、原生 AdamW/EMA、EOS、失败分母、严格加载及原子发布。不为最后一轮人为改模型或新增后端/检查体系。

### 本轮实际验证

环境：Linux / Python 3.13.5 / Torch 2.10.0+cpu；NumPy、SciPy、PyYAML 可用，CUDA、TensorBoard、plyfile 不可用，未提供真实工业配对。宿主 Python 启动的 spreadsheet runtime warmup 警告不属于 RGFormer。没有替换依赖或伪造实训。

- 从原完整输入 ZIP 解压后的工程，从独立工作目录执行 `train.py`、`evaluate.py`、`infer.py`、`diagnose.py`、`prepare_small_database.py` 的 `--version`（`python -S`）：五项均真实退出 0，均报告 4.1.430。
- 从独立工作目录执行现有 `evaluate.py --config <smoke.yaml> --prediction <identical.json> --reference <sample_001.json> --export-reference --output <new_dir>`：实际退出 0，C=Q=F=1，mean_distance=0；实际 `reference.ply` 555 bytes。不是第三方 plyfile 读回。
- 现有完整核心回归：`python -m unittest -q test_core`（OMP/MKL/OpenBLAS 单线程）实际运行 542 项，234.974 秒，退出 1（errors=2, skipped=12）。两项错误均为 `test_core.TestCLIContracts` 的 inference_defaults / inference_overrides 使用 MagicMock 作为新耗时数值，导致 `MagicMock.__format__` TypeError；无其他失败或错误。真实小容量工作流再次完成 2 次更新、4 次 draw、完整 K=5 EMA 评价；5 个均 timeout、无 best，last 正常保存并移名、独立评价及生成/导出，独立生成 timeout 前缀 207 板，JSON F=0。缺 TensorBoard 使用既有测试记录器，仅验证实际工作流和日志投影，不代表真实 event 或正常学习。
- 两个 CLI 接缝修正后的单项复测：实际退出 0（2 tests in 0.061s）。因此最终清单 530 项有通过证据、12 项环境跳过；未在替身修正后再运行整套回归，不声称一次完整全绿。两处仅测试数据补齐，未修改生产推理。
- 本轮没有重新执行 R76 100-update、R77 360-update、R78 默认容量窗口或 R79 120-update CPU run；这些是真实历史证据，不是 R80 新测。没有把有限训练损失、人工拟合、随机 EOS 或 checkpoint 发布包装成工业学习。

### 最终已证实与未证实

真实 CPU 核心训练、评价与权重独立部署已在 R75/R79 环境内执行；R76/R77 实际证明人工单对象与变长小库可学习，R78 实测正式原容量 CPU BF16 完整窗口。R79 的正式 CLI 缺 TensorBoard 在 update=0 明确失败；另用生产后端完成真实 120 次更新、3次完整评价、last@120/best@80、移名部署，但 mean F=0、两个双板对象少板。原始数值记录分别在 Git EC-425/426/427/428/429（`5dab98a`、`6324376`、`937f564`、`38a4874`、`bfa83cb`）。

未实测：目标 Windows 11/Python 3.11/cu128/RTX 50 BF16、工业数据真实少量对象学习、正式 GPU 显存/长历史/供数、真实 TensorBoard、第三方 PLY 读回、真实短正式训练及独立 CUDA 部署。唯一待验清单 `DEFERRED_VALIDATION.md` 已明确可执行入口和环境缺口；用户无需补写核心代码或重做历史专项。若实机出现具体核心错误，须据真实失败修复。

### 完整交付

保留完整 Git 历史及最终提交、原源码/规范/配置、核心测试、人工 SQLite/TXT/JSON 样例及使用指南；只打包版本库跟踪的工程文件和 `.git` 历史，不包含临时运行、缓存、训练权重或工业数据。软件就绪状态只表示实际达到的功能条件，不代表工业模型已经训练好。原80轮计划在本轮结束，下一步为统一实机联调。
