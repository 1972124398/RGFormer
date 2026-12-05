# RGFormer 施工记录 · EC-431

## EC-431 · 独立部署显式设备选择（原计划结束后的单项续作）

- 输入：`v4.1.430 / EC-430`，Git `22f49f61c4766b2a10baf28b55fe61f4375d3976`。
- 输出：`v4.1.431 / EC-431`。原 R01–R80 / EC-351–430 计划已于 EC-430 结束；根据用户要求继续单 EC 施工，本轮选取上一轮真实 CPU 部署入口受限这一具体功能范围。
- 状态：A · 代码就绪，目标实机待验证；不以 CPU 诊断代替目标 CUDA、工业学习或正式容量验收。

### 实际代码施工

1. `infer.py` 与 `evaluate.py` 的 checkpoint 模式支持显式 `--device cpu` / `--device cuda:N`，`cuda` 为 `cuda:0` 的别名；省略时始终保持 `cuda:0`。终端显示实际选择，设备传入原 `run_inference` / `run_checkpoint_evaluation`，仍使用同一 `load_checkpoint_model` 和生成、评价、导出后端。JSON 对 JSON 评价仍固定 CPU float64，不接受 `--device`。命令参数解析与 help/version 不依赖数值库。
2. 当前 PyTorch 2.10.0 实际复现 `torch.device("cuda:128")` 得到索引 -128、`cuda:255` 得到无索引的 cuda、`cuda:256` 得到 cuda:0、`cuda:257` 得到 cuda:1。共享 `execution_device` 在查询 CUDA 可用性前拒绝已被转换成不同索引的显式字符串和负索引，避免实际训练、EMA 和独立部署误选 GPU。有效 CUDA 索引仍由现有设备数与原生 BF16 检查决定。
3. 维持原模型容量、完整 N+1 自预测及历史梯度、D4/Hungarian、原生 AdamW/Weight EMA、保存的 AMP、EOS、失败固定分母、best 排序、checkpoint schema、严格加载、原子发布及默认配置。不增加新后端、自动 CPU 回退、训练恢复、阈值或板数限制。CPU 为明确主动选择的诊断设备，不代表正式 GPU 性能。
4. 更新既有 CLI 接缝及小容量真实闭环：直接调用正式 `evaluate.main` / `infer.main` 的 CPU 参数进行生产流程和结果读回，检查实际设备、退出语义和 JSON/PLY 一致性。没有另建回归框架，也未重新执行完整历史测试。

### 本轮实际验证

环境：Linux / Python 3.13.5 / Torch 2.10.0+cpu；无 CUDA、真实 TensorBoard、第三方 plyfile 或工业配对。宿主 Python 的 spreadsheet runtime warmup 警告不是 RGFormer 异常。运行：

```text
python -m unittest -q test_core.TestCLIContracts test_core.TestCLIUsage tests.full_workflow.TestFullWorkflow
```

实际退出 0，14 项通过，22.768 秒（OMP/MKL/OpenBLAS 单线程）。CLI 接缝包含默认 CUDA:0、显式 CPU、cuda:N 转发、非法设备、JSON 模式拒绝设备参数及大索引误选防护；GPU 拓扑检查使用两卡的测试替身，仅证实解析/拒绝语义，不是实机 GPU 执行。

既有完整小容量工作流真实执行 2 次 CPU FP32 AdamW/EMA 更新、4 draw，loss=0.400448/0.469416，grad_norm=0.280408/0.505399，固定 K=5 EMA 正式评价 5 timeout、无 best，真实 last@2 发布并移名。因缺 TensorBoard，仅原有测试日志记录器替代 event writer，不能据此认定真实 TensorBoard 通过。CPU checkpoint `evaluate.main` 对实际移名权重独立评价，固定五个槽位全部 timeout，`metrics.json` 写入 device=cpu，完整报告正常返回 0（5.372 秒）。删除原训练与外部评价 YAML 后，CPU `infer.main` 实际生成超时，保留 170 个接受 ADD 板件，生成时间 1.002 秒，完整导出实际 JSON/PLY 并按失败返回 1；既有独立二进制 reader 确认实体、中面和全量输入点。后续真实 JSON 评价返回 0，F=0、失败距离为 null，未将失败前缀评分。此为新 CLI 入口的实际失败边界/导出功能证据，不是学会、正常自主 EOS 或真实工业精度证据。

### 留待统一实机验证

本轮未重复完整 `test_core`、R76/R77/R78/R79 历史实际学习和默认容量运行。目标 Windows/CUDA BF16（含实际设备索引与有多卡时显式选择非零 GPU）、真实 TensorBoard、第三方 PLY 读回、工业小库学习、正式容量资源与真实短训及独立部署仍沿用 `DEFERRED_VALIDATION.md`；新增 CLI 已在 CPU 验证失败导出边界，正常 EOS 的新 CLI 实机确认并入原独立部署项，不新增独立验收轮。R80 的完整原始记录见 Git `22f49f6`。两份原正式规范及 `config.yaml` 未更改，CLI 的向后兼容扩展在 README §4.3 记录。

### 交付

完整 Git 历史、全部跟踪源码/测试/规范/配置及人工联调样例；不打包本地缓存、临时日志、训练权重或真实工业数据。原计划仍已结束，后续若继续，限定具体功能或实测缺陷，不自动创建 EC-432 或开放式新计划。
