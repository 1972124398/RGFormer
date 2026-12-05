# RGFormer 施工记录 · EC-432

## EC-432 · 单 checkpoint 多扫描独立部署

- 输入：`v4.1.431 / EC-431`，Git `158f3afcd3efd50ee262c889c67f116346090bdd`。
- 输出：`v4.1.432 / EC-432`。原 R01–R80 / EC-351–430 计划已结束，按用户要求再完成一个独立功能 EC；本轮自主选定同一部署权重的多扫描重复加载问题，不建立新的长期施工计划。
- 状态：A · 代码就绪，目标实机待验证。

### 实际代码施工

1. `infer.py` 增加互斥 `--input-dir` 模式，保留原 `--input` 与全部部署参数。批量从输入目录枚举直接 TXT 文件，按稳定文件名顺序一次加载模型、串行处理。使用编号输出目录，避免文件名冲突，不覆盖任何既有批次。
2. `rgformer/inference.py` 提取共享的单对象准备/生成及结果发布函数。原单文件路径与批量复用相同严格读入、采样、generation_session、原增量生成器、ADD CPU 快照、输出字段及原 JSON/PLY writer。每次重新初始化样本状态，不共享自回归历史；完整扫描在生成前释放，前一对象的结果/输入状态不进入下一对象。单文件仍在发布几何前释放已加载模型；批量仅在当前批次中保留模型。
3. 批量根目录 `batch.json` 记录实际权重、设备、阈值、运行保护、文件映射、每个对象的真实状态、正常及非空 EOS、失败和未尝试数。坏输入与可恢复生成失败继续，不安全执行、发布失败及取消停止后续对象。按原 run.json 完成边界保护各对象结果，不把失败前缀当成正常 EOS。CLI 只有所有对象正常 EOS 才退出 0（空 EOS 沿用原单对象含义），部分失败/中止退出 1，取消退出 130。前置失败或最终清单无法写出时明确报错，不伪造报告。
4. `rgformer/export.py` 批量根使用原 inference 命名空间预留，根必须为空；单对象目录继续使用原预留和原文件名。只新增批量入口与清单，不改变原几何文件格式、模型数学/容量、完整 N+1 历史监督、D4/Hungarian、AdamW/EMA、正式评价规则、默认配置、数据规范及 checkpoint schema。
5. 更新既有推理测试（真实 CPU CLI、批量/单对象几何一致性与失败边界）、CLI 互斥解析和 README。未增加工程验证框架。

### 本轮实际验证

命令（CPU，OMP/MKL/OpenBLAS 单线程）：

```text
python -m unittest -q tests.inference_exports.TestRealInference test_core.TestCLIContracts
```

首次运行实际 25 项：23 通过、1 失败、1 错误（两个 EC-431 前遗留的测试 CPU 替身把 `device` 传了两次）；两项直接改为正式 CLI `--device cpu`，没有绕过实际生产入口。修正后同一命令重新执行，25 项全部通过，12.173 秒，退出 0。Python 启动过程中的宿主 spreadsheet runtime warmup 警告不是 RGFormer 失败。

- 真实模型 fixture checkpoint 读取并严格重建，一次加载处理三个直接 TXT，两个有效对象实际前向和完整 ADD/EOS，坏输入真实 DataError；混合目录含大写 TXT、中文/空格路径及应忽略的嵌套/非 TXT 条目。两份有效对象各 1 板、2 decode step、正常 EOS，完整 batch 清单实际为 3 尝试、2 正常/非空 EOS、1 失败、0 未尝试，实际 CLI 退出 1。独立单对象同输入的 patches.json、model.ply、midplanes.ply、input_xyz.ply 四文件与对应批量输出逐字节相同。
- 为确定性覆盖非空导出，上述测试只对 EOS logit 注入先 ADD 后 EOS，模型几何、前向、采样、真实文件发布与读回均为生产实现；不能据此宣称真实训练自主 EOS 或工业学习成功。
- 使用已有 GenerationResult 测试注入验证可恢复 timeout 前缀的真实导出、后续不安全 runtime_error 停止、剩余对象不尝试，以及首对象前取消；没有模拟结果冒充实际 CUDA 故障。既有单文件真实 CPU CLI 超时及正常空 EOS、独占输出、资源/恢复边界均在定向回归中执行。
- 未执行整套 test_core、历史训练或目标设备基准。没有目标工业多扫描的性能/资源实测；仍需 Windows/CUDA BF16、真实数据及实际第三方 PLY/日志依赖的统一验证。

### 交付与后续

原正式设计/数据规范和 config.yaml 保持，EC-431 历史报告保存在输入提交 `158f3af`。将 EC-432 目标 GPU/工业多对象部署的待验内容并入 `DEFERRED_VALIDATION.md` 的原实机部署项，不另建工程验收序列。完整交付包括 Git 历史、全部跟踪源码/测试/规范/配置和既有人工样例，不携带本地缓存、生成权重或临时输出。
