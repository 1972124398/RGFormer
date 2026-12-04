# RGFormer 施工记录

## R78 / EC-428 · 正式默认容量资源与热路径收尾

- 输入：`EC-427 / v4.1.427`，Git `937f5646a4249122069f243bfe074b1e9d319df2`。
- 输出：`EC-428 / v4.1.428`。
- 唯一范围 R78；不提前施工 R79–R80。已实际完成原正式默认结构的完整 CPU BF16 optimizer update；没有目标 Windows/CUDA 或代表性工业数据，不将此当成 GPU 显存、速度或长 N 资源验收。
- `config.yaml` 原字节保持不变；正式模型、参数容量、AMP、FP32 几何/监督边界、原 checkpoint、N+1 自身预测完整历史梯度、D4/Hungarian、原生 AdamW/Weight EMA、数据/权重/评价/生成契约保持不变。

### 本轮实际代码与资源处理

1. 原 `diagnose.py train` 的真实窗口测量已可覆盖 setup、供数等待、完整编码、N+1 展开、代价矩阵、Hungarian、匹配重算、普通反向、AdamW、Weight EMA 及可选自主生成。初次正式容量 CPU BF16 诊断实际退出 0；完整窗口 33.155299 秒，未触发 OOM。其版本为 4.1.427，作为本轮初测，不是最终版本运行。
2. `diagnose.py` 新增资源结果的终端摘要，直接使用原 `run_training_diagnostic` 已发布的 `performance.json` 对应报告；打印真实阶段设置、模型参数数、每个实际完整 update 的 draw、micro-batch、参考 N 范围及总数、有效点/采样槽、loss/Plate/EOS、裁剪前 grad_norm、LR、EMA 状态、wall time、host scope 与可用 CUDA stream scope/allocator baseline/peak。CPU 明确显示 CUDA allocator memory n/a。若请求 raw 生成，也显示原真实终止、尝试步数、接受板数与生成区间耗时，失败前缀不评分，原退出码不变。结果展示不进入被测窗口，不新增训练计算、模型前后向、CUDA 同步、事件、缓存或工程审计。原 JSON schema、正式 train/evaluate/infer 及学习诊断保持不变。
3. 初测与最终实测均显示人工 CPU 窗口中编码与反向是主要耗时，但无证据表明是应修改生产数学的资源缺陷。由于实际有效点数只有 3–100，参考 N 只有 1/2，不能将人工稀疏样本上的时间归因为工业 GPU 热路径问题。本轮不强行改写 GC/CGC/SDPA/匹配/历史、不减少正式容量、不改 checkpoint 或精度制造资源通过。无 CUDA 证据，不宣称加速；最终实际时间变化也不是性能对比基准。
4. README 给出原默认真实 GPU 一次完整窗口命令、独立有保护的 raw 生成命令和测量解释；唯一 `DEFERRED_VALIDATION.md` 保留目标 GPU 的必要资源待验（实际长点云/长 N、显存、数据等待、worker RSS/缓存、生成和评价）。当前诊断不自动记录 worker RSS/缓存命中，不能由 data_wait 推算。未添加重复检查体系；本轮未重跑全套核心测试。

### 最终 EC-428 真实正式容量更新

环境 Linux、Python 3.13.5、Torch 2.10.0+cpu、NumPy 2.3.5、SciPy 1.17.0；AMD EPYC 9V74 CPU，2 Torch 计算线程，CPU 支持 AVX512_BF16，CUDA 不可用。4 GiB cgroup 内存上限，4 CPU 核配额。TensorBoard/plyfile 缺失（本次 `diagnose train --skip-generation` 不使用它们）。工具环境 Python 启动的 artifact_tool warmup 告警与 CPU DataLoader 的 pin_memory 无加速器告警并非本轮模型失败；实际诊断退出 0。没有隐藏 CPU 回退，明确指定 CPU 及 EMA CPU。

使用 `config.yaml` 的临时完整副本，仅在 YAML 中将 `data.database` 指向包内原五样本人工库的绝对索引路径；从工程根目录用现有 CLI 显式覆盖 CPU/EMA CPU。未把临时配置写回正式配置。实际操作可复现为复制正式 YAML 到独立位置，修改其 `data.database`，然后：

```text
python diagnose.py train --config <default_artificial.yaml> --device cpu --ema-device cpu --updates 1 --skip-generation --output <new_output>
```

- 保留原 8192 采样槽、正式网络 33,642,375 个 FP32 参数元素（134,569,500 参数字节）、BF16 特征 autocast 与原 FP32 几何/损失、batch=1 / accum=4、4 个 loader worker、prefetch=2、persistent workers、全部 encoder/structure/decoder checkpoint、AdamW lr=0.0002、cosine 5% warmup/0.1 最小比例、EMA decay=0.999。CPU 下 pin_memory 不生效，无假定 GPU 传输。所选 stage_1 原 3000-update LR 预算不变；实际首步 LR 1.33333333333e-06。
- 真实完成 1 次 optimizer update、4 次 micro-batch、4 次 draw、4 次 sample backward、1 次 Weight EMA 更新（`ema_updated=true`）；`performance.json` status=completed，environment.rgformer=4.1.428。诊断不保存训练权重，不跑生成/评价，故不宣称模型学会。
- 实际训练抽样如下（包括重复 draw，未人工改样本顺序）。每次样本拥有完整 N+1 展开，四次参考 N 总和为 7；不是实际工业 N。

| draw | index / sample ID | 采样槽 | 有效点 | 参考 N |
|---:|---|---:|---:|---:|
| 1 | 3 / `sample_004` | 8192 | 100 | 1 |
| 2 | 4 / `sample_005` | 8192 | 3 | 2 |
| 3 | 4 / `sample_005` | 8192 | 3 | 2 |
| 4 | 4 / `sample_005` | 8192 | 3 | 2 |

| 实际 update | loss | Plate | EOS | matched 厚度 MAE | grad_norm（裁剪前） | base LR |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4247571155 | 0.3120550588 | 1.1270206273 | 0.0031257874 | 0.3653554916 | 1.33333333333e-06 |

### 最终完整窗口的实际资源

实际完整 update wall=35.111115 秒；setup=1.247374 秒、loader 启动=0.034643 秒、loader 关闭=0.015777 秒分别测量，不计入该 update 的 wall。外部 GNU time 整个命令（含 Python/依赖初始化）elapsed=43.04 秒，报告 maximum RSS=1247176 KiB（约 1217.9 MiB）；它不是跨 worker 的合计/峰值进程树内存，更不是 GPU 显存。实际 CPU 区间 `cuda_memory=null`、`device_stream_seconds=null`，未发生 CUDA 调用。以下 host scope 有父子重叠，不能相加作为整体时间。

| 实际阶段 | 调用数 | host_seconds |
|---|---:|---:|
| `train.data_wait` · 实际供数等待 | 4 | 0.023059 |
| `train.transfer` · 样本传输 | 4 | 0.000278 |
| `train.encode` · 完整编码 | 4 | 10.585887 |
| `train.decode` · 完整 N+1 展开 | 4 | 0.662590 |
| `train.match` · 全部匹配（父 scope） | 4 | 0.004903 |
| `match.cost_matrix` · 代价矩阵构造/CPU 传输（子 scope） | 4 | 0.002047 |
| `match.hungarian` · Hungarian（子 scope） | 4 | 0.000695 |
| `match.matched_recompute` · 匹配重算（子 scope） | 4 | 0.002041 |
| `train.loss_reduce` · 监督损失归约 | 4 | 0.000751 |
| `train.backward` · 普通反向 | 4 | 22.682058 |
| `train.adamw` · 样本平均、裁剪、AdamW | 1 | 0.665205 |
| `train.weight_ema` · Weight EMA | 1 | 0.378688 |

数据等待是消费者等待时间，不是完整数据解析/采样耗时；CPU 区间的 cost_matrix 也不能代表 GPU D2H 代价。匹配的 N=1/2 过小，不能推断工业长 N 矩阵效率。未额外启用 SDPA profiler，未把算子类型或 GPU kernel 时长推测为实测。最终真实 CLI 新摘要已显示上述资源和 CPU n/a，退出 0。初测与最终完整 update 的实际 draw、样本 N、窗口 loss、grad_norm 与 LR 相同；不是 GPU 加速证据，也不外推训练收敛。

### 目标环境仍需完成的资源观察

在真实目标 GPU 与代表性数据库中，先配置正式 `config.yaml` 的 `data.database`，保留正式 AMP/模型/8192 点/batch/accum/checkpoint 等，再按 README 以新输出目录运行：

```powershell
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --skip-generation --output "runs/diag_default_001"
& $py diagnose.py train --config "config.yaml" --device cuda:0 --ema-device cuda:0 --updates 1 --timeout-seconds 120 --output "runs/diag_default_generation_001"
```

第一项记录完整 update 的真实 allocator 分配/保留基线和峰值、CPU host 与 GPU stream 资源；第二项独立观察有运行保护的 raw 生成，不能以参考 N 终止。固定评价时间在 R79 正式短训练观察；真实长 TXT/JSON、worker RSS/缓存命中在目标实机观察。若代表性工业 N 出现 OOM 或实测热路径缺陷，依据实际原因修复，不降正式模型/精度、不截断历史。所有未完成项集中于 `DEFERRED_VALIDATION.md`，无需用户本轮重跑。R77 人工变长学习证据保留在输入 Git 提交；本轮不重新训练该小库。

下一轮：**R79 / EC-429 / v4.1.429**（短正式训练与部署可用性）。最后 R80 / EC-430 收口，不扩展计划。本轮运行临时目录、日志和未发布的训练状态不进入完整源码包，实际结果摘录保存在本报告。
