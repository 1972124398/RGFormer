# 真实数据接入与训练前检查

[数据规范](data-spec.md)定义 SQLite、XYZ TXT 和参考板件 JSON 的交付格式。[验证状态](validation.md)记录现行软件证据与尚待验收事项。

## 准备数据

- 准备正式训练 SQLite 快照及其引用的扫描 TXT、参考 JSON。扫描与参考使用同一归一化坐标系。把同一原始对象的扫描和增强样本分在同一个集合。
- 单独准备与训练原始对象及其增强隔离的验证快照并使用不同 database_id，在训练 YAML 设置 `data.validation_database`；固定评价实际来自验证库。省略或设为 null 时仅进行训练内固定评价，不宣称独立泛化。训练抽样及 h0 始终只来自 `data.database`。
- 从真实快照选 1–3 条代表性配对，包含原始点数较大、参考板数较多的实际对象。不存在固定原始点数或参考板数上限；`stem_point_chunk` 仅控制当前工作块。纸面规格无法提供 GPU 峰值；用代表性最重配对创建单对象小库，确保容量诊断每次都抽到它。

## 本机试跑

在源码根目录使用 Windows PowerShell 执行。先按 [训练与推理指南](training.md) 安装原生 Python 环境及依赖。以下使用同一解释器直接执行 CLI。所用正式模板为 `configs/large-8gb.yaml` 与 `configs/large-pilot.yaml`；两者使用同一大容量模型。只修改各自同目录下的本地副本，不覆盖正式模板。若该容量实测不适合目标设备，应选定其他可运行模型并同步调整短训与长训模型配置，不把大容量配置名称当作验收结论。已有环境时将 `$py` 改为实际解释器路径；PowerShell 的输出目录根据时间生成。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py train.py --version
~~~

1. 将真实最重配对的独立小库路径填入一份正式配置副本的 data.database。连续测两次更新以覆盖 AdamW 状态初始化及后续更新，检查实际 GPU allocator 峰值、整卡占用与 CPU/worker 提交内存；若选择 `configs/large-8gb.yaml`，须独立验证目标设备真实容量，该配置名称不是显存保证。整卡采样显存按总量减空闲量计算，资源结论仅适用于实际配置、输入及测量范围。同时测量全点索引、工作集及前反向峰值。

   ~~~powershell
   $tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
   Copy-Item "configs/large-8gb.yaml" "configs/capacity-$tag.local.yaml"
   # 将副本的 data.database 指向最重配对的独立小库（相对 configs/，或用绝对路径）
   # 仅做单库容量诊断时 data.validation_database 保持 null
   & $py diagnose.py train --config "configs/capacity-$tag.local.yaml" --updates 2 --skip-generation --output "runs/real_capacity_$tag"
   ~~~

2. 从 `configs/large-pilot.yaml` 创建本地短训副本，将真实训练快照填入 `data.database`，有独立验证库时同步填入 `data.validation_database`。模板试跑设为 24 次更新、48 次抽样，分别在第 12 和 24 次更新评价最多 8 件。检查 loss_plate、loss_eos、裁剪前梯度、EOS、板数、C/Q/F 和距离，记录未正常生成的样本。pilot 使用 raw 权重评价早期变化，训练仍维护 EMA。

   ~~~powershell
   Copy-Item "configs/large-pilot.yaml" "configs/training-pilot-$tag.local.yaml"
   # 编辑副本的数据库、实际模型/设备及资源设置；YAML 相对路径以 configs/ 为基准
   & $py train.py --config "configs/training-pilot-$tag.local.yaml" --output "runs/real_pilot_$tag"
   ~~~

3. 从 `configs/large-8gb.yaml` 创建本地长训副本，沿用短训验证过的快照和资源设置。模板预算为 6,000 次更新、12,000 次有放回抽样，每 400 次固定评价最多 16 件。用真实短训的单次更新时间和收敛趋势调整训练预算。last.pt 与 best.pt 用于部署和评价。中断后以原目录的完整 resume.pt 续训。

   ~~~powershell
   Copy-Item "configs/large-8gb.yaml" "configs/training-$tag.local.yaml"
   # 编辑副本的数据库、实际模型/设备、资源设置及正式预算
   & $py train.py --config "configs/training-$tag.local.yaml" --output "runs/real_training_$tag"
   ~~~

4. 在独立验证快照上评价长训权重，检查几何覆盖、漏板、多板、方向、尺寸及厚度。独立 checkpoint 评价使用权重保存的规则；优先通过 `--database` 明确指定验证库（也可使用外部 YAML 的 `data.database`），同一保存身份严格复用固定对象，其他库建立新 `external` 固定集合。使用 `last.pt` 时默认 raw，如要复核训练的 EMA 评价需显式加 `--weights ema`。

以上本地副本均不随源码交付；复制到 `configs/` 同目录可保持模板内相对路径语义。实际快照可用绝对路径或相对 `configs/` 的路径，CLI `--output` 则相对当前工作目录。新运行输出必须使用新目录。其他配置方式见 [训练与推理指南](training.md)。


## Windows/CUDA 联合资源验收

在目标官方 CUDA wheel、实际设备及同一选定正式模型上，用真实最大点数和最大参考板数对象（两者可能不是同一个对象）分别检查。先显式以 `num_workers: 0` 隔离编码/优化器资源，再以实际正式 worker/prefetch 配置执行完整读取、训练、固定评价、评价后下一 update 及周期恢复。记录：

- Windows 系统 commit/commit limit、主进程及 worker 的实际内存、进程退出、IPC/完整变长对象及页锁定资源；中文、空格、`#`、`%` 的本地路径和需要时普通 UNC 只读快照，实际文件系统的锁与权限。不要用 GPU 显存解释系统提交内存错误。
- 全点 XYZ 解析、排序/位置 run、完整成员布局、静态统计、块前向及反向重放的实际资源；对多个显式 `stem_point_chunk` 复验相同成员和完整学习，测量 GPU allocated/reserved 和实际整卡占用。前向分块不能推导后续 Token 网络或完整 N+1 历史激活上限。
- 正式训练窗口、原生 AdamW/EMA、固定评价 raw/EMA CPU 快照及 CPU 几何积分/匹配、同卷 checkpoint 发布和后续 loader 重建的联合峰值、耗时与成功状态。模型、优化器及分配器保留可能跨评价存在；各 scope 有重叠，不把分项峰值相加。
- FP32 和配置要求的原生 BF16、非当前可见 CUDA 设备、真实极薄/长尾对象、失败或取消后的资源释放与正式失败语义。真实数值/资源失败不以减少输入、改变精度、自动迁移设备或降低生成预算掩盖。

这些是待实机事项，不是预先保证的硬件容量或吞吐指标。其他软件功能与工业学习验收见 [验证状态](validation.md)。
