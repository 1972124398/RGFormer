# RGFormer 施工入口 · 施工方案 v4.1

## 当前基线

- 工程版本：`4.1.409`
- 当前生产基线：`EC-409`（历史功能基线 EC-350）
- 历史功能基线 Git commit：`05d1fa1b726ef958742b2fe87722c4c689797bdc`
- 本轮输入包 Git HEAD：`068d45eb8e374afa59129efd7f9193d34d4a6315` (EC-408).
- 最近完成：`R59 / EC-409 / v4.1.409`
- 下一轮：`R60 / EC-410 / v4.1.410`
- 唯一执行计划：`RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`

R01–R59 / EC-351–409 are complete at the planned code/task scope. R24 closed native FP32 N+1 supervision; R25 preserves fixed native AdamW groups and stage inheritance/reset; R26 uses actual sample averaging and native global L2 clipping. R27 removes post-step full-state scans; native step exceptions propagate before counters/EMA/evaluation/publication, with no rollback. R28 replaces Weight EMA precision recovery with native FP32 lerp, keeping warmup, global cadence, nonfloating copies, independent state/device/snapshots and stage inheritance. Ordinary rounding differences are intentional; retired extreme arithmetic is not pending validation. CPU smoke completed with EC-377-matching loss/grad_norm, and relevant training/evaluation/weight roundtrip tests passed; cross-device CUDA remains untested. R29 simplifies the native scalar LR schedule and detached window metric reduction, and uses actual stage budget counters; focused CPU tests and the real smoke update completed. R30 closes per-sample/batch and window resource ownership, failure identity, exception-frame cleanup and stage loader/worker lifetime. Nine focused CPU tests and a real smoke update completed. Target Windows/CUDA lifecycle remains pending. R31 shares initialization, device selection and run resource cleanup between formal training and diagnostics, preserves independent stage snapshots and the single model/EMA with optimizer inheritance/reset. 22 focused CPU tests and a real smoke update completed. R32 reuses validated stage objective coefficients, retains the separate necessary prediction/cost/loss/gradient boundaries and clears gradients before success records become visible. The reproducible S=1 sample_004 diagnostic uses the full smoke model and formal raw fixed evaluator; 100 real updates completed and raw nonempty autonomous EOS was observed at updates 40, 60, 80 and 100. This is training-sample learning evidence, not industrial generalization. R33 streams strict ASCII decimal XYZ rows into native NumPy FP32 conversion, checks converted finiteness in bounded blocks, preserves row order and shared reader semantics, and removes the obsolete pre-conversion FP64 magnitude gate. Ten focused CPU cases and a real smoke update passed. R34 shares one strict standard-library streaming JSON/schema path across full and compact records, FP32 training, and FP64 evaluation, with one contiguous ID interval plus an exact set. The historically useful numeric blocks, positive sizes, original column-axis rotation and validated failed-prediction count are preserved; 45 focused CPU cases and a real smoke update passed. Actual large irregular-reference resource use remains pending. R35 uses direct numeric floor keys, stable CPU/GPU sorting and ordinary nearest-center representatives, with first stable position for a distance tie and bounded CPU run work. The former packed keys and near-candidate precision recovery are retired. Fourteen focused CPU functional cases and a real EC-384-matching smoke update passed; real industrial sort resource use and CUDA remain pending. R36 shares single and batched capacity selection and zero-padded output, uses one independent device generator when sampling is needed, retains bounded CPU run discovery and shares stable complement ordinal mapping on CPU/GPU. Seventeen focused CPU functional cases and a real EC-385-matching smoke update passed. Target CUDA and actual industrial resources remain pending. R37 unifies opened-file cache lookup, admission and failure handling; cache ownership makes spawn start empty. The original separate LRU limits and independent tensor copies remain. Sparse large-CPU run boundaries now merge two ordered streams directly into the outputs, and representative reduction carries just the minimum of the crossing run between blocks. Twenty-three focused CPU functional cases, including actual large files and Linux spawn, and a real EC-386-matching smoke update passed. Real industrial cache hit rates/RSS/throughput and target Windows/CUDA remain pending. R38 reuses the initial read-only metadata connection, shares its connection-open validation with reopened readers, and gives evaluation a disconnected reader bound to the original snapshot. Training and evaluation share only sampling settings and adapters; evaluation allocates no training LRU and keeps FP64 references. Selected training read failures retain sample identity. The existing primary-key-only lookup, exact replacement budget, fixed identities, independent RNG, ordered list collate and process-local ownership remain. Twenty-four focused CPU functional cases ultimately passed, including real Linux spawn, and a real EC-387-matching CPU smoke update completed. Target Windows/CUDA and actual industrial data supply remain pending. See PROJECT_STATUS.md, CONSTRUCTION_REPORT.md and DEFERRED_VALIDATION.md.

R39 restores a shared chunked native FP32 cdist/topk query for GC and Observation interpolation. Default direct uses the native kernel without repair preflight or compensated ordering. Optional MM/auto retains only an ordinary close-distance cancellation guard before native topk, with bounded candidate coordinate work. Final source identities drive relative geometry and interpolation; masks, maximum-K prefixes, cross-set queries and real nonfinite rejection remain. Two-word distance keys and restored distance flags are retired. Twenty focused CPU functional cases ultimately passed and a real EC-388-matching CPU smoke update completed. Target CUDA and industrial capacity remain pending.

R40 uses native FP32 masked RMS, normalized-coordinate means and population covariance. Whole-sample midpoint Kth radius, inclusive masks, maximum-K prefixes, 12/15-channel statistics, EPS floor, eigvalsh and bounded static geometry reuse remain. Binary units and compensated mean/cross-moment repairs are retired. Twenty-one focused CPU cases passed, including real GC/checkpoint/BF16 and data order/RNG; the original SQLite two-sample AdamW/Weight EMA update matched EC-389 loss and grad norm. Target CUDA and industrial capacity/learning remain pending.

R41 restores the native split first affine in GC/CGC dynamic weights. The original weight views, FP32 W1-W2 subtraction, two live point banks per scale, chunked geometry projection, BF16 projections and FP32 additive sum with one bias remain. Dynamic-affine candidate scanning, exact cancellation repair and custom AD are removed. Shared group broadcasting, masked MLP continuation, empty-hidden output and checkpoint bank reuse remain. Nine focused CPU functional tests and an EC-390-matching real two-sample AdamW/Weight EMA update passed. Target CUDA/BF16, actual capacity and industrial learning remain pending.

R42 restores shared GC/CGC native FP32 tanh, masked endpoint difference and addcmul with broadcast spatial MLPs. Wide-difference bank preflight, selected exact products and custom message AD are removed; masks, ordinary first gradients, point-bank reuse, chunking and checkpoint remain. Fourteen focused CPU cases and a real EC-391-matching two-sample AdamW/Weight EMA update passed. Target CUDA/BF16 and industrial capacity/learning remain pending.

R43 restores native FP32 GC weight normalization: the cached exp(-0.5*(d/r)^2), learned sigmoid, real mask and EPS+sum(w) remain; ordinary normalized product-and-sum replaces the integer quotient and custom VJP/JVP repairs. Input and output masks isolate invalid weight lanes, zero-weight valid scales remain distinct from empty neighborhoods, and group broadcasting, chunking and checkpoint behavior are preserved. Fourteen focused CPU functional cases and a real EC-392-matching two-sample AdamW/Weight EMA update passed. Target CUDA/BF16, industrial learning and production capacity remain pending.

R44 restores native FP32 GC scale fusion: masked softmax and the ordinary weighted sum share one gate for the weighted aggregate and optional unweighted mean. The gate input supplies a read-only scale-message view, and the stats MLP's existing masks isolate empty rows without a second output mask. A valid empty-neighborhood anchor keeps its mapped center and output bias. PreparedNeighborhood is an ordered selection rather than a second cache; canonical scale metadata reuses the exact static neighbor count and the bounded descriptor cache is keyed by scale configuration and anchor block, independent of other scales' maximum K. Learned tensors remain live and uncached. Twenty-nine focused CPU functional cases and a real EC-393-matching two-sample AdamW/Weight EMA update passed. Target Windows/CUDA BF16, industrial capacity and learning remain pending. CGC migration remains R45–R46.

R45 consolidates live continuous geometry into chunked native FP32 key-minus-query delta, vector_norm, fixed-radius descriptors and a direct sum of squared normalized components. A single small radius/log bank serves each layer, including streaming fallback; repeated configured radii retain their order and independent learned scale modules. Small live banks retain the existing 1 MiB visible geometry budget; separate non-reentrant residual checkpoints receive an immutable bank built directly, without a temporary lazy geometry cache. Group sharing, updated U per layer, ordinary U gradients, parameters and chunking remain. Twelve focused CPU functional methods and an EC-394-matching real two-sample AdamW/Weight EMA update passed. Target CUDA/BF16, production capacity and industrial learning remain pending; CGC weighting/fusion migration remains R46.

R47 restores native FP32 Geometry EMA: mask-isolated A/B features, one valid-token count, masked mean and channel softmax per group, crossed dot products, independent learned group sigmoid scalars, complementary fusion and the existing full-channel projection. Both live feature branches and gate parameters use native autograd. Shared/independent weights, group bottlenecks, layer identity, zero-depth B identity, disabled identity and GC/CGC checkpoint/geometry interfaces remain. Geometry EMA-specific composite VJP and exact gate parameter recovery are retired; the remaining Observation Memory contraction and shared helper removal are scheduled for R48. Eleven focused CPU functional methods and a real EC-396-matching two-sample AdamW/Weight EMA update passed. Target Windows/CUDA BF16, production capacity and industrial learning remain pending.

R48 restores native FP32 masked softmax and weighted summation in Observation Memory. The fusion MLP's ordered concatenation also supplies the stage-message view. Exact source identity, inverse/zero-distance interpolation, missing/empty masks, independent coarse projection, type embeddings, optional normalization, static plan reuse and checkpointing remain. The last consumer of `_softmax_contraction.py` has migrated; the file and unused joint softmax/message/gate JVP/VJP repairs in `components.py` are deleted. The selected-product helper still used by Decoder spatial-dot tail geometry remains until its planned migration. Twenty-one directly related CPU functional methods passed, including real Encoder/Structure backward, BF16 and checkpoint; a real two-sample AdamW/Weight EMA update matched EC-397. Target CUDA/BF16, production capacity and industrial learning remain pending.

R49 simplifies spatial Attention to direct chunked FP32 query-minus-key displacement and Euclidean norm. A single static same-set distance cache retains complete original query blocks within the existing 1 MiB distance budget per ordered anchor set; an independently fitting short tail remains eligible. Full-descriptor tiers, mirrored segments, suffix rectangles and distance stitching are removed. Static geometry writes into the owned descriptor; live coordinates use native autograd without pair caching or detach. Fixed bank layouts, independent learned bias/K/V, full-key reads, empty-bank masks, query partition and checkpoint remain. Twenty focused CPU functional methods passed, including actual default-sized static distance preparation, live U updates, BF16 and checkpoint. A real two-sample AdamW/Weight EMA update matched EC-398. Target CUDA/BF16, actual capacity and industrial learning remain pending.

R50 uses one native SDPA policy for spatial and incremental history reads, without the special forward-AD math-backend dispatch. Training dropout and zero eval dropout share one call with is_causal=False; the incremental history is already the legal full prefix. Spatial bias dtype/layout, bool key masks, the empty-bank dummy, inactive queries, all-key query chunks, live U and the bounded static distances remain. SpatialAttention.project_kv owns live input masking, independent K/V, and the optional projection-only non-reentrant checkpoint for both ordinary and fixed reads. MemoryRead delegates; shared input preparation stays outside replay, frozen projections retain differentiable inputs, and each layer's two independent fixed banks are projected once per sequence forward and reused across all steps. Twenty-nine focused CPU functional methods passed; a real two-sample AdamW/Weight EMA update matched EC-399. Target CUDA/BF16, production capacity and industrial learning remain pending.

R51 consolidates maximum K and attention consumer counts into one immutable plan per contiguous equal-capacity anchor set, derived from registered GC/EMA, gate and attention branches. The local gate prepares only the largest-K density/RMS, and gate-only blocks do not prepare unused smaller scales. Residual/chunk checkpoint dispatch, repeated stage K checks, and redundant Stem/identity-transition padding masks are simplified without changing residual order, RNG, parameter registration, source identity or the geometry cache boundaries. The public YAML positive stage-depth rule is retained; zero-block behavior is exercised at the module boundary. A real two-sample CPU AdamW/Weight EMA update matched EC-400.

R52 writes each native KNN block directly to the final interpolation index/FP32 weight/validity plan. Final selected coordinates still determine distances. Genuine zero-distance neighbors exclusively share equal weights; positive rows use min(d)/d with no epsilon, and only empty rows need a unit normalization denominator. Fine-source features are gathered by their actual saved identities before their tokenwise affine; coarse sampling remains independently seeded with its own projection. Cross-level message blocks gather only selected features and the actual source mask, excluding zero-weight lanes before the native FP32 weighted sum without copying the whole projected bank. Shared static plans retain exact source-object identity, and the concatenated output positions/mask are constructed once outside replay. Type embeddings, optional LayerNorm, all-stage fusion and parameter registration remain. Twenty-two focused CPU functional methods passed (one CUDA case skipped); a real two-sample AdamW/Weight EMA update matched EC-401 loss and grad norm. Target Windows/CUDA BF16, production capacity and industrial learning remain pending.

R53 unifies eager and split-checkpoint StructureLayer execution in one local CGC/CA/EMA, observation cross-read, pre-CGC/self-attention/post-CGC, FFN and FP32 reference-update order. The registered CGC/EMA banks determine actual geometry consumers; no CGC means no radius or descriptor preparation. Single-consumer and large layers retain whole-layer streaming, and budget-eligible multi-consumer layers retain immutable, live per-layer geometry for split replay. The Structure Encoder prepares fixed observation keys and masked features once for any positive layer count, reuses the latter for the initial FP32 masked mean and the independent K/V affines (including the owning model’s shared input), and passes one cross-active mask across layers and replay. Pre-normalization isolation remains; attention and gate already mask their own affine inputs. Zero-layer initialization and active zero-depth CA/EMA remain legal at the module boundary. Every layer uses its own current U, every observation read covers all keys, and no learned projections, geometry or gradients are cached across changing references. Fourteen focused CPU functional methods passed, and the real two-sample AdamW/Weight EMA update matched EC-402 loss and grad norm. Target CUDA/BF16, production capacity and industrial learning remain pending.

R54 restores the direct native FP32 seven-channel history relation: center displacement, vector_norm, and three absolute normal projections. The last center-subtraction low-word consumer has migrated; the obsolete dot-tail recovery, selected-product AD helpers and _fp32_words.py are removed. The existing fixed 12-channel history geometry, shared corner MLP and mean/max, post-pooling dropout, dynamic odd-width sinusoidal positions, independent BOS and per-layer relation MLPs remain. Each ADD builds one live full-prefix relation shared across layers, with optional non-reentrant replay; the disabled branch builds none. Twenty-three focused CPU functional methods passed, and the real two-sample AdamW/Weight EMA update matched EC-403 loss and grad norm. Target Windows/CUDA BF16, production capacity and industrial learning remain pending.

R55 resolves the fixed incremental cache layout once at Decoder construction and checks necessary caller metadata at the outer step boundary without traversing convolution modules per layer/step. BOS uses native left padding; later causal units concatenate the live input and retain an independent input suffix. Width-one caches remain genuinely empty. Both fixed key layouts and branch-active masks are shared across layers outside checkpoint replay, retaining pre-normalization isolation and removing the redundant post-norm mask already enforced by the consumers. Six residuals, Structure before Observation, independent parameters, full live K/V prefixes, dropout order and complete cross-step gradients remain. Twenty-three focused CPU functional methods passed; a real two-sample AdamW/Weight EMA update matched EC-404 loss and grad norm. Target CUDA/BF16, production capacity and industrial learning remain pending.

R57 统一 CPU 评价四字段形状定义，保留原始 FP64 reference、生成 CPU FP32 snapshot 的逐 ADD 直接提升、独立最终数组及原合法性/取消边界。参考直径恢复为原生 FP64 相对中面四角、中心差与局部角点差相加、nested hypot 和真实最大值；厚度不参与尺度。移除层次 bounds、双路径角点排序/流式重建及直径专用 tiny norm 恢复；保留一次线性 offset bank、稳定空间排序、简单保守的分块上界筛选、实际端点块 lower bound 和不超过 65,536 对的直接搜索块，每行上界最多 256 块，角点准备每次最多 4096 板。真实非有限或非正直径仍拒绝，未改变表面/材料积分或评价分母。26 项直接 CPU 功能方法通过；700 块一般旋转板的独立全角点对照与 4099 块解析板件、固定评价和独立 JSON 调用完成。同环境三组合成参考的 EC-406/407 直径一致；实际工业超大参考的线性 bank RSS、flat broad-phase 与总评价时间待统一实测。

R56 unifies standalone and full-model encoding in one encode_memories path, including the FP32 point/bool mask boundary, observation and structure banks, and optional fixed Decoder K/V. The actual two attention consumers share live observation mask metadata, needed FP32 coordinates and sanitized features; a bias-disabled reader receives mask-only metadata. Runtime uses the complete formal configuration validator and owns independent scalar mapping shells. The three checkpoint switches remain independent and frozen children can replay live inputs under the root training mode. Five independently named heads preserve registration, initialization order, FP32 final affines, the 12-channel geometry raw layout and separate EOS. Eighteen focused CPU functional methods ultimately passed (one CUDA skip); the actual EC-405 smoke state strict-loaded all 1,387 entries, and the unchanged default model constructed with 33,642,375 parameters. A real two-sample AdamW/Weight EMA update matched EC-405. The original R32 independent S=1 artificial sample completed 100 real updates and produced one plate with autonomous EOS and C/Q/F=1 at updates 40/60/80/100; final mean distance 1.500736103e-05 versus R32 1.501513878e-05. No material regression was observed in this diagnostic. Target CUDA, default-capacity execution, real industrial learning and deployment remain pending.


R58 restores the shared native FP64 source-local transform (c_s-c_t) @ R_t + p @ (R_s.T @ R_t). Exactly shared/opposite stored axes retain their orthonormal-frame identities without snapping nearby axes. Original FP64 references and local offsets remain separate from absolute world positions. Surface scoring uses clamped planar box residuals and the signed normal with nested hypot; solid membership uses all three signed box residuals <= 0. One coordinate workspace is translated and reused in place. The surface and material banks now contain only center_local, relative and half; dyadic dot recovery, transform/face residual words and integer tiny norm recovery are retired. Existing conservative search policies, pair budgets, area/material integration, failure/cancellation and inclusive tolerance remain; R59–R62 retain their own search and integration tasks and PLY still uses its independent FP64 helper until R69. The full geometry evaluation module (113 CPU methods) and five fixed evaluation consumer methods passed on the final EC-408 code. No training rerun or industrial-capacity claim is made.

R59 uses one per-source linear FP64 transform bank, one conservative target-local AABB lower bound, and bounded exact rectangle-distance slabs. A real seed supplies point-wise upper bounds; only strict non-improvers may be rejected. Large queries with many small rectangles reuse the same screen on disjoint flat spatial tiles. Equality and uncertain ranges remain exact candidates. Recursive candidate trees, upper/lower bands, and eager/streamed LRU variants are retired. The default g=16 1,024-by-1,024 synthetic direction and broad-source/rotated/overlapping comparisons completed; 93 CPU evaluation methods passed. The formal FP64 distances, integration, material search, training, and public interfaces are unchanged. Real industrial end-to-end evaluation time/RSS and target deployment/learning remain pending.

## 必读顺序

1. 本文件：施工入口和不可改变的边界。
2. `RGFormer_CONSTRUCTION_PLAN_v4.1_80_ROUNDS.md`：唯一施工计划，覆盖 R01–R80。
3. `RGFormer_DESIGN_v4.1.1.md`：模型、数学、训练、评价、生成和部署的正式依据。
4. `RGFormer_DATA_SPEC_v1.1.1.md`：数据格式、数据库和双方责任的正式契约。
5. `README.md`：安装、配置和实际运行入口。
6. `PROJECT_STATUS.md`、`CONSTRUCTION_REPORT.md`、`DEFERRED_VALIDATION.md`：当前状态、近期证据和真正待验事项。

发生冲突时，DESIGN 与 DATA_SPEC 是技术规范；本施工方案规定重构组织与取舍边界，不替代正式数学定义。

## 施工目标

把已有完整功能的 RGFormer 整理成正常、简洁、高效、可实际训练的项目。施工重点依次是：

- 正式模型数学与正常一阶梯度正确。
- 实际完成前向、N+1 自回归监督、反向和 AdamW 更新。
- 尽早验证单样本学习、EOS 和少量真实对象的几何学习。
- 控制真实计算、内存和数据供应成本。
- 训练、评价、权重保存、独立推理和结果导出形成可用闭环。
- 代码直接、容易理解和维护，不建立第二套生产后端。

## 必须保留的技术边界

- 保留正式网络架构、层数、宽度、参数归属、可选模块和正式默认配置。
- 保留 GC/CGC/GRC、Geometry EMA、Observation/Structure 双记忆、增量 Decoder 和完整跨步梯度。
- 保留 D4 等价几何、一次完整全局 Hungarian 匹配、匹配后可微重算，以及唯一的 Plate/EOS 监督目标。
- 保留 BF16 主干、FP32 关键几何/损失、CPU float64 评价及必要的安全分母、退化旋转、空 mask 和零距离处理。
- 保留正常 EOS 结束语义；不增加板件数上限，不强制 EOS，不把超时或异常伪装成正常结束。
- 保留只读 SQLite 主键读取、均匀有放回抽样、固定评价集合和数据方的 DATA_SPEC 职责。
- 保留有实际资源价值的分块、固定 K/V、激活 checkpoint、逐样本反向及有界缓存。
- 保持公开 CLI、配置字段、输出 schema 和兼容的 state_dict 参数键/形状；不擅自改变训练目标或数学语义。

## 精简原则

优先使用成熟 PyTorch、NumPy、SciPy 原生实现。对每项复杂实现只判断它是否由正式规范要求、是否解决正常训练问题、是否带来实际资源收益、是否保护真实数据或模型文件。均无实际价值的实现应删除或替换为直接公式。

重点退出极端浮点位级补偿、精确舍入后端、非必要 JVP/高阶梯度、自定义普通算子梯度、逐层重复检查、全库数据审查、每次优化器更新后的全面状态扫描和重复历史验证。

不要批量删除所有 `isfinite`、mask、异常处理或稳定分母。正常训练必需的数值稳定、边界检查、失败可见性和文件发布保护必须保留。不能以精简为由损害大型输入的真实资源能力。

## 每轮施工方式

- 一轮对话完成一个有实际价值的生产任务闭环；相关生产调用方和必要测试一起迁移。
- 只做能说明本轮功能正确的相关验证。不要把自动校验、测试数量、行数统计或报告篇幅作为施工成果。
- 缺少 CUDA、真实数据或依赖时，先完成可完成的代码；把准确的未运行事项及原因累计到 `DEFERRED_VALIDATION.md`。不伪造性能、学习效果、EOS 或测试结果。
- Increment the version after the planned EC task is actually completed, including an explicitly planned real training-baseline task such as R01; never create an empty EC.
- 每轮交付完整源码 ZIP，保留 Git 历史、正式规范、现行配置、核心测试和人工联调样例。
- 不把真实工业数据、模型权重、训练输出、临时日志、私人绝对路径或凭据放入施工包。
- 不执行远程仓库推送，不覆盖用户已有 run 或模型文件。

## R01 / EC-351 Completion Record

R01 / EC-351 is the planned baseline task and is now complete; the command below is retained for reproducibility.

按施工方案 §6 和 §7.2，优先用现有 `diagnose.py` 建立一次真实完整 optimizer update 基线。当前可用 CPU 环境可使用：

```powershell
python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"
```

The actual sample identities, configuration, update, loss, grad_norm and environment are recorded below. Generation was intentionally skipped; the later R32 single-sample learning has its own record; R56 repeated the R32 learning diagnostic successfully; proceed with R60–R80 according to the plan.

### Actual R01 result

- Command: `python diagnose.py train --config "configs/smoke.yaml" --device cpu --ema-device cpu --updates 1 --skip-generation --output "runs/diag_r01"`.
- Result: `performance.json` reported `status=completed`; one optimizer update completed across two micro-batches and two sample draws.
- Samples: `sample_004` (64 valid points, 1 reference plate) and `sample_005` (3 valid points, 2 reference plates).
- Metrics: total loss `0.4004482925`; Plate `0.2877392918`; EOS `1.1270900369`; grad norm `0.2804075480`.
- AdamW step executed; Weight EMA updated. Update interval: `2.414 s` on CPU.
- Generation was intentionally skipped. This is a real update baseline, not evidence of EOS learning, convergence, CUDA performance or production-capacity readiness.

## 历史资料

本次清理的旧施工方案、审查清单、累计历史报告和包检查材料不再放在活动根目录。原 Git 历史完整保留，需要追溯时从 Git 历史查看，不再把旧日志复制进每个新施工包。
