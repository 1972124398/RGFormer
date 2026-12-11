# 内置人工样例

所有点云和参考板件使用同一归一化坐标系；这些样例仅供数据接口、几何数学及软件功能联调，不代表工业扫描的规模、密度或质量要求。

## 配对快照

| 索引 | 样本 | 原始点数 | 参考板数 |
| ---: | --- | ---: | ---: |
| 0 | sample_001 | 8 | 1 |
| 1 | sample_002 | 8 | 2 |
| 2 | sample_003 | 1 | 1 |
| 3 | sample_004 | 100 | 1 |
| 4 | sample_005 | 3 | 2 |

上述五样本库为 `database/index.sqlite3`，全库共有 7 块参考板，厚度中位数 0.02。`../configs/smoke.yaml` 引用此库。`single_sample/index.sqlite3` 仅含 sample_004（中位数 0.025）；`variable_length/index.sqlite3` 依次引用 sample_004、sample_002、sample_005（全库 5 板，中位数 0.025）。详见 [变长样例说明](variable_length/README.md)。这些库的数据库 ID 是各自稳定快照标识；不要随意修改或在更换数据后沿用。它们重叠引用同一组人工原始对象，**不能互相作为真实独立泛化证据**。

真实输入点数始终为 TXT 实际记录数，不受 Stem Token 容量限制。人工 smoke 配置只有 16 个 Stem Token，100 点的 sample_004 仍完整参与首级学习。

## 已知几何对照

`geometry/cases.json` 给出解析期望；各预测 JSON 与同一 sample_001 参考配对。C/Q/F 和材料 IoU 的期望如下（材料开启）：

| 对照 | C/Q/F | 材料 IoU | 含义 |
| --- | --- | ---: | --- |
| identical | 1/1/1 | 1 | 相同板 |
| d4_equivalent | 1/1/1 | 1 | D4 等价板 |
| normal_offset | 0/0/0 | 0 | 法向错位 |
| empty_eos | 0/0/0 | 0 | 正常空 EOS，不具有几何质量 |
| timeout_partial | 0/0/0 | 0 | 非 EOS 失败，前缀不作为正常预测评分 |
| duplicate | 1/1/1 | 1 | 主体并集不变，额外重复另由原行重复诊断报告 |

在项目根目录，使用已安装依赖的 Python 执行：

```powershell
& $py evaluate.py --config "configs/smoke.yaml" --prediction "examples/geometry/predictions/identical.json" --reference "examples/database/references/sample_001.json" --export-reference --output "runs/geometry_example_001"
```

`$py` 是使用指南中虚拟环境的解释器路径。将预测文件名换为其他对照并使用新的输出目录即可比较。纯 JSON 评价不加载模型或数据库，不更新正式 best；几何期望不是训练结果。有限积分与误差定义见 [模型设计 §7](../docs/design.md#7-模型几何评价)。实际学习与真实小库准备见 [使用指南](../docs/training.md)。
