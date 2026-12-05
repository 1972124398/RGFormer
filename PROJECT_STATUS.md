# RGFormer 最终工程状态 · v4.1.430 / EC-430

- 原计划 R01–R80 / EC-351–430 已结束，输入 EC-429 Git `bfa83cb1e68a1077da825e4a1154ba6d5853129e`。
- 正式规范：`RGFormer_DESIGN_v4.1.1.md`、`RGFormer_DATA_SPEC_v1.1.1.md`；默认生产 `config.yaml` 原样保留。
- **软件状态：A · 代码就绪，目标实机待验证**
- 下一步：按 README 和唯一活动 `DEFERRED_VALIDATION.md` 进行目标实机统一联调；不自动开启 EC-431。

## 可用功能与实际证据

| 工作流 | 已有实际结果 | 不能据此认定 |
|---|---|---|
| 正常 CPU 整网训练、正式权重、独立部署（R75、R79） | R75 原 smoke 完成 2 update/4 draw；R79 生产 TrainingEngine + CheckpointWriter 完成独立三对象 CPU 120 update/120 draw/backward，3 次完整 K=3 raw 评价，真实 last@120/best@80；两权重移名严格加载、独立评价、正常 EOS 和 JSON/PLY 写出。 | R79 正式 train CLI 因 TensorBoard 缺失在 update=0 退出；R75 的缺依赖测试记录器不是真实 event。目标 CUDA CLI 未通过环境实测。 |
| S=1 人工学习（R76） | 100 次实际 CPU FP32 更新；@40/60/80/100 自主 1 板正常 EOS，C/Q/F=1/1/1。 | 真实工业学习、泛化、目标 GPU 性能。 |
| 变长人工三对象（R77） | 独立 360-update CPU 诊断；末次 3/3 非空 EOS，预测 N=1/2/2 均正确，mean C/Q/F=0.974359/1/0.986667，归一化距离 0.001345786。 | 真实配对拟合及全几何质量；第三对象覆盖率非满分。 |
| 原默认容量（R78） | 33,642,375 参数、8192 采样槽、BF16、batch=1/accum=4、全部 checkpoint，CPU 实际 4 draw/backward、1 AdamW/EMA，35.111 秒，loss=0.424757，grad_norm=0.365355。 | 实际有效点仅 3–100、N=1/2；不能外推工业长历史或 GPU 资源。 |
| 独立短正式预算（R79） | 120-update 三对象完整固定评价三次均 3/3 非空 EOS，但 mean F=0、双板对象少板；best@80 为真实选优，不代表学习成功。 | 不以 best/EOS 或有限 loss 宣称实际工业训练收敛。 |

R80 不改变模型数学、训练/生成/评价规则、checkpoint schema、默认配置或数据契约。最终现有环境回归：首次完整执行 542 项（234.974 秒），528 通过、12 跳过、2 项旧 CLI 替身错误；修正后两项单独复测均通过（0.061 秒）。最终 530 项有通过证据、12 项环境跳过；未重新整套运行，不宣称一次完整全绿。五个 CLI `--version` 真实退出 0；从独立工作目录运行 CPU JSON 样例并导出参考 PLY，实际 C/Q/F=1/1/1、距离 0。

## 阻塞与边界

当前 Linux/Python 3.13.5/Torch 2.10.0+cpu，缺目标 Windows/CUDA、真实 TensorBoard、第三方 plyfile 和工业数据库。真实 CUDA BF16 运行、Windows 供数、真实少量对象学习、原默认容量显存和长 N、完整正式日志/第三方 PLY、真实短训与部署集中待验。软件安装并能训练不等于已经学会，最终工业质量必须来自实训。若实机发现具体核心功能/资源阻塞，按实测问题修复，不把代码缺陷交由用户自行补写。

历次真实证据见 Git：R75 `5dab98a`、R76 `6324376`、R77 `937f564`、R78 `38a4874`、R79 `bfa83cb` 的 `CONSTRUCTION_REPORT.md`。R80 实际结果见本包 `CONSTRUCTION_REPORT.md`。
