# RGFormer 0.1

- 使用说明见 README.md，当前版本验收见 PROJECT_STATUS.md，真实数据待验事项见 DEFERRED_VALIDATION.md。
- 正式接口由 RGFormer_DESIGN_v4.1.1.md 与 RGFormer_DATA_SPEC_v1.1.1.md 定义。默认训练配置是 config.yaml，本机用 config.*.local.yaml 覆盖数据和资源参数。
- 回归入口为 python -m unittest -q test_core。按具体问题可以运行 tests 下相应模块。保留普通一阶训练、数据读取、CUDA BF16、评价、权重发布及独立推理的覆盖。
- 保持完整自回归历史梯度、N+1 自身预测监督、D4/Hungarian、原生 AdamW/Weight EMA、EOS 和失败语义。处理实际问题时沿用正式模型容量与输出约定。
- 使用真实运行记录区分样例拟合、代表性工业短训和独立泛化。真实数据、环境安装目录、日志及权重放在本地，源码发布包保留 Git 历史。
- EC-432 基线为 1911244。历史施工计划和施工报告可用 git show 从该提交读取。
