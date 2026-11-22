# VisualMath-RL 配置

`data_policy.yaml` 是数据使用边界的唯一有效配置；旧路径 `configs/visualmath_data_policy.yaml` 是兼容链接。`model/` 存模型快照引用，`inference/` 存计划中的基线协议。`sft/`、`dpo/`、`grpo/` 只在对应实现可以运行时加入可执行配置，避免把尚未验证的参数误认为训练命令。

训练配置需要同时固定模型 revision、数据映射版本、图像 token 上限、序列长度、随机种子及源码版本。禁止用 `MathVista` 或 `MathVerse` 的 testmini 选择参数。
