# SFT 配置

当前主线是 LlamaFactory 对原始 rationale 加最终答案的过程监督。
全量数据为 812 条原始 train 数学题，另用原始 validation 的 112 条，不从测试集调参。
当前 v2 使用 `datasets/processed/visualmath/sft/llamafactory_cot_v2/`，保留非空 context 和原始元数据。
旧注册目录 `datasets/processed/visualmath/sft/llamafactory_cot/` 供 v1 结果追溯。
完整划分、实际训练参数和结果入口见 [SFT 数据说明](../../../reports/llamafactory_m3cot_cot.md)。

2026-10-28 的 v2 配置：A/B 已完成 3 epochs / 153 steps；C 保留为尚未执行的对照配置。

| 配置 | 学习率 | LoRA rank / alpha | 比较目的 |
| --- | --- | --- | --- |
| `llamafactory_m3cot_v2_a_r8.yaml` | 5e-5 | 8 / 16 | 修正后的新对照 |
| `llamafactory_m3cot_v2_b_r16.yaml` | 5e-5 | 16 / 32 | 相对 A，只改变 LoRA 容量，维持 alpha/r=2 |
| `llamafactory_m3cot_v2_c_lr2e-5.yaml` | 2e-5 | 8 / 16 | 相对 A，只降低学习率 |

共同设置：原始 4B Instruct 起训，不加载旧 LoRA；`qwen3_vl_nothink`、3 epochs、
cutoff 4096、每卡 batch 2、梯度累积 8、BF16、冻结视觉编码器与 projector。
`nothink` 仅取消模板自动添加的空 think 块，原始 rationale 继续作为完整监督正文。
每个 epoch 保存和验证，结束时加载验证 Loss 最低的 checkpoint，并保存到各自独立输出目录。
训练和验证注册表里只有 train/validation；test 在 `datasets/processed/visualmath/eval/llamafactory_v2/` 单独注册。

以下每条命令各为一行；A/B 可分别占用 GPU 2/3，C 等 A 完成后再启动：

```bash
CUDA_VISIBLE_DEVICES=2 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/sft/llamafactory_m3cot_v2_a_r8.yaml
CUDA_VISIBLE_DEVICES=3 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/sft/llamafactory_m3cot_v2_b_r16.yaml
CUDA_VISIBLE_DEVICES=2 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/sft/llamafactory_m3cot_v2_c_lr2e-5.yaml
```

比较 B/C 与 A，以验证集筛选参数。A 同时修复输入与模板，相对 v1 的变化不属于单因素消融。
后续最终评测须为原始模型和适配器统一使用 v2 完整输入与同一模板，不直接拼接旧 v1 测试分数。
CPU 数据、配置解析与实际 Loss Mask 验证证据：`manifests/llamafactory-m3cot-v2-check.json`。
数据注册入口：`src/visualmath/data/register_m3cot_v2.py`；已生成的目录禁止覆盖。

v1 实际训练参数保存在
`models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/training_args.yaml`。
独立复现实验须换输出目录、清空检查点路径，防止自动续接旧任务。

手写 `scripts/visualmath/train_sft.py` 保留作 Loss、Teacher Forcing、LoRA 和梯度学习入口，
支持 overfit32/sft500，目前仍是最终答案监督。它与主线的监督目标不同，使用方法和基线检查
边界见 [脚本说明](../../../scripts/visualmath/README.md)。
旧的 `datasets/processed/visualmath/sft/llamafactory/` 仍保留为仅答案对照。
