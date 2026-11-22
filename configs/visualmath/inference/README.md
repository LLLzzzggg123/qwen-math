# 基线与推理配置

## SFT B 对 Train 的生成诊断

[推荐 Batch 16 诊断配置](llamafactory_m3cot_v2_b_r16_train_b16_4b.yaml) 加载原始 4B 与实验 B 的
SFT adapter，对 v2 原始 Train 的全部 812 条生成回答，用于后续 DPO 候选题筛选。
`eval_dataset: m3cot_math_cot_v2_train` 表示把训练题送入预测接口；
`do_train: false`，不会进行参数更新。未读取 Validation/Test，参考推理不作为生成输入。

与 B 的 test 预测共用 `qwen3_vl_nothink`、完整 context、贪婪生成，Batch 提高到 16；
最大新生成 4096 Token、预处理长度 4096、图像预算 589824/1024。
在 GPU 2 空闲时运行以下单行命令；本次配置准备不自动启动：

```bash
CUDA_VISIBLE_DEVICES=2 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/inference/llamafactory_m3cot_v2_b_r16_train_b16_4b.yaml
```

输出：`results/visualmath/sft/m3cot/llamafactory_v2_b_r16_out4096_b16_train_diagnostic/`，共 51 批。
原 [Batch 4 配置](llamafactory_m3cot_v2_b_r16_train_4b.yaml) 与原输出路径保留作回退。
Batch 16 与 Batch 4 配置仅批量大小及输出目录不同，CPU 输入检查沿用相同协议。
GPU 3 实测同一组 16 条最长输入、每题强制生成 128 Token：Batch 4/8/16 吞吐
约 73.3/132.3/192.0 Token/s，PyTorch 峰值已分配显存约 9.04/9.81/11.34 GiB。
这是短生成性能探测，不是数学评测或完整 4096 Token 压力测试；长输出还会增加 KV Cache，
且真实题目长度不一，不能据此承诺全量同比加速。证据与探测代码位于
`results/visualmath/inference/llamafactory_sft_b_batch_probe/`。
逐题输出为 `generated_predictions.jsonl`；后处理仍需按 `FINAL_ANSWER` 规则判分，
默认 ROUGE/BLEU 不等于答案准确率。Train 准确率用于诊断，不作为泛化成绩。
默认预测仍不保存逐题真实生成长度/EOS，因此本轮只做错题初筛；疑似截断或重复输出
须另行确认，不直接当作数学负例。后续针对候选训练题采样时应记录这些信息。
CPU 生成输入和参考分离检查：`manifests/llamafactory-m3cot-v2-b-train-diagnostic-check.json`。
Batch 16 配置与探测记录：`manifests/llamafactory-m3cot-v2-b-train-b16-check.json`。

## 当前 v2 测试

使用完整 context 的 241 条原始数学 test，`qwen3_vl_nothink` 模板，
与 A/B 的训练输入格式一致。参考推理仅作标签，不输入生成过程。

- [实验 A：rank 8](llamafactory_m3cot_v2_a_r8_4b.yaml)
- [实验 B：rank 16](llamafactory_m3cot_v2_b_r16_4b.yaml)
- [原始 4B，v2 基线](llamafactory_m3cot_v2_original_4b.yaml)

三份配置仅 adapter 和输出目录不同：Batch 4、贪婪生成、最大新生成 4096 Token，
预处理长度 4096，图像像素上限/下限 589824/1024，seed 42。
A/B 加载各自顶层适配器（训练结束时保存的最佳验证 Loss 权重）；原始模型不加载适配器。
全部 `do_train: false`、`do_predict: true`，CLI 子命令仍为 `train`。

在两个独立终端分别运行 A、B，GPU 空闲时才启动；每条命令为一行：

```bash
CUDA_VISIBLE_DEVICES=2 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/inference/llamafactory_m3cot_v2_a_r8_4b.yaml
CUDA_VISIBLE_DEVICES=3 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/inference/llamafactory_m3cot_v2_b_r16_4b.yaml
```

要测相对原始模型的收益，在 GPU 2 空闲后重跑同协议原始模型，不直接使用旧 v1 成绩：

```bash
CUDA_VISIBLE_DEVICES=2 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/inference/llamafactory_m3cot_v2_original_4b.yaml
```

输出分别为 `results/visualmath/sft/m3cot/llamafactory_v2_{a_r8,b_r16}_out4096_b4_test/`
和 `results/visualmath/baseline/m3cot/llamafactory_v2_original_4b_out4096_b4_test/`。
请勿重复覆盖同名结果。`generated_predictions.jsonl` 保存逐题 prompt/predict/label；
默认 ROUGE/BLEU 不等于答案准确率，仍需按统一的 `FINAL_ANSWER` 外层选项规则后处理。
默认预测文件不记录逐题真实生成长度/EOS，因此截断率未知。
CPU 配置解析、完整输入与标签分离检查见 `manifests/llamafactory-m3cot-v2-predict-check.json`。

## 历史 v1 LlamaFactory 前后对照

- [原始 4B](llamafactory_m3cot_original_4b.yaml)
- [全量 SFT 后 4B](llamafactory_m3cot_sft_full_v1_4b.yaml)

两份配置除了 adapter 和输出目录外一致：241 道数学 test、有图输入、贪婪生成、
最大新生成 4096、预处理上限 4096、Batch 4、相同模板和图像预算，且明确不训练。
运行命令见 [测试集说明](../../../reports/llamafactory_m3cot_test.md)，
已完成的对照结果见 [报告](../../../reports/llamafactory_m3cot_full_v1_comparison_out4096_b4.md)。

## 手写与教学协议

[m3cot_baseline_v1.json](m3cot_baseline_v1.json) 是手写 M3CoT 入口的原始协议，
默认最大输出 1024、Batch 1；CLI 可覆盖并记录为独立实验。历史 2048 Token 的 2B/4B
报告已随逐题预测放入各自的 `results/visualmath/baseline/m3cot/original_*_out2048_b4_test/`。

[baseline_v1.json](baseline_v1.json) 用于原 Notebook 的 MathVista/MathVerse 跨来源教学评测。
它与当前 M3CoT/LlamaFactory 实验分开，不能混用成绩。两个入口的命令和本地判分边界见
[脚本说明](../../../scripts/visualmath/README.md)。图像预算、提示词和生成参数的选择应在验证数据上完成，
测试集只用于独立评测；推理性能研究的结果写入 `results/visualmath/inference/`。
