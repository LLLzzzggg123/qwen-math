# 原正确性奖励 GRPO：完整 epoch 的 Validation 结果

2026-11-03 核对：812 步训练及验证收尾已完成，504 个策略 LoRA 张量发生变化；
参考与基础权重最终检查通过。`final_adapter` 与 `checkpoint-812` 的 adapter 权重 SHA256 一致。

## 实际验证协议

原始 112 条 Validation，每题随机采样 4 份，共 448 份回答/轮；temperature=0.8，top_p=0.9，top_k=20，
最大新生成 2048，ms-swift Transformers 后端，严格 FINAL_ANSWER 外层选项判分。
这不是贪婪单次评测，也不是 pass@4，更不是 Test 准确率。

本版 ms-swift 的 `DefaultFlowCallbackNew.on_step_end` 在最后一步额外触发验证，
随后 `on_epoch_end` 又按 epoch 策略触发，导致对同一最终权重执行两遍随机验证。
没有额外优化器更新，不是两轮训练或两个模型；两次结果都保留，不择优展示。
源码依据：`repos/ms-swift/swift/trainers/patcher.py:DefaultFlowCallbackNew`。

| 指标 | 第一遍 | 额外重复的第二遍 |
| --- | --- | --- |
| 题数 | 112 | 112 |
| 回答数 | 448 | 448 |
| 最终选项正确 | 228 | 259 |
| 回答级正确奖励均值 | 50.89% | 57.81% |
| 答案解析成功 | 414/448（92.41%） | 426/448（95.09%） |
| 截断 | 34/448（7.59%） | 22/448（4.91%） |
| 平均生成长度 | 447.71 Token | 395.41 Token |
| GRPO eval_loss | -0.034561 | -0.032050 |
| eval KL | 0.004206 | 0.003675 |
| 耗时 | 7452 秒，约 2 小时 4 分 | 6028 秒，约 1 小时 40 分 |

合计 487/896 份回答正确，即 54.35%，只是两次重复随机采样的描述性合计，不表示 112 题的贪婪准确率。
两次奖励相差 6.92 个百分点，说明小数据集随机采样评估有明显波动；不能只挑 57.81% 宣称提升。

## 能否与之前 SFT B 比较

SFT B 在同 112 条 Validation 上保存的是 Teacher Forcing 交叉熵：

| SFT epoch | 验证交叉熵 |
| --- | --- |
| 1 | 0.502824 |
| 2 | 0.476732 |
| 3 | 0.474812 |

当前未找到 SFT B 在同 112 条、同采样协议上的生成正确率。
SFT 的交叉熵和 GRPO 的策略目标不是同一种 Loss，不能用 0.474812 与负的 GRPO eval_loss 计算改善比例。
已有 SFT B Test 52.70% 与 Train 51.72% 也不是这份 Validation 的基线。
因此目前无法给出可信的同协议 Validation 提升率。

## 当前执行的独立 Test

按用户授权，在空闲 GPU 2 用 LlamaFactory 评完整最终 adapter；
GPU 3 的重复惩罚训练继续。参数沿用已有 SFT B/checkpoint-200 Test：
qwen3_vl_nothink、完整 context、贪婪、最大新生成 4096、Batch 4、图像 589824/1024、seed 42。
只新增最终模型，复用 SFT B 的 127/241（52.70%）与第200步的 126/241（52.28%）。

配置：`configs/visualmath/inference/llamafactory_grpo_final_4b_test.yaml`。
日志：`outputs/logs/visualmath/grpo/final_test/evaluation.log`。
输出：`results/visualmath/grpo/eval/m3cot_final_out4096_b4_test/`。
完整逐题结果会严格判分、核对同题同 Prompt，并自动生成与两组旧结果的对照报告。
