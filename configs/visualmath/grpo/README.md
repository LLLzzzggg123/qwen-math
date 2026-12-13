# GRPO 配置

## 重复惩罚实验

[REPETITION.md](REPETITION.md) 记录 GPU 3 的独立完整 epoch 对照：同一 SFT B 起点，
新增 4-gram 重复惩罚，`R=answer_reward-0.1*重复比例`，保留正确性与总奖励分项。
GPU 2 原训练不变；运行进度和检查点按各自 run-name 保存。

## 正式训练入口

使用 `envs/vlm-rl/bin/python` 运行 [train_grpo.py](../../../scripts/visualmath/train_grpo.py)，
参数集中在 [m3cot_b_r16.json](m3cot_b_r16.json)，奖励定义在
[ms_swift_plugin.py](../../../src/visualmath/rewards/ms_swift_plugin.py)。
不需要激活或修改 LlamaFactory 环境。本入口仅支持单进程、单卡、Transformers Rollout。
`--gpu` 是物理编号；进入进程后只看到 `cuda:0`。若同一卡仍开着 4B Notebook，先关闭/重启其内核释放显存。

在任意工作目录执行以下**单行命令**即可。

先做 3 步真实 GPU 短检查，跳过生成式 Validation；仍从完整 Train 题池采样：

```bash
/data/lzg/llm-practise/envs/vlm-rl/bin/python /data/lzg/llm-practise/scripts/visualmath/train_grpo.py --gpu 2 --max-steps 3 --skip-validation --run-name m3cot_b_grpo_smoke_v1
```

检查没有 OOM、Reward/梯度有限、参考冻结和参数日志正常后，新开完整 812 条、1 epoch 实验：

```bash
/data/lzg/llm-practise/envs/vlm-rl/bin/python /data/lzg/llm-practise/scripts/visualmath/train_grpo.py --gpu 2 --run-name m3cot_b_grpo_full_v1
```

这两次都从 SFT B 开始，第二次不自动接上 Smoke。名称已使用时请换成 `v2` 等新名称。
长任务可在自己已有的持久终端会话中执行，保持终端连接。本脚本不后台自启或自动监控。

### Batch=2 候选：先比较速度

[m3cot_b_r16_b2.json](m3cot_b_r16_b2.json) 仅把训练 Batch 从 1 改成 2、累积从 4 改成 2。
G 和 generation_batch_size 仍为 4，有效回答数/次更新仍为 4；学习率、奖励、长度等不变。
候选配置不会作用于已经启动的任务。显存与速度需要实际 GPU 检查，不能保证加速两倍。
若 GPU 3 空闲，可保留 GPU 2 当前训练，在 GPU 3 做同样 seed 的 3 步短检查：

```bash
/data/lzg/llm-practise/envs/vlm-rl/bin/python /data/lzg/llm-practise/scripts/visualmath/train_grpo.py --config /data/lzg/llm-practise/configs/visualmath/grpo/m3cot_b_r16_b2.json --gpu 3 --max-steps 3 --skip-validation --run-name m3cot_b_grpo_b2_smoke_v1
```

比较两份 Smoke 的 `metrics.jsonl` 中 step_time、峰值显存及实际生成长度。
短检查可能未覆盖最长输出，不能只按短回答的显存判断全量运行绝不会 OOM。
当前正式脚本的恢复检查不允许改变 Batch/累积；不要直接把此配置用于恢复旧 Batch=1 检查点。
如要在保留已有进度的同时改变 Batch，需要另行核验并改造恢复逻辑。

### 单独关闭梯度检查点测速

[m3cot_b_r16_no_gc.json](m3cot_b_r16_no_gc.json) 只把 `gradient_checkpointing` 改为 false，
仍是 Batch=1、累积=4、G=4。它避免反向时重算部分前向，代价是保存更多激活、占用更多显存。
不能只凭原配置的空闲显存保证长回答不会 OOM，也不能保证端到端有明显提速。
可在空闲 GPU 3 上跑三步与原 Smoke 对比，当前全量任务保持运行：

```bash
/data/lzg/llm-practise/envs/vlm-rl/bin/python /data/lzg/llm-practise/scripts/visualmath/train_grpo.py --config /data/lzg/llm-practise/configs/visualmath/grpo/m3cot_b_r16_no_gc.json --gpu 3 --max-steps 3 --skip-validation --run-name m3cot_b_grpo_no_gc_smoke_v1
```

此测试只比较短 Smoke；正式采用前仍需覆盖接近输出预算的长 Train 回答。
若 Batch 与检查点两项测试均无明显收益，应分段计时确认采样占比，再评估 vLLM server 与策略同步。

| 参数 | 默认及含义 |
| --- | --- |
| 起点与参考 | 原始 4B + SFT B；策略继续训练，KL 参考始终是冻结 B |
| 数据 | 全部 812 Train，独立 112 Validation；不读取 Test |
| LoRA | 沿用 B 的 rank 16 / alpha 32 / dropout 0，仅语言 7 类线性投影 |
| 精度 | 基础权重 BF16；两份 adapter 从文件重新载入 FP32，保证初始值一致 |
| 每题回答 G | 4，temperature=0.8 / top_p=0.9 / top_k=20 |
| Batch / 累积 | 1 / 4，generation_batch_size=4，每次优化使用同题 4 份回答 |
| 训练量 | 1 epoch；默认约 812 个 optimizer step，以框架实际进度为准 |
| 学习率 | 1e-6，constant，无 warmup，AdamW，梯度裁剪 1.0 |
| GRPO | 标准 token ratio + group Advantage，beta=0.04，epsilon=0.2，num_iterations=1 |
| 长度 | 回答上限 2048，总长 4096；图像像素预算 589824 / 1024 |
| 截断 | 记录 finish_reason；overlong_filter=true，截断回答的训练 Loss 被 Mask |
| 验证 | 每个 epoch 一次，112 题各采样 4 份，eval batch=4，无参数更新 |
| 保存 | 每 100 步及末步保存检查点，最多保留 3 份；另存最终策略 adapter |

G 指 completion 数，不是不同题目数。扩大有效题目 Batch 或使用双卡 vLLM 前，应先看这轮实际吞吐和显存。
若某组全部同分，优势为零，正式循环会继续；不会像教学页那样交互中止，也不会人为制造正奖励。
截断回答不参与 Loss，但仍保留奖励日志；组内归一仍基于这一组的全部奖励。
若四份都截断，可能得到零梯度及部分无有效 Token 的指标，应提高输出预算后**新开实验**，不能宣称模型已经有效学习。
`changed_policy_tensors=0` 只表示没有观测到参数变化，即使任务正常结束也不能当作学习成功。

脚本会先验证全部图片、数据字段和真实图文 Prompt 长度，超预算报错，不静默截掉输入。
当前实际最大 Prompt：Train 792、Validation 789 Token；2048 输出预算能够放进 4096。
ms-swift 此版本只允许 GRPO `truncation_strategy=left/delete`，配置选择 left，但通过预检保证本批输入不触发截断。
GRPO 的在线回答就是优化动作；原始 rationale 留在原 SFT 文件中供复核，不作为在线 Prompt 或本轮交叉熵目标。

## 日志和权重

每次运行创建两个新目录：

- `results/visualmath/grpo/<run-name>/`：`metrics.jsonl`（Loss、Reward、KL、Clip、梯度范数、显存）、
  `rollouts.jsonl`（所有训练/验证回答、真实 Token IDs、结束原因、解析选项、奖励、Advantage）、
  `rollout_groups.jsonl`（同分组统计）、`parameter_audit.json`、`status.json`。
  同时保存 `resolved_config.json`、模型/adapter/代码校验信息、数据 ID/划分及 `preflight.json`。
- `models/adapters/visualmath/grpo/<run-name>/`：官方 `logging.jsonl`、`args.json`、
  `checkpoint-N/`（包含优化器/调度器/随机状态）和 `final_adapter/`。

`final_adapter/` 接回**原始 Qwen3-VL-4B**使用，它已包含 SFT B 与本轮 GRPO 的结果，不再叠加旧 B。
最终保存的是最后一步策略，不按 GRPO eval_loss 选“最好的解题模型”。
Validation 的 `eval_reward` 是带随机采样的选项奖励，不等于此前 241 题 Test 的贪婪准确率。
本次先看 Reward、解析/截断、同分组比例、KL、梯度及参数变化；Loss 不要求单调下降。
后续用固定模板、图像预算与 4096 输出上限，单独做 SFT B/GRPO 的 Validation 贪婪对照。

恢复中断实验时，指定旧检查点与**新的** run-name，例如：

```bash
/data/lzg/llm-practise/envs/vlm-rl/bin/python /data/lzg/llm-practise/scripts/visualmath/train_grpo.py --gpu 2 --run-name m3cot_b_grpo_full_v1_resume --resume-from-checkpoint /data/lzg/llm-practise/models/adapters/visualmath/grpo/m3cot_b_grpo_full_v1/checkpoint-100
```

会恢复优化器/调度器/step，参考仍是初始 SFT B；脚本核对原 run 的数据 ID、顺序与关键参数。
小样本实验恢复时保留同样的 `--max-train-samples`。
可选 `--max-train-samples 128` 做 Pilot；默认完整训练不抽子集。
`--prepare-only --run-name <新名称>` 仅做 CPU 数据/奖励/模板检查，不载入模型权重。

发布检查使用真实图片、分词器和 ms-swift，在微型随机 Qwen3-VL 的 CPU 上验证了正式循环、Validation、
检查点保存和恢复；随机模型全错且截断，只验证流程，不声称有效学习或真实 4B GPU 性能。
证据在 `manifests/visualmath-grpo-script-check.json`；没有代为启动真实 4B GRPO，也未改动旧环境。

## 教学与扩展

实际训练配置与结果见 [GRPO A/B 全量训练报告](../../../reports/grpo_cpv_full_training_20261209.md)。
当前先用 [02_grpo_one_step.ipynb](../../../notebooks/visualmath/02_grpo_one_step.ipynb)
逐格完成最小教学更新，使用 `vlm-rl`，默认物理 GPU 3、单卡 Transformers Rollout。
Notebook 包含实际框架调用、手算核对、冻结参考及参数变化检查；已通过 CPU 微型模型集成检查。
计划从 SFT B 出发，先验证单卡最小更新，再做 GPU 2 训练 / GPU 3 Rollout、128 题 Pilot，
最后按验证结果决定扩展到 812 题。采用自定义严格选项奖励，Train/Validation/Test 保持独立。
已提供单卡正式训练脚本和配置；双卡 vLLM 尚待单独验收。未代为启动真实 4B GRPO，原环境与 SFT 产物保留。
