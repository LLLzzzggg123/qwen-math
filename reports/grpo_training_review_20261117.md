# GRPO逐轮训练过程、参数与曲线复盘

更新：2026-11-17。只读现有正式日志，不重新训练、不调用模型、不改变奖励或判分。

## 先说明图表在回答什么

本报告覆盖10个完整正式分支；Smoke、batch试探、Mask检查和Notebook练习另列清单。每组均从SFT B独立初始化，参考adapter固定为SFT B，并非沿表格顺序接力训练。
图表用于核对优化链路、奖励信号、参考漂移与生成预算。训练曲线不直接证明泛化提高。不同题池、Prompt与奖励权重的总Reward不能直接横比。

采用Python/matplotlib；全部原始步保留。浅线是原始值，深线是后向移动平均，窗口为本轮步数的5%（至少3步），起始窗口用已有记录。首/末20%是不同训练题与不同采样回答的描述统计，不是同题前后测。单seed，没有虚构置信区间或显著性。

## 实际共同参数

| 项目 | 实际配置 |
| --- | --- |
| 基础/起点/参考 | Qwen3-VL-4B-Instruct；策略和冻结参考均加载SFT B语言LoRA |
| LoRA | rank16 / alpha32 / dropout0；冻结基础权重、视觉塔和投影层 |
| 优化器 | AdamW Torch；LR=1e-6 constant；warmup=0；weight_decay=0；max_grad_norm=1 |
| GRPO | loss_type=grpo；组内奖励标准化；token级importance sampling；beta=.04；epsilon=.2；num_iterations=1 |
| 采样 | 每题4条回答G=4；generation_batch_size=4；temperature=.8；top_p=.9；top_k=20 |
| 更新batch | 单卡micro-batch=1，梯度累积4；实际每题4条回答，对应一组更新，不是4道独立新题 |
| 生成预算 | 最大新增2048，总长4096；入口设置IMAGE_MAX_TOKEN_NUM=576 / MIN=1，对应像素589824/1024 |
| 执行 | BF16基础权重；SDPA；gradient checkpointing；use_vllm=false，Transformers Rollout |
| 复现 | seed=data_seed=42；1epoch；训练题shuffle；logging_steps=1 |

不是采用后来Notebook的vLLM服务做这些GRPO Rollout。小batch与回答长度不齐、低并发生成及重计算共同影响耗时；本次不把历史不同运行的耗时当成严格吞吐消融。

## 各轮奖励、预算与最终成绩

C=严格外层答案正确性；I=内层数学结果/图内选项；V=固定视觉事实；P_word=重复4词比例；P_loop=词/字符/真实Token循环分的最大值；S=带原文依据、前提规则的固定检查点覆盖；E=未撤回关键错误。

| 实验 | 奖励 | Train/步数 | Prompt | 截断Loss过滤 | 保存步距/保留上限 | 241Test |
| --- | --- | --- | --- | --- | --- | --- |
| R0 仅正确性 | C | 812/812 | 原v2 | True | 100/3 | 119/241（49.38%） |
| R1 word4重复惩罚 | C − 0.10P_word | 812/812 | 原v2 | True | 100/3 | 129/241（53.53%） |
| N1 循环惩罚/过滤截断 | C − 0.10P_loop | 812/812 | 原v2 | True | 100/9 | 128/241（53.11%） |
| N2 循环惩罚/保留截断 | C − 0.10P_loop | 812/812 | 原v2 | False | 100/9 | 128/241（53.11%） |
| A 旧A/内层结果 | C + 0.20I − 0.10P_word | 96/96 | 旧p2四字段 | True | 32/3 | 121/241（50.21%） |
| B 旧B/再加视觉事实 | C + 0.20I + 0.10V − 0.10P_word | 96/96 | 旧p2四字段 | True | 32/3 | 115/241（47.72%） |
| E1 扩大标注/数学结果 | C + 0.20I − 0.10P_loop | 254/254 | 新p3四字段 | True | 64/4 | 119/241（49.38%） |
| E2 扩大标注/数学与视觉 | C + 0.20I + 0.10V_image − 0.10P_loop | 254/254 | 新p3四字段 | True | 64/4 | 119/241（49.38%） |
| P1 原文依据过程覆盖 | C + 0.10S − 0.10P_loop | 64/64 | 原v2 | True | 16/4 | 122/241（50.62%） |
| P2 过程覆盖/关键错误 | C + 0.10S − 0.10P_loop − 0.02E | 64/64 | 原v2 | True | 16/4 | 123/241（51.04%） |

SFT B对照为127/241（52.70%）。R1训练完812步，但Test使用checkpoint-800；其余表内Test为固定终点。N1/N2只有截断Mask不同；P1/P2只有关键错误项权重不同。旧A/B和E1/E2的I/V定义、Prompt与样本量不同，不称为单变量消融。

前两组eval_strategy=epoch，其余=no，训练结束后再独立做固定生成验证。前两组日志中的两次随机验证均保留，不择优；它们不是贪婪生成准确率，也不是SFT交叉熵。

## 训练全程统计

| 实验 | 框架train_runtime | 全程平均GRPO Loss | 平均总Reward | 平均KL / 最大KL | 训练采样正确率 | 实际截断 | Peak allocated VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | 18时10分47秒 | -0.033641 | 0.54865 | 0.0016876 / 0.027331 | 54.86% | 189/3248（5.82%） | 14.48 GiB |
| R1 | 17时00分11秒 | -0.04547 | 0.54112 | 0.0015103 / 0.0075022 | 54.90% | 170/3248（5.23%） | 14.48 GiB |
| N1 | 14时26分18秒 | -0.052294 | 0.52903 | 0.0017834 / 0.012084 | 53.76% | 187/3248（5.76%） | 14.48 GiB |
| N2 | 13时10分30秒 | 5.228e-05 | 0.54936 | 0.0013018 / 0.0058033 | 55.73% | 158/3248（4.86%） | 14.48 GiB |
| A | 1时01分28秒 | -0.0090724 | 0.68948 | 0.0010793 / 0.0056025 | 58.85% | 5/384（1.30%） | 14.53 GiB |
| B | 1时05分41秒 | -0.019609 | 0.79305 | 0.0025044 / 0.022906 | 64.06% | 7/384（1.82%） | 14.53 GiB |
| E1 | 4时14分54秒 | -0.042839 | 0.50262 | 0.0051115 / 0.023535 | 47.05% | 49/1016（4.82%） | 14.50 GiB |
| E2 | 4时20分27秒 | -0.048081 | 0.55783 | 0.0076448 / 0.053238 | 48.13% | 46/1016（4.53%） | 14.50 GiB |
| P1 | 0时41分08秒 | -0.020097 | 0.78532 | 0.00070099 / 0.0020319 | 75.39% | 5/256（1.95%） | 14.48 GiB |
| P2 | 0时32分51秒 | -0.0079231 | 0.80175 | 0.00067479 / 0.0016374 | 76.95% | 2/256（0.78%） | 14.48 GiB |

train_runtime为框架报告值，前两组包含其训练流程内的验证开销，后续独立Val/Test不计入。训练采样正确率按实际Train回答统计（每题4条，随机采样），不是模型固定后的Train准确率，更不是Val/Test。截断率来自真实Train Rollout，与逐步clipped_ratio均值核对一致；排除了eval回答。

## 终点验证与Test如何对应

普通112Val采用固定v2图文输入、贪婪4096/batch4。下面列出有该套终点评测的分支；没有完整112Val的实验不补造分数。

| 权重 | 普通112Val | 241Test | 来源 |
| --- | --- | --- | --- |
| SFT B | 65/112（58.04%） | 127/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_noann_sft_b_val112_20261104/validation_summary.json) |
| N1 | 68/112（60.71%） | 128/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_noann_n1_full_20261104/validation_summary.json) |
| N2 | 64/112（57.14%） | 128/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_noann_n2_full_20261104/validation_summary.json) |
| E1 | 66/112（58.93%） | 119/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_final_e1_math_20261105/ordinary112/validation_summary.json) |
| E2 | 66/112（58.93%） | 119/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_final_e2_visual_20261105/ordinary112/validation_summary.json) |
| P1 | 66/112（58.93%） | 122/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_process_p1_20261105/ordinary112/validation_summary.json) |
| P2 | 68/112（60.71%） | 123/241 | [原始汇总](../results/visualmath/grpo/eval/m3cot_process_p2_20261105/ordinary112/validation_summary.json) |

旧A/B使用另一个带引导的64Val，SFT/A/B分别38/36/35题；新p3四字段64Val的SFT/E1/E2为16/35/31题。它们的Prompt与普通112Val不同，不混比。这些GRPO均只有1epoch，多数只有终点验证，不能凭空补出连续Validation Loss曲线。SFT B自己的三轮CE为0.502824/0.476732/0.474812，不与GRPO Loss作数值大小比较。

## 每轮曲线与首末变化

每张图六个面板依次为：a含KL的GRPO总Loss（优化目标）；b加权Reward（优化信号）；c答案C（任务结果）；d参考KL（偏移约束）；e平均输出Token（计算成本）；f达到长度上限的比例（预算与Mask风险）。各轮Loss/Reward/KL纵轴按真实范围显示，不能靠视觉斜率跨图排名；C和截断比例均固定0—1，输出长度统一0—2150。

### R0：仅正确性

奖励：`C`。812题、812步、3248条训练回答；耗时18时10分47秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.026498 | -0.038088 | -0.033641 |
| Weighted Reward | 0.55675 | 0.54141 | 0.54865 |
| Choice Reward C | 0.55675 | 0.54141 | 0.54865 |
| Reference KL | 0.00055879 | 0.0034409 | 0.0016876 |
| Mean Output Tokens | 382.32 | 418.58 | 419.3 |
| Length-limit Fraction | 0.042945 | 0.058282 | 0.05819 |

全程梯度范数范围 0—3.3523；总奖励零方差组比例均值 42.12%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**全程C围绕约一半正确上下波动，没有持续上升；参考KL随训练累积并在后段有尖峰。同一分支step200 Test为126/241，最终为119/241，不能把训练更久解释为持续获益。

![R0训练曲线](../results/visualmath/grpo/training_review_20261117/R0/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_b_grpo_full_v1/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_b_grpo_full_v1/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_b_grpo_full_v1)；[Test结果](../results/visualmath/grpo/eval/m3cot_final_out4096_b4_test/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/R0/training_curves.pdf)。

原生随机验证（同为终点812步，每题4回答；两次均保留）：

| 记录 | eval_loss | 平均答案C | 平均总Reward | 截断比例 |
| --- | --- | --- | --- | --- |
| 1 | -0.034561 | 50.89% | 0.50893 | 7.59% |
| 2 | -0.03205 | 57.81% | 0.57812 | 4.91% |

### R1：word4重复惩罚

奖励：`C − 0.10P_word`。812题、812步、3248条训练回答；耗时17时00分11秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.036106 | -0.041606 | -0.04547 |
| Weighted Reward | 0.55905 | 0.52863 | 0.54112 |
| Choice Reward C | 0.56595 | 0.53681 | 0.54895 |
| Reference KL | 0.00062754 | 0.0025248 | 0.0015103 |
| Mean Output Tokens | 365.99 | 395.77 | 400.88 |
| Length-limit Fraction | 0.042945 | 0.050613 | 0.05234 |

全程梯度范数范围 0—2.3004；总奖励零方差组比例均值 7.27%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**总奖励零方差组比例约7.27%，低于仅正确性R0的42.12%，说明额外奖励提供了更多组内差异。但训练C没有持续上升，截断仍有5.23%；Test的129/241只比SFT多2题。

![R1训练曲线](../results/visualmath/grpo/training_review_20261117/R1/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_b_grpo_repetition_v1/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_b_grpo_repetition_v1/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_b_grpo_repetition_v1)；[Test结果](../results/visualmath/grpo/eval/m3cot_repetition_ckpt800_out4096_b4_test/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/R1/training_curves.pdf)。

原生随机验证（同为终点812步，每题4回答；两次均保留）：

| 记录 | eval_loss | 平均答案C | 平均总Reward | 截断比例 |
| --- | --- | --- | --- | --- |
| 1 | -0.042644 | 58.26% | 0.57533 | 3.79% |
| 2 | -0.033342 | 54.91% | 0.54213 | 3.57% |

### N1：循环惩罚/过滤截断

奖励：`C − 0.10P_loop`。812题、812步、3248条训练回答；耗时14时26分18秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.036968 | -0.043042 | -0.052294 |
| Weighted Reward | 0.5482 | 0.51287 | 0.52903 |
| Choice Reward C | 0.55521 | 0.52147 | 0.53756 |
| Reference KL | 0.00070089 | 0.0029897 | 0.0017834 |
| Mean Output Tokens | 365.91 | 395.46 | 414.05 |
| Length-limit Fraction | 0.042945 | 0.046012 | 0.057574 |

全程梯度范数范围 0—2.0405；总奖励零方差组比例均值 5.54%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**完整循环检测下总奖励零方差组约5.54%；训练C仍波动，后段有KL尖峰。实际截断5.76%，并未低于R1；更全面的检查器不自动等于更少截断或更高准确率。

![N1训练曲线](../results/visualmath/grpo/training_review_20261117/N1/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_noann_n1_full_20261104/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_noann_n1_full_20261104/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_noann_n1_full_20261104)；[Test结果](../results/visualmath/grpo/eval/m3cot_noann_n1_final_out4096_b4_test_20261104/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/N1/training_curves.pdf)。

### N2：循环惩罚/保留截断

奖励：`C − 0.10P_loop`。812题、812步、3248条训练回答；耗时13时10分30秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | 2.5937e-05 | 7.9402e-05 | 5.2285e-05 |
| Weighted Reward | 0.5239 | 0.54284 | 0.54936 |
| Choice Reward C | 0.53221 | 0.55061 | 0.55727 |
| Reference KL | 0.00063549 | 0.001982 | 0.0013018 |
| Mean Output Tokens | 399.18 | 376.31 | 398.6 |
| Length-limit Fraction | 0.058282 | 0.038344 | 0.048645 |

全程梯度范数范围 0—1.8556；总奖励零方差组比例均值 6.16%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**保持与N1相同奖励，关闭截断过滤。Loss长期在1e-5到1e-4量级，与beta×KL量级一致。梯度并非全为零，不能把接近零的目标值当作不更新；训练截断4.86%，Test仍与N1同为128/241。

![N2训练曲线](../results/visualmath/grpo/training_review_20261117/N2/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_noann_n2_full_20261104/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_noann_n2_full_20261104/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_noann_n2_full_20261104)；[Test结果](../results/visualmath/grpo/eval/m3cot_noann_n2_final_out4096_b4_test_20261104/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/N2/training_curves.pdf)。

### A：旧A/内层结果

奖励：`C + 0.20I − 0.10P_word`。96题、96步、384条训练回答；耗时1时01分28秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.024767 | 5.5627e-05 | -0.0090724 |
| Weighted Reward | 0.67673 | 0.79562 | 0.68948 |
| Choice Reward C | 0.5875 | 0.675 | 0.58854 |
| Reference KL | 0.0005124 | 0.0013938 | 0.0010793 |
| Mean Output Tokens | 356.36 | 253.76 | 274.85 |
| Length-limit Fraction | 0.0375 | 0 | 0.013021 |

全程梯度范数范围 0.0047898—2.466；总奖励零方差组比例均值 4.17%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**96题的训练C首末窗口上升、平均输出变短，末20%未发生截断；Loss多数步接近零，少数负尖峰。这是小样本、指定四字段任务的轨迹，Test为121/241，未超过SFT。

![A训练曲线](../results/visualmath/grpo/training_review_20261117/A/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/reward_v3_a_inner_20261104/metrics.jsonl)；[实际配置](../results/visualmath/grpo/reward_v3_a_inner_20261104/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/reward_v3_a_inner_20261104)；[Test结果](../results/visualmath/grpo/eval/reward_v3_a_step96_out4096_b4_test_20261104/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/A/training_curves.pdf)。

### B：旧B/再加视觉事实

奖励：`C + 0.20I + 0.10V − 0.10P_word`。96题、96步、384条训练回答；耗时1时05分41秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.054529 | 0.00013239 | -0.019609 |
| Weighted Reward | 0.70969 | 0.91737 | 0.79305 |
| Choice Reward C | 0.575 | 0.725 | 0.64062 |
| Reference KL | 0.00061248 | 0.0031513 | 0.0025044 |
| Mean Output Tokens | 354.52 | 269.41 | 285.88 |
| Length-limit Fraction | 0.05 | 0 | 0.018229 |

全程梯度范数范围 0.23901—1.9116；总奖励零方差组比例均值 0.00%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**训练C首末窗口上升、输出变短，末20%截断为零；KL有较明显孤立尖峰。视觉事实项带来更丰富奖励，但Test为115/241，不能据训练Reward上升声称视觉泛化改善。

![B训练曲线](../results/visualmath/grpo/training_review_20261117/B/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/reward_v3_b_visual_20261104/metrics.jsonl)；[实际配置](../results/visualmath/grpo/reward_v3_b_visual_20261104/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/reward_v3_b_visual_20261104)；[Test结果](../results/visualmath/grpo/eval/reward_v3_b_step96_out4096_b4_test_20261104/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/B/training_curves.pdf)。

### E1：扩大标注/数学结果

奖励：`C + 0.20I − 0.10P_loop`。254题、254步、1016条训练回答；耗时4时14分54秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.0426 | -0.03293 | -0.042839 |
| Weighted Reward | 0.45022 | 0.50991 | 0.50262 |
| Choice Reward C | 0.41667 | 0.46569 | 0.47047 |
| Reference KL | 0.0013631 | 0.0084804 | 0.0051115 |
| Mean Output Tokens | 392.97 | 383.95 | 415.94 |
| Length-limit Fraction | 0.044118 | 0.039216 | 0.048228 |

全程梯度范数范围 0—2.4058；总奖励零方差组比例均值 0.79%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**254题中Reward/C有阶段性回升，但波动明显、并非单调改善；KL后段高于起步。相比旧A更换了题池、检查器及Prompt，不能把差异全部归于训练量；Test119/241。

![E1训练曲线](../results/visualmath/grpo/training_review_20261117/E1/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_final_e1_math_20261105/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_final_e1_math_20261105/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_final_e1_math_20261105)；[Test结果](../results/visualmath/grpo/eval/m3cot_final_e1_math_20261105_out4096_b4_test/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/E1/training_curves.pdf)。

### E2：扩大标注/数学与视觉

奖励：`C + 0.20I + 0.10V_image − 0.10P_loop`。254题、254步、1016条训练回答；耗时4时20分27秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.039413 | -0.040322 | -0.048081 |
| Weighted Reward | 0.51201 | 0.55259 | 0.55783 |
| Choice Reward C | 0.44608 | 0.46569 | 0.4813 |
| Reference KL | 0.001501 | 0.0087566 | 0.0076448 |
| Mean Output Tokens | 356.35 | 395.66 | 403.46 |
| Length-limit Fraction | 0.029412 | 0.039216 | 0.045276 |

全程梯度范数范围 0.0091112—3.1602；总奖励零方差组比例均值 0.79%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**辅助视觉项抬高了总Reward尺度，但其C末窗口与E1同为约46.57%。KL全程均值在这10组中最高；结构化事实指标改善没有转成普通Test提升，Test仍119/241。

![E2训练曲线](../results/visualmath/grpo/training_review_20261117/E2/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_final_e2_visual_20261105/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_final_e2_visual_20261105/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_final_e2_visual_20261105)；[Test结果](../results/visualmath/grpo/eval/m3cot_final_e2_visual_20261105_out4096_b4_test/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/E2/training_curves.pdf)。

### P1：原文依据过程覆盖

奖励：`C + 0.10S − 0.10P_loop`。64题、64步、256条训练回答；耗时0时41分08秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.028718 | -0.012142 | -0.020097 |
| Weighted Reward | 0.6633 | 0.89771 | 0.78532 |
| Choice Reward C | 0.63462 | 0.86538 | 0.75391 |
| Reference KL | 0.00032573 | 0.00099894 | 0.00070099 |
| Mean Output Tokens | 234.4 | 248.21 | 250.66 |
| Length-limit Fraction | 0.019231 | 0.019231 | 0.019531 |

全程梯度范数范围 0.0056809—1.1994；总奖励零方差组比例均值 6.25%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**64题中训练C和总Reward首末窗口上升，KL维持较小量级；截断只有5条回答。112Val为66/112，241Test为122/241；过程32Val的S仅轻微变化，训练题轨迹未转成可靠泛化收益。

![P1训练曲线](../results/visualmath/grpo/training_review_20261117/P1/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_process_p1_20261105/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_process_p1_20261105/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_process_p1_20261105)；[Test结果](../results/visualmath/grpo/eval/m3cot_process_p1_20261105_out4096_b4_test/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/P1/training_curves.pdf)。

### P2：过程覆盖/关键错误

奖励：`C + 0.10S − 0.10P_loop − 0.02E`。64题、64步、256条训练回答；耗时0时32分51秒。

| 指标 | 首20%步均值 | 末20%步均值 | 全程均值 |
| --- | --- | --- | --- |
| GRPO Loss | -0.010285 | 3.9177e-05 | -0.0079231 |
| Weighted Reward | 0.7421 | 0.81709 | 0.80175 |
| Choice Reward C | 0.71154 | 0.78846 | 0.76953 |
| Reference KL | 0.00031103 | 0.00098717 | 0.00067479 |
| Mean Output Tokens | 242.56 | 222.58 | 227.39 |
| Length-limit Fraction | 0.019231 | 0 | 0.0078125 |

全程梯度范数范围 0.0075868—1.4692；总奖励零方差组比例均值 1.56%。梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。

**训练过程解读：**64题中训练C首末窗口上升，末20%没有截断；全部训练只有2条截断回答，KL较小。112Val为68/112，但241Test为123/241；比P1多1题，不足证明关键错误项有稳定增益。

![P2训练曲线](../results/visualmath/grpo/training_review_20261117/P2/training_curves.png)

原始记录：[逐步指标](../results/visualmath/grpo/m3cot_process_p2_20261105/metrics.jsonl)；[实际配置](../results/visualmath/grpo/m3cot_process_p2_20261105/resolved_config.json)；[框架日志/权重](../models/adapters/visualmath/grpo/m3cot_process_p2_20261105)；[Test结果](../results/visualmath/grpo/eval/m3cot_process_p2_20261105_out4096_b4_test/answer_metrics.json)；[曲线PDF](../results/visualmath/grpo/training_review_20261117/P2/training_curves.pdf)。

## 为什么N2的Loss几乎是零，训练却还在更新？

核对了训练时相同哈希的ms-swift Loss源码：GRPO先按每条回答长度归一化，再对回答取均值；old log-prob缺省时使用current log-prob.detach()，策略项另加beta×KL。在本轮单次迭代、组内归一化且所有轨迹参与的条件下，数值上的importance ratio接近1，组内Advantage之和约为0，所以策略项的标量值可以相互抵消，总Loss接近beta×KL。

N2实测：全程平均Loss=0.00005228；beta×平均KL=0.00005207，二者量级接近。这只是配置、公式与汇总统计一致的解释，不冒充逐Token逐步法证分解。

**标量值接近零不等于梯度为零。** 不同回答的Advantage乘的是不同log-prob梯度，不能因Advantage之和为零就抵消全部梯度。N1屏蔽截断回答后，这种标量抵消会被打破，常出现负Loss尖峰；不能把它直接理解为比N2学得更好。

## 应如何解读这些训练变化

1. 策略Loss可正可负，组内Advantage归一化使其与SFT交叉熵完全不同。Loss更负或更接近0都不是能力排名。
2. 每组只有一个seed、一个epoch，首末窗口见到的是不同题；Reward/C的描述变化混合了题目难度、采样和策略更新，不能直接解释为因果学习增益。
3. N1过滤截断轨迹的直接Loss，N2保留；优化目标的有效轨迹与归一化发生变化，尤其不能据两者Loss绝对值判断谁训练更好。
4. 内层/视觉/过程分都依赖有限检查器与指定Prompt。分数上涨、格式更规范，不等于未引导的普通数学Test提高。
5. 现有Test中R1的129题为最高观察值，只比SFT B多2题；其余复杂奖励没有显示稳定泛化收益。Test已多次查看，属于探索性结果。
6. 过程奖励Val另见原报告：SFT/P1/P2的112Val分别65/66/68题，但241Test为127/122/123；32Val平均S几乎不变、E数未减少。

## 全部其他运行清单与复现

主表只放10个完整正式分支。其余含Smoke、短Mask检查、失败启动及Notebook练习；它们没有被合并进正式训练曲线，也不当作正式准确率。详见 [完整运行清单](../results/visualmath/grpo/training_review_20261117/run_inventory.csv)。

复现命令：`envs/vlm-rl/bin/python scripts/visualmath/summarize_grpo_training.py`。代码只读源文件；完整解析配置、源文件SHA256与统计见 [summary.json](../results/visualmath/grpo/training_review_20261117/summary.json)，平铺参数见`parameters.csv`；每轮目录含原始指标CSV、全部绘图数据、PNG/PDF/SVG和对齐检查。

曲线为内部研究复盘图，不作投稿合规声明。布局、PDF文字及碰撞审查记录单独保存在输出qa目录。

相关实验见 [P1/P2 过程奖励](grpo_process_p1_p2.md)、[跨数据集评测](cross_dataset_evaluation_report.md) 和 [后续 GRPO A/B 全量对照](grpo_cpv_full_training_20261209.md)。
