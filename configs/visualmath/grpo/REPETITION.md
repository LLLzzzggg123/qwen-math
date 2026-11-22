# 重复惩罚对照实验 v1

用户于 2026-11-02 晚间提出，并明确选择完整 1 epoch；2026-11-03 起在物理 GPU 3 运行，
明早验收中间进度/检查点，不承诺明早完成。GPU 2 的原正确性奖励实验保持运行。

## 固定比较条件

- 起点与冻结参考：原始 Qwen3-VL-4B + SFT B r16/alpha32；重新开始，不接旧 GRPO 中途权重。
- 数据：同顺序/seed 的完整 812 Train 题池、112 Validation；不读取 Test 构建或调整奖励。
- G=4，micro-batch=1，累积=4，学习率 1e-6，beta=0.04，epsilon=0.2。
- 同样的图文 Prompt、图像预算 589824/1024、BF16 基础权重、FP32 策略/参考 LoRA。
- 采样 temperature=0.8、top_p=0.9、top_k=20，输出 2048、总长 4096、梯度检查点开启。
- 1 epoch，约 812 个 optimizer step；每 100 步及末步保存，保留 3 份；epoch 末随机采样 Validation。

相对 [原配置](m3cot_b_r16.json)，[新配置](m3cot_b_r16_repetition.json) 只增加/修改奖励函数、
权重及其插件/参数，未增加格式分、长度分、视觉分，没有改变答案提取规则。

## 奖励公式

对模型回答 `completion.lower().split()` 按空白分词，枚举连续 4-gram：

\[
P_{rep}=1-\frac{N_{unique\ 4grams}}{N_{all\ 4grams}},\qquad
R=R_{answer}-0.1P_{rep}.
\]

不足 4 个词或空回答时，P=0。原始重复项返回 -P，框架使用 `reward_weights=[1.0,0.1]` 求和。
R_answer 仍是严格最后一条非空行 FINAL_ANSWER 选项正确为 1，否则为 0。
正确回答的总分至少 0.9，错误回答至多 0；重复项不会使一条错误回答的总分超过正确回答。
重复项最多扣 0.1 是本次预先固定的实验起点，不是已验证最优值。

例：无重复且答对=1；重复比例 0.8 且答对=0.92；相同比例但答错=-0.08。
规则与本地 ms-swift/Open-R1 的 n-gram 重复惩罚同类，已对照本地原生实现检查数值一致。

## 适用边界

- 这是词组重复率，不是语义循环检测。对当前英文输出适用；不充分覆盖无空格中文或同义改写循环。
- 公式、条件的正常复述也可能有重复，应结合原始输出人工核验，不能把该分数当推理正确率。
- 即使系数是 0.1，同组答案全对/全错时，重复项也可能成为唯一差异源，经过组内标准化后产生明显更新。
- 截断回答仍按原配置屏蔽训练 Loss；它的奖励会影响组内 Advantage，但不能保证对截断循环直接施加有效梯度。
- 不使用推理时的 repetition_penalty LogitsProcessor；这里改变的是训练奖励，不改变采样器参数。

## 实现、日志与验收

奖励代码：[repetition.py](../../../src/visualmath/rewards/repetition.py)。
复用 [train_grpo.py](../../../scripts/visualmath/train_grpo.py)；新的日志从框架真实奖励矩阵记录：

- `reward`：加权总奖励；`answer_reward`：单独的 0/1 正确性。
- `reward_components`：VisualMathChoiceReward / VisualMathRepetitionPenalty 原始分项。
- `reward_weights`：分项权重，`advantage`：框架实际用于训练的组内优势。
- `rollout_groups.jsonl`：总奖励同分组数与正确性同分组数分别保存。
- `metrics.jsonl`：框架自身的分项均值、总奖励、KL、梯度、长度、截断、耗时、显存。

GPU 2 对照进程已加载旧代码，不会因日志代码扩展而改变；旧源文件快照保存在
`manifests/code_snapshots/grpo_before_repetition/train_grpo.py`，其哈希与对照 run_manifest 一致。
所有模型、数据与环境保留，未修改上游框架或安装依赖。

正式运行名：`m3cot_b_grpo_repetition_v1`。
结果目录：`results/visualmath/grpo/m3cot_b_grpo_repetition_v1/`。
权重目录：`models/adapters/visualmath/grpo/m3cot_b_grpo_repetition_v1/`。
后台日志：`outputs/logs/visualmath/grpo/repetition_v1/`。

后台包装程序每 30 分钟写本地健康快照和验收摘要，结束后自动汇总；不调用 LLM 做定时检查。
明早应检查：是否仍运行/已完成、step、最近检查点、数值有限性、奖励分项、真实重复率、截断和图文样本输出。
总奖励上升不能直接解释成解题提升；应同时比较 answer_reward、重复率及后续固定协议 Validation 准确率。
本轮不自动增加新的 Test 测评，也不按中途 Test 成绩调整奖励。
