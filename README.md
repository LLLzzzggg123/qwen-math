# LLM Post-training & Inference Optimization Lab

## 项目意义

一张图文数学题，模型可能算对了半径，却在最后把“图片中的 D 是否正确”答成 False。这个项目用 [**Qwen3-VL-4B-Instruct**](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)（[Qwen Team，2025 技术报告](https://arxiv.org/abs/2511.21631)）研究三个问题。

1. 用参考推理过程做监督微调，模型能多答对多少题？
2. 针对选错答案、重复推理和漏读图片设计奖励，GRPO 能否进一步改善表现？
3. 把训练后的模型部署到 RTX A6000，量化能节省多少空间，准确率和吞吐量又会怎样变化？

**主要发现**

- **后训练。** 在同一套 241 道 M3CoT 数学题上，SFT 将准确率从 **39.83% 提高到 52.70%**，多答对 31 题。GRPO 加入视觉奖励后，测试集比不加视觉奖励的对照多答对 3 题，比 SFT B 多答对 1 题。配对置信区间跨过零，仍需验证收益是否稳定。
- **量化与部署。** GPTQ 将权重文件缩小 **60.76%**，M3CoT 测试准确率下降 **8.30 个百分点**。在同一张 RTX A6000 上，并发固定为 64 时，相对 BF16 的吞吐量随输出长度变化。生成 256 Token 时下降 6.5%，生成 1536 Token 时提升 **23.5%**。[查看部署对照](#quantization)
- **学习价值。** 项目提供教学 Notebook 和实验代码，可以跟着一条图文样本看哪些 Token 参与 SFT Loss、LoRA 更新哪些参数，再看同一道题的多条回答如何通过奖励形成组内优势，最后用 vLLM 部署并发出图文请求。量化实验完整覆盖 LoRA 合并、PTQ 校准、AWQ/GPTQ/INT8 压缩、精度与性能对照的全流程。 [SFT 实验记录](docs/sft/README.md) · [GRPO 单步 Notebook](notebooks/visualmath/02_grpo_one_step.ipynb) · [量化实验代码](model_quantization/)

## 实验总览

下图中的后训练成绩均为 LLaMA-Factory 在 M3CoT 数学测试集（241 题）上的准确率。各组 GRPO 均从 SFT B 独立训练，括号内的题数变化以 SFT B 为参照。

```text
Qwen3-VL-4B-Instruct
    │
    ├─ 数据审计与 Baseline
    │   ├─ M3CoT 数学子集 · 训练 812 题 / 验证 112 题 / 测试 241 题
    │   └─ 原始模型答对 96 题，准确率 39.83%
    │
    ├─ SFT · 学习参考推理过程与最终选项
    │   ├─ SFT A · LoRA rank 8    → 111 题，46.06%
    │   └─ SFT B · LoRA rank 16   → 127 题，52.70%  ← GRPO 起点
    │
    ├─ GRPO · 从 SFT 错题出发设计奖励
    │   ├─ 错题复盘 · 73 题选错，41 题未解析出答案
    │   ├─ 历史对照
    │   │   ├─ R0 · 仅答案正确性      → 119 题，49.38%（−8 题）
    │   │   └─ R1 · 加 4 词重复惩罚   → 129 题，53.53%（+2 题）
    │   │
    │   ├─ 奖励初试 · 固定模型，检查回答排序
    │   │   └─ 80 题 · 比较 G4/G8、重复窗口和 8B / 14B / 32B 裁判
    │   │
    │   └─ 全量对照 · 固定 8 词重复惩罚，检验视觉奖励
    │       ├─ GRPO A · 答案 + 重复         → 125 题，51.87%（−2 题）
    │       └─ GRPO B · 答案 + 重复 + 视觉  → 128 题，53.11%（+1 题）
    │
    └─ 量化与部署 · 合并 GRPO B 的 LoRA，以 vLLM BF16 重新建立基线
        ├─ 精度 · 对比 AWQ、GPTQ、INT8 的权重大小与解题准确率
        └─ 性能 · 比较不同并发和输出长度下的吞吐量与 KV Cache 抢占
```

R1 取第 800 步评测，其余 GRPO 实验取第 812 步。**GRPO B 相比 GRPO A 在验证集和测试集各多答对 3 题**，相比 SFT B 在测试集多答对 1 题。

## 实验过程与结果

<details>
<summary><strong>数据审计与 Baseline</strong> — 一道题怎样才算答对？</summary>

### 数据与任务

从 [M3CoT](https://huggingface.co/datasets/LightChen2333/M3CoT)（[Chen 等，ACL 2024](https://aclanthology.org/2024.acl-long.446/)）中筛选 `domain = mathematics` 的 **1,165 道图文数学题**，沿用原始划分。项目中的 Val 对应原数据的 `dev`。

| 划分           |          代数 |          几何 |          数论 |            合计 | 实验用途                   |
| -------------- | ------------: | ------------: | ------------: | --------------: | -------------------------- |
| 训练集 Train   |           460 |           272 |            80 |   **812** | SFT、奖励初试与 GRPO 训练  |
| 验证集 Val     |            65 |            36 |            11 |   **112** | 验证训练效果、比较候选模型 |
| 测试集 Test    |           140 |            80 |            21 |   **241** | 统一协议评测与错题复盘     |
| **总计** | **665** | **388** | **112** | **1,165** |                            |

每道题的输入包括图片、文字问题、选项和非空上下文。SFT 使用参考推理和最终答案作为监督目标，评测时两者均不提供给模型。

### 原题示例 · 为什么图中选 D，最终却要答 B？

**M3CoT Test · `mathematics-812` · 几何 · 长度计算**

![M3CoT 原题图片，求长 8、宽 6 的矩形最小覆盖圆的半径，图中选项 D 为 5 cm](docs/sft/assets/m3cot-mathematics-812.png)

**图片之外，数据集还给出了一道英文判断题。** 以下保留原始问题和选项顺序。

> Based on the given questions, does option D in the image provide the correct solution or answer?
>
> A. False
> B. True
> C. Not sure

1. **解图中的数学题。** 矩形的对角线长为 $\sqrt{8^2+6^2}=10$ cm，最小覆盖圆的半径为 $10/2=5$ cm，对应图中 **D**。
2. **回答文字问题。** 题目问“图中的 D 是否正确？”答案是 True，对应文字选项 **B**。

因此模型应在末行输出 `FINAL_ANSWER: B`。即使算出了 5 cm，直接提交图中的 D 仍会判错。这也是后续错题复盘要区分数学计算和选项转换的原因。

### 固定评测协议

[LLaMA-Factory（Zheng 等，ACL 2024 系统演示）](https://aclanthology.org/2024.acl-demos.38/) 使用 v2 图文输入、`qwen3_vl_nothink`、统一图片预算、贪婪生成、最多 4096 个新 Token 和 batch 4。严格读取末行的外层选项字母，解析失败计错。准确率和解析成功率均以全部题目为分母。原始 4B 答对 **96/241（39.83%）**，解析成功率 **80.50%**。

v1 注册时遗漏了 3 条训练和 4 条测试样本的非空上下文，v2 已补齐。全文使用项目本地 v2 判分协议，v1 成绩单独留档。Test 未参与训练或奖励标注，但已多次查看，结果应按探索性评测解读。

[数据审计](reports/data_audit.md) · [注册与样本复核](reports/sft_full_v1_review.md) · [评测命令](reports/llamafactory_m3cot_test.md)

</details>

<details>
<summary><strong>SFT 过程与结果</strong> — 参考推理监督让模型多答对 31 题</summary>

### 监督模型学习哪些内容？

本项目采用[监督微调（SFT，参见 Ouyang 等，NeurIPS 2022）](https://arxiv.org/abs/2203.02155)。用 LLaMA-Factory 将图片和问题作为输入，将参考推理和最终选项作为助手回答。训练时使用 [Teacher Forcing（Williams 与 Zipser，1989）](https://doi.org/10.1162/neco.1989.1.2.270)，通过 Loss Mask 让模型学习生成助手回答。两组均训练 3 轮、更新 153 步，保持 alpha/rank 为 2，对比两组 [LoRA（Hu 等，ICLR 2022）](https://openreview.net/forum?id=nZeVKeeFYf9) 配置。

| 模型                      | 答对题数 | 准确率 | 解析成功率 |
| ------------------------- | -------- | ------ | ---------- |
| 原始 4B，v2               | 96/241   | 39.83% | 80.50%     |
| SFT A，rank 8 / alpha 16  | 111/241  | 46.06% | 80.08%     |
| SFT B，rank 16 / alpha 32 | 127/241  | 52.70% | 82.99%     |

相对原始模型，A、B 分别提高 **6.22、12.86 个百分点**。本轮选用 SFT B 作为后续 GRPO 的策略起点和冻结参考。两组同时调整了 rank 和 alpha，结论限于这两套配置。

早期 32 条过拟合实验未达到稳定记忆，500 条子集未单独训练。[查看完整 SFT 对照报告](reports/llamafactory_m3cot_v2_ab_comparison_out4096_b4.md)

| 内容                     | 链接                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| 完整实验过程、配置与结论 | [SFT 实验记录](docs/sft/README.md)                                       |
| 原始训练与验证数值       | [小型 CSV / JSON](docs/sft/data/)                                        |
| 曲线可编辑版             | [PDF](docs/sft/assets/sft_loss.pdf) / [SVG](docs/sft/assets/sft_loss.svg) |

![SFT A/B训练与验证Loss](docs/sft/assets/sft_loss.png)

两组均训练153步；浅线为全部训练记录，深线为后向7步均值，右图仅连接三次实际验证。
SFT B 验证交叉熵为 0.502824 → 0.476732 → 0.474812，测试准确率为52.70%，比原始模型提高12.86个百分点。
这支持当前任务的改善，不等于已证明无过拟合或视觉理解全面提升。图片与小型数值文件随文档保存，GitHub无需访问服务器本地目录。

</details>

<a name="grpo-pilot"></a>

<details>
<summary><strong>GRPO 奖励初试</strong></summary>

### 从 SFT 错题到奖励设计

本节只用 M3CoT 数学训练集做离线检查。固定 SFT B，对同一批回答尝试不同的打分规则，不更新模型参数。

| 典型问题                                       | 奖励设计                                          |
| ---------------------------------------------- | ------------------------------------------------- |
| 算出了数值，却把图中的选项字母直接当作最终答案 | **答案分 C** 检查最终选择的文字选项         |
| 反复重写同一句推导，迟迟不给结论               | **重复惩罚 P** 根据重复内容占比扣分         |
| 读表时漏掉符合条件的选手                       | **视觉分 V** 根据回答覆盖的参考事实比例加分 |

### 1. 答案奖励 C

**怎么判分？** 参考 [DeepSeek-R1（DeepSeek-AI，2025）](https://arxiv.org/abs/2501.12948) 的规则式正确性奖励，本项目按 M3CoT 的外层选项制定[判分规则](src/visualmath/rewards/ms_swift_plugin.py)。只读取最后一个非空行的 `FINAL_ANSWER`。假设外层文字选项的标准答案是 B，末行写 `FINAL_ANSWER: B` 得 1 分，选错或无法解析得 0 分。推导中出现的其他字母不参与判分。

**用 8 道训练题检查判分。** 每题生成 8 条回答，共 64 条。对照原始标签独立复算，64 条都与奖励程序一致。下表按每题答对次数汇总。

| 每题 8 条回答中答对几条 | 题数 | 组内能否区分回答           |
| ----------------------- | ---: | -------------------------- |
| 8 条全对                |    3 | 不能，所有回答都得 1 分    |
| 3 至 7 条答对           |    5 | 能，组内同时有 0 分和 1 分 |

即使程序判分无误，遇到全对的组，也无法靠 C 区分简洁的解法和反复绕圈后才答对的解法。

### 2. 重复惩罚 P

词片段重复率参考 Perception-R1 的 [n-gram 惩罚实现](https://github.com/tongxiao2002/Perception-R1/blob/c47eaf2a351a29b5644a11f6c7686dd2a9c10ef6/verl/workers/reward/custom.py#L128-L144)和[默认 20 词窗口](https://github.com/tongxiao2002/Perception-R1/blob/c47eaf2a351a29b5644a11f6c7686dd2a9c10ef6/verl/workers/reward/config.py#L29)。本项目另设免罚门槛，并补充[字符与 Token 循环检测](src/visualmath/rewards/loop_detection.py)。

**怎样识别重复？** 把英文回答转成小写，按空格或换行分词。以 4 词窗口为例，每次连续读 4 个词，然后向右移动 1 个词。对 `we get x now we get x now`，一共能读出 5 个片段。

```text
第 1 个    we get x now
第 2 个       get x now we
第 3 个           x now we get
第 4 个             now we get x
第 5 个                 we get x now   ← 和第 1 个相同
```

5 个片段中有 4 种不同内容，重复率为 `1 − 4/5 = 20%`。**这段短句不会被扣分**，因为解题时也可能需要复述已知条件。

**怎样从重复率算出扣分？**

1. 回答不足 128 Token，或词片段重复率不超过 20%，词项记 0。超过门槛后，词项为 `(重复率 − 0.20) / 0.80`。
2. 一长串 `000000…` 按空白分词可能只算一个词。因此还分别检测连续重复的字符片段（1～16 个字符）和 Token 片段（1～8 个 Token）。同一片段至少连续出现 8 次，且总长度达到 256 个字符或 256 个 Token，才计入对应项。首次出现不扣分，后续重复部分占全文的比例就是该项得分。
3. 三项取最大值作为 P，避免对同一段循环重复扣分。例如一条长回答的词片段重复率为 60%，词项为 0.5。若另外两项都更低，总奖励就扣 `0.10 × 0.5 = 0.05`。答对时，加入重复惩罚后的分数从 1 降至 0.95。

**为什么选 8 词？** 窗口和裁判对照使用另一批 **80 道训练题**（41 道文字图、24 道几何图、15 道表格题）。每题生成 8 条，共 640 条，固定 `temperature=0.8`、`top_p=0.9`、`top_k=20`，最多输出 2048 Token。对同一批回答只改变窗口大小。

| 检查项                       | 4 词 | 8 词 | 20 词 |
| ---------------------------- | ---: | ---: | ----: |
| 640 条回答中触发惩罚         |   60 |   36 |    29 |
| 其中 33 条截断回答中触发惩罚 |   31 |   30 |    26 |

触发次数多，也可能是误扣。例如，前面 8 题检查中的第 1054 题有一条回答依次列举人选，4 词窗口把相同句式判成了重复，8 词和 20 词都没有扣分。在 80 题对照中，第 1334 题的一条回答反复改写同一条件，只把序列长度换成 31、32、33、34。20 词窗口太长，数字一变就匹配不到足够多的重复片段，8 词仍能识别。综合这两种情况，全量对照采用 **8 词窗口**。

### 3. 视觉奖励 V ·

**打分方法。** 借助GPT-6.2sol ，从 80 道训练题的原图中，共整理 224 条参考事实。文本裁判模型采用 [Perception-R1（Xiao 等，ICLR 2026）](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2cf153951b5e9b39564fc4a0ef6adc1a-Abstract-Conference.html) 的[逐项二分类提示词](https://github.com/tongxiao2002/Perception-R1/blob/c47eaf2a351a29b5644a11f6c7686dd2a9c10ef6/verl/utils/reward_score/math_with_visual.py#L39-L43)，对照清单判断回答是否明确提及每条参考事实。该分数衡量信息覆盖率，推导正确性不在裁判的核验范围内。假设一道题有 3 条参考事实，回答准确提到 2 条，则视觉分 `V = 2/3`。[本项目评分实现](src/visualmath/rewards/cpv_online.py)

**裁判对照。** 从 [Qwen3 系列（Qwen Team，2025 技术报告）](https://arxiv.org/abs/2505.09388)中选取三种裁判配置。随机选取 32 道不同题目，每道题抽取一条回答和一条参考事实，三个裁判给这批回答打分。再借助GPT-6.2sol，对裁判的打分正确性进行审核，结果如下

| 裁判             |     单项事实判对 |     正确排出高低 |      正确保留并列 |
| ---------------- | ---------------: | ---------------: | ----------------: |
| Qwen3-8B（BF16） |           81.25% |           37.50% |            78.57% |
| Qwen3-14B-AWQ    | **90.63%** |           50.00% | **100.00%** |
| Qwen3-32B-AWQ    |           87.50% | **75.00%** |            85.71% |

**选型理由。** 14B 和 32B 都判对了 22 对中的 18 对。GRPO 更关注同一道题的回答确有差异时，裁判能否把事实覆盖更完整的回答排在前面。32B 在这 8 对中排对 6 对，优于 14B 的 4 对，因此全量实验 B 选用 **Qwen3-32B-AWQ**。样本较少，且 75% 仍低于预设的 80% 门槛，选型结论限于本轮探索。

[裁判盲审图](docs/grpo/assets/cpv80_judge_comparison.png) · [参考事实复核](reports/grpo_cpv_visual_fact_reaudit_20261207.md) · [原始统计](docs/grpo/data/cpv80/latest_audit.json)

### 三项奖励能否拉开分差？

复用 80 题的 640 条回答，比较**同一道题的回答全部同分的比例**。这项对照固定使用初始的 4 词窗口。G4 把每题的 8 条回答拆成两组，G8 把 8 条放在一组。

| 分组方式                               | 仅答案 C | 加 4 词重复惩罚 | 再加 32B 视觉分 |
| -------------------------------------- | -------: | --------------: | --------------: |
| G4 · 每题拆成两组，对 35 种拆法取平均 |   41.36% |          31.05% |          20.96% |
| G8 · 每题 8 条作为一组                |   22.50% |          13.75% |           8.75% |

G8 更容易出现分差。分差的方向是否合理，还需要结合上面的裁判复核结果判断。

</details>

<details>
<summary><strong>GRPO 全量训练</strong> — 加入视觉奖励后，Test 比 GRPO A 多答对 3 题</summary>

### 控制变量与训练设置

组内相对策略优化（GRPO）来自 [DeepSeekMath（Shao 等，2024）](https://arxiv.org/abs/2402.03300)，训练使用 [ms-swift（Zhao 等，2024）](https://arxiv.org/abs/2408.05517)。下表中的奖励组合、权重和裁判选型均为本项目的实验设置。

A、B 都从 **Qwen3-VL-4B-Instruct + SFT B** 初始化策略，并冻结一份 SFT B 作为参考。两组按同一顺序遍历 M3CoT 数学 Train 的 **812 题**，每题在线采样 **4 条**，各完成 **812 个优化步、3248 条回答**。学习率为 `1e-6`，KL 系数为 `0.04`，训练输出上限为 2048 Token。参考 [DAPO（Yu 等，2025）第 3.4 节的超长回答过滤](https://arxiv.org/abs/2503.14476)，本项目的截断回答仍参与组内评分，其生成 Token 在计算策略 Loss 时被整条屏蔽。B 从 `checkpoint-100` 恢复后完成剩余 712 步。

| 实验                      | 总奖励                               | 奖励构建                                                                                                                         |
| ------------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| **A，答案＋重复**   | `R = C − 0.10 × P₈`             | `C` 严格匹配末行的外层选项。`P₈` 取带免罚区间的连续 8 词重复项、长字符循环和真实 Token 周期三者的最大值。                   |
| **B，追加视觉奖励** | `R = C − 0.10 × P₈ + 0.10 × V` | 冻结的 Qwen3-32B-AWQ 按原图参考事实打分，`V` 等于回答明确表达的事实数除以参考事实总数。805 道题可打分，剩余 7 道固定 `V=0`。 |

### 812 步训练曲线

两图横轴均为真实优化步。蓝灰线为 A，绿色虚线为 B，浅线对应单步日志，深线是最近 41 步的平均。第 100 步的灰色竖虚线标记 B 的续训位置。

![A/B 奖励曲线，上排是 C、P₈、V 原始分，下排是重复扣分、视觉加分及共享奖励](docs/grpo/assets/cpv_full_20261208_learning.png)

**图 1　奖励分解。** **a–c** 分别为答案分 `C`、重复惩罚 `P₈` 和视觉事实分 `V` 的原始值，每步取同题四条回答的平均。`P₈` 越高，实际扣分越多。c 的绿色线包含 7 个 `V=0` 的题，紫色点线只统计裁判成功评分的组。**d** 是实际扣分 `−0.10 × P₈`，**e** 是 B 的实际加分 `+0.10 × V`，**f** 使用相同的 `C − 0.10 × P₈` 比较 A、B。两组的总奖励公式标在图顶。 [奖励曲线 PDF](docs/grpo/assets/cpv_full_20261208_learning.pdf)

![A/B 的训练 Loss、参考 KL、裁剪前梯度范数、生成长度、截断率和有效 Loss Token](docs/grpo/assets/cpv_full_20261208_health.png)

**图 2　训练状态与生成开销。** **a** 是实际 GRPO Loss，**b** 是相对冻结 SFT B 的 KL 原值，Loss 中按 `0.04` 加权。**c** 是裁剪前梯度范数，棕色横虚线是阈值 `1.0`。**d** 是每条回答的平均生成 Token 数，**e** 是单步四条回答的截断比例，**f** 是同题四条回答合计进入 Loss 的有效 Token 数。 [训练曲线 PDF](docs/grpo/assets/cpv_full_20261208_health.pdf)

| 全程统计                 |       A，答案＋重复 |      B，追加视觉奖励 |
| ------------------------ | ------------------: | -------------------: |
| 训练采样正确率           | 1815/3248（55.88%） |  1800/3248（55.42%） |
| 平均重复扣分 / 视觉加分  |      −0.00335 / — | −0.00320 / +0.08215 |
| 平均 KL / 单步最大 KL    | 0.001527 / 0.009656 |  0.001483 / 0.006669 |
| 训练截断                 |   203/3248（6.25%） |    174/3248（5.36%） |
| 同题四条回答总奖励全同分 |   281/812（34.61%） |    183/812（22.54%） |

### M3CoT 数学验证与测试结果

使用 LLaMA-Factory 加载 A、B 的第 812 步最终 LoRA，按完整 v2 图文输入、`qwen3_vl_nothink`、贪婪生成、最多 4096 个新 Token、batch 4 和严格的末行外层选项协议评测。

| 模型                  |           验证集（112 题） |            测试集（241 题） |            Test 截断率 |
| --------------------- | -------------------------: | --------------------------: | ---------------------: |
| SFT B，历史同协议参照 |           65/112（58.04%） |           127/241（52.70%） | 41/241（17.01%，估算） |
| GRPO A，第 812 步     |           65/112（58.04%） |           125/241（51.87%） |       34/241（14.11%） |
| GRPO B，第 812 步     | **68/112（60.71%）** | **128/241（53.11%）** |       37/241（15.35%） |

SFT B 未保存逐题停止原因。对历史文本重新编码后，41 条回答达到 4096 Token 且未解析出答案，据此估算截断率。GRPO A/B 按真实生成轨迹统计。

**训练信号。** 在 B 自己生成的回答上去掉视觉项重算，有 298 组原本同分。其中 **115 组**因视觉项产生分差，剩下 183 组同分。表中 A 的 281 组来自另一条训练轨迹。

**逐题变化。** 相比 A，B 在 Test 改对 26 题、丢掉 23 题，净多答对 3 题。准确率差为 **+1.24 个百分点**，按题配对重采样 5,000 次得到的 [Bootstrap（Efron，1979）](https://doi.org/10.1214/aos/1176344552) 95% 区间为 **−4.56 至 +6.64 个百分点**。相比 SFT B，B 净多答对 1 题。训练截断率下降的趋势未延续到测试，B 比 A 多截断 3 题。

[本轮全量报告与逐图说明](reports/grpo_cpv_full_training_20261209.md) · [812 步曲线数据](docs/grpo/data/cpv_full_20261208/steps.csv)

<a name="grpo-全量训练答案奖励与重复惩罚"></a>

[历史 R0、R1、N1/N2 全量训练与测试](reports/grpo_training_review_20261117.md)

</details>

<a name="quantization"></a>

<details>
<summary><strong>模型量化与 vLLM 部署</strong> — 权重压缩、解题准确率与高并发吞吐对照（点击展开）</summary>

选取有完整训练曲线和验证、测试记录的 GRPO B 作为部署案例。固定模型后，分别考察权重压缩、解题准确率和不同输出长度下的吞吐量。

将 GRPO B 第 812 步的 LoRA 合并到 Qwen3-VL-4B-Instruct，仅量化语言解码器的 252 个线性层，视觉模块保持 BF16。上文的 128/241 来自 LLaMA-Factory 直接加载 LoRA。量化对照统一使用 vLLM，以合并后重新评测的 129/241 为基线。

量化采用 [GPTQ（Frantar 等，ICLR 2023）](https://arxiv.org/abs/2210.17323)、[AWQ（Lin 等，MLSys 2024）](https://arxiv.org/abs/2306.00978) 和 [LLM Compressor](https://github.com/vllm-project/llm-compressor) 的动态激活 W8A8 配置。推理引擎及其分页式 KV Cache 管理见 [vLLM / PagedAttention（Kwon 等，SOSP 2023）](https://arxiv.org/abs/2309.06180)。[本项目量化配置](model_quantization/quantize.py)

| 模型       | 权重文件 | M3CoT 测试集（241 题） | 输出 256 Token 时的吞吐 | 输出 1536 Token 时的吞吐 | 每分钟答对题数 |
| ---------- | -------: | ---------------------: | ----------------------: | -----------------------: | -------------: |
| BF16       | 8.27 GiB |          129（53.53%） |                  1098.3 |                   1007.4 |          11.16 |
| INT8 W8A8  | 5.61 GiB |          129（53.53%） |                  1101.2 |                   1118.1 |           7.24 |
| GPTQ W4A16 | 3.24 GiB |          109（45.23%） |                  1027.3 |                   1244.2 |          11.99 |
| AWQ W4A16  | 3.24 GiB |           91（37.76%） |                  1026.1 |                   1236.9 |           4.79 |

测试集准确率按并发 4、最多生成 4096 Token、截断计错评定。性能数据来自同一张 RTX A6000 上的 96 轮压测，各项取三轮中位数。吞吐量单位为 Token/s，固定并发 64。每分钟答对题数使用 64 道分层抽取的验证题，并发 8，允许自然结束。GPTQ 和 BF16 在该指标上的三轮范围重叠。

- **INT8 同分能否说明无损？** 两个模型在测试集上有 62 题的对错不同。在 112 道验证题上，并发 4 时 BF16、INT8 三轮平均准确率分别为 61.01%、56.25%。换到 MMK12 数学 500 题，INT8 少截断 77 题、多答对 52 题。精度结论需限定数据集和生成条件。
- **GPTQ 何时更快？** 在相同显存预算下，GPTQ 的 KV Cache 容量从 86,432 增至 123,280 Token。固定输出 256 Token 时两者均无抢占，GPTQ 吞吐低 6.5%。输出增至 1536 Token 后，抢占次数中位数从 BF16 的 33 次降至 GPTQ 的 15 次，GPTQ 吞吐高 23.5%。
- **单请求耗时集中在哪个阶段？** 生成 64 Token 时，Decode 占视觉编码、语言 Prefill 和 Decode 三段设备耗时的约 95%～96%。INT8 的 Prefill 耗时比 BF16 短约 27%，每步 Decode 却慢约 6%。

[量化实验代码与复现说明](model_quantization/README.md)

</details>

## 实验结论与局限

- **主要收益来自 SFT。** 监督微调多答对 31 题。错题复盘表明，最终选项同时考查数学求解和选项转换，单看准确率难以定位推理错误。
- **奖励分差与能力提升需要分别验证。** 视觉分能区分更多训练回答，但裁判盲审样本有限，单种子 A/B 对照尚不足以证明泛化能力稳定提升。
- **部署取决于负载。** 在本次 A6000 测试中，重视准确率时优先保留 BF16。显存受限且高并发长输出时，可进一步验证 GPTQ，并同时检查目标任务的准确率。

## 复现指南与项目目录

### 实验入口

| 内容                                       | 使用说明                                                           |
| ------------------------------------------ | ------------------------------------------------------------------ |
| 当前报告、资源与审计                       | [报告索引](reports/README.md)                                       |
| SFT 过程、Loss 与测试结果                  | [SFT 实验记录](docs/sft/README.md)                                  |
| GRPO 奖励初试、G4/G8 对照与视觉事实盲审    | [80 题离线审计](#grpo-pilot)                                        |
| LlamaFactory 环境与网页                    | [环境与启动](reports/llamafactory_environment.md)                   |
| SFT 数据、完整配置与划分                   | [过程监督数据](reports/llamafactory_m3cot_cot.md)                   |
| 测试集注册、前后评测命令                   | [测试集与评测](reports/llamafactory_m3cot_test.md)                  |
| 硬件、其他隔离环境                         | [硬件与环境](reports/visualmath_environment_3_2.md)                 |
| 手写训练循环与教学脚本                     | [脚本说明](scripts/visualmath/README.md)                            |
| 图文输入、前向传播、生成与判分             | [教学 Notebook](notebooks/visualmath/00_baseline.ipynb)             |
| ms-swift GRPO：采样、奖励、Loss 与一次更新 | [GRPO 教学 Notebook](notebooks/visualmath/02_grpo_one_step.ipynb)   |
| ms-swift 正式 GRPO：配置、启动、日志与恢复 | [GRPO 训练说明](configs/visualmath/grpo/README.md)                  |
| 量化实验：合并、校准、AWQ/GPTQ/INT8        | [量化实验结果](#quantization) · [量化代码](model_quantization/)     |
| vLLM 部署与性能实验                        | [vLLM 部署 Notebook](notebooks/visualmath/03_vllm_deployment.ipynb) |
| Notebook 内核选择                          | [Notebook 说明](notebooks/README.md)                                |
| Git 管理                                   | [Git 工作流程](reports/git_workflow.md)                             |

在项目根目录运行以下命令启动网页，无需提前激活环境。

```bash
bash scripts/visualmath/run_llamafactory.sh
```

LlamaFactory 训练和预测使用 `envs/llamafactory`；基线/SFT Notebook 与手写代码使用 `envs/vlm-train`。
GRPO 教学 Notebook 使用 `envs/vlm-rl`，`envs/vlm-infer` 用于 vLLM 研究。
量化实验使用独立的 `envs/llm-compressor`（Python 3.11），服务和性能客户端仍用 `envs/vlm-infer` 中的 vLLM 0.11.0。
原有环境均保留，不混装升级。

### 资源与目录

| 类别                          | 路径                                                                |
| ----------------------------- | ------------------------------------------------------------------- |
| 基础模型                      | `models/Qwen3-VL-{2B,4B}-Instruct/`                               |
| v2 A/B LoRA、训练状态和日志   | `models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_{a_r8,b_r16}/` |
| 原始多模态数据                | `datasets/raw/visualmath/`                                        |
| v2 SFT 过程监督注册           | `datasets/processed/visualmath/sft/llamafactory_cot_v2/`          |
| v2 测试集独立注册             | `datasets/processed/visualmath/eval/llamafactory_v2/`             |
| 其他派生数据                  | `datasets/processed/visualmath/{dpo,grpo}/`                       |
| 实验配置                      | `configs/visualmath/{model,sft,dpo,grpo,inference}/`              |
| 算法与评测代码                | `src/visualmath/{data,eval,rewards,profiling}/`                   |
| 教学 Notebook、命令入口       | `notebooks/visualmath/`、`scripts/visualmath/`                  |
| 量化实验代码与配置            | `model_quantization/`                                             |
| 量化模型产物                  | `models/merged/`、`models/quantized/`                           |
| 量化实验结果                  | `results/quantization/`                                           |
| 模型部署与性能实验设计        | `deploy/`                                                         |
| 预测与实验结果                | `results/visualmath/{baseline,sft,dpo,grpo,inference}/`           |
| 启动和监控日志                | `outputs/logs/visualmath/`                                        |
| 当前报告、revision 和哈希清单 | `reports/`、`manifests/`                                        |

数据源为 [M3CoT](https://aclanthology.org/2024.acl-long.446/)、[MMK12](https://huggingface.co/datasets/FanqingM/MMK12)、[Geometry3K](https://arxiv.org/abs/2105.04165)、[MathVista](https://arxiv.org/abs/2310.02255)、[MathVerse](https://arxiv.org/abs/2403.14624)；不同来源没有直接合并。
数据统计、许可证和泄漏风险分别见 [数据审计](reports/data_audit.md)、
[资源清单](reports/visualmath_resources.md)；训练排除项见 `manifests/visualmath_exclusions.json`。
数学 test 241 题未并入训练、偏好对或奖励标签构造；但已被多次查看，属于探索性评测，
不能再称为未接触的最终盲测，也不能排除观察结果对后续研究选择的影响。

旧答案监督数据 `sft/llamafactory/`、纯文本模型和数据、历史预测与版本清单均保留；
后续主线只使用多模态数据。历史实验摘要放回对应 `results/`，过时计划和验收报告已清理。
模型、数据、环境、缓存和训练产物不提交 Git；代码、配置、必要报告及小型版本清单适合纳入管理。
