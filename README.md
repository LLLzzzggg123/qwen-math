# LLM Post-training & Inference Optimization Lab

## 项目意义

用 Qwen3-VL-4B 解带图数学题，研究两件事：给模型示范解题过程能带来多大提升？在这个基础上，按答案、输出重复和读图事实给回答打分，还能改善什么？

- **实验发现。** 在同一套 241 道 M3CoT 数学题和判分协议下，过程监督 SFT 将准确率从 **39.83% 提高到 52.70%**，多答对 31 题。全量 GRPO 对照中，视觉奖励让原本同分的 298 组回答中有 **115 组**拉开分差。加视觉奖励的版本在测试集上比对照组多答对 3 题，配对置信区间跨过零，准确率差异仍属探索性结果。
- **学习价值。** 项目提供教学 Notebook 和实验代码，可以跟着一条图文样本看哪些 Token 参与 SFT Loss、LoRA 更新哪些参数，再看同一道题的多条回答如何通过奖励形成组内优势，最后用 vLLM 部署并发出图文请求。 [SFT 实验记录](docs/sft/README.md) · [GRPO 单步 Notebook](notebooks/visualmath/02_grpo_one_step.ipynb) · [vLLM 部署 Notebook](notebooks/visualmath/03_vllm_deployment.ipynb)

## 当前进度

已完成 Qwen3-VL-4B-Instruct 的 M3CoT 数学 v2 LoRA SFT 对照：812 条训练、112 条原始验证，
训练 3 轮、153 次参数更新。v2 保留完整 context，使用 qwen3_vl_nothink。
相同 241 道原始测试题的 LlamaFactory 前后对照结果为：

| 模型                      | 答对题数 | 准确率 | 解析成功率 |
| ------------------------- | -------- | ------ | ---------- |
| 原始 4B，v2               | 96/241   | 39.83% | 80.50%     |
| SFT A，rank 8 / alpha 16  | 111/241  | 46.06% | 80.08%     |
| SFT B，rank 16 / alpha 32 | 127/241  | 52.70% | 82.99%     |

统一使用贪婪生成、最大输出 4096、Batch 4、相同模板与图片处理，按项目严格 FINAL_ANSWER
规则判分。A/B 相对 v2 原始模型分别提升 6.22 / 12.86 个百分点；这不是官方 Benchmark 分数，
ROUGE/BLEU 也不代表数学准确率。完整结果见 [最新对照报告](reports/llamafactory_m3cot_v2_ab_comparison_out4096_b4.md)。

专项复核发现 v1 注册遗漏了 3 条训练、4 条测试的非空 context；v2 已修复。
v1 的 95/241 → 119/241 分数作为原协议记录保留，不能直接混入 v2 计算提升。
完整字段检查、5 个原始/注册样本、实际 Loss Mask 和改进计划见 [本轮复核](reports/sft_full_v1_review.md)。

32 条过拟合实验已运行但未达到稳定记忆；500 条子集保留，未单独执行该轮实验。
GRPO 部分先展示奖励初试与离线审计，再对比有无视觉奖励的 812 步全量训练曲线及 Val/Test 结果。
vLLM 已有逐步部署教学 Notebook；DPO 正式对照、vLLM 性能优化和 verl 分布式实验尚未完成。

## SFT 过程与结果

已完成的 [SFT 实验记录](docs/sft/README.md) 包括数据审计与转换、参考推理监督、
Teacher Forcing、Loss Mask、LoRA 位置和参数、A/B 训练与验证曲线，以及原始模型的同协议对照。

| 内容                     | 链接                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| 完整实验过程、配置与结论 | [SFT 实验记录](docs/sft/README.md)                                       |
| 原始训练与验证数值       | [小型 CSV / JSON](docs/sft/data/)                                        |
| 曲线可编辑版             | [PDF](docs/sft/assets/sft_loss.pdf) / [SVG](docs/sft/assets/sft_loss.svg) |

![SFT A/B训练与验证Loss](docs/sft/assets/sft_loss.png)

两组均训练153步；浅线为全部训练记录，深线为后向7步均值，右图仅连接三次实际验证。
SFT B 验证交叉熵为 0.502824 → 0.476732 → 0.474812，测试准确率为52.70%，比原始模型提高12.86个百分点。
这支持当前任务的改善，不等于已证明无过拟合或视觉理解全面提升。图片与小型数值文件随文档保存，GitHub无需访问服务器本地目录。

## GRPO 奖励初试：G4/G8 离线审计

固定 **Qwen3-VL-4B-Instruct + SFT B**，在 M3CoT 数学 Train 上选 **80 道题**，每题采样 **8 条**，共 **640 条回答**。题目覆盖图中文字读取（41 题）、几何图形（24 题）和表格（15 题）。本节使用逐图复核并修正 3 处抄录错误后的 **224 条参考视觉事实**，复用同一批回答，解题模型权重固定。

| 奖励项 | 构建方法 |
| --- | --- |
| 答案正确性 `C` | 从末行 `FINAL_ANSWER` 读取外层选项，与标准答案匹配得 1，否则得 0。 |
| 重复惩罚 `P` | 检查连续词片段重复、字符循环和真实生成 Token 周期，三项取最大值。词项设 0.20 免罚区间和 128 Token 门槛，总奖励扣 `0.10P`。G4/G8 主对照固定 4 词，窗口消融另列。 |
| 视觉事实覆盖率 `V` | 解题模型收到原图和题面。文本裁判收到参考事实与完整回答，使用 Perception-R1 作者式提示词，逐项输出是否明确表达该事实（0 或 1）。程序约束编号与项数，用判为支持的事实数除以固定的参考事实总数，按 `0.10V` 加分。 |

### G4/G8 组内分差

G4 在每题内遍历把 8 条拆成两个 4 条组的 **35 种划分**，先在题内取均值。G8 直接把 8 条组成一组。三套视觉分来自同一作者式提示词下的 **Qwen3-8B（BF16）**、**Qwen3-14B-AWQ** 和 **Qwen3-32B-AWQ**，各有 **640/640 条有效判分**。

| 全同分组比例 | 仅答案 `C` | 加 4 词重复惩罚 `C − 0.10P` | 再加 8B 的视觉分 | 再加 14B 的视觉分 | 再加 32B 的视觉分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **G4** | 41.36% | 31.05% | 11.68% | 22.57% | 20.96% |
| **G8** | 22.50% | 13.75% | 3.75% | 10.00% | 8.75% |

8B 让更多组产生了分差。接下来用盲审检查这些分差的方向和合理性。

### 视觉裁判对照：Qwen3-8B、14B-AWQ 与 32B-AWQ

固定修订事实、回答和作者式二分类提示词。单事实复核每题抽一条回答和一个事实，涵盖 **32 道题**。排序盲审在答案分和重复扣分都相同的回答中抽取 **22 对**，由助手对照原图和回答先判定是否有高低。

| 复核指标 | Qwen3-8B | Qwen3-14B-AWQ | Qwen3-32B-AWQ |
| --- | ---: | ---: | ---: |
| 单事实奖励错误 | 6/32 | **3/32** | 4/32 |
| 应该加分却漏奖 | 6/25 | 2/25 | 2/25 |
| 不该加分却误奖 | 0/7 | 1/7 | 2/7 |
| 有明确高低时排对 | 3/8 | 4/8 | **6/8** |
| 有明确高低却判并列 | 5/8 | 4/8 | **2/8** |
| 应并列却被拉开 | 3/14 | **0/14** | 2/14 |

![同一提示词下，8B、14B 和 32B 对事实漏奖、误奖及同题排序的错误](docs/grpo/assets/cpv80_judge_comparison.png)

另抽 **12 对**此前未参加排序盲审的回答。8B、14B、32B 的并列误拆分别为 **4/9、1/9、0/9**，有明确方向时分别排对 **3/3、2/3、2/3**。在主盲审中，14B 的单事实错误与并列误拆最少，32B 判对的高低最多（**6/8，75%**），仍低于本项目预设的 **80%** 门槛。样本量较小，8B 与两个 AWQ 版本的对比同时包含参数规模和量化精度的差异。

### 重复惩罚对照：4、8、20 词

参考 Perception-R1 的 20 词窗口，在本地保护版中只替换词窗口大小。三组采用相同的免罚门槛、字符检测、真实 Token 检测和奖励权重。640 条回答用来统计惩罚触发量，另用历史已复核案例检查正常复述与严重循环。

| 检查项 | 4 词 | 8 词 | 20 词 |
| --- | ---: | ---: | ---: |
| 触发惩罚的回答 | 60/640 | 36/640 | 29/640 |
| 截断回答中触发惩罚 | 31/33 | 30/33 | 26/33 |
| 检出已复核的严重循环 | 2/2 | 2/2 | 2/2 |
| 误扣已复核的正常复述 | 4/4 | 0/4 | 0/4 |

![5 条复核回答在 4、8、20 词窗口下的惩罚信号，按题号和回答索引标记](docs/grpo/assets/cpv80_repetition_windows.png)

在 1334/7 和 1304/3 中，模型反复套用相同句式，只替换数字。8 词仍能扣分，20 词因完整片段变化而漏检。542/1 的长串数字由字符或 Token 检测捕获，所以三个窗口都能扣分。**8 词适合作为与 4 词对照的候选**。本轮的触发数和截断交集是离线统计，实际训练后循环、截断和准确率还需对照。

[图表数据与来源校验值](docs/grpo/data/cpv80/latest_audit.json) · [视觉事实复核报告](reports/grpo_cpv_visual_fact_reaudit_20261207.md) · [提示词和窗口消融报告](reports/grpo_perception_r1_ablation_20261207.md) · [早期 40 题过程奖励审计](docs/grpo/group_pilot_20261203.md)

## GRPO 全量训练：答案、重复与视觉奖励

A、B 都从 **Qwen3-VL-4B-Instruct + SFT B** 初始化策略，并冻结一份 SFT B 作为参考。两组用 ms-swift 按同一顺序遍历 M3CoT 数学 Train 的 **812 题**，每题在线采样 **4 条**，各完成 **812 个优化步、3248 条回答**。学习率为 `1e-6`，KL 系数为 `0.04`，训练输出上限为 2048 Token。截断回答仍参与组内评分，其生成 Token 在计算策略 Loss 时被整条屏蔽。B 从 `checkpoint-100` 恢复后完成剩余 712 步。

| 实验 | 总奖励 | 奖励构建 |
| --- | --- | --- |
| **A，答案＋重复** | `R = C − 0.10 × P₈` | `C` 严格匹配末行的外层选项。`P₈` 取带免罚区间的连续 8 词重复项、长字符循环和真实 Token 周期三者的最大值。 |
| **B，追加视觉奖励** | `R = C − 0.10 × P₈ + 0.10 × V` | 冻结的 Qwen3-32B-AWQ 按原图参考事实打分，`V` 等于回答明确表达的事实数除以参考事实总数。805 道题可打分，剩余 7 道固定 `V=0`。 |

### 812 步训练曲线

两图横轴均为真实优化步。蓝灰线为 A，绿色虚线为 B，浅线对应单步日志，深线是最近 41 步的平均。第 100 步的灰色竖虚线标记 B 的续训位置。

![A/B 奖励曲线，上排是 C、P₈、V 原始分，下排是重复扣分、视觉加分及共享奖励](docs/grpo/assets/cpv_full_20261208_learning.png)

**图 1　奖励分解。** **a–c** 分别为答案分 `C`、重复惩罚 `P₈` 和视觉事实分 `V` 的原始值，每步取同题四条回答的平均。`P₈` 越高，实际扣分越多。c 的绿色线包含 7 个 `V=0` 的题，紫色点线只统计裁判成功评分的组。**d** 是实际扣分 `−0.10 × P₈`，**e** 是 B 的实际加分 `+0.10 × V`，**f** 使用相同的 `C − 0.10 × P₈` 比较 A、B。两组的总奖励公式标在图顶。 [奖励曲线 PDF](docs/grpo/assets/cpv_full_20261208_learning.pdf)

![A/B 的训练 Loss、参考 KL、裁剪前梯度范数、生成长度、截断率和有效 Loss Token](docs/grpo/assets/cpv_full_20261208_health.png)

**图 2　训练状态与生成开销。** **a** 是实际 GRPO Loss，**b** 是相对冻结 SFT B 的 KL 原值，Loss 中按 `0.04` 加权。**c** 是裁剪前梯度范数，棕色横虚线是阈值 `1.0`。**d** 是每条回答的平均生成 Token 数，**e** 是单步四条回答的截断比例，**f** 是同题四条回答合计进入 Loss 的有效 Token 数。 [训练曲线 PDF](docs/grpo/assets/cpv_full_20261208_health.pdf)

| 全程统计 | A，答案＋重复 | B，追加视觉奖励 |
| --- | ---: | ---: |
| 训练采样正确率 | 1815/3248（55.88%） | 1800/3248（55.42%） |
| 平均重复扣分 / 视觉加分 | −0.00335 / — | −0.00320 / +0.08215 |
| 平均 KL / 单步最大 KL | 0.001527 / 0.009656 | 0.001483 / 0.006669 |
| 训练截断 | 203/3248（6.25%） | 174/3248（5.36%） |
| 同题四条回答总奖励全同分 | 281/812（34.61%） | 183/812（22.54%） |

### M3CoT 数学验证与测试结果

使用 LLaMA-Factory 加载 A、B 的第 812 步最终 LoRA，按完整 v2 图文输入、`qwen3_vl_nothink`、贪婪生成、最多 4096 个新 Token、batch 4 和严格的末行外层选项协议评测。

| 模型 | 验证集（112 题） | 测试集（241 题） | Test 截断率 |
| --- | ---: | ---: | ---: |
| SFT B，历史同协议参照 | 65/112（58.04%） | 127/241（52.70%） | — |
| A，第 812 步 | 65/112（58.04%） | 125/241（51.87%） | 34/241（14.11%） |
| B，第 812 步 | **68/112（60.71%）** | **128/241（53.11%）** | 37/241（15.35%） |

**简短分析。** 在 B 的同一批训练回答上复算，视觉奖励让原本全同分的 298 组中有 **115 组**产生了分差。B 在 Val 和 Test 均比 A 净多答对 3 题，Test 比历史 SFT B 多答对 1 题。B 相对 A 的 Test 准确率差为 **+1.24 个百分点**，配对 95% 区间为 **−4.56 至 +6.64 个百分点**。B 的训练截断率较低，Test 多截断 3 题。视觉项改变了组内训练信号，单种子下的准确率差异仍是探索性结果。

[本轮全量报告与逐图说明](reports/grpo_cpv_full_training_20261209.md) · [812 步曲线数据](docs/grpo/data/cpv_full_20261208/steps.csv)

<a name="grpo-全量训练答案奖励与重复惩罚"></a>

[历史 R0、R1、N1/N2 全量训练与测试](reports/grpo_training_review_20261117.md)

## 日常入口

| 内容                                       | 使用说明                                                         |
| ------------------------------------------ | ---------------------------------------------------------------- |
| 当前报告、资源与审计                       | [报告索引](reports/README.md)                                     |
| SFT 过程、Loss 与测试结果                  | [SFT 实验记录](docs/sft/README.md)                                |
| GRPO 奖励初试、G4/G8 对照与视觉事实盲审    | [80 题离线审计](#grpo-奖励初试g4g8-离线审计)                    |
| LlamaFactory 环境与网页                    | [环境与启动](reports/llamafactory_environment.md)                 |
| SFT 数据、完整配置与划分                   | [过程监督数据](reports/llamafactory_m3cot_cot.md)                 |
| 测试集注册、前后评测命令                   | [测试集与评测](reports/llamafactory_m3cot_test.md)                |
| 硬件、其他隔离环境                         | [硬件与环境](reports/visualmath_environment_3_2.md)               |
| 手写训练循环与教学脚本                     | [脚本说明](scripts/visualmath/README.md)                          |
| 图文输入、前向传播、生成与判分             | [教学 Notebook](notebooks/visualmath/00_baseline.ipynb)           |
| ms-swift GRPO：采样、奖励、Loss 与一次更新 | [GRPO 教学 Notebook](notebooks/visualmath/02_grpo_one_step.ipynb) |
| ms-swift 正式 GRPO：配置、启动、日志与恢复 | [GRPO 训练说明](configs/visualmath/grpo/README.md)                |
| vLLM 部署与性能实验                        | [vLLM 部署 Notebook](notebooks/visualmath/03_vllm_deployment.ipynb)                                      |
| Notebook 内核选择                          | [Notebook 说明](notebooks/README.md)                              |
| Git 管理                                   | [Git 工作流程](reports/git_workflow.md)                           |

在项目根目录运行以下命令启动网页，无需提前激活环境。

```bash
bash scripts/visualmath/run_llamafactory.sh
```

LlamaFactory 训练和预测使用 `envs/llamafactory`；基线/SFT Notebook 与手写代码使用 `envs/vlm-train`。
GRPO 教学 Notebook 使用 `envs/vlm-rl`，`envs/vlm-infer` 用于 vLLM 研究。
原有环境均保留，不混装升级。

## 资源与目录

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
| 模型部署与性能实验设计        | `deploy/`                                                         |
| 预测与实验结果                | `results/visualmath/{baseline,sft,dpo,grpo,inference}/`           |
| 启动和监控日志                | `outputs/logs/visualmath/`                                        |
| 当前报告、revision 和哈希清单 | `reports/`、`manifests/`                                        |

数据源为 M3CoT、MMK12、Geometry3K、MathVista、MathVerse；不同来源没有直接合并。
数据统计、许可证和泄漏风险分别见 [数据审计](reports/data_audit.md)、
[资源清单](reports/visualmath_resources.md)；训练排除项见 `manifests/visualmath_exclusions.json`。
数学 test 241 题未并入训练、偏好对或奖励标签构造；但已被多次查看，属于探索性评测，
不能再称为未接触的最终盲测，也不能排除观察结果对后续研究选择的影响。

旧答案监督数据 `sft/llamafactory/`、纯文本模型和数据、历史预测与版本清单均保留；
后续主线只使用多模态数据。历史实验摘要放回对应 `results/`，过时计划和验收报告已清理。
模型、数据、环境、缓存和训练产物不提交 Git；代码、配置、必要报告及小型版本清单适合纳入管理。
