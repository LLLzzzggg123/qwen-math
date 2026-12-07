# LLM Post-training & Inference Optimization Lab

当前主线：使用 Qwen3-VL 与带图数学题学习 Baseline → SFT → DPO → GRPO → vLLM 推理优化。
实验以理解并修改 Loss、Reward、训练循环和推理实现为目标，保留手写代码与教学 Notebook。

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
GRPO 部分先展示奖励初试与离线审计，再展示仅答案奖励和加入重复惩罚的全量训练曲线与测试成绩。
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

G4 在每题内遍历把 8 条拆成两个 4 条组的 **35 种划分**，先在题内取均值。G8 直接把 8 条组成一组。两套视觉分来自同一作者式提示词下的 **Qwen3-8B（BF16）** 和 **Qwen3-14B-AWQ（4-bit）**，两版各有 **640/640 条有效判分**。

| 全同分组比例 | 仅答案 `C` | 加 4 词重复惩罚 `C − 0.10P` | 再加 8B 的视觉分 | 再加 14B 的视觉分 |
| --- | ---: | ---: | ---: | ---: |
| **G4** | 41.36% | 31.05% | 11.68% | 22.57% |
| **G8** | 22.50% | 13.75% | 3.75% | 10.00% |

8B 让更多组产生了分差。接下来用盲审检查这些分差的方向和合理性。

### 视觉裁判对照：Qwen3-8B 与 Qwen3-14B-AWQ

固定修订事实、回答和作者式二分类提示词。单事实复核每题抽一条回答和一个事实，涵盖 **32 道题**。排序盲审在答案分和重复扣分都相同的回答中抽取 **22 对**，由助手对照原图和回答先判定是否有高低。

| 复核指标 | Qwen3-8B | Qwen3-14B-AWQ |
| --- | ---: | ---: |
| 单事实奖励错误 | 6/32 | **3/32** |
| 应该加分却漏奖 | 6/25 | **2/25** |
| 不该加分却误奖 | **0/7** | 1/7 |
| 有明确高低时排对 | 3/8 | **4/8** |
| 有明确高低却判并列 | 5/8 | **4/8** |
| 应并列却被拉开 | 3/14 | **0/14** |

![同一提示词下，8B 和 14B 对事实漏奖、误奖及同题排序的错误](docs/grpo/assets/cpv80_judge_comparison.png)

另抽 **12 对**此前未参加排序盲审的回答。8B 与 14B 的并列误拆分别为 **4/9 和 1/9**，有明确方向时分别排对 **3/3 和 2/3**。两批盲审中，14B 都较少错误拉开分差。原有 8 对的方向判对率只有 **50%**，**视觉奖励仍未达到在线 GRPO 的 80% 排序验收门槛**。样本量较小，这组对比也包含参数规模和权重量化精度的差异。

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

## GRPO 全量训练：答案奖励与重复惩罚

本节记录早于上述 G4/G8 审计完成的 R0、R1 历史训练。R1 使用当时的 word4 惩罚，上节初试使用后来加入免罚区间的版本。

R0 和 R1 分别从 **Qwen3-VL-4B-Instruct 的 SFT B** 初始化，用 ms-swift 在 M3CoT 数学 Train 的全部 **812 题**上各跑 1 个 epoch。每题在线采样 4 条回答，形成一组，单轮共 **812 个优化步、3248 条训练回答**。两组使用相同的固定 SFT B 参考策略、学习率 `1e-6`、KL 系数 `0.04` 和 2048 Token 的训练生成上限。两组均屏蔽达到生成上限的回答在策略 Loss 中的直接贡献。

| 实验 | 奖励构建 |
| --- | --- |
| **R0，仅答案奖励** | `R = C`。读取末行 `FINAL_ANSWER` 的外层选项，匹配标签得 1，选错或解析失败得 0。 |
| **R1，答案＋word4 重复惩罚** | `R = C − 0.10 × P_word`。按空白分词，计算连续 4 词片段。`P_word = 1 − 不同片段数 / 全部片段数`，无 4 词片段时记 0。重复片段越多，扣分越多。 |

### 812 步训练曲线

两张训练图横轴均为实际优化步。浅线是逐步原始数据，深线是后向 41 步平均。六个面板依次是 **GRPO Loss、总奖励、答案奖励 C、相对冻结 SFT B 的 KL、平均生成 Token 数、达到长度上限的回答比例**。前三项分别看优化目标、奖励信号与实际答对情况。KL 看策略偏移，长度和截断看生成预算及 Loss 屏蔽情况。两张图的 Loss、总奖励及 KL 纵轴范围不同，比较时应读实际刻度。

**R0，仅答案奖励**

![R0 的 812 步 GRPO Loss、答案奖励、总奖励、KL、生成长度和截断率](docs/grpo/assets/full_train_r0_curves.png)

**R1，答案＋word4 重复惩罚**

![R1 的 812 步 GRPO Loss、答案奖励、总奖励、KL、生成长度和截断率](docs/grpo/assets/full_train_r1_curves.png)

**R1 的奖励分解**。图 c 画的是负号版本的原始重复项 `−P_word`，图 d 画的是实际进入总奖励的 `−0.10 × P_word`，全程平均约为 `−0.00783`。图 e 画的是同题 4 条回答的总奖励标准差，图 f 对应训练截断比例。

![R1 的答案奖励、重复惩罚原始值和加权贡献、组内奖励标准差](docs/grpo/assets/full_train_r1_rewards.png)

| 全程统计 | R0，仅答案 | R1，答案＋重复惩罚 |
| --- | ---: | ---: |
| 平均答案奖励 C | 0.54865 | 0.54895 |
| 平均总奖励 | 0.54865 | 0.54112 |
| 平均 GRPO Loss | −0.03364 | −0.04547 |
| 平均 KL / 单步最大 KL | 0.00169 / 0.02733 | 0.00151 / 0.00750 |
| 平均输出 Token 数 | 419.30 | 400.88 |
| 训练回答截断 | 189/3248（5.82%） | 170/3248（5.23%） |
| 同题 4 条回答总奖励全同分 | 342/812（42.12%） | 59/812（7.27%） |

加入 word4 后，更多题在同组回答之间有了分差。R1 有 281/812 步的答案分全相同，只靠重复项产生分差。两组平均训练答案分接近，曲线均未持续上升。R0 后段的 KL 尖峰更高，R1 平均输出略短、训练截断略少。这些是各次训练的观测，测试端单独按下面的协议计分。

### M3CoT 数学测试结果

用 LLaMA-Factory 在相同的 **241 道原始 Test 题**上评测，使用完整 v2 图文输入、贪婪生成、最大输出 4096 Token、batch 4，并按严格的末行外层选项协议判分。

| 模型 | 实际测试权重 | 答对 / 总题数 | 准确率 | 相对 SFT B |
| --- | --- | ---: | ---: | ---: |
| SFT B | GRPO 共同起点 | 127/241 | 52.70% | — |
| R0，仅答案奖励 | `checkpoint-812` | 119/241 | 49.38% | −8 题 |
| R1，答案＋word4 | `checkpoint-800` | **129/241** | **53.53%** | **＋2 题** |
| N1，答案＋词/字符/Token 循环惩罚，屏蔽截断 | `final-812` | 128/241 | 53.11% | ＋1 题 |
| N2，同 N1 的奖励，保留截断回答的 Loss | `final-812` | 128/241 | 53.11% | ＋1 题 |

R1 的训练图覆盖全部 812 步，表里的 129/241 来自第 800 步权重。R0 同次训练的第 200 步曾得 126/241，到第 812 步为 119/241。重复惩罚分支相对 SFT B 的最高观察结果是多答对 2 题，仍需匹配检查点和多随机种子来判断稳定性。

[R0 逐步曲线数据](docs/grpo/data/full_train/r0_curves.csv) · [R1 逐步曲线数据](docs/grpo/data/full_train/r1_curves.csv) · [R1 逐步奖励分解](docs/grpo/data/full_train/r1_rewards.csv) · [测试结果 CSV](docs/grpo/data/full_train/test_results.csv) · [来源与 SHA256](docs/grpo/data/full_train/manifest.json) · [完整训练复盘](reports/grpo_training_review_20261117.md)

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
| vLLM 部署与性能实验                        | [部署入口](deploy/README.md)                                      |
| Notebook 内核选择                          | [Notebook 说明](notebooks/README.md)                              |
| Git 管理                                   | [Git 工作流程](reports/git_workflow.md)                           |

网页启动命令（单行，无需激活环境）：

```bash
bash /data/lzg/llm-practise/scripts/visualmath/run_llamafactory.sh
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
