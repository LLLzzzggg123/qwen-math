# GRPO各奖励随训练步变化：曲线与健康性判断

日期：2026-11-18。只读已审计Train日志，不重新生成、训练或改历史评分；没有读取Test题。

## 先看两张总览

![原始奖励总览](../results/visualmath/grpo/reward_curves_20261118/raw_rewards_overview.png)

![加权辅助贡献总览](../results/visualmath/grpo/reward_curves_20261118/auxiliary_contributions_overview.png)

## 图怎么读

- 横轴是优化步，每步同一道题4条回答；纵轴为这4条回答的平均分。
- 原始奖励中C/I/V/S为0—1，重复项与-E为-1—0；加权贡献才加入总奖励。P1的E只记录诊断、权重0，原始图以虚线显示。
- 浅线保留全部原始训练步，深线为后向移动平均，窗口是该轮步数5%四舍五入、至少3步；起始窗口只用已有记录。没有插值、删除异常值或虚构误差带。
- 同类图使用固定纵轴；不同题池/Prompt的实验不能按奖励绝对值排名。每个训练步不是独立seed；Reward随题目难度和采样变化，不能要求单调上升。
- SD面板是同题4条回答总奖励的样本标准差，不是置信区间。均值很高但SD=0，该组仍不能提供相对优势信号。

## 总体判断

**数值链路正常，不等于奖励语义健康。** 所有曲线来自逐回答分项核对后的完整4076步、16304回答；原始值及加权和核对通过。
正确性项可信但稀疏；重复项有信号，但会对正常复述产生细小排序，组内标准化后作用可放大。内层/视觉项混有格式失败。过程S覆盖不足，E存在实际误罚，当前过程版本不宜未经修订直接扩大训练。

P2至少3条明确误罚：第8步两条正确回答中，初始y=14与新条件下y=-49被混为同一阶段；第29步合法4x=9y=30被错误当作恒等式冲突。另有第55步远距离更正未被识别的疑点。图中的E脉冲不能直接解释为真实数学错误。
这些标签及复核来自AI助手，非独立人类专家金标；详见[逐步奖励审计](grpo_reward_health_20261117.md)。

| 实验 | 步数 | 平滑窗口 | 总分零方差组 | 单轮图 |
|---|---:|---:|---:|---|
| R0 | 812 | 41 | 42.12% | [PNG](../results/visualmath/grpo/reward_curves_20261118/R0/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/R0/reward_curves.pdf) |
| R1 | 812 | 41 | 7.27% | [PNG](../results/visualmath/grpo/reward_curves_20261118/R1/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/R1/reward_curves.pdf) |
| N1 | 812 | 41 | 5.54% | [PNG](../results/visualmath/grpo/reward_curves_20261118/N1/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/N1/reward_curves.pdf) |
| N2 | 812 | 41 | 6.16% | [PNG](../results/visualmath/grpo/reward_curves_20261118/N2/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/N2/reward_curves.pdf) |
| A | 96 | 5 | 4.17% | [PNG](../results/visualmath/grpo/reward_curves_20261118/A/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/A/reward_curves.pdf) |
| B | 96 | 5 | 0.00% | [PNG](../results/visualmath/grpo/reward_curves_20261118/B/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/B/reward_curves.pdf) |
| E1 | 254 | 13 | 0.79% | [PNG](../results/visualmath/grpo/reward_curves_20261118/E1/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/E1/reward_curves.pdf) |
| E2 | 254 | 13 | 0.79% | [PNG](../results/visualmath/grpo/reward_curves_20261118/E2/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/E2/reward_curves.pdf) |
| P1 | 64 | 3 | 6.25% | [PNG](../results/visualmath/grpo/reward_curves_20261118/P1/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/P1/reward_curves.pdf) |
| P2 | 64 | 3 | 1.56% | [PNG](../results/visualmath/grpo/reward_curves_20261118/P2/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/P2/reward_curves.pdf) |

## R0：R0: Answer Only

答案C与总奖励完全相同；组内总分无差异的步占42.12%。正确性信号可信但稀疏，不能期待奖励每步上升。

![R0奖励曲线](../results/visualmath/grpo/reward_curves_20261118/R0/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.55675 | 0.54141 | 1 |

## R1：R1: Word4 Repetition

重复项增加组内区分，但281/812步仅由重复项提供差异。细小复述差别经标准化也能产生明显Advantage；不能把零方差减少当成能力提升。

![R1奖励曲线](../results/visualmath/grpo/reward_curves_20261118/R1/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.56595 | 0.53681 | 1 |
| Repetition | -0.06905 | -0.08182 | 0.1 |

## N1：N1: Loop, Truncation Mask On

字符/Token循环检测有触发，但大部分负贡献仍来自word4；185条受罚回答同时被直接Loss Mask。链路正常，惩罚与Mask交互需解释。

![N1奖励曲线](../results/visualmath/grpo/reward_curves_20261118/N1/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.55521 | 0.52147 | 1 |
| Repetition | -0.07015 | -0.08599 | 0.1 |

## N2：N2: Loop, Truncation Mask Off

奖励定义与N1相同，取消截断Loss过滤。字符/Token循环偶发触发，总奖励仍波动，不能依据总Reward高低归因Mask优劣。

![N2奖励曲线](../results/visualmath/grpo/reward_curves_20261118/N2/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.53221 | 0.55061 | 1 |
| Repetition | -0.08308 | -0.07772 | 0.1 |

## A：A: Inner Answer

内层奖励有组内差异，小题池中训练C/Reward上升不能代表泛化；仍存在数学正确但图内选项未通过的情况。

![A奖励曲线](../results/visualmath/grpo/reward_curves_20261118/A/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.58750 | 0.67500 | 1 |
| Repetition | -0.05772 | -0.03127 | 0.1 |
| Inner I | 0.47500 | 0.61875 | 0.2 |

## B：B: Inner + Visual

视觉项非恒定，提供了额外排序信号；事实字段有解析失败，事实答对与整体解题正确是不同目标。

![B奖励曲线](../results/visualmath/grpo/reward_curves_20261118/B/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.57500 | 0.72500 | 1 |
| Repetition | -0.06771 | -0.03669 | 0.1 |
| Inner I | 0.44375 | 0.68750 | 0.2 |
| Visual V | 0.52708 | 0.58542 | 0.1 |

## E1：E1: Typed Inner

内层分偏低不能全归因数学能力：适用图内选项回答中791/1000条字段为非单字母，另96条缺失/重复，奖励受协议失败干扰。

![E1奖励曲线](../results/visualmath/grpo/reward_curves_20261118/E1/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.41667 | 0.46569 | 1 |
| Repetition | -0.09585 | -0.05777 | 0.1 |
| Inner I | 0.21569 | 0.25000 | 0.2 |

## E2：E2: Typed Inner + Visual

视觉分在74.41%的组中有变化，非完全失效；但IMAGE_CHOICE有794/1000条非单字母、97条缺失/重复，内层奖励的健康性不足。

![E2奖励曲线](../results/visualmath/grpo/reward_curves_20261118/E2/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.44608 | 0.46569 | 1 |
| Repetition | -0.06696 | -0.07458 | 0.1 |
| Inner I | 0.18627 | 0.20588 | 0.2 |
| Visual V | 0.35376 | 0.53186 | 0.1 |

## P1：P1: Process Coverage

S=0回答137/256，其中完全未识别76条，存在覆盖偏置。图中-E仅是诊断原始分，权重0，不参与P1更新。

![P1奖励曲线](../results/visualmath/grpo/reward_curves_20261118/P1/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.63462 | 0.86538 | 1 |
| Repetition | -0.03073 | -0.03576 | 0.1 |
| Process S | 0.31763 | 0.35897 | 0.1 |
| Error -E | -0.03846 | -0.11538 | 0 |

## P2：P2: Process + Critical Error

S=0回答130/256，完全未识别67条。E触发15条，已查出至少3条明确误罚；曲线有变化不代表过程判分正确，当前错误项不宜直接扩大使用。

![P2奖励曲线](../results/visualmath/grpo/reward_curves_20261118/P2/reward_curves.png)

首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。

| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |
|---|---:|---:|---:|
| Answer C | 0.71154 | 0.78846 | 1 |
| Repetition | -0.02770 | -0.03809 | 0.1 |
| Process S | 0.34487 | 0.33974 | 0.1 |
| Error -E | -0.05769 | -0.07692 | 0.02 |

## 复现与文件

`envs/vlm-rl/bin/python scripts/visualmath/plot_grpo_rewards.py`。使用现有环境和CPU；未安装软件。
每张图附PDF/SVG、原始值和平滑值CSV；输入哈希、图表约定及QA记录在results/visualmath/grpo/reward_curves_20261118/。
若要继续实验，优先验收字段协议、修复变量阶段与约束核验、扩大过程规则覆盖，并用已发现的真实误罚构建回归样例。曲线不能替代这些语义验收。
