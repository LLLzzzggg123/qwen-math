# GRPO奖励逐步日志与健康性审计

日期：2026-11-17。只读历史Train日志；没有重新训练、生成、修改奖励或读取Test题。

覆盖10轮正式训练、4076个优化步、16304条Train回答。每步一组4条；validation/eval回答排除。

## 结论边界

奖励链路数值核对通过，不等于奖励语义已获独立认证。所有分项有限、在规定范围内；逐回答加权和、严格末行答案、逐步均值/样本标准差、截断比例均与历史日志核对。过程证据切片能回到真实原文。
**已发现实际语义误罚：P2至少3条回答触发了错误的关键错误标签，另有1条远距离显式纠错未获撤回。不能把当前过程奖励称为已经健康，也不能把E的触发率称为真实错误率。证据和原因见下节。没有修改历史评分或权重。**
没有发现错误候选的总奖励高于同组正确候选。但同组全对/全错时，辅助分会独立决定相对更新；组内标准化使小权重不等于小更新。额外标签和规则由AI助手整理，非独立专家金标。

## 查出的具体问题：原始证据

以下是本轮按原文、冻结题目规格及已知规则的AI复核；1039与482两题也重新查看原图确认条件，不是新的人类专家金标。统计程序导出的分数仍严格保留历史值，不回填纠正值。

| P2优化步/原日志行 | 实际原文与评分 | 问题 |
|---|---|---|
| 8 / 30、31 | 初始y=14；新条件x=-8后y=-49。S=.5，E=1 | 评分器把后阶段y仍与“初始y=14”比较。两条完整推导正确，变量缺少阶段作用域，属于明确误罚。 |
| 29 / 115 | 4x=9y=30，随后x=15/2、y=10/3。S=.75，E=1 | 合法取等解，却将4x=30与模板右端9y直接作无条件恒等比较；未使用联立约束，误判关键错误。外层答案另有映射错误，与这个数学误罚分开。 |
| 55 / 217 | 先算容量20，自述made a mistake，后重列方程得60。S=1，E=1 | 更正说明离最终正确式较远，现有200字符窗口/撤回词规则没有将错误撤回。作为纠错识别疑点单列。 |

P2共15/256条回答被E触发；至少3条明确误罚，即已发现的误罚占触发回答的下界为20%，不是对全部分布误罚率的估计。第8步第32行也被E触发，但其后续实际算错，不能把该题所有惩罚一概说成误罚。P1同样记录E诊断，但其权重为0；E不是P1的负向训练信号。

[原文完整日志](../results/visualmath/grpo/m3cot_process_p2_20261105/rollouts.jsonl)；[冻结逐题规格](../results/visualmath/grpo/m3cot_process_p2_20261105/train.jsonl)；实现的实体匹配/比较见src/visualmath/rewards/span_process.py。

E2的1000条适用图内选项回答中，794条IMAGE_CHOICE是选项列表/句子等非单字母，97条缺失或重复，只有34条正确单字母。因此图内选项通过率3.4%混入大量协议失败，不代表视觉识别准确率3.4%；数学结果已正确却图内选项未通过有365条。E1同类非单字母791条、字段缺失/重复96条，正确单字母33条。

## 怎样查看每一步

每组per_step.csv一行一个优化步，包含各奖励raw_mean/raw_std/weight/contribution_mean/raw_4，以及总奖励、四条Advantage、Loss、KL和Mask信息。per_response.csv一行一条真实回答，包含原日志行号、每项原始分/权重/贡献、实际Advantage及诊断。
原始rollouts.jsonl在更新前记step=0，metrics.jsonl更新后记step=1。本次CSV统一为step=1，同时保留rollout_step_before_update；没有错位比较。每条回答全文仍在原日志，examples.json只复制少量代表案例。

repetition_raw和error_raw是负数；其他正向项是0—1。error_raw=-E。未启用的分项留空，不补成0；P1的error确有记录但权重为0。

| 实验 | 步数 | 每步分项 | 每条回答 | 原始日志 |
|---|---:|---|---|---|
| R0 | 812 | [CSV](../results/visualmath/grpo/reward_audit_20261117/R0/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/R0/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_b_grpo_full_v1/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_b_grpo_full_v1/rollouts.jsonl) |
| R1 | 812 | [CSV](../results/visualmath/grpo/reward_audit_20261117/R1/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/R1/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_b_grpo_repetition_v1/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_b_grpo_repetition_v1/rollouts.jsonl) |
| N1 | 812 | [CSV](../results/visualmath/grpo/reward_audit_20261117/N1/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/N1/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_noann_n1_full_20261104/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_noann_n1_full_20261104/rollouts.jsonl) |
| N2 | 812 | [CSV](../results/visualmath/grpo/reward_audit_20261117/N2/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/N2/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_noann_n2_full_20261104/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_noann_n2_full_20261104/rollouts.jsonl) |
| A | 96 | [CSV](../results/visualmath/grpo/reward_audit_20261117/A/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/A/per_response.csv) | [metrics](../results/visualmath/grpo/reward_v3_a_inner_20261104/metrics.jsonl) / [rollouts](../results/visualmath/grpo/reward_v3_a_inner_20261104/rollouts.jsonl) |
| B | 96 | [CSV](../results/visualmath/grpo/reward_audit_20261117/B/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/B/per_response.csv) | [metrics](../results/visualmath/grpo/reward_v3_b_visual_20261104/metrics.jsonl) / [rollouts](../results/visualmath/grpo/reward_v3_b_visual_20261104/rollouts.jsonl) |
| E1 | 254 | [CSV](../results/visualmath/grpo/reward_audit_20261117/E1/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/E1/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_final_e1_math_20261105/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_final_e1_math_20261105/rollouts.jsonl) |
| E2 | 254 | [CSV](../results/visualmath/grpo/reward_audit_20261117/E2/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/E2/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_final_e2_visual_20261105/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_final_e2_visual_20261105/rollouts.jsonl) |
| P1 | 64 | [CSV](../results/visualmath/grpo/reward_audit_20261117/P1/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/P1/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_process_p1_20261105/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_process_p1_20261105/rollouts.jsonl) |
| P2 | 64 | [CSV](../results/visualmath/grpo/reward_audit_20261117/P2/per_step.csv) | [CSV](../results/visualmath/grpo/reward_audit_20261117/P2/per_response.csv) | [metrics](../results/visualmath/grpo/m3cot_process_p2_20261105/metrics.jsonl) / [rollouts](../results/visualmath/grpo/m3cot_process_p2_20261105/rollouts.jsonl) |

## 各项真实平均值与组内区分度

原始均值按全部Train回答等权统计；“加权贡献”才是加入总奖励的数值。“有组内差异”按加权分是否变化计算，P1禁用E因此为0。跨实验题池、Prompt不同，不作能力横比。

| 实验 | 分项 | 权重 | 原始均值 | 原始最小/最大 | 平均加权贡献 | 有组内差异 |
|---|---|---:|---:|---|---:|---:|
| R0 | C | 1 | 0.548645 | 0.0000/1.0000 | +0.548645 | 57.88% |
| R1 | C | 1 | 0.548953 | 0.0000/1.0000 | +0.548953 | 58.13% |
| R1 | repetition | 0.1 | -0.078338 | -0.9730/-0.0000 | -0.007834 | 88.42% |
| N1 | C | 1 | 0.537562 | 0.0000/1.0000 | +0.537562 | 59.85% |
| N1 | repetition | 0.1 | -0.085345 | -0.9824/-0.0000 | -0.008534 | 90.27% |
| N2 | C | 1 | 0.557266 | 0.0000/1.0000 | +0.557266 | 58.13% |
| N2 | repetition | 0.1 | -0.079040 | -0.9804/-0.0000 | -0.007904 | 88.79% |
| A | C | 1 | 0.588542 | 0.0000/1.0000 | +0.588542 | 63.54% |
| A | repetition | 0.1 | -0.034875 | -0.9634/-0.0000 | -0.003487 | 79.17% |
| A | inner | 0.2 | 0.522135 | 0.0000/1.0000 | +0.104427 | 67.71% |
| B | C | 1 | 0.640625 | 0.0000/1.0000 | +0.640625 | 59.38% |
| B | repetition | 0.1 | -0.042594 | -0.9471/-0.0000 | -0.004259 | 82.29% |
| B | inner | 0.2 | 0.544271 | 0.0000/1.0000 | +0.108854 | 70.83% |
| B | visual | 0.1 | 0.478299 | 0.0000/1.0000 | +0.047830 | 57.29% |
| E1 | C | 1 | 0.470472 | 0.0000/1.0000 | +0.470472 | 64.57% |
| E1 | repetition | 0.1 | -0.082036 | -0.9685/-0.0000 | -0.008204 | 92.13% |
| E1 | inner | 0.2 | 0.201772 | 0.0000/1.0000 | +0.040354 | 51.97% |
| E2 | C | 1 | 0.481299 | 0.0000/1.0000 | +0.481299 | 62.60% |
| E2 | repetition | 0.1 | -0.075511 | -0.9688/-0.0000 | -0.007551 | 90.16% |
| E2 | inner | 0.2 | 0.203740 | 0.0000/1.0000 | +0.040748 | 61.42% |
| E2 | visual | 0.1 | 0.433317 | 0.0000/1.0000 | +0.043332 | 74.41% |
| P1 | C | 1 | 0.753906 | 0.0000/1.0000 | +0.753906 | 39.06% |
| P1 | repetition | 0.1 | -0.045004 | -0.9644/-0.0000 | -0.004500 | 75.00% |
| P1 | process | 0.1 | 0.359115 | 0.0000/1.0000 | +0.035911 | 65.62% |
| P1 | error | 0 | -0.054688 | -1.0000/-0.0000 | +0.000000 | 0.00% |
| P2 | C | 1 | 0.769531 | 0.0000/1.0000 | +0.769531 | 43.75% |
| P2 | repetition | 0.1 | -0.032781 | -0.8389/-0.0000 | -0.003278 | 82.81% |
| P2 | process | 0.1 | 0.366667 | 0.0000/1.0000 | +0.036667 | 65.62% |
| P2 | error | 0.02 | -0.058594 | -1.0000/-0.0000 | -0.001172 | 15.62% |

## 标准化与截断Mask风险

“仅重复分驱动”表示该组只有重复项的加权分发生变化，正确性及其他辅助项都不变。反事实只删除一个奖励项、在同一批固定回答上重算优势；它不能预测重训结果。“小分差辅助组”定义为C相同、总奖励std非零但小于0.01。

| 实验 | 总分零方差组 | C全相同组 | 仅重复分驱动组 | 小分差辅助组 | 整组直接Loss均被Mask |
|---|---:|---:|---:|---:|---:|
| R0 | 42.12% | 42.12% | 0.00% | 0.00% | 0/812 |
| R1 | 7.27% | 41.87% | 34.61% | 26.35% | 1/812 |
| N1 | 5.54% | 40.15% | 34.61% | 25.99% | 1/812 |
| N2 | 6.16% | 41.87% | 35.71% | 28.33% | 0/812 |
| A | 4.17% | 36.46% | 17.71% | 15.62% | 0/96 |
| B | 0.00% | 40.62% | 8.33% | 8.33% | 0/96 |
| E1 | 0.79% | 35.43% | 18.11% | 14.57% | 1/254 |
| E2 | 0.79% | 37.40% | 5.51% | 3.54% | 0/254 |
| P1 | 6.25% | 60.94% | 10.94% | 7.81% | 0/64 |
| P2 | 1.56% | 56.25% | 9.38% | 7.81% | 0/64 |

负向奖励不一定能直接更新被罚轨迹：overlong_filter=True时，截断回答的直接Policy/KL Loss被屏蔽，但它的奖励仍参与组内均值与Advantage，可能影响其他回答。N2为False。

| 实验 | 分项 | 实际负贡献回答数 | 其中直接Loss被Mask |
|---|---|---:|---:|
| R1 | repetition | 2025 | 164 |
| N1 | repetition | 2059 | 185 |
| N2 | repetition | 2080 | 0 |
| A | repetition | 167 | 4 |
| B | repetition | 176 | 7 |
| E1 | repetition | 651 | 47 |
| E2 | repetition | 621 | 46 |
| P1 | repetition | 121 | 5 |
| P1 | error | 0 | 0 |
| P2 | repetition | 121 | 2 |
| P2 | error | 15 | 0 |

## 辅助字段与过程提取诊断

image_parsed只表示IMAGE_CHOICE字段被提取，不代表它是合法单字母。math_correct_image_incorrect可以来自选项映射错误或格式错误，不能统称识图错误。过程unknown既可能是未覆盖的正确路线，也可能是错误或格式问题；E=0不是“证明没有错误”。

### N1
```json
{
  "p_word": {
    "mean": 0.08461359737370223,
    "positive_count": 2057
  },
  "p_char": {
    "mean": 0.0006927484255124502,
    "positive_count": 4
  },
  "p_token": {
    "mean": 0.0007666977755541872,
    "positive_count": 4
  }
}
```

### N2
```json
{
  "p_word": {
    "mean": 0.07772477783647447,
    "positive_count": 2079
  },
  "p_char": {
    "mean": 0.0018778200698381315,
    "positive_count": 8
  },
  "p_token": {
    "mean": 0.0014188418834667489,
    "positive_count": 5
  }
}
```

### A
```json
{
  "math_parsed": {
    "count": 384,
    "fraction": 0.9713541666666666
  },
  "image_parsed": {
    "count": 384,
    "fraction": 0.9739583333333334
  },
  "facts_parsed": {
    "count": 384,
    "fraction": 0.7135416666666666
  },
  "math_correct": {
    "count": 384,
    "fraction": 0.4921875
  },
  "image_correct": {
    "count": 376,
    "fraction": 0.5611702127659575
  },
  "math_correct_image_incorrect_count": 47,
  "image_protocol_status": {
    "correct_letter": 211,
    "wrong_letter": 156,
    "field_missing_or_duplicate": 9,
    "not_applicable": 8
  }
}
```

### B
```json
{
  "math_parsed": {
    "count": 384,
    "fraction": 0.9661458333333334
  },
  "image_parsed": {
    "count": 384,
    "fraction": 0.9661458333333334
  },
  "facts_parsed": {
    "count": 384,
    "fraction": 0.8307291666666666
  },
  "math_correct": {
    "count": 384,
    "fraction": 0.5182291666666666
  },
  "image_correct": {
    "count": 376,
    "fraction": 0.5797872340425532
  },
  "math_correct_image_incorrect_count": 48,
  "image_protocol_status": {
    "correct_letter": 218,
    "wrong_letter": 146,
    "field_missing_or_duplicate": 12,
    "not_applicable": 8
  },
  "wrong_C_full_visual_count": 32
}
```

### E1
```json
{
  "math_parsed": {
    "count": 1016,
    "fraction": 0.8769685039370079
  },
  "image_parsed": {
    "count": 1016,
    "fraction": 0.9045275590551181
  },
  "facts_parsed": {
    "count": 1016,
    "fraction": 0.5728346456692913
  },
  "math_correct": {
    "count": 1016,
    "fraction": 0.37106299212598426
  },
  "image_correct": {
    "count": 1000,
    "fraction": 0.033
  },
  "math_correct_image_incorrect_count": 361,
  "image_protocol_status": {
    "non_letter_value": 791,
    "field_missing_or_duplicate": 96,
    "correct_letter": 33,
    "not_applicable": 16,
    "wrong_letter": 80
  },
  "p_word": {
    "mean": 0.08203620841442456,
    "positive_count": 651
  },
  "p_char": {
    "mean": 0.0005875755356161875,
    "positive_count": 1
  },
  "p_token": {
    "mean": 0.0006165992556594488,
    "positive_count": 1
  }
}
```

### E2
```json
{
  "math_parsed": {
    "count": 1016,
    "fraction": 0.8740157480314961
  },
  "image_parsed": {
    "count": 1016,
    "fraction": 0.9025590551181102
  },
  "facts_parsed": {
    "count": 1016,
    "fraction": 0.6633858267716536
  },
  "math_correct": {
    "count": 1016,
    "fraction": 0.37303149606299213
  },
  "image_correct": {
    "count": 1000,
    "fraction": 0.034
  },
  "math_correct_image_incorrect_count": 365,
  "image_protocol_status": {
    "non_letter_value": 794,
    "field_missing_or_duplicate": 97,
    "not_applicable": 16,
    "wrong_letter": 75,
    "correct_letter": 34
  },
  "wrong_C_full_visual_count": 154,
  "p_word": {
    "mean": 0.07551133154843294,
    "positive_count": 621
  },
  "p_char": {
    "mean": 0.0,
    "positive_count": 0
  },
  "p_token": {
    "mean": 0.0,
    "positive_count": 0
  }
}
```

### P1
```json
{
  "process_all_unknown_count": 76,
  "process_zero_count": 137,
  "process_full_count": 67,
  "critical_error_count": 14,
  "wrong_C_high_process_count": 9,
  "unknown_relation_total": 1676,
  "p_word": {
    "mean": 0.04500363019044036,
    "positive_count": 121
  },
  "p_char": {
    "mean": 0.0,
    "positive_count": 0
  },
  "p_token": {
    "mean": 0.0036983489990234375,
    "positive_count": 1
  }
}
```

### P2
```json
{
  "process_all_unknown_count": 67,
  "process_zero_count": 130,
  "process_full_count": 63,
  "critical_error_count": 15,
  "wrong_C_high_process_count": 7,
  "unknown_relation_total": 1413,
  "p_word": {
    "mean": 0.03278053176529909,
    "positive_count": 121
  },
  "p_char": {
    "mean": 0.0,
    "positive_count": 0
  },
  "p_token": {
    "mean": 0.0,
    "positive_count": 0
  }
}
```

## 逐步数值示例

以下从真实训练步读取，不是虚构数值。完整四条分项和Advantage见CSV。

### R1第20步
```json
{
  "step": "20",
  "sample_id": "m3cot:mathematics-1018",
  "reward_mean": "0.99828947",
  "reward_std": "0.00099281",
  "advantages_4": "[0.8720285892486572, -1.1799765825271606, -0.21735262870788574, 0.5254097580909729]",
  "C_raw_mean": "1.0",
  "C_contribution_mean": "1.0",
  "repetition_raw_mean": "-0.01710497820749879",
  "repetition_contribution_mean": "-0.001710497820749879"
}
```

### E2第1步
```json
{
  "step": "1",
  "sample_id": "m3cot:mathematics-128",
  "reward_mean": "0.92220402",
  "reward_std": "0.48507801",
  "advantages_4": "[0.5666761994361877, -1.4930148124694824, 0.5619041919708252, 0.3644345700740814]",
  "C_raw_mean": "0.75",
  "C_contribution_mean": "0.75",
  "repetition_raw_mean": "-0.027959655271843076",
  "repetition_contribution_mean": "-0.0027959655271843076",
  "inner_raw_mean": "0.5",
  "inner_contribution_mean": "0.1",
  "visual_raw_mean": "0.75",
  "visual_contribution_mean": "0.07500000000000001"
}
```

### P2第1步
```json
{
  "step": "1",
  "sample_id": "m3cot:mathematics-986",
  "reward_mean": "1.08710313",
  "reward_std": "0.02474677",
  "advantages_4": "[0.5190572738647461, -1.4932798147201538, 0.5190572738647461, 0.45517003536224365]",
  "C_raw_mean": "1.0",
  "C_contribution_mean": "1.0",
  "repetition_raw_mean": "-0.003968254197388887",
  "repetition_contribution_mean": "-0.0003968254197388888",
  "process_raw_mean": "0.875",
  "process_contribution_mean": "0.0875",
  "error_raw_mean": "0.0",
  "error_contribution_mean": "0.0"
}
```

## 主要健康性判断

1. 正确性项可靠但稀疏：全对/全错组无法从C区分候选；格式与外层映射仍会造成0分。
2. word4/完整循环数值正常，但对正常的公式、选项复述也可能给小惩罚；标准化会放大这种排序信号。不能仅因总分零方差减少就说训练更有效。
3. 内层/视觉项提供部分分，但字段协议带来格式负担；视觉事实答对不等于完整解题正确，亦不能证明真正依赖图片。
4. 过程S要求原文与有限规则，透明但覆盖偏置明显；未识别路线得不到辅助分。E不仅触发少，而且已查出实际误罚，当前版本不宜直接扩大使用。
5. 若继续研究，先为变量增加阶段/对象作用域、用联立约束核验而非固定右端匹配、改进显式纠错识别；用本次真实正反例与独立复核验收后再决定是否训练。辅助字段协议也应先小样本验收。只读审计不改历史实现、不以本轮发现回算旧成绩。

## 文件与复现

[全部逐步表](../results/visualmath/grpo/reward_audit_20261117/all_steps.csv)；[全部逐回答表](../results/visualmath/grpo/reward_audit_20261117/all_responses.csv)；[奖励分项统计](../results/visualmath/grpo/reward_audit_20261117/component_summary.csv)；[结构化汇总及输入SHA256](../results/visualmath/grpo/reward_audit_20261117/summary.json)。

`envs/vlm-rl/bin/python scripts/visualmath/audit_grpo_rewards.py`。仅CPU统计，不加载模型，不安装软件、不改环境。
