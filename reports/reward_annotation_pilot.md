# 训练集奖励标签初标

日期：2026-11-03T23:53:54+08:00

本次从Train选14道：12道AI逐图核对与验算后初标通过，2道隔离。没有使用Validation/Test制作标签，没有启动训练。
这些是AI初标，不标记为人工审核金标；每条human_reviewed=false。

[打开原图与标注对照页面](reward_annotation_pilot.html)；[全部机器可读初标](../datasets/manifests/visualmath/reward_v3/pilot_14/annotations.preview.jsonl)；[12道通过预览](../datasets/manifests/visualmath/reward_v3/pilot_14/accepted.preview.jsonl)；[2道隔离](../datasets/manifests/visualmath/reward_v3/pilot_14/quarantine.preview.jsonl)。

选择方式：有意覆盖代数、概率、几何、数论、表格与真假/选项映射，不是总体随机准确率抽样。

| 原始ID | 内容 | 数学/语义结果 | 图片选项 | 外层选项（原始） | 状态 |
| --- | --- | --- | --- | --- | --- |
| [mathematics-1271](reward_annotation_pilot.html#mathematics-1271) | Elementary Algebra | 最小值96 | A | C | AI初标通过 |
| [mathematics-185](reward_annotation_pilot.html#mathematics-185) | Counting & Probability | i+j=283 | D | D | AI初标通过 |
| [mathematics-130](reward_annotation_pilot.html#mathematics-130) | Elementary Algebra | (x,y)=(0.5,0.6) | C | B | AI初标通过 |
| [mathematics-115](reward_annotation_pilot.html#mathematics-115) | Elementary Algebra | −256 | C | C | AI初标通过 |
| [mathematics-880](reward_annotation_pilot.html#mathematics-880) | Length calculation | 电线杆高80/3米 | B | B | AI初标通过 |
| [mathematics-988](reward_annotation_pilot.html#mathematics-988) | Angle calculation | 外接圆半径3 | A | D | AI初标通过 |
| [mathematics-743](reward_annotation_pilot.html#mathematics-743) | Angle calculation | ∠ACB=65° | D | A | AI初标通过 |
| [mathematics-1106](reward_annotation_pilot.html#mathematics-1106) | Volume calculation | m+n=28 | B | A | AI初标通过 |
| [mathematics-579](reward_annotation_pilot.html#mathematics-579) | Number Theory | 速度平方数值之和314 | D | C | AI初标通过 |
| [mathematics-597](reward_annotation_pilot.html#mathematics-597) | Number Theory | 模24余数1 | D | B | AI初标通过 |
| [mathematics-1487](reward_annotation_pilot.html#mathematics-1487) | Table Analysis | Good Partner Bank，月费用$11.95，低于$16 | 不适用/待审 | A | AI初标通过 |
| [mathematics-1766](reward_annotation_pilot.html#mathematics-1766) | Table Analysis | 奶酪组偏好沙拉的条件概率高于意大利辣香肠组 | 不适用/待审 | C | AI初标通过 |
| [mathematics-896](reward_annotation_pilot.html#mathematics-896) | Area calculation | 暂不定金标 | 不适用/待审 | A | 隔离待审 |
| [mathematics-1951](reward_annotation_pilot.html#mathematics-1951) | Table Analysis | 按表中七家oil and gas公司的利润合计151.9 | 不适用/待审 | C | 隔离待审 |

标注内容：内层数学/语义结果、图内选项、外层映射、关键视觉事实、独立验算依据、原始文件行号及图片SHA256。

本次逐项核对了原始Parquet与注册JSON的题目、选项、context、答案、rationale等字段，且14张图片与原始image字节一致。

隔离案例：896相似比方向与图示冲突；1951外层A/C重复，七家油气公司利润合计151.9，原参考漏掉Total公司。没有改动旧数据或旧评分。

后续可在你看过这批标注后，按同一规范扩充。此处只是预览样本，不代表96题训练标签已完成。
