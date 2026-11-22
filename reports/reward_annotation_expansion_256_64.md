# 奖励标注扩充：256 Train / 64 Validation

日期：2026-11-04。已完成本轮标注目标；仅准备下一轮数据，未启动新训练，未改动正在运行的N1/N2。

## 数量与位置

| 划分 | 旧标注保留 | 本次新增 | 当前总量 | 视觉事实条数 |
| --- | ---: | ---: | ---: | ---: |
| Train | 96 | 160 | **256** | **699** |
| Validation | 32 | 32 | **64** | **163** |
| 合计 | 128 | 192 | **320** | **862** |

| 题型（原topic） | Train | Validation |
| --- | ---: | ---: |
| algebra | 145 | 37 |
| geometry | 86 | 21 |
| theory | 25 | 6 |

- [逐图审核页面](reward_v3_annotations_256_64.html)：搜索题号、train、validation、new、previous或关键词，展开原图，查看原题、原解析、标签及独立推导。
- [Train标签](../datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104/train_annotations.jsonl)。
- [Validation标签](../datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104/validation_annotations.jsonl)。
- [来源、版本与SHA256](../datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104/manifest.json)。
- [隔离问题样本](../datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104/exclusions_new.jsonl)。
- [构造回读及评分器边界检查](../datasets/manifests/visualmath/reward_v3/expanded_256_64_20261104/reward_checks.json)。

这些是**AI逐图初标**，不是人工专家认证：全部`human_reviewed=false`。新增192道均查看了图片，主要通过包含整张图片的联系表，密集图表/缺失条件等另展开原图；保存了查看证据位置与图片SHA256。内层结果由助手推导，并与原rationale交叉核对，不只复制原答案。复杂计数、概率和取模题部分另用精确分数/CPU枚举核验。

新增每题2—4个事实槽；旧128题原样保留，其中一题已有6槽。整体有214道图内选项映射、101道真假判断、5道直接选择题。
部分图片本质上是数学题文本截图，事实槽衡量的是OCR/条件读取；不能把所有事实正确率都解释为几何关系识别能力。

## 标注内容示例

每题包含`math_gold`（实际结果）、`image_choice_gold`（图内正确字母，无图内选项则null）、`outer_gold`（原文字选项字母）、视觉事实问题及标准值、独立推导、来源与审核状态。

| 原始ID | 数学结果 | 图内选项 | 推导/事实例子 |
| --- | --- | --- | --- |
| mathematics-195，Val | 298 | C | 总人数2001；西语80%—85%、法语30%—40%；同时学习人数范围201—499，差298 |
| mathematics-970，Train | `2-sqrt(3)` | A | 摆长2米、两极端夹角60°；升高为`2-2*cos(30°)` |
| mathematics-907，Train | 36 | B | 原解析误称菱形；只用B=D=72°及共圆即可推出BAE=36° |
| mathematics-606，Train | `164/1221` | D | 三个循环节分别为`1`、`02`、`003`，和为`1/9+2/99+3/999` |
| mathematics-663，Train | `(5/4,7/4)` | B | 两个单位向量、OC长√2、tan(AOC)=7、BOC=45°，解向量分解系数 |

外层字母按原始文字选项另作映射，不能把图内字母直接当作外层答案。最终320道映射均与原始outer gold一致。直接选择题另保留逐表计数/比较说明。

## 选题与隔离

旧96/32不重写；新增题按topic分层，种子20261104预排候选顺序，问题样本由同划分、同topic的预排备用题替换。没有根据本次模型表现选择容易题或困难题。
整体仍继承旧Pilot偏短、易核验的选择偏差，也经过质量筛选；不能声称它是整个M3CoT的无偏随机样本。

本次检查202道新增候选，接受192道，隔离10道：

| ID | 隔离原因 |
| --- | --- |
| 630，Val | 要求全部特征值，但正确选项只包含其中一个 |
| 1046，Train | 两个图内选项都给出正确结果5 |
| 486，Train | 两个图内选项重复给出正确结果58 |
| 238，Train | 组合数表示缺少唯一化条件，所求参数不唯一 |
| 684，Train | 独立计算最小角15°，原解析给30°且无15°选项 |
| 803，Train | 题干E/F/G与配图标号不一致 |
| 853，Train | 图面关键等弧条件缺失，原解析擅自使用该条件 |
| 998，Train | 题面complementary与原解析按180°计算矛盾 |
| 553，Train | 无位数限制却求“最大”正整数，最大值不存在；原解析改解最小值 |
| 1953，Train | 银牌图表实际有5个国家/地区，原标签却选4个 |

隔离仅针对本轮奖励标注，不删除或修改原始数据，也不改正在运行的全量训练数据。
部分正确题的原rationale含笔误或无关段落，独立`proof_zh`已说明正确依据，例如865、907、911、922、942。原rationale仍完整保留供对照，未据此自动生成新SFT训练集。

优先人工复核两个解释边界：111按保留原二次项系数的常规直接配方；1929将“share of the high points”解释为并列最高，计2次，单独最高不计。两题已标记`review_priority=interpretation_check`；所有其他AI标签同样建议抽查。

## 来源与泄漏检查

- 逐题核对原始Parquet的id、question、choices、answer、context、rationale、domain、topic、category、split，以及原始图像字节SHA256；320题通过。
- 320张图片均可读取、无相同SHA256；Train/Val的ID与图片SHA256交集为0。这不排除语义近重复。
- Train仍来自原Train812，Validation来自原Validation112（原始split字段保留dev）；不把Val并入权重更新。
- 本轮未读取Test选题、标注或调规则。原Test不变；此次不重划原始Train/Val/Test。
- 旧96/32标签内容完整保留；旧目录文件及原始812/112注册文件的前后SHA256一致。
- 新runtime的user消息只含原题、原图、无答案的事实问题与统一输出格式；标准值和证明仅在`reward_labels`元数据中。构建器不将标签字典拼入Prompt。真实框架加载时仍需沿用原元数据隔离检查。
- 新64Val的ID及顺序已冻结在`validation_ids.json`。下一轮比较时须在同一64Val、同一Prompt下重跑SFT起点与候选权重；旧32Val上的百分比不能直接作配对比较。

## 接入下一轮训练前的具体事项

已导出`train.jsonl`、`validation.jsonl`、LlamaFactory预测用`validation_lf.jsonl`和独立`dataset_info.json`；后者注册名为`reward_v3_256_validation`。没有改旧的注册目录和训练入口。

320条标准回答在既有评分器上均能回读为内层/视觉奖励1，构造的错误回答得0；这只是数据接口检查，**不是模型成绩，也不是通用判题正确性的证明**。

这批覆盖了更多答案类型，检查结果如下：

1. **604的二进制答案**：标记`math_answer_type=base_n_string`、`math_base=2`。旧通用表达式解析会把`11011100_2`的下划线视为数字分隔符，可能错误接受十进制`110111002`；应按进制字符串解析，不能继续套用标量数值比较。
2. **606的循环节事实**：标记`value_type=digit_string`。`02`与`2`、`003`与`3`在数字意义上相等，但循环节不同。实际测试中，旧规则已正确拒绝`2`对`02`、`3`对`003`，这项反例检查通过；显式类型用于保留语义，后续扩展数值解析时也应继续按字符串区分。

矩阵、区间、文本、大指数等目前主要依赖规范化精确匹配/显式别名；元组另有有限长度和顺序规则。后续可增加按标签类型分发的判分，而不是无限放宽解析。

旧`train_reward_grpo.py`和`score_reward_validation.py`仍固定96/32，**不能直接复用旧启动命令来声称使用256/64**。下一轮需单独接入新数据路径及计数、修复二进制类型评分、核查所有新Prompt的processor长度和图像预算，再做短Smoke。当前`manifest.json`因此标记`training_ready=false`，不影响“标注数量已完成”的结论。

本轮未占用GPU、未升级环境、未启动新模型生成或训练，正在跑的N1/N2仍使用各自冻结的数据与代码快照。
