# 跨数据集：SFT B与P2

更新时间：2026-11-06T14:10:52+08:00。仅GPU2/3，固定两份权重。
LlamaFactory、qwen3_vl_nothink、greedy4096、batch4、pixels589824/1024。
本地研究判分；不是官方排行榜成绩，不调用付费API。未知判等单列；正确数/N为准确率下界。

| 集合 | 权重 | 进度 | 正确数/N | 准确率下界 | 待复核 | 解析率 | 实际截断率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mathvista_testmini | sft_b | 已完成 | 607/1000 | 60.70% | 5 | 87.00% | 12.30% |
| mathvista_testmini | p2_final64 | 已完成 | 608/1000 | 60.80% | 7 | 87.50% | 11.80% |
| mathverse_vision_dominant | sft_b | 已完成 | 220/788 | 27.92% | 132 | 70.05% | 28.81% |
| mathverse_vision_dominant | p2_final64 | 已完成 | 226/788 | 28.68% | 137 | 72.21% | 26.27% |

MathVista：确认修正25题、退步24题，另7题对至少一侧待复核。

MathVerse：确认修正36题、退步31题，另151题对至少一侧待复核；正确数净增6题与36−31不完全相同，因为还有涉及未决状态的变化。

MathVerse仅Vision Dominant 788题；不同集合不合并统计独立总分。
逐题结果：results/visualmath/cross_dataset/v1/<dataset>/<model>/。
真实Token/EOS日志generation_trace.jsonl；判分scored_predictions.jsonl；待复核unresolved_predictions.jsonl。


## 完成与完整性

全部完成于2026-11-06 14:10:52（北京时间），四组3576条正式预测。GPU2的SFT B、GPU3的P2任务退出码均0，两张卡已空闲。

两模型同题实际输入Token SHA256和图片SHA256全部一致，正式输出数量、逐题Token/EOS日志数量及生成文件SHA256再次核对通过。worker逐阶段检查1785项代码/数据/配置/模型文件冻结清单。没有重新训练、下载资源或修改判分规则。

## 判分范围

上表是**本地研究协议**。未调用官方LLM答案抽取/裁判API，不能写作官方排行榜准确率。解析成功只代表提取出了最终答案，不代表该答案已经能判等。

| 集合 | 权重 | 已判错 | 格式失败 | 待复核 | 准确率下界—上界 |
| --- | --- | ---: | ---: | ---: | ---: |
| MathVista 1000题 | SFT B | 258 | 130 | 5 | 60.70%—61.20% |
| MathVista 1000题 | P2 | 260 | 125 | 7 | 60.80%—61.50% |
| MathVerse VD 788题 | SFT B | 200 | 236 | 132 | 27.92%—44.67% |
| MathVerse VD 788题 | P2 | 206 | 219 | 137 | 28.68%—46.07% |

上界=(已确认正确+待复核)/N；下界=已确认正确/N。这个区间描述判题覆盖不足，**不是统计置信区间**。待复核既包括可能同义的答案，也包括尚未被本地规则支持的错误答案，不能当作潜在正确率预测。

### 题型拆分

| 集合/题型 | 题数 | SFT B已确认正确 | P2已确认正确 | SFT/P2待复核 |
| --- | ---: | ---: | ---: | ---: |
| MathVista选择题 | 540 | 375（69.44%） | 372（68.89%） | 0 / 0 |
| MathVista自由答案 | 460 | 232（50.43%） | 236（51.30%） | 5 / 7 |
| MathVerse选择题 | 436 | 192（44.04%） | 196（44.95%） | 0 / 0 |
| MathVerse自由答案 | 352 | 28（7.95%） | 30（8.52%） | 132 / 137 |

MathVerse自由答案的下界受判题覆盖明显影响，不能把7.95%/8.52%直接解释为真实数学能力。

MathVerse待复核原因（SFT/P2）：表达式超白名单或长度预算97/94条，AST节点不支持12/18条，单位一侧缺失或维度不一致10/11条，复杂度预算10/9条，其他语法3/4条；P2另1条原始多行答案歧义。

例如MathVista `mathvista:399`：gold=`6`、输出=`6 in`，本地规则尚不能可靠理解该单位；MathVerse `mathverse:1644`：gold=`2191.7 metres`、P2输出=`1562.5`，因单位一侧缺失暂未裁决。未决不等于正确，也不能直接归为数学错误。原始多行答案不擅自改写或删除。

## 实际生成与资源

| 集合 | 权重 | 截断数 | 平均输出Token | P50 / P95 | LF预测耗时 | Peak allocated VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MathVista | SFT B | 123/1000 | 590.65 | 83 / 4096 | 7时34分 | 11.36 GiB |
| MathVista | P2 | 118/1000 | 573.86 | 83 / 4096 | 7时30分 | 11.32 GiB |
| MathVerse | SFT B | 227/788 | 1297.07 | 187 / 4096 | 9时22分 | 11.37 GiB |
| MathVerse | P2 | 207/788 | 1203.63 | 191 / 4096 | 8时17分 | 11.29 GiB |

截断使用generate实际返回Token和EOS判定，不凭文本猜测。本轮所有长度截断回答均没有有效末行答案；另有EOS结束但格式失败的回答，按上述行顺序分别7/7/9/12条。不能把所有格式失败称为截断，也不能把所有长输出直接称为循环。

P2在MathVerse少截断20题（−2.54个百分点）、平均输出少约7.20%，支持本轮长输出减少的观察。两卡单次耗时不是严格的推理吞吐基准；没有P1跨域评测，不能单独归因于E奖励项。

## 数据与复现边界

只用MathVerse Vision Dominant一个版本，不把五种题目版本重复合并。两个Benchmark分别报告，不池化独立总分：它们之间有2个相同图片哈希。对实际812道M3CoT训练图的精确图片哈希重叠均为0；语义近重复及基础模型预训练接触未排除。

两模型同题采用相同的来源query/query_cot及固定末行答案要求。选择题严格比选项；自由答案按冻结的数值、精度、单位和有限表达式规则判断；不从正文补捞答案。没有根据这次测试选择检查点。

- [运行汇总与逐题配对ID](../outputs/logs/visualmath/cross_dataset/v1/comparison.json)
- [最终数量、哈希、指标与相同输入复核](../outputs/logs/visualmath/cross_dataset/v1/final_readonly_audit_20261106.json)
- [1785项文件冻结清单](../outputs/logs/visualmath/cross_dataset/v1/execution_manifest.json)
- [数据来源、revision与哈希](../datasets/processed/visualmath/eval/cross_dataset_v1/manifest.json)
- [正式配置](../configs/visualmath/inference/cross_dataset/v1/)
- [逐题预测、Token/EOS及判分](../results/visualmath/cross_dataset/v1/)

本轮没有证据证明 P2 稳定超越 SFT B。MathVista 基本持平，MathVerse 的判题覆盖需先完善。如果补充判题协议，应在开发集制定并冻结，对两模型同批既有输出一起重计分，另存为 v2，保留本次 v1。训练对照见 [P1/P2 过程奖励实验](grpo_process_p1_p2.md)。
