# LlamaFactory：原始 4B 与全量 SFT 4B 对照

补充复核（2026-10-28）：v1 注册输入遗漏了原始非空 context（3 条训练、4 条测试）。
两组均使用该 v1 协议，以下预测和分数保持原样，不能称为完整复现原始任务。
字段核验、具体样本和修正方案见 [专项复核](sft_full_v1_review.md)。

更新时间：2026-10-28T03:00:25+08:00；启动时间：2026-10-27T23:55:58.708129+08:00。
状态：任务已结束，结果见下表。

统一设置：M3CoT 数学 test 241 题，有图输入；贪婪生成，最大输出 4096 Token，Batch 4，qwen3_vl，图像面积上限/下限 589824/1024。只预测，不训练。

| 模型 | GPU | 状态 | 已完成批次 | 退出码 |
| --- | --- | --- | --- | --- |
| original_4b | 2 | finished | 61/61 | 0 |
| sft_full_v1_4b | 3 | finished | 61/61 | 0 |

判分复用项目 FINAL_ANSWER 严格规则；以最后一条非空行中的外层选项字母判分。
参考推理不作为模型生成输入；这不是官方 Benchmark 成绩。

| 模型 | 正确/总数 | 答案准确率 | 解析成功率 | 已解析但选错 | 无合法最终答案 | 框架预测耗时/秒 |
| --- | --- | --- | --- | --- | --- | --- |
| original_4b | 95/241 | 39.42% | 80.08% | 98 | 48 | 9600.5202 |
| sft_full_v1_4b | 119/241 | 49.38% | 82.16% | 79 | 43 | 7212.2796 |

SFT 后准确率变化：+9.96 个百分点；由错转对 51 题，由对转错 27 题。
该变化同时受答案格式、生成是否收束及数学推理影响，不能只解释为数学能力变化。

| 题型分组 | 题数 | 原始正确数 | SFT 正确数 |
| --- | --- | --- | --- |
| algebra | 140 | 61 | 68 |
| geometry | 80 | 29 | 45 |
| theory | 21 | 5 | 6 |

截断率：未知。默认输出未保留逐题 EOS/真实生成 Token 数，不能把缺少最终答案全部称为截断。
ROUGE/BLEU 为文本相似度，不替代选项准确率。框架预测耗时包含生成和指标计算，不是 TTFT 或单请求时延。本次仅有图输入，未评测无图消融。

## original_4b 错题抽查入口

以下只列最终答案错误或格式异常；视觉/数学错误原因仍需人工看图。

| ID | 标准选项 | 抽取选项 | 判分状态 |
| --- | --- | --- | --- |
| m3cot:mathematics-10 | A | D | incorrect |
| m3cot:mathematics-1034 | A | D | incorrect |
| m3cot:mathematics-1036 | D | C | incorrect |
| m3cot:mathematics-1037 | A | D | incorrect |
| m3cot:mathematics-1047 | D | B | incorrect |
| m3cot:mathematics-1049 | B | A | incorrect |
| m3cot:mathematics-1092 | D | A | incorrect |
| m3cot:mathematics-1098 | A | None | format_error |
| m3cot:mathematics-1135 | B | None | format_error |
| m3cot:mathematics-1154 | A | None | format_error |

## sft_full_v1_4b 错题抽查入口

以下只列最终答案错误或格式异常；视觉/数学错误原因仍需人工看图。

| ID | 标准选项 | 抽取选项 | 判分状态 |
| --- | --- | --- | --- |
| m3cot:mathematics-1031 | C | B | incorrect |
| m3cot:mathematics-1036 | D | C | incorrect |
| m3cot:mathematics-1037 | A | D | incorrect |
| m3cot:mathematics-1047 | D | B | incorrect |
| m3cot:mathematics-1092 | D | A | incorrect |
| m3cot:mathematics-1098 | A | None | format_error |
| m3cot:mathematics-1135 | B | None | format_error |
| m3cot:mathematics-1154 | A | None | format_error |
| m3cot:mathematics-1164 | C | None | format_error |
| m3cot:mathematics-1169 | A | None | format_error |

文件位置：
- original_4b：`/data/lzg/llm-practise/results/visualmath/baseline/m3cot/llamafactory_original_4b_out4096_b4_test`；日志：`/data/lzg/llm-practise/outputs/logs/visualmath/llamafactory/comparison_out4096_b4/original_4b.log`。
- sft_full_v1_4b：`/data/lzg/llm-practise/results/visualmath/sft/m3cot/llamafactory_full_v1_out4096_b4_test`；日志：`/data/lzg/llm-practise/outputs/logs/visualmath/llamafactory/comparison_out4096_b4/sft_full_v1_4b.log`。
