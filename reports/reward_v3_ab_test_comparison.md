# 旧A/B的96步权重：原v2 Test对照

更新时间：2026-11-04T23:51:22+08:00；状态：A/B均已完成。

A、B均复用96题1epoch的现有final_adapter，未重新训练，也未使用新增256条标注训练。
A训练奖励=C+0.20I−0.10P_word；B再加0.10V；均过滤截断回答的直接Loss。
评测统一为完整241Test、完整context/有图、LlamaFactory、qwen3_vl_nothink、贪婪4096、batch4、像素589824/1024、seed42。
本次使用原v2最终任务提示词，不追加64Val的读图问题与四字段要求；参考推理不参与生成。

| 模型 | 正确/总数 | 准确率 | 答案解析率 |
| --- | --- | --- | --- |
| SFT B | 127/241 | 52.70% | 82.99% |
| word4重复惩罚 checkpoint-800 | 129/241 | 53.53% | 86.31% |
| N2 final-812 | 128/241 | 53.11% | 87.14% |
| N1 final-812 | 128/241 | 53.11% | 83.40% |
| 旧A：内层奖励，96步 | 121/241 | 50.21% | 84.65% |
| 旧B：内层＋视觉奖励，96步 | 115/241 | 47.72% | 82.57% |

配对变化：

- sft_b_to_a：修正15题、退步21题，准确率-2.49个百分点。
- sft_b_to_b：修正9题、退步21题，准确率-4.98个百分点。
- a_to_b：修正14题、退步20题，准确率-2.49个百分点。

A/B之间同预算；与800/812步GRPO模型之间训练预算不同，因此表格比较现有权重，不构成完整同预算奖励消融。
Test历史已多次查看，结果用于学习项目的探索性对照；固定权重与协议，不按本次Test改奖励/模板或挑检查点。
评分复用严格末行FINAL_ANSWER；ROUGE/BLEU不是答案准确率；LF无真实逐题Token/EOS，截断率未知。

[完整指标与配对变化](../outputs/logs/visualmath/grpo/reward_v3_ab_test_20261104/comparison.json)；[翻转题输出复核清单](../outputs/logs/visualmath/grpo/reward_v3_ab_test_20261104/paired_error_review.jsonl)。尚未人工归因。

A输出：`/data/lzg/llm-practise/results/visualmath/grpo/eval/reward_v3_a_step96_out4096_b4_test_20261104`；状态：`/data/lzg/llm-practise/outputs/logs/visualmath/grpo/reward_v3_ab_test_20261104/a/status.json`。

B输出：`/data/lzg/llm-practise/results/visualmath/grpo/eval/reward_v3_b_step96_out4096_b4_test_20261104`；状态：`/data/lzg/llm-practise/outputs/logs/visualmath/grpo/reward_v3_ab_test_20261104/b/status.json`。
