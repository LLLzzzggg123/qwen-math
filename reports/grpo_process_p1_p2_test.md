# P1/P2 final-64：原v2 Test对照

更新时间：2026-11-05T18:53:29+08:00；两组完成。

P1=C+0.10S−0.10P_loop；P2再减0.02E。均从SFT B开始，64 Train、1 epoch、固定final_adapter，不按Test挑checkpoint。

LlamaFactory；原v2完整context/图片/文字选项；qwen3_vl_nothink；greedy4096；batch4；像素589824/1024；seed42；解码重复惩罚1.0。普通任务Prompt不追加读图问题。

| 模型 | 正确数 | 准确率 | 解析率 |
| --- | --- | --- | --- |
| SFT B | 127/241 | 52.70% | 82.99% |
| word4 checkpoint-800 | 129/241 | 53.53% | 86.31% |
| N2 final-812 | 128/241 | 53.11% | 87.14% |
| N1 final-812 | 128/241 | 53.11% | 83.40% |
| 旧A 内层奖励 final-96 | 121/241 | 50.21% | 84.65% |
| 旧B 内层＋视觉 final-96 | 115/241 | 47.72% | 82.57% |
| E1 数学结果奖励 final-254 | 119/241 | 49.38% | 86.72% |
| E2 数学＋视觉奖励 final-254 | 119/241 | 49.38% | 86.31% |
| P1 正确过程覆盖 final-64 | 122/241 | 50.62% | 84.23% |
| P2 过程覆盖＋关键错误惩罚 final-64 | 123/241 | 51.04% | 85.06% |

sft_b_to_p1：修正15题，退步20题，净变化-2.07个百分点，McNemar精确p=0.4996。

sft_b_to_p2：修正15题，退步19题，净变化-1.66个百分点，McNemar精确p=0.6076。

p1_to_p2：修正17题，退步16题，净变化+0.41个百分点，McNemar精确p=1。

P1/P2之间同预算；旧96/254/800/812步方法仅作历史对照。Test已多次查看，属于探索性对照。LF默认预测缺少逐题真实Token/EOS，截断率未知。ROUGE/BLEU不作为数学准确率。

逐题预测、scored_predictions.jsonl、answer_metrics.json见各任务输出目录；完整配对见`outputs/logs/visualmath/grpo/process_reward_test_20261105/comparison.json`。
