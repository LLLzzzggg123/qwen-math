# N2最终812步：M3CoT v2 Test

N2训练采用完整循环检测奖励，overlong_filter=false；这里使用固定final_adapter，不按Test选择检查点。

LlamaFactory；完整context/有图；qwen3_vl_nothink；贪婪4096；batch4；图片589824/1024；seed42。
解码repetition_penalty=1.0；训练奖励中的循环惩罚不变成评测时的解码惩罚。严格比较末行FINAL_ANSWER外层字母。

| 模型 | 正确/总数 | 准确率 | 答案解析率 |
| --- | --- | --- | --- |
| SFT B（历史结果） | 127/241 | 52.70% | 82.99% |
| 首次GRPO final-812（历史结果） | 119/241 | 49.38% | 82.99% |
| word4重复惩罚 checkpoint-800（历史结果） | 129/241 | 53.53% | 86.31% |
| N2 final checkpoint-812 | 128/241 | 53.11% | 87.14% |

相对SFT B：+0.41个百分点；修正24题、退步23题。

相对首次GRPO final-812：+3.73个百分点；修正34题、退步25题。

相对word4重复惩罚 checkpoint-800：-0.41个百分点；修正20题、退步21题。

历史800步word4对照与本次812步完整循环检测/Mask设置不同，不能作为单因素消融。Test历史已多次查看，本次属于探索性固定协议对照。
LF未记录逐题真实Token/EOS，截断率未知；不将全部解析失败称为截断。

结果目录：`/data/lzg/llm-practise/results/visualmath/grpo/eval/m3cot_noann_n2_final_out4096_b4_test_20261104`；逐题文件generated_predictions.jsonl、scored_predictions.jsonl、paired_predictions.jsonl。
