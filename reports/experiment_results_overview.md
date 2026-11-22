# 项目能力评测结果总表

更新时间：2026-11-06。P1/P2的64步训练、112Val和241Test，以及SFT B/P2的四组跨数据集评测全部完成。当前结论与方法解释见[最终实验总结](final_experiment_summary.md)。早期分组保留原协议，不能与新结果混算提升。

## 最新完成结果

| 集合/协议 | SFT B | P1 final-64 | P2 final-64 |
| --- | --- | --- | --- |
| M3CoT v2 112Val | 65/112，58.04% | 66/112，58.93% | 68/112，60.71% |
| M3CoT v2 241Test | 127/241，52.70% | 122/241，50.62% | 123/241，51.04% |
| MathVista本地v1，1000题 | 607/1000，60.70%；5未决 | 本轮未评 | 608/1000，60.80%；7未决 |
| MathVerse Vision Dominant本地v1，788题 | 220/788，27.92%；132未决 | 本轮未评 | 226/788，28.68%；137未决 |

P1为C+.10S−.10P_loop，P2再减.02E；同64题1epoch，从SFT B独立初始化。跨域百分比是本地准确率下界，不是官方分数；MathVerse的判题覆盖不足，不能据下界小幅变化宣布能力提升。[过程训练/Val](grpo_process_p1_p2.md)、[241Test](grpo_process_p1_p2_test.md)、[跨域详细报告](cross_dataset_evaluation_report.md)。

## 方法怎么做，以及每组想验证什么

以下“SFT-r8/r16”是两次监督微调；“奖励A/B”是后来的96题GRPO实验。所有GRPO分支都从同一SFT B（r16）独立初始化，参考adapter也固定为SFT B，并非依次接着上一组GRPO权重训练。

- **原始基线与去图对照**：直接用原始模型生成；同题分别给图文与仅文字，诊断图片依赖及输入偏差。早期2048输出协议与后来的4096/v2协议分开记录。当前统一v2原始4B为96/241。
- **过程SFT（LlamaFactory）**：以图片/题目为条件，Teacher Forcing使用标准回答的前缀预测下一个Token，assistant的原始推理与FINAL_ANSWER都受监督；Prompt和图片Token不计答案Loss。冻结视觉编码器/投影层/基础权重，只更新语言LoRA。812题、3epoch、学习率5e-5、cosine；r8/alpha16为111/241，r16/alpha32为127/241。
- **仅正确性GRPO（ms-swift）**：每题在线采4条回答，严格外层选项答对给1，否则0。组内相对奖励形成Advantage，再计算策略Loss更新LoRA，并用KL系数0.04约束偏离SFT参考。不是把原始rationale直接作为GRPO目标；812题、1epoch、LR1e-6，训练生成上限2048、总长4096。200步126/241，812步119/241，表明该次继续训练未带来持续提升。
- **word4重复惩罚GRPO**：在正确性上扣0.1×重复比例；重复比例为1−不同4词片段数/全部4词片段数，按空白分词。重复越多扣分越多，最多扣0.1；连续无空格数字可能漏检。保留截断过滤。训练完成812步，实际测Test的是800步快照，129/241，只比SFT多2题。
- **N1/N2完整循环检测与Mask消融**：保留word4，增加字符长串/字符周期及真实生成Token的周期检测，P_loop=max(P_word,P_char,P_token)，避免三项叠加扣分。两组同样R=C−0.1P_loop；N1过滤截断轨迹的直接Loss，N2保留已生成Token的Loss。均812题812步；112Val为68/112与64/112，241Test均128/241。单次Val领先未转成Test领先。
- **奖励A：内层答案**：原任务可能要求把图内选项映射为外层字母，最终选对不等于数学值算对。额外核验实际数学结果和正确图内字母，两者可用时各占I的一半，R=C+0.20I−0.10P_word。实际训练96题96步，仅更新约3303万语言LoRA参数。
- **奖励B：再加视觉事实**：与A使用相同96题和相同四字段Prompt，再按固定读图问题f1/f2等的正确率V加0.10V；例如角度、线段长度、相等/平行条件的读取。标准值只进奖励元数据，不给生成模型。不是逐步过程奖励，也没有解冻视觉编码器。A/B各504个策略张量实际改变，参考adapter未变；四字段64Val为36/64与35/64，SFT为38/64。B的读图JSON解析率更高；原v2 Test另行评测，不能从64Val直接推断其Test优劣。

标注扩充是数据准备：当前256Train/64Val、862条视觉事实均为AI初标，尚未人工复核；新增池已完成AI复核与类型检查，隔离2道歧义Train后，E1/E2使用相同254题训练1epoch；旧A/B仍指96题版本。DPO偏好数据准备、vLLM性能优化与verl分布式强化学习没有完成正式对照实验。

## 起点验证为什么补测

本轮起点是SFT-B权重，而非原始未微调4B。N1/N2从同一SFT-B继续GRPO，因此需要同一数据与Prompt下的训练前分数。

SFT-B曾在241Test得127/241=52.70%；在带额外引导读图问题的32Val得22/32=68.75%；本轮新补的是原v2 Prompt完整112Val：65/112=58.04%。三份不能互相替代。

SFT训练每轮也计算过112Val交叉熵，但Teacher Forcing Loss不是自由生成准确率。此前第一轮GRPO原生验证为随机每题4回答，同样不能替代这次贪婪单回答的基准。

## M3CoT_v2_Test241

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| 原始4B | 未微调 | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 96/241 | 39.83% | [文件](../results/visualmath/baseline/m3cot/llamafactory_v2_original_4b_out4096_b4_test/answer_metrics.json) |
| SFT-A | 原始4B→812题过程SFT，3epoch，LoRA r8/alpha16 | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 111/241 | 46.06% | [文件](../results/visualmath/sft/m3cot/llamafactory_v2_a_r8_out4096_b4_test/answer_metrics.json) |
| SFT-B | 原始4B→812题过程SFT，3epoch，LoRA r16/alpha32 | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 127/241 | 52.70% | [文件](../results/visualmath/sft/m3cot/llamafactory_v2_b_r16_out4096_b4_test/answer_metrics.json) |
| 第一次GRPO checkpoint-200 | SFT-B→GRPO，仅外层正确性奖励，200步检查点 | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 126/241 | 52.28% | [文件](../results/visualmath/grpo/eval/m3cot_ckpt200_out4096_b4_test/answer_metrics.json) |
| 第一次GRPO checkpoint-812 | SFT-B→GRPO，仅外层正确性奖励，全812题1epoch | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 119/241 | 49.38% | [文件](../results/visualmath/grpo/eval/m3cot_final_out4096_b4_test/answer_metrics.json) |
| word4重复惩罚GRPO checkpoint-800 | SFT-B→GRPO，外层正确性−0.10×word4重复；800步检查点 | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 129/241 | 53.53% | [文件](../results/visualmath/grpo/eval/m3cot_repetition_ckpt800_out4096_b4_test/answer_metrics.json) |
| N2完整循环检测＋保留截断Loss final-812 | SFT-B→812题GRPO1epoch；C−0.10P_loop，overlong_filter=false | LlamaFactory；完整context/有图；qwen3_vl_nothink；贪婪4096；batch4；严格末行FINAL_ANSWER | 128/241 | 53.11% | [文件](../results/visualmath/grpo/eval/m3cot_noann_n2_final_out4096_b4_test_20261104/answer_metrics.json) |
| N1完整循环检测＋屏蔽截断Loss final-812 | SFT-B→812题GRPO1epoch；C−0.10P_loop，overlong_filter=true | 与N2相同原v2协议；LF贪婪4096、batch4；严格末行FINAL_ANSWER | 128/241 | 53.11% | [文件](../results/visualmath/grpo/eval/m3cot_noann_n1_final_out4096_b4_test_20261104/answer_metrics.json) |
| 奖励A 内层GRPO final-96 | SFT-B→同96题GRPO1epoch；C+0.20I−0.10P_word | 同原v2协议；LF贪婪4096、batch4；完整241Test | 121/241 | 50.21% | [文件](../results/visualmath/grpo/eval/reward_v3_a_step96_out4096_b4_test_20261104/answer_metrics.json) |
| 奖励B 内层＋视觉GRPO final-96 | SFT-B→GRPO；同96题；C+0.20I+0.10V−0.10P_word | 同原v2；LF贪婪4096、batch4、完整context/有图、严格末行选项 | 115/241 | 47.72% | [文件](../results/visualmath/grpo/eval/reward_v3_b_step96_out4096_b4_test_20261104/answer_metrics.json) |
| E1 数学结果奖励 final-254 | SFT-B→GRPO；254题1epoch；C+0.20I−0.10P_loop | 同原v2；LF贪婪4096、batch4、完整context/有图、严格末行选项 | 119/241 | 49.38% | [文件](../results/visualmath/grpo/eval/m3cot_final_e1_math_20261105_out4096_b4_test/answer_metrics.json) |
| E2 数学＋视觉奖励 final-254 | SFT-B→GRPO；同254题；E1再加0.10V_image | 同原v2；LF贪婪4096、batch4、完整context/有图、严格末行选项 | 119/241 | 49.38% | [文件](../results/visualmath/grpo/eval/m3cot_final_e2_visual_20261105_out4096_b4_test/answer_metrics.json) |
| P1 原文过程覆盖 final-64 | SFT B→64题1epoch；C+.10S−.10P_loop | 同原v2；LF贪婪4096、batch4、完整context/有图、严格末行选项 | 122/241 | 50.62% | [文件](../results/visualmath/grpo/eval/m3cot_process_p1_20261105_out4096_b4_test/answer_metrics.json) |
| P2 再扣关键错误 final-64 | 与P1同预算，再减.02E | 同原v2；LF贪婪4096、batch4、完整context/有图、严格末行选项 | 123/241 | 51.04% | [文件](../results/visualmath/grpo/eval/m3cot_process_p2_20261105_out4096_b4_test/answer_metrics.json) |

## M3CoT_v1_Test241

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| 原始4B v1 | 未微调 | LlamaFactory；qwen3_vl；贪婪4096；batch4；v1遗漏4条Test的context | 95/241 | 39.42% | [文件](../results/visualmath/baseline/m3cot/llamafactory_original_4b_out4096_b4_test/answer_metrics.json) |
| 全量SFT v1 | 812题过程SFT，3epoch，LoRA r8/alpha16 | LlamaFactory；qwen3_vl；贪婪4096；batch4；v1遗漏4条Test的context | 119/241 | 49.38% | [文件](../results/visualmath/sft/m3cot/llamafactory_full_v1_out4096_b4_test/answer_metrics.json) |

## 早期M3CoT_Test241_2048

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B-Instruct image_text | 未微调 | 自写Transformers脚本；旧Prompt；贪婪2048；batch4；图像预算512Token | 28/241 | 11.62% | [文件](../results/visualmath/baseline/m3cot/original_2b_out2048_b4_test/Qwen3-VL-2B-Instruct__image_text.summary.json) |
| Qwen3-VL-2B-Instruct text_only | 未微调 | 自写Transformers脚本；旧Prompt；贪婪2048；batch4；图像预算512Token | 59/241 | 24.48% | [文件](../results/visualmath/baseline/m3cot/original_2b_out2048_b4_test/Qwen3-VL-2B-Instruct__text_only.summary.json) |
| Qwen3-VL-4B-Instruct image_text | 未微调 | 自写Transformers脚本；旧Prompt；贪婪2048；batch4；图像预算512Token | 84/241 | 34.85% | [文件](../results/visualmath/baseline/m3cot/original_4b_out2048_b4_test/Qwen3-VL-4B-Instruct__image_text.summary.json) |
| Qwen3-VL-4B-Instruct text_only | 未微调 | 自写Transformers脚本；旧Prompt；贪婪2048；batch4；图像预算512Token | 68/241 | 28.22% | [文件](../results/visualmath/baseline/m3cot/original_4b_out2048_b4_test/Qwen3-VL-4B-Instruct__text_only.summary.json) |

## M3CoT_v2_Val112_贪婪

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| SFT-B共同起点 | 全量过程SFT r16/alpha32 | LlamaFactory；有图；完整context；qwen3_vl_nothink；贪婪；输出4096；batch4；像素589824/1024；严格末行FINAL_ANSWER外层选项 | 65/112 | 58.04% | [文件](../results/visualmath/grpo/eval/m3cot_noann_sft_b_val112_20261104/validation_summary.json) |
| N1 截断过滤开启 | SFT-B→812题GRPO1epoch；完整循环检测，overlong_filter=true | 同原v2协议；LF贪婪4096，batch4，完整112Val | 68/112 | 60.71% | [文件](../results/visualmath/grpo/eval/m3cot_noann_n1_full_20261104/validation_summary.json) |
| N2 截断过滤关闭 | 同N1奖励，仅overlong_filter=false | 同原v2协议；LF贪婪4096，batch4，完整112Val | 64/112 | 57.14% | [文件](../results/visualmath/grpo/eval/m3cot_noann_n2_full_20261104/validation_summary.json) |

## 带引导读图Prompt_Val32

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| SFT-B共同起点 | 812题过程SFT r16/alpha32；未进行本轮GRPO | LlamaFactory；新p2读图问题+四字段Prompt；贪婪4096；batch4；额外标注32Val | 22/32 | 68.75% | [文件](../results/visualmath/grpo/eval/reward_v3_sft_b_val32_p2/reward_validation_summary.json) |
| GRPO内层A | SFT-B→96题1epoch；C+0.20I−0.10P | LlamaFactory；新p2读图问题+四字段Prompt；贪婪4096；batch4；额外标注32Val | 21/32 | 65.62% | [文件](../results/visualmath/grpo/eval/reward_v3_a_inner_20261104/reward_validation_summary.json) |
| GRPO视觉B | SFT-B→同96题1epoch；C+0.20I+0.10V−0.10P | LlamaFactory；新p2读图问题+四字段Prompt；贪婪4096；batch4；额外标注32Val | 23/32 | 71.88% | [文件](../results/visualmath/grpo/eval/reward_v3_b_visual_20261104/reward_validation_summary.json) |

## 带引导读图Prompt_Val64（本次完整复评）

与原v2 Test/112Val不同：额外要求VISUAL_FACTS、MATH_ANSWER、IMAGE_CHOICE及FINAL_ANSWER。三份旧权重完整重跑64题，word4随后同协议补测；不混入早先32Val预测。

| 模型 | 完整64题 | 旧32题 | 新增32题 | 读图JSON解析率 | 来源 |
| --- | --- | --- | --- | --- | --- |
| SFT B起点 | 38/64，59.38% | 25/32 | 13/32 | 54.69% | [文件](../results/visualmath/grpo/eval/reward_v3_val64_20261104/sft_b/reward_validation_summary.json) |
| 旧A 内层奖励，96题96步 | 36/64，56.25% | 23/32 | 13/32 | 62.50% | [文件](../results/visualmath/grpo/eval/reward_v3_val64_20261104/inner_a/reward_validation_summary.json) |
| 旧B 内层＋视觉，96题96步 | 35/64，54.69% | 20/32 | 15/32 | 79.69% | [文件](../results/visualmath/grpo/eval/reward_v3_val64_20261104/visual_b/reward_validation_summary.json) |
| word4 GRPO checkpoint-800 | 35/64，54.69% | 18/32 | 17/32 | 67.19% | [文件](../results/visualmath/grpo/eval/reward_v3_val64_word4_ckpt800_20261104/word4_800/reward_validation_summary.json) |

四者共同解析的31题上，读图得分分别0.6828、0.6559、0.6882、0.6935；该输出选择子集只用于格式诊断。word4训练预算为812题池至800步，A/B仅96题96步，不能将四模型比较当同预算奖励消融。
旧32题本次SFT B为25/32，而先前是22/32；去除填充后实际Prompt一致，仍有输出变化，具体原因未确定，不能当成权重提升。
[四模型完整对照及翻转题](reward_v3_val64_comparison.md)。

## 原生随机_Val112_每题4回答

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| 第一次GRPO，仅正确性 第1遍 | SFT-B→812题GRPO1epoch，checkpoint-812 | ms-swift；temperature0.8/top_p0.9/top_k20；输出2048；112题×4；回答级正确率，非pass@4；末尾验证重复触发 | 228/448 | 50.89% | [文件](../results/visualmath/grpo/m3cot_b_grpo_full_v1/metrics.jsonl) |
| 第一次GRPO，仅正确性 第2遍 | SFT-B→812题GRPO1epoch，checkpoint-812 | ms-swift；temperature0.8/top_p0.9/top_k20；输出2048；112题×4；回答级正确率，非pass@4；末尾验证重复触发 | 259/448 | 57.81% | [文件](../results/visualmath/grpo/m3cot_b_grpo_full_v1/metrics.jsonl) |
| word4重复惩罚GRPO 第1遍 | SFT-B→812题GRPO1epoch，checkpoint-812 | ms-swift；temperature0.8/top_p0.9/top_k20；输出2048；112题×4；回答级正确率，非pass@4；末尾验证重复触发 | 261/448 | 58.26% | [文件](../results/visualmath/grpo/m3cot_b_grpo_repetition_v1/metrics.jsonl) |
| word4重复惩罚GRPO 第2遍 | SFT-B→812题GRPO1epoch，checkpoint-812 | ms-swift；temperature0.8/top_p0.9/top_k20；输出2048；112题×4；回答级正确率，非pass@4；末尾验证重复触发 | 246/448 | 54.91% | [文件](../results/visualmath/grpo/m3cot_b_grpo_repetition_v1/metrics.jsonl) |

## 训练集诊断_Train812

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| SFT-B训练题自由生成 | 812题过程SFT，r16/alpha32 | LlamaFactory；原v2；贪婪4096；batch16；训练题诊断 | 420/812 | 51.72% | [文件](../results/visualmath/sft/m3cot/llamafactory_v2_b_r16_out4096_b16_train_diagnostic/answer_metrics.json) |

## 训练集过拟合检查_Train32

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| 早期overfit32 LoRA | 32题过程SFT，12epoch，r8/alpha16 | LlamaFactory qwen3_vl；max_new_tokens2048；T1/top_p0.7；do_sample未显式留档，当前框架默认True；非泛化评测 | 12/32 | 37.50% | [文件](../repos/LlamaFactory/saves/Qwen3-VL-4B-Instruct/lora/eval_2026-10-27-20-03-12/generated_predictions.jsonl) |

## Notebook_小样本调试

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B-Instruct M3CoT_math_train | 未微调 | 自写Transformers；image_text；贪婪；输出512；batch1；image512Token | 0/4 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_M3CoT_math_train_image_text_out512_img512_438a3bc58455.summary.json) |
| Qwen3-VL-2B-Instruct M3CoT_math_train | 未微调 | 自写Transformers；image_text；贪婪；输出512；batch1；image512Token | 0/4 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_M3CoT_math_train_image_text_out512_img512_72adad303dba.summary.json) |
| Qwen3-VL-2B-Instruct geometry3k_train_filtered | 未微调 | 自写Transformers；image_text；贪婪；输出16；batch1；image512Token | 0/1 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_geometry3k_train_filtered_image_text_out16_img512_645ec31c84d8.summary.json) |
| Qwen3-VL-2B-Instruct geometry3k_train_filtered | 未微调 | 自写Transformers；image_text；贪婪；输出32；batch1；image512Token | 0/1 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_geometry3k_train_filtered_image_text_out32_img512_b4fd1b9ef826.summary.json) |
| Qwen3-VL-2B-Instruct geometry3k_train_filtered | 未微调 | 自写Transformers；image_text；贪婪；输出8；batch2；image512Token | 0/2 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_geometry3k_train_filtered_image_text_out8_img512_289836564bd3.summary.json) |
| Qwen3-VL-2B-Instruct geometry3k_train_filtered | 未微调 | 自写Transformers；image_text；贪婪；输出8；batch1；image512Token | 0/1 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_geometry3k_train_filtered_image_text_out8_img512_2c32079f42d9.summary.json) |
| Qwen3-VL-4B-Instruct geometry3k_train_filtered | 未微调 | 自写Transformers；image_text；贪婪；输出8；batch1；image512Token | 0/1 | 0.00% | [文件](../results/visualmath/baseline/Qwen3-VL-4B-Instruct_geometry3k_train_filtered_image_text_out8_img512_8c6dd1f4fbbd.summary.json) |

## MathVista_testmini1000_本地代理

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B-Instruct MathVista_testmini | 未微调 | 自写Transformers；image_text；贪婪；输出512；batch1；image512Token | 385/1000 | 38.50%（保守下界；38题未决，上界42.30%） | [文件](../results/visualmath/baseline/Qwen3-VL-2B-Instruct_MathVista_testmini_image_text_out512_img512_85172fcefd38.summary.json) |

## 脚本验收_单题

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B-Instruct__image_text | 原始模型 | 项目自写Transformers脚本；单题连通性验收，非能力基准 | 0/1 | 0.00% | [文件](../results/visualmath/baseline/m3cot/script_acceptance_validation/Qwen3-VL-2B-Instruct__image_text.summary.json) |
| Qwen3-VL-2B-Instruct__text_only | 原始模型 | 项目自写Transformers脚本；单题连通性验收，非能力基准 | 0/1 | 0.00% | [文件](../results/visualmath/baseline/m3cot/script_acceptance_validation/Qwen3-VL-2B-Instruct__text_only.summary.json) |
| Qwen3-VL-4B-Instruct__image_text | 原始模型 | 项目自写Transformers脚本；单题连通性验收，非能力基准 | 0/1 | 0.00% | [文件](../results/visualmath/baseline/m3cot/script_acceptance_validation/Qwen3-VL-4B-Instruct__image_text.summary.json) |
| Qwen3-VL-4B-Instruct__text_only | 原始模型 | 项目自写Transformers脚本；单题连通性验收，非能力基准 | 0/1 | 0.00% | [文件](../results/visualmath/baseline/m3cot/script_acceptance_validation/Qwen3-VL-4B-Instruct__text_only.summary.json) |
| Qwen3-VL-2B-Instruct__image_text | 带adapter | 项目自写Transformers脚本；单题连通性验收，非能力基准 | 0/1 | 0.00% | [文件](../results/visualmath/baseline/m3cot/script_acceptance_adapter_validation/Qwen3-VL-2B-Instruct__image_text.summary.json) |
| Qwen3-VL-2B-Instruct__text_only | 带adapter | 项目自写Transformers脚本；单题连通性验收，非能力基准 | 0/1 | 0.00% | [文件](../results/visualmath/baseline/m3cot/script_acceptance_adapter_validation/Qwen3-VL-2B-Instruct__text_only.summary.json) |

## 未完成_局部结果

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| original_2b_out10240_b4_test | 未微调 | 自写Transformers；图文；贪婪；max_new_tokens=10240；batch4；只跑部分241Test | 6/40 | 15.00%（局部，未完成） | [文件](../results/visualmath/baseline/m3cot/original_2b_out10240_b4_test/Qwen3-VL-2B-Instruct__image_text.jsonl) |
| original_4b_out10240_b4_test | 未微调 | 自写Transformers；图文；贪婪；max_new_tokens=10240；batch4；只跑部分241Test | 15/44 | 34.09%（局部，未完成） | [文件](../results/visualmath/baseline/m3cot/original_4b_out10240_b4_test/Qwen3-VL-4B-Instruct__image_text.jsonl) |
| full_v1_out2048_b4_test | SFT v1 | 自写Transformers；图文；贪婪；max_new_tokens=2048；batch4；只跑部分241Test | 8/20 | 40.00%（局部，未完成） | [文件](../results/visualmath/sft/m3cot/full_v1_out2048_b4_test/Qwen3-VL-4B-Instruct__image_text.jsonl) |

## 历史文本GSM8K

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B dev | 未微调 | Transformers；enable_thinking=False；贪婪384；batch4；旧项目允许boxed/####数值抽取 | 1/8 | 12.50% | [文件](../results/evaluations/20261023T024324Z_Qwen3-0.6B_dev.json) |
| Qwen3-1.7B dev | 未微调 | Transformers；enable_thinking=False；贪婪384；batch8；旧项目允许boxed/####数值抽取 | 22/32 | 68.75% | [文件](../results/evaluations/20261023T024442Z_Qwen3-1.7B_dev.json) |
| Qwen3-1.7B dev | 未微调 | Transformers；enable_thinking=False；贪婪512；batch32；旧项目允许boxed/####数值抽取 | 25/32 | 78.12% | [文件](../results/evaluations/20261023T024607Z_Qwen3-1.7B_dev.json) |
| Qwen3-1.7B test | 未微调 | Transformers；enable_thinking=False；贪婪512；batch32；旧项目允许boxed/####数值抽取 | 1071/1319 | 81.20% | [文件](../results/evaluations/20261023T024658Z_Qwen3-1.7B_test.json) |
| Qwen3-0.6B test | 未微调 | Transformers；enable_thinking=False；贪婪512；batch32；旧项目允许boxed/####数值抽取 | 726/1319 | 55.04% | [文件](../results/evaluations/20261023T030828Z_Qwen3-0.6B_test.json) |

## 历史文本GSM8K_官方示例规则重计

| 模型/运行 | 训练方法 | 评测方式 | 正确/样本 | 分数 | 来源 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B test | 同一批既有输出，未重新推理 | 官方示例####首个正则匹配、去逗号后字符串相等；非完整官方协议复现 | 284/1319 | 21.53% | [文件](../results/evaluations/20261023T024658Z_Qwen3-1.7B_test.official_score.json) |
| Qwen3-0.6B test | 同一批既有输出，未重新推理 | 官方示例####首个正则匹配、去逗号后字符串相等；非完整官方协议复现 | 179/1319 | 13.57% | [文件](../results/evaluations/20261023T030828Z_Qwen3-0.6B_test.official_score.json) |

## SFT验证Loss（不是答案准确率）

| 模型 | epoch1 | epoch2 | epoch3 |
| --- | --- | --- | --- |
| qwen3vl4b_m3cot_cot_full_v1 | 0.555811 | 0.489760 | 0.485829 |
| qwen3vl4b_m3cot_cot_v2_a_r8 | 0.555664 | 0.491693 | 0.488512 |
| qwen3vl4b_m3cot_cot_v2_b_r16 | 0.502824 | 0.476732 | 0.474812 |

## N1/N2及旧A/B完成状态

- N1/N2均完成812步、1epoch及完整112Val；策略各504个张量改变，参考adapter和抽查基础权重未变，权重数值有限。
- N1：68/112，60.71%；N2：64/112，57.14%。N1相对起点多对3题，单次小样本不足证明稳定优势。
- N2最终Test：128/241，53.11%；相对SFT B修正24题、退步23题，净增1题；低于历史word4 checkpoint-800的129/241一题。
- N1的241题Test已于22:11完成：128/241，53.11%，与N2持平；相对N2修正25题、退步25题，见[N1 Test结果](grpo_noann_n1_test.md)。
- word4 checkpoint-800的64Val补评完成：35/64。旧A/B各自96步权重的完整241题Test已完成121/241、115/241，见[A/B Test记录](reward_v3_ab_test_comparison.md)；该步骤没有重新训练。
- [112Val报告](grpo_no_annotation_full_results.md)、[N2 Test报告](grpo_noann_n2_test.md)、[四模型64Val报告](reward_v3_val64_comparison.md)。

## 使用这些结果时的边界

- v1遗漏3条Train、4条Test的context；v2修复context并改用nothink模板。v1与v2分别记录，不按混合协议计算提升。
- 早期2048预算自写脚本与4096预算LF还存在图像预算、模板等差异，不能把分差全部归因于输出预算。
- 新32Val使用带引导读图问题的四字段Prompt，且样本优先短、可核验；不能用71.88%与241Test的53.53%比较优劣。
- 第一次GRPO和word4重复GRPO末尾均发生两遍随机验证，保留两遍，不择优；表中是回答级正确率，不能当pass@4。
- word4重复GRPO训练完成812步，但已完成的241Test是checkpoint-800，不能写成最终812步的Test。
- 早期2B/512Token的MathVista教学实验为385/1000、38题未决，与当前SFT B/P2的4096Token正式跨域对照不同。最新MathVista及MathVerse Vision Dominant均已完整评测，见本页开头；全部为本地研究分数。Geometry3K目前仅有少量调试，不写成完整评测。
- overfit32是在训练题上评测；本次仅对既有输出重计分，不代表重新跑过。小样本验收和未完成运行不作为总体能力结论。
- GSM8K为历史存档；旧项目宽松抽取与官方示例格式规则给出不同分数，已分别列出，未复现完整官方提示词/生成协议。当前实验仍为多模态M3CoT。
- Test已多次查看，历史分数为探索性研究观察，不当作未接触过的盲测证明。N1/N2及后续P1/P2均保留Val与Test结果，不因Val领先就推断Test领先。
- 代码/数据CPU检查与GRPO三步Smoke未列为能力准确率；它们的通过记录分别在对应run和验收目录。

11月4日历史机器可读快照：[experiment_results_inventory_20261104.json](../results/visualmath/experiment_results_inventory_20261104.json)，不包含此后新增结果；最新逐题汇总见开头各报告链接。

## 新p3四字段64Val与最终E1/E2

与旧p2提示词分开记录。三组实际解码Prompt均64/64相同，LF greedy4096、batch4；图片事实均分只含62道有图片事实的题，最终答案准确率仍包含64题。

| 模型 | 普通112Val | 新p3 64Val | 图片事实题均分 | 事实JSON解析率 | 原v2 Test |
| --- | --- | --- | --- | --- | --- |
| SFT B | 65/112 | 16/64 | 28.09% | 46.88% | 127/241 |
| E1 final-254 | 66/112 | 35/64 | 39.25% | 56.25% | 119/241 |
| E2 final-254 | 66/112 | 31/64 | 50.00% | 71.88% | 119/241 |

本轮结构化p3成绩提高，原任务Test未超过SFT；不能将格式/事实分提高直接解释为更强视觉推理。E1/E2之间同预算，与旧96/800/812步方法仅作历史对照。全部为单seed，Test历史反复查看，属探索性比较。

[本轮训练与验证记录](grpo_final_two_experiments.md)，[最终Test配对报告](grpo_final_e1_e2_test.md)。过程奖励另有14题离线原型，未用于本次训练，见[验收报告](process_reward_pilot.md)。
