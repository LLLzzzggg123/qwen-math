# VisualMath-RL：本轮最终实验总结

更新：2026-11-06。最后四组跨数据集评测全部完成，最终结束时间14:10:52（北京时间）。GPU2/3已释放，没有继续训练或自动追加实验。本总结只比较当前多模态主线。

## 核心结论

1. **最明确的能力提升来自过程SFT。** 同一M3CoT v2协议下，原始4B从96/241提升到SFT B的127/241，+31题、+12.86个百分点。
2. **GRPO尚未稳定超越SFT。** 历史最高观察值是word4 checkpoint-800的129/241，只比SFT多2题，不能作为稳定优势。
3. **最后P1/P2训练健康，但没有证实过程质量或泛化提升。** P2在112Val略好，241Test反而少对4题；过程32Val中S几乎不变、关键错误E没有减少。
4. **跨数据集基本持平，长输出略有减少。** MathVista相差1题；MathVerse的未决答案较多，不能据当前小幅分差宣布准确率提升。

## 做了哪些实验

符号：C=最终外层选项正确性；I=实际数学结果/图内选项的内层奖励；V=审核过的视觉事实奖励；P_word=按空白分词的重复4词片段比例；P_loop=词、字符、真实生成Token循环检测的最大值；S=满足前提与规则的固定过程检查点覆盖；E=捕获到未撤回的关键错误（0/1）。奖励最终均汇总为回答级标量，尚不是步骤Token级信用分配。

| 方法 | 具体做法 | 正式训练预算 | M3CoT v2 Test |
| --- | --- | --- | ---: |
| 原始Qwen3-VL-4B-Instruct | 不更新参数，直接生成 | 无 | 96/241，39.83% |
| SFT A | Teacher Forcing学习原始rationale和最终答案，语言LoRA r8/alpha16 | 812题×3epoch | 111/241，46.06% |
| **SFT B** | 相同监督方式，LoRA r16/alpha32 | 812题×3epoch | **127/241，52.70%** |
| 第一次GRPO，仅C | 每题采4个回答，以最终选项奖励形成组内相对优势，KL约束SFT参考 | 812题×1epoch | step200：126/241；final812：119/241 |
| word4重复惩罚 | C−.10P_word；重复词片段越多扣分越多，连续无空格数字易漏检 | 812题×1epoch，测step800 | **129/241，53.53%** |
| N1 | C−.10P_loop，增加字符/Token循环检测；屏蔽整条截断轨迹的直接Loss | 812题×1epoch | 128/241，53.11% |
| N2 | 同N1奖励，保留截断轨迹已生成Token的Loss | 同812题×1epoch | 128/241，53.11% |
| 旧A：内层答案 | C+.20I−.10P_word，区分数学值与外层选项映射 | 96题×1epoch | 121/241，50.21% |
| 旧B：再加视觉事实 | 旧A+.10V，回答固定读图问题；视觉编码器仍冻结 | 同96题×1epoch | 115/241，47.72% |
| E1：类型化数学结果 | C+.20I−.10P_loop，扩大标注并细化值/选项结构 | 254题×1epoch | 119/241，49.38% |
| E2：再加图片事实 | E1+.10V_image，使用新四字段引导Prompt | 同254题×1epoch | 119/241，49.38% |
| P1：有原文依据的过程奖励 | C+.10S−.10P_loop；检查算式、实体、前提、规则及依赖；重复步骤不加分 | 64题×1epoch | 122/241，50.62% |
| P2：再惩罚关键过程错误 | P1−.02E；仅惩罚明确捕获且未撤回的错误，未知方法不判错 | 同64题×1epoch | 123/241，51.04% |

所有GRPO分支从 **同一个SFT B独立初始化**，冻结参考也是SFT B，不是按表格顺序接力训练。不同组数据量、步数和Prompt不全相同；表格是研究轨迹，不是控制全部变量的奖励消融。word4实际完成812步，但Test测的是800步快照。

原任务统一评测使用LlamaFactory：完整context/原图/文字选项，`qwen3_vl_nothink`，贪婪生成，最大新生成4096，batch4，图像像素589824/1024，严格末行`FINAL_ANSWER`外层选项判分。早期v1遗漏少量context、2048输出和自写推理脚本结果另存，不混算提升。ROUGE/BLEU不作为数学准确率。

## 训练是否正常

### SFT

812题Train、112题Val；3epoch，LR5e-5、cosine、micro batch2、梯度累积8、BF16。冻结基础权重、视觉编码器和投影层，只更新语言LoRA；r16约3303万可训练参数。

损失为Causal LM交叉熵：看标准答案前缀预测下一Token，assistant的原始推理和最终答案都受监督；user、图像占位和padding的labels置−100，不参与答案Loss。不是只监督一个选项字母。

SFT B三轮验证CE：**0.502824 → 0.476732 → 0.474812**。下降后趋于平台，未见这三点持续反弹；不等于已证明没有过拟合，也不等于自由生成准确率必然提高。

### 最后一轮P1/P2

ms-swift调度、TRL的GRPO实现、PEFT语言LoRA，复用已有`vlm-rl`环境，没有升级旧环境。64 Train/32 development Val，共245个固定过程检查点；AI逐图初标与复核，`human_reviewed=false`。32Val参与规则开发，不是盲测。

两组相同：r16/alpha32/dropout0，LR1e-6 constant，G4，micro1/accum4，generation batch4，beta=.04，clip=.2；训练采样temperature=.8/top_p=.9/top_k20，输出上限2048、总长4096；SDPA、Transformers rollout、`overlong_filter=true`。各做3步Smoke后丢弃权重，再从SFT B正式训练64步。

| 检查 | P1 | P2 |
| --- | ---: | ---: |
| 正式步数 / 采样回答 | 64 / 256 | 64 / 256 |
| 训练耗时 | 41分08秒 | 32分51秒 |
| 平均GRPO Loss | −0.02009663 | −0.00792310 |
| 平均KL | 0.000701 | 0.000675 |
| 平均过程覆盖S | 0.359115 | 0.366667 |
| 捕获E的回答 | 14（只记录） | 15（各扣.02） |
| 训练回答截断 | 5/256 | 2/256 |

无NaN/Inf；504个策略LoRA张量实际更新，参考及抽查基础权重不变；512条奖励公式与Loss Mask复核通过。GRPO Loss不是SFT交叉熵，其负值或组间大小不能用于判断能力。链路正常不等于奖励有效。

有限规则仍有覆盖瓶颈：已有14道已知错误未被捕捉，合法替代解法也可能S=0；E=0不代表证明正确。当前没有证据表明这些过程分已提供足够可靠的数学学习信号。

## 最后P1/P2的验证与Test

| 权重 | 普通112Val | 过程32Val最终正确 | 过程32Val平均S / E题数 | 独立241Test |
| --- | ---: | ---: | ---: | ---: |
| SFT B | 65/112，58.04% | 24/32 | .427083 / 3 | 127/241，52.70% |
| P1 | 66/112，58.93% | 24/32 | .432292 / 3 | 122/241，50.62% |
| P2 | 68/112，60.71% | 23/32 | .432292 / 3 | 123/241，51.04% |

P2相对SFT在Test修正15题、退步19题；P1修正15、退步20。配对检验未支持稳定改善或稳定下降（P2精确McNemar p=.6076，P1 p=.4996）。Val小幅领先没有重现在Test；过程覆盖与E也没有明显改善。

E1/E2同样显示“指标改善不等于解题提升”：引导四字段64Val中，图片事实题均分从SFT的28.09%到E2的50.00%，JSON解析率从46.88%到71.88%，但原任务Test两组都是119/241。模型学会按指定字段回答，不直接证明普通数学解题能力提高。

## 最后跨数据集结果

只评SFT B与P2固定final-64，没有评P1、word4或原始4B，不是所有历史权重的跨域排名。

| 数据集 | SFT B已确认正确 | P2已确认正确 | 待复核：SFT / P2 | 真实截断率：SFT → P2 |
| --- | ---: | ---: | ---: | ---: |
| MathVista testmini，1000题 | 607/1000，60.70% | 608/1000，60.80% | 5 / 7 | 12.30% → 11.80% |
| MathVerse Vision Dominant，788题 | 220/788，27.92% | 226/788，28.68% | 132 / 137 | 28.81% → 26.27% |

这些是本地判分的**准确率下界**，不是官方排行榜分数。MathVerse待复核全部来自352道自由答案中的单位/方向、复杂表达式和原始答案歧义等问题。未决既包括可能同义的答案，也包括尚未被规则支持的错误答案。SFT/P2上界分别44.67%/46.07%；这个判等范围不是统计置信区间。

MathVista确认修正25题、退步24题，基本持平。MathVerse确认修正36题、退步31题，另151对至少一侧未决；已确认正确总数多6题，暂不足证明整体提升。P2在MathVerse少截断20题、平均输出1297降至1204 Token，支持本轮长输出减少的观察；没有P1跨域结果，不能单独归因于E项。

四组共3576条正式预测，退出码、生成文件SHA256、真实Token/EOS数量以及同题实际输入一致性全部复核通过。对实际812题M3CoT训练图的精确图片哈希重叠为0；未排除语义近重复或基础模型预训练接触。两个Benchmark间有2个共图哈希，分开报告，不池化总分。详见[完整跨数据集报告](cross_dataset_evaluation_report.md)。

## 目前可得出的判断与边界

- **后续研究起点仍建议SFT B。** 它有明确的同协议原任务提升，也是所有GRPO的共同参考；没有证明它跨所有数学任务最强。
- **保留word4-800作重要对照。** 它是原任务历史最高观察值，但只多2题、没有本轮跨域成绩，不称为稳定最佳模型。
- **先验证奖励测量质量。** 解析率、事实分或组内奖励方差改善，都不能替代最终正确率与独立过程审核。
- **不能推广为“视觉/过程奖励无效”。** 这里只检验了小数据、有限规则、单seed的具体实现；预算与Prompt还存在差异。
- **也不能说重复惩罚必然提升数学推理。** 有少量得分及长输出改善的观察，缺少充分重复实验与匹配预算消融。
- M3CoT Test历史上已反复查看，属于探索性测试，不再是未接触的最终盲测。没有把Test标签放进训练，但看Test会影响后续研究选择。
- 旧M3CoT默认LlamaFactory预测缺逐题真实Token/EOS，其截断率未知；不能用本轮新日志替它补推历史截断率。

## 收尾与后续建议

本轮训练与评测可以收尾，暂不自动扩大GRPO。

1. **先复核现有未决答案。** 优先审核MathVerse两模型合计151个未决配对ID，区分等价、单位/方向错误、原标注歧义。完善协议要在开发集验证并冻结，两模型同批输出一起重计分、另存v2，保留v1，避免针对Test放宽判分。
2. **利用真实Token/EOS诊断截断。** 区分循环、合理但未完成的推理、格式遗失，不直接把4096再调大。这两步都可先利用既有输出，无需再占GPU。
3. **若继续训练，先改善过程标签和检查器覆盖。** 审核漏检、误检和合法替代解法；固定数据、Prompt和步数，比较`C−.1P_loop`与增加S/E版本，至少多seed，并预留未用于选择的最终评测。不要继续无对照地叠加奖励项。

当前完成：资源与数据审计、原始基线、过程SFT、多轮回答级GRPO奖励探索、两数据集迁移评测。DPO正式对照、vLLM性能优化和verl分布式GRPO尚未完成。

## 权重、日志和逐题结果

| 内容 | 位置 |
| --- | --- |
| SFT B权重与训练日志 | [qwen3vl4b_m3cot_cot_v2_b_r16](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16/) |
| word4实际被测800步权重 | [冻结快照](../models/adapters/visualmath/grpo_eval_snapshots/m3cot_b_grpo_repetition_v1_step800/) |
| P1/P2权重 | [GRPO adapters](../models/adapters/visualmath/grpo/)下`m3cot_process_p1_20261105`、`m3cot_process_p2_20261105`，各含16/32/48/64检查点和final_adapter |
| P1训练与奖励日志 | [P1 run](../results/visualmath/grpo/m3cot_process_p1_20261105/) |
| P2训练与奖励日志 | [P2 run](../results/visualmath/grpo/m3cot_process_p2_20261105/) |
| 过程检查点、AI标注、来源 | [process_reward_v2_20261105](../datasets/manifests/visualmath/process_reward_v2_20261105/) |
| 原任务Test | [报告](grpo_process_p1_p2_test.md)、[逐题配对](../outputs/logs/visualmath/grpo/process_reward_test_20261105/comparison.json) |
| 跨数据集预测 | [cross_dataset/v1](../results/visualmath/cross_dataset/v1/) |
| 运行状态和文件校验 | [cross_dataset/v1日志](../outputs/logs/visualmath/cross_dataset/v1/) |
| 全部历史结果 | [结果总表](experiment_results_overview.md) |

SFT目录的`trainer_log.jsonl`/`trainer_state.json`为训练与验证Loss，`training_args.bin`为保存的TrainingArguments（框架实际模型行为还需结合训练记录）。P1/P2的`metrics.jsonl`记录Loss/KL/梯度，`rollouts.jsonl`记录采样原文、真实Token、S/E证据、奖励分解、Advantage，`loss_mask_audit.jsonl`记录Mask。跨域每组的`generated_predictions.jsonl`、`generation_trace.jsonl`、`scored_predictions.jsonl`、`unresolved_predictions.jsonl`分别保存生成、真实Token/EOS、判分和未决答案。
