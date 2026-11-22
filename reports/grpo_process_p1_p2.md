# P1 / P2：原文证据过程奖励实验

2026-11-05，北京时间。用户已授权标注后启动两组实验。两组64步训练及原v2完整112Val评测现已完成，结果见文末。

## 数据标注与实际范围

已标注 **64 Train / 32 Validation，共96题、245个固定检查点**。这不是全量812题的过程标注。

- 来源仍为M3CoT数学原始划分，HF revision `48cf35001d595a6b0290c82c897a4b4563390821`。
- 逐图AI复核条件、实体、解法和关键检查点，`human_reviewed=false`，未冒充人工专家认证。
- 96题的题干、选项、context、rationale、原始ID/划分和图片字节重新与原始Parquet核验。
- 模型输入逐字保留原v2 user，只保留user和原图；标准条件、检查点和参考数值放在`process_spec`评分元数据，不送入生成prompt。
- Train/Val ID及图片SHA256精确重叠均为0。没有声称排除了语义近似题。
- 32题Val参与提取规则开发，属于development validation，不称为盲测。Test未读、未用于构建本轮规则，也不自动运行Test。

文件：

- `datasets/manifests/visualmath/process_reward_v2_20261105/specifications.jsonl`：每题可信条件、规则、合法替代路径、固定检查点及看图记录。
- 同目录`original_output_annotations.jsonl`：已有SFT B真实原文及S/E、逐步证据、原文位置和AI复核说明。
- 同目录`train.jsonl`、`validation.jsonl`：两组共用数据。
- 同目录`raw_verification.json`、`source_manifest.json`、`manifest.json`：原始字段核验、revision及SHA256。
- `reports/process_reward_annotations_review.html`：逐题看图、原文、规则及判分。

原文坐标采用Python字符串的Unicode字符索引`[start,end)`，不是UTF-8字节或模型Token索引。每条证据均检查`output[start:end] == text`。

## 实现的评分链

`原始回答 → 保留坐标的LaTeX/符号规范化 → 算式/角实体/有限自然语言数量断言 → 题目可信条件与规则槽 → S/E及理由`

实现：`src/visualmath/rewards/span_process.py`。它是**有限题型、有限规则的检查器**，不是一个通用自然语言证明判断模型。

1. 算式采用有预算的AST白名单解析，精确有理数/代数等价检查；不执行模型代码。
2. 算术检查还核对原文操作数结构，任意同值恒等式、裸数字、最终选项不能代替题目运算。
3. 求解步骤须有原文建模依据；依赖的已验证步骤必须在回答里先出现。几何保留具体角和该题审核的拓扑关系。
4. 合法替代路径共用检查点ID和固定权重，重复同一步不能累加。
5. 未支持的方法、解析失败和缺依据标为unknown，既不缩小S的分母，也不触发E。
6. 求根时先列出正负候选不等于错误选根；条件/试探/否定语境不自动判错。已识别错误若被明确撤回并给出同槽正确推导，可撤销E；没有额外纠错奖金。

`S`为固定检查点加权覆盖率。`E`为至少存在一个未撤回、明确矛盾的关键步骤，最多扣一次。没有沿用旧原型“有错误就将过程分封顶0.5”的规则。

接口验收包含32个原文反例，全部通过：删依据、错前提后抄对答案、未来前提、重复刷分、合法候选根、单位文字、等式链倍率、清分母后代极点、错误分数计算、自我纠正和异常表达式。

## 标注结果与必须保留的限制

对已有SFT B原文的离线诊断：

| 划分 | 题数 | 非零S题数 | 平均S | E标记题数 |
| --- | ---: | ---: | ---: | ---: |
| Train | 64 | 46 | 0.586719 | 1 |
| Val | 32 | 16 | 0.427083 | 3 |

**非零S比例不是答案正确率，也不是提取准确率。**Train原文来自此前batch16训练集诊断，Val来自同v2的batch4/greedy4096评估；这里用于审查原文接口，不作为两套生成配置的能力比较。

被标记的4题均逐条AI检查：Train185把恰1次正面的二项概率写错；Val173把最大幂值当成幂数数量；Val724错误等同两个不同角；Val895相似比例方程正确但求解成0.9而非1.8。

另明确记录了**14题已知错误未被当前规则捕捉**，如任意函数偷换、自然语言组合计数、自由代数路径和不等式内的错误因式分解。因此E=0只表示没有捕捉到指定类型的错误，不能解释为整条证明正确。正确的三角函数/函数方程等替代解法也可能S=0。

32/32反例通过是本地AI编写的接口回归验收，不是独立评审得出的100%证明判定准确率。本轮只做64题的小规模仪器实验，不直接扩为全量GRPO。后续若未知比例高或模型趋向迎合模板，应先改评分覆盖，再讨论扩量。

## 两组训练

| 项目 | P1 / GPU2 | P2 / GPU3 |
| --- | --- | --- |
| 奖励 | `C + .10*S - .10*P_loop` | P1再减`.02*E` |
| 起点与冻结参考 | 新加载SFT B | 新加载SFT B |
| 数据与正式预算 | 相同64题，1epoch/64步 | 相同64题，1epoch/64步 |
| LoRA | 语言侧r16/alpha32/dropout0 | 相同 |
| 学习率与约束 | LR1e-6 constant，beta.04，clip.2 | 相同 |
| 采样与batch | G4，micro1/accum4，generation batch4 | 相同 |
| 生成 | temperature.8/top_p.9/top_k20，输出2048，总长4096 | 相同 |
| 图像预算 | 589824/1024，视觉编码器和投影层冻结 | 相同 |
| 其他 | BF16基础、FP32 LoRA、SDPA、seed42、Transformers rollout | 相同 |
| 截断Mask | overlong_filter=true | 相同 |

两份配置只有`reward_weights`最后一项0/.02不同。C及词/字符/真实Token循环惩罚沿用原实现。仍是**每条回答汇总一个标量的GRPO**，不声称已经实现步骤Token级信用分配。

采用已有`envs/vlm-rl`，未安装升级软件。ms-swift调度采样和优化；训练核心从上次验收版本复制，仅补充`process_spec`保留检查、S/E与奖励矩阵一致性、原文证据日志，不改GRPO Loss。

CPU真实processor预检通过：最大Prompt Train750 Token、Val743 Token，加2048输出均小于总长4096。

执行顺序：各3步Smoke检查真实非零梯度、策略参数改变、基础/参考冻结、有限权重和实际过程正分；随后丢弃Smoke权重，重新从SFT B启动64步。保存checkpoint16/32/48/64及final_adapter。失败则停止，不自动改参重训。

启动日志：`outputs/logs/visualmath/grpo/process_reward_20261105/`。

- P1 worker PID `3973756`；P2 worker PID `3973757`。
- 正式run：`m3cot_process_p1_20261105`、`m3cot_process_p2_20261105`。
- 正式日志：`results/visualmath/grpo/<run>/`，含`status.json`、`metrics.jsonl`、`rollouts.jsonl`（原文、真实Token、S/E/证据、实际奖励分解和Advantage）、`loss_mask_audit.jsonl`、配置和哈希。
- 权重：`models/adapters/visualmath/grpo/<run>/`。
- worker每30分钟在本地保存状态，不消耗API轮询额度。

训练完成后，每组同卡用LlamaFactory跑原v2完整112Val（greedy4096/batch4），再直接从这次112题输出抽取已标注32题评分，不另加格式要求或再生成。严格选项准确率、逐题修正/退步与有限S/E诊断分开汇报。

P2−P1可探索错误项的增量作用；相对SFT的变化混合了GRPO和辅助奖励，缺少匹配的纯正确性第三组，不能单独证明S的因果效果。小样本单seed只作方向检查。

## 启动实况

2026-11-05T15:20:56+08:00：两组3步Smoke均完成，策略504个LoRA张量更新，参考与抽查基础权重不变、权重有限；worker已进入正式training阶段。正式训练重新加载SFT B，未继续Smoke权重。详见`outputs/logs/visualmath/grpo/process_reward_20261105/startup_acceptance.json`。

## 完成结果（2026-11-05）

P1训练约41分08秒，连同验证评测于16:43:54完成；P2训练约32分51秒，连同验证评测于16:33:39完成。所有子阶段退出码0，两组各112条预测，GPU2/3已释放。

### 同协议112Val

| 方法 | 正确数 | 准确率 | 答案解析率 | 相对SFT修正/退步 |
| --- | ---: | ---: | ---: | --- |
| SFT B | 65/112 | 58.04% | 87.50% | — |
| P1：C+.10S−.10P_loop | 66/112 | 58.93% | 89.29% | 修正4、退步3，净+1 |
| P2：P1−.02E | 68/112 | 60.71% | 90.18% | 修正6、退步3，净+3 |

P2对P1修正7、退步5，净+2题。这是单seed、64题小规模训练的初步结果，不能据此声称稳定改善。

### 同一次输出中的过程32Val

| 方法 | 最终正确数 | 平均S | E标记数 | 有非零S题数 |
| --- | ---: | ---: | ---: | ---: |
| SFT B | 24/32 | .427083 | 3 | 16 |
| P1 | 24/32 | .432292 | 3 | 16 |
| P2 | 23/32 | .432292 | 3 | 17 |

这32题的过程分只升约.0052，E数未降低，最终正确率也未提高；目前没有明显证据支持“推理过程质量已改善”。它们参与规则开发且为有限规则诊断，不是独立通用过程测评。

### 训练核验

- 两组各64步、256条采样回答；策略504个LoRA张量实际更新，参考权重及抽查基础张量不变，策略权重有限。
- 训练平均GRPO Loss：P1 −.02009663，P2 −.00792310。这不是SFT交叉熵，不能凭负值或两组大小判断谁能力更好。
- 平均KL：P1 .000701，P2 .000675；Loss和梯度均无NaN/Inf。
- 截断：P1 5/256（1.95%），P2 2/256（0.78%）；按同一overlong_filter=true策略屏蔽对应轨迹直接Loss。
- S均值：P1 .359115，P2 .366667；E触发分别14/256、15/256。P1只记录E不扣分；P2的15条按.02扣分，均非截断轨迹。
- 全部512条实际加权奖励与声明公式一致，Loss Mask全部通过复核。总奖励零方差组P1 4/64、P2 1/64；C零方差组分别39/64、36/64。
- 各保存checkpoint16/32/48/64以及final_adapter。当前只评固定64步终点，没有按Val或Test挑中间检查点，训练验收时尚未运行本轮Test。

结构化汇总与逐题修正/退步：`outputs/logs/visualmath/grpo/process_reward_20261105/completed_comparison.json`。

逐题预测及摘要：`results/visualmath/grpo/eval/m3cot_process_p1_20261105/ordinary112/`、`results/visualmath/grpo/eval/m3cot_process_p2_20261105/ordinary112/`。其中`scored_predictions.jsonl`是112Val逐题结果；`process32_trained.jsonl`保留32题原文及S/E证据；`validation_summary.json`和`process32_summary.json`分别保存两类指标。

## Test启动记录

2026-11-05 16:52:28（北京时间），按用户指示在GPU2/3分别启动P1/P2固定final-64的241题Test。LlamaFactory原v2协议、greedy4096/batch4，完整输入CPU预检通过；所有配置除adapter和输出路径外与旧对照一致。结果自动保存至`reports/grpo_process_p1_p2_test.md`，当前查看该报告及各任务status.json获取实际完成状态。

## Test完成结果（2026-11-05）

两组完整241题、LlamaFactory同原v2协议Test已完成。P1于18:53:29完成，P2于18:49:43完成；退出码均0，实际Prompt与历史参考一致，预测文件SHA256及241条逐题判分重新复核通过。

| 方法 | 112Val | 241Test | Test相对SFT |
| --- | --- | --- | --- |
| SFT B | 65/112，58.04% | 127/241，52.70% | — |
| P1 正确过程覆盖 | 66/112，58.93% | 122/241，50.62% | 少5题，−2.07个百分点 |
| P2 再加关键错误惩罚 | 68/112，60.71% | 123/241，51.04% | 少4题，−1.66个百分点 |

P1相对SFT修正15、退步20；P2修正15、退步19。P2相对P1修正17、退步16，净多1题，不能视为稳定优势。相对SFT的McNemar精确p分别.4996/.6076，不能据小差异断言稳定下降。

解析成功率SFT82.99%、P1 84.23%、P2 85.06%；格式缺失分别41/38/36题。格式指标略好但最终准确率没有提高。LF默认文件缺少逐题真实Token/EOS，截断率仍未知，不能把缺FINAL_ANSWER等同截断。

分题型：代数SFT68/140，P1 69/140，P2 70/140；几何SFT50/80，P1 47/80，P2 44/80；数论SFT9/21，P1 6/21，P2 9/21。

本轮Val的小幅提升没有在Test上重现。结合32Val过程分几乎未变，当前不支持这套有限过程规则已改善泛化能力。这里只检验了64题、单seed、有限规则覆盖的两组方案，不能推广为过程奖励整体无效。历史word4-800仍为129/241（53.53%），训练数据量和步数不同，不能直接作匹配预算的奖励消融。

完整同协议历史对照、逐题输出及配对变化见`reports/grpo_process_p1_p2_test.md`与`outputs/logs/visualmath/grpo/process_reward_test_20261105/comparison.json`。Test已多次查看，这些是探索性结果，不据此挑中间checkpoint。
