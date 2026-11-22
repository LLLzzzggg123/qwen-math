# E1 / E2：最后两组数学与视觉奖励实验

日期：2026-11-05；用户授权使用物理GPU 2、3。当前实时阶段以worker状态文件为准，本文记录固定实验设计，不充当进度计时器。

启动验收已通过：两组各完成3步Smoke、504个策略LoRA张量实际更新、参考及抽查基础权重未变、权重有限；重新加载SFT B后，正式任务已分别完成至少1/254、2/254步。GPU2/3各约12212MiB，实测两个正式训练进程只占这两张卡。验收细节：`outputs/logs/visualmath/grpo/final_reward_20261105/smoke_acceptance.json`。此段是启动快照，后续进度读取实时状态。

## 11月5日完成结果（14:29核对）

E1/E2 Test分别于12:59:36、12:41:14完成，均正常退出，均119/241=49.38%。相对SFT B的127/241少8题（-3.32个百分点）：E1修正16题、退步24题，E2修正17题、退步25题；E1→E2互换17题、净变化0。当前两组未超过SFT，不能因为p3格式/事实分提高就认为原任务能力已提升。完整配对见[统一Test报告](grpo_final_e1_e2_test.md)。GPU2/3均已释放。

两组均已完成254/254步、1epoch。E1训练4小时14分54秒，E2训练4小时20分27秒。每组504个LoRA张量改变，参考与抽查基础权重未变，策略权重有限；254步Loss/梯度均有限。每组保留checkpoint-64/128/192/254和final_adapter。

| 普通原v2 112Val | 正确数 | 准确率 | 答案解析率 | 严重word4重复题数 |
| --- | --- | --- | --- | --- |
| SFT B，同协议历史起点 | 65/112 | 58.04% | 87.50% | 14 |
| E1 final-254 | 66/112 | 58.93% | 87.50% | 15 |
| E2 final-254 | 66/112 | 58.93% | 90.18% | 10 |

各自对SFT修正5题、退步4题，净增1题；E1→E2修正6题、退步6题。三项配对McNemar精确p均1.0。题目级10000次Bootstrap的E1/E2相对SFT差值95%区间均约[-4.46,+6.25]个百分点；单seed，未证明稳定收益。

| 新p3四字段64Val | 最终正确数 | 准确率 | 数学结果正确率 | 图片事实题均分（62题） | 事实JSON解析率 |
| --- | --- | --- | --- | --- | --- |
| E1 | 35/64 | 54.69% | 29.69% | 39.25% | 56.25% |
| E2 | 31/64 | 48.44% | 34.38% | 50.00% | 71.88% |
| SFT B 新p3 | 16/64 | 25.00% | 32.81% | 28.09% | 46.88% |

E2事实得分和格式解析率同时提高，尚不能将全部分差解释为真实视觉感知提升；其普通112Val最终答案准确率与E1相同。旧p2的64Val分数不作为新p3基线。64题中2题只有文字来源事实，图片事实题均分分母为62；所有64题均进入最终答案准确率。

训练平均KL：E1 0.00511、E2 0.00764；实际训练截断回答分别49/1016（4.82%）、46/1016（4.53%），按声明屏蔽直接Loss。总奖励零方差均2/254组，外层C零方差分别90/254、95/254；辅助奖励单独产生组内差异的组分别88、93。GRPO训练平均Loss为-0.04284/-0.04808，不能按SFT交叉熵解释其大小。

自动流程在64题推理全部完成后发生CPU评分错误：初版核对直接寻找原始`<image>`，而实际LF解码为vision_start/image_pad/vision_end。已保留原评分器和失败状态，修正为规范化图像块后严格核对完整user及assistant边界；所有64题核对通过，构造删除问题/图片/选项的反例被拒绝。答案规则、奖励、标签和预测未改变，未重训或重复生成E1/E2。

已使用已有两份64题预测补齐评分，SFT B新p3基线于11:04:30完成，原始解码Prompt与E1/E2均逐题64/64完全相同。恢复状态：`outputs/logs/visualmath/grpo/final_reward_20261105/recovery_20261105/baseline_status.json`；详细指标及配对清单：同目录`results_summary.json`。原始冻结输入在修复前全部SHA一致，恢复清单明确记录唯一评分核对修改。新p3结果与旧p2的38/64不混比；格式/解析率改善可能贡献了本轮p3准确率差异，尚不能据此归因于视觉感知提升。

## 本次真实预算与数据审计

- 初始池256 Train / 64 Validation；逐图再次检查320张图片、事实槽与图内选项，回读原始Parquet核对字段/图片字节，重新验证外层映射。
- 隔离Train的mathematics-111（配方系数约定歧义）、mathematics-1929（share of high points的解释边界）。不补题凑数，**两组同为254 Train、64 Val，1 epoch预计254步**。
- 全部仍为AI标注、human_reviewed=false。第二次复核重点是图片、事实来源和选项；原独立proof保留，不宣称本次重新独立证明全部320道题或经过人类专家审核。
- Val的mathematics-173、596所问事实在原文字题干中已完整提供，source=text，不计视觉奖励。其题目保留，最终答案仍正常判分。
- 新数据独立保存于 `datasets/manifests/visualmath/reward_v4_final_20261105/`，旧256/64、96/32和原始资源未修改。
- 318条保留样本通过标准回答回读、构造错误、重复字段与JSON键等检查，另有15个类型边界反例；这些是评分器接口验收，不是模型成绩。
- Train/Val无相同ID或图像SHA；精确检查不证明没有语义近重复。图片中包含文字的截图算OCR读取，与图形位置/关系读取、表格读取分开诊断。

## 奖励与对照

E1：`C_outer + 0.20 I − 0.10 P_loop`。

E2：E1再加 `0.10 V_image`。唯一的组间奖励差异为视觉项。

- C：原有严格FINAL_ANSWER末行，判断外层文字选项。
- I：MATH_ANSWER实际结果与IMAGE_CHOICE图内选项各半；无图内选项时只评实际结果。
- P_loop：原N1/N2已验收的word4、字符周期、真实Token周期惩罚，取最大值，最多扣0.10；不累计三遍扣分。
- V：source=image的固定事实槽正确率，每题取平均，最多加0.10。text不计，空图片事实题视觉项为0；缺答/错答为0，未知键不加分，重复键拒绝。
- 无正向格式分、长度分、自由文本关键词分、在线LLM Judge、独立PRM或逐步骤优势分配。

旧A/B已有有限SymPy等价比较，本轮不是从零新增。新增独立类型分发：二进制不经过普通数字下划线语法；digit_string保留前导零；元组支持按维度和顺序逐元素验证；矩阵保留行列结构。区间、关系、文本和超出符号预算的大幂主要使用规范化精确匹配/明确别名，未声称支持任意数学语义等价。仅对标记为角度单位的事实允许省略/附加度符号。

E1/E2都要求相同p3四字段，包括视觉事实；E1不对V给分。p3保留原图、完整context、问题和全部文字选项，输出约定写一次，避免旧p2重复模板。真值和证明只在reward_labels，实际模板编码对比“含元数据”与“仅messages/images”的input_ids，确保元数据未进入生成输入。

E2−E1是同预算的视觉奖励对照；E1−SFT不是数学奖励的单因素消融，因为没有第三个同预算纯正确性训练组。两组都从SFT B重新开始，未继续旧GRPO。

## 参数与执行

| 项目 | 共同配置 |
| --- | --- |
| 起点/冻结参考 | SFT B r16 |
| 微调范围 | 语言LoRA 33,030,144参数，r16/alpha32/dropout0，策略与参考LoRA FP32 |
| 冻结 | 视觉编码器、投影层、基础权重；基础权重BF16 |
| 数据/预算 | 254 Train，1 epoch；每题4个候选，预计254步 |
| generation batch / micro / 累积 | 4 / 1 / 4 |
| LR / KL beta / clip epsilon | 1e-6 constant / 0.04 / 0.2 |
| 采样 | temperature0.8、top_p0.9、top_k20 |
| 长度 | rollout最大2048新Token，总长度4096；训练Prompt最大886，Val最大857 |
| 图像预算 | max589824/min1024像素 |
| 截断 | overlong_filter=true，dynamic_sample=false |
| 保存/日志 | 每64步保存，最多保留4个checkpoint；逐步日志；开启entropy诊断 |
| 引擎 | 现有ms-swift，Transformers rollout，SDPA，use_vllm=false |

现有envs/vlm-rl：torch2.8.0+cu128、Transformers4.57.6、TRL0.29.1、PEFT0.17.1、ms-swift4.7.0.dev0。未安装或升级依赖。

ms-swift源资源来自commit `484e836d691a52fd8c1723137ee3d64c6e066683` 的GitHub archive，工作目录没有.git；实际运行源码另记SHA256和快照。LlamaFactory当前HEAD `c683e59edd8f893abc5e1403184a1d0644817d2a`，预测环境独立。

启动顺序：每组先3步Smoke，确认非零梯度、真实LoRA更新、参考及抽查基础权重不变、Loss有限、实际Mask匹配声明，然后退出释放GPU；正式任务重新加载SFT B，训练254步。Smoke权重不复用。最初GPU UUID导入兼容检查失败的日志已隔离保存，均未开始模型更新；最终使用数字CUDA_VISIBLE_DEVICES=2/3，并对torch实际UUID去前缀后核验。没有更改环境或服务器配置。

worker独立后台运行，每30分钟写本地状态，不调用API；失败则停止并保留错误，不自动改参数或重训。启动时检查指定卡空闲并持有项目GPU锁。

## 日志与权重位置

2026-11-05 10:48用户请求Test后，另启动固定final-254的241题原v2 Test：E2使用GPU3；E1等待GPU2的SFT B p3基线结束。两组真实LF CPU预检通过，除adapter/output外与历史Test配置相同。不会中断现有基线或重新训练，完成后自动严格评分并配对历史结果。状态目录：`outputs/logs/visualmath/grpo/final_reward_test_20261105/e1/`、`e2/`；报告：[grpo_final_e1_e2_test.md](grpo_final_e1_e2_test.md)。前文“本轮未跑Test”是10:43快照，Test是本条新增授权后的阶段。

| 资源 | E1 / GPU2 | E2 / GPU3 |
| --- | --- | --- |
| worker | outputs/logs/visualmath/grpo/final_reward_20261105/e1/status.json | outputs/logs/visualmath/grpo/final_reward_20261105/e2/status.json |
| 控制台 | 上述e1/train.log；Smoke为smoke.log | 上述e2/train.log；Smoke为smoke.log |
| 训练逐步指标 | results/visualmath/grpo/m3cot_final_e1_math_20261105/metrics.jsonl | results/visualmath/grpo/m3cot_final_e2_visual_20261105/metrics.jsonl |
| 逐候选奖励/真实优势 | 同目录rollouts.jsonl | 同目录rollouts.jsonl |
| 组内诊断 | 同目录rollout_groups.jsonl | 同目录rollout_groups.jsonl |
| 真正Loss Mask | 同目录loss_mask_audit.jsonl | 同目录loss_mask_audit.jsonl |
| 正式权重 | models/adapters/visualmath/grpo/m3cot_final_e1_math_20261105/ | models/adapters/visualmath/grpo/m3cot_final_e2_visual_20261105/ |

结束时生成final_adapter。训练开始前就存在的空目录不代表已有权重；以status与真实safetensors为准。

入口：`scripts/visualmath/run_final_reward_grpo.py`；训练子进程：`train_final_reward_grpo.py`；配置：`configs/visualmath/grpo/reward_v4_e1.json`、`reward_v4_e2.json`。本轮复用并冻结train_grpo.py的正式训练核心，仅替换观察用结构化诊断并补充分组日志，不修改框架Loss、优势或采样算法。

## 训练后自动验证安排

每组正式训练完成、进程退出后，使用同一卡和现有LlamaFactory运行：

1. 原v2普通112 Val，greedy4096/batch4，衡量原始答题能力，不加读图提示。
2. p3四字段64 Val，分别记录外层答案、数学结果、图内字母、图片事实、格式与来源分组。
3. GPU2额外重跑SFT B的p3 64 Val，旧p2的38/64不拿来当新版基线。原v2普通112Val已有固定SFT B 65/112作为历史同协议参照。

本worker不自动跑Test，不读取Test，不按Test挑checkpoint；主比较固定正式1epoch的终点权重。128等中间checkpoint保留，但没有安排训练中途评测或按分数回退。

默认LF预测没有真实逐题Token/EOS，评测截断率仍记未知，不能把缺FINAL_ANSWER全部说成截断；训练rollout日志有真实Token、finish_reason及Mask。格式分与事实读取分单独报告，不能把JSON格式改善当作视觉能力提升。

详细初始设计：[grpo_final_two_experiments_plan.md](grpo_final_two_experiments_plan.md)。本轮只有单seed，AI标注未经人工认证，历史Test已多次观察，结论保留这些限制。
