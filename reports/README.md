# 当前报告索引

更新：2026-11-26。本次优先整理可随Git提交的SFT过程、Loss曲线和测试结果。GRPO仍在研究与奖励验收阶段，草稿及历史审计保留，不作为已调好的成果展示。本次未启动新训练或模型服务。

| 文档 | 查看内容 |
| --- | --- |
| [GitHub版：SFT过程与结果](../docs/sft/README.md) | v2数据处理、过程监督、Teacher Forcing、LoRA配置、A/B训练与验证曲线、原始4B同协议对照；PNG/PDF/SVG与小型CSV随文档提交 |
| [奖励修复v3.1与小样本验收](grpo_reward_repair_v3_20261119.md) | 独立规则与插件；64Train题256条回答重评分、33个回归、8题验收与I/V自然样本；已修复漏洞及仍低的召回/覆盖，不声称模型能力提升 |
| [GRPO奖励全面检查：曲线与规则](grpo_reward_health_full_20261119.md) | 全量复算10轮、4076步、16304条回答；7类奖励分级判断，25个控制/反例/边界案例，S/E误罚与格式/数值解析问题及修复顺序 |
| [GRPO逐项奖励曲线与判断](grpo_reward_curves_20261118.md) | 10轮各6面板，附原始奖励和加权贡献两张总览、首末变化、CSV及健康性边界 |
| [GRPO逐步奖励与健康性审计](grpo_reward_health_20261117.md) | 10轮、4076步、16304条回答的真实奖励分项CSV；组内标准化、Mask交互、字段遵循与过程误罚的原文证据 |
| [GRPO逐轮训练过程、参数与曲线](grpo_training_review_20261117.md) | 10组正式实验的实际参数、首末变化、Loss/Reward/KL/长度/截断曲线、终点Val/Test；附原始数据CSV与其他短运行清单 |
| [最终实验总结](final_experiment_summary.md) | SFT、各类GRPO奖励方法与结果、训练健康度、P1/P2的Val/Test、跨数据集表现及研究边界 |
| [跨数据集最终评测](cross_dataset_evaluation_report.md) | SFT B/P2各跑MathVista 1000题与MathVerse Vision Dominant 788题；实际Token/EOS、截断和判等待复核 |
| [P1/P2过程奖励训练与验证](grpo_process_p1_p2.md) | 64Train/32开发Val、带原文证据的S/E检查、64步训练及奖励/Mask核验 |
| [P1/P2完整241Test](grpo_process_p1_p2_test.md) | P1 122/241、P2 123/241；历史同协议对照与逐题修正/退步 |
| [全部能力评测结果总表](experiment_results_overview.md) | 241Test、112/64/32Val、历史预算、训练题诊断、随机验证、未完成运行与旧文本存档，均附方法与来源 |
| [无新增标注全量GRPO](grpo_no_annotation_full_plan.md) | N1/N2均完成812步；同一循环奖励，仅截断Mask不同；[112Val结果](grpo_no_annotation_full_results.md)：68/112与64/112 |
| [N2最终812步Test](grpo_noann_n2_test.md) | 已完成128/241（53.11%）；LF贪婪4096/batch4；严格判分与历史配对结果 |
| [N1最终812步Test](grpo_noann_n1_test.md) | 已完成128/241（53.11%），与N2持平；同参数与逐题配对 |
| [旧A/B的241题Test对照](reward_v3_ab_test_comparison.md) | GPU1/2并行评测旧96步权重，不重新训练；原v2统一协议及完成后的配对结果 |
| [奖励标注扩充：256 Train / 64 Val](reward_annotation_expansion_256_64.md) | 已完成320题、862条视觉事实；原图审核页、10题隔离、原始来源核验及下一轮接入边界；未改变当前训练 |
| [四模型共同64Val对比](reward_v3_val64_comparison.md) | SFT B、旧A、旧B、word4-800均完成；64题与旧/新32题分组、共同解析子集及翻转题 |
| [新奖励标注与训练记录](reward_v3_training.md) | 已扩至96Train/32Val逐图AI标注，含128图审核页、A/B奖励、Smoke与执行记录 |
| [训练集奖励标签初标](reward_annotation_pilot.md) | 14道Train逐图核验：12道AI初标通过、2道隔离；含原图对照HTML、内外层答案、视觉事实与来源校验，尚未用于训练 |
| [两组并行奖励实验方案](grpo_reward_experiment_plan.md) | A内层答案、B再加视觉事实；同一起点、共同96题Train与审核Val子集，GPU2/3并行；实际状态见新奖励训练记录 |
| [SFT / GRPO 错题回顾与下一轮奖励建议](grpo_error_retrospective.md) | 六版本1446条输出、30道案例与9张原图核验；循环、选项映射、过程错误及奖励/Mask诊断 |
| [原 GRPO 完整 epoch 的 Validation](grpo_full_v1_validation.md) | 两遍随机验证结果、与 SFT 交叉熵的比较边界，以及最终 Test 路径 |
| [数学与多模态奖励设计调研](math_reasoning_reward_survey.md) | 结果、格式、重复、长度、过程与视觉奖励；论文和官方代码依据、当前框架限制及适用建议 |
| [ms-swift GRPO 最初方案](visualmath_grpo_plan.md) | SFT B 起点、教学Notebook与早期设计；实际完成的多轮训练见最终总结及各run记录 |
| [SFT B 的 Train 生成诊断](llamafactory_m3cot_v2_b_train_diagnostic.md) | 812 道训练题：420 对（51.72%），239 道合法选项但选错，153 道格式失败；DPO 候选需审核与补采样 |
| [最新 v2 原始模型与 A/B 测试对照](llamafactory_m3cot_v2_ab_comparison_out4096_b4.md) | 同一完整输入协议：原始 4B 为 96/241（39.83%），A 为 111/241（46.06%），B 为 127/241（52.70%） |
| [v1 SFT 专项复核](sft_full_v1_review.md) | 训练日志位置、全量字段/Mask 检查、5 个原始/注册样本、context 遗漏、文献对照及下一轮建议 |
| [v1 SFT 前后对照](llamafactory_m3cot_full_v1_comparison_out4096_b4.md) | v1 输入协议的历史结果：原始 4B 为 95/241，SFT 后为 119/241，不与 v2 直接计算提升 |
| [LlamaFactory 环境与启动](llamafactory_environment.md) | 使用哪个环境、如何打开网页、依赖版本与重建清单 |
| [SFT 数据与当前训练配置](llamafactory_m3cot_cot.md) | 原始推理监督、812/112 划分、32/500 子集及全量 SFT 记录 |
| [测试集与评测命令](llamafactory_m3cot_test.md) | 独立测试集注册、原始/微调模型生成、判分边界 |
| [原始数据审计](data_audit.md) | 各数据集字段、题型、图片、答案、推理步骤及泄漏风险 |
| [资源与许可证](visualmath_resources.md) | 已下载资源、revision、许可与原始文件位置 |
| [硬件与其他环境](visualmath_environment_3_2.md) | GPU 拓扑、NVLink、vlm-train/rl/infer 隔离环境和验收范围 |
| [Git 使用](git_workflow.md) | 哪些文件提交、如何记录代码与实验配置 |

历史实验产物放在对应的 `results/` 下，不与最新结论并列：

- [2B，2048 Token 原始基线摘要](../results/visualmath/baseline/m3cot/original_2b_out2048_b4_test/baseline_report.md)
- [4B，2048 Token 原始基线摘要](../results/visualmath/baseline/m3cot/original_4b_out2048_b4_test/baseline_report.md)
- 早期MathVista/MathVerse教学实验仍在`results/visualmath/baseline/`；其协议不同于11月6日完成的正式跨域对照，不能混算。新的正式预测保存在`results/visualmath/cross_dataset/v1/`，报告见上表。

已删除被实际实验替代的早期计划、一次性验收、旧答案注册说明、单模态旧报告和
未填写人工标签的旧错题队列。模型、原始数据、训练权重、预测、日志与 revision/哈希清单保留。
手写训练循环和旧 Notebook 的使用说明统一在 [脚本说明](../scripts/visualmath/README.md)。
