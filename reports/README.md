# 公开报告索引

这里汇总 VisualMath-RL 的主要结论、评测协议和复现实验入口。

## GRPO

| 文档 | 查看内容 |
| --- | --- |
| [A/B 全量训练报告](grpo_cpv_full_training_20261209.md) | 812 步对照、三项奖励和 KL 曲线、Val/Test 结果及训练代码 |
| [视觉事实训练清单审计](grpo_full_visual_facts_20261207.md) | 812 道 Train 题的事实覆盖、抽查和划分校验 |
| [视觉事实复核](grpo_cpv_visual_fact_reaudit_20261207.md) | 参考事实修订、裁判误奖和漏奖、同题排序 |
| [裁判提示词与重复窗口对照](grpo_perception_r1_ablation_20261207.md) | Perception-R1 二分类提示词及 4、8、20 词窗口的离线结果 |
| [G4/G8 离线审计](../docs/grpo/group_pilot_20261203.md) | 早期过程奖励、同题组内分差和逐条复核 |
| [历史训练与测试复盘](grpo_training_review_20261117.md) | R0/R1、N1/N2 等历史对照的参数、训练统计和结果 |
| [P1/P2 过程奖励](grpo_process_p1_p2.md) | 带原文证据的步骤核验、64 步训练与评测 |
| [跨数据集评测](cross_dataset_evaluation_report.md) | SFT B 和 P2 在 MathVista、MathVerse 上的结果及本地判分边界 |

## SFT 与评测

| 文档 | 查看内容 |
| --- | --- |
| [SFT 实验记录](../docs/sft/README.md) | 推理过程监督、LoRA 设置、训练曲线、验证与测试 |
| [v2 基线和 A/B 测试](llamafactory_m3cot_v2_ab_comparison_out4096_b4.md) | 同协议的原始 4B 与两个 SFT 权重 |
| [v1 数据与 Loss Mask 复核](sft_full_v1_review.md) | 原始与注册样本核对、context 遗漏、训练和验证 Loss |
| [训练数据注册](llamafactory_m3cot_cot.md) | 过程监督字段、划分和全量训练配置 |
| [测试集与评测命令](llamafactory_m3cot_test.md) | 独立测试集注册、预测命令与判分协议 |

## 数据与环境

- [原始数据审计](data_audit.md)与[资源清单](visualmath_resources.md)
- [硬件与隔离环境](visualmath_environment_3_2.md)及 [LLaMA-Factory 环境](llamafactory_environment.md)
- [Git 工作流程](git_workflow.md)
