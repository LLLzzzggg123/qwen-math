# LLM Post-training & Inference Optimization Lab

当前主线：使用 Qwen3-VL 与带图数学题学习 Baseline → SFT → DPO → GRPO → vLLM 推理优化。
实验以理解并修改 Loss、Reward、训练循环和推理实现为目标，保留手写代码与教学 Notebook。

## 当前进度

已完成 Qwen3-VL-4B-Instruct 的 M3CoT 数学 v2 LoRA SFT 对照：812 条训练、112 条原始验证，
训练 3 轮、153 次参数更新。v2 保留完整 context，使用 qwen3_vl_nothink。
相同 241 道原始测试题的 LlamaFactory 前后对照结果为：

| 模型 | 答对题数 | 准确率 | 解析成功率 |
| --- | --- | --- | --- |
| 原始 4B，v2 | 96/241 | 39.83% | 80.50% |
| SFT A，rank 8 / alpha 16 | 111/241 | 46.06% | 80.08% |
| SFT B，rank 16 / alpha 32 | 127/241 | 52.70% | 82.99% |

统一使用贪婪生成、最大输出 4096、Batch 4、相同模板与图片处理，按项目严格 FINAL_ANSWER
规则判分。A/B 相对 v2 原始模型分别提升 6.22 / 12.86 个百分点；这不是官方 Benchmark 分数，
ROUGE/BLEU 也不代表数学准确率。完整结果见 [最新对照报告](reports/llamafactory_m3cot_v2_ab_comparison_out4096_b4.md)。

专项复核发现 v1 注册遗漏了 3 条训练、4 条测试的非空 context；v2 已修复。
v1 的 95/241 → 119/241 分数作为原协议记录保留，不能直接混入 v2 计算提升。
完整字段检查、5 个原始/注册样本、实际 Loss Mask 和改进计划见 [本轮复核](reports/sft_full_v1_review.md)。

32 条过拟合实验已运行但未达到稳定记忆；500 条子集保留，未单独执行该轮实验。
GRPO 仍在研究与奖励验收阶段，尚未调好，未证明稳定超越 SFT；本次先展示 SFT 过程与结果。
vLLM 已有逐步部署教学 Notebook；DPO 正式对照、vLLM 性能优化和 verl 分布式实验尚未完成。

## SFT 过程与结果

本次优先展示已完成的 [SFT 实验记录](docs/sft/README.md)，包括数据审计与转换、参考推理监督、
Teacher Forcing、Loss Mask、LoRA 位置和参数、A/B 训练与验证曲线，以及原始模型的同协议对照。

| 内容 | 链接 |
| --- | --- |
| 完整实验过程、配置与结论 | [SFT 实验记录](docs/sft/README.md) |
| 原始训练与验证数值 | [小型 CSV / JSON](docs/sft/data/) |
| 曲线可编辑版 | [PDF](docs/sft/assets/sft_loss.pdf) / [SVG](docs/sft/assets/sft_loss.svg) |

![SFT A/B训练与验证Loss](docs/sft/assets/sft_loss.png)

两组均训练153步；浅线为全部训练记录，深线为后向7步均值，右图仅连接三次实际验证。
SFT B 验证交叉熵为 0.502824 → 0.476732 → 0.474812，测试准确率为52.70%，比原始模型提高12.86个百分点。
这支持当前任务的改善，不等于已证明无过拟合或视觉理解全面提升。图片与小型数值文件随文档保存，GitHub无需访问服务器本地目录。

## 日常入口

| 内容 | 使用说明 |
| --- | --- |
| 当前报告、资源与审计 | [报告索引](reports/README.md) |
| SFT 过程、Loss 与测试结果 | [SFT 实验记录](docs/sft/README.md) |
| LlamaFactory 环境与网页 | [环境与启动](reports/llamafactory_environment.md) |
| SFT 数据、完整配置与划分 | [过程监督数据](reports/llamafactory_m3cot_cot.md) |
| 测试集注册、前后评测命令 | [测试集与评测](reports/llamafactory_m3cot_test.md) |
| 硬件、其他隔离环境 | [硬件与环境](reports/visualmath_environment_3_2.md) |
| 手写训练循环与教学脚本 | [脚本说明](scripts/visualmath/README.md) |
| 图文输入、前向传播、生成与判分 | [教学 Notebook](notebooks/visualmath/00_baseline.ipynb) |
| ms-swift GRPO：采样、奖励、Loss 与一次更新 | [GRPO 教学 Notebook](notebooks/visualmath/02_grpo_one_step.ipynb) |
| ms-swift 正式 GRPO：配置、启动、日志与恢复 | [GRPO 训练说明](configs/visualmath/grpo/README.md) |
| vLLM 部署与性能实验 | [部署入口](deploy/README.md) |
| Notebook 内核选择 | [Notebook 说明](notebooks/README.md) |
| Git 管理 | [Git 工作流程](reports/git_workflow.md) |

网页启动命令（单行，无需激活环境）：

```bash
bash /data/lzg/llm-practise/scripts/visualmath/run_llamafactory.sh
```

LlamaFactory 训练和预测使用 `envs/llamafactory`；基线/SFT Notebook 与手写代码使用 `envs/vlm-train`。
GRPO 教学 Notebook 使用 `envs/vlm-rl`，`envs/vlm-infer` 用于 vLLM 研究。
原有环境均保留，不混装升级。

## 资源与目录

| 类别 | 路径 |
| --- | --- |
| 基础模型 | `models/Qwen3-VL-{2B,4B}-Instruct/` |
| v2 A/B LoRA、训练状态和日志 | `models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_{a_r8,b_r16}/` |
| 原始多模态数据 | `datasets/raw/visualmath/` |
| v2 SFT 过程监督注册 | `datasets/processed/visualmath/sft/llamafactory_cot_v2/` |
| v2 测试集独立注册 | `datasets/processed/visualmath/eval/llamafactory_v2/` |
| 其他派生数据 | `datasets/processed/visualmath/{dpo,grpo}/` |
| 实验配置 | `configs/visualmath/{model,sft,dpo,grpo,inference}/` |
| 算法与评测代码 | `src/visualmath/{data,eval,rewards,profiling}/` |
| 教学 Notebook、命令入口 | `notebooks/visualmath/`、`scripts/visualmath/` |
| 模型部署与性能实验设计 | `deploy/` |
| 预测与实验结果 | `results/visualmath/{baseline,sft,dpo,grpo,inference}/` |
| 启动和监控日志 | `outputs/logs/visualmath/` |
| 当前报告、revision 和哈希清单 | `reports/`、`manifests/` |

数据源为 M3CoT、MMK12、Geometry3K、MathVista、MathVerse；不同来源没有直接合并。
数据统计、许可证和泄漏风险分别见 [数据审计](reports/data_audit.md)、
[资源清单](reports/visualmath_resources.md)；训练排除项见 `manifests/visualmath_exclusions.json`。
数学 test 241 题未并入训练、偏好对或奖励标签构造；但已被多次查看，属于探索性评测，
不能再称为未接触的最终盲测，也不能排除观察结果对后续研究选择的影响。

旧答案监督数据 `sft/llamafactory/`、纯文本模型和数据、历史预测与版本清单均保留；
后续主线只使用多模态数据。历史实验摘要放回对应 `results/`，过时计划和验收报告已清理。
模型、数据、环境、缓存和训练产物不提交 Git；代码、配置、必要报告及小型版本清单适合纳入管理。
