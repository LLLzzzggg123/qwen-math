# VisualMath 实验入口

## ms-swift GRPO

[train_grpo.py](train_grpo.py) 使用 `envs/vlm-rl` 和 ms-swift 正式训练循环，从 SFT B
继续语言 LoRA，默认全量 812 Train、1 epoch，112 Validation 独立采样验证，不读取 Test。
严格选项奖励、完整运行配置、短检查/正式训练/恢复命令和产物路径见
[GRPO 使用说明](../../configs/visualmath/grpo/README.md)。真实 4B 训练由用户启动；不安装或升级依赖。

[重复惩罚实验](../../configs/visualmath/grpo/REPETITION.md) 已按用户授权在 GPU 3 单独启动：
同一 SFT B 起点与完整 epoch，仅增加 4-gram 重复惩罚；GPU 2 的原正确性对照继续运行。
新训练日志同时保存答案奖励、重复项、权重、真实总奖励与 Advantage，避免混淆正确率和复合奖励。

## 当前主线：LlamaFactory

当前已完成 4B 的 812 条数学 CoT SFT、112 条验证及 241 条独立测试的原始/SFT 对照。
最新结果为 39.42% → 49.38%，详见 [结果报告](../../reports/llamafactory_m3cot_full_v1_comparison_out4096_b4.md)。

| 入口 | 用途 |
| --- | --- |
| [run_llamafactory.sh](run_llamafactory.sh) | 启动网页，直接使用独立环境并保存日志 |
| [两份预测配置](../../configs/visualmath/inference/README.md) | 相同设置的原始 4B 和全量 SFT 4B 预测 |
| [monitor_llamafactory_comparison.py](monitor_llamafactory_comparison.py) | 每半小时监控已启动任务，结束后用共用 FINAL_ANSWER 规则判分和汇总；不会自行启动任务 |

训练数据和目标说明见 [CoT 数据](../../reports/llamafactory_m3cot_cot.md)，
模型/LoRA 路径及两条预测命令见 [测试集说明](../../reports/llamafactory_m3cot_test.md)。
只有 `do_train: true` 才训练；本轮配对预测配置显式为 `do_train: false`、`do_predict: true`。
监控的运行清单、日志、退出状态和历史检查位于
`outputs/logs/visualmath/llamafactory/comparison_out4096_b4/`。

## 手写教学路线

| 脚本 | 用途 |
| --- | --- |
| [baseline_m3cot.py](baseline_m3cot.py) | M3CoT 数学验证/测试集，2B/4B、有图/去图，生成、判分与人工复核 |
| [train_sft.py](train_sft.py) | 手写 32/500 条答案监督 LoRA，显式展示 Loss Mask、右移交叉熵、梯度及训练循环 |
| [run_baseline.py](run_baseline.py) | 教学 Notebook 的开发题和 MathVista/MathVerse 跨来源评测 |
| [summarize_baseline.py](summarize_baseline.py) | 汇总该跨来源协议的 12 个组合，允许显式输出部分结果 |

这条路线使用 `envs/vlm-train`，不等于当前 LlamaFactory 的完整过程监督训练。
`train_sft.py` 的目标仍是最终答案；学习过程监督主线时使用已注册的 CoT 数据，不把两种监督混为一谈。

查看参数或只审计 Mask，不启动正式训练：

```bash
envs/vlm-train/bin/python scripts/visualmath/baseline_m3cot.py --help
envs/vlm-train/bin/python scripts/visualmath/train_sft.py --mode overfit32 --audit-only
```

手写训练中的 `input_ids` 包含图片/问题及标准回答，Prompt 对应标签为 -100；
右移后计算 Token 交叉熵，通过 LoRA 梯度和参数变化检查验证更新。
自由生成和重新加载适配器的检查与训练 Loss 分开记录，不以 Loss 下降代替生成准确率。
训练产物包括 `run_config.json`、`loss_mask.json`、`lora_parameters.json`、
`train_log.jsonl`、`before_predictions.jsonl`、`after_predictions.jsonl` 和 `smoke_test.json`。

若单独运行手写训练，使用新的 run-name，例如：

```bash
CUDA_VISIBLE_DEVICES=2 envs/vlm-train/bin/python scripts/visualmath/train_sft.py --mode overfit32 --model Qwen3-VL-4B-Instruct --run-name learning_overfit32_v1
```

`--mode sft500` 仍核对旧 v1 Baseline 协议（最大输出 1024、Batch 1），不能直接拿
LlamaFactory 结果或另一生成预算的结果满足该检查。本轮全量 SFT 不走这个入口。
此简洁教学训练器没有优化器状态恢复入口，重新训练须使用新名称。

手写 Baseline 支持 `--max-new-tokens`（1～16384）和 `--batch-size`（1～32）；
改变设置需更换 `--tag`。需要把报告放在结果目录时显式传入 `--report`，例如：

```bash
CUDA_VISIBLE_DEVICES=2 envs/vlm-train/bin/python scripts/visualmath/baseline_m3cot.py --models Qwen3-VL-4B-Instruct --max-new-tokens 2048 --batch-size 4 --tag teaching_4b_v1 --output results/visualmath/baseline/m3cot/teaching_4b_v1_test --report results/visualmath/baseline/m3cot/teaching_4b_v1_test/baseline_report.md
```

这与当前 LlamaFactory 的模板、图像处理和生成路径有区别，不能把两条路线的成绩混算。

## Notebook 与历史跨来源实验

[教学 Notebook](../../notebooks/visualmath/00_baseline.ipynb) 用训练候选解释图文前向、生成和判分，
另有独立的 MathVista/MathVerse 协议 `configs/visualmath/inference/baseline_v1.json`。
原始预测和配置仍在 `results/visualmath/baseline/`。
本地严格解析、数值/表达式判等和 unresolved 上下界不是官方 Benchmark 评分，不能冒充官方成绩。

旧跨来源实验的人工复核队列和汇总报告改为保存到：

- `results/visualmath/baseline/crossbenchmark_error_review.csv`
- `results/visualmath/baseline/crossbenchmark_report.md`

运行 `summarize_baseline.py` 时会检查组合、样本数、协议和哈希；缺组时默认拒绝完整汇总，
只有显式 `--allow-partial` 才输出部分结果。Notebook 的输出路径已同步，历史显示输出没有重跑。

## 数据处理入口

资源下载、环境搭建和一次性验收脚本已清理，原环境、资源、内核和历史结果均保留。
版本与校验记录见 `manifests/`，数据审计和泄漏检查可以直接运行：

```bash
envs/vlm-train/bin/python -m src.visualmath.data.audit_statistics
envs/vlm-train/bin/python -m src.visualmath.data.check_leakage
```

SFT 注册转换器为 `src.visualmath.data.convert_sft`，独立测试集转换器为
`src.visualmath.data.convert_eval`；二者拒绝覆盖既有派生目录，测试集不能用于训练。


### 新奖励Pilot（2026-11-04）

`train_reward_grpo.py`：96道已审核Train的A/B训练，复用ms-swift正式GRPO循环。
`run_reward_experiment.py`：训练退出后同卡调用LlamaFactory进行共同32题验证。
`check_reward_v3.py`检查奖励实现和框架元数据隔离；`score_reward_validation.py`汇总新协议逐题结果。
标注、参数、运行路径见[执行报告](../../reports/reward_v3_training.md)。旧GRPO训练入口与旧结果保留。

`evaluate_reward_val64.py`：复用SFT B/旧A/旧B，串行LlamaFactory评共同64道细粒度Val，不训练。
先用`--prepare-only`固定数据/权重/配置，随后`--execute`；每模型加载前检查指定GPU空闲，
并自动生成旧32/新增32/完整64的分项指标与翻转题。已有任务运行时不要重复启动。
[当前任务与结果位置](../../reports/reward_v3_val64_comparison.md)。


### 无新增标注的全量GRPO（N1/N2）

`run_no_annotation_grpo.py`管理812题训练、退出后LF完整112Val、每30分钟本地进度记录；`score_no_annotation_validation.py`严格判分并汇总共同起点/N1/N2。
`check_no_annotation_rewards.py`验收循环检测及官方奖励分发。正式训练循环仍复用`train_grpo.py`和ms-swift。
[配置与启动记录](../../reports/grpo_no_annotation_full_plan.md)。
