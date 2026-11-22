# VisualMath：ms-swift GRPO 实验方案

日期：2026-10-29；更新：2026-11-02。已提供教学 Notebook，以及单卡正式训练
`scripts/visualmath/train_grpo.py` / `configs/visualmath/grpo/m3cot_b_r16.json`，
启动、日志、恢复说明见 [GRPO 使用说明](../configs/visualmath/grpo/README.md)。
完整调度/验证/保存/恢复已用微型模型在 CPU 检查，尚未代跑真实 4B GRPO。
入口为 [02_grpo_one_step.ipynb](../notebooks/visualmath/02_grpo_one_step.ipynb)，
使用 `vlm-rl`，默认物理 GPU 3、单卡 Transformers 采样，每次只做一道题的 4 个回答和一次更新。
发布前完成了 CPU 图文检查与微型随机 Qwen3-VL 的实际 ms-swift 集成验证，
其中混合奖励更新采用明确标注的合成测试轨迹；真实 4B GPU 运行由用户逐格执行。
未合并权重、修改环境或启动正式 GRPO。完整实验仍按下面阶段推进。

## 1. 目标与固定起点

用 Qwen3-VL-4B-Instruct 的 SFT 实验 B 学习并验证完整链路：
图文输入 → 每题多个采样回答 → 正确性奖励 → 组内 Advantage → 概率比、Clip 与 KL → LoRA 更新。
本轮先学习标准 GRPO，不同时引入 DAPO/CISPO、异步训练、模型扩容或复杂奖励。
DPO 不是前置条件；已完成的诊断、DPO 候选队列和旧实验全部保留。

- 原始模型：`models/Qwen3-VL-4B-Instruct/`。
- SFT 起点：`models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16/`，rank 16、alpha 32。
- 训练/验证来源：v2 原始 Train 812 条、Validation 112 条。Test 241 条保持独立。
- 固定 Prompt：图片、完整 Context、Question、TEXT choices 及现有选项映射说明。
- 外层最终选项仍用最后一条非空行的 `FINAL_ANSWER: A/B/C/...`，不从过程猜答案。

## 2. 环境与兼容性：先验收，再更新

优先使用现有 `envs/vlm-rl`：Torch 2.8.0+cu128、Transformers 4.57.6、
ms-swift 4.7.0.dev0、TRL 0.29.1、PEFT 0.17.1、vLLM 0.11.0。
源码固定为本地 commit `484e836d691a52fd8c1723137ee3d64c6e066683`；官方 main 文档仅作参考。
不向 `llamafactory` 环境混装依赖，不默认升级系统驱动、CUDA、Torch 或框架源码。

已有验收只证明环境及图文生成可用，不代表 GRPO 的采样、奖励、反向和权重同步已经可用。
已知 vLLM 插件边界沿用 `VLLM_PLUGINS=lora_filesystem_resolver`，按现有报告进行专项检查。
当前项目分区约 8.0 TiB 可用；若需要合并 SFT 权重，另存约 8.9 GB 模型，磁盘允许，但本次未执行。

首项兼容性检查：对固定的少量 Train/Validation 样本比较 LlamaFactory 与 ms-swift 的
Prompt Token、视觉 Token/grid、图像预处理、EOS 和参考输入。模板名称不同不代表格式相同。
如发现默认 system/think 前缀或像素处理差异，先明确并对齐，不能归因于 GRPO 效果。

## 3. 策略、参考策略及 LoRA 权重

首选路线：原始模型 + B adapter 初始化可训练策略；利用本地 ms-swift 的 `ref_adapters`
载入同一 B adapter 的冻结参考副本。继续更新原语言侧 LoRA，视觉编码器、merger、
Embedding、LM Head 和原始语言权重冻结。KL 的参考必须是 SFT B 起点。

验收中检查：当前 adapter 可训练；参考 adapter 不在优化器中、无参数梯度、更新后数值不变；
计算参考 log-prob 时确实选中参考 adapter，不能只禁用全部 LoRA 回到原始 Qwen。
跨框架 PEFT 权重键名、adapter 激活和恢复需实测，不把参数存在等同于正确加载。

备用路线：若双 adapter 或 Rollout 同步不稳定，先将 B 离线合并到独立 SFT 模型目录，
核对合并前后的误差及生成，再新建 GRPO LoRA；冻结参考即合并后的 SFT 起点。
不覆盖原始模型/B，也不混用两种路线的模型谱系。恢复评测必须记录正确的 base + adapter 组合。

## 4. 数据和奖励

派生 GRPO 数据仅包含 user 图文输入、图片路径及独立的 `solution`、`sample_id`、
原始划分/文件/行号等元数据。solution 给奖励函数；不写入用户输入。
保留原始 rationale 供人工审核，但不把它当作在线生成输入，也不按它计算本轮 SFT Loss。

- 全部 812 Train 都可进入候选池，不只使用现有 239 道选错题。
- Smoke：固定 seed 的 16 道 Train，覆盖题型、已答对/选错/格式问题，用于诊断。
- Pilot：从 Train 按题型固定抽取 128 道，做首轮有效性实验，记录全部 ID。
- 验证：仍是原始 112 条 Validation；同题候选不跨划分。
- 扩展：Pilot 通过后再用全部 812 Train，不增加大型数据下载。

第一版只使用自定义 `visualmath_choice_accuracy`：合法最终选项匹配 gold 为 1，否则为 0。
复用现有严格提取规则，不启用泛化的数学表达式抽取，不增加 `<think>/<answer>` 格式要求。
ms-swift 内置 accuracy 使用 math_verify，内置 format 检查 think/answer 标签，不能直接代替本项目规则。

第一轮只记录长度、重复、格式，不叠加额外奖励。后续可把重复惩罚作为独立消融。
当前 153 道格式失败不能全部当作数学错误；最终选项正确也不证明过程正确，仍需人工看图审核。
对截断单独记录 finish reason、EOS、触顶状态及策略梯度 Mask 行为；不把全组截断视作正常有效采样。

## 5. 分阶段执行和硬件分工

| 阶段 | 内容 | 验收/边界 |
| --- | --- | --- |
| P0 | 环境、B 权重、参考 adapter、模板与奖励检查 | 无更新；验证 gold 不进入 Prompt，正误/非法/缺失答案均正确计分 |
| P1 | GPU 2，Transformers 采样，不用 vLLM；16 题池，先 2～5 次更新 | 打印每题 4 个回答、奖励、Advantage、Loss、KL、梯度和参数变化 |
| P2 | GPU 2 训练，GPU 3 专用 vLLM Rollout server | 同步采样和权重同步；确认更新后 server 使用新策略，绝不使用固定旧 B 一直生成 |
| P3 | 128 道 Pilot，先 1 epoch | 记录实际耗时/显存；比较起点与终点在完整 Validation 上的固定生成表现 |
| P4 | 条件满足后用 812 条，先 1 epoch | 按验证结果选候选；方案固定后进行最终 Test，与同协议 SFT 控制组比较 |

P2 使用 server 部署拆卡，不等于启用异步算法；第一版 `async_generate=false`，不引入陈旧策略近似。
优先核验 LoRA 增量同步；具体同步方案以当前 ms-swift/vLLM 组合实测为准。
两卡不直接堆成 tensor parallel；第一轮不引入 FSDP/DeepSpeed，先把单卡更新及双卡 Rollout 跑通。
推理 Batch 16 的显存经验不能直接套到带梯度的 GRPO，训练仍从 micro-batch 1 开始。

## 6. 首版参数提案

以下是起始实验设置，不是最优参数，也不是已经验收的可执行配置。

| 参数 | 起点 |
| --- | --- |
| 模型/更新范围 | SFT B；语言 LoRA rank 16 / alpha 32；dropout 0 |
| 精度 | BF16 + 梯度检查点，不量化 |
| GRPO 类型 | 明确指定标准 grpo Loss、组内归一、token-level importance ratio |
| 每题采样 G | 4 |
| 训练 micro-batch | 单训练进程 1 条 completion |
| 梯度累积 | 4；每次生成 4 条 completion，约 1 道不同题形成一次更新 |
| generation_batch_size | 显式设为 4；与 G、训练进程数、steps_per_generation 一起验收整除关系 |
| num_iterations | 1 |
| 学习率 | 1e-6 |
| KL beta / Clip epsilon | 0.04 / 0.2；冻结 SFT B 参考，不同步更新参考 |
| temperature / top_p | 0.8 / 0.9，开启采样 |
| 最大新输出 | Smoke 512 仅验收链路；Pilot 暂定 2048，先在 Train/Validation 检查截断，必要时改 4096 后锁定 |
| 图像像素预算 | 保持 589824 / 1024，确认 ms-swift 参数映射后的实际 grid/Token |
| 输入处理 | Prompt 不静默截断图像/条件；超限样本删除并记录原因，再决定预算 |
| Epoch | Pilot/首轮全量均先 1，不按固定 12 轮长跑 |
| 随机种子 | 42；有效性建立后再补不同 seed |

max_length 和 max_completion_length 在当前实现中需分别核对语义；不把 SFT cutoff_len 直接照抄。
不以此前短生成吞吐推算总耗时：先测实际 GRPO 每步时间、有效 Token、GPU 峰值，再给 Pilot/全量估时。

## 7. 指标和成功标准

**实现正确性**：模型/参考起点正确，全部参数 Loss/梯度有限，只有策略 LoRA 更新，
图片/Prompt/Padding Mask 正确，参考冻结；同一题的四个回答分组不串；全组同分时不产生 NaN。
无奖励差异的组缺乏相对策略梯度信号，需统计比例；KL 项仍可能有梯度。
Rollout 与更新策略使用正确的权重版本，原始 EOS/结束原因可审计。

**学习观察**：打印 Reward、Advantage、old/new log-prob、ratio、KL、Clip 比例，
记录组内奖励标准差和全对/全错组比例。GRPO Loss 可为负且不要求单调下降，不能据它判断解题提升。

**能力验证**：完整 Validation 的贪婪答案准确率、解析成功率、生成 Token 均值/P95、
触顶/截断率及重复比例；抽查约 20 道变化题，区分选项猜测、格式变化与推理改善。
eval_reward 不是贪婪解题准确率。起点/终点采用同模板、同图像设置、同评测后端和 4096 输出上限。
既有 LlamaFactory 的 B Test 52.70% 保留为历史参考，框架切换/合并造成的变化不能算作 GRPO 收益。
最终 Test 只在方案锁定后比较，不按 Test 错题反复改奖励。

## 8. 交付文件与后续实现

已完成教学 Notebook、单卡 `train_grpo.py`、严格奖励插件和正式 JSON 配置。
数据转换集成在训练入口的 `prepare_data()`；无需额外运行转换命令。
下列双卡 server、独立插件/转换器拆分、自动评测与最终报告仍属后续扩展清单。

- `src/visualmath/data/convert_grpo.py`：保留来源和划分，生成 prompt + images + solution。
- `src/visualmath/rewards/math_reward.py`：纯选项奖励及边界检查。
- `src/visualmath/rewards/ms_swift_plugin.py`：注册奖励，不改上游框架。
- `configs/visualmath/grpo/`：Smoke、Pilot、Rollout server 配置与锁定参数。
- `scripts/visualmath/run_grpo.sh`：少量清晰启动入口，命令保持单行兼容。
- `notebooks/visualmath/02_grpo_one_step.ipynb`：逐题展示采样/奖励/Advantage/概率比/KL/更新，供学习。
- `results/visualmath/grpo/`：逐次 Rollout、真实 Token/EOS/结束原因、训练日志及验证结果。
- `models/adapters/visualmath/`：独立 GRPO adapter，不覆盖 SFT B。
- 最终一份 GRPO 报告，记录 revision、配置/数据/权重哈希和模型谱系。

## 官方依据和本地入口

- [ms-swift GRPO](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/GRPO/GetStarted/GRPO.md)：采样、组内 Advantage、策略目标、部署模式。
- [自定义奖励](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/GRPO/DeveloperGuide/reward_function.md)：solution 等额外列与奖励插件。
- 本地 `swift/pipelines/train/rlhf.py`：参考 adapter 接入。
- 本地 `swift/rlhf_trainers/grpo_trainer.py`、`swift/rl_core/grpo_algorithm.py`：策略/参考概率、Advantage、Loss。
- 本地 `swift/rlhf_trainers/args_mixin.py`：生成批量与训练批量的整除约束。
- 环境报告：`reports/visualmath_environment_3_2.md`；Train 诊断：`reports/llamafactory_m3cot_v2_b_train_diagnostic.md`。
