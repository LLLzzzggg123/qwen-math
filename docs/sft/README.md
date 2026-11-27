# Qwen3-VL 多模态数学推理：过程监督 SFT

更新：2026-11-26。本页整理已完成的M3CoT v2实验，包含数据处理、监督目标、LoRA配置、真实Loss曲线和固定协议测试。没有重新训练、生成或修改历史成绩。

**主要结果：** Qwen3-VL-4B-Instruct在同一241题本地评测协议下，从96题正确（39.83%）提升至SFT B的127题（52.70%），净增31题、提高12.86个百分点。单seed、小数据实验，不将其推广为所有数学或视觉任务的普遍提升。

GRPO仍在奖励设计与验收阶段，尚未证明稳定超越SFT；本次展示以SFT为主。

## 1. 实验问题与对照

使用公开数据集的图文数学题和参考推理，学习模型从图片、问题、选项生成解题过程及最终答案。A/B均从原始4B模型独立训练，使用同一数据、模板、优化参数和评测协议；主要配置差异为LoRA rank与alpha。

| 对照 | 训练方式 | LoRA rank / alpha | 可训练adapter参数元素数 |
| --- | --- | --- | ---: |
| Original | 不微调 | 无 | 0 |
| SFT A | 原始rationale＋最终答案的SFT | 8 / 16 | 16,515,072 |
| SFT B | 相同过程监督 | 16 / 32 | 33,030,144 |

参数量从实际adapter文件的张量形状读取，不加载基础模型。A/B同时改变rank和alpha，二者的alpha/r均为2；不能把结果解释为只改变rank的独立因果结论。

## 2. 数据与划分

- 数据：`LightChen2333/M3CoT`，revision `48cf35001d595a6b0290c82c897a4b4563390821`。
- 仅使用原始`domain=mathematics`的带图题，没有合并其它数据集。
- 保留原始812 Train / 112 Validation / 241 Test。验证集单独注册，`val_size=0`，没有再从Train随机切分。
- 原始字段包括image、question、choices、context、answer、rationale及领域元数据。图片不重编码；保留来源与SHA256。
- v1曾漏传3条Train、4条Test的非空context，v2补齐；v1与v2分数不混算。
- 保留原始ID与划分，检查跨划分精确共图；精确哈希无重叠不能排除语义近重复或基础模型预训练接触。

M3CoT的文字问题和选项可能引用图片里的选项。标准`answer`是**外层文字选项**，不一定是图片内部字母。注册过程保留这层映射。

32条过拟合检查未达到稳定记忆，不能作为过拟合验收成功来展示；500条子集曾准备但未执行独立实验。本页结果来自812条全量训练。

转换代码：[原始过程监督转换](../../src/visualmath/data/convert_sft.py)、[完整context的v2注册](../../src/visualmath/data/register_m3cot_v2.py)。

## 3. 输入和监督目标：过程确实参与训练

训练记录为LlamaFactory可识别的图文对话：

```python
# 结构示意：rationale来自数据集，不是事后编造的解释
{
    "messages": [
        {"role": "user", "content": "<image>\n固定指令＋context＋question＋choices"},
        {"role": "assistant", "content": original_rationale + "\n\nFINAL_ANSWER: " + answer},
    ],
    "images": [image_path],
}
```

实际普通任务固定指令为：

```text
Solve the following problem carefully. Use the image if one is provided.
If the question has choices, give only the option letter as your final answer;
otherwise give a concise value, expression, list, or short text.
End your response with exactly one line in this format:
FINAL_ANSWER: <your answer>
```

另有固定说明要求返回文字选项，必要时将图内选项映射到文字选项。`as your final answer`限制的是最终答案部分，不禁止前面解释。SFT目标包含完整原始参考推理和最终答案行，二者都参与Loss。

这些输出格式要求由项目添加，不是原始数据表自带的统一Prompt。当前文档记录实际用过的版本，没有用后来拟定的更明确指令替换历史输入。

本轮SFT没有加入GRPO的视觉事实提问、`VISUAL_FACTS`字段或过程奖励规则。参考推理作为训练标签；在Baseline和Test生成时不提供参考assistant回答。

## 4. Causal LM Loss、Teacher Forcing与Mask

```text
图像和文字 → processor与对话模板 → input_ids / pixel_values
           → 模型前向 → 每个位置的词表logits
           → 预测下一Token的交叉熵 → 反向传播 → 更新语言LoRA
```

Teacher Forcing使用参考回答的真实前缀，预测下一个参考Token。设有效assistant目标位置集合为M：

$$
\mathcal L_{SFT}=-\frac{1}{|M|}\sum_{t\in M}
\log p_\theta(y_t\mid \text{image},\text{user},y_{<t}).
$$

labels对齐由模型/训练器完成下一Token移位。`train_on_prompt=false`，user、图像占位和padding不作为预测目标；assistant推理、最终答案以及适用的结束标记受监督。user与图片仍是生成条件，不参与目标Loss不代表模型不使用它们。

```python
# 原理示意，不替代LlamaFactory的多模态模板与数据整理器
labels = input_ids.clone()
labels[user_positions] = -100
labels[image_placeholder_positions] = -100
labels[padding_positions] = -100
loss = model(**model_inputs, labels=labels).loss
```

监督文本来自原始rationale，未逐条证明所有步骤正确。这里的“过程监督”指学习过程文本，不等于逐步骤真假标签或数学证明认证。

## 5. LoRA位置与实际配置

冻结基础模型权重、视觉编码器和多模态投影层，只更新语言模型的LoRA。实际adapter目标模块为：

```text
Attention：q_proj、k_proj、v_proj、o_proj
MLP：gate_proj、up_proj、down_proj
```

一个线性层可以示意为：

$$
Wx\quad\longrightarrow\quad Wx+\frac{\alpha}{r}B_{LoRA}A_{LoRA}x.
$$

W冻结，低秩A/B训练。本次使用普通LoRA与BF16基础权重，没有使用4bit QLoRA。

| 参数 | A/B共同值 |
| --- | --- |
| 框架 | LlamaFactory；Transformers / PyTorch / PEFT |
| 基础模型 | Qwen3-VL-4B-Instruct |
| 模板 | `qwen3_vl_nothink`；`enable_thinking=false`，仍监督普通解题文本 |
| 数据 | 812 Train、112原始Validation |
| 训练量 | 3 epoch、每组153次优化更新 |
| Batch / 累积 | 2 / 8；单卡名义有效batch为16，末批以框架实际行为为准 |
| 优化器 | AdamW，weight_decay=0，max_grad_norm=1 |
| 学习率 | 5e-5，cosine，无warmup |
| 精度 | BF16；非量化LoRA |
| 序列上限 | cutoff_len=4096，包含输入和参考回答，不是输出预算4096 |
| 图像最大/最小像素 | 589824 / 1024 |
| LoRA dropout | 0 |
| 其它 | packing=false，seed=42，logging_steps=1 |
| 验证与保存 | 每epoch验证和保存，按验证Loss加载最佳检查点 |

两组最佳检查点均为step153，因此文档中的终点Loss和所测权重对应。检查点依据Val Loss选取，不依据Test准确率。

完整配置：[SFT A YAML](../../configs/visualmath/sft/llamafactory_m3cot_v2_a_r8.yaml)、[SFT B YAML](../../configs/visualmath/sft/llamafactory_m3cot_v2_b_r16.yaml)。

## 6. 真实训练与验证Loss

![SFT A/B训练与验证交叉熵](assets/sft_loss.png)

左图：两组各153个实际训练Loss记录，浅线保留所有记录，深线为后向7步均值，开头只平均已有记录。右图：每组在step51、102、153进行的三次实际Validation Loss；连接线只引导读图，不代表每一步都测过验证集。两个面板的纵轴范围不同。

| Epoch / Step | A验证CE | B验证CE |
| --- | ---: | ---: |
| 1 / 51 | 0.555664 | 0.502824 |
| 2 / 102 | 0.491693 | 0.476732 |
| 3 / 153 | 0.488512 | 0.474812 |

两组训练Loss下降，Val Loss下降后趋于平台；本次B的验证Loss较低。但只有三个验证点、一个seed，不能据此证明完全没有过拟合，也不能用CE直接代替自由生成准确率。

框架全程汇总train_loss：A为0.578183，B为0.535806；训练耗时约37分57秒和38分11秒。这些是历史框架记录，不作为跨设备吞吐基准。

源数据：[A训练CSV](data/train_A.csv)、[B训练CSV](data/train_B.csv)、[A验证CSV](data/validation_A.csv)、[B验证CSV](data/validation_B.csv)。图表可下载[PDF](assets/sft_loss.pdf) / [SVG](assets/sft_loss.svg)，绘图代码见[plot_curves.py](plot_curves.py)。

## 7. 固定协议的原始模型/SFT对照

三组评测采用相同241题、完整context与原图、相同模板、图像预算和答案协议。`do_sample=false`，greedy，最大新增4096 Token，batch4；配置中的temperature=1不是启用随机采样。

| 模型 | 正确/总数 | 准确率 | 答案解析率 | 已解析但选错 | 无合法最终答案 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始4B | 96/241 | 39.83% | 80.50% | 98 | 47 |
| SFT A | 111/241 | 46.06% | 80.08% | 82 | 48 |
| SFT B | 127/241 | 52.70% | 82.99% | 73 | 41 |

- A相对原始模型净增15题，提高6.22个百分点。
- B相对原始模型净增31题，提高12.86个百分点；修正62题，也退步31题。
- B比A多对16题；A对B错23题、A错B对39题。不是所有题型都同时改善。

| 题型 | 题数 | 原始4B正确 | A正确 | B正确 |
| --- | ---: | ---: | ---: | ---: |
| algebra | 140 | 62 | 61 | 68 |
| geometry | 80 | 29 | 40 | 50 |
| theory | 21 | 5 | 10 | 9 |

最终答案只从最后一条非空行的`FINAL_ANSWER`提取，并与外层选项标签匹配；不从长推理、boxed或图内字母中补捞答案。模型可能数学做对但格式/映射错误，也可能过程有错而最终选对。

本地严格协议不是官方Benchmark排行榜成绩；ROUGE/BLEU不作为数学正确率。历史LlamaFactory默认预测缺少逐题真实Token/EOS，截断率未知，不能把上述格式失败全部称为截断。

数据：[三模型汇总CSV](data/test_results.csv)、[分题型CSV](data/test_by_topic.csv)、[指标与配对变化JSON](data/summary.json)。

评测配置：[原始4B](../../configs/visualmath/inference/llamafactory_m3cot_v2_original_4b.yaml)、[SFT A](../../configs/visualmath/inference/llamafactory_m3cot_v2_a_r8_4b.yaml)、[SFT B](../../configs/visualmath/inference/llamafactory_m3cot_v2_b_r16_4b.yaml)；判分代码：[提取与比较](../../src/visualmath/eval/baseline.py)。

## 8. 结论与限制

本次过程监督SFT在同协议M3CoT数学任务上取得明确的分数提升，B优于A与原始模型。它支持“这套过程监督＋LoRA配置对当前图文任务有帮助”的观察。

仍需保留以下限制：

- 单seed、小训练集；rank和alpha同时改变，不证明某一超参数独立最优。
- 测试结果混合读图、数学推理、计算、格式和选项映射，不能单独证明视觉编码器能力提升。视觉编码器实际上被冻结。
- 原始rationale存在质量边界，不将训练文本当成全部正确的数学证明。
- Test虽未进入训练或验证选点，但后来被反复查看，属于探索性研究结果，不再称为未接触盲测。
- v1遗漏context与模板不同，旧39.42%→49.38%的记录不混入本页v2提升。
- GRPO尚未调好；不把历史最高小幅观察或奖励修复当作成熟训练收益展示。

## 9. 复现与文件范围

本页PNG/PDF/SVG和小型CSV/JSON随文档保存，使用仓库内相对路径。没有发布基础权重、adapter、原始数据或图片题目。[来源哈希](data/source_hashes.json)与[文档资产清单](manifest.json)用于核验；服务器上原始日志和模型保持不变。

在已有服务器环境中重跑训练，需要新建输出目录，避免覆盖历史权重；下例只是命令说明，本次没有执行：

```bash
envs/llamafactory/bin/llamafactory-cli train configs/visualmath/sft/llamafactory_m3cot_v2_b_r16.yaml --output_dir models/adapters/visualmath/sft_b_reproduction_NEW
```

仅重画随文档发布的Loss曲线不需要模型和数据集：

```bash
envs/vlm-rl/bin/python docs/sft/plot_curves.py
```

绘图依赖NumPy和Matplotlib。当前发布图另有渲染对齐、字体和碰撞审计；其它机器缺少可选审计工具时，重画脚本会明确记录`NOT AUDITED`，不会冒称通过审计。
