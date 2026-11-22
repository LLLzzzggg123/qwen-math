# M3CoT 推理过程 SFT 数据

2026-10-28 复核：当前 v1 的原始推理和图片完整，但 3 条 train 的非空 context 未传入，
部分分类元数据也未单独复制。已保持数据不变并记录限制，详情见 [专项复核](sft_full_v1_review.md)。

旧版转换器主动只将 answer 写进助手回答，未保留 rationale；这是项目当时的转换选择，
不是 LlamaFactory 的限制。现已补充独立的过程监督版本，旧版数据和原始资源均未覆盖。

## Web UI 使用

数据路径填写：

```text
/data/lzg/llm-practise/datasets/processed/visualmath/sft/llamafactory_cot
```

小样本检查选择 `m3cot_math_cot_overfit32`；可选的 500 条子集是 `m3cot_math_cot_train500`。
当前全量 SFT 使用 `m3cot_math_cot_train`，没有必须先跑 500 条的要求。
全部数学 train 为 `m3cot_math_cot_train`（812 条），原始 validation 为
`m3cot_math_cot_validation`（112 条）。四个集合的 ID、原始划分和输入 Prompt
分别与旧答案版对应集合一致，32/500 条仍是 train 的包含子集，不一起勾选。
训练注册表不含 test；测试集已在独立的 `eval/llamafactory/` 注册，见 [测试集说明](llamafactory_m3cot_test.md)。

早期 CPU 数据验收使用 `qwen3_vl_nothink`、截断长度 `4096`、图像最大/最小像素
`524288 / 65536`；它与实际训练配置不同，不能把这组检查参数当成本轮训练实参。
这里的训练截断长度包含图片 Token、问题和标准回答，与 baseline 的最大新生成长度是两个参数。
`nothink` 模板可以训练普通解题过程，不需要为此更换 Thinking 模型或强加 `<think>` 标签。

## 已完成的全量 SFT

2026-10-27 已完成 812 条训练、112 条原始验证的 4B LoRA SFT：

| 参数 | 实际值 |
| --- | --- |
| 模型 | Qwen3-VL-4B-Instruct |
| 对话模板 | `qwen3_vl`，`enable_thinking=true` |
| Epoch / Step | 3 / 153 |
| Batch / 梯度累积 | 2 / 8 |
| 学习率 / 调度 | `5e-5` / cosine |
| LoRA Rank / Alpha / Dropout | 8 / 16 / 0 |
| 训练序列上限 | 4096，包含图片、题目和参考回答 |
| 图像最大/最小像素 | 589824 / 1024 |
| 精度 / 优化器 | BF16 / AdamW |
| 冻结模块 | 视觉编码器、多模态投影层及基础权重 |
| 验证方式 | 独立 validation，每轮计算 Loss，验证集比例为 0 |

本轮为了沿用实际训练设置，配对评测均使用 `qwen3_vl`。该模板会触发 Instruct 模型
优先使用 `_nothink` 的提示，不等于加载了 Thinking 版模型；后续模板实验需单独记录。
每轮验证 Loss 为 0.5558 → 0.4898 → 0.4858。原始/SFT 测试准确率为
39.42% → 49.38%，见 [完整对照报告](llamafactory_m3cot_full_v1_comparison_out4096_b4.md)。

模型、实际参数、Loss 曲线和训练日志位于
`models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/`。
独立新实验应使用新输出目录、清空顶部检查点路径；复用旧目录可能自动恢复旧进度。
`overfit32` 的先前实验未达到稳定记忆，不能把训练流程跑通等同于过拟合验收通过。

## 助手目标与元数据

每条样本的助手回答由以下两部分构成：

```python
assistant_content = original_rationale + "\n\nFINAL_ANSWER: " + answer
```

原始推理逐字保留，没有调用模型生成新步骤，没有按最终答案编造解释。
它既保存在独立 `rationale` 字段中，也写入助手正文供 SFT 监督。
因此 Loss 覆盖参考推理、最终答案及模板结束标记；问题和图片位置仍为 `-100`。

例如 `m3cot:mathematics-0` 包含分段函数的连续性计算，得到 a=-3、b=3、a+b=0，
随后将图内 B 映射到外层文字 C；目标在整段原始解释后追加 `FINAL_ANSWER: C`。

## 过程标注的质量范围

- 数学 train 的 812 条、validation 的 112 条均有非空 rationale。
- train 的 812 条过程末尾都能解析到外层文字选项，且与 answer 一致。
- validation 中 110 条显式文字选项一致，另 2 条结尾格式不同，自动检查标为 `unparsed`。
  `mathematics-13` 的过程结尾给出图内 B，外层 B 也对应图内 B；
  `mathematics-1938` 的结尾直接写 A) True，与外层 A 对应。
- 这些检查仅验证来源、完整性和选项结论，不证明所有数学步骤、读图和题意解释都正确。
  每条数据均记录 `math_steps_individually_verified: false`，保留数据集参考标签的质量状态。
- 数据质量问题仍可存在，例如 `mathematics-1938` 的参考过程对表格计数的表述有不一致迹象，
  需要后续人工看图核查，不能把自动标签一致性检查称为逐步正确性认证。

这是使用数据集提供的参考解题过程进行 SFT 的实验数据，不是逐步骤标注正确/错误的过程奖励数据。
初期结果应同时报告答案准确率、解析率、截断率，不能把格式改善全部归因于数学能力提升。

## 转换与验收

转换器现在默认生成过程监督版本：

```bash
envs/vlm-train/bin/python -m src.visualmath.data.convert_sft --supervision rationale
```

仅答案对照模式为 `--supervision answer_only`；现版转换器在该模式下也会将原始 rationale
保存在元数据中，但不将其加入助手目标。已有旧答案版保持原样，不自动重写。
输出目录已存在时，转换器拒绝覆盖。

来源 revision、哈希、固定子集 ID 和过程结论检查状态保存在本数据目录的 `manifest.json`。
实际 LlamaFactory 读取、过程目标完整性、序列长度与 Mask 检查结果保存在
`manifests/llamafactory-m3cot-cot-check.json`；日志位于
`outputs/logs/visualmath/llamafactory/m3cot-cot-check.log`。
上述记录是注册时的 CPU 数据与处理器验收，不包含模型反向传播；后续实际训练结果见本文件的全量 SFT 章节。

实际检查结果：4B 全量 train 812 条、validation 112 条的完整过程目标和 Mask 均通过；
2B 的 32 条子集也通过。4B train 总序列最长 3276 Token，参考目标为 106～2573 Token；
其中 2 条超过 2048（`mathematics-1284` 为 3276，`mathematics-1296` 为 2106），
所以过程版推荐 cutoff_len=4096。validation 最长 1494，32 条子集最长 1519。
新旧版本的样本 ID、用户输入一致，旧答案版所有既有文件的 SHA256 复核通过，
Web UI 的新数据预览也已通过。检查覆盖数据与处理器，不代表已完成训练反向验收。
