# M3CoT 数学测试集的 LlamaFactory 注册

2026-10-28 复核：v1 输入未包含 4 条 test 的非空 context，至少一题缺少必要个人条件。
原始预测和成绩保留，后续应另建完整输入协议，见 [专项复核](sft_full_v1_review.md)。

独立评测目录：`datasets/processed/visualmath/eval/llamafactory/`。
注册名：`m3cot_math_cot_test`，241 条，全部来自原始 `test` 的数学领域。
与项目原始 Baseline 的 241 个 ID 和顺序一致，没有抽样、重新切分或合并来源。
该目录约 23 MiB；已有原始数据和两个 SFT 注册目录的 1872 个文件 SHA256 复核不变。

## 数据和使用边界

- `dataset_info.json`：标准 ShareGPT 多模态字段映射。
- `m3cot_math_cot_test.json`：用户输入为图片占位加共用 Prompt、题目和外层选项。
  assistant 为原始 rationale 加 `FINAL_ANSWER: <原始 answer>`，仅用作参考标签。
  同时保留原始 ID、split、文件、行号、答案、图片 SHA256 和推理审计状态。
- `images/test/`：原始图片字节提取，不重新编码，JSON 引用最终绝对路径。
- `manifest.json`：数据 revision、原始文件和全部派生文件的 SHA256、固定样本 ID。

此目录仅用于预测/评测，不能进入 SFT、DPO 或 GRPO，也不用于选 Prompt/超参数。
LlamaFactory 的注册格式本身不强制禁止训练，因此独立存放不等于框架已实施拦截。
使用网页时进入 **Evaluate & Predict**，将数据路径填写为上述目录，再选注册名。
训练时仍使用原 `sft/llamafactory_cot/`，不要添加这份测试集。

参考推理没有被删除，也不会作为生成输入。241 条均有原始推理，240 条结论可解析且
与外层选项一致，1 条格式无法解析而保留为 `unparsed`；这不是数学步骤正确性的认证。
图片均完整解码并匹配原始字节哈希，与数学 train/validation 无精确图片字节重叠；
不据此宣称不存在语义或近似重复。

## 原始模型与 SFT 模型并行预测

配置位于：

- `configs/visualmath/inference/llamafactory_m3cot_original_4b.yaml`
- `configs/visualmath/inference/llamafactory_m3cot_sft_full_v1_4b.yaml`

两份配置除 LoRA 路径、输出目录外完全一致：241 题、Batch 4、贪婪生成、最大输出
4096 Token、输入/参考预处理截止 4096、图像面积上限/下限 589824/1024。
`qwen3_vl` 与本轮实际训练模板一致；它会触发 Instruct/推理模板提示，但不把
原始 Instruct 模型变成独立的 Thinking 模型。作为固定设置，两组均使用该模板。

在两个远程终端分别运行以下单行命令，确保对应 GPU 没有其他占用任务：

```bash
CUDA_VISIBLE_DEVICES=2 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/inference/llamafactory_m3cot_original_4b.yaml
```

```bash
CUDA_VISIBLE_DEVICES=3 /data/lzg/llm-practise/envs/llamafactory/bin/python -m llamafactory.cli train /data/lzg/llm-practise/configs/visualmath/inference/llamafactory_m3cot_sft_full_v1_4b.yaml
```

虽然 CLI 子命令叫 `train`，两份配置均明确 `do_train: false`、`do_predict: true`。
结果分别存于：

- `results/visualmath/baseline/m3cot/llamafactory_original_4b_out4096_b4_test/`
- `results/visualmath/sft/m3cot/llamafactory_full_v1_out4096_b4_test/`

各目录最终保存 `generated_predictions.jsonl`（prompt/predict/label）和
`predict_results.json`。默认 ROUGE/BLEU 不是最终选项准确率，还需使用一致的
`FINAL_ANSWER` 提取和选项匹配规则后处理。默认文件没有逐题生成 Token 数或 EOS，
不能仅据文本缺少答案就精确断定截断。
这是一组新的 LlamaFactory 前后对照，不与旧脚本成绩直接混算。重复独立实验应换
输出目录，避免覆盖预测文件；框架的预测路径不保证拒绝覆盖同名结果。

## 已完成的 CPU 验收

241 张图片、全部 ID/标签、manifest 哈希、网页预览、LlamaFactory 真实的生成
预处理均通过；预处理没有 train_dataset，参考回答与生成输入分离。
当前设置下输入最长 776 Token、参考标签最长 1195，单题输入与参考合计最长 1941。
检查没有加载模型权重、启动生成或训练；两个并行 GPU 任务由用户自行启动。
记录：`manifests/llamafactory-m3cot-test-registration-check.json`；
日志：`outputs/logs/visualmath/llamafactory/m3cot-test-registration-check.log`。

重建入口：`envs/vlm-train/bin/python -m src.visualmath.data.convert_eval`。
目录存在时拒绝覆盖；原 SFT 转换器仍只处理 train/validation。
