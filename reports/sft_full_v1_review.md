# 本轮全量 SFT 专项复核（2026-10-28）

结论：训练和 Loss Mask 工作正常，当前固定协议下准确率提升 9.96 个百分点；但注册并非完全无损。原始 context 在 3 条训练题和 4 条测试题中非空，却未加入注册输入。该遗漏属于本项目转换逻辑，不是 LlamaFactory 的限制。旧数据、权重、预测和成绩保持不变，本次只复核，不启动训练。

## 1. 训练过程、参数和日志在哪里

本轮目录：`models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/`。

| 文件 | 内容 |
| --- | --- |
| [training_args.yaml](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/training_args.yaml) | 实际显式训练参数 |
| [training_args.bin](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/training_args.bin) | 包含默认值的 TrainingArguments；读取时不能假设字段涵盖框架所有模型行为 |
| [llamaboard_config.yaml](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/llamaboard_config.yaml) | 网页勾选项，包括 train_on_prompt=false |
| [trainer_log.jsonl](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/trainer_log.jsonl) | 每步 Loss、学习率、进度和每轮 eval_loss |
| [trainer_state.json](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/trainer_state.json) | 153 次更新、3 轮及完整 log_history |
| [webui_subprocess.log](../models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/webui_subprocess.log) | 模型加载、模板、可训练参数和训练/验证完整终端日志 |
| running_log.txt | 框架日志文本 |
| training_loss.png / training_eval_loss.png | 原始训练与验证曲线 |
| train_results.json / eval_results.json | 最终统计 |
| adapter_config.json / adapter_model.safetensors | 最终 LoRA 配置和约 66 MB 权重 |
| checkpoint-100/ / checkpoint-153/ | 已保存的中间/末尾检查点 |

复核重绘的 [Loss 图](../results/visualmath/sft/m3cot/full_v1_review/loss_review.png) 同时展示逐步、平滑和逐轮趋势。

## 2. 原始数据与注册数据：全量检查，不只抽样

对原始 Parquet 回读、原始文件/派生文件 SHA256、每条原始行号、ID、rationale、选项顺序、最终答案、图片字节及实际模板进行核对。证据保存在 [audit.json](../results/visualmath/sft/m3cot/full_v1_review/audit.json)。

| Split | 原始数学题数/注册数 | 原始推理逐字保留 | 图片字节一致 | 非空 context 被遗漏 |
| --- | --- | --- | --- | --- |
| train | 812/812 | 812 | 812 | 3 |
| validation | 112/112 | 112 | 112 | 0 |
| test | 241/241 | 241 | 241 | 4 |

### 有意进行的转换

- 按 domain=mathematics 筛选，其他科学/常识领域不纳入本次数学实验；没有再次随机划分 train/validation/test。
- 样本按带 m3cot: 前缀的 ID 排序，保留 original_id、源文件和原始行号。
- 原始图片 bytes 原样提取为哈希命名文件，改为绝对路径引用，没有在注册时重新编码或缩放图片。实际模型预处理另按像素预算缩放并生成视觉 Token。
- 原始 question 和 choices 写入 user 文本，选项顺序不变；加共用解题说明、外层选项映射说明和 A./B./C. 标记。新增 FINAL_ANSWER 要求改变了输出协议，成绩包含格式遵从，不能称为官方 M3CoT 分数。
- assistant = 原始 rationale + 两个换行 + FINAL_ANSWER: 原始 answer。本次使用 CoT 目录，旧仅答案目录没有参与这轮训练。
- 原始 validation 文件内 split 字符串为 dev，注册后规范为 validation；是命名映射，不是重新分配样本。

### 实际遗漏及影响

1. context 未传入。训练遗漏 mathematics-1766、1931、1932；测试遗漏 mathematics-1699、1831、1894、1949；验证集无非空 context。
2. SFT JSON 未独立复制 category、image_id、domain、topic 等元数据，answer/choices 主要被序列化到回答/提示中；test JSON 额外保留了 answer/domain/topic。原始 Parquet 未改，可通过 original_file 和 row_index 回溯，但不能宣称派生 JSON 保留了所有字段。
3. 标签结论一致和图片哈希一致，不等于所有数学步骤正确，也不排除语义/近似重复。

最明确的例子是 test mathematics-1894。question 只有 Which bank is the better choice for Winston?；原始 context 还规定不设 direct deposit、每月 3 次银行 ATM、使用 paper statements。图片只给收费表，缺少这些个人条件。人工查看原图确认这不是无关元数据。
官方 M3CoT 的 [M3IT 转换代码](https://github.com/LightChen233/M3CoT/blob/main/utils/data.py#L151) 会把非空 context 放在 Context 区段，再拼 question 和 choices；另一导出形式也将 context 保留为 hint。本项目遗漏这一步应在新版本修复。

本轮原始/SFT 评测都采用同样缺 context 的 v1 输入，因此 39.42%→49.38% 仍是该固定协议下的实测对照；它不是完整复现原始任务。应保留 v1，另建数据/协议 v2 修复，不覆盖旧结果。没有重新训练或重评前，不能估计恢复 context 后的分数。

### 5 个具体样本对照

[打开含原图和原始/注册完整 JSON 的对照页面](../results/visualmath/sft/m3cot/full_v1_review/samples.html)，或查看 [samples.json](../results/visualmath/sft/m3cot/full_v1_review/samples.json)。这是有目的抽样，覆盖代数、几何、非空背景、原始 dev 与 test；比例判断依赖上面的全量核验。

| 原始 ID / Split | 原始关键内容 | 注册后的变化 |
| --- | --- | --- |
| mathematics-0 / train | answer=C；rationale 得到 a=-3、b=3、和为 0；外层 C=True 对应图片 B | 原始选项与完整过程保留，末尾追加 FINAL_ANSWER: C |
| mathematics-917 / train | answer=C；过程给出 ∠AOD=∠BOD=60°，题目判断图片 D 是否正确 | 图片、原题、三选项、完整过程保留，末尾 FINAL_ANSWER: C |
| mathematics-1766 / train | 三个披萨/沙拉概率选项，answer=C；context 描述生日聚会和两种偏好调查 | context 遗漏；表格图片、选项以及 7/17 与 6/25 的完整参考过程保留，末尾 FINAL_ANSWER: C |
| mathematics-897 / raw dev | answer=B；参考过程通过全等关系计算正弦为 1/2 | dev 名称规范为 validation，样本未重分；完整过程保留，末尾 FINAL_ANSWER: B |
| mathematics-1894 / test | answer=B；context 包含工资直存、取款次数、纸质账单条件 | context 遗漏，输入信息不完整；选项、图片和标准参考过程仍保留，末尾 FINAL_ANSWER: B |

注意外层字母/图片字母/数值是不同层次；这里仅核验保留关系，不把参考过程的数学正确性全部认证。

## 3. 实际训练参数与 LoRA

| 参数 | 本轮实际值 |
| --- | --- |
| 模型/框架 | Qwen3-VL-4B-Instruct / LlamaFactory 0.9.6.dev0、Transformers 4.57.6、PEFT 0.18.1 |
| 训练/验证 | 原始数学 train 812 / validation 112，单卡 |
| Epoch / optimizer step | 3 / 153 |
| Micro batch / 梯度累积 | 2 / 8，名义有效 Batch 16；每轮末批不足 16 |
| 学习率 / scheduler | 5e-5 / cosine |
| Warmup | 0 steps，ratio=0 |
| 优化器 | AdamW，beta1=0.9、beta2=0.999、epsilon=1e-8、weight_decay=0 |
| 梯度裁剪 | max_grad_norm=1.0 |
| 精度/注意力 | BF16、SDPA，无量化 |
| 模板 | qwen3_vl，enable_thinking=true |
| cutoff_len / 图像面积上限、下限 | 4096 / 589824、1024 |
| Packing / seed | false / 42 |
| LoRA rank / alpha / dropout | 8 / 16 / 0；缩放 alpha/r=2 |
| LoRA 层 | q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj |
| 训练参数范围 | 36 个语言层的 252 个线性模块；共 16,515,072 个 FP32 适配器参数；基础权重、视觉编码器、多模态投影层冻结 |
| Loss / label smoothing | Causal LM masked cross entropy / 0 |
| 验证/保存 | 每轮验证，save_steps=100，load_best_model_at_end=false |

实际运行日志明确启用了 Gradient checkpointing。TrainingArguments.bin 的同名字段为 false，但 LlamaFactory 在模型层按 disable_gradient_checkpointing 的默认值独立启用；因此只读这个序列化字段会误判实际行为。
未自动加载最佳模型，最终使用第 3 轮末尾权重；恰好本轮最低验证 Loss 也在最后一轮。

## 4. Loss、Mask 是否正常

| Epoch | 本轮训练 Step Loss 均值 | 轮末验证 Loss |
| --- | --- | --- |
| 1 | 0.8031 | 0.5558 |
| 2 | 0.5096 | 0.4898 |
| 3 | 0.4782 | 0.4858 |

训练均值是在一轮内模型不断更新时统计，验证是轮末固定权重的 Teacher Forcing，不能把两者当作同一时刻、完全同权重的度量。全程平均 train_loss=0.5970 不等于最终 Loss。
153 次记录的 Loss 与梯度范数均有限；梯度范数约 0.222～1.321，日志为裁剪前范数，因此超过 1 不代表裁剪失效。训练先下降后进入平台，验证未出现持续反弹；第 2→3 轮只改善约 0.00393。未看到明显优化发散或验证 Loss 意义上的过拟合，但不能凭此证明所有题已学会或跨来源泛化变强。

### 按实际训练参数重新检查 Mask

```text
input_ids: [图片、问题、选项、用户模板][助手模板前缀、参考推理、FINAL_ANSWER、结束标记]
labels:    [-100 ...................][对应标准 Token ID ........................]
```

训练 812 条、验证 112 条全部确认：Prompt/图像 Token 对应标签为 -100；助手完整参考过程和最终答案参与 Loss；有效标签等于同位置标准 input_ids；真实 LlamaFactory Collator 的两条不同长度样本 Padding 标签均为 -100。

本轮 qwen3_vl 会在参考回答前加入空的 <think>\n\n</think>\n\n，812+112 条均如此。这由框架模板处理添加，不在原始 rationale 或注册 assistant 正文中。它会参与监督，但不表示加载了 Thinking 权重。Instruct 的下一轮规范实验应采用匹配的 qwen3_vl_nothink，并将模板改变作为新实验记录。

| 实际配置复核 | Train | Validation |
| --- | --- | --- |
| 最大总序列长度 | 3327 | 1545 |
| 最大监督 Token 数 | 2577 | 805 |

总长度均小于 4096，且完整参考回答逐条保留，本轮没有训练目标被长度上限截掉。早期 3276 的验收值来自另一组图像/模板参数，本次实际参数复核应使用 3327。检查只在 CPU 重建数据与 Collator，不重新加载模型、执行反向或重新验收 MRoPE。

Loss Mask 正确不能弥补 context 遗漏。Prompt 不计直接预测 Loss，也不等于模型不读取 Prompt/图片；回答损失仍通过上下文依赖训练语言侧 LoRA。

## 5. 别人怎么做；9.96 个百分点是否正常

资料查询日期：2026-10-28，只采用论文、作者仓库或官方文档。不同模型、数据域、训练规模、生成预算和判分方式不能硬比。

- [M3CoT 原论文及微调附录](https://arxiv.org/html/2405.16473v1#S5.SS4.SSS3) 在旧一代 VLLM 上使用 LoRA，学习率搜索 1e-6～8e-5、Batch 候选 2/4/8，以开发集表现选模型，再做测试。它支持“在该任务训练可获得提升”这一方向，不能据其全领域总分定义本项目数学子集的正常分数区间。旧文的 512 序列长度不应照搬到当前 VLM。
- [PRISM 作者实现](https://github.com/XIAO4579/PRISM#6-reproduction-hyperparameters) 以 Qwen3-VL Instruct、LlamaFactory、ShareGPT 多模态示范做 SFT，公开 AdamW/cosine、1e-5、1 epoch、warmup 0.1。其数据规模约 113K 加 1.26M，硬件为 8×H100；可借鉴流程，不能据此要求我们的 812 条 LoRA 也用相同参数。
- [VA-OPD 作者对照](https://github.com/handsome-rich/VA-OPD#-results) 的 Qwen3-VL-2B CoT-SFT：MathVista 63.9→64.4，MathVerse 19.6→23.9，数学平均 40.1→42.7；它是 Geometry3K 训练、温度 1.0 的 avg@8，而本项目是 4B、M3CoT 数学 test、贪婪单次严格格式判分。这说明 SFT 收益因任务而异，不能拿增幅直接排名。

本次检索没有找到与本项目完全相同的模型、812/241 划分、LoRA 参数和输出协议的公开复现。因此结论是“提升方向合理，单次配对结果有证据”，不是“文献证明 10 点属于正常区间”。

本轮 95→119 题，净多 24 题，即 +9.96 个百分点；相对准确率提升约 25.3%。51 题错转对，27 题对转错。原先已有合法选项但选错的题中，37 题变对；原先无合法答案的题中，14 题变对。因此收益不只来自解析率，但仍不能把全部增益称为数学能力变化。
探索性按题配对 Bootstrap 95% 区间为 2.90～17.01 个百分点；McNemar 精确双侧 p=0.00877。这只反映这批题目的配对抽样差异，不覆盖训练随机种子差异、预训练污染、近似重复或 context 缺失的系统偏差。

目前应把它作为 v1 输入协议下的域内适配结果。不是官方 M3CoT 分数，也没有充分证明跨数据集泛化；Loss 正常同样不能替代自由生成评测。

## 6. 下一步怎么改；还值得做实验吗

值得继续做少量有控制的 SFT 实验，先修数据/模板/记录，再调容量。无需立刻换大模型、扫大量参数或急着切 RL。

| 优先级 | 改进 | 怎么验证 |
| --- | --- | --- |
| P0 | 另建 v2：保留 context，恢复 category/topic/image_id/choices/answer/raw_split 等元数据；不覆盖 v1 | 逐字段回读，原始/SFT 使用同一完整输入协议；核验训练数据来源和过程质量 |
| P0 | Instruct 使用 qwen3_vl_nothink，参考推理继续放 assistant 正文 | 检查真实模板、目标和 -100 边界；修改模板作为新实验，不把变化归因于单个 LoRA 参数 |
| P0 | 生成记录真实长度、EOS、是否触顶、运行参数及输入 ID | 当前 LlamaFactory 默认预测没有这些字段，故不能精确声称“43 题是截断”；先在验证集验证新记录 |
| P1 | 保存与验证都按 epoch；需要时 load_best_model_at_end=true | 匹配 save/eval 策略；另测验证集生成准确率，不只选最低 CE |
| P1 | 学习率 | 固定数据、模板和 r=8，比较现有 5e-5 与 2e-5；若有预算再试 1e-4，观察验证 Loss 和生成表现 |
| P1 | LoRA 容量 | 固定其他条件，比较 r=8/alpha=16 与 r=16/alpha=32，保持 alpha/r=2；不要把 r 和缩放同时随意改变 |
| P2 | Warmup、Dropout、正则 | 分别尝试 0 与约 3% warmup、0 与 0.05 dropout；当前无明显发散/过拟合，不是必须加入 |
| P2 | 图像分辨率、训练模块 | 根据训练/验证人工读图错误决定是否提高像素预算；先保持视觉编码器冻结，之后才单独研究 projector/视觉 LoRA |
| P2 | 监督目标和 Loss 诊断 | 同一训练集比较答案监督/过程监督；单独统计推理段与最终答案段 Loss，避免长过程掩盖最终选项学习 |

最小下一轮：A=修正后的新基线；B=只把 A 的 rank/alpha 改为 16/32；C=只把 A 的学习率改为 2e-5。A 中的数据/模板修正是流程规范化，不作为单因素算法消融。先用原始 validation 112 条筛选，再为最终候选重复不同 seed，并在固定方案后做一次完整 test。不要针对已看的 241 道题反复调参数。
第 2→3 轮验证 Loss 改善很小，暂不建议直接把 Epoch 拉到 12。先看验证生成是否仍有收益；学习项目已经有一轮有效结果，后续做 2～3 个可解释对照比盲目扫参更有价值。
[TRL 官方 VLM 说明](https://huggingface.co/docs/trl/sft_trainer#training-vision-language-models) 特别提醒截断可能移除图像 Token，只有验证整份数据不受影响才使用长度上限；本轮已做该项检查，不必为此把训练长度盲目加到 8192。
[Qwen 官方生成建议](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct#generation-hyperparameters) 对 VL 推荐采样而非贪婪；可在验证集单独研究解码方案，但两模型必须同设置，且模型卡的 presence_penalty 不能不经接口检查直接塞进当前 Transformers。

本次只产生复核证据、样本对照和说明，未改旧数据、转换器、训练配置、适配器或预测，也没有启动新训练。复核脚本位于实验结果目录的 review.py，日志为 audit.log。
