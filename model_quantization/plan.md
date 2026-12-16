
我非常赞同你的想法，而且我认为**模型量化是你这个 Qwen3-VL 后训练项目非常合适的下一阶段**。

不过，我建议你把实验目标稍微升级一下：

不要只做：

> BF16、FP16、INT8、INT4 分别运行一次，比较准确率。

而是做一个完整的：

**模型量化 → 模型压缩 → 精度损失评估 → 推理性能评估 → 最优压缩方案选择。**

这样你不仅能学会量化技术，还能回答实际工程中很重要的问题：

- 模型从 BF16 压缩到 INT8、INT4，究竟损失多少能力？
- AWQ 和 GPTQ 有什么区别？哪个更适合自己的模型？
- 量化后模型文件缩小多少？显存减少多少？
- 量化后推理速度一定更快吗？
- 多模态模型量化会不会影响视觉理解能力？
- 能不能在基本不损失准确率的情况下，把4B模型部署得更轻量？

结合你目前的实验基础，我建议把它作为一个独立的学习项目：

**Qwen3-VL-4B GRPO 模型量化与推理压缩实验。**

下面我先讲清楚针对你的模型，量化究竟应该怎么做，再给你一套可执行的实验方案。

# **一、首先，明确你要量化的究竟是什么**

这是最重要的一点。

你目前的模型并不是一个经过全参数微调的 Qwen3-VL-4B。

你的训练方式是 LoRA。

根据你提供的训练记录：

| 模型组件             | 当前状态             |
| -------------------- | -------------------- |
| Vision Encoder       | 原始 BF16 基座，冻结 |
| Multimodal Projector | 原始 BF16 基座，冻结 |
| Language Transformer | 原始 BF16 基座，冻结 |
| Embedding            | 原始基座，冻结       |
| LM Head              | 原始基座，冻结       |
| GRPO B LoRA          | 训练更新             |
| LoRA Rank            | 16                   |
| LoRA Alpha           | 32                   |
| LoRA 参数量          | 33,030,144           |
| LoRA 文件大小        | 126.1 MiB            |

这意味着，你真正需要部署的模型是：

\\[ W\_{\text{effective}}=W_0+\Delta W\_{\text{LoRA}} \\]

其中：

- \\(W_0\\)：Qwen3-VL-4B 原始模型权重。
- \\(\Delta W\_{\text{LoRA}}\\)：GRPO B 训练得到的权重增量。

## **1.1 量化时应该量化哪个部分？**

我建议你先采用：

**LoRA Merge → BF16 完整模型 → PTQ 后训练量化。**

具体流程：

**Qwen3-VL-4B-Instruct**

原始 BF16 基座，约4B参数

**GRPO B LoRA**

33M 可训练参数，126.1 MiB

PEFT merge_and_unload

**Merged Qwen3-VL-4B**

BF16 完整模型

已经包含 GRPO B 的训练成果

**Post-Training Quantization（PTQ）**

**INT8**

8-bit 量化

**INT4**

4-bit 量化

为什么建议先 Merge？

因为 LoRA 的权重增量是加在基座权重上的。如果先量化基座，再单独加 LoRA，得到的是：

\\[ Q(W_0)+\Delta W\_{\text{LoRA}} \\]

而先合并再量化得到：

\\[ Q(W_0+\Delta W\_{\text{LoRA}}) \\]

两者一般不相等。

对于你当前的研究目标，我更推荐第二种，这样量化的就是最终训练完成的模型。

注意：你的 `final_adapter` 是从 SFT B 继续训练得到的。如果它已经保存了继承后的完整策略 LoRA，就只加载这一份，不要重复叠加 SFT B adapter。先检查 `adapter_config.json` 和训练记录，确认对应的基座模型版本。

## **1.2 为什么不直接量化 LoRA？**

因为你的 LoRA 只有126.1 MiB，而完整基座模型有约4B参数。

假设只把 LoRA 从 FP16 转成 INT4，节省的空间非常有限。

真正值得压缩的是基座模型权重，以及后续可以单独研究的 KV Cache。

# **二、你需要学习哪些量化技术？**

我建议不要一开始就接触十几种方法。先掌握下面几个核心概念。

## **2.1 先区分数据类型与量化**

你之前学习过 FP32、FP16、BF16，现在可以把它们放在一起理解。

| 类型 | 每个参数理论存储 | 是否属于低比特量化 |
| ---- | ---------------- | ------------------ |
| FP32 | 4 Bytes          | 否                 |
| FP16 | 2 Bytes          | 否                 |
| BF16 | 2 Bytes          | 否                 |
| INT8 | 1 Byte           | 是                 |
| INT4 | 0.5 Byte         | 是                 |
| FP8  | 1 Byte           | 是                 |

特别注意：

**FP16 和 BF16 都是16位浮点数，它们的模型权重存储大小基本相同。**

两者主要区别在于指数位和尾数位的分配：

- FP16：精度相对更高，但动态范围较小。
- BF16：精度相对较低，但动态范围更大。

所以你的实验可以保留 FP16 作为数值精度对照，但它不是真正意义上的模型压缩。

## **2.2 理解 W4A16、W8A8**

这是量化领域非常重要的概念。

例如：

**W4A16**

**W4**

# **4 bit**

权重

**A16**

# **16 bit**

激活值

权重以4位存储，计算时使用16位激活值。

**W8A8**

**W8**

# **8 bit**

权重

**A8**

# **8 bit**

激活值

权重和激活值都采用8位量化。

因此，INT4 不意味着模型运行时所有计算都用4位完成。

W4A16 仍然可以使用 BF16/FP16 激活值进行计算。

这也是为什么它在保持一定精度的同时，能够明显压缩模型权重。

## **2.3 重点学习 AWQ 和 GPTQ**

这两个是我最推荐你实际动手的量化方法。

[Efficient AI Lecture 13: LLM Deployment Techniques – ∇ ickma.dev](https://images.openai.com/static-rsc-4/zleY-Hb311mjCPsa64fEWsOLUz7lPOdW8dIc1W3ger_0XtTBbwUPggagk5X8ndr8Fn3tHd8Y-xRUqHIZy4kVrAn0AFESBg4p1IqWhKc_jsHuIurWcSJeR2aCPsdcrtxZWdAMy6xrzog3vcws-MwZk_6Lk_9jUpfu_BKjX0YM7TA?purpose=inline)

**① AWQ**

激活感知权重量化。

核心思想：不同权重对模型输出的重要程度不同，利用校准数据观察激活分布，对重要权重进行更合理的缩放和保护。

优点：

- 适合低比特权重量化；
- 工程生态成熟；
- 适合学习 W4A16。

**② GPTQ**

基于近似二阶信息的量化方法。

核心思想：量化某些权重产生误差后，利用其他权重进行补偿，尽可能降低整体输出误差。

优点：

- 可以进行4-bit、8-bit量化；
- 有校准数据支持；
- 适合与 AWQ 做同精度对照。

你可以把两者简单理解为：

- AWQ：识别重要权重，保护重要权重。
- GPTQ：量化过程中尽可能补偿产生的误差。

它们都是 PTQ（Post-Training Quantization），不需要重新进行 SFT 或 GRPO。

# **三、结合你的两张 A6000，应该优先尝试哪些精度？**

这部分我专门查了 vLLM 0.11.0 的官方量化支持文档。

你的 RTX A6000 是 Ampere 架构，Compute Capability 8.6。它支持的量化方式并不少。

| 方案            | 你的硬件           | 推荐程度 | 主要目的         |
| --------------- | ------------------ | -------- | ---------------- |
| BF16            | 支持               | 必须     | 原始基线         |
| FP16            | 支持               | 可选     | 浮点精度对照     |
| INT8 W8A8       | 支持               | 推荐     | 8-bit 量化       |
| AWQ INT4 W4A16  | 支持               | 强烈推荐 | 低比特权重量化   |
| GPTQ INT4 W4A16 | 支持               | 强烈推荐 | 对比不同量化算法 |
| FP8 W8A8        | 不支持原生加速路径 | 不优先   | 硬件不匹配       |
| FP8 KV Cache    | CUDA 11.8+ 支持    | 后续实验 | 压缩 KV Cache    |

这里的支持情况以 vLLM 0.11.0 官方兼容矩阵为依据。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

vLLM+2

我建议你第一轮就做下面四个版本：

**G0：BF16**

基准

原始 GRPO B 合并模型，不做量化。

**G1：INT8 W8A8**

使用 LLM Compressor 做 INT8 量化，作为8-bit实验。

**G2：AWQ INT4**

重点

AWQ + W4A16，主要量化语言模型部分。

**G3：GPTQ INT4**

重点

GPTQ + W4A16，与 AWQ 做同精度对照。

FP16 可以作为额外控制组，但它不是必要的压缩实验。

## **四、一个非常重要的多模态问题：不要一开始就把视觉编码器也量化**

你的模型是 Qwen3-VL，而不是纯文本 LLM。

它有两个主要部分：

```
             输入图片
                |
                v
          Vision Encoder
                |
          Multimodal Projector
                |
                v
          Language Model
                |
                v
              输出
```

如果你把所有模块都量化，可能出现：

- 视觉特征发生偏移；
- 图文融合质量下降；
- 几何图像中的细节识别能力下降；
- 最终数学推理准确率下降。

而你之前的 GRPO B 特别强调视觉事实奖励，因此我认为第一轮实验应该采用：

**只量化 Language Transformer，保留 Vision Encoder 和 Multimodal Projector 的 BF16。**

这还有一个非常好的参考依据。

我查到了 vLLM 项目旗下 LLM Compressor 的官方 Qwen3-VL 量化示例：

[Qwen3-VL AWQ 量化官方示例](https://github.com/vllm-project/llm-compressor/blob/main/examples/multimodal_vision/qwen3_vl_example.py?utm_source=chatgpt.com)

它使用：

```
AWQModifier(duo_scaling=False)QuantizationModifier(    scheme="W4A16",    ignore=[        "re:.*lm_head",        "re:.*visual.*"    ],)
```

并通过：

```
sequential_targets=["Qwen3VLTextDecoderLayer"]
```

对 Qwen3-VL 的文本解码层进行逐层量化。

示例采用512张 Flickr30k 图片作为校准数据。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1

注意：这个官方示例使用的是 Qwen3-VL-8B-Instruct，并不代表已经验证了你的4B模型和全部依赖组合，但它提供了非常接近你目标的实现路线。

你可以先沿着这个方案做。

后面再增加一个实验：

**Vision Encoder 量化对照。**

也就是：

| 实验 | Vision Encoder | Language Model |
| ---- | -------------- | -------------- |
| A    | BF16           | BF16           |
| B    | BF16           | INT4           |
| C    | INT4           | BF16           |
| D    | INT4           | INT4           |

这样可以研究究竟哪个模块对量化更敏感。

不过 C、D 属于第二阶段，不建议第一轮就做。

# **五、量化需要校准数据吗？你的数据集从哪里来？**

这是另一个重要知识点。

很多人以为量化就是：

```
model.to(torch.int8)
```

实际上，AWQ、GPTQ 等方法通常需要 Calibration Dataset（校准数据集）。

## **5.1 什么是校准？**

假设某一层的权重为：

\\[ W= \begin{bmatrix} 0.123 & 0.532\\\ 0.812 & 0.231 \end{bmatrix} \\]

如果直接将这些权重压缩成 INT4，就会产生量化误差。

但是，不同权重对模型输出的影响不同。

校准的目的就是通过一批具有代表性的输入，观察模型内部激活分布，从而更合理地确定量化参数。

它不需要重新训练模型，也不需要像 SFT 一样提供标准答案。

## **5.2 你的校准数据怎么准备？**

我建议直接使用 M3CoT Train。

你目前有：

- Train：812题；
- Validation：112题；
- Test：241题。

从 Train 中抽取128～256题作为第一轮校准数据。

我建议覆盖：

| 题型         | 校准内容             |
| ------------ | -------------------- |
| 图中文字读取 | 文字、数字、角度     |
| 数学计算     | 数学表达式、公式     |
| 几何图像     | 线段、角度、位置关系 |
| 图像计数     | 图中元素数量         |
| 综合推理     | 多条件图文推理       |

注意几个要求：

1. 必须保留真实图片。
2. 使用原来的 Qwen3-VL Processor。
3. 使用 `qwen3_vl_nothink` 模板。
4. 保留真实问题和选项。
5. 图片分辨率尽量覆盖实际部署分布。

不要只拿纯文本数据校准一个多模态模型。

另外，校准数据只从 Train 中取，不要使用 Validation 和 Test。

LLM Compressor 官方建议多数校准任务可以从128～256条开始，再根据量化后的质量决定是否增加。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

LLM Compressor Docs+1

# **六、如何评价量化效果？不能只看准确率**

这是我认为你最应该认真设计的部分。

你的初步想法是：

> 同一个测试集，分别运行不同精度的模型，看准确率变化。

这个思路正确，但还不够。

我建议分为三个维度。

## **6.1 维度一：模型能力变化**

使用同样的112题 Validation，比较：

| 指标                 | 作用               |
| -------------------- | ------------------ |
| Overall Accuracy     | 外层选择题准确率   |
| Math Answer Accuracy | 数学实际结果正确率 |
| Visual Fact Accuracy | 视觉事实识别正确率 |
| Format Valid Rate    | 最终答案格式正确率 |
| Repetition Rate      | 重复输出比例       |
| Truncation Rate      | 输出截断比例       |

尤其要关注：

**量化是否让模型的视觉理解能力下降？**

建议把题目进一步分组：

- 图中文字读取；
- 几何关系识别；
- 数字读取；
- 数学计算；
- 综合推理。

这样可能发现一个现象：

INT4 模型总体准确率只下降1%，但是几何图像题下降了5%。

这比只看总准确率有价值得多。

另外，建议保留逐题结果：

| Question ID | BF16 | AWQ INT4 | GPTQ INT4 |
| ----------- | ---- | -------- | --------- |
| Q001        | 正确 | 正确     | 正确      |
| Q002        | 正确 | 错误     | 正确      |
| Q003        | 错误 | 错误     | 错误      |
| Q004        | 正确 | 正确     | 错误      |

这样可以统计：

- 量化后从正确变错误的题目；
- 量化后从错误变正确的题目；
- 不同算法之间的预测差异。

可以进一步使用 Bootstrap 置信区间和 McNemar 检验，分析配对预测差异。

## **6.2 维度二：模型压缩效果**

这一部分是量化最直观的收益。

| 指标               | 测量内容               |
| ------------------ | ---------------------- |
| Model Disk Size    | 模型磁盘占用           |
| Weight Memory      | 权重显存占用           |
| Peak GPU Memory    | 推理峰值显存           |
| Model Loading Time | 模型加载时间           |
| KV Cache Capacity  | 可用于 KV Cache 的空间 |

这里要区分：

**模型文件大小 ≠ GPU 显存占用。**

模型文件还包含量化 Scale、Zero Point、配置文件等；GPU 运行时还需要激活值、KV Cache、临时工作空间。

因此不能仅凭模型文件缩小了4倍，就说 GPU 显存也缩小了4倍。

## **6.3 维度三：推理性能变化**

这一部分可以直接沿用你之前的 vLLM Benchmark 项目。

建议记录：

| 指标            | 说明                          |
| --------------- | ----------------------------- |
| TTFT            | 首 Token 延迟                 |
| TPOT            | 每个输出 Token 的平均生成时间 |
| Output Token/s  | 输出 Token 吞吐               |
| Request/s       | 每秒完成请求数                |
| P50/P95         | 延迟分布                      |
| GPU Utilization | GPU 利用率                    |

分别测试：

- 并发1；
- 并发4；
- 并发8。

每组至少运行3次，使用中位数汇总。

特别提醒：**INT4 不一定比 BF16 推理更快。**

量化可以减少权重读取量，但还会引入反量化等额外开销。

对于你这个4B模型，单张48GB显存已经足够容纳 BF16 模型。因此 INT4 的主要价值可能是节省显存、增加并发容量，而不是单请求延迟一定下降。

# **七、我给你设计一套完整实验计划**

建议分成三个阶段，不要一次性做太多。

# **Qwen3-VL 模型量化实验 v1**

推荐方案

**实验目标**

在尽可能保持 GRPO B 原有多模态数学推理能力的前提下，探索不同量化方法对模型大小、推理显存、吞吐量和延迟的影响。

**阶段一：基础精度实验**

1. 建立 GRPO B 合并后的 BF16 基线。
2. 生成 FP16 对照版本。
3. 记录模型文件大小和基础推理结果。
4. 检查 Merge 前后模型输出一致性。

交付：merged_model_baseline.md

**阶段二：PTQ 量化实验**

1. 准备128～256条多模态校准数据。
2. 使用 LLM Compressor 实现 AWQ W4A16。
3. 使用 GPTQ 实现 W4A16。
4. 视兼容性增加 INT8 W8A8。
5. 检查量化模型能否被 Transformers 和 vLLM 正常加载。

交付：quantization_models/、quantization_config.md

**阶段三：效果与性能评估**

1. 112题 Validation 正确率对照。
2. 241题 Test 最终对照。
3. 统计模型大小和显存占用。
4. 测试并发1、4、8的推理性能。
5. 分析不同题型的量化损失。
6. 确定最合适的量化方案。

交付：quantization_benchmark.md、结果图表、逐题对照结果。

## **具体实验矩阵**

| 实验编号 | 精度/方法    | 量化对象 | 优先级   |
| -------- | ------------ | -------- | -------- |
| Q0       | BF16         | 全模型   | 必须     |
| Q1       | FP16         | 全模型   | 可选     |
| Q2       | INT8 W8A8    | 语言部分 | 第二优先 |
| Q3       | AWQ W4A16    | 语言部分 | 第一优先 |
| Q4       | GPTQ W4A16   | 语言部分 | 第一优先 |
| Q5       | FP8 KV Cache | KV Cache | 后续     |

Q5 要单独做，因为它不是模型权重量化。

vLLM 0.11.0 的官方文档指出，FP8 KV Cache 可以将缓存容量提高到约两倍，但当前实现主要改善的是缓存容量和吞吐潜力，并不直接保证单请求延迟下降。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

vLLM

# **八、工具方面，我推荐什么？**

这里有一个需要特别注意的变化：

以前很多教程使用 AutoAWQ、AutoGPTQ。

但目前这两个项目都已经停止维护或归档。

vLLM 官方已经推荐使用 LLM Compressor 进行量化工作。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2

[Compress Your Model - LLM Compressor Docs](https://images.openai.com/static-rsc-4/6UJ7WPRMcnTqriwuG6Wci3Y7QL6DFQCD4lPM5-m2nFePPdpK_etbzOkNRh6FUYHwvIYc-SAsBoJr7c4ZGxilsDCdFqzLOBsIVy1U9K9iRQzugjYTm4nhvONF1LVqOh0tM6KHczThXAZMN3gUvB6SUDHXXnX3Kd_ollBPNNRL7zw?purpose=inline)

**LLM Compressor**

首选

主要功能：

- AWQ
- GPTQ
- INT4 / INT8
- FP8
- KV Cache Quantization
- 模型压缩与部署

[GitHub 项目](https://github.com/vllm-project/llm-compressor?utm_source=chatgpt.com)[官方文档](https://docs.vllm.ai/projects/llm-compressor/en/latest/?utm_source=chatgpt.com)

另外，你当前的 vLLM 0.11.0 环境建议先保留，不要直接升级。

我建议：

```
llm-practise/
├── envs/
│   ├── vlm-infer/
│   └── llm-compressor/
│
├── models/
│   ├── merged/
│   │   └── grpo_b_bf16/
│   │
│   └── quantized/
│       ├── grpo_b_fp16/
│       ├── grpo_b_int8/
│       ├── grpo_b_awq_int4/
│       └── grpo_b_gptq_int4/
│
├── scripts/
│   └── quantization/
│       ├── merge_lora.py
│       ├── prepare_calibration.py
│       ├── quantize_awq.py
│       ├── quantize_gptq.py
│       └── evaluate_quantized.py
│
└── results/
    └── quantization/
        ├── accuracy/
        ├── performance/
        └── quantization_benchmark.md
```

量化环境与部署环境分离，避免 LLM Compressor 为了兼容 Transformers 而影响你原来的 vLLM 环境。

# **九、量化之外，还有什么模型压缩技术值得学习？**

如果你想把这一部分学得更完整，我建议了解另外三种技术。

[SLMs vs LLMs: Why Small Language Models Are Shaping the Future of AI](https://images.openai.com/static-rsc-4/YcRn-9pDSzsLJTM2Uxp98vwskoNskZLg-4oyvAJ1qT0u48mGynRrr0Sp3rtrQ2mHcUf70K1NP-dJVaCTfzitgHHXz-vjiNE533FErxCf39dmBhoHkwij-nexgAQBfnCKhNYhD846ahOnSpJJ486PDbw8l2T7ucn3s1OgpJCxW6U?purpose=inline)

**1. Knowledge Distillation（知识蒸馏）**

用大模型指导小模型学习。

你的场景可以是：

```
GRPO B 4B Teacher
       ↓
生成高质量推理数据
       ↓
Qwen3-VL-2B Student
       ↓
SFT / Distillation
```

目标：尽可能让2B模型保留4B模型的推理能力。

这是非常适合你后续学习的方向。

[Efficient AI Lecture 13: LLM Deployment Techniques – ∇ ickma.dev](https://images.openai.com/static-rsc-4/iCdl-SudHkjTvuWkNHikVu--lIbQZMTqIcnNsjCM90PAZBRX-Y_7c-0wmZVl-Bw178OLNSYxZJaFeWUm7xKO7Iy_q842JF1nMuZXlyNg8NZQYTfbjGUsJ9_rS6aMPsoS8ZF7irTtYsgbwYZGV_M1HJbqduE2R51xut6A26ZxVvE?purpose=inline)

**2. Pruning（模型剪枝）**

删除不重要的模型参数或结构。

主要分为：

- 非结构化剪枝：删除部分权重。
- 结构化剪枝：删除通道、神经元、Attention Head 或层。

注意：非结构化稀疏不一定带来真实推理加速，需要硬件和 Kernel 支持。

[\[vLLM vs TensorRT-LLM\] #8. KV Cache Quantization - The official SqueezeBits Tech blog](https://images.openai.com/static-rsc-4/O1XW5M5R0yxdVSCXf7aQwEmz0hrzQx-NdQyOocvp8xU8aNNr4EUpP8N038Wl1c83s2_1OmLMnkMTTQ_buyGU-5VslrwZlIfCfpvf0m8V0heodnPI2BSaNZ045OFPP_-Kjlgh3izEJO0Vwy_saXty0m2EzEy01V1_dcu353BaCgg?purpose=inline)

**3. KV Cache Quantization**

不是压缩模型权重，而是压缩推理过程中的缓存。

例如：

```
BF16 KV Cache
     ↓
FP8 KV Cache
     ↓
更少的缓存显存
     ↓
更多并发 / 更长上下文
```

非常适合和你之前的 vLLM 实验结合。

我的建议是：

第一轮专心做 AWQ、GPTQ、INT8。

第二轮做 KV Cache Quantization。

第三轮再做4B到2B的知识蒸馏。

这样你就同时学习到了 PTQ、缓存压缩和模型级压缩三种不同层次的技术。

# **十、最后，我想强调三个实验上的注意事项**

**1. 不要用 Test 集调量化参数。**

建议：

- Train：校准；
- Validation：比较 AWQ、GPTQ 和不同量化配置；
- Test：最终固定方案评估。

还有一个现实问题：你的241题 Test 已经在之前多轮 GRPO 实验中反复使用过。因此它可以继续作为历史可比性基准，但严格来说已经不是完全未触碰的盲测集。如果未来要形成更严谨的研究结论，最好增加一批独立测试题。

**2. 不要默认量化越低越好。**

你的最终目标不是让模型变成最小，而是找到：

\\[ \max \frac{\text{推理效率}}{\text{资源消耗}} \\]

同时满足：

\\[ Accuracy\_{\text{quantized}} \approx Accuracy\_{\text{BF16}} \\]

这里的近似程度需要提前定义可接受的精度损失。

**3. 不要把权重量化和 KV Cache 量化混为一谈。**

前者压缩模型本身，后者压缩推理过程中的缓存。

它们可以组合，但应该先分别做对照，再做组合实验。

# **我的最终建议**

如果让我帮你确定第一轮实验，我会这样安排：

## **第一轮只做这三个核心版本**

**BF16**

基线

GRPO B LoRA 合并后的原始模型。

**AWQ INT4 W4A16**

优先量化语言模型，保留视觉模块 BF16。

**GPTQ INT4 W4A16**

相同校准数据、相同量化目标，与 AWQ 做算法对照。

这三个版本已经足够形成一个很有价值的量化实验。

我希望你最后能得到一张这样的核心结果表：

| 模型      | 模型大小 | Val准确率 | GPU显存 | Token/s |
| --------- | -------- | --------- | ------- | ------- |
| BF16      | 待测     | 60.71%    | 待测    | 待测    |
| AWQ INT4  | 待测     | 待测      | 待测    | 待测    |
| GPTQ INT4 | 待测     | 待测      | 待测    | 待测    |

其中 BF16 的60.71%是你提供的 GRPO B 原有验证集结果，量化实验应重新在统一评测协议下复测，不能直接把历史数字当作新实验的测量结果。

**我认为这次实验最有价值的地方，是你可以真正理解模型从训练完成到轻量化部署的整个过程。**

而且，你的模型有一个很好的研究特点：它不是普通的文本模型，而是经过视觉事实奖励优化的多模态数学推理模型。因此，量化对视觉理解和数学推理的影响，本身就值得单独分析。

参考资料：

1. [LLM Compressor：Qwen3-VL 量化示例](https://github.com/vllm-project/llm-compressor/blob/main/examples/multimodal_vision/qwen3_vl_example.py?utm_source=chatgpt.com)
2. [vLLM 0.11.0 Quantization](https://docs.vllm.ai/en/v0.11.0/features/quantization/?utm_source=chatgpt.com)
3. [LLM Compressor 官方文档](https://docs.vllm.ai/projects/llm-compressor/en/latest/?utm_source=chatgpt.com)
4. [AWQ 论文](https://arxiv.org/abs/2306.00978?utm_source=chatgpt.com)
5. [GPTQ 论文](https://arxiv.org/abs/2210.17323?utm_source=chatgpt.com)

下一步我建议直接把这套计划整理成一份发给 Codex 的 `quantization_experiment_v1.md`，让它先检查 GRPO B 权重、LoRA 合并流程、环境兼容性和数据格式，再开始执行量化。
