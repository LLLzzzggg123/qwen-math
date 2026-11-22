# VisualMath-RL 原始数据审计

审计日期：2026-10-24。对象为 `datasets/raw/visualmath/` 中已下载的五套数据，逐行扫描全部本地 Parquet，逐张用 Pillow **实际解码像素**。原始文件保持不变；本次没有生成训练 JSON、混合数据或读取模型预测。可重跑：

```bash
envs/vlm-train/bin/python -m src.visualmath.data.audit_statistics
```

机器可读的完整计数、分位数、重复候选及少量原始 ID 示例在 [`manifests/data_audit_statistics.json`](../manifests/data_audit_statistics.json)。固定 revision 和文件 SHA256 在 [`manifests/visualmath_huggingface.json`](../manifests/visualmath_huggingface.json)。本报告的“候选”表示还需要看原题和图片，不能直接解释为同一道题。

## 1. 数量、划分与数据边界

| 数据集 | 已下载的原始 Split（行数） | 总行数 | 用途 |
| --- | --- | ---: | --- |
| M3CoT | train 7,863；validation 1,108（行内名称 `dev`）；test 2,318 | 11,289 | 仅数学域 train 可作为训练候选 |
| MMK12 | train 15,616；test 2,000 | 17,616 | train 全部为 math；test 含四学科各 500 |
| geometry3k | train 2,101；validation 300；test 601 | 3,002 | train 为候选；保留划分不能混入训练 |
| MathVista | testmini 1,000 | 1,000 | 封存评测 |
| MathVerse | testmini 3,940；testmini_text_only 788 | 4,728 | 封存评测；视觉集是 **788 道基础题 × 5 个版本** |

总计 **37,635 行**。MathVerse 另有 788 个 text-only 版本，属于同一批基础题的第六种呈现，不能把 4,728 行当成 4,728 道独立视觉题。MathVista 和 MathVerse 的答案只用于固定协议后的独立评测，不参与训练、奖励构造或调参。原始划分及候选规则见 [`configs/visualmath/data_policy.yaml`](../configs/visualmath/data_policy.yaml)。

## 2. 来源、许可与可追溯字段

| 数据集与固定 revision | 许可/来源 | 原始定位字段 |
| --- | --- | --- |
| [M3CoT](https://huggingface.co/datasets/LightChen2333/M3CoT) `48cf35001d595a6b0290c82c897a4b4563390821` | 数据卡 MIT；多领域图文推理 | `id`、`image_id`、`split`、`domain`、`topic`、`category`；还需记录 Parquet 文件名 |
| [MMK12](https://huggingface.co/datasets/FanqingM/MMK12) `372a609268ea79b5e78d90ab173e02c37b486163` | 仓库 `LICENSE` 为 Apache-2.0，但数据卡无单独 license ID；原题/图片的上游权利仍待核实 | `id`、`subject` 加原始文件所属 Split |
| [geometry3k](https://huggingface.co/datasets/hiyouga/geometry3k) `fd21e533e1e50d0662a2bf7b223e60511bd5f8b7` | MIT；由 InterGPS Geometry3K 转换 | **没有原始 ID 列**；只可用 Split＋Parquet 文件＋行序定位，后续映射时要生成稳定的派生 ID 并保留此定位 |
| [MathVista](https://huggingface.co/datasets/AI4Math/MathVista) `2b6ad69445fbb5695c9b165475e8decdbeb97747` | 新增标注 CC-BY-SA-4.0，原题图版权归原作者；数据卡明确禁止训练使用 | `pid`、`metadata.source`、`metadata.split`、`metadata.context` |
| [MathVerse](https://huggingface.co/datasets/AI4Math/MathVerse) `3bc86196678bad115a923d2851c6821dbe235939` | MIT；来源见元数据 | `sample_index`、`problem_index`、`problem_version`、`metadata.source`、所属本地文件 |

特别是 MathVista 的 `metadata.source` 记录了 **31 种**上游来源，MathVerse 视觉 testmini 记录了 **6 种**，可用于追踪上游数据；例如 MathVista 的 Geometry3K 有 62 行，MathVerse 的 Geometry3K 有 645 个视觉版本。许可说明以各数据集的 [M3CoT](https://huggingface.co/datasets/LightChen2333/M3CoT)、[MMK12](https://huggingface.co/datasets/FanqingM/MMK12)、[geometry3k](https://huggingface.co/datasets/hiyouga/geometry3k)、[MathVista](https://huggingface.co/datasets/AI4Math/MathVista)、[MathVerse](https://huggingface.co/datasets/AI4Math/MathVerse) 数据卡及本地固定 revision 为依据；MMK12 的 Apache 文件不能自动证明所收集题图都可再许可。

## 3. 内容与题型

这里把**作答形式**（选项、填空、简答）和**视觉内容**（几何、图表、表格）分开统计；二者不是互斥的一套标签。

- **M3CoT：** `domain` 为 science 7,967、commonsense 2,157、mathematics **1,165**；数学域按 train/validation/test 分别是 **812/112/241**。数学 `topic` 为 algebra 665、geometry 388、theory 112。全部 11,289 行都有 `choices`、选项字母 `answer` 和 `rationale`；答案必须通过选项索引映射回完整文本，不能当成自由形式数学数值。数学域训练行的选项字母均在选项范围内；另有两条非数学训练行的字母超出其选项数，ID 为 `reading-comprehension-78`、`reading-comprehension-81`。
- **MMK12：** train 的 15,616 行均为 `subject=math`；test 的数学、物理、化学、生物各 500 行。train 题干用启发式规则分为填空约 7,849、简答约 7,767，**这不是原数据提供的题型标签**。test 的 2,000 个答案均为选项字母，有些选项仅在图内，不能只查文本中的 `A:` 等标记。题干关键词粗估 train 至少有大量几何题，也出现图表与表格；精确视觉类型仍需人工或模型辅助标注。
- **geometry3k：** 全部为几何题。本地转换把上游选择题的**正确选项内容**写入 `answer`，未保留完整选项列表；当前记录表现为自由形式数值/公式回答，而不是可直接训练选项字母的结构。
- **MathVista：** 显式 `question_type` 为选择题 540、自由回答 460；`metadata.context` 包含 geometry diagram 216、bar chart 119、scientific figure 92、table 70 等，来源还包括 Geometry3K、GeoQA+、DVQA 等。题型和视觉场景应优先使用其元数据。
- **MathVerse：** 3,940 条视觉记录中显式选择题 2,180、自由回答 1,760；text-only 分别 436/352。`problem_index` 标识 788 道基础题；`problem_version` 的 Text Dominant、Text Lite、Vision Intensive、Vision Dominant、Vision Only 各 788 条，另有 Text Only 788 条。`metadata.source` 包含 GeoQA、Geometry3K、Functions_collected 等。

视觉类别的自动计数详见 JSON：geometry3k 的几何类别由数据源确定；MathVista/MathVerse 优先使用元数据；M3CoT/MMK12 部分依据题干关键词，可能误分或漏分，不能据此直接配比训练数据。

## 4. 图片完整性与尺寸

下表的尺寸是全部成功解码图片的宽、高各自中位数；比例是 `宽/高` 的中位数和 95 分位数。缺图率按该 Split 行数计算。损坏指 Pillow `load()` 无法解码；**能解码不代表图片一定可读**。

本地共 **36,845 张内嵌图像，全部解码成功**；790 条无图记录中，788 条是 MathVerse text-only，另外 2 条是 M3CoT train。所有图像 Split 的解码损坏率均为 0%。

| 数据集 / Split | 有图 / 行数 | 缺图 | 解码损坏 | 宽×高中位数 | 长宽比 P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M3CoT train | 7,861 / 7,863 | 2（0.025%） | 0 | 700×480 | 1.562 / 4.545 |
| M3CoT validation | 1,108 / 1,108 | 0 | 0 | 700×480 | 1.538 / 4.608 |
| M3CoT test | 2,318 / 2,318 | 0 | 0 | 748×480 | 1.543 / 4.545 |
| MMK12 train | 15,616 / 15,616 | 0 | 0 | 224×153 | 1.345 / 4.633 |
| MMK12 test | 2,000 / 2,000 | 0 | 0 | 247×137 | 1.629 / 5.291 |
| geometry3k train | 2,101 / 2,101 | 0 | 0 | 378×271 | 1.368 / 2.279 |
| geometry3k validation | 300 / 300 | 0 | 0 | 380×268 | 1.314 / 2.179 |
| geometry3k test | 601 / 601 | 0 | 0 | 379×273 | 1.342 / 2.215 |
| MathVista testmini | 1,000 / 1,000 | 0 | 0 | 448×400 | 1.333 / 2.560 |
| MathVerse testmini | 3,940 / 3,940 | 0 | 0 | 451×356 | 1.186 / 2.056 |
| MathVerse text-only | 0 / 788 | 788（设计如此） | 不适用 | 不适用 | 不适用 |

M3CoT 缺图的两条均在 train 且属于 commonsense：`physical-commonsense-1426`、`physical-commonsense-1346`，不影响数学候选。以**短边 <32 像素**标记极小图：MMK12 train 46 张、test 27 张，MathVista testmini 2 张，其余视觉 Split 为 0；MMK12 test 最小仅 **1×2 像素**。以较长边/较短边 **>5** 标记极端长宽比：M3CoT train/validation/test 分别 187/28/53，MMK12 train/test 分别 667/120，MathVista 6，MathVerse testmini 8，geometry3k 为 0。它们都可解码，但仍需检查视觉信息是否可读。逐 Split 最小、P95、最大宽高与像素数及极小图 ID 示例均在 JSON 中。

## 5. 答案形式与推理过程

答案分类先去除外层 `$...$` / `$$...$$`，所以 `$$10$$` 记为“数值”；`\\frac{20}{3}`、根号和代数式记为“公式”。这是**字符串形式**统计，不做数学等价判定。计数如下：

五套数据的所有已下载行都有非空 `answer`；各行答案形式按下表互斥计数。

| 数据集 / Split | 选项字母 | 数值 | 公式 | 文本 |
| --- | ---: | ---: | ---: | ---: |
| M3CoT train / validation / test | 7,863 / 1,108 / 2,318 | 0 | 0 | 0 |
| MMK12 train | 0 | 7,873 | 5,580 | 2,163 |
| MMK12 test | 2,000 | 0 | 0 | 0 |
| geometry3k train | 0 | 1,873 | 222 | 6 |
| geometry3k validation | 0 | 269 | 29 | 2 |
| geometry3k test | 0 | 541 | 58 | 2 |
| MathVista testmini | 16 | 566 | 31 | 387 |
| MathVerse testmini | 2,120 | 410 | 1,075 | 335 |
| MathVerse text-only | 424 | 82 | 215 | 67 |

M3CoT 的 11,289 行都有非空 `rationale`，数学域 1,165 行也都有；数学域中末尾显式提及的选项字母与 `answer` **机械一致 1,165/1,165**。但这只检查了标签，不证明中间推理正确、与图像一致或可用于 CoT 监督。

本次逐图核验了 **M3CoT train `mathematics-610`**：图中 B 选项为 787386600，题干要求判断 B 是否正确，记录中的外层答案 C 对应“True”。独立枚举 1–25 中所有相邻的两位错误者，唯一可行的最小数为 787386600，错误者是 16、17；该条的图、外层选项与主要推导相符，可列为**已抽查通过的步骤样本 1 条**。其余 811 条数学训练记录尚未逐题认证，不能因为末尾字母吻合就标记为可信。数学 validation/test 也只做结构和标签统计，未用于训练选择。MMK12、geometry3k、MathVista、MathVerse 都没有独立的标准推理步骤列；MathVerse 的 `query_cot` 是要求模型推理的提示语，不能当成参考推理链。

## 6. 重复与污染风险

精确重复基于规范化题目文本 SHA256、原始图像字节 SHA256；“题目＋图像”还要求两者同时相同。短通用题干（例如“求 x”）会产生很多**文本重复**，不表示题目相同。

| 比较 | 相同图像 SHA256 的**不同哈希数** | 处理 |
| --- | ---: | --- |
| geometry3k train ↔ test | 140 | 训练候选需排除共享图 |
| geometry3k train ↔ validation | 79 | 开发划分也存在交叉 |
| geometry3k train ↔ MathVista testmini | 18 | 封存 Benchmark 污染风险 |
| geometry3k train ↔ MathVerse testmini | 35 | 封存 Benchmark 污染风险 |
| MMK12 train ↔ test | 1 | 排除共享图的训练行 |
| M3CoT train ↔ test | 1 | 该交叉不在数学候选中，仍保留记录 |
| MathVista ↔ MathVerse testmini | 4 | 两套 Benchmark 并非完全独立 |

geometry3k train/test 另有 **1 种题目＋图像的精确联合重复**。更完整的跨 Split 哈希交集在 [`manifests/visualmath_data_audit.json`](../manifests/visualmath_data_audit.json)，本次新增 JSON 给出**重复行对数**与 Split 内额外重复行数；两种计数单位不要混用。MathVerse 的同题五个视觉版本会自然造成大量同组图片/题干重复。

例如 M3CoT train/test 有 460 种相同的规范化题目字符串，但**题目＋图片的精确联合交集为 0**；大量问题是通用措辞。近似图片候选 `mathematics-1530`（test）与 `mathematics-1656`（train）的题干分别询问不同地点/时间的班次，显示相似版式不必然是相同试题。geometry3k 的短题干也有类似问题，因此优先按图像、上游来源与题干联合复核。

现有 [`manifests/visualmath_exclusions.json`](../manifests/visualmath_exclusions.json) 按所有保留划分与 Benchmark 的图像原始字节哈希排除训练候选：M3CoT 数学 train 812→812；MMK12 数学 train 15,616→15,615；geometry3k train 2,101→1,671（排除 **430 行**，不等于 430 种图）。这只是第一道保守过滤。

近似扫描另外使用题目 SimHash＋文本相似度，以及图片 dHash＋缩略图差异，结果是**待人工核对的行对候选**，不作自动删除。当前近似扫描只比较**不同来源或不同 Split**；同一 Split 内提供精确重复计数，尚未完成近似聚类。跨划分检出了 geometry3k train ↔ MathVista 21 对、↔ MathVerse 288 对，MMK12 train ↔ MathVista 1 对、↔ MathVerse 6 对，以及其他来源间候选。图片扫描有 3,221 行因通用模板造成索引候选过多而触发上限；文字扫描有 66 行触发上限，所以这些候选既可能误报，也不保证穷尽。按来源、Split 的完整计数和 ID 示例在机器清单中。正式合并训练来源前，需要人工检查近似候选及上游题库同源关系。

## 7. 下一步数据处理条件

1. M3CoT 只考虑 `domain=mathematics` 的 train 812 行；保留 `choices`、字母标签、映射出的选项文本、题图和原始 ID；`rationale` 先做人工/规则双重验证，再决定是否用于 SFT。
2. MMK12 只考虑 math train，先检查题图可读性与答案可验证性；按数值、公式、文本分别设计解析器，不把 test 的选择题答案规则套到 train。
3. geometry3k 先按精确排除清单移除 430 行，再核对近似图片、同源 MathVista/MathVerse 题目；保留文件/行序来源定位。
4. 在污染排查、图像质量与授权边界确定之前，不转换或合并训练集；评测集始终保持封存。
