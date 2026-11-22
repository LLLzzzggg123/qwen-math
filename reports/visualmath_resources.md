# VisualMath-RL 资源与数据报告

本文件保留 2026-10-24 的资源、许可证及硬件快照，不作为当前训练进度说明。
已完成的全量 SFT、测试结果与当前使用入口见 [报告索引](README.md)。

调查日期：2026-10-24。原有文字模型、数据、环境和评测结果均保留。数据集在 `datasets/raw/visualmath/` 分仓存放，未进行跨来源合并；备选模型及第二批数据未下载。第一批 2 个模型、5 个数据集共 **62 个所选文件、16,718,999,147 字节（15.57 GiB）已下载并记录本地 SHA256**。清单中带远端 LFS SHA256 的 24 个文件也已与远端哈希比对。

## 机器与预算

Ubuntu 20.04.1；4 张 RTX A6000，每张 49140 MiB，项目使用 GPU 2、3。驱动 550.120，CUDA Toolkit 12.4，计算能力 8.6。GPU 2–3 为 `PIX` PCIe 拓扑，NVLink 链路 inactive。项目分区 22 TiB 级、可用约 8.4 TiB；第一批所选文件约 15.6 GiB，磁盘预算充分。原始探测见 `manifests/visualmath_hardware.json`。

## 固定版本与许可

| 资源 | 用途 | 本地路径 | 固定 revision | 许可与备注 |
| --- | --- | --- | --- | --- |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 小规模加载检查 | `models/Qwen3-VL-2B-Instruct/` | `89644892e4d85e24eaac8bacfd4f463576704203` | Apache-2.0，约 3.97 GiB |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 主实验模型 | `models/Qwen3-VL-4B-Instruct/` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0，约 8.28 GiB |
| [M3CoT](https://huggingface.co/datasets/LightChen2333/M3CoT) | 候选训练 | `datasets/raw/visualmath/M3CoT/` | `48cf35001d595a6b0290c82c897a4b4563390821` | MIT；包含多领域，不能整库视为数学题 |
| [MMK12](https://huggingface.co/datasets/FanqingM/MMK12) | 候选训练 | `datasets/raw/visualmath/MMK12/` | `372a609268ea79b5e78d90ab173e02c37b486163` | 数据卡未声明 license ID；仓库 `LICENSE` 为 Apache-2.0，训练前仍需核查原题/图片来源 |
| [geometry3k](https://huggingface.co/datasets/hiyouga/geometry3k) | 候选训练 | `datasets/raw/visualmath/geometry3k/` | `fd21e533e1e50d0662a2bf7b223e60511bd5f8b7` | MIT |
| [MathVista](https://huggingface.co/datasets/AI4Math/MathVista) | 封存评测 | `datasets/raw/visualmath/MathVista/` | `2b6ad69445fbb5695c9b165475e8decdbeb97747` | 仅下载 testmini 与元数据；新贡献 CC-BY-SA-4.0，原题图版权归原作者，数据卡明确禁止作训练集 |
| [MathVerse](https://huggingface.co/datasets/AI4Math/MathVerse) | 封存评测 | `datasets/raw/visualmath/MathVerse/` | `3bc86196678bad115a923d2851c6821dbe235939` | MIT；testmini 有同题多视觉版本，不能当独立题目数 |

`manifests/visualmath_huggingface.json` 保存每个所选文件的大小、SHA256、远端 LFS SHA256（如提供）、精确 revision 和未下载文件清单。模型权重当时采用可续传分块下载；一次性下载脚本现已清理，固定 revision 与校验清单继续保留。源码使用 GitHub 精确 commit 归档并保存 SHA256：ms-swift `484e836d691a52fd8c1723137ee3d64c6e066683`，VLM-R1 `90052f478646e38bc67363862f699b7afca6b337`；旧 TRL、vLLM、verl 归档保持不变，详见 `manifests/github.json`、`manifests/visualmath_sources.json`。

下载完成后已做离线复核（一次性验收脚本现已清理），旧资源、新资源和源码归档合计 **139 个文件全部通过大小与 SHA256 检查**。新数据下载产生的临时 `.partial`/`.cache` 目录已清理；项目分区当时剩余约 8.4 TiB。

## 数据格式与边界

- M3CoT 的字段包括 `id/category/image_id/question/choices/context/answer/rationale/split/image/domain/topic`；`rationale` 是现成推理过程，`answer` 多为选择题字母。需只筛数学相关 domain，并检查推理过程质量。
- MMK12 字段为 `id/question/answer/subject/image`；数据卡说明 `subject` 覆盖数学、物理、化学、生物，只有数学子集可作为本方向的候选。没有独立的推理过程列，答案可为选择题字母、数字及数学表达式，需要按题型分别解析。它适合答案监督/可验证奖励的候选，不能直接称为带思维链的 SFT 数据。
- geometry3k 字段为 `images/problem/answer`；答案可含整数、小数、根式或 LaTeX，没有独立推理过程列。
- MathVista testmini 包含图像、题目、选项、单位/精度、答案、题型等字段，1000 题；同源数据来自多个上游集合。其测试数据严禁用于训练或调参。官方 [数据卡](https://huggingface.co/datasets/AI4Math/MathVista)有明确使用限制。
- MathVerse testmini 的 `problem_index` 标识基础题，`problem_version` 标识不同的文字/视觉呈现；`query_cot` 是要求模型推理的提示词，并非提供的标准推理链。训练不得使用这些测试答案。

已完成的 M3CoT 原始数据审计：11,289 行，`train=7,863`、`dev=1,108`（文件名为 validation）、`test=2,318`。其中 `domain=mathematics` 仅 1,165 行，按原始划分为 train 812 / dev 112 / test 241；其余为科学 7,967 和常识 2,157。全部 11,289 行有答案及 `rationale`，答案均为选项字母；11,287 行含图像字节且均通过 PIL 格式检查，缺图的两行均为训练集常识题；三张抽样图片已实际解码像素。跨划分存在大量相同的短问题文本（例如通用提问），但数学/全域的精确题目+图片哈希交集在 train/dev/test 之间为 0，原始 `id`/`image_id` 也无交集；测试与训练间有 1 张重复图像，因此仍须按图像及题目组合继续人工复核。此结论只涵盖精确哈希，不能排除改写或重新编码的重复。

用 Qwen3-VL-4B 处理器对 M3CoT 数学训练图抽样 40 张：默认视觉 token 中位数 1178、最大 1656；29 张超过 1024。设 512/1024 上限后，实际 token 最大分别为 500/1015。图像 token 预算会改变分辨率；正式训练前须检查几何细节是否因缩放丢失。逐张记录见 `manifests/visualmath_image_budget.json`。

已完成的 MMK12 原始数据审计：17,616 行，train 15,616 条全部 `subject=math`；test 2,000 条，数学/物理/化学/生物各 500。全部行有答案与可读取图像，17,616 张图均通过 PIL 格式检查，抽样三张已实际解码像素；没有独立推理过程字段。训练答案呈数字、LaTeX 数学标记和文本等形式；测试答案均为选择题字母，不能用同一种答案解析器直接比较。train/test 的题目、ID、题目+图像精确哈希没有交集，但有 1 张图像字节相同。统计见 `manifests/visualmath_data_audit.json`。

geometry3k 为 train 2,101 / validation 300 / test 601，共 3,002 行，均有可读取图像及答案、无独立推理过程字段。MathVista testmini 为 1,000 行，均有可读取图像及答案。MathVerse testmini 有 3,940 条视觉版本，实际对应 788 道基础题的 5 种呈现；另有 788 条 text-only 版本。全部 3,940 张视觉图像通过格式检查，text-only 条目没有图像是正常情况。MathVerse 有 `answer`，但 `query_cot` 是提示词，并非真实推理过程。

精确图像 SHA256 重叠：geometry3k train 与其 test 共有 140 种图像，与 validation 共有 79 种，与 MathVista testmini 共有 18 种，与 MathVerse testmini 共有 35 种；同源 train/test 还有 1 个题目+图像联合哈希相同。MMK12 train/test 共有 1 种图像。M3CoT 全域 train 与 MathVista testmini 共有 1 种图像，但该训练行不属于数学候选。MathVista 与 MathVerse testmini 之间也共有 4 种图像；这影响两个 Benchmark 的独立性解释。geometry3k validation 还与其 test、MathVista、MathVerse 共有图片，故未过滤的原始 validation 不宜直接用于调参。上述数字是**不同图像哈希数**，并非训练样本行数；重新编码或改写的重复仍可能漏检。

保留原始 Parquet 不变，另生成 `manifests/visualmath_exclusions.json`：在 812 条 M3CoT 数学 train、15,616 条 MMK12 数学 train、2,101 条 geometry3k train 候选中，凡图像字节与任一来源的保留 dev/validation/test 或两套 testmini 相同就排除。结果排除 MMK12 1 行、geometry3k 430 行，M3CoT 数学候选 0 行；剩余分别为 15,615、1,671、812 行。430 是**被排除的训练行数**，一张重复图可能对应多行。这只是候选过滤清单，尚未将不同来源混合或开始训练；后续仍须人工检查来源和语义相似题。

`configs/visualmath/data_policy.yaml` 指定候选训练、开发集和封存评测（旧路径仍可通过兼容链接使用）；实际 Parquet 字段、每 split 数量、图片解码、答案样例及精确重叠统计以 `manifests/visualmath_data_audit.json` 为准。文本/图像哈希只能发现精确重复，不能证明没有重新编码或改写的语义重复；首次合并前还需人工抽样审查来源。

## 新环境

`envs/visualmath-cu124` 是资源准备阶段创建的 Conda 环境，Python 3.11、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、Transformers 4.57.6、qwen-vl-utils 0.0.14、TRL 0.29.1、ms-swift 4.7.0.dev0。`pip check` 与包导入通过。处理器合成图像测试见 `manifests/visualmath_processor_smoke.json`；2B 与 4B 的完整 BF16 图文前向均通过，分别见 `manifests/visualmath_smoke_*.json`，4B 峰值 PyTorch 显存约 8.37 GiB。当前训练使用独立的 [LlamaFactory 环境](llamafactory_environment.md)，其他环境及兼容边界见 [隔离环境记录](visualmath_environment_3_2.md)。
