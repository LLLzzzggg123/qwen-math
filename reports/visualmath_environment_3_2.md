# 3.2 VisualMath 环境检查与验收（2026-10-24）

本文件记录 2026-10-24 的硬件和三套隔离环境验收，当时只加载模型并处理合成图片，未训练或读取封存测试集。
后续已另建 `envs/llamafactory`，完成全量 SFT 和独立评测；当前使用方式见
[LlamaFactory 环境](llamafactory_environment.md)，实验进度见 [报告索引](README.md)。
以下显存、磁盘和版本数据是验收时快照，不代表当前实时占用。

## 硬件与软件基线

- 物理机为 Ubuntu 20.04.1，NVIDIA 驱动 550.120，系统 CUDA Toolkit 12.4。
- 实际识别到 **4 张** RTX A6000，每张 49140 MiB（PyTorch 显示 47.529 GiB），计算能力 8.6，BF16 可用。实验约定使用物理 GPU 2、3：`CUDA_VISIBLE_DEVICES=2,3`。仅暴露这两张卡后，程序内的逻辑编号为 0、1。
- `nvidia-smi topo -m` 显示 GPU 2↔3 为 `PIX`、同属 NUMA 1；各卡的 NVLink 链路均 inactive。跨卡训练需按 PCIe 通道评估通信开销。原始拓扑、驱动、NVLink 记录在 `manifests/visualmath_hardware.json`，逐卡剩余显存在 `manifests/vlm-all-gpus.json`。
- 项目目录所在分区约 22 TiB，开始本步骤时约 8.4 TiB 可用；这三套环境占用明显小于可用空间。旧 `sft-cu124`、`visualmath-cu124` 环境没有升级或覆盖。
- 三套正式环境的目录大小分别约为 6.3 GiB、11 GiB、9.8 GiB；下载缓存 `.cache/pip` 约 3.7 GiB。`df -h .` 在结束时仍显示约 8.4 TiB 可用。

## 三套环境

| 角色 | 路径 | 固定的核心版本 | 验收 |
| --- | --- | --- | --- |
| SFT/DPO | `envs/vlm-train` | Python 3.11.17；Torch 2.6.0+cu124；Transformers 4.57.6；ms-swift 4.7.0.dev0；TRL 0.29.1；PEFT 0.17.1；qwen-vl-utils 0.0.14 | `pip check`、`swift sft --help`、2B/4B 图文生成通过 |
| GRPO | `envs/vlm-rl` | Python 3.11.17；Torch 2.8.0+cu128；Transformers 4.57.6；ms-swift 4.7.0.dev0；TRL 0.29.1；PEFT 0.17.1；vLLM 0.11.0 | `pip check`、`swift rlhf --help`、2B vLLM 图文生成通过；需设置插件过滤变量 |
| 推理/Profiler | `envs/vlm-infer` | Python 3.11.17；Torch 2.8.0+cu128；Transformers 4.57.6；vLLM 0.11.0；qwen-vl-utils 0.0.14 | `pip check`、CUDA 初始化、2B/4B vLLM 图文生成通过 |

`ms-swift` 为本地固定源码的 editable 安装，源码 commit `484e836d691a52fd8c1723137ee3d64c6e066683`，见 `manifests/visualmath_sources.json`。vLLM 0.11.0 的 CUDA 依赖要求 Torch 2.8.0，因此训练与推理分别使用 cu124 和 cu128；当前驱动对 cu128 组合的可用性已通过实际 CUDA 和 vLLM 生成确认。环境分开是为了避免推理依赖替换 SFT/DPO 所用的 Torch。FlashAttention 单独安装、DeepSpeed、verl 的多卡训练均未在本步骤验收。

**RL 环境插件边界：** 当前固定的 ms-swift 源码会向 vLLM 注册 `swift_uembed` 插件；该插件实现 UEmbed 模型时导入了 vLLM 0.11.0 尚无的 `qwen3_5` 模块，导致未设置过滤变量时 vLLM 初始化报错。Qwen3-VL 已由 vLLM 0.11.0 原生支持，本次验收命令使用 `VLLM_PLUGINS=lora_filesystem_resolver` 仅载入 vLLM 自带插件后成功生成。后续 Qwen3-VL GRPO 入口也应带此变量，并在正式训练前单独检查 ms-swift/vLLM 的 Rollout 集成；`pip check` 不能发现这类运行时插件冲突。

官方依据：[ms-swift Qwen3-VL 实践](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/BestPractices/Qwen3-VL-Best-Practice.md)、[vLLM 0.11.0 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.11.0)、[vLLM 0.11.0 CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.11.0/requirements/cuda.txt)、[NVIDIA CUDA 12.x 驱动兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/595/minor-version-compatibility.html)。版本范围与官方建议只能筛选候选组合，实际验收以本机运行结果为准。

## 图文生成验收

当时的环境验收在内存中画出 `2 + 3 = ?`，用模型自己的 `AutoProcessor` 和聊天模板编码，再生成最多 64 个 token。输入长度均为 86 token，视觉网格为 `[1,16,16]`。四次生成均回答 5：

| 环境/后端 | 模型 | 证据 |
| --- | --- | --- |
| `vlm-train` / Transformers | 2B | `manifests/vlm-train-2b-generation.json` |
| `vlm-train` / Transformers | 4B | `manifests/vlm-train-4b-generation.json` |
| `vlm-infer` / vLLM | 2B | `manifests/vlm-infer-2b-generation.json` |
| `vlm-infer` / vLLM | 4B | `manifests/vlm-infer-4b-generation.json` |
| `vlm-rl` / vLLM | 2B | `manifests/vlm-rl-2b-generation.json`（设置 `VLLM_PLUGINS`） |
| 按清单重建的 `vlm-train` / Transformers | 4B | `manifests/vlm-train-recreated-4b-generation.json` |
| 按清单重建的 `vlm-infer` / vLLM | 4B | `manifests/vlm-infer-recreated-4b-generation.json` |
| 按清单重建的 `vlm-rl` / vLLM | 2B | `manifests/vlm-rl-recreated-2b-generation.json`（设置 `VLLM_PLUGINS`） |

这是环境功能检查，不代表视觉数学能力评估。vLLM 使用 BF16、单卡、最大序列 2048、`gpu_memory_utilization=0.5`、eager 模式；尚未测吞吐或双卡张量并行。

## 复现与下一步

包版本快照分别放在 `manifests/vlm-*-pip-freeze.txt` 和 `manifests/vlm-*-conda-explicit.txt`。
一次性环境搭建与验收脚本已清理；后续如需重建，应按这些锁文件建立独立环境，并恢复固定源码的 editable 安装。

源码快照和本地模型路径仍保留。**三套环境都已从清单独立建立临时副本**，三次 `pip check` 均通过；重建的 `vlm-train`、`vlm-infer` 用 4B 图片生成，重建的 `vlm-rl` 用 2B 图片生成，答案均为 5。验收后已删除三个临时副本，仅保留上表证据。RL 环境的插件过滤变量是运行条件，重建后也同样需要设置。

现有 SFT 和源内评测使用独立 LlamaFactory 环境，不能因本文件的早期功能验收而推断
ms-swift 分布式 GRPO、verl、多卡通信或 vLLM 性能实验已完成；这些仍需后续专项验证。
