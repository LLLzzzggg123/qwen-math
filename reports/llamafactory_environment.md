# LlamaFactory 环境与使用说明

更新：2026-10-28。当前已完成 4B 全量 LoRA SFT 和 241 题前后对照，结果见
[v1 SFT 专项复核](sft_full_v1_review.md)。后续完整图文协议的结果见 [v2 测试对照](llamafactory_m3cot_v2_ab_comparison_out4096_b4.md)。

## 环境与固定版本

使用独立 Conda 前缀 `/data/lzg/llm-practise/envs/llamafactory`；没有为了安装本框架升级旧环境。
源码位于 `repos/LlamaFactory`，版本 `0.9.6.dev0`，固定 commit
`c683e59edd8f893abc5e1403184a1d0644817d2a`。

| 组件 | 本环境版本 |
| --- | --- |
| Python / PyTorch | 3.11.17 / 2.6.0+cu124 |
| Transformers / Accelerate | 4.57.6 / 1.11.0 |
| PEFT / TRL | 0.18.1 / 0.24.0 |
| datasets / av | 4.0.0 / 16.0.0 |
| Gradio | 5.50.0 |
| 预测指标依赖 | jieba 0.42.1、rouge-chinese 1.0.3 |

原 `vlm-train` 的 PEFT 0.17.1、TRL 0.29.1、datasets 4.7.0、av 18.1.0 与
LlamaFactory 固定源码的依赖范围不同，所以分开安装。本轮实际使用 Transformers、BF16 和 SDPA，
没有使用 vLLM、DeepSpeed、FlashAttention 或量化。其他隔离环境与硬件见
[环境记录](visualmath_environment_3_2.md)。

## 启动中文网页

在 VS Code 远程终端执行一整行，无需激活环境：

```bash
bash /data/lzg/llm-practise/scripts/visualmath/run_llamafactory.sh
```

默认使用物理 GPU 2、服务器 `127.0.0.1:7860`，日志在
`outputs/logs/visualmath/llamafactory/webui.log`。
在 VS Code 的「端口」面板转发 7860，再用本地浏览器访问显示的转发地址。
不要使用 `source` 启动脚本。指定其他端口或 GPU 也使用单行命令：

```bash
CUDA_VISIBLE_DEVICES=3 GRADIO_SERVER_PORT=7861 bash /data/lzg/llm-practise/scripts/visualmath/run_llamafactory.sh
```

LlamaFactory 命令行也可直接使用 `envs/llamafactory/bin/python -m llamafactory.cli`。
本服务器曾出现反斜杠续行导致终端崩溃的问题，因此不复制网页里的多行反斜杠命令到终端。
这只是使用方式说明，没有修改系统 Bash、Conda 或终端配置。

## 模型、训练与预测入口

- 模型路径：`models/Qwen3-VL-2B-Instruct/`、`models/Qwen3-VL-4B-Instruct/`。
- 当前 SFT 数据、原始推理目标与实际训练参数见 [过程监督说明](llamafactory_m3cot_cot.md)。
- 测试集注册、固定配置与两组单行命令见 [评测说明](llamafactory_m3cot_test.md)。
- 从原始模型新训练时检查点路径留空，使用全新输出目录；加载已有 LoRA 做预测时才填写检查点路径。
- UI 模型登记的推荐 Instruct 模板是 `qwen3_vl_nothink`；本轮实际训练及配对评测使用的是
  `qwen3_vl`，不能误把推荐模板写成实际参数。后续更换模板要记为独立实验。
- 网页预测页没有 `do_sample` 开关；当前两组 YAML 使用 `do_sample: false` 明确实现贪婪生成。
- 网页的默认 ROUGE/BLEU 和可选 Token accuracy 都不等于最终选项准确率。

目前没有验收多卡训练、DPO/GRPO、量化训练或本轮模型的 vLLM 性能。
历史功能验收包括 2B/4B 合成图片生成、UI HTTP 200 和 CPU 数据预处理；正式 SFT 与预测已有实际结果。

## 复现清单

- `configs/visualmath/llamafactory-constraints.txt`：核心依赖约束。
- `manifests/llamafactory-{pip-freeze,pip-lock,conda-explicit}.txt`：最初安装时的包快照和基础包清单。
- `manifests/llamafactory-environment.json`：源码、依赖冲突和功能检查记录。
- `manifests/llamafactory-m3cot-test-registration-check.json`：包括新增预测依赖的版本、数据和配置检查。
- `models/adapters/visualmath/qwen3vl4b_m3cot_cot_full_v1/training_args.yaml`：本轮实际训练配置。
- `outputs/logs/visualmath/llamafactory/comparison_out4096_b4/`：执行时配置快照、日志、退出状态和每半小时记录。

原包快照早于新增 jieba/rouge-chinese；按旧清单重建后需补齐这两个固定依赖。
下面只说明重建方式，不表示已建立过第二份 LlamaFactory 环境：

```bash
conda create --prefix /data/lzg/llm-practise/envs/llamafactory-rebuild --file manifests/llamafactory-conda-explicit.txt --yes
envs/llamafactory-rebuild/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r manifests/llamafactory-pip-lock.txt
envs/llamafactory-rebuild/bin/python -m pip install --no-deps jieba==0.42.1 rouge-chinese==1.0.3
envs/llamafactory-rebuild/bin/python -m pip check
```

重建前确保本地源码仍为上述 commit，保持模型、原始数据和原始划分不变。
