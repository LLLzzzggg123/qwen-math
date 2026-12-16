# GRPO B 模型量化

从仓库根目录执行。量化使用 Python 3.11 的独立环境，服务和性能客户端仍用原来的 vLLM 0.11.0。首次重建环境时运行以下命令，已安装时跳过。

```bash
envs/vlm-rl/bin/python -m venv envs/llm-compressor
envs/llm-compressor/bin/python -m pip install -r model_quantization/requirements.txt
envs/llm-compressor/bin/python -m pip check
```

## 1. 检查与合并

```bash
source envs/llm-compressor/bin/activate
python model_quantization/merge.py --check-only
python model_quantization/calibration.py
python model_quantization/quantize.py awq --check-only
python model_quantization/merge.py --gpu 2
```

合并只加载 Qwen3-VL-4B-Instruct 和第 812 步 GRPO B final_adapter。SFT B 仅提供原评测模板。输出在 models/merged/grpo_b_bf16/。合并前后对同一验证题检查首步 logits 和 16 个生成 Token，重载后核对视觉权重。首步余弦相似度 0.99 是排查合并异常的经验阈值。完整质量仍需验证集评估。各模型目录下的 experiment.json 记录来源与检查结果。已有输出目录不会覆盖。

## 2. 量化

```bash
python model_quantization/quantize.py awq --gpu 2
python model_quantization/quantize.py gptq --gpu 2
python model_quantization/quantize.py int8 --gpu 2
```

每条命令独立执行，先做 AWQ 和 GPTQ，INT8 可选。仅量化语言模型 36 层的 252 个线性层，保留视觉模块、词嵌入和输出头。AWQ/GPTQ 采用对称 W4A16、组大小 128，共用 results/quantization/calibration.json 中 128 条训练集单图输入。按代数、几何、理论分层抽 72、43、13 题，seed 42，不包含答案。INT8 使用按通道的静态权重和按 Token 的动态激活，无需校准。输出在 models/quantized/。

## 3. 启动服务与评测

终端一启动一个模型，可选 bf16、awq、gptq、int8。先运行 bf16，记录启动时打印的服务目录。查看该目录的 server.log，服务就绪后开始测量。Ctrl+C 停止后再换版本。

```bash
envs/llm-compressor/bin/python model_quantization/serve.py bf16 --gpu 2
```

终端二将 SERVER_RUN 替换为本次服务记录目录。

```bash
source envs/llm-compressor/bin/activate
SERVER_RUN=results/quantization/servers/替换为本次目录
python model_quantization/evaluate.py "$SERVER_RUN" --smoke
python model_quantization/evaluate.py "$SERVER_RUN"
python model_quantization/benchmark.py "$SERVER_RUN"
```

- 质量评估默认 112 题 Validation，功能检查取前 4 题。客户端并发 4，贪婪生成，上限 4096 个新 Token。服务总长 8192。核对历史评测输入 Token 哈希，严格解析末行 FINAL_ANSWER，截断计错。并发请求的调度与原 LLaMA-Factory 固定 batch 不完全相同，重新测 BF16。输出在 results/quantization/accuracy/。
- 性能测试用前 32 道验证题，输出上限 256，并发 1、4、8，各 3 轮。复用 deploy/bench.py，medians.json 汇总吞吐和延迟，resources.json 从服务日志提取加载时间、加载显存和 KV 容量。每 0.5 秒采样整卡显存和利用率，包含预热及其他进程的占用。测试时请使用空闲卡，避免其他请求干扰。
- 对照时把下面两个占位目录替换为同一划分的完整结果。comparison.json 包含逐题变化、配对 Bootstrap 双侧 95% 区间和精确 McNemar p 值。无翻转时区间留空。p 值大不能证明无损。

```bash
python model_quantization/compare.py BF16评测目录 量化评测目录
```

选定配置后，分别在基线和候选服务上执行下方命令，使用同一脚本比较。241 道 Test 曾用于历史实验，只用于历史对照。

```bash
python model_quantization/evaluate.py "$SERVER_RUN" --split test
```
