# Notebook 使用

新增 [03_vllm_deployment.ipynb](visualmath/03_vllm_deployment.ipynb)：使用 **VisualMath · vlm-infer**，
逐格学习将Qwen3-VL-4B与SFT B语言LoRA部署为本地vLLM API。
内容包括环境/权重检查、开发图片与聊天模板、视觉Token预算、独立服务进程、
原始模型/LoRA调用、流式TTFT与近似TPOT、可选并发测速、显存及指标查看、停止服务。
默认物理GPU2、单卡BF16，总长在参数格设置（当前用户为4096）、输出1024、图像像素1024/589824、
显存预算50%、最大调度序列4、eager模式；前缀KV缓存初始关闭。
使用已有`envs/vlm-infer`的vLLM 0.11.0，不升级训练环境，不导出或改写模型。
样例来自既有开发Smoke池（M3CoT/Geometry3K Val），不跑完整Test或训练。
服务由用户运行启动格后才创建。11月9日补做真实GPU2功能检查：4B原始模型、SFT B LoRA、
流式图文请求均成功；每次只生成32Token，不作为准确率/性能成绩，检查服务已停止。
结果进入每次新建的`results/visualmath/inference/vllm_notebook_时间_随机码/`。
CPU与真实GPU检查记录见[visualmath-vllm-deployment-notebook-check.json](../manifests/visualmath-vllm-deployment-notebook-check.json)。
11月9日修复vLLM 0.11.0对GPU UUID选择不兼容的问题：服务子进程使用数字`CUDA_VISIBLE_DEVICES`，
启动前用NVML核对UUID与计算能力；重试保留旧日志，不升级环境。已保存用户原Notebook输出备份。
另修复该版本Qwen3-VL视觉模块前缀错误：通过[项目内限定版本入口](../src/visualmath/inference/serve_qwen3vl_vllm.py)
在父/子进程中正确排除视觉LoRA层，不改已安装vLLM、模型权重或环境依赖。
请按顺序运行，不要Run All；结束务必运行最后的停止服务格，再关闭/重启内核。

新增 [02_grpo_one_step.ipynb](visualmath/02_grpo_one_step.ipynb)：使用 **VisualMath · vlm-rl**，
从 SFT B 的 4B 权重出发，将实际 ms-swift GRPO 循环拆成采样、严格选项奖励、
组内 Advantage、图文回答 Mask、old/reference/current log-prob、Clip/KL Loss、反向与一次更新。
手算结果会与框架结果核对；只更新原语言 LoRA，冻结的参考也是 SFT B。
默认仅用物理 GPU 3（第一格只修改本内核的映射），G=4、输出预算 512、micro-batch=1、
学习率 1e-6；按顺序逐格运行，不要 Run All。全部同分或截断时先停止检查，再重新采样或调整预算。
只读 Train 题池，不自动启动完整训练、不保存 adapter、不升级环境。
日志在每次新建的 `results/visualmath/grpo/notebook_时间/`。
已完成真实图片/模板的 CPU 检查及微型随机 Qwen3-VL 的实际 ms-swift 集成验证；
混合奖励更新验证使用明确标注的合成测试轨迹，真实 4B GPU 更新由使用者执行。
验收证据见 `manifests/visualmath-grpo-notebook-check.json`。

新增 [01_sft_one_step.ipynb](visualmath/01_sft_one_step.ipynb)：用 v2 Train 的一条带图数学题，
亲手执行一次 LoRA 前向、错位交叉熵、反向传播和 AdamW 更新。包含加入 LoRA 前后的结构图、
真实权重形状及参数量计算、Prompt/图片/Padding 的 Loss Mask、因果性干预、逐 Token NLL、
梯度及参数变化检查。使用 **VisualMath · vlm-train**，不用 Trainer，不读取 Test，
不加载或覆盖 A/B adapter。默认 4B、rank 8/alpha 16、学习率 5e-5、完整推理监督。
标准内核可见物理 GPU 2、3，默认逻辑 `cuda:1` 对应 GPU 3；先确认它空闲，逐格运行。
不自动安装依赖；自由生成、保存新的教学 adapter 均默认关闭。
结构图单独存于 [lora_before_after.svg](visualmath/assets/lora_before_after.svg)，
参数量证据为 [lora_parameter_counts.json](visualmath/assets/lora_parameter_counts.json)。
发布前验证限于真实样本 CPU 编码、LlamaFactory 对齐和小尺寸随机 Qwen3-VL 的 CPU 更新；
真实 4B 的 GPU 教学更新由使用者执行。已有正式实验和环境保持不变。

阶段 0 推理流程与跨数据集基线请打开 [00_baseline.ipynb](visualmath/00_baseline.ipynb)。它只读取带图的 M3CoT 数学题、Geometry3K、MathVista 和 MathVerse，不读取旧 GSM8K。**`DEV_SOURCE` 只控制前半段的 M3CoT/Geometry3K 开发题；后半段 `SEALED_SOURCE` 必须单独指定 MathVista/MathVerse testmini，二者不会自动联动。当前 Notebook 不评测 M3CoT 数学 test；该源内测试需在 SFT 前后另行固定并运行。** Notebook 按顺序展示原始题图、聊天模板、视觉 token、模型前向、贪婪生成、分题型判分、开发样本参数比较和跨数据集封存评测。`text_only` 是对同一道图文题移除图片的消融对照，不是引入单模态数据集。`visualmath/` 按实验阶段编号放交互式学习内容；可复用逻辑在 `src/visualmath/`，自动运行脚本在 `scripts/visualmath/`，评测输出在 `results/visualmath/`。环境和图片处理入门见 [test.ipynb](../test/test.ipynb)。

在右上角选择「选择内核 → 选择其他内核 → Jupyter 内核」：`00`、`01` 使用 **VisualMath · vlm-train**，`02` 使用 **VisualMath · vlm-rl**，`03` 使用 **VisualMath · vlm-infer**。三个项目内核已注册到当前用户的标准 Jupyter 内核目录；如果 VS Code 已经打开了此项目，先执行「Developer: Reload Window」刷新列表。工作区的 `.vscode/settings.json` 也将 `envs/` 加入 Python 环境搜索路径，并将 `vlm-train` 设为默认解释器。仍未出现时，可通过「Python 环境 → 输入解释器路径」指定对应环境下的 `bin/python`；此方式可能不应用内核中的 GPU 映射设置。

| 内核 | 用途 | Python 解释器 |
| --- | --- | --- |
| `VisualMath · vlm-train` | SFT、DPO、数据检查 | `envs/vlm-train/bin/python` |
| `VisualMath · vlm-rl` | GRPO | `envs/vlm-rl/bin/python` |
| `VisualMath · vlm-infer` | vLLM 推理 | `envs/vlm-infer/bin/python` |

Notebook 里的 `sys.executable` 是正在运行代码的 Python。终端中执行 `conda activate` 不会自动切换已经打开的 Notebook 内核；切换内核后建议重启并从第一格运行。

三个环境都安装了 `ipykernel==6.30.1`。内核描述文件保存在项目的 `.jupyter/share/jupyter/kernels/`，也已注册到当前用户的标准目录 `~/.local/share/jupyter/kernels/`。项目注册的内核默认只显示物理 GPU 2、3（在 Notebook 内对应 `cuda:0`、`cuda:1`）；`vlm-rl` 内核也预设了当前 vLLM 所需的 `VLLM_PLUGINS`。如果直接选解释器，编辑器可能不会应用这些内核设置，运行前请检查 `torch.cuda.device_count()`。

如果使用独立的 Jupyter 服务器，启动前设置：

```bash
cd /data/lzg/llm-practise
export JUPYTER_PATH="$PWD/.jupyter/share/jupyter"
jupyter kernelspec list
```

VS Code 通过 Python 环境使用上述解释器时不依赖 `JUPYTER_PATH`。项目目前没有安装 JupyterLab/Notebook 服务器；VS Code 的 Jupyter 扩展可直接打开 `.ipynb`。

环境和内核已经就绪，一次性注册脚本已清理。重新创建环境后，需要更新或重新注册内核，
使 kernel.json 中的 Python 路径指向新环境，并保留 GPU 映射设置。
`manifests/vlm-*-pip-freeze.txt` 已包含 Notebook 依赖。
