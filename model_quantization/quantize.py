"""同一份合并权重和图文校准集，按语言解码层执行 PTQ。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from calibration import load_calibration
from common import ADAPTER_SHA, CALIBRATION, MERGED, MODELS, dump, encode, gpu, processor, sha, weight_bytes


def recipe(method):
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier

    # W4A16 默认按 128 个权重分组。INT8 采用动态激活，避免保存静态激活范围。
    opts = dict(targets="Linear", ignore=["re:.*visual.*", "re:.*lm_head"])
    if method == "int8":
        return [QuantizationModifier(scheme="W8A8", **opts)]
    if method == "gptq":
        return [GPTQModifier(scheme="W4A16", **opts)]
    return [AWQModifier(duo_scaling=False), QuantizationModifier(scheme="W4A16", **opts)]


def compress(model, proc, items, method, path):
    from llmcompressor import oneshot
    from torch.utils.data import DataLoader

    if method == "int8":
        oneshot(model=model, processor=proc, recipe=recipe(method), pipeline="datafree")
    else:
        loader = DataLoader(items, batch_size=1, shuffle=False, collate_fn=lambda batch: dict(encode(proc, batch[0])))
        oneshot(model=model, processor=proc, dataset=loader, recipe=recipe(method),
                num_calibration_samples=len(items), sequential_targets=["Qwen3VLTextDecoderLayer"], pipeline="sequential")
    model.save_pretrained(path, save_compressed=True)
    proc.save_pretrained(path)
    export_for_vllm(path)


def export_for_vllm(path):
    """旧推理环境 compressed-tensors 0.11 不识别 0.16 新增的两个可选空字段。"""
    config = json.loads((path / "config.json").read_text())
    for group in config["quantization_config"]["config_groups"].values():
        for name in ("weights", "input_activations", "output_activations"):
            params = group.get(name) or {}
            for field in ("scale_dtype", "zp_dtype"):
                if params.get(field) is not None:
                    raise ValueError(f"当前 vLLM 不支持 {field}={params[field]}")
                params.pop(field, None)
    dump(path / "config.json", config)


def verify(path, method, layers=36):
    """检查实际保存的权重，防止误量化视觉层或漏掉语言层。"""
    from safetensors import safe_open

    config = json.loads((path / "config.json").read_text())["quantization_config"]
    group, = config["config_groups"].values()
    w = group["weights"]
    if method != "int8" and (w["num_bits"] != 4 or w["group_size"] != 128 or group.get("input_activations")):
        raise ValueError("未生成预期的 W4A16 G128")
    if method == "int8" and (w["num_bits"] != 8 or group["input_activations"]["num_bits"] != 8):
        raise ValueError("未生成预期的 W8A8")
    keys = {}
    for file in path.glob("*.safetensors"):
        with safe_open(file, framework="pt") as tensors:
            keys.update({k: tensors.get_slice(k).get_dtype() for k in tensors.keys()})
    targets = {f"model.language_model.layers.{i}.{block}.{proj}_proj" for i in range(layers)
               for block, names in [("self_attn", "q k v o"), ("mlp", "up down gate")] for proj in names.split()}
    if {k.removesuffix(".weight_scale") for k in keys if k.endswith(".weight_scale")} != targets:
        raise ValueError("量化层与预定语言层不一致")
    suffix, dtype = (".weight", "I8") if method == "int8" else (".weight_packed", "I32")
    if any(keys.get(name + suffix) != dtype for name in targets):
        raise ValueError("权重未按指定格式压缩")
    visual = [v for k, v in keys.items() if ".visual." in k]
    if not visual or set(visual) != {"BF16"}:
        raise ValueError("视觉权重缺失或精度发生变化")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["awq", "gptq", "int8"])
    parser.add_argument("--gpu", type=int, choices=[2, 3], default=2)
    parser.add_argument("--check-only", action="store_true", help="不加载模型，检查配方和校准输入")
    args = parser.parse_args()
    gpu(args.gpu)
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    items = [] if args.method == "int8" else load_calibration()
    proc = processor()
    if args.check_only:
        print(recipe(args.method))
        if items:
            print(len(items), {k: tuple(t.shape) for k, t in encode(proc, items[0]).items()})
        return
    out = MODELS[args.method]
    if out.exists():
        raise FileExistsError(out)
    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU {args.gpu} 不可用，停止以避免意外使用 CPU 量化")
    if json.loads((MERGED / "experiment.json").read_text())["adapter_sha256"] != ADAPTER_SHA:
        raise ValueError("合并模型来源不符")
    torch.manual_seed(42)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MERGED, dtype=torch.bfloat16, local_files_only=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        compress(model, proc, items, args.method, path)
        verify(path, args.method)
        dump(path / "experiment.json", dict(method=args.method, adapter_sha256=ADAPTER_SHA,
             calibration_sha256=sha(CALIBRATION) if items else None, samples=len(items), weight_bytes=weight_bytes(path)))
        path.rename(out)
    print(out, weight_bytes(out), "bytes")


if __name__ == "__main__":
    main()
