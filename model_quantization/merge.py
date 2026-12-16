"""将第 812 步 GRPO B 一次合入 BF16 基座，用同一张题图检查独立重载。"""
import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common import ADAPTER, ADAPTER_SHA, BASE, MERGED, dump, encode, gpu, processor, rows, sha, user_input, weight_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=[2, 3], default=2)
    parser.add_argument("--check-only", action="store_true", help="仅在 CPU 核对 LoRA 和基座参数")
    args = parser.parse_args()
    gpu(args.gpu)
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    from safetensors import safe_open
    from safetensors.torch import load_file

    adapter = ADAPTER / "adapter_model.safetensors"
    config = json.loads((ADAPTER / "adapter_config.json").read_text())
    if Path(config["base_model_name_or_path"]) != BASE or (config["r"], config["lora_alpha"]) != (16, 32):
        raise ValueError("LoRA 配置与目标基座或缩放比例不符")
    if sha(adapter) != ADAPTER_SHA or sha(ADAPTER.parent / "checkpoint-812" / adapter.name) != ADAPTER_SHA:
        raise ValueError("目标 GRPO B 与已核对的第 812 步不符")
    weights = load_file(adapter)
    shapes = {}
    for shard in BASE.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as f:
            shapes.update({k: f.get_slice(k).get_shape() for k in f.keys()})
    targets = {k.removeprefix("base_model.model.").split(".lora_")[0] for k in weights}
    if len(targets) != 252 or len(weights) != 504 or any(not torch.isfinite(t).all() for t in weights.values()):
        raise ValueError("LoRA 张量数量或数值异常")
    for name in targets:
        out_dim, in_dim = shapes[name + ".weight"]
        prefix = "base_model.model." + name
        if not name.startswith("model.language_model.layers.") or weights[prefix + ".lora_A.weight"].shape != (16, in_dim) or weights[prefix + ".lora_B.weight"].shape != (out_dim, 16):
            raise ValueError(f"LoRA 与基座不匹配：{name}")
    print(f"已核对 {len(targets)} 个语言层矩阵，LoRA SHA256={ADAPTER_SHA}")
    if args.check_only:
        return
    if MERGED.exists():
        raise FileExistsError(MERGED)
    if not torch.cuda.is_available():
        raise RuntimeError(f"GPU {args.gpu} 不可用，请检查 CUDA 环境")
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration as Qwen

    proc = processor()
    batch = encode(proc, user_input(rows("validation")[0])).to("cuda", torch.bfloat16)

    @torch.inference_mode()
    def probe(model):
        model.eval()
        logits = model(**batch, logits_to_keep=1).logits[0, -1].float().cpu()
        ids = model.generate(**batch, do_sample=False, max_new_tokens=16)[0, batch.input_ids.shape[1]:]
        return logits, ids.tolist()

    def load(path):
        return Qwen.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)

    model = PeftModel.from_pretrained(load(BASE), ADAPTER)
    before, tokens = probe(model)
    visual = {k: t.cpu().clone() for k, t in model.get_base_model().model.visual.state_dict().items()}
    merged = model.merge_and_unload(safe_merge=True)
    if any("lora_" in k or not torch.isfinite(p).all() for k, p in merged.named_parameters()):
        raise ValueError("合并后存在残留 LoRA 或非有限权重")
    MERGED.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MERGED.parent) as tmp:
        path = Path(tmp)
        merged.save_pretrained(path, safe_serialization=True)
        proc.save_pretrained(path)
        del merged, model
        gc.collect()
        torch.cuda.empty_cache()
        loaded = load(path)
        if any(not torch.equal(t.cpu(), visual[k]) for k, t in loaded.model.visual.state_dict().items()):
            raise ValueError("视觉参数发生变化")
        after, new_tokens = probe(loaded)
        cosine = torch.nn.functional.cosine_similarity(before, after, dim=0).item()
        info = dict(method="bf16", adapter_sha256=ADAPTER_SHA, weight_bytes=weight_bytes(path),
                    logits_cosine=cosine, max_abs_diff=(before-after).abs().max().item(),
                    before_tokens=tokens, after_tokens=new_tokens, same_tokens=tokens == new_tokens)
        print(info)
        if not cosine >= 0.99:
            raise ValueError("首步 logits 偏差过大，请检查合并")
        dump(path / "experiment.json", info)
        path.rename(MERGED)


if __name__ == "__main__":
    main()
