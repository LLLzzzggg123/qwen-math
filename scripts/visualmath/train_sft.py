#!/usr/bin/env python3
"""单卡 BF16 LoRA SFT：32 条过拟合检查或 500 条基础实验。

显式写出 Teacher Forcing、assistant-only mask、右移交叉熵、梯度累积、
裁剪和 AdamW 更新。默认只监督最终文字选项，不使用未经审核的 rationale。
训练只读 train/validation，正式 test 由 baseline_m3cot.py 单独评测。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoProcessor

from scripts.visualmath.baseline_m3cot import (
    PROTOCOL, check_overlap, fingerprint, load_math, provenance, save_json,
)
from src.visualmath.eval.baseline import decode_image, prompt_text, summarize_rows
from src.visualmath.eval.baseline_runner import (
    BaselineModel, MODEL_NAMES, read_jsonl, resource_revision, sha256_file,
)


def require_baseline(directory, model_name):
    """500 条实验前核对既有基线的 ID 和协议；不将测试答案用于训练。"""
    path = directory / "experiment.json"
    if not path.exists():
        raise FileNotFoundError("先运行 baseline_m3cot.py 建立原始模型基线，再做 sft500")
    exp = json.loads(path.read_text())
    if (exp["split"] != "test" or exp["adapter_sha256"]
            or exp["protocol"] != json.loads(PROTOCOL.read_text())
            or exp["prompt_sha256"] != provenance()["prompt_sha256"]
            or exp["dataset_revision"] != provenance()["dataset_revision"]
            or exp["code_and_lock_sha256"] != provenance()["code_and_lock_sha256"]
            or exp["model_revisions"].get(model_name) != resource_revision(f"Qwen/{model_name}")):
        raise ValueError("所引用基线不是当前协议下的原始模型完整测试")
    for condition in ("image_text", "text_only"):
        rows = read_jsonl(directory / f"{model_name}__{condition}.jsonl")
        if (len(rows) != 241 or len({r["sample_id"] for r in rows}) != 241
                or {r["sample_id"] for r in rows} != set(exp["sample_ids"])
                or any(r["experiment_digest"] != exp["digest"] for r in rows)):
            raise ValueError(f"缺少完整原始基线：{model_name} / {condition}")
    return exp["digest"]


def encode_one(example, processor, image_tokens: int, max_length: int):
    """把正确答案接到用户输入后，构造 Teacher Forcing 所需 input_ids/labels。

    input_ids 包含完整正确答案；位置 t 的 logits 学习预测位置 t+1 的真值。
    prompt（含图像 token）全部标为 -100，仅 assistant 答案和结束符参与 Loss。
    超长样本返回 None 并由调用方记录，不直接截断多模态输入或最终答案。
    """
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": prompt_text(example)},
    ]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    target = f"FINAL_ANSWER: {example.gold}"
    full = processor.apply_chat_template(
        messages + [{"role": "assistant", "content": target}],
        tokenize=False, add_generation_prompt=False,
    )
    kwargs = dict(images=[decode_image(example)], return_tensors="pt",
                  add_special_tokens=False,
                  size={"shortest_edge": 65536, "longest_edge": image_tokens * 32 * 32})
    prompt = processor(text=[prefix], **kwargs)
    batch = processor(text=[full], **kwargs)
    start = prompt["input_ids"].shape[1]
    if not torch.equal(batch["input_ids"][:, :start], prompt["input_ids"]):
        raise ValueError("聊天模板前缀不一致，不能通过字符串长度猜 Loss Mask")
    # 不监督模板最后的额外换行；监督答案和 <|im_end|>，让模型学会主动结束。
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    positions = (batch["input_ids"][0, start:] == eos).nonzero().flatten()
    if len(positions) != 1:
        raise ValueError("assistant 目标必须恰好包含一个结束符")
    end = start + int(positions[0]) + 1
    if end > max_length:
        return None
    for key in ("input_ids", "attention_mask"):
        batch[key] = batch[key][:, :end]
    labels = batch["input_ids"].clone()
    labels[:, :start] = -100
    assert (labels[:, :start] == -100).all() and (labels[:, start:] != -100).all()
    assert not (labels == processor.image_token_id).any()
    assert labels[0, -1] == eos
    batch["labels"] = labels
    return dict(batch)


def prepare_data(examples, count: int, processor, args):
    """固定 seed 选样并逐条编码，显式记录因长度排除的 ID；不足指定条数则停止。"""
    ordered = list(examples)
    random.Random(args.seed).shuffle(ordered)
    selected, skipped = [], []
    for example in ordered:
        encoded = encode_one(example, processor, args.image_tokens, args.max_length)
        if encoded is None:
            skipped.append(example.sample_id)
            continue
        selected.append((example, encoded))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"只有 {len(selected)} 条合格样本，需要 {count} 条")
    return selected, skipped


def causal_loss(model, batch, device, check_builtin=False):
    """显式右移一位并只计算有效标签的 CE；返回 Loss 总和及有效 token 数。

    先按 Mask 选出预测位置再转 FP32，避免为整个多模态 prompt 复制大词表。
    首次调用同时核对 Transformers 内置 Loss，防止 off-by-one 或 Mask 错误。
    """
    data = {key: value.to(device) for key, value in batch.items()}
    labels = data.pop("labels")
    output = model(**data, labels=labels if check_builtin else None, use_cache=False)
    targets = labels[:, 1:]
    active = targets != -100
    logits = output.logits[:, :-1, :][active].float()
    loss_sum = F.cross_entropy(logits, targets[active], reduction="sum")
    count = int(active.sum())
    if check_builtin:
        torch.testing.assert_close(loss_sum / count, output.loss.float(), rtol=1e-4, atol=1e-5)
    return loss_sum, count


def mean_nll(model, dataset, device):
    """用同一批样本计算 token 加权平均 Loss；仅用于 train/validation 检查。"""
    training = model.training
    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode():
        for _, batch in dataset:
            loss, n = causal_loss(model, batch, device)
            total += float(loss)
            tokens += n
    model.train(training)
    return total / tokens


def repeated_batches(dataset, seed):
    """每轮重新洗牌；micro batch 固定为 1，通过梯度累积控制有效 batch。"""
    rng = random.Random(seed)
    while True:
        order = list(range(len(dataset)))
        rng.shuffle(order)
        for i in order:
            yield dataset[i][1]


def probe_generation(runner, dataset, count, args, path):
    """训练前后对同一小批题做自由生成；与 Teacher Forcing Loss 分开观察。

    overfit32 用训练题检查是否记住；sft500 用 validation 检查开发表现。
    这是局部诊断，128-token 默认上限不替代正式 test 的冻结评测协议。
    """
    runner.model.eval()
    rows = []
    for example, _ in dataset[:count]:
        rows.extend(runner.generate_batch(
            [example], condition="image_text", image_token_budget=args.image_tokens,
            max_new_tokens=args.probe_max_new_tokens,
        ))
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summarize_rows(rows) if rows else None


def main():
    """依次审计数据/Mask、安装 LoRA、检查 Loss、优化、保存并回读 adapter。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("overfit32", "sft500"), default="overfit32")
    p.add_argument("--model", choices=MODEL_NAMES, default=MODEL_NAMES[1])
    p.add_argument("--run-name")
    p.add_argument("--output", type=Path, help="日志和检查结果目录")
    p.add_argument("--adapter-dir", type=Path, help="只保存 LoRA，不复制基座")
    p.add_argument("--baseline-dir", type=Path,
                   default=ROOT / "results/visualmath/baseline/m3cot/original_test")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int)
    p.add_argument("--steps", type=int, help="覆盖 epochs，单位为 optimizer 更新次数")
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--image-tokens", type=int, default=512)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--val-samples", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--probe-samples", type=int, help="默认 overfit32 测全 32 题，sft500 测 4 道验证题")
    p.add_argument("--probe-max-new-tokens", type=int, default=128)
    p.add_argument("--audit-only", action="store_true", help="只编码和检查 Mask，不加载模型/反向")
    a = p.parse_args()
    if (a.accumulation < 1 or a.lr <= 0 or a.rank < 1 or a.alpha < 1
            or not 0 <= a.dropout < 1 or a.max_length < 64
            or not 64 <= a.image_tokens <= 4096 or not 1 <= a.val_samples <= 112
            or a.eval_every < 1 or a.probe_max_new_tokens < 1):
        p.error("训练参数越界")
    n = 32 if a.mode == "overfit32" else 500
    a.epochs = a.epochs if a.epochs is not None else (16 if n == 32 else 3)
    a.steps = a.steps if a.steps is not None else math.ceil(n / a.accumulation) * a.epochs
    a.probe_samples = a.probe_samples if a.probe_samples is not None else (32 if n == 32 else 4)
    if a.steps < 1 or a.epochs < 1 or not 0 <= a.probe_samples <= (32 if n == 32 else a.val_samples):
        p.error("steps/epochs 必须为正，probe-samples 不能超过探针集合大小")
    name = a.run_name or f"{a.model}_{a.mode}_{datetime.now():%Y%m%d_%H%M%S}"
    if not name.replace("_", "").replace("-", "").replace(".", "").isalnum():
        p.error("run-name 只能包含字母、数字、下划线、点和连字符")
    output = a.output or ROOT / "results/visualmath/sft" / name
    adapter_dir = a.adapter_dir or ROOT / "models/adapters/visualmath" / name
    if (output / "train_log.jsonl").exists() or (adapter_dir / "adapter_config.json").exists():
        raise FileExistsError("已有训练结果；请更换 run-name/output，避免覆盖实验")
    output.mkdir(parents=True, exist_ok=True)
    baseline_digest = (
        require_baseline(a.baseline_dir, a.model)
        if a.mode == "sft500" and not a.audit_only else None
    )
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    # 一、数据：只读 train 和 validation；test 不参与样本选择、Loss 或调参。
    raw_train, raw_val = load_math("train"), load_math("validation")
    check_overlap(raw_train, raw_val)
    processor = AutoProcessor.from_pretrained(ROOT / "models" / a.model, local_files_only=True)
    train, skipped_train = prepare_data(raw_train, n, processor, a)
    val, skipped_val = prepare_data(raw_val, a.val_samples, processor, a)
    config = {
        **vars(a), "output": str(output), "adapter_dir": str(adapter_dir),
        "model_revision": resource_revision(f"Qwen/{a.model}"),
        "baseline_experiment_digest": baseline_digest,
        "target": "final_answer_only", "train_n": n,
        "train_ids": [x.sample_id for x, _ in train],
        "validation_ids": [x.sample_id for x, _ in val],
        "train_sha256": fingerprint([x for x, _ in train]),
        "validation_sha256": fingerprint([x for x, _ in val]),
        "skipped_too_long": {"train": skipped_train, "validation": skipped_val},
        "training_code_sha256": sha256_file(Path(__file__)), **provenance(),
    }
    config = json.loads(json.dumps(config, default=str))
    save_json(output / "run_config.json", config)
    masks = []
    for ex, batch in train[:2]:
        ids, labels = batch["input_ids"][0], batch["labels"][0]
        active = labels != -100
        start = int(active.nonzero()[0])
        masks.append({
            "sample_id": ex.sample_id, "sequence_tokens": len(ids),
            "prompt_tokens": start, "supervised_tokens": int(active.sum()),
            "decoded_target": processor.tokenizer.decode(ids[active]),
            "boundary_tokens": [
                {"id": int(ids[i]), "token": processor.tokenizer.convert_ids_to_tokens(int(ids[i])),
                 "label": int(labels[i])} for i in range(max(0, start - 5), len(ids))
            ],
        })
    save_json(output / "loss_mask.json", masks)
    print(f"{a.mode}: train={len(train)}, validation={len(val)}，仅监督最终答案", flush=True)
    print("Loss Mask：", masks[0]["decoded_target"], flush=True)
    if a.audit_only:
        return

    # 二、模型：LoRA 只挂语言模型的线性层；视觉塔、连接层、原始权重均冻结。
    runner = BaselineModel(a.model, a.device)
    base = runner.model
    targets = [name for name, layer in base.named_modules()
               if isinstance(layer, torch.nn.Linear) and ".language_model." in name
               and name.rsplit(".", 1)[-1] in
               ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")]
    if not targets:
        raise ValueError("没有匹配到语言模型 LoRA 层，停止训练")
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=a.rank, lora_alpha=a.alpha,
        lora_dropout=a.dropout, target_modules=targets, bias="none",
    ))
    runner.model = model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    named = [(k, v) for k, v in model.named_parameters() if v.requires_grad]
    assert named and all("lora_" in k and ".language_model." in k for k, _ in named)
    parameters = [v for _, v in named]
    save_json(output / "lora_parameters.json", {
        "trainable": sum(x.numel() for x in parameters),
        "total": sum(x.numel() for x in model.parameters()),
        "target_modules": targets, "trainable_names": [k for k, _ in named],
    })
    device = model.device
    model.eval()
    with torch.inference_mode():
        causal_loss(model, train[0][1], device, check_builtin=True)
    train_probe = train[:min(32, len(train))]
    before_nll = mean_nll(model, train_probe, device)
    before_val = mean_nll(model, val, device)
    generation_set = train if a.mode == "overfit32" else val
    before_generation = probe_generation(
        runner, generation_set, a.probe_samples, a, output / "before_predictions.jsonl")
    watched = next(v for k, v in named if "lora_B" in k)
    initial_weight = watched.detach().cpu().clone()

    # 三、优化：每个 window 是一次 optimizer step，按该 window 的有效 token 数归一化。
    optimizer = torch.optim.AdamW(parameters, lr=a.lr, weight_decay=0.0)
    warmup = 0 if a.mode == "overfit32" else max(1, a.steps // 20)
    def lr_factor(step):
        """过拟合用常数 LR；500 条实验先预热再余弦下降。"""
        if a.mode == "overfit32":
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, a.steps - warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    stream = repeated_batches(train, a.seed)
    model.train()
    started = time.perf_counter()
    grad_seen = False
    torch.cuda.reset_peak_memory_stats(device)
    with (output / "train_log.jsonl").open("w") as log:
        for step in range(1, a.steps + 1):
            window = [next(stream) for _ in range(a.accumulation)]
            tokens = sum(int((b["labels"][:, 1:] != -100).sum()) for b in window)
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            for batch in window:
                loss_sum, _ = causal_loss(model, batch, device)
                (loss_sum / tokens).backward()
                total_loss += float(loss_sum.detach())
            # LoRA 的 B 初始为 0，因此首步 A 的梯度可能为 0；检查整体梯度而非逐参数。
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
            if not math.isfinite(norm) or not math.isfinite(total_loss):
                raise FloatingPointError("Loss/梯度出现 NaN 或 Inf")
            grad_seen |= norm > 0
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - tick
            row = {
                "step": step, "epoch_equivalent": step * a.accumulation / n,
                "loss": total_loss / tokens, "supervised_tokens": tokens,
                "grad_norm_before_clip": norm, "lr": lr, "seconds": elapsed,
                "supervised_tokens_per_second": tokens / elapsed,
                "peak_vram_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            }
            if step % a.eval_every == 0:
                row["validation_nll"] = mean_nll(model, val, device)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"step {step}/{a.steps} loss={row['loss']:.4f} grad={norm:.4f}", flush=True)

    # 四、检查与保存：训练 Loss、自由生成、参数变化和 adapter 回读分别验证。
    model.eval()
    after_nll = mean_nll(model, train_probe, device)
    after_val = mean_nll(model, val, device)
    after_generation = probe_generation(
        runner, generation_set, a.probe_samples, a, output / "after_predictions.jsonl")
    changed = not torch.equal(initial_weight, watched.detach().cpu())
    model.save_pretrained(adapter_dir, safe_serialization=True)
    processor.save_pretrained(adapter_dir)
    reference_nll = mean_nll(model, train[:1], device)
    # 按部署时的路径重新加载基座和 adapter，核对真正可用的保存产物。
    # 不在现有模型上追加第二个 adapter，避免版本相关的 dtype 转换影响核验。
    restored = BaselineModel(a.model, a.device)
    restored.model = PeftModel.from_pretrained(
        restored.model, adapter_dir, local_files_only=True).eval()
    reloaded_nll = mean_nll(restored.model, train[:1], restored.model.device)
    roundtrip_ok = math.isclose(reference_nll, reloaded_nll, rel_tol=1e-4, abs_tol=1e-5)
    del restored
    result = {
        "mode": a.mode, "optimizer_steps": a.steps, "train_n": n,
        "train_probe_nll_before": before_nll, "train_probe_nll_after": after_nll,
        "validation_nll_before": before_val, "validation_nll_after": after_val,
        "loss_mask_checked": True, "manual_loss_matches_builtin": True,
        "nonzero_finite_gradient": grad_seen, "lora_parameter_changed": changed,
        "adapter_roundtrip_ok": roundtrip_ok,
        "adapter_reference_nll": reference_nll, "adapter_reloaded_nll": reloaded_nll,
        "smoke_passed": bool(grad_seen and changed and roundtrip_ok and after_nll < before_nll),
        "overfit32_passed": (
            after_generation["accuracy_lower_bound"] >= 0.9
            if a.mode == "overfit32" and a.probe_samples == 32 else None
        ),
        "generation_probe_n": a.probe_samples, "generation_max_new_tokens": a.probe_max_new_tokens,
        "generation_before": before_generation, "generation_after": after_generation,
        "optimization_and_checks_seconds": time.perf_counter() - started,
        "adapter_dir": str(adapter_dir),
        "adapter_sha256": {
            x.name: sha256_file(x) for x in adapter_dir.glob("*") if x.is_file()
        },
    }
    save_json(output / "smoke_test.json", result)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("generation_before", "generation_after", "adapter_sha256")},
                     ensure_ascii=False, indent=2))
    if not roundtrip_ok:
        raise RuntimeError("adapter 回读结果不一致，详见 smoke_test.json，先修复再扩展实验")
    del runner, model, base
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
