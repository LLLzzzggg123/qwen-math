#!/usr/bin/env python3
"""M3CoT 数学基线：原始 2B/4B、同题有图/去图、逐题预测和人工复核。

在项目根目录用 envs/vlm-train/bin/python 运行。本文件也向 train_sft.py
提供相同的数据读取和输入协议，避免训练与评测使用不同的文字选项。
"""

from __future__ import annotations

import argparse
import base64
import csv
import gc
import hashlib
import html
import importlib.metadata
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq
from PIL import Image

from src.visualmath.eval.baseline import (
    Example, PROMPT_INSTRUCTION, paired_vision_delta, summarize_rows,
)
from src.visualmath.eval.baseline_runner import (
    BaselineModel, MODEL_NAMES, read_jsonl, resource_revision, sha256_file,
    write_review_queue,
)

PROTOCOL = ROOT / "configs/visualmath/inference/m3cot_baseline_v1.json"
# 固定说明来自开发题中发现的两层选项问题；不包含任何题目的正确答案。
CHOICE_NOTE = (
    "\nReturn the letter of the TEXT choices listed below. If the image also "
    "contains choices, map the image choice to the corresponding TEXT choice."
)


def save_json(path: Path, value: object) -> None:
    """保存可读 JSON；配置、样本 ID 和指标都用同一种格式落盘。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_math(split: str) -> list[Example]:
    """读取一个原始划分，只保留带图数学题，train 应用现有泄漏排除表。

    train/validation/test 分别为 812/112/241 条。answer 是文字选项字母，
    例如文字 D 的内容可能是“图片里的 B”；不能把图片 B 直接当作标签。
    这里仅使用最终答案，不将尚未逐题审核的 rationale 当作 SFT 目标。
    """
    if split not in ("train", "validation", "test"):
        raise ValueError(f"未知划分：{split}")
    exclusions = json.loads((ROOT / "manifests/visualmath_exclusions.json").read_text())
    excluded = {
        (x["file"], x["row_index"]) for x in exclusions["exclusions"]
        if x["dataset"] == "M3CoT" and x["split"] == "train"
    }
    result = []
    paths = sorted((ROOT / "datasets/raw/visualmath/M3CoT/data").glob(f"{split}-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"M3CoT 缺少 {split} Parquet")
    for path in paths:
        relative = str(path.relative_to(ROOT))
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for index, row in enumerate(batch.to_pylist(), start=offset):
                if row["domain"] != "mathematics":
                    continue
                if split == "train" and (relative, index) in excluded:
                    continue
                image = (row["image"] or {}).get("bytes")
                choices = tuple(str(x) for x in row["choices"])
                answer = str(row["answer"]).strip().upper()
                if not image or answer not in [chr(65 + i) for i in range(len(choices))]:
                    raise ValueError(f"缺图或选项标签无效：{row['id']}")
                with Image.open(io.BytesIO(image)) as opened:
                    opened.verify()
                result.append(Example(
                    sample_id=f"m3cot:{row['id']}", source=f"M3CoT_math_{split}",
                    split=split, original_file=relative, row_index=index,
                    question=str(row["question"]) + CHOICE_NOTE, choices=choices,
                    gold=answer, question_type="choice", answer_type="option_letter",
                    visual_group=str(row["topic"]), source_origin="M3CoT",
                    problem_index=None, problem_version=None, unit=None, precision=None,
                    image_bytes=bytes(image),
                ))
            offset += batch.num_rows
    if not result or len({x.sample_id for x in result}) != len(result):
        raise ValueError(f"{split} 为空或原始 ID 重复")
    return sorted(result, key=lambda x: x.sample_id)


def fingerprint(examples: list[Example]) -> str:
    """固定具体题目、选项、标签和图片，而不只是记录一个样本数量。"""
    text = json.dumps([x.public_metadata() for x in examples], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def check_overlap(left: list[Example], right: list[Example]) -> None:
    """拒绝跨划分共图；精确字节检查不能代替近似重复的人工审查。"""
    shared = {x.image_sha256 for x in left} & {x.image_sha256 for x in right}
    if shared:
        raise ValueError(f"{left[0].split}/{right[0].split} 有 {len(shared)} 种共图，先审计再运行")


def provenance() -> dict:
    """记录资源版本、实际执行代码和已有环境锁，便于重建实验。"""
    paths = [Path(__file__), ROOT / "src/visualmath/eval/baseline.py",
             ROOT / "src/visualmath/eval/baseline_runner.py",
             ROOT / "manifests/vlm-train-pip-freeze.txt"]
    return {
        "dataset_revision": resource_revision("LightChen2333/M3CoT"),
        "code_and_lock_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        "prompt_sha256": hashlib.sha256((PROMPT_INSTRUCTION + CHOICE_NOTE).encode()).hexdigest(),
        "python": sys.version.split()[0],
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft")},
    }


def write_report(output: Path, report: Path, examples: list[Example], review_n: int) -> None:
    """从落盘预测统计指标，并生成保留人工填写结果的 CSV 和可看图 HTML。"""
    configs = json.loads((output / "experiment.json").read_text())
    summaries, rows_by_key = [], {}
    for path in sorted(output.glob("*.jsonl")):
        rows = read_jsonl(path)
        if not rows:
            continue
        if len({x["sample_id"] for x in rows}) != len(rows):
            raise ValueError(f"预测 ID 重复：{path}")
        if not {x["sample_id"] for x in rows} <= {x.sample_id for x in examples}:
            raise ValueError(f"预测题目不属于当前划分：{path}")
        if any(x["experiment_digest"] != configs["digest"] for x in rows):
            raise ValueError(f"预测与当前协议不一致：{path}")
        key = (rows[0]["model_name"], rows[0]["condition"])
        metrics = summarize_rows(rows)
        save_json(path.with_suffix(".summary.json"), {
            "metrics": metrics, "rows_sha256": sha256_file(path),
            "experiment_digest": configs["digest"],
        })
        summaries.append((key, metrics))
        rows_by_key[key] = rows
    lines = [
        "# M3CoT 数学基线报告", "",
        f"划分：{configs['split']}，完整题数：{len(examples)}。标签是文字外层选项。",
        f"生成设置：贪婪生成，max_new_tokens={configs['protocol']['max_new_tokens']}，"
        f"batch_size={configs['protocol']['batch_size']}，"
        f"image_token_budget={configs['protocol']['image_token_budget']}。",
        "本项目使用固定 FINAL_ANSWER 严格解析；不是官方评测成绩。",
        "格式失败及截断后未得到合法答案均计错；触及长度上限但已有合法答案时仍按答案判分。",
        "批量生成的秒/题为批次总耗时均分，反映摊销成本，不是单请求独立时延。",
        "人工复核不修改原始预测或主分数。",
        f"协议与样本清单：{output / 'experiment.json'}", "",
        "| 模型 | 输入 | 已完成/应完成 | 正确率 | 解析率 | 截断率 | 输出均值/P50/P95 | 秒/题 | Peak GiB |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for (model, condition), m in summaries:
        lines.append(
            f"| {model} | {condition} | {m['n']}/{len(examples)} | "
            f"{m['accuracy_lower_bound']:.2%} | {m['parse_success_rate']:.2%} | "
            f"{m['truncation_rate']:.2%} | {m['generated_tokens_mean']}/"
            f"{m['generated_tokens_p50']}/{m['generated_tokens_p95']} | "
            f"{m['mean_seconds_per_question']} | {m['peak_vram_gib']} |"
        )
    for model in configs["models"]:
        image = rows_by_key.get((model, "image_text"))
        text = rows_by_key.get((model, "text_only"))
        if image and text and {x["sample_id"] for x in image} == {x["sample_id"] for x in text}:
            delta = paired_vision_delta(image, text)["overall"]["delta_vision_lower_bound"]
            lines += ["", f"{model} 同题视觉增益：{delta:+.2%}（有图 − 去图）。"]
    complete = {k for k, rows in rows_by_key.items() if len(rows) == len(examples)}
    expected = {(m, c) for m in configs["models"] for c in configs["conditions"]}
    lines += ["", f"完整组合：{len(complete & expected)}/{len(expected)}。"]
    csv_path = output / "error_review.csv"
    image_paths = [output / f"{model}__image_text.jsonl" for model in configs["models"]]
    image_paths = [p for p in image_paths if p.exists()]
    # 已填写的人工标签永远保留；新增组合后可另存 CSV 再重新抽样。
    if image_paths and not csv_path.exists():
        write_review_queue(image_paths, csv_path, max_rows=review_n)
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            review = list(csv.DictReader(f))
        by_id = {x.sample_id: x for x in examples}
        cards = ["<meta charset='utf-8'><title>M3CoT 错题复核</title>",
                 "<p>对照图片、两层选项和完整回答，在 error_review.csv 中填写 "
                 "manual_error_type、manual_correct、evidence。</p>"]
        for row in review:
            ex = by_id[row["sample_id"]]
            with Image.open(io.BytesIO(ex.image_bytes)) as opened:
                mime = Image.MIME[opened.format]
            image_url = f"data:{mime};base64,{base64.b64encode(ex.image_bytes).decode()}"
            cards += [
                f"<hr><h3>{html.escape(ex.sample_id)} / {html.escape(row['model_name'])}</h3>",
                f"<img style='max-width:800px;width:100%' src='{image_url}'>",
                f"<pre style='white-space:pre-wrap'>{html.escape(ex.question)}\n" +
                html.escape("\n".join(f"{chr(65+i)}. {x}" for i, x in enumerate(ex.choices))) +
                f"\n文字标准答案：{ex.gold}\n模型答案：{html.escape(row['extracted_answer'])}\n" +
                html.escape(row["raw_output"]) + "</pre>",
            ]
        (output / "error_review.html").write_text("\n".join(cards))
        filled = sum(bool(x["manual_error_type"]) for x in review)
        lines += ["", f"人工复核：{filled}/{len(review)} 已填写。看图入口：{output / 'error_review.html'}",
                  "分类可用 visual_recognition、visual_relation、math_reasoning、calculation、"
                  "option_mapping、format_error、output_truncated、uncertain。"]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print("报告：", report)


def main() -> None:
    """先锁定协议和题目，再逐模型、逐条件推理；同一配置可断点续跑。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--conditions", nargs="+", choices=("image_text", "text_only"),
                   default=["image_text", "text_only"])
    p.add_argument("--limit", type=int, help="仅 validation 调试允许取少量题")
    p.add_argument("--adapter", type=Path, help="SFT 后加载 LoRA；必须只选一个对应基座模型")
    p.add_argument("--tag", default="original")
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    p.add_argument("--max-new-tokens", type=int, help="覆盖最大输出长度，记录为独立协议；1..16384")
    p.add_argument("--batch-size", type=int, help="覆盖每次同时生成的题数；1..32")
    p.add_argument("--device", default="auto")
    p.add_argument("--review-count", type=int, default=20)
    p.add_argument("--prepare-only", action="store_true", help="检查数据和实验配置，不加载模型")
    p.add_argument("--review-only", action="store_true", help="只汇总已保存预测，不加载模型")
    a = p.parse_args()
    if not a.tag.replace("_", "").replace("-", "").isalnum():
        p.error("tag 只允许字母、数字、下划线和连字符")
    if a.limit is not None and (a.split == "test" or a.limit < 1):
        p.error("test 必须跑完整 241 题；limit 只用于 validation")
    if a.review_count < 1:
        p.error("review-count 必须为正数")
    if a.adapter and (len(a.models) != 1 or a.tag == "original"):
        p.error("adapter 评测必须指定一个 --models 和新的 --tag，例如 sft500")
    protocol = json.loads(a.protocol.read_text())
    original_settings = (protocol["max_new_tokens"], protocol["batch_size"])
    if a.max_new_tokens is not None:
        protocol["max_new_tokens"] = a.max_new_tokens
    if a.batch_size is not None:
        protocol["batch_size"] = a.batch_size
    if (protocol["do_sample"] is not False or not 1 <= protocol["batch_size"] <= 32
            or not 1 <= protocol["max_new_tokens"] <= 16384
            or not 64 <= protocol["image_token_budget"] <= 4096):
        p.error("要求贪婪生成；batch-size=1..32，max-new-tokens=1..16384，图片预算=64..4096")
    if original_settings != (protocol["max_new_tokens"], protocol["batch_size"]):
        # 原始协议文件保持不变；新参数写进实验摘要，避免与旧结果混用。
        protocol["protocol_id"] += f"-out{protocol['max_new_tokens']}-batch{protocol['batch_size']}"
    if protocol["prompt_sha256"] != hashlib.sha256((PROMPT_INSTRUCTION + CHOICE_NOTE).encode()).hexdigest():
        raise ValueError("输入说明已变动，请先在 validation 确定新协议")
    examples = load_math(a.split)
    train = load_math("train")
    check_overlap(train, examples)
    if a.split == "test":
        check_overlap(load_math("validation"), examples)
        if len(examples) != protocol["test_n"]:
            raise ValueError("test 题数与固定协议不符")
    if a.limit:
        examples = sorted(examples, key=lambda x: hashlib.sha256(
            f"{protocol['seed']}|{x.sample_id}".encode()).digest())[:a.limit]
    output = a.output or ROOT / f"results/visualmath/baseline/m3cot/{a.tag}_{a.split}"
    report = a.report or ROOT / "reports" / (
        "baseline_report.md" if a.tag == "original" and a.split == "test"
        else f"{a.tag}_{a.split}_baseline_report.md"
    )
    adapter_hashes = {}
    if a.adapter:
        from peft import PeftConfig
        cfg = PeftConfig.from_pretrained(a.adapter, local_files_only=True)
        if Path(cfg.base_model_name_or_path).name != a.models[0]:
            raise ValueError("adapter 记录的基座与 --models 不一致")
        adapter_hashes = {x.name: sha256_file(x) for x in a.adapter.glob("*") if x.is_file()}
    experiment = {
        "protocol": protocol, "split": a.split, "models": a.models, "conditions": a.conditions,
        "sample_ids": [x.sample_id for x in examples], "samples_sha256": fingerprint(examples),
        "model_revisions": {m: resource_revision(f"Qwen/{m}") for m in a.models},
        "device_requested": a.device, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "adapter_sha256": adapter_hashes, **provenance(),
    }
    experiment["digest"] = hashlib.sha256(json.dumps(experiment, sort_keys=True).encode()).hexdigest()
    config_path = output / "experiment.json"
    if config_path.exists() and json.loads(config_path.read_text()) != experiment:
        raise ValueError("该目录已有不同协议/样本/代码的结果，请另选 --output")
    save_json(config_path, experiment)
    print(f"来源：M3CoT 数学 {a.split}，{len(examples)} 题，{len(a.models)*len(a.conditions)} 个组合")
    print(f"最大输出：{protocol['max_new_tokens']} Token；Batch Size：{protocol['batch_size']}", flush=True)
    if a.prepare_only:
        return
    if not a.review_only:
        import torch
        torch.manual_seed(protocol["seed"])
        for model in a.models:
            runner = None
            for condition in a.conditions:
                path = output / f"{model}__{condition}.jsonl"
                old = read_jsonl(path)
                ids = {x["sample_id"] for x in old}
                if (len(ids) != len(old) or not ids <= set(experiment["sample_ids"])
                        or any(x["experiment_digest"] != experiment["digest"] for x in old)):
                    raise ValueError(f"已有预测重复或不属于当前实验：{path}")
                pending = [x for x in examples if x.sample_id not in ids]
                if pending and runner is None:
                    runner = BaselineModel(model, a.device)
                    if a.adapter:
                        from peft import PeftModel
                        runner.model = PeftModel.from_pretrained(
                            runner.model, a.adapter, local_files_only=True).eval()
                with path.open("a") as f:
                    # 逐批生成，最后一批可以不足 batch_size；每题仍独立解析和落盘。
                    # BaselineModel 使用左侧 Padding，并将各题输出裁到其第一个 EOS。
                    for start in range(0, len(pending), protocol["batch_size"]):
                        batch = pending[start:start + protocol["batch_size"]]
                        rows = runner.generate_batch(
                            batch, condition=condition,
                            image_token_budget=protocol["image_token_budget"],
                            max_new_tokens=protocol["max_new_tokens"],
                        )
                        if len(rows) != len(batch) or any(
                                row["sample_id"] != ex.sample_id for row, ex in zip(rows, batch)):
                            raise ValueError("批量生成的题数或题目顺序不匹配，拒绝写入")
                        for row in rows:
                            row.update(experiment_digest=experiment["digest"],
                                       max_new_tokens=protocol["max_new_tokens"],
                                       image_token_budget=protocol["image_token_budget"],
                                       configured_batch_size=protocol["batch_size"],
                                       actual_batch_size=len(batch),
                                       timing_basis="amortized_batch_time")
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        completed = len(old) + start + len(batch)
                        print(f"{model} / {condition}: {completed}/{len(examples)} "
                              f"(batch={len(batch)})", flush=True)
            del runner
            gc.collect()
            torch.cuda.empty_cache()
    write_report(output, report, examples, a.review_count)


if __name__ == "__main__":
    main()
