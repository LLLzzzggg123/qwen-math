"""为下一轮实验注册完整 context 的 M3CoT v2；v1 数据保持不变。

运行：envs/vlm-train/bin/python -m src.visualmath.data.register_m3cot_v2
训练/验证与 test 分开注册，只读取原始数学划分，不启动模型或训练。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from scripts.visualmath.baseline_m3cot import ROOT, check_overlap, load_math
from src.visualmath.data.convert_sft import convert_records, read_rationales, save_json, sha256_file
from src.visualmath.eval.baseline import PROMPT_INSTRUCTION
from src.visualmath.eval.baseline_runner import resource_revision

TRAIN_OUTPUT = ROOT / "datasets/processed/visualmath/sft/llamafactory_cot_v2"
TEST_OUTPUT = ROOT / "datasets/processed/visualmath/eval/llamafactory_v2"


def read_originals(examples: list) -> dict:
    """按原始文件和行号回读全部字段，防止读取器中间结构漏传元数据。"""
    result = {}
    for relative in sorted({x.original_file for x in examples}):
        needed = {x.row_index: x for x in examples if x.original_file == relative}
        offset = 0
        for batch in pq.ParquetFile(ROOT / relative).iter_batches(batch_size=64):
            for index, row in enumerate(batch.to_pylist(), offset):
                if index in needed:
                    example = needed[index]
                    if row["id"] != example.sample_id.split(":", 1)[1] or row["answer"] != example.gold:
                        raise ValueError(f"原始身份或答案不匹配：{example.sample_id}")
                    result[example.sample_id] = row
            offset += batch.num_rows
    if len(result) != len(examples):
        raise ValueError("未能回读全部原始行")
    return result


def build_records(examples: list, stage: Path, output: Path, originals: dict) -> list:
    """保留原始字段，非空 context 加到题目前；推理、选项和图片沿用 v1。"""
    rationales = read_rationales(examples)
    records = convert_records(examples, stage, output, rationales, "rationale")
    for rec in records:
        raw = originals[rec["id"]]
        prefix = "<image>\n" + PROMPT_INSTRUCTION
        user = rec["messages"][0]["content"]
        if not user.startswith(prefix):
            raise ValueError("共用 Prompt 前缀发生变化，需要重新审查 v2 构造方式")
        if raw["context"] and str(raw["context"]).strip():
            user = prefix + "\n\nContext:\n" + raw["context"] + user[len(prefix):]
        # 所有原始非图像字段直接保留；id/split 另保留原始值，避免覆盖规范化定位信息。
        for key, value in raw.items():
            if key not in ("id", "split", "image"):
                rec[key] = value
        rec.update(raw_split=raw["split"], data_version="m3cot-context-v2",
                   usage="evaluation_only" if rec["split"] == "test" else rec["split"],
                   original_image={"path": raw["image"].get("path"),
                                   "num_bytes": len(raw["image"]["bytes"]),
                                   "sha256": rec["image_sha256"]})
        rec["messages"][0]["content"] = user
    return records


def registry(records: dict) -> dict:
    """使用 LlamaFactory 原生 ShareGPT 列映射，不把 test 加入训练注册表。"""
    return {name: {
        "file_name": name + ".json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content",
                 "user_tag": "user", "assistant_tag": "assistant"},
    } for name in records}


def main() -> None:
    """校验原始数学样本和共图边界，写入新目录并记录版本及哈希。"""
    for output in (TRAIN_OUTPUT, TEST_OUTPUT):
        if output.exists():
            raise FileExistsError(f"拒绝覆盖现有数据：{output}")
    splits = {s: load_math(s) for s in ("train", "validation", "test")}
    if {s: len(rows) for s, rows in splits.items()} != {"train": 812, "validation": 112, "test": 241}:
        raise ValueError("数学划分发生变化，请重新核对样本数")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        check_overlap(splits[left], splits[right])
    examples = [x for rows in splits.values() for x in rows]
    originals = read_originals(examples)
    source_hashes = {p: sha256_file(ROOT / p) for p in sorted({x.original_file for x in examples})}
    with tempfile.TemporaryDirectory(prefix=".m3cot-v2-", dir=ROOT / "datasets/processed/visualmath") as tmp:
        pending = []
        for label, output, selected in (("sft", TRAIN_OUTPUT, ("train", "validation")),
                                         ("eval", TEST_OUTPUT, ("test",))):
            stage = Path(tmp) / label
            stage.mkdir()
            datasets = {f"m3cot_math_cot_v2_{s}": build_records(splits[s], stage, output, originals)
                        for s in selected}
            for name, rows in datasets.items():
                save_json(stage / (name + ".json"), rows)
            save_json(stage / "dataset_info.json", registry(datasets))
            save_json(stage / "manifest.json", {
                "dataset": "LightChen2333/M3CoT", "revision": resource_revision("LightChen2333/M3CoT"),
                "data_version": "m3cot-context-v2", "splits": list(selected),
                "changes_from_v1": ["include nonempty context in input", "preserve original metadata"],
                "reference": "original rationale + FINAL_ANSWER: original outer answer",
                "source_sha256": source_hashes,
                "code_sha256": {str(Path(__file__).resolve().relative_to(ROOT)): sha256_file(Path(__file__))},
                "context_nonempty": {s: sum(bool(originals[x.sample_id]["context"] and
                    str(originals[x.sample_id]["context"]).strip()) for x in splits[s]) for s in selected},
                "datasets": {name: {"count": len(rows), "ids": [r["id"] for r in rows]}
                             for name, rows in datasets.items()},
                "original_fields_preserved": True, "image_bytes_preserved": True,
                "exact_cross_split_image_overlap": 0, "near_duplicate_review_complete": False,
                "usage_enforced_by_framework": False,
                "files_sha256": {str(p.relative_to(stage)): sha256_file(p)
                                 for p in sorted(stage.rglob("*")) if p.is_file()},
            })
            pending.append((stage, output))
        if any(sha256_file(ROOT / p) != digest for p, digest in source_hashes.items()):
            raise ValueError("原始文件在转换期间变化，拒绝发布")
        for stage, output in pending:
            output.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(output)
            print(f"已注册：{output}")
    print("812 train / 112 validation / 241 test；非空 context 为 3 / 0 / 4；未训练。")


if __name__ == "__main__":
    main()
