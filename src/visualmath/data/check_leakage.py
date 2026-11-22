#!/usr/bin/env python3
"""仅生成训练候选与保留集共图的排除清单；不改动原始数据。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from .audit import ROOT, DATA_ROOT, image_bytes, split_name


SOURCES = ("M3CoT", "MMK12", "geometry3k", "MathVista", "MathVerse")


def rows(dataset: str):
    """按原始 parquet 顺序流式返回 split、文件、行号和字段。"""
    for path in sorted((DATA_ROOT / dataset).rglob("*.parquet")):
        if not path.is_file() or ".partial" in path.parts or ".cache" in path.parts:
            continue
        split = split_name(dataset, path)
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                yield split, str(path.relative_to(ROOT)), offset, row
                offset += 1


def hash_image(row: dict) -> str | None:
    """优先读取内嵌图像字节，返回 SHA256。"""
    raw = next((found for key in ("image", "images", "decoded_image") if (found := image_bytes(row.get(key)))), None)
    return hashlib.sha256(raw).hexdigest() if raw else None


def is_candidate(dataset: str, split: str, row: dict) -> bool:
    """仅把允许训练的数学 train 行作为排除候选。"""
    if split != "train":
        return False
    if dataset == "M3CoT":
        return row.get("domain") == "mathematics"
    if dataset == "MMK12":
        return row.get("subject") == "math"
    return dataset == "geometry3k"


def is_holdout(dataset: str, split: str) -> bool:
    """定义所有不能与候选训练图片共用的保留划分。"""
    if dataset in ("MathVista", "MathVerse"):
        return split.startswith("testmini")
    return split in ("test", "validation")


def main() -> None:
    """先索引保留图片，再扫描候选训练行并记录所有匹配。"""
    holdout_by_hash: dict[str, set[str]] = defaultdict(set)
    for dataset in SOURCES:
        for split, _, _, row in rows(dataset):
            if not is_holdout(dataset, split):
                continue
            digest = hash_image(row)
            if digest:
                holdout_by_hash[digest].add(f"{dataset}:{split}")
    exclusions = []
    candidate_counts = Counter()
    excluded_counts = Counter()
    for dataset in SOURCES[:3]:
        for split, file, row_index, row in rows(dataset):
            if not is_candidate(dataset, split, row):
                continue
            candidate_counts[dataset] += 1
            digest = hash_image(row)
            if digest and digest in holdout_by_hash:
                excluded_counts[dataset] += 1
                exclusions.append({
                    "dataset": dataset, "split": split, "file": file, "row_index": row_index,
                    "id": row.get("id"), "image_sha256": digest,
                    "matches": sorted(holdout_by_hash[digest]),
                })
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rule": "exclude math training rows whose embedded image SHA256 occurs in any original validation/dev/test or MathVista/MathVerse testmini split",
        "candidate_counts": dict(candidate_counts),
        "excluded_counts": dict(excluded_counts),
        "remaining_counts": {key: candidate_counts[key] - excluded_counts[key] for key in candidate_counts},
        "exclusions": exclusions,
        "limitations": "Exact byte hashes do not detect resized/re-encoded images or paraphrased questions; manual and perceptual review is still required.",
    }
    output = ROOT / "manifests/visualmath_exclusions.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"候选 {dict(candidate_counts)}；排除 {dict(excluded_counts)}；记录 {len(exclusions)} 条")


if __name__ == "__main__":
    main()
