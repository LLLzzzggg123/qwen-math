#!/usr/bin/env python3
"""只读检查 VisualMath 原始 parquet 的字段、图像、答案和精确重叠。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from ..paths import PROJECT_ROOT, RAW_DATA_ROOT

ROOT = PROJECT_ROOT
DATA_ROOT = RAW_DATA_ROOT
OUT = Path(os.environ.get("VISUALMATH_AUDIT_OUT", ROOT / "manifests/visualmath_data_audit.json"))
DATASETS = ("M3CoT", "MMK12", "geometry3k", "MathVista", "MathVerse")
QUESTION_KEYS = ("question", "prompt", "problem", "query")
ANSWER_KEYS = ("answer", "response", "final_answer", "label")
RATIONALE_KEYS = ("rationale", "solution", "reasoning", "analysis", "explanation")


def normalized_text(value: object) -> str:
    """为精确文本重叠检测做大小写和空白归一；不声称识别改写题。"""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def first_value(row: dict, keys: tuple[str, ...]) -> object:
    """取得一行中第一个存在且非空的候选字段。"""
    for key in keys:
        if key in row and row[key] not in (None, "", []):
            return row[key]
    return None


def image_bytes(value: object) -> bytes | None:
    """识别 Hugging Face Image 常见的 bytes/path 结构；不处理远程 URL。"""
    if isinstance(value, bytes):
        return value
    if isinstance(value, dict):
        for key in ("bytes", "data"):
            if isinstance(value.get(key), bytes):
                return value[key]
    if isinstance(value, list):
        for item in value:
            found = image_bytes(item)
            if found:
                return found
    return None


def split_name(dataset: str, path: Path) -> str:
    """从原始文件名推断 split，保留 testmini 与 text_only 的区别。"""
    name = path.name.casefold()
    for label in ("testmini_text_only", "testmini", "validation", "train", "test"):
        if label in name:
            return label
    return "unknown"


def answer_format(value: object) -> str:
    """粗分答案字符串形式，供数据筛选设计；不用于判分。"""
    answer = str(value).strip()
    if re.fullmatch(r"[A-E]", answer, flags=re.I):
        return "choice_letter"
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", answer):
        return "plain_number"
    if "\\" in answer or "$" in answer:
        return "latex_or_math_markup"
    return "other_text"


def main() -> None:
    """流式读取所有 parquet；输出汇总与哈希交集，不改动原始数据。"""
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "datasets": {}, "overlaps": []}
    signatures: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    selected = tuple(sys.argv[1:]) or DATASETS
    unknown = set(selected) - set(DATASETS)
    if unknown:
        raise SystemExit(f"未知数据集：{sorted(unknown)}")
    for dataset in selected:
        folder = DATA_ROOT / dataset
        files = sorted(path for path in folder.rglob("*.parquet") if path.is_file() and ".partial" not in path.parts and ".cache" not in path.parts)
        dataset_report = {"files": [], "total_rows": 0, "field_types": {}, "answer_examples": [], "answer_format_counts": Counter(), "answer_format_by_split": defaultdict(Counter), "answer_type_field_counts": Counter(), "question_type_field_counts": Counter(), "image_examples": [], "image_missing_example_ids": [], "image_decode_ok_rows": 0, "image_decode_failures": [], "rationale_nonempty": 0, "rationale_fields": Counter(), "category_counts": Counter(), "domain_counts": Counter(), "domain_by_split": defaultdict(Counter), "subject_counts": Counter(), "subject_by_split": defaultdict(Counter), "split_field_counts": Counter(), "problem_version_counts": Counter(), "problem_index_unique": 0, "answer_nonempty": 0, "image_embedded_rows": 0}
        image_ok = 0
        problem_indexes = set()
        for path in files:
            parquet = pq.ParquetFile(path)
            split = split_name(dataset, path)
            field_types = {field.name: str(field.type) for field in parquet.schema_arrow}
            dataset_report["field_types"].update(field_types)
            file_record = {"path": str(path.relative_to(ROOT)), "split": split, "rows": parquet.metadata.num_rows, "fields": field_types}
            dataset_report["files"].append(file_record)
            dataset_report["total_rows"] += parquet.metadata.num_rows
            for batch in parquet.iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    question = normalized_text(first_value(row, QUESTION_KEYS))
                    if question:
                        signatures[(dataset, split)]["question"].add(hashlib.sha256(question.encode()).hexdigest())
                    for key in ("id", "image_id", "problem_index"):
                        if row.get(key) is not None:
                            signatures[(dataset, split)][key].add(hashlib.sha256(str(row[key]).encode()).hexdigest())
                    answer = first_value(row, ANSWER_KEYS)
                    if answer is not None:
                        dataset_report["answer_nonempty"] += 1
                        dataset_report["answer_format_counts"][answer_format(answer)] += 1
                        dataset_report["answer_format_by_split"][split][answer_format(answer)] += 1
                    if answer is not None and len(dataset_report["answer_examples"]) < 3:
                        dataset_report["answer_examples"].append(str(answer)[:300])
                    for key in RATIONALE_KEYS:
                        if normalized_text(row.get(key)):
                            dataset_report["rationale_fields"][key] += 1
                            dataset_report["rationale_nonempty"] += 1
                            break
                    if row.get("category") is not None:
                        dataset_report["category_counts"][str(row["category"])] += 1
                    if row.get("domain") is not None:
                        dataset_report["domain_counts"][str(row["domain"])] += 1
                        dataset_report["domain_by_split"][split][str(row["domain"])] += 1
                    if row.get("subject") is not None:
                        dataset_report["subject_counts"][str(row["subject"])] += 1
                        dataset_report["subject_by_split"][split][str(row["subject"])] += 1
                    if row.get("split") is not None:
                        dataset_report["split_field_counts"][str(row["split"])] += 1
                    if row.get("problem_version") is not None:
                        dataset_report["problem_version_counts"][str(row["problem_version"])] += 1
                    if row.get("problem_index") is not None:
                        problem_indexes.add(str(row["problem_index"]))
                    if row.get("answer_type") is not None:
                        dataset_report["answer_type_field_counts"][str(row["answer_type"])] += 1
                    if row.get("question_type") is not None:
                        dataset_report["question_type_field_counts"][str(row["question_type"])] += 1
                    raw = next((found for key in ("image", "images", "decoded_image") if (found := image_bytes(row.get(key)))), None)
                    if raw:
                        dataset_report["image_embedded_rows"] += 1
                        image_hash = hashlib.sha256(raw).hexdigest()
                        signatures[(dataset, split)]["image"].add(image_hash)
                        if question:
                            signatures[(dataset, split)]["question_image"].add(hashlib.sha256((question + image_hash).encode()).hexdigest())
                        verified = False
                        try:
                            with Image.open(io.BytesIO(raw)) as image:
                                image.verify()
                            dataset_report["image_decode_ok_rows"] += 1
                            verified = True
                        except Exception as error:
                            if len(dataset_report["image_decode_failures"]) < 10:
                                dataset_report["image_decode_failures"].append({"id": str(first_value(row, ("id", "sample_index", "problem_index", "question", "problem")))[:120], "error": str(error)[:160]})
                        if verified and image_ok < 3:
                            with Image.open(io.BytesIO(raw)) as image:
                                image.load()
                                shape = [image.width, image.height]
                                kind = image.format
                            dataset_report["image_examples"].append({"file": path.name, "sha256": image_hash, "size": shape, "format": kind})
                            image_ok += 1
                    elif len(dataset_report["image_missing_example_ids"]) < 10:
                        dataset_report["image_missing_example_ids"].append(str(first_value(row, ("id", "sample_index", "problem_index", "question", "problem")))[:120])
        dataset_report["rationale_fields"] = dict(dataset_report["rationale_fields"])
        dataset_report["category_counts"] = dict(dataset_report["category_counts"])
        dataset_report["domain_counts"] = dict(dataset_report["domain_counts"])
        dataset_report["domain_by_split"] = {key: dict(value) for key, value in dataset_report["domain_by_split"].items()}
        dataset_report["subject_counts"] = dict(dataset_report["subject_counts"])
        dataset_report["subject_by_split"] = {key: dict(value) for key, value in dataset_report["subject_by_split"].items()}
        dataset_report["split_field_counts"] = dict(dataset_report["split_field_counts"])
        dataset_report["problem_version_counts"] = dict(dataset_report["problem_version_counts"])
        dataset_report["answer_format_counts"] = dict(dataset_report["answer_format_counts"])
        dataset_report["answer_format_by_split"] = {key: dict(value) for key, value in dataset_report["answer_format_by_split"].items()}
        dataset_report["answer_type_field_counts"] = dict(dataset_report["answer_type_field_counts"])
        dataset_report["question_type_field_counts"] = dict(dataset_report["question_type_field_counts"])
        dataset_report["problem_index_unique"] = len(problem_indexes)
        report["datasets"][dataset] = dataset_report
        print(f"{dataset}: {dataset_report['total_rows']} rows, {len(files)} parquet, decoded {image_ok} images", flush=True)

    keys = sorted(signatures)
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            if left[0] == right[0] and left[1] == right[1]:
                continue
            record = {"left": list(left), "right": list(right)}
            for method in ("question", "image", "question_image"):
                record[method] = len(signatures[left][method] & signatures[right][method])
            if left[0] == right[0]:
                for method in ("id", "image_id", "problem_index"):
                    record[method] = len(signatures[left][method] & signatures[right][method])
            if any(record[m] for m in ("question", "image", "question_image")) or any(record.get(m, 0) for m in ("id", "image_id", "problem_index")):
                report["overlaps"].append(record)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
