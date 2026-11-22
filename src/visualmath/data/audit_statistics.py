#!/usr/bin/env python3
"""只读统计 VisualMath 原始 Parquet，保存可复核的 JSON 审计清单。

本脚本不创建训练样本。近似重复仅报告保守的候选，不代表语义去重。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from ..paths import PROJECT_ROOT, RAW_DATA_ROOT
from .audit import image_bytes, split_name


DATASETS = ("M3CoT", "MMK12", "geometry3k", "MathVista", "MathVerse")
IMAGE_COLUMN = {"M3CoT": "image", "MMK12": "image", "geometry3k": "images", "MathVista": "decoded_image", "MathVerse": "image"}
ID_COLUMN = {"M3CoT": "id", "MMK12": "id", "geometry3k": None, "MathVista": "pid", "MathVerse": "sample_index"}
OUT = PROJECT_ROOT / "manifests/data_audit_statistics.json"
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
CHOICE = re.compile(r"[A-E]", re.I)
GEOMETRY = re.compile(r"\b(?:triangle|quadrilateral|circle|angle|parallel|perpendicular|polygon|rectangle|square|radius|diameter|geometry|geometric|area|volume|length|side|vertex|vertices|line segment)\b|\\angle|\\triangle|∠", re.I)
CHART = re.compile(r"\b(?:bar chart|line graph|pie chart|histogram|scatter plot|plot|graph|coordinate plane|function graph)\b", re.I)
TABLE = re.compile(r"\b(?:table|tabular|row|column)\b", re.I)
BLANK = re.compile(r"_{2,}|\b(?:fill in the blank|blank|___)\b|\(\s*\)", re.I)
LABEL = re.compile(r"\b(?:choice|option|answer)\s*(?:is|:|=|as)?\s*\(?([A-E])\)?\b", re.I)
WORDS = re.compile(r"[a-z0-9]+", re.I)


def answer_kind(value: object) -> str:
    """按答案本体粗分；先去掉外层数学定界符，让 $$10$$ 归入数值。"""
    if value is None or not str(value).strip():
        return "missing"
    raw = str(value).strip()
    if CHOICE.fullmatch(raw):
        return "option_letter"
    content = raw
    for marker in ("$$", "$", "\\(", "\\)", "\\[", "\\]"):
        content = content.replace(marker, "")
    content = content.strip()
    if NUMBER.fullmatch(content):
        return "numeric"
    if re.search(r"\\|√|\^|_\{|\d\s*[/+*=-]\s*\d|\{.*\}", content):
        return "formula"
    return "text"


def question_kind(dataset: str, row: dict) -> tuple[str, str]:
    """返回作答形式及依据；无显式类型时只给启发式分类。"""
    explicit = str(row.get("question_type") or "").lower()
    if dataset == "M3CoT" or explicit in ("multi_choice", "multi-choice"):
        return "multiple_choice", "field"
    if dataset == "MMK12" and CHOICE.fullmatch(str(row.get("answer") or "")):
        return "multiple_choice", "answer_structure"
    if dataset in ("MathVista", "MathVerse") and explicit in ("free_form", "free-form"):
        return "short_answer", "field"
    question = str(row.get("question") or row.get("problem") or "")
    if re.search(r"(?:^|\n)\s*[A-D][.:)]\s*\S", question) and len(re.findall(r"(?:^|\n)\s*[A-D][.:)]\s*\S", question)) >= 3:
        return "multiple_choice", "heuristic"
    if BLANK.search(question):
        return "fill_blank", "heuristic"
    return "short_answer", "heuristic"


def visual_kinds(dataset: str, row: dict) -> list[str]:
    """识别视觉内容类别；元数据优先，纯文本关键词仅作粗估。"""
    if dataset == "geometry3k":
        return ["geometry"]
    metadata = row.get("metadata") or {}
    context = str(metadata.get("context") or "") if isinstance(metadata, dict) else ""
    subject = str(metadata.get("subject") or "") if isinstance(metadata, dict) else ""
    topic = str(row.get("topic") or "")
    category = str(row.get("category") or "")
    question = str(row.get("question") or "")
    text = " ".join((context, subject, topic, category, question[:250]))
    kinds = []
    if GEOMETRY.search(text):
        kinds.append("geometry")
    if CHART.search(text) or "chart" in context.lower():
        kinds.append("chart_or_plot")
    if TABLE.search(text):
        kinds.append("table")
    return kinds or ["other_or_unclassified"]


def percentile(values: list[float], percent: float) -> float | None:
    """计算最近秩分位数；没有样本时返回空值。"""
    if not values:
        return None
    ordered = sorted(values)
    return round(float(ordered[min(len(ordered) - 1, math.ceil(percent * len(ordered)) - 1)]), 3)


def normalize_question(value: object) -> str:
    """做保守的大小写及空白归一，不删数字、选项或数学符号。"""
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def simhash(text: str) -> int:
    """对词二元组做 64 位 SimHash，供高相似文本候选检索。"""
    words = WORDS.findall(text)[:160]
    shingles = [" ".join(words[i:i + 2]) for i in range(len(words) - 1)] or words
    weights = [0] * 64
    for shingle in set(shingles):
        value = int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    return sum(1 << bit for bit, weight in enumerate(weights) if weight > 0)


def dhash(image: Image.Image) -> int:
    """生成 64 位水平差分哈希；仅用于寻找可能的近重复图片。"""
    small = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(small.getdata())
    return sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x) for y in range(8) for x in range(8))


def bands(value: int):
    """四段 16 位索引；汉明距离不超过 3 时至少共享一段。"""
    for i in range(4):
        yield i, (value >> (16 * i)) & 0xffff


def image_payloads(value: object) -> list[bytes]:
    """取一行中的所有内嵌图像，不把路径或 URL 当成已成功读取的图片。"""
    if isinstance(value, list):
        return [found for item in value if (found := image_bytes(item))]
    found = image_bytes(value)
    return [found] if found else []


def near_pairs(records: list[dict], kind: str) -> dict:
    """计算近似重复候选；上限防止通用模板/空白图造成组合爆炸。"""
    index: dict[tuple[int, int], list[int]] = defaultdict(list)
    counts = Counter()
    examples = []
    capped_rows = 0
    inspected = 0
    for i, row in enumerate(records):
        signature = row.get("text_simhash" if kind == "question" else "dhash")
        if signature is None:
            continue
        candidates = set()
        for band in bands(signature):
            candidates.update(index[band])
        if len(candidates) > 500:
            capped_rows += 1
            candidates = set(sorted(candidates)[:500])
        for j in candidates:
            old = records[j]
            if row["dataset"] == old["dataset"] and row["split"] == old["split"]:
                continue
            if kind == "question":
                a, b = row["question"], old["question"]
                if a == b or min(len(a), len(b)) < 30 or max(len(a), len(b)) > 1.15 * min(len(a), len(b)):
                    continue
                if (signature ^ old["text_simhash"]).bit_count() > 3:
                    continue
                inspected += 1
                if SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.94:
                    continue
            else:
                if row["image_sha256"] == old["image_sha256"]:
                    continue
                if abs(math.log(row["aspect"] / old["aspect"])) > 0.03:
                    continue
                if (signature ^ old["dhash"]).bit_count() > 3:
                    continue
                inspected += 1
                difference = sum(abs(a - b) for a, b in zip(row["thumb"], old["thumb"])) / len(row["thumb"])
                if difference > 8:
                    continue
            pair = tuple(sorted((f"{row['dataset']}:{row['split']}", f"{old['dataset']}:{old['split']}")))
            counts[" <-> ".join(pair)] += 1
            if len(examples) < 20:
                examples.append({"left": [old["dataset"], old["split"], old["id"]], "right": [row["dataset"], row["split"], row["id"]]})
        for band in bands(signature):
            index[band].append(i)
    return {"pair_counts": dict(counts.most_common()), "examples": examples, "inspected_pairs": inspected, "capped_rows": capped_rows,
            "interpretation": "Conservative LSH candidate count; not exhaustive or a proof of semantic identity."}


def exact_overlaps(records: list[dict], field: str) -> dict:
    """统计相同问题或图像在各来源/划分间的精确重复行对。"""
    groups = defaultdict(list)
    for row in records:
        value = row.get(field)
        if value:
            groups[value].append(row)
    within = Counter()
    cross = Counter()
    examples = []
    for rows in groups.values():
        if len(rows) < 2:
            continue
        by_split = Counter(f"{r['dataset']}:{r['split']}" for r in rows)
        for key, n in by_split.items():
            if n > 1:
                within[key] += n - 1
        items = sorted(by_split.items())
        for i, (left, n_left) in enumerate(items):
            for right, n_right in items[i + 1:]:
                cross[f"{left} <-> {right}"] += n_left * n_right
                if len(examples) < 20:
                    first = next(r for r in rows if f"{r['dataset']}:{r['split']}" == left)
                    second = next(r for r in rows if f"{r['dataset']}:{r['split']}" == right)
                    examples.append({"left": [left, first["id"]], "right": [right, second["id"]]})
    return {"within_split_extra_rows": dict(within.most_common()), "cross_split_row_pairs": dict(cross.most_common()), "examples": examples,
            "count_unit": "within: rows beyond first per identical signature; cross: row pairs"}


def main() -> None:
    """遍历所有已下载 Parquet，解码每张图片，写出可复核统计。"""
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "method": "read-only full scan", "datasets": {}, "duplicates": {}}
    records = []
    for dataset in DATASETS:
        splits = defaultdict(lambda: {"rows": 0, "answer_kinds": Counter(), "answer_markup": 0, "question_forms": Counter(), "question_form_basis": Counter(),
                                      "visual_kinds": Counter(), "domain": Counter(), "topic": Counter(), "category": Counter(), "subject": Counter(),
                                      "metadata_source": Counter(), "metadata_context": Counter(), "rationale_present": 0, "rationale_final_label_match": 0,
                                      "rationale_final_label_mismatch": 0, "rationale_final_label_absent": 0, "rationale_mismatch_ids": [],
                                      "choice_count": Counter(), "invalid_choice_answer": 0, "image_rows": 0, "image_items": 0,
                                      "image_missing_rows": 0, "image_corrupt_rows": 0, "image_width": [], "image_height": [],
                                      "image_aspect": [], "image_pixels": [], "image_formats": Counter(), "image_tiny_items": 0,
                                      "image_extreme_aspect_items": 0, "image_tiny_examples": [], "id_missing": 0,
                                      "row_split_mismatch": 0, "problem_versions": Counter()})
        files = sorted((RAW_DATA_ROOT / dataset).rglob("*.parquet"))
        for path in files:
            split = split_name(dataset, path)
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    stats = splits[split]
                    stats["rows"] += 1
                    identifier = str(row.get(ID_COLUMN[dataset]) or f"{path.name}:row-{stats['rows']}") if ID_COLUMN[dataset] else f"{path.name}:row-{stats['rows']}"
                    if ID_COLUMN[dataset] and row.get(ID_COLUMN[dataset]) in (None, ""):
                        stats["id_missing"] += 1
                    if dataset == "M3CoT" and row.get("split") not in (split, "dev" if split == "validation" else split):
                        stats["row_split_mismatch"] += 1
                    answer = row.get("answer")
                    stats["answer_kinds"][answer_kind(answer)] += 1
                    if answer is not None and ("$" in str(answer) or "\\" in str(answer)):
                        stats["answer_markup"] += 1
                    form, basis = question_kind(dataset, row)
                    stats["question_forms"][form] += 1
                    stats["question_form_basis"][basis] += 1
                    for visual in visual_kinds(dataset, row):
                        stats["visual_kinds"][visual] += 1
                    for field in ("domain", "topic", "category", "subject"):
                        if row.get(field) is not None:
                            stats[field][str(row[field])] += 1
                    metadata = row.get("metadata") or {}
                    if isinstance(metadata, dict):
                        for field, target in (("source", "metadata_source"), ("context", "metadata_context")):
                            if metadata.get(field):
                                stats[target][str(metadata[field])] += 1
                    if row.get("problem_version"):
                        stats["problem_versions"][str(row["problem_version"])] += 1
                    choices = row.get("choices")
                    if dataset == "M3CoT":
                        stats["choice_count"][len(choices or [])] += 1
                        if not CHOICE.fullmatch(str(answer or "")) or ord(str(answer).upper()) - ord("A") >= len(choices or []):
                            stats["invalid_choice_answer"] += 1
                    rationale = str(row.get("rationale") or "").strip()
                    if rationale:
                        stats["rationale_present"] += 1
                        labels = LABEL.findall(rationale[-400:])
                        if not labels:
                            stats["rationale_final_label_absent"] += 1
                        elif labels[-1].upper() == str(answer).upper():
                            stats["rationale_final_label_match"] += 1
                        else:
                            stats["rationale_final_label_mismatch"] += 1
                            if len(stats["rationale_mismatch_ids"]) < 20:
                                stats["rationale_mismatch_ids"].append(identifier)
                    question = normalize_question(row.get("question") or row.get("problem"))
                    record = {"dataset": dataset, "split": split, "id": identifier, "question": question,
                              "question_sha256": hashlib.sha256(question.encode()).hexdigest() if question else None,
                              "text_simhash": simhash(question) if len(question) >= 30 else None,
                              "image_sha256": None, "dhash": None, "thumb": None, "aspect": None}
                    payloads = image_payloads(row.get(IMAGE_COLUMN[dataset]))
                    if not payloads:
                        stats["image_missing_rows"] += 1
                    else:
                        stats["image_rows"] += 1
                        stats["image_items"] += len(payloads)
                        failed = False
                        for index, raw in enumerate(payloads):
                            try:
                                with Image.open(io.BytesIO(raw)) as image:
                                    image.load()
                                    width, height = image.size
                                    if width <= 0 or height <= 0:
                                        raise ValueError("non-positive image dimension")
                                    stats["image_width"].append(width)
                                    stats["image_height"].append(height)
                                    stats["image_aspect"].append(width / height)
                                    stats["image_pixels"].append(width * height)
                                    stats["image_formats"][str(image.format)] += 1
                                    if min(width, height) < 32:
                                        stats["image_tiny_items"] += 1
                                        if len(stats["image_tiny_examples"]) < 20:
                                            stats["image_tiny_examples"].append({"id": identifier, "size": [width, height]})
                                    if max(width / height, height / width) > 5:
                                        stats["image_extreme_aspect_items"] += 1
                                    if index == 0:
                                        record["image_sha256"] = hashlib.sha256(raw).hexdigest()
                                        record["dhash"] = dhash(image)
                                        record["thumb"] = image.convert("L").resize((16, 16), Image.Resampling.BILINEAR).tobytes()
                                        record["aspect"] = width / height
                            except Exception:
                                failed = True
                        if failed:
                            stats["image_corrupt_rows"] += 1
                    records.append(record)
            print(dataset, split, path.name, parquet.metadata.num_rows, flush=True)
        ds_result = {}
        for split, values in sorted(splits.items()):
            for key in ("image_width", "image_height", "image_aspect", "image_pixels"):
                data = values.pop(key)
                values[key + "_summary"] = {"min": min(data) if data else None, "p50": percentile(data, 0.5),
                                             "p95": percentile(data, 0.95), "max": max(data) if data else None}
            ds_result[split] = {key: dict(value) if isinstance(value, Counter) else value for key, value in values.items()}
        report["datasets"][dataset] = {"splits": ds_result, "total_rows": sum(v["rows"] for v in ds_result.values()),
                                       "field_names": list(pq.ParquetFile(files[0]).schema_arrow.names),
                                       "id_field": ID_COLUMN[dataset], "image_field": IMAGE_COLUMN[dataset]}
    report["duplicates"]["exact_question"] = exact_overlaps(records, "question_sha256")
    report["duplicates"]["exact_image_bytes"] = exact_overlaps(records, "image_sha256")
    report["duplicates"]["near_question_candidates"] = near_pairs(records, "question")
    report["duplicates"]["near_image_candidates"] = near_pairs(records, "image")
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
