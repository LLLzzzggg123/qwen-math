"""将 M3CoT 数学 train/validation 注册为 LlamaFactory 多模态 SFT 数据。

项目根目录运行：envs/vlm-train/bin/python -m src.visualmath.data.convert_sft
默认目标为原始 rationale 加 FINAL_ANSWER；--supervision answer_only 可生成仅答案对照。
只写派生目录，不加载模型、不训练，也不读取 test。现有结果不会被覆盖。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from scripts.visualmath.baseline_m3cot import ROOT, check_overlap, load_math
from src.visualmath.eval.baseline import prompt_text
from src.visualmath.eval.baseline_runner import resource_revision


ANSWER_ONLY_OUTPUT = ROOT / "datasets/processed/visualmath/sft/llamafactory"
DEFAULT_OUTPUT = ROOT / "datasets/processed/visualmath/sft/llamafactory_cot"
TEXT_CHOICE = re.compile(
    r"(?:choice|option)\s*\(?([A-Z])\)?\s+in\s+(?:the\s+)?(?:given\s+)?text", re.I
)


def sha256_file(path: Path) -> str:
    """分块计算文件哈希，记录原始输入和派生文件的实际内容。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    """保存便于人工预览的 UTF-8 JSON；不在原始资源目录落盘。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_rationales(examples: list) -> dict[str, dict]:
    """按原文件、行号回读参考推理，不从模型生成或臆造解题步骤。

    只检查过程末尾显式文字选项与 answer 的一致性，不将其等同于逐步数学验证。
    特殊结尾无法正则识别时保留原文并标记 unparsed，不静默删除过程。
    """
    result = {}
    for relative in sorted({x.original_file for x in examples}):
        table = pq.read_table(ROOT / relative, columns=["id", "answer", "rationale"])
        for example in (x for x in examples if x.original_file == relative):
            row = table.slice(example.row_index, 1).to_pylist()[0]
            if f"m3cot:{row['id']}" != example.sample_id or row["answer"].upper() != example.gold:
                raise ValueError(f"原始行身份或标签不一致：{example.sample_id}")
            raw = row["rationale"]
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"缺少参考推理：{example.sample_id}")
            letters = TEXT_CHOICE.findall(raw[-700:])
            if letters and letters[-1].upper() != example.gold:
                raise ValueError(f"参考推理的文字选项结论与 answer 冲突：{example.sample_id}")
            result[example.sample_id] = {
                "text": raw,
                "outer_choice_check": "match" if letters else "unparsed",
            }
    return result


def convert_records(examples: list, stage: Path, output: Path,
                    rationales: dict[str, dict], supervision: str) -> list[dict]:
    """提取图片并构造 messages；保留来源、原始划分和外层选项标签。

    rationale 原样保存在独立字段；过程监督时原样接入助手正文，再追加标准答案行。
    仅答案模式也保留 rationale 字段，避免误以为原始数据没有过程文本。
    图片只解码检查，不重新编码；文件名采用原始图片 SHA256。
    JSON 引用最终输出目录的绝对路径，避免随 UI 启动目录变化而找不到图片。
    """
    records = []
    for example in examples:
        with Image.open(io.BytesIO(example.image_bytes)) as image:
            image.load()  # 完整解码，发现损坏图片时直接停止。
            suffix = image.format.lower()
        relative = Path("images") / example.split / f"{example.image_sha256}.{suffix}"
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.write_bytes(example.image_bytes)
        if sha256_file(destination) != example.image_sha256:
            raise ValueError(f"图片校验失败：{example.sample_id}")
        rationale = rationales[example.sample_id]
        target = f"FINAL_ANSWER: {example.gold}"
        if supervision == "rationale":
            target = rationale["text"] + "\n\n" + target
        records.append({
            "id": example.sample_id,
            "original_id": example.sample_id.split(":", 1)[1],
            "split": example.split,
            "original_file": example.original_file,
            "row_index": example.row_index,
            "image_sha256": example.image_sha256,
            "rationale": rationale["text"],
            "rationale_audit": {
                "source": "dataset_original",
                "outer_choice_check": rationale["outer_choice_check"],
                "math_steps_individually_verified": False,
            },
            "messages": [
                {"role": "user", "content": "<image>\n" + prompt_text(example)},
                {"role": "assistant", "content": target},
            ],
            "images": [str(output / relative)],
        })
    return records


def main() -> None:
    """固定选样与注册信息，完成校验后一次性发布整个派生目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="自定义派生目录；默认按监督方式选择独立目录")
    parser.add_argument("--supervision", choices=("rationale", "answer_only"), default="rationale",
                        help="rationale：原始推理＋最终答案（默认）；answer_only：仅答案对照")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = (args.output or (DEFAULT_OUTPUT if args.supervision == "rationale" else ANSWER_ONLY_OUTPUT)).resolve()
    output.relative_to((ROOT / "datasets/processed/visualmath").resolve())
    if output.exists():
        raise FileExistsError(f"输出已存在，不覆盖。请检查已有 manifest.json：{output}")

    examples = {split: load_math(split) for split in ("train", "validation")}
    check_overlap(examples["train"], examples["validation"])
    if len(examples["train"]) < 500:
        raise ValueError("合格数学训练样本不足 500 条")
    source_paths = sorted({ROOT / x.original_file for rows in examples.values() for x in rows})
    source_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in source_paths}
    rationales = read_rationales(examples["train"] + examples["validation"])
    output.parent.mkdir(parents=True, exist_ok=True)

    # 用临时同级目录准备数据；失败时清理临时目录，不留下半成品注册表。
    with tempfile.TemporaryDirectory(prefix=".m3cot-sft-", dir=output.parent) as temporary:
        stage = Path(temporary)
        train = convert_records(examples["train"], stage, output, rationales, args.supervision)
        validation = convert_records(examples["validation"], stage, output, rationales, args.supervision)
        shuffled = list(train)
        random.Random(args.seed).shuffle(shuffled)
        prefix = "m3cot_math_cot" if args.supervision == "rationale" else "m3cot_math"
        datasets = {
            f"{prefix}_train": train,
            f"{prefix}_validation": validation,
            f"{prefix}_overfit32": shuffled[:32],
            f"{prefix}_train500": shuffled[:500],
        }
        registry = {}
        for name, rows in datasets.items():
            save_json(stage / f"{name}.json", rows)
            registry[name] = {
                "file_name": f"{name}.json", "formatting": "sharegpt",
                "columns": {"messages": "messages", "images": "images"},
                "tags": {"role_tag": "role", "content_tag": "content",
                         "user_tag": "user", "assistant_tag": "assistant"},
            }
        save_json(stage / "dataset_info.json", registry)
        if any(sha256_file(ROOT / p) != digest for p, digest in source_hashes.items()):
            raise ValueError("转换期间原始文件发生变化，拒绝发布")
        save_json(stage / "manifest.json", {
            "dataset": "LightChen2333/M3CoT",
            "revision": resource_revision("LightChen2333/M3CoT"),
            "seed": args.seed,
            "supervision": "original_rationale_and_final_answer" if args.supervision == "rationale" else "final_answer_only",
            "rationale_preserved_in_metadata": True,
            "rationale_source": "dataset_original; not_model_generated",
            "rationale_math_steps_individually_verified": False,
            "rationale_outer_choice_check": {
                split: {status: sum(rationales[x.sample_id]["outer_choice_check"] == status for x in rows)
                        for status in ("match", "unparsed")}
                for split, rows in examples.items()
            },
            "train_filter": "domain=mathematics; valid_image; existing_exclusion_manifest",
            "test_read": False,
            "exact_train_validation_image_overlap": 0,
            "near_duplicate_review_complete": False,
            "source_sha256": source_hashes,
            "converter_sha256": sha256_file(Path(__file__)),
            "shared_reader_sha256": sha256_file(ROOT / "scripts/visualmath/baseline_m3cot.py"),
            "shared_prompt_sha256": sha256_file(ROOT / "src/visualmath/eval/baseline.py"),
            "exclusion_manifest_sha256": sha256_file(ROOT / "manifests/visualmath_exclusions.json"),
            "datasets": {name: {"count": len(rows), "ids": [r["id"] for r in rows]}
                         for name, rows in datasets.items()},
            "files_sha256": {str(p.relative_to(stage)): sha256_file(p)
                             for p in sorted(stage.rglob("*")) if p.is_file()},
        })
        stage.rename(output)
    for name, rows in datasets.items():
        print(f"{name}: {len(rows)} 条")
    print(f"数据路径：{output}")


if __name__ == "__main__":
    main()
