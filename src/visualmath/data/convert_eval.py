"""单独注册 M3CoT 数学 test，供 LlamaFactory 预测和评测使用。

运行：envs/vlm-train/bin/python -m src.visualmath.data.convert_eval
保留原始划分和参考推理；不修改 SFT 注册表、不加载模型、不启动评测或训练。
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

from scripts.visualmath.baseline_m3cot import ROOT, check_overlap, load_math
from src.visualmath.data.convert_sft import (
    convert_records, read_rationales, save_json, sha256_file,
)
from src.visualmath.eval.baseline_runner import resource_revision


OUTPUT = ROOT / "datasets/processed/visualmath/eval/llamafactory"
DATASET_NAME = "m3cot_math_cot_test"


def main() -> None:
    """校验完整 test、保留追溯信息和图片，最后一次性发布独立评测目录。

    assistant 中的参考推理仅供评测标签及人工核对；LlamaFactory 的生成预处理
    会把它与用户输入分开。本注册表没有训练用途的强制拦截能力，使用时必须
    在 Evaluate & Predict 页选择，不能用于 do_train 或选择训练超参数。
    """
    if OUTPUT.exists():
        raise FileExistsError(f"评测目录已存在，拒绝覆盖：{OUTPUT}")
    examples = load_math("test")
    if len(examples) != 241:
        raise ValueError(f"要求完整数学 test 241 题，实际为 {len(examples)}")
    for split in ("train", "validation"):
        check_overlap(load_math(split), examples)

    sources = sorted({ROOT / x.original_file for x in examples})
    source_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in sources}
    rationales = read_rationales(examples)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".m3cot-eval-", dir=OUTPUT.parent) as temporary:
        stage = Path(temporary)
        # 复用 SFT 的同一提示词和图片提取方式，但输出与训练目录完全分离。
        records = convert_records(examples, stage, OUTPUT, rationales, "rationale")
        for row, example in zip(records, examples):
            row.update(usage="evaluation_only", answer=example.gold,
                       domain="mathematics", topic=example.visual_group)
        filename = f"{DATASET_NAME}.json"
        save_json(stage / filename, records)
        save_json(stage / "dataset_info.json", {
            DATASET_NAME: {
                "file_name": filename,
                "formatting": "sharegpt",
                "columns": {"messages": "messages", "images": "images"},
                "tags": {"role_tag": "role", "content_tag": "content",
                         "user_tag": "user", "assistant_tag": "assistant"},
            },
        })
        if any(sha256_file(ROOT / p) != digest for p, digest in source_hashes.items()):
            raise ValueError("转换期间原始 test 文件发生变化，拒绝发布")
        save_json(stage / "manifest.json", {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": "LightChen2333/M3CoT",
            "revision": resource_revision("LightChen2333/M3CoT"),
            "registered_name": DATASET_NAME,
            "original_split": "test",
            "filter": "domain=mathematics; require_valid_image_and_option_label",
            "count": len(records),
            "sample_ids": [r["id"] for r in records],
            "intended_use": "evaluation_only; never train or tune on these examples",
            "usage_enforced_by_framework": False,
            "reference": "original_rationale + newline + FINAL_ANSWER: original_answer",
            "rationale_math_steps_individually_verified": False,
            "rationale_outer_choice_check": {
                status: sum(x["outer_choice_check"] == status for x in rationales.values())
                for status in ("match", "unparsed")
            },
            "exact_image_overlap": {"train": 0, "validation": 0},
            "near_duplicate_review_complete": False,
            "source_sha256": source_hashes,
            "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in (
                Path(__file__).resolve(), ROOT / "src/visualmath/data/convert_sft.py",
                ROOT / "scripts/visualmath/baseline_m3cot.py",
                ROOT / "src/visualmath/eval/baseline.py",
            )},
            "files_sha256": {str(p.relative_to(stage)): sha256_file(p)
                             for p in sorted(stage.rglob("*")) if p.is_file()},
        })
        stage.rename(OUTPUT)
    print(f"{DATASET_NAME}: {len(records)} 条，仅供评测")
    print(f"LlamaFactory 评测数据路径：{OUTPUT}")


if __name__ == "__main__":
    main()
