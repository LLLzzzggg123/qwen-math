#!/usr/bin/env python3
"""运行 Qwen3-VL 阶段 0 基线；默认只在训练候选中取 4 道开发题。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualmath.eval.baseline import SOURCES  # noqa: E402
from src.visualmath.eval.baseline_runner import (  # noqa: E402
    CONDITIONS, MODEL_NAMES, RunConfig, run_to_disk,
)


def main() -> None:
    """解析可调参数，执行一组模型×数据×图像条件并保存逐题输出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default=MODEL_NAMES[0])
    parser.add_argument("--source", choices=tuple(SOURCES), default="geometry3k_train_filtered")
    parser.add_argument("--condition", choices=CONDITIONS, default="image_text")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--image-token-budget", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto",
                        help="逻辑 cuda 编号；auto 优先使用项目约定的物理 GPU 2")
    parser.add_argument("--sealed", action="store_true",
                        help="确认协议冻结后完整评测 testmini；禁止 limit")
    args = parser.parse_args()
    limit = args.limit if args.limit is not None or args.sealed else 4
    config = RunConfig(
        model_name=args.model, source=args.source, condition=args.condition,
        max_new_tokens=args.max_new_tokens, image_token_budget=args.image_token_budget,
        batch_size=args.batch_size, seed=args.seed, limit=limit,
        device=args.device, sealed=args.sealed,
    )
    summary = run_to_disk(config)
    print(json.dumps({
        "run_name": summary["run_name"],
        "rows_path": summary["rows_path"],
        "n": summary["metrics"]["n"],
        "accuracy_lower_bound": summary["metrics"]["accuracy_lower_bound"],
        "accuracy_upper_bound": summary["metrics"]["accuracy_upper_bound"],
        "parse_success_rate": summary["metrics"]["parse_success_rate"],
        "truncation_rate": summary["metrics"]["truncation_rate"],
        "total_seconds": summary["metrics"]["total_seconds"],
        "peak_vram_gib": summary["metrics"]["peak_vram_gib"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
