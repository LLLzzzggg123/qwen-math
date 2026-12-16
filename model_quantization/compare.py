"""同题比较完整 BF16 与量化评测，按题配对计算差值和区间。"""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

from common import dump, rows


def read(run):
    config = json.loads((run / "config.json").read_text())
    data = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    ids = [row["id"] for row in rows(config["split"])]
    if config["smoke"] or [r["id"] for r in data] != ids or not (run / "summary.json").exists():
        raise ValueError(f"需要完整且有序的评测结果：{run}")
    return config, data


def compare(base, candidate):
    a, old = read(base)
    b, new = read(candidate)
    if a["server"]["model"]["method"] != "bf16" or b["server"]["model"]["method"] == "bf16":
        raise ValueError("请依次传入 BF16 和量化版本")
    if any(a[k] != b[k] for k in ("split", "source_sha256", "max_tokens", "concurrency")):
        raise ValueError("评测条件不一致")
    pairs = []
    for x, y in zip(old, new, strict=True):
        if any(x[k] != y[k] for k in ("id", "prompt_sha256", "gold", "topic")):
            raise ValueError(f"输入或标签不一致：{x['id']}")
        pairs.append(dict(id=x["id"], topic=x["topic"], gold=x["gold"], bf16=x["prediction"],
                          quantized=y["prediction"], delta=int(y["correct"]) - int(x["correct"])))
    deltas = [p["delta"] for p in pairs]
    gains, losses = deltas.count(1), deltas.count(-1)
    rng = random.Random(42)
    # 对题目整体重采样，保留两模型在同一题上的相关性。
    bootstrap = [sum(rng.choices(deltas, k=len(pairs))) / len(pairs) for _ in range(5000)]
    q = statistics.quantiles(bootstrap, n=40, method="inclusive")
    n = gains + losses
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
    report = dict(baseline=str(base), candidate=str(candidate), n=len(pairs), gains=gains, losses=losses,
                  delta_accuracy=statistics.mean(deltas), bootstrap_95=[q[0], q[-1]] if n else None,
                  mcnemar_exact_p=p, weight_saving=1-b["server"]["model"]["weight_bytes"]/a["server"]["model"]["weight_bytes"])
    print(report)
    dump(candidate / "comparison.json", dict(**report, pairs=pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
