"""固定训练集分层抽样，保存可复查的无答案校准清单。"""
import argparse
import json
import random
from collections import Counter

from common import CALIBRATION, FILES, RESULTS, dump, picture, rows, sha, user_input


def select(count, seed):
    rng = random.Random(seed)
    train = rows("train")
    chosen = []
    for topic, n in {"algebra": 72, "geometry": 43, "theory": 13}.items():
        chosen.extend(rng.sample([r for r in train if r["topic"] == topic], n * (count // 128)))
    rng.shuffle(chosen)
    return [user_input(row) for row in chosen]


def load_calibration():
    data = json.loads(CALIBRATION.read_text())
    n = len(data["items"])
    if n not in (128, 256) or data["train_sha256"] != sha(FILES["train"]) or data["items"] != select(n, data["seed"]):
        raise ValueError("校准清单与固定训练集不一致")
    return data["items"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, choices=[128, 256], default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    items = select(args.samples, args.seed)
    for item in items:
        picture(item).close()
    manifest = dict(train_sha256=sha(FILES["train"]), seed=args.seed, items=items)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if CALIBRATION.exists() and json.loads(CALIBRATION.read_text()) != manifest:
        raise FileExistsError(f"已有不同的校准清单，请先归档 {CALIBRATION}")
    dump(CALIBRATION, manifest)
    print(CALIBRATION, Counter(r["topic"] for r in items), sha(CALIBRATION))
