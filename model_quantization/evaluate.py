"""用本地 vLLM 同题评测，保存原始回答、输入哈希、末行判分和循环指标。"""
import argparse
import base64
import hashlib
import io
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

from common import BASE, FILES, PREFLIGHT, RESULTS, ROOT, dump, picture, rows, sha, user_input

sys.path.insert(0, str(ROOT))
from scripts.visualmath.score_no_annotation_validation import final_choice
from src.visualmath.rewards.loop_detection import loop_metrics


def predict(row, server, expected):
    item = user_input(row)
    buffer = io.BytesIO()
    picture(item).save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": item["text"]}]
    payload = dict(model=server["name"], messages=[dict(role="user", content=content)], max_tokens=4096,
                   temperature=0, top_p=1, seed=42, repetition_penalty=1.0, return_token_ids=True,
                   stop_token_ids=json.loads((BASE / "generation_config.json").read_text())["eos_token_id"])
    key = os.environ.get("VISUALMATH_API_KEY", "visualmath-local")
    with requests.Session() as http:
        http.trust_env = False
        response = http.post(server["url"] + "/v1/chat/completions", json=payload, timeout=1200,
                             headers={"Authorization": f"Bearer {key}"})
        response.raise_for_status()
    result = response.json()
    choice = result["choices"][0]
    digest = hashlib.sha256(json.dumps(result["prompt_token_ids"]).encode()).hexdigest()
    if digest != expected:
        raise ValueError(f"{row['id']} 的输入 Token 与 GRPO 历史评测不同，请核查模板和图片预处理")
    text = choice["message"]["content"]
    answer = final_choice(text)
    return dict(id=row["id"], topic=row["topic"], prompt_sha256=digest, gold=row["answer"], prediction=answer,
                correct=answer == row["answer"] and choice["finish_reason"] == "stop", text=text,
                finish=choice["finish_reason"], tokens=len(choice["token_ids"]),
                loop=loop_metrics(text, choice["token_ids"])["p_loop"])


def summary(records):
    return dict(n=len(records), correct=sum(r["correct"] for r in records),
                accuracy=statistics.mean(r["correct"] for r in records),
                parsed=sum(r["prediction"] is not None for r in records),
                truncated=sum(r["finish"] == "length" for r in records),
                mean_loop=statistics.mean(r["loop"] for r in records),
                mean_tokens=statistics.mean(r["tokens"] for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path, help="本次 serve.py 输出的服务记录目录")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--smoke", action="store_true", help="只检查前 4 道验证题")
    args = parser.parse_args()
    if args.smoke and args.split != "validation":
        parser.error("功能检查只使用 Validation")
    server = json.loads((args.server / "config.json").read_text())
    split = args.split
    dataset = rows(split)[:4 if args.smoke else None]
    refs = json.loads(PREFLIGHT.read_text())["datasets"]
    ref = refs["m3cot_noann_validation" if split == "validation" else "m3cot_math_cot_v2_test"]
    if sha(FILES[split]) != ref["source_sha256"]:
        raise ValueError("数据版本与历史评测不一致")
    expected = {r["sample_id"]: r["input_ids_sha256"] for r in ref["rows"]}
    out = RESULTS / "accuracy" / f"{server['name']}_{split}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    print(out, flush=True)
    dump(out / "config.json", dict(server=server, split=split, source_sha256=ref["source_sha256"],
                                    smoke=args.smoke, concurrency=4, max_tokens=4096))
    records = []
    with (out / "predictions.jsonl").open("x") as file, ThreadPoolExecutor(4) as pool:
        for result in pool.map(lambda r: predict(r, server, expected[r["id"]]), dataset):
            records.append(result)
            print(json.dumps(result, ensure_ascii=False), file=file, flush=True)
            print(f"{len(records)}/{len(dataset)}", result["id"], result["finish"], flush=True)
    metrics = summary(records)
    metrics["by_topic"] = {t: summary([r for r in records if r["topic"] == t]) for t in sorted({r["topic"] for r in records})}
    dump(out / "summary.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
