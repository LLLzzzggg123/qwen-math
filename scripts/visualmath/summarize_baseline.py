#!/usr/bin/env python3
"""从完整 B0/B1 结果生成阶段 0 Markdown 评测表，不重新推理。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualmath.eval.baseline import paired_vision_delta  # noqa: E402
from src.visualmath.eval.baseline_runner import (  # noqa: E402
    FROZEN_PROTOCOL, RESULTS, read_jsonl, sha256_file,
)


def percent(value: float | None) -> str:
    """以百分数显示比例，缺失值用破折号。"""
    return f"{value * 100:.2f}%" if value is not None else "—"


def expected_matrix(protocol: dict) -> list[tuple[str, str, int, str]]:
    """列出协议要求的十二个完整组合。"""
    return [
        (source, model, length, condition)
        for source in protocol["sources"]
        for model, lengths in protocol["max_new_tokens_by_model"].items()
        for length in lengths
        for condition in ("image_text", "text_only")
    ]


def load_complete_summaries() -> dict[tuple[str, str, int, str], dict]:
    """只采用与当前冻结文件哈希一致的正式结果；重复组合直接报错。"""
    protocol_sha = hashlib.sha256(FROZEN_PROTOCOL.read_bytes()).hexdigest()
    selected = {}
    for path in sorted(RESULTS.glob("*.summary.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        identity = item["identity"]
        if not identity["sealed"] or identity["frozen_protocol_sha256"] != protocol_sha:
            continue
        if sha256_file(Path(item["rows_path"])) != item["rows_sha256"]:
            raise RuntimeError(f"逐题输出 SHA256 不匹配: {item['rows_path']}")
        key = (
            identity["source"], identity["model_name"],
            int(identity["max_new_tokens"]), identity["condition"],
        )
        if key in selected:
            raise RuntimeError(f"同一正式组合有多个运行，请人工选择并移开旧结果: {key}")
        selected[key] = item
    return selected


def review_counts(path: Path) -> tuple[int, Counter]:
    """读取人工错题 CSV 中已经填写的错误类别。"""
    if not path.exists():
        return 0, Counter()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return len(rows), Counter(row["manual_error_type"] for row in rows if row["manual_error_type"])


def render_report(
    protocol: dict, selected: dict[tuple[str, str, int, str], dict],
    missing: list[tuple[str, str, int, str]],
) -> str:
    """输出全表、去图差值、题型/版本分组与人工复核状态。"""
    lines = [
        "# VisualMath B0/B1 阶段 0 基线结果",
        "",
        "本表是项目本地严格代理指标，不是 MathVista/MathVerse 官方成绩。"
        "提示词和判分口径见 [脚本说明](../../../scripts/visualmath/README.md)，"
        "原始数据见 [审计报告](../../../reports/data_audit.md)。",
        "",
        f"- 冻结协议 SHA256：`{hashlib.sha256(FROZEN_PROTOCOL.read_bytes()).hexdigest()}`",
        f"- 已完成主组合：{len(selected)}/{len(expected_matrix(protocol))}",
        "- 这里的‘上界’只把 unresolved 视为可能正确；格式错误和截断仍计错，因此不是模型语义正确率的上界。视觉错误类别仅由人工复核给出。",
        "",
    ]
    if missing:
        lines += ["## 尚缺的运行", ""]
        lines += [f"- {source} / {model} / {length} / {condition}"
                  for source, model, length, condition in missing]
        lines.append("")
    lines += [
        "## 完整评测表",
        "",
        "| 数据 | 模型 | 条件 | 输出上限 | 行数/基础题 | 准确率下界～上界 | 解析成功 | 长度均值/P50/P95 | 截断 | 总秒数/单题秒数 | 峰值显存 GiB |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in expected_matrix(protocol):
        if key not in selected:
            continue
        item = selected[key]
        metric = item["metrics"]
        base_count = metric.get("base_problem_n")
        n_label = str(metric["n"]) + (f"/{base_count}" if base_count else "")
        length_label = (
            f"{metric['generated_tokens_mean']}/"
            f"{metric['generated_tokens_p50']}/"
            f"{metric['generated_tokens_p95']}"
        )
        lines.append(
            f"| {key[0]} | {key[1]} | {key[3]} | {key[2]} | {n_label} | "
            f"{percent(metric['accuracy_lower_bound'])}～{percent(metric['accuracy_upper_bound'])} | "
            f"{percent(metric['parse_success_rate'])} | {length_label} | "
            f"{percent(metric['truncation_rate'])} | "
            f"{metric['total_seconds']}/{metric['mean_seconds_per_question']} | "
            f"{metric['peak_vram_gib']} |"
        )
    lines += ["", "## 去图对照", "",
              "差值 = 同题有图准确率下界 − 去图准确率下界。"
              "去图后有些题会失去必要信息，不能把差值直接解释为纯视觉能力。",
              "",
              "| 数据 | 模型 | 输出上限 | 有图 | 去图 | Δvision |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for source in protocol["sources"]:
        for model, lengths in protocol["max_new_tokens_by_model"].items():
            for length in lengths:
                image = selected.get((source, model, length, "image_text"))
                text = selected.get((source, model, length, "text_only"))
                if not image or not text:
                    continue
                comparison = paired_vision_delta(
                    read_jsonl(Path(image["rows_path"])),
                    read_jsonl(Path(text["rows_path"])),
                )
                overall = comparison["overall"]
                lines.append(
                    f"| {source} | {model} | {length} | "
                    f"{percent(overall['accuracy_image_text_lower_bound'])} | "
                    f"{percent(overall['accuracy_text_only_lower_bound'])} | "
                    f"{percent(overall['delta_vision_lower_bound'])} |"
                )
    lines += ["", "## 按题型与版本分组", "",
              "| 数据 | 模型 | 输出上限 | 条件 | 分组字段 | 分组 | 行数 | 基础题数 | 准确率下界 |",
              "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |"]
    for key in expected_matrix(protocol):
        if key not in selected:
            continue
        groups = selected[key]["metrics"]["groups"]
        fields = ["question_type", "visual_group"]
        if key[0] == "MathVerse_testmini":
            fields.append("problem_version")
        for field in fields:
            for name, metric in sorted(groups[field].items()):
                lines.append(
                    f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {field} | "
                    f"{name.replace('|', '/')} | {metric['n']} | "
                    f"{metric.get('base_problem_n') or '—'} | "
                    f"{percent(metric['accuracy_lower_bound'])} |"
                )
    queue_path = ROOT / "results/visualmath/baseline/crossbenchmark_error_review.csv"
    total_review, counts = review_counts(queue_path)
    lines += [
        "",
        "## 人工错题复核",
        "",
        f"- 待复核清单：{total_review} 道不同基础题；已填写错误分类：{sum(counts.values())} 道。",
    ]
    lines += [f"- {name}: {count}" for name, count in sorted(counts.items())]
    lines += [
        "",
        "原始逐题预测、资源 revision、环境锁哈希、代码哈希及提示词哈希保存在 "
        "results/visualmath/baseline/ 中每组运行的 config.json、jsonl 和 summary.json。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """仅在完整十二组结果齐备后默认生成报告；可显式允许阶段性报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true",
                        help="允许生成标明缺项的阶段性表格")
    args = parser.parse_args()
    protocol = json.loads(FROZEN_PROTOCOL.read_text(encoding="utf-8"))
    selected = load_complete_summaries()
    expected = expected_matrix(protocol)
    missing = [key for key in expected if key not in selected]
    for field in (
        "prompt_sha256", "baseline_code_sha256", "runner_code_sha256",
        "resource_manifest_sha256", "image_token_budget", "batch_size", "seed",
        "torch", "transformers", "pip_lock_sha256",
    ):
        values = {item["identity"].get(field) for item in selected.values()}
        if len(values) > 1:
            raise RuntimeError(f"正式运行的 {field} 不一致，不能合并为同一张表")
    if missing and not args.allow_partial:
        print(f"尚缺 {len(missing)} 组正式运行；先逐组完成后再生成完整报告。", file=sys.stderr)
        for key in missing:
            print(" / ".join(map(str, key)), file=sys.stderr)
        raise SystemExit(2)
    for key, item in selected.items():
        expected_n = 1000 if key[0] == "MathVista_testmini" else 3940
        if item["metrics"]["n"] != expected_n:
            raise RuntimeError(f"结果行数异常: {key}, {item['metrics']['n']} != {expected_n}")
        if key[0] == "MathVerse_testmini" and item["metrics"].get("base_problem_n") != 788:
            raise RuntimeError(f"MathVerse 基础题数异常: {key}")
    output = ROOT / "results/visualmath/baseline/crossbenchmark_report.md"
    output.write_text(render_report(protocol, selected, missing), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
