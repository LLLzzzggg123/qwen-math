#!/usr/bin/env python3
"""每半小时检查两组 LlamaFactory 预测，结束后用共用判分器自动汇总。

只监控既有任务；不启动训练、不改变生成参数、不重启或停止其他进程。
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_RUN = ROOT / "outputs/logs/visualmath/llamafactory/comparison_out4096_b4"


def now() -> str:
    """所有进度和报告时间明确使用北京时间。"""
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def save_json(path: Path, value: object) -> None:
    """原子替换状态，避免用户读取到写入一半的 JSON。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def tail(path: Path, size: int = 160000) -> str:
    """只读取日志尾部，避免每次扫描不断增长的完整日志。"""
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - size))
        return handle.read().decode(errors="replace")


def inspect_job(job: dict) -> dict:
    """读取包装进程的退出状态和框架进度；不把启动误报成完成。"""
    result = {k: job[k] for k in ("name", "gpu", "wrapper_pid", "output_dir", "log")}
    status_path = Path(job["exit_status"])
    text = tail(Path(job["log"]))
    result.update(state="running", batches_done=None, batches_total=None)
    if "***** Running Prediction *****" in text:
        progress = re.findall(r"(\d+)/(\d+)\s*\[([^\]]+)\]", text.split("***** Running Prediction *****")[-1])
        if progress:
            done, total, timing = progress[-1]
            result.update(batches_done=int(done), batches_total=int(total), timing=timing)
    if status_path.exists():
        result.update(json.loads(status_path.read_text()))
        result["state"] = "finished" if result["returncode"] == 0 else "failed"
    else:
        try:
            os.kill(job["wrapper_pid"], 0)
        except ProcessLookupError:
            result.update(state="failed", error="包装进程消失且没有退出记录", returncode=None)
        except PermissionError:
            pass
    prediction = Path(job["output_dir"]) / "generated_predictions.jsonl"
    if prediction.exists():
        with prediction.open() as handle:
            result["prediction_rows"] = sum(bool(line.strip()) for line in handle)
    if result["state"] == "failed":
        result["error_log_tail"] = text[-3500:]
    return result


def score_job(job: dict, dataset: list, examples: dict) -> dict:
    """严格复用原 Baseline 判分，并校验逐题对应关系，不从过程猜选项。

    LlamaFactory 默认预测文件没有逐题 EOS/生成 Token 数，因此截断率记为未知，
    不能将所有缺少 FINAL_ANSWER 的回答自动认定为数学错误或截断。
    """
    from src.visualmath.eval.baseline import extract_final_answer, score_answer

    output = Path(job["output_dir"])
    prediction = output / "generated_predictions.jsonl"
    rows = [json.loads(line) for line in prediction.read_text().splitlines() if line.strip()]
    if len(rows) != len(dataset):
        raise ValueError(f"{job['name']} 预测数 {len(rows)}，要求 {len(dataset)}")
    scored = []
    for index, (row, source) in enumerate(zip(rows, dataset), 1):
        example = examples[source["id"]]
        expected_user = source["messages"][0]["content"].removeprefix("<image>\n")
        expected_end = expected_user + "<|im_end|>\n<|im_start|>assistant\n"
        if not row["prompt"].endswith(expected_end):
            raise ValueError(f"第 {index} 题输入/顺序与注册数据不一致")
        if extract_final_answer(row["label"]) != example.gold:
            raise ValueError(f"第 {index} 题参考答案与原始标签不一致")
        score = score_answer(example, row["predict"])
        scored.append({
            **example.public_metadata(), **score,
            "model_name": job["name"], "condition": "image_text",
            "raw_output": row["predict"], "truncated": None,
        })
    with (output / "scored_predictions.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    count = len(scored)
    correct = sum(row["correct"] is True for row in scored)
    parsed = sum(row["parse_ok"] for row in scored)
    metrics_path = output / "predict_results.json"
    framework_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    summary = {
        "n": count, "correct": correct, "incorrect_with_parsed_answer": parsed - correct,
        "format_or_missing_final_answer": count - parsed,
        "accuracy": correct / count, "parse_success_rate": parsed / count,
        "truncation_rate": None,
        "truncation_note": "默认预测文件未记录 EOS/逐题生成长度，无法可靠判定截断率",
        "predict_runtime_seconds": framework_metrics.get("predict_runtime"),
        "framework_metrics": framework_metrics,
        "prediction_sha256": hashlib.sha256(prediction.read_bytes()).hexdigest(),
        "groups": {},
    }
    for group in sorted({row["visual_group"] for row in scored}):
        part = [row for row in scored if row["visual_group"] == group]
        summary["groups"][group] = {"n": len(part), "correct": sum(row["correct"] is True for row in part)}
    save_json(output / "answer_metrics.json", summary)
    return {"metrics": summary, "rows": scored}


def write_report(manifest: dict, statuses: list, final: bool) -> None:
    """运行期间给出进度；结束后输出准确率、配对变化和逐题结果位置。"""
    report = Path(manifest["report"])
    lines = ["# LlamaFactory：原始 4B 与全量 SFT 4B 对照", "",
             f"更新时间：{now()}；启动时间：{manifest['started_at']}。",
             "状态：" + ("任务已结束，结果见下表。" if final else "运行中，每 30 分钟自动检查。"), "",
             "统一设置：M3CoT 数学 test 241 题，有图输入；贪婪生成，最大输出 4096 Token，"
             "Batch 4，qwen3_vl，图像面积上限/下限 589824/1024。只预测，不训练。", "",
             "| 模型 | GPU | 状态 | 已完成批次 | 退出码 |",
             "| --- | --- | --- | --- | --- |"]
    for status in statuses:
        progress = f"{status['batches_done']}/{status['batches_total']}" if status["batches_total"] else "尚无批次记录"
        lines.append(f"| {status['name']} | {status['gpu']} | {status['state']} | {progress} | {status.get('returncode', '—')} |")
    results = {}
    if final:
        from scripts.visualmath.baseline_m3cot import load_math

        registered = ROOT / "datasets/processed/visualmath/eval/llamafactory/m3cot_math_cot_test.json"
        dataset = json.loads(registered.read_text())
        examples = {x.sample_id: x for x in load_math("test")}
        if len(dataset) != 241 or {r["id"] for r in dataset} != set(examples):
            raise ValueError("注册测试题与原始数学 test 的 241 个 ID 不一致")
        lines += ["", "判分复用项目 FINAL_ANSWER 严格规则；以最后一条非空行中的外层选项字母判分。",
                  "参考推理不作为模型生成输入；这不是官方 Benchmark 成绩。", "",
                  "| 模型 | 正确/总数 | 答案准确率 | 解析成功率 | 已解析但选错 | 无合法最终答案 | 框架预测耗时/秒 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for status in statuses:
            name = status["name"]
            if status["state"] != "finished":
                lines += [f"| {name} | 未完成 | — | — | — | — | — |", "",
                          f"失败日志：`{status['log']}`；错误：{status.get('error', '见日志退出信息')}。"]
                continue
            try:
                result = score_job(status, dataset, examples)
                results[name] = result
                m = result["metrics"]
                lines.append(f"| {name} | {m['correct']}/{m['n']} | {m['accuracy']:.2%} | "
                             f"{m['parse_success_rate']:.2%} | {m['incorrect_with_parsed_answer']} | "
                             f"{m['format_or_missing_final_answer']} | {m['predict_runtime_seconds']} |")
            except Exception as error:
                lines += [f"| {name} | 判分校验失败 | — | — | — | — | — |", "", f"原因：{error}"]
        if set(results) == {"original_4b", "sft_full_v1_4b"}:
            before, after = results["original_4b"], results["sft_full_v1_4b"]
            pairs = list(zip(before["rows"], after["rows"]))
            assert all(a["sample_id"] == b["sample_id"] for a, b in pairs)
            delta = after["metrics"]["accuracy"] - before["metrics"]["accuracy"]
            gained = sum(a["correct"] is not True and b["correct"] is True for a, b in pairs)
            lost = sum(a["correct"] is True and b["correct"] is not True for a, b in pairs)
            lines += ["", f"SFT 后准确率变化：{delta * 100:+.2f} 个百分点；由错转对 {gained} 题，由对转错 {lost} 题。",
                      "该变化同时受答案格式、生成是否收束及数学推理影响，不能只解释为数学能力变化。", "",
                      "| 题型分组 | 题数 | 原始正确数 | SFT 正确数 |", "| --- | --- | --- | --- |"]
            for group, m in before["metrics"]["groups"].items():
                lines.append(f"| {group} | {m['n']} | {m['correct']} | {after['metrics']['groups'][group]['correct']} |")
        lines += ["", "截断率：未知。默认输出未保留逐题 EOS/真实生成 Token 数，不能把缺少最终答案全部称为截断。",
                  "ROUGE/BLEU 为文本相似度，不替代选项准确率。框架预测耗时包含生成和指标计算，"
                  "不是 TTFT 或单请求时延。本次仅有图输入，未评测无图消融。"]
        for name, result in results.items():
            lines += ["", f"## {name} 错题抽查入口", "",
                      "以下只列最终答案错误或格式异常；视觉/数学错误原因仍需人工看图。", "",
                      "| ID | 标准选项 | 抽取选项 | 判分状态 |", "| --- | --- | --- | --- |"]
            for row in [r for r in result["rows"] if r["correct"] is not True][:10]:
                lines.append(f"| {row['sample_id']} | {row['gold']} | {row['extracted_answer']} | {row['score_status']} |")
    lines += ["", "文件位置："]
    for status in statuses:
        lines += [f"- {status['name']}：`{status['output_dir']}`；日志：`{status['log']}`。"]
    report.write_text("\n".join(lines) + "\n")


def main() -> None:
    """持有独占锁运行后台巡检，完成后自动退出；--once 用于一次性检查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    manifest = json.loads((directory / "run_manifest.json").read_text())
    with (directory / "monitor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(str(os.getpid()) + "\n")
        lock.flush()
        while True:
            statuses = [inspect_job(job) for job in manifest["jobs"]]
            complete = all(job["state"] in ("finished", "failed") for job in statuses)
            status = {"checked_at": now(), "all_processes_ended": complete,
                      "monitor_pid": os.getpid(), "interval_seconds": 1800, "jobs": statuses}
            try:
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
                status["gpu_status"] = gpu.stdout.strip() if gpu.returncode == 0 else gpu.stderr.strip()
            except Exception as error:
                status["gpu_status"] = str(error)
            save_json(directory / "status.json", status)
            with (directory / "progress.jsonl").open("a") as handle:
                handle.write(json.dumps(status, ensure_ascii=False) + "\n")
            write_report(manifest, statuses, complete)
            print(json.dumps({"checked_at": status["checked_at"], "jobs": [
                {k: job.get(k) for k in ("name", "state", "batches_done", "batches_total")}
                for job in statuses]}, ensure_ascii=False), flush=True)
            if complete:
                print("最终报告：" + manifest["report"], flush=True)
                return
            if args.once:
                return
            time.sleep(1800)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
