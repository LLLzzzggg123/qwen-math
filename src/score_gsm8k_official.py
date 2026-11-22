#!/usr/bin/env python3
"""按 GSM8K 官方仓库 dataset.py:is_correct 的示例规则重计分已保存的回答。

只读取现有预测和原始测试集，不调用模型，也不改变任何回答或提示词。
本脚本复刻官方示例的答案提取：取首次出现的 ``#### `` 后面的数字，
只删除数字中的逗号，然后对提取出的字符串做精确比较。
官方代码：https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "datasets/raw/gsm8k/main/test-00000-of-00001.parquet"
OFFICIAL_SOURCE = "https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py"
ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
INVALID_ANS = "[invalid]"


def extract_answer(completion: str) -> str:
    """复刻官方示例的 extract_answer，不接受 boxed 或额外数字规范化。"""
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return INVALID_ANS


def main() -> None:
    """逐题核对原始题目顺序，用官方示例规则重算并保存独立汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="已有的 test 预测 JSONL 文件")
    args = parser.parse_args()
    predictions_path = args.predictions.resolve()
    if predictions_path.suffix != ".jsonl" or not predictions_path.is_file():
        parser.error("predictions must be an existing .jsonl file")

    gold_rows = pq.read_table(TEST, columns=["question", "answer"]).to_pylist()
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()]
    if len(predictions) != len(gold_rows):
        raise ValueError(f"测试题数量不一致：预测 {len(predictions)}，原始测试集 {len(gold_rows)}")

    official_correct = original_correct = official_only = original_only = invalid = 0
    original_correct_formats: Counter[str] = Counter()
    for index, (prediction, gold_row) in enumerate(zip(predictions, gold_rows)):
        if prediction["question"] != gold_row["question"]:
            raise ValueError(f"第 {index} 题不匹配；拒绝对错位的答案计分")
        gold = extract_answer(gold_row["answer"])
        if gold == INVALID_ANS:
            raise ValueError(f"第 {index} 题的原始标准答案缺少官方格式")
        answer = extract_answer(prediction["output"])
        official_ok = answer == gold
        original_ok = bool(prediction["correct"])
        official_correct += official_ok
        original_correct += original_ok
        official_only += official_ok and not original_ok
        original_only += original_ok and not official_ok
        invalid += answer == INVALID_ANS
        if original_ok:
            original_correct_formats[str(prediction["answer_format"])] += 1

    total = len(gold_rows)
    result = {
        "predictions_path": str(predictions_path),
        "test_data_path": str(TEST),
        "official_example_source": OFFICIAL_SOURCE,
        "official_example_rule": "first regex match of r'#### (\\-?[0-9\\.\\,]+)', remove commas, exact string equality",
        "note": "现有回答的重计分，不代表用官方论文提示词或生成流程重新推理。",
        "num_questions": total,
        "official_example_correct": official_correct,
        "official_example_accuracy": official_correct / total,
        "official_example_invalid_format": invalid,
        "original_project_correct": original_correct,
        "original_project_accuracy": original_correct / total,
        "official_only_correct": official_only,
        "original_only_correct": original_only,
        "original_correct_answer_formats": dict(original_correct_formats),
    }
    output_path = predictions_path.with_suffix(".official_score.json")
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
