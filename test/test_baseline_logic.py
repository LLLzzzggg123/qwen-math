"""阶段 0 评分与数据边界的少量关键回归检查。"""

from __future__ import annotations

import unittest
from dataclasses import replace

from src.visualmath.eval.baseline import (
    Example, extract_final_answer, load_examples, paired_vision_delta,
    prompt_text, score_answer,
)
from src.visualmath.eval.baseline_runner import RunConfig


def example(**changes) -> Example:
    """构造一条不来自测试集的合成题。"""
    base = Example(
        sample_id="synthetic:1", source="geometry3k_train_filtered",
        split="train", original_file="synthetic.parquet", row_index=0,
        question="Compute one half.", choices=(), gold="0.5",
        question_type="free_form", answer_type="inferred",
        visual_group="geometry", source_origin="synthetic",
        problem_index=None, problem_version=None, unit=None, precision=None,
        image_bytes=b"fake-image",
    )
    return replace(base, **changes)


class BaselineLogicTests(unittest.TestCase):
    def test_prompt_never_receives_gold_field(self):
        original = example()
        changed = replace(original, gold="SECRET_MARKER")
        self.assertEqual(prompt_text(original), prompt_text(changed))

    def test_mathvista_choice_content_maps_to_letter(self):
        row = example(source="MathVista_testmini", question_type="choice",
                      answer_type="text", choices=("135°", "140°", "145°", "150°"),
                      gold="145°")
        self.assertTrue(score_answer(row, "Reasoning\nFINAL_ANSWER: C")["correct"])
        self.assertFalse(score_answer(row, "FINAL_ANSWER: B")["correct"])

    def test_final_answer_must_be_on_last_line(self):
        self.assertIsNone(extract_final_answer("FINAL_ANSWER: 5\nMore reasoning"))
        self.assertEqual(extract_final_answer("Reasoning\nFINAL_ANSWER: 5"), "5")

    def test_numeric_and_formula_rules(self):
        self.assertTrue(score_answer(example(), "FINAL_ANSWER: 0.50")["correct"])
        fraction = example(gold=r"\frac{1}{2}")
        result = score_answer(fraction, "FINAL_ANSWER: 0.5")
        self.assertTrue(result["correct"])
        self.assertEqual(result["score_method"], "formula_symbolic")

    def test_unhandled_formula_is_marked_unresolved(self):
        formula = example(gold=r"\sqrt{2}")
        result = score_answer(formula, r"FINAL_ANSWER: \int_0^1 x dx")
        self.assertTrue(result["parse_ok"])
        self.assertEqual(result["score_status"], "unresolved")

    def test_truncation_is_separate_from_format_error(self):
        result = score_answer(example(), "Still reasoning", truncated=True)
        self.assertEqual(result["score_status"], "truncated")
        self.assertFalse(result["parse_ok"])

    def test_sealed_source_requires_explicit_full_run(self):
        with self.assertRaises(ValueError):
            RunConfig("Qwen3-VL-2B-Instruct", "MathVista_testmini").validate()
        with self.assertRaises(ValueError):
            RunConfig("Qwen3-VL-2B-Instruct", "MathVista_testmini",
                      sealed=True, limit=4).validate()

    def test_paired_delta_requires_identical_ids(self):
        left = [{"sample_id": "one", "score_status": "correct", "parse_ok": True,
                 "generated_tokens": 2, "truncated": False, "total_seconds": 1,
                 "peak_vram_gib": 1, "question_type": "free_form"}]
        right = [{**left[0], "sample_id": "two"}]
        with self.assertRaises(ValueError):
            paired_vision_delta(left, right)

    def test_actual_source_counts_and_filtered_development(self):
        for source, expected in (
            ("geometry3k_train_filtered", 1671),
            ("M3CoT_math_train", 812),
            ("MathVista_testmini", 1000),
            ("MathVerse_testmini", 3940),
        ):
            examples = load_examples(source)
            self.assertEqual(len(examples), expected)
            self.assertTrue(all(item.image_bytes for item in examples), source)


if __name__ == "__main__":
    unittest.main()
