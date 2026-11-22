"""VisualMath 基线的数据读取、提示词、保守判分与汇总。

这是一套项目自定义的本地严格代理评测，不等于 MathVista/MathVerse 官方分数。
Benchmark 答案只在本模块的评分阶段读取，绝不传给模型或训练代码。
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import re
import statistics
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "datasets/raw/visualmath"
PROMPT_VERSION = "visualmath-baseline-v1"
PROMPT_INSTRUCTION = (
    "Solve the following problem carefully. Use the image if one is provided. "
    "If the question has choices, give only the option letter as your final answer; "
    "otherwise give a concise value, expression, list, or short text. "
    "End your response with exactly one line in this format:\n"
    "FINAL_ANSWER: <your answer>"
)
SOURCES = {
    "geometry3k_train_filtered": "development",
    "M3CoT_math_train": "development",
    "MathVista_testmini": "sealed_test",
    "MathVerse_testmini": "sealed_test",
}
FINAL_LINE = re.compile(r"^\s*FINAL_ANSWER\s*:\s*(.*?)\s*$", re.I)
CHOICE = re.compile(r"^(?:option\s*)?\(?([A-Z])\)?[.)]?$", re.I)
SIMPLE_NUMBER = re.compile(r"^[+-]?(?:\d+(?:,\d{3})*(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
FORMULA_SIGNAL = re.compile(r"\\|√|[\^=*/]|[a-zA-Z]\s*[+\-*/^=]|\d\s*[a-zA-Z]")


@dataclass(frozen=True)
class Example:
    """一条可追溯原始样本；image_bytes 只在内存中用于推理。"""

    sample_id: str
    source: str
    split: str
    original_file: str
    row_index: int
    question: str
    choices: tuple[str, ...]
    gold: str
    question_type: str
    answer_type: str
    visual_group: str
    source_origin: str
    problem_index: str | None
    problem_version: str | None
    unit: str | None
    precision: int | None
    image_bytes: bytes | None

    @property
    def image_sha256(self) -> str | None:
        """图片原始字节哈希，便于复核来源和重复。"""
        return hashlib.sha256(self.image_bytes).hexdigest() if self.image_bytes else None

    def public_metadata(self) -> dict[str, Any]:
        """返回可写入结果文件的元数据，不包含图片二进制。"""
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "split": self.split,
            "original_file": self.original_file,
            "row_index": self.row_index,
            "question": self.question,
            "choices": list(self.choices),
            "gold": self.gold,
            "question_type": self.question_type,
            "answer_type": self.answer_type,
            "visual_group": self.visual_group,
            "source_origin": self.source_origin,
            "problem_index": self.problem_index,
            "problem_version": self.problem_version,
            "unit": self.unit,
            "precision": self.precision,
            "image_sha256": self.image_sha256,
        }


def _bytes_from_image(value: Any) -> bytes | None:
    """取 Parquet 嵌入图像；不信任只有路径而没有字节的记录。"""
    if isinstance(value, dict):
        found = value.get("bytes")
        return bytes(found) if found else None
    if isinstance(value, list) and value:
        return _bytes_from_image(value[0])
    return None


def _rows(path: Path):
    """逐批读取 Parquet，保留文件内原始行号。"""
    file = pq.ParquetFile(path)
    row_index = 0
    for batch in file.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            yield row_index, row
            row_index += 1


def _excluded_geometry_rows() -> set[tuple[str, int]]:
    """应用现有跨划分/Benchmark 精确图片重叠排除清单。"""
    path = ROOT / "manifests/visualmath_exclusions.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    return {
        (item["file"], int(item["row_index"]))
        for item in record["exclusions"]
        if item["dataset"] == "geometry3k" and item["split"] == "train"
    }


def load_examples(source: str, *, limit: int | None = None, seed: int = 42) -> list[Example]:
    """按原始 Split 读取样本，再用稳定哈希选取小规模开发样本。

    开发样本只能来自经过过滤的训练候选。testmini 无论 limit 大小都属于
    封存测试，不能用它试 prompt、图像预算或选择超参数。
    """
    if source not in SOURCES:
        raise ValueError(f"未知数据源: {source}; 可选: {', '.join(SOURCES)}")
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须为正整数")
    examples: list[Example] = []
    if source == "geometry3k_train_filtered":
        excluded = _excluded_geometry_rows()
        for path in sorted((RAW / "geometry3k/data").glob("train*.parquet")):
            relative = str(path.relative_to(ROOT))
            for index, row in _rows(path):
                if (relative, index) in excluded:
                    continue
                examples.append(Example(
                    sample_id=f"geometry3k:train:{path.name}:{index}",
                    source=source, split="train", original_file=relative, row_index=index,
                    question=str(row["problem"]).replace("<image>", "").strip(),
                    choices=(), gold=str(row["answer"]).strip(),
                    question_type="free_form", answer_type="inferred",
                    visual_group="geometry", source_origin="Geometry3K",
                    problem_index=None, problem_version=None, unit=None, precision=None,
                    image_bytes=_bytes_from_image(row["images"]),
                ))
    elif source == "M3CoT_math_train":
        for path in sorted((RAW / "M3CoT/data").glob("train*.parquet")):
            relative = str(path.relative_to(ROOT))
            for index, row in _rows(path):
                if row.get("domain") != "mathematics":
                    continue
                examples.append(Example(
                    sample_id=f"m3cot:{row['id']}", source=source, split="train",
                    original_file=relative, row_index=index, question=str(row["question"]),
                    choices=tuple(str(choice) for choice in row["choices"]),
                    gold=str(row["answer"]).strip(), question_type="choice",
                    answer_type="option_letter", visual_group=str(row.get("topic") or "other"),
                    source_origin="M3CoT", problem_index=None, problem_version=None,
                    unit=None, precision=None, image_bytes=_bytes_from_image(row["image"]),
                ))
    elif source == "MathVista_testmini":
        paths = sorted((RAW / "MathVista/data").glob("testmini*.parquet"))
        for path in paths:
            relative = str(path.relative_to(ROOT))
            for index, row in _rows(path):
                meta = row.get("metadata") or {}
                choice = row.get("question_type") == "multi_choice"
                precision = row.get("precision")
                examples.append(Example(
                    sample_id=f"mathvista:{row['pid']}", source=source, split="testmini",
                    original_file=relative, row_index=index, question=str(row["question"]),
                    choices=tuple(str(item) for item in (row.get("choices") or [])),
                    gold=str(row["answer"]).strip(),
                    question_type="choice" if choice else "free_form",
                    answer_type=str(row.get("answer_type") or "inferred"),
                    visual_group=str(meta.get("context") or "other"),
                    source_origin=str(meta.get("source") or "unknown"),
                    problem_index=None, problem_version=None,
                    unit=str(row["unit"]) if row.get("unit") else None,
                    precision=int(precision) if precision is not None else None,
                    image_bytes=_bytes_from_image(row["decoded_image"]),
                ))
    else:
        path = RAW / "MathVerse/testmini.parquet"
        relative = str(path.relative_to(ROOT))
        for index, row in _rows(path):
            meta = row.get("metadata") or {}
            examples.append(Example(
                sample_id=f"mathverse:{row['sample_index']}", source=source,
                split="testmini", original_file=relative, row_index=index,
                question=str(row["question"]), choices=(), gold=str(row["answer"]).strip(),
                question_type="choice" if row.get("question_type") == "multi-choice" else "free_form",
                answer_type="inferred",
                visual_group=str(meta.get("subject") or meta.get("subfield") or "other"),
                source_origin=str(meta.get("source") or "unknown"),
                problem_index=str(row["problem_index"]),
                problem_version=str(row["problem_version"]),
                unit=None, precision=None, image_bytes=_bytes_from_image(row["image"]),
            ))
    if not examples:
        raise RuntimeError(f"{source} 没有读到样本，请检查原始文件")
    missing_images = [item.sample_id for item in examples if not item.image_bytes]
    if missing_images:
        raise RuntimeError(
            f"{source} 有 {len(missing_images)} 条样本缺少图片；多模态基线不能把它们当作普通题目输入。"
            f"示例 ID: {missing_images[:3]}"
        )
    ids = [item.sample_id for item in examples]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"{source} 的样本 ID 不唯一")
    if limit is not None:
        examples = sorted(
            examples,
            key=lambda item: hashlib.sha256(f"{seed}|{item.sample_id}".encode()).digest(),
        )[:limit]
    return sorted(examples, key=lambda item: item.sample_id)


def question_for_prompt(example: Example) -> str:
    """拼题目和选项；绝不把标准答案或 rationale 加进提示词。"""
    question = example.question.strip()
    if example.choices:
        options = "\n".join(f"{chr(65 + i)}. {choice}" for i, choice in enumerate(example.choices))
        question = f"{question}\nChoices:\n{options}"
    return question


def prompt_text(example: Example) -> str:
    """所有模型和图像干预共用同一版本的文字提示。"""
    return f"{PROMPT_INSTRUCTION}\n\nQuestion:\n{question_for_prompt(example)}"


def chat_prompt(processor: Any, example: Example, *, with_image: bool) -> str:
    """调用模型自带 chat template，正确插入图像占位。"""
    content: list[dict[str, str]] = []
    if with_image:
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt_text(example)})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


def decode_image(example: Example) -> Image.Image:
    """实际解码一张图，确保模型拿到 RGB 像素而非文件路径。"""
    if not example.image_bytes:
        raise ValueError(f"样本缺图: {example.sample_id}")
    with Image.open(io.BytesIO(example.image_bytes)) as opened:
        return opened.convert("RGB")


def image_from_result_row(row: dict[str, Any]) -> Image.Image:
    """按逐题结果中的原始文件和行号，重新读取用于人工错题复核的图。"""
    columns = {
        "geometry3k_train_filtered": "images",
        "M3CoT_math_train": "image",
        "MathVista_testmini": "decoded_image",
        "MathVerse_testmini": "image",
    }
    column = columns[row["source"]]
    path = (ROOT / row["original_file"]).resolve()
    if not path.is_relative_to(RAW.resolve()) or not path.is_file():
        raise ValueError("结果行引用的原始文件无效")
    index = int(row["row_index"])
    file = pq.ParquetFile(path)
    offset = 0
    for group in range(file.num_row_groups):
        count = file.metadata.row_group(group).num_rows
        if index < offset + count:
            item = file.read_row_group(group, columns=[column])[column][index - offset].as_py()
            payload = _bytes_from_image(item)
            if not payload:
                raise ValueError(f"原始样本缺图: {row['sample_id']}")
            with Image.open(io.BytesIO(payload)) as opened:
                return opened.convert("RGB")
        offset += count
    raise IndexError(f"Parquet 行号越界: {index}")


def image_for_condition(
    example: Example, condition: str, *, wrong_example: Example | None = None,
) -> Image.Image | None:
    """构造真实、空白或错误图片；文字去图时返回 None。"""
    if condition == "text_only":
        return None
    image = decode_image(example)
    if condition == "image_text":
        return image
    if condition == "blank_image":
        return Image.new("RGB", image.size, "white")
    if condition == "wrong_image":
        if wrong_example is None:
            raise ValueError("wrong_image 需要另一题的图片")
        if (
            wrong_example.sample_id == example.sample_id
            or wrong_example.image_sha256 == example.image_sha256
            or (
                example.problem_index is not None
                and example.problem_index == wrong_example.problem_index
            )
        ):
            raise ValueError("wrong_image 必须来自另一道题且图片字节不同")
        return decode_image(wrong_example)
    raise ValueError(f"未知图像条件: {condition}")


def extract_final_answer(output: str) -> str | None:
    """只接受最后一条非空行中的 FINAL_ANSWER，避免从推理中猜答案。"""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return None
    match = FINAL_LINE.fullmatch(lines[-1])
    return match.group(1).strip() if match and match.group(1).strip() else None


def _gold_choice(example: Example) -> str | None:
    """MathVista 的 gold 是选项内容，其他选择题通常是字母。"""
    if example.source == "MathVista_testmini":
        for index, choice in enumerate(example.choices):
            if choice.strip() == example.gold:
                return chr(65 + index)
        return None
    return example.gold.upper() if CHOICE.fullmatch(example.gold.upper()) else None


def _clean_math(value: str) -> str:
    """做有限的 LaTeX/Unicode 归一，不删除有意义的负号。"""
    text = value.strip().replace("$", "").replace("−", "-").replace("×", "*")
    text = text.replace("÷", "/").replace("π", "pi").replace("√", "sqrt")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\cdot", "*").replace(r"\times", "*")
    text = text.replace(r"\pi", "pi").replace("°", "")
    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
    text = text.replace("{", "(").replace("}", ")").replace("^", "**")
    return text.replace(",", "").replace(" ", "")


def _safe_expression(value: str):
    """仅用允许的 AST 节点建立 SymPy 表达式，不对模型输出 eval。"""
    import sympy as sp

    text = _clean_math(value)
    if not text or len(text) > 120:
        raise ValueError("公式为空或过长")
    # 常见隐式乘法：2x、2(x+1)、)(。复杂 LaTeX 留给人工复核。
    text = re.sub(r"(\d)([xyzabc])\b", r"\1*\2", text)
    text = re.sub(r"(\d)\(", r"\1*(", text)
    text = text.replace(")(", ")*(")
    node = ast.parse(text, mode="eval").body
    symbols = {name: sp.Symbol(name) for name in "xyzabc"}
    symbols["pi"] = sp.pi

    def visit(item: ast.AST, depth: int = 0):
        if depth > 18:
            raise ValueError("公式嵌套过深")
        if isinstance(item, ast.Constant) and type(item.value) in (int, float):
            return sp.Rational(str(item.value))
        if isinstance(item, ast.Name) and item.id in symbols:
            return symbols[item.id]
        if isinstance(item, ast.UnaryOp) and isinstance(item.op, (ast.UAdd, ast.USub)):
            result = visit(item.operand, depth + 1)
            return result if isinstance(item.op, ast.UAdd) else -result
        if isinstance(item, ast.BinOp):
            left, right = visit(item.left, depth + 1), visit(item.right, depth + 1)
            if isinstance(item.op, ast.Add):
                return left + right
            if isinstance(item.op, ast.Sub):
                return left - right
            if isinstance(item.op, ast.Mult):
                return left * right
            if isinstance(item.op, ast.Div):
                return left / right
            if isinstance(item.op, ast.Pow) and right.is_Integer and abs(int(right)) <= 8:
                return left ** right
        if (
            isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
            and item.func.id == "sqrt" and len(item.args) == 1 and not item.keywords
        ):
            return sp.sqrt(visit(item.args[0], depth + 1))
        raise ValueError("公式含不支持的符号或运算")

    return visit(node)


def _answer_kind(example: Example) -> str:
    """依据显式题型、答案类型与 gold 结构选择判题规则。"""
    if example.question_type == "choice":
        return "choice"
    if example.answer_type == "list" or example.gold.strip().startswith("["):
        return "list"
    if example.answer_type in ("integer", "float") or SIMPLE_NUMBER.fullmatch(example.gold):
        return "numeric"
    if FORMULA_SIGNAL.search(example.gold):
        return "formula"
    return "text"


def _decimal(value: str) -> Decimal | None:
    """只接受完整的数字字符串，不从解释文字中寻找最后一个数字。"""
    cleaned = value.strip().replace(",", "")
    if not SIMPLE_NUMBER.fullmatch(value.strip()):
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def score_answer(example: Example, output: str, *, truncated: bool = False) -> dict[str, Any]:
    """按题型判分，并明确区分解析失败、自动判等不足和真正答错。

    correct=None 表示本地规则无法可靠判等；汇总同时报告准确率上下界。
    视觉/推理/计算错误必须人工看图，不能由字符串比较器猜测。
    """
    extracted = extract_final_answer(output)
    kind = _answer_kind(example)
    base: dict[str, Any] = {
        "extracted_answer": extracted,
        "answer_kind": kind,
        "parse_ok": extracted is not None,
        "correct": None,
        "score_status": "unresolved",
        "score_method": None,
        "auto_error_type": "needs_manual_review",
    }
    if extracted is None:
        base.update(
            parse_ok=False, correct=False,
            score_status="truncated" if truncated else "format_error",
            auto_error_type="output_truncated" if truncated else "format_error",
        )
        return base
    if kind == "choice":
        predicted = CHOICE.fullmatch(extracted)
        gold = _gold_choice(example)
        if not predicted or gold is None:
            base.update(parse_ok=False, correct=False, score_status="format_error",
                        auto_error_type="format_error")
            return base
        correct = predicted.group(1).upper() == gold
        base.update(correct=correct, score_status="correct" if correct else "incorrect",
                    score_method="option_letter", auto_error_type=None if correct else "needs_manual_review")
        return base
    if kind == "list":
        try:
            predicted_list = ast.literal_eval(extracted)
            gold_list = ast.literal_eval(example.gold)
            if not isinstance(predicted_list, list) or not isinstance(gold_list, list):
                raise ValueError("不是列表")
        except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
            base.update(parse_ok=False, correct=False, score_status="format_error",
                        auto_error_type="format_error")
            return base
        correct = predicted_list == gold_list
        base.update(correct=correct, score_status="correct" if correct else "incorrect",
                    score_method="list_exact", auto_error_type=None if correct else "needs_manual_review")
        return base
    if kind == "numeric":
        pred = _decimal(extracted)
        gold = _decimal(example.gold)
        if gold is not None and pred is not None:
            if example.answer_type == "float" and example.precision is not None:
                quantum = Decimal(1).scaleb(-example.precision)
                correct = pred.quantize(quantum) == gold.quantize(quantum)
                method = f"decimal_round_{example.precision}"
            else:
                correct = pred == gold
                method = "decimal_exact"
            base.update(correct=correct, score_status="correct" if correct else "incorrect",
                        score_method=method, auto_error_type=None if correct else "needs_manual_review")
            return base
        # 如 1/2 与 0.5，可走安全的符号判等；不接受自由文字夹数字。
        if pred is None and FORMULA_SIGNAL.search(extracted):
            kind = "formula"
        else:
            base.update(parse_ok=False, correct=False, score_status="format_error",
                        auto_error_type="format_error")
            return base
    if kind == "formula":
        if _clean_math(extracted) == _clean_math(example.gold):
            base.update(correct=True, score_status="correct", score_method="formula_canonical",
                        auto_error_type=None)
            return base
        try:
            import sympy as sp
            diff = sp.simplify(_safe_expression(extracted) - _safe_expression(example.gold))
            correct = diff == 0
        except (SyntaxError, ValueError, TypeError, OverflowError, ZeroDivisionError):
            base.update(score_method="formula_needs_review")
            return base
        base.update(correct=correct, score_status="correct" if correct else "incorrect",
                    score_method="formula_symbolic", auto_error_type=None if correct else "needs_manual_review")
        return base
    # 文本答案只做严格大小写与空白归一；不同表述可能等价，故错误留待复核。
    normalize = lambda text: " ".join(text.casefold().strip().split())
    correct = normalize(extracted) == normalize(example.gold)
    base.update(correct=correct, score_status="correct" if correct else "incorrect",
                score_method="text_strict", auto_error_type=None if correct else "needs_manual_review")
    return base


def _p95(values: list[float]) -> float | None:
    """最近秩 P95，避免小样本时插值造成不直观的 token 数。"""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def summarize_rows(rows: list[dict[str, Any]], *, include_groups: bool = True) -> dict[str, Any]:
    """计算五类指标；未解析和未可靠判分始终分开。"""
    n = len(rows)
    correct = sum(row["score_status"] == "correct" for row in rows)
    unresolved = sum(row["score_status"] == "unresolved" for row in rows)
    parsed = sum(bool(row["parse_ok"]) for row in rows)
    lengths = [int(row["generated_tokens"]) for row in rows]
    duration = [float(row["total_seconds"]) for row in rows]
    result: dict[str, Any] = {
        "n": n,
        "base_problem_n": len({
            str(row["problem_index"]) for row in rows
            if row.get("problem_index") is not None
        }) if any(row.get("problem_index") is not None for row in rows) else None,
        "correct": correct,
        "unresolved": unresolved,
        "format_errors": sum(row["score_status"] == "format_error" for row in rows),
        "accuracy_lower_bound": correct / n if n else None,
        "accuracy_upper_bound": (correct + unresolved) / n if n else None,
        "accuracy_auto_resolved": correct / (n - unresolved) if n > unresolved else None,
        "parse_success_rate": parsed / n if n else None,
        "generated_tokens_mean": round(statistics.mean(lengths), 3) if lengths else None,
        "generated_tokens_p50": statistics.median(lengths) if lengths else None,
        "generated_tokens_p95": _p95(lengths),
        "truncation_rate": sum(bool(row["truncated"]) for row in rows) / n if n else None,
        "total_seconds": round(sum(duration), 3),
        "mean_seconds_per_question": round(statistics.mean(duration), 3) if duration else None,
        "peak_vram_gib": round(max((float(row["peak_vram_gib"]) for row in rows), default=0), 3),
        "status_counts": {
            status: sum(row["score_status"] == status for row in rows)
            for status in ("correct", "incorrect", "unresolved", "format_error", "truncated")
        },
    }
    if include_groups:
        groups: dict[str, dict[str, dict[str, Any]]] = {}
        for field in ("question_type", "answer_kind", "visual_group", "problem_version", "source_origin"):
            values = sorted({str(row.get(field)) for row in rows if row.get(field) is not None})
            groups[field] = {
                value: summarize_rows(
                    [row for row in rows if str(row.get(field)) == value], include_groups=False,
                )
                for value in values
            }
        result["groups"] = groups
    return result


def paired_vision_delta(
    image_rows: list[dict[str, Any]], text_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """在完全相同的样本 ID 上计算去图准确率差及按题型的分组差。"""
    left = {row["sample_id"]: row for row in image_rows}
    right = {row["sample_id"]: row for row in text_rows}
    if left.keys() != right.keys():
        raise ValueError("去图对照必须使用完全相同的样本")
    ids = sorted(left)

    def delta(subset: list[str]) -> dict[str, Any]:
        image = [left[key] for key in subset]
        text = [right[key] for key in subset]
        image_acc = summarize_rows(image, include_groups=False)["accuracy_lower_bound"]
        text_acc = summarize_rows(text, include_groups=False)["accuracy_lower_bound"]
        return {
            "n": len(subset),
            "accuracy_image_text_lower_bound": image_acc,
            "accuracy_text_only_lower_bound": text_acc,
            "delta_vision_lower_bound": image_acc - text_acc if subset else None,
        }

    grouped = {}
    for field in ("question_type", "visual_group", "problem_version"):
        grouped[field] = {
            value: delta([key for key in ids if str(left[key].get(field)) == value])
            for value in sorted({str(left[key].get(field)) for key in ids if left[key].get(field) is not None})
        }
    return {"overall": delta(ids), "groups": grouped}
