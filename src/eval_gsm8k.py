#!/usr/bin/env python3
"""使用本地 Qwen3 模型进行可复现的 GSM8K 零样本评测。

本脚本只进行推理和计分，不包含训练、梯度更新或参数保存。
这里的 accuracy 使用项目自定义的宽松数字判分；若需核对 GSM8K
官方示例的严格 #### 判分，请对原始 JSONL 运行 score_gsm8k_official.py。
开发集从 GSM8K main/train 按题目哈希稳定划出；独立的 main/test
需要显式传入 --final-test，并且每次必须评测完整测试集。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# 以脚本所在位置定位项目根目录，避免运行命令时依赖当前工作目录。
ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "datasets/raw/gsm8k/main/train-00000-of-00001.parquet"
TEST = ROOT / "datasets/raw/gsm8k/main/test-00000-of-00001.parquet"
# 所有模型共用同一条零样本指令，要求用 GSM8K 原有的 #### 格式提交最终答案。
# 提示词保持英文，避免更改此前 baseline 的评测条件。
INSTRUCTION = (
    "Solve the following math problem step by step. "
    "End your response with the final numerical answer in the form #### number.\n\n"
)
# NUMBER 用于识别可选正负号、美元符号、千分位和小数；
# BOXED 兼容模型以 LaTeX \boxed{数字} 形式提交的答案。
NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?(?!\w)")
BOXED = re.compile(r"\\boxed\s*\{\s*([^{}]+?)\s*\}")


def parse_single_number(text: str) -> str | None:
    """从一段候选答案中提取唯一的数字，并转成统一的十进制字符串。

    参数：
        text: 最终答案标记之后的文本，或 \\boxed{...} 内的文本。

    返回：
        若恰好匹配一个数字，返回规范化后的字符串；否则返回 None。
        例如 ``$1,200.0`` 会转换为 ``1.2E+3``。使用 Decimal 是为了
        避免浮点数比较时的舍入误差。出现多个数字时不猜测哪个才是答案。
    """
    matches = NUMBER.findall(text)
    if len(matches) != 1:
        return None
    try:
        return str(Decimal(matches[0].replace(",", "").replace("$", "")).normalize())
    except InvalidOperation:
        return None


def normalized_number(text: str) -> tuple[str | None, str | None]:
    """只从明确的最终答案标记中读取数字，避免误取推理过程的中间结果。

    优先读取最后一个 ``####`` 后面的唯一数字；如果未能成功解析，
    再尝试最后一个 ``\\boxed{...}``。标准答案和模型输出共用此函数，
    因而两侧应用完全相同的数字规范化规则。

    参数：
        text: GSM8K 标准答案或模型生成的完整文本。

    返回：
        ``(规范化数字, 答案格式)``，格式为 ``"####"`` 或 ``"boxed"``；
        没有无歧义的最终答案时返回 ``(None, None)``，评测时记为错误。
    """
    # rsplit 只取最后一个 ####，防止前面引用题目或重复作答时误取旧答案。
    if "####" in text:
        value = parse_single_number(text.rsplit("####", 1)[1])
        if value is not None:
            return value, "####"
    # 有些模型不用 #### 而使用数学排版中的方框答案，允许这一种回退格式。
    boxes = BOXED.findall(text)
    if boxes:
        value = parse_single_number(boxes[-1])
        if value is not None:
            return value, "boxed"
    return None, None


def load_rows(split: str, limit: int | None) -> list[dict]:
    """按指定划分读取 GSM8K 题目与标准答案。

    参数：
        split: ``"dev"`` 使用 main/train 中固定划出的开发题；
            ``"test"`` 使用原始 main/test，不混入训练数据。
        limit: 仅开发集可用的前 N 题限制，便于快速检查运行流程。

    返回：
        字典列表，每条记录包含 ``question`` 和 ``answer`` 两列。

    异常：
        ValueError: 对封存的测试集使用 limit，防止只挑部分测试题报告结果。

    开发集的划分方法：对 ``"42:" + question`` 计算 SHA-256，取摘要
    前 64 位并映射到 [0, 1)，保留小于 0.10 的题目。这个选择只依赖题目
    内容，不依赖 Parquet 行顺序；42 是固定种子，便于重复运行。
    """
    if split == "test":
        if limit is not None:
            raise ValueError("The sealed test must run in full; --limit is only for dev.")
        path = TEST
    else:
        path = TRAIN
    # 只读取评测需要的两列，保留 GSM8K 原始 train/test 文件划分。
    rows = pq.read_table(path, columns=["question", "answer"]).to_pylist()
    if split == "dev":
        rows = [
            row for row in rows
            if int.from_bytes(hashlib.sha256(("42:" + row["question"]).encode()).digest()[:8], "big")
            / 2**64 < 0.10
        ]
        if limit is not None:
            rows = rows[:limit]
    return rows


def make_parser() -> argparse.ArgumentParser:
    """定义命令行参数及默认值，供同一评测脚本切换 0.6B/1.7B 模型。

    默认运行开发集；正式测试必须额外传入 ``--split test --final-test``。
    ``--max-new-tokens`` 限制的是每题新生成的 token 数，不含提示词；
    ``--batch-size`` 控制一次并行处理的题目数，主要影响速度和显存。

    返回：
        尚未解析命令行的 ArgumentParser；参数合法性在 main 中检查。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["Qwen3-0.6B", "Qwen3-1.7B"], default="Qwen3-1.7B")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--final-test", action="store_true", help="Explicitly acknowledge a sealed test run")
    parser.add_argument("--limit", type=int, help="For a dev smoke run only")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/evaluations")
    return parser


def main() -> None:
    """执行完整的零样本评测：校验参数、推理、计分并保存可复查记录。

    先读取本地数据和模型，再按批次生成答案。每道题写一行 JSONL，
    包括原始输出、抽取的答案和对错；结束后写汇总 JSON，记录准确率、
    资源 revision、生成参数、运行环境、耗时和显存峰值。整个过程不会
    计算训练损失，也不会调用反向传播或优化器更新模型参数。
    """
    # 测试集只在评测协议确定后显式运行；开发集可以反复用于检查和调参。
    args = make_parser().parse_args()
    if args.split == "test" and not args.final_test:
        raise SystemExit("Sealed test requires --final-test after the evaluation protocol is frozen.")
    if args.split == "dev" and args.final_test:
        raise SystemExit("--final-test is only valid with --split test.")
    if args.limit is not None and (args.limit < 1 or args.split != "dev"):
        raise SystemExit("--limit must be positive and is only allowed for dev.")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise SystemExit("Batch size and max new tokens must be positive.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; run in the project Conda environment with GPU access.")

    # local_files_only=True 保证评测只使用项目中已记录版本的本地权重。
    rows = load_rows(args.split, args.limit)
    model_path = ROOT / "models" / args.model
    # Decoder-only 模型批量生成时使用左侧 padding，让每条输入的末端
    # 都对齐到待预测位置，避免较短题目的生成从填充 token 后面开始。
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        # 模型未单独定义 pad token 时，沿用 eos token 供批处理补齐。
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16)
    # eval() 关闭训练模式中的随机行为；BF16 降低显存占用。
    model.to(args.device).eval()
    # 从模型加载结束后重新计 GPU 分配峰值，便于记录本次评测的峰值。
    torch.cuda.reset_peak_memory_stats(args.device)
    # 时间戳和模型/数据划分共同组成文件名，方便比较不同运行。
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{timestamp}_{args.model}_{args.split}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / f"{run_name}.jsonl"
    summary_path = args.output_dir / f"{run_name}.json"
    start = time.monotonic()
    correct = missing = output_tokens = 0
    # x 模式拒绝覆盖同名结果；每批结束后 flush，即使中途退出也能保留记录。
    with predictions_path.open("x", encoding="utf-8") as stream:
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset : offset + args.batch_size]
            # 用模型自带的聊天模板组织 user 消息；关闭 Qwen3 thinking 模式，
            # 使两种模型遵循相同的直接作答协议。这里没有提供示例，属于零样本评测。
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": INSTRUCTION + row["question"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in batch
            ]
            # tokenizer 将字符串转成 token ID，并把这一批补齐为相同长度。
            inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(args.device)
            # inference_mode 不建立梯度图；do_sample=False 使用贪心解码，
            # 避免采样随机性。达到 eos 或 max_new_tokens 时停止生成。
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=model.generation_config.eos_token_id,
                )
            # generate 返回的是“输入 token + 新生成 token”；所有输入已补齐，
            # 因此可以按同一个 prompt_width 截去整段提示词，只解码模型回答。
            prompt_width = inputs.input_ids.shape[1]
            for row, sequence in zip(batch, generated[:, prompt_width:]):
                output = tokenizer.decode(sequence, skip_special_tokens=True).strip()
                # GSM8K 的 answer 含解题过程，最终数字通常在 #### 后面。
                # 两侧都先抽取并规范化，再做精确字符串比较。
                prediction, answer_format = normalized_number(output)
                gold, _ = normalized_number(row["answer"])
                if gold is None:
                    raise ValueError("Gold answer has no unambiguous #### number")
                # 这是项目宽松规则，不等同于官方 dataset.py:is_correct。
                is_correct = prediction == gold
                correct += is_correct
                # 未按指定格式给出明确答案时，prediction 为 None，计作错误。
                missing += prediction is None
                # 统计非 padding 的生成 token，用于估算吞吐。若 pad token
                # 与 eos token 相同，结束符也会被排除，因此不是严格 token 总数。
                output_tokens += int((sequence != tokenizer.pad_token_id).sum())
                # 保留原始生成文本，方便之后检查错题和答案提取失败的原因。
                stream.write(json.dumps({
                    "question": row["question"], "gold": gold,
                    "prediction": prediction, "correct": is_correct,
                    "answer_format": answer_format, "output": output,
                }, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{min(offset + len(batch), len(rows))}/{len(rows)} correct={correct} missing={missing}", flush=True)
    # 汇总阶段从资源清单读取固定 revision，而不是只记录可变的模型名称。
    elapsed = time.monotonic() - start
    resource_manifest = json.loads((ROOT / "manifests/huggingface.json").read_text())
    model_resource = next(item for item in resource_manifest["resources"] if item["path"] == str(model_path.relative_to(ROOT)))
    data_resource = next(item for item in resource_manifest["resources"] if item["path"] == "datasets/raw/gsm8k")
    # 汇总包含评测条件和脚本自身的 SHA-256，便于日后核对不同 baseline。
    # 修改本文件的注释也会改变该哈希；已有结果文件记录的是当时脚本版本。
    summary = {
        "run_name": run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_path": str(model_path.relative_to(ROOT)),
        "model_revision": model_resource["revision"],
        "split": args.split,
        "data_path": str((TEST if args.split == "test" else TRAIN).relative_to(ROOT)),
        "data_revision": data_resource["revision"],
        "development_split": {"seed": 42, "hash": "sha256('42:' + question) first 64 bits / 2**64 < 0.10"} if args.split == "dev" else None,
        "limit": args.limit,
        "num_questions": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "scoring_protocol": "project_relaxed_last_####_or_boxed_decimal",
        "missing_final_marker_or_ambiguous_answer": missing,
        "prompt_instruction": INSTRUCTION,
        "chat_template": "Qwen3 apply_chat_template(add_generation_prompt=True, enable_thinking=False)",
        "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size},
        "device": args.device,
        "elapsed_seconds": elapsed,
        "generated_tokens": output_tokens,
        "generated_tokens_per_second": output_tokens / elapsed,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": importlib.metadata.version("transformers")},
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "resource_manifest": "manifests/huggingface.json",
        "predictions_path": str(predictions_path.relative_to(ROOT)),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
