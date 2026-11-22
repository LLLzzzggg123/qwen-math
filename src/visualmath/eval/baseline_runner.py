"""Qwen3-VL 基线推理循环、逐题落盘和可复现实验清单。"""

from __future__ import annotations

import csv
import copy
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .baseline import (
    PROMPT_INSTRUCTION,
    PROMPT_VERSION,
    ROOT,
    SOURCES,
    Example,
    chat_prompt,
    image_for_condition,
    load_examples,
    score_answer,
    summarize_rows,
)


MODEL_NAMES = ("Qwen3-VL-2B-Instruct", "Qwen3-VL-4B-Instruct")
CONDITIONS = ("image_text", "text_only", "blank_image", "wrong_image")
RESULTS = ROOT / "results/visualmath/baseline"
FROZEN_PROTOCOL = ROOT / "configs/visualmath/inference/baseline_v1.json"


def sha256_file(path: Path) -> str:
    """记录实际执行代码的哈希，防止不同判分器混入同一结果。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_revision(repo_id: str) -> str:
    """从下载时固定的本地资源清单获取模型/数据 revision。"""
    manifest = json.loads((ROOT / "manifests/visualmath_huggingface.json").read_text())
    for resource in manifest["resources"]:
        if resource["repo_id"] == repo_id:
            return resource["revision"]
    raise KeyError(f"资源清单缺少 {repo_id}")


def choose_device() -> str:
    """按项目约定选 GPU：已映射 2、3 时用 cuda:0，否则用物理 cuda:2。"""
    import torch

    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("没有可见 CUDA GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return "cuda:0"
    return "cuda:2" if count >= 3 else "cuda:0"


@dataclass(frozen=True)
class RunConfig:
    """会影响结果的参数；temperature 固定为 0/贪婪生成。"""

    model_name: str
    source: str
    condition: str = "image_text"
    max_new_tokens: int = 512
    image_token_budget: int = 512
    batch_size: int = 1
    seed: int = 42
    limit: int | None = None
    device: str = "auto"
    sealed: bool = False

    def validate(self) -> None:
        """检查模型、数据边界和可比较的基础配置。"""
        if self.model_name not in MODEL_NAMES:
            raise ValueError(f"model_name 必须是 {MODEL_NAMES}")
        if self.source not in SOURCES:
            raise ValueError(f"source 必须是 {tuple(SOURCES)}")
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition 必须是 {CONDITIONS}")
        if not 1 <= self.max_new_tokens <= 4096:
            raise ValueError("max_new_tokens 应在 1..4096")
        if not 64 <= self.image_token_budget <= 4096:
            raise ValueError("image_token_budget 应在 64..4096")
        if not 1 <= self.batch_size <= 32:
            raise ValueError("batch_size 应在 1..32")
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit 必须为正整数")
        if SOURCES[self.source] == "sealed_test":
            if not self.sealed:
                raise ValueError("testmini 为封存评测；冻结协议后显式设置 sealed=True")
            if self.limit is not None:
                raise ValueError("正式封存评测必须完整运行 testmini，不能用 limit 挑题")
            protocol = json.loads(FROZEN_PROTOCOL.read_text(encoding="utf-8"))
            expected = {
                "frozen": True,
                "prompt_version": PROMPT_VERSION,
                "temperature": 0,
                "image_token_budget": self.image_token_budget,
                "batch_size": self.batch_size,
                "seed": self.seed,
            }
            for key, value in expected.items():
                if protocol.get(key) != value:
                    raise ValueError(f"封存协议不匹配: {key}，请只在开发数据上确定后冻结配置")
            if self.source not in protocol["sources"] or self.condition not in protocol["conditions"]:
                raise ValueError("数据源或图像条件不在封存协议中")
            if self.max_new_tokens not in protocol["max_new_tokens_by_model"][self.model_name]:
                raise ValueError("max_new_tokens 不在该模型的预先冻结比较设置中")
        elif self.sealed:
            raise ValueError("开发数据不使用 sealed=True")
        if self.condition == "wrong_image" and self.limit == 1:
            raise ValueError("wrong_image 至少需要两条样本")


class BaselineModel:
    """显式加载处理器和模型，并展示文字、图像到 generate 的数据流。"""

    def __init__(self, model_name: str, device: str = "auto") -> None:
        """只加载本地固定权重；不访问 Hugging Face 网络。"""
        if model_name not in MODEL_NAMES:
            raise ValueError(f"未知模型 {model_name}")
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.model_name = model_name
        self.model_dir = ROOT / "models" / model_name
        self.device = choose_device() if device == "auto" else device
        if not self.model_dir.is_dir():
            raise FileNotFoundError(self.model_dir)
        started = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            self.model_dir, local_files_only=True,
        )
        # 自回归 batch 生成时左填充，否则短样本会在 pad 后继续生成。
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_dir, dtype=torch.bfloat16, device_map=self.device,
            local_files_only=True,
        ).eval()
        self.greedy_config = copy.deepcopy(self.model.generation_config)
        self.greedy_config.do_sample = False
        self.greedy_config.temperature = None
        self.greedy_config.top_p = None
        self.greedy_config.top_k = None
        self.load_seconds = time.perf_counter() - started

    def prepare_batch(
        self,
        examples: list[Example],
        *,
        condition: str,
        image_token_budget: int,
        wrong_examples: list[Example] | None = None,
    ):
        """聊天模板→文字 token；图像→像素 patch 与 image_grid_thw。

        Qwen3-VL 当前处理器使用约 32×32 像素对应一个合并后视觉 token。
        size 为处理器的面积上下限，不等于把图像强制拉伸成固定宽高。
        """
        if not examples:
            raise ValueError("空 batch")
        if condition not in CONDITIONS:
            raise ValueError(f"未知条件 {condition}")
        if wrong_examples is not None and len(wrong_examples) != len(examples):
            raise ValueError("wrong_examples 长度必须等于 examples")
        with_image = condition != "text_only"
        prompts = [chat_prompt(self.processor, example, with_image=with_image) for example in examples]
        kwargs: dict[str, Any] = {
            "text": prompts,
            "return_tensors": "pt",
            "padding": True,
        }
        if with_image:
            images = [
                image_for_condition(
                    example, condition,
                    wrong_example=wrong_examples[index] if wrong_examples else None,
                )
                for index, example in enumerate(examples)
            ]
            kwargs["images"] = images
            kwargs["size"] = {
                "shortest_edge": 65536,
                "longest_edge": image_token_budget * 32 * 32,
            }
        encoded = self.processor(**kwargs)
        input_lengths = encoded["attention_mask"].sum(-1).tolist()
        grids = encoded.get("image_grid_thw")
        grid_list = grids.tolist() if grids is not None else [None] * len(examples)
        merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))
        visual_tokens = [
            grid[0] * grid[1] * grid[2] // (merge_size * merge_size) if grid else 0
            for grid in grid_list
        ]
        metadata = [
            {
                "input_tokens": int(input_lengths[index]),
                "image_grid_thw": grid_list[index],
                "visual_tokens": visual_tokens[index],
                "prompt_sha256": hashlib.sha256(prompts[index].encode()).hexdigest(),
            }
            for index in range(len(examples))
        ]
        return encoded.to(self.model.device), metadata

    def forward_top_tokens(
        self, example: Example, *, condition: str = "image_text",
        image_token_budget: int = 512, top_k: int = 5,
    ) -> dict[str, Any]:
        """教学检查：只做一次前向，查看最后位置的 token 概率和张量形状。"""
        encoded, metadata = self.prepare_batch(
            [example], condition=condition, image_token_budget=image_token_budget,
        )
        with self.torch.inference_mode():
            result = self.model(**encoded, use_cache=False, return_dict=True)
        logits = result.logits[0, -1, :]
        probabilities = self.torch.softmax(logits.float(), dim=-1)
        top = self.torch.topk(probabilities, k=top_k)
        tokens = [
            {
                "token_id": int(token),
                "text": self.processor.tokenizer.decode([int(token)]),
                "probability": round(float(prob), 5),
            }
            for token, prob in zip(top.indices.tolist(), top.values.tolist())
        ]
        return {
            **metadata[0],
            "input_ids_shape": list(encoded["input_ids"].shape),
            "pixel_values_shape": list(encoded["pixel_values"].shape)
            if "pixel_values" in encoded else None,
            "logits_shape": list(result.logits.shape),
            "next_token_top_k": tokens,
        }

    def generate_batch(
        self,
        examples: list[Example],
        *,
        condition: str,
        image_token_budget: int,
        max_new_tokens: int,
        wrong_examples: list[Example] | None = None,
    ) -> list[dict[str, Any]]:
        """显式同步 GPU 计时、贪婪生成、剥离 prompt，再逐题解码。"""
        started = time.perf_counter()
        encoded, metadata = self.prepare_batch(
            examples, condition=condition, image_token_budget=image_token_budget,
            wrong_examples=wrong_examples,
        )
        preprocess_seconds = time.perf_counter() - started
        device = self.model.device
        self.torch.cuda.synchronize(device)
        self.torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                generation_config=self.greedy_config,
                use_model_defaults=False,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )
        self.torch.cuda.synchronize(device)
        generate_seconds = time.perf_counter() - started
        peak_gib = self.torch.cuda.max_memory_allocated(device) / 1024**3
        prompt_width = int(encoded["input_ids"].shape[1])
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        for index, example in enumerate(examples):
            token_ids = output[index, prompt_width:].tolist()
            # generate 在整个 batch 结束前可能给已完成样本填 pad，先截到 EOS。
            first_eos = next((i for i, value in enumerate(token_ids) if value in eos_ids), None)
            if first_eos is not None:
                token_ids = token_ids[:first_eos + 1]
            text = self.processor.decode(token_ids, skip_special_tokens=True).strip()
            truncated = len(token_ids) >= max_new_tokens and (
                not token_ids or token_ids[-1] not in eos_ids
            )
            score = score_answer(example, text, truncated=truncated)
            results.append({
                **example.public_metadata(),
                **metadata[index],
                **score,
                "condition": condition,
                "model_name": self.model_name,
                "raw_output": text,
                "generated_tokens": len(token_ids),
                "truncated": truncated,
                "preprocess_seconds": round(preprocess_seconds / len(examples), 6),
                "generate_seconds": round(generate_seconds / len(examples), 6),
                "total_seconds": round((preprocess_seconds + generate_seconds) / len(examples), 6),
                "peak_vram_gib": round(peak_gib, 3),
            })
        return results


def _run_identity(config: RunConfig, examples: list[Example]) -> tuple[dict[str, Any], str]:
    """把资源 revision、代码哈希和样本清单加入运行身份。"""
    source_repo = {
        "geometry3k_train_filtered": "hiyouga/geometry3k",
        "M3CoT_math_train": "LightChen2333/M3CoT",
        "MathVista_testmini": "AI4Math/MathVista",
        "MathVerse_testmini": "AI4Math/MathVerse",
    }[config.source]
    selected = "\n".join(
        f"{example.sample_id}|{example.image_sha256}|"
        f"{hashlib.sha256(example.question.encode()).hexdigest()}|"
        f"{hashlib.sha256(example.gold.encode()).hexdigest()}"
        for example in examples
    )
    env_name = Path(sys.prefix).name
    pip_lock = ROOT / "manifests" / f"{env_name}-pip-freeze.txt"
    identity = {
        "model_name": config.model_name,
        "model_revision": resource_revision(f"Qwen/{config.model_name}"),
        "source": config.source,
        "source_revision": resource_revision(source_repo),
        "condition": config.condition,
        "max_new_tokens": config.max_new_tokens,
        "image_token_budget": config.image_token_budget,
        "batch_size": config.batch_size,
        "seed": config.seed,
        "limit": config.limit,
        "device": config.device,
        "sealed": config.sealed,
        "temperature": 0,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(PROMPT_INSTRUCTION.encode()).hexdigest(),
        "selected_n": len(examples),
        "selected_samples_sha256": hashlib.sha256(selected.encode()).hexdigest(),
        "resource_manifest_sha256": sha256_file(
            ROOT / "manifests/visualmath_huggingface.json"
        ),
        "python": sys.version.split()[0],
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
        "environment_name": env_name,
        "pip_lock_sha256": sha256_file(pip_lock) if pip_lock.is_file() else None,
        "baseline_code_sha256": sha256_file(Path(__file__).with_name("baseline.py")),
        "runner_code_sha256": sha256_file(Path(__file__)),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "frozen_protocol_sha256": sha256_file(FROZEN_PROTOCOL) if config.sealed else None,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity, digest


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取结果，同时检测截断或损坏的行。"""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run_to_disk(config: RunConfig, *, output_dir: Path = RESULTS) -> dict[str, Any]:
    """按 batch 保存原始预测，可在中断后以同一配置跳过已完成样本。"""
    config.validate()
    examples = load_examples(config.source, limit=config.limit, seed=config.seed)
    if config.condition == "wrong_image" and len(examples) < 2:
        raise ValueError("wrong_image 至少需要两道题")
    identity, digest = _run_identity(config, examples)
    run_name = (
        f"{config.model_name}_{config.source}_{config.condition}_"
        f"out{config.max_new_tokens}_img{config.image_token_budget}_{digest[:12]}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / f"{run_name}.config.json"
    rows_path = output_dir / f"{run_name}.jsonl"
    summary_path = output_dir / f"{run_name}.summary.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old["digest"] != digest or old["identity"] != identity:
            raise RuntimeError(f"已有同名但配置不同的运行: {config_path}")
    else:
        config_path.write_text(
            json.dumps({"digest": digest, "identity": identity}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    old_rows = read_jsonl(rows_path)
    expected_ids = {example.sample_id for example in examples}
    old_ids = {row["sample_id"] for row in old_rows}
    if len(old_ids) != len(old_rows) or not old_ids <= expected_ids:
        raise RuntimeError(f"已有预测重复或样本清单不匹配: {rows_path}")
    if summary_path.exists() and len(old_rows) == len(examples):
        old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if old_summary.get("rows_sha256") != sha256_file(rows_path):
            raise RuntimeError(f"逐题结果哈希不匹配: {rows_path}")
        return old_summary

    pending = [example for example in examples if example.sample_id not in old_ids]
    load_seconds = 0.0
    if pending:
        runner = BaselineModel(config.model_name, config.device)
        load_seconds = runner.load_seconds
        positions = {example.sample_id: index for index, example in enumerate(examples)}

        def wrong_for(item: Example) -> Example:
            """顺序选下一道不同基础题、不同图片的错图。"""
            position = positions[item.sample_id]
            for offset in range(1, len(examples)):
                candidate = examples[(position + offset) % len(examples)]
                if (
                    candidate.image_sha256 != item.image_sha256
                    and (
                        item.problem_index is None
                        or candidate.problem_index != item.problem_index
                    )
                ):
                    return candidate
            raise ValueError("找不到不同题的错图")

        with rows_path.open("a", encoding="utf-8") as handle:
            for start in range(0, len(pending), config.batch_size):
                batch = pending[start:start + config.batch_size]
                wrong = (
                    [wrong_for(item) for item in batch]
                    if config.condition == "wrong_image" else None
                )
                results = runner.generate_batch(
                    batch, condition=config.condition,
                    image_token_budget=config.image_token_budget,
                    max_new_tokens=config.max_new_tokens,
                    wrong_examples=wrong,
                )
                for row in results:
                    row.update(
                        run_digest=digest,
                        max_new_tokens=config.max_new_tokens,
                        image_token_budget=config.image_token_budget,
                        batch_size=config.batch_size,
                        prompt_version=PROMPT_VERSION,
                    )
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"{run_name}: {len(old_rows) + start + len(batch)}/{len(examples)}",
                    flush=True,
                )
        del runner

    rows = read_jsonl(rows_path)
    if len(rows) != len(examples):
        raise RuntimeError(f"结果行数不完整: {len(rows)}/{len(examples)}")
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "run_digest": digest,
        "identity": identity,
        "model_load_seconds_this_process": round(load_seconds, 3),
        "metrics": summarize_rows(rows),
        "rows_path": str(rows_path),
        "rows_sha256": sha256_file(rows_path),
        "config_path": str(config_path),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


REVIEW_TYPES = (
    "visual_recognition", "visual_relation", "math_reasoning",
    "calculation", "format_error", "output_truncated", "other_or_uncertain",
)


def write_review_queue(
    rows_paths: list[Path], output_csv: Path, *, max_rows: int = 100,
) -> int:
    """从错题/未判定题中按题型与来源轮取，留人工判断视觉与数学错误。"""
    if max_rows <= 0:
        raise ValueError("max_rows 必须为正数")
    all_candidates = []
    for path in rows_paths:
        for row in read_jsonl(path):
            if row["score_status"] != "correct":
                all_candidates.append(row)
    # 同一基础题若多个模型都错，只占人工复核的一题；优先保留 4B/512。
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    priority = lambda row: (
        row["model_name"] != "Qwen3-VL-4B-Instruct",
        row.get("max_new_tokens") != 512,
        row["condition"] != "image_text",
    )
    for row in sorted(all_candidates, key=priority):
        base_id = (
            row.get("problem_index") if row["source"] == "MathVerse_testmini"
            else row["sample_id"]
        )
        unique.setdefault((row["source"], str(base_id)), row)
    candidates = list(unique.values())
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in candidates:
        key = (row["source"], row["question_type"], row["score_status"])
        buckets.setdefault(key, []).append(row)
    for rows in buckets.values():
        rows.sort(key=lambda row: hashlib.sha256(
            f"{row['model_name']}|{row['sample_id']}|{row['condition']}".encode()
        ).digest())
    selected = []
    while len(selected) < max_rows and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(selected) < max_rows:
                selected.append(buckets[key].pop())
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        with output_csv.open(encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle))
        if any(
            row.get("manual_error_type") or row.get("manual_correct") or row.get("evidence")
            for row in existing
        ):
            raise FileExistsError(
                f"人工复核已填写，拒绝覆盖: {output_csv}；请先另存或换输出路径"
            )
    columns = (
        "model_name", "source", "sample_id", "condition", "max_new_tokens",
        "image_token_budget", "question_type",
        "visual_group", "score_status", "question", "gold", "extracted_answer",
        "raw_output", "original_file", "row_index", "image_sha256",
        "manual_error_type", "manual_correct", "evidence",
    )
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in selected:
            writer.writerow({column: row.get(column, "") for column in columns})
    return len(selected)
