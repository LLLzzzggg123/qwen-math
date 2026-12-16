"""GRPO B 量化实验共用路径、输入和权重检查。"""
import hashlib
import json
import math
import os
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/Qwen3-VL-4B-Instruct"
ADAPTER = ROOT / "models/adapters/visualmath/grpo/cpv_b_full_resume100_20261208/final_adapter"
ADAPTER_SHA = "3ff6bc49eac39fc3fac6fea45ccdf3b5671bba9953adeea5f9c976cf852ff999"
TEMPLATE = ROOT / "models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16/chat_template.jinja"
MERGED = ROOT / "models/merged/grpo_b_bf16"
MODELS = {"bf16": MERGED, **{m: ROOT / f"models/quantized/grpo_b_{m}" for m in ("awq", "gptq", "int8")}}
RESULTS = ROOT / "results/quantization"
DATA = ROOT / "datasets/processed/visualmath"
VAL = DATA / "sft/llamafactory_cot_v2/m3cot_math_cot_v2_validation.json"
FILES = {"train": VAL.with_name("m3cot_math_cot_v2_train.json"), "validation": VAL,
         "test": DATA / "eval/llamafactory_v2/m3cot_math_cot_v2_test.json"}
CALIBRATION = RESULTS / "calibration.json"
PREFLIGHT = ROOT / "results/visualmath/grpo/eval/cpv_20261208/preflight.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def gpu(index):
    """在导入 torch 之前限定物理 GPU。"""
    os.environ.update(CUDA_VISIBLE_DEVICES=str(index), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def rows(split):
    data = json.loads(FILES[split].read_text())
    n = {"train": 812, "validation": 112, "test": 241}[split]
    if len(data) != n or len({r["id"] for r in data}) != n or any(r["split"] != split for r in data):
        raise ValueError(f"{split} 数据划分、数量或 ID 异常")
    return data


def user_input(row):
    """只提取题图和 user 消息，保留图像标记后的换行。"""
    message = row["messages"][0]
    text = message["content"]
    if message["role"] != "user" or len(row["images"]) != 1 or not text.startswith("<image>\n") or text.count("<image>") != 1:
        raise ValueError(f"预期单图单轮输入：{row['id']}")
    return dict(id=row["id"], topic=row["topic"], image=row["images"][0],
                image_sha256=row["image_sha256"], text=text.removeprefix("<image>"))


def picture(item):
    """沿用原评测的像素预算，在调用 Qwen Processor 前缩放。"""
    path = Path(item["image"])
    if sha(path) != item["image_sha256"]:
        raise ValueError(f"图片变化：{path}")
    with Image.open(path) as image:
        area = image.width * image.height
        scale = math.sqrt(min(589824, max(1024, area)) / area)
        if scale != 1:
            image = image.resize(tuple(int(x * scale) for x in image.size))
        return image.convert("RGB")


def processor():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(BASE, local_files_only=True)
    proc.chat_template = proc.tokenizer.chat_template = TEMPLATE.read_text()
    return proc


def encode(proc, item):
    content = [{"type": "image"}, {"type": "text", "text": item["text"]}]
    prompt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return proc(text=[prompt], images=[picture(item)], return_tensors="pt")


def weight_bytes(path):
    return sum(p.stat().st_size for p in path.glob("*.safetensors"))
