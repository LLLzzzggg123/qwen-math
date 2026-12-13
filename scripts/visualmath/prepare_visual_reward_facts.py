#!/usr/bin/env python3
"""为完整 M3CoT 数学 Train 整理隐藏视觉事实，保留原图复核记录。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.visualmath.train_grpo import save_json, sha256

TRAIN = ROOT / "datasets/processed/visualmath/sft/llamafactory_cot_v2/m3cot_math_cot_v2_train.json"
FROZEN = ROOT / "results/visualmath/grpo/cpv_80_20261206/facts_reaudit_20261207/selection.json"
SLOTS = ROOT / "datasets/manifests/visualmath/reward_v4_final_20261105/train_annotations.jsonl"
MODEL = ROOT / "models/Qwen3-VL-4B-Instruct"
KINDS = ("ocr", "diagram", "table", "other")
PROPOSE = """Look at the IMAGE of a math problem and extract up to three short, independent facts needed to solve it.
Keep only directly visible givens. Good examples are a label on a diagram, a marked parallel relation,
a specific table cell, or an equation actually printed in the image. Include named entities, units,
and exact symbols/numbers. Use English statements, with ASCII or LaTeX math. For each give short
evidence, such as the printed fragment or the location of the marking/cell.
The supplied outer question and context describe the task. Exclude any fact fully stated there.
Ignore final answers, choice values, derived equations and generic mathematical rules. Do not solve
the problem. A prior note or earlier solution can point you to the image but may be wrong. Check the
image itself. Rewrite givens as short factual statements. Omit lines that ask what to find.
If no useful fact is directly readable, return an empty list. Classify the visual evidence as
table if a table/chart exists, diagram if a drawing exists, ocr for printed text alone, or other.
Example output: {"kind":"diagram","facts":[{"text":"AB is the diameter of circle O.","evidence":"The text above the diagram names AB as the diameter."}]}"""
VERIFY = """For EACH candidate, inspect the image and answer true or false. True means all its details are
directly visible in this image, relevant to the problem, and not already stated in the outer text.
If any detail is wrong, unclear, already given as text, only an option value, or a derived result,
answer false. Printed mathematical givens inside the image count. Check exact symbols, signs,
units and entity binding. A right-angle mark or printed statement establishes perpendicularity.
Two lines merely looking parallel is insufficient. Do not solve the problem.
For example, if the image prints "Line PM is perpendicular to segment RS" and "Angle QPS is 47 degrees",
then the candidates "PM is perpendicular to RS", "Angle QPS is 30 degrees", and "Angle QPS is 47 degrees"
map to [true,false,true], assuming these facts were not repeated in the outer text.
Return an array of booleans in the order of the candidates."""
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["kind", "facts"], "properties": {
              "kind": {"type": "string", "enum": list(KINDS)},
              "facts": {"type": "array", "maxItems": 3, "items": {
                  "type": "object", "additionalProperties": False, "required": ["text", "evidence"],
                  "properties": {"text": {"type": "string"}, "evidence": {"type": "string"}}}}}}


def candidate_text(value):
    """筛掉重复、空值和明显属于作答结果的句子。"""
    facts, seen = [], set()
    for row in value.get("facts", []):
        text, evidence = row["text"].strip(), row["evidence"].strip()
        key = re.sub(r"\W+", "", text.casefold())
        if (key and key not in seen and 8 <= len(text) <= 290 and 2 <= len(evidence) <= 350
                and not re.search(r"\b(final answer|correct option|therefore the answer|answer is [A-D]\b|choices:)", text, re.I)
                and not re.match(r"(?:\([A-E]\)|find\b|evaluate\b|what\b|which\b|select\b|choose\b|express\b|the (?:problem|question) (?:is|asks))", text, re.I)):
            facts.append(dict(text=text, evidence=evidence))
            seen.add(key)
    return facts


def load_sources():
    """仅加载 Train，核对已有事实与原始 ID、划分和图像哈希。"""
    train = json.loads(TRAIN.read_text())
    assert len(train) == len({r["id"] for r in train}) == 812
    assert all(r["raw_split"] == r["split"] == "train" and r["domain"] == "mathematics"
               and len(r["images"]) == 1 and Path(r["original_file"]).name.startswith("train-") for r in train)
    by_id = {r["id"]: r for r in train}
    frozen = {r["sample_id"]: r for r in json.loads(FROZEN.read_text())}
    slots = {r["sample_id"]: r for r in map(json.loads, SLOTS.read_text().splitlines())}
    assert len(frozen) == 80 and len(slots) == 254 and len(frozen.keys() & slots.keys()) == 65
    assert all(r["image_sha256"] == by_id[k]["image_sha256"] and r["split"] == "train"
               for source in (slots, frozen) for k, r in source.items())
    return train, frozen, slots


def check_raw_sources(train):
    """回读原始 Train 行，检验图像字节、题面和划分的可追溯性。"""
    import pyarrow.parquet as pq
    from PIL import Image

    file_rows = defaultdict(dict)
    for row in train:
        file_rows[row["original_file"]][row["row_index"]] = row
    for path, expected in file_rows.items():
        fields = ["id", "image", "split", "question", "context", "choices", "answer", "topic"]
        original = pq.ParquetFile(ROOT / path).read(columns=fields)
        for index, row in expected.items():
            raw = original.slice(index, 1).to_pylist()[0]
            assert raw["id"] == row["original_id"] and raw["split"] == "train", row["id"]
            assert all((raw[key] or "") == (row[key] or "") for key in fields[3:]), row["id"]
            assert hashlib.sha256(raw["image"]["bytes"]).hexdigest() == row["image_sha256"], row["id"]
            image = Path(row["images"][0])
            assert sha256(image) == row["image_sha256"], row["id"]
            with Image.open(image) as picture:
                picture.verify()


def image_batch(llm, tokenizer, jobs, prompt, limit, repetition_penalty=1.0):
    """构造 vLLM 图文批次并返回模型原始输出。"""
    from PIL import Image
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    inputs, params = [], []
    for row, text, constraint in jobs:
        message = [{"role": "system", "content": prompt}, {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": text}]}]
        rendered = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        with Image.open(row["images"][0]) as picture:
            image = picture.convert("RGB")
        inputs.append({"prompt": rendered, "multi_modal_data": {"image": image}})
        params.append(SamplingParams(temperature=0, max_tokens=limit, repetition_penalty=repetition_penalty,
                      structured_outputs=StructuredOutputsParams(**constraint)))
    return [result.outputs[0] for result in llm.generate(inputs, params, use_tqdm=False)]


def outer_text(row):
    """仅返回用户可见的任务文字，便于排除已有前提。"""
    return json.dumps(dict(question=row["question"], context=row["context"], options=row["choices"]),
                      ensure_ascii=False)


def parse_proposal(raw):
    """若生成达到上限，保留完整闭合的事实对象并送入原图复核。"""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        prefix = re.match(r'\{\s*"kind"\s*:\s*"(\w+)"\s*,\s*"facts"\s*:\s*\[', raw)
        if not prefix:
            raise
        items, remaining = [], raw[prefix.end():].lstrip()
        for _ in range(3):
            try:
                item, end = json.JSONDecoder().raw_decode(remaining)
            except json.JSONDecodeError:
                break
            items.append(item)
            remaining = remaining[end:].lstrip()
            if not remaining.startswith(","):
                break
            remaining = remaining[1:].lstrip()
        if not items:
            raise
        return dict(kind=prefix[1], facts=items)


def propose(llm, tokenizer, rows, slots, path, batch):
    """旧槽位和原始推理仅作候选线索，输出逐条保存以支持断点续跑。"""
    result = json.loads(path.read_text()) if path.exists() else {}
    pending = [row for row in rows if row["id"] not in result]
    for start in range(0, len(pending), batch):
        chunk = pending[start:start + batch]
        jobs = []
        for row in chunk:
            clues = [(f["query"], f["value"]) for f in slots.get(row["id"], {}).get("visual_facts", [])
                     if f["source"] == "image"]
            draft = re.split(r"(?m)^(?:Match the image|Choose the|FINAL_ANSWER:)", row.get("rationale") or "")[0][:1500]
            text = outer_text(row) + "\nEarlier image slots (clues only): " + json.dumps(clues)
            text += "\nEarlier solution excerpt (clues only): " + draft
            text += "\nInspect the image above and output only the JSON with directly visible facts."
            jobs.append((row, text, {"json": SCHEMA, "disable_any_whitespace": True}))
        outputs = image_batch(llm, tokenizer, jobs, PROPOSE, 520, repetition_penalty=1.09)
        for row, value in zip(chunk, outputs, strict=True):
            record = dict(raw=value.text, finish_reason=value.finish_reason)
            try:
                parsed = parse_proposal(value.text)
                record.update(kind=parsed["kind"], facts=candidate_text(parsed), error=None)
            except (ValueError, KeyError, TypeError) as error:
                record.update(kind="other", facts=[], error=str(error))
            result[row["id"]] = record
        save_json(path, result)
        print("propose", len(result), "/", len(rows), flush=True)
    return result


def verify(llm, tokenizer, rows, proposed, path, batch):
    """逐条检查原图，只保存有强图像证据的候选。"""
    result = json.loads(path.read_text()) if path.exists() else {}
    pending = [row for row in rows if row["id"] not in result]
    for start in range(0, len(pending), batch):
        chunk = pending[start:start + batch]
        jobs, addressed = [], []
        for row in chunk:
            record = proposed[row["id"]]
            facts = record["facts"]
            if not facts:
                result[row["id"]] = dict(raw="", marks=[], rejected=None, decoy=None)
                continue
            # 伪造数字用于负例自检，单独记录，此条永远不会进入事实清单。
            first = facts[0]["text"]
            decoy, substitutions = re.subn(r"(?<!\w)\d+(?:\.\d+)?(?!\w)", "50317", first, count=1)
            if substitutions == 0:
                decoy = "The image explicitly gives the length of segment THQ as 50317 meters."
            decoy_index = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % (len(facts) + 1)
            texts = [f["text"] for f in facts]
            texts.insert(decoy_index, decoy)
            # 验证器只看候选陈述与原图，不看第一遍给出的证据或解答线索。
            text = outer_text(row) + "\nCandidates:\n" + "\n".join(
                f"{i}. {fact}" for i, fact in enumerate(texts, 1))
            text += "\nInspect the original image and answer true or false for each candidate as a JSON array in this order."
            pattern = r"\[" + ",".join(["(true|false)"] * len(texts)) + r"\]"
            jobs.append((row, text, {"regex": pattern}))
            addressed.append((row, decoy, decoy_index))
        for (row, decoy, decoy_index), value in zip(
                addressed, image_batch(llm, tokenizer, jobs, VERIFY, 48) if jobs else [], strict=True):
            expected = len(proposed[row["id"]]["facts"])
            accepted = None
            try:
                decisions = json.loads(value.text)
                if len(decisions) == expected + 1 and all(type(x) is bool for x in decisions):
                    accepted = decisions.pop(decoy_index)
                    marks = ["s" if x else "u" for x in decisions]
                else:
                    marks = []
            except (ValueError, TypeError):
                marks = []
            reason = "invalid_format" if not marks else "synthetic_negative_accepted" if accepted else None
            result[row["id"]] = dict(raw=value.text, marks=marks, rejected=reason, decoy=decoy,
                                     decoy_index=decoy_index, decoy_accepted=accepted)
        save_json(path, result)
        print("verify", len(result), "/", len(rows), flush=True)
    return result


def publish(train, frozen, slots, proposed, checked, out):
    """产生逐题事实清单和标签覆盖。空事实题仍保留在完整 Train。"""
    review_path = out / "assistant_review.json"
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    candidate_ids = {row["id"] for row in train} - frozen.keys()
    assert candidate_ids == proposed.keys() == checked.keys()
    assert reviews.keys() <= candidate_ids
    rows, scope_removals = [], []
    for row in train:
        key = row["id"]
        source = "reviewed_cpv80" if key in frozen else ("legacy_slots" if key in slots else "new_image")
        if key in frozen:
            kind = frozen[key]["kind"]
            facts = [dict(text=item["text"], evidence="source CPV80 original image review") for item in frozen[key]["facts"]]
            status = "previous_image_review"
        else:
            candidate, verdict = proposed[key], checked[key]
            kind = candidate["kind"]
            facts = [f for f, mark in zip(candidate["facts"], verdict["marks"]) if mark == "s"]
            if candidate["error"]:
                status = "candidate_format_failed"
                facts = []
            elif verdict["rejected"]:
                status = verdict["rejected"]
                facts = []
            else:
                outer = " ".join(f'{row["question"]} {row["context"]}'.casefold().split())
                kept = []
                for fact in facts:
                    claim = " ".join(fact["text"].casefold().split()).rstrip(".")
                    if ("?" in claim or re.search(r"\b(the correct (?:option|answer)|therefore the answer)\b", claim)
                            or (len(claim) >= 12 and claim in outer)):
                        scope_removals.append(dict(sample_id=key, **fact))
                    else:
                        kept.append(fact)
                status = "model_image_checked" if kept else "no_qualified_facts"
                facts = kept
        if key in reviews:
            review = reviews[key]
            assert row["image_sha256"] == review["image_sha256"]
            kind = review["kind"]
            facts = review["facts"]
            status = "assistant_image_review" if facts else "no_qualified_facts_after_review"
        rows.append(dict(sample_id=key, split="train", topic=row["topic"], kind=kind, origin=source,
                         source_file=row["original_file"], source_row=row["row_index"],
                         image_path=str(Path(row["images"][0]).relative_to(ROOT)), image_sha256=row["image_sha256"],
                         status=status, human_reviewed=False,
                         facts=[dict(id=i, **fact) for i, fact in enumerate(facts, 1)]))
    target = out / "train_visual_facts.jsonl"
    temporary = target.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(target)
    stats = {}
    for key in ("origin", "topic", "kind", "status"):
        stats[key] = {value: dict(total=sum(r[key] == value for r in rows),
                                  enabled=sum(r[key] == value and bool(r["facts"]) for r in rows))
                      for value in sorted({r[key] for r in rows})}
    save_json(out / "scope_removals.json", scope_removals)
    summary = dict(total=len(rows), enabled=sum(bool(r["facts"]) for r in rows),
                   fact_count=sum(len(r["facts"]) for r in rows), counts=stats, output_sha256=sha256(target),
                   scope_removals=len(scope_removals),
                   assistant_review_sha256=sha256(review_path) if review_path.exists() else None)
    save_json(out / "coverage.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--finalize-only", action="store_true", help="用现有判定合并逐图复核更正，不运行 GPU")
    parser.add_argument("--generation-code", type=Path, help="合并旧分片时校验实际执行过的生成脚本副本")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    train, frozen, slots = load_sources()
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise ValueError("非法分片数或序号")
    if args.generation_code and not (args.finalize_only and args.shards > 1):
        parser.error("--generation-code 仅适用于已生成的多分片")
    if args.pilot is None and (args.shards == 1 or args.finalize_only):
        check_raw_sources(train)
    candidates = [row for row in train if row["id"] not in frozen]
    if args.pilot is not None:
        candidates = random.Random(20261207).sample(candidates, args.pilot)
    manifest = dict(train=sha256(TRAIN), previous_facts=sha256(FROZEN), previous_slots=sha256(SLOTS),
                    code_sha256=sha256(args.generation_code or Path(__file__)),
                    model=MODEL.name, model_config=sha256(MODEL/"config.json"),
                    prompts=dict(propose=PROPOSE, verify=VERIFY),
                    selection="M3CoT v2 mathematics raw Train only")
    if args.finalize_only and args.shards > 1:
        collected = [{}, {}]
        for index in range(args.shards):
            folder = out / f"shard_{index}"
            expected_ids = [row["id"] for row in candidates[index::args.shards]]
            saved = json.loads((folder / "source_manifest.json").read_text())
            assert saved == dict(manifest, shards=args.shards, shard_index=index, candidate_ids=expected_ids)
            for buffer, name in zip(collected, ("candidates.json", "verification.json"), strict=True):
                records = json.loads((folder / name).read_text())
                assert records.keys() == set(expected_ids)
                buffer.update(records)
        save_json(out / "source_manifest.json", dict(manifest, shards=args.shards, candidates=len(candidates),
                  finalizer_sha256=sha256(Path(__file__))))
        publish(train, frozen, slots, *collected, out)
        return
    if args.shards > 1:
        out = out / f"shard_{args.shard_index}"
        out.mkdir(exist_ok=True)
        candidates = candidates[args.shard_index::args.shards]
    manifest.update(shards=args.shards, shard_index=args.shard_index, candidate_ids=[row["id"] for row in candidates])
    reference = out / "source_manifest.json"
    if reference.exists() and json.loads(reference.read_text()) != manifest:
        raise ValueError("输出目录中的输入版本与当前版本不一致")
    save_json(reference, manifest)
    if args.finalize_only:
        publish(train, frozen, slots, json.loads((out/"candidates.json").read_text()),
                json.loads((out/"verification.json").read_text()), out)
        return
    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    llm = LLM(model=str(MODEL), dtype="bfloat16", max_model_len=8192, max_num_seqs=args.batch,
              gpu_memory_utilization=.68, enforce_eager=True, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"max_pixels": 1048576})
    proposed = propose(llm, tokenizer, candidates, slots, out/"candidates.json", args.batch)
    checked = verify(llm, tokenizer, candidates, proposed, out/"verification.json", args.batch)
    if args.pilot is None and args.shards == 1:
        publish(train, frozen, slots, proposed, checked, out)
    else:
        print("pilot status", Counter(mark for row in checked.values() for mark in row["marks"]), flush=True)


if __name__ == "__main__":
    main()
