#!/usr/bin/env python3
"""只读汇总已完成GRPO的实际配置、逐步指标与Rollout，并导出训练曲线。

运行：envs/vlm-rl/bin/python scripts/visualmath/summarize_grpo_training.py
不加载模型，不访问GPU，不重新训练或评分；原始日志不改写。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/visualmath-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/visualmath/grpo/training_review_20261117"
REPORT = ROOT / "reports/grpo_training_review_20261117.md"
SKILL = Path("/data/lzg/.codex/skills/nature-figure")
sys.path.insert(0, str(SKILL / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

# 只把这些完整正式分支放入主对比；其余调试/Smoke/中断运行单列清单。
RUNS = [
    ("R0", "仅正确性", "m3cot_b_grpo_full_v1", "C", "原v2", "m3cot_final_out4096_b4_test"),
    ("R1", "word4重复惩罚", "m3cot_b_grpo_repetition_v1", "C − 0.10P_word", "原v2", "m3cot_repetition_ckpt800_out4096_b4_test"),
    ("N1", "循环惩罚/过滤截断", "m3cot_noann_n1_full_20261104", "C − 0.10P_loop", "原v2", "m3cot_noann_n1_final_out4096_b4_test_20261104"),
    ("N2", "循环惩罚/保留截断", "m3cot_noann_n2_full_20261104", "C − 0.10P_loop", "原v2", "m3cot_noann_n2_final_out4096_b4_test_20261104"),
    ("A", "旧A/内层结果", "reward_v3_a_inner_20261104", "C + 0.20I − 0.10P_word", "旧p2四字段", "reward_v3_a_step96_out4096_b4_test_20261104"),
    ("B", "旧B/再加视觉事实", "reward_v3_b_visual_20261104", "C + 0.20I + 0.10V − 0.10P_word", "旧p2四字段", "reward_v3_b_step96_out4096_b4_test_20261104"),
    ("E1", "扩大标注/数学结果", "m3cot_final_e1_math_20261105", "C + 0.20I − 0.10P_loop", "新p3四字段", "m3cot_final_e1_math_20261105_out4096_b4_test"),
    ("E2", "扩大标注/数学与视觉", "m3cot_final_e2_visual_20261105", "C + 0.20I + 0.10V_image − 0.10P_loop", "新p3四字段", "m3cot_final_e2_visual_20261105_out4096_b4_test"),
    ("P1", "原文依据过程覆盖", "m3cot_process_p1_20261105", "C + 0.10S − 0.10P_loop", "原v2", "m3cot_process_p1_20261105_out4096_b4_test"),
    ("P2", "过程覆盖/关键错误", "m3cot_process_p2_20261105", "C + 0.10S − 0.10P_loop − 0.02E", "原v2", "m3cot_process_p2_20261105_out4096_b4_test"),
]
PARAMETERS = [
    "model", "adapters", "ref_adapters", "tuner_type", "lora_rank", "lora_alpha",
    "lora_dropout", "freeze_vit", "freeze_aligner", "torch_dtype", "attn_impl",
    "use_vllm", "loss_type", "advantage_estimator", "scale_rewards", "importance_sampling_level",
    "learning_rate", "lr_scheduler_type", "warmup_ratio", "optim", "weight_decay", "max_grad_norm",
    "num_generations", "generation_batch_size", "per_device_train_batch_size",
    "gradient_accumulation_steps", "num_iterations", "num_train_epochs", "max_steps",
    "max_completion_length", "max_length", "temperature", "top_p", "top_k", "overlong_filter",
    "gradient_checkpointing", "eval_strategy", "save_steps", "save_total_limit", "seed", "data_seed",
    "dataset_shuffle", "reward_funcs", "reward_weights", "repetition_n_grams", "repetition_max_penalty",
]
METRICS = [
    ("loss", "GRPO Loss"),
    ("reward", "Weighted Reward"),
    ("rewards/VisualMathChoiceReward/mean", "Choice Reward C"),
    ("kl", "Reference KL"),
    ("completions/mean_length", "Mean Output Tokens"),
    ("completions/clipped_ratio", "Length-limit Fraction"),
]
DISPLAY = {
    "R0": "R0: Accuracy Only", "R1": "R1: Word4 Penalty",
    "N1": "N1: Loop Penalty, Mask On", "N2": "N2: Loop Penalty, Mask Off",
    "A": "A: Inner Answer", "B": "B: Inner + Visual Facts",
    "E1": "E1: Typed Inner Answer", "E2": "E2: Typed Inner + Visual Facts",
    "P1": "P1: Process Coverage", "P2": "P2: Coverage + Error Penalty",
}


def read_jsonl(path):
    """逐行读取JSON；解析错误直接报出位置，不默默跳过坏行。"""
    rows = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def sha256(path):
    """计算原始配置和日志的内容哈希，保证图表能够追溯到输入。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_csv(path, rows):
    """保留所有行和所有列；嵌套字段编码为JSON字符串，不丢失原值。"""
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def describe(values):
    """全程统计与首/末20%记录均值；窗口不是相同题或独立重复实验。"""
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all(), "原始训练指标含非有限值，先处理数据问题。"
    width = max(1, math.ceil(len(values) * 0.20))
    return dict(n=len(values), mean=float(np.mean(values)), minimum=float(np.min(values)),
                maximum=float(np.max(values)), first20_mean=float(np.mean(values[:width])),
                last20_mean=float(np.mean(values[-width:])), first20_n=width, last20_n=width)


def rolling_mean(values, window):
    """后向移动平均；前window-1步使用已有记录，不补零、不改变原始曲线。"""
    cumulative = np.insert(np.cumsum(values, dtype=float), 0, 0.0)
    right = np.arange(1, len(values) + 1)
    left = np.maximum(0, right - window)
    return (cumulative[right] - cumulative[left]) / (right - left)


def load_run(spec):
    """核对实际配置、逐步日志和真实训练Rollout，剔除的汇总/评估行单独记录。"""
    run_id, name, dirname, formula, prompt, test_dir = spec
    directory = ROOT / "results/visualmath/grpo" / dirname
    config_path = directory / "resolved_config.json"
    config = json.loads(config_path.read_text())
    all_rows = read_jsonl(directory / "metrics.jsonl")
    rows = [row for row in all_rows if "loss" in row and "step" in row and "eval_loss" not in row]
    steps = [int(row["step"]) for row in rows]
    assert steps == list(range(1, len(rows) + 1)), f"{run_id}: 优化步有缺口或重复"
    final = next(row for row in reversed(all_rows) if "train_runtime" in row)
    assert final["step"] == len(rows)
    train_count = len(read_jsonl(directory / "train.jsonl"))
    assert train_count == len(rows), f"{run_id}: 本轮应是一题一组、1epoch"
    rollouts_all = read_jsonl(directory / "rollouts.jsonl")
    rollouts = [row for row in rollouts_all if row["mode"] == "train"]
    assert len(rollouts) == len(rows) * config["num_generations"]
    assert len({row["sample_id"] for row in rollouts}) == train_count
    assert max(row["generated_tokens"] for row in rollouts) <= config["max_completion_length"]
    stats = {}
    for key in dict.fromkeys(k for row in rows for k, v in row.items()
                             if isinstance(v, (int, float)) and not isinstance(v, bool)):
        present = [row[key] for row in rows if key in row and row[key] is not None]
        stats[key] = describe(present)
    truncated = sum(bool(row["is_truncated"]) for row in rollouts)
    clipped = stats["completions/clipped_ratio"]["mean"]
    assert math.isclose(clipped, truncated / len(rollouts), abs_tol=1e-7)
    assert math.isclose(stats["rewards/VisualMathChoiceReward/mean"]["mean"],
                        np.mean([r.get("answer_reward", r["reward"]) for r in rollouts]), abs_tol=1e-7)
    native_path = ROOT / "models/adapters/visualmath/grpo" / dirname / "args.json"
    native = json.loads(native_path.read_text())
    mismatches = {k: {"resolved": config[k], "native": native[k]}
                  for k in PARAMETERS if k in config and k in native and config[k] != native[k]}
    test_path = ROOT / "results/visualmath/grpo/eval" / test_dir / "answer_metrics.json"
    test = json.loads(test_path.read_text())
    files = [config_path, directory / "metrics.jsonl", directory / "rollouts.jsonl", test_path, native_path,
             directory / "run_manifest.json"]
    return dict(id=run_id, name=name, dirname=dirname, formula=formula, prompt=prompt,
                config=config, n_train=train_count, steps=len(rows), records=rows,
                record_classification=dict(total=len(all_rows), training=len(rows),
                    excluded_eval_or_summary=len(all_rows)-len(rows),
                    reason="eval_*与最终train_runtime汇总不是逐步优化记录，另存原始指标CSV"),
                native_config_differences=mismatches, stats=stats, final=final,
                rollout_count=len(rollouts), rollout_nontrain_count=len(rollouts_all)-len(rollouts),
                truncated_rollouts=truncated, truncation_fraction=truncated/len(rollouts),
                train_sampled_accuracy=float(np.mean([r.get("answer_reward", r["reward"]) for r in rollouts])),
                native_evaluations=[r for r in all_rows if "eval_loss" in r],
                test=dict(path=str(test_path.relative_to(ROOT)), correct=test["correct"], n=test["n"],
                          accuracy=test["accuracy"], checkpoint="checkpoint-800" if run_id=="R1" else "final"),
                sources={str(p.relative_to(ROOT)):sha256(p) for p in files})


def plot_run(run):
    """六个互补视角呈现同次训练；原始值全保留，平滑只辅助观察。"""
    rows = run["records"]
    x = np.asarray([row["step"] for row in rows])
    window = max(3, round(len(rows) * 0.05))
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 6.6))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.10, top=0.84, wspace=0.36, hspace=0.72)
    smooth_rows = []
    for panel, (ax, (key, label)) in enumerate(zip(axes.flat, METRICS)):
        values = np.asarray([row[key] for row in rows])
        smoothed = rolling_mean(values, window)
        ax.plot(x, values, color="#A8BED0", alpha=0.60, linewidth=0.55, label="Raw")
        ax.plot(x, smoothed, color="#276185", linewidth=1.15, label="Rolling Mean")
        ax.set_title(label, loc="left", fontsize=9, pad=8)
        ax.text(-0.17, 1.12, "abcdef"[panel], transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom")
        ax.set_xlabel("Optimizer Step", fontsize=8, labelpad=3)
        ax.tick_params(labelsize=7)
        ax.set_xlim(1, len(rows))
        ax.set_xticks(np.unique(np.linspace(1, len(rows), 5).round().astype(int)))
        ax.grid(axis="y", color="#E7E7E7", linewidth=0.45)
        if key in ["rewards/VisualMathChoiceReward/mean", "completions/clipped_ratio"]:
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0, 0.5, 1])
        if key == "completions/mean_length":
            ax.set_ylim(0, 2150)
            ax.set_yticks([0, 1000, 2000])
        if key == "kl":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        for step, value, smooth in zip(x, values, smoothed):
            smooth_rows.append(dict(step=int(step), metric=key, raw=float(value),
                                    rolling_mean=float(smooth), window=window))
    fig.suptitle(DISPLAY[run["id"]], fontsize=11, y=0.985)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=2, fontsize=8, handlelength=2.4, columnspacing=2)
    fig.text(0.5, 0.037, f"One Seed | {run['steps']} Steps | G=4 | Trailing Mean: {window} Steps",
             ha="center", fontsize=7)
    stem = OUT / run["id"] / "training_curves"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(stem)+".alignment.json",
                                       overlay_svg=str(stem)+".alignment.svg", strict=True)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(str(stem)+"."+extension, dpi=300)
    plt.close(fig)
    dump_csv(OUT/run["id"]/"curve_source_data.csv", smooth_rows)
    run["plot"] = dict(path=str(stem.relative_to(ROOT))+".png", window=window,
                       uncertainty="单seed逐步训练记录，不构造置信区间；平滑不是重复实验误差带")


def duration(seconds):
    """将实际train_runtime格式化为时分秒，不含独立后处理或Test耗时。"""
    seconds = round(seconds)
    return f"{seconds//3600}时{seconds%3600//60:02d}分{seconds%60:02d}秒"


def fmt(value):
    """适度保留有效数字，避免把很小的KL/策略Loss写成零。"""
    return f"{value:.5g}"


def table(headers, rows):
    """生成可直接用于中文报告的Markdown表格。"""
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"]*len(headers)) + " |"] +
                     ["| " + " | ".join(map(str,row)) + " |" for row in rows])


def link(path, label):
    """报告位于reports下，使用相对项目路径以便移动项目后仍可打开。"""
    return f"[{label}](../{path})"


def interpret(run):
    """逐轮解释实测轨迹，严格区分训练题采样变化与终点泛化表现。"""
    descriptions = {
        'R0': '全程C围绕约一半正确上下波动，没有持续上升；参考KL随训练累积并在后段有尖峰。'
              '同一分支step200 Test为126/241，最终为119/241，不能把训练更久解释为持续获益。',
        'R1': '总奖励零方差组比例约7.27%，低于仅正确性R0的42.12%，说明额外奖励提供了更多组内差异。'
              '但训练C没有持续上升，截断仍有5.23%；Test的129/241只比SFT多2题。',
        'N1': '完整循环检测下总奖励零方差组约5.54%；训练C仍波动，后段有KL尖峰。'
              '实际截断5.76%，并未低于R1；更全面的检查器不自动等于更少截断或更高准确率。',
        'N2': '保持与N1相同奖励，关闭截断过滤。Loss长期在1e-5到1e-4量级，与beta×KL量级一致。'
              '梯度并非全为零，不能把接近零的目标值当作不更新；训练截断4.86%，Test仍与N1同为128/241。',
        'A': '96题的训练C首末窗口上升、平均输出变短，末20%未发生截断；Loss多数步接近零，少数负尖峰。'
             '这是小样本、指定四字段任务的轨迹，Test为121/241，未超过SFT。',
        'B': '训练C首末窗口上升、输出变短，末20%截断为零；KL有较明显孤立尖峰。'
             '视觉事实项带来更丰富奖励，但Test为115/241，不能据训练Reward上升声称视觉泛化改善。',
        'E1': '254题中Reward/C有阶段性回升，但波动明显、并非单调改善；KL后段高于起步。'
              '相比旧A更换了题池、检查器及Prompt，不能把差异全部归于训练量；Test119/241。',
        'E2': '辅助视觉项抬高了总Reward尺度，但其C末窗口与E1同为约46.57%。'
              'KL全程均值在这10组中最高；结构化事实指标改善没有转成普通Test提升，Test仍119/241。',
        'P1': '64题中训练C和总Reward首末窗口上升，KL维持较小量级；截断只有5条回答。'
              '112Val为66/112，241Test为122/241；过程32Val的S仅轻微变化，训练题轨迹未转成可靠泛化收益。',
        'P2': '64题中训练C首末窗口上升，末20%没有截断；全部训练只有2条截断回答，KL较小。'
              '112Val为68/112，但241Test为123/241；比P1多1题，不足证明关键错误项有稳定增益。',
    }
    return descriptions[run['id']]


def make_report(runs, inventory):
    """把共享参数、逐轮实测轨迹与测试结果分别解释，不混合不同Loss/Reward定义。"""
    lines = ["# GRPO逐轮训练过程、参数与曲线复盘", "",
        "更新：2026-11-17。只读现有正式日志，不重新训练、不调用模型、不改变奖励或判分。",
        "", "## 先说明图表在回答什么", "",
        "本报告覆盖10个完整正式分支；Smoke、batch试探、Mask检查和Notebook练习另列清单。"
        "每组均从SFT B独立初始化，参考adapter固定为SFT B，并非沿表格顺序接力训练。",
        "图表用于核对优化链路、奖励信号、参考漂移与生成预算。训练曲线不直接证明泛化提高。"
        "不同题池、Prompt与奖励权重的总Reward不能直接横比。", "",
        "采用Python/matplotlib；全部原始步保留。浅线是原始值，深线是后向移动平均，窗口为本轮步数的5%（至少3步），"
        "起始窗口用已有记录。首/末20%是不同训练题与不同采样回答的描述统计，不是同题前后测。"
        "单seed，没有虚构置信区间或显著性。", "",
        "## 实际共同参数", ""]
    param_rows = [
        ("基础/起点/参考", "Qwen3-VL-4B-Instruct；策略和冻结参考均加载SFT B语言LoRA"),
        ("LoRA", "rank16 / alpha32 / dropout0；冻结基础权重、视觉塔和投影层"),
        ("优化器", "AdamW Torch；LR=1e-6 constant；warmup=0；weight_decay=0；max_grad_norm=1"),
        ("GRPO", "loss_type=grpo；组内奖励标准化；token级importance sampling；beta=.04；epsilon=.2；num_iterations=1"),
        ("采样", "每题4条回答G=4；generation_batch_size=4；temperature=.8；top_p=.9；top_k=20"),
        ("更新batch", "单卡micro-batch=1，梯度累积4；实际每题4条回答，对应一组更新，不是4道独立新题"),
        ("生成预算", "最大新增2048，总长4096；入口设置IMAGE_MAX_TOKEN_NUM=576 / MIN=1，对应像素589824/1024"),
        ("执行", "BF16基础权重；SDPA；gradient checkpointing；use_vllm=false，Transformers Rollout"),
        ("复现", "seed=data_seed=42；1epoch；训练题shuffle；logging_steps=1"),
    ]
    lines += [table(["项目","实际配置"],param_rows), "",
        "不是采用后来Notebook的vLLM服务做这些GRPO Rollout。小batch与回答长度不齐、低并发生成及重计算共同影响耗时；"
        "本次不把历史不同运行的耗时当成严格吞吐消融。", "",
        "## 各轮奖励、预算与最终成绩", "",
        "C=严格外层答案正确性；I=内层数学结果/图内选项；V=固定视觉事实；P_word=重复4词比例；"
        "P_loop=词/字符/真实Token循环分的最大值；S=带原文依据、前提规则的固定检查点覆盖；E=未撤回关键错误。", ""]
    lines += [table(["实验","奖励","Train/步数","Prompt","截断Loss过滤","保存步距/保留上限","241Test"],
        [(r['id']+' '+r['name'],r['formula'],f"{r['n_train']}/{r['steps']}",r['prompt'],
          str(r['config']['overlong_filter']),f"{r['config']['save_steps']}/{r['config']['save_total_limit']}",
          f"{r['test']['correct']}/{r['test']['n']}（{r['test']['accuracy']:.2%}）") for r in runs]), "",
        "SFT B对照为127/241（52.70%）。R1训练完812步，但Test使用checkpoint-800；"
        "其余表内Test为固定终点。N1/N2只有截断Mask不同；P1/P2只有关键错误项权重不同。"
        "旧A/B和E1/E2的I/V定义、Prompt与样本量不同，不称为单变量消融。", "",
        "前两组eval_strategy=epoch，其余=no，训练结束后再独立做固定生成验证。前两组日志中的两次随机验证"
        "均保留，不择优；它们不是贪婪生成准确率，也不是SFT交叉熵。", "",
        "## 训练全程统计", ""]
    lines += [table(["实验","框架train_runtime","全程平均GRPO Loss","平均总Reward","平均KL / 最大KL","训练采样正确率","实际截断","Peak allocated VRAM"],
        [(r['id'],duration(r['final']['train_runtime']),fmt(r['final']['train_loss']),
          fmt(r['stats']['reward']['mean']),f"{fmt(r['stats']['kl']['mean'])} / {fmt(r['stats']['kl']['maximum'])}",
          f"{r['train_sampled_accuracy']:.2%}",f"{r['truncated_rollouts']}/{r['rollout_count']}（{r['truncation_fraction']:.2%}）",
          f"{max(x.get('peak_vram_gib',0) for x in r['records']):.2f} GiB") for r in runs]), "",
        "train_runtime为框架报告值，前两组包含其训练流程内的验证开销，后续独立Val/Test不计入。"
        "训练采样正确率按实际Train回答统计（每题4条，随机采样），不是模型固定后的Train准确率，更不是Val/Test。"
        "截断率来自真实Train Rollout，与逐步clipped_ratio均值核对一致；排除了eval回答。", "",
        "## 终点验证与Test如何对应", "",
        "普通112Val采用固定v2图文输入、贪婪4096/batch4。下面列出有该套终点评测的分支；"
        "没有完整112Val的实验不补造分数。", ""]
    val_locations = [
        ('SFT B', 'm3cot_noann_sft_b_val112_20261104', 127),
        ('N1', 'm3cot_noann_n1_full_20261104', 128),
        ('N2', 'm3cot_noann_n2_full_20261104', 128),
        ('E1', 'm3cot_final_e1_math_20261105/ordinary112', 119),
        ('E2', 'm3cot_final_e2_visual_20261105/ordinary112', 119),
        ('P1', 'm3cot_process_p1_20261105/ordinary112', 122),
        ('P2', 'm3cot_process_p2_20261105/ordinary112', 123),
    ]
    val_rows = []
    for label, location, test_correct in val_locations:
        path = ROOT/'results/visualmath/grpo/eval'/location/'validation_summary.json'
        value = json.loads(path.read_text())
        val_rows.append((label, f"{value['correct']}/{value['n']}（{value['accuracy']:.2%}）",
                         f"{test_correct}/241", link(str(path.relative_to(ROOT)), '原始汇总')))
    lines += [table(['权重','普通112Val','241Test','来源'],val_rows), "",
        "旧A/B使用另一个带引导的64Val，SFT/A/B分别38/36/35题；"
        "新p3四字段64Val的SFT/E1/E2为16/35/31题。它们的Prompt与普通112Val不同，不混比。"
        "这些GRPO均只有1epoch，多数只有终点验证，不能凭空补出连续Validation Loss曲线。"
        "SFT B自己的三轮CE为0.502824/0.476732/0.474812，不与GRPO Loss作数值大小比较。", "",
        "## 每轮曲线与首末变化", "",
        "每张图六个面板依次为：a含KL的GRPO总Loss（优化目标）；b加权Reward（优化信号）；c答案C（任务结果）；"
        "d参考KL（偏移约束）；e平均输出Token（计算成本）；f达到长度上限的比例（预算与Mask风险）。"
        "各轮Loss/Reward/KL纵轴按真实范围显示，不能靠视觉斜率跨图排名；C和截断比例均固定0—1，输出长度统一0—2150。", ""]
    for r in runs:
        lines += [f"### {r['id']}：{r['name']}", "",
            f"奖励：`{r['formula']}`。{r['n_train']}题、{r['steps']}步、{r['rollout_count']}条训练回答；耗时{duration(r['final']['train_runtime'])}。", "",
            table(["指标","首20%步均值","末20%步均值","全程均值"],
                  [(label,fmt(r['stats'][key]['first20_mean']),fmt(r['stats'][key]['last20_mean']),fmt(r['stats'][key]['mean']))
                   for key,label in METRICS]), "",
            f"全程梯度范数范围 {fmt(r['stats']['grad_norm']['minimum'])}—{fmt(r['stats']['grad_norm']['maximum'])}；"
            f"总奖励零方差组比例均值 {r['stats']['frac_reward_zero_std']['mean']:.2%}。"
            "梯度范数按框架日志记录，可能是裁剪前值；超过1不代表裁剪失效。", "",
            "**训练过程解读：**"+interpret(r), "",
            f"![{r['id']}训练曲线](../{r['plot']['path']})", "",
            "原始记录："+link(f"results/visualmath/grpo/{r['dirname']}/metrics.jsonl","逐步指标")+"；"
            +link(f"results/visualmath/grpo/{r['dirname']}/resolved_config.json","实际配置")+"；"
            +link(f"models/adapters/visualmath/grpo/{r['dirname']}","框架日志/权重")+"；"
            +link(r['test']['path'],"Test结果")+"；"
            +link(f"results/visualmath/grpo/training_review_20261117/{r['id']}/training_curves.pdf","曲线PDF")+"。", ""]
        if r['native_evaluations']:
            lines += ['原生随机验证（同为终点812步，每题4回答；两次均保留）：', '',
                table(['记录','eval_loss','平均答案C','平均总Reward','截断比例'],
                      [(i+1,fmt(v['eval_loss']),f"{v['eval_rewards/VisualMathChoiceReward/mean']:.2%}",
                        fmt(v['eval_reward']),f"{v['eval_completions/clipped_ratio']:.2%}")
                       for i,v in enumerate(r['native_evaluations'])]),'']
        if r['native_config_differences']:
            lines += ["参数来源差异（完整保存，不能仅据一个文件推断）：`"+json.dumps(r['native_config_differences'],ensure_ascii=False)+"`。", ""]
    n2 = next(r for r in runs if r['id']=='N2')
    lines += ["## 为什么N2的Loss几乎是零，训练却还在更新？", "",
        "核对了训练时相同哈希的ms-swift Loss源码：GRPO先按每条回答长度归一化，再对回答取均值；"
        "old log-prob缺省时使用current log-prob.detach()，策略项另加beta×KL。"
        "在本轮单次迭代、组内归一化且所有轨迹参与的条件下，数值上的importance ratio接近1，"
        "组内Advantage之和约为0，所以策略项的标量值可以相互抵消，总Loss接近beta×KL。", "",
        f"N2实测：全程平均Loss={n2['final']['train_loss']:.8f}；"
        f"beta×平均KL={n2['config']['beta']*n2['stats']['kl']['mean']:.8f}，二者量级接近。"
        "这只是配置、公式与汇总统计一致的解释，不冒充逐Token逐步法证分解。", "",
        "**标量值接近零不等于梯度为零。** 不同回答的Advantage乘的是不同log-prob梯度，不能因Advantage之和为零就抵消全部梯度。"
        "N1屏蔽截断回答后，这种标量抵消会被打破，常出现负Loss尖峰；不能把它直接理解为比N2学得更好。", "",
        "## 应如何解读这些训练变化", "",
        "1. 策略Loss可正可负，组内Advantage归一化使其与SFT交叉熵完全不同。Loss更负或更接近0都不是能力排名。",
        "2. 每组只有一个seed、一个epoch，首末窗口见到的是不同题；Reward/C的描述变化混合了题目难度、采样和策略更新，不能直接解释为因果学习增益。",
        "3. N1过滤截断轨迹的直接Loss，N2保留；优化目标的有效轨迹与归一化发生变化，尤其不能据两者Loss绝对值判断谁训练更好。",
        "4. 内层/视觉/过程分都依赖有限检查器与指定Prompt。分数上涨、格式更规范，不等于未引导的普通数学Test提高。",
        "5. 现有Test中R1的129题为最高观察值，只比SFT B多2题；其余复杂奖励没有显示稳定泛化收益。Test已多次查看，属于探索性结果。",
        "6. 过程奖励Val另见原报告：SFT/P1/P2的112Val分别65/66/68题，但241Test为127/122/123；32Val平均S几乎不变、E数未减少。", "",
        "## 全部其他运行清单与复现", "",
        "主表只放10个完整正式分支。其余含Smoke、短Mask检查、失败启动及Notebook练习；"
        "它们没有被合并进正式训练曲线，也不当作正式准确率。详见 "
        +link("results/visualmath/grpo/training_review_20261117/run_inventory.csv","完整运行清单")+"。", "",
        "复现命令：`envs/vlm-rl/bin/python scripts/visualmath/summarize_grpo_training.py`。"
        "代码只读源文件；完整解析配置、源文件SHA256与统计见 "
        +link("results/visualmath/grpo/training_review_20261117/summary.json","summary.json")+"，"
        "平铺参数见`parameters.csv`；每轮目录含原始指标CSV、全部绘图数据、PNG/PDF/SVG和对齐检查。", "",
        "曲线为内部研究复盘图，不作投稿合规声明。布局、PDF文字及碰撞审查记录单独保存在输出qa目录。", "",
        "其他依据：[原训练与评测总表](experiment_results_overview.md)、[P1/P2详细验收](grpo_process_p1_p2.md)、[最终结论](final_experiment_summary.md)。"]
    REPORT.write_text("\n".join(lines)+"\n")


def main():
    """汇总、绘图、保存来源和参数；不调用任何训练或模型服务入口。"""
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["DejaVu Sans"],
        "font.size":8, "axes.spines.top":False, "axes.spines.right":False,
        "axes.linewidth":0.7, "legend.frameon":False, "svg.fonttype":"none", "pdf.fonttype":42})
    runs = [load_run(spec) for spec in RUNS]
    for run in runs:
        folder = OUT/run['id'];folder.mkdir(exist_ok=True)
        original = read_jsonl(ROOT/'results/visualmath/grpo'/run['dirname']/'metrics.jsonl')
        dump_csv(folder/'metrics_all_records.csv', original)
        dump_csv(folder/'metrics_training.csv', run['records'])
        plot_run(run)
    inventory = []
    names = {r['dirname'] for r in runs}
    for directory in sorted((ROOT/'results/visualmath/grpo').iterdir()):
        if not directory.is_dir() or not (directory/'metrics.jsonl').is_file():
            continue
        data = read_jsonl(directory/'metrics.jsonl')
        train = [r for r in data if 'loss' in r and 'step' in r and 'eval_loss' not in r]
        inventory.append(dict(directory=directory.name, formal_main_table=directory.name in names,
                              training_records=len(train), min_step=min([r['step'] for r in train],default=None),
                              max_step=max([r['step'] for r in train],default=None),
                              note='正式分支' if directory.name in names else '短实验/Smoke/Notebook；单独保留'))
    dump_csv(OUT/'run_inventory.csv',inventory)
    dump_csv(OUT/'parameters.csv',[dict(id=r['id'],run=r['dirname'],train_count=r['n_train'],steps=r['steps'],
                                      **{k:r['config'].get(k) for k in PARAMETERS}) for r in runs])
    make_report(runs,inventory)
    clean = [{k:v for k,v in r.items() if k!='records'} for r in runs]
    (OUT/'summary.json').write_text(json.dumps(dict(date='2026-11-17',runs=clean,
        source_script_sha256=sha256(Path(__file__)),no_training=True,no_gpu=True),ensure_ascii=False,indent=2)+'\n')
    (OUT/'figure_contract.json').write_text(json.dumps(dict(
        question='Do the observed optimizer, reward and generation trajectories support healthy training?',
        claim='Training metrics diagnose optimization and budget use; they do not establish a generalization gain.',
        archetype='quantitative grid',backend='python',panels=dict(a='optimization objective',
        b='weighted learning signal',c='task reward',d='reference drift',e='generation cost',f='budget/mask boundary'),
        size_inches=[7.2,6.6],font_min_pt=7,uncertainty='Single seed; no replicate CI',
        smoothing='Trailing mean max(3,round(steps*0.05)); all raw values retained',
        export=['png300dpi','editable_pdf','editable_svg']),ensure_ascii=False,indent=2)+'\n')
    print('Report:',REPORT)
    for r in runs:
        print(r['id'],r['steps'],duration(r['final']['train_runtime']),
              'loss',fmt(r['final']['train_loss']),'C',fmt(r['stats'][METRICS[2][0]]['first20_mean']),
              '->',fmt(r['stats'][METRICS[2][0]]['last20_mean']),
              'trunc',f"{r['truncation_fraction']:.2%}",'KL',fmt(r['stats']['kl']['mean']))


if __name__ == '__main__':
    main()
