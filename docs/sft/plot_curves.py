#!/usr/bin/env python3
"""从随文档发布的CSV重画SFT曲线；只读数值，不加载模型或启动训练。"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/visualmath-sft-docs-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def read_csv(name):
    """保留CSV原顺序；后续断言要求完整连续训练步。"""
    with (HERE / 'data' / name).open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def trailing_mean(values, window=7):
    """只平均当前及此前已有值；开头不补零，不使用未来训练步。"""
    sums = np.r_[0.0, np.cumsum(values)]
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - window)
    return (sums[ends] - sums[starts]) / (ends - starts)


def main():
    """先检查数据，再绘图；有审计工具时保存最终渲染的面板对齐记录。"""
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.7, 'legend.frameon': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 90 / 25.4))
    fig.subplots_adjust(left=.095, right=.98, bottom=.19, top=.73, wspace=.36)
    colors = {'A': '#9B713D', 'B': '#286482'}
    labels = {'A': 'SFT A: Rank 8', 'B': 'SFT B: Rank 16'}
    for name in ['A', 'B']:
        train, val = read_csv(f'train_{name}.csv'), read_csv(f'validation_{name}.csv')
        steps = np.array([int(r['step']) for r in train])
        losses = np.array([float(r['loss']) for r in train])
        val_steps = [int(r['step']) for r in val]
        val_losses = [float(r['eval_loss']) for r in val]
        assert np.array_equal(steps, np.arange(1, 154))
        assert val_steps == [51, 102, 153]
        assert np.isfinite(losses).all() and np.isfinite(val_losses).all()
        axes[0].plot(steps, losses, color=colors[name], alpha=.22, linewidth=.6)
        axes[0].plot(steps, trailing_mean(losses), color=colors[name],
                     linewidth=1.4, label=labels[name])
        axes[1].plot(val_steps, val_losses, color=colors[name], marker='o',
                     markersize=4, linewidth=1.3)
    for i, (ax, title) in enumerate(zip(axes, ['Training Loss', 'Validation Loss'])):
        ax.set_title(title, loc='left', pad=10)
        ax.text(-.15, 1.10, chr(97 + i), transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='bottom')
        ax.set_xlabel('Optimizer Step')
        ax.set_ylabel('Causal LM Cross-Entropy')
        ax.set_xlim(0, 158)  # 给最后一次验证的圆点留出空间，避免在边界裁掉半个标记。
        ax.set_xticks([0, 51, 102, 153])
        ax.grid(axis='y', linewidth=.45, color='#E7E7E7')
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, .4, .8, 1.2])
    axes[1].set_ylim(.45, .58)
    axes[1].set_yticks([.45, .50, .55])
    fig.suptitle('Qwen3-VL-4B: Process-Supervised LoRA SFT', fontsize=11, y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.5, .93), ncol=2, fontsize=8)
    fig.text(.5, .83, 'Train: All Steps + Trailing Mean (7)  |  Validation: Three Actual Measurements',
             ha='center', fontsize=7)
    fig.text(.5, .045, '812 Train / 112 Validation  |  One Seed  |  No Seed Confidence Intervals',
             ha='center', fontsize=7)
    assets = HERE / 'assets'
    assets.mkdir(exist_ok=True)
    fig.canvas.draw()
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError:
        # 只克隆仓库时仍可重画；不把未运行的外部审计冒称为PASS。
        (assets / 'sft_loss.alignment.json').write_text(json.dumps({
            'verdict': 'NOT AUDITED', 'reason': 'Optional panel audit tools unavailable'
        }, indent=2))
    else:
        require_matplotlib_panel_alignment(
            fig, json_out=str(assets / 'sft_loss.alignment.json'),
            overlay_svg=str(assets / 'sft_loss.alignment.svg'), strict=True,
        )
    fig.savefig(assets / 'sft_loss.png', dpi=600)
    fig.savefig(assets / 'sft_loss.pdf')
    fig.savefig(assets / 'sft_loss.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
