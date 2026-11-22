#!/usr/bin/env python3
"""绘制已审计GRPO各奖励随优化步变化的曲线，仅CPU读取历史CSV。

运行：envs/vlm-rl/bin/python scripts/visualmath/plot_grpo_rewards.py
浅线保留每个真实训练步，深线为后向移动平均；不重采样、不插值，
没有多seed误差带。原始分、加权贡献和奖励组内标准差分开显示。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/visualmath-reward-plot-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'results/visualmath/grpo/reward_audit_20261117'
OUT = ROOT/'results/visualmath/grpo/reward_curves_20261118'
REPORT = ROOT/'reports/grpo_reward_curves_20261118.md'
SKILL = Path('/data/lzg/.codex/skills/nature-figure')
sys.path.insert(0, str(SKILL/'scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

LABELS = dict(C='Answer C', repetition='Repetition', inner='Inner I',
              visual='Visual V', process='Process S', error='Error -E')
COLORS = dict(C='#246287', repetition='#656565', inner='#B37627',
              visual='#8368A5', process='#3F8B79', error='#BC5656')
TITLES = dict(R0='R0: Answer Only', R1='R1: Word4 Repetition',
              N1='N1: Loop, Truncation Mask On', N2='N2: Loop, Truncation Mask Off',
              A='A: Inner Answer', B='B: Inner + Visual', E1='E1: Typed Inner',
              E2='E2: Typed Inner + Visual', P1='P1: Process Coverage',
              P2='P2: Process + Critical Error')
INTERPRET = {
    'R0': '答案C与总奖励完全相同；组内总分无差异的步占42.12%。正确性信号可信但稀疏，不能期待奖励每步上升。',
    'R1': '重复项增加组内区分，但281/812步仅由重复项提供差异。细小复述差别经标准化也能产生明显Advantage；不能把零方差减少当成能力提升。',
    'N1': '字符/Token循环检测有触发，但大部分负贡献仍来自word4；185条受罚回答同时被直接Loss Mask。链路正常，惩罚与Mask交互需解释。',
    'N2': '奖励定义与N1相同，取消截断Loss过滤。字符/Token循环偶发触发，总奖励仍波动，不能依据总Reward高低归因Mask优劣。',
    'A': '内层奖励有组内差异，小题池中训练C/Reward上升不能代表泛化；仍存在数学正确但图内选项未通过的情况。',
    'B': '视觉项非恒定，提供了额外排序信号；事实字段有解析失败，事实答对与整体解题正确是不同目标。',
    'E1': '内层分偏低不能全归因数学能力：适用图内选项回答中791/1000条字段为非单字母，另96条缺失/重复，奖励受协议失败干扰。',
    'E2': '视觉分在74.41%的组中有变化，非完全失效；但IMAGE_CHOICE有794/1000条非单字母、97条缺失/重复，内层奖励的健康性不足。',
    'P1': 'S=0回答137/256，其中完全未识别76条，存在覆盖偏置。图中-E仅是诊断原始分，权重0，不参与P1更新。',
    'P2': 'S=0回答130/256，完全未识别67条。E触发15条，已查出至少3条明确误罚；曲线有变化不代表过程判分正确，当前错误项不宜直接扩大使用。',
}


def digest(path):
    """记录输入及图表源代码SHA256，核对原始训练日志未被改动。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    """保留全部优化步，解析空值为不适用，不补零制造奖励。"""
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    """导出完整原始值和平滑值，便于重新绘制或核对。"""
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def rolling(values, window):
    """后向移动平均；前window-1步只平均已有记录，无补零和前看。"""
    sums = np.r_[0., np.cumsum(values)]
    end = np.arange(1, len(values)+1)
    start = np.maximum(0, end-window)
    return (sums[end]-sums[start])/(end-start)


def series(ax, x, y, window, color, dashed=False):
    """同色浅线为全部原始步，深线为平滑；虚线标记禁用的E诊断。"""
    ax.plot(x, y, color=color, alpha=.18, linewidth=.55, linestyle='--' if dashed else '-')
    ax.plot(x, rolling(y, window), color=color, linewidth=1.25,
            linestyle='--' if dashed else '-')


def format_axis(ax, n, title, label, ylim=None):
    """统一步数轴与同类奖励纵轴，不通过任意缩放夸大某轮收益。"""
    ax.set_title(title, fontsize=10, loc='left', pad=9)
    ax.text(-.16, 1.12, label, transform=ax.transAxes, fontsize=10,
            fontweight='bold', va='bottom')
    ax.set_xlim(1, n)
    ax.set_xticks(np.unique(np.linspace(1, n, 5).round().astype(int)))
    ax.set_xlabel('Optimizer Step', fontsize=9, labelpad=3)
    ax.tick_params(labelsize=8)
    ax.grid(axis='y', color='#E8E8E8', linewidth=.45)
    if ylim:
        ax.set_ylim(*ylim)


def export(fig, stem):
    """导出前进行真实面板几何核验；研究报告预览PNG和可编辑PDF/SVG。"""
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(stem)+'.alignment.json',
                                       overlay_svg=str(stem)+'.alignment.svg', strict=True)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(str(stem)+'.'+extension, dpi=300)
    plt.close(fig)


def load_run(summary):
    """读取上一轮已审计的逐步表，核对连续步号及奖励贡献和。"""
    rid=summary['id']; path=DATA/rid/'per_step.csv'; rows=read_csv(path)
    n=summary['steps']; x=np.array([int(r['step']) for r in rows])
    assert len(rows)==n and np.array_equal(x, np.arange(1,n+1))
    components={c['component']: c for c in summary['component_stats']}
    values={}
    for alias in components:
        for kind in ['raw_mean','contribution_mean']:
            values[alias+'_'+kind]=np.array([float(r[alias+'_'+kind]) for r in rows])
    for key in ['reward_mean','reward_std','clipped_ratio']:
        values[key]=np.array([float(r[key]) for r in rows])
    assert all(np.isfinite(v).all() for v in values.values())
    reconstructed=sum(values[a+'_contribution_mean'] for a in components)
    assert np.max(np.abs(reconstructed-values['reward_mean']))<2e-6
    window=max(3, round(n*.05))
    return dict(id=rid, summary=summary, components=components, rows=rows,
                values=values, x=x, n=n, window=window, source=str(path), sha256=digest(path))


def plot_detail(run):
    """一轮六面板：总信号、任务结果、分项、权重作用、区分度和截断。"""
    rid=run['id']; target=OUT/rid; target.mkdir(exist_ok=True)
    fig, axes=plt.subplots(3,2,figsize=(10,9))
    fig.subplots_adjust(left=.105,right=.98,bottom=.09,top=.835,wspace=.32,hspace=.69)
    ax=axes.flat; v=run['values']; x=run['x']; w=run['window']
    specs=[('Total Reward','a',(-.15,1.35)),('Answer Reward C','b',(-.04,1.04)),
           ('Auxiliary Raw Rewards','c',(-1.06,1.06)),
           ('Weighted Auxiliary Contributions','d',(-.11,.31)),
           ('Within-Group Reward SD','e',(-.025,.85)),
           ('Clipped Response Fraction','f',(-.04,1.04))]
    for a,(title,label,limits) in zip(ax,specs):
        format_axis(a,run['n'],title,label,limits)
    series(ax[0],x,v['reward_mean'],w,'#263F58')
    series(ax[1],x,v['C_raw_mean'],w,COLORS['C'])
    aux=[a for a in run['components'] if a!='C']
    for alias in aux:
        off=run['components'][alias]['weight']==0
        series(ax[2],x,v[alias+'_raw_mean'],w,COLORS[alias],off)
        series(ax[3],x,v[alias+'_contribution_mean'],w,COLORS[alias],off)
    if not aux:
        for a in [ax[2],ax[3]]:
            a.text(.5,.6,'No Auxiliary Reward',transform=a.transAxes,
                   ha='center',va='center',fontsize=10,color='#656565')
    for a in [ax[2],ax[3]]:
        a.axhline(0,color='#B5B5B5',linewidth=.55,zorder=0)
    series(ax[4],x,v['reward_std'],w,'#263F58')
    series(ax[5],x,v['clipped_ratio'],w,'#A6673E')
    fig.suptitle(TITLES[rid],fontsize=13,y=.985)
    handles=[Line2D([0],[0],color=COLORS[a],lw=1.6,
                    linestyle='--' if run['components'][a]['weight']==0 else '-',
                    label=LABELS[a]+(' (Off)' if run['components'][a]['weight']==0 else ''))
             for a in run['components']]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),
               ncol=len(handles),fontsize=9,frameon=False)
    fig.text(.5,.902,'Faint: All Raw Steps  |  Dark: Trailing Mean  |  SD: Across 4 Answers, Not Seeds',
             ha='center',fontsize=8)
    fig.text(.5,.028,f'One Seed | {run["n"]} Steps | G=4 | Trailing Window={w} | Raw Penalties Are Negative',
             ha='center',fontsize=8)
    export(fig,target/'reward_curves')
    rows=[]
    for key,y in v.items():
        smooth=rolling(y,w)
        for step,raw,smoothed in zip(x,y,smooth):
            rows.append(dict(step=int(step),series=key,raw=float(raw),trailing_mean=float(smoothed),window=w))
    save_csv(target/'source_data.csv',rows)


def plot_overview(runs, weighted=False):
    """十轮并列保留各自真实步数；不归一化进度、不混合不同比例的分项。"""
    fig,axes=plt.subplots(5,2,figsize=(10,13))
    fig.subplots_adjust(left=.09,right=.98,bottom=.065,top=.88,wspace=.28,hspace=.72)
    labels=list(LABELS) if not weighted else [a for a in LABELS if a!='C']
    for label,(ax,run) in enumerate(zip(axes.flat,runs)):
        rid=run['id']; x=run['x']; v=run['values']; w=run['window']
        format_axis(ax,run['n'],TITLES[rid],chr(97+label),(-.11,.31) if weighted else (-1.06,1.06))
        aliases=[a for a in run['components'] if not weighted or a!='C']
        for alias in aliases:
            key=alias+('_contribution_mean' if weighted else '_raw_mean')
            series(ax,x,v[key],w,COLORS[alias],run['components'][alias]['weight']==0)
        ax.axhline(0,color='#C0C0C0',linewidth=.5,zorder=0)
        if not aliases:
            ax.text(.5,.6,'No Auxiliary Reward',transform=ax.transAxes,
                    ha='center',va='center',fontsize=9,color='#656565')
    title='Weighted Auxiliary Contributions' if weighted else 'Raw Reward Components by Optimizer Step'
    fig.suptitle(title,fontsize=14,y=.985)
    handles=[Line2D([0],[0],color=COLORS[a],lw=1.7,label=LABELS[a]) for a in labels]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.956),ncol=len(handles),fontsize=9)
    fig.text(.5,.918,'All Raw Steps + Trailing Mean (5%) | One Seed | G=4 | P1 Error Weight=0 (Dashed)',
             ha='center',fontsize=8)
    fig.text(.5,.024,'Different Question Pools / Prompts / Budgets: These Are Training Signals, Not a Model Ranking',
             ha='center',fontsize=8)
    export(fig,OUT/('auxiliary_contributions_overview' if weighted else 'raw_rewards_overview'))


def report(runs):
    """写中文导读与有边界的健康判断；不从曲线上升推断测试泛化。"""
    lines=['# GRPO各奖励随训练步变化：曲线与健康性判断','',
           '日期：2026-11-18。只读已审计Train日志，不重新生成、训练或改历史评分；没有读取Test题。', '',
           '## 先看两张总览','',
           '![原始奖励总览](../results/visualmath/grpo/reward_curves_20261118/raw_rewards_overview.png)','',
           '![加权辅助贡献总览](../results/visualmath/grpo/reward_curves_20261118/auxiliary_contributions_overview.png)','',
           '## 图怎么读','',
           '- 横轴是优化步，每步同一道题4条回答；纵轴为这4条回答的平均分。',
           '- 原始奖励中C/I/V/S为0—1，重复项与-E为-1—0；加权贡献才加入总奖励。P1的E只记录诊断、权重0，原始图以虚线显示。',
           '- 浅线保留全部原始训练步，深线为后向移动平均，窗口是该轮步数5%四舍五入、至少3步；起始窗口只用已有记录。没有插值、删除异常值或虚构误差带。',
           '- 同类图使用固定纵轴；不同题池/Prompt的实验不能按奖励绝对值排名。每个训练步不是独立seed；Reward随题目难度和采样变化，不能要求单调上升。',
           '- SD面板是同题4条回答总奖励的样本标准差，不是置信区间。均值很高但SD=0，该组仍不能提供相对优势信号。', '',
           '## 总体判断','',
           '**数值链路正常，不等于奖励语义健康。** 所有曲线来自逐回答分项核对后的完整4076步、16304回答；原始值及加权和核对通过。',
           '正确性项可信但稀疏；重复项有信号，但会对正常复述产生细小排序，组内标准化后作用可放大。内层/视觉项混有格式失败。过程S覆盖不足，E存在实际误罚，当前过程版本不宜未经修订直接扩大训练。', '',
           'P2至少3条明确误罚：第8步两条正确回答中，初始y=14与新条件下y=-49被混为同一阶段；第29步合法4x=9y=30被错误当作恒等式冲突。另有第55步远距离更正未被识别的疑点。图中的E脉冲不能直接解释为真实数学错误。',
           '这些标签及复核来自AI助手，非独立人类专家金标；详见[逐步奖励审计](grpo_reward_health_20261117.md)。', '',
           '| 实验 | 步数 | 平滑窗口 | 总分零方差组 | 单轮图 |', '|---|---:|---:|---:|---|']
    for run in runs:
        s=run['summary']; n=run['n']; rid=run['id']
        lines.append(f'| {rid} | {n} | {run["window"]} | {100*s["counts"]["total_reward_zero_std"]/n:.2f}% | [PNG](../results/visualmath/grpo/reward_curves_20261118/{rid}/reward_curves.png) / [PDF](../results/visualmath/grpo/reward_curves_20261118/{rid}/reward_curves.pdf) |')
    for run in runs:
        rid=run['id']; n=run['n']; width=math.ceil(n*.2)
        lines += ['',f'## {rid}：{TITLES[rid]}','',INTERPRET[rid],'',
                  f'![{rid}奖励曲线](../results/visualmath/grpo/reward_curves_20261118/{rid}/reward_curves.png)','',
                  '首/末20%是不同题目与不同随机回答的描述统计，不是同题前后测。','',
                  '| 奖励原始分 | 首20%步均值 | 末20%步均值 | 权重 |','|---|---:|---:|---:|']
        for alias,c in run['components'].items():
            values=run['values'][alias+'_raw_mean']
            lines.append(f'| {LABELS[alias]} | {np.mean(values[:width]):.5f} | {np.mean(values[-width:]):.5f} | {c["weight"]:g} |')
    lines += ['', '## 复现与文件', '',
              '`envs/vlm-rl/bin/python scripts/visualmath/plot_grpo_rewards.py`。使用现有环境和CPU；未安装软件。',
              '每张图附PDF/SVG、原始值和平滑值CSV；输入哈希、图表约定及QA记录在results/visualmath/grpo/reward_curves_20261118/。',
              '若要继续实验，优先验收字段协议、修复变量阶段与约束核验、扩大过程规则覆盖，并用已发现的真实误罚构建回归样例。曲线不能替代这些语义验收。']
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    """核对历史输入未变，绘图并保留完整来源，不使用GPU。"""
    OUT.mkdir(parents=True,exist_ok=True)
    summary=json.loads((DATA/'summary.json').read_text())
    for s in summary:
        for path,expected in s['sources'].items():
            assert digest(Path(path))==expected, path
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
                         'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.linewidth':.7,'legend.frameon':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    contract=dict(date='2026-11-18',backend='python',archetype='quantitative grid',
                  claim='Reward signals vary, but numerical consistency cannot certify semantic correctness',
                  evidence=['total signal','answer correctness','raw decomposition','weighted influence',
                            'within-group discrimination','truncation/mask risk'],
                  seeds=1,generations_per_question=4,steps=4076,responses=16304,
                  smoothing='trailing 5% of steps, rounded, minimum3; no interpolation',
                  uncertainty='No replicate CI; SD is across four candidate responses',
                  exports=['PNG 300dpi internal preview','editable PDF','editable SVG','source CSV'],
                  excluded='No Train steps excluded; Val/Test not part of these training curves',
                  font_floor_pt=8,sha256_script=digest(Path(__file__)))
    (OUT/'figure_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))
    runs=[load_run(s) for s in summary]
    for run in runs:
        plot_detail(run); print(run['id'],'rendered',flush=True)
    plot_overview(runs); plot_overview(runs,weighted=True)
    report(runs)
    (OUT/'sources.json').write_text(json.dumps({r['source']:r['sha256'] for r in runs},indent=2))
    print('ALL_RENDERED',REPORT,flush=True)


if __name__=='__main__':
    main()
