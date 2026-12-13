#!/usr/bin/env python3
"""复算本轮 CPV 训练记录，按实际优化步输出对照数据和图。"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'results/visualmath/grpo'
EXPORT = ROOT / 'docs/grpo/data/cpv_full_20261208'
ASSETS = ROOT / 'docs/grpo/assets'
NAMES = {'A': ['cpv_a_full_20261208'], 'B': ['cpv_b_pilot100_20261208', 'cpv_b_full_resume100_20261208']}
C, P, V = 'VisualMathChoiceReward', 'VisualMathGuardedLoop8', 'VisualMathOnlineVision'
WINDOW = 41


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def grouped(rows):
    by_step = defaultdict(list)
    for row in rows:
        by_step[row['step']].append(row)
    return by_step


def tied(values):
    return max(values) - min(values) <= 1e-7


def export_csv(path, records):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def extract(branch, names):
    runs = [RUNS/name for name in names]
    sources = {}

    def collect(filename):
        rows = []
        for run in runs:
            path = run / filename
            sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.extend(read_rows(path))
        return rows

    metrics = collect('metrics.jsonl')
    updates = [r for r in metrics if 'loss' in r]
    assert [r['step'] for r in updates] == list(range(1, 813)), branch
    rollouts = grouped(collect('rollouts.jsonl'))
    groups = grouped(collect('rollout_groups.jsonl'))
    masks = grouped(collect('loss_mask_audit.jsonl'))
    judges = grouped(collect('judge_groups.jsonl')) if branch == 'B' else {}
    assert list(rollouts) == list(groups) == list(masks) == list(range(812)), branch
    assert not judges or list(judges) == list(range(812))

    steps, lengths = [], []
    for metric in updates:
        idx = metric['step'] - 1  # 采样前记 0-based，优化更新后日志记为 1-based。
        samples = rollouts[idx]
        mask = masks[idx]
        assert len(samples) == len(mask) == 4 and len(groups[idx]) == 1
        ids = {r['sample_id'] for r in samples}
        assert len(ids) == 1 and all(r['mode'] == r['source_split'] == 'train' for r in samples)
        c = [r['reward_components'][C] for r in samples]
        p = [-r['reward_components'][P] for r in samples]
        v = [r['reward_components'].get(V) for r in samples]
        shared = [x - .1*y for x, y in zip(c, p, strict=True)]
        reward = [r['reward'] for r in samples]
        assert all(abs(x - (y + .1*(z or 0))) <= 2e-7 for x,y,z in zip(reward,shared,v,strict=True))
        assert [r['answer_reward'] for r in samples] == c
        assert all(abs(x-r['loop_diagnostics']['p_guarded']) <= 1e-7 for x,r in zip(p,samples,strict=True))
        assert groups[idx][0]['groups'] == 1
        assert groups[idx][0]['zero_variance_groups'] == tied(reward)
        assert groups[idx][0]['answer_zero_variance_groups'] == tied(c)
        judge = judges[idx][0] if judges else {'status': '', 'facts': None, 'seconds': None}
        if judges:
            assert judge['sample_id'] in ids and all(math.isclose(x,y,abs_tol=1e-7) for x,y in zip(v,judge['scores'],strict=True))
        truncated = sum(r['is_truncated'] for r in samples)
        assert truncated == sum(sum(r['truncated']) for r in mask)
        for row in mask:
            assert row['overlong_filter']
            assert row['effective_loss_tokens'] == [0 if flag else n for flag,n in
                                                   zip(row['truncated'],row['completion_tokens'],strict=True)]
        tokens = [r['generated_tokens'] for r in samples]
        lengths.extend(tokens)
        costs = {k: metric[k] for k in ('loss','kl','grad_norm','learning_rate','step_time','peak_vram_gib')}
        assert all(math.isfinite(x) for x in costs.values())
        steps.append(dict(branch=branch, step=idx+1, sample_id=ids.pop(), **costs,
            c=mean(c), p8=mean(p), p8_weighted=-.1*mean(p),
            vision=mean(v) if judges else None, vision_weighted=.1*mean(v) if judges else None,
            vision_valid=mean(v) if judge['status']=='judge_ok' else None,
            reward=mean(reward), shared_reward=mean(shared), reward_std=stdev(reward),
            answer_tied=int(tied(c)), shared_tied=int(tied(shared)), reward_tied=int(tied(reward)),
            p_breaks_tie=int(tied(c) and not tied(shared)),
            v_breaks_tie=int(bool(judges) and tied(shared) and not tied(reward)),
            v_creates_tie=int(bool(judges) and not tied(shared) and tied(reward)),
            mean_abs_advantage=mean(abs(r['advantage']) for r in samples),
            parsed=sum(r['extracted_answer'] is not None for r in samples),
            p8_positive=sum(x>0 for x in p),
            truncated_with_penalty=sum(x>0 and r['is_truncated'] for x,r in zip(p,samples,strict=True)),
            word_trigger=sum(r['loop_diagnostics']['p_word_guarded']>0 for r in samples),
            character_trigger=sum(r['loop_diagnostics']['p_char']>0 for r in samples),
            token_trigger=sum(r['loop_diagnostics']['p_token']>0 for r in samples),
            generated_mean=mean(tokens), truncated=truncated,
            raw_loss_tokens=sum(sum(r['completion_tokens']) for r in mask),
            effective_loss_tokens=sum(sum(r['effective_loss_tokens']) for r in mask),
            judge_status=judge['status'], judge_seconds=judge['seconds'], reference_facts=judge['facts']))

    average_keys = ('loss','kl','grad_norm','c','p8','p8_weighted','vision','vision_weighted','vision_valid',
                    'reward','shared_reward','reward_std','mean_abs_advantage','generated_mean','step_time')

    def summarize(lines):
        return {key: mean(values) for key in average_keys if
                (values := [r[key] for r in lines if r[key] is not None])} | {
                'truncated_rate': sum(r['truncated'] for r in lines)/(4*len(lines)),
                'zero_group_rate': mean(r['reward_tied'] for r in lines)}

    sum_keys = ('parsed','p8_positive','truncated_with_penalty','word_trigger','character_trigger','token_trigger',
                'truncated','raw_loss_tokens','effective_loss_tokens','answer_tied','shared_tied','reward_tied',
                'p_breaks_tie','v_breaks_tie','v_creates_tie')
    judge_times = [r['judge_seconds'] for r in steps if r['judge_status']=='judge_ok']
    assert len({r['sample_id'] for r in steps}) == 812
    summary = dict(full=summarize(steps), first162=summarize(steps[:162]), last162=summarize(steps[-162:]),
        counts={k:sum(r[k] for r in steps) for k in sum_keys}, correct=round(sum(r['c']*4 for r in steps)),
        max_kl=max(r['kl'] for r in steps), peak_vram=max(r['peak_vram_gib'] for r in steps),
        generation_p50=float(np.percentile(lengths,50)), generation_p95=float(np.percentile(lengths,95)),
        runtime=sum(row['train_runtime'] for row in metrics if 'train_runtime' in row),
        judges=dict(Counter(r['judge_status'] for r in steps if r['judge_status'])))
    if judge_times:
        summary['judge_time_mean']=mean(judge_times)
        summary['judge_time_p95']=float(np.percentile(judge_times,95))
    return steps, summary, sources


def plot(steps, audit_module):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    matplotlib.rcParams.update({'font.family':'sans-serif',
        'font.sans-serif':['Arial','Helvetica','DejaVu Sans'], 'font.size':8, 'axes.labelsize':8,
        'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42,
        'svg.fonttype':'none', 'axes.linewidth':.65})
    palette = {'A':'#52657b', 'B':'#0c806b'}
    raw_rewards = (('c','Answer reward C','Raw score'), ('p8','Repetition penalty P8','Raw penalty'),
                   ('vision','Visual reward V','Raw score'))
    specifications = {
        'raw_rewards': raw_rewards,
        'learning': raw_rewards + (('p8_weighted','Repetition  −0.10 × P8','Weighted reward'),
                     ('vision_weighted','Vision  +0.10 × V','Weighted reward'),
                     ('shared_reward','Shared  C − 0.10 × P8','Weighted reward')),
        'health': (('loss','GRPO training loss','Loss'), ('kl','KL to frozen SFT B','KL'),
                   ('grad_norm','Grad norm (pre-clip)','L2 norm'),
                   ('generated_mean','Mean response length','Tokens / response'),
                   ('truncated','Training truncation rate','Responses'),
                   ('effective_loss_tokens','Tokens kept by loss mask','Tokens / group')),
        'groups': (('reward','Total reward R','Mean total reward'),
                   ('reward_std','Within-question reward spread','Sample SD of R'),
                   ('reward_tied','All-tied groups','Share of groups'),
                   ('mean_abs_advantage','Mean absolute advantage','Mean |advantage|')),
    }

    def smooth(values):
        result = []
        for end in range(1, len(values) + 1):
            window = values[max(0, end - WINDOW):end]
            valid = window[np.isfinite(window)]
            result.append(float(np.mean(valid)) if len(valid) else np.nan)
        return result

    for name,panels in specifications.items():
        overview = name == 'raw_rewards'
        rows_n = 1 if overview else 2
        cols = len(panels)//rows_n
        fig, axes = plt.subplots(rows_n, cols, figsize=(9.6 if cols==3 else 7.6, 2.65 if overview else 4.55), sharex=True)
        fig.subplots_adjust(left=.09,right=.98,bottom=.23 if overview else .13,
                            top=.76 if overview else .86,wspace=.43,hspace=.60)
        for i,(ax,(key,title,unit)) in enumerate(zip(axes.flat,panels,strict=True)):
            ax.set_title(f'{chr(97+i)}  {title}',loc='left',pad=8,fontweight='bold')
            ax.set_ylabel(unit)
            for branch,rows in steps.items():
                values=np.array([row[key] if row[key] is not None else np.nan for row in rows],dtype=float)
                if not np.isfinite(values).any():
                    continue
                if key=='truncated':
                    values/=4
                x=np.arange(1,len(values)+1)
                if not overview:
                    ax.plot(x, values, color=palette[branch], alpha=.19, linewidth=.55, zorder=2, rasterized=True)
                ax.plot(x, smooth(values), color=palette[branch], linewidth=1.35,
                        linestyle='-' if branch=='A' else (0,(3,1.4)), zorder=3)
                if name=='learning' and key=='vision' and branch=='B':
                    valid=np.array([row['vision_valid'] if row['vision_valid'] is not None else np.nan for row in rows])
                    ax.plot(x,smooth(valid),color='#552d67',linewidth=1.0,linestyle=':',zorder=4)
            ax.axvline(100,color='#8a8b89',linewidth=.75,linestyle=':',zorder=1)
            if key=='grad_norm':
                ax.axhline(1.0,color='#8a5c38',linewidth=.8,linestyle='--',zorder=1)
            if key in ('c','vision','truncated','reward_tied'):
                ax.set_ylim(-.025,1.025)
            if overview and key=='p8':
                ax.set_ylim(bottom=0)
            if key in ('truncated','reward_tied'):
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlim(0,812)
            ax.set_xticks([0,200,400,600,800])
            ax.tick_params(length=2.3,width=.6)
            if i>=len(panels)-cols:
                ax.set_xlabel('Optimizer step')

        labels = ('A  Answer and repetition', 'B  A plus vision')
        if name in ('learning','groups'):
            labels = ('A  R = C − 0.10 × P8', 'B  R = C − 0.10 × P8 + 0.10 × V')
        handles=[Line2D([0],[0],color=palette['A'],lw=1.4,label=labels[0]),
                 Line2D([0],[0],color=palette['B'],lw=1.4,linestyle=(0,(3,1.4)),label=labels[1]),
                 Line2D([0],[0],color='#8a8b89',lw=.75,linestyle=':',label='B checkpoint resume')]
        if name=='learning':
            handles.append(Line2D([0],[0],color='#552d67',lw=1,linestyle=':',label='V on judged groups'))
        if name=='health':
            handles.append(Line2D([0],[0],color='#8a5c38',lw=.8,linestyle='--',label='Gradient clip limit (c)'))
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.983),ncol=len(handles),frameon=False)
        fig.canvas.draw()
        stem=f'cpv_full_20261208_{name}'
        if audit_module:
            audit_module.require_matplotlib_panel_alignment(fig,json_out=EXPORT/f'{stem}.alignment.json')
        fig.savefig(ASSETS/f'{stem}.png',dpi=300)
        fig.savefig(ASSETS/f'{stem}.pdf',dpi=300)
        fig.savefig(ASSETS/f'{stem}.svg',dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alignment-tool', type=Path, help='可选的 Matplotlib 对齐验证工具目录')
    args = parser.parse_args()
    tool = None
    if args.alignment_tool:
        sys.path.insert(0, str(args.alignment_tool))
        import audit_panel_alignment as tool

    EXPORT.mkdir(parents=True,exist_ok=True)
    steps, summary, sources = {}, {}, {}
    for branch,names in NAMES.items():
        steps[branch], summary[branch], hashes=extract(branch,names)
        sources.update(hashes)
    paired=[]
    for a,b in zip(steps['A'],steps['B'],strict=True):
        assert (a['step'],a['sample_id']) == (b['step'],b['sample_id'])
        paired.append(dict(step=a['step'], sample_id=a['sample_id'], a_correct=int(4*a['c']),
            b_correct=int(4*b['c']), b_minus_a_correct=int(4*(b['c']-a['c'])),
            a_truncated=a['truncated'], b_truncated=b['truncated']))
    summary['paired']={key:dict(Counter('B_more' if v>0 else 'A_more' if v<0 else 'equal' for v in differences))
        for key,differences in {'correct':(r['b_minus_a_correct'] for r in paired),
            'truncations':(r['b_truncated']-r['a_truncated'] for r in paired)}.items()}
    export_csv(EXPORT/'steps.csv', steps['A']+steps['B'])
    export_csv(EXPORT/'paired_questions.csv',paired)
    (EXPORT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (EXPORT/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    plot(steps,tool)


if __name__ == '__main__':
    main()
