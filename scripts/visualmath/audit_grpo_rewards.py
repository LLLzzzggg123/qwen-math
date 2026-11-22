#!/usr/bin/env python3
"""只读审计10轮正式GRPO的奖励日志；导出每步和每条回答的真实分项。

运行：envs/vlm-rl/bin/python scripts/visualmath/audit_grpo_rewards.py
不加载模型、调用GPU、重新训练或改动历史奖励。均值来自原始训练Rollout，
并与优化步日志双向核对；诊断字段只表示现有检查器的结果，不是独立数学金标。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/visualmath/grpo/reward_audit_20261117'
REPORT = ROOT / 'reports/grpo_reward_health_20261117.md'
INDEX = ROOT / 'results/visualmath/grpo/training_review_20261117/summary.json'
ALIASES = {
    'VisualMathChoiceReward': 'C',
    'VisualMathRepetitionPenalty': 'repetition',
    'VisualMathLoopPenalty': 'repetition',
    'VisualMathInnerReward': 'inner',
    'VisualMathTypedInnerReward': 'inner',
    'VisualMathFactReward': 'visual',
    'VisualMathTypedFactReward': 'visual',
    'VisualMathProcessCoverage': 'process',
    'VisualMathCriticalProcessError': 'error',
}


def read_rows(path):
    """保留物理行号，便于CSV中的异常定位到原始JSONL。"""
    with path.open() as f:
        return [(i, json.loads(line)) for i, line in enumerate(f, 1) if line.strip()]


def save_csv(path, rows):
    """列取并集；空值代表未记录或不适用，不能当成零奖励。"""
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def mean(values):
    """空分母返回None，不制造看似真实的0%。"""
    return float(np.mean(values)) if len(values) else None


def pct(value):
    """Markdown百分比。"""
    return '—' if value is None else f'{value * 100:.2f}%'


def close(a, b, tolerance=2e-6):
    """float32奖励和8位小数日志允许微小舍入差异，超差直接停止。"""
    if not math.isfinite(float(a)) or not math.isfinite(float(b)) or abs(a-b) > tolerance:
        raise ValueError(f'日志核对失败：{a} != {b}')


def strict_choice(text, gold):
    """独立核对原协议：只取最后非空行FINAL_ANSWER中的单个外层字母。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    m = re.fullmatch(r'FINAL_ANSWER\s*:\s*(.*?)\s*', lines[-1], re.I) if lines else None
    option = re.fullmatch(r'(?:option\s*)?\(?([A-Z])\)?[.)]?', m[1], re.I) if m else None
    return float(bool(option) and option[1].upper() == gold.upper())


def advantage(values):
    """当前组内标准化的反事实诊断；只用于分析，不写回原始训练。"""
    a = np.asarray(values, dtype=np.float32)
    return (a-a.mean()) / (a.std(ddof=1)+np.float32(1e-4))


def group_varies(values):
    """与框架isclose(std,0)一致的绝对阈值；这不是统计显著性检验。"""
    return bool(np.std(values, ddof=1) > 1e-8)


def inspect_run(info):
    """核对组大小、步号、奖励取值与加权，再检查信号强度和Mask交互。"""
    run_id = info['id']
    run = ROOT / 'results/visualmath/grpo' / info['dirname']
    target = OUT / run_id
    target.mkdir(parents=True, exist_ok=True)
    config = json.loads((run/'resolved_config.json').read_text())
    metrics = {int(row['step']): (line, row) for line, row in read_rows(run/'metrics.jsonl')
               if 'loss' in row and 'step' in row}
    assert sorted(metrics) == list(range(1, info['steps']+1))
    names = [k.split('/')[1] for k in metrics[1][1]
             if k.startswith('rewards/') and k.endswith('/mean')]
    weights = dict(zip(names, config.get('reward_weights') or [1.]*len(names)))
    assert len(weights) == len(names) == len(config['reward_funcs'])
    groups = defaultdict(list)
    response_rows, cases, diagnostics = [], [], []
    hashes = {str(run/f): hashlib.sha256((run/f).read_bytes()).hexdigest()
              for f in ['metrics.jsonl', 'rollouts.jsonl', 'resolved_config.json', 'train.jsonl']}
    train_by_id = {r['sample_id']: r for _, r in read_rows(run/'train.jsonl')}
    skipped = Counter()
    for line, row in read_rows(run/'rollouts.jsonl'):
        if row['mode'] != 'train':
            skipped[row['mode']] += 1
            continue
        step = int(row['step']) + 1  # Rollout在更新前记录0；metrics更新后从1计数。
        raw = row.get('reward_components') or {'VisualMathChoiceReward': row['reward']}
        assert set(raw) == set(names)
        if row.get('reward_weights'):
            for name in names:
                close(row['reward_weights'][name], weights[name])
        close(sum(raw[n]*weights[n] for n in names), row['reward'])
        close(raw['VisualMathChoiceReward'], strict_choice(row['output'], row['gold']))
        for name, value in raw.items():
            assert math.isfinite(value)
            low, high = (-1., 0.) if ALIASES[name] in ['repetition', 'error'] else (0., 1.)
            assert low-1e-6 <= value <= high+1e-6, (run_id, line, name, value)
        sd = row.get('structured_diagnostics') or {}
        pd = row.get('process_diagnostics') or {}
        ld = row.get('loop_diagnostics') or {}
        if sd:
            for name in names:
                if ALIASES[name] in ['inner', 'visual']:
                    close(raw[name], sd[ALIASES[name]+'_reward'])
        if pd:
            close(raw['VisualMathProcessCoverage'], pd['S'])
            close(raw['VisualMathCriticalProcessError'], -pd['E'])
            for item in pd['steps']:
                span = item['span']
                assert row['output'][span['start']:span['end']] == span['text']
        if ld:
            close(raw['VisualMathLoopPenalty'], -ld['p_loop'])
        active = not (config['overlong_filter'] and row['is_truncated'])
        item = dict(run=run_id, step=step, rollout_step_before_update=row['step'],
                    sample_id=row['sample_id'], prompt_id=row['prompt_id'], rollout_line=line,
                    raw_log=str(run/'rollouts.jsonl'), total_reward=row['reward'],
                    advantage=row['advantage'], generated_tokens=row['generated_tokens'],
                    is_truncated=row['is_truncated'], direct_policy_loss_active=active,
                    finish_reason=row['finish_reason'])
        for name in names:
            alias = ALIASES[name]
            item.update({alias+'_raw': raw[name], alias+'_weight': weights[name],
                         alias+'_contribution': raw[name]*weights[name]})
        if sd:
            item.update(math_parsed=sd['math_parsed'], image_parsed=sd['image_parsed'],
                        facts_parsed=sd['facts_parsed'], math_correct=sd['math_correct'],
                        image_correct=sd['image_correct'], parsed_image=sd['parsed_image'],
                        visual_diagnostic_score=sd['visual_reward'])
            label = json.loads(train_by_id[row['sample_id']]['reward_labels'])
            image_value = sd['parsed_image']
            item['image_protocol_status'] = (
                'not_applicable' if not label.get('image_choice_gold') else
                'field_missing_or_duplicate' if image_value is None else
                'non_letter_value' if not re.fullmatch(r'[A-Z]', image_value, re.I) else
                'correct_letter' if sd['image_correct'] else 'wrong_letter')
            for key in ['eligible_image_facts', 'image_facts_answered', 'image_facts_correct',
                        'image_fact_coverage', 'image_fact_conditional_accuracy']:
                if key in sd:
                    item[key] = sd[key]
        if pd:
            item.update(process_status=pd['status'], extracted_relations=pd['extracted_relations'],
                        recognized_relations=pd['recognized_relations'], unknown_relations=pd['unknown_relations'],
                        passed_checkpoints=len(pd['passed_checkpoints']), checkpoint_count=pd['checkpoint_count'],
                        detected_critical_error=pd['E'])
        if ld:
            item.update({key: ld[key] for key in ['p_word', 'p_char', 'p_token']})
        response_rows.append(item)
        groups[step].append((row, item))
        diagnostics.append(item)
        tags = []
        if raw['VisualMathChoiceReward'] == 0 and sd.get('visual_reward') == 1:
            tags.append('外层错但图片事实满分；不是自动判定奖励错误')
        if raw['VisualMathChoiceReward'] == 0 and pd.get('S', 0) >= .75:
            tags.append('外层错但过程覆盖高；需看是否映射错误或未覆盖步骤错误')
        if sd.get('math_correct') and sd.get('image_correct') is False:
            tags.append('数学结果对而图内选项字段未通过')
        if pd.get('E') == 1:
            tags.append('检查器检测到关键错误；非独立专家裁决')
        if pd and pd['status'] == 'unknown':
            tags.append('过程完全未识别；不能说模型没有错误')
        if row['is_truncated'] and any(raw[n] < 0 and weights[n] > 0 for n in names):
            tags.append('截断且有惩罚；检查直接Loss是否被过滤')
        if tags:
            # 每类最多3条原文案例；CSV仍保留全部回答，不以案例代替总体统计。
            existing = Counter(t for c in cases for t in c['tags'])
            if any(existing[t] < 3 for t in tags):
                cases.append(dict(**item, tags=tags, output=row['output'],
                                  structured_diagnostics=sd, process_diagnostics=pd,
                                  reward_labels=train_by_id[row['sample_id']].get('reward_labels')))
    assert sorted(groups) == sorted(metrics)
    step_rows, component_stats = [], []
    advantage_error = 0.
    for step, group in sorted(groups.items()):
        assert len(group) == 4 and len({r['sample_id'] for r, _ in group}) == 1
        metric_line, metric = metrics[step]
        items = [v for _, v in group]
        totals = np.array([v['total_reward'] for v in items])
        correct = [v['C_raw'] for v in items]
        rebuilt_adv = advantage(totals)
        advantage_error = max(advantage_error, max(abs(rebuilt_adv[i]-v['advantage']) for i, v in enumerate(items)))
        # 该阈值兼容float32均值/方差实现的舍入；原始Advantage始终保留。
        assert max(abs(rebuilt_adv[i]-v['advantage']) for i, v in enumerate(items)) < .003
        close(mean(totals), metric['reward'])
        close(float(np.std(totals, ddof=1)), metric['reward_std'])
        close(float(not group_varies(totals)), metric['frac_reward_zero_std'])
        close(mean([v['is_truncated'] for v in items]), metric['completions/clipped_ratio'])
        result = dict(run=run_id, step=step, rollout_step_before_update=step-1,
                      sample_id=items[0]['sample_id'], metric_line=metric_line,
                      reward_mean=metric['reward'], reward_std=metric['reward_std'],
                      C_tied=not group_varies(correct), all_C_wrong=all(x == 0 for x in correct),
                      all_C_correct=all(x == 1 for x in correct),
                      total_reward_zero_std=not group_varies(totals),
                      direct_loss_active_count=sum(v['direct_policy_loss_active'] for v in items),
                      rewards_4=totals.tolist(), advantages_4=[v['advantage'] for v in items],
                      loss=metric['loss'], grad_norm=metric['grad_norm'], kl=metric['kl'],
                      clipped_ratio=metric['completions/clipped_ratio'])
        varied = []
        for name in names:
            alias = ALIASES[name]
            values = [v[alias+'_raw'] for v in items]
            contributions = np.array([v[alias+'_contribution'] for v in items])
            raw_mean = mean(values)
            raw_std = float(np.std(values, ddof=1))
            close(raw_mean, metric[f'rewards/{name}/mean'])
            close(raw_std, metric[f'rewards/{name}/std'])
            result.update({alias+'_raw_mean': raw_mean, alias+'_raw_std': raw_std,
                           alias+'_weight': weights[name], alias+'_contribution_mean': mean(contributions),
                           alias+'_raw_4': values})
            varying = group_varies(contributions)
            if varying:
                varied.append(alias)
            counter = advantage(totals-contributions)
            result[alias+'_advantage_change_if_removed'] = mean(np.abs(rebuilt_adv-counter))
            result[alias+'_varies'] = varying
        result['varying_weighted_components'] = varied
        result['repetition_only_signal'] = varied == ['repetition']
        result['aux_only_signal'] = result['C_tied'] and not result['total_reward_zero_std']
        result['tiny_aux_only_signal'] = result['aux_only_signal'] and metric['reward_std'] < .01
        # 正确与错误候选间，是否出现总奖励反向排序。
        result['wrong_outranks_correct'] = any(
            a['C_raw'] == 0 and b['C_raw'] == 1 and a['total_reward'] > b['total_reward']
            for a in items for b in items)
        step_rows.append(result)
    for name in names:
        alias = ALIASES[name]
        values = np.array([r[alias+'_raw'] for r in response_rows])
        weighted = values*weights[name]
        stats = dict(run=run_id, component=alias, logged_name=name, weight=weights[name],
                     raw_mean=mean(values), raw_min=float(min(values)), raw_max=float(max(values)),
                     raw_global_std=float(np.std(values, ddof=1)), contribution_mean=mean(weighted),
                     nonzero_response_fraction=mean(np.abs(values) > 1e-8),
                     zero_response_fraction=mean(np.abs(values) <= 1e-8),
                     saturated_abs_one_fraction=mean(np.abs(values) >= 1-1e-8),
                     varying_group_fraction=mean([r[alias+'_varies'] for r in step_rows]),
                     mean_group_raw_std=mean([r[alias+'_raw_std'] for r in step_rows]),
                     mean_advantage_change_if_removed=mean([r[alias+'_advantage_change_if_removed'] for r in step_rows]),
                     mean_on_C_wrong=mean([r[alias+'_raw'] for r in response_rows if r['C_raw'] == 0]),
                     mean_on_C_correct=mean([r[alias+'_raw'] for r in response_rows if r['C_raw'] == 1]))
        penalized = [r for r in response_rows if r[alias+'_contribution'] < -1e-8]
        stats.update(negative_contribution_count=len(penalized),
                     negative_and_direct_masked_count=sum(not r['direct_policy_loss_active'] for r in penalized))
        component_stats.append(stats)
    summary = dict(id=run_id, dirname=info['dirname'], steps=len(step_rows), responses=len(response_rows),
                   excluded_nontrain=dict(skipped), weights=weights, sources=hashes,
                   max_advantage_reconstruction_error=float(advantage_error),
                   component_stats=component_stats, counts={}, diagnostics={})
    for key in ['C_tied', 'all_C_wrong', 'all_C_correct', 'total_reward_zero_std',
                'repetition_only_signal', 'aux_only_signal', 'tiny_aux_only_signal', 'wrong_outranks_correct']:
        summary['counts'][key] = sum(bool(r[key]) for r in step_rows)
    summary['counts']['all_direct_loss_masked'] = sum(r['direct_loss_active_count'] == 0 for r in step_rows)
    summary['counts']['truncated_responses'] = sum(r['is_truncated'] for r in response_rows)
    for key in ['math_parsed', 'image_parsed', 'facts_parsed', 'math_correct', 'image_correct']:
        values = [r[key] for r in diagnostics if key in r and r[key] is not None]
        if values:
            summary['diagnostics'][key] = dict(count=len(values), fraction=mean(values))
    if 'process_raw' in response_rows[0]:
        summary['diagnostics'].update(
            process_all_unknown_count=sum(r['process_status'] == 'unknown' for r in response_rows),
            process_zero_count=sum(r['process_raw'] == 0 for r in response_rows),
            process_full_count=sum(r['process_raw'] == 1 for r in response_rows),
            critical_error_count=sum(r['detected_critical_error'] == 1 for r in response_rows),
            wrong_C_high_process_count=sum(r['C_raw'] == 0 and r['process_raw'] >= .75 for r in response_rows),
            unknown_relation_total=sum(r['unknown_relations'] for r in response_rows))
    if 'inner_raw' in response_rows[0]:
        summary['diagnostics']['math_correct_image_incorrect_count'] = sum(
            r.get('math_correct') is True and r.get('image_correct') is False for r in response_rows)
        summary['diagnostics']['image_protocol_status'] = dict(Counter(
            r['image_protocol_status'] for r in response_rows))
    if 'visual_raw' in response_rows[0]:
        summary['diagnostics']['wrong_C_full_visual_count'] = sum(
            r['C_raw'] == 0 and r['visual_raw'] == 1 for r in response_rows)
    for key in ['p_word', 'p_char', 'p_token']:
        values = [r[key] for r in diagnostics if key in r]
        if values:
            summary['diagnostics'][key] = dict(mean=mean(values), positive_count=sum(v > 0 for v in values))
    summary['examples'] = cases
    save_csv(target/'per_step.csv', step_rows)
    save_csv(target/'per_response.csv', response_rows)
    (target/'examples.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2))
    return summary, step_rows, response_rows, component_stats


def write_report(summaries, components):
    """生成审计结论与精确日志导航；不把规则命中率冒称数学判题准确率。"""
    lines = ['# GRPO奖励逐步日志与健康性审计', '', '日期：2026-11-17。只读历史Train日志；没有重新训练、生成、修改奖励或读取Test题。', '',
             '覆盖10轮正式训练、4076个优化步、16304条Train回答。每步一组4条；validation/eval回答排除。', '',
             '## 结论边界', '',
             '奖励链路数值核对通过，不等于奖励语义已获独立认证。所有分项有限、在规定范围内；逐回答加权和、严格末行答案、逐步均值/样本标准差、截断比例均与历史日志核对。过程证据切片能回到真实原文。',
             '**已发现实际语义误罚：P2至少3条回答触发了错误的关键错误标签，另有1条远距离显式纠错未获撤回。不能把当前过程奖励称为已经健康，也不能把E的触发率称为真实错误率。证据和原因见下节。没有修改历史评分或权重。**',
             '没有发现错误候选的总奖励高于同组正确候选。但同组全对/全错时，辅助分会独立决定相对更新；组内标准化使小权重不等于小更新。额外标签和规则由AI助手整理，非独立专家金标。', '',
             '## 查出的具体问题：原始证据', '',
             '以下是本轮按原文、冻结题目规格及已知规则的AI复核；1039与482两题也重新查看原图确认条件，不是新的人类专家金标。统计程序导出的分数仍严格保留历史值，不回填纠正值。', '',
             '| P2优化步/原日志行 | 实际原文与评分 | 问题 |', '|---|---|---|',
             '| 8 / 30、31 | 初始y=14；新条件x=-8后y=-49。S=.5，E=1 | 评分器把后阶段y仍与“初始y=14”比较。两条完整推导正确，变量缺少阶段作用域，属于明确误罚。 |',
             '| 29 / 115 | 4x=9y=30，随后x=15/2、y=10/3。S=.75，E=1 | 合法取等解，却将4x=30与模板右端9y直接作无条件恒等比较；未使用联立约束，误判关键错误。外层答案另有映射错误，与这个数学误罚分开。 |',
             '| 55 / 217 | 先算容量20，自述made a mistake，后重列方程得60。S=1，E=1 | 更正说明离最终正确式较远，现有200字符窗口/撤回词规则没有将错误撤回。作为纠错识别疑点单列。 |', '',
             'P2共15/256条回答被E触发；至少3条明确误罚，即已发现的误罚占触发回答的下界为20%，不是对全部分布误罚率的估计。第8步第32行也被E触发，但其后续实际算错，不能把该题所有惩罚一概说成误罚。P1同样记录E诊断，但其权重为0；E不是P1的负向训练信号。', '',
             '[原文完整日志](../results/visualmath/grpo/m3cot_process_p2_20261105/rollouts.jsonl)；[冻结逐题规格](../results/visualmath/grpo/m3cot_process_p2_20261105/train.jsonl)；实现的实体匹配/比较见src/visualmath/rewards/span_process.py。', '',
             'E2的1000条适用图内选项回答中，794条IMAGE_CHOICE是选项列表/句子等非单字母，97条缺失或重复，只有34条正确单字母。因此图内选项通过率3.4%混入大量协议失败，不代表视觉识别准确率3.4%；数学结果已正确却图内选项未通过有365条。E1同类非单字母791条、字段缺失/重复96条，正确单字母33条。', '',
             '## 怎样查看每一步', '',
             '每组per_step.csv一行一个优化步，包含各奖励raw_mean/raw_std/weight/contribution_mean/raw_4，以及总奖励、四条Advantage、Loss、KL和Mask信息。per_response.csv一行一条真实回答，包含原日志行号、每项原始分/权重/贡献、实际Advantage及诊断。',
             '原始rollouts.jsonl在更新前记step=0，metrics.jsonl更新后记step=1。本次CSV统一为step=1，同时保留rollout_step_before_update；没有错位比较。每条回答全文仍在原日志，examples.json只复制少量代表案例。', '',
             'repetition_raw和error_raw是负数；其他正向项是0—1。error_raw=-E。未启用的分项留空，不补成0；P1的error确有记录但权重为0。', '',
             '| 实验 | 步数 | 每步分项 | 每条回答 | 原始日志 |', '|---|---:|---|---|---|']
    for s in summaries:
        rid=s['id']; base=f'../results/visualmath/grpo/reward_audit_20261117/{rid}'
        raw=f'../results/visualmath/grpo/{s["dirname"]}'
        lines.append(f'| {rid} | {s["steps"]} | [CSV]({base}/per_step.csv) | [CSV]({base}/per_response.csv) | [metrics]({raw}/metrics.jsonl) / [rollouts]({raw}/rollouts.jsonl) |')
    lines += ['', '## 各项真实平均值与组内区分度', '',
              '原始均值按全部Train回答等权统计；“加权贡献”才是加入总奖励的数值。“有组内差异”按加权分是否变化计算，P1禁用E因此为0。跨实验题池、Prompt不同，不作能力横比。', '',
              '| 实验 | 分项 | 权重 | 原始均值 | 原始最小/最大 | 平均加权贡献 | 有组内差异 |',
              '|---|---|---:|---:|---|---:|---:|']
    for c in components:
        lines.append(f'| {c["run"]} | {c["component"]} | {c["weight"]:g} | {c["raw_mean"]:.6f} | {c["raw_min"]:.4f}/{c["raw_max"]:.4f} | {c["contribution_mean"]:+.6f} | {pct(c["varying_group_fraction"])} |')
    lines += ['', '## 标准化与截断Mask风险', '',
              '“仅重复分驱动”表示该组只有重复项的加权分发生变化，正确性及其他辅助项都不变。反事实只删除一个奖励项、在同一批固定回答上重算优势；它不能预测重训结果。“小分差辅助组”定义为C相同、总奖励std非零但小于0.01。', '',
              '| 实验 | 总分零方差组 | C全相同组 | 仅重复分驱动组 | 小分差辅助组 | 整组直接Loss均被Mask |',
              '|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        c=s['counts']; n=s['steps']
        lines.append(f'| {s["id"]} | {pct(c["total_reward_zero_std"]/n)} | {pct(c["C_tied"]/n)} | {pct(c["repetition_only_signal"]/n)} | {pct(c["tiny_aux_only_signal"]/n)} | {c["all_direct_loss_masked"]}/{n} |')
    lines += ['', '负向奖励不一定能直接更新被罚轨迹：overlong_filter=True时，截断回答的直接Policy/KL Loss被屏蔽，但它的奖励仍参与组内均值与Advantage，可能影响其他回答。N2为False。', '',
              '| 实验 | 分项 | 实际负贡献回答数 | 其中直接Loss被Mask |', '|---|---|---:|---:|']
    for c in components:
        if c['component'] in ['repetition','error']:
            lines.append(f'| {c["run"]} | {c["component"]} | {c["negative_contribution_count"]} | {c["negative_and_direct_masked_count"]} |')
    lines += ['', '## 辅助字段与过程提取诊断', '',
              'image_parsed只表示IMAGE_CHOICE字段被提取，不代表它是合法单字母。math_correct_image_incorrect可以来自选项映射错误或格式错误，不能统称识图错误。过程unknown既可能是未覆盖的正确路线，也可能是错误或格式问题；E=0不是“证明没有错误”。', '']
    for s in summaries:
        if s['diagnostics']:
            lines.extend([f'### {s["id"]}', '```json', json.dumps(s['diagnostics'], ensure_ascii=False, indent=2), '```', ''])
    lines += ['## 逐步数值示例', '', '以下从真实训练步读取，不是虚构数值。完整四条分项和Advantage见CSV。', '']
    for rid in ['R1','E2','P2']:
        path=OUT/rid/'per_step.csv'
        with path.open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        first=rows[19] if rid == 'R1' else rows[0]
        selected={k:v for k,v in first.items() if k in ['step','sample_id','reward_mean','reward_std','advantages_4'] or k.endswith('_raw_mean') or k.endswith('_contribution_mean')}
        lines.extend([f'### {rid}第{first["step"]}步', '```json', json.dumps(selected, ensure_ascii=False, indent=2), '```', ''])
    lines += ['## 主要健康性判断', '',
              '1. 正确性项可靠但稀疏：全对/全错组无法从C区分候选；格式与外层映射仍会造成0分。',
              '2. word4/完整循环数值正常，但对正常的公式、选项复述也可能给小惩罚；标准化会放大这种排序信号。不能仅因总分零方差减少就说训练更有效。',
              '3. 内层/视觉项提供部分分，但字段协议带来格式负担；视觉事实答对不等于完整解题正确，亦不能证明真正依赖图片。',
              '4. 过程S要求原文与有限规则，透明但覆盖偏置明显；未识别路线得不到辅助分。E不仅触发少，而且已查出实际误罚，当前版本不宜直接扩大使用。',
              '5. 若继续研究，先为变量增加阶段/对象作用域、用联立约束核验而非固定右端匹配、改进显式纠错识别；用本次真实正反例与独立复核验收后再决定是否训练。辅助字段协议也应先小样本验收。只读审计不改历史实现、不以本轮发现回算旧成绩。', '',
              '## 文件与复现', '',
              '[全部逐步表](../results/visualmath/grpo/reward_audit_20261117/all_steps.csv)；[全部逐回答表](../results/visualmath/grpo/reward_audit_20261117/all_responses.csv)；[奖励分项统计](../results/visualmath/grpo/reward_audit_20261117/component_summary.csv)；[结构化汇总及输入SHA256](../results/visualmath/grpo/reward_audit_20261117/summary.json)。', '',
              '`envs/vlm-rl/bin/python scripts/visualmath/audit_grpo_rewards.py`。仅CPU统计，不加载模型，不安装软件、不改环境。']
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    """导出新审计产物，最后复核所有历史输入哈希未变。"""
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, all_steps, all_responses, components = [], [], [], []
    for info in json.loads(INDEX.read_text())['runs']:
        summary, steps, responses, stats = inspect_run(info)
        summaries.append(summary); all_steps.extend(steps)
        all_responses.extend(responses); components.extend(stats)
        print(summary['id'], 'PASS', summary['steps'], summary['counts'], flush=True)
    assert len(all_steps) == 4076 and len(all_responses) == 16304
    assert not any(s['counts']['wrong_outranks_correct'] for s in summaries)
    save_csv(OUT/'all_steps.csv', all_steps)
    save_csv(OUT/'all_responses.csv', all_responses)
    save_csv(OUT/'component_summary.csv', components)
    (OUT/'summary.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
    # 本轮已逐图/原文审核的案例：保留原历史分数，不把审核结论回写奖励。
    process_run=ROOT/'results/visualmath/grpo/m3cot_process_p2_20261105'
    original=dict(read_rows(process_run/'rollouts.jsonl'))
    reviewed=[]
    for line, sample, reason in [
        (30,'mathematics-1039','明确误罚：初始y与新条件下y缺少阶段作用域'),
        (31,'mathematics-1039','明确误罚：初始y与新条件下y缺少阶段作用域'),
        (115,'mathematics-482','明确误罚：合法联立解被当作固定右端的无条件恒等式'),
        (217,'mathematics-128','纠错识别疑点：明确更正与后续正确式距离超过撤回窗口'),
    ]:
        row=original[line]
        assert row['sample_id']=='m3cot:'+sample and row['process_diagnostics']['E']==1
        reviewed.append(dict(rollout_line=line,step=row['step']+1,sample_id=row['sample_id'],
                             assessment=reason,reviewer='assistant',human_reviewed=False,
                             output=row['output'],historical_process_diagnostics=row['process_diagnostics']))
    (OUT/'reviewed_findings.json').write_text(json.dumps(reviewed,ensure_ascii=False,indent=2))
    write_report(summaries, components)
    for s in summaries:
        for path, expected in s['sources'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
    print('ALL_PASS', REPORT, flush=True)


if __name__ == '__main__':
    main()
