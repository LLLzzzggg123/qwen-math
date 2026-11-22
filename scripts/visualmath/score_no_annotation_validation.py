#!/usr/bin/env python3
"""原v2协议112Val判分：复用原严格答案解析，不读取额外内层标签或Test。"""
import argparse
import fcntl
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.visualmath.eval.baseline import CHOICE, extract_final_answer
from src.visualmath.rewards.loop_detection import loop_metrics

NAMES = dict(sft_b='m3cot_noann_sft_b_val112_20261104',
    n1='m3cot_noann_n1_full_20261104', n2='m3cot_noann_n2_full_20261104')


def final_choice(text):
    """沿用原FINAL_ANSWER末行规则及选项字母解析，不从推理猜外层答案。"""
    answer = extract_final_answer(text)
    match = CHOICE.fullmatch(answer) if answer else None
    return match.group(1).upper() if match else None


def score(directory, inputs):
    """按LF非shuffle预测顺序对齐112Val，并核对参考答案和Prompt题目文本。"""
    manifest = json.loads((inputs/'manifest.json').read_text())
    source = inputs/'noann_validation.json'
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['validation_sha256']:
        raise ValueError('固定验证集被改变')
    rows = json.loads(source.read_text())
    predictions = [json.loads(l) for l in (directory/'generated_predictions.jsonl').read_text().splitlines()]
    if len(rows) != 112 or len(predictions) != 112:
        raise ValueError('112Val预测数不符；不能静默过滤失败题')
    scored = []
    for row, prediction in zip(rows, predictions):
        if final_choice(prediction['label']) != row['answer']:
            raise ValueError('LF参考标签与原始Val顺序不一致')
        if ''.join(row['question'].split()) not in ''.join(prediction['prompt'].split()):
            raise ValueError('解码Prompt与原题不一致')
        text = prediction['predict']
        choice = final_choice(text)
        # LF原生预测未保存真实Token IDs；只报告文本指标，不能把[]冒充真实Token。
        metrics = loop_metrics(text, [])
        scored.append(dict(sample_id=row['id'], topic=row['topic'], gold=row['answer'],
            predicted_choice=choice, correct=choice == row['answer'], parsed=choice is not None,
            output=text, output_characters=len(text), p_word=metrics['p_word'], p_char=metrics['p_char']))
    groups = {}
    for topic in sorted({x['topic'] for x in scored}):
        group = [x for x in scored if x['topic'] == topic]
        groups[topic] = dict(n=len(group), correct=sum(x['correct'] for x in group),
                            accuracy=statistics.mean(x['correct'] for x in group))
    summary = dict(n=112, correct=sum(x['correct'] for x in scored),
        accuracy=statistics.mean(x['correct'] for x in scored), parse_rate=statistics.mean(x['parsed'] for x in scored),
        by_topic=groups, word4_mean=statistics.mean(x['p_word'] for x in scored),
        severe_word4_count=sum(x['p_word'] >= .5 for x in scored),
        char_loop_count=sum(x['p_char'] > 0 for x in scored),
        mean_output_characters=statistics.mean(x['output_characters'] for x in scored),
        token_loop_rate=None, truncation_rate=None,
        protocol='original v2 full context/image; greedy4096; batch4; qwen3_vl_nothink; all112Val',
        validation_sha256=manifest['validation_sha256'], no_test_read=True,
        note='LF无真实Token/EOS，不能从重分词或缺格式臆断截断；不是32题新协议结果')
    (directory/'scored_predictions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in scored))
    (directory/'validation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def aggregate():
    """三份同协议结果齐全才汇总；并发worker用文件锁避免相互覆盖。"""
    base = ROOT/'results/visualmath/grpo/eval'
    lock = ROOT/'results/visualmath/grpo/launches/noann_results.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not all((base/name/'validation_summary.json').exists() for name in NAMES.values()):
            return
        summaries = {key:json.loads((base/name/'validation_summary.json').read_text()) for key,name in NAMES.items()}
        if len({s['validation_sha256'] for s in summaries.values()}) != 1:
            raise ValueError('共同评测数据哈希不一致')
        predictions = {key:[json.loads(l) for l in (base/name/'scored_predictions.jsonl').read_text().splitlines()]
                       for key,name in NAMES.items()}
        ids = [[x['sample_id'] for x in rows] for rows in predictions.values()]
        if not all(order == ids[0] for order in ids):
            raise ValueError('共同评测ID顺序不同')
        flipped = []
        for a,b,c in zip(predictions['sft_b'], predictions['n1'], predictions['n2']):
            if len({a['correct'], b['correct'], c['correct']}) > 1:
                flipped.append(dict(sample_id=a['sample_id'],sft_b=a['correct'],n1=b['correct'],n2=c['correct']))
        (base/'noann_full_comparison_20261104.json').write_text(json.dumps(dict(summaries=summaries,flips=flipped),ensure_ascii=False,indent=2)+'\n')
        text = '# 无新增标注全量GRPO：112Val结果\n\n三组相同原v2 Prompt、贪婪4096、batch4；两组训练各812题1epoch。\n\n'
        text += '| 模型 | 正确数 | 准确率 | 解析率 | 严重word4重复数 | 字符循环数 |\n| --- | --- | --- | --- | --- | --- |\n'
        for key,label in [('sft_b','共同SFT B起点'),('n1','N1 截断过滤开启'),('n2','N2 截断过滤关闭')]:
            s = summaries[key]
            text += f'| {label} | {s["correct"]}/112 | {s["accuracy"]:.2%} | {s["parse_rate"]:.2%} | {s["severe_word4_count"]} | {s["char_loop_count"]} |\n'
        text += '\nN1/N2唯一算法差异为截断Mask。此轮单seed结果不代表稳定提升；旧重复惩罚为历史参考。\n'
        text += 'LF缺真实Token/EOS，评测截断率未知；训练截断与实际Mask见对应run日志。\n\n逐题输出及配对翻转：`results/visualmath/grpo/eval/noann_full_comparison_20261104.json`。本轮未读取Test。\n'
        report = ROOT/'reports/grpo_no_annotation_full_results.md'
        temporary = report.with_suffix('.md.tmp')
        temporary.write_text(text)
        temporary.replace(report)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--inputs',type=Path,required=True)
    args=parser.parse_args()
    score(args.directory,args.inputs)
    aggregate()
