#!/usr/bin/env python3
"""给LlamaFactory的新协议Val32逐题预测补充外层、内层和读图指标；不读取Test。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.visualmath.eval.baseline import CHOICE, extract_final_answer
from src.visualmath.rewards.structured import assess


def score(directory, data=None):
    """顺序与LF的非shuffle预测数据对齐，并核对每条label的外层答案。"""
    data = data or ROOT/'datasets/manifests/visualmath/reward_v3/expanded'
    rows = [json.loads(l) for l in (data/'validation.jsonl').read_text().splitlines()]
    lf = [json.loads(l) for l in (data/'validation_lf.jsonl').read_text().splitlines()]
    predictions = [json.loads(l) for l in (directory/'generated_predictions.jsonl').read_text().splitlines()]
    if len(rows) != 32 or len(predictions) != len(rows) or [x['id'] for x in lf] != [x['sample_id'] for x in rows]:
        raise ValueError('预测数或来源顺序异常')
    results = []
    for row, prediction in zip(rows, predictions):
        label = json.loads(row['reward_labels'])
        if extract_final_answer(prediction['label']) != row['solution']:
            raise ValueError('参考标签与数据顺序不一致')
        # 解码后允许空白差异，但不得丢失题目/读图问题正文。
        decoded = ''.join(prediction['prompt'].split())
        for fact in label['visual_facts']:
            if ''.join(fact['query'].split()) not in decoded:
                raise ValueError('预测Prompt缺少共同读图问题')
        output = prediction['predict']
        parsed = extract_final_answer(output)
        match = CHOICE.fullmatch(parsed) if parsed is not None else None
        choice = match.group(1).upper() if match else None
        results.append(dict(sample_id=row['sample_id'],topic=row['topic'],gold=row['solution'],
            predicted_choice=choice,outer_correct=choice==row['solution'],output=output,**assess(output,label)))
    summary = dict(n=len(results),correct=sum(r['outer_correct'] for r in results),
        accuracy=sum(r['outer_correct'] for r in results)/len(results),
        outer_parse_rate=sum(r['predicted_choice'] is not None for r in results)/len(results),
        inner_reward_mean=sum(r['inner_reward'] for r in results)/len(results),
        visual_reward_mean=sum(r['visual_reward'] for r in results)/len(results),
        math_parse_rate=sum(r['math_parsed'] for r in results)/len(results),
        facts_parse_rate=sum(r['facts_parsed'] for r in results)/len(results),
        protocol='reward-v3 guided-reading common prompt p2; greedy4096; Val32 only',
        note='LF预测无EOS/finish_reason，不从缺格式或文本长度臆断截断；不是Test分数')
    (directory/'scored_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    (directory/'reward_validation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--data-dir',type=Path,help='优先使用该run固定的eval_dataset快照')
    args=parser.parse_args()
    score(args.directory.resolve(),args.data_dir)
