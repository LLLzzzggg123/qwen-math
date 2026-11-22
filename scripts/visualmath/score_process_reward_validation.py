#!/usr/bin/env python3
"""从原v2同一次112Val推理中取32题评过程，不再运行另一套提示词。"""
import json
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'datasets/manifests/visualmath/process_reward_v2_20261105'
sys.path.insert(0,str(ROOT))
from src.visualmath.rewards.span_process import assess


def summarize(records):
    """S/E是有限规则诊断，和严格最终选项正确率分别统计。"""
    return dict(n=len(records),correct=sum(r['correct'] for r in records),
        accuracy=statistics.mean(r['correct'] for r in records),
        mean_S=statistics.mean(r['process']['S'] for r in records),
        flagged_E=sum(r['process']['E'] for r in records),
        nonzero_S=sum(r['process']['S']>0 for r in records),
        unknown_only=sum(r['process']['status']=='unknown' for r in records),
        mean_unknown_relations=statistics.mean(r['process']['unknown_relations'] for r in records))


def main():
    """检查112结果ID和32个原始Val规格，复用同协议SFT B结果作配对比较。"""
    directory=Path(sys.argv[1])
    specs={r['sample_id']:r for r in map(json.loads,(DATA/'specifications.jsonl').read_text().splitlines()) if r['split']=='validation'}
    baseline=ROOT/'results/visualmath/grpo/eval/m3cot_noann_sft_b_val112_20261104'
    collections={}
    for name,path in [('sft_b',baseline),('trained',directory)]:
        source=list(map(json.loads,(path/'scored_predictions.jsonl').read_text().splitlines()))
        assert len(source)==112 and len({r['sample_id'] for r in source})==112
        by_id={r['sample_id']:r for r in source}
        collection=[]
        for sid,spec in specs.items():
            row=by_id[sid]
            assert row['gold']==spec['outer_gold']
            collection.append(dict(sample_id=sid,correct=row['correct'],parsed=row['parsed'],
                output=row['output'],process=assess(row['output'],spec)))
        collections[name]=collection
    assert len(specs)==32
    for name,records in collections.items():
        (directory/f'process32_{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    a=collections['sft_b'];b=collections['trained']
    summary=dict(protocol='original v2; same112 run subset; LF greedy4096/b4; frozen finite process rules',
        no_test_read=True,validation_is_development=True,human_reviewed=False,
        results={n:summarize(rs) for n,rs in collections.items()},
        paired=dict(fixed=sum(not x['correct'] and y['correct'] for x,y in zip(a,b)),
            regressed=sum(x['correct'] and not y['correct'] for x,y in zip(a,b))),
        limitations='unknown/E0 do not certify whole proof; diagnostic Val participated in rule development')
    (directory/'process32_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
