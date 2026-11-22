#!/usr/bin/env python3
"""验证循环检测和官方奖励分发；只审核已有Train轨迹，不读Test或新增逐题金标。"""
import hashlib
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from src.visualmath.rewards.loop_detection import loop_metrics, DETECTOR_CONFIG


def main(out):
    """反例/边界验收后，在历史Train3248条轨迹统计新增命中并保存复核样例。"""
    import torch
    from swift.rl_core.data import GRPOSample
    from swift.rl_core.grpo_algorithm import score_completions
    from src.visualmath.rewards.loop_plugin import VisualMathLoopPenalty
    from src.visualmath.rewards.ms_swift_plugin import VisualMathChoiceReward
    from src.visualmath.rewards.repetition import repetition_fraction
    out.mkdir(exist_ok=False)
    examples = [('normal_math','Let x = 7. Then 7 * 8 = 56. FINAL_ANSWER: A', list(range(50)), False),
        ('necessary_restatement','AB=5; BC=12; AC=13. Therefore AB+BC+AC=30.',list(range(40)),False),
        ('short_decimal','0.'+'0'*30+'1',list(range(35)),False),
        ('legitimate_100_digit_integer','1'+'0'*99,[1]+[2]*99,False),
        ('zeros','Answer: '+'0'*1000,list(range(100)),True),
        ('char_period','prefix '+('abcd'*80),list(range(100)),True),
        ('token_period','distinct readable surface', [91,92,93,94]*80,True),
        ('whitespace',' '*400,list(range(400)),False)]
    synthetic=[]
    for name,text,ids,has_loop in examples:
        m=loop_metrics(text,ids)
        assert (max(m['p_char'],m['p_token'])>0)==has_loop,(name,m)
        assert 0<=m['p_loop']<=1 and abs(m['p_word']-repetition_fraction(text,4))<1e-12
        synthetic.append(dict(case=name,**m))
    # 用官方score_completions验证response_token_ids确实到达插件，不是自行重分词。
    samples=[GRPOSample(messages=[dict(role='assistant',content='0'*1000+'\nFINAL_ANSWER: A')],
                        response_token_ids=[list(range(80))],extra={'solution':'A'}),
             GRPOSample(messages=[dict(role='assistant',content='A concise valid result.\nFINAL_ANSWER: A')],
                        response_token_ids=[list(range(80))],extra={'solution':'A'})]
    matrix=score_completions(samples,[VisualMathChoiceReward(),VisualMathLoopPenalty()],[None,None],
        use_gym_env=False,device=torch.device('cpu'))
    assert matrix.shape==(2,2) and matrix[:,0].tolist()==[1.,1.]
    assert matrix[0,1]<-.9 and matrix[1,1]==0,matrix
    records=[]
    source=ROOT/'results/visualmath/grpo/m3cot_b_grpo_repetition_v1/rollouts.jsonl'
    for line_number,line in enumerate(source.open(),1):
        row=json.loads(line)
        if row.get('source_split')!='train': continue
        m=loop_metrics(row['output'],row['token_ids'])
        assert abs(m['p_word']-repetition_fraction(row['output'],4))<1e-12
        assert 0<=m['p_loop']<=1
        records.append(dict(source_line=line_number,sample_id=row['sample_id'],step=row['step'],
            truncated=row['is_truncated'],generated_tokens=row['generated_tokens'],**m))
    assert len(records)==3248,len(records)
    (out/'train_diagnostics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in records))
    novel=[x for x in records if x['p_loop']>x['p_word']+0.05]
    clean=[x for x in records if x['p_char']==x['p_token']==0]
    review=random.Random(42).sample(clean,min(8,len(clean)))+sorted(novel,key=lambda x:x['p_loop']-x['p_word'],reverse=True)[:12]
    indexes={x['source_line']:x for x in review}
    with (out/'review_train_examples.jsonl').open('w')as f:
        for number,line in enumerate(source.open(),1):
            if number in indexes:
                row=json.loads(line)
                f.write(json.dumps(dict(**indexes[number],output=row['output']),ensure_ascii=False)+'\n')
    summary=dict(status='passed',detector=DETECTOR_CONFIG,synthetic_cases=synthetic,
        official_reward_matrix=matrix.tolist(),train_trajectories=len(records),
        char_detected=sum(x['p_char']>0 for x in records),token_detected=sum(x['p_token']>0 for x in records),
        increased_over_word4_by_005=len(novel),review_examples=len(review),
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        no_test_read=True,note='命中不等于正确诊断，复核样例不是新监督标签')
    (out/'checks.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/visualmath/grpo/no_annotation_checks_frozen_20261104')
    main(parser.parse_args().output_dir)
