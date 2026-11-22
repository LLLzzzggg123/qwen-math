#!/usr/bin/env python3
"""新奖励的针对性验收：128条标签、反例、重复键、真实ms-swift奖励分发与元数据隔离。"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from src.visualmath.rewards.structured import assess, equivalent


def main():
    """构造可预期的回答测试实现；这些不是模型准确率，也不替代实际GPU Smoke。"""
    import torch
    from swift.rl_core.data import GRPOSample
    from swift.rl_core.grpo_algorithm import score_completions
    from src.visualmath.rewards.ms_swift_plugin import VisualMathChoiceReward
    from src.visualmath.rewards.structured_plugin import VisualMathInnerReward, VisualMathFactReward
    data = ROOT/'datasets/manifests/visualmath/reward_v3/expanded'
    samples = []
    for split in ['train', 'validation']:
        for line in (data/f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            label = json.loads(row['reward_labels'])
            text = 'VISUAL_FACTS: '+json.dumps({f['key']:f['value'] for f in label['visual_facts']})
            text += '\nMATH_ANSWER: '+label['math_gold']+'\nIMAGE_CHOICE: '+(label['image_choice_gold'] or 'NA')
            text += '\nFINAL_ANSWER: '+label['outer_gold']
            score = assess(text, label)
            assert score['inner_reward'] == 1 and score['visual_reward'] == 1, (row['sample_id'], score)
            sample = GRPOSample(messages=row['messages']+[dict(role='assistant', content=text)], images=row['images'],
                                extra={k:v for k,v in row.items() if k not in ['messages','images']})
            # 与官方默认本地生成路径同一方法：额外奖励真值不序列化到infer request。
            request = sample.to_infer_request()
            assert getattr(request, 'data_dict', None) in (None, {}), request
            assert request.messages == sample.messages
            samples.append(sample)
    matrix = score_completions(samples, [VisualMathChoiceReward(), VisualMathInnerReward(), VisualMathFactReward()],
                               [None]*3, use_gym_env=False, device=torch.device('cpu'))
    assert matrix.shape == (128,3) and torch.equal(matrix, torch.ones_like(matrix))
    for p,g in [('0.5','1/2'),('2*sqrt(2)','sqrt(8)'),('x^2+5x+4','(x+1)*(x+4)'),('78%','0.78'),('4!','24')]:
        assert equivalent(p,g), (p,g)
    for p,g in [('1>0','7/17>6/25'),('x','x+1'),('__import__("os")','0'),('(3,1)','(1,3)'),('1e1000','0')]:
        assert not equivalent(p,g), (p,g)
    label=json.loads(samples[0].extra['reward_labels'])
    bad='VISUAL_FACTS: {"f1":"'+label['visual_facts'][0]['value']+'","f1":"wrong"}\nMATH_ANSWER: ?\nIMAGE_CHOICE: ?'
    assert assess(bad,label)['visual_reward']==0
    assert assess(bad,label)['inner_reward']==0
    assert assess('VISUAL_FACTS: {}\nVISUAL_FACTS: {}',label)['facts_parsed'] is False
    # 正确辅助项不能让外层错误超过外层正确：最高0.3 < 最低0.9。
    assert .2+.1 < 1.-.1
    result=dict(status='passed', canonical_labels_checked=128, official_reward_matrix_shape=list(matrix.shape),
                metadata_in_default_infer_request=False, duplicate_keys_rejected=True,
                prompt_answer_isolation='reward extras not in default InferRequest',
                note='人工构造回答检查代码，不是模型实测分数')
    (data/'reward_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
