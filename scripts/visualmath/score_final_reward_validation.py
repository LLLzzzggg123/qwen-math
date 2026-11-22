#!/usr/bin/env python3
"""p3的64Val逐题判分：外层选项、数学结果、视觉事实与格式分别报告。"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.visualmath.rewards.typed_structured import assess
from src.visualmath.eval.baseline import CHOICE, extract_final_answer


def choice_reward(text, gold):
    """与训练choice_reward相同的严格外层规则；CPU离线评分无需导入swift。"""
    answer=extract_final_answer(text)
    match=CHOICE.fullmatch(answer) if answer is not None else None
    return float(match is not None and match.group(1).upper()==gold.upper())


def verify_prompt(decoded, row):
    """将一段真实Qwen图像Token恢复成占位符，再核对完整user及assistant边界。

    处理器会将<image>展开成vision_start/image_pad/vision_end，不能直接比较
    原始占位符字符串。只规范化图像表示与空白，不删除问题、选项或事实槽。
    """
    pattern=r'<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>'
    normalized,count=re.subn(pattern,'<image>',decoded)
    expected='<|im_start|>user\n'+row['messages'][0]['content']+'<|im_end|>\n<|im_start|>assistant\n'
    if count!=len(row['images']) or not ''.join(normalized.split()).endswith(''.join(expected.split())):
        raise ValueError('解码prompt未保留完整问题、事实问题或正确图像数量')


def score(directory, data):
    """逐题核对顺序和完整prompt，不能悄悄丢掉解析失败样本。"""
    rows=[json.loads(l) for l in (data/'validation.jsonl').read_text().splitlines()]
    predictions=[json.loads(l) for l in (directory/'generated_predictions.jsonl').read_text().splitlines()]
    expected=json.loads((data/'manifest.json').read_text())['counts']['validation']
    if len(rows)!=len(predictions) or len(rows)!=expected:
        raise ValueError('预测数不符合冻结验证集')
    results=[]
    for row,pred in zip(rows,predictions):
        if choice_reward(pred['label'],row['solution'])!=1:
            raise ValueError('LF参考标签与题目顺序不同')
        verify_prompt(pred['prompt'],row)
        output=pred['predict']; parsed=extract_final_answer(output)
        match=CHOICE.fullmatch(parsed) if parsed else None
        label=json.loads(row['reward_labels'])
        result=dict(sample_id=row['sample_id'],topic=row['topic'],gold=row['solution'],
            correct=bool(choice_reward(output,row['solution'])),parsed=match is not None,output=output,
            **assess(output,label))
        result['fact_source']={f['key']:f['source'] for f in label['visual_facts']}
        result['fact_kind']={f['key']:f['perception_kind'] for f in label['visual_facts']}
        results.append(result)
    eligible=[r for r in results if r['eligible_image_facts']]
    fact_groups={}
    for r in results:
        for key,ok in r['fact_correct'].items():
            group=r['fact_source'][key]+':'+r['fact_kind'][key]
            fact_groups.setdefault(group,[]).append(int(ok))
    summary=dict(n=len(results),correct=sum(r['correct'] for r in results),
        accuracy=statistics.mean(r['correct'] for r in results),parse_rate=statistics.mean(r['parsed'] for r in results),
        inner_reward_mean=statistics.mean(r['inner_reward'] for r in results),
        math_accuracy=statistics.mean(r['math_correct'] for r in results),
        visual_reward_mean=statistics.mean(r['visual_reward'] for r in eligible) if eligible else None,
        visual_question_n=len(eligible),facts_parse_rate=statistics.mean(r['facts_parsed'] for r in results),
        by_fact_group={k:dict(n=len(v),accuracy=statistics.mean(v)) for k,v in fact_groups.items()},
        math_type_counts={k:sum(r['math_answer_type']==k for r in results) for k in {r['math_answer_type'] for r in results}},
        protocol='p3 four-field guided64; original task112 is a separate protocol',
        truncation_rate=None,note='LF默认预测未提供真实Token/EOS，截断率未知；AI标签未人工认证')
    (directory/'scored_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    (directory/'reward_validation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--data-dir',type=Path,required=True)
    a=p.parse_args();score(a.directory,a.data_dir)
