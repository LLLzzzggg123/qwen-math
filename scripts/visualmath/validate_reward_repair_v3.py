#!/usr/bin/env python3
"""固定真实回答与正反例的小样本奖励验收；不生成、不训练、不调用GPU。

运行：envs/vlm-rl/bin/python scripts/visualmath/validate_reward_repair_v3.py
--regression-only只跑开发回归；正式离线验收冻结v3源代码后再对照留出标签。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.visualmath.rewards import span_process as old
from src.visualmath.rewards.typed_structured import assess as old_structured,typed_equal
from src.visualmath.rewards.repaired_v3 import assess_process,assess_structured,equal_value,guarded_loop

DATA=ROOT/'datasets/manifests/visualmath/reward_repair_v3_20261119'
OUT=ROOT/'results/visualmath/grpo/reward_repair_v3_20261119'
RUN=ROOT/'results/visualmath/grpo/m3cot_process_p2_20261105'


def sha(path):
    """冻结源代码、输入和标签，避免事后悄悄改验收标准。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    """保留原始物理行号。"""
    return [(i,json.loads(l)) for i,l in enumerate(path.read_text().splitlines(),1) if l.strip()]


def dump(path,data):
    """保存完整结构化结果。"""
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2))


def csv_file(path,records):
    """CSV包含每条真实回答的前后分数，不只保留改善案例。"""
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in records:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def regression(specs,answers):
    """开发回归覆盖误罚、误奖、数值语义、字段安全和算术正负控制。"""
    result=[]
    def add(name,component,before,after,expected,description):
        result.append(dict(case=name,component=component,old=before,new=after,expected=expected,
                           old_pass=before==expected,new_pass=after==expected,description=description))
    s=specs['m3cot:mathematics-1039']
    controls=[('correct','Substituting gives 3y=42.\nSolving gives y=14.',.5),
              ('negated','Substituting gives 3y=42.\nIt is false that y=14.',.25),
              ('hypothesis','Substituting gives 3y=42.\nIf y=14, continue.',.25),
              ('explicit_alias','Let u denote the initial value of y.\nSubstituting gives 3u=42.\nSolving gives u=14.',.5)]
    for name,text,expected in controls:
        add(name,'S',old.assess(text,s)['S'],assess_process(text,s)['S'],expected,text)
    for line in [30,31,115,217]:
        r=answers[line];new=assess_process(r['output'],specs[r['sample_id']])
        add('real_'+str(line),'E',r['process_diagnostics']['E'],new['E'],0.,'真实开发回答：修复阶段/约束/纠错误罚')
    p=specs['m3cot:mathematics-185']
    for name,text,expected in [
        ('numeric_correct','Therefore 6! = 720.',0.),
        ('numeric_wrong','Therefore 6! = 360.',1.),
        ('probability_correct','Therefore 10*(1/3)^3*(2/3)^2 = 40/243.',0.),
        ('probability_wrong','Therefore 10*(1/3)^3*(2/3)^2 = 80/243.',1.),
        ('negated_wrong','It is incorrect that 6! = 360.',0.),
        ('corrected_calc','Therefore 6! = 360.\nCorrection: 6! = 720.',0.),
        ('unknown_function','Therefore f(0) = 5.',0.),
        ('function_ratio',r'Therefore \frac{f(5)}{f(2)} = \frac{25}{4}.',0.),
        ('rounded_decimal',r'Rounded value is \frac1{\frac{11}{24}}=\boxed{2.18}.',0.),
        ('incorrect_rounding',r'Rounded value is \frac1{\frac{11}{24}}=\boxed{2.50}.',1.),
        ('unsupported_division',r'Therefore 3\div\frac1{12}=36.',0.)]:
        add(name,'E',old.assess(text,p)['E'],assess_process(text,p)['E'],expected,text)
    for name,pred,gold,expected in [
        ('fraction','0.5','1/2',True),('wrong_fraction','2','1/2',False),
        ('mixed_correct','2 1/3','7/3',True),('mixed_wrong','2 1/3','7',False),
        ('ambiguous_latex',r'10\frac{1}{12}','5/6',False)]:
        add(name,'Numeric',typed_equal(pred,gold,'expression')[0],equal_value(pred,gold,'expression')[0],expected,pred+' vs '+gold)
    label=dict(math_gold='1/2',math_answer_type='expression',image_choice_gold='C',
               visual_facts=[dict(key='f1',value='3',value_type='expression',source='image')])
    text='VISUAL_FACTS: {"f1":"3"}\nMATH_ANSWER: 0.5\nIMAGE_CHOICE: C\nFINAL_ANSWER: A'
    for name,t,key,expected in [
        ('canonical',text,'inner_reward',1.),
        ('wrapped_letter',text.replace('IMAGE_CHOICE: C','IMAGE_CHOICE: (C)'),'inner_reward',1.),
        ('wrong_letter',text.replace('IMAGE_CHOICE: C','IMAGE_CHOICE: D'),'inner_reward',.5),
        ('list_not_guess',text.replace('IMAGE_CHOICE: C','IMAGE_CHOICE: A, B, C, D'),'inner_reward',.5),
        ('multiline_json',text.replace('{"f1":"3"}','{\n"f1":"3"\n}'),'visual_reward',1.),
        ('duplicate_json',text.replace('{"f1":"3"}','{"f1":"3","f1":"4"}'),'visual_reward',0.),
        ('missing_fact',text.replace('{"f1":"3"}','{}'),'visual_reward',0.)]:
        add(name,'I/V',old_structured(t,label)[key],assess_structured(t,label)[key],expected,t)
    normal='The value of the variable x is 3. The value of the variable y is 4.'
    ids=list(range(180))  # 明确构造的单元案例，不冒充模型真实Token。
    d=guarded_loop(normal,ids)
    add('normal_restatement','Loop',float(d['p_loop']>0),float(d['p_guarded']>0),0.,normal)
    d=guarded_loop('0'*1000,list(range(1000)))
    add('zero_loop','Loop',float(d['p_loop']>.9),float(d['p_guarded']>.9),1.,'保留真实字符循环分')
    return result


def classification(records,key):
    """unknown金标单独报告；评分器漏检仍计FN，不能靠弃权提高准确率。"""
    valid=[r for r in records if r['gold_error'] is not None]
    tp=sum(r['gold_error'] and bool(r[key]) for r in valid)
    fp=sum(not r['gold_error'] and bool(r[key]) for r in valid)
    fn=sum(r['gold_error'] and not bool(r[key]) for r in valid)
    tn=sum(not r['gold_error'] and not bool(r[key]) for r in valid)
    return dict(n=len(valid),uncertain_excluded=len(records)-len(valid),tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                accuracy=(tp+tn)/len(valid) if valid else None)


def structured_sample():
    """另取8道Train题的32条E2回答，检查真实字段解析而非只测构造样例。"""
    base=ROOT/'results/visualmath/grpo/m3cot_final_e2_visual_20261105'
    metadata={r['sample_id']:json.loads(r['reward_labels']) for _,r in jsonl(base/'train.jsonl')}
    selected=sorted(metadata,key=lambda k:hashlib.sha256(('v3-structured:'+k).encode()).hexdigest())[:8]
    source=dict(selected_ids=selected,selection='question SHA256 ordering; no score-based choice',
                source_split='train',sha256={f:sha(base/f) for f in ['train.jsonl','rollouts.jsonl']})
    path=DATA/'structured_selection.json'
    if path.exists():assert json.loads(path.read_text())==source
    else:dump(path,source)
    records=[]
    for line,r in jsonl(base/'rollouts.jsonl'):
        if r['mode']!='train' or r['sample_id'] not in selected:continue
        label=metadata[r['sample_id']];before=old_structured(r['output'],label)
        after=assess_structured(r['output'],label)
        records.append(dict(sample_id=r['sample_id'],rollout_line=line,
                            old_I=before['inner_reward'],new_I=after['inner_reward'],
                            old_V=before['visual_reward'],new_V=after['visual_reward'],
                            old_image_correct=before['image_correct'],new_image_correct=after['image_correct']))
    assert len(records)==32
    csv_file(OUT/'structured_sample.csv',records)
    return dict(questions=8,responses=32,
                **{k:float(np.mean([r[k] for r in records])) for k in ['old_I','new_I','old_V','new_V']},
                changed_I=sum(r['old_I']!=r['new_I'] for r in records),
                changed_V=sum(r['old_V']!=r['new_V'] for r in records))


def paired_ranking(records):
    """同题且C相同的好/坏过程排序；避免C差异掩盖过程奖励质量。"""
    pairs=[]
    for good in records:
        if good['gold_error'] is not False:continue
        for bad in records:
            if bad['gold_error'] is not True or good['sample_id']!=bad['sample_id'] or good['C']!=bad['C']:continue
            item=dict(sample_id=good['sample_id'],good_line=good['rollout_line'],bad_line=bad['rollout_line'])
            for version in ['old','new']:
                delta=good[version+'_total']-bad[version+'_total']
                item[version+'_difference']=delta
                item[version+'_outcome']='win' if delta>1e-6 else 'loss' if delta< -1e-6 else 'tie'
            pairs.append(item)
    result=dict(n=len(pairs))
    for version in ['old','new']:
        result[version]={k:sum(r[version+'_outcome']==k for r in pairs) for k in ['win','tie','loss']}
        result[version]['tie_half_credit']=(result[version]['win']+.5*result[version]['tie'])/len(pairs) if pairs else None
    csv_file(OUT/'paired_ranking.csv',pairs)
    return result


def main():
    """先开发回归，再冻结实现并进行完整离线重评分和留出验收。"""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--regression-only',action='store_true')
    cli=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    selection=json.loads((DATA/'selection.json').read_text())
    for name,h in selection['source_sha256'].items():assert sha(RUN/name)==h
    specs={r['sample_id']:json.loads(r['process_spec']) for _,r in jsonl(RUN/'train.jsonl')}
    answers=dict(jsonl(RUN/'rollouts.jsonl'))
    checks=regression(specs,answers);dump(OUT/'regression.json',checks)
    print('REGRESSION',sum(r['new_pass'] for r in checks),'/',len(checks),flush=True)
    for r in checks:
        if not r['new_pass']:print('FAIL',r,flush=True)
    if cli.regression_only:return
    assert all(r['new_pass'] for r in checks),'先解决开发回归；不要进入留出集后调规则'
    tracked=[ROOT/'src/visualmath/rewards/repaired_v3.py',ROOT/'src/visualmath/rewards/repaired_v3_plugin.py',
             ROOT/'configs/visualmath/grpo/reward_repair_v3_protocol.json',DATA/'heldout_review.jsonl']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in tracked}
    freeze=DATA/'frozen_version_v3_1.json'
    if freeze.exists():assert json.loads(freeze.read_text())==frozen,'实现已冻结；不能看留出结果后原地调参'
    else:dump(freeze,frozen)
    labels={r['rollout_line']:r for _,r in jsonl(DATA/'heldout_review.jsonl')}
    rescored=[];held=[];evidence=[]
    for line,r in answers.items():
        if r['mode']!='train':continue
        new=assess_process(r['output'],specs[r['sample_id']]);loop=guarded_loop(r['output'],r['token_ids'])
        old_d=r['process_diagnostics'];old_loop=r['loop_diagnostics']['p_loop'];c=r['answer_reward']
        total=c+.1*new['S']-.1*loop['p_guarded']-.02*new['E']
        record=dict(step=r['step']+1,rollout_line=line,sample_id=r['sample_id'],C=c,
                    old_S=old_d['S'],new_S=new['S'],old_E=old_d['E'],new_E=new['E'],
                    new_E_point=new['E_point'],new_E_calc=new['E_calc'],
                    old_loop=old_loop,new_loop=loop['p_guarded'],old_total=r['reward'],new_total=total)
        rescored.append(record)
        if line in labels:
            label=labels[line];assert sha_text(r['output'])==label['output_sha256']
            held.append(dict(**record,gold_error=label['critical_error'],review_reason=label['reason']))
        for key in ['steps','critical_errors','arithmetic_errors']:
            for item in new[key]:
                span=item['span'];assert r['output'][span['start']:span['end']]==span['text']
        if old_d['E']!=new['E'] or old_d['S']!=new['S']:
            evidence.append(dict(**record,output=r['output'],new_diagnostics=new))
    groups=[]
    for step in range(1,65):
        rs=[r for r in rescored if r['step']==step];assert len(rs)==4
        groups.append(dict(step=step,sample_id=rs[0]['sample_id'],
                           **{key:float(np.mean([r[key] for r in rs])) for key in
                              ['C','old_S','new_S','old_E','new_E','new_E_calc','old_loop','new_loop','old_total','new_total']},
                           old_std=float(np.std([r['old_total'] for r in rs],ddof=1)),
                           new_std=float(np.std([r['new_total'] for r in rs],ddof=1))))
    summary=dict(mode='offline_counterfactual_rescoring_not_training',questions=64,responses=len(rescored),
                 heldout_questions=8,heldout_responses=len(held),
                 heldout_old=classification(held,'old_E'),heldout_new=classification(held,'new_E'),
                 regression=dict(n=len(checks),old_pass=sum(r['old_pass'] for r in checks),new_pass=sum(r['new_pass'] for r in checks)),
                 old_S_mean=float(np.mean([r['old_S'] for r in rescored])),
                 new_S_mean=float(np.mean([r['new_S'] for r in rescored])),
                 old_S_zero=sum(r['old_S']==0 for r in rescored),new_S_zero=sum(r['new_S']==0 for r in rescored),
                 old_error_count=sum(r['old_E']>0 for r in rescored),new_error_count=sum(r['new_E']>0 for r in rescored),
                 old_loop_nonzero=sum(r['old_loop']>0 for r in rescored),new_loop_nonzero=sum(r['new_loop']>0 for r in rescored),
                 old_zero_std_groups=sum(r['old_std']<1e-8 for r in groups),new_zero_std_groups=sum(r['new_std']<1e-8 for r in groups),
                 selected_dev_errors_fixed={str(line):next(r for r in rescored if r['rollout_line']==line)['new_E']==0 for line in [30,31,115,217]},
                 limitations=['AI-reviewed labels, not independent human gold','heldout IDs fixed first; reviewer saw outputs to annotate; not a strictly blind evaluation',
                              'No model updates; reward shifts are not ability gains','Same model/source as development; small set has no population guarantee'])
    summary['structured_sample']=structured_sample()
    summary['paired_ranking']=paired_ranking(held)
    assert len(rescored)==256 and len(held)==32
    csv_file(OUT/'per_response.csv',rescored);csv_file(OUT/'per_step.csv',groups)
    csv_file(OUT/'heldout.csv',held);dump(OUT/'changed_outputs.json',evidence);dump(OUT/'summary.json',summary)
    dump(OUT/'acceptance_decision.json',dict(ready_for_grpo_training=False,
        known_regression_fixes_passed=all(r['new_pass'] for r in checks),
        reason=['Error recall remains low','Positive process coverage decreased',
                'Same-C process-quality ranking did not improve'],
        use='Offline diagnosis and further scorer development; no training started'))
    for p,h in frozen.items():assert sha(ROOT/p)==h
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def sha_text(text):
    """对实际回答文本核验标签对应关系。"""
    return hashlib.sha256(text.encode()).hexdigest()


if __name__=='__main__':main()
