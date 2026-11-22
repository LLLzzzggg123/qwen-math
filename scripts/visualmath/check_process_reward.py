#!/usr/bin/env python3
"""过程奖励原文接口验收：真实输出复核与关键反例；不启动GPU。"""
import copy
import hashlib
import html
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'datasets/manifests/visualmath/process_reward_v2_20261105'
sys.path.insert(0,str(ROOT))
from src.visualmath.rewards.span_process import assess,expression


def main():
    """先确定自然语言反例预期，再执行检查；不把生成夹具当独立证明准确率。"""
    specs={r['original_id'].split('-')[-1]:r for r in map(json.loads,(DATA/'specifications.jsonl').read_text().splitlines())}
    tests=[]
    def test(name,i,text,s,e):tests.append(dict(name=name,id=i,text=text,expected_S=s,expected_E=e))
    good='Substitute the point: 4*a-8*(a+1)=a+2. Solving gives a=-2.'
    bad='Substitute the point: 4*a-8*(a+1)=a+2. Solving gives a=2.'
    test('正确代入及求解','60',good,1.,0.)
    test('同值分数','60',good.replace('a=-2.','a=-4/2.'),1.,0.)
    test('错误解保留建模前缀','60',bad,.5,1.)
    test('删除关键建模式不自动补全','60','Solving gives a=-2.',0.,0.)
    test('只有答案不给过程分','60','FINAL_ANSWER: B',0.,0.)
    test('抄中数字不给过程分','60','-2 -2 -2',0.,0.)
    test('无关正确算术不给过程分','60','Substitute the point. 1+1=2.',0.,0.)
    test('错前提后碰巧得对答案','60','Substitute the point: 4*a-8*(a+1)=a+3. Solving gives a=-2.',0.,1.)
    test('未来前提不支持先写结论','60','Solving gives a=-2. Substitute the point: 4*a-8*(a+1)=a+2.',.5,0.)
    test('重复步骤不累加','60',good+'\n'+good,1.,0.)
    test('明显纠错后撤回错误','60',bad+' Correction: the previous answer was wrong. Solving instead gives a=-2.',1.,0.)
    test('无说明附上正确值不撤回','60',bad+' Solving gives a=-2.',1.,1.)
    test('待检验猜测不当断言','60','Substitute the point: 4*a-8*(a+1)=a+2. If a=2, check it.',.5,0.)
    test('不支持方法记unknown','60','Using a geometric construction, the parameter is minus two.',0.,0.)
    coin='For this coin, 1-p=2*p. Solving gives p=1/3. The probability of 3 heads is 10*(1/3)^3*(2/3)^2='
    test('偏币前缀正确末步误算','185',coin+'80/243.',.4,1.)
    test('偏币正确概率','185',coin+'40/243.',.6,0.)
    test('删概率依据不借标准p补齐','185','The probability of 3 heads is 10*(1/3)^3*(2/3)^2=40/243.',0.,0.)
    test('误把最大平方数当数量','173','There are 12^2=144 perfect squares from 1 to 150.',0.,1.)
    test('平方数量正确','173','There are 12 perfect squares from 1 to 150.',1/6,0.)
    test('合法候选根列表不罚','129','By the distance formula, 64+(y-5)^2=100. Solving gives y=11 or y=-1. Since y>0, y=11.',1.,0.)
    test('最后明确选负根应罚','129','By the distance formula, 64+(y-5)^2=100. Since y>0, y=-1.',.5,1.)
    test('英语单位不是变量','1052','Eduardo is 14+3=17 years old.',1/3,0.)
    test('等式链保留倍率不误认角A80','1000',r'AB=AC. \angle ACB=\angle ABC=70^\circ. Triangle: \angle A=180-70-70=40. The central angle BOC is twice it: \angle BOC=2\angle A=80.',1.,0.)
    test('恒等改写不是错误年龄方程','1022','For the age problem, x+6+8=x+14. By substitution x+14=4*(x-4). Solving gives x=10. The sum of ages is 10+16=26.',1.,0.)
    test('合法多项式恒等式在极点代入','87','Multiply to clear the denominator: 5*x+2=a*(x+3)+b*(x-10). Setting x=10 gives 13*a=52. Solving gives a=4. At x=-3 solving gives b=1.',1.,0.)
    test('不清分母直接写正确A不补证明','87','At x=10 we get a=4.',0.,0.)
    for text in ['__import__("os")=1','1/0=2','x^99999=1','foo(1)=2','\x00=1','FINAL_ANSWER: A\nformat text']:
        test('异常表达式'+repr(text),'60',text,0.,0.)
    results=[]
    for case in tests:
        r=assess(case['text'],specs[case['id']])
        ok=abs(r['S']-case['expected_S'])<1e-9 and r['E']==case['expected_E']
        results.append(dict(**case,result=r,passed=ok))
    (DATA/'raw_interface_checks.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    failures=[r for r in results if not r['passed']]
    if failures:
        print(json.dumps([dict(name=r['name'],expected=[r['expected_S'],r['expected_E']],actual=[r['result']['S'],r['result']['E']]) for r in failures],ensure_ascii=False,indent=2))
        raise ValueError('原文接口反例未通过，不准训练')
    # 已有人类可读原文的所有E候选逐条AI核验；E=0不能解释为整条证明正确。
    original=list(map(json.loads,(DATA/'original_output_annotations.jsonl').read_text().splitlines()))
    # 这些是AI读原文后确认“应捕捉到”的错误，不是根据函数结果自动生成的名单。
    expected_E={'185':1.,'173':1.,'724':1.,'895':1.}
    errors=[]
    for r in original:
        i=r['sample_id'].split('-')[-1]
        # 其他已知错误暂未覆盖，显式记录漏检，绝不把E0称作正确推理。
        missed={'66':'虚部移项时把3i写成3；当前模板未识别该复数链。',
            '117':'字母分数消元错误并循环；未覆盖自由多字母名约束链。',
            '1308':'f(0)=0不能推出f(1)=0，模型偷换变量；未实现任意函数步骤提取。',
            '1307':'递推展开计算错误；下标函数链未覆盖。',
            '252':'停止概率建模不正确；未覆盖完整自然语言期望方程。',
            '158':'组合分类不完整；未覆盖任意组合计数方案。',
            '206':'错误地把谷底两侧独立选6；未覆盖此自然语言组合建模。',
            '1038':'消去一次B+C后仍有B+C却写成A+D；大写人名变量映射未覆盖。',
            '1061':'禁配组合及交集计数错误；该自然语言集合计数未覆盖。',
            '1261':'等比级数消元错误；未覆盖此错误代数路径。',
            '524':'从因数积错误推断n为平方；自然语言断言未覆盖。',
            '607':'163=140+13的错误重写；带任意整数系数的模表达式未覆盖。',
            '1068':'漏掉奇数7并误记重复2数量；自然语言分类错误未覆盖。',
            '1003':'(w+25)(w-4)错误因式分解；不等式内的因式分解未覆盖。'}
        want=expected_E.get(i,0.)
        if r['result']['E']!=want:errors.append(dict(sample_id=r['sample_id'],expected_captured_E=want,actual=r['result']['E']))
        r.update(review_status='AI_checked_rule_scope_and_all_flagged_errors',human_reviewed=False,
            review_note=missed.get(i,'仅对已提取步骤和错误候选复核；E0不是完整证明正确性认证。'),
            known_uncovered_error=i in missed,expected_captured_E=want)
    (DATA/'original_output_annotations.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in original))
    if errors:
        print(json.dumps(errors,ensure_ascii=False,indent=2));raise ValueError('真实输出错误候选仍有误判，停止')
    summary=dict(passed=True,raw_counterexamples=len(results),real_outputs=96,
        exact_span_checks=True,all_flagged_errors_AI_reviewed=True,flagged_questions=4,
        explicitly_known_missed_questions=sum(r['known_uncovered_error'] for r in original),
        human_reviewed=False,validation_is_development=True,no_test_read=True,
        limitations=['Finite slots, substantial unknown and known misses; not a general PRM',
            'Counterexamples are AI authored; agreement is not independently measured judge accuracy'])
    (DATA/'interface_acceptance.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    assert json.loads((DATA/'raw_verification.json').read_text())['passed']
    annotation=json.loads((DATA/'annotation_summary.json').read_text())
    annotation.update(training_ready=True,acceptance=summary,
        scope='small finite-rule instrument pilot, not general proof RL; retain known misses')
    (DATA/'annotation_summary.json').write_text(json.dumps(annotation,ensure_ascii=False,indent=2)+'\n')
    cards=[]
    for r in original:
        spec=specs[r['sample_id'].split('-')[-1]]
        cards.append('<article><h2>'+r['sample_id']+' '+r['split']+'</h2><img src="'+spec['image_path']+'">'+
            '<h3>条件、规则与检查点</h3><pre>'+html.escape(json.dumps(spec,ensure_ascii=False,indent=2))+'</pre>'+
            '<h3>模型原文与判分（Unicode字符坐标）</h3><pre>'+html.escape(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></article>')
    (ROOT/'reports/process_reward_annotations_review.html').write_text('<meta charset="utf-8"><style>body{max-width:1200px;margin:auto}pre{white-space:pre-wrap}img{max-width:900px}article{border-bottom:4px solid #888}</style>'+''.join(cards))
    from prepare_process_reward_data import digest
    for source,value in json.loads((DATA/'source_manifest.json').read_text())['source_sha256'].items():
        assert digest(source)==value
    split_rows={s:list(map(json.loads,(DATA/f'{s}.jsonl').read_text().splitlines())) for s in ['train','validation']}
    assert len(split_rows['train'])==64 and len(split_rows['validation'])==32
    train_ids={r['sample_id'] for r in split_rows['train']};val_ids={r['sample_id'] for r in split_rows['validation']}
    assert not train_ids & val_ids
    train_images={r['images'][0] for r in split_rows['train']};val_images={r['images'][0] for r in split_rows['validation']}
    assert not {digest(p) for p in train_images} & {digest(p) for p in val_images}
    manifest=dict(counts={'train':64,'validation':32},training_ready=True,human_reviewed=False,
        no_test_read=True,original_v2_prompt=True,source_revision='48cf35001d595a6b0290c82c897a4b4563390821',
        checkpoint_count=245,validation_is_development=True,source_original_fields_verified=96,
        leakage=dict(ID_overlap=0,exact_image_overlap=0,semantic_near_duplicates='not certified'),
        files_sha256={p.name:digest(p) for p in DATA.iterdir() if p.is_file() and p.name!='manifest.json'},
        reward_code_sha256={str(ROOT/'src/visualmath/rewards/span_process.py'):digest(ROOT/'src/visualmath/rewards/span_process.py')})
    (DATA/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
