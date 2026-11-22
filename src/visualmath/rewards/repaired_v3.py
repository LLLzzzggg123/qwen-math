"""奖励修复v3：独立于历史规则；有限检查器，不是通用数学证明器。

主要修复：带分数和字段解析、过程断言语境、阶段/符号歧义、远距离纠错；
新增有原文证据的算术一致性检查；重复项增加免罚区间。未知不等于错误。
"""
from __future__ import annotations

import copy
import ast
import json
import math
import re

import sympy as sp

from src.visualmath.eval.baseline import CHOICE
from src.visualmath.rewards import span_process as old
from src.visualmath.rewards.structured import unique_object
from src.visualmath.rewards.typed_structured import typed_equal
from src.visualmath.rewards.loop_detection import loop_metrics

VERSION='reward-repair-v3.1-20261119'
WORD_DEADZONE=.20
WORD_MIN_TOKENS=128
CORRECTION=re.compile(r'correction|correcting|previous.{0,40}(?:wrong|incorrect)|instead|recalculat|mistake|wrong.{0,50}(?:interpretation|calculation)|更正|纠正|算错',re.I)


def numeric_text(value):
    """保留空白语义；普通带分数转显式加法，歧义LaTeX拒绝猜作乘法。"""
    text=str(value).strip()
    if len(text)>2048:return None
    mixed=re.fullmatch(r'([+-]?)(\d+)[ \t]+(\d+)\s*/\s*(\d+)',text)
    if mixed:
        sign,whole,numerator,denominator=mixed.groups()
        if int(denominator)==0 or not 0<=int(numerator)<int(denominator):return None
        return ('-' if sign=='-' else '')+f'({whole}+{numerator}/{denominator})'
    if re.search(r'\d[ \t]+\d',text):return None
    if re.search(r'\d\s*\\(?:d?frac)\s*\{',text):return None
    return text


def equal_value(prediction,gold,kind,unordered=False,unit=None):
    """沿用有界类型验证；歧义数值返回unknown而非错误地接受。"""
    if prediction is None:return False,'missing'
    if kind=='expression':
        p,g=numeric_text(prediction),numeric_text(gold)
        if p is None or g is None:return False,'ambiguous_numeric_not_scored'
        return typed_equal(p,g,kind,unordered,unit)
    if kind in ['tuple','matrix'] and re.search(r'\d\s+\d',str(prediction)):
        return False,'ambiguous_container_not_scored'
    return typed_equal(prediction,gold,kind,unordered,unit)


def field_blocks(text):
    """只读独立字段；JSON允许换行，重复字段不接受，绝不从长推理猜值。"""
    names='VISUAL_FACTS|MATH_ANSWER|IMAGE_CHOICE|FINAL_ANSWER'
    matches=list(re.finditer(r'^[ \t]*('+names+r'):[ \t]*',text,re.M))
    fields={};duplicates=set()
    for i,m in enumerate(matches):
        key=m[1];value=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
        if key in fields:duplicates.add(key)
        fields[key]=value if len(value)<=4096 else None
    for key in duplicates:fields[key]=None
    return fields


def single_choice(value):
    """允许(C)、option C等单个值；整组选项/多个候选仍拒绝。"""
    if value is None:return None
    value=value.strip().strip('$').strip()
    boxed=re.fullmatch(r'\\boxed\{([A-Z])\}',value,re.I)
    if boxed:return boxed[1].upper()
    m=CHOICE.fullmatch(value)
    return m[1].upper() if m else None


def assess_structured(completion,labels):
    """I仍保持数学/图内选项各半，避免靠改目标制造分数提升。"""
    if isinstance(labels,str):labels=json.loads(labels)
    fields=field_blocks(completion)
    math_ok=any(equal_value(fields.get('MATH_ANSWER'),g,labels['math_answer_type'],
                           labels.get('math_unordered',False))[0]
                for g in [labels['math_gold']]+labels.get('math_aliases',[]))
    option=single_choice(fields.get('IMAGE_CHOICE'));gold=labels.get('image_choice_gold')
    image_ok=(option==gold) if gold else None
    try:
        def reject_constant(value):
            """JSON的NaN/Infinity不当作事实值。"""
            raise ValueError(value)
        facts=json.loads(fields.get('VISUAL_FACTS') or '{}',object_pairs_hook=unique_object,
                         parse_constant=reject_constant)
        if not isinstance(facts,dict):facts={}
    except (ValueError,TypeError,RecursionError):facts={}
    eligible=[f for f in labels['visual_facts'] if f.get('source','image')=='image']
    results={}
    for fact in eligible:
        value=facts.get(fact['key']);valid=type(value) in [str,int,float]
        if isinstance(value,float):valid=valid and math.isfinite(value)
        results[fact['key']]=valid and equal_value(value,fact['value'],fact['value_type'],
                                                  unit=fact.get('unit'))[0]
    return dict(math_reward=float(math_ok),image_correct=image_ok,
                inner_reward=(float(math_ok)+float(image_ok))/2 if gold else float(math_ok),
                visual_reward=sum(results.values())/len(results) if results else 0.,
                facts_parsed=bool(facts),image_parsed=option is not None,
                fact_correct=results,schema=VERSION)


def guarded_loop(text,token_ids):
    """小幅词复述免罚；真实字符/Token长循环仍直接生效，不更改截断Mask。"""
    d=loop_metrics(text,token_ids)
    word=max(0.,(d['p_word']-WORD_DEADZONE)/(1-WORD_DEADZONE)) if len(token_ids)>=WORD_MIN_TOKENS else 0.
    return dict(**d,p_guarded=max(word,d['p_char'],d['p_token']),p_word_guarded=word,
                word_deadzone=WORD_DEADZONE,word_min_tokens=WORD_MIN_TOKENS)


def canonical_angles(text):
    """英文angle ABC规范成LaTeX输入，并保留原文字符映射，不补充事实。"""
    output=[];mapping=[];previous=0
    for m in re.finditer(r'\bangle[ \t]+([A-Z]{1,3})\b',text):
        output.append(text[previous:m.start()]);mapping.extend((i,i+1) for i in range(previous,m.start()))
        replacement=r'\angle '+m[1]
        output.append(replacement);mapping.extend([(m.start(),m.end())]*len(replacement));previous=m.end()
    output.append(text[previous:]);mapping.extend((i,i+1) for i in range(previous,len(text)))
    return ''.join(output),mapping


def explicit_aliases(text,spec):
    """仅在回答明确声明单字母别名时映射规格；不猜未声明的变量角色。"""
    aliases={};spec=copy.deepcopy(spec)
    pattern=r'\b[Ll]et\s+([a-z])\s+(?:denote|represent|be)\s+(?:the\s+)?(?:initial value of\s+)?([a-z])\b'
    for m in re.finditer(pattern,text):
        new,canonical=m.groups()
        if new!=canonical:aliases[canonical]=new
    def replace(value):
        if isinstance(value,str):
            for a,b in aliases.items():value=re.sub(r'\b'+a+r'\b',b,value)
            return value
        if isinstance(value,list):return [replace(x) for x in value]
        if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
        return value
    # 不改id和依赖，只改数学实体/表达式/匹配规格中的已声明名字。
    if aliases:
        for point in spec['checkpoints']:
            for key in ['entity_regex','lhs','rhs','expressions','expected_expression','basis_regex','alternatives']:
                if key in point:point[key]=replace(point[key])
    return spec,aliases


def sentence_bounds(text,span):
    """句界忽略小数点；返回候选所在句，避免用任意历史关键词当局部语境。"""
    cuts=[0]+[m.end() for m in re.finditer(r'\n|[;!?]|(?<!\d)\.|\.(?!\d)',text)]+[len(text)]
    a=max(i for i in cuts if i<=span['start']);b=min(i for i in cuts if i>=span['end'])
    return a,b


def stance(text,span):
    """先判断断言语境，再给正/负分；不把否定、假设、候选或检验当证明。"""
    a,b=sentence_bounds(text,span);prefix=text[a:span['start']];suffix=text[span['end']:b]
    # then之后可成为对给定前提的结论，前面的if不一概污染整句。
    prefix=re.split(r'\bthen\b',prefix,flags=re.I)[-1]
    if re.search(r'false that|not true|incorrect|wrong|do not|cannot|否定|不成立|错误',prefix,re.I):return 'negated'
    if re.search(r'\b(?:if|suppose|assume|try|check whether)\b',prefix,re.I):return 'hypothesis'
    if re.search(r'reject|discard|does not satisfy|invalid|not a solution|舍去|排除',suffix,re.I):return 'rejected'
    if re.search(r'\bor\b|\\pm|±|或',prefix[-40:]+suffix[:40],re.I):return 'candidate_branch'
    return 'asserted'


def closed_numeric_claim(working,candidate):
    """只接受词法上完整的数值断言，防止函数消去或片段抽取制造假算错。

    SymPy化简前检查AST名字；f(5)/f(2)不能被解释成乘法并约掉f。
    还检查原文左侧是否残留运算前缀；不拿19^2中的2或除法分母独立判分。
    """
    a=candidate['span']['start'];line=working.rfind('\n',0,a)+1
    prefix=working[line:a]
    marks=list(re.finditer(r'\$|\\\[|=|[,;:]|\b(?:therefore|thus|hence|so|gives|get|is)\b',prefix,re.I))
    prefix=prefix[marks[-1].end():] if marks else prefix
    if re.search(r'\d|\\(?:div|frac|sqrt|binom)|[+*/^_]|[a-zA-Z]\s*\(',prefix):return None
    for side in ['lhs','rhs']:
        raw=candidate[side]
        try:
            tree=ast.parse(old.math_text(raw),mode='eval')
            names={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
            if names-{'sqrt','choose','fact','pi'}:return None
        except (ValueError,SyntaxError,TypeError):return None
    try:
        left,right=old.expression(candidate['lhs']),old.expression(candidate['rhs'])
        if left.free_symbols or right.free_symbols:return None
        return left,right
    except (ValueError,SyntaxError,TypeError,ArithmeticError):return None


def assess_process(text,specification):
    """过滤历史候选，重建有效依赖，新增明确算术错检测；原文证据可回查。"""
    original=json.loads(specification) if isinstance(specification,str) else specification
    spec,aliases=explicit_aliases(text,original)
    working,mapping=canonical_angles(text)
    baseline=old.assess(working,spec)
    points={p['id']:p for p in spec['checkpoints']}
    decisions=[];passed={};errors=[]
    for d in sorted(baseline['steps'],key=lambda d:d['span']['start']):
        d=copy.deepcopy(d);p=points[d['checkpoint']];state=stance(working,d['span'])
        d['stance']=state
        if state!='asserted':d.update(status='unknown',reason='v3: 非确定断言：'+state)
        if re.search(r'\d\s*\\(?:d?frac)',d['span']['text']):
            d.update(status='unknown',reason='v3: 带分数/乘法写法有歧义，不猜数学值')
        parent_ok=all(k in passed and passed[k]['span']['start']<d['span']['start'] for k in p.get('parents',[]))
        if d['status']=='verified' and not parent_ok:d.update(status='unknown',reason='v3: 前提未通过新语境检查')
        if d['status']=='verified':
            sentence_start,_=sentence_bounds(working,d['span'])
            basis=d.get('basis_span')
            local_basis=basis is not None and basis['start']>=sentence_start
            local_basis=local_basis or bool(re.search(r'\b(?:imply|implies|therefore|thus|hence|solving|gives)\b',
                                                       working[sentence_start:d['span']['start']],re.I))
            algebra_parent=False
            # 无口头规则词时，允许用回答实际写出的父方程验证代入；不靠远处solving关键词。
            for parent_id in p.get('parents',[]):
                parent=passed.get(parent_id)
                if parent is None:continue
                try:
                    variable=old.expression(d['lhs_checked']);value=old.expression(d['rhs_checked'])
                    if isinstance(variable,sp.Symbol) and not value.free_symbols:
                        relation=old.expression(parent['lhs_checked'])-old.expression(parent['rhs_checked'])
                        check=sp.cancel(relation.subs(variable,value))
                        algebra_parent=algebra_parent or (not check.free_symbols and check==0)
                except (ValueError,SyntaxError,TypeError,ArithmeticError):pass
            if not local_basis and not algebra_parent:
                d.update(status='unknown',reason='v3: 未找到局部依据或可核验父方程')
        if d['status']=='incorrect':
            try:
                residual=old.expression(d['rhs_checked'])-old.expression(d['expected'])
                if residual.free_symbols:d.update(status='unknown',reason='v3: 含未约束符号，不能当无条件恒等式判错')
            except (ValueError,SyntaxError,TypeError,ArithmeticError):
                d.update(status='unknown',reason='v3: 数学语义未确定')
            before=passed.get(d['checkpoint'])
            if before and ('初始' in p['rule'] or 'initial' in p['rule'].lower()):
                between=working[before['span']['end']:d['span']['start']]
                if re.search(r'\b(?:if|when|setting|set|new|now)\b[^\n]{0,100}=',between,re.I):
                    d.update(status='unknown',reason='v3: 后续条件变化，不再与初始变量值直接比较')
        if d['status']=='verified' and d['checkpoint'] not in passed:passed[d['checkpoint']]=d
        if d['status']=='incorrect':errors.append(d)
        decisions.append(d)
    # 跨距离更正必须对应同一检查点的后续正确断言，不因单独出现mistake就免罚。
    active=[]
    for error in errors:
        later=[d for d in decisions if d['checkpoint']==error['checkpoint'] and d['status']=='verified'
               and d['span']['start']>error['span']['end']]
        correction=next((d for d in later if CORRECTION.search(working[error['span']['end']:d['span']['start']])),None)
        if correction:error['retracted_by']=correction['span']
        else:active.append(error)
    calc_errors=[];calc_checked=0
    candidates,_=old.relation_candidates(working)
    for candidate in candidates:
        if stance(working,candidate['span'])!='asserted':continue
        # 明确检查某个试探值的局部段落，不把其矛盾演算当作最终断言。
        paragraph=working.rfind('\n\n',0,candidate['span']['start'])
        start=paragraph+2 if paragraph>=0 else 0
        context=working[start:candidate['span']['start']]
        if re.search(r"let.?s check|check our work|check whether",context,re.I):continue
        raw=candidate['span']['text']
        if re.search(r'\d\s*\\(?:d?frac)',raw) or re.search(r'\d[ \t]+\d',raw):continue
        try:
            numeric=closed_numeric_claim(working,candidate)
            if numeric is None:continue
            a,b=numeric
            calc_checked+=1;delta=sp.cancel(a-b)
            correct=delta==0 or abs(float(delta))<=1e-6*max(1.,abs(float(b)))
            # boxed小数可能是按题目要求四舍五入；在该精度内不判关键错误。
            decimal=re.fullmatch(r'[+-]?\d+\.(\d+)',candidate['rhs'].strip())
            local=working[max(0,candidate['span']['start']-120):candidate['span']['end']]
            if decimal and re.search(r'boxed|round|approximately|approx|nearest',local,re.I):
                correct=correct or abs(float(delta))<=.5*10**(-len(decimal[1]))+1e-12
        except (ValueError,SyntaxError,TypeError,ArithmeticError):continue
        if not correct:calc_errors.append(dict(**candidate,reason='v3: 两侧均为确定数值的算式不成立'))
    # 数值恒等式的撤回要求同一原式后来被正确计算；无关的正确算式不能消错。
    calc_active=[]
    for error in calc_errors:
        retracted=False
        for c in candidates:
            if c['span']['start']<=error['span']['end'] or stance(working,c['span'])!='asserted':continue
            if not CORRECTION.search(working[error['span']['end']:c['span']['start']]):continue
            if old.equal(c['lhs'],error['lhs']) and old.equal(c['lhs'],c['rhs']):
                error['retracted_by']=c['span'];retracted=True;break
        if not retracted:calc_active.append(error)
    # 所有返回的坐标映射回未经改写的模型原文。
    def remap(value):
        if isinstance(value,dict):
            if {'start','end','text'}<=value.keys():
                a,b=value['start'],value['end'];start,end=mapping[a][0],mapping[b-1][1]
                return dict(start=start,end=end,text=text[start:end])
            return {k:remap(v) for k,v in value.items()}
        if isinstance(value,list):return [remap(v) for v in value]
        return value
    total=sum(p.get('weight',1.) for p in spec['checkpoints'])
    coverage=sum(p.get('weight',1.) for p in spec['checkpoints'] if p['id'] in passed)/total
    return dict(S=coverage,E=float(bool(active or calc_active)),E_point=float(bool(active)),
                E_calc=float(bool(calc_active)),steps=remap(decisions),critical_errors=remap(active),
                arithmetic_errors=remap(calc_active),arithmetic_checked=calc_checked,
                passed_checkpoints=list(passed),checkpoint_count=len(points),aliases=aliases,
                schema=VERSION,limitations='有限模板和断言检测；unknown不等于正确；新增E_calc不能检查所有建模错误')
