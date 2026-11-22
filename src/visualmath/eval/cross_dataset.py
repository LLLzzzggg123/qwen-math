"""MathVista/MathVerse的冻结本地判分协议；不是官方排行榜评测器。

严格从最后非空行FINAL_ANSWER抽取，不从推理中找数字或猜选项。
数值、精度、列表、单位和数学表达式分别处理；未知表达式保留unresolved。
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation, localcontext, ROUND_HALF_EVEN
from pathlib import Path

import sympy as sp

from src.visualmath.eval.baseline import CHOICE, extract_final_answer
from src.visualmath.rewards.span_process import expression as parse_expression

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'datasets/processed/visualmath/eval/cross_dataset_v1'
LOGS=ROOT/'outputs/logs/visualmath/cross_dataset/v1'
RESULTS=ROOT/'results/visualmath/cross_dataset/v1'
PROTOCOL='cross-dataset-local-v1'


def expression(text):
    """除AST白名单外，再限制符号次数与大数，避免判等时展开指数级多项式。"""
    value=parse_expression(text)
    if len(value.free_symbols)>3 or sp.count_ops(value)>80:raise ValueError('表达式复杂度预算')
    for n in value.atoms(sp.Integer):
        if int(abs(n)).bit_length()>2048:raise ValueError('大整数预算')
    for power in value.atoms(sp.Pow):
        if abs(power.exp)>12 or (sp.count_ops(power.base)>6 and abs(power.exp)>4):
            raise ValueError('幂展开预算')
    def degree(node):
        if node.is_Symbol:return 1
        if not node.free_symbols:return 0
        if node.is_Add:return max(map(degree,node.args))
        if node.is_Mul:return sum(map(degree,node.args))
        if node.is_Pow and node.exp.is_Rational:return degree(node.base)*abs(node.exp)
        raise ValueError('暂不支持的符号结构')
    if degree(value)>8:raise ValueError('符号次数预算')
    return value


def digest(path):
    """分块SHA256，不将模型权重一次载入内存。"""
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    """原子写小型状态或指标；任务输出目录互相隔离。"""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def read_rows(path):
    """拒绝损坏JSONL，不跳过失败行。"""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path,rows):
    """一行一题，保留完整原始回答和判分依据。"""
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))


def plain(text):
    """有限书写归一：保留逗号、负号、方向和实体，不删除有意义的结构。"""
    t=str(text).strip().replace('$','').replace('−','-')
    for _ in range(5):
        t2=re.sub(r'\\(?:boxed|mathrm|text)\s*\{([^{}]*)\}',r'\1',t)
        if t2==t:break
        t=t2
    t=t.replace(r'\left','').replace(r'\right','')
    t=re.sub(r'\^\s*(?:\{\s*\\circ\s*\}|\\circ)|\\circ','°',t)
    return ' '.join(t.split())


def scalar(text):
    """只接受有界、实数、无自由变量的完整数学量，拒绝夹杂解释文字。"""
    t=plain(text)
    if ',' in t:
        if not re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?',t):raise ValueError('非千分位逗号')
        t=t.replace(',','')
    if not t or len(t)>240:raise ValueError('标量长度超限')
    value=expression(t)
    if value.free_symbols or value.is_real is not True or value.is_finite is not True:
        raise ValueError('不是有限实数')
    return value


def list_value(text):
    """有限列表AST，只允许实数标量及嵌套列表，保留顺序与长度。"""
    text=plain(text)
    if len(text)>2000:raise ValueError('列表过长')
    node=ast.parse(text,mode='eval').body
    if len(list(ast.walk(node)))>256:raise ValueError('列表节点预算')
    def read(n,depth=0):
        if depth>6:raise ValueError('嵌套预算')
        if isinstance(n,ast.List) and len(n.elts)<=128:return [read(x,depth+1) for x in n.elts]
        if isinstance(n,(ast.Constant,ast.UnaryOp,ast.BinOp)):
            return scalar(ast.unparse(n))
        raise ValueError('非数值列表')
    if not isinstance(node,ast.List):raise ValueError('不是列表')
    return read(node)


UNITS={
    'm':('length',sp.Integer(1)), 'metre':('length',sp.Integer(1)), 'metres':('length',sp.Integer(1)),
    'meter':('length',sp.Integer(1)), 'meters':('length',sp.Integer(1)),
    'cm':('length',sp.Rational(1,100)), 'mm':('length',sp.Rational(1,1000)), 'km':('length',sp.Integer(1000)),
    'g':('mass',sp.Integer(1)), 'kg':('mass',sp.Integer(1000)),
    's':('time',sp.Integer(1)), 'sec':('time',sp.Integer(1)), 'seconds':('time',sp.Integer(1)),
    'min':('time',sp.Integer(60)), 'minutes':('time',sp.Integer(60)),
    'h':('time',sp.Integer(3600)), 'hours':('time',sp.Integer(3600)),
    'year':('calendar_year',sp.Integer(1)), 'years':('calendar_year',sp.Integer(1)),
    '°':('angle',sp.Integer(1)), 'degrees':('angle',sp.Integer(1)), 'degree':('angle',sp.Integer(1)),
}


def quantity(text,default_unit=None):
    """只识别白名单显式单位；只在数据明确给unit时允许省略该单位。"""
    t=plain(text)
    for unit in sorted(UNITS,key=len,reverse=True):
        m=re.fullmatch(r'(.+?)\s*'+re.escape(unit),t,re.I)
        if m:
            value=scalar(m[1]);kind,factor=UNITS[unit]
            return value*factor,kind
    value=scalar(t)
    if default_unit:
        unit=str(default_unit).strip().casefold()
        if unit not in UNITS:raise ValueError('不支持数据集单位')
        kind,factor=UNITS[unit];return value*factor,kind
    return value,'dimensionless'


def decimal_number(value):
    """精确有理数转Decimal；无理数用50位评估，明确固定half-even舍入。"""
    with localcontext() as ctx:
        ctx.prec=60
        if value.is_Rational:return Decimal(int(value.p))/Decimal(int(value.q))
        return Decimal(str(value.evalf(50)))


def score(row,output):
    """分开标记正确、错误、格式失败、未知判等；不使用题目参考推理。"""
    extracted=extract_final_answer(output)
    r=dict(extracted_answer=extracted,parse_ok=extracted is not None,correct=None,
        score_status='unresolved',method=None,reason=None)
    if extracted is None:
        return dict(r,parse_ok=False,correct=False,score_status='format_error',reason='末行缺少合法FINAL_ANSWER')
    if row.get('gold_review_required'):
        return dict(r,reason=row['gold_review_required'],method='source_gold_requires_review')
    if row['question_type']=='choice':
        # 与既有选项解析规则一致，不从答案文本猜字母，也不使用最近字符串匹配。
        if row.get('multi_select'):
            if not re.fullmatch(r'[A-Z](?:\s*[,\s]\s*[A-Z])+',extracted,re.I):
                return dict(r,parse_ok=False,correct=False,score_status='format_error',reason='多选需完整字母集合')
            letters=re.findall('[A-Z]',extracted.upper())
            if len(set(letters))!=len(letters) or any(c not in row['valid_choice_letters'] for c in letters):
                return dict(r,parse_ok=False,correct=False,score_status='format_error',reason='多选重复或越界')
            ok=set(letters)==set(row['gold_choice_letters'])
            return dict(r,correct=ok,score_status='correct' if ok else 'incorrect',method='exact_choice_set')
        m=CHOICE.fullmatch(extracted)
        if not m or m[1].upper() not in row['valid_choice_letters']:
            return dict(r,parse_ok=False,correct=False,score_status='format_error',reason='最终答案不是有效选项字母')
        ok=m[1].upper() in row['gold_choice_letters']
        return dict(r,correct=ok,score_status='correct' if ok else 'incorrect',method='choice_letter')
    gold=row['gold'];kind=row.get('answer_type','inferred')
    try:
        if kind=='list' or str(gold).strip().startswith('['):
            a,b=list_value(extracted),list_value(gold)
            ok=a==b
            return dict(r,correct=ok,score_status='correct' if ok else 'incorrect',method='ordered_numeric_list')
        if kind in ['integer','float']:
            # 单位保持同一物理量，数值精度在原单位上应用。
            a,da=quantity(extracted,row.get('unit'));b,db=quantity(gold,row.get('unit'))
            if da!=db:return dict(r,correct=False,score_status='incorrect',method='quantity_dimension')
            if kind=='float' and row.get('precision') is not None:
                unit=str(row.get('unit') or '').strip().casefold()
                factor=UNITS[unit][1] if unit in UNITS else sp.Integer(1)
                q=Decimal(1).scaleb(-int(row['precision']))
                with localcontext() as ctx:
                    ctx.prec=60
                    ok=decimal_number(a/factor).quantize(q,rounding=ROUND_HALF_EVEN)==decimal_number(b/factor).quantize(q,rounding=ROUND_HALF_EVEN)
                method='decimal_half_even_'+str(row['precision'])
            else:ok=sp.cancel(a-b)==0;method='exact_real_quantity'
            return dict(r,correct=bool(ok),score_status='correct' if ok else 'incorrect',method=method)
        # MathVerse中方向角、单位文本等：完整规范相同才直接通过，不能删方向只比数字。
        if plain(extracted).casefold()==plain(gold).casefold():
            return dict(r,correct=True,score_status='correct',method='whole_answer_normalized_exact')
        try:
            a,da=quantity(extracted,row.get('unit'));b,db=quantity(gold,row.get('unit'))
            if da!=db:return dict(r,method='quantity_requires_review',reason='单位一方缺失或物理维度不一致')
            ok=sp.cancel(a-b)==0
            return dict(r,correct=bool(ok),score_status='correct' if ok else 'incorrect',method='exact_real_quantity')
        except (ValueError,TypeError,SyntaxError,ArithmeticError):pass
        # 符号表达式只在两边均被白名单解析器完整理解时判断。
        a,b=expression(plain(extracted)),expression(plain(gold))
        if a.is_real is False or b.is_real is False:raise ValueError('复数/非实数暂未覆盖')
        ok=sp.cancel(a-b)==0
        return dict(r,correct=bool(ok),score_status='correct' if ok else 'incorrect',method='bounded_symbolic_equivalence')
    except (ValueError,TypeError,SyntaxError,ArithmeticError,InvalidOperation,RecursionError) as e:
        return dict(r,reason='本地规则未能可靠理解完整答案：'+str(e)[:100])


def summary(rows):
    """待复核不冒充已确认错误，主指标给正确数/N下界，同时公开未决上界。"""
    n=len(rows);c=sum(r['correct'] is True for r in rows);u=sum(r['correct'] is None for r in rows)
    tokens=[r['generated_tokens'] for r in rows]
    return dict(n=n,correct=c,incorrect=sum(r['correct'] is False and r['parse_ok'] for r in rows),
        format_errors=sum(not r['parse_ok'] for r in rows),unresolved=u,
        accuracy_lower_bound=c/n,accuracy_upper_bound=(c+u)/n,
        parse_success_rate=sum(r['parse_ok'] for r in rows)/n,
        truncation_rate=sum(r['finish_reason']=='length' for r in rows)/n,
        mean_generated_tokens=sum(tokens)/n,p50_generated_tokens=sorted(tokens)[(n-1)//2],
        p95_generated_tokens=sorted(tokens)[min(n-1,__import__('math').ceil(.95*n)-1)],
        peak_vram_gib=max(r['peak_vram_gib'] for r in rows),
        finish_reason_counts=dict(Counter(r['finish_reason'] for r in rows)),
        protocol=PROTOCOL,official_leaderboard_score=False,external_judge_api=False)


def self_check():
    """先验正反例：选择、精度、列表、单位、公式及格式；不依赖Benchmark输出。"""
    cases=[]
    def add(name,row,text,want,status=None):cases.append((name,row,text,want,status))
    choice=dict(question_type='choice',gold_choice_letters=['B'],valid_choice_letters=['A','B','C','D'])
    integer=dict(question_type='free_form',gold='1000',answer_type='integer',unit=None)
    floating=dict(question_type='free_form',gold='1.2',answer_type='float',precision=1,unit=None)
    formula=dict(question_type='free_form',gold=r'2\sqrt{3}',answer_type='inferred',unit=None)
    add('选项正确',choice,'reason\nFINAL_ANSWER: B',True)
    add('选项错误',choice,'FINAL_ANSWER: A',False)
    add('不从推理捞答案',choice,'The answer is B',False,'format_error')
    add('最后一行之外不给分',choice,'FINAL_ANSWER: B\nextra',False,'format_error')
    add('越界选项',choice,'FINAL_ANSWER: E',False,'format_error')
    add('多选集合不依赖顺序',dict(choice,multi_select=True,gold_choice_letters=['A','C']),'FINAL_ANSWER: C,A',True)
    add('多选不能多猜',dict(choice,multi_select=True,gold_choice_letters=['A','C']),'FINAL_ANSWER: A,B,C',False)
    add('千分位',integer,'FINAL_ANSWER: 1,000',True)
    add('不截掉整数小数部分',integer,'FINAL_ANSWER: 1000.9',False)
    add('等价分数',dict(integer,gold='0.5'),'FINAL_ANSWER: 1/2',True)
    add('浮点精度',floating,'FINAL_ANSWER: 1.24',True)
    add('浮点越界',floating,'FINAL_ANSWER: 1.26',False)
    add('half_even固定',floating,'FINAL_ANSWER: 1.25',True)
    add('列表顺序',dict(integer,gold='[1,2]',answer_type='list'),'FINAL_ANSWER: [2,1]',False)
    add('列表精确',dict(integer,gold='[1,2]',answer_type='list'),'FINAL_ANSWER: [1,2]',True)
    add('列表不可合并成数',integer,'FINAL_ANSWER: 1,2',None,'unresolved')
    add('根式等价',formula,r'FINAL_ANSWER: \sqrt{12}',True)
    add('根式不等',formula,r'FINAL_ANSWER: \sqrt{13}',False)
    add('单位换算',dict(integer,gold='1000',unit='g'),'FINAL_ANSWER: 1 kg',True)
    add('单位不能忽略',dict(integer,gold='1000',unit='g'),'FINAL_ANSWER: 1000 kg',False)
    add('不借单位猜答案',dict(formula,gold='2 m'),'FINAL_ANSWER: 2',None,'unresolved')
    add('方向不能忽略',dict(formula,gold='S 23.5 ° W'),'FINAL_ANSWER: N 23.5 ° W',None,'unresolved')
    add('不执行代码',formula,'FINAL_ANSWER: __import__("os")',None,'unresolved')
    add('不把多项猜测当答案',integer,'FINAL_ANSWER: 1000 or 2000',None,'unresolved')
    add('零分母',integer,'FINAL_ANSWER: 1/0',None,'unresolved')
    results=[]
    for name,row,text,want,status in cases:
        actual=score(row,text)
        assert actual['correct'] is want,(name,actual)
        assert status is None or actual['score_status']==status,(name,actual)
        results.append(dict(name=name,passed=True))
    return dict(passed=True,n=len(results),cases=results,protocol=PROTOCOL)
