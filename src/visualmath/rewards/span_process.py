"""有原文坐标的有限过程检查器；只奖励已标注题型，不充当通用证明器。

规格记录可信条件、规则及关键量；回答必须实际写出算式或实体关系。
评分器从不补写标准推导，不用最终选项反推过程，不把未知写法判错。
P1/P2读取同一个S/E结果；旧离线原型及历史奖励保持原样。
"""
from __future__ import annotations

import ast
import functools
import json
import re
from collections import Counter

import sympy as sp


def norm_with_positions(text):
    """保守规范LaTeX，同时保存每个新字符对应的原文区间（Unicode字符坐标）。"""
    s = text
    positions = [(i, i+1) for i in range(len(s))]

    def sub(pattern, replacement, flags=0):
        """替换字符映射到被替换的整个原片段，不伪造逐字符精度。"""
        nonlocal s, positions
        for m in reversed(list(re.finditer(pattern, s, flags))):
            value = replacement(m) if callable(replacement) else replacement
            a, b = m.span()
            span = (positions[a][0], positions[b-1][1])
            s = s[:a]+value+s[b:]
            positions[a:b] = [span]*len(value)

    sub(r'\\(?:dfrac|tfrac)', r'\frac')
    sub(r'\\(?:left|right|bigl|bigr|displaystyle|,|;|!|quad|qquad)', '')
    sub(r'\\(?:begin|end)\{[^{}]*\}', '\n')
    sub(r'\\\\', '\n')
    # 只展开有限深度的花括号，拒绝未支持命令，绝不eval。
    for _ in range(8):
        before=s
        sub(r'\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}',lambda m:'(('+m[1]+')/('+m[2]+'))')
        sub(r'\\frac\s*([0-9a-z])\s*\{([^{}]*)\}',lambda m:'(('+m[1]+')/('+m[2]+'))')
        sub(r'\\frac\s*([0-9a-z])\s*([0-9a-z])',lambda m:'(('+m[1]+')/('+m[2]+'))')
        sub(r'\\(?:binom)\s*\{([^{}]*)\}\s*\{([^{}]*)\}',lambda m:'choose('+m[1]+','+m[2]+')')
        sub(r'\{(\d+)\s*\\choose\s*(\d+)\}',lambda m:'choose('+m[1]+','+m[2]+')')
        sub(r'\\sqrt\s*\{([^{}]*)\}',lambda m:'sqrt('+m[1]+')')
        sub(r'\\(?:boxed|textbf|mathbf|mathrm|operatorname|text|overline)\s*\{([^{}]*)\}',lambda m:m[1])
        sub(r'\^\s*\{([^{}]*)\}',lambda m:'^('+m[1]+')')
        if s==before:break
    sub(r'\\(?:cdot|times)', '*')
    sub(r'\\pi\b', 'pi')
    sub(r'\\angle\s*', 'angle')
    sub(r'∠\s*', 'angle')
    sub(r'\^\s*\\(?:circ|degree)|\\(?:circ|degree)|°', '')
    sub(r'\\(?:neq|ne|pm|approx)\b', ' ? ')
    sub(r'\^\s*(?=[=,.;\s]|$)', '')
    sub(r'\\(?:implies|Rightarrow|therefore|because)', ' therefore ')
    sub(r'\\(?:geq|ge|leq|le)', ' ? ')  # 不把不等号悄悄变成等号。
    sub(r'−|–', '-')
    sub(r'×|·', '*')
    sub(r'\$|&|\{|\}', '')
    sub(r'\\%|%', '/100')
    sub(r'\*\*', '^')
    return s, positions


def normalized(text):
    """无坐标的同一规范器，供可信标注公式使用。"""
    return norm_with_positions(str(text))[0]


def math_text(text):
    """为AST增加显式乘号；只接受短表达式、单字母变量及白名单函数。"""
    text=normalized(text).strip().replace(' ', '')
    angles=list(dict.fromkeys(re.findall(r'angle[A-Z]{1,3}',text)))
    if len(angles)>8:raise ValueError('角实体预算')
    for i,name in enumerate(angles):text=text.replace(name,chr(0x3b1+i))
    text=re.sub(r'(?<=[0-9)])(?=[α-θ])','*',text)
    text=re.sub(r'(?<=[α-θ])(?=[0-9(])','*',text)
    text=re.sub(r'(\d+)!',r'fact(\1)',text)
    text=text.replace('^','**')
    text=re.sub(r'(?<=\d)(?=[a-z(])','*',text)
    text=re.sub(r'(?<=\))(?=[0-9a-z(])','*',text)
    text=re.sub(r'(?<=[a-z])(?=\d)', '*',text)
    text=re.sub(r'([a-z])\(',r'\1*(',text)
    for fn in ['sqrt','choose','fact']:
        text=text.replace(fn[:-1]+fn[-1]+'*(',fn+'(')
    # 单字母相邻表示乘法；函数名在这里临时保护。
    for name,tag in [('sqrt','Q'),('choose','W'),('fact','Z'),('pi','P')]:
        text=text.replace(name,tag)
    text=re.sub(r'(?<=[a-z])(?=[a-z])','*',text)
    for name,tag in [('sqrt','Q'),('choose','W'),('fact','Z'),('pi','P')]:
        text=text.replace(tag,name)
    for i,name in enumerate(angles):text=text.replace(chr(0x3b1+i),name)
    if len(text)>240 or not re.fullmatch(r'[A-Za-z0-9.+*/(),\-]*',text):
        raise ValueError('表达式超出白名单/长度')
    return text


@functools.lru_cache(maxsize=8192)
def expression(text):
    """AST逐节点转换成精确SymPy对象；限制幂、阶乘、节点和整数规模。"""
    tree=ast.parse(math_text(text),mode='eval')
    if len(list(ast.walk(tree)))>100:raise ValueError('AST预算')
    def read(node):
        if isinstance(node,ast.Expression):return read(node.body)
        if isinstance(node,ast.Constant) and type(node.value) in [int,float]:
            if abs(node.value)>10**9:raise ValueError('整数预算')
            return sp.Rational(str(node.value))
        if isinstance(node,ast.Name) and (len(node.id)==1 or node.id=='pi' or re.fullmatch(r'angle[A-Z]{1,3}',node.id)):
            return sp.pi if node.id=='pi' else sp.Symbol(node.id)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return read(node.operand)*(1 if isinstance(node.op,ast.UAdd) else -1)
        if isinstance(node,ast.BinOp):
            a,b=read(node.left),read(node.right)
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if isinstance(node.op,ast.Div):
                if b==0:raise ValueError('零分母')
                return a/b
            if isinstance(node.op,ast.Pow) and not b.free_symbols and abs(b)<=12:return a**b
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            args=[read(a) for a in node.args]
            if node.func.id=='sqrt' and len(args)==1:return sp.sqrt(args[0])
            if node.func.id in ['fact','choose'] and all(a.is_Integer and 0<=a<=60 for a in args):
                if node.func.id=='fact' and len(args)==1:return sp.factorial(args[0])
                if node.func.id=='choose' and len(args)==2:return sp.binomial(*args)
        raise ValueError('不支持AST节点')
    result=read(tree)
    if result.has(sp.zoo,sp.nan,sp.oo,-sp.oo):raise ValueError('非有限数学量')
    return result


@functools.lru_cache(maxsize=8192)
def equal(a,b):
    """只做有界精确代数等价，不对近似数值任意放宽。"""
    try:return sp.cancel(expression(a)-expression(b))==0
    except (ValueError,TypeError,SyntaxError,ArithmeticError):return False


@functools.lru_cache(maxsize=8192)
def signature(text):
    """保留算术操作数，不把任意同值恒等式当成题目中的指定运算。"""
    tree=ast.parse(math_text(text),mode='eval')
    def walk(n):
        if isinstance(n,ast.Expression):return walk(n.body)
        if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Mult)):
            kind=type(n.op);nodes=[]
            def collect(x):
                if isinstance(x,ast.BinOp) and type(x.op)==kind:collect(x.left);collect(x.right)
                else:nodes.append(walk(x))
            collect(n)
            return (kind.__name__,tuple(sorted(nodes,key=str)))
        if isinstance(n,ast.Constant):return ('number',str(sp.Rational(str(n.value))))
        if isinstance(n,ast.Name):return ('name',n.id)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub) and isinstance(n.operand,ast.Constant):
            return ('number',str(-sp.Rational(str(n.operand.value))))
        if isinstance(n,ast.UnaryOp):return(type(n.op).__name__,walk(n.operand))
        if isinstance(n,ast.BinOp):return(type(n.op).__name__,walk(n.left),walk(n.right))
        if isinstance(n,ast.Call):return('call',n.func.id,tuple(walk(x) for x in n.args))
        raise ValueError('未知结构')
    return walk(tree)


def source_span(text,positions,a,b):
    """返回原文精确切片；所有导出证据均可用text[start:end]重新验证。"""
    start=positions[a][0];end=positions[b-1][1]
    return dict(start=start,end=end,text=text[start:end])


def relation_candidates(text):
    """切取等式链，保留完整原句坐标；不解析选择列表或最终答案字段。"""
    s,positions=norm_with_positions(text)
    candidates=[];unknown=0
    # 定位等号左右的数学片段，字母串只允许单变量/angle实体/白名单函数。
    token=r'(?:angle\s*[A-Z]{1,3}|sqrt|choose|fact|pi|[A-Za-z]|\d+(?:\.\d+)?|[+*/^(),\-])'
    pattern=re.compile(r'(?P<lhs>'+token+r'(?:\s*'+token+r')*)\s*=\s*(?P<rhs>'+token+r'(?:\s*'+token+r')*)')
    for line in re.finditer(r'[^\n]+',s):
        if any(x in line[0] for x in ['FINAL_ANSWER:','VISUAL_FACTS:','MATH_ANSWER:','IMAGE_CHOICE:']):continue
        # 单个行只保留长度有限的等式。token串前后的普通英语由边界清理。
        for em in re.finditer('=',line[0]):
            if len(candidates)>=160:break
            mid=line.start()+em.start()
            left=s[line.start():mid];right=s[mid+1:line.end()]
            # 数学片段不能吞掉叙述英语；仅在分隔后的最后/第一个合法数学串上识别。
            left=left.rsplit('=',1)[-1]
            left=re.split(r'(?i)\b(?:so|get|have|is|then|therefore|gives|find|since|and|or|thus|where|that|becomes|hence|implies)\b|[:;]',left)[-1]
            depth=0;cut=0
            for k,char in enumerate(left):
                if char=='(':depth+=1
                if char==')':depth-=1
                if char==',' and depth==0:cut=k+1
            left=left[cut:]
            words=[m for m in re.finditer(r'[A-Za-z]{2,}',left)
                   if m[0] not in ['sqrt','choose','fact','pi'] and not re.fullmatch(r'angle[A-Z]{1,3}',m[0])]
            if words:left=left[words[-1].end():]
            left=left.strip()
            # 从后往前扩展，选择最长可解析表达式或角实体。
            rhs_parts=re.split(r'(?i)\b(?:so|and|or|thus|therefore|which|is|since|hence)\b|[;:]|(?<!\d)\.(?!\d)',right)[0]
            lhs_options=[]
            for m in re.finditer(r'(?<![A-Za-z])(?:angle\s*[A-Z]{1,3}|sqrt|choose|fact|pi|[A-Za-z]|\d+|\()',left):
                start=m.start()
                if start and left[start-1] in '-+':start-=1
                v=left[start:].strip()
                if len(v)<=240:lhs_options.append(v)
            lhs=next((v for v in lhs_options if re.fullmatch(r'angle\s*[A-Z]{1,3}',v) or _valid_expression(v)),None)
            # RHS遇到下一个=时保留其左边；尾随普通英语/单位不进入算式。
            rhs_parts=rhs_parts.split('=')[0].strip()
            if '\\' in rhs_parts:
                unknown+=1
                continue  # 未支持LaTeX不能截取一个数字前缀来判错。
            # 叙述和单位不能被拆成变量乘积，例如17 years old不是17*y*e*...。
            word=next((m for m in re.finditer(r'[a-zA-Z]{2,}',rhs_parts)
                       if m[0] not in ['sqrt','choose','fact','pi'] and not re.fullmatch(r'angle[A-Z]{1,3}',m[0])),None)
            if word:rhs_parts=rhs_parts[:word.start()].strip()
            rhs=None
            ends=[len(rhs_parts)]+[m.start() for m in re.finditer(r'\s+|,|(?<=\d)\.(?!\d)',rhs_parts)]
            for end in sorted(set(ends),reverse=True):
                v=rhs_parts[:end].strip(' ,.')
                if v and _valid_expression(v):rhs=v;break
            if lhs is None or rhs is None:unknown+=1;continue
            a=line.start()+s[line.start():mid].rfind(lhs)
            b=mid+1+right.find(rhs)+len(rhs)
            if a<0 or b<=a:raise ValueError('证据坐标错误')
            candidates.append(dict(lhs=lhs,rhs=rhs,span=source_span(text,positions,a,b),
                normalized_start=a,normalized_end=b))
    return candidates,unknown


def _valid_expression(text):
    """解析失败属于unknown，不能因词法错误给E。"""
    try:expression(text);return True
    except (ValueError,SyntaxError,TypeError,ArithmeticError,RecursionError):return False


def context_evidence(text,pattern,end,start=0):
    """返回真实写出的规则/依据，不用规格中的证明替换原文。"""
    matches=list(re.finditer(pattern,text[start:end],re.I))
    if not matches:return None
    m=matches[-1];a=start+m.start();b=start+m.end()
    return dict(start=a,end=b,text=text[a:b])


def assess(text,specification):
    """返回S、E、逐步证据和理由；错误只来自被识别关键槽的明确矛盾。"""
    spec=json.loads(specification) if isinstance(specification,str) else specification
    candidates,unknown=relation_candidates(text)
    passed={};details=[];errors=[]
    bindings={sp.Symbol(k):expression(str(v)) for k,v in spec.get('given_bindings',{}).items()}
    # 标注按拓扑顺序，但要求回答中的前提确实出现在结论之前。
    expanded=[]
    for point in spec['checkpoints']:
        expanded.append(point)
        for alternative in point.get('alternatives',[]):
            expanded.append(dict(alternative,id=point['id'],premise_ids=point['premise_ids']))
    for point in expanded:
        accepted=[]
        point_candidates=candidates
        if point['kind']=='text_quantity':
            s,positions=norm_with_positions(text)
            point_candidates=[]
            for match in re.finditer(point['text_regex'],s,re.I):
                point_candidates.append(dict(lhs=point['entity'],rhs=match['value'],
                    span=source_span(text,positions,*match.span()),normalized_start=match.start(),normalized_end=match.end()))
        for candidate in point_candidates:
            lhs,rhs=candidate['lhs'],candidate['rhs'];span=candidate['span']
            try:
                if point['kind']=='arithmetic':
                    matched=any(signature(lhs)==signature(v) for v in point['expressions'])
                elif point['kind']=='equation':
                    matched=any(equal(lhs,v) for v in point['lhs'])
                    if not matched and any(equal(rhs,v) for v in point['lhs']):
                        lhs,rhs=rhs,lhs
                        matched=True
                elif point['kind']=='text_quantity':matched=True
                else:
                    matched=bool(re.fullmatch(point['entity_regex'],re.sub(r'\s+','',lhs),re.I))
            except (ValueError,SyntaxError,TypeError,ArithmeticError):matched=False
            if not matched:continue
            parent_ids=point.get('parents',[])
            parents=[passed.get(p) for p in parent_ids]
            parent_ok=all(p is not None and p['span']['start']<span['start'] for p in parents)
            # 依据允许在当前句或前文；存在原文证据才检查数学，未覆盖表达返回unknown。
            sentence_start=max(text.rfind('\n',0,span['start']),text.rfind('.',0,span['start']))+1
            basis=context_evidence(text,point.get('basis_regex',r'(?!)'),span['end'],
                sentence_start if point.get('basis_scope')=='sentence' else 0)
            # 显式写出两个角之间的关系也可作为依据，但适用关系必须在该题人工规格中。
            rhs_symbols=expression(rhs).free_symbols
            if (basis is None and point['kind']=='quantity' and lhs.replace(' ','').startswith('angle')
                and rhs_symbols and all(x in bindings for x in rhs_symbols)):
                basis=span
            if not parent_ok or basis is None:
                accepted.append(dict(status='unknown',reason='未找到已验证前提或原文规则依据',**candidate))
                continue
            expected=point['rhs'] if point['kind']=='equation' else point['expected_expression']
            # 同一左边出现的恒等变形（x+6+8=x+14）并不是错误建模。
            if point['kind']=='equation' and equal(lhs,rhs):
                accepted.append(dict(status='unknown',reason='恒等变形没有建立所需题目关系，不作为错误',**candidate))
                continue
            try:
                result=expression(rhs).subs(bindings)
                target=expression(expected).subs(bindings)
                if result.free_symbols-target.free_symbols:
                    accepted.append(dict(status='unknown',reason='结论仍有未消去变量/单位，不能确认为数学错误',**candidate))
                    continue
            except (ValueError,TypeError,SyntaxError,ArithmeticError):continue
            correct=sp.cancel(result-target)==0
            if point.get('expected_unit'):
                unit_match=re.match(r'[\s$}]*\b(cm|mm|m)\b',text[span['end']:span['end']+18])
                if unit_match:
                    scale={'m':sp.Integer(1),'cm':sp.Rational(1,100),'mm':sp.Rational(1,1000)}
                    correct=sp.cancel(result*scale[unit_match[1]]-expression(expected)*scale[point['expected_unit']])==0
            # 否定、引用待检验猜测与未结束推理不自动判成明确错误。
            prefix=text[sentence_start:span['start']]
            hypothetical=bool(re.search(r'(?i)\b(?:if|suppose|assume|incorrect|wrong|not|cannot|check whether|try)\b',prefix))
            item=dict(checkpoint=point['id'],status='verified' if correct else 'incorrect',
                rule=point['rule'],entities=point.get('entities',[]),trusted_premises=point['premise_ids'],
                parent_evidence=[p['span'] for p in parents if p],basis_span=basis,
                expected=expected,lhs_checked=lhs,rhs_checked=rhs,evaluated_claim=str(result),
                reason='可信条件、规则、原文结论通过' if correct else '原文关键等式与该规则的精确结果矛盾',**candidate)
            if hypothetical and not correct:
                item.update(status='unknown',reason='条件/试探/否定语境，不能确认模型断言错误')
            # 根候选列表不等于最终选根；拒绝将“y=11或y=-1”中的合法候选误罚。
            nearby=text[max(sentence_start,span['start']-30):span['end']+35]
            if not correct and re.search(r'\bor\b|\\pm|±|或',nearby,re.I):
                item.update(status='unknown',reason='候选根/分支列表，尚非最终选择')
            accepted.append(item)
            if item['status']=='verified' and point['id'] not in passed:
                passed[point['id']]=item
                if point['kind']=='quantity':
                    name=re.sub(r'\s+','',lhs)
                    if re.fullmatch(r'angle[A-Z]{1,3}',name):
                        bindings[sp.Symbol(name)]=expression(expected)
                        bindings[sp.Symbol('angle'+name[5:][::-1])]=expression(expected)
            if item['status']=='incorrect':errors.append(item)
        for detail in accepted:
            detail.setdefault('checkpoint',point['id']);detail.setdefault('rule',point['rule'])
            detail.setdefault('entities',point.get('entities',[detail['lhs']]))
            detail.setdefault('trusted_premises',point['premise_ids'])
        details.extend(accepted)
    # 明确纠错只认可同实体、同关键槽后续正确且紧邻明确撤回用语；没有额外纠错奖励。
    active=[]
    for error in errors:
        later=[d for d in details if d.get('checkpoint')==error['checkpoint'] and d['status']=='verified'
               and d['span']['start']>error['span']['end']]
        correction=next((d for d in later if re.search(r'(?i)(?:correction|correcting|previous.{0,25}(?:wrong|incorrect)|instead|recalculat|mistake|更正|纠正|算错)',
            text[max(error['span']['end'],d['span']['start']-200):d['span']['start']])),None)
        if correction:error['retracted_by']=correction['span']
        else:active.append(error)
    weight=sum(p.get('weight',1.) for p in spec['checkpoints'])
    coverage=sum(p.get('weight',1.) for p in spec['checkpoints'] if p['id'] in passed)/weight
    recognized={ (d['span']['start'],d['span']['end']) for d in details }
    return dict(S=coverage,E=float(bool(active)),passed_checkpoints=list(passed),
        checkpoint_count=len(spec['checkpoints']),steps=details,critical_errors=active,
        first_error=min((d['span']['start'] for d in active),default=None),
        extracted_relations=len(candidates),recognized_relations=len(recognized),
        unknown_relations=unknown+len(candidates)-len(recognized),
        status='checked' if recognized else 'unknown',schema='span-process-v2',
        limitations='有限模板覆盖；unknown不等于数学错误；S/E不是通用证明判定')
