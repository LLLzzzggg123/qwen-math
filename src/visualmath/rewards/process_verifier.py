"""有限题型的过程奖励原型：检查推导依据，不解析任意自然语言证明。

只用于离线验收，不注册到ms-swift。事实由逐图复核的spec提供，生成的steps
只能引用事实或先前已验证步骤。固定检查点限制奖励上限，重复/无关步骤不加分。
"""
from __future__ import annotations

import copy
import re

import sympy as sp

from src.visualmath.rewards.structured import expression
from src.visualmath.rewards.typed_structured import typed_equal,infer_type


class Unsupported(ValueError):
    """目前没有实现的数学规则；与明确推导错误分开记录。"""


def number(text):
    """调用有AST/幂/长度预算的现有解析器，增加明确的变量别名f。"""
    if not isinstance(text, (str, int, float)) or isinstance(text, bool):
        raise ValueError('表达式必须为短字符串或数值')
    text=str(text)
    if '_' in text or re.search(r'\bt\b',text):
        raise ValueError('不允许下划线或内部保留变量t')
    # 旧解析器未含变量f，本原型在独立模块中映射到保留的t，再还原。
    out=expression(re.sub(r'\bf\b','t',text))
    return out.xreplace({sp.Symbol('t'):sp.Symbol('f')})


def same_number(a,b):
    """本原型使用精确等价；不把接近数值或真假关系当作推理证明。"""
    try:
        return sp.cancel(number(a)-number(b))==0
    except (ValueError,SyntaxError,TypeError,OverflowError,ZeroDivisionError):
        return False


def equation(atom):
    """取得有界方程残差，绝不eval模型输出。"""
    if atom.get('type')!='equation':
        raise ValueError('需要方程前提')
    return number(atom['lhs'])-number(atom['rhs'])


def equal_atom(a,b):
    """数值/方程允许等价写法；实体、单位、结构和解集合仍须一致。"""
    if not isinstance(a,dict) or not isinstance(b,dict) or a.get('type')!=b.get('type'):
        return False
    kind=a['type']
    if kind in ['value','angle']:
        meta=[k for k in set(a)|set(b) if k!='value']
        return all(a.get(k)==b.get(k) for k in meta) and same_number(a.get('value'),b.get('value'))
    if kind=='equation':
        if a.get('scope','equation')!=b.get('scope','equation'):
            return False
        try:
            x,y=equation(a),equation(b)
            if x==y==0:return True
            if x==0 or y==0:return False
            ratio=sp.cancel(x/y)
            return not ratio.free_symbols and ratio.is_finite is True and ratio!=0
        except (ValueError,TypeError,SyntaxError,ZeroDivisionError):return False
    if kind=='solutions':
        left,right=a.get('rows',[]),b.get('rows',[])
        if len(left)!=len(right):return False
        remaining=list(right)
        for row in left:
            index=next((i for i,r in enumerate(remaining) if set(row)==set(r) and
                        all(same_number(row[k],r[k]) for k in row)),None)
            if index is None:return False
            remaining.pop(index)
        return True
    if kind=='answer':
        return typed_equal(a.get('value'),b.get('value'),infer_type(b.get('value','')))[0]
    if kind=='equation_bundle':
        if a.get('domains',[])!=b.get('domains',[]):return False
        left,right=a.get('equations',[]),b.get('equations',[])
        return len(left)==len(right) and all(equal_atom(x,y) for x,y in zip(left,right))
    return a==b


def value(name,v):
    """构造带数学含义的标量，避免无关恒等式冒充目标量。"""
    return dict(type='value',name=name,value=str(v))


def angle(points,v):
    """三个顶点的角保留顶点顺序，统一以度为单位。"""
    return dict(type='angle',points=list(points),value=str(v),unit='degree')


def one(parents,kind):
    """要求一份明确类型前提，防止漏引或一槽多猜。"""
    found=[p for p in parents if p.get('type')==kind]
    if len(found)!=1:raise ValueError('需要且仅需要一个'+kind+'前提')
    return found[0]


def arc_component(order,start,end,vertex):
    """判断点位于弦两端所分的哪段开弧；位置来自审阅标注，不根据图片比例猜。"""
    if len(set(order))!=len(order) or any(p not in order for p in [start,end,vertex]):
        raise ValueError('同圆或点位置前提不完整')
    if vertex in [start,end]:raise ValueError('圆周角顶点不能是弦端点')
    a,b,v=(order.index(x) for x in [start,end,vertex])
    return (v-a)%len(order)<(b-a)%len(order)


def derive(rule,parents,args):
    """只执行有限的数学推导规则，返回由前提唯一决定的结论。"""
    if rule=='arithmetic_identity':
        a,b=number(args['lhs']),number(args['rhs'])
        if a.free_symbols or b.free_symbols or sp.cancel(a-b)!=0:raise ValueError('算术恒等式不成立')
        return dict(type='identity',lhs=args['lhs'],rhs=args['rhs'])
    if rule=='diameter_right':
        c=one(parents,'circle');p=args['points']
        if set([p[0],p[2]])!=set(c['diameter']) or p[1] not in c['order']:
            raise ValueError('缺少直径或圆上点条件')
        return angle(p,90)
    if rule=='same_chord_angle':
        c=one(parents,'circle');a=one(parents,'angle');p=args['points'];q=a['points']
        if a.get('unit')!='degree' or set([p[0],p[2]])!=set([q[0],q[2]]):
            raise ValueError('角的实体/单位/对应弦不同')
        if arc_component(c['order'],p[0],p[2],p[1])!=arc_component(c['order'],p[0],p[2],q[1]):
            raise ValueError('顶点位于不同弧，不能直接使用相等关系')
        return angle(p,a['value'])
    if rule=='triangle_remaining':
        if len(parents)!=2 or any(p.get('type')!='angle' or p.get('unit')!='degree' for p in parents):
            raise ValueError('需要同一三角形的两个角')
        p=args['points'];vertices=set(p)
        if len(vertices)!=3 or any(set(a['points'])!=vertices for a in parents):
            raise ValueError('不是同一三角形')
        if len({a['points'][1] for a in parents}|{p[1]})!=3:
            raise ValueError('角顶点重复或错配')
        v=180-sum(number(a['value']) for a in parents)
        if not 0<v<180:raise ValueError('三角形角度范围错误')
        return angle(p,v)
    if rule=='inscribed_to_central':
        c=one(parents,'circle');a=one(parents,'angle');p=args['points'];q=a['points']
        if p[1]!=c['center'] or set([p[0],p[2]])!=set([q[0],q[2]]):
            raise ValueError('中心或对应弧实体不同')
        direction=c['minor_arc_direction']
        if set(direction)!=set([p[0],p[2]]) or arc_component(c['order'],*direction,q[1]):
            raise ValueError('缺少圆周角截取小弧的位置前提')
        v=2*number(a['value'])
        if not 0<v<180:raise ValueError('不是本规则支持的小圆心角')
        return angle(p,v)
    if rule=='radii_base_angle':
        c=one(parents,'circle');a=one(parents,'angle');p=args['points'];q=a['points']
        if q[1]!=c['center'] or p[0]!=c['center'] or set(p[1:])!=set([q[0],q[2]]) or any(x not in c['order'] for x in p[1:]):
            raise ValueError('未满足两条半径组成等腰三角形的条件')
        return angle(p,(180-number(a['value']))/2)
    if rule=='binomial_equal':
        f=one(parents,'coin');n=f['n'];k,l=f['equal_counts'];p=sp.Symbol('p')
        if not (1<=n<=12 and 0<=k<l<=n and f['positive_event']):
            raise ValueError('事件/非零概率条件缺失')
        lhs=sp.binomial(n,k)*p**k*(1-p)**(n-k)
        rhs=sp.binomial(n,l)*p**l*(1-p)**(n-l)
        return dict(type='equation',lhs=str(lhs),rhs=str(rhs))
    if rule=='solve':
        equations=[equation(p) for p in parents if p.get('type')=='equation']
        bundles=[p for p in parents if p.get('type')=='equation_bundle']
        for b in bundles:equations.extend(equation(e) for e in b['equations'])
        variables=[sp.Symbol(x) for x in args['variables']]
        if not equations or not 1<=len(variables)<=3 or any(not re.fullmatch('[abdfpxy]',str(x)) for x in variables):
            raise ValueError('方程或变量范围不支持')
        if set().union(*(e.free_symbols for e in equations))-set(variables):
            raise ValueError('方程仍有未处理变量')
        for e in equations:
            poly=sp.Poly(sp.together(e).as_numer_denom()[0],*variables)
            if poly.total_degree()>6 or len(poly.terms())>30:raise ValueError('求解预算超限')
        raw=sp.solve(equations,variables,dict=True)
        if len(raw)>12 or any(set(r)!=set(variables) for r in raw):raise ValueError('解不唯一表示或求解预算超限')
        domains=[p for p in parents if p.get('type')=='domain']+[d for b in bundles for d in b.get('domains',[])]
        rows=[]
        for row in raw:
            if any(v.free_symbols or v.is_real is not True for v in row.values()):continue
            if any(not domain_ok(row,d) for d in domains):continue
            if any(sp.cancel(e.subs(row))!=0 for e in equations):continue
            rows.append({str(k):str(v) for k,v in row.items()})
        return dict(type='solutions',rows=rows)
    if rule=='filter_domain':
        sol=one(parents,'solutions');ds=[p for p in parents if p.get('type')=='domain']
        if not ds:raise ValueError('没有定义域条件')
        return dict(type='solutions',rows=[r for r in sol['rows'] if all(domain_ok({sp.Symbol(k):number(v) for k,v in r.items()},d) for d in ds)])
    if rule=='binomial_probability':
        f=one(parents,'coin');sol=one(parents,'solutions')
        if len(sol['rows'])!=1 or set(sol['rows'][0])!={'p'}:raise ValueError('未获得唯一合法硬币概率')
        p=number(sol['rows'][0]['p']);n=f['n'];k=f['requested_heads']
        if not 0<p<1:raise ValueError('概率范围不正确')
        return value('requested_probability',sp.binomial(n,k)*p**k*(1-p)**(n-k))
    if rule=='fraction_sum':
        v=one(parents,'value')
        if v['name']!='requested_probability':raise ValueError('并非题目所求事件的概率')
        q=number(v['value'])
        if not q.is_Rational:raise ValueError('不是既约有理数')
        return value('answer',q.p+q.q)
    if rule=='linear_combine':
        if len(parents)!=2 or len(args['coefficients'])!=2:raise ValueError('需要两个方程和两个系数')
        cs=[number(v) for v in args['coefficients']]
        if any(v.free_symbols or abs(v)>20 for v in cs) or all(v==0 for v in cs):raise ValueError('无效线性组合')
        return dict(type='equation',lhs=str(sp.expand(sum(c*number(p['lhs']) for c,p in zip(cs,parents)))),
                    rhs=str(sp.expand(sum(c*number(p['rhs']) for c,p in zip(cs,parents)))))
    if rule=='substitute':
        e=one(parents,'equation');subs={}
        for p in parents:
            if p.get('type')=='value' and re.fullmatch('[abdfpxy]',p['name']):subs[sp.Symbol(p['name'])]=number(p['value'])
        if not subs:raise ValueError('无可用已知代入量')
        return dict(type='equation',lhs=str(sp.expand(number(e['lhs']).subs(subs))),rhs=str(sp.expand(number(e['rhs']).subs(subs))))
    if rule=='isolate_expression':
        e=one(parents,'equation');target=number(args['expression']);remainder=sp.expand(equation(e)-target)
        if remainder.free_symbols:raise ValueError('不能由该方程隔离指定表达式')
        return dict(type='equation',lhs=str(target),rhs=str(-remainder))
    if rule=='distance_equation':
        a=one(parents,'distance_data');start=list(map(number,a['start']));end=list(map(number,a['end']))
        return dict(type='equation',lhs=str(sp.expand(sum((x-y)**2 for x,y in zip(start,end)))),rhs=str(number(a['length'])**2))
    if rule=='compose_table':
        f=one(parents,'function_table');table=f['values'];result={}
        for x,y in table.items():
            target=next((v for k,v in table.items() if same_number(k,y)),None)
            if target is not None:result[x]=target
        return dict(type='composed_table',values=result)
    if rule=='graph_product_sum':
        f=one(parents,'composed_table')
        return value('answer',sum(number(x)*number(y) for x,y in f['values'].items()))
    if rule=='additive_integer':
        a=one(parents,'additive');n=args['at'];m=a['known_at']
        if type(n)!=int or not 1<=n<=50 or type(m)!=int or m==0:raise ValueError('只支持可证明的整数倍，不假定任意实数上连续')
        return value('f('+str(n)+')',sp.Rational(n,m)*number(a['known_value']))
    if rule=='imaginary_sum':
        d=one(parents,'complex_sum')
        return dict(type='equation',lhs='+'.join(d['imag_variables']),rhs=d['imag_total'])
    if rule=='sqrt_ratio_square':
        d=one(parents,'sqrt_ratio');q=number(d['equals'])
        if q<0:raise ValueError('两个实数主平方根之比不能为负')
        x=sp.Symbol('x');b=number(d['second_argument'])
        return dict(type='equation_bundle',equations=[dict(type='equation',lhs=str((x+b)/(x-b)),rhs=str(q**2))],
                    domains=[dict(type='domain',var='x',lower=str(b),lower_strict=True)])
    if rule=='partial_fraction_coefficients':
        d=one(parents,'partial_fraction');x,a,b=sp.symbols('x a b');factors=list(map(number,d['factors']))
        if sp.expand(factors[0]*factors[1]-number(d['denominator']))!=0:raise ValueError('分母分解错误')
        residual=sp.Poly(number(d['numerator'])-a*factors[1]-b*factors[0],x)
        return dict(type='equation_bundle',equations=[dict(type='equation',lhs=str(sp.expand(c)),rhs='0') for c in residual.all_coeffs()],
                    domains=[],scope_note='清分母得到多项式恒等式；不能在原有理式的极点直接代入')
    if rule=='clear_denominator_identity':
        d=one(parents,'partial_fraction');a,b=sp.symbols('a b');factors=list(map(number,d['factors']))
        if sp.expand(factors[0]*factors[1]-number(d['denominator']))!=0:raise ValueError('分母分解错误')
        return dict(type='equation',lhs=d['numerator'],rhs=str(sp.expand(a*factors[1]+b*factors[0])),scope='polynomial_identity')
    if rule=='evaluate_polynomial_identity':
        e=one(parents,'equation')
        if e.get('scope')!='polynomial_identity' or args['variable']!='x':raise ValueError('只能在对x成立的多项式恒等式上使用该代入规则')
        v=number(args['at']);x=sp.Symbol('x')
        if v.free_symbols:raise ValueError('代入值必须为确定数值')
        return dict(type='equation',lhs=str(number(e['lhs']).subs(x,v)),rhs=str(number(e['rhs']).subs(x,v)))
    if rule=='evaluate_original_rational':
        d=one(parents,'partial_fraction');x=sp.Symbol('x');v=number(args['at'])
        denominator=number(d['denominator']).subs(x,v)
        if denominator==0:raise ValueError('原有理式在该点分母为0，禁止直接代入')
        return value('original_lhs_at_'+str(v),number(d['numerator']).subs(x,v)/denominator)
    if rule=='sequence_sum_equation':
        d=one(parents,'arithmetic_sequence');a=sp.Symbol('x');n=d['count'];gap=number(d['gap'])
        if type(n)!=int or not 1<=n<=20 or gap<=0:raise ValueError('数列范围不支持')
        return dict(type='equation',lhs=str(n*a+gap*n*(n-1)/2),rhs=d['sum'])
    if rule=='enumerate_powers_union':
        d=one(parents,'finite_sample');lo,hi=d['lower'],d['upper']
        if not (1<=lo<=hi<=1000) or any(k not in [2,3,4,6] for k in d['excluded_powers']):raise ValueError('枚举预算超限')
        bad=set()
        for k in d['excluded_powers']:
            b=1
            while b**k<=hi:
                if b**k>=lo:bad.add(b**k)
                b+=1
        return dict(type='excluded_set',values=sorted(bad),sample_bounds=[lo,hi])
    if rule=='power_count':
        d=one(parents,'finite_sample');k=args['power'];lo,hi=d['lower'],d['upper']
        if type(k)!=int or k not in [2,3,6] or not 1<=lo<=hi<=1000:raise ValueError('枚举范围不支持')
        count=0;b=1
        while b**k<=hi:
            count+=int(b**k>=lo);b+=1
        return value('count_power_'+str(k),count)
    if rule=='inclusion_exclusion_counts':
        d=one(parents,'finite_sample');counts={p['name']:number(p['value']) for p in parents if p.get('type')=='value'}
        if d['excluded_powers']!=[2,3] or set(counts)!={'count_power_2','count_power_3','count_power_6'}:
            raise ValueError('需要平方数、立方数及交集六次幂的个数')
        return value('excluded_count',counts['count_power_2']+counts['count_power_3']-counts['count_power_6'])
    if rule=='set_count':
        d=one(parents,'excluded_set')
        return value('excluded_count',len(d['values']))
    if rule=='complement_probability':
        d=one(parents,'finite_sample');lo,hi=d['lower'],d['upper']
        bads=[p for p in parents if p.get('type')=='excluded_set']
        if bads:
            bad=one(parents,'excluded_set')
            if bad['sample_bounds']!=[lo,hi] or len(bad['values'])!=len(set(bad['values'])) or any(not lo<=v<=hi for v in bad['values']):
                raise ValueError('样本空间/重复计数不匹配')
            count=len(bad['values'])
        else:
            bad=one(parents,'value')
            if bad['name']!='excluded_count':raise ValueError('不是所需事件个数')
            count=number(bad['value'])
        if not 0<=count<=hi-lo+1:raise ValueError('事件个数不在样本空间范围内')
        return value('requested_probability',sp.Rational(hi-lo+1-count,hi-lo+1))
    if rule=='answer_query':
        q=one(parents,'query');other=[p for p in parents if p.get('type')!='query']
        if len(other)!=1:raise ValueError('需要一个已验证数学对象')
        obj=other[0]
        if q['mode']=='solution':
            if obj.get('type')!='solutions' or len(obj['rows'])!=1:raise ValueError('尚无唯一合法解')
            row=obj['rows'][0]
            if any(v not in row for v in q['variables']):raise ValueError('所求变量不在解中')
            v=row[q['variables'][0]] if len(q['variables'])==1 else '('+','.join(row[v] for v in q['variables'])+')'
            return dict(type='answer',value=v)
        if q['mode']=='angle':
            if obj.get('type')!='angle' or obj['points']!=q['points']:raise ValueError('角实体不是题目所求')
            return dict(type='answer',value=obj['value'])
        if q['mode']=='named_value':
            if obj.get('type')!='value' or obj['name']!=q['name']:raise ValueError('数学量不是题目所求')
            return dict(type='answer',value=obj['value'])
        if q['mode']=='equation_value':
            if obj.get('type')!='equation':raise ValueError('需要隔离目标量后的方程')
            if not same_number(obj['lhs'],q['expression']) or number(obj['rhs']).free_symbols:raise ValueError('没有隔离题目所求的量')
            return dict(type='answer',value=obj['rhs'])
        raise Unsupported('暂未支持的查询')
    raise Unsupported('未实现的推导规则：'+str(rule))


def domain_ok(row,domain):
    """检查实数区间条件；未提供所需变量时拒绝，不能默默忽略定义域。"""
    key=sp.Symbol(domain['var'])
    if key not in row:return False
    v=row[key]
    if v.is_real is not True:return False
    if 'lower' in domain:
        bound=number(domain['lower'])
        if not bool(v>bound if domain.get('lower_strict') else v>=bound):return False
    if 'upper' in domain:
        bound=number(domain['upper'])
        if not bool(v<bound if domain.get('upper_strict') else v<=bound):return False
    return True


def score_proof(spec,proof):
    """比较表面命中与真正带依赖的过程分，并给出每一步可复核理由。"""
    facts=copy.deepcopy(spec['facts']);verified=dict(facts);claims=dict(facts)
    details=[];seen=set(facts);invalid=set();retracted=set()
    steps=proof.get('steps',[]) if isinstance(proof,dict) else None
    if not isinstance(steps,list) or len(steps)>64:
        return dict(process_reward=0.,verified_checkpoint_coverage=0.,checkpoint_only_reward=0.,
                    status='malformed',steps=[],passed_checkpoints=[False]*len(spec['checkpoints']),
                    active_incorrect_steps=['input'],retracted_steps=[],first_error='input',
                    first_unverified='input',unknown_steps=0,blocked_steps=0)
    raw_claims=[s.get('claim') for s in steps if isinstance(s,dict) and isinstance(s.get('claim'),dict)]
    for step in steps:
        if not isinstance(step,dict):
            details.append(dict(id='malformed',rule=None,status='malformed',reason='步骤必须是JSON对象',local_rule_ok=None));invalid.add('malformed');continue
        sid=step.get('id');rule=step.get('rule');parents=step.get('parents',[])
        info=dict(id=sid,rule=rule,status=None,reason=None,local_rule_ok=None)
        if (not isinstance(sid,str) or sid in seen or not isinstance(parents,list) or
            not all(isinstance(x,str) for x in parents) or not isinstance(step.get('args',{}),dict)):
            info.update(status='malformed',reason='步骤ID重复、覆盖事实或前提格式异常');invalid.add(str(sid));details.append(info);continue
        seen.add(sid)
        points=step.get('args',{}).get('points')
        if points is not None and (not isinstance(points,list) or len(points)!=3 or
                                   not all(isinstance(x,str) for x in points) or len(set(points))!=3):
            info.update(status='malformed',reason='角需要三个不同的顶点');invalid.add(sid);details.append(info);continue
        if rule=='retract':
            target=step.get('args',{}).get('step')
            if target not in invalid:info.update(status='malformed',reason='只能显式撤回此前明确错误的步骤');invalid.add(sid)
            else:retracted.add(target);info.update(status='retracted',reason='已撤回错误，仍需给出新的有效推导')
            details.append(info);continue
        claim=step.get('claim');claims[sid]=claim
        if not isinstance(claim,dict):info.update(status='malformed',reason='缺少结构化数学结论');invalid.add(sid);details.append(info);continue
        # 局部计算诊断可以使用上一步所声称的量，但不为不可信前提发放正式奖励。
        try:
            local=derive(rule,[claims[p] for p in parents],step.get('args',{}))
            info['local_rule_ok']=equal_atom(claim,local)
        except Unsupported:
            info.update(status='unknown',reason='未覆盖的规则；不声称该数学方法错误');details.append(info);continue
        except (KeyError,IndexError,ValueError,TypeError,SyntaxError,ArithmeticError,NotImplementedError):
            local=None
        if any(p not in verified for p in parents):
            info.update(status='blocked',reason='存在未验证、未来或错误的前提引用');details.append(info);continue
        try:
            expected=derive(rule,[verified[p] for p in parents],step.get('args',{}))
            if not equal_atom(claim,expected):raise ValueError('结论不等于规则从这些前提推出的结果')
            verified[sid]=expected;info.update(status='verified',reason='前提、规则适用性和数学结果均通过')
        except Unsupported:
            info.update(status='unknown',reason='未覆盖的数学规则')
        except (KeyError,IndexError,ValueError,TypeError,SyntaxError,ArithmeticError,NotImplementedError) as e:
            info.update(status='incorrect',reason=str(e));invalid.add(sid)
        details.append(info)
    checkpoints=spec['checkpoints'];weights=[c.get('weight',1.) for c in checkpoints]
    passed=[];naive=[]
    for point in checkpoints:
        target=point['claim'];allowed=point['allowed_rules']
        passed.append(any(r['status']=='verified' and r['rule'] in allowed and
                          equal_atom(verified.get(r['id']),target) for r in details))
        naive.append(any(equal_atom(c,target) for c in raw_claims))
    coverage=sum(w*ok for w,ok in zip(weights,passed))/sum(weights)
    naive_score=sum(w*ok for w,ok in zip(weights,naive))/sum(weights)
    active=invalid-retracted
    # 不让先写错误、随后无说明地附上正确答案的链获得满分。
    # 保留正确前缀的部分分；有未撤回明确错误时不允许整条链拿高分。
    reward=min(coverage,0.5) if active else coverage
    return dict(process_reward=reward,verified_checkpoint_coverage=coverage,
        checkpoint_only_reward=naive_score,passed_checkpoints=passed,
        active_incorrect_steps=sorted(active),retracted_steps=sorted(retracted),
        first_error=next((r['id'] for r in details if r['status'] in ['incorrect','malformed']),None),
        first_unverified=next((r['id'] for r in details if r['status'] not in ['verified','retracted']),None),
        unknown_steps=sum(r['status']=='unknown' for r in details),
        blocked_steps=sum(r['status']=='blocked' for r in details),
        status='checked',steps=details)
