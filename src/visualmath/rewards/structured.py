"""可审计的内层解题/读图奖励。只读指定字段，不从长推理中猜答案。

不调用外部裁判；数学表达式先经有限 AST 白名单再构造 SymPy 对象，
绝不对模型输出使用 eval、sympify 或 parse_expr。外层 FINAL_ANSWER 仍用原严格判分。
"""
from __future__ import annotations

import ast
import json
import math
import re

import sympy as sp


def field(text, name):
    """只接受唯一、独占一行的字段；重复字段有歧义，按解析失败处理。"""
    found = re.findall(r'^' + re.escape(name) + r':\s*([^\n\r]*)$', text, re.M)
    return found[0].strip() if len(found) == 1 and len(found[0]) <= 2048 else None


def normal(text):
    """消除无意义的空白/LaTeX展示符号；保留变量、负号、顺序和关系符。"""
    value = str(text).strip().replace('$', '').replace('−', '-').replace('×', '*')
    value = value.replace('\\left', '').replace('\\right', '').replace('\\,', '')
    value = value.replace('\\%', '%').replace('∞', 'inf').replace('\\infty', 'inf')
    return re.sub(r'\s+', '', value).casefold()


def expression(text):
    """解析短小算式；长度/节点/幂/阶乘均有限制，未知函数和任意代码全部拒绝。"""
    value = normal(text).replace('\\pi', 'pi').replace('√', 'sqrt')
    value = re.sub(r'(?<=\d),(?=\d{3}(?:[^\d]|$))', '', value)  # 20,000仅在标量解析中去分组逗号。
    if len(value) > 180 or not value:
        raise ValueError('表达式过长或为空')
    # 仅处理结构简单的常用 LaTeX；不支持的写法按失败统计，不能猜测。
    for _ in range(5):
        previous = value
        value = re.sub(r'\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}', r'((\1)/(\2))', value)
        value = re.sub(r'\\sqrt\{([^{}]+)\}', r'sqrt(\1)', value)
        if value == previous:
            break
    value = value.replace('\\cdot', '*').replace('\\times', '*').replace('^', '**')
    value = value.replace('{', '(').replace('}', ')')
    value = re.sub(r'\bsqrt(\d+)', r'sqrt(\1)', value)
    value = re.sub(r'(\d+)!', r'fact(\1)', value)
    # 常见 2x、2pi、3(x+1)、(x+1)(x-1)；不将任意单词拆成变量。
    value = re.sub(r'(?<=[0-9)])(?=[a-z(])', '*', value)
    value = re.sub(r'\b([xyzabcmnpqkhrdtuvij])(?=\()', r'\1*', value)
    if value.endswith('%'):
        value = '(' + value[:-1] + ')/100'
    tree = ast.parse(value, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 90:
        raise ValueError('表达式节点过多')

    def expansion_budget(node):
        """先用AST估计展开上界，阻止嵌套高次多项式耗尽CPU；不展开模型表达式。"""
        if isinstance(node, ast.BinOp):
            a, b = expansion_budget(node.left), expansion_budget(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)): cost = a + b
            elif isinstance(node.op, (ast.Mult, ast.Div)): cost = a * b
            elif isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant) or type(node.right.value) not in (int, float):
                    raise ValueError('幂必须是有限字面常数')
                power = abs(node.right.value)
                if power > 16: raise ValueError('幂过大')
                cost = a ** math.ceil(power)
            else: cost = 1
            if cost > 128: raise ValueError('展开预算超限')
            return cost
        if isinstance(node, ast.UnaryOp): return expansion_budget(node.operand)
        if isinstance(node, ast.Call):
            for arg in node.args: expansion_budget(arg)
        return 1

    expansion_budget(tree.body)

    def visit(node):
        """递归构造数学对象；禁止属性、索引、字符串、容器、比较和未知名称。"""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 1e15:
                raise ValueError('数值超限')
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name):
            if node.id == 'pi':
                return sp.pi
            if node.id == 'inf':
                return sp.oo
            if len(node.id) == 1 and node.id in 'xyzabcmnpqkhrdtuvij':
                return sp.Symbol(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = visit(node.operand)
            return result if isinstance(node.op, ast.UAdd) else -result
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div) and right != 0: return left / right
            if isinstance(node.op, ast.Pow) and right.is_number and abs(float(right)) <= 16:
                return left ** right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
            arg = visit(node.args[0])
            if node.func.id == 'sqrt': return sp.sqrt(arg)
            if node.func.id == 'abs': return sp.Abs(arg)
            if node.func.id == 'fact' and arg.is_Integer and 0 <= arg <= 30:
                return sp.factorial(arg)
        raise ValueError('不允许的数学语法')

    result = visit(tree.body)
    if result.has(sp.zoo, sp.nan) or sp.count_ops(result) > 60:
        raise ValueError('无效或过于复杂的结果')
    return result


def equivalent(prediction, gold, unordered=False):
    """数值/短公式尝试等价；元组区分顺序，关系式只接受相同表达，不按真假放宽。"""
    if prediction is None:
        return False
    p, g = normal(prediction), normal(gold)
    if not p or len(p) > 200:
        return False
    if p == g:
        return True
    # 比较式/区间/文本只做规范化精确比较，避免把 1>0 当成 7/17>6/25。
    if any(c in g for c in '<>=[]'):
        return False
    if g.startswith('(') and g.endswith(')') and ',' in g:
        if not (p.startswith('(') and p.endswith(')')):
            return False
        ps, gs = p[1:-1].split(','), g[1:-1].split(',')
        if len(ps) != len(gs) or len(ps) > 4:
            return False
        if unordered:
            remaining = list(ps)
            for target in gs:
                index = next((i for i, item in enumerate(remaining) if equivalent(item, target)), None)
                if index is None: return False
                remaining.pop(index)
            return True
        return all(equivalent(x, y) for x, y in zip(ps, gs))
    try:
        a, b = expression(prediction), expression(gold)
        delta = sp.cancel(a - b)
        if delta == 0:
            return True
        if not delta.free_symbols and a.is_finite and b.is_finite:
            return abs(float(delta)) <= 1e-6 * max(1., abs(float(b)))
    except (ValueError, TypeError, SyntaxError, OverflowError, ZeroDivisionError):
        pass
    return False


def unique_object(pairs):
    """JSON重复键不能覆盖旧值；拒绝一槽多猜的奖励投机。"""
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('重复JSON键')
        out[key] = value
    return out


def assess(completion, labels):
    """返回可解释的内层/视觉奖励及解析状态；标签不参与模型生成。"""
    if isinstance(labels, str):
        labels = json.loads(labels)
    answer = field(completion, 'MATH_ANSWER')
    candidates = [labels['math_gold']] + labels.get('math_aliases', [])
    math_ok = any(equivalent(answer, g, labels.get('math_unordered', False)) for g in candidates)
    option = field(completion, 'IMAGE_CHOICE')
    image_gold = labels.get('image_choice_gold')
    image_ok = option is not None and option.upper() == image_gold if image_gold else None
    inner = (float(math_ok) + float(image_ok)) / 2 if image_gold else float(math_ok)
    raw = field(completion, 'VISUAL_FACTS')
    try:
        values = json.loads(raw, object_pairs_hook=unique_object) if raw else {}
        if not isinstance(values, dict): values = {}
    except (ValueError, TypeError, RecursionError):
        values = {}
    fact_correct = {}
    for fact in labels['visual_facts']:
        value = values.get(fact['key'])
        # 容器/布尔值不当作短答案，更不会把多个猜测逐一尝试。
        fact_correct[fact['key']] = (type(value) in (str, int, float) and equivalent(str(value), fact['value']))
    return dict(inner_reward=inner, visual_reward=sum(fact_correct.values()) / len(fact_correct),
                math_correct=math_ok, image_correct=image_ok, fact_correct=fact_correct,
                math_parsed=answer is not None, image_parsed=option is not None,
                facts_parsed=bool(values), parsed_math=answer, parsed_image=option)
