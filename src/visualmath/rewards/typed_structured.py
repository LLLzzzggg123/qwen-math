"""本轮独立评分器：类型先于数学等价；不修改历史 structured.py 的判分。

奖励仍来自指定字段。二进制/循环节不经过通用数字解析；事实仅在
source=image 时进入视觉奖励。未知表达式采用规范化精确匹配，不猜测语义。
"""
from __future__ import annotations

import json
import re

from src.visualmath.rewards.structured import field, normal, equivalent, expression, unique_object


def infer_type(gold, explicit=None):
    """给冻结标签指定有限类型；矩阵/区间等不交给普通标量解析。"""
    if explicit:
        return explicit
    text = str(gold).strip()
    if re.fullmatch(r'[01]+_2', text):
        return 'base_n_string'
    if any(c in text for c in '[]') or 'inf' in text or ' U ' in text:
        return 'interval_exact'
    if text.startswith('(('):
        return 'matrix'
    if text.startswith('(') and text.endswith(')') and ',' in text:
        return 'tuple'
    if re.search(r'[<>=!]', text):
        return 'relation_exact'
    try:
        expression(text)
        return 'expression'
    except (ValueError, TypeError, SyntaxError, OverflowError, ZeroDivisionError):
        return 'text_exact'


def split_container(text):
    """在顶层逗号分割元组/矩阵，不让嵌套括号改变维度和顺序。"""
    text = normal(text)
    if not (text.startswith('(') and text.endswith(')')):
        raise ValueError('需要括号容器')
    parts, start, depth = [], 1, 0
    for i in range(1, len(text)-1):
        if text[i] == '(':
            depth += 1
        elif text[i] == ')':
            depth -= 1
        elif text[i] == ',' and depth == 0:
            parts.append(text[start:i]); start = i+1
        if depth < 0:
            raise ValueError('不平衡的容器')
    parts.append(text[start:-1])
    if depth or not 1 <= len(parts) <= 8 or any(not p for p in parts):
        raise ValueError('容器维度或括号错误')
    return parts


def typed_equal(prediction, gold, kind, unordered=False, unit=None):
    """返回(正确,判分方法)；已知语义类型必须使用其专用验证规则。"""
    if prediction is None or len(str(prediction)) > 2048:
        return False, 'missing_or_oversized'
    p, g = str(prediction).strip(), str(gold).strip()
    if kind == 'digit_string':
        return p == g, 'digit_string_exact'
    if kind == 'base_n_string':
        # 只接受同一进制的位串；不把十进制220或110111002当成二进制答案。
        def binary(s):
            s = normal(s).replace('_{2}', '_2').replace('_{(2)}', '_2')
            m = re.fullmatch(r'([01]+)(?:_2)?', s)
            return int(m.group(1), 2) if m else None
        a, b = binary(p), binary(g)
        return a is not None and a == b, 'binary_digits'
    if kind in ('tuple', 'matrix'):
        try:
            ps, gs = split_container(p), split_container(g)
            if len(ps) != len(gs):
                return False, 'container_dimension'
            if unordered and kind == 'tuple':
                remaining = list(ps)
                for target in gs:
                    found = next((i for i, x in enumerate(remaining)
                                  if typed_equal(x, target, infer_type(target))[0]), None)
                    if found is None:
                        return False, 'unordered_elements'
                    remaining.pop(found)
                return True, 'unordered_elements'
            return all(typed_equal(a, b, infer_type(b))[0] for a, b in zip(ps, gs)), 'ordered_elements'
        except (ValueError, RecursionError):
            return False, 'container_parse_failed'
    if kind == 'expression':
        # Python接受1_000一类数字字面量，但本实验从不允许下划线混入标量。
        if '_' in p or '_' in g:
            return False, 'underscore_rejected'
        if unit == 'degree':
            p = p.replace(r'^{\circ}', '').replace(r'^\circ', '').replace(r'\circ', '')
            p = re.sub(r'(?:°|degrees?)$', '', p, flags=re.I).strip()
        return equivalent(p, g, unordered), 'bounded_symbolic_or_numeric'
    return normal(p) == normal(g), kind


def assess(completion, labels):
    """分开记录数学、选项、图片事实、格式覆盖率，标准值不进入生成输入。"""
    if isinstance(labels, str):
        labels = json.loads(labels)
    answer = field(completion, 'MATH_ANSWER')
    kind = labels['math_answer_type']
    candidates = [labels['math_gold']] + labels.get('math_aliases', [])
    math_ok = any(typed_equal(answer, g, kind, labels.get('math_unordered', False))[0]
                  for g in candidates)
    option = field(completion, 'IMAGE_CHOICE')
    image_gold = labels.get('image_choice_gold')
    image_ok = (option is not None and option.upper() == image_gold) if image_gold else None
    inner = (float(math_ok) + float(image_ok))/2 if image_gold else float(math_ok)
    raw = field(completion, 'VISUAL_FACTS')
    try:
        values = json.loads(raw, object_pairs_hook=unique_object) if raw else {}
        if not isinstance(values, dict):
            values = {}
    except (ValueError, TypeError, RecursionError):
        values = {}
    facts, methods = {}, {}
    for fact in labels['visual_facts']:
        value = values.get(fact['key'])
        valid = type(value) in (str, int, float)
        ok, method = typed_equal(str(value) if valid else None, fact['value'],
                                 fact['value_type'], unit=fact.get('unit'))
        facts[fact['key']] = bool(valid and ok)
        methods[fact['key']] = method
    eligible = [f for f in labels['visual_facts'] if f['source'] == 'image']
    answered = sum(type(values.get(f['key'])) in (str, int, float) for f in eligible)
    correct = sum(facts[f['key']] for f in eligible)
    return dict(inner_reward=inner, visual_reward=correct/len(eligible) if eligible else 0.,
                math_correct=math_ok, image_correct=image_ok, fact_correct=facts,
                math_parsed=answer is not None, image_parsed=option is not None,
                facts_parsed=bool(values), parsed_math=answer, parsed_image=option,
                math_answer_type=kind, fact_methods=methods,
                eligible_image_facts=len(eligible), image_facts_answered=answered,
                image_facts_correct=correct, image_fact_coverage=answered/len(eligible) if eligible else None,
                image_fact_conditional_accuracy=correct/answered if answered else None,
                unknown_fact_keys=sorted(set(values)-{f['key'] for f in labels['visual_facts']}))
