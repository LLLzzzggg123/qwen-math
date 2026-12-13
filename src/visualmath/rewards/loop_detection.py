"""无需额外标签的循环检测；只分析模型生成部分，不判断数学真伪。

保留原word4比例，补充字符长串与局部Token周期。所有区间合并后计数，
首次出现的一个周期不扣分；总惩罚取三者最大值，避免叠加重复扣分。
"""
from __future__ import annotations

DETECTOR_CONFIG = dict(word_ngram=4, same_char_min_span=256,
    char_max_period=16, char_min_span=256, char_min_repeats=8,
    token_max_period=8, token_min_span=256, token_min_repeats=8,
    combination='max', max_raw_penalty=1.0)


def merge_intervals(intervals):
    """合并半开区间；不同周期或重叠循环不会重复计数。"""
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def periodic_intervals(sequence, periods, min_span, min_repeats, ignore_whitespace=False):
    """找精确连续周期；跨度和重复次数同时达标才记入，不使用模糊相似度。

逐周期线性扫描，复杂度O(最大周期×长度)。对于匹配到的区间，
保留第一个周期，把之后的重复覆盖区间交给调用者归一化。
"""
    found = []
    n = len(sequence)
    for period in periods:
        match_start = None
        for i in range(period, n + 1):
            matches = i < n and sequence[i] == sequence[i-period]
            if matches:
                if match_start is None:
                    match_start = i
            elif match_start is not None:
                start = match_start - period
                span = i - start
                if span >= min_span and span >= period * min_repeats:
                    unit = sequence[start:start+period]
                    if not ignore_whitespace or any(not c.isspace() for c in unit):
                        found.append((start + period, i))
                match_start = None
    return found


def flatten_ids(response_token_ids):
    """使用引擎真实Token；兼容单轮平铺和框架的按轮嵌套结构，不重新分词。"""
    if response_token_ids is None:
        raise ValueError('缺少真实response_token_ids，不能静默跳过Token检测')
    ids = list(response_token_ids)
    if ids and isinstance(ids[0], (list, tuple)):
        ids = [token for turn in ids for token in turn]
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError('Token ID必须是非负整数')
    return ids


def loop_metrics(text, response_token_ids, *, word_ngram=4):
    """返回三个重复比例和覆盖区间；取最大值P_loop，范围始终为[0,1]。"""
    ids = flatten_ids(response_token_ids)
    words = text.lower().split()
    total = len(words) - word_ngram + 1
    word = 1 - len({tuple(words[i:i+word_ngram]) for i in range(total)}) / total if total > 0 else 0.0
    config = DETECTOR_CONFIG
    characters = periodic_intervals(text, [1], config['same_char_min_span'], config['same_char_min_span'], ignore_whitespace=True)
    characters += periodic_intervals(text, range(2, config['char_max_period']+1), config['char_min_span'], config['char_min_repeats'], ignore_whitespace=True)
    char_intervals = merge_intervals(characters)
    token_intervals = merge_intervals(periodic_intervals(ids, range(1, config['token_max_period']+1), config['token_min_span'], config['token_min_repeats']))
    char = sum(b-a for a,b in char_intervals) / len(text) if text else 0.0
    token = sum(b-a for a,b in token_intervals) / len(ids) if ids else 0.0
    return dict(p_word=word, p_char=char, p_token=token, p_loop=max(word,char,token),
                char_intervals=char_intervals, token_intervals=token_intervals)
