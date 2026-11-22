"""GRPO 重复惩罚：采用 Open-R1/ms-swift 同类的重复 n-gram 比例，不改答案判分。

本实验配置为 4-gram、最大原始惩罚 -1，和正确性奖励按 [1.0, 0.1] 加权。
仅检查模型生成的 completion，不检查 Prompt 或原始参考推理。
按空白分词，主要适用于当前英文推理；它不是语义级重复检测，也不直接验证数学正确性。
"""

import math

from swift.rewards import ORM, orms


def repetition_fraction(text, n_grams=4):
    """返回重复比例 1-U/N；N 是连续 n-gram 总数，U 是其中不同 n-gram 数。

    空回答或不足 n 个词时返回 0；大小写不敏感，空白差异由 split 消除。
    保留标点/数字，避免把不同数学对象一律合并；正常公式复述也可能产生小额惩罚。
    """
    if n_grams < 1:
        raise ValueError('n_grams 必须为正整数')
    words = text.lower().split()
    total = len(words) - n_grams + 1
    if total <= 0:
        return 0.0
    unique = len({tuple(words[i:i+n_grams]) for i in range(total)})
    return 1.0 - unique / total


class VisualMathRepetitionPenalty(ORM):
    """返回 [max_penalty,0] 范围的原始惩罚，由 reward_weights 统一加权。"""

    def __init__(self, args=None, **kwargs):
        """读取当前运行的 n-gram 和惩罚幅度；不硬编码训练奖励的组合权重。"""
        super().__init__(args, **kwargs)
        self.n_grams = getattr(args, 'repetition_n_grams', 4)
        self.max_penalty = getattr(args, 'repetition_max_penalty', -1.0)
        if self.n_grams < 1 or not math.isfinite(self.max_penalty) or self.max_penalty > 0:
            raise ValueError('重复惩罚要求 n_grams>=1、有限且非正的 max_penalty')

    def __call__(self, completions, **kwargs):
        """逐条给生成回答评分；不修改文本、正确选项、长度上限或截断 Mask。"""
        return [self.max_penalty * repetition_fraction(text, self.n_grams) for text in completions]


orms['visualmath_repetition_penalty'] = VisualMathRepetitionPenalty
