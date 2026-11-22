"""最后两组独立奖励插件；外层正确性与循环惩罚沿用原实现。"""
from swift.rewards import ORM, orms
from src.visualmath.rewards.typed_structured import assess


class VisualMathTypedInnerReward(ORM):
    """数学实际结果和图内字母各半，无图内字母则只评价数学结果。"""

    def __call__(self, completions, reward_labels, **kwargs):
        """逐条核对数量后判分，不能通过zip悄悄丢失不匹配的元数据。"""
        if len(completions) != len(reward_labels):
            raise ValueError('标签与生成回答数量不一致')
        return [assess(t, l)['inner_reward'] for t, l in zip(completions, reward_labels)]


class VisualMathTypedFactReward(ORM):
    """只对来源为image的固定事实槽取平均；无合格图片事实时返回0。"""

    def __call__(self, completions, reward_labels, **kwargs):
        """标准事实值仅来自reward_labels，不从推理文本抓取匹配的数字。"""
        if len(completions) != len(reward_labels):
            raise ValueError('标签与生成回答数量不一致')
        return [assess(t, l)['visual_reward'] for t, l in zip(completions, reward_labels)]


orms['visualmath_typed_inner'] = VisualMathTypedInnerReward
orms['visualmath_typed_facts'] = VisualMathTypedFactReward
