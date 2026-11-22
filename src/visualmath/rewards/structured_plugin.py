"""ms-swift ORM适配；同一批reward_labels必须与completion逐条对应。"""
from swift.rewards import ORM, orms
from src.visualmath.rewards.structured import assess


class VisualMathInnerReward(ORM):
    """内层实际结果与图内选项各占一半；无图内选项的题只评实际结果。"""

    def __call__(self, completions, reward_labels, **kwargs):
        """不靠外层选择题是否正确来猜内层结果，也不把答案交给生成模型。"""
        if len(completions) != len(reward_labels):
            raise ValueError('内层奖励条数不一致')
        return [assess(text, label)['inner_reward'] for text, label in zip(completions, reward_labels)]


class VisualMathFactReward(ORM):
    """固定读图问题槽的正确率；不判断自由推理文本是否写了某个关键词。"""

    def __call__(self, completions, reward_labels, **kwargs):
        """按独立核验的f槽答案逐一判分；漏答或重复字段不会获得奖励。"""
        if len(completions) != len(reward_labels):
            raise ValueError('读图奖励条数不一致')
        return [assess(text, label)['visual_reward'] for text, label in zip(completions, reward_labels)]


orms['visualmath_inner_accuracy'] = VisualMathInnerReward
orms['visualmath_fact_accuracy'] = VisualMathFactReward
