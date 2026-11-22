"""ms-swift 的项目奖励插件；沿用 Baseline 的严格最终选项协议。"""

from src.visualmath.eval.baseline import CHOICE, extract_final_answer
from swift.rewards import ORM, orms


def choice_reward(completion, solution):
    """正确外层文字选项为 1，否则为 0；不从推理中猜答案，不评价过程。"""
    answer = extract_final_answer(completion)
    match = CHOICE.fullmatch(answer) if answer is not None else None
    return float(match is not None and match.group(1).upper() == solution.upper())


class VisualMathChoiceReward(ORM):
    """solution 是奖励元数据，不能拼进模型的 messages。"""

    def __call__(self, completions, solution, **kwargs):
        """按生成顺序判分；缺答案、选错、缺格式都返回 0，没有长度奖励。"""
        if len(completions) != len(solution):
            raise ValueError('回答数与答案数不同，不能静默 zip 后丢数据')
        return [choice_reward(text, gold) for text, gold in zip(completions, solution)]


orms['visualmath_choice_accuracy'] = VisualMathChoiceReward
