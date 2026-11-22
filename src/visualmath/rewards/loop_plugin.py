"""ms-swift循环奖励插件；与外层正确性按[1.0,0.1]组合，不增加正向格式分。"""
from swift.rewards import ORM, orms
from src.visualmath.rewards.loop_detection import loop_metrics


class VisualMathLoopPenalty(ORM):
    """返回-P_loop；加权后最多扣0.1，不改回答、finish_reason或截断Mask。"""

    def __call__(self, completions, response_token_ids, **kwargs):
        """真实Token列表由ms-swift GRPOSample.to_reward_row传入；顺序必须一一对应。"""
        if len(completions) != len(response_token_ids):
            raise ValueError('completion与真实Token条数不一致')
        return [-loop_metrics(text, ids)['p_loop'] for text, ids in zip(completions, response_token_ids)]


orms['visualmath_loop_penalty'] = VisualMathLoopPenalty
