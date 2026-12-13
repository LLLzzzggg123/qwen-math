"""将 C-P 和 C-P+V 的新增项接入 ms-swift 奖励矩阵。"""
import json
from pathlib import Path

from swift.rewards import ORM, orms
from src.visualmath.rewards.cpv_online import ROOT, BinaryJudge, guarded_loop8, read_facts, score_group


class VisualMathGuardedLoop8(ORM):
    """返回负惩罚，权重由训练配置乘以 0.10。"""

    def __call__(self, completions, response_token_ids, **kwargs):
        return [-guarded_loop8(text, ids)['p_guarded']
                for text, ids in zip(completions, response_token_ids, strict=True)]


class VisualMathOnlineVision(ORM):
    """通过 sample_id 读取裁判用真值，不进入 Rollout 输入。"""

    def __init__(self, args):
        super().__init__(args)
        self.facts, _ = read_facts()
        self.judge = BinaryJudge()
        self.group_size = args.num_generations
        self.log = ROOT / 'results/visualmath/grpo' / Path(args.output_dir).name / 'judge_groups.jsonl'

    def __call__(self, completions, sample_id, prompt_id, trainer_state, **kwargs):
        if (len(completions) != self.group_size or len(sample_id) != len(completions)
                or len(prompt_id) != len(completions) or len(set(sample_id)) != 1 or len(set(prompt_id)) != 1):
            raise ValueError('视觉奖励需收到一道题的完整 G4 组')
        key = sample_id[0]
        facts = self.facts[key]
        scores, details = score_group(self.judge, facts, completions)
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(step=trainer_state.global_step, sample_id=key, prompt_id=prompt_id[0],
                facts=len(facts), scores=scores, **details), ensure_ascii=False) + '\n')
        return scores


orms.update(visualmath_guarded_loop8=VisualMathGuardedLoop8, visualmath_online_vision=VisualMathOnlineVision)
