"""ms-swift过程奖励：同一评分器分别提供S与−E，P1/P2仅E权重不同。"""
from functools import lru_cache

from swift.rewards import ORM,orms
from src.visualmath.rewards.span_process import assess


@lru_cache(maxsize=256)
def checked(completion,specification):
    """相同轨迹的两个奖励项复用结果，不调用额外模型，不改写回答。"""
    return assess(completion,specification)


class VisualMathProcessCoverage(ORM):
    """固定检查点覆盖率S，不沿用旧原型的错误封顶。"""
    def __call__(self,completions,process_spec,**kwargs):
        """题目规格仅是reward元数据，不能送入模型prompt。"""
        if len(completions)!=len(process_spec):raise ValueError('过程标签条数不符')
        return [checked(t,s)['S'] for t,s in zip(completions,process_spec)]


class VisualMathCriticalProcessError(ORM):
    """每条回答最多扣一次明确关键错误；unknown、解析失败不扣分。"""
    def __call__(self,completions,process_spec,**kwargs):
        """P1权重0，P2权重.02；诊断含具体错误原文。"""
        if len(completions)!=len(process_spec):raise ValueError('过程标签条数不符')
        return [-checked(t,s)['E'] for t,s in zip(completions,process_spec)]


orms['visualmath_process_coverage']=VisualMathProcessCoverage
orms['visualmath_process_error']=VisualMathCriticalProcessError
