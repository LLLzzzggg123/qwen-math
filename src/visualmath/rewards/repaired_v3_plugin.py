"""ms-swift新名称插件；不覆盖历史奖励。导入/注册本身不会启动训练。"""
from functools import lru_cache

from swift.rewards import ORM,orms
from src.visualmath.rewards.repaired_v3 import assess_process,assess_structured,guarded_loop


@lru_cache(maxsize=512)
def process_result(text,spec):
    """S/E复用同一份评分，保留确定性。"""
    return assess_process(text,spec)


class RepairedProcessCoverage(ORM):
    """语境和依赖重检后的覆盖率S。"""
    def __call__(self,completions,process_spec,**kwargs):
        """标签仅用于评分，不拼入生成消息。"""
        if len(completions)!=len(process_spec):raise ValueError('过程元数据数量不同')
        return [process_result(t,s)['S'] for t,s in zip(completions,process_spec)]


class RepairedCriticalError(ORM):
    """明确过程错误或未撤回的算术错误返回-1；未知不给负分。"""
    def __call__(self,completions,process_spec,**kwargs):
        """与Coverage使用同一结果，不是额外LLM裁判。"""
        if len(completions)!=len(process_spec):raise ValueError('过程元数据数量不同')
        return [-process_result(t,s)['E'] for t,s in zip(completions,process_spec)]


class RepairedLoopPenalty(ORM):
    """免罚区间后的词复述与原字符/Token循环组合。"""
    def __call__(self,completions,response_token_ids,**kwargs):
        """必须使用引擎真实Token，不静默重新分词。"""
        if len(completions)!=len(response_token_ids):raise ValueError('Token与回答数量不同')
        return [-guarded_loop(t,ids)['p_guarded'] for t,ids in zip(completions,response_token_ids)]


class RepairedInnerResult(ORM):
    """保留旧I数学/图内字母各半的目标，修复解析。"""
    def __call__(self,completions,reward_labels,**kwargs):
        """不从整组选项中猜测模型选择。"""
        if len(completions)!=len(reward_labels):raise ValueError('结构标签数量不同')
        return [assess_structured(t,l)['inner_reward'] for t,l in zip(completions,reward_labels)]


class RepairedVisualFacts(ORM):
    """只对image来源事实评分，支持唯一的多行JSON。"""
    def __call__(self,completions,reward_labels,**kwargs):
        """不改变事实槽分母，不丢掉难答或缺失槽。"""
        if len(completions)!=len(reward_labels):raise ValueError('结构标签数量不同')
        return [assess_structured(t,l)['visual_reward'] for t,l in zip(completions,reward_labels)]


orms.update(visualmath_v3_process_coverage=RepairedProcessCoverage,
            visualmath_v3_critical_error=RepairedCriticalError,
            visualmath_v3_loop_penalty=RepairedLoopPenalty,
            visualmath_v3_inner_result=RepairedInnerResult,
            visualmath_v3_visual_facts=RepairedVisualFacts)
