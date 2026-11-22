#!/usr/bin/env python3
"""全面只读检查GRPO奖励：全量复算、逐步曲线指标、规则反例和原文证据。

运行：envs/vlm-rl/bin/python scripts/visualmath/check_grpo_reward_health.py
不加载模型或GPU，不改历史奖励与成绩。构造反例仅用于评分器验收，
不能当作模型实际犯错或真实分布上的误判率。结果写入新的日期目录。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.visualmath.eval.baseline import CHOICE, extract_final_answer
from src.visualmath.rewards.structured import assess as old_assess, equivalent
from src.visualmath.rewards.typed_structured import assess as typed_assess, typed_equal
from src.visualmath.rewards.span_process import assess as process_assess
from src.visualmath.rewards.loop_detection import loop_metrics

INPUT=ROOT/'results/visualmath/grpo/reward_audit_20261117'
OUT=ROOT/'results/visualmath/grpo/reward_health_20261119'
REPORT=ROOT/'reports/grpo_reward_health_full_20261119.md'


def rows(path):
    """保留JSONL物理行号，所有回答的证据都能定位到原文。"""
    with path.open() as f:
        return [(i,json.loads(l)) for i,l in enumerate(f,1) if l.strip()]


def csv_rows(path):
    """读取上一轮审计CSV，不重写旧产物。"""
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def dump_csv(path,data):
    """按列并集保留原值，嵌套字段显式编码为JSON。"""
    keys=list(dict.fromkeys(k for r in data for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in data:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def digest(path):
    """内容哈希用于检查冻结代码与全部历史日志未被本次审计改动。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choice(text,gold):
    """沿用实际严格最终行协议，不从过程里猜正确选项。"""
    value=extract_final_answer(text)
    m=CHOICE.fullmatch(value) if value is not None else None
    return float(m is not None and m[1].upper()==gold.upper())


def word4(text):
    """独立复算历史1-U/N定义，不导入会加载训练框架的插件模块。"""
    words=text.lower().split();n=len(words)-3
    return 1-len({tuple(words[i:i+4]) for i in range(n)})/n if n>0 else 0.


def check_run(summary):
    """对每条实际回答重新执行对应历史规则，并检查曲线与字段分布。"""
    rid=summary['id'];run=ROOT/'results/visualmath/grpo'/summary['dirname']
    cfg=json.loads((run/'resolved_config.json').read_text())
    inputs={r['sample_id']:r for _,r in rows(run/'train.jsonl')}
    assert all(len(r['messages'])==1 and r['messages'][0]['role']=='user' and r['source_split']=='train' for r in inputs.values())
    metadata={k:json.loads(r['process_spec'] if 'process_spec' in r else r['reward_labels'])
              for k,r in inputs.items() if 'process_spec' in r or 'reward_labels' in r}
    metrics=[r for _,r in rows(run/'metrics.jsonl') if 'loss' in r and 'step' in r]
    assert [r['step'] for r in metrics]==list(range(1,summary['steps']+1))
    assert all(math.isfinite(float(v)) for r in metrics for k,v in r.items()
               if isinstance(v,(int,float)) and not isinstance(v,bool))
    hashes={str(p):digest(p) for p in [run/'train.jsonl',run/'metrics.jsonl',run/'rollouts.jsonl',run/'resolved_config.json',run/'run_manifest.json']}
    manifest=json.loads((run/'run_manifest.json').read_text())
    code_matches={p:digest(Path(p))==h for p,h in manifest.get('sha256',{}).items()
                  if '/rewards/' in p and Path(p).exists()}
    for p,h in manifest.get('external_plugins_sha256',{}).items():
        if Path(p).is_file():code_matches[p]=digest(Path(p))==h
    assert all(code_matches.values()),code_matches
    checked=[];examples=[];all_passed=set();definition_count=0
    if rid in ['P1','P2']:
        definition_count=sum(len(m['checkpoints']) for m in metadata.values())
    for line,r in rows(run/'rollouts.jsonl'):
        if r['mode']!='train':continue
        text=r['output'];raw=r.get('reward_components') or {'VisualMathChoiceReward':r['reward']}
        calculated={'VisualMathChoiceReward':choice(text,r['gold'])}
        diag={};proc={}
        if 'VisualMathRepetitionPenalty' in raw:
            calculated['VisualMathRepetitionPenalty']=cfg.get('repetition_max_penalty',-1.)*word4(text)
        if 'VisualMathLoopPenalty' in raw:
            calculated['VisualMathLoopPenalty']=-loop_metrics(text,r['token_ids'])['p_loop']
        if rid in ['A','B','E1','E2']:
            diag=(old_assess if rid in ['A','B'] else typed_assess)(text,metadata[r['sample_id']])
            for name in raw:
                if 'InnerReward' in name:calculated[name]=diag['inner_reward']
                if 'FactReward' in name:calculated[name]=diag['visual_reward']
        if rid in ['P1','P2']:
            proc=process_assess(text,metadata[r['sample_id']])
            calculated.update(VisualMathProcessCoverage=proc['S'],VisualMathCriticalProcessError=-proc['E'])
            assert proc['S']==r['process_diagnostics']['S'] and proc['E']==r['process_diagnostics']['E']
            for point in proc['passed_checkpoints']:all_passed.add((r['sample_id'],point))
        assert set(calculated)==set(raw),(rid,set(calculated),set(raw))
        residual=max(abs(calculated[k]-raw[k]) for k in raw)
        assert residual<2e-6,(rid,line,residual)
        checked.append(dict(run=rid,step=r['step']+1,rollout_line=line,sample_id=r['sample_id'],
                            max_reward_residual=residual,logged=raw,recomputed=calculated))
        # 保留全部E触发案例，不能只挑评分器看起来正确的例子。
        if proc.get('E')==1:
            examples.append(dict(run=rid,step=r['step']+1,rollout_line=line,sample_id=r['sample_id'],
                                 output=text,process_diagnostics=proc,process_spec=metadata[r['sample_id']],
                                 error_weight=summary['weights']['VisualMathCriticalProcessError']))
    data=csv_rows(INPUT/rid/'per_step.csv');n=len(data);w=math.ceil(n*.2)
    curve=dict(run=rid,steps=n,responses=len(checked),nan_or_inf=False,
               max_reward_residual=max(x['max_reward_residual'] for x in checked),
               zero_total_reward_group_count=summary['counts']['total_reward_zero_std'],
               repetition_only_signal_groups=summary['counts']['repetition_only_signal'],
               tiny_aux_only_groups=summary['counts']['tiny_aux_only_signal'],
               all_direct_loss_masked_groups=summary['counts']['all_direct_loss_masked'],
               grad_zero_steps=sum(r['grad_norm']==0 for r in metrics),
               grad_norm_max=max(r['grad_norm'] for r in metrics),
               kl_mean=float(np.mean([r['kl'] for r in metrics])),kl_max=max(r['kl'] for r in metrics),
               same_run_checkpoint_definitions=definition_count,
               checkpoints_ever_passed=len(all_passed),
               first_last_window=w)
    for component in summary['component_stats']:
        a=component['component'];v=np.array([float(r[a+'_raw_mean']) for r in data])
        curve[a+'_first20_mean']=float(np.mean(v[:w]));curve[a+'_last20_mean']=float(np.mean(v[-w:]))
        curve[a+'_weighted_varying_groups']=sum(r[a+'_varies']=='True' for r in data)
    return curve,checked,examples,hashes,code_matches


def rule_cases():
    """将通过的控制案例、明确反例和有限覆盖边界分开存储，避免虚报准确率。"""
    cases=[]
    def add(id_,component,description,observed,expected,kind,source='constructed'):
        cases.append(dict(id=id_,component=component,description=description,observed=observed,
                          expected=expected,kind=kind,source=source,
                          matches_expectation=observed==expected if expected is not None else None))
    add('C-correct','C','正确最终行',choice('FINAL_ANSWER: C','C'),1.,'control')
    add('C-wrong','C','错误最终行',choice('FINAL_ANSWER: A','C'),0.,'control')
    add('C-not-final','C','正确字段不在末行',choice('FINAL_ANSWER: C\nMore text','C'),0.,'control')
    add('C-ambiguous','C','多个候选字母不应获分',choice('FINAL_ANSWER: A or C','C'),0.,'control')
    add('word4-zero-run','word4','1000个连续0不应被当作无循环',word4('0'*1000)>0,True,'counterexample')
    add('loop-zero-run','loop','字符检测捕获1000个连续0',loop_metrics('0'*1000,list(range(1000)))['p_loop']>.9,True,'control')
    add('loop-token-run','loop','构造Token周期检测，不冒充真实模型输出',loop_metrics('Unique readable text', [7]*300)['p_token']>.9,True,'control')
    add('loop-threshold','loop','255字符低于配置阈值，属已知覆盖边界',loop_metrics('0'*255,list(range(255)))['p_loop'],0.,'boundary')
    normal='The value of the variable x is 3. The value of the variable y is 4. The value of the variable z is 5.'
    add('word4-normal-template','word4','正常解释模板也有负贡献；不是数学错误率',word4(normal),None,'design_risk')
    add('math-fraction','I/V','数值等价正例',typed_equal('0.5','1/2','expression')[0],True,'control')
    add('math-wrong','I/V','错误数值负例',typed_equal('2','1/2','expression')[0],False,'control')
    add('math-mixed-number','I/V','2 1/3被去空白成21/3，错误接受为7',typed_equal('2 1/3','7','expression')[0],False,'counterexample')
    add('math-mixed-latex','I/V','带分数/乘积歧义未拒绝：10\\frac{1}{12}按乘法获5/6',typed_equal(r'10\frac{1}{12}','5/6','expression')[0],False,'ambiguity_risk')
    add('math-underscore-new','I/V','新版拒绝下划线标量',typed_equal('1_000','1000','expression')[0],False,'control')
    add('math-underscore-old','I/V','旧版可接受Python数字下划线，已在新版隔离',equivalent('1_000','1000'),True,'historical_boundary')
    label=dict(math_gold='1/2',math_answer_type='expression',image_choice_gold='C',
               visual_facts=[dict(key='f1',value='3',value_type='expression',source='image')])
    canonical='MATH_ANSWER: 0.5\nIMAGE_CHOICE: C\nVISUAL_FACTS: {"f1":"3"}'
    add('typed-canonical','I/V','合法标准字段满分',typed_assess(canonical,label)['inner_reward'],1.,'control')
    add('typed-duplicate-key','V','拒绝重复JSON键',typed_assess(canonical.replace('{"f1":"3"}','{"f1":"3","f1":"4"}'),label)['visual_reward'],0.,'control')
    add('typed-empty-facts','V','漏填事实不给分',typed_assess(canonical.replace('{"f1":"3"}','{}'),label)['visual_reward'],0.,'control')
    # 这些案例展示协议/类型覆盖边界，不冒称任何写法都必须被接受。
    add('typed-image-parentheses','I','数学对、图内(C)不符合单字母协议，只获一半内层分',typed_assess(canonical.replace('IMAGE_CHOICE: C','IMAGE_CHOICE: (C)'),label)['inner_reward'],.5,'protocol_boundary')
    add('typed-facts-paraphrase','V','文本事实同义改写仅做精确匹配，语义覆盖有限',
        typed_equal('The bank is Good Partner Bank','Good Partner Bank','text_exact')[0],False,'boundary')
    train={r['sample_id']:json.loads(r['process_spec']) for _,r in rows(ROOT/'results/visualmath/grpo/m3cot_process_p2_20261105/train.jsonl')}
    spec=train['m3cot:mathematics-1039']
    correct='Substituting gives 3y = 42.\nSolving gives y = 14.'
    negated='Substituting gives 3y = 42.\nIt is false that y = 14.'
    hypothetical='Substituting gives 3y = 42.\nIf y = 14, continue.'
    renamed='Substituting gives 3u = 42.\nSolving gives u = 14.'
    add('S-correct-prefix','S','实际题规格的两个正确前缀检查点',process_assess(correct,spec)['S'],.5,'control')
    add('S-negation','S','明确否定结论仍通过s2，预期只保留s1',process_assess(negated,spec)['S'],.25,'counterexample')
    add('S-hypothesis','S','假设结论不等于证明结论，却仍通过s2',process_assess(hypothetical,spec)['S'],.25,'counterexample')
    add('S-renamed-variable','S','u代替初始y的等价推导未覆盖；不能因此说数学错',process_assess(renamed,spec)['S'],.5,'coverage_counterexample')
    add('S-unrelated-keyword','S','全局solving关键词即可提供模板依据，不是语义规则核验',
        process_assess('We are solving a problem.\n3y = 42.\ny = 14.',spec)['S'],None,'design_risk')
    # 全部保存输入以便复核，不把期待值不符等同真实分布误判率。
    for c in cases:
        if c['id']=='S-negation':c.update(completion=negated,sample_id='m3cot:mathematics-1039')
        if c['id']=='S-hypothesis':c.update(completion=hypothetical,sample_id='m3cot:mathematics-1039')
        if c['id']=='S-renamed-variable':c.update(completion=renamed,sample_id='m3cot:mathematics-1039')
    return cases


def write_report(curves,cases,checks):
    """分别判定曲线与规则，明确已发生问题、构造漏洞和未验证风险。"""
    lines=['# GRPO奖励全面检查：曲线与规则','',
           '日期：2026-11-19。检查7类训练奖励及历史版本；全量复算10轮、4076步、16304条Train回答。不使用GPU，不训练、不修改原规则、旧日志、标签或成绩，不读取Test题。', '',
           '**结论：未见奖励数值链路损坏；存在稀疏/细小辅助项驱动、格式干扰和有限规则覆盖问题。过程S/E存在可复现语义漏洞，E还有实际误罚；建议修复验收后再使用。**', '',
           '本次覆盖实际代码、全部训练日志、当前Train奖励元数据一致性和构造反例，不等于独立专家重新标注812道题及全部推理。审核者为AI助手。未运行通用PRM或外部LLM裁判。', '',
           '## 两个维度的逐项判断','',
           '| 奖励 | 曲线/训练信号 | 规则 | 建议 |','|---|---|---|---|',
           '| 最终正确性C | R0有342/812组总分相同，信号稀疏；全量长训练没有持续改善的证据 | 与冻结末行外层答案协议一致；不是过程正确性检查器 | 保留主信号；记录格式失败，不为制造方差添加噪声 |',
           '| 旧word4 | R1有281/812步仅重复项提供差异；平均扣分小不等于更新小 | 连续1000个0得0重复分；普通模板复述也扣分 | 单独用word4检测退化不充分；对正常复述设验收边界 |',
           '| 完整P_loop | N1/N2仍约35%步仅由重复项区分；绝大多数触发来自word4 | 能捕获长字符/Token循环，但有固定长度/周期边界；不是语义重复检测 | 可保留但需联合检查标准化和Mask，不能称已解决重复 |',
           '| 内层I | E1/E2分数受字段失败明显干扰 | IMAGE_CHOICE严格单字母，与输出习惯不匹配；数值解析有带分数语义反例 | 先验收协议、数值类型与解析器，再扩大训练 |',
           '| 视觉V | 有组内区分，E2后段较高但C无同步大幅改善 | 固定事实槽可核验；仍受JSON和数值/文本解析限制，未证明盲读图泛化 | 作为有限辅助目标保留研究，不能当通用视觉正确性 |',
           '| 过程覆盖S | P2约50.78%回答S=0、26.17%完全unknown；首末均值无持续提升 | 否定/假设句也给正分；变量改名漏识别；全局关键词充当规则依据 | 当前版本不宜直接扩大训练；应修复语境、作用域与证明依赖 |',
           '| 关键错误E | P2只在15/256条回答触发，10/64组有区分；低频不代表准确 | 至少3条真实误罚，另1条更正漏识别；候选根/不同阶段混淆 | 优先停用当前错误项并修复；P1权重0仅诊断，P2实际有扣分 |', '',
           '“曲线不升”没有单独被判为坏奖励。每步题目不同、每题仅4条采样、单seed、1epoch；首末均值不是同题前后能力测量。', '',
           '## 1．全量数值复算与曲线检查','',
           '| 实验 | 步数/回答 | 零方差组 | 仅重复驱动组 | 全组直接Loss被Mask | 零梯度步 | KL均值/最大值 |',
           '|---|---|---|---|---|---|---|']
    for r in curves:
        lines.append(f'| {r["run"]} | {r["steps"]}/{r["responses"]} | {r["zero_total_reward_group_count"]} | {r["repetition_only_signal_groups"]} | {r["all_direct_loss_masked_groups"]} | {r["grad_zero_steps"]} | {r["kl_mean"]:.5f}/{r["kl_max"]:.5f} |')
    lines += ['',
              '全部分项重新执行对应代码后，与实际奖励矩阵差值均小于2e-6。奖励、Loss、梯度、KL等逐步数值均有限；没有发现正确/错误候选总分反向排序。没有凭任意KL阈值声称绝对安全；未观察到数值爆炸不保证泛化。N2的Loss接近零符合组内优势抵消与KL项的量级，不单独判为异常。', '',
              'R1第20步4条C全为1，总奖励约[.999242,.997000,.998052,.998864]，优势约[+.872,-1.180,-.217,+.525]。正常复述的小差别也能主导更新，是设计风险，不是浮点计算错误。', '',
              'R1/N1/E1各有1组四条回答全部截断并被直接Loss Mask。该组无直接策略/KL训练项，不等同于优化器参数一定完全不变（优化器可能带动量）。N1受罚回答2059条中185条被Mask；其奖励仍可影响同组其他回答。Mask是优化配置，不是奖励项。', '',
              '## 2．实际训练中已发生的问题','',
              '### 字段协议干扰','',
              'E2共1016条回答，其中1000条适用图内选项：794条字段不是单字母，97条缺失/重复，75条合法但错误，34条正确。365条数学结果正确但图内选项未通过。3.4%不是视觉识别能力准确率。E1对应非单字母791条、缺失/重复96条、正确33条。', '',
              'E2的事实字段可解析比例约66.34%；其余情况不能直接归为读图错误。视觉V的上升还可能受格式遵循变化影响，需要单独报告覆盖率与条件准确率。', '',
              '### 过程S的覆盖与误奖风险','',
              'P1/P2的S=0分别137/256、130/256；完全unknown分别76/256、67/256。每题规格中，从4条回答未命中某检查点不能证明它永远无法命中，但可定位当前覆盖不足。', '',
              'P1第61步原日志241行声称绝对值方程的x=-7与x=-1/3都成立，但代回可知-7不成立；仍获S=1。说明覆盖率满分不是整段过程无误。它的E=1仅记录、不参与P1扣分。', '',
              '### E的真实误罚与更正','',
              '- P2第8步原日志30、31行：初始y=14，新条件x=-8后y=-49；两条正确推导被“初始y”检查点误罚。',
              '- P2第29步115行：合法4x=9y=30被当成固定右端9y的无条件恒等式冲突。',
              '- P2第55步217行：先算20，明确承认mistake，后重列方程求60；撤回词与正确式相距较远，200字符窗口漏识别，单列为纠错疑点。',
              '- P1第8步30、31行也有阶段误罚；第61步244行求出-7后明确reject，仍记E=1。P1的E权重为0，不能说这些诊断直接扣了P1奖励。', '',
              'P2已确认至少3/15个触发回答是误罚，下界20%只针对本轮已复核触发样本，不是全分布误罚率。P1的新核验也来自实际原文；不把全部29条触发都自动认定为错罚。', '',
              '## 3．新构造反例：未冒充真实模型错误','',
              '| 案例 | 实测 | 问题性质 |','|---|---|---|',
              '| 否定句：3y=42之后写It is false that y=14 | S仍为.5，s2通过 | 正向覆盖未检查否定语义；应只保留已完成的s1 |',
              '| 假设句：3y=42之后写If y=14, continue | S仍为.5 | 假设不等于已验证结论 |',
              '| 同样两步改变量u：3u=42，u=14 | S从.5变0 | 固定变量模板漏识别合法路线；unknown无负E仍会失去正分 |',
              '| We are solving a problem后列3y=42、y=14 | S=.5 | 说明规则依据部分是全局关键词匹配，不是语义证明核验 |',
              '| 数值输入2 1/3，标准7 | 判为相等 | 去空白变21/3，带分数语义错判；共享数值解析影响I/V |',
              '| 10\\frac{1}{12}，标准5/6 | 判为相等 | 带分数/乘积歧义未显式拒绝；不能自信解释所有写法 |',
              '| 1000个连续0 | word4为0，完整P_loop约.999 | 历史word4漏检；完整检测补上此类 |',
              '| 255个连续0 | P_loop为0 | 低于256阈值的已知边界，属于配置取舍，不称实现错误 |', '',
              '上述构造案例不估计真实错误率。通过的正/负控制包含严格末行答案、数学等价、重复JSON键拒绝、空事实不给分、新版下划线拒绝、长字符与Token循环检测。控制与失败案例全部保存在rule_cases.json，没有只保留漂亮案例。', '',
              '## 4．修复顺序与验收标准','',
              '1. 优先修复S/E：变量带阶段与实体作用域；候选根/否定/假设/明确撤回不能直接当断言；用题目约束核验等式；无法确认时保留unknown。先通过本次真实误罚与新反例，再扩训练。',
              '2. 验收I/V协议：小批量固定题上先统计字段覆盖、合法单字母率、数学/视觉条件正确率。明确带分数、单位、元组等语义，歧义拒绝；不要靠放宽字符串搜索掩盖问题。',
              '3. 校准重复项：将普通解释性复述与长退化循环分开验收；在同分组里检查辅助项是否制造无意义排序，评估小分差门槛或按组处理方案。不要只调权重后默认影响变小。',
              '4. 固定开发Val与生成参数，以正确率、格式率、截断率和复核后的过程质量联合验收；不要求训练奖励单调上升，不用Test题设计规则。单seed和小样本仍有不确定性。', '',
              '本次只检查，不直接部署修复、不改历史分数、不启动新训练。', '',
              '## 文件','',
              '[原逐步奖励与分项表](../results/visualmath/grpo/reward_audit_20261117/all_steps.csv)；[奖励曲线总览](grpo_reward_curves_20261118.md)。',
              '[全量奖励复算](../results/visualmath/grpo/reward_health_20261119/recomputed_rewards.csv)；[曲线检查](../results/visualmath/grpo/reward_health_20261119/curve_checks.csv)；[规则案例](../results/visualmath/grpo/reward_health_20261119/rule_cases.json)；[全部E触发原文](../results/visualmath/grpo/reward_health_20261119/all_error_triggers.json)；[来源与冻结代码核对](../results/visualmath/grpo/reward_health_20261119/provenance.json)。', '',
              '`envs/vlm-rl/bin/python scripts/visualmath/check_grpo_reward_health.py`。仅使用已有CPU依赖；没有安装/升级软件。']
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    """先验证旧输入，再逐轮复算并导出新审计，最后检查所有原文件未变。"""
    OUT.mkdir(parents=True,exist_ok=True)
    summaries=json.loads((INPUT/'summary.json').read_text())
    for s in summaries:
        for p,h in s['sources'].items():assert digest(Path(p))==h,p
    curves=[];recomputed=[];errors=[];hashes={};codes={}
    for summary in summaries:
        curve,checked,examples,source,code=check_run(summary)
        curves.append(curve);recomputed.extend(checked);errors.extend(examples)
        hashes.update(source);codes[summary['id']]=code
        print(summary['id'],'PASS',len(checked),'answers recomputed',flush=True)
    assert len(recomputed)==16304 and sum(r['steps'] for r in curves)==4076
    assert len(errors)==29
    cases=rule_cases()
    assert all(c['matches_expectation'] for c in cases if c['kind']=='control')
    dump_csv(OUT/'curve_checks.csv',curves)
    dump_csv(OUT/'recomputed_rewards.csv',recomputed)
    (OUT/'rule_cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2))
    (OUT/'all_error_triggers.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2))
    provenance=dict(date='2026-11-19',no_training=True,no_gpu=True,no_test_questions_read=True,
                    source_hashes=hashes,historical_code_matches=codes,script_sha256=digest(Path(__file__)),
                    controls=sum(c['kind']=='control' for c in cases),
                    cases=len(cases),interpretation='构造反例不是模型错误率；AI复核不是独立人类金标')
    (OUT/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    write_report(curves,cases,checks=None)
    for p,h in hashes.items():assert digest(Path(p))==h,p
    print('ALL_PASS',REPORT,flush=True)


if __name__=='__main__':main()
