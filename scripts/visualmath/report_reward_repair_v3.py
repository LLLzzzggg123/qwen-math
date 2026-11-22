#!/usr/bin/env python3
"""奖励修复小样本验收报告和配对曲线；所有曲线是离线重评分，不是新训练。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR','/tmp/visualmath-repair-v3-fig-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/visualmath/grpo/reward_repair_v3_20261119'
REPORT=ROOT/'reports/grpo_reward_repair_v3_20261119.md'
SKILL=Path('/data/lzg/.codex/skills/nature-figure')
sys.path.insert(0,str(SKILL/'scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment
OLD='#8A8A8A';NEW='#276185'


def read_csv(path):
    """只读已冻结评分结果，所有样本均保留。"""
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def rolling(values,window=3):
    """只作后向3点均值，不前看、不插值、不制造训练趋势。"""
    c=np.r_[0.,np.cumsum(values)];end=np.arange(1,len(values)+1);start=np.maximum(0,end-window)
    return (c[end]-c[start])/(end-start)


def save(fig,name):
    """导出前执行面板对齐门禁，内部报告PNG及可编辑矢量图。"""
    fig.canvas.draw();stem=OUT/name
    require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',
                                       overlay_svg=str(stem)+'.alignment.svg',strict=True)
    fig.savefig(str(stem)+'.png',dpi=300)
    fig.savefig(str(stem)+'.pdf')
    fig.savefig(str(stem)+'.svg')
    plt.close(fig)


def curves(rows):
    """同一256条历史回答逐步配对：改变规则，不改变模型或输出。"""
    x=np.array([int(r['step']) for r in rows]);assert np.array_equal(x,np.arange(1,65))
    fig,axes=plt.subplots(2,2,figsize=(9.2,6.8))
    fig.subplots_adjust(left=.105,right=.975,bottom=.13,top=.80,wspace=.31,hspace=.61)
    panels=[('total','Total Reward',1.,(-.15,1.35)),('S','Process Coverage S',1.,(-.04,1.04)),
            ('E','Error Penalty Contribution',-.02,(-.021,.002)),
            ('loop','Loop Penalty Contribution',-.1,(-.105,.005))]
    source=[]
    for label,(ax,(key,title,scale,limits)) in enumerate(zip(axes.flat,panels)):
        for prefix,color in [('old',OLD),('new',NEW)]:
            y=np.array([float(r[prefix+'_'+key])*scale for r in rows]);assert np.isfinite(y).all()
            ax.plot(x,y,color=color,alpha=.25,linewidth=.6)
            ax.plot(x,rolling(y),color=color,linewidth=1.3,label='Original' if prefix=='old' else 'Repaired')
            for step,raw,smooth in zip(x,y,rolling(y)):
                source.append(dict(step=int(step),metric=key,version=prefix,value=float(raw),trailing_mean=float(smooth)))
        ax.set_title(title,loc='left',fontsize=10,pad=8)
        ax.text(-.17,1.13,'abcd'[label],transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')
        ax.set_xlim(1,64);ax.set_xticks([1,17,32,48,64]);ax.set_ylim(*limits)
        ax.set_xlabel('Original GRPO Step (Frozen Outputs)',fontsize=8)
        ax.tick_params(labelsize=8);ax.grid(axis='y',color='#E7E7E7',linewidth=.45)
    fig.suptitle('Offline Paired Reward Rescoring',fontsize=13,y=.98)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,fontsize=9)
    fig.text(.5,.875,'Same 64 Train Questions / 256 Answers | No Model Updates',ha='center',fontsize=9)
    fig.text(.5,.035,'Faint: All Raw Steps | Dark: Trailing Mean (3 Steps) | Score Shifts Are Not Ability Gains',ha='center',fontsize=8)
    save(fig,'offline_reward_curves')
    with (OUT/'curve_source_data.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(source[0]));w.writeheader();w.writerows(source)


def validation(summary):
    """把误报/漏报与覆盖率代价同时展示，不只画有利的通过率。"""
    s=summary;fig,axes=plt.subplots(2,2,figsize=(9.2,6.8))
    fig.subplots_adjust(left=.105,right=.975,bottom=.13,top=.80,wspace=.31,hspace=.68)
    groups=[(['TP','FP','FN','TN'],[s['heldout_old'][k] for k in ['tp','fp','fn','tn']],
             [s['heldout_new'][k] for k in ['tp','fp','fn','tn']],'Reviewed Error Detection (n=31)',24),
            (['Passed','Failed'],[s['regression']['old_pass'],33-s['regression']['old_pass']],
             [s['regression']['new_pass'],33-s['regression']['new_pass']],'Development Regression (n=33)',38),
            (['S > 0','S = 0'],[256-s['old_S_zero'],s['old_S_zero']],
             [256-s['new_S_zero'],s['new_S_zero']],'Process Coverage Tradeoff (n=256)',256),
            (['Win','Tie','Loss'],[s['paired_ranking']['old'][k] for k in ['win','tie','loss']],
             [s['paired_ranking']['new'][k] for k in ['win','tie','loss']],'Same-C Process Ranking (9 Pairs)',11)]
    for label,(ax,(names,before,after,title,upper)) in enumerate(zip(axes.flat,groups)):
        x=np.arange(len(names));ax.bar(x-.18,before,width=.34,color=OLD,label='Original')
        ax.bar(x+.18,after,width=.34,color=NEW,label='Repaired')
        ax.set_xticks(x,names);ax.set_ylim(0,upper);ax.set_ylabel('Answer / Case Count',fontsize=8)
        ax.set_title(title,loc='left',fontsize=10,pad=8)
        ax.text(-.17,1.13,'abcd'[label],transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')
        ax.tick_params(labelsize=8);ax.grid(axis='y',color='#E7E7E7',linewidth=.45);ax.set_axisbelow(True)
    fig.suptitle('Scorer Validation: Improvements and Remaining Gaps',fontsize=13,y=.98)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=2,fontsize=9)
    fig.text(.5,.875,'AI-Reviewed Labels | One Ambiguous Answer Excluded from Panel a | No Model Training',ha='center',fontsize=8)
    fig.text(.5,.035,'Win: Correct Process Scores Higher | Pairs Share Questions | No Independent Replicate CI',ha='center',fontsize=8)
    save(fig,'validation_results')


def report(s):
    """说明修了什么、证据能支持什么，以及仍不宜扩大训练的原因。"""
    text=f'''# 奖励修复v3.1：小样本验证与边界

日期：2026-11-19。新增独立规则，不覆盖历史实现、标签、权重、日志或评测。只用原Train数据、历史真实回答和开发反例；没有启动训练、重新生成、读取Test题或升级环境。

## 结论

**部分评分漏洞已修复，但整套过程奖励尚未通过训练验收，也未证明模型能力提高。** 33个开发回归案例由17个通过改善到33个通过；已知3条明确过程误罚及1条更正漏识别被修复。预先选定的8题32条回答中，31条有明确审核标签：识别错误由1/11变2/11，20条无关键错误回答两版均无误罚，但仍漏掉9条错误。S更保守、覆盖率下降，同题同C的好坏过程排序也退化；当前不启动训练。

## 修复方法

| 项目 | 修复 | 保持的边界 |
|---|---|---|
| 阶段与等式 | 条件变化后的量不再直接与初始值比较；残差含未约束符号时不给错误罚分 | 不自动证明任意带约束等式，无法确认时unknown |
| 否定/假设/候选 | 正向S与负向E都先检查断言语境；被否定、假设、舍弃的候选不能冒充已验证结论 | 有限词法规则，不是通用自然语言理解 |
| 更正 | 同一检查点后续正确结果配合显式撤回，可跨原200字符窗口撤回错误 | 单独写mistake不会免罚 |
| 有效依据 | 重新检查依赖；允许用回答中实际写出的父方程核验代入；英文angle写法规范化并映射回原文 | 未声明变量改名仍不猜；明确Let u denote ...才映射 |
| 数值 | 普通带分数2 1/3按2+1/3处理；歧义LaTeX拒绝猜乘法 | 不乱删单位、不从长推理搜索正确数字 |
| 结构字段 | 允许单个(C)、option C与唯一的多行JSON | 整组选项、多个候选、重复JSON键仍拒绝；I仍数学/图内各半 |
| 重复 | word4增加0.20免罚区间，且生成长度至少128 Token才启用该项；字符/真实Token长循环保留 | 不能把非零惩罚减少直接当作重复能力改善 |
| 新增E_calc | 检查原文中完整、确定的数值等式；化简前拒绝变量/未知函数，拒绝截断片段；允许明确输出精度内的boxed小数 | 不能识别所有建模、几何关系、因式分解或语义错误 |

总奖励预算保持与旧P2相同，用于配对比较：

`R = C + 0.10*S - 0.10*P_guarded - 0.02*max(E_point, E_calc)`。

两个错误项取最大值，不重复扣分。C与生成回答完全不变；没有额外增加“格式分”或“越短越好”的奖励。

## 样本与验收设计

- 主离线重评分：原P2的64道Train题、256条真实回答，保留原64个训练步分组；同一回答前后评分。
- 开发回归：33个确定性正反例，包含错误与正确控制，不只测试“免罚”。
- 验收题：8道Train题的ID按SHA256排序在实现前选定，32条回答逐图/逐文审核；20条无关键错误、11条有关键错误、1条关键性边界不明确，后者保留原文但不进入主混淆矩阵。
- 另取8道E2 Train题、32条真实回答检查I/V解析。
- 审核者为AI助手，非独立专家金标。ID先冻结，审核时看过输出；同一集合用于候选版和修订版测量，因此不是严格盲测。修订版针对其它Train回答暴露的函数/片段/舍入误报收紧规则，没有更改审核标签，未据本集合调权重。

## 实际小样本结果

| 检查 | 原规则 | v3.1 | 解读 |
|---|---:|---:|---|
| 开发回归通过 | {s['regression']['old_pass']}/33 | {s['regression']['new_pass']}/33 | 证明列出的开发漏洞已修，不是泛化准确率 |
| 验收集正确检出错误 | 1/11 | 2/11 | 召回9.09%→18.18%，仍不足 |
| 验收集误罚无错回答 | 0/20 | 0/20 | 小样本未新增误罚，不证明全分布零误罚 |
| 验收集漏检 | 10/11 | 9/11 | 多数建模/关系错误尚未覆盖 |
| 全256回答S均值 | {s['old_S_mean']:.4f} | {s['new_S_mean']:.4f} | 新版更保守，不能称能力退步或改善 |
| S=0回答 | {s['old_S_zero']}/256 | {s['new_S_zero']}/256 | 覆盖率代价必须保留 |
| 受循环惩罚回答 | {s['old_loop_nonzero']}/256 | {s['new_loop_nonzero']}/256 | 免罚小幅复述；不能说减少部分全是旧误罚 |
| 总奖励零方差组 | {s['old_zero_std_groups']}/64 | {s['new_zero_std_groups']}/64 | 无意义小分差减少，零方差增加不自动等于失败 |
| E2真实32回答I均值 | {s['structured_sample']['old_I']:.5f} | {s['structured_sample']['new_I']:.5f} | 11条单个括号字母恢复应有分数，非能力提升 |
| E2真实32回答V均值 | {s['structured_sample']['old_V']:.5f} | {s['structured_sample']['new_V']:.5f} | 此自然样本未观察到视觉分改善 |
| 同题同C过程排序，平局计半分 | {s['paired_ranking']['old']['tie_half_credit']:.2%} | {s['paired_ranking']['new']['tie_half_credit']:.2%} | 仅9对且同题相关，修复后没有改善，不能称整体有效 |

![小样本评分验收](../results/visualmath/grpo/reward_repair_v3_20261119/validation_results.png)

## 奖励曲线：离线重评分，不是新训练曲线

![配对奖励曲线](../results/visualmath/grpo/reward_repair_v3_20261119/offline_reward_curves.png)

横轴是原P2历史训练步1—64，纵轴是该步原4条回答的平均分。浅线保留所有原始值，深线后向3点均值；灰色原规则、蓝色修复版。模型、回答、C均不变，不允许把“曲线上升”解释成模型学好。没有独立seed重复，故不画虚假置信区间。

## 值得核对的逐条变化

- P2原日志30、31行：初始y14、新条件后y−49，从E=1变0，S仍为0.5；修复阶段误罚，没有给额外奖励。
- 115行：4x=9y=30，从E=1变0，S保持0.75。
- 217行：容量从错误20更正60，从E=1变0，S保持1。
- 否定/假设y14的构造案例，S从0.5降至0.25；显式别名u的正确推导从0恢复0.5。
- 验收真实54行的错误数值求和、215行的错误算术等式由新增E_calc捕获。仍漏掉80行错误因式分解、部分概率建模、人数递推及几何关系错误，不能称为通用过程裁判。
- 132题80行因式分解错误、最后直接写对1.75，仍获S=1；77—79行的正确推导在新版均S=0。这直接暴露正向过程奖励仍不可靠，不能只看回归通过或误罚减少。
- E2括号字母(C)/(B)现在可判；整组选项仍拒绝。带度数单位的数学答案在缺少可靠unit元数据时仍有漏判，同义文本与无括号元组也未任意放宽。

## 首轮失败也保留

最初v3通过28个开发回归，但扩大到真实回答后新增E_calc产生44条错误触发，其中混入函数消去、数学片段和舍入误报。源码与结果保存在`initial_v3_snapshot/`。v3.1收紧后触发22条；触发数量下降本身不构成准确性证明，最终判断使用审核样本、正负控制与原文证据。

## 能证明与不能证明

能证明：列出的误罚/误奖已被确定性用例修复；新算术项能抓到部分原来漏掉的计算错误；安全格式归一化能恢复部分应有分数。

不能证明：模型数学能力提升、GRPO训练收敛、跨数据集泛化、全部奖励已健康。由于S覆盖下降、错误召回仍低且过程排序退化，当前候选版只建议继续做评分器验收；S正项不建议接入训练，新增E_calc也还需更多独立审核。不能把诊断性低分直接冒称新的有效奖励。

## 代码、数据与复现

- [修复核心](../src/visualmath/rewards/repaired_v3.py)，[独立ms-swift插件](../src/visualmath/rewards/repaired_v3_plugin.py)：新注册名visualmath_v3_*，不覆盖原插件。
- [离线验收脚本](../scripts/visualmath/validate_reward_repair_v3.py)，[报告绘图脚本](../scripts/visualmath/report_reward_repair_v3.py)。
- [逐回答评分](../results/visualmath/grpo/reward_repair_v3_20261119/per_response.csv)，[逐步评分](../results/visualmath/grpo/reward_repair_v3_20261119/per_step.csv)，[验收标签及分数](../results/visualmath/grpo/reward_repair_v3_20261119/heldout.csv)。
- [33个回归案例](../results/visualmath/grpo/reward_repair_v3_20261119/regression.json)，[结构字段自然样本](../results/visualmath/grpo/reward_repair_v3_20261119/structured_sample.csv)，[完整汇总](../results/visualmath/grpo/reward_repair_v3_20261119/summary.json)。
- [逐对排序](../results/visualmath/grpo/reward_repair_v3_20261119/paired_ranking.csv)，[未通过训练验收的决策](../results/visualmath/grpo/reward_repair_v3_20261119/acceptance_decision.json)。
- 原始Train、Test、旧奖励、历史权重、旧成绩均保留。来源/标签/修复版本的SHA256在datasets/manifests/visualmath/reward_repair_v3_20261119/。

复现：先运行`envs/vlm-rl/bin/python scripts/visualmath/validate_reward_repair_v3.py`，再运行`envs/vlm-rl/bin/python scripts/visualmath/report_reward_repair_v3.py`。两者均不加载模型、不启动训练。
'''
    REPORT.write_text(text)


def main():
    """绘制两张配对图并生成报告；原始输入哈希在验收脚本中已核对。"""
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
                         'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    summary=json.loads((OUT/'summary.json').read_text());rows=read_csv(OUT/'per_step.csv')
    contract=dict(backend='python',archetype='quantitative grid',
                  conclusion='Known scorer defects improve, but recall and coverage remain insufficient',
                  evidence=['paired frozen-output reward curves','error confusion','regression','coverage costs'],
                  no_model_updates=True,seed_replicates=None,uncertainty='single fixed sample; no replicate CI',
                  data_selection='64 source Train questions, 8 prespecified review questions, 1 uncertain label excluded only from confusion metrics',
                  exports=['PNG 300dpi internal report','editable PDF/SVG','source CSV'],
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'figure_contract.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2))
    curves(rows);validation(summary);report(summary)
    print('REPORT_READY',REPORT)


if __name__=='__main__':main()
