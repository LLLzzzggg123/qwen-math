# 新奖励标注与两组GRPO实验

日期：2026-11-04。已完成96Train、32Validation标注，A/B正式训练已启动（具体step见各run/status.json）。

后续标注池已扩至[256 Train / 64 Val](reward_annotation_expansion_256_64.md)，保存在独立新目录。下文96/32是已完成Pilot的固定规模与历史结果，未被新标注追溯替换；新版本尚未启动训练。

## 标注在哪里

- [逐图查看128道题和标签](reward_v3_annotations.html)：原图、原题、内外层答案、独立推导、读图问题及标准值。
- [训练标签](../datasets/manifests/visualmath/reward_v3/expanded/train_annotations.jsonl)：96道，54代数、32几何、10理论。
- [验证标签](../datasets/manifests/visualmath/reward_v3/expanded/validation_annotations.jsonl)：32道，18代数、10几何、4理论。
- [来源与SHA256清单](../datasets/manifests/visualmath/reward_v3/expanded/manifest.json)。

标签由助手逐图查看、独立推导，并结合原始rationale核对；`human_reviewed=false`，不冒充人类专家审核。
包含先前12道通过初标的Train，本次补足84道Train并另标32道Validation。
同一题保存实际数学结果、正确图内选项、外层选项以及2—6个读图问题；不根据外层真假答案反推图内选项。
来源为原Train812/Validation112；Val原始split保留dev。原始字段、图片字节与Parquet核对一致，原注册文件未修改。
Train/Val图片SHA256交集为0；这不代表已穷尽所有语义近重复。
没有读取Test来选题或制标签，也没有把Val用于更新权重。

当前是小规模方法Pilot，优先选择短且可核验的题，存在选择偏差。96题足以实际跑通、检查奖励是否生效，不能据此声称大规模能力已提升。
除原初标隔离2题外，本次另排除6题：380、1305、9、915、505、1372，原因见[隔离记录](../datasets/manifests/visualmath/reward_v3/expanded/exclusions.jsonl)。
其中有重复正确选项、题图矛盾、多层选项等；未强行制造唯一标签。

## 输入和奖励

两组都从原始4B接同一SFT B，参考adapter也固定为SFT B。Smoke权重不用于正式初始化。
模型输入保留原Context/Question/Choices/图片，替换旧通用输出指令，增加无答案的固定读图问题f1、f2等：

```text
VISUAL_FACTS: {"f1": "value", "f2": "value", ...}
MATH_ANSWER: <实际结果>
IMAGE_CHOICE: <图内字母或NA>
FINAL_ANSWER: <原文字选项的字母>
```

这是**带引导问题的读图实验**；不等于自由生成视觉事实的奖励。A/B输入完全相同，只有B奖励读图答案。
固定问题本身可能帮助推理，因此只能在新协议下比较共同SFT起点、A、B，不能把旧Test百分比当作同协议对照。
标签存于reward_labels元数据，不进入user消息；框架实际加载阶段再次检查元数据未丢失/变化。

```text
A = 外层正确性 + 0.20×内层正确性 − 0.10×word4重复比例
B = A + 0.10×读图问题正确率
```

外层沿用末行FINAL_ANSWER协议；不从推理/boxed猜外层答案。
内层数学结果与图内选项各占一半；无图内选项的两题只评实际结果。
数学支持短数值、分数、根号、简单公式、元组等；白名单AST构造SymPy对象，不执行模型代码。
区间、比较式、文本等做规范化精确匹配/预定义别名；不支持的写法可能失分，逐题日志保留解析结果供复核。
读图只按固定槽比较，不做关键词命中或自由文本裁判；重复字段/JSON重复键不得分。

## 参数与日志

- 环境：既有`envs/vlm-rl`，ms-swift；不升级已有环境，不修改上游源码。
- 冻结基础模型/视觉编码器/对齐模块，只更新语言LoRA 33,030,144参数，r16、alpha32、dropout0，LoRA FP32。
- G4，micro1×累积4，1epoch约96optimizer steps，LR1e-6 constant，KL beta0.04，epsilon0.2。
- temperature0.8、top_p0.9、top_k20，新生成2048，总长4096，图像589824/1024像素预算；seed42。
- 共同Prompt全量CPU处理器检查后最长Train/Val长度记录在各run/preflight.json。
- 保留overlong_filter=true。loss_mask_audit.jsonl从实际GRPOBatch记录回答Token/截断标记，并按锁定上游公式重建有效Mask；不是改变Mask。
- 关闭原生随机epoch验证，避免重复触发；共同验证使用LlamaFactory、贪婪、输出4096、batch4。
- 每32步保存checkpoint，最多3份，结束另存final_adapter；禁止覆盖旧run。

新入口：[train_reward_grpo.py](../scripts/visualmath/train_reward_grpo.py)。配置：[A](../configs/visualmath/grpo/reward_v3_a.json)、[B](../configs/visualmath/grpo/reward_v3_b.json)。
验收：[reward_checks.json](../datasets/manifests/visualmath/reward_v3/expanded/reward_checks.json)，包含128条标准值回读、数学反例、重复键及官方奖励分发/元数据隔离检查。这些构造样例不是模型实测成绩。

原Prompt的B Smoke已实际完成3步，504个策略张量改变，参考adapter与抽查基础权重保持不变。
它也暴露出模型漏输出辅助字段；因此正式前统一强化两组Prompt，重跑共同起点和Smoke。
旧Smoke和旧Prompt验证输出保留作诊断，不混入正式对照。

训练启动后的准确路径、PID、Smoke结论和验证基线将在本报告追加；不提前宣称训练完成。


## 正式执行（2026-11-04）

| 实验 | GPU | run-name | 正式预算 |
| --- | --- | --- | --- |
| A 内层结果 | 2 | reward_v3_a_inner_20261104 | 同一96道Train、1epoch、96步 |
| B 内层＋读图 | 3 | reward_v3_b_visual_20261104 | 同一96道Train、1epoch、96步 |

- 日志：`results/visualmath/grpo/<run-name>/`，其中`status.json`、`metrics.jsonl`、`rollouts.jsonl`、`loss_mask_audit.jsonl`、`parameter_audit.json`和`run_manifest.json`。
- 控制台及worker状态：`results/visualmath/grpo/launches/<run-name>.log`、`<run-name>.worker.json`；PID见`<run-name>.launch.json`。
- 权重：`models/adapters/visualmath/grpo/<run-name>/checkpoint-*`，训练完成另存`final_adapter/`。
- A/B强化提示后的3步检查均完成：各504个策略张量变化，参考adapter全部未变、抽查基础权重未变；保存权重及梯度均有限且梯度非零。B的12条采样内层字段解析12/12，读图JSON解析10/12，未截断。详情见`expanded/smoke_checks.json`。
- 两组数据与顺序完全相同，只差B额外的视觉奖励及其权重。正式起点都是SFT B，未使用任何Smoke权重。
- 共同SFT B验证：`results/visualmath/grpo/eval/reward_v3_sft_b_val32_p2/`。A启动时它仍在GPU2收尾；已检查GPU2空闲显存>30GiB，短时共享只影响速度，不用于性能基准比较。
- 训练完成后worker在原卡调用LlamaFactory独立评估固定32Val，结果为`results/visualmath/grpo/eval/<run-name>/reward_validation_summary.json`与`scored_predictions.jsonl`。训练子进程退出后才加载评测模型，避免同一卡残留训练显存。
- 每个run固定验证输入快照`eval_dataset/`，不会随以后标注池修改而改变；本轮不自动扩至812题、不自动跑Test。

短Smoke约32—40秒/step，96步粗略约1—2小时；长输出/截断会显著延长，先以1—3小时预算观察。这个时间不是完成承诺。

启动后核验：

```json
{
  "A": {
    "run": "reward_v3_a_inner_20261104",
    "status": "running",
    "step": 2,
    "max_steps": 96,
    "loss": 6.36e-06,
    "grad_norm": 0.66466528
  },
  "B": {
    "run": "reward_v3_b_visual_20261104",
    "status": "running",
    "step": 6,
    "max_steps": 96,
    "loss": 1.197e-05,
    "grad_norm": 0.88278204
  }
}
```

以上仅是启动时快照，后续实时进度请看各run/status.json；GPU0/1未使用。


## 完成与共同验证结果（2026-11-04 02:09核验）

A/B均完成96/96步与1epoch，随后LlamaFactory共同32Val的贪婪评测及评分也完成；GPU2/3现已空闲。
A训练61分28秒，B训练65分41秒。两组各保存checkpoint-32、checkpoint-64、checkpoint-96及final_adapter。
两组均504个策略张量改变；参考adapter未变，抽查基础权重未变。

| 模型 | 外层正确数 | 外层准确率 | 内层奖励均值 | 读图奖励均值 | 最终选项解析率 |
| --- | --- | --- | --- | --- | --- |
| 共同SFT B起点 | 22/32 | 68.75% | 0.4375 | 0.359375 | 93.75% |
| A 内层结果 | 21/32 | 65.625% | 0.5000 | 0.427083 | 93.75% |
| B 内层＋读图 | 23/32 | 71.875% | 0.515625 | 0.609375 | 100% |

这里的内层/读图数值是预定义分项奖励均值，不是完整推理正确率；读图均值也受辅助字段解析影响。
B比共同起点多对1道，比A多对2道；32题不足以证明稳定泛化提升，尚未进行本轮Test评估。
读图JSON解析率从起点56.25%升至B的90.625%，因此不能把读图奖励均值的全部提升都解释为感知能力提升。
GRPO Loss可以接近0或为负，不能按SFT交叉熵“越低越好”来解释。

结果路径：

- 共同起点：`results/visualmath/grpo/eval/reward_v3_sft_b_val32_p2/`
- A：`results/visualmath/grpo/eval/reward_v3_a_inner_20261104/`
- B：`results/visualmath/grpo/eval/reward_v3_b_visual_20261104/`

每个目录均有`reward_validation_summary.json`、`scored_predictions.jsonl`与原始`generated_predictions.jsonl`。

全程数值检查：

```json
{
  "reward_v3_a_inner_20261104": {
    "steps": 96,
    "nonfinite": [],
    "loss_range": [
      -0.22893013,
      0.00022407
    ],
    "grad_norm_range": [
      0.00478977,
      2.46596432
    ],
    "kl_range": [
      0.0,
      0.00560247
    ],
    "last10_kl_mean": 0.001164091,
    "peak_vram_gib": 14.52680778503418,
    "sampled_completion_truncation_rate": 0.013020833333333334,
    "runtime_seconds": 3688.0763
  },
  "reward_v3_b_visual_20261104": {
    "steps": 96,
    "nonfinite": [],
    "loss_range": [
      -0.3987062,
      0.00091629
    ],
    "grad_norm_range": [
      0.23901081,
      1.91161931
    ],
    "kl_range": [
      0.0,
      0.02290612
    ],
    "last10_kl_mean": 0.00435164,
    "peak_vram_gib": 14.526740074157715,
    "sampled_completion_truncation_rate": 0.018229166666666668,
    "runtime_seconds": 3941.0317
  }
}
```
