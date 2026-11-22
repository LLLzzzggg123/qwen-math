# 两组无需新增标注的全量GRPO方案

2026-11-04。N1/N2均已完成812步训练和完整112Val，见[最终验证结果](grpo_no_annotation_full_results.md)。N2的[241Test](grpo_noann_n2_test.md)也完成；下文保留原方案与启动记录。已有训练、标注和权重保留。

## 实验选择

| 实验 | 物理GPU | 奖励 | 截断回答的直接Loss |
| --- | --- | --- | --- |
| N1：完整循环检测 | 2 | C_outer − 0.10 P_loop | overlong_filter=true，整条屏蔽 |
| N2：循环检测＋截断Mask消融 | 3 | 与N1完全相同 | overlong_filter=false，保留生成出的回答Token |

两组从同一SFT B重新开始，参考adapter也固定为SFT B，不接着96题的新标注实验训练。
N2不是第二种奖励公式，而是相同奖励下的Loss Mask消融。两组唯一算法差异为overlong_filter。
两组直接比较可回答“保留截断轨迹的直接Loss有什么影响”；不能仅凭两组都提升就证明新循环检测有效。
旧word4全量版本仅作历史参考；本轮没有第三张卡上的同时对照，也没有多seed重复。

## 不新增逐题标签

- 全量原Train数学812题，原Validation112题；不合并划分，不使用本次96/32题的额外标签。
- 沿用原v2完整图文Prompt，保留context、问题、全部文字选项；只要求末行FINAL_ANSWER，不要求VISUAL_FACTS等新字段。
- 外层正确性C_outer使用原数据已有选项答案，严格判分保持原样。
- P_loop只从生成文本/真实生成Token计算，不要求过程、内层值或视觉事实金标。
- 不使用原assistant rationale作为在线生成输入；不新增裁判模型或额外标注API。

## 循环惩罚的拟定实现

继续保留已有大小写不敏感、按空白分词的word4重复比例P_word。
补充两类局部检测：

1. 字符退化：连续相同字符至少256个，或短字符片段周期性重复，至少8次且总跨度至少256字符。
2. Token退化：只检查实际completion Token，周期1—8个Token，至少8次且总跨度至少256Token。

字符/Token惩罚按重复区间覆盖比例归一到[0,1]；重叠区间取并集，不反复累计。同一段开头首次出现的正常片段不当重复。
组合为P_loop=max(P_word,P_char,P_token)，总重复扣分仍最多0.10，避免多检测器对同一循环叠加重罚。
已完成实现和Smoke。原拟定64/128跨度会误伤合法100位整数，已在正式前按Train反例将局部门槛统一提高至256；这不代表所有超长数字都一定是循环，仍需复核误伤。
正式前只用Train旧轨迹检查漏检、正常公式误伤、真假题及重复数字；先冻结检测规则，再共同应用于N1/N2。
这项检查是少量规则验收，不是为812道题另建监督标签；不根据Test错题调检测阈值。

## 为什么本轮不选软长度奖励

旧重复惩罚全量Train的真实rollout统计：3248条回答，170条截断；未截断且超过1024Token的46条，超过1536Token的仅9条。
若从1536Token开始扣分并保留overlong_filter=true，能直接参与更新的超长轨迹覆盖很低。
因此优先研究截断Mask，而非在本轮额外叠加软长度、独立格式或多数投票奖励。
软超长与截断过滤是不同机制，参考[DAPO §3.4](https://arxiv.org/html/2503.14476v1#S3.SS4)。
已有word n-gram思路可参考[Open-R1奖励实现](https://github.com/huggingface/open-r1/blob/main/src/open_r1/rewards.py)；新增字符/Token规则属于本项目拟议扩展，不是宣称复现论文同一实现。

## 共同配置

| 项目 | 两组共同设置 |
| --- | --- |
| 初始化/参考 | Qwen3-VL-4B + qwen3vl4b_m3cot_cot_v2_b_r16 |
| 环境 | 既有envs/vlm-rl，固定本地ms-swift；不升级环境、不切换rollout后端 |
| 可训练参数 | 语言LoRA约3303万，r16/alpha32/dropout0，FP32 LoRA |
| 冻结 | 原始模型、视觉编码器和对齐模块；参考adapter保持冻结 |
| 数据/轮数 | 相同812题、相同顺序、seed42，各1epoch，预期812optimizer steps |
| 在线采样 | G4、generation_batch4、micro1、累积4 |
| 输出预算 | 最大新生成2048，总长4096；重新检查全量Prompt长度 |
| 图片 | max589824 / min1024像素 |
| 温度 | temperature0.8、top_p0.9、top_k20 |
| 优化 | LR1e-6 constant、beta0.04、epsilon0.2、梯度裁剪1 |
| 记录 | 每步指标/逐条rollout，保存真实Token、EOS、finish_reason、实际batch Mask及奖励/Advantage |
| 保存 | 每100步、最后812步及final_adapter，保留本轮所有检查点，独立命名不覆盖 |

N2保留的是已经生成部分的Loss，不是能计算尚未生成的Token。
它会同时纳入“明显循环而截断”和“合理长推理但没写完”的回答；后者最终答案缺失仍为C_outer=0，存在截断奖励噪声。
负的原始奖励也不保证负Advantage：GRPO取决于组内相对排名，必须记录真正参与Loss的轨迹及其Advantage。
因此不预设N2必然更好，不同时改变beta、输出长度或奖励权重。

## 执行与评估

1. 实现并验收同一检测器：正常短算式、必要条件复述、连续0、短Token周期、完整/截断回答；核对奖励元数据和Mask。
2. 两组各3步真实Smoke，检查梯度、策略/参考冻结、奖励矩阵和截断Mask；正式重新从SFT B初始化。
3. GPU2/3并行完整1epoch，关闭原生epoch随机验证，避免已发现的末尾重复触发问题。
4. 用LlamaFactory、原v2 Prompt、贪婪、max_new_tokens4096、batch4对完整112Val评估。共同SFT B起点须用同协议补齐，不能用新Prompt的32题成绩替代。
5. 报告准确率/解析率、字符与Token循环率、训练真实截断率、生成长度、用时、KL及有效更新轨迹数。LF默认输出没有真实EOS信息，评测截断率未经新增记录不能臆断。
6. 比较N1/N2翻转题和正常长推理是否被压缩。本轮不自动跑Test、不自动扩到多epoch；先用Val检查方法是否成立。

## 明早验收与耗时

既有全量812题纯训练约13小时34分（平均60秒/step），当时两遍随机验证另花约3小时26分。
刚完成的96题Pilot约61/66分钟，但题目经过短且可核验的筛选，不能用它的速度承诺812题全量完成时间。
两组并行预留约12—16小时纯训练，之后另加独立Val评测；N2计算的有效长序列更多，耗时仍不确定。

按11月4日02点多估算，若随即启动，最终结果大约在11月4日下午至晚间。若验收指11月4日早上，应验收启动/健康状态与中间checkpoint，不能承诺届时两组全量完成。
若指11月5日早上，时间预算相对充足，但仍需以实际运行状态为准。
不因验收时间到了自动提前结束epoch，不静默减少题数、G或输出预算。

明早可查看：启动参数和数据哈希、实际step、最近奖励/梯度/KL、已保存检查点、循环及截断轨迹的实际Mask与Advantage。
如果仍训练中则报告预计剩余时间，不把中间训练奖励当作验证准确率。


## 实际启动与验收记录

- 启动时间：2026-11-04 02:41:50左右（北京时间）。两组预期各812步，正式起点仍为SFT B。
- N1：GPU2，`m3cot_noann_n1_full_20261104`；N2：GPU3，`m3cot_noann_n2_full_20261104`。
- 训练日志：`results/visualmath/grpo/<run-name>/status.json`、`metrics.jsonl`、`rollouts.jsonl`、`loss_mask_audit.jsonl`。
- 控制台：`results/visualmath/grpo/launches/<run-name>.train.log`；worker日志和PID：`<run-name>.worker.log`、`<run-name>.worker.json`、`<run-name>.launch.json`。
- 权重：`models/adapters/visualmath/grpo/<run-name>/checkpoint-*`和完成后的`final_adapter/`。
- worker每30分钟在本地写`<run-name>.monitor.jsonl`，不发API请求、不自动改参。异常退出会记录failed并停止后续评测。
- 正式前两组均完成3步真实Smoke，各更新504个策略张量；参考adapter及抽查基础权重未变，权重/梯度数值有限。前两组采样奖励相同且KL为0，梯度为0是预期的GRPO同分组现象；第三组形成非零梯度并更新。
- 故意限制64Token的独立Mask检查，两组各4条均截断：上游实际返回N1有效Loss Token数0，N2有效数64。这不是仅按配置推测；检查权重未带入正式训练。
- 检测器冻结与验收：`results/visualmath/grpo/no_annotation_checks_frozen_20261104/checks.json`、`smoke_checks.json`。旧Train3248条中，字符检测命中10条、Token检测命中6条，6条的惩罚比原word4高出0.05以上；命中不等于已经证明正确，已复核14个抽样轨迹，未创建新监督金标。
- 早期64门槛草稿和Mask检查在`no_annotation_checks_20261104/`保留，正式采用256门槛，哈希/参数写入run_manifest与启动代码快照。
- 两组完整812Train/112Val输入字节相同，只有overlong_filter和各自数据/输出目录路径不同；没有读取额外reward_labels。
- 代码快照：`results/visualmath/grpo/launches/<run-name>.source_snapshot/`；模型adapter与源数据SHA见每个run的manifest。

共同SFT B的112Val评估也已启动：`m3cot_noann_sft_b_val112_20261104`，只读推理，非第三个训练任务。它暂与GPU2训练共用，已按显存预算检查，可能影响N1早期速度，不用于系统性能公平对比。
三个模型的Val结果都保存在`results/visualmath/grpo/eval/<run-name>/`。N1/N2完成后自动按原v2 Prompt、贪婪4096、batch4评完整112Val。
全部完成后自动生成`reports/grpo_no_annotation_full_results.md`和`results/visualmath/grpo/eval/noann_full_comparison_20261104.json`。只在本地保存结果，不自动跑Test。

启动后核验快照（实时进度以status.json为准）：

```json
{
  "checked_at": "2026-11-04T02:44:41.267330+08:00",
  "runs": {
    "1": {
      "status": "running",
      "step": 2,
      "max_steps": 812,
      "worker": {
        "stage": "training",
        "worker_pid": 1826128,
        "train_pid": 1826132,
        "gpu": "2",
        "at": "2026-11-04T02:41:49.940634+08:00"
      }
    },
    "2": {
      "status": "running",
      "step": 3,
      "max_steps": 812,
      "worker": {
        "stage": "training",
        "worker_pid": 1826133,
        "train_pid": 1826139,
        "gpu": "3",
        "at": "2026-11-04T02:41:50.008325+08:00"
      }
    }
  }
}
```
