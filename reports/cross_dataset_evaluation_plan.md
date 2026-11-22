# 跨数据集评测方案 v3：两份权重、两个集合

本方案取代此前五权重方案。用户再次要求缩减权重数量。本轮只回答：本次P2 GRPO相对SFT B是否改善跨来源表现。当前planned_not_started，未启动GPU任务。

## 固定权重

- SFT B：models/adapters/visualmath/qwen3vl4b_m3cot_cot_v2_b_r16/。
- P2：models/adapters/visualmath/grpo/m3cot_process_p2_20261105/final_adapter/，固定64步终点。

基础模型均为models/Qwen3-VL-4B-Instruct。已核对的adapter配置、权重SHA256及原始数据清单保存在configs/visualmath/inference/cross_dataset/plan_v1.json，scope_revision=3。

不跑原始4B、旧word4-800或P1。本轮不据此比较P1与P2的错误惩罚增量，也不单独证明过程项的因果收益；只比较两份实际模型。

## 两套测试与GPU排程

| 独立队列顺序 | GPU2：SFT B | GPU3：P2 |
| --- | --- | --- |
| 1 | MathVista完整testmini，1000题 | 同一1000题 |
| 2 | MathVerse Vision Dominant，788题 | 同一788题 |

每卡同一时刻一个任务，完成后接下一项，不等待另一卡。执行前取得物理GPU锁、检查进程与显存，不占用GPU0/1或中断其他用户任务。

共4个完整任务、3576条回答，每卡1788条。暂不跑MMK12、Geometry3K、MathVerse其他版本，不重跑M3CoT。MathVerse只代表Vision Dominant分版本，不是3940条完整总分；不同集合分别报分。

按此前241题约2GPU小时粗估，共约29.7GPU小时，双卡约15小时，安排约15—18小时更稳妥；适配开发时间另计，实际长输出可能使时间超出范围。前几批只更新ETA，不改生成参数。

## 固定协议与前置适配

- 继续用既有LlamaFactory环境；qwen3_vl_nothink、greedy、输出4096 Token、batch4、cutoff4096、pixels589824/1024、seed42、解码repetition_penalty1.0，不升级环境。
- MathVista保留query、choices、unit、precision和答案类型；MathVerse筛problem_version=Vision Dominant，固定query_cot风格。统一最终答案约定，同数据集两模型实际Prompt一致。
- 先完成两套LF注册及本地判分器，CPU核验全部字段、图片、标签与模板长度；核对实际M3CoT812条训练图像与新测试图像的精确重叠及已有近似同源候选。生成输入不能含gold或参考推理。
- 在合成正反例及Train/Val开发题验收解析与少量生成，冻结数据/Prompt/判分器/配置/代码哈希后再跑完整Test；不在新Test上调参或按分数提前停止。
- 本轮不调用付费判题API。按选择、数值精度、列表及安全数学等价分别判分，解析失败与unresolved单独记录。明确标为本地研究协议，不冒充官方排行榜分数。保留全部原始预测，未来可另加官方判分。
- 尽可能记录真实输出Token及EOS；若默认LF入口缺少真实结束信息，截断率标unknown，不能用缺最终答案推断截断。
- 技术失败保留日志并停止出错任务，不静默改参、删题或换checkpoint。

## 交付

- 机器计划：configs/visualmath/inference/cross_dataset/plan_v1.json。
- 派生数据拟存datasets/processed/visualmath/eval/cross_dataset_v1/。
- 逐题输出拟存results/visualmath/cross_dataset/v1/<dataset>/<model>/。
- 进度拟存outputs/logs/visualmath/cross_dataset/v1/，后台每30分钟记录，减少API轮询。
- 汇总拟存单一报告reports/cross_dataset_evaluation_report.md。

最终每个集合各报SFT B/P2的正确率、解析率、未决数量、分题型/来源统计、耗时及显存；逐题记录修正和退步及配对不确定性。不混合不同集合为独立总分。模型预训练是否见过这些题仍未知。

提供方说明：MathVista https://github.com/lupantech/MathVista#-evaluations-on-mathvista ；MathVerse https://github.com/ZrrSkywalker/MathVerse#-evaluation-by-yourself 。官方答案抽取/匹配与本地规则的区别需如实报告。

## 本次执行记录

2026-11-05 21:11:31（北京时间）已按本方案启动GPU2/SFT B与GPU3/P2后台队列。计划文件是批准时快照；实际进度以outputs/logs/visualmath/cross_dataset/v1/gpu2/status.json和gpu3/status.json为准。

- 注册MathVista1000题、MathVerse Vision Dominant788题，以及独立的4题Validation开发检查。
- 全部输入经真实LlamaFactory模板CPU检查：最大Prompt分别927/911 Token，无预处理截断；替换assistant参考答案不会改变输入Token。
- 812张实际训练图像重新核对SHA256，两套新测试均无训练图像字节重叠；两套Benchmark之间有2种同图，分别报分。
- 25个判分正反例通过；1792个参考接口核验通过。其中MathVerse2779原自由答案为重复两行，参考标签仅作单行编码，原始gold完整保留，数学判等固定列为待复核，不删题、不根据模型输出猜是否重复。
- MathVerse多选、E/F选项、括号字母、选项内容标签，以及MathVista一题同值选项映射均保存可追溯转换记录。输入保持原题，不据gold补题干。
- 真实generate Token/EOS在独立入口观察：不改变原generate参数或返回对象；检验实际输入Token、图像来源与顺序、参考labels未传入generate。
- 25个本地反例通过不等于官方判题准确率；MathVerse文本/单位/复杂数学答案仍可能待复核，本轮不调用付费API。

汇总报告为reports/cross_dataset_evaluation_report.md；正式逐题结果位于results/visualmath/cross_dataset/v1/。每卡短检查通过后自动依次跑两套集合，固定模型和参数；失败会停止对应队列并保留日志，不自动改参重跑。

启动验收：两卡4题短检查均通过，已进入MathVista正式1000题；真实Token日志、输入/图像顺序、参考标签隔离与LF解码一致性均通过。后续无需人工逐任务启动，worker自动衔接MathVerse-VD。
