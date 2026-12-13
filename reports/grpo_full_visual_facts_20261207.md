# M3CoT 全量 Train 视觉奖励参考事实


本文中的代码路径从项目根目录起算，可在实验工作区查阅。
本轮为 M3CoT 数学 Train 的 812 道题建立逐题视觉事实索引，供下一轮 `C + P + V` 的 `V` 读取。训练题依旧由原图、题面、上下文和选项组成。视觉参考事实由奖励端通过题目 ID 读取，标准答案仍由原来的 `C` 评分。此次工作只生成和审查参考标签。

## 结果

全量索引覆盖 **812/812 道**。其中 **805 道可以启用视觉奖励，覆盖率 99.14%，共 1,736 条事实**。其余 7 道保留在训练集里，`V=0`。

| 图像证据类型 | 全部题数 | 可启用 `V` | 保留 `V=0` |
| --- | ---: | ---: | ---: |
| 题目截图 OCR | 623 | 620 | 3 |
| 图形或绘图 | 166 | 165 | 1 |
| 表格 | 23 | 20 | 3 |
| 合计 | 812 | 805 | 7 |

- 805 道中，80 道沿用此前复审的事实，101 道采用本轮助手直接核图修订，624 道采用模型提取与复核结果。第一轮留下的 61 道空标注题已逐图复查，其中 58 道补回了清晰可见的题设。
- 对自动通过的条目按预先固定的哈希顺序抽查了 28 道、61 条事实。23 道原样保留，4 道改写，1 道因截图文字与配图冲突暂停视觉奖励。`mathematics-67` 的图上给出了两个斜率，自动结果却将其分别指派给 `QP` 和 `RP`。修订只保留相交点、两个给定斜率和图上标记的交点。`mathematics-987` 的自动结果把题目要求混进参考事实，修订只保留外接圆和两个已知角。这个样本用于查错，不能当作全部事实的准确率。 抽查记录 `datasets/manifests/visualmath/visual_facts_full_20261207/sample_audit.json`
- 7 道暂停 `V` 的题有图文冲突、问法歧义、重复选项或同一截图合并不同题面等问题。逐题原因留在复核记录里。 逐图复核记录 `datasets/manifests/visualmath/visual_facts_full_20261207/assistant_review.json`

## 标注依据

- 收录解题相关的直接图像证据，包括截图里的题设公式和数值、图形上的标记、表格中的行列对应。不从比例外观推断长度或相等关系，也不收录计算结果、选项值、最终答案和外层题面已给出的事实。
- 复用 CPV80 原图复审后的 80 道、224 条事实。剩余 732 道中，189 道有历史读图槽位可作线索，543 道从原始图片开始提取。历史槽位和原始解答只提供找图位置的线索，候选必须回到原图核对。
- 用本地 `Qwen3-VL-4B-Instruct` 按图提取候选，再用同一权重、不同提示词逐条判定原图是否支持候选。第二遍输入不含第一遍的证据描述、旧槽位或原始解答。每道有候选的题另外插入一条改动数值的负例，判为真就暂停整题自动放行，保留记录供复审。
- 合并时额外剔除 25 条自动通过但含问句、明显答案措辞或完全照录外层题面的候选。原始候选和剔除记录可用于追溯。 剔除记录 `datasets/manifests/visualmath/visual_facts_full_20261207/scope_removals.json`
- 助手直接核图记录单独保存。自动提取和模型复核共享模型权重，相同的误读也可能出现在两遍。这里的参考标签属于研究用标注，人工金标字段保持为 `false`。

## 逐题清单和溯源

| 文件 | 内容 |
| --- | --- |
| train_visual_facts.jsonl `datasets/manifests/visualmath/visual_facts_full_20261207/train_visual_facts.jsonl` | 每题一行，记录 `sample_id`、原始文件和行号、图像 SHA-256、资格状态及编号事实。`facts` 为空时该题视觉分固定为 0。 |
| coverage.json `datasets/manifests/visualmath/visual_facts_full_20261207/coverage.json` | 按来源、题型、审核状态统计总数、有效题数和事实条数，以及清单 SHA-256。 |
| assistant_review.json `datasets/manifests/visualmath/visual_facts_full_20261207/assistant_review.json` | 助手逐图修订、证据位置和保留空事实的原因。 |
| source_manifest.json `datasets/manifests/visualmath/visual_facts_full_20261207/source_manifest.json` | 输入哈希、提取代码哈希和两轮提示词。两个分片各自保存候选、逐图复核输出及分片 ID 清单。 |
| verification_summary.json `datasets/manifests/visualmath/visual_facts_full_20261207/verification_summary.json` | 最终清单的事实条数、来源与 Val/Test 精确重叠检查。 |

本次与原始 Train Parquet 对齐了 812 道题的 ID、原始行、题面、选项、答案和图像字节。Train 内部 812 张图片的文件哈希各不相同。与原始 Validation、Test 的 ID 与图像文件哈希交集均为 0。此检查覆盖精确匹配。

## 奖励端读取方式

用 `sample_id` 查找事实列表，把 `facts[].text` 作为裁判的参考事实，并继续按 `C`、`P`、`V` 记录独立原始分和加权贡献。`V` 的分母为该题参考事实条数。每一步另外记录有标注的题数和裁判成功的题数，便于区分视觉得分变化与有效覆盖变化。该清单尚未接入在线 GRPO。
