# 数据流水线：输入、输出与数据质量说明

本文给非开发同事看：每一类输入是什么、来自哪里、在哪个环节使用、输出什么，以及目前哪些输入**不干净**。

---

## 1. 五类输入，先分清

| 类别 | 目录/文件 | 一句话解释 | 是否可直接当训练标签 |
|---|---|---|---|
| 原始文档 | `data/inputs/prod_review/docs/{train,test}` | 从送审文件抽出的纯文本，一篇一个 `.txt`，文件名是任务 `doc_id` | 否，先清洗 |
| 切分清单 | `data/inputs/prod_review/splits/{train_306,test_193}.jsonl` | 只记录 `doc_id`、原文路径、split，不包含正文 | 否 |
| 生产记录 | `data/inputs/prod_review/tasks/` | 生产审查的过程记录：`index.jsonl`、`messages`、`trajectory`、`runs`、`results`、`traces` | 否，是原始行为记录 |
| 生产摘要 | `summaries_train/`、`summary_items_train.jsonl` | 生产审查的报告/摘要和表格式问题行 | 否，只能当参考 |
| 审查问题导出 | `data/审查问题导出_20261102.xlsx` | 人工/系统导出的问题明细，带 `是否应用=like` | 是，经筛选后可用 |
| 已发布标准 | `data/inputs/standards/` | 用于构造“正确样本”的已发布标准 PDF | 需切片、绑定 Skill |
| 规则资产 | `rule_matrix.json`、`sft_pipeline/skills/`、`DATA_CONTRACT.md` | 14 个 Skill、238 条任务、规则矩阵和数据契约 | 是规则，不是样本 |

### 1.1 `docs` 是什么

- 每篇送审文件抽出的**纯文本**；
- 文件名就是 `doc_id`，例如 `001cec0a-....txt`；
- 它可能来自 docx、pdf 或 OCR；
- 它**不是原始文件本身**，也不保证干净：可能有重复、编制说明、截断、乱码。

### 1.2 `splits` 是什么

- 一行一个文档：

```json
{"doc_id":"001cec0a-...","standard_id":"","source_text":"data\\inputs\\prod_review\\docs\\train\\001cec0a-....txt","split":"train"}
```

- 它只决定“这篇文档属于 train 还是 test”；
- 不包含正文、不包含标签；
- 目前 train 306、test 193，按 `doc_id` 切分，**不是按文档内容切分**。

### 1.3 `messages` 是什么

- 一次生产审查的完整对话记录：
  - system prompt；
  - 读取到的文档内容；
  - 主 Agent 调工具、派子 Agent 的过程；
  - 子 Agent 返回的 findings；
  - 最终报告/摘要。
- 它是**过程记录**，不是干净标签；里面有多个模型、多个 Skill、低置信、重复和中间结果。

### 1.4 `tasks` 是什么

- `index.jsonl`：717 条生产任务索引，`doc_id → messages / trajectory / runs / results`；
- `messages/`：713 份最终对话；
- `trajectory/`：639 份 Agent 语义轨迹；
- `runs/`：1,714 份 run0/1/2 轨迹；
- `results/`：34 份 job 结果；
- `traces/`：234 份逐次模型调用 trace。

### 1.5 `summaries_train` / `summary_items` 是什么

- `summaries_train` 306 份生产报告/摘要，其中 177 份有“详细问题清单”，129 份只有摘要；
- `summary_items_train.jsonl` 3,535 行表格式问题行，只有问题、章节等，没有原文/建议；
- **两者都不是专家金标**，只能做参考、弱校验和召回提示。

### 1.6 `xlsx` 是什么

- 10,637 行审查问题明细；
- 关键列：`任务ID`（= `doc_id`）、`章节`、`问题标题`、`原文内容`、`问题描述`、`修改建议`、`置信度`、`是否应用`；
- `是否应用=like` 视为人工确认；
- 649 个审查记录、647 个任务 ID，其中 594 个能对回现有文档。

### 1.7 `standards` 是什么

- 1,062 份已发布标准 PDF；
- 不是所有都能用于“正确样本”：
  - 文件名以 `GBT` 开头 331 份、`GB` 开头 33 份，合计 365 份；
  - 其中 2020 年之后只有 **108 份**（GBT 91 + GB 17）；
  - 108 份里只有 **11 份已有 txt**，**97 份需要 OCR**；
  - 其余 689 份是 `JTT`（行业标准），不符合本次“GB/GBT”要求。

---

## 2. 各环节输入/输出

| 环节 | 输入 | 处理 | 输出 | 当前状态 |
|---|---|---|---|---|
| A 层：xlsx | xlsx、`docs`、`splits`、`tasks/messages`、`rule_matrix` | 过滤 7.10 后 + like；关联 `任务ID`；定位原文；按窗口合并多发现 | `data/runs/sft/xlsx_a/{train,dev,accept}.jsonl` + `report.json` | **2,300 条**（train 2,014 / dev 286 / accept 0） |
| A 层：旧 tasks | `tasks/index.jsonl`、`messages`、`trajectory`、`runs`、`docs`、`splits`、`rule_matrix` | 抽 final/rejected/NA；窗口 1,200；映射 Skill/task_code | `data/runs/sft/a_layer/{train,dev,accept}.jsonl` | 20 篇试点 253 条；全量未跑 |
| B 层：已发布标准 | 108 份 GB/GBT 2020+ PDF、OCR 缓存、`rule_matrix`、教师 API | 抽文本/OCR → 切片 → 教师绑定 Skill → checks 合规/不适用，findings 为空 | `data/runs/sft/b_layer/{train,dev,accept}.jsonl` | **0 条**；未开始 |
| 合并 | A-xlsx + A-旧 + B + 后续 C/D/E | 按 `sample_id` 和内容去重；家族配比；长度统计 | `data/runs/sft/merged/{train,dev,accept}.jsonl` + report | 未开始 |
| 微调 | merged 数据、Qwen3.8-27B、LoRA 配置 | LLaMA-Factory + DeepSpeed | LoRA adapter / 模型 | 未开始 |

### 2.1 A 层 xlsx 的过滤口径

```text
10,637 行
→ 只保留 审查时间 > 2026-07-10
→ 只保留 是否应用=like
→ 丢弃 test 任务
→ 任务必须能对回现有 docs
→ 问题描述/修改建议/章节非空
→ 原文能在文档中逐字定位
→ 按 Skill + 窗口合并
→ 2,300 条样本
```

当前输出全部是“违规”正样本；没有 rejected/near_miss/not_applicable。负样本要靠 B/C/D/E 层补。

### 2.2 B 层要做什么

```text
108 份 GB/GBT 2020+ PDF
→ 11 份已有 txt，97 份 OCR
→ 按条款/术语/表格/附录切片
→ 教师判断该切片适用哪个 Skill
→ 输出 checks：合规 / 不适用 / 无法判断
→ findings 为空
→ 作为“应该查不出问题”的正确样本
```

**产能提醒**：5 篇 pilot 切出 237 个 material，约 47 个/标准；108 份约 5,100 个 material。若一个 material 只绑 1 个 Skill，B 层约 5,000 条；要到 1 万，需要平均每个 material 绑 2 个 Skill，或把切片做到条款级。

### 2.3 A 层清洗后的实际产量

| 产物 | 总数 | 标准正文 | 编制说明 |
|---|---:|---:|---:|
| xlsx A 层（clean） | 1,773 | 1,216 | 557 |
| 旧 tasks A 层（clean） | 3,800 | 2,803 | 997 |
| 两者合并去重 | **5,351** | **3,865** | 1,486 |
| 合并后 train / dev | 4,722 / 629 | — | — |

和目标 1 万相比：

- 按“所有 A 层样本”算：**5,351 / 10,000 = 53.5%**；
- 按“标准正文正样本”算：**3,865 / 10,000 = 38.7%**。

A 层已经不是只有试点，但离 1 万仍有明显差距。

---

## 3. 当前输入里的杂质（重点）

### 3.1 文档重复与 test 泄漏（最严重）

按全文 MD5 去重后：

| 项 | 数量 |
|---|---:|
| train 文档 | 306 |
| train 唯一文本 | **219** |
| train 内部重复多余文档 | **87** |
| test 文档 | 193 |
| test 唯一文本 | **120** |
| test 内部重复多余文档 | **73** |
| train/test 同一文本跨 split | **23 组** |
| 跨 split 涉及文档 | **173** |
| 全部文档 | 499 |
| 全部唯一文本 | **316** |

影响：

- 499 篇文档只有 316 篇内容不同；
- test 里 120 篇唯一文本中，只有 **97 篇是 train 里没有的**；
- 有 23 组文档同时出现在 train 和 test，**属于测试泄漏**；
- 这是按 `doc_id`（任务 ID）切分、不是按文档内容切分造成的。

**处理建议**：在任何训练/评测前，按全文哈希合并重复文档，重新按“唯一文档/标准系列”切分 train/dev/accept，确保 test 内容完全没有在 train 出现。

### 3.2 编制说明

| 分片 | 总数 | 编制说明 | 占比 |
|---|---:|---:|---:|
| train | 306 | **88** | 28.8% |
| test | 193 | **63** | 32.6% |

编制说明不是标准正文，GB/T 1.1 多数审查维度不适用。它们不能和标准正文正样本混在一起算 P/R，建议标 `doc_kind=编制说明`，作为 `not_applicable` 或单独成集。

### 3.3 文档过短 / 截断 / 乱码

| 问题 | train | test |
|---|---:|---:|
| 正文 < 500 字符 | 8 | 5 |
| 正文 < 100 字符 | 8 | 5 |
| 带截断标记或 ≥100,000 字符 | 2 | 2 |
| 疑似乱码（汉字占比过低） | 1 | 2 |
| 含替换字符 `�` | 0 | 0 |

最短正文只有 23 字符，基本不可用；建议训练/评测前直接过滤。

### 3.4 生产记录不完整

| 项 | 数量 |
|---|---:|
| 生产任务索引 | 717 |
| train / test / extra | 306 / 184 / 227 |
| 缺 messages | 4 |
| 缺 trajectory | 78 |
| 有 runs | 645 |
| 有 results | 34 |

`extra` 227 个任务没有独立全文目录（`docs` 只有 train/test）；旧 A 层只能从轨迹里回退取文本，覆盖不完整。

### 3.5 生产模型不统一

生产 runs 里的模型：

```text
deepseek-v4-pro    1,285 次
deepseek-v4-flash    236 次
deepseek-flash       193 次
```

做 A 层时如果混用，会把不同能力的教师行为混在一起；建议优先只用 `deepseek-v4-pro`，flash 只做低质量/补充来源。

### 3.6 生产摘要不是金标

- `summaries_train` 306 份，177 份详细、129 份只有摘要；
- `summary_items` 3,535 行，只有问题行，没有原文和建议；
- 旧 production 同模型重复运行的问题集 F1 只有约 **0.42**；
- 不能把单次旧摘要当专家金标。

### 3.7 xlsx 的杂质

| 项 | 行数 |
|---|---:|
| 原始 | 10,637 |
| test 任务 | 2,735 |
| 7.10 之前 | 2,246 |
| 非 like | 124 |
| 原文定位失败 | 1,259 |
| 任务不在现有 docs 中 | 795 |
| 修改建议为空 | 225 |
| Skill 无法恢复 | 98 |
| 重复 | 29 |
| 问题描述为空 | 4 |
| 章节为空 | 2 |
| 最终样本 | **2,300** |

xlsx 只保留人工确认的正样本；低置信但 like 的样本保留为低置信正样本，没有把 low 当 rejected。

### 3.8 已发布标准不是“拿来就能用”

- 1,062 份 PDF 中只有 365 份以 GB/GBT 开头；
- 2020 年之后只有 **108 份**；
- 其中只有 **11 份有 txt**，97 份要先 OCR；
- 其余 689 份是 JTT，不符合本次 B 层“GB/GBT”范围。

### 3.9 清洗结果（2026-11-03 已执行）

已按全文哈希去重、按标准系列重切、标 `doc_kind`、过滤过短/截断文档：

| 项 | 数量 |
|---|---:|
| 输入文档 | 499 |
| 唯一文本 | 316 |
| 重复文档 | 183 |
| 清洗前跨 split 重复组 | 23 |
| 可训练/评测的 ready 文档 | 301 |
| 排除：过短 | 13 |
| 排除：截断 | 2 |
| 标准正文 | 228 |
| 编制说明 | 73 |
| clean train / dev / accept | 186 / 34 / 81 |
| 其中标准正文 | 148 / 24 / 56 |
| 其中编制说明 | 38 / 10 / 25 |
| train/dev/accept 全文哈希重叠 | 0 |
| 同一标准系列跨 split | 0 |

输出：

```text
data/inputs/prod_review/clean/
  manifest.jsonl
  duplicates.jsonl
  splits/{train,dev,accept}.jsonl
  splits/{train,dev,accept}_standard.jsonl
  report.json
```

说明：

- 原 193 份 test 去重后只剩 **81 份唯一文档（其中标准正文 56 份）**；这是重复文档造成的，不是清洗误删。
- 所有 clean split 已保证无全文重复、无同系列跨 split，test 不再泄漏。
- A 层 xlsx 和旧 tasks 已按 clean 映射重新去重，见下一节。

---

## 4. 对领导汇报时怎么说

可以按这三句话讲：

1. **输入分五类**：原始文档、生产记录、生产摘要、审查问题导出、已发布标准；前四类做 A 层“找错误”，第五类做 B 层“正确样本”。
2. **当前 A 层已产出 2,300 条可用样本；B 层还是 0 条**，B 层要先解决 108 份标准中 97 份的 OCR，再切片和绑定 Skill。
3. **输入不干净，必须先清洗**：499 篇文档只有 316 篇内容不同，23 组 train/test 重复，属于测试泄漏；另有 88+63 篇编制说明、13 篇过短文档。清洗后再放量，否则训练和评测都会失真。

---

## 5. 建议的清洗顺序

1. **按全文哈希去重**，得到唯一文档集合；
2. **重新切 train/dev/accept**：按唯一文档/标准系列切，不再按任务 ID；
3. **标 `doc_kind`**：标准正文 / 编制说明；
4. **过滤**：<500 字符、截断、乱码；
5. **重新生成 A 层 xlsx 和 A 层旧 tasks**：只使用清洗后的 train/extra 文档；
6. **B 层**：只取 108 份 GB/GBT 2020+，先 5 份 pilot，再全量；
7. **合并**：A 正样本 + B 合规/不适用样本，按家族配比和长度统计后进入微调。
