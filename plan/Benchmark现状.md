# Qwen4 引入前的 Benchmark 现状

核对日期为 2026-12-11。依据当前配置、两次 Qwen3.8-27B 预测归档、已有裁判报告及逐行数据整理。本次只读取已有产物，未重新推理或调用裁判。

**当前能回答两个不同的问题。** 11 月的成对裁判结果表明，旧 checkpoint 同时改善了单题严格匹配和空 GT 误报率。12 月已为当前 Adapter1 保存全量预测，可以直接拿来补做同口径裁判。冻结流水线 J→K 的输入包含同 Skill 的多个段及局部样式和页面旁证，仓库现有 L1 分数只覆盖单题输入。

## 实际评测材料

| 项目 | 当前核对结果 |
|---|---|
| 正式 L1 输入 | 训练侧 `eval_test_files` 只配置 `data/datasets/sft_v2/test.jsonl`。3,239 题、59 个 `job_id`、2,991 条 GT finding。2,279 题至少一条 GT，960 题为空 |
| 任务分布 | 规范性审查 1,938 题，语言表达 674 题，内部一致性 627 题 |
| 文档划分 | 当前 v2 的 train 有 201 个文档 ID，dev 有 30 个。分别与 test 核对，ID 交集均为 0。此项核对限于文档 ID |
| 输入长度 | 12 月归档按 Qwen3.8 的 `prompt_tokens` 计，3,218 题 ≤8,192，13 题在 (8,192, 16,384]，8 题 >16,384。只有 21 题超过 8K |
| 数据版本 | 当前磁盘上的 `sft_v1/test.jsonl` 和 `sft_v2/test.jsonl` 字节相同。SHA-256 均为 `24267e341f5e4c3b46fca763be605fb00d907218a43badb7ad34764ec3052b69`，与 12 月 manifest 一致 |
| 书本案例 | `data/runs/official.jsonl` 的 68 题在本地存在，与上述测试集的 sample_id 无交集。旧评估说明列出两份文件，当前配置和 12 月 manifest 仅包含前述 3,239 题，表内成绩均未计入这 68 题 |

一题由 `messages` 中的一条 user 输入、一条 assistant 参考答案以及 `meta.sample_id` 等元数据组成。L1 以该 assistant 答案为 GT。逐行核对后，两轮的 Base 和 LoRA 结果均与当前 test 的 3,239 个 sample_id 顺序一致。11 月 manifest 仅保存旧服务器单文件路径，当时的输入字节哈希无从据此验证。[训练配置](../projects/train/config.json) · [数据读取规则](../projects/benchmark/common.py) · [评估方案](../projects/benchmark/evaluation_plan.md)

## 两次归档分别完成到哪里

| 归档 | 被测 Adapter | 预测 | 语义裁判与产物 |
|---|---|---|---|
| `pred_2611191203` | `outputs/checkpoint-716` | Base、LoRA 各 3,239 条 | 有逐题 evaluate 文件和正式 `report.json`。裁判为 `deepseek-v4.1-flash-1017` |
| `pred_2612051216` | `train_sft_v2/checkpoints` | Base、LoRA 各 3,239 条，含生成、逐题 loss 与汇总输入文件 | 本地有 `audit/per_skill.csv`、`per_doc.csv` 与 `misses.jsonl`。本地缺少逐题语义裁判 evaluate 文件及正式 `report.json` |

两轮 manifest 的 `complete` 描述预测阶段。12 月 Base、LoRA 各有 1 题 loss OOM，生成记录均齐全；生成结束原因为长度上限的分别有 2 和 4 题。按成功计算的目标 token 汇总负对数似然，12 月 GT token loss 为 **0.9118 → 0.3100**。11 月两份 `loss_*.jsonl` 则逐字节相同，故不采用旧轮 loss 差值判断微调收益。[11 月报告](../data/runs/tests/pred_2611191203/report.json) · [12 月 manifest](../data/runs/tests/pred_2612051216/manifest.json) · [12 月漏项审计](../data/runs/tests/pred_2612051216/audit/per_skill.csv)

## 已有正式基线成绩

下表仅对应 **11 月 checkpoint-716**。严格全匹配要求结论一致、全部 finding 一对一匹配，且错误类型、具体位置与问题、修改效果均一致。finding 指标按条聚合，空 GT 误报率按题计算。

| 11 月 L1 指标 | Qwen3.8-27B Base | Qwen3.8-27B + checkpoint-716 |
|---|---:|---:|
| 有效裁判 / 总题数 | 3,222 / 3,239 | 3,234 / 3,239 |
| 严格全匹配率（各自有效题） | 29.86% | 46.29% |
| 结论一致率（各自有效题） | 43.08% | 91.74% |
| finding 完整匹配精确率 | 21.05% | 36.68% |
| finding 完整匹配召回率 | 11.07% | 24.99% |
| finding 完整匹配 F1 | 0.1451 | 0.2973 |
| 单题综合指标 CMCS_L1_GT | 0.1030 | 0.2373 |
| 空 GT 题误报率 | 10.44% | 0.3125% |

在双方都成功裁判的 **3,217 题**上，严格全匹配率为 **29.90% → 46.47%**，558 题由错转对，25 题由对转错。LoRA 在自己的有效题中，2,985 条 GT 只匹配到 811 条具体问题；已匹配的 811 条中，747 条修改效果正确。优先追查召回有直接的数据支持。[逐项指标与计数](../data/runs/tests/pred_2611191203/report.json)

## 当前 Adapter1 的业务漏项

12 月的自动审计按同 Skill 和位置窗口对齐。共命中 **820 / 2,991** 条，漏 **2,171** 条，位置匹配召回 **27.4%**。这个匹配条件比 11 月“完整 finding 匹配”少了语义和修复要求，不能由 24.99% 和 27.4% 推算两个 checkpoint 间的提升。

| Skill | GT 条数 | 命中 | 漏项 | 位置匹配召回 |
|---|---:|---:|---:|---:|
| 08 条款类型 | 804 | 178 | 626 | 22.1% |
| 13 数值与公式 | 316 | 83 | 233 | 26.3% |
| 02 章条结构 | 245 | 73 | 172 | 29.8% |
| 16 语言表达 | 81 | 0 | 81 | 0.0% |

08、13、02 合计 1,031 个漏项，适合检查新底座具体找回哪些业务问题。16 的 81 条来自 5 篇文档，按现有业务优先级保留为回归观察项。判断漏项是否归因于生成模型，还需要确认对应请求里有充分证据。[分 Skill 原表](../data/runs/tests/pred_2612051216/audit/per_skill.csv) · [审计口径与业务优先级](adapter1执行状态.md)

## 运行方式与后续对照

1. **本地预测。** `python -m projects.train.evaluate` 按训练配置加载 Base 和指定 LoRA，保存生成结果与 teacher-forced GT token loss。当前预测上下文 32,768，最大输出 8,192。12 月的两组预测已经具备，补评分时可复用。[预测入口](../projects/train/evaluate.py)
2. **L1 评分。** 在 `projects/benchmark/config.json` 的 `l1.prediction_run_dir` 填写指定归档的绝对路径，再运行 `python -m projects.benchmark`。当前该字段是 `null`，当前裁判配置为 `qwen3.8-max`。脚本先校验 manifest、输入指纹和预测行，再输出逐题结果、配对改进与退化、诊断与修改指标及分层报告。11 月归档使用旧版单文件 manifest；当前入口要求 `config.test_files`。要横比三组模型，须为三组使用一致的 GT、裁判版本和匹配逻辑，并保留裁判覆盖率。[评分配置](../projects/benchmark/config.json) · [评分入口](../projects/benchmark/__main__.py)
3. **冻结版 J→K。** L1 可以复用作单题回归。要比较实际初审，应额外固定同一批 `ReviewJob.prompt`、批次组成、输入证据及生成预算，比较旧 Base、当前 Adapter1 和候选 Base 的可见证据召回、空样本误报、引文定位及视觉请求。现有 L1 入口固定读取 Base/LoRA 两组，本地 GT loss 还依赖权重；API 候选可以比较输出质量，GT loss 可单列为未采集。整篇 `eval_runner`、人工报告和多轮饱和试验有独立产物，其结果还受解析、视觉及复核影响。[Benchmark 说明](../projects/benchmark/README.md) · [冻结版流水线](冻结版流水线数据流与接口样例.md)

本地仍待补齐的是 **12 月当前 Adapter1 的同口径语义成绩**，以及 **冻结 J→K 请求的配对评测**。前者已有生成结果，后者需要固定生产提示和相应的业务参照。本轮盘点未启动 Qwen4 或调用付费裁判。
