# reviewagent 优化方案（v1 草案）

> 2026-12-01。基于 `projects/eval_runner/reviewagent` 当前实现、`data/inputs/prod_review/tasks` 的 1,646 条带用量轨迹，以及 `final_v4/test.jsonl` 的 GT 分布实测。
> 目标：在召回不下降的前提下，替换现有"整篇文档 × 14 Skill 一次喂给 agent"的粗放做法。

## 1. 现状实测

### 1.1 成本结构

| 指标 | 数值 |
| --- | --- |
| 有用量记录的轨迹 | 1,646 条（621 份文档，多数 3 轮） |
| 单轮 prompt tokens 均值 | 543,500 |
| 单轮 p50 / p90 / max | 467,124 / 884,708 / 3,150,014 |
| 单份文档 3 轮合计（中位数） | 1,381,590 |
| 主循环 thought 步骤占用 prompt | 806,651,007（**90.2%**） |
| thought 步骤平均 prompt/次 | 35,974 |
| 主循环调用次数（22,423） vs 子代理调用（5,334） | 约 4:1 |

关键结论：**成本不在子代理，在主循环**。`agent_loop` 每一步都把完整消息历史重发一次，历史里累积了 findings JSON、工具返回和 14 份 skill 的摘要，单步 prompt 膨胀到 3.6 万 tokens。子代理反而只占 9.8%。

### 1.2 质量瓶颈

第一轮 L1：LoRA 召回 27.17%，定位后改对率 92.11%，空 GT 误报率 0.31%。**丢分几乎全在"没找到"，不在"改错"。**

### 1.3 现有实现的稳健性问题

| 问题 | 证据 |
| --- | --- |
| 章节切分被目次污染 | `document_chunk.chunk_by_chapters` 把 `1  范围	1` 这类目次行也当成章边界；实测一份 7 章文档切出 14 个边界，19 块中约一半是目次碎片 |
| 切分工具在基准模式下没被调用 | System prompt 明确只允许 `run_subagents_parallel`；`document_chunk` 已注册但无人调用 |
| 复核时文档被截断 | `reviewer.py:37` 硬编码 40,000 字符；193 份 test 文档中 12 份（6%）超限，复核只看到前缀 |
| findings 提取靠 7 层回退 | `_extract_findings` 从结构化参数一路回退到正则解析散文；生产 267 条最终 issues 中仅 112 条（42%）带合法 skill_id，其余是"结构审查""GB/T 1.1-2020 标准符合性审查"这类自由文本，另有 33 条 `auto_extracted` |
| 语义去重再调一次模型 | `_semantic_merge_findings` 用同一模型做 LLM 去重，额外一轮全量 findings prompt |
| 多轮合并按字符串匹配 | `_merge_multi_run_findings` 用 `(chapter, problem)` 精确去重，措辞不同即漏合并 |

### 1.4 数据侧依据（决定哪些 Skill 可以"切段落快速审"）

生产金标 3,535 条 issue，按"原文是否为短串/含数字单位"做保守估计：

| Skill | GT findings | 可逐字命中的短串占比 |
| --- | ---: | ---: |
| 13_values_formulas | 316 | 93.4% |
| 10_annexes | 206 | 89.3% |
| 09_references_citations | 222 | 87.8% |
| 12_tables | 88 | 87.5% |
| 11_figures | 89 | 79.8% |
| 02_structure_numbering | 245 | 75.5% |
| 07_main_text_elements | 245 | 73.9% |
| 08_clause_types | 804 | 72.0% |
| 01_essential_elements | 124 | 68.5% |
| 14_notes_examples_footnotes | 222 | 64.4% |
| 05_normative_references | 142 | 63.4% |
| 04_scope | 94 | 61.7% |
| 03_document_title | 12 | 58.3% |
| 06_terms_definitions | 101 | 47.5% |

严格正则可判定的 issue 共 509 条（14.4%），集中在：一字线/半角连字符 264、全角括号列项 161、编号不连续 67、标准号缺空格 35、汉字数字计数 31。

必须纠正一个前提：**14 个 Skill 里只有约 4 个是"段落内可判定"的局部规则**。05（引用清单排序）、02（层级一致性）、06（术语全篇出现次数）、09（图/表/公式交叉引用）、10（附录编号）都是**全篇性质**，切段落只会更差。这部分要靠"先抽索引再判断"，不是靠切段。

## 2. 设计原则

1. **确定性优先**：能用代码判定的不用模型（排序、编号连续性、字符全半角）。
2. **局部用局部上下文，全篇用索引**：不把整篇正文喂给任何一次调用。
3. **级联**：便宜的先行，贵的只看便宜处理不了的部分。
4. **单一输出契约**：所有阶段产出同构 finding，带字符偏移，不再用正则从散文反解。
5. **度量先行**：改动前后用同一评测集、同一裁判、同一模型。

## 3. 方案

### P0 修复结构切分（前置，必须）

**做法**：切分前先剥离目次区（从"目次"到"前言"之间的行），再按 `^\d+\s+中文`、`^附录[A-Z]` 切；对超长章再按条（`^\d+\.\d+`）二次切。产出 `heading_tree`（章、条、附录及字符区间）。

**依据**：`Lost in the Middle`（Liu et al., TACL 2024, arXiv:2307.03172）证明长上下文中间段召回显著下降；`Decomposed Prompting`（Khot et al., ICLR 2023, arXiv:2210.02406）说明把任务拆到结构单元上更稳。切分质量是后面所有优化的地基。

**预期**：19 块中约一半的目次碎片消失，单块平均从 ~1,470 字符降到 ~2,500 字符但语义完整。

### P1 确定性检查器（零 token）

**做法**：把 GB/T 1.1 里纯语法的规则写成 linter，直接产出带偏移的 finding：

| 规则 | 对应 Skill | 可检出量（生产金标） |
| --- | --- | --- |
| 标准号缺空格、一字线/半角连字符 | 05/09/13 | 299 |
| 列项括号全半角不一致 | 02 | 161 |
| 条编号不连续、列项未从 1) 开始 | 02 | 67 |
| 汉字数字用于计数 | 13 | 31 |
| 标点全半角混用 | 14 | 13 |

另外三条可以做到精确而非近似：
- 引用清单排序：抽出第 2 章清单 → 按代号分组 + 顺序号数值排序，比对原顺序。
- 图/表/公式引用闭合：抽 `图X`/`表X`/`公式(X)` 的定义集合与引用集合，做差集。
- 术语使用次数：抽第 3 章条目，统计正文出现次数。

**依据**：`PAL: Program-aided Language Models`（Gao et al., ICML 2023, arXiv:2211.10435）——确定性计算交给程序、模型只负责语义判断；`Toolformer`（Schick et al., 2023）同理。GB/T 1.1 的排序、编号、符号规则本质是格式文法，形式化后精确率为 100%，且可解释、可回归测试。

**风险**：linter 误报。所有输出标注 `source: deterministic`，单独统计精确率，低于 95% 的规则先下线。

### P2 段落级快审（小模型）

**做法**：对每个段落，只注入"该段落可判定的 Skill 片段"，一次调用、一次输出 JSON，不再跑 agent 循环。

- Skill 片段按段类型选择：含表格标记 → 12；含数字/单位/公式 → 13；含"应/宜/可/应能" → 08；含 k) 列项 → 02；
- Skill 文本不再整份注入（当前每组 2–3 份共 12–37 KB），改为按 `## 检查要点` 只给对应检查项（约 0.5–1.5 KB）。
- 每段输出严格 JSON schema，温度 0。

**依据**：`Lost in the Middle` 支持短上下文；`RAG`（Lewis et al., NeurIPS 2020, arXiv:2005.11401）支持按需检索规则而非全量注入；`FrugalGPT`（Chen et al., arXiv:2305.05176）与 `RouteLLM`（Ong et al., arXiv:2406.18665）支持"便宜模型先跑、贵模型兜底"的级联。第一轮数据也支持：召回是瓶颈，而召回靠"每条规则都被执行到"，不是靠单次调用更强。

**预期**：19 段 × ~2,900 tokens ≈ 55K tokens/轮，对应当前 543K 的约 1/10。

### P3 全篇检查走索引 + DSV4

**做法**：只对全篇性质的问题调用 DSV4，输入是**索引而非正文**：

```json
{"headings": [...], "references": [...], "figures": [...], "tables": [...],
 "terms": [...], "annex_labels": [...], "clause_types": [{"offset": 1234, "verb": "应"}]}
```

索引约 3–6K tokens（正文中位数 28K 字符≈15–20K tokens，且长尾可达 33 万字符）。DSV4 只判断：层级一致性、术语定义质量、范围表述、名称三要素、引用是否恰当。

**依据**：这是 P1 的延续——能形式化的已被代码解决，剩下的才是语义判断，正是强模型的适用区。级联依据同 P2（FrugalGPT / RouteLLM）；索引化的做法对应 `Lost in the Middle` 的"把相关信息置于近端"。`AutoMix`（Aggarwal et al., arXiv:2310.12963）的自验证思路用于决定是否升级到 DSV4。

**预期**：3–5 次调用 × 4–6K = 15–25K DSV4 tokens/文档，占当前总量的不到 2%。

### P4 窗口化复核 + 分项验证

**做法**：
- 复核只送**证据窗口**：finding 的 `original_text` 偏移 ± 800 字符，不再送 40K 前缀。顺带修掉 `reviewer.py:37` 的截断缺陷。
- 把一次模糊复核拆成三个独立判定：① 原文是否逐字存在；② 规则前提是否成立；③ 建议是否最小修改。三项分别给置信度，任一为 low 则整体降级。
- low 的不直接丢弃，而是路由给 DSV4 复判（当前是直接删，召回损失）。

**依据**：`Chain-of-Verification`（Dhuliawala et al., ACL 2024 Findings, arXiv:2309.11495）——把验证拆成独立问题、不复用原推理，显著降低幻觉；`CRITIC`（Gou et al., ICLR 2024, arXiv:2305.11738）——用外部工具/证据校验而非自省。

**预期**：复核成本从 40K/条降到 ~1K/条；复核不再因长文档失真。

### P5 合并与去重改为确定性

**做法**：finding 统一带 `(source_file, char_start, char_end, skill_id, rule_id)`。合并用偏移区间重叠判定，同一区间不同表述保留最高置信度的一条；跨轮聚合用"支持轮次"计数。LLM 去重只保留给"区间不同但语义相同"的少量冲突（可设上限 50 条）。

**依据**：区间匹配是信息抽取评测的标准做法（ALCE 的引用跨度匹配，Gao et al., EMNLP 2023, arXiv:2305.14627）；`Self-Consistency`（Wang et al., ICLR 2023, arXiv:2203.11171）支持"多次采样后按一致性聚合"，用于多轮召回提升。

### P6 agent 循环降级为编排器

**做法**：基准模式下不再让模型自由决定调用什么。主流程写成固定编排：切分 → linter → 段落快审（并发）→ 索引 → 全篇 DSV4 → 合并 → 复核。模型只作为各阶段的子程序，agent 只保留给"阶段失败后的人工排查"。

**依据**：`ReAct`（Yao et al., ICLR 2023）本身没问题，问题在于把长文档放进循环历史；`MemGPT`（Packer et al., arXiv:2310.08560）的核心思想是把大状态外置、上下文只保留工作集——等价于我们用文件/索引替代消息历史。P0–P5 已把 90% 的主循环 token 消除，P6 是收口。

### P7 结构化输出

**做法**：优先用 vLLM guided decoding 约束 JSON schema；不支持时用"schema 校验 + 一次修复重试，仍失败即丢弃并计数"。删除 `_parse_report_findings` 的多策略散文解析。

**依据**：`Grammar-Constrained Decoding for Structured NLP Tasks`（Geng et al., EMNLP 2023, arXiv:2305.13971）；Outlines（Willard & Louf, 2023）。

## 4. 不采用的做法

| 做法 | 不采用原因 |
| --- | --- |
| LLMLingua 类提示压缩（Jiang et al., EMNLP 2023） | 本任务要求原文逐字可回溯，压缩会破坏逐字证据 |
| 训练一个小模型做 issue 检测 | 目前没有带偏移的标注数据，冷启动成本高于规则 |
| 把 05/02/06 也切段审 | 这些是全篇性质规则，切段必然漏报（见 1.4） |
| 继续增加多轮 run 次数 | 成本线性上升，且当前合并逻辑按字符串去重，多轮收益被吃掉 |
| 保留 L2 参照评分 | 业务已决定整篇验证转人工/灰度，见 `projects/benchmark/README.md` |

## 5. 评测方案

### 5.1 开发期评测集

**数据**：`data/inputs/prod_review/summaries_train` 的 306 份文档 + `summary_items_train.jsonl` 的 3,535 条问题。其中 106 份不在 `final_v4` 任何 split 中，作为**绝对召回**的干净集；其余 200 份用于**相对比较**（两条流水线见同一批文档，泄漏恒定）。

`review/` 的 70 份没有生产金标，只用于格式与可回溯率检查。

**注意**：34 份 `tasks/results` 的原文不在 `docs/` 下，无法重跑，不进入评测。

### 5.2 指标

| 类别 | 指标 | 计算方式 |
| --- | --- | --- |
| 效果 | finding 召回 / 精确 / F1 | 一对一配对裁判，同 `projects/benchmark/judge.py` 提示词，改为文档级配对 |
| 效果 | 逐字可回溯率 | `original_text` 是否在原文中按偏移命中，纯字符串 |
| 效果 | 按 Skill 分层的召回 | 防止"总量持平但某维度退步" |
| 稳健 | JSON 合法率、schema 完整率、skill_id 合法率、重复率 | 纯统计 |
| 成本 | 每份文档 prompt/completion tokens、峰值单次上下文、墙钟时间 | 轨迹记录 |
| 人工 | 准确/不准确（沿用 `lora_gt_compare-人工核对.xlsx` 口径） | 分层抽样 50 条/流水线，双人标注，Cohen's κ |

### 5.3 统计

- 以文档为簇做配对 bootstrap（1,000 次重采样，95% CI），报告 Δ召回、Δ精确、Δtokens。方法依据 Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993。
- 分层测试用 CheckList 思路（Ribeiro et al., ACL 2020, arXiv:2005.04118）：每个 Skill 一组最小功能测试，避免只报总体均值。
- 裁判非独立于参照的局限沿用现有声明；保留原始响应用于抽检。

### 5.4 验收门槛

| 项 | 门槛 |
| --- | --- |
| 总召回 | 不低于当前基线 −1pp |
| 任一 Skill（01–14）召回 | 不低于基线 −3pp |
| 逐字可回溯率 | ≥ 99%（新流程按偏移构造，应接近 100%） |
| JSON/schema 合法率 | ≥ 99.5% |
| 每文档 prompt tokens | ≤ 基线的 30% |
| 人工精确率 | 不低于基线 −2pp |
| 墙钟时间（70 份） | 不高于基线 |

### 5.5 分阶段测量

1. **冻结基线**：当前代码跑 30 份固定文档（含 5 份 >40K），记录上述全部指标。
2. **每完成一个 P 阶段**：同一 30 份重跑，只对比受影响指标。
3. **P0–P5 合并后**：全量 306 份，与基线做配对 bootstrap。
4. **灰度**：生产侧双跑 50 份真实文档，比较旧/新 finding 集合与人工采纳率。

## 6. 实施顺序

| 阶段 | 内容 | 依赖 | 估时 |
| --- | --- | --- | --- |
| 0 | 评测脚本 + 基线冻结 | 无 | 2 人日 |
| 1 | P0 切分修复 | 无 | 0.5 人日 |
| 2 | P1 确定性 linter | P0 | 2 人日 |
| 3 | P4 窗口复核（独立收益，先做） | P0 | 1 人日 |
| 4 | P2 段落快审 | P0/P1 | 2 人日 |
| 5 | P3 索引 + DSV4 全篇 | P0/P1 | 1.5 人日 |
| 6 | P5 合并去重 + P7 结构化输出 | P2/P3 | 1 人日 |
| 7 | P6 编排收口 | 全部 | 1 人日 |

P4 提前到第 3 步，因为它单独就能修掉 6% 文档的复核失真，且不依赖新流水线。

## 7. 需要确认的三件事

1. **开发期文档级评测脚本放哪**。L2 已从 benchmark 删除。建议新增 `projects/eval_agent/`（仅开发用、不进交付口径、参照为生产金标而非 DSV4），不改 `projects/benchmark`。
2. **DSV4 的使用边界**。P3 会让 DSV4 参与全篇判断，与"生产部署可能没有 DSV4"存在张力。若最终要落地到纯本地，P3 需降级为"本地大模型 + 索引"，成本与效果都要重测。
3. **确定性 linter 的规则冻结范围**。建议只做 1.4 里被生产金标证实的 5 类（299+161+67+31+13 条覆盖），其余先不扩，避免误报。

## 8. 参考文献

- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024, arXiv:2307.03172
- Khot et al., *Decomposed Prompting*, ICLR 2023, arXiv:2210.02406
- Gao et al., *PAL: Program-aided Language Models*, ICML 2023, arXiv:2211.10435
- Schick et al., *Toolformer*, NeurIPS 2023, arXiv:2302.04761
- Lewis et al., *Retrieval-Augmented Generation*, NeurIPS 2020, arXiv:2005.11401
- Chen et al., *FrugalGPT*, arXiv:2305.05176
- Ong et al., *RouteLLM*, arXiv:2406.18665
- Aggarwal et al., *AutoMix*, arXiv:2310.12963
- Dhuliawala et al., *Chain-of-Verification*, ACL 2024 Findings, arXiv:2309.11495
- Gou et al., *CRITIC*, ICLR 2024, arXiv:2305.11738
- Gao et al., *ALCE: Enabling LLMs to Generate Text with Citations*, EMNLP 2023, arXiv:2305.14627
- Wang et al., *Self-Consistency*, ICLR 2023, arXiv:2203.11171
- Yao et al., *ReAct*, ICLR 2023, arXiv:2210.03629
- Packer et al., *MemGPT*, arXiv:2310.08560
- Geng et al., *Grammar-Constrained Decoding*, EMNLP 2023, arXiv:2305.13971
- Jiang et al., *LLMLingua*, EMNLP 2023, arXiv:2310.05736
- Ribeiro et al., *Beyond Accuracy: Behavioral Testing with CheckList*, ACL 2020, arXiv:2005.04118
- Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993
- GB/T 1.1-2020《标准化工作导则 第1部分：标准化文件的结构和起草规则》