# 审查 SFT 数据契约 v1

本文件先定“一条审查样本是什么”，再写生成代码。  
没有这张契约，从 `tasks` 抽出来的只是 jsonl；有了它，每条样本才知道自己在教哪个边界。

## 0. 目标与非目标

**目标**：训练一个 per-Skill 的“审查执行器”，在规则约束下完成：

1. 规则适用判断（文档类型、阶段、位置、前提）；
2. 精确证据定位（逐字原文、版面/图表）；
3. 违规/合规/不适用/无法判断的边界判断；
4. 同段多发现、跨 Skill 重复的枚举与去重；
5. 什么时候不报；
6. 最小修改、规则依据、置信度。

**非目标**：

- 不训练完整 Agent；完整流程由 harness（覆盖度、交叉验证、VL、去重、汇总）负责；
- 不把 `summary_items_train` 当标签；
- 不把生产 raw findings 直接当答案；
- 不让 193 test 进入任何训练层；
- 不把术语数据混进审查数据。

## 1. 数据层级

| 层 | 来源 | 作用 |
|---|---|---|
| A | 生产 `tasks` / `trace`：final、rejected、NA、multi、cross-skill、3-run consensus | 真实行为与真实硬负例 |
| B | 已发布标准 + 单规则受控变异 | 因果最小对照、近邻合规、不适用 |
| C | 新旧版本差分 | 真实变化审查 |
| D | 已发布标准中已有明确缺陷/勘误/审查记录的反例 | 真实负例补充 |
| E | 教师模型补规则矩阵缺口 | 只补覆盖，不做主体 |

术语数据单独一套，见 `projects/term_data/`，不进入本契约。

## 2. 一条样本

### 2.1 输入字段

```json
{
  "sample_id": "A-task-001cec0a-05-0001",
  "source_kind": "production|mutation|version_diff|published_negative|teacher",
  "doc_id": "001cec0a-...",
  "standard_id": "",
  "split": "train|dev|accept",
  "skill_id": "05_normative_references",
  "task_family": "规范性审查",
  "task_code": "050202000",
  "rule_ids": ["05#3", "05#4"],
  "doc_meta": {
    "genre": "团体标准|国家标准|行业标准|地方标准|企业标准|编制说明",
    "stage": "征求意见稿|送审稿|报批稿|审定稿|发布稿",
    "title": "",
    "outline": "",
    "layout": ""
  },
  "material": "待审材料的精确片段",
  "material_span": {"start": 0, "end": 0},
  "instruction": "按该 Skill 审查这段材料",
  "negative_type": "positive|near_miss|not_applicable|uncertain|multi|duplicate|rejected|compliant",
  "parent_id": "",
  "source_sample_ids": []
}
```

硬约束：

- `material` 必须是源文档的**精确子串**，`material_span` 与之一致；
- `rule_ids` 必须能在 `rule_matrix` 中找到；
- `doc_meta.genre/stage` 决定规则前提，不能省略；
- 同一 `sample_id` 只出现一次；派生样本用 `parent_id` 指回。

### 2.2 输出字段

```json
{
  "checks": [
    {
      "检查项": "规范性引用文件引导语是否正确",
      "结果": "合规|违规|不适用|无法判断",
      "证据": "材料中的逐字片段",
      "规则": "8.6.2",
      "置信度": "high|medium|low"
    }
  ],
  "findings": [
    {
      "判断": "违规",
      "所处位置": "2",
      "问题原文": "材料中的逐字原句",
      "存在的问题": "具体问题",
      "修改建议": "最小修改",
      "任务编码": "050202000",
      "规则依据": "8.6.2",
      "置信度": "high"
    }
  ]
}
```

规则：

- `checks` 是过程，`findings` 是最终输出；线上 harness 只取 `findings`；
- `findings` 只放违规；合规、不适用、无法判断放在 `checks`，`findings` 为空；
- `问题原文` 必须逐字出现在 `material` 中；
- `修改建议` 必须是最小修改，不引入外部事实；
- `规则依据` 必须是具体条款或 `rule_matrix` 中的规则 ID，不写“相关要求”；
- 一段材料有多个问题时，`findings` 必须全部列出；跨 Skill 重复只保留一条，并在 `checks` 说明归并。

### 2.3 六类关键样本

| `negative_type` | 含义 | 输出 |
|---|---|---|
| `positive` | 确实违规 | 1..N 条 findings |
| `near_miss` | 看起来像违规，规则允许 | checks 合规，findings 空 |
| `not_applicable` | 该规则不适用（无附录/无图/体裁不符） | checks 不适用，findings 空 |
| `uncertain` | 证据不足/文本层不清/规则歧义 | checks 无法判断，findings 空 |
| `multi` | 同一材料多个独立问题 | 多条 findings |
| `duplicate` | 同一问题被两个 Skill 发现 | 合并为一条，checks 记录 |
| `rejected` | 生产轨迹里被 review/VL/交叉验证否掉的 finding | checks 合规/无法判断，findings 空 |
| `compliant` | 干净材料 | checks 合规，findings 空 |

没有 `near_miss`、`not_applicable`、`uncertain`、`rejected`，模型只会学会“总能找到问题”。

### 2.4 `meta` 落盘字段

SFT 的 `meta` 是 JSON 字符串，至少包含：

```json
{
  "sample_id": "",
  "source_sample_ids": [],
  "standard_id": "",
  "doc_id": "",
  "split": "train|dev|accept",
  "task_family": "规范性审查|语言表达|内部一致性",
  "task_code": "",
  "skill_id": "",
  "agent_id": "",
  "label": "违规|合规|不适用",
  "negative_type": "",
  "findings_count": 0,
  "source_kind": "",
  "parent_id": "",
  "rule_ids": [],
  "genres": [],
  "positions": [],
  "verify_status": "pass|fail|uncertain",
  "verify_reason": "",
  "verify_confidence": null
}
```

## 3. 规则矩阵

`rule_matrix.json` 是覆盖地图，不是样本本身。字段：

```json
{
  "skill_id": "05_normative_references",
  "skill_name": "规范性引用文件",
  "task_code": "050202000",
  "task_title": "规范性引用文件/排列顺序",
  "task_included": "纳入|仅文内|不纳入",
  "gb_clauses": ["8.6.2", "8.6.3.2"],
  "rule_ids": ["05#3", "05#4"],
  "rule_text": "对应 Skill 中的审查要点",
  "positions": ["2 规范性引用文件"],
  "genres": ["国家标准", "行业标准", "团体标准"],
  "layers": ["A", "B", "C", "E"],
  "status": "todo|partial|covered",
  "sample_count": 0,
  "notes": "Skill 中明确不审查的内容、排除项"
}
```

生成：`python tools/build_rule_matrix.py --out rule_matrix.json --csv rule_matrix.csv --summary`。

矩阵里每个格子至少要有：

- 1 个 positive；
- 1 个 near_miss；
- 1 个 not_applicable；
- 1 个 uncertain 或 rejected。

## 4. 数据来源与抽取规则

### A 层：生产轨迹

来源已整合到 `data/inputs/prod_review/tasks/`：

- `index.jsonl`：doc_id → split / messages / trajectory / runs / results / traces；
- `trajectory/`：主轨迹；`runs/`：run0/1/2；`results/`：job 最终 issues；`messages/`：最终摘要和版面信息；
- 306 train + 227 extra 可用于训练；193 test 只写 accept；
- `summaries_train/` 177 份有详细问题清单，可做 A 层/评测参考；129 份只有摘要，用 `tasks/` 补；
- `summary_items_train.jsonl` 只是表里的问题行，表-only，只做弱校验。

从 `trajectory` / `runs` / `results` 中抽：

- final findings → `positive`；
- review_finding 否掉的低置信度 → `rejected`；
- cross_validate 合并的重复 → `duplicate`；
- VL/layout 推翻的 → `rejected` 或 `uncertain`；
- supplement_review 返回空 → `not_applicable` / `compliant`；
- 同一段多个 final findings → `multi`；
- 3 个 run 的一致/不一致 → 置信度与稳定性样本。

不直接使用中间 raw 41 条。旧 Skill 01–15 到新 14 Skill/task_code 必须映射。

### B 层：受控变异

从已发布标准取干净原文，一次只改一个规则相关点：

- 原文合规 → 改“应”为“需”/“可” → 违规/合规（看条款类型）；
- 原文合规 → 调换引用顺序 → 违规；
- 原文合规 → “本文件”改“本标准” → 违规；
- 原文合规 → 去掉附录 → 不适用；
- 原文合规 → 文本层缺封面信息 → 无法判断。

每条必须带原文、变异、精确 span、规则、最小修改。禁止生成看起来就假的 artifact。

### C 层：版本差分

新旧版本逐条对比：改了什么、是修正还是引入问题、旧版合规/新版违规怎么判。标签由差分 + 规则给出，人工抽检。

### D 层：已发布反例

已有勘误、审查记录、明确缺陷的已发布标准，作为真实负例；没有明确记录的不要硬造。

### E 层：教师补缺口

只补规则矩阵里 A/B/C/D 覆盖不到的格子；输出必须过 `RF-03` 和人工抽检；旧 `sft_e_old/clean` 的 1,786 条只能作为 E 候选，重新验证后再用。

## 5. 划分与泄漏

- `train`：306 份 train 文档的 A/B/C/D；
- `dev`：从 train 文档内按标准/文档分组切出，用于检查点选择；
- `accept`：193 份 test，只做最终评测，不训练；
- `227` 个额外 tasks 文档：只有确认不是 test 后才能进 train；
- 同一 `doc_id` / `standard_id` 只能落在一个 split；
- `test_193` 的 tasks、trace、deepseek、core、base、no_detail 都只能做参考；
- 任何 B/C/E 生成都不得以 test 文档为种子。

## 6. 质量闸门

每条样本必须通过：

1. `问题原文` 逐字可回溯（deterministic）；
2. `规则依据` 在 `rule_matrix`/rulebook 中可定位；
3. `修改建议` 是最小修改；
4. 无伪汉字、无 OCR 乱码；
5. 无跨 Skill 重复未归并；
6. 无测试泄漏；
7. `checks` 与 `findings` 一致（合规/不适用/无法判断时 findings 为空）；
8. `RF-03` 通过；不确定样本只进 `dev`/人工，不进 train。

## 7. 配额

不按问题出现频率抽样，按矩阵：

- 每个 Skill / 规则：positive、near_miss、not_applicable、uncertain/rejected 各至少 1；
- 硬负例（near_miss + rejected + compliant）占比 30%–50%；
- `multi` 单独一层；
- 长文档/整篇一致性单独一层；
- 每个 `genre`/`stage` 至少覆盖一次；
- 单条规则样本量上限，避免一个高频规则淹没长尾。

## 8. per-Skill 与 Agent 的边界

线上是逐 Skill 调用，所以：

- 模型学 per-Skill 判断；
- harness 学流程（覆盖、交叉、VL、去重、汇总）；
- 不要用完整 Agent 轨迹直接训练 per-Skill 模型；
- 若要做完整 Agent，推理必须改成多轮/工具，数据也改成完整轨迹，和本契约分开。

训练上下文长度等数据规模和模型确定后再定；不要从旧配置预设 8k。线上 64k 只说明推理
可用，不等于训练 cutoff；长文档样本要单独进训练，否则整篇一致性学不到。

## 9. 输出与训练

- 清洗输出：`data/runs/sft/clean/{train,dev,accept}.jsonl`；
- 术语：`data/runs/term_sft/`，独立 LoRA、独立评测；
- `sft_train` 只读 `messages` + `meta`；本契约的 `checks`/`findings` 放在 assistant JSON 中；
- 训练配置：`projects/train/sft_train/config.example.json`。

## 10. 待定

- 227 个额外 tasks 是否进 train；
- `deepseek` 122 份与 `tasks` 的重叠优先级；
- D 层是否有足够真实反例；
- 训练 cutoff：等数据规模和模型确定后再定，不预设具体长度；
- 是否引入 AgentInstruct 作为 E 层生成器（只补缺口）。
