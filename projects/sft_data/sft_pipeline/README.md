# SFT 数据流水线

按方案第 3 节生成标准审查问答，再验证、清洗成可训练的 JSONL。

## 1. 目录约定

```
data/
  inputs/                      # 只读输入
    standards/                 # 已发布标准原文（出题素材、负样本底稿）
    uploads/                   # 送审稿（生产历史配文、弱负样本）
    tasks/                     # 生产审查记录（messages / trajectory）
    terminology/               # 术语库
    review_data/               # 生产报告与模型对比数据（验收金标）
    rule_sources/              # GB/T 1.1 节选、100 例等原始资料
  minerU/                      # MinerU OCR 结果缓存和索引（自动生成）
  runs/                        # 所有运行产物
    sft/                       # 本流水线输出
    bench/                     # 基模对比输出
sft_pipeline/
  agents/                      # 种子/细化/验证提示词；_reference/ 放旧 CT 提示词
  rules/                       # 程序自带的规则文件（gb11_full.md）
  skills/                      # 现网 14 个审查 Skill 的副本
  stages/                      # 流水线各阶段
  config.json                  # 所有路径和运行参数
scripts/
  base_bench/                  # 基模对比
  reviewagent/                 # 生产审查代理
  tools/                       # 输入采集脚本
```

规则文件、Skill、智能体提示词属于**程序内容**，放在 `sft_pipeline/` 下，不放进 `data/inputs`。

## 2. 输入

| 输入 | 路径 | 用途 |
| --- | --- | --- |
| 已发布标准 | `data/inputs/standards` | 出题素材；清洗干净的部分做合规负样本 |
| 送审稿 | `data/inputs/uploads` | 和生产发现配对，形成历史样本 |
| 生产记录 | `data/inputs/tasks` | 713 次真实审查、3118 条 findings |
| 术语库 | `data/inputs/terminology` | 术语类任务参考 |
| 生产报告 | `data/inputs/review_data` | 基模对比参考；不是专家金标 |
| 规则原始件 | `data/inputs/rule_sources` | GB/T 1.1 全文、100 例 PDF |
| OCR 缓存 | `data/minerU` | MinerU 结果和索引，重跑时免重复 OCR |
| 教师 API | `.env` | `PRODUCTION_API_KEY`、`PRODUCTION_API_BASE`、`PRODUCTION_MODEL` |

教师接口只从 `.env` 读 key 和地址；`config.json` 里的 `teacher` 留空时自动用 `.env` 的三个变量。要换教师，改 `.env` 即可。

## 3. 一次完整流程

```
抽文本 → 入库 → 内容切片 → 种子出题 → 细化 → 验证 → 清洗
```

1. **抽文本**：先看 `data/minerU` 缓存，再读 PDF 文字层；汉字少于 500、汉字占比低于 20%、含替换字符或伪汉字的，提交 MinerU OCR（每提交一条、每完成一条都会在控制台打印），结果写入缓存。已有同名 `.txt` 的跳过。
2. **入库**：已发布标准写 `sources.jsonl`，送审稿写 `drafts.jsonl`，从 `data/inputs/tasks` 抽生产发现写 `historical_samples.jsonl`。
3. **内容切片**：确定性切片器按 CT-01 至 CT-07 的素材类型，从源文本直接切出要素、术语、条款、图表、跨位置和附录材料，写 `materials.jsonl`。每条材料记录 `span_start`/`span_end`，可逐字回溯；教师不改写材料。
4. **种子出题**：N/L/C 三组智能体按任务编码出题，附 GB/T 1.1 条款和对应 Skill 规则，写 `seeds.jsonl`。
5. **细化**：RF-01 提一种改法，RF-02 改材料并重写答案，写 `refined.jsonl`。
6. **验证**：RF-03 先做确定性检查，再按配置调用教师复核，写 `verified.jsonl`；`uncertain` 另写 `review.jsonl`。
7. **清洗**：去重、矛盾检测、多发现合并、按标准系列划分 train/dev/accept/probe，写 `clean/*.jsonl` 和 `clean/report.json`。

### 各阶段读什么、写什么

| 阶段 | 读 | 写 |
| --- | --- | --- |
| 抽文本 | `data/inputs/standards/*.pdf` | 同名 `.txt`、`extract_report.json` |
| 入库 | `standards`、`uploads`、`tasks` | `sources.jsonl`、`drafts.jsonl`、`historical_samples.jsonl` |
| 内容切片 | `sources.jsonl` | `materials.jsonl` |
| 种子出题 | `materials.jsonl`、`rules/gb11_full.md` | `seeds.jsonl` |
| 细化 | `seeds.jsonl` | `refined.jsonl` |
| 验证 | `seeds.jsonl` + `refined.jsonl` + `historical_samples.jsonl` | `verified.jsonl`、`review.jsonl` |
| 清洗 | `verified.jsonl` | `clean/train.jsonl`、`dev.jsonl`、`accept.jsonl`、`probe.jsonl`、`clean/report.json` |

## 4. `python -m sft_pipeline --resume` 到底做了什么

`--resume` 不是单独一个“继续”开关，它是给每个阶段传一个“已完成集合”：

| 阶段 | 已完成集合 | 结果 |
| --- | --- | --- |
| 抽文本 | 已有同名 `.txt` | 只处理缺 txt 的 PDF |
| 内容切片 | `materials.jsonl` 里的 `material_id` | 已有的材料不重跑 |
| 种子出题 | `seeds.jsonl` 里的 `sample_id` 前缀 | 已有的种子不重跑 |
| 细化 | `refined.jsonl` 里的 `parent_id` | 已有的细化不重跑 |
| 验证 | `verified.jsonl` 里的 `sample_id` | 已验证的不重跑，只补新的 |
| 清洗 | 无 | 每次都用当前 `verified.jsonl` 重新算 |

所以：

- **第一次跑**：`python -m sft_pipeline`。会清空 `materials/seeds/refined/verified/review/clean` 重来。
- **中途断了**：`python -m sft_pipeline --resume`。已生成的不重跑，从断点继续。
- **只想补验证**：直接 `--resume`。它会重新抽文本/入库，但材料、种子、细化都跳过。
- **想重新验证**：先删 `data/runs/sft/verified.jsonl` 和 `review.jsonl`，再 `--resume`。
- **想全部重来**：不用 `--resume`。会清空上述产物，但已抽好的 `.txt` 保留。

`--resume` **不会**删除 `verified.jsonl`；这既是优点（不会重复花钱），也是坑（改了验证提示词后旧结论还在）。改规则或改提示词后，记得删 `verified.jsonl`。

> **切换到确定性切片后的第一次运行**：旧的 `materials.jsonl` 没有 `kind`/`span_start`，不能和新切片混用。请不加 `--resume` 跑一次全量；或者在确认备份后清空 `data/runs/sft` 里的 `materials.jsonl`、`seeds.jsonl`、`refined.jsonl`、`verified.jsonl`、`review.jsonl`。

### 改代码/改提示词后，删什么

`--resume` 跳过的是**具体条目**，不是整个阶段；条目的 ID 不随代码变化。所以要按改动的层删：

| 改动位置 | 要删 | `--resume` 会重跑 |
| --- | --- | --- |
| `clean.py`（过滤、配额） | 不用删 | 只重跑 clean |
| 验证提示词/模型 | `verified.jsonl`、`review.jsonl` | 验证、clean |
| 细化提示词/模型 | `refined.jsonl`、`verified.jsonl`、`review.jsonl` | 细化、验证、clean |
| 种子提示词/模型 | `seeds.jsonl`、`refined.jsonl`、`verified.jsonl`、`review.jsonl`、`clean/` | 种子、细化、验证、clean |
| 切片器 | `materials.jsonl` 及下游 | 切片、种子、细化、验证、clean |
| 抽文本/OCR | 对应 `.txt` 或 `data/minerU` 缓存条目 | 抽文本及下游 |

### 快速迭代：5 篇 pilot

```bash
# 第一次
python -m sft_pipeline --config sft_pipeline/config.pilot.json

# 改完代码/提示词后
python -m sft_pipeline --config sft_pipeline/config.pilot.json --resume
```

`config.pilot.json` 只处理 5 篇、每批 5 篇、最多验证 500 条，输出到 `data/runs/sft_pilot`，不会动正式目录。5 篇大约 800 个出题组，迭代一次比 20 篇快很多。确认没问题后，再跑 `sft_pipeline/config.json`。

## 5. 验证（RF-03）

每条样本先过确定性检查：

- 材料、题目非空；
- 标签只能是违规 / 合规 / 不适用；
- 违规要有位置、原文、问题、建议；
- 问题原文必须逐字出现在材料中；
- 不适用不能写问题和建议；
- 问题或建议不能出现「第 x.x 条」；
- 不能含乱码或替换字符；
- 同一标准、同一任务、同一材料、同一题目下，标签相反判为不通过。

通过后再按 `verify.llm_scope` 调用教师复核：

| `llm_scope` | 行为 |
| --- | --- |
| `none` | 只做确定性检查，不调 API |
| `violations` | 只复核违规样本 |
| `all` | 全量复核（当前配置） |
| `sampled` | 按 `sample_rate` 抽样复核 |

结果：

- `verify_status=pass`：进清洗；
- `verify_status=fail`：清洗时丢掉，`verify_reason` 写原因；
- `verify_status=uncertain`：不进训练，写 `review.jsonl` 等人工复核。

同一材料出现多条不同发现是合法的：清洗时按 `(标准, 任务, 材料)` 合并成一条样本，答案写成多条 `findings`。只有标签相反才判为矛盾。

> 本期没有专家金标。accept 集只做文档留出；验收先用人工盲评和漏报检查，等人工标注后再算精确率/召回率。

## 6. 输出文件

| 文件 | 内容 |
| --- | --- |
| `data/runs/sft/sources.jsonl` | 已发布标准的原文、状态、标准号 |
| `data/runs/sft/drafts.jsonl` | 送审稿 |
| `data/runs/sft/historical_samples.jsonl` | 从生产记录抽出的历史发现 |
| `data/runs/sft/materials.jsonl` | CT 切出的材料 |
| `data/runs/sft/seeds.jsonl` | 种子样本 |
| `data/runs/sft/refined.jsonl` | 细化样本 |
| `data/runs/sft/verified.jsonl` | 每条样本的验证结论 |
| `data/runs/sft/review.jsonl` | 待人工复核的样本 |
| `data/runs/sft/clean/train.jsonl` | 训练集 |
| `data/runs/sft/clean/dev.jsonl` | 开发集 |
| `data/runs/sft/clean/accept.jsonl` | 验收集 |
| `data/runs/sft/clean/probe.jsonl` | 抽检集 |
| `data/runs/sft/clean/report.json` | 清洗汇总 |
| `data/runs/sft/debug/` | 教师输出解析失败的原始文本（`save_debug=true` 时才写） |

`clean/*.jsonl` 每行：

```json
{
  "messages": [
    {"role": "user", "content": "题目\n\n待审材料：..."},
    {"role": "assistant", "content": "{\"findings\":[...]}"}
  ],
  "meta": "{\"sample_id\":\"...\",\"findings_count\":2,...}"
}
```

- `assistant` 内容是 JSON 字符串，`findings` 是数组；合规和不适用时为 `[]`。
- `meta` 也是 JSON 字符串（LLaMA-Factory 要求），里面有 `sample_id`、`source_sample_ids`、`standard_id`、`split`、`task_family`、`task_code`、`label`、`findings_count`、`verify_status` 等。

`clean/report.json` 主要字段：

| 字段 | 含义 |
| --- | --- |
| `kept` | 保留样本数（一个文段算一条） |
| `findings` | 发现总条数 |
| `multi_finding_samples` | 包含多条发现的样本数 |
| `dropped` | 各丢弃原因计数 |
| `by_split_standards` | train/dev/accept 各多少篇标准 |
| `by_family` | 三类任务各多少条 |
| `by_verify` | 验证通过/未验证各多少条 |
| `family_share` | 三类占比 |

## 7. 配置

所有路径和运行参数都在 `sft_pipeline/config.json`：

```json
{
  "paths": {
    "standards": "data/inputs/standards",
    "uploads": "data/inputs/uploads",
    "tasks": "data/inputs/tasks",
    "rules": "sft_pipeline/rules/gb11_full.md",
    "skills": "sft_pipeline/skills",
    "ocr_cache": "data/minerU",
    "output": "data/runs/sft",
    "bench_output": "data/runs/bench",
    "gold_reports": "data/inputs/review_data/prod_生产 5001/报告"
  },
  "max_docs": 0,
  "max_drafts": 0,
  "batch_docs": 20,
  "save_debug": false,
  "quota": {
    "max_family_share": 0.5,
    "max_per_task": 200,
    "min_per_task": 20
  },
  "teacher": {
    "api_key_env": "PRODUCTION_API_KEY",
    "max_tokens": 8192
  },
  "verify": {
    "enabled": true,
    "llm_scope": "all",
    "skip_historical": true,
    "max_samples": 100
  },
  "ocr": {
    "base_url": "http://10.100.100.99:8000",
    "timeout_s": 7200
  }
}
```

| 配置 | 含义 |
| --- | --- |
| `max_docs` | 已发布标准处理前多少篇；`0` 为全部（1106 篇，抽文本很慢） |
| `max_drafts` | 送审稿处理前多少份；`0` 为全部 |
| `batch_docs` | 每批处理多少篇已发布标准；`0` 为不分批 |
| `quota` | `max_family_share` 单类占比上限，`max_per_task` 单任务编码上限，`min_per_task` 低于该值的编码写入 `task_gaps` |
| `teacher` | 只从 `.env` 读 `PRODUCTION_API_BASE`、`PRODUCTION_MODEL`、`PRODUCTION_API_KEY`；这里只留 key 名和输出上限 |
| `verify.llm_scope` | 验证范围：`none` / `violations` / `all` / `sampled` |
| `verify.max_samples` | 单次最多验证多少条；`0` 为不限。先跑试点就填 100 或 200 |
| `verify.skip_historical` | 是否跳过历史发现的教师复核，默认 `true` |
| `verify.model`、`base_url`、`api_key_env` | 现在没配，默认复用教师；要独立验证模型时再加这三项（必要时加 `max_tokens`） |
| `save_debug` | 默认 `false`；开启后才把教师解析失败的原始输出写到 `debug/` |
| `ocr` | 天枢 OCR 地址和超时 |

`scripts/base_bench` 也读这个文件的 `paths`（`uploads`、`bench_output`、`gold_reports`），环境变量 `BENCH_*` 优先。

## 8. 常用命令

```bash
# 第一次全量（默认每 20 篇一批）
python -m sft_pipeline

# 中断后续跑（材料/种子/细化/验证都跳过已完成）
python -m sft_pipeline --resume

# 先跑小试点：20 篇、200 条验证
python -m sft_pipeline --max-docs 20 --max-samples 200

# 试点通过后放量：max_samples 改回 0，继续 --resume
python -m sft_pipeline --resume

# 重新验证（改了提示词或规则后）
rm data/runs/sft/verified.jsonl data/runs/sft/review.jsonl
python -m sft_pipeline --resume

# 只重跑清洗（不调教师，用现有 verified.jsonl）
python -m sft_pipeline --clean-only

# 丢弃上次标记为乱码的文档，重抽
python -m sft_pipeline --drop-garbled
```

> 流水线是串行的。`max_docs=0` 会处理全部 1106 篇，第一次会先抽文本/OCR，耗时会很长；中断后用 `--resume` 继续。OCR 结果会缓存到 `data/minerU`，下次不用重抽。

## 9. 质量检查

- **乱码**：连续 20 个以上 GB2312 外汉字，或这类字占比超过 5%，判为自定义字体乱码；有同名 txt 的会在抽取阶段报警，入库标成 `garbled`，不进出题。
- **种子**：每次输出 1–3 条，标签覆盖违规/合规/不适用；不适用只填判断和任务编码。
- **细化**：和种子完全一致时写 `status=skipped`，清洗时丢掉。
- **验证**：确定性检查 + 抽样教师复核；`fail` 和 `uncertain` 不进训练。
- **清洗**：去重、矛盾检测、多发现合并、按标准系列分组划分。
- **长度**：训练长度按学生 tokenizer 统计，当前按 8,192 tokens 规划；线上可按 64k 字符配置，正式训练前要重新核对长度分布。

## 10. 跑完先看什么

1. `data/runs/sft/clean/report.json`：看 `kept`、`findings`、`dropped`。
2. `data/runs/sft/review.jsonl`：抽 100–200 条人工复核。
3. `data/runs/sft/clean/train.jsonl` 前 5 条：确认答案是多发现数组。
