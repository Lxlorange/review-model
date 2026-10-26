# SFT 数据流水线

按方案第 3 节生成审查问答，再清洗成可训练的 JSONL。

## 材料

| 材料 | 怎么用 |
| --- | --- |
| `data/standard_pdf` | 已发布标准原文，出题素材。先抽文字层，不合格再走天枢 OCR |
| `data/uploads` | 一次送审的原始 PDF 和解析 txt，只和同一次审查配对 |
| `data/tasks` | 同一次审查的调用记录，只读 `{job_id}_messages.json` 里最后一次 `report_save` 的发现 |
| GB/T 1.1 与 100 例 | 规则和差错方向，不当作被审文件，也不抄原句进训练集 |

GB/T 1.1 用 `scripts/base_bench/gb11_ch8_ch9.md`，每个种子智能体只附自己对应的条款。100 例是扫描件，`agents/case_titles.json` 里按案例号写了题名，只用来指方向。

历史发现只保留能单独归进一类主任务的（标准名称、条款类型、附录、数值公式、注和示例）；跨类的标成 `needs_family`，清洗时丢掉。

## 智能体

提示词在 `agents/`，格式与 open-agentinstruct 的 `split_agents` 一致：每个智能体有 `system_prompt` 和 `user_prompt_template`。

| 文件 | 内容 |
| --- | --- |
| `content_transformation.json` | CT-01 到 CT-07，7 个内容转换智能体 |
| `instruction_generation.json` | N01–N10、L01–L03、C01–C06，19 个种子智能体 |
| `instruction_refinement.json` | RF-01 建议者、RF-02 编辑者 |
| `tasks.json` | 方案第 5 节的 238 条任务，含 234 条本期任务及其编码、子要素、案例、依据 |
| `case_titles.json` | 100 例的案例号和题名 |

种子提示词会自动带入该智能体的任务编码、子要素、案例和 GB/T 1.1 条款，教师返回的任务编码必须在该智能体的任务表里，否则 `seed`/`refine` 直接报错。

**已知限制**：当前规则摘录只有 GB/T 1.1 第 8、9 章。N02 的 15 条任务依据全在第 7 章，N07 的条款类型规则在附录 C，N01 的文件名称/编号规则在 6.1 和 10.3；这些任务会拿到任务表和案例，但拿不到对应条款原文，提示词里会明确写“不要凭记忆编造”。补齐第 6、7、10 章和附录 C/D 后就能消掉。

## 流程

```
抽文本 → 入库 → 内容转换 → 种子出题 → 细化 → 清洗
```

- 抽文本：PyMuPDF 读 PDF 文字层；汉字少于 500、汉字占比低于 20% 或含替换字符的，提交天枢 OCR。
- 入库：已发布标准、送审稿、历史发现写到 `sources.jsonl`、`drafts.jsonl`、`historical_samples.jsonl`。
- 内容转换：CT-01 到 CT-07 把标准切成要素、术语、条款、图表、跨位置、受控改写和附录/参考文献/索引材料。
- 种子出题：N/L/C 三组智能体围绕材料出题，附 GB/T 1.1 条款和 100 例方向。
- 细化：RF-01 提一种改法，RF-02 改材料并重写答案。
- 清洗：去重、丢弃不合格样本、按标准号划分 train/dev/accept/probe，写 `clean/*.jsonl` 和 `clean/report.json`。

内容转换、种子和细化每生成一条就追加落盘。中断后加 `--resume` 从断点继续；抽文本本来就会跳过已有 sidecar。

## 执行

在仓库根目录：

```bash
python -m sft_pipeline
python -m sft_pipeline --resume
python -m sft_pipeline --drop-garbled
```

默认就是真跑，不再有 dry-run。`--resume` 跳过已经生成的材料、种子和细化；不加它则清空上轮的这三份输出重跑（已抽好的 txt 保留）。

OCR 修好后，用 `--drop-garbled` 把上次标记为乱码的文档清掉：原 txt 改名为 `.garbled`，对应的材料、种子、细化从 JSONL 里删除，然后自动按续跑流程重抽这些文档。它隐含 `--resume`，不会清空干净文档的结果。

运行时每个阶段都会打印 `[时:分:秒] [i/n] ...` 形式的进度，包含当前文档/智能体、条数和耗时；重定向到文件也会实时刷新。

教师返回的内容解析不出 `samples` 时，原始输出会写到 `data/sft/debug/`，这一条跳过，后面的继续跑。下次加 `--resume` 会重试这些没有写进 `seeds.jsonl` 的条目。

配置在 `sft_pipeline/config.json`：

- `max_docs`：处理前多少篇标准，默认 20；`0` 表示全量。
- `family_passes`：N/L/C 三类各跑几轮，默认规范性 1、语言表达 5、内部一致性 2，用来把三类样本拉向 1/3。
- `teacher`：DeepSeek 地址、模型和密钥环境变量。密钥从 `.env` 的 `PRODUCTION_API_KEY` 读取。
- `ocr`：天枢地址和单任务超时，默认 7200 秒。

## 质量检查

- 文字层里连续 20 个以上 GB2312 外汉字，或这类字占比超过 5%，判为自定义字体乱码，改走 OCR。已有同名 txt 里疑似乱码的，抽取阶段会报警告，入库时标成 `garbled`，不进出题。
- 种子要求每次输出 1–3 条，标签覆盖违规/合规/不适用；不适用时只填判断和任务编码，其余留空，避免清洗时整条丢掉。
- 细化结果如果和种子在题目、材料、标签、答案上完全一致，写一条 `status=skipped` 的标记，清洗时记为「细化未改动」丢掉，下次 `--resume` 不会重复调用。

天枢 OCR 是「提交 → 轮询 → 取结果」：

1. `POST /api/v1/tasks/submit` 上传 PDF，拿 `task_id`
2. 每 10 秒查 `GET /api/v1/tasks/{task_id}`，直到 `completed`
3. `GET /api/v1/tasks/{task_id}/data` 取 `data.markdown.content`

OCR 结果和文字层一样过质量门，通过才写 sidecar。已有同名 txt 的 PDF 不重复处理。
