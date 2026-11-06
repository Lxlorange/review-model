# SFT 数据布局与清理清单

更新：2026-11-06

## 最终训练文件

| 文件 | 条数 | 用途 |
|---|---:|---|
| `data/runs/sft/final/train.jsonl` | 13,099 | 训练 |
| `data/runs/sft/final/dev.jsonl` | 1,669 | 开发/验证 |
| `data/runs/sft/final/test.jsonl` | 4,096 | 验收；内容等于 `clean/accept.jsonl` |

训练配置继续使用 `data/runs/sft/clean/`：

```text
train.jsonl   13,099
dev.jsonl      1,669
accept.jsonl   4,096
dataset_info.json
merge_report.json
```

冻结记录：

```text
data/runs/sft/train/freeze.json
data/runs/sft/train/ds_zero2.json
```

---

## 保留的目录和文件

| 路径 | 大小 | 保留理由 |
|---|---:|---|
| `data/runs/sft/final/` | 128M | 最终交付的三个文件 |
| `data/runs/sft/clean/` | 128M | `sft_train` 直接读取的冻结数据目录 |
| `data/runs/sft/train/` | 1.3K | freeze.json、ds_zero2.json |
| `data/runs/sft/a_standard_enriched/` | 111M | A 层教师原始输出，保留可审计、可重新归一化 |
| `data/runs/sft/a_standard_normalized/` | 110M | A 层归一化结果，是最终 A 数据的直接来源 |
| `data/runs/sft/merged_a/` | 78M | A 层 enrich 的输入快照，保留可复现 |
| `data/runs/sft/b_layer/` | 约 201M | B 层 sources/materials/seeds/refined/verified/clean；教师调用成本高，保留可审计和重清洗 |
| `data/runs/eval/` | 288M | Qwen/Production 基线评测结果，后续对比和报告需要 |
| `data/inputs/` | 4.8G | 原始标准、生产记录、术语表等源数据，不可再生或再生成本高 |

### `b_layer` 内部保留

| 文件 | 保留理由 |
|---|---|
| `sources.jsonl` | 75 份标准文本来源 |
| `materials.jsonl` | 切片结果 |
| `seeds.jsonl` | 教师原始出题 |
| `refined.jsonl` | 细化结果 |
| `verified.jsonl` | 验证结果，重清洗不需要再调教师 |
| `clean/` | B 层最终清洗结果，已参与合并 |
| `review.jsonl` | 待复核样本，体量小 |
| `extract_report.json` | OCR/抽取记录 |

---

## 代码目录

| 路径 | 保留理由 |
|---|---|
| `projects/sft_data/sft_pipeline/` | A/B 数据生产、清洗、验证主流程 |
| `projects/sft_data/tools/` | xlsx/A/B 构造、合并、归一化、API 测试工具 |
| `projects/train/sft_train/` | LoRA 训练配置、冻结、检查点选择 |
| `projects/eval_runner/` | 模型端到端评测 |
| `projects/eval_compare/` | 评测对比与指标 |
| `projects/term_data/` | 术语数据独立项目，未参与本次清理 |

新增并保留：

```text
projects/sft_data/tools/normalize_task_family.py
projects/train/sft_train/config.sft_v1.json
projects/sft_data/DEEPSEEK_API_USAGE.md
```
