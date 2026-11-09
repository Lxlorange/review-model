# 标准文件审查模型微调

项目目标是以 Qwen3.8-27B LoRA 学习生产审查模型的单 Skill 行为，并沿用现有审查后端生成报告。历史设计见 `plan/标准文件审查模型微调方案v2-2.md`；当前数据和运行方式以本 README 及 `projects/sft_data/README.md` 为准。

## 目录

| 路径 | 用途 |
| --- | --- |
| `projects/sft_data/` | A/B 层数据生成、统一、清洗和 dsv4 复核 |
| `projects/train/` | LLaMA-Factory LoRA 配置、冻结和检查点选择 |
| `projects/eval_runner/` | 同协议模型推理与报告 |
| `projects/eval_compare/` | 审查结果对比 |
| `data/inputs/` | 送审原文、生产轨迹、已发布标准和规则源文件 |
| `data/minerU/` | 标准 PDF 的 OCR 缓存 |
| `data/runs/sft/` | SFT 阶段产物和训练输入 |

## 当前 SFT 数据

`data/runs/sft/final_v2` 是统一格式的原始版本：train 13,099、dev 1,669、test 4,096 条。确定性修复后，`final_v2_repaired` 为 10,389、1,358、2,970 条；其余样本在 `final_v2_quarantine`，逐条原因见 `final_v2_repair_report.json`。

dsv4 审计文件已有部分记录，但 `final_v2_dsv4_reviewed` 尚未生成，不能用于训练。运行 `python projects/sft_data/tools/review_quarantine_dsv4.py` 会重新生成确定性清洗结果，并从审计记录继续复核训练集隔离样本。dsv4 模型、API 地址和密钥由 `projects/sft_data/.env` 提供；训练模型路径由训练配置提供。

当前训练配置 `projects/train/config.json` 指向 `final_v2_repaired`。在 dsv4 结果生成并核对后，可将其 `clean_dir` 改为 `final_v2_dsv4_reviewed`。训练及评测步骤见 `projects/train/README.md`。

## 评测边界

193 份送审 test 原文在 `data/inputs/prod_review/docs/test/`；训练集构造不应读取其审查结果。`final_v2/test.jsonl` 是样本级检查集，不等于专家金标。交付验收需用同一后端协议比较 Production、基模和 LoRA，并分别报告误报、漏报、原文可回溯率与格式合法率。
