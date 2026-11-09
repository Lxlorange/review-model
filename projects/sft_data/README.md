# 标准审查 SFT 数据

本目录维护 A 层生产审查样本、B 层已发布标准样本的生成，以及统一格式、清洗和 dsv4 复核。训练输入是 `data/runs/sft/final_v2_repaired`；dsv4 复核完成后，可改用 `data/runs/sft/final_v2_dsv4_reviewed`。

## 当前数据

截至 2026-11-09，`final_v2` 有 train 13,099、dev 1,669、test 4,096 条。`repair_final_v2.py` 已生成以下结果：

| 目录 | train | dev | test | 用途 |
| --- | ---: | ---: | ---: | --- |
| `final_v2_repaired` | 10,389 | 1,358 | 2,970 | 通过确定性检查的样本 |
| `final_v2_quarantine` | 2,710 | 311 | 1,126 | 冲突、跨划分重复、引文不匹配或上下文不足的样本 |

`data/runs/sft/final_v2_repair_report.json` 记录逐条原因。截至 2026-11-09 18:11，`final_v2_dsv4_audit.jsonl` 已有 320 条审计记录（71 条 accepted、194 条 rejected、55 条 unresolved），`final_v2_dsv4_reviewed` 尚未生成；API 复核仍未完成。API 只复核训练集隔离样本，dev/test 保持确定性清洗结果。

## 数据格式

每行是 ShareGPT JSONL：`messages` 为 user/assistant 两条消息，两个 `content` 均为字符串。user 包含 Skill 全文、规则编号、任务和 `【待审材料】`；assistant 是 `{"checks": [...], "findings": [...]}` 的 JSON 字符串。`meta` 也是 JSON 字符串，记录样本 ID、来源、split、任务编码、Skill、规则、标签和验证状态。训练只对 assistant 计算损失。

`findings` 可为空或包含多条。每条发现包含判断、位置、问题原文、问题、修改建议和规则依据。问题原文必须逐字出现在待审材料中。`checks` 是格式化摘要，不是独立核验结果。

## 关键流水线

以下命令在仓库根目录执行；API 参数从 `projects/sft_data/.env` 读取。A/B 层重建需调用教师模型，已存在的数据无需为训练重新生成。

1. `python projects/sft_data/tools/select_standards.py`：选择 B 层标准。随后在 `projects/sft_data` 运行 `python -m sft_pipeline --resume`，唯一配置为 `sft_pipeline/config.json`，输出到 `data/runs/sft/b_layer`。
2. A 层保留 `merged_a`、`a_standard_enriched`、`a_standard_normalized` 三个检查点。原始生产数据提取工具是 `xlsx_to_a.py`、`extract_production_a.py`；现有 A 层可从 `merged_a` 经 `enrich_a_layer.py`、`normalize_task_family.py` 重建。
3. `merge_layers.py` 合并 `a_standard_normalized` 和 `b_layer/clean`，输出临时 `data/runs/sft/clean`；`unify_sft_layers.py --final data/runs/sft/clean --out data/runs/sft/final_v2 --sources data/runs/sft/b_layer/sources.jsonl` 生成统一格式。合并参数见两个脚本的模块说明。`clean` 是重建时才会生成的中间目录。
4. `python projects/sft_data/tools/repair_final_v2.py`：从 `final_v2` 生成 `final_v2_repaired`、`final_v2_quarantine` 和修复报告。若需 API 复核，再运行 `python projects/sft_data/tools/review_quarantine_dsv4.py`；它会先重做确定性清洗，再复核训练集隔离样本。复核结果、审计日志分别写到 `final_v2_dsv4_reviewed`、`final_v2_dsv4_audit.jsonl`。

`data/inputs/` 是源文档，`data/minerU/` 是 OCR 缓存。`rule_matrix.json`、`sft_pipeline/skills/`、`sft_pipeline/agents/` 和 `sft_pipeline/rules/gb11_full.md` 是生成所需规则资产。`tools/build_rule_matrix.py` 可重建任务矩阵。

## 训练衔接

`projects/train/config.json` 当前指向 `final_v2_repaired`。dsv4 复核成功后，检查 `review_summary.json` 和审计日志，再把 `clean_dir` 改为 `data/runs/sft/final_v2_dsv4_reviewed` 并重新冻结数据。`final_v2`、`final_v2_repaired` 都不等于专家金标，测试集不可用于调参或样本生成。
