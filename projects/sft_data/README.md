# 标准审查 SFT 数据

本目录维护 A 层生产审查样本、B 层已发布标准样本的生成，以及统一格式、清洗和 dsv4 复核。当前唯一训练输入是 `data/runs/sft/final_v3`。

## 当前数据

截至 2026-11-09，`final_v2` 有 train 13,099、dev 1,669、test 4,096 条。`repair_final_v2.py` 已生成以下结果：

| 目录 | train | dev | test | 用途 |
| --- | ---: | ---: | ---: | --- |
| `final_v2_repaired` | 10,389 | 1,358 | 2,970 | 通过确定性检查的样本 |
| `final_v2_quarantine` | 2,710 | 311 | 1,126 | 冲突、跨划分重复、引文不匹配或上下文不足的样本 |

`data/runs/sft/final_v2_repair_report.json` 记录逐条原因。dsv4 已复核全部 1,113 组：153 组 accepted、828 组 rejected、132 组 unresolved。原始输出 `final_v2_dsv4_reviewed` 为 train 10,542、dev 1,358、test 2,970 条；`finalize_dsv4_training.py` 在独立目录 `final_v2_dsv4_training` 中修正 44 条任务描述和 15 条 `negative_type`，未改动任何助手答案。API 只复核训练集隔离样本，dev/test 保持确定性清洗结果。

`final_v3` 为 train **10,542**、dev **1,407**、test **3,297** 条。在 dev/test 中，将同一划分、同一文档与任务、同一 Skill/规则的已验证发现合并为 49/327 条多问题样本；原本 901 条相互冲突的逐问题答案对应 376 个独立输入。dsv4 拒绝或未决的训练组仍未纳入。`final_v3/build_report.json` 记录来源行；审计和修复报告各保留一份副本。旧 `final_v2*` 中间目录目前仍在，不能当训练输入。

## 数据格式

每行是 ShareGPT JSONL：`messages` 为 user/assistant 两条消息，两个 `content` 均为字符串。user 包含 Skill 全文、规则编号、任务和 `【待审材料】`；assistant 是 `{"checks": [...], "findings": [...]}` 的 JSON 字符串。`meta` 也是 JSON 字符串，记录样本 ID、来源、split、任务编码、Skill、规则、标签和验证状态。训练只对 assistant 计算损失。

`findings` 可为空或包含多条。每条发现包含判断、位置、问题原文、问题、修改建议和规则依据。问题原文必须逐字出现在待审材料中。`checks` 是格式化摘要，不是独立核验结果。

## 关键流水线

以下命令在仓库根目录执行；API 参数从 `projects/sft_data/.env` 读取。A/B 层重建需调用教师模型，已存在的数据无需为训练重新生成。

1. `python projects/sft_data/tools/select_standards.py`：选择 B 层标准。随后在 `projects/sft_data` 运行 `python -m sft_pipeline --resume`，唯一配置为 `sft_pipeline/config.json`，输出到 `data/runs/sft/b_layer`。
2. A 层保留 `merged_a`、`a_standard_enriched`、`a_standard_normalized` 三个检查点。原始生产数据提取工具是 `xlsx_to_a.py`、`extract_production_a.py`；现有 A 层可从 `merged_a` 经 `enrich_a_layer.py`、`normalize_task_family.py` 重建。
3. `merge_layers.py` 合并 `a_standard_normalized` 和 `b_layer/clean`，输出临时 `data/runs/sft/clean`；`unify_sft_layers.py --final data/runs/sft/clean --out data/runs/sft/final_v2 --sources data/runs/sft/b_layer/sources.jsonl` 生成统一格式。合并参数见两个脚本的模块说明。`clean` 是重建时才会生成的中间目录。
4. `python projects/sft_data/tools/repair_final_v2.py`：从统一版生成确定性修复集和隔离集。`python projects/sft_data/tools/review_quarantine_dsv4.py` 复核训练集隔离样本；运行完毕后依次运行 `finalize_dsv4_training.py`、`build_final_v3.py` 生成训练版。现有输出目录已存在，重复构建前需先处理旧产物。

`data/inputs/` 是源文档，`data/minerU/` 是 OCR 缓存。`rule_matrix.json`、`sft_pipeline/skills/`、`sft_pipeline/agents/` 和 `sft_pipeline/rules/gb11_full.md` 是生成所需规则资产。`tools/build_rule_matrix.py` 可重建任务矩阵。

## 训练衔接

`projects/train/config.json` 当前指向 `final_v3`，数据冻结检查已通过。填写训练机上的 `model_name_or_path` 后重新运行 `python -m projects.train prepare` 生成训练 YAML。`final_v3/test.jsonl` 是样本级检查集，不是专家金标，不能用于调参或样本生成。
