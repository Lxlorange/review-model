# 标准审查 SFT 数据

本目录维护 A 层生产审查样本、B 层已发布标准样本的生成，以及统一格式、清洗和 dsv4 复核。当前唯一训练输入是 `data/runs/sft/final_v4`：train 11,428、dev 1,262、test 3,239 条。

## 当前数据

| 目录 | 内容 | 状态 |
| --- | --- | --- |
| `final_v4` | 训练版；provenance 内保留 dsv4 审计与确定性修复报告 | 唯一训练输入 |
| `merged_a` | xlsx 生产问题与生产轨迹合并的 A 层 | A 层起点 |
| `a_standard_enriched` | 教师模型校正后的 A 层，按 Skill 拆分 | 现有 A 层检查点 |
| `b_layer` | B 层解析、生成、校验产物，`clean/` 为可合并版本 | B 层检查点 |
| `train_v4` | 冻结记录、DeepSpeed 配置、训练 YAML | 训练衔接 |

`final_v2*`、`final_v3`、`a_standard_normalized` 等中间目录已清理。`final_v4` 由当时链路一次建成，现有工具不再能整体重建；后续只做补充数据集，不改写已冻结的 `final_v4`。

dsv4 已完成 1,113 组复核：153 组接收、828 组拒绝、132 组未决。`final_v4` 保留了这 153 条并修正 44 条任务描述、15 条分类元数据；另将可核验的 dev/test 冲突组分别合并找回 49/327 条。拒绝、未决及跨划分冲突样本没有回填。

## 数据格式

每行是 ShareGPT JSONL：`messages` 为 user/assistant 两条消息，两个 `content` 均为字符串。user 包含 Skill 全文、规则编号、任务和 `【待审材料】`；assistant 是 `{"checks": [...], "findings": [...]}` 的 JSON 字符串。`meta` 也是 JSON 字符串，记录样本 ID、来源、split、任务编码、Skill、规则、标签和验证状态。训练只对 assistant 计算损失。

`findings` 可为空或包含多条。每条发现包含判断、位置、问题原文、问题、修改建议和规则依据。问题原文必须逐字出现在待审材料中。`checks` 是格式化摘要，不是独立核验结果。

## 关键流水线

以下命令在仓库根目录执行；API 参数从 `projects/sft_data/.env` 读取。A/B 层重建需调用教师模型，已存在的数据无需为训练重新生成。

1. B 层：`python projects/sft_data/tools/select_standards.py` 选择标准；随后在 `projects/sft_data` 运行 `python -m sft_pipeline --resume`，唯一配置为 `sft_pipeline/config.json`，输出到 `data/runs/sft/b_layer`。输入标准在 `data/inputs/standards_gb2020`，只放 PDF+TXT 成对文件。
2. A 层：原始提取工具是 `xlsx_to_a.py`、`extract_production_a.py`；现有检查点为 `merged_a` 与 `a_standard_enriched`。从 `merged_a` 重建需运行 `enrich_a_layer.py`，再运行 `normalize_task_family.py` 生成 `a_standard_normalized` 作为合并输入。
3. 合并：`merge_layers.py` 合并 A 层归一化目录与 `b_layer/clean`，输出临时 `data/runs/sft/clean`；`unify_sft_layers.py --final data/runs/sft/clean --out <新目录> --sources data/runs/sft/b_layer/sources.jsonl` 生成统一格式。重建时输出到新目录，不要覆盖 `final_v4`。
4. 复核：`repair_final_v2.py` 生成确定性修复集和隔离集，`review_quarantine_dsv4.py` 复核训练集隔离样本。现有 `final_v4/provenance/` 已保存上一轮结果。

`data/inputs/` 是源文档，`data/minerU/` 是 OCR 缓存。`rule_matrix.json`、`sft_pipeline/skills/`、`sft_pipeline/agents/` 和 `sft_pipeline/rules/gb11_full.md` 是生成所需规则资产。`tools/build_rule_matrix.py` 可重建任务矩阵。

## 训练衔接

`projects/train/config.json` 指向 `final_v4`，数据冻结记录已按当前文件重新生成。在训练机填写 `model_name_or_path` 后重新运行 `python -m projects.train prepare` 生成训练 YAML。`final_v4/test.jsonl` 是样本级检查集，不是专家金标，不能用于调参或样本生成。