# 标准文件审查模型微调

项目目标是以 Qwen3.8-27B LoRA 学习生产审查模型的单 Skill 行为，并沿用现有审查后端生成报告。历史设计见 `plan/标准文件审查模型微调方案v2-2.md`；当前数据和运行方式以本 README 及 `projects/sft_data/README.md` 为准。

## 目录

| 路径 | 用途 |
| --- | --- |
| `projects/sft_data/` | A/B 层数据生成、统一、清洗和 dsv4 复核 |
| `projects/train/` | LLaMA-Factory LoRA 配置、冻结和检查点选择 |
| `projects/reviewagent/` | 当前审查流水线（分段快审 + 确定性规则 + 证据窗口复核） |
| `projects/reviewagent_baseline/` | 第一版 agent 循环，作对照基线 |
| `projects/eval_runner/` | 调用 agent、记录成本、对比两次运行 |
| `projects/benchmark/` | L1 单题 GT 评测与 CMCS 评分 |
| `data/inputs/` | 送审原文、生产轨迹、已发布标准和规则源文件 |
| `data/minerU/` | 标准 PDF 的 OCR 缓存 |
| `data/runs/sft/` | SFT 阶段产物和训练输入 |

## 当前 SFT 数据

当前可用于训练的数据是 `data/runs/sft/final_v4`：train 11,428、dev 1,262、test 3,239 条。train/dev 由训练配置注册，test 只作隔离检查。原始统一版的 18,864 条记录中，大量记录共享同一输入，并非同等数量的独立监督样本。

dsv4 已完成 1,113 组复核：153 组接收、828 组拒绝、132 组未决。`final_v4` 保留了这 153 条并修正 44 条任务描述、15 条分类元数据；另将可核验的 dev/test 冲突组分别合并找回 49/327 条。拒绝、未决及跨划分冲突样本没有回填。原始审计和确定性修复报告复制在 `final_v4/provenance/` 内，构建详情见 `build_report.json`。

当前训练配置 `projects/train/config.json` 指向 `final_v4`，数据冻结记录 `data/runs/sft/train_v4/freeze.json` 已按当前文件重新生成并通过哈希校验。`model_name_or_path` 为训练机路径；在训练机上重新运行 `prepare` 会按该机路径重写 `freeze.json` 和 `sft.yaml`。步骤见 `projects/train/README.md`。`final_v2*`、`final_v3` 等中间目录已清理，不再用于训练。

## 评测边界

193 份送审 test 原文在 `data/inputs/prod_review/docs/test/`；训练集构造不应读取其审查结果。`final_v4/test.jsonl` 是样本级检查集，不等于专家金标。L1 用 `final_v4/test.jsonl` 与 `official.jsonl` 的 assistant 答案作 GT；整篇文档的验收改由人工测试和灰度测试承担，`reviewagent` 作为生产审查后端保留。
