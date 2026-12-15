# 标准文件审查模型微调

项目目标是以 Qwen3.8-27B LoRA 学习生产审查模型的单 Skill 行为，并沿用现有审查后端生成报告。历史设计见 `plan/标准文件审查模型微调方案v2-2.md`；当前数据和运行方式以本 README 及 `projects/sft_data/README.md` 为准。

## 目录

| 路径 | 用途 |
| --- | --- |
| `projects/sft_data/` | A/B 层数据生成、统一、清洗和 dsv4 复核 |
| `projects/train/` | LLaMA-Factory LoRA 配置、冻结和检查点选择 |
| `projects/reviewagent/` | 当前审查流水线（文档结构与页面证据对齐、按 Skill 批量初审、按需视觉核验与逐条复核） |
| `projects/reviewagent_baseline/` | 第一版 agent 循环，作对照基线 |
| `projects/eval_runner/` | 按文档批量调用 agent，归档报告、调用量与耗时 |
| `projects/benchmark/` | 单题预测与语义评分、同名整篇报告评分和运行对比 |
| `data/inputs/` | 送审原文、生产轨迹、已发布标准和规则源文件 |
| `data/minerU/` | 标准 PDF 的 OCR 缓存 |
| `data/runs/sft/` | SFT 阶段产物和训练输入 |

## 当前 SFT 数据

首轮训练使用 `data/datasets/sft_v1`（train 11,428）。当前配置使用 `data/datasets/sft_v2`（train 11,818），其中重建了 16 号语言表达样本。两版均为 dev 1,262、test 3,239 条。train/dev 由训练配置注册，test 只作隔离检查。原始统一版的 18,864 条记录中，大量记录共享同一输入，并非同等数量的独立监督样本。

dsv4 已完成 1,113 组复核：153 组接收、828 组拒绝、132 组未决。`sft_v1` 保留了这 153 条并修正 44 条任务描述、15 条分类元数据；另将可核验的 dev/test 冲突组分别合并找回 49/327 条。拒绝、未决及跨划分冲突样本没有回填。原始审计和确定性修复报告复制在 `data/datasets/sft_v1/provenance/` 内，构建详情见该目录的 `build_report.json`。

当前训练配置 `projects/train/config.json` 指向 `data/datasets/sft_v2`，冻结记录在 `data/runs/train_sft_v2/freeze.json`。`model_name_or_path` 为训练机路径；在训练机上重新运行 `prepare` 会按该机路径重写 `freeze.json` 和 `sft.yaml`。步骤见 `projects/train/README.md`。`final_v2*`、`final_v3` 等中间目录已清理，不再用于训练。

## 评测边界

193 份送审 test 原文在 `data/inputs/prod_review/docs/test/`；训练集构造不应读取其审查结果。当前 L1 仅读取 `data/datasets/sft_v2/test.jsonl` 的 3,239 题，以各题的 assistant 参考答案作 GT。整篇文档可用同名参考报告自动评分，业务验收另需人工核实。命令见[项目入口与数据流](projects/README.md)。
