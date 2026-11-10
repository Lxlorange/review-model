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

当前可用于训练的数据是 `data/runs/sft/final_v3`：train 10,542、dev 1,407、test 3,297 条。train/dev 由训练配置注册，test 只作隔离检查。原始统一版的 18,864 条记录中，大量记录共享同一输入，并非同等数量的独立监督样本。

dsv4 已完成 1,113 组复核：153 组接收、828 组拒绝、132 组未决。`final_v3` 保留了这 153 条并修正 44 条任务描述、15 条分类元数据；另将可核验的 dev/test 冲突组分别合并找回 49/327 条。拒绝、未决及跨划分冲突样本没有回填。原始审计和确定性修复报告复制在 `final_v3/` 内，构建详情见 `build_report.json`。

当前训练配置 `projects/train/config.json` 指向 `final_v3`。数据冻结检查已通过；在训练机填写 `model_name_or_path` 并重新运行 `prepare` 后，才能生成训练 YAML。步骤见 `projects/train/README.md`。旧 `final_v2*` 中间目录目前仍保留，但不再用于训练。

## 评测边界

193 份送审 test 原文在 `data/inputs/prod_review/docs/test/`；训练集构造不应读取其审查结果。`final_v3/test.jsonl` 是样本级检查集，不等于专家金标。交付验收需用同一后端协议比较 Production、基模和 LoRA，并分别报告误报、漏报、原文可回溯率与格式合法率。
