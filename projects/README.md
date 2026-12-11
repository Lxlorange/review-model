# 项目入口与数据流

在仓库根目录运行下列模块。流水线按文档交付报告，训练产出 Adapter，评测读取固定题集或已经生成的报告。

```mermaid
flowchart LR
    A[原始 DOCX 等文档] --> B[reviewagent]
    B --> C[分段结果与审查报告]
    D[TXT 清单和 API profile] --> E[eval_runner]
    E --> F[每篇文档的报告与 job]
    G[sft_data 训练数据] --> H[train]
    H --> I[Adapter checkpoint]
    I --> J[benchmark.predict]
    K[单题题集含参考答案] --> J
    J --> L[Base 和 LoRA 预测与 loss]
    L --> M[benchmark 单题评分]
    K --> M
    F --> N[benchmark 整篇报告评分]
    O[同名 GT 报告正文] --> N
```

| 区域与入口 | 输入 | 输出与含义 |
|---|---|---|
| 流水线 · `python -m projects.reviewagent.review` | 文件或目录、API profile、输出目录 | DOCX 经解析、分段、初审、按需视觉核验与复核，生成 `outputs/*_审查报告.md`、分段 `outputs/*.jsonl` 及轨迹 |
| 流水线 · `python -m projects.eval_runner.run_baseline` | TXT 清单、API profile 和 agent 名 | eval_runner 按 agent.json 选择实现。reviewagent 通过 core.pipeline.review 调用公共审查流程，每份 TXT 输出一份 job、报告、轨迹。纯文本输入没有原 DOCX 的页面和样式 |
| 训练 · `python -m projects.train` | train/dev 数据、底座权重和训练配置 | prepare 准备数据与配置，train 生成 LoRA checkpoint，select 根据评估表选择 checkpoint。部署后的模型可作为流水线 API |
| 能力评测 · `python -m projects.benchmark.predict` | 本地 Base、Adapter、带标准答案的单题题集 | GPU 逐题生成回答并计算目标 token loss。输出 manifest.json、test_base.jsonl、test_lora.jsonl |
| 能力评测 · `python -m projects.benchmark` | 上一步的完整预测目录、对应原题集与裁判配置 | evaluate_base.jsonl 和 evaluate_lora.jsonl 保存逐题匹配，report.json 和 report.md 汇总分数与有效覆盖率 |
| 能力评测 · `python -m projects.benchmark --gold ... --candidate ...` | 同名 GT 报告与候选报告 | 输出逐文档的匹配与漏项、问题精确率与召回率、DMTR、CMCS、失败原因 |
| 能力评测 · `python -m projects.benchmark.compare_runs` | 两份批跑归档 | 本地比较成本、耗时、失败数与文本重合数 |

流水线实现仍在 reviewagent 和 eval_runner。原命令 projects.train.evaluate 和 projects.eval_runner.compare_runs 可继续使用。训练数据生产在 sft_data，实验辅助脚本在 tools。

## 单题题集

一题的单位是一个提示和一个参考答案。生成时模型只看到提示，参考答案用于计算 loss 和后续评分。预测与评分共用读取器。支持一个 JSON 数组或逐行对象 JSONL。下面两条分别展示原有消息格式和直接指定字段的格式。

```jsonl
{"messages":[{"role":"user","content":"审查本段……"},{"role":"assistant","content":"{\"findings\":[]}"}],"meta":{"sample_id":"q1"}}
{"sample_id":"q2","prompt":"审查另一段……","gt":{"findings":[]},"meta":{"skill_id":"08"}}
```

sample_id 跨文件唯一，findings 空数组代表该题参考答案为无问题。文件列表由 projects/train/config.json 的 eval_test_files 指定，当前为 data/datasets/sft_v2/test.jsonl。test2.json 符合其中一种结构即可加入；其他字段需先映射。评分需要参考答案可以解析为含 findings 数组的对象。

```bash
python -m projects.benchmark.predict
# 在 projects/benchmark/config.json 的 l1.prediction_run_dir 填写预测目录绝对路径
python -m projects.benchmark
```

## 整篇审查与评分

直接审查 DOCX 的命令为 `python -m projects.reviewagent.review --input draft.docx --out data/runs/docx-demo`。整篇 API 对照走批跑入口，清单每行为 `{"doc_id":"doc-01","source_text":"doc-01.txt"}`，TXT 与清单在同一目录。输出的 `<stamp>/<model_id>/<doc_id>.job.json` 包含模型身份、文档 ID、findings 清单、usage 用量、latency_s 耗时与执行状态。

学生结果与 GT 同名即可按报告正文评分。以实际 GT 目录替换示例路径。

```bash
python -m projects.eval_runner.run_baseline --agent reviewagent --profile lora --stamp student-run
python -m projects.benchmark --gold data/document_gold --candidate data/runs/eval/lora/reviewagent/student-run
```

直接输入 UTF-8 Markdown 或 TXT，无需转换。裁判配置、匹配规则、诊断召回率、DMTR 与 CMCS 见[能力评测](benchmark/README.md)。
