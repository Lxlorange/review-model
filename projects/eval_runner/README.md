# TXT 审查运行器

从仓库根目录运行。`eval_runner` 负责调用 agent、落盘记录和对比，不实现审查逻辑。

## 输入

```text
data/inputs/review/
├── accept_standard.jsonl
├── <doc_id>.txt
└── ...
```

清单每行只需 `doc_id` 和 `source_text`，后者是与清单同目录的 TXT 文件名。

## agent

`--agent` 指定 `projects/` 下的目录，目录中的 `agent.json` 声明实现：

| agent | `implementation` | 实现 |
| --- | --- | --- |
| `reviewagent` | `pipeline` | 切分 → 规则检查 → 段落审查 → 合并 → 复核 |
| `reviewagent_baseline` | `agent_loop` | 第一版 agent 循环，作对照基线 |

`config.json` 的 `agent` 是默认值，命令行可覆盖。

## 运行

```bash
cp projects/eval_runner/.env.example projects/eval_runner/.env
# 填入 REVIEW_LLM_API_KEY；DSV4F profile 需要 DS_V4_API_KEY

python -m projects.eval_runner.run_baseline --profile lora --agent reviewagent
python -m projects.eval_runner.run_baseline --profile lora --agent reviewagent_baseline
```

输出按 `data/runs/eval/<profile>/<agent>/<stamp>/` 分层，每次运行另写一份 `<stamp>.summary.json`，含 token 总用量、成功/失败数与耗时。

`--dry-run` 只列文档；`--resume` 跳过已完成任务；`--stamp` 指定目录名。要重跑同一批文档，换新 `--stamp` 或先移走旧目录。

## 对比

将同名 GT 和学生报告交给 `python -m projects.benchmark --gold GT目录 --candidate 本次运行目录` 可计算整篇诊断分数。命令与数据格式见[项目入口与数据流](../README.md)。以下命令比较成本与文本重合度。


```bash
python -m projects.eval_runner.compare_runs \
  --a data/runs/eval/lora/reviewagent_baseline \
  --b data/runs/eval/lora/reviewagent \
  --out data/runs/eval/lora/compare.json
```

分别取 `--a`、`--b` 下最新的 stamp 目录；报告成本（prompt/completion tokens、平均耗时、失败数）与结果重合度。重合度按 `(章节, 问题原文, 问题)` 精确匹配，只反映两套实现是否指向同一处问题，不代表准确率。

## 协议

- 同一 `--split`、同一模型端点，Base 与 LoRA 只在 adapter 上不同。
- 每次 job 记录 `input_sha256`、`status`、`parsed`、`usage`、`latency_s`、`stats`、`report_path`。
- 失败任务不静默补齐，保留 `error` 与 `run.log`。

## 依赖

```bash
python -m pip install -r projects/eval_runner/requirements.txt
```