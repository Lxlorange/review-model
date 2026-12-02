# projects 布局

| 目录 | 角色 |
| --- | --- |
| `reviewagent/` | 当前审查流水线：切分 → 规则检查 → 段落审查 → 合并 → 复核 |
| `reviewagent_baseline/` | 第一版 agent 循环实现，作为对照基线，逻辑冻结不改 |
| `eval_runner/` | 调用指定 agent、记录成本、对比两次运行 |
| `benchmark/` | L1 单题 GT 模型评测 |
| `train/` | LoRA 训练、冻结与检查点选择 |
| `sft_data/` | A/B 层数据生成与清洗 |
| `tools/` | 诊断与运维脚本（vLLM 启动、实验），不进生产链路 |

## 两套 agent 的对比方式

`eval_runner` 用 `--agent` 指定目录；该目录的 `agent.json` 声明用哪套实现，输出按 `agent/stamp` 分层。

```bash
# 新版流水线
python -m projects.eval_runner.run_baseline --profile lora --agent reviewagent

# 基线实现
python -m projects.eval_runner.run_baseline --profile lora --agent reviewagent_baseline
```

两次运行使用同一 `--split` 与同一模型端点。跑完后比较：

```bash
python -m projects.eval_runner.compare_runs \
  --a data/runs/eval/lora/reviewagent_baseline \
  --b data/runs/eval/lora/reviewagent
```

`compare_runs` 报告文档数、prompt/completion tokens、平均耗时、失败数，以及两份结果在 `(章节, 问题原文, 问题)` 上的重合条数。

## 新流水线的可调参数

全部走环境变量，默认值写在代码里：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `SEGMENT_PER_CALL` | 3 | 单次调用最多合并几段 |
| `SEGMENT_SKILLS_PER_CALL` | 4 | 单次调用最多注入几个 Skill |
| `SEGMENT_PROMPT_CHARS` | 60000 | 单次 prompt 字符预算 |
| `SEGMENT_MAX_TOKENS` | 2048 | 段落审查输出上限 |
| `SEGMENT_WORKERS` | 8 | 段落审查并发 |
| `VERIFY_PADDING_CHARS` | 800 | 复核证据窗口两侧字符数 |
| `VERIFY_MAX_TOKENS` | 256 | 复核输出上限 |
| `VERIFY_WORKERS` | 8 | 复核并发 |

## 新增文件

- `reviewagent/src/core/segmenter.py`：按 GB/T 1.1 结构切分，剥离目次，按标题打包到 3000 字；按段落内容分配 Skill。
- `reviewagent/src/core/lint.py`：确定性格式检查（连接符、代号空格、列项括号、汉字数字、条编号连续性、引用清单排序）。
- `reviewagent/src/core/segment_review.py`：段落审查，注入压缩后的 Skill 片段并输出 JSON。
- `reviewagent/src/core/merge.py`：按字符偏移去重；证据窗口复核。
- `reviewagent/src/core/pipeline.py`：固定编排与报告生成。
- `reviewagent/src/core/trace.py`：阶段轨迹写入 `traces/<job>.jsonl`，含切分结果、规则命中、每次调用的 prompt 与原始响应、复核结论。
- `eval_runner/runner/agent_job.py`：按 `agent.json` 分派到 `pipeline` 或 `agent_loop`。
- `eval_runner/compare_runs.py`：成本与重合度对比。