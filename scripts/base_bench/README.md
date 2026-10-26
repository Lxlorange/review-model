# 基模对比试验

这个试验用和生产相同的审查代理，比较候选基模能不能交出可对照的审查结果。没有专家金标；已有生产报告只作对照参考。

审查代码在 `scripts/reviewagent`，不读取 `refs/`。`scripts/reviewagent/skills` 是生产 Skill 目录的原样副本。代理仍然自己决定调用哪些代码工具：读文件、写文件、派子代理。试验不去改这条流程。

## 一次审查里有什么

每篇文档、每个文本模型单独起一个进程，调用生产入口 `run_external_review_sync`。

- 外层默认 2 轮，由 `.env` 的 `DEFAULT_NUM_RUNS` 控制，和产线一致。
- 代理按系统提示调用 `run_subagents_parallel`。这个工具默认 `ensemble=True`，每个 Skill 用两个 seed 各跑一次再合并。
- 覆盖检查 `assess_coverage` 和补查 `supplement_review` 仍由代理自己决定要不要调用，代码不在循环里替它补。
- 代理停下之后，同一段后处理会做语义去重、逐条复核、按需看图，以及字符定位。
- 看图统一使用硅基流动的 `Qwen/Qwen3-VL-32B-Instruct`，不跟候选文本模型走。
- 有同名 docx/doc 时直接拿它定位。只有 pdf 时，用 `.env` 里的 LibreOffice 转成 docx，再交给生产定位器。页面图片仍看原始 pdf。

## 怎么执行

在仓库根目录。先安装依赖，再打开 `.env`，只填三把 API key：`DASHSCOPE_API_KEY`、`PRODUCTION_API_KEY`、`VL_API_KEYS`。留空的文本模型会跳过。视觉 key 必填。两个 Qwen 模型和视觉模型都走硅基流动，`DASHSCOPE_API_BASE` 已指向 `https://api.siliconflow.cn/v1`。GLM-4.7-Flash 免费档的限流扛不住这套并发，这一轮先不跑。

```bash
pip install -r scripts/reviewagent/requirements.txt
python scripts/base_bench/run.py
```

`BENCH_MAX_DOCS` 默认 5，按文件大小分层取样。要全量就改成 0。`BENCH_WORKERS` 默认 1，因为一篇文档就是一整次生产审查。`BENCH_MODELS` 可以只跑指定模型（逗号分隔）；`BENCH_MAX_DOC_BYTES` 大于 0 时跳过超大文档，先拿一轮快速对照。`API_TIMEOUT_S` 控制单次请求超时，`SUBAGENT_CONCURRENCY` 控制子代理并发。

中断后可以续跑，已成功的文档不会重跑：

```bash
python scripts/base_bench/run.py --resume
```

## 指标

| 指标 | 怎么读 |
| --- | --- |
| Skill 调用覆盖 | 轨迹里实际点到的 01–14 Skill 数 / 14 |
| 并行审查、覆盖检查、补查 | 调用了对应工具的文档比例 |
| 可解析率 | 审查状态为完成的文档 / 全部文档 |
| 原文可回溯率 | `original_text` 去掉空白后能在 txt 里找到的条数 / 发现条数 |
| 字段齐全率 | 章节、原文、问题、建议都非空的条数 / 发现条数 |
| 复核率、看图率、字符定位率 | 带有复核结论、视觉结论、非空 location 的条数 / 发现条数 |
| 精确率、召回率 | 相对 `BENCH_GOLD_REPORTS` 里同名生产报告的「问题原文」 |
| 模型间 Jaccard | 填了生产对照 key 时，以对照模型为参照 |

结果写到 `data/runs/bench/时间戳/`，一个模型一个目录，每个模型下每篇文档三样东西并排：

```
20261016-145203/
  metrics.json                      所有指标和结论
  report.html                       汇总页
  qwen3.6-35b-a3b/
    2c5b1153-....md                 审查报告
    2c5b1153-....trace.jsonl        这一篇的逐次模型调用
    2c5b1153-....job.json           findings、耗时、token、错误
  _work/                            reviewagent 的中间产物，一般不用看
```

跑完回看某一篇的模型调用过程：

```bash
python scripts/base_bench/run.py --trace qwen3.6-35b-a3b 2c5b1153-...
```
