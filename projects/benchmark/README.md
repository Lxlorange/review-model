# Benchmark：L1 单题 GT 模型评估

从 Linux 服务器仓库根目录运行。方案与公式见 [evaluation_plan.md](evaluation_plan.md)。benchmark 不启动 `reviewagent`，也不加载 GPU。

## 输入：单题 test 文件列表

训练侧配置 `projects/train/config.json` 的 `eval_test_files` 是有序文件列表，当前为：

```json
"eval_test_files": [
  "data/runs/sft/final_v4/test.jsonl",
  "data/runs/official.jsonl"
]
```

两个文件都是 ShareGPT JSONL，`meta.sample_id` 跨文件唯一。评分侧从预测目录的 `manifest.json` 读同一份列表和每个文件的 SHA-256，因此改输入必须重新预测。

## 生成预测

```bash
python -m projects.train.evaluate
```

它读取 `eval_test_files` 的全部样本，对 Base 和 LoRA 各生成一次回答并计算 GT assistant token 的 teacher-forced loss。每次在 `projects/train/config.json` 的 `predict_output_dir` 下新建 `pred_YYMMDDHHMM` 目录，逐条写 `test_base.jsonl`、`test_lora.jsonl`；全部完成后把 `manifest.json` 标为 `complete`，并记录 `inputs`（每个文件的 SHA-256 和行数）。GPU 由 `eval_gpu_ids` 指定。

## 评分

完成后，手动把程序打印的目录填入 `projects/benchmark/config.json`：

```json
"l1": {
  "prediction_run_dir": "/data//review-sft/data/runs/tests/pred_2611161135"
}
```

再运行：

```bash
python -m projects.benchmark
```

结果写回该预测目录：`evaluate_base.jsonl`、`evaluate_lora.jsonl`、`report.json`、`report.md`。报告包含 GT token loss、单题语义一致率、诊断与修改指标、`CMCS_L1_GT`、空 GT 题报告率、Base/LoRA 配对改进与退化，以及按 `task_family`、`skill_id`、输入文件和 prompt 长度的分层。

## 裁判与配置

所有配置集中在 `projects/benchmark/config.json`，分为 `l1`、`judge`、`metrics`。密钥单独放 `projects/benchmark/.env`：

```bash
cp projects/benchmark/.env.example projects/benchmark/.env
```

填入 `DS_V4_API_KEY`。裁判使用 `https:///gateway/v1/responses` 和浏览器风格请求头。每份有效裁判保留原始响应供人工抽检。修改裁判模型或提示词时，勿在旧结果目录混写。

## 与 L2/L3 的关系

原 L2（整篇 Review Agent 报告相对 DSV4F 的一致性）已移除。整篇文档的验证改由人工测试和灰度测试承担，不再在 benchmark 内自动评分。`reviewagent` 保留，作为生产审查后端用于人工与灰度环节。