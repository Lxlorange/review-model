# Benchmark：L1 单题 GT 与 L2 整篇 DSV4F 参照

从 Linux 服务器仓库根目录运行。方案与公式见 [evaluation_plan.md](evaluation_plan.md)。benchmark 不启动 `reviewagent`，也不加载 GPU 模型。

## L1：test.jsonl 单题模型评估

训练侧配置在 `projects/train/config.json`：`clean_dir/test.jsonl`、Base 模型、`checkpoint-700` adapter、`eval_gpu_ids`、上下文长度和 `predict_output_dir`。每次预测在 `/data//review-sft/data/runs/tests/pred_YYMMDDHHMM` 新建目录，逐条写 `test_base.jsonl` 和 `test_lora.jsonl`；末尾补齐 loss 并将 manifest 设为 `complete`。

```bash
python -m projects.train.evaluate
```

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

结果写回该预测目录：`evaluate_base.jsonl`、`evaluate_lora.jsonl`、`report.json`、`report.md`。包括 GT token loss、单题语义一致率、诊断与修改指标、`CMCS_L1_GT` 和空 GT 题报告率。L1 的 CMCS 是按**题**计算的论文公式适配值。

## L2：整篇 Review Agent 报告评估

先由外部生成三组同名报告；benchmark 只读取现成文件。例如：

```text
/data//review-sft/data/runs/agent_compare/
  base_review/    标准A.json  标准B.json
  lora_review/    标准A.json  标准B.json
  dsv4f_review/   标准A.json  标准B.json
```

在 `projects/benchmark/config.json` 的 `l2.input_root` 填父目录；`l2.folders` 可修改三个文件夹名，`l2.output_dir` 为 L2 独立结果目录。每个同名 JSON 报告应含 `findings` 数组；finding 至少含字符串 `section`、`dimension`、`error_type`、`problem_description`、`suggested_correction`。原报告缺失的字段填空字符串，导出器另记 `missing_fields`，相应的严格匹配标志计为 false。例如：

```json
{
  "findings": [{
    "section": "4.2.1",
    "dimension": "术语定义",
    "error_type": "术语使用不一致",
    "problem_description": "同一术语在两处定义不同",
    "suggested_correction": "统一定义并保持技术含义"
  }]
}
```

输入转换集中在 `projects/benchmark/report_adapter.py`，后续 `reviewagent` 导出格式变化时可只改这个模块。程序先打印文件名并集总数和三个目录的数量；缺任一份、文件名不一致或报告结构无效会在评分前报错。

```bash
python -m projects.benchmark.l2
```

L2 在 `l2.output_dir` 写 `manifest.json`、`evaluate_base.jsonl`、`evaluate_lora.jsonl`、`report.json` 和 `report.md`。DSV4F 报告是固定参照，仅评分 Base/LoRA；`CMCS_L2_DSV4F_ref` 是文档级**相对参照一致性**，不是人工核验的真实准确率。再次运行相同输入可续跑；输入文件或裁判版本变化时需换输出目录。

## 裁判与配置

所有 benchmark 配置集中在 `projects/benchmark/config.json`，分为 `l1`、`l2`、`judge`、`metrics`。密钥单独放 `projects/benchmark/.env`：

```bash
cp projects/benchmark/.env.example projects/benchmark/.env
```

填入 `DS_V4_API_KEY`。裁判使用 `https:///gateway/v1/responses` 和浏览器风格请求头。L2 参照与当前自动裁判均为 DSV4F，因此裁判不是独立核验；每份有效裁判保留原始响应供人工抽检。修改裁判模型或提示词时，勿在旧结果目录混写。
