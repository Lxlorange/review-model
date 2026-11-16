# TXT 审查运行器

将整个 `projects/eval_runner/` 上传到服务器的 `review-sft/projects/eval_runner/`。它只依赖本目录中的 `runner/`、`reviewagent/src/`、`reviewagent/skills/`；无需上传旧的 Web API 服务或文档解析器。

输入目录固定为：

```text
review-sft/
├── projects/eval_runner/
└── data/inputs/review/
    ├── accept_standard.jsonl
    ├── <doc_id>.txt
    └── ...
```

清单每行只需 `doc_id` 和 `source_text`，后者是与清单同目录的 TXT 文件名，例如：

```json
{"doc_id":"091e3930-4bf1-4c3c-84c5-1943347a536e","source_text":"091e3930-4bf1-4c3c-84c5-1943347a536e.txt"}
```

本地 `data/inputs/review/` 已备好 56 份 TXT 和对应清单。该目录被仓库根部 `.gitignore` 忽略，**通过 Git 部署时需要另外上传此目录**。不需要上传 `data/inputs/prod_review/` 的其他内容。

在服务器上将 `.env.example` 复制为 `.env` 并填写 `REVIEW_LLM_API_KEY`、`DS_V4_API_KEY`。在 `config.json` 中填写 LoRA 服务的 `base_url` 和 `model`，并按实际服务核对 Qwen 端点。安装依赖：

```bash
python -m pip install -r projects/eval_runner/requirements.txt
```

从 `review-sft/` 根目录执行三个独立审查：

```bash
python -m projects.eval_runner.run_baseline --profile qwen
python -m projects.eval_runner.run_baseline --profile lora
python -m projects.eval_runner.run_baseline --profile dsv4f
```

也可以进入 `projects/eval_runner/` 后运行 `python run_baseline.py --profile qwen`。中断后对同一模型加 `--resume` 继续。运行记录分别写入 `data/runs/eval/<profile>/`；Benchmark L2 输入写入 `data/runs/benchmark_l2/accept_standard/{base,lora,dsv4f}_review/`。要重新跑同一批文档，请先在 `config.json` 为 `benchmark_export_root` 指定新的目录，避免覆盖旧结果。随后将 `projects/benchmark/config.json` 的 `l2.input_root` 指向同一个 L2 输入根目录。
