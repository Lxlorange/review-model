# 两步 GT 评估

在 Linux 服务器的 `/data//review-sft` 根目录执行。两个命令共用训练模型配置和 benchmark 配置，不接收额外命令行参数。

## 配置

1. 在 `projects/train/config.json` 核对 `model_name_or_path` 和 `adapter_name_or_path`。adapter 已按本次决定设为 `checkpoint-700`，运行前确认该目录存在。
2. 在同一文件中将 `eval_gpu_ids` 设为本次空闲卡号，例如 `[3]`。单卡先试；如果模型或 32k KV cache 放不下，可设 `[2,3]`，vLLM 将按两卡 tensor parallel 运行。多卡不代表本代码会把样本拆到多张卡独立并行；loss 阶段使用 Transformers 的自动设备映射。更换 GPU 卡号不改变结果目录的 run ID。`eval_max_model_len`、`eval_max_output_tokens` 和 `eval_gpu_memory_utilization` 也在该文件中。生成上限现为 8192 token；若 GT 答案超过此值，程序会在加载模型前提示。
3. `projects/train/config.json` 的 `predict_output_dir` 是输出根目录，现为 `/data//review-sft/data/runs/test`。每次执行会新建 `pred_YYMMDDHHMM` 子目录（北京时间；同一分钟重复运行会加 `_02` 等后缀）。默认 `eval_resume_run_dir: null` 表示每次新建；要续跑中断的一次，将它设为该次子目录的绝对路径。
4. 在 `projects/benchmark/config.json` 核对 `test_file`；**运行 benchmark 前，手动将 `prediction_run_dir` 设为本次 `train.evaluate` 打印的完整目录**。裁判 API 地址及模型也在此配置。`judge_max_output_tokens` 现为 16384；若网关仍返回长度不足，会记录为裁判失败。`cp projects/benchmark/.env.example projects/benchmark/.env` 后填写 `DS_V4_API_KEY`。裁判网关为 `https:///gateway/v1/responses`，请求带浏览器风格请求头；不需要 GPU。

例如 `"prediction_run_dir": "/data//review-sft/data/runs/test/pred_2611161135"`。该值初始为 `null`，以免误评估上一次结果。

## 运行

```bash
python -m projects.train.evaluate
# 将打印出的 pred_... 目录填入 benchmark/config.json 的 prediction_run_dir
python -m projects.benchmark
```

第一条命令先让 Base、LoRA 分别回答**全部** `test.jsonl` 样本，再计算 GT assistant token 的 teacher-forced loss。生成阶段 `generation_*.jsonl` 和 `test_*.jsonl` 会逐条追加并可实时查看；此时 `test_*.jsonl` 中的 `loss_status` 为 `pending`。loss 阶段 `loss_*.jsonl` 也逐条追加；全部完成后，`test_base.jsonl`、`test_lora.jsonl` 被补成每条包含回答和 loss 的最终文件，`manifest.json` 状态变为 `complete`。32k 是统一上下文上限，不另选 8k/32k 样本。长度超限、OOM 和输出截断会保留该样本行及状态。中断后按上文设置 `eval_resume_run_dir` 可从阶段文件继续。

第二条命令**只读取手动指定**的 `prediction_run_dir`，要求该目录的 `manifest.json` 为 `complete`，不会自动寻找最近一次运行。它按 `sample_id` 与 GT 对齐，在该目录输出 `evaluate_base.jsonl`、`evaluate_lora.jsonl`、`report.json`、`report.md`。语义裁判允许措辞不同，判定结论、错误类型、位置及具体问题、修改效果是否一致；finding 一对一配对。两份回答完全相同或双方均无 finding 时无需调用 API。裁判失败会显式记录 `judge_error` 并从指标的有效裁判分母排除；`report.json` 同时提供覆盖率和按任务、Skill、输入长度分层的结果。要重新裁判失败样本，可删除相应的 `judge_base.progress.jsonl` 或 `judge_lora.progress.jsonl` 后再运行第二条命令。

`loss` 是 GT token 的平均负对数似然，越低表示模型越倾向生成 GT；它不是自由回答的准确率。报告分别列出 loss 和语义指标。语义完全一致要求结论相同、双方所有 finding 一对一匹配，且每对错误类型、位置问题、修改效果全部一致。`report.json` 的 finding Precision/Recall/F1 使用匹配 finding 数作为分子，分别以预测和 GT finding 总数作分母。无 finding 的样本通过结论与整条一致率体现。Base/LoRA 的配对改进与退化仅在两边裁判都有效的同一批样本上计算。

裁判模型目前是 DSV4F，因此本流程只比较 Base 和 LoRA。未来若增加 DSV4F 被测模型，需使用独立裁判或人工复核，避免模型自评。
