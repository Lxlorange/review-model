# 诊断与运维脚本

不进生产链路，只用于单次排查与实验。

## serve

按 `config.json` 的 `serve` 段生成 vLLM 启动命令。

```bash
python -m projects.tools.serve           # 只打印命令，确认参数
python -m projects.tools.serve --run     # 后台启动，日志写 serve.log
```

启动前按需改 `config.json`：

| 字段 | 含义 |
| --- | --- |
| `serve.cuda_visible_devices` | 使用哪些卡，如 `"2,3"` |
| `serve.port` | 服务端口，避开已占用的 38080/38088 |
| `serve.tensor_parallel_size` | 必须与卡数一致 |
| `serve.adapter_path` | LoRA 适配器目录 |
| `serve.max_lora_rank` | 必须等于训练时的 rank |

## exp_a

确认某个 Skill 在 base 与 LoRA 上是否恒输出空 findings。

```bash
python -m projects.tools.exp_a                     # 全部样本
python -m projects.tools.exp_a --limit 20          # 先试 20 条
python -m projects.tools.exp_a --skill 04_scope    # 换 Skill
python -m projects.tools.exp_a --models lora       # 只跑 LoRA
```

输出 `data.runs/diagnostics/exp_a/`：

- `results_base.jsonl`、`results_lora.jsonl`：逐条记录，含原始响应
- `summary.json`：关键指标

`summary.json` 里重点看：

| 字段 | 含义 |
| --- | --- |
| `gt_positive_pred_nonzero` | GT 有问题、模型也报了 → 有检出 |
| `gt_negative_pred_nonzero` | GT 正常、模型却报了 → 误报 |
| `checks_counter` | 模型在 `checks` 里给的结论分布，全为「合规」说明塌缩 |

按 `sample_id` 断点续跑，中断后重跑同一条命令即可。

## 配置

`config.json` 的 `client.api_key` 直接写字符串，读不到任何 `.env`。
本地 vLLM 不校验密钥，值仅为占位。

## exp_c

确定 LoRA 在 16 号上「看到多长的材料才开始报错」的阈值。

```bash
python -m projects.tools.exp_c                   # 默认 0,1000,2000,3000,5000,7000,10000
python -m projects.tools.exp_c --lengths 0,2000,6000
python -m projects.tools.exp_c --models base,lora
```

材料从 `material_span` 两侧等量扩展，其余 prompt 不变。`0` 表示原样（不做扩展）。

输出 `data.runs/diagnostics/exp_c/`，文件名为 `results_<model>_<target_length>.jsonl`；
`summary.json` 按长度分档给出：

| 字段 | 含义 |
| --- | --- |
| `gt_positive_any_finding` | GT 有问题、模型也报了 |
| `gt_positive_claims_violation` | GT 有问题、模型在 checks 里判了「违规」 |
| `gt_negative_any_finding` | GT 正常、模型却报了 |
| `mean_material_chars` | 实际材料长度，用于确认扩展到位 |


## make_variants

为 16 号生成对比训练用的数据变体。只改 `skill_id` = `config.data.skill_id` 的 train 样本，dev/test 原样复制。

```bash
python -m projects.tools.make_variants              # 全部变体
python -m projects.tools.make_variants --only expand
python -m projects.tools.make_variants --base data/inputs
```

变体（见 `config.json` 的 `variants.variants`）：

| 变体 | 内容 |
| --- | --- |
| `base` | 原样，714 条，材料 p50 = 228 字 |
| `cap_empty` | 空 GT 从 322 抽样到 80，正样本全留 |
| `expand` | 用 `material_span` 把材料扩到 3,000 字，标签不变 |
| `expand_cap` | 两者同时 |

输出到 `data/runs/variants/<name>/`，含 train/dev/test.jsonl 与 dataset_info.json，
另有 `variant_report.json` 记录每档的样本数与平均材料长度。

扩展只从原文 span 两侧取上下文，问题原文始终仍在材料中（已校验 565 条全部可回溯）。
