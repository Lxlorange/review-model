# projects/tools

审查流水线之外的辅助脚本。配置统一在 `config.json`。

## 审查与饱和实验

| 脚本 | 用途 |
| --- | --- |
| `saturation.py` | 多轮饱和实验：同一批输入跑 N 轮，按位置聚类统计并集增长。轮次参数在 `config.json` 的 `saturation` 节 |
| `union_saturation_lib.py` | 饱和实验的聚类实现，`saturation.py` 与 `recluster.py` 共用 |
| `recluster.py` | 从已有轮次离线重算并集曲线，不再调用模型 |
| `semantic_judge.py` | 语义去重裁判，供 `recluster.py` 判断两处 finding 是否同一问题 |

```bash
python -m projects.tools.saturation --input data/inputs/docx_sources/all23.jsonl --out data/runs/sat_x --rounds 10
python -m projects.tools.recluster --run data/runs/sat_x --out data/runs/sat_x/recalc
```

## 标注

| 脚本 | 用途 |
| --- | --- |
| `union_to_annotate.py` | 把饱和并集转成标注器可读的 manifest |
| `annotator.py` | 本地网页标注器，给每条 finding 打真问题／误报 |

```bash
python -m projects.tools.union_to_annotate --run data/runs/sat_x --out data/runs/sat_x/annotate
python -m projects.tools.annotator --manifest data/runs/sat_x/annotate/manifest.json --port 8770
```

## 评测与审计

| 脚本 | 用途 |
| --- | --- |
| `skill_report.py` | 按 Skill 统计召回率、精确率、开口率，对比 base 与 LoRA |
| `audit_misses.py` | 生成带分母的漏项表：每篇文档的 GT 条数、命中、漏项 |

```bash
python -m projects.tools.skill_report --run data/runs/tests/pred_xxx --gt data/datasets/sft_v1/test.jsonl
python -m projects.tools.audit_misses --run data/runs/tests/pred_xxx
```

## 视觉通道

| 脚本 | 用途 |
| --- | --- |
| `render.py` | DOCX/PDF 渲染为页面图，支持按引文定位裁剪 |
| `visual_check.py` | 把页面图交给 VL 模型核验版面事实 |

两者由 `core/vision.py` 按模型请求调用，一般不单独运行。依赖 LibreOffice（DOCX→PDF）与 PyMuPDF。

## 服务

| 脚本 | 用途 |
| --- | --- |
| `serve.py` | 启动本地 vLLM 服务，参数取自 `config.json` 的 `serve` 节 |

`eval_runner` 通过它拉起模型服务，服务器上单独配置。