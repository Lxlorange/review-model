# 术语 SFT 数据集（独立）

术语库不混进标准审查的 `data/runs/sft`，单独建数据、单独训一个 LoRA、单独评测。
审查 LoRA 继续只学“找问题”，术语 LoRA 只学“术语是什么、怎么写”。

## 输入

`data/inputs/terminology/`（从 `ref` 挪回）：

| 文件 | 大小 | 说明 |
|---|---|---|
| `app_dify_transport_terminology.csv` | 882 MB | 术语主表：术语、英文、定义、符号、替代表达、示例、说明、来源条款 |
| `app_dify_transport_standard.csv` | 15 MB | 标准主表：标准号、名称、章节正文；本期不用 |
| `app_dify_transport_indicators.csv` | 6 KB | 指标表，与术语 SFT 无关 |

注意：`wc -l` 显示的 3300 万行不是记录数，`chapter_content` 里带换行。
真实记录数、去重后术语数以 `build_terms.py` 的输出为准。

## 步骤

```bash
# 1. 去重，生成 terms.jsonl（默认最多 10 万条术语；0 为不限）
/d/Compiler/anaconda3/envs/ZJXK/python.exe projects/term_data/build_terms.py --max-terms 100000

# 2. 生成独立 SFT 数据，按标准号分 train/dev/accept
/d/Compiler/anaconda3/envs/ZJXK/python.exe projects/term_data/build_sft.py

# 3. 训练前冻结（复用 sft_train，代码不改）
cd projects/train
python -m sft_train --config sft_train/config.term.example.json --stage prepare
```

输出：

```
data/runs/term_sft/
  terms.jsonl          # 去重后的术语
  clean/
    train.jsonl
    dev.jsonl
    accept.jsonl
    dataset_info.json  # sft_train prepare 生成
  train/
    freeze.json
    sft.yaml
    checkpoints/
```

## 任务类型

| code | 任务 | 触发条件 |
|---|---|---|
| TD | 术语 → 标准定义（含英文、符号、来源） | 全部 |
| TE | 术语 → 英文 | 有英文 |
| TS | 术语 → 符号 | 有符号 |
| TA | 术语 → 替代表达 | 有替代表达 |
| TX | 术语 → 示例 | 有示例 |
| TN | 术语 → 说明 | 有说明 |

只做确定性问答，不调用教师模型。`term_zh_permitted` 和 `term_sabbreviation`
在抽样里基本为空，所以本期没有“术语归一/缩写”任务。

“术语用得对不对 / 全文术语是否一致”需要上下文和标准条款，放到后续版本；
标签来自标准正文的受控替换或生产术语审查结果。

## 与审查数据分开

- 数据目录：`data/runs/term_sft`，不写 `data/runs/sft`；
- `meta.task_family = "术语"`，不进入规范性/语言/内部一致性三类；
- 训练配置：`projects/train/sft_train/config.term.example.json`，单独 run；
- 适配器：单独 LoRA，不和审查 LoRA 合并；
- 评测：单独看术语问答准确率，不混进审查的 Jaccard/召回。

`sft_train` 的 `write_dataset_info` 目前固定写 `standard_review_train/dev`，
术语数据复用时只是名字沿用，数据文件仍指向 `data/runs/term_sft/clean`；
不改训练代码。
