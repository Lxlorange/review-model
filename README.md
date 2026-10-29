# 标准审查模型微调项目

项目按“不同环节 = 不同项目”重组。**`plan/` 未做任何修改。**

## 目录

```
review-model/
  projects/
    eval_runner/       # 模块1：文档 + 模型 -> 审查结果.md
      .env             # 生产 / Qwen / VL
      reviewagent/
      runner/
    eval_compare/      # 模块2：多份报告 -> 相对指标
      .env             # 无 API
    sft_data/          # 模块3：审查 SFT 数据
      .env             # 教师 / MinerU
      DATA_CONTRACT.md
      sft_pipeline/
        mineru.py      # MinerU vlm-engine 客户端
      tools/
        build_rule_matrix.py
        mineru_vl.py
    term_data/         # 模块3b：术语 SFT 数据（独立）
      .env
      build_terms.py
      build_sft.py
    train/             # 模块4：LoRA 训练
      .env             # 无 API
      sft_train/
  data/
    inputs/            # 只放源文件，不放审查结果
      prod_review/
        docs/
          train/       # 306 份训练原文
          test/        # 193 份测试原文（176 + 17，只保留原文）
        tasks/         # 生产轨迹：index / messages / trajectory / runs / results / traces
        summaries_train/       # 306 份 train 摘要（带问题表，弱参考）
        summary_items_train.jsonl  # 3,535 条 train 摘要问题描述
        splits/        # train_306 / test_193，纯 source_text
        manifest.jsonl # 499 份原文索引，纯 source
      terminology/     # 术语库原始 CSV（897 MB）
      standards/       # 1062 篇已发布标准 PDF
      rule_sources/    # GB/T 1.1 全文、100 例 PDF
    minerU/            # MinerU 缓存；由 tools/mineru_vl.py 填充
    runs/
      eval/
      sft/
      term_sft/
  plan/                # 原方案，未修改
  README.md
```

根目录不再放 `.env`；每个项目用自己的 `.env`，模板是同目录的 `.env.example`。
旧的根 `.env` / `.env.example` 已备份到 `ref\_from_review_model\env\`。

旧的生产审查结果全部移出输入目录，放在：

```
D:\Code\ZJXK\ref\_from_review_model\data\prod_review_production\
  no_detail/             # 176 份测试摘要（无问题表，只作测试参考）
  trace/                 # 490 份生产 trace（约 562 MB）
  local_reports/         # 15 份本地报告（含 6 份紧急报告）
  任务清单.csv
  manifest.jsonl         # 旧的生产索引
```

其他旧代码和数据仍在 `ref\_from_review_model\` 的 `code\`、`data\quarantine\`
（`uploads` / `tasks`）、`data\review_data_other\`、`runs\`。

## 数据事实（清理后）

`data/inputs` 现在只有源文件：

- `prod_review/docs/train/`：306 份训练原文；
- `prod_review/docs/test/`：193 份测试原文（176 份有摘要 + 17 份没有生产报告，只保留原文）；
- `prod_review/splits/`：train_306 / test_193，只有 `doc_id`、`standard_id`、`source_text`、`split`；
- `prod_review/tasks/`：717 个 docs（306 train / 184 test / 227 extra）；
  `index.jsonl` + `messages/` 713 + `trajectory/` 639 + `runs/` + `results/` 34 + `traces/` 234；
- `prod_review/manifest.jsonl`：499 份原文索引，不含审查结果；
- `standards/`：1062 篇 PDF；
- `rule_sources/`、`terminology/`：规则和术语源文件。

关键点：

- **193 份 test 只保留原文**。176 份有摘要的审查结果都在
  `ref\...\prod_review_production\`；17 份没有生产报告，本来就没有审查结果可带。
- `docs` 已物理分成 `train/` 306、`test/` 193；`test_193.jsonl`、`train_306.jsonl`
  的 `source_text` 已分别指向 `docs/test/`、`docs/train/`。
- 训练侧的 `trace` / `local_reports` 在 `ref`；`summaries_train/`、`summary_items_train.jsonl`
  已放回 `data/inputs`，`tasks/` 也已在 `data/inputs`。
- 193 份 test 里，176 份不是“无问题文档”：抽样中 108 份摘要正文写了问题数
  （8、11、24 项等），只是摘要格式没有表格；作为测试输入仍是真实送审稿。
- 306 份 train 的 `summaries_train/` 里，**177 份有 `详细问题清单`**（所处章节/问题原文/
  存在的问题/修改建议/置信度/复核说明），129 份只有摘要；detailed 可作 A 层/评测参考，
  129 份用 `tasks/` 补；`summary_items_train.jsonl` 只是表里的问题行，表-only 弱校验。
- 17 份没有生产报告的原文已并入 `docs/test/`；后续不再区分“有没有生产报告”。
- `local_reports` 原 68 份，你删掉一部分后剩 15 份，其中 6 份是紧急报告；
  已全部移出输入目录。
- 旧 MinerU 缓存已删，`data/minerU/` 为空；标准 PDF 没有残留 `.txt` 边车文件。
- 3,535 条 `summary_items_train` 是从摘要表抽的问题行，表-only，只做弱校验；
  详细字段看 `summaries_train/` 的 177 份 md。

## 测试集怎么用

193 份原文（`docs/test/`）就是微调后的对比输入，输入目录里不放任何审查结果。三路结果：

1. **Production**：历史详细报告缺失。有 c4ai key 就在 193 份上重跑，得到详细参考；
   没有就只把 `ref` 里的 176 份 no_detail 摘要当弱参考（17 份没有生产报告，无参考）。
2. **Qwen3.8 base**：`projects/eval_runner` 调 SiliconFlow 的 `Qwen/Qwen3.8-27B`。
3. **Our LoRA**：vLLM 起 LoRA，同一个 `eval_runner`。

193 没有逐条 gold，指标是相对指标：Jaccard、原文可回溯率、字段齐全率、
空结果比例、相对 Production 的 precision/recall；再加人工盲评。
不要把相对指标说成绝对准确率。

## Production API 现状

配置已拆到项目内：

- `projects/eval_runner/.env`：Production / Qwen base / VL；
- `projects/sft_data/.env`：教师 / MinerU；
- 根目录不再有 `.env`。

当前两边都是 DeepSeek 直连：

```
PRODUCTION_API_BASE=https://api.deepseek.com
PRODUCTION_MODEL=deepseek-chat
```

已遇到 `402 insufficient_balance_error`。要换生产包装接口，改项目内 `.env`：

```
PRODUCTION_API_BASE=https:///api/compatible/v1
PRODUCTION_MODEL=jiaorong-deepseek-v4-pro
```

要重跑 306 的 A 层和 193 的测试参考，需要 c4ai 的 key 填进
`projects/eval_runner/.env` 和 `projects/sft_data/.env`；
没有 key 就只能走“Qwen base vs Our + 人工盲评”。

## 术语 SFT（独立）

术语库已从 `ref` 挪回 `data/inputs/terminology/`。术语数据单独建、单独训、
单独评，不混进审查的三类：

```bash
python projects/term_data/build_terms.py --max-terms 100000
python projects/term_data/build_sft.py
cd projects/train
python -m sft_train --config sft_train/config.term.example.json --stage prepare
```

- 任务：定义 TD、英文 TE、符号 TS、替代表达 TA、示例 TX、说明 TN；
- 只做确定性问答，不调教师；
- 输出 `data/runs/term_sft/`，单独 LoRA、单独评测；
- “术语用得对不对 / 全文一致性”需要上下文和标准条款，放后续版本。

详见 `projects/term_data/README.md`。

## 代码现状

- `projects/sft_data/sft_pipeline`：原 E 层流水线，已去掉对 `scripts.base_bench` 的 import；
  规则切分复制到 `sft_pipeline/rulebook.py`；`ROOT`/配置路径已按新目录修正。
- `projects/sft_data/DATA_CONTRACT.md`：审查样本契约（checks/findings、六类样本、A/B/C/D/E、
  拆分与质量闸门）。
- `projects/sft_data/tools/build_rule_matrix.py`：生成 Skill × 任务 × 规则 × 位置 × 文体矩阵；
  输出 `rule_matrix.json` / `.csv`。
- `projects/sft_data/tools/extract_production_a.py`：从 `tasks` 抽 A 层
  （reviewed high/medium → positive，low → rejected，可选 NA；193 test 只写 accept）。
- `projects/sft_data/sft_pipeline/mineru.py` + `tools/mineru_vl.py`：MinerU `vlm-engine`
  客户端和 CLI；PDF 解析只走它，不再用 PyMuPDF/LibreOffice。
- `projects/sft_data/sft_pipeline/env.py`：读本项目 `.env`。
- `projects/eval_runner/runner/client.py`：子进程 cwd 改到 `projects/eval_runner`，
  让 reviewagent 读到本项目的 `.env`。
- `projects/eval_runner/runner/agent_job.py`：PDF 不再转 docx，字符定位跳过，由 MinerU 负责解析。
- `projects/sft_data/tools/split_prod_review.py`：划分已冻结；脚本把原文挪到
  `docs/{split}/`，并把 splits / `manifest.jsonl` 重写成纯原文，不再读写审查结果。
- `projects/term_data`：术语去重和术语 SFT 构建脚本，未跑全量。
- `projects/eval_runner`：reviewagent 代码和 runner 已复制；**还缺独立 CLI**。
- `projects/eval_compare`：`metrics.py`、`report.py` 已复制；**还缺 compare CLI**。
- `projects/train/sft_train`：代码已移入，`ROOT`/配置路径已修正；**还没有训练产物**。
- `base_bench` 已停用，不再维护。

## 接下来要做的事（按顺序）

### P0：数据

0. **先定契约、生成规则矩阵**：
   ```
   cd projects/sft_data
   python tools/build_rule_matrix.py --include-excluded --out rule_matrix.json --csv rule_matrix.csv --summary
   ```
   先读 `DATA_CONTRACT.md`；矩阵里的 `todo` 格子就是后面 A/B/C/D/E 要补的覆盖缺口。
1. **拿 c4ai 的 key，重跑 Production**：
   - 在 306 份 train 原文上跑一遍，得到详细 findings，作为 A 层；
   - 在 193 份 test 原文上跑一遍，作为测试参考；其中 17 份没有历史生产报告。
2. **保持 193 test 纯净**：`splits/test_193.jsonl` 只有原文；训练、变异、版本差分、
   任何 A/E/B/C 层都不得使用这 193 份；`ref` 里的摘要只在评测时当外部参考。
3. **摘要表分层用**：`summaries_train/` 177 份有详细问题清单，可做 A 层/评测参考；
   129 份只有摘要，用 `tasks/` 补；`summary_items_train.jsonl` 是表-only，只做弱校验。
4. **术语数据**：先跑 `build_terms.py` / `build_sft.py`，看真实记录数、任务分布和 split。
5. 新 MinerU：先跑健康检查，再 OCR 1062 篇标准；旧缓存和旧 `.txt` 不再使用。
   ```
   cd projects/sft_data
   python tools/mineru_vl.py --health
   python tools/mineru_vl.py --batch data/inputs/standards --cache data/minerU
   ```

### P1：评测模块

6. `projects/eval_runner` 加独立 CLI：
   ```
   python -m eval_runner --doc <txt> --model <production|qwen3.8-27b|our-lora> --out <report.md>
   ```
7. 在 193 份上跑 Qwen3.8 base / Our LoRA；Production 参考按 P0 的重跑结果。
8. `projects/eval_compare` 加 compare CLI：
   ```
   python -m eval_compare --manifest data/inputs/prod_review/splits/test_193.jsonl \
     --production <prod报告目录> --qwen <qwen报告目录> --our <our报告目录> \
     --out data/runs/eval/compare
   ```
   不调模型。
9. 术语 LoRA 单独评测：定义/英文/符号/替代表达的字段准确率。

### P1：审查 SFT 数据

10. A 层：从 `data/inputs/prod_review/tasks` 抽 reviewed high/low、final、results；
    `extract_production_a.py` 输出 `a_layer/{train,dev,accept}`；193 test 只写 accept。
11. E 层：只补 A 层覆盖不到的 task code，用 Production API 作标注者。
12. B/C 层：受控变异、版本差分；标签由构造/人工差分给出。
13. 清洗、配额、按标准系列划分 train/dev/accept；**193 不进入任何一层**。

### P2：训练

14. 填 `sft_train/config.example.json`：
    - `model_name_or_path`：Qwen3.8-27B 实际路径；
    - `template`：对应模板；
    - `clean_dir`：`data/runs/sft/clean`。
15. 术语单独填 `sft_train/config.term.example.json`，`clean_dir` 指向 `data/runs/term_sft/clean`。
16. 数据冻结后执行：
    ```
    cd projects/train
    python -m sft_train --config sft_train/config.example.json --stage prepare
    FORCE_TORCHRUN=1 llamafactory-cli train data/runs/sft/train/sft.yaml
    ```

### P2：配置

17. 每个项目用自己的 `.env`：`eval_runner`（生产/Qwen/VL）、`sft_data`（教师/MinerU）、
    `train` / `eval_compare` / `term_data`（无 API）；根目录不再放 `.env`。
18. `.env.example` 也已拆到各项目；旧的 `BENCH_*` 不再使用。
19. `plan/` 继续保持不动。

## 已知缺口

- 193 份 test 里 176 份的详细 Production 参考只在 `ref` 里以摘要形式存在
  （17 份没有生产报告）；不重跑 c4ai 就只能做 Qwen vs Our 的相对对比；
- 306 的 A 层详细 findings 尚未生成；
- `ref` 里还有 15 份本地报告和 490 份旧 trace，暂不作为训练输入；
- `uploads` / `tasks` 来源未确认，继续隔离；
- `eval_runner` / `eval_compare` 还没有 CLI；
- 术语库真实记录数、去重率、任务量还没跑出来；
- 还没有任何模型训练产物。
