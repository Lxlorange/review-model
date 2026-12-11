# 能力评测

## 用同名正文给整篇审查评分

从仓库根目录运行。批跑入口读取 TXT 清单并按 profile 调用 reviewagent。已有报告时直接执行第二条。

```bash
python -m projects.eval_runner.run_baseline --agent reviewagent --profile lora --stamp student-run
python -m projects.benchmark --gold data/document_gold --candidate data/runs/eval/lora/reviewagent/student-run
```

GT 路径是示例。GT 和学生各放一份 UTF-8 Markdown 或 TXT，例如 GT 的 `doc-01.md` 对应学生的 `<model_id>/doc-01.md`。按去掉扩展名的完整文件名配对，也可直接传入两个同名文件。请指定单次运行目录或单个模型目录。`_work` 是中间产物，会跳过。只有正文就能评分。同目录的 `*.job.json` 如存在，仅用于识别执行失败。

裁判模型在 [config.json](config.json) 的 `judge` 配置，密钥在本目录 `.env` 的 `DS_V4_API_KEY`。结果默认写入学生目录的 `benchmark_scores.json`，也可用 `--out` 指定独立 JSON。逐篇保存原文引文、诊断三元组、匹配的两侧数组下标（从 0 起算）、分子分母及状态。使用相同输出路径重跑，可复用同一裁判配置下内容未变的抽取结果。

## 从正文到诊断

论文附录 B 使用结构化诊断清单。本项目在计数前增加语义抽取。裁判分别读取 GT 和学生正文，提取章条位置、审查维度、具体错误类型，并给出可在报告中逐字查到的依据。学生侧可见论文类别以及从 GT 提取的补充类别名称；请求中不传 GT 正文、GT 条目位置或答案数。报告中同一明细在总结与整改建议中的复述只提取一次。合并条目里明确列出的不同发生位置分别提取，仅待核实和撤回的候选排除。

类别优先使用论文附录 A 的 5 个维度、25 类错误。额外的业务缺陷可使用中文类别参与同一套指标。正式 GT 条目缺少位置、维度或类型时结果标为待修正。学生条目缺字段仍计入预测数，只有信息足够才能严格匹配。裁判对自由文本的解释会影响分数，原文引文可用于抽查。

## 分数与分母

对第 i 篇，G 是 GT 错误数，P 是学生报告的错误数，H 是严格命中数。相同的（章条位置，审查维度，错误类型）按多重集一对一匹配，每个三元组贡献两边出现次数的较小值。

| 指标 | 算法与含义 |
|---|---|
| 位置召回、维度召回 | 分别按位置、按（位置，维度）匹配，命中总数除以 GT 总数，帮助区分定位和分类损失 |
| Diagnosis Recall | ΣH / ΣG，衡量整套题中找回了多少已知问题 |
| Precision（补充指标） | ΣH / ΣP，衡量报告的问题里有多少严格命中 |
| DMTR_k | 命中至少 k 条的文档数除以全部 GT 文档数。输出 k=1…10，论文主表取 8、9、10 |
| CMCS | 每篇先取 r=H/G、FP=P−H，再算 r × exp(−(1−r)) × (1−0.15×FP/(FP+100))，最终按 G 加权平均 |

例如 G=10、P=12、H=8，召回 80%，精确率 66.7%，DMTR_8 命中、DMTR_9 与 DMTR_10 未命中，单篇 CMCS 约 0.6512。GT 少于 8 项的文档即使全对也达不到 DMTR_8。空 GT 文档仍计入 DMTR 分母，对 CMCS 权重为零。指标分母为零时输出 null。

总体以 GT 文档为母集。缺学生报告或归档执行失败按零预测计，额外学生文档单列。裁判或抽取出错时保留逐篇诊断并暂停发布总分，修正后可续跑。正文抽取与业务扩展类别属于本项目适配，跨数据集的原始分数需结合错误分布解读。[论文附录 A、B](<../../data/Benchmarking and Enhancing LLMs for Rule-Intensive Review of National Standard Documents.pdf>)

## 单题评测

`python -m projects.benchmark.predict` 从本地 Base 与 Adapter 生成单题预测和 GT token loss。在 config.json 的 l1.prediction_run_dir 填入完整预测目录后，运行 `python -m projects.benchmark`（无参数）生成单题报告。已有结构化 job 的教师一致性对照仍可用 `python -m projects.benchmark.documents`。这两种旧入口的指标口径见[单题评估方案](evaluation_plan.md)。
