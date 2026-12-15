# 能力评测

## 主指标与离线重算

每道题或每篇文档内做一对一语义匹配。G 为参考问题数，N 为交付的问题数（含独立重复条目），M 为命中同一处具体缺陷的数量，A 为这些命中中建议修改效果与参考一致的数量。类别单独评价。先跨样本累加四个数，再计算修复精确率 A/N、修复召回率 A/G 和用于选型的修复 F1 = 2A/(N+G)。定位召回率 M/G 与 CAR = A/M 用于分析损失。分母为零输出 null。未匹配预测需回到原文核验才能确定是否为额外真问题。

已有 Base/LoRA 的逐题裁判记录可在本地重算。结果写入运行目录的 `repair_scores.json`，含共同有效题总分、按 Skill 分数与样本数、排除题号及长度和状态分布。常规 L1 入口在 `report.json` 中输出相同的 `paired_repair`。

```powershell
python -m projects.benchmark.rescore data/runs/tests/pred_2611191203
```

## GB100 原书节选评测

题库位于 `data/inputs/gb100/`。从《怎样写好国家标准——标准编写差错案例解析100例》的主案例选取错误示例，按原书题号关联题面和参考答案。模型看不到书中的案例标题、正例、原因分析、匹配理由或答案数。正文和附表中的省略允许保留；只取例中一部分时，GT 对应该节选。1-11 同时给出书中紧随误例的版本背景，1-32 同时给出该例所引英文原句。

- [questions.jsonl](../../data/inputs/gb100/questions.jsonl) 中每一行的 `material` 都是字符串。文字转写合并印刷换行，表格按行列展开，公式用 Unicode 或上下标记号线性转写。裁片只供回查。
- [gold.jsonl](../../data/inputs/gb100/gold.jsonl) 通过 `case_id` 绑定题面。`skills` 是该题指定的 Skill 编号列表，`mapping_reason` 记录理由；`covered_finding_indices` 标出仅覆盖部分得分点的情况。`source_regions` 指向原书位置，原裁片路径存于 `source_excerpt`。`requires_context` 与 `requires_visual` 分别标识缺少文外对照、必须看原页的题目。混合题中仅由原图支持或缺少上下文的条目可记录到 `excluded_text_findings`，不参与评分。

| 原书题号 | GT 的 skills | 模型收到的内容 |
|---|---|---|
| GB100-1-01 | 03 | 一次只给材料；另一次给相同材料与标准名称规则 |
| GB100-1-15 | 05、09 | 一次只给材料；另一次同时给规范性引用文件规则和引用与提示规则 |
| GB100-7-02 | 空列表 | 只给材料；本题考查金额与单位的一致性 |
| GB100-7-05 | 12 | 保留斜线表头的业务归属，因缺少视觉证据跳过作答 |

从仓库根目录查看全部 100 题的绑定和原因：

```powershell
python -m projects.benchmark gb100 skills
```

100 题中，10 题依赖文外对照，9 题依赖视觉证据。81 道可评题有 87 个文字得分点，全部运行“只给材料”。其中 47 题的 Skill 覆盖全部得分点，1 题部分覆盖，这 48 题各增加一次“给指定 Skill”，每个模型共 129 次作答。两组均用相同文字、温度和输出预算。评分裁判接收文字题面和两份答案。GB100 不需要视觉模型。

```powershell
python -m projects.benchmark gb100 check
python -m projects.benchmark gb100 answer --profile qwen --out data/runs/gb100/qwen-text
python -m projects.benchmark gb100 score --out data/runs/gb100/qwen-text
```

作答配置来自 `projects/eval_runner/config.json` 的 profile 和同目录的 `.env`，裁判使用 benchmark 的 `config.json` 和 `.env`。使用 `lora` 前先填写其模型名和地址。每条作答的 `skills` 记录该请求实际附加的规则编号。新版题库使用独立运行目录。

作答按条保存到 `answers.json`。评分用语义裁判按题内 GT 一对一匹配，缺答、截断和无效输出计零。运行目录中 `report.json` 的 `material_all` 汇总本次可评材料题。`paired` 比较完全覆盖的相同题目，`partial` 单列部分覆盖题，`excluded` 记录排除原因。诊断召回率为正确诊断的 GT 条数除以 GT 条数，纠正召回率进一步要求修法等效。整题纠正率按所有 GT 均已纠正的题数除以题数。缺答、无效和截断题保留 GT，计零命中，N 只计可解析 findings 数组中的条目。paired_completed 另报双方成功交付的相同题目。by_skill 按题的全部绑定标签切片，多标签题会出现在多个切片。逐题变化在 `paired_delta_by_case`。旧改编题库的运行结果与本版分开保存。项目另有用同书生成 `official.jsonl` 的数据路径，解读泛化成绩需核对实际训练来源。

## 用同名正文给整篇审查评分

从仓库根目录运行。批跑入口读取 TXT 清单并按 profile 调用 reviewagent。已有报告时直接执行第二条。

```bash
python -m projects.eval_runner.run_baseline --agent reviewagent --profile lora --stamp student-run
python -m projects.benchmark --gold data/document_gold --candidate data/runs/eval/lora/reviewagent/student-run
```

GT 路径是示例。GT 和学生各放一份 UTF-8 Markdown 或 TXT，例如 GT 的 `doc-01.md` 对应学生的 `<model_id>/doc-01.md`。按去掉扩展名的完整文件名配对，也可直接传入两个同名文件。请指定单次运行目录或单个模型目录。`_work` 是中间产物，会跳过。只有正文就能评分。同目录的 `*.job.json` 如存在，仅用于识别执行失败。

裁判使用本目录 `.env` 中的 `JUDGE_API_KEY`、`JUDGE_API_BASE` 和 `JUDGE_MODEL`。同名环境变量优先；地址或模型留空时使用 [config.json](config.json) 的 `judge` 默认值。结果默认写入学生目录的 `benchmark_scores.json`，也可用 `--out` 指定独立 JSON。逐篇保存原文引文、诊断三元组、匹配的两侧数组下标（从 0 起算）、分子分母及状态。使用相同输出路径重跑，可复用同一裁判配置下内容未变的抽取结果。

## 从正文到诊断

论文附录 B 使用结构化诊断清单。本项目在计数前增加语义抽取。裁判分别读取 GT 和学生正文，提取章条位置、审查维度、具体错误类型，并给出可在报告中逐字查到的依据。学生侧可见论文类别以及从 GT 提取的补充类别名称；请求中不传 GT 正文、GT 条目位置或答案数。报告中同一明细在总结与整改建议中的复述只提取一次。合并条目里明确列出的不同发生位置分别提取，仅待核实和撤回的候选排除。

类别优先使用论文附录 A 的 5 个维度、25 类错误。额外的业务缺陷可使用中文类别参与同一套指标。整篇评分从项目级问题引文和修法引文作语义配对。参考缺少改法仍计入 G，缺失条目的下标可供补标。学生条目缺字段仍计入预测数，只有信息足够才能严格匹配。裁判对自由文本的解释会影响分数，原文引文可用于抽查。

每篇 repair 保存具体缺陷匹配、未定位参考、已定位未修复、未匹配预测以及明确标为关键但遗漏的参考下标。每篇可通过 gold_extraction 和 candidate_extraction 按下标回查证据。

## 论文辅助指标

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
