# 三模型标准审查 Benchmark

本项目实现 [`projects/eval_compare/evaluation_plan.md`](../eval_compare/evaluation_plan.md) 的分层评估。使用现有 SFT test 做 L0 银标诊断；从中选 L1 人工 Gold 候选；从现有标准正文选 L2 整篇 Agent 候选。被测组固定为 `base`、`sft`、`dsv4f`。原式文档级 CMCS/DMTR 只在完整复查的 L2 Gold 上解释为论文指标；L1 结果明确标记为片段单位适配。

## 配置与输入

所有数据路径、抽样量、模型端点、Agent 参数和论文公式参数放在 [`config.json`](config.json)。密钥只放在运行环境或复制 [`.env.example`](.env.example) 为 `.env`，不写进配置或结果。先填入实际 Base、LoRA、DSV4F 端点及模型名。LoRA 服务应加载**已用 dev 选定**的 adapter；`resume_from_checkpoint` 不表示最佳评测 adapter。

运行机需要 Python 3.10+，以及现有 Review Agent 所需依赖；L0 HTTP 请求与评分只使用标准库。运行前应确认 `train.jsonl` 与实际训练文件一致：当前本地 train 可解析 11,428 条，旧 `train_v4/freeze.json` 记载 11,429 条且哈希不同。`prepare` 会冻结当前文件哈希，但不会替训练机解决数据差异。配置、数据或 Agent Skill 变化后，改 `version` 重建一轮；程序拒绝在旧版本输出目录混入新配置。

## 固定流程

以下命令均在仓库根目录执行，只有 `run` 请求模型：

```powershell
python -m projects.benchmark prepare
python -m projects.benchmark run
python -m projects.benchmark export
python -m projects.benchmark score
```

`prepare` 生成 `data/runs/benchmark/<version>/manifest.json`，保存四个数据源的 SHA-256、L0 的 3,239 个样本、L1 的固定抽样 ID、L2 的候选和排除原因。同时生成：

- `annotations/l1_gold.jsonl`：由历史参考 finding 预填的**候选**，不是已确认 Gold。
- `annotations/l2_gold.jsonl`：整篇文档的空 Gold 模板。
- `annotations/l2_approval.jsonl`：整篇候选的泄漏审计与批准表，默认全部 `approved=false, leakage_review=pending`。

人工先核对 L2 候选与实际 train/dev 的文档、系列及相似内容；确认通过的行改为 `approved=true, leakage_review="clear"`。未批准的文档不会运行整篇 Agent。L1 可直接使用预选 150 条；分歧补样应另建 benchmark 版本并单列统计。

`run` 依次在三模型上跑 L0 的原始 user 消息，再跑已批准的 L2 文档。每个预测单独写 JSON，成功结果自动跳过，失败结果下次重试。L2 的 Review Agent 源码与 Skill 快照保存在本轮输出目录，工作目录按模型和文档隔离。输出保存请求状态、原始正文、解析结构、错误、用量及整篇报告。模型运行可能产生 API 费用；本项目不自动调用 LLM Judge。

`export` 生成 `annotations/prediction_review.jsonl`，随机打乱模型顺序，用 `blind_id` 隐藏模型名。`annotations/blind_key.json` 保存映射，**不要交给标注员**。核验表只导出已经成功生成的预测；请先完成本轮推理再导出，已有核验表不会被覆盖。

标注完成后运行 `score`。它输出 `scores/l0_silver.json`、`l1_gold.json`、`l2_gold.json`、`runtime.json`、`report.md`。只有 Gold 标记 `complete=true` 且三个模型的预测都标记 `reviewed=true` 的同一单元才进入主对比；其余在 `pending` 中列数，空白标注不会被算成漏报。单价留空时成本为 N/A；L2 总 token 估价不含 VL 和工具调用费用。

## 人工标注约定

Gold 行只有在**整个评估单元**逐项检查后才设 `complete=true`。L1 单元是指定 Skill 的片段；L2 单元是整篇文档。保留成立的问题并设 `status="confirmed"`，删除不成立的候选，补充模型和历史答案都漏掉的问题。每个 Gold 填 `gold_id`、准确 `section_number`、统一 `dimension`、细粒度 `error_type`，并核对原文与规则；重点正例补 `correction_specification` 的三类约束。确认无错误时 `gold=[]` 且 `complete=true`。`clause_count`、`no_error_units` 可选；缺失时 FFK、UER 输出 N/A。

预测核验表每组设 `reviewed=true`，逐条填写：

| 字段 | 值与含义 |
|---|---|
| `validity` | `valid`、`invalid`、`uncertain`；判定问题本身是否成立 |
| `section_number, dimension, error_type` | 按冻结的统一分类修正；有效预测必须填写 |
| `match_gold_id` | 有效预测对应的已确认 Gold；重复预测可指同一 Gold，评分只一对一命中一次 |
| `repair_verdict` | 对匹配 Gold 的主修改建议填 `PASS`、`FAIL`、`UNCERTAIN`；缺少修改建议填 `FAIL` |
| `edited_unit` | 可选，无错误单元中被建议修改的条款 ID；用于 UER |
| `evidence_note` | 人工依据或争议说明 |

无错误单元若出现经人工确认的 `valid` 预测，应先修正 Gold，而不是将有效发现记成误报。模型身份由盲码映射恢复。`score` 核对预测内容哈希和 Gold/预测 ID，避免拿旧核验表评分新输出。

## 指标解释与边界

- **L0：** 协议、字段、引文回溯、空结果与参考状态一致率，以及归一化后“原文摘录＋规则依据”的精确重合率；参考答案是银标，精确重合也不等于语义等价或专家 Precision/Recall。
- **L1：** 人工完整核验片段上的 LR/SR/DP/DR、片段适配 CMCS/DMTR、CP/CC/CAR、修复扩展 CMCS。不得与论文文档级分数直接对比。
- **L2：** 只有完整复查文档参与论文原式 CMCS/DMTR、Recall、纠错指标及确认无错误文档的 DFAR。其他文档可保存预测和报告，不进入这些指标。
- 原式 CMCS 固定 `lambda=1, alpha=0.15, beta=100`；`repair_*` 是本项目的扩展参数。分子分母、逐单元分数和 Base→SFT 的文档或系列聚类 Bootstrap 区间均保存于 JSON。只有 3–5 篇完整文档时，结果是探索性 pilot。

当前 Agent 源码内部的真实模型路由与用量由其自身实现决定；若服务端没有返回实际模型名，L2 `actual_model` 留空。正式报告前应以服务日志或 Agent trace 核对无 fallback。标准系列泄漏同样需要人工确认；现有 SFT 元数据没有覆盖所有 series，自动筛选不能替代该步骤。
