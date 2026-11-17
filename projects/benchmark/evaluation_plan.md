# 标准审查模型三层 Benchmark 方案

**版本：** 2.0　**日期：** 2026-11-16

## 1. 目标与三种独立模式

评估 Base Qwen3.8-27B、LoRA 微调后的 zjsc-gb 与 DSV4F 在标准审查中的表现。Base 与 LoRA 在同一输入上的配对差异用于分析微调收益。三层有各自的输入、参照和报告，可分别运行；同名指标必须带层级后缀，不能跨层直接比较数值。

| 层级 | 评估单位 | 输入与参照 | 被评分对象 | 主要问题 |
|---|---|---|---|---|
| L1 单题模型层 | 一条 `test.jsonl` 审查题 | user 为输入；assistant 为**本项目约定的真实 GT** | Base、LoRA | 对已标注审查题的答案是否接近 GT？ |
| L2 整篇 Agent 层 | 一篇文档的完整审查报告 | 三个模型的 `reviewagent` 报告；冻结 DSV4F 报告作参照 | Base、LoRA | 对整篇文档，Base/LoRA 报告与 DSV4F 有多一致？ |
| L3 人工验证层 | 由人工确定 | 人工核验的完整错误与可接受修改 | 后续确定 | 模型是否真正找全、找对并修对？ |

L1 的 GT 就是 `test.jsonl` 的 assistant 答案，不再为本轮重新核验其来源。L2 **不要求完整人工错误 GT**。它把 DSV4F 报告作为固定参照，结果只解释为“相对 DSV4F 的一致性”，不能解释为整篇文档的真实准确率。DSV4F 与自身比较恒为满分，因此不作为 L2 的第三个被评分数值；报告展示其参照 finding 数、覆盖和运行信息。L3 暂不实施，也不阻塞 L1、L2。

原方案以 L0/L1/L2 表示证据完整程度、以“模型层/Agent 层/数据证据层”表示不同维度；本版统一使用上表的 L1/L2/L3，消除编号冲突。

## 2. 共同评估原则

1. **同一输入与同一运行协议。** Base/LoRA 在 L1 使用完全相同的 user 文本、chat template、生成参数和解析器；L2 的三个 `reviewagent` 运行应固定文档版本、解析、Skill、工具、输出 Schema 与汇总逻辑，仅更换审查模型。记录实际模型与失败状态，不静默补齐输出。
2. **一对一匹配。** 一个预测 finding 最多匹配一个参照 finding，反之亦然。重复报告计入预测总数 (p_i)，不能增加命中数。
3. **语义等价。** 问题描述和建议允许换措辞；同一错误须指向同一具体问题。修复只要求修改效果相同，不要求复现参考句子。
4. **诊断与纠错分开。** 分类正确但修改失败，计诊断命中、不计修复命中；分类错误但找对问题并修对，可计修复命中、不计严格诊断命中。
5. **失败单列。** 生成超长、无效 JSON、裁判失败和输入缺失均计入覆盖率与状态分布。主分数只在有效裁判样本上计算，并同时报告覆盖率与 Base/LoRA 共同有效的配对样本数。
6. **冻结版本。** L1 保存 test 文件哈希、模型与 adapter 路径、生成参数和裁判版本；L2 保存三个模型的同名报告清单及文件哈希、裁判版本和公式参数。改变输入或裁判规则应产生新版本，避免续跑混写。

## 3. 记号与共同公式

对于评估单位 (i)，令 (G_i) 为参照 finding 集合、(P_i) 为被测 finding 集合，(g_i=|G_i|)、(p_i=|P_i|)。

- (M_i)：一对一配对且指向同一具体问题的数量；
- (D_i)：在 (M_i) 中满足本层严格诊断条件的数量；
- (A_i)：在 (M_i) 中修改效果与参照一致的数量。

L1 的严格诊断条件是**同一具体问题 + 同一错误类型**。若题目中有可靠位置，也要求位置一致；由于输入是单 Skill 问题，审查维度由该题固定，不把它当作模型另行预测正确的证据。L2 的严格诊断条件是**同一位置与具体问题 + 同一审查维度 + 同一错误类型**。L2 需要在统一报告中明确 `section`、`dimension`、`error_type`；匹配遵循问题身份优先、分类其次的次序。

### 3.1 诊断与纠错

对有效裁判集合求和，使用 Micro 口径：

$$
DP=\frac{\sum_i D_i}{\sum_i p_i},\qquad
DR=\frac{\sum_i D_i}{\sum_i g_i},\qquad
DF1=\frac{2DP\,DR}{DP+DR}.
$$

$$
CP=\frac{\sum_i A_i}{\sum_i p_i},\qquad
CC=\frac{\sum_i A_i}{\sum_i g_i},\qquad
CF1=\frac{2CP\,CC}{CP+CC},\qquad
CAR=\frac{\sum_i A_i}{\sum_i M_i}.
$$

这里的 (A_i) 只表示“修改效果与本层参照一致”。因此 `CP_L2_DSV4F_ref` 和 `CC_L2_DSV4F_ref` 不代表经过人工确认的规范正确率。分母为 0 时指标为 N/A，不能擅自填 0。

### 3.2 CMCS：保留论文公式与参数

仅对 (g_i>0) 的评估单位定义：

$$
r_i=\frac{D_i}{g_i},\qquad m_i=1-r_i,\qquad FP_i^{diag}=\max(p_i-D_i,0).
$$

$$
Penalty_i^{diag}=1-\alpha\frac{FP_i^{diag}}{FP_i^{diag}+\beta},\qquad
MCS_i=r_i\exp(-\lambda m_i).
$$

$$
CMCS=\frac{\sum_i g_i\,MCS_i\,Penalty_i^{diag}}{\sum_i g_i},
\qquad \lambda=1.0,\quad\alpha=0.15,\quad\beta=100.0.
$$

L1 报告为 **`CMCS_L1_GT`**，按“题”代入公式，属于论文公式的单题单位适配。L2 报告为 **`CMCS_L2_DSV4F_ref`**，按“整篇文档”代入同一公式，但 (G_i) 来自 DSV4F，故是文档级**参照一致性**，不是以人工 Gold 计算的论文真实诊断分数。两者均不衡量修改建议，须同时报告 CP、CC、CAR。参数固定，不根据 Test 分数事后调参。

### 3.3 空参照与覆盖

当 (g_i=0) 时，该单位不进入 CMCS 分母。另报：

$$
NegativeReferenceAlarmRate=
\frac{\#\{i:g_i=0,\ p_i>0\}}{\#\{i:g_i=0\}}.
$$

L1 这是“空 GT 题报告率”；L2 是“DSV4F 未报告问题的文档上，其他模型有报告的比例”。L2 的此值不是经人工确认的 Document False Alarm Rate。L1/L2 均报告裁判覆盖率 (N_{judged}/N_{total})、失败原因、正负单位数及所有公式的分子分母。建议后续以文档或来源 `job_id` 为簇，对 Base−LoRA 差值做配对 Bootstrap 置信区间；没有实现区间时不宣称统计显著性。

## 4. L1：单题模型评估

`python -m projects.train.evaluate` 读取训练侧配置的 `clean_dir/test.jsonl`，对全部样本生成 Base 和 LoRA 输出，并计算 GT assistant token 的 teacher-forced loss。它按北京时间建立新的 `pred_YYMMDDHHMM` 输出目录，生成记录逐条落盘；所有 loss 完成后将 manifest 标为 `complete`。GPU 由 `projects/train/config.json` 的 `eval_gpu_ids` 指定。

`python -m projects.benchmark` 读取 `projects/benchmark/config.json` 中**手动指定**的 `l1.prediction_run_dir`，不自动选最近运行，也不加载 GPU。按 `sample_id` 将预测与当次 manifest 记录的 test 对齐；DSV4F API 对非平凡答案做一对一语义配对。报告 loss、整条一致性、DP/DR/DF1、CP/CC/CF1/CAR、`CMCS_L1_GT`、空 GT 题报告率及 Base/LoRA 配对改进与退化。loss 衡量模型对 GT token 的倾向，不是自由回答的准确率。

8k/16k 输入长度仅是同一测试集内的分层诊断，不产生不同测试集。该层没有完整文档级 (G_i)，不得把 `CMCS_L1_GT` 称为整篇文档论文指标。

## 5. L2：整篇 Review Agent 报告参照评估

benchmark **不启动 `reviewagent`**。调用方先让 Base、LoRA、DSV4F 各自产出整篇审查报告，并把同一文档放在三个目录中。目录名在 `l2.folders` 配置，默认结构为：

```text
/某绝对路径/
  base_review/       标准A.json  标准B.json
  lora_review/       标准A.json  标准B.json
  dsv4f_review/      标准A.json  标准B.json
```

每个文件名必须在三个目录各出现一次。`python -m projects.benchmark.l2` **首先**统计文件名并集和三个目录各自数量；任一目录缺文件即停止并显示缺失文件名。当前输入适配器要求每份报告是 UTF-8 JSON 对象：

```json
{
  "findings": [
    {
      "section": "4.2.1",
      "dimension": "术语定义",
      "error_type": "术语使用不一致",
      "problem_description": "指出同一处具体问题",
      "suggested_correction": "建议修改及其效果"
    }
  ]
}
```

允许额外字段；上述五个 finding 字段必须是字符串。原报告未提供的信息填空字符串，并在 `missing_fields` 中标记；缺少位置或问题描述时不计位置问题命中，缺少维度、错误类型或建议时不计对应的维度、类型或修改效果命中。该边界集中在 `report_adapter.py`，以后 `reviewagent` 的导出格式变化只改适配层。空结果使用 `"findings": []`。应在每个模型输出中去除同一问题的重复汇总；保留的重复 finding 会作为额外预测进入 (p_i)。

L2 把每篇 DSV4F 报告冻结为参照 (G_i)，对 Base、LoRA 报告分别配对并计算文档级 `CMCS_L2_DSV4F_ref` 等指标。DSV4F 不对自身评分。输出 `evaluate_base.jsonl`、`evaluate_lora.jsonl`、`report.json`、`report.md`，包含每篇的匹配列表、未匹配项、失败原因、公式分子分母和汇总。裁判仅比较报告中的 finding，不再读取原 PDF；因此“同一位置”是报告间的相对判断。要进一步验证原文、规则或遗漏，交给 L3。

当前自动裁判仍使用 DSV4F API。由于 L2 参照也是 DSV4F，裁判并非独立于参照；L2 结果应标明这一点，并留存裁判原始响应供抽检。后续可在配置中换用独立裁判或由 L3 复核有分歧样本，不能把当前自动裁判结论当作独立人工确认。

## 6. L3：人工验证，暂不实施

人工层需要确定完整文档错误集合、可接受修改约束、漏报和误报。届时可把人工 Gold 作为 (G_i)，计算真实文档级 CMCS、DMTR、CP、CC、CAR、无错误文档误报率，以及按文档聚类的置信区间。若需要纠错副作用评价，再增加语义保持、规则符合和新增缺陷的人工或规则核验。L1/L2 的既有预测可以用于选择人工抽样文档，但不得用 L2 的 DSV4F 参照分数冒充 L3 结论。

## 7. 配置、运行和结果边界

`projects/train/config.json` 只管理训练与 `train.evaluate` 的本地模型、adapter、GPU、上下文和预测目录。`projects/benchmark/config.json` 集中管理 L1 预测目录、L2 三报告目录与输出目录、裁判 API 及固定 CMCS 参数；API 密钥放 `projects/benchmark/.env`。benchmark 不读取训练配置，也不需要 GPU。

```bash
# L1：先完成模型预测；手动填 l1.prediction_run_dir 后评分
python -m projects.train.evaluate
python -m projects.benchmark

# L2：先由外部生成三个 *_review 目录；手动填 l2.input_root 后评分
python -m projects.benchmark.l2
```

L1 与 L2 的报告必须明确显示**评估单位、参照来源、裁判覆盖率、有效样本数和指标后缀**。两层的分数可以分别用于判断 SFT 是否更接近各自参照，但不能把两层数值合并成一个“总体准确率”。
