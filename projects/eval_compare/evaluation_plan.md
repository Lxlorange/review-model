# zjsc-gb 标准审查模型微调效果评估系统方案

**版本：** 1.1  
**日期：** 2026 年 11 月 12 日  
**评估对象：** Base Qwen3.8、SFT 模型 zjsc-gb  
**用途：** 模型微调效果评估、Agent 集成验证与上线决策

---

## 方案摘要

本方案用于评估：以 Qwen3.8 为基础模型进行监督微调（SFT）得到的 zjsc-gb，是否比未微调的 Base Qwen3.8 更擅长审查标准文档，能否发现真实问题，并给出符合适用规范、保留原技术含义且不引入新问题的修改建议。

评估分为三个层次：

1. **模型层：** 在固定输入、Prompt、Skill 和输出格式下，比较 Base Qwen3.8 与 zjsc-gb，隔离 SFT 本身带来的能力变化。
2. **Agent 层：** 将两种模型分别接入同一 Review Agent，在其他配置不变的情况下比较实际审查效果。
3. **系统参照层：** 将现有 DeepSeek API Review Agent 作为业务参照，比较最终报告质量、耗时和成本。该组用于产品选型，不用于单独证明 SFT 的因果收益。

Benchmark 由三部分组成：

- **受控错误集：** 从已确认文本出发，注入已知错误，记录注入操作和纠错约束。
- **真实业务案例集：** 使用真实审查案例检验评估结果的外部有效性。
- **无错误负样本集：** 使用已确认无需修改的文本，测量误报和过度修改。

本方案最重要的评估原则是：**不要求模型逐字复现某个参考修改句子。** 每个 Gold 错误应保存一份 `Correction Specification`（纠错约束），描述修改必须满足、必须保留和不得引入的条件。不同措辞只要满足约束，就应判定为可接受。

---

## 1. 目标、业务背景与评估边界

### 1.1 业务背景

目前已有一套完整的标准文档 Review Agent。该 Agent 根据一系列 Skill 对标准文档进行审查，并汇总生成修正建议报告；当前系统使用 DeepSeek API。

现在通过对 Base Qwen3.8 进行 SFT，得到新的模型 zjsc-gb。zjsc-gb 也可以接入 Review Agent。

本次评估需要回答：

- SFT 是否提升模型本身发现标准问题的能力？
- SFT 是否提升问题分类的准确性？
- SFT 是否提升修改建议的规范符合性和语义保持能力？
- 将 zjsc-gb 接入 Review Agent 后，能否转化为实际业务收益？
- 与当前 DeepSeek API 方案相比，zjsc-gb 是否具备替换或分担任务的价值？

### 1.2 评估目标

| 目标 | 具体问题 | 主要证据 |
|---|---|---|
| 诊断能力 | 是否发现真实问题，是否定位准确、分类正确？ | Location Recall、Diagnosis Recall、Diagnosis Precision、CMCS |
| 纠错能力 | 修改建议是否满足规范、保留原意且没有引入新问题？ | Correction Precision、Corrected Coverage、CAR、R-CMCS |
| 安全性 | 是否凭空挑错、无依据修改或过度修改？ | DFAR、FFK、UER |
| Agent 集成效果 | 模型能力能否在完整 Agent 流程中转化为收益？ | Agent 层质量指标、任务成功率、重复率 |
| 运行表现 | 质量提升是否伴随明显延迟或成本变化？ | Latency、Token、Cost、稳定性 |

### 1.3 评估范围

本轮主要任务是：**对已有标准文档进行问题识别，并给出可执行的修改建议。**

本轮不把“从零生成完整标准”的能力作为主要评估对象。标准生成可以作为后续独立任务，建立专门的数据集和评价指标。

主要比较对象：

- `Base Qwen3.8`：未微调的基础模型。
- `zjsc-gb`：以 Base Qwen3.8 为基础，经 SFT 得到的模型。
- `DeepSeek Review Agent`：现有业务系统参照组。

---

## 2. 实验分组与公平性控制

### 2.1 推荐实验组

| 组别 | 配置 | 用途 | 能否归因于 SFT |
|---|---|---|---|
| M-Base | Base Qwen3.8，固定 Skill 和 Prompt | 模型层基线 | 是，与 M-SFT 配对比较 |
| M-SFT | zjsc-gb，其他配置与 M-Base 完全相同 | 测量 SFT 对单次审查能力的影响 | 是 |
| A-Base | Review Agent 中的审查模型使用 Base Qwen3.8 | Agent 层基线 | 是，与 A-SFT 配对比较 |
| A-SFT | 同一 Review Agent 中仅将审查模型替换为 zjsc-gb | 测量 SFT 在 Agent 流程中的实际收益 | 是 |
| A-DeepSeek | 当前 DeepSeek API Review Agent 配置 | 业务质量参照 | 否，模型家族和调用策略可能不同 |

如果 Agent 中存在多个模型角色，应明确本轮替换的是哪个角色。若只替换执行审查任务的模型，则主编排模型、汇总模型和其他角色均应固定。

### 2.2 必须固定的变量

M-Base 与 M-SFT、A-Base 与 A-SFT 的唯一核心差异应为被测模型。

| 控制项 | 控制要求 |
|---|---|
| 输入文档 | 同一文档、同一版本、同一解析结果 |
| Prompt | 完全相同，保存版本和哈希 |
| Skill | 完全相同，保存版本和哈希 |
| 输出 Schema | 字段、格式和约束完全相同 |
| 文档预处理 | 解析、分块、章节识别和文本归一化一致 |
| 工具 | 工具可用性、参数、调用权限和失败处理一致 |
| 生成参数 | temperature、top_p、max_tokens、stop 等一致 |
| 汇总逻辑 | 去重、报告模板、后处理规则一致 |
| 视觉/OCR | 如使用视觉模型或 OCR，模型、版本、触发条件和参数一致 |
| 模型路由 | 关闭未记录的自动 fallback；无法关闭时记录每次真实调用模型 |
| 运行顺序 | 对同一文档进行配对运行，随机化 A/B 顺序 |

如果某次调用发生模型 fallback、工具故障或输入解析失败，应记录异常。主分析中应按预先定义的规则处理，不得静默将异常运行当作正常模型输出。

### 2.3 模型层与 Agent 层的区别

**模型层实验**将单个 Skill 的内容直接交给模型，要求按固定 Schema 输出问题和修改建议。它回答：“SFT 是否改变了模型本身的单次审查能力？”

**Agent 层实验**让模型进入真实 Review Agent 流程，保留 Agent 的任务分解、工具调用、并行审查和报告汇总机制。它回答：“模型能力在实际系统中能否转化为业务收益？”

建议先完成模型层实验，再开展 Agent 层实验。

---

## 3. 总体评估架构

评估系统应独立于 Review Agent 运行。

- **Review Agent：** 负责产生待测预测报告。
- **Evaluator：** 负责读取预测、标准化结果、匹配 Gold、检查纠错约束、计算指标并生成对比报告。

Evaluator 不应把待测模型自己给出的置信度当作正确性证明。

### 3.1 总体数据流

```text
Gold Benchmark
      |
      v
Base / SFT / DeepSeek 推理
      |
      v
Prediction Parser
      |
      v
One-to-one Matcher
      |
      +----------------------+
      |                      |
      v                      v
Diagnosis Validator    Correction Validator
      |                      |
      +----------+-----------+
                 |
                 v
            Metric Engine
                 |
                 v
       Paired Comparison Report
```

### 3.2 实验记录

每次评估至少保存：

- 模型名称、模型版本和 Checkpoint / Adapter 哈希；
- 推理参数；
- Prompt 版本和哈希；
- Skill 版本和哈希；
- 工具版本、启用状态和调用记录；
- 输入文档哈希；
- 实际调用模型及其角色；
- 原始输出、解析结果和异常信息；
- 运行时间戳、延迟和 Token 用量。

---

## 4. Benchmark 数据集设计

### 4.1 三类必备测试集

| 数据集 | 构成方式 | 主要用途 | 标注要求 |
|---|---|---|---|
| D1 受控错误集 | 从已确认文本出发，通过规则化操作或受约束改写注入错误 | 提供可追溯的错误位置和修复目标，适合自动评估 | 每个注入实例都需确认错误成立、位置准确、规则依据正确 |
| D2 真实业务案例集 | 来自历史审查记录、作者修订记录、已接受修改建议或审查闭环 | 检验受控测试结果能否迁移到真实文档 | 记录确认的问题和可接受纠错约束；争议项单独标记 |
| D3 无错误负样本集 | 已确认无需修改的章节、正常表达，以及容易被误判的困难负样本 | 测量误报、无依据修改和过度纠错 | 必须确认样本在适用规则下确实无需修改 |

注意：已发布的标准文档不自动等于零错误文档。负样本必须经过确认。

### 4.2 受控错误集构建方法

1. **选择来源文档。** 优先选择已完成审查、技术含义和版本清楚的标准文档，记录来源、版本、行业和主题。
2. **建立错误分类。** 从审查任务和规则中提取可独立标注的 `Error Type`。Skill 是执行审查的能力模块，Error Type 是可被计数和评价的具体缺陷，两者不要混为一层。
3. **设计注入算子。** 明确每类错误的触发条件、修改位置、注入前后差异、适用规则和预期影响。编号、格式、引用等可计算错误优先使用程序注入；语义错误可以受约束改写，但不能把 LLM 生成的注入结果直接当作真值。
4. **生成 Correction Specification。** 记录恢复时必须满足的规则、必须保留的技术含义和禁止引入的变化。
5. **质量检查。** 程序检查 diff、位置和结构约束；语义注入应抽样或双人复核。错误不成立、改动超出目标、规则依据不确定的样本应删除或标记争议。

### 4.3 Pilot 数据规模建议

第一轮建议先做可落地的 Pilot，而不是一次性构建大规模数据集。

| 数据类型 | 建议起步规模 | 说明 |
|---|---:|---|
| 受控错误实例 | 每个审查维度先准备 10–20 个 | 用于第一轮发现问题；稀有错误类型需继续补样本 |
| 无错误负样本 | 至少 30–50 份文档，或足量独立章节 | 同时包含普通正确段落和困难负样本 |
| 真实业务案例 | 先整理 30–50 条经业务确认的真实问题 | 数量不足时作为外部有效性分析 |
| 重复运行 | 随机抽取 10%–20% 文档，每个模型重复 3 次 | 评估推理波动和 Agent 非确定性 |

上述规模是工程起步建议，不代表统计功效已经充分。正式结论应报告样本量、各维度支持样本数和置信区间。

### 4.4 数据划分与防泄漏

- 按完整文档、标准编号、同源项目和版本家族划分 Train / Dev / Test。
- 同一文档的原始版、注入版、修订版不得跨集合。
- Test 集在 Prompt、阈值和评估器定稿前保持盲测。
- 不得将 Test 集中的 Gold 或修复答案加入 SFT 数据。
- Dev 集用于调整 Prompt、解析器和纠错裁判；Test 集只用于最终报告。
- 按审查维度和 Error Type 检查覆盖率；无样本或样本极少的类型不出具确定性结论。

---

## 5. Gold 标注与多解纠错判定

### 5.1 每个 Gold 错误的最小记录

| 字段 | 含义 |
|---|---|
| doc_id / source_family / version | 文档唯一标识、同源家族和版本 |
| gold_error_id | 错误实例唯一 ID |
| skill_id / error_type / severity | 所属审查维度、细粒度错误类型、严重程度 |
| location | 章节号、段落 ID、字符 Span、原文摘录 |
| rule_reference | 适用规则的编号、条款号、版本和原文证据 |
| error_description | 问题是什么、为什么违反规则 |
| correction_specification | 必须满足、必须保留、不得引入的约束 |
| reference_corrections | 可选的一种或多种示例修改，不作为唯一字符串答案 |
| validation_source | 程序验证、权威规则、业务确认、历史接受记录或 LLM 辅助判定 |
| confidence | 标注可信等级 |

### 5.2 Correction Specification：用约束描述可接受答案集合

对每个错误，不要只保存一条“标准答案句子”，而应定义一个可接受修改集合：

\[
\mathcal{A}(x,r,C)=\{y\mid y\text{ 满足规则 }r\text{，且满足纠错约束 }C\}
\]

其中：

- \(x\)：原始错误文本；
- \(r\)：适用规则；
- \(C\)：语义和业务约束；
- \(y\)：模型提出的修改。

只要 \(y\in\mathcal{A}(x,r,C)\)，就判为正确；不要求 \(y\) 与某条参考修改逐字相同。

建议将约束拆成三组：

| 约束组 | 含义 | 示例 |
|---|---|---|
| `must_satisfy` | 修改后必须满足的规范条件 | 规范性用语达到条款要求的义务强度；引用列表完整 |
| `must_preserve` | 修改必须保留的技术语义 | 适用对象、触发条件、数值含义、责任主体和范围不变 |
| `must_not` | 禁止引入的变化 | 不得扩大适用范围；不得新增原文未要求的性能指标 |

同时保存用于判断约束的 `evidence`，例如适用条款、术语定义、上下文段落或技术资料。

### 5.3 A、B 两个不同措辞都正确时如何判定

假设模型提出方案 A，另一个模型提出方案 B。两者文字不同，但都满足所有硬性规范条件、保留必要技术含义且没有引入禁止变化，则 A、B 都判为 `PASS`。

评估对象是“是否满足纠错契约”，不是“是否复现某个参考句子”。

如果某项语义约束无法可靠判断，应标为 `UNCERTAIN`，而不是强行判正确或错误。

### 5.4 纠错结果三态判定

| 结果 | 判定条件 | 指标处理 |
|---|---|---|
| PASS | 所有硬性 `must_satisfy` / `must_preserve` 均通过，且没有触发 `must_not` | 计入可接受修改 |
| FAIL | 有明确证据表明违反规范、改变技术含义、未解决原问题或引入新问题 | 计入不合格修改 |
| UNCERTAIN | 规则证据不足、约束本身有歧义、专业事实无法确认 | 单独统计，不冒充正确或错误 |

主指标的保守口径只将 PASS 计入可接受修改；同时报告不确定率。可以另给出上界（将 UNCERTAIN 视为可能通过）表示结论区间，但不能把上界当成模型已证明正确。

---

## 6. 预测与 Gold 匹配规则

### 6.1 统一预测格式

将 Review Agent 输出报告解析为统一 JSON。每条预测至少包含：

```json
{
  "pred_id": "P001",
  "skill_id": "S01",
  "error_type": "terminology_inconsistency",
  "section": "4.2.1",
  "quote": "原文摘录",
  "problem_description": "问题描述",
  "rule_evidence": "规则依据",
  "suggested_correction": "修改建议",
  "confidence": 0.92
}
```

如果报告缺少某个字段，记录为缺失，不应静默补造。

### 6.2 一对一匹配，防止重复计数

对每份文档，预测集合 \(P_i\) 与 Gold 集合 \(G_i\) 建立一对一匹配：

- 一个预测最多匹配一个 Gold；
- 一个 Gold 最多被一个预测命中；
- 优先按问题身份和位置匹配，再判断 Skill / Error Type；
- 同一个问题被多个子代理重复报告时，只能记一次命中，其余重复预测计入冗余预测。

### 6.3 分层匹配标准

| 层级 | 命中条件 | 指标用途 |
|---|---|---|
| Location Match | 指向同一问题所在章节或目标范围 | 判断是否找对地方 |
| Skill / Dimension Match | Location 命中，且审查维度符合 Gold 映射 | 判断是否归到正确审查任务 |
| Diagnosis Match | Location、Skill 和 Error Type 均正确 | 严格诊断指标 |
| Repair Match | 预测对应同一个 Gold 问题，且修改建议通过纠错契约 | 业务纠错成功 |

当预测与 Gold 的文本范围不完全一致时，可用区间 IoU 辅助定位：

\[
IoU=\frac{|Span_{pred}\cap Span_{gold}|}
{|Span_{pred}\cup Span_{gold}|}
\]

建议先以“同一章节 + 原文摘录归一化匹配”作为基础。对具有字符偏移的文本，可设置 IoU 阈值（例如 0.5）作为初始规则，再通过人工检查校准。该阈值是工程初值，不是通用标准。跨章节、引用链或术语关联类问题，应允许 Gold 标注多个相关位置。

### 6.4 诊断匹配和修改匹配分开

预测可能发现了真实问题，但错误分类；也可能问题分类正确，却给出了错误修改。因此需要同时保留两个关系：

- **Diagnosis Match：** 严格要求位置、Skill 和 Error Type 匹配，用于诊断能力指标。
- **Repair Match：** 判断修改建议是否针对同一个真实 Gold 问题并满足纠错契约；不要求 Error Type 标签也完全正确。

这样不会把“修对了但分类标签错了”误计为正确诊断，也不会抹掉其实际修复价值。

---

## 7. 指标体系与公式

指标分为四组：诊断质量、修改质量、负样本安全性、系统运行质量。主报告必须分组呈现，避免用单一综合分数掩盖“找到了但改错了”或“改得谨慎但漏掉很多问题”的情况。

### 7.1 记号定义

| 记号 | 定义 |
|---|---|
| \(N\) | 参与统计的文档数 |
| \(G_i\) | 文档 \(i\) 的 Gold 错误集合；\(g_i=|G_i|\) |
| \(P_i\) | 文档 \(i\) 的模型预测问题/修改建议集合；\(p_i=|P_i|\) |
| \(L_i\) | 位置正确的预测数 |
| \(S_i\) | 位置和 Skill / Dimension 均正确的预测数 |
| \(D_i\) | 位置、Skill 和 Error Type 均正确的预测数，即严格诊断 TP |
| \(M_i\) | 与真实 Gold 问题身份匹配的预测数，用于判断修改 |
| \(A_i\) | 通过 Correction Specification 的修改数，\(0\le A_i\le M_i\) |
| \(R_i\) / \(U_i\) | 分别为 FAIL 和 UNCERTAIN 修改数 |
| \(w_j\) | Gold 错误 \(j\) 的业务严重程度权重，需在测试前固定 |

在所有已匹配修改均完成三态判定时：

\[
M_i=A_i+R_i+U_i
\]

### 7.2 诊断能力指标

严格诊断命中要求 location、Skill / Dimension、Error Type 同时正确。

**Location Recall：**

\[
LR=\frac{\sum_i L_i}{\sum_i g_i}
\]

**Skill Recall：**

\[
SR=\frac{\sum_i S_i}{\sum_i g_i}
\]

**Diagnosis Recall：**

\[
DR=\frac{\sum_i D_i}{\sum_i g_i}
\]

**Diagnosis Precision：**

\[
DP=\frac{\sum_i D_i}{\sum_i p_i}
\]

**Diagnosis F1：**

\[
DF1=\frac{2\times DP\times DR}{DP+DR}
\]

当分母为 0 时，该项记为 N/A，不填 0。DP 的分母包含所有模型输出的问题项，包括错报和重复项。建议同时报告 Micro（汇总 TP / 汇总分母）与 Macro（先按 Skill 或文档算分再平均）结果。

### 7.3 文档级覆盖率：DMTR 与 DCR@τ

论文使用 DMTR\(_k\)，衡量至少正确诊断 \(k\) 个 Gold 错误的文档比例。

\[
DMTR_k=\frac{1}{N_+}\sum_i I(D_i\ge k)
\]

其中 \(N_+\) 为含 Gold 错误的文档数，\(I(\cdot)\) 为指示函数。

当不同文档的 Gold 错误数量差异较大时，增加归一化完成率：

\[
DCR@\tau=\frac{1}{N_+}\sum_i I\left(\frac{D_i}{g_i}\ge\tau\right)
\]

建议报告 \(\tau=0.5、0.8、1.0\)，分别表示至少完成一半、80% 和全部严格诊断。对 \(g_i=0\) 的无错误文档，不计算 DCR，转入负样本指标。

### 7.4 论文原始 CMCS（诊断版）

GB/T-Bench 的 CMCS 将每份文档的诊断覆盖率、漏检惩罚和冗余预测惩罚结合，再按 Gold 错误数加权。它评价“错误有没有被准确诊断”，不评价修改文本本身是否正确。

单文档 Recall：

\[
r_i=\frac{D_i}{g_i}
\]

单文档 Miss Rate：

\[
m_i=\frac{g_i-D_i}{g_i}=1-r_i
\]

冗余预测代理量：

\[
FP_i^{diag}=\max(p_i-D_i,0)
\]

噪声惩罚：

\[
Penalty_i^{diag}
=1-\alpha\frac{FP_i^{diag}}{FP_i^{diag}+\beta}
\]

单文档 MCS：

\[
MCS_i=r_i\times \exp(-\lambda m_i)
\]

最终：

\[
CMCS=
\frac{\sum_i[g_i\times MCS_i\times Penalty_i^{diag}]}
{\sum_i g_i}
\]

论文实验设定：

\[
\lambda=1.0,\quad \alpha=0.15,\quad \beta=100.0
\]

其匹配键为 `(section_number, dimension, error_type)`，并通过多重集合匹配避免重复预测被重复计为正确。

**使用边界：** 原始 CMCS 是诊断指标，不是纠错指标。即使模型找到了问题，只要建议改错，原始 CMCS 仍可能把该问题视为“已诊断”。因此必须额外计算修复指标。

### 7.5 纠错质量指标（核心）

设：

- \(A_i\)：与真实问题匹配且通过纠错契约的修改数；
- \(p_i\)：模型输出的问题/修改建议总数；
- \(g_i\)：Gold 错误总数；
- \(M_i\)：与真实问题匹配的预测总数。

**Correction Precision（CP）：**

\[
CP=\frac{\sum_i A_i}{\sum_i p_i}
\]

模型提出的所有修改建议中，有多少条最终被验证为可接受。未命中 Gold 的错误建议、重复建议、针对真实问题但修改失败的建议均不会计入分子。

**Correction Recall / Corrected Coverage（CR / CC）：**

\[
CC=CR=\frac{\sum_i A_i}{\sum_i g_i}
\]

所有真实问题中，有多少最终被模型正确修复。这是最直观的整体纠错成功覆盖率。

**Correction F1：**

\[
CF1=\frac{2\times CP\times CC}{CP+CC}
\]

**Conditional Acceptance Rate（CAR）：**

\[
CAR=\frac{\sum_i A_i}{\sum_i M_i}
\]

在模型确实针对真实问题提出修改的前提下，修改建议有多少可接受。CAR 用于隔离“改法写得对不对”；CP 则同时惩罚错误报告、重复建议和坏修改。

**Repair Failure Rate（RFR）：**

\[
RFR=\frac{\sum_i R_i}{\sum_i A_i+\sum_i R_i}
\]

只在已能明确判为 PASS 或 FAIL 的修改中计算；UNCERTAIN 单独报告。

**Uncertain Rate：**

\[
UR=\frac{\sum_i U_i}{\sum_i M_i}
\]

若预测命中了真实问题但没有给出修改建议，按 FAIL 计入 \(R_i\)，不可因缺字段而跳过。

在一对一匹配和每个问题只有一条主要建议的前提下，CC 近似等于 Issue Recall × CAR；使用同一 Repair Match 集合时可精确分解。严格 Diagnosis Recall 与该分解可能不同，因为分类错误但修改本身正确的情况可以有 Repair Match、没有 Diagnosis Match。

### 7.6 Repair-aware CMCS（本方案提出的扩展指标）

为了沿用 CMCS 的“覆盖率 + 漏检惩罚 + 多余输出惩罚”思想，可以构造 Repair-CMCS。它是本方案对原论文指标的扩展，不是原论文定义。

修复覆盖率：

\[
r_i^R=\frac{A_i}{g_i}
\]

修复漏改率：

\[
m_i^R=1-r_i^R
\]

修复冗余代理量：

\[
FP_i^R=\max(p_i-A_i,0)
\]

修复噪声惩罚：

\[
Penalty_i^R=
1-\alpha_R\frac{FP_i^R}{FP_i^R+\beta_R}
\]

Repair-CMCS：

\[
R\text{-}CMCS=
\frac{
\sum_i[
g_i\times r_i^R\times
\exp(-\lambda_Rm_i^R)\times Penalty_i^R
]
}{
\sum_i g_i
}
\]

主分析中 \(A_i\) 只计 PASS；UNCERTAIN 不计入保守下界，同时报告将 UNCERTAIN 计入的上界。

建议将 R-CMCS 作为补充综合指标，主结论仍以 CP、CC、CF1、CAR 和误报率为准。

不建议机械照搬原论文 \(\alpha=0.15,\beta=100\)。原参数中的 \(\beta=100\) 对每份文档只有少量修改建议的业务场景可能产生很弱的误报惩罚。应根据业务风险在 Dev 集上预先设定 \(\alpha_R,\beta_R\)，锁定后再计算 Test，并进行参数敏感性分析。

若模型一次输出多个备选修改，应把一条主建议作为主评分对象，备选建议另行记录，防止多写方案虚增命中或误报。

### 7.7 无错误文档与过度修改指标

**Document False Alarm Rate（DFAR）：**

\[
DFAR=
\frac{\text{含至少 1 条不成立问题报告的无错误文档数}}
{\text{无错误文档总数}}
\]

**False Findings per 1,000 clauses（FFK）：**

\[
FFK=
1000\times
\frac{\text{无依据问题报告数}}
{\text{被评估条款总数}}
\]

**Unnecessary Edit Rate（UER）：**

\[
UER=
\frac{\text{无错误单元中被模型建议修改的单元数}}
{\text{无错误单元总数}}
\]

D3 负样本必须单独报告以上指标。正样本文档中未命中的问题已通过 Recall / CC 体现；负样本文档用于测量系统是否会凭空挑错。不要把 \(g_i=0\) 的文档放入 CMCS 分母。

### 7.8 修改副作用指标

**Meaning Preservation Rate（MPR）：**

\[
MPR=
\frac{\text{满足所有 must\_preserve 约束的修改数}}
{\text{已判定修改数}}
\]

**Rule Compliance Rate（RCR）：**

\[
RCR=
\frac{\text{满足所有硬性规范约束的修改数}}
{\text{已判定修改数}}
\]

**New Defect Rate（NDR）：**

\[
NDR=
\frac{\text{修改后新增且被验证的规则违例数}}
{\text{已修改文档数}}
\]

也可按每 1,000 条修改条款报告。

**Collateral Edit Rate（CER）：**

\[
CER=
\frac{\text{目标范围外且无必要依据的改动跨度数}}
{\text{全部改动跨度数}}
\]

对于只输出“问题 + 修改建议”而不生成整份修订文档的场景，NDR / CER 可以作为抽样或补充指标；对于生成完整修订稿的场景，建议列为必测项。

### 7.9 严重程度加权指标（可选）

**Weighted Corrected Coverage（WCC）：**

\[
WCC=
\frac{
\sum_j w_j\times I(\text{Gold}_j\text{ 被正确修复})
}{
\sum_j w_j
}
\]

其中 \(w_j\) 为事先定义的严重程度权重。权重必须由业务方在查看模型对比结果之前确定，不能为了让某个模型得分更好而事后调整。若严重程度标注不可靠，则只报告未加权指标。

### 7.10 系统运行指标（非纠错主指标）

| 指标 | 定义 |
|---|---|
| Task Success Rate | 成功完成并保存有效报告的任务数 / 提交任务数 |
| Skill Coverage | 实际执行并形成有效结果的审查维度数 / 本任务要求执行的审查维度数 |
| Duplicate Rate | 重复问题条数 / 全部预测问题条数 |
| Schema Validity | 符合统一预测 Schema 的条数 / 全部输出条数 |
| Latency | 单文档总耗时；同时报告 P50 / P90 |
| Token / Cost | 每份文档的输入 Token、输出 Token、工具调用数和 API 成本 |
| Human Review Time | 人工确认、排除误报、补充漏检所需时间 |

---

## 8. 对照实验与统计分析

### 8.1 实验一：模型层 SFT 效果

按审查维度逐项运行 Base Qwen3.8 和 zjsc-gb。

每个样本的输入文档、Skill 文本、System Prompt、User Prompt、输出 Schema、temperature、top_p、max_tokens 均相同。关闭工具和 Agent 汇总，或只允许两组使用完全相同的确定性工具。

输出：

- 逐维度 DP / DR / DF1；
- 逐维度 CP / CC / CF1 / CAR；
- DFAR / UER；
- 每类错误的 PASS / FAIL / UNCERTAIN 分布。

### 8.2 实验二：Agent 层 SFT 效果

使用同一 Review Agent，固定主编排模型、Skill 版本、工具、视觉/OCR 配置和所有运行参数。只把执行审查任务的模型从 Base Qwen3.8 切换为 zjsc-gb。

该实验回答：在真实 Agent 流程中，SFT 的能力增益是否仍然存在。

这是最贴近实际部署方式的核心实验。

### 8.3 实验三：当前生产系统参照

以当前 DeepSeek API Review Agent 运行同一组测试集，作为生产质量参照。该结果用于判断 zjsc-gb 是否达到或超过当前生产系统，并比较耗时和成本。

由于模型家族、知识、上下文或调用策略可能不同，DeepSeek 组与 Base / SFT 组的差值不能解释为 SFT 的独立贡献。

### 8.4 统计比较与置信区间

对同一测试文档分别运行 Base 和 SFT，采用配对比较。报告差值：

\[
\Delta_{metric}
=Metric(zjsc\text{-}gb)-Metric(Base\ Qwen3.8)
\]

建议以“文档”为重采样单位进行 Cluster Bootstrap（例如 1,000 次重采样），计算差值的 95% 置信区间。同一文档内的多个错误不是独立样本。

若对每条缺陷做二元 PASS / FAIL 配对比较，可补充 McNemar 检验。

温度为 0 仍不保证服务端绝对确定性，建议对随机抽取的 10%–20% 文档重复运行 3 次，报告均值和波动。

至少报告：

- 指标点估计；
- 95% CI；
- 样本量；
- 正样本文档数和负样本文档数；
- 每个审查维度的支持样本数；
- UNCERTAIN 比例。

置信区间跨越 0 时，应谨慎表述增益，不应只凭小幅点估计宣称显著提升。

---

## 9. 自动裁判与人工抽检机制

### 9.1 自动判定优先级

1. **确定性程序校验：** 编号格式、数字/单位、明确术语、引用清单、章节结构、原文摘录存在性等可计算约束，优先用代码判定。
2. **规则证据核验：** 验证模型或裁判引用的规则编号、条款文本和版本是否真实存在；证据不存在则不能判 PASS。
3. **语义约束判定：** 对保留技术含义、适用范围、义务强度等语义条件，可用独立 LLM Judge 辅助逐条判断，但必须提供原文、修改稿、Correction Specification 和权威规则证据。
4. **不确定处理：** Judge 证据不足、裁判冲突、规则存在解释空间时输出 UNCERTAIN，不得强迫二分类。

### 9.2 LLM-as-a-Judge 的可靠性控制

更大的模型可以帮助评估，但不能自然成为 Ground Truth。建议采用：

**可验证规则 + 独立裁判 + 小样本人工校准。**

具体措施：

- 裁判模型尽量与待测模型不同系列或不同 Checkpoint；
- 不向裁判模型暴露 Base / SFT 身份，随机化候选修改顺序；
- 要求裁判逐条引用 Correction Specification 的约束项和原始规则证据；
- 对引用的条款编号、条款原文和版本进行程序核验；
- 使用 PASS / FAIL / UNCERTAIN 三态输出；
- 建立一小批经业务人员确认的裁判校准集，测量 Judge 自身的 Precision、Recall 和混淆矩阵；
- 对模型分歧、高严重度样本和随机样本进行人工抽检。

如果完全没有专家或其他可信来源参与，真实语义纠错无法仅靠多个 LLM 相互评价得到确定性证明。真实集结果应标注为 LLM 辅助弱标注，不能与确定性受控集等同。

### 9.3 裁判输出 Schema

```json
{
  "verdict": "PASS",
  "constraint_results": [
    {
      "constraint_id": "must_satisfy_1",
      "status": "pass",
      "evidence": "对应规则条款及文本依据",
      "rationale": "满足该约束的理由"
    },
    {
      "constraint_id": "must_preserve_1",
      "status": "pass",
      "evidence": "原文与修改文本的语义对应",
      "rationale": "技术含义得到保留"
    }
  ],
  "violations": [],
  "uncertainty": []
}
```

总体判定规则：

- 全部硬性 `must_satisfy` / `must_preserve` 通过，且没有 `must_not` 违例：PASS。
- 任一硬约束明确失败：FAIL。
- 关键项不确定且无明确失败：UNCERTAIN。

---

## 10. 评估报告与上线决策

### 10.1 必须输出的对比表

**表 1：总体模型对比**

| 指标 | Base Qwen3.8 | zjsc-gb | 差值 Δ | 95% CI |
|---|---:|---:|---:|---|
| Diagnosis Precision | | | | |
| Diagnosis Recall | | | | |
| Diagnosis F1 | | | | |
| Diagnosis CMCS | | | | |
| Correction Precision | | | | |
| Corrected Coverage | | | | |
| Correction F1 | | | | |
| CAR | | | | |
| DFAR | | | | |
| UER | | | | |

**表 2：逐 Skill / 审查维度对比**

报告每个维度的样本量、Base / SFT 指标、差值和 95% CI。

**表 3：逐 Error Type 分析**

报告各错误类型样本数、命中率、PASS / FAIL / UNCERTAIN 分布。

**表 4：Agent 运行质量**

报告任务成功率、覆盖率、重复率、P50 / P90 耗时、Token、成本和异常率。

### 10.2 主指标组合

建议将以下指标作为主要结论依据：

- **Corrected Coverage（CC）：** 全部真实错误中有多少被正确修复。
- **Correction Precision（CP）：** 模型提出的修改中有多少真正可接受。
- **Diagnosis CMCS：** 沿用论文方法衡量诊断覆盖与多余报告。
- **DFAR + UER：** 衡量无错误文本上的误报和过度修改。
- **CAR：** 分析模型发现问题之后，修改方法本身的正确率。

不要只用一个综合分数宣称模型全面提升。

### 10.3 上线判断建议

可以预先设定业务门槛，例如：

1. zjsc-gb 的 CC 不低于 Base，且主要业务维度没有明显退化；
2. CP 达到业务可接受阈值；
3. DFAR、UER 不出现不可接受的上升；
4. 高严重程度错误的正确修复率不低于基线；
5. UNCERTAIN 比例和人工复核成本可接受；
6. Agent 层运行成功率、延迟和成本满足部署要求。

具体阈值应由业务方在查看 Test 结果前确定，避免事后调整标准。

---

## 11. 工程实现建议

建议将评估系统拆成以下模块：

| 模块 | 职责 |
|---|---|
| `benchmark_manager` | 维护文档、Gold、Correction Specification、Train/Dev/Test、版本哈希和脱敏信息 |
| `model_router` | 支持 Base Qwen3.8、zjsc-gb、DeepSeek 等模型端点，并按角色固定路由 |
| `evaluation_runner` | 批量运行配对测试，记录输入、输出、延迟、Token、失败和工具调用 |
| `report_parser` | 将审查报告解析为统一 JSON；解析失败单独统计 |
| `diagnosis_matcher` | 按位置、Skill、Error Type 建立一对一匹配，处理重复报告 |
| `correction_validator` | 运行确定性检查和 LLM Judge，支持 PASS / FAIL / UNCERTAIN |
| `metric_engine` | 计算诊断、纠错、负样本和系统指标，支持 Micro / Macro 与 Bootstrap CI |
| `result_viewer` | 展示 Base vs zjsc-gb 对比、错误案例、Judge 分歧和回归趋势 |

### 11.1 评估结果最小记录结构

```json
{
  "run_id": "run_001",
  "doc_id": "doc_001",
  "model_id": "zjsc-gb",
  "model_version": "checkpoint_hash",
  "prompt_version": "prompt_v1",
  "skill_version": "skill_v1",
  "predictions": [
    {
      "pred_id": "P001",
      "location": "4.2.1",
      "error_type": "terminology_inconsistency",
      "quote": "原文摘录",
      "suggested_correction": "修改建议",
      "diagnosis_match": true,
      "repair_match": true,
      "correction_verdict": "PASS"
    }
  ],
  "runtime": {
    "latency_seconds": 12.5,
    "input_tokens": 5000,
    "output_tokens": 800,
    "tool_calls": 3,
    "fallback_occurred": false
  }
}
```

---

## 12. 分阶段落地计划

| 阶段 | 工作内容 | 完成标准 |
|---|---|---|
| 阶段 0：冻结实验定义 | 明确模型版本、角色路由、Skill 版本、指标口径和数据安全范围 | A/B 两组唯一差异明确 |
| 阶段 1：Pilot Benchmark | 建立受控错误、无错误样本和 Correction Specification | 完成第一版可复现测试集及注入记录 |
| 阶段 2：评测 MVP | 实现报告解析、一对一匹配、确定性校验、三态 Judge 和基础指标 | 能生成 Base/SFT 对比表与案例明细 |
| 阶段 3：模型层对照 | 逐审查维度运行 Base Qwen3.8 与 zjsc-gb | 输出逐维度诊断和纠错指标、差值与置信区间 |
| 阶段 4：Agent 层对照 | 固定 Agent 其他组件，仅切换审查模型 | 在同一盲测集上完成 A/B Agent 实验 |
| 阶段 5：真实业务验证 | 加入历史真实案例、困难负样本和人工抽样审计 | 明确受控集与真实集上的一致性、差距和风险 |
| 阶段 6：回归常态化 | 模型、Skill、Prompt、工具变更后自动运行固定回归集 | 保留版本化趋势和上线门槛检查 |

---

## 13. 风险与结论边界

| 风险 | 可能造成的问题 | 应对方式 |
|---|---|---|
| 注入错误过于简单 | 模型只学会恢复显式扰动，未必能识别自然发生的复杂问题 | 受控集与真实业务集分开报告；加入跨章节、上下文和困难负样本 |
| 原始文档并非绝对正确 | 把有缺陷的文本当无错误负样本，会错判模型的合理修改 | 负样本必须确认；争议项标记 UNCERTAIN |
| LLM Judge 幻觉 | 裁判可能误读条款或编造依据 | 程序验证证据；Judge 三态输出；独立校准和抽样审计 |
| 多种修改方案等价 | 字符串匹配把正确改写判错 | 使用 Correction Specification，不做唯一句子匹配 |
| Agent 运行不确定 | 模型 fallback、工具失败和并发顺序影响结果 | 冻结路由与配置，记录 trace，重复运行子集 |
| 测试样本偏斜 | 少数维度样本多，整体分数掩盖弱项 | 同时报告 Micro、Macro 和逐维度样本量 |
| 指标过度合并 | 单一综合分数掩盖漏检或错误修改 | 主表并列 CP、CC、CAR、DFAR、UER 和 CMCS |

结果解释底线：

- 如果只有受控错误集表现提升，结论应是“在当前受控错误分布上 SFT 有效”，不应直接扩大为“真实标准纠错能力全面提升”。
- 如果真实集由 LLM 辅助裁判且没有人工校准，应明确标为弱标注结果。
- 如果 A/B 未控制主 Agent、Skill、工具和 fallback，则不能把系统差异单独归因于 SFT。
- 原始 CMCS 只说明诊断表现，不足以证明修改建议正确。
- R-CMCS 是本方案提出的扩展指标，需通过业务数据验证其解释力，不能称为论文原始指标。

---

## 附录 A：Correction Specification 示例

```json
{
  "gold_error_id": "E001",
  "original_text": "原始标准文本",
  "error_description": "规范性用语使用不当",
  "rule_reference": {
    "standard_id": "标准编号",
    "clause": "条款号",
    "version": "版本",
    "evidence": "适用规则原文"
  },
  "correction_specification": {
    "must_satisfy": [
      "使用符合要求的规范性用语",
      "完整表达规定的义务强度"
    ],
    "must_preserve": [
      "原文涉及的主体",
      "原文规定的触发条件",
      "原文的技术含义"
    ],
    "must_not": [
      "改变适用范围",
      "引入原文没有的新要求"
    ]
  },
  "reference_corrections": [
    "示例修改方案 A"
  ],
  "validation_source": "规则核验/业务确认/程序验证"
}
```

## 附录 B：多种修改方案的计分示例

假设某文档只有一个 Gold 错误，模型输出一条修改建议：

| 预测方案 | 是否与参考句一致 | 纠错契约结果 | 计分 |
|---|---|---|---|
| A | 一致 | PASS | 正确修复 |
| B | 不一致 | PASS | 同样正确修复，不因措辞不同扣分 |
| C | 不一致 | FAIL（扩大适用范围） | 不计入正确修复 |
| D | 不确定 | UNCERTAIN（缺乏技术依据） | 不计入保守下界，报告不确定率 |

如果某文档 \(g_i=1\)，模型只输出 A，则 \(p_i=1,D_i=1,A_i=1\)。它在诊断 Precision / Recall 和纠错 Precision / Recall 上均可获得满分。

如果输出 A 与 B 两条重复建议，即使两者都可接受，也只能有一条与该 Gold 一对一匹配；另一条按重复/冗余预测处理。

---

## 参考资料

[1] Wang, T., Yang, Q., Liang, R., Lin, L., Wang, H., Cao, X., & Hao, T. *Benchmarking and Enhancing LLMs for Rule-Intensive Review of National Standard Documents*. arXiv:2608.06312v1, 2026. https://arxiv.org/abs/2608.06312

本文借鉴该研究中的层次化诊断匹配、DMTR、Recall、CMCS 和多粒度审查设计。Repair-CMCS（R-CMCS）为本方案提出的纠错扩展，并非参考论文原始定义。

**说明：** 本文中的样本规模、实验分组、Correction Specification、纠错指标、R-CMCS、评估器模块及上线门槛均为面向 zjsc-gb 业务的方案设计建议，不应误认为参考论文已经提出或验证的纠错指标。
