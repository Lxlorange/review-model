# 标准审查模型 Benchmark 方案（L1）

**版本：** 3.0　**日期：** 2026-11-30

## 1. 目标

评估 Base Qwen3.8-27B 与 LoRA 微调后的审查模型在标准审查单题上的表现。Base 与 LoRA 在同一输入、同一 GT 上的配对差异用于分析微调收益。

本文描述 L1 单题评分。整篇报告可通过 `python -m projects.benchmark --gold ... --candidate ...` 对同名参考报告评分，业务验收另行人工核实。入口见[能力评测](README.md)。

| 层级 | 评估单位 | 输入与参照 | 被评分对象 |
|---|---|---|---|
| L1 单题模型层 | 一条单题审查样本 | user 为输入；assistant 为**本项目约定的真实 GT** | Base、LoRA |
| 人工测试 | 一篇文档 | 人工核验的完整错误与可接受修改 | 后续确定 |
| 灰度测试 | 线上流量 | 真实业务反馈 | 后续确定 |

L1 的 GT 就是 test 文件的 assistant 答案，不再为本轮重新核验其来源。

## 2. 评估原则

1. **同一输入与同一运行协议。** Base/LoRA 使用完全相同的 user 文本、chat template、生成参数和解析器。记录实际模型与失败状态，不静默补齐输出。
2. **一对一匹配。** 一个预测 finding 最多匹配一个参照 finding，反之亦然。重复报告计入预测总数 (p_i)，不能增加命中数。
3. **语义等价。** 问题描述和建议允许换措辞；同一错误须指向同一具体问题。修复只要求修改效果相同，不要求复现参考句子。
4. **诊断与纠错分开。** 分类正确但修改失败，计诊断命中、不计修复命中；分类错误但找对问题并修对，可计修复命中、不计严格诊断命中。
5. **失败单列。** 生成超长、无效 JSON、裁判失败和输入缺失均计入覆盖率与状态分布。主分数只在有效裁判样本上计算，并同时报告覆盖率与 Base/LoRA 共同有效的配对样本数。
6. **冻结版本。** 保存输入文件列表及每个文件的 SHA-256、模型与 adapter 路径、生成参数和裁判版本。改变输入或裁判规则应产生新版本，避免续跑混写。

## 3. 输入

`projects/train/config.json` 的 `eval_test_files` 当前仅包含 `data/datasets/sft_v2/test.jsonl`（3,239 题）。书本案例 `data/runs/official.jsonl`（68 题）未计入这组成绩。配置多个文件时，sample_id 须跨文件唯一。`manifest.json` 记录每个文件路径、SHA-256 和行数；评分时重新读取同一列表并按顺序对齐。

## 4. 记号与公式

对于评估单位 (i)，令 (G_i) 为参照 finding 集合、(P_i) 为被测 finding 集合，(g_i=|G_i|)、(p_i=|P_i|)。

- (M_i)：一对一配对且指向同一具体问题的数量；
- (D_i)：在 (M_i) 中同一错误类型的数量；
- (A_i)：在 (M_i) 中修改效果与参照一致的数量。

### 4.1 主指标与分项

模型选型使用共同有效题目的问题级修复 F1，直接计算 2ΣA/(Σp+Σg)。只有预测和参考总数都为零时，该 F1 才无定义。按 Skill 列出相同配对子集的样本数、精确率和召回率。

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

分母为 0 时指标为 N/A，不能擅自填 0。

### 4.2 论文辅助指标 CMCS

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

L1 报告为 **`CMCS_L1_GT`**，按“题”代入公式，属于论文公式的单题单位适配。参数固定，不根据 Test 分数事后调参。

### 4.3 空参照与覆盖

当 (g_i=0) 时，该单位不进入 CMCS 分母。另报：

$$
NegativeReferenceAlarmRate=
\frac{\#\{i:g_i=0,\ p_i>0\}}{\#\{i:g_i=0\}}.
$$

同时报告裁判覆盖率 (N_{judged}/N_{total})、失败原因、正负单位数及所有公式的分子分母。

## 5. 运行

`python -m projects.benchmark.predict` 读取 `eval_test_files` 的全部样本，对 Base 和 LoRA 各生成一次回答，并计算 GT assistant token 的 teacher-forced loss。它按北京时间建立新的 `pred_YYMMDDHHMM` 输出目录，生成记录逐条落盘；所有 loss 完成后将 manifest 标为 `complete`。GPU 由 `projects/train/config.json` 的 `eval_gpu_ids` 指定。

`python -m projects.benchmark` 读取 `projects/benchmark/config.json` 中**手动指定**的 `l1.prediction_run_dir`，不自动选最近运行，也不加载 GPU。按 `sample_id` 将预测与当次 manifest 记录的输入对齐；裁判 API 对非平凡答案做一对一语义配对。报告 loss、整条一致性、DP/DR/DF1、CP/CC/CF1/CAR、`CMCS_L1_GT`、空 GT 题报告率、Base/LoRA 配对改进与退化，以及按任务类别、Skill、输入文件和 prompt 长度分层。

8k/16k 输入长度仅是同一测试集内的分层诊断，不产生不同测试集。该层没有完整文档级 (G_i)，不得把 `CMCS_L1_GT` 称为整篇文档论文指标。

## 6. 配置

`projects/train/config.json` 管理训练与 `benchmark.predict` 的本地模型、adapter、GPU、上下文、评测输入列表和预测目录。`projects/benchmark/config.json` 集中管理 L1 预测目录、裁判 API 及固定 CMCS 参数；API 密钥放 `projects/benchmark/.env`。benchmark 不读取训练配置，也不需要 GPU。

L1 报告必须明确显示**评估单位、参照来源、裁判覆盖率、有效输入数和指标后缀**。