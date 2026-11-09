# Qwen3.8-27B LoRA 训练

训练代码、唯一配置和评测表示例直接放在 `projects/train/`。以下命令均在仓库根目录执行。当前 `config.json` 读取 `data/runs/sft/final_v2_repaired`：train 10,389 条、dev 1,358 条、test 2,970 条。test 只用于隔离检查，不注册到训练器。

## 准备

在 `projects/train/config.json` 中填入训练机上的 `model_name_or_path`，并核对 `template` 与实际 Qwen 模型及 LLaMA-Factory 版本匹配。当前默认模板名为 `qwen3`。检查 16,384 token 长度下的截断率、显存和一小批输出 JSON 后再进行完整训练。

```powershell
python -m projects.train prepare
```

`prepare` 会检查数据格式、思考内容及 train/dev/test 的样本 ID、输入和文档隔离，然后生成 `dataset_info.json`、`data/runs/sft/train_v2/ds_zero2.json`、`sft.yaml` 和带 SHA-256 的 `freeze.json`。若检查失败，命令会报错，不会生成新的冻结记录。当前数据的 test 元数据仍使用历史值 `accept`，检查器接受这一值。

## 训练

```powershell
python -m projects.train train
```

`train` 先核对冻结记录中的配置和文件哈希，再启动 LLaMA-Factory。当前配置采用稠密模型的注意力投影 LoRA，rank 32、alpha 64、长度 16,384、3 个 epoch、学习率 `1e-4`、ZeRO-2 和 BF16。训练产物写入 `data/runs/sft/train_v2/checkpoints_v1`。数据或配置变化后，先重新运行 `prepare`。

## 选择检查点

开发集 loss 用于训练期观察。使用现有评测链路对候选检查点做同协议审查评测，并将结果按 `projects/train/eval.example.json` 的结构写入 `data/runs/sft/train_v2/eval.json`。`score` 是各任务类别的实际评测得分，范围为 0 到 1；示例中的数值不是实测结果。

```powershell
python -m projects.train select
```

选择器要求思考泄漏率为 0、协议兼容、字段齐全率和原文回溯率均至少 95%，并有三类任务的单独评分。通过门槛的检查点按三类平均分、最低类别分和原文回溯率排序。结果写入 `data/runs/sft/train_v2/selection.json`。如评测表放在别处，可用 `--eval` 指定路径。

dsv4 复核目录生成并检查后，可将 `config.json` 中的 `clean_dir` 改为 `data/runs/sft/final_v2_dsv4_reviewed`，再重新运行 `prepare`。
