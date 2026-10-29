# 模型微调骨架

对应方案第 4 节。这里只冻结数据、写出 LLaMA-Factory 配置，并规定怎么从检查点里挑交付版本。不在这台机器上启动训练。

训练机是 4 张 A800-80GB。上轮同一台机器、同一个 Qwen3.6-35B-A3B，用的是 DeepSpeed ZeRO-2，不是 ZeRO-3。LoRA 在普通稠密模型上只挂 `q_proj`、`k_proj`、`v_proj`、`o_proj`。路径里带 A3B 时，自动改挂上轮验证过的层，包括 `in_proj_qkv`、`in_proj_z`、`out_proj` 和前馈的 `gate_proj`、`up_proj`、`down_proj`，并冻结视觉塔。

上轮把长度从 8192 降到 3072 才跑完。本配置仍按方案写成 8192。显存不够时先改 `cutoff_len`，不要先改 ZeRO 阶段。样本保持不拼包，避免两条审查答卷粘在一起。损失只算助手回复。

| 项 | 取值 |
| --- | --- |
| rank / alpha / dropout | 32 / 64 / 0.05 |
| 轮数 | 2 |
| 学习率 | 2e-5，warmup 0.03，余弦衰减 |
| 长度 | 8192，含输入和目标，不把样本拼包 |
| 每卡 micro-batch | 1 |
| 梯度累积 | 默认 8。方案只规定 micro-batch，累积步数按显存余量改 |
| 精度 | BF16，开启梯度检查点 |
| 思考 | 配置里关闭。训练集里出现思考内容则不允许开训 |

`model_name_or_path` 和 `template` 先留空。基模试验选定后再填。千问 3 系一般用 `qwen3` 模板；GLM 用其权重对应的模板。模板和权重不匹配时不要开训。

验收集和 `probe` 不注册成训练数据。开发集只用于每个 epoch 的损失，不替代第 5 节的审查评测。

## 准备

先跑完 `sft_pipeline` 的清洗，得到 `data/runs/sft/clean/train.jsonl` 和 `dev.jsonl`。然后在仓库根目录执行：

```bash
python -m sft_train --config sft_train/config.example.json --stage prepare
```

会写出：

| 文件 | 内容 |
| --- | --- |
| `data/runs/sft/train/freeze.json` | 训练、开发、验收文件的校验和与三类条数 |
| `data/runs/sft/clean/dataset_info.json` | 只登记 train 和 dev |
| `data/runs/sft/train/ds_zero2.json` | ZeRO-2 |
| `data/runs/sft/train/sft.yaml` | 模型路径和模板都填了才有 |

训练集混入其他划分、带有思考内容，或没有开发集时，不写 `sft.yaml`。三类占比离开 20% 到 50% 时只提示，不拦训练。

在训练机的仓库根目录启动，不要在本骨架里调用：

```bash
FORCE_TORCHRUN=1 llamafactory-cli train data/runs/sft/train/sft.yaml
```

## 选择检查点

每个检查点用同一套审查链路、关闭思考，把结果填成 JSON。`eval.example.json` 只说明字段，里面的数字不能用来选择。

```bash
python -m sft_train --config sft_train/config.example.json --stage select --eval 评测表.json
```

留下思考泄漏为 0、已确认消息和工具协议兼容、字段齐全率不低于 95%、并且三类都有记录的检查点。有三类分数时取平均分最高的一个；还没有金标分数时，用原文可回溯率比较。结果写到 `data/runs/sft/train/selection.json`。
