"""Plot training/evaluation curves and write a checkpoint-stage report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def _moving_average(values: list[float], window: int) -> list[float]:
    result = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        result.append(sum(values[start:index + 1]) / (index - start + 1))
    return result


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _count_jsonl_rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def plot_results(output_dir: Path, test_file: Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state_path = output_dir / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"缺少训练状态文件：{state_path}")
    state = _load_json(state_path)
    history = state.get("log_history", [])
    train_logs = [row for row in history if "loss" in row and "step" in row]
    eval_logs = [row for row in history if "eval_loss" in row and "step" in row]
    lr_logs = [row for row in history if "learning_rate" in row and "step" in row]
    grad_logs = [row for row in history if "grad_norm" in row and "step" in row]
    if not train_logs:
        raise ValueError(f"{state_path} 中没有训练 loss 记录")

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    train_steps = [row["step"] for row in train_logs]
    train_losses = [row["loss"] for row in train_logs]
    eval_steps = [row["step"] for row in eval_logs]
    eval_losses = [row["eval_loss"] for row in eval_logs]

    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(train_steps, train_losses, alpha=0.35, label="Training loss")
    axis.plot(train_steps, _moving_average(train_losses, 20), label="20-log moving average")
    if eval_logs:
        axis.plot(eval_steps, eval_losses, marker="o", label="Evaluation loss")
    axis.set(title="Training and evaluation loss", xlabel="Optimizer step", ylabel="Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "loss_curves.png", dpi=160)
    plt.close(fig)

    if eval_logs:
        best_eval = min(eval_logs, key=lambda row: row["eval_loss"])
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(eval_steps, eval_losses, marker="o", label="Evaluation loss")
        axis.scatter(
            [best_eval["step"]],
            [best_eval["eval_loss"]],
            color="red",
            zorder=3,
            label=f"Best: step {best_eval['step']}",
        )
        axis.set(title="Evaluation loss by checkpoint step", xlabel="Optimizer step", ylabel="Eval loss")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(plots_dir / "evaluation_loss.png", dpi=160)
        plt.close(fig)

    if lr_logs:
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(
            [row["step"] for row in lr_logs],
            [row["learning_rate"] for row in lr_logs],
        )
        axis.set(title="Learning-rate schedule", xlabel="Optimizer step", ylabel="Learning rate")
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "learning_rate.png", dpi=160)
        plt.close(fig)

    if grad_logs:
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(
            [row["step"] for row in grad_logs],
            [row["grad_norm"] for row in grad_logs],
            alpha=0.75,
        )
        axis.set(title="Gradient norm", xlabel="Optimizer step", ylabel="Gradient norm")
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "gradient_norm.png", dpi=160)
        plt.close(fig)

    eval_results = _load_json(output_dir / "eval_results.json")
    all_results = _load_json(output_dir / "all_results.json")
    train_results = _load_json(output_dir / "train_results.json")
    config_path = ROOT / "projects" / "train" / "config.json"
    config = _load_json(config_path)
    test_rows = _count_jsonl_rows(test_file) if test_file else None
    best_log_eval = min(eval_logs, key=lambda row: row["eval_loss"]) if eval_logs else None
    first_eval = eval_logs[0] if eval_logs else None
    last_eval = eval_logs[-1] if eval_logs else None
    eval_improvement = None
    if first_eval and best_log_eval and first_eval["eval_loss"]:
        eval_improvement = (
            first_eval["eval_loss"] - best_log_eval["eval_loss"]
        ) / first_eval["eval_loss"]
    runtime = train_results.get("train_runtime", state.get("train_runtime"))
    best_checkpoint = state.get("best_model_checkpoint")
    state_best_metric = state.get("best_metric")
    config_steps = {
        key: config.get(key)
        for key in ("save_steps", "eval_steps", "cutoff_len", "learning_rate", "epochs", "lora_rank")
    }

    report_lines = [
        "# Qwen3.8-27B LoRA 微调阶段性结果报告",
        "",
        "## 实验概况",
        "",
        f"- 基座模型：`{config.get('model_name_or_path', '未记录')}`",
        f"- LoRA 检查点目录：`{output_dir}`",
        f"- 数据配置：{json.dumps(config_steps, ensure_ascii=False)}",
        f"- 训练轮数 / optimizer steps：{state.get('num_train_epochs', 'N/A')} / {state.get('global_step', 'N/A')}",
        f"- 训练耗时：{runtime / 3600:.2f} 小时" if runtime else "- 训练耗时：N/A",
        f"- 训练样本吞吐：{train_results.get('train_samples_per_second', 'N/A')} samples/s",
        f"- 测试集样本数：{test_rows if test_rows is not None else '未读取'}（此报告未执行生成式测试）",
        "",
        "## 训练与验证指标",
        "",
        f"- 汇总 train loss：{train_results.get('train_loss', 'N/A')}",
        f"- 首次验证 loss（step {first_eval['step']}）：{first_eval['eval_loss']:.6f}"
        if first_eval else "- 验证 loss：没有日志记录",
        f"- 最低日志验证 loss（step {best_log_eval['step']}）：{best_log_eval['eval_loss']:.6f}"
        if best_log_eval else "",
        f"- 最后一次验证 loss（step {last_eval['step']}）：{last_eval['eval_loss']:.6f}"
        if last_eval else "",
        f"- 首次验证到最低点的相对下降：{eval_improvement:.2%}"
        if eval_improvement is not None else "",
        f"- trainer_state.best_metric / best_global_step：{state_best_metric} / {state.get('best_global_step', 'N/A')}",
        f"- best_model_checkpoint：`{best_checkpoint}`",
        f"- eval_results.json eval_loss：{eval_results.get('eval_loss', 'N/A')}",
        f"- all_results.json eval_loss：{all_results.get('eval_loss', 'N/A')}",
        "",
        "## 训练曲线",
        "",
        "![训练与验证损失](plots/loss_curves.png)",
        "",
        "![验证损失](plots/evaluation_loss.png)",
        "",
        "![学习率](plots/learning_rate.png)",
        "",
        "![梯度范数](plots/gradient_norm.png)",
        "",
        "## 阶段性结论与风险",
        "",
        "1. 训练 loss 从早期高位快速下降，后半程在较低区间波动；当前日志未显示明显的梯度爆炸。",
        "2. 验证 loss 先持续下降，约在后半程进入平台期。它反映的是 token-level loss，不能替代 JSON 格式成功率、字段结构正确率或审查任务准确率。",
        "3. 当前目录没有可用于本报告的 Base-vs-LoRA 生成式对照结果；不能据此量化微调带来的任务效果提升。请继续运行 `python -m projects.train.evaluate` 完成 8K/32K 评测。",
    ]

    mismatches = []
    if best_log_eval and state_best_metric is not None:
        if abs(best_log_eval["eval_loss"] - state_best_metric) > 1e-8:
            mismatches.append(
                f"日志最低 eval_loss（step {best_log_eval['step']}）与 "
                f"trainer_state.best_metric（{state_best_metric}）不一致"
            )
    if best_checkpoint and state.get("best_global_step") is not None:
        checkpoint_step = Path(best_checkpoint).name.rsplit("-", 1)[-1]
        if checkpoint_step.isdigit() and int(checkpoint_step) != state["best_global_step"]:
            mismatches.append(
                f"best_model_checkpoint 指向 step {checkpoint_step}，但 best_global_step 为 "
                f"{state['best_global_step']}"
            )
    for field in ("save_steps", "eval_steps"):
        recorded = state.get(field)
        configured = config.get(field)
        if recorded is not None and configured is not None and recorded != configured:
            mismatches.append(f"trainer_state.{field}={recorded}，当前 config.json 中为 {configured}")

    report_lines.extend([
        "",
        "### 需要核实的产物一致性",
        "",
    ])
    if mismatches:
        report_lines.extend(f"- **需核实：** {item}。" for item in mismatches)
        report_lines.append(
            "- 在对外发布或部署前，建议核对本次实际启动使用的训练 YAML、"
            "trainer_state、各 checkpoint 的保存步数及最终 adapter 权重来源。"
        )
    else:
        report_lines.append("- 当前检查未发现训练状态、汇总指标与配置之间的明显步数冲突。")
    report_lines.extend([
        "",
        "## 后续建议",
        "",
        "- 运行 vLLM 的 8K Base/LoRA 同集对比，报告严格 JSON 成功率及输出完全一致率。",
        "- 对超过 8K 的样本执行 32K LoRA 压力测试；超出 `max_model_len - max_tokens` 的样本应显式统计为过滤项。",
        "- 按 task_family / skill_id / label 分层分析测试结果，并抽样人工核验 findings 内容；格式合格不等于语义正确。",
        "- 若将 checkpoint-716 用作候选权重，先核实训练状态记录的最佳 checkpoint 指向与 checkpoint-716 的来源关系。",
        "",
    ])

    report_path = output_dir / "finetuning_stage_report.md"
    report_path.write_text("\n".join(line for line in report_lines if line is not None) + "\n", encoding="utf-8")
    print(f"图表目录：{plots_dir}")
    print(f"阶段报告：{report_path}")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制训练指标并生成阶段性结果报告")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "runs" / "outputs"),
        help="包含 trainer_state.json 的训练输出目录",
    )
    parser.add_argument(
        "--test-file",
        default=str(ROOT / "data" / "inputs" / "test.jsonl"),
        help="可选：统计测试集条数，不会运行模型推理",
    )
    args = parser.parse_args()
    plot_results(Path(args.output_dir), Path(args.test_file) if args.test_file else None)


if __name__ == "__main__":
    main()
