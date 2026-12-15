"""Run the CPU-only DSV4F semantic benchmark: python -m projects.benchmark."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import (
    append_jsonl, fingerprint, load_inputs, read_env, read_jsonl, settings, write_json,
)
from .rescore import compare
from .judge import Judge, parse_answer
from .metrics import counts as reference_counts, summary as reference_summary


def evaluate_one(gt_text: str, result: dict[str, Any], judge: Judge) -> dict[str, Any]:
    gt = parse_answer(gt_text)
    if gt is None:
        raise ValueError(f"GT 不是含 findings 数组的 JSON: {result['sample_id']}")
    pred = parse_answer(result.get("prediction"))
    base = {
        "run_id": result["run_id"], "sample_id": result["sample_id"],
        "judge_id": judge.judge_id,
        "source_file": result["source_file"], "source_line": result["source_line"],
        "meta": result["meta"],
        "prompt_tokens": result.get("prompt_tokens"),
        "loss": result.get("loss"), "loss_status": result.get("loss_status"),
        "target_tokens": result.get("target_tokens"),
        "negative_log_likelihood": result.get("negative_log_likelihood"),
        "generation_status": result.get("generation_status"),
        "finish_reason": result.get("finish_reason"),
        "gt_findings": len(gt["findings"]),
        "prediction_findings": len(pred["findings"]) if pred else None,
    }
    if result.get("generation_status") != "ok":
        return {**base, "judge_status": "generation_failed", "verdict": None,
                "full_match": False}
    if result.get("finish_reason") == "length":
        return {**base, "judge_status": "truncated", "verdict": None,
                "full_match": False}
    if pred is None:
        return {**base, "judge_status": "invalid_prediction", "verdict": None,
                "full_match": False}
    try:
        decision = judge.compare(gt, pred)
    except (RuntimeError, ValueError) as exc:
        return {**base, "judge_status": "judge_error", "judge_error": str(exc),
                "verdict": None, "full_match": False}
    verdict = decision["verdict"]
    full = verdict["conclusion_same"] and not verdict["unmatched_gt"] and not verdict["unmatched_prediction"]
    full = full and all(
        match["same_error_type"] and match["same_location_issue"] and match["same_fix_effect"]
        for match in verdict["matches"]
    )
    matches = verdict["matches"]
    scored = {**base, "judge_status": "ok", **decision,
            "conclusion_same": verdict["conclusion_same"],
            "error_type_match_count": sum(m["same_error_type"] for m in matches),
            "location_issue_match_count": sum(m["same_location_issue"] for m in matches),
            "fix_effect_match_count": sum(m["same_fix_effect"] for m in matches),
            "complete_finding_match_count": sum(
                m["same_error_type"] and m["same_location_issue"] and m["same_fix_effect"]
                for m in matches),
            "full_match": full}
    scored["reference_counts"] = reference_counts(scored)
    return scored


def evaluate_model(
    name: str, rows: list[dict[str, Any]], generated: list[dict[str, Any]],
    output_dir: Path, judge: Judge,
) -> list[dict[str, Any]]:
    progress = output_dir / f"judge_{name}.progress.jsonl"
    existing = read_jsonl(progress)
    if len(existing) > len(rows):
        raise ValueError(f"{progress}: 行数超过 test")
    for index, item in enumerate(existing):
        if item["sample_id"] != rows[index]["sample_id"]:
            raise ValueError(f"{progress}: 第 {index + 1} 行 sample_id 不匹配")
        if item.get("judge_id") != judge.judge_id:
            raise ValueError(f"{progress}: 裁判配置已改变；请指定另一次运行或删除旧裁判进度文件")
    for index in range(len(existing), len(rows)):
        row, result = rows[index], generated[index]
        if row["sample_id"] != result["sample_id"]:
            raise ValueError(f"{name}: 第 {index + 1} 行 sample_id 不匹配")
        item = evaluate_one(row["gt"], result, judge)
        append_jsonl(progress, item)
        existing.append(item)
        if (index + 1) % 100 == 0:
            print(f"{name}: {index + 1}/{len(rows)}", flush=True)
    target = output_dir / f"evaluate_{name}.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for item in existing:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return existing


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    covered = [row for row in rows if row["judge_status"] == "ok"]
    gt_count = sum(row["gt_findings"] for row in covered)
    pred_count = sum(row["prediction_findings"] for row in covered)
    dimensions = {
        "error_type": "same_error_type",
        "location_issue": "same_location_issue",
        "fix_effect": "same_fix_effect",
        "complete_finding": None,
    }
    finding_scores = {}
    for label, key in dimensions.items():
        hits = sum(
            all(match[field] for field in (
                ("same_error_type", "same_location_issue", "same_fix_effect") if key is None else (key,)
            ))
            for row in covered for match in row["verdict"]["matches"]
        )
        precision = ratio(hits, pred_count)
        recall = ratio(hits, gt_count)
        if gt_count + pred_count == 0:
            f1 = None
        elif hits == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        finding_scores[label] = {"matched": hits, "gt": gt_count,
                                 "prediction": pred_count, "precision": precision,
                                 "recall": recall, "f1": f1}
    losses = [row for row in rows if row.get("loss_status") == "ok"]
    tokens = sum(row["target_tokens"] for row in losses)
    return {
        "samples": len(rows), "judged": len(covered),
        "judge_coverage": ratio(len(covered), len(rows)),
        "full_match_rate_judged": ratio(sum(row["full_match"] for row in covered), len(covered)),
        "full_match_rate_all": ratio(sum(row["full_match"] for row in rows), len(rows)),
        "conclusion_same_rate": ratio(sum(row["verdict"]["conclusion_same"] for row in covered), len(covered)),
        "mean_gt_token_loss": ratio(sum(row["negative_log_likelihood"] for row in losses), tokens),
        "loss_coverage": ratio(len(losses), len(rows)),
        "findings": finding_scores,
        "status_counts": {status: sum(row["judge_status"] == status for row in rows)
                          for status in sorted({row["judge_status"] for row in rows})},
    }


def stratify(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if field == "prompt_length":
            length = row.get("prompt_tokens") or 0
            key = "<=8k" if length <= 8192 else "8k-16k" if length <= 16384 else ">16k"
        else:
            key = str(row.get("meta", {}).get(field) or "unknown")
        groups[key].append(row)
    return {key: summary(group) for key, group in sorted(groups.items())}


def main() -> None:
    config = settings()
    selected = config["l1"].get("prediction_run_dir")
    if not selected:
        raise ValueError("请在 projects/benchmark/config.json 手动填写 prediction_run_dir")
    output_dir = Path(selected)
    if not output_dir.is_absolute() or not output_dir.is_dir():
        raise ValueError(f"prediction_run_dir 必须是已存在的绝对路径: {output_dir}")
    manifest = output_dir / "manifest.json"
    if not manifest.exists():
        raise ValueError("指定目录缺少 train.evaluate 的 manifest.json")
    run_state = json.loads(manifest.read_text(encoding="utf-8"))
    if run_state.get("status") != "complete":
        raise ValueError("指定运行尚未完成；请等待 train.evaluate 完成")
    run_config = run_state.get("config")
    if not isinstance(run_config, dict) or not run_config.get("test_files"):
        raise ValueError("指定运行的 manifest 缺少 test_files")
    run_id = run_state.get("run_id")
    if fingerprint(run_config) != run_id:
        raise ValueError("指定运行的 test 文件内容或运行配置已改变")
    rows, _ = load_inputs(run_config["test_files"])
    generated = {}
    for name in ("base", "lora"):
        records = read_jsonl(output_dir / f"test_{name}.jsonl")
        if len(records) != len(rows) or any(item.get("run_id") != run_id for item in records):
            raise ValueError(f"test_{name}.jsonl 未覆盖当前 test 或 run_id 不匹配")
        generated[name] = records
    judge = Judge(config["judge"], read_env("JUDGE_API_KEY"))
    evaluated = {name: evaluate_model(name, rows, generated[name], output_dir, judge)
                 for name in ("base", "lora")}
    base, lora = evaluated["base"], evaluated["lora"]
    paired = [i for i in range(len(rows)) if base[i]["judge_status"] == lora[i]["judge_status"] == "ok"]
    report = {
        "primary_metric": "repair_f1", "paired_repair": compare(evaluated),
        "run_id": run_id, "test_files": run_config["test_files"],
        "adapter_name_or_path": run_config["adapter_name_or_path"],
        "judge_model": config["judge"]["judge_model"],
        "base": summary(base), "lora": summary(lora),
        "reference_metrics": {
            name: reference_summary(items, parameters=config["metrics"])
            for name, items in evaluated.items()
        },
        "paired_judged": len(paired),
        "paired_base_full_match_rate": ratio(sum(base[i]["full_match"] for i in paired), len(paired)),
        "paired_lora_full_match_rate": ratio(sum(lora[i]["full_match"] for i in paired), len(paired)),
        "paired_lora_improved": sum(lora[i]["full_match"] and not base[i]["full_match"] for i in paired),
        "paired_lora_regressed": sum(base[i]["full_match"] and not lora[i]["full_match"] for i in paired),
        "by_task_family": {name: stratify(items, "task_family") for name, items in evaluated.items()},
        "by_skill_id": {name: stratify(items, "skill_id") for name, items in evaluated.items()},
        "by_prompt_length": {name: stratify(items, "prompt_length") for name, items in evaluated.items()},
    }
    base_loss = report["base"]["mean_gt_token_loss"]
    lora_loss = report["lora"]["mean_gt_token_loss"]
    report["lora_minus_base_gt_token_loss"] = lora_loss - base_loss if base_loss is not None and lora_loss is not None else None
    write_json(output_dir / "report.json", report)
    lines = ["# Base / LoRA 对 GT 的评估", "", f"样本数：{len(rows)}；共同有效裁判：{len(paired)}", "",
             "输入文件：" + "、".join(Path(path).name for path in run_config["test_files"])]
    for name in ("base", "lora"):
        item = report[name]
        lines.extend(["", f"## {name}", "",
                      f"- 共同可评题修复 F1：{report['paired_repair']['paired'][name]['repair_f1']}",
                      f"- GT token loss：{item['mean_gt_token_loss']}",
                      f"- 语义完全一致率（有效裁判）：{item['full_match_rate_judged']}",
                      f"- 结论一致率：{item['conclusion_same_rate']}",
                      f"- finding 完整匹配 F1：{item['findings']['complete_finding']['f1']}",
                      f"- 裁判覆盖率：{item['judge_coverage']}"])
    lines.extend([f"配对改进：{report['paired_lora_improved']}；配对退化：{report['paired_lora_regressed']}",
                  "", "## 按输入文件", ""])
    for path in run_config["test_files"]:
        name = Path(path).name
        for model in ("base", "lora"):
            group = [row for row in evaluated[model] if Path(row["source_file"]).name == name]
            item = reference_summary(group, parameters=config["metrics"])
            lines.append(f"- {name} {model}: 样本={item['total_units']}，"
                         f"修复 F1={item['repair_f1']}，Diagnosis F1={item['diagnosis_f1']}")
    lines.extend(["", "## 单题 GT 指标", ""])
    for name in ("base", "lora"):
        item = report["reference_metrics"][name]
        lines.append(
            f"- {name}（各自有效样本）: 修复 F1={item['repair_f1']}, "
            f"Diagnosis F1={item['diagnosis_f1']}, "
            f"空 GT 题报告率={item['negative_reference_alarm_rate']}"
        )
    lines.extend(["", "完整分层、分子分母和失败计数见 report.json。", ""])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"完成: {output_dir / 'report.md'}")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["gb100"]:
        from .question_mode import main as gb100
        gb100(sys.argv[2:])
    elif sys.argv[1:]:
        from .report_scores import main as score_reports
        score_reports()
    else:
        main()
