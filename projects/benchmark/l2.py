"""Score three pre-existing whole-document Review Agent outputs.

Run: python -m projects.benchmark.l2
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .common import append_jsonl, read_env, read_jsonl, settings, write_json
from .judge import Judge
from .metrics import counts, summary
from .report_adapter import load_report


MODELS = ("base", "lora", "dsv4f")


def inventory(config: dict[str, Any]) -> tuple[list[str], dict[str, Path]]:
    root_value = config["input_root"]
    if not root_value:
        raise ValueError("请在 benchmark/config.json 的 l2.input_root 填写三个报告目录的父目录")
    root = Path(root_value)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError(f"L2 input_root 必须是已存在的绝对目录: {root}")
    folders = config["folders"]
    if set(folders) != set(MODELS) or len(set(folders.values())) != 3:
        raise ValueError("l2.folders 必须分别指定 base、lora、dsv4f 的不同目录名")
    paths = {model: root / folders[model] for model in MODELS}
    names: dict[str, set[str]] = {}
    for model, folder in paths.items():
        if not folder.is_dir() or folder.parent.resolve() != root.resolve():
            raise ValueError(f"L2 报告目录不存在或不在 input_root 下: {folder}")
        entries = list(folder.iterdir())
        if any(not entry.is_file() for entry in entries):
            raise ValueError(f"L2 报告目录只能直接放文件，不能有子目录: {folder}")
        names[model] = {entry.name for entry in entries}
    union = set.union(*(names[model] for model in MODELS))
    if not union:
        raise ValueError("三个 L2 报告目录均为空")
    print(f"L2 文档总数（文件名并集）: {len(union)}", flush=True)
    for model in MODELS:
        print(f"  {model}: {len(names[model])} 份", flush=True)
    missing = {model: sorted(union - names[model]) for model in MODELS}
    if any(missing.values()):
        details = "; ".join(f"{model} 缺 {len(items)} 份: {items[:5]}" for model, items in missing.items() if items)
        raise ValueError(f"L2 文档不是一式三份: {details}")
    if any(Path(name).suffix.lower() != ".json" for name in union):
        raise ValueError("L2 当前输入契约要求每份报告为同名 .json 文件")
    return sorted(union), paths


def load_documents(names: list[str], folders: dict[str, Path]) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, Any]]:
    reports: dict[str, dict[str, dict[str, Any]]] = {}
    file_hashes = {}
    for name in names:
        reports[name] = {}
        file_hashes[name] = {}
        for model in MODELS:
            path = folders[model] / name
            content = path.read_bytes()
            file_hashes[name][model] = hashlib.sha256(content).hexdigest()
            reports[name][model] = load_report(path)
    return reports, file_hashes


def evaluate(name: str, reference: dict[str, Any], prediction: dict[str, Any], judge: Judge) -> dict[str, Any]:
    base = {
        "document": name, "judge_id": judge.judge_id,
        "gt_findings": len(reference["findings"]),
        "prediction_findings": len(prediction["findings"]),
    }
    try:
        decision = judge.compare(reference, prediction)
    except (RuntimeError, ValueError) as exc:
        return {**base, "judge_status": "judge_error", "judge_error": str(exc),
                "verdict": None, "full_match": False}
    verdict = decision["verdict"]
    full = (verdict["conclusion_same"] and not verdict["unmatched_gt"]
            and not verdict["unmatched_prediction"] and all(
                match["same_location_issue"] and match["same_dimension"]
                and match["same_error_type"] and match["same_fix_effect"]
                for match in verdict["matches"]
            ))
    scored = {**base, "judge_status": "ok", **decision, "full_match": full}
    scored["reference_counts"] = counts(scored, require_dimension=True)
    return scored


def evaluate_model(
    model: str, names: list[str], reports: dict[str, dict[str, dict[str, Any]]],
    output_dir: Path, judge: Judge,
) -> list[dict[str, Any]]:
    path = output_dir / f"evaluate_{model}.jsonl"
    existing = read_jsonl(path)
    if len(existing) > len(names):
        raise ValueError(f"{path}: 记录数超过文档数")
    for index, row in enumerate(existing):
        if row.get("document") != names[index] or row.get("judge_id") != judge.judge_id:
            raise ValueError(f"{path}: 第 {index + 1} 行与当前文档或裁判版本不一致")
    for index in range(len(existing), len(names)):
        name = names[index]
        row = evaluate(name, reports[name]["dsv4f"], reports[name][model], judge)
        append_jsonl(path, row)
        existing.append(row)
        if (index + 1) % 10 == 0:
            print(f"L2 {model}: {index + 1}/{len(names)}", flush=True)
    return existing


def main() -> None:
    config = settings()
    names, folders = inventory(config["l2"])
    reports, file_hashes = load_documents(names, folders)
    output_dir = Path(config["l2"]["output_dir"])
    if not output_dir.is_absolute():
        raise ValueError("l2.output_dir 必须是绝对路径")
    if output_dir.resolve() in {folder.resolve() for folder in folders.values()}:
        raise ValueError("l2.output_dir 不能覆盖任何输入报告目录")
    judge = Judge(config["judge"], read_env("DS_V4_API_KEY"), level="l2")
    manifest_data = {
        "level": "L2_DSV4F_ref", "input_root": str(Path(config["l2"]["input_root"]).resolve()),
        "folders": config["l2"]["folders"], "documents": names,
        "sha256": file_hashes, "judge_id": judge.judge_id,
        "metrics": config["metrics"],
    }
    manifest = output_dir / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != manifest_data:
        raise ValueError("L2 输入或裁判版本已改变；请为这次评估使用新的 l2.output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest, manifest_data)
    evaluated = {model: evaluate_model(model, names, reports, output_dir, judge)
                 for model in ("base", "lora")}
    base, lora = evaluated["base"], evaluated["lora"]
    paired = [i for i in range(len(names)) if base[i]["judge_status"] == lora[i]["judge_status"] == "ok"]
    report = {
        "level": "L2_DSV4F_ref", "reference": "dsv4f_review",
        "documents": len(names), "judge_model": config["judge"]["judge_model"],
        "dsv4f_reference": {
            "documents": len(names),
            "findings": sum(len(reports[name]["dsv4f"]["findings"]) for name in names),
            "positive_documents": sum(bool(reports[name]["dsv4f"]["findings"]) for name in names),
        },
        "base": summary(base, level="L2_DSV4F_ref", parameters=config["metrics"], require_dimension=True),
        "lora": summary(lora, level="L2_DSV4F_ref", parameters=config["metrics"], require_dimension=True),
        "paired_judged_documents": len(paired),
        "paired_lora_improved": sum(lora[i]["full_match"] and not base[i]["full_match"] for i in paired),
        "paired_lora_regressed": sum(base[i]["full_match"] and not lora[i]["full_match"] for i in paired),
    }
    write_json(output_dir / "report.json", report)
    lines = ["# L2 整篇报告相对 DSV4F 的评估", "",
             f"三份齐全的文档：{len(names)}；双方均有效裁判：{len(paired)}", "",
             f"DSV4F 参照 finding：{report['dsv4f_reference']['findings']}", "",
             "DSV4F 是冻结参照，不对自身评分；这些数值衡量相似性，不代表人工核验的真实准确率。", ""]
    for model in ("base", "lora"):
        item = report[model]
        lines.extend([f"## {model}", "",
                      f"- CMCS_L2_DSV4F_ref: {item['cmcs_l2_dsv4f_ref']}",
                      f"- Diagnosis F1: {item['diagnosis_f1']}",
                      f"- Correction F1: {item['correction_f1']}",
                      f"- 裁判覆盖率: {item['judge_coverage']}", ""])
    lines.append(f"配对改进 {report['paired_lora_improved']}；退化 {report['paired_lora_regressed']}。")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"L2 完成: {output_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
