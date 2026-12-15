"""按文档比较 eval_runner 归档，可使用教师运行或人工标注作为参照。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .common import dataset_records, read_env, settings, write_json
from .judge import INSTRUCTIONS, Judge
from .metrics import divide, f1, issue_matches, repair_metrics, sum_repairs


def index_rows(rows, source):
    indexed = {}
    for row in rows:
        doc_id = row.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id or doc_id in indexed:
            raise ValueError(f"{source}: doc_id 为空或重复: {doc_id!r}")
        indexed[doc_id] = row
    if not indexed:
        raise ValueError(f"{source}: 没有文档记录")
    return indexed


def load_jobs(directory):
    files = sorted(directory.glob("*/*.job.json"))
    jobs = index_rows((json.loads(p.read_text("utf-8")) for p in files), directory)
    if len({row["model_id"] for row in jobs.values()}) != 1:
        raise ValueError(f"{directory}: 一次对照只能包含一个模型")
    return jobs


def report(row):
    findings = row.get("findings")
    if not isinstance(findings, list) or any(not isinstance(f, dict) for f in findings):
        raise ValueError(f"{row['doc_id']}: 需要 findings 对象数组")
    # 两侧均只传业务证据，避免模型身份、核验状态、置信度影响裁判。
    fields = {"chapter": "所处位置", "original_text": "问题原文", "problem": "存在的问题",
              "error_type": "错误类型", "suggestion": "修改建议", "skill_used": "skill_used", "rule_ref": "规则依据"}
    items = []
    for finding in findings:
        item = {key: finding.get(key) or finding.get(alias) or "" for key, alias in fields.items()}
        if not item["problem"]:
            raise ValueError(f"{row['doc_id']}: finding 缺少 problem 或 存在的问题")
        items.append(item)
    return {"findings": items}


def job_ok(job):
    return job.get("status") == "completed" and job.get("parsed") and not job.get("error")


def score(reference, candidate, model_reference, judge):
    if reference is None:
        return {"status": "missing_reference"}
    if candidate is None:
        return {"status": "missing_candidate"}
    if model_reference and not job_ok(reference):
        return {"status": "reference_failed"}
    if not job_ok(candidate):
        return {"status": "candidate_failed"}
    hashes = reference.get("input_sha256"), candidate.get("input_sha256")
    if all(hashes) and hashes[0] != hashes[1]:
        return {"status": "different_input"}
    identity = "sha256" if all(hashes) else "doc_id_only"
    try:
        ref, pred = report(reference), report(candidate)
    except ValueError as exc:
        return {"status": "invalid_findings", "error": str(exc)}
    try:
        decision = judge.compare(ref, pred)
    except (ValueError, RuntimeError) as exc:
        return {"status": "judge_error", "input_alignment": identity, "error": str(exc)}
    g, n = len(ref["findings"]), len(pred["findings"])
    matches = issue_matches(decision["verdict"], g, n)
    fixed = sum(m["same_fix_effect"] and bool(ref["findings"][m["gt_index"]]["suggestion"].strip())
                and bool(pred["findings"][m["pred_index"]]["suggestion"].strip()) for m in matches)
    return {"status": "ok", "input_alignment": identity,
            "repair": repair_metrics(g, n, len(matches), fixed),
            "reference_count": len(ref["findings"]), "candidate_count": len(pred["findings"]),
            "source": decision["source"], "verdict": decision["verdict"]}


def summarize(rows):
    valid = [row for row in rows if row["status"] == "ok"]
    totals = sum_repairs([row["repair"] for row in valid])
    ref, pred, found, fixed = (totals[k] for k in ("G", "N", "M", "A"))
    precision, recall = divide(found, pred), divide(found, ref)
    return {"primary_metric": "repair_f1", **totals, "status_counts": dict(Counter(row["status"] for row in rows)),
            "judged_documents": len(valid), "union_documents": len(rows),
            "input_alignment": dict(Counter(row["input_alignment"] for row in valid)),
            "reference_findings": ref, "candidate_findings": pred,
            "matched_location_and_issue": found, "matched_issue_and_fix": fixed,
            "issue_precision_vs_reference": precision, "issue_recall_vs_reference": recall,
            "issue_f1_vs_reference": f1(precision, recall),
            "fix_coverage_vs_reference": divide(fixed, ref)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--teacher", type=Path, help="教师运行的具体 stamp 目录")
    group.add_argument("--gold", type=Path, help="人工标注 JSONL 或 JSON 数组")
    parser.add_argument("--candidate", type=Path, required=True, help="待评运行的具体 stamp 目录")
    parser.add_argument("--out", type=Path, required=True, help="输出 JSON 文件")
    args = parser.parse_args()
    if args.teacher:
        reference = load_jobs(args.teacher)
    else:
        reference = index_rows((row for _, row in dataset_records(args.gold)), args.gold)
    candidate = load_jobs(args.candidate)
    config = settings()["judge"]
    role = "参照是教师报告，衡量与教师的一致性。" if args.teacher else "参照是人工标注的整篇文档问题清单。"
    instructions = INSTRUCTIONS.replace("参照是 test 输入中的真实 GT。", role)
    judge = Judge(config, read_env("JUDGE_API_KEY"), instructions=instructions)
    details = {}
    for doc_id in sorted(reference.keys() | candidate.keys()):
        details[doc_id] = score(reference.get(doc_id), candidate.get(doc_id), bool(args.teacher), judge)
    write_json(args.out, {"reference_kind": "teacher_run" if args.teacher else "human_gold",
                          "reference": str(args.teacher or args.gold), "candidate": str(args.candidate),
                          "candidate_model_id": next(iter(candidate.values()))["model_id"],
                          "reference_model_id": next(iter(reference.values())).get("model_id"),
                          "judge_model": config["judge_model"], "judge_id": judge.judge_id,
                          "summary": summarize(details.values()),
                          "documents": details})
    print(args.out)


if __name__ == "__main__":
    main()
