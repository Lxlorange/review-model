"""Reference-relative diagnosis and repair metrics for L1."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .judge import validate


def divide(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def repair_metrics(g, n, m, a):
    if not 0 <= a <= m <= min(g, n):
        raise ValueError(f"修复计数无效: G={g}, N={n}, M={m}, A={a}")
    return {"G": g, "N": n, "M": m, "A": a,
            "repair_precision": divide(a, n), "repair_recall": divide(a, g),
            "repair_f1": divide(2 * a, n + g),
            "location_recall": divide(m, g), "location_f1": divide(2 * m, n + g),
            "car": divide(a, m), "unlocated_reference": g - m,
            "located_without_repair": m - a, "unmatched_predictions": n - m}


def sum_repairs(rows):
    g = n = m = a = 0
    for row in rows:
        g += row["G"]
        n += row["N"]
        m += row["M"]
        a += row["A"]
    return repair_metrics(g, n, m, a)


def issue_matches(verdict, g, n):
    checked = validate(dict(verdict), g, n)
    return [match for match in checked["matches"] if match["same_location_issue"]]


def counts(row: dict[str, Any]) -> dict[str, int]:
    """One-to-one match counts; a repair may pass despite a wrong type label."""
    if row["judge_status"] != "ok":
        raise ValueError("只能统计有效裁判行")
    same_issue = issue_matches(row["verdict"], row["gt_findings"], row["prediction_findings"])
    diagnosis = [match for match in same_issue if match["same_error_type"]]
    repaired = [match for match in same_issue if match["same_fix_effect"]]
    return {
        "g": int(row["gt_findings"]),
        "p": int(row["prediction_findings"]),
        "M": len(same_issue),
        "D": len(diagnosis),
        "A": len(repaired),
    }


def summary(rows: list[dict[str, Any]], parameters: dict[str, Any]) -> dict[str, Any]:
    lam = float(parameters["cmcs_lambda"])
    alpha = float(parameters["cmcs_alpha"])
    beta = float(parameters["cmcs_beta"])
    if lam < 0 or not 0 <= alpha <= 1 or beta <= 0:
        raise ValueError("CMCS 参数要求 lambda>=0、0<=alpha<=1、beta>0")
    valid = [row for row in rows if row["judge_status"] == "ok"]
    per_unit = [counts(row) for row in valid]
    g = sum(item["g"] for item in per_unit)
    p = sum(item["p"] for item in per_unit)
    d = sum(item["D"] for item in per_unit)
    m = sum(item["M"] for item in per_unit)
    a = sum(item["A"] for item in per_unit)
    positive = [item for item in per_unit if item["g"] > 0]
    cmcs_sum = 0.0
    for item in positive:
        recall = item["D"] / item["g"]
        false_predictions = max(item["p"] - item["D"], 0)
        penalty = 1 - alpha * false_predictions / (false_predictions + beta)
        cmcs_sum += item["g"] * recall * math.exp(-lam * (1 - recall)) * penalty
    dp, dr = divide(d, p), divide(d, g)
    cp, cc = divide(a, p), divide(a, g)
    negative = [item for item in per_unit if item["g"] == 0]
    status = Counter(row["judge_status"] for row in rows)
    return {
        "metric_name": "repair_f1", **repair_metrics(g, p, m, a),
        "unit": "test_question",
        "reference": "test_jsonl_assistant",
        "total_units": len(rows), "judged_units": len(valid),
        "judge_coverage": divide(len(valid), len(rows)),
        "status_counts": dict(sorted(status.items())),
        "reference_findings": g, "predicted_findings": p,
        "matched_issues": m, "strict_diagnoses": d, "accepted_repairs": a,
        "diagnosis_precision": dp, "diagnosis_recall": dr,
        "diagnosis_f1": f1(dp, dr),
        "correction_precision": cp, "corrected_coverage": cc,
        "correction_f1": divide(2 * a, p + g), "conditional_acceptance_rate": divide(a, m),
        "cmcs_l1_gt": divide(cmcs_sum, g),
        "positive_units": len(positive), "negative_units": len(negative),
        "negative_reference_alarm_rate": divide(
            sum(item["p"] > 0 for item in negative), len(negative)),
        "cmcs_parameters": {"lambda": lam, "alpha": alpha, "beta": beta},
    }