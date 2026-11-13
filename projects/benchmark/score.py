"""Silver diagnostics and Gold scoring with the plan's paper CMCS formula."""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict

from .annotations import prediction_path
from .common import digest_json, output_root, path, read_jsonl, require_manifest, write_json
from .prepare import _meta, _reference


def _ratio(top: float, bottom: float):
    return top / bottom if bottom else None


def _f1(precision, recall):
    if precision is None or recall is None or precision + recall == 0:
        return None if precision is None or recall is None else 0.0
    return 2 * precision * recall / (precision + recall)


def silver(config: dict, manifest: dict) -> dict:
    out = output_root(config)
    reference_by_id = {
        str(_meta(row).get("sample_id")): _reference(row)
        for row in read_jsonl(path(config["paths"]["test"]))
    }
    def finding_key(quote, rule):
        def clean(value):
            return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or "")))
        return clean(quote), clean(rule)
    result = {}
    for model_id in config["inference"]["models"]:
        counts = defaultdict(int)
        by_skill = defaultdict(lambda: defaultdict(int))
        for item in manifest["l0"]:
            source = prediction_path(out, "l0", model_id, item["sample_id"])
            counts["expected"] += 1
            if not source.is_file():
                counts["missing"] += 1
                continue
            record = json.loads(source.read_text(encoding="utf-8"))
            group = by_skill[item["skill_id"]]
            group["attempted"] += 1
            counts["attempted"] += 1
            if record.get("status") != "completed":
                counts["request_failed"] += 1
                group["request_failed"] += 1
                continue
            counts["completed"] += 1
            group["completed"] += 1
            quality = record.get("quality") or {}
            for key in ("parse_ok", "schema_ok", "field_complete", "quote_grounded"):
                if quality.get(key):
                    counts[key] += 1
                    group[key] += 1
            if quality.get("has_finding") == item["reference_has_finding"]:
                counts["reference_status_agree"] += 1
                group["reference_status_agree"] += 1
            if not quality.get("has_finding"):
                counts["empty_output"] += 1
                group["empty_output"] += 1
            refs = Counter(
                finding_key(finding.get("问题原文"), finding.get("规则依据"))
                for finding in (reference_by_id[item["sample_id"]].get("findings") or [])
                if isinstance(finding, dict)
            )
            preds = Counter(finding_key(finding.get("quote"), finding.get("rule_evidence")) for finding in record.get("findings") or [])
            overlap = sum((refs & preds).values())
            counts["reference_findings"] += sum(refs.values())
            counts["predicted_findings"] += sum(preds.values())
            counts["exact_quote_rule_overlap"] += overlap
            group["reference_findings"] += sum(refs.values())
            group["predicted_findings"] += sum(preds.values())
            group["exact_quote_rule_overlap"] += overlap
        result[model_id] = {
            "counts": dict(counts),
            "rates_on_completed": {
                key: _ratio(counts[key], counts["completed"])
                for key in ("parse_ok", "schema_ok", "field_complete", "quote_grounded", "reference_status_agree", "empty_output")
            },
            "by_skill": {skill: dict(values) for skill, values in by_skill.items()},
            "exact_reference_quote_rule_precision": _ratio(counts["exact_quote_rule_overlap"], counts["predicted_findings"]),
            "exact_reference_quote_rule_recall": _ratio(counts["exact_quote_rule_overlap"], counts["reference_findings"]),
            "label": "silver_reference_diagnostics_not_expert_accuracy",
        }
    return result


def _gold_rows(source, layer: str) -> dict:
    rows = {}
    for row in read_jsonl(source):
        if row.get("layer") != layer:
            raise ValueError(f"{source}: layer 不一致")
        unit_id = row.get("unit_id")
        if not unit_id or unit_id in rows:
            raise ValueError(f"{source}: unit_id 缺失或重复")
        rows[unit_id] = row
    return rows


def _review_rows(source, blind_key_path) -> dict:
    if not source.is_file():
        return {}
    blind_key = json.loads(blind_key_path.read_text(encoding="utf-8"))
    rows = {}
    for row in read_jsonl(source):
        blind = blind_key.get(row.get("blind_id"))
        if not blind or blind["layer"] != row.get("layer") or blind["unit_id"] != row.get("unit_id"):
            raise ValueError("匿名核验表 blind_id 无法对应冻结映射")
        key = (row["layer"], row["unit_id"], blind["model_id"])
        if key in rows:
            raise ValueError(f"预测核验表重复：{key}")
        rows[key] = row
    return rows


def _validated_gold(row: dict) -> dict:
    issues = {}
    for issue in row.get("gold") or []:
        if issue.get("status") != "confirmed":
            raise ValueError(f"{row['unit_id']}: complete=true 时 Gold 必须全部 confirmed")
        gold_id = issue.get("gold_id")
        if not gold_id or gold_id in issues:
            raise ValueError(f"{row['unit_id']}: Gold ID 缺失或重复")
        if not all(str(issue.get(key) or "").strip() for key in ("section_number", "dimension", "error_type")):
            raise ValueError(f"{row['unit_id']}:{gold_id} 缺论文匹配三元组")
        issues[gold_id] = issue
    return issues


def _unit_score(gold_row: dict, review: dict, raw_prediction: dict) -> dict:
    unit_id = gold_row["unit_id"]
    gold = _validated_gold(gold_row)
    raw_findings = raw_prediction.get("findings") or []
    if review.get("prediction_sha256") != digest_json(raw_findings):
        raise ValueError(f"{unit_id}: 预测已变化，核验表失效")
    labels = review.get("predictions") or []
    if {item.get("pred_id") for item in labels} != {item.get("pred_id") for item in raw_findings} or len(labels) != len(raw_findings):
        raise ValueError(f"{unit_id}: 核验表与预测条数不一致")
    for label in labels:
        if label.get("validity") not in {"valid", "invalid", "uncertain"}:
            raise ValueError(f"{unit_id}:{label.get('pred_id')} 未核验 validity")
        if label.get("validity") == "valid" and not all(label.get(key) for key in ("section_number", "dimension", "error_type", "match_gold_id")):
            raise ValueError(f"{unit_id}:{label.get('pred_id')} 有效预测缺匹配信息")
        if label.get("match_gold_id") and label["match_gold_id"] not in gold:
            raise ValueError(f"{unit_id}:{label.get('pred_id')} 指向不存在的 Gold")
    if not gold and any(label.get("validity") == "valid" for label in labels):
        raise ValueError(f"{unit_id}: 确认无错误的单元却有 valid 预测，请修正 Gold 或标签")
    ranked = sorted(labels, key=lambda item: (
        item.get("validity") == "valid",
        bool(item.get("match_gold_id")) and item.get("section_number") == (gold.get(item.get("match_gold_id")) or {}).get("section_number"),
        bool(item.get("match_gold_id")) and item.get("dimension") == (gold.get(item.get("match_gold_id")) or {}).get("dimension"),
        bool(item.get("match_gold_id")) and item.get("error_type") == (gold.get(item.get("match_gold_id")) or {}).get("error_type"),
    ), reverse=True)
    used_gold = set()
    matched = []
    for label in ranked:
        gold_id = label.get("match_gold_id")
        if label["validity"] != "valid" or not gold_id or gold_id in used_gold:
            continue
        used_gold.add(gold_id)
        matched.append((label, gold[gold_id]))
    locations = sum(label["section_number"] == issue["section_number"] for label, issue in matched)
    skills = sum(label["section_number"] == issue["section_number"] and label["dimension"] == issue["dimension"] for label, issue in matched)
    diagnoses = sum(all(label[key] == issue[key] for key in ("section_number", "dimension", "error_type")) for label, issue in matched)
    accepted = failed = uncertain = 0
    for label, _ in matched:
        verdict = label.get("repair_verdict")
        if verdict == "PASS":
            accepted += 1
        elif verdict == "FAIL":
            failed += 1
        elif verdict == "UNCERTAIN":
            uncertain += 1
        else:
            raise ValueError(f"{unit_id}:{label['pred_id']} 已匹配预测缺修复三态判定")
    no_error_units = set(map(str, gold_row.get("no_error_units") or []))
    edited_units = {str(label.get("edited_unit")) for label in labels if label.get("edited_unit")}
    type_counts = defaultdict(lambda: {"g": 0, "D": 0, "A": 0})
    for issue in gold.values():
        type_counts[issue["error_type"]]["g"] += 1
    for label, issue in matched:
        if all(label[key] == issue[key] for key in ("section_number", "dimension", "error_type")):
            type_counts[issue["error_type"]]["D"] += 1
        if label["repair_verdict"] == "PASS":
            type_counts[issue["error_type"]]["A"] += 1
    return {
        "unit_id": unit_id, "cluster_id": str(gold_row.get("job_id") or gold_row.get("series_key") or unit_id),
        "skill_id": gold_row.get("skill_id") or "", "task_family": gold_row.get("task_family") or "",
        "g": len(gold), "p": len(labels), "L": locations, "S": skills, "D": diagnoses,
        "M": len(matched), "A": accepted, "R": failed, "U": uncertain,
        "invalid_predictions": sum(label["validity"] == "invalid" for label in labels),
        "uncertain_predictions": sum(label["validity"] == "uncertain" for label in labels),
        "clause_count": gold_row.get("clause_count"),
        "no_error_unit_count": len(no_error_units) if no_error_units else None,
        "unnecessary_edited_units": len(edited_units & no_error_units) if no_error_units else None,
        "by_error_type": dict(type_counts),
    }


def _aggregate(units: list[dict], params: dict, layer: str) -> dict:
    total = {key: sum(unit[key] for unit in units) for key in ("g", "p", "L", "S", "D", "M", "A", "R", "U", "invalid_predictions", "uncertain_predictions")}
    positive = [unit for unit in units if unit["g"] > 0]
    negative = [unit for unit in units if unit["g"] == 0]
    dp, dr = _ratio(total["D"], total["p"]), _ratio(total["D"], total["g"])
    cp, cc = _ratio(total["A"], total["p"]), _ratio(total["A"], total["g"])
    result = {
        "unit": "document" if layer == "l2" else "bounded_skill_sample",
        "units_scored": len(units), "positive_units": len(positive), "confirmed_negative_units": len(negative),
        "counts": total,
        "location_recall": _ratio(total["L"], total["g"]),
        "skill_recall": _ratio(total["S"], total["g"]),
        "diagnosis_precision": dp, "diagnosis_recall": dr, "diagnosis_f1": _f1(dp, dr),
        "correction_precision": cp, "corrected_coverage": cc, "correction_f1": _f1(cp, cc),
        "conditional_acceptance_rate": _ratio(total["A"], total["M"]),
        "repair_failure_rate": _ratio(total["R"], total["A"] + total["R"]),
        "uncertain_rate": _ratio(total["U"], total["M"]),
        "document_false_alarm_rate": _ratio(sum(unit["invalid_predictions"] > 0 for unit in negative), len(negative)) if layer == "l2" else None,
        "negative_units_with_uncertain_predictions": sum(unit["uncertain_predictions"] > 0 for unit in negative),
    }
    clauses = [unit for unit in units if isinstance(unit["clause_count"], int) and unit["clause_count"] > 0]
    result["false_findings_per_1000_clauses"] = _ratio(1000 * sum(unit["invalid_predictions"] for unit in clauses), sum(unit["clause_count"] for unit in clauses))
    no_error = [unit for unit in units if unit["no_error_unit_count"] is not None]
    result["unnecessary_edit_rate"] = _ratio(sum(unit["unnecessary_edited_units"] for unit in no_error), sum(unit["no_error_unit_count"] for unit in no_error))
    if positive:
        result["dmtr"] = {str(k): _ratio(sum(unit["D"] >= k for unit in positive), len(positive)) for k in params["dmtr_k"]}
        result["dcr"] = {str(tau): _ratio(sum(unit["D"] / unit["g"] >= tau for unit in positive), len(positive)) for tau in params["dcr_tau"]}
    else:
        result["dmtr"], result["dcr"] = {}, {}
    if total["g"]:
        lam, alpha, beta = params["lambda"], params["alpha"], params["beta"]
        result["paper_cmcs"] = sum(
            unit["g"] * (unit["D"] / unit["g"]) * math.exp(-lam * (1 - unit["D"] / unit["g"]))
            * (1 - alpha * max(unit["p"] - unit["D"], 0) / (max(unit["p"] - unit["D"], 0) + beta))
            for unit in positive
        ) / total["g"]
        lam, alpha, beta = params["repair_lambda"], params["repair_alpha"], params["repair_beta"]
        result["repair_cmcs_extension"] = sum(
            unit["g"] * (unit["A"] / unit["g"]) * math.exp(-lam * (1 - unit["A"] / unit["g"]))
            * (1 - alpha * max(unit["p"] - unit["A"], 0) / (max(unit["p"] - unit["A"], 0) + beta))
            for unit in positive
        ) / total["g"]
    else:
        result["paper_cmcs"] = None
        result["repair_cmcs_extension"] = None
    if layer != "l2":
        result["paper_cmcs_label"] = "sample_unit_adaptation_not_paper_document_result"
        result["dmtr_label"] = "sample_unit_adaptation_not_paper_document_result"
    return result


def _paired_ci(units_by_model: dict, params: dict, layer: str) -> dict:
    base = {row["unit_id"]: row for row in units_by_model["base"]}
    sft = {row["unit_id"]: row for row in units_by_model["sft"]}
    shared = sorted(set(base) & set(sft))
    metrics = ("diagnosis_recall", "diagnosis_precision", "paper_cmcs", "corrected_coverage", "correction_precision")
    if len(shared) < 2:
        return {"paired_units": len(shared), "point_delta": {}, "intervals": {}}
    base_point = _aggregate([base[unit_id] for unit_id in shared], params, layer)
    sft_point = _aggregate([sft[unit_id] for unit_id in shared], params, layer)
    point_delta = {metric: sft_point[metric] - base_point[metric] if sft_point[metric] is not None and base_point[metric] is not None else None for metric in metrics}
    clusters = defaultdict(list)
    for unit_id in shared:
        clusters[base[unit_id]["cluster_id"]].append(unit_id)
    keys = list(clusters)
    if len(keys) < 2:
        return {"paired_units": len(shared), "clusters": len(keys), "point_delta": point_delta, "intervals": {}}
    rng = random.Random(params["bootstrap_seed"])
    values = defaultdict(list)
    for _ in range(params["bootstrap_resamples"]):
        sampled = [unit_id for _ in keys for unit_id in clusters[rng.choice(keys)]]
        a = _aggregate([base[unit_id] for unit_id in sampled], params, layer)
        b = _aggregate([sft[unit_id] for unit_id in sampled], params, layer)
        for metric in metrics:
            if a[metric] is not None and b[metric] is not None:
                values[metric].append(b[metric] - a[metric])
    intervals = {}
    for metric, numbers in values.items():
        numbers.sort()
        if numbers:
            intervals[metric] = [numbers[int(0.025 * (len(numbers) - 1))], numbers[int(0.975 * (len(numbers) - 1))]]
    return {"paired_units": len(shared), "clusters": len(keys), "point_delta": point_delta, "intervals": intervals}


def gold_score(config: dict, manifest: dict, layer: str) -> dict:
    out = output_root(config)
    gold_rows = _gold_rows(out / "annotations" / f"{layer}_gold.jsonl", layer)
    reviews = _review_rows(out / "annotations" / "prediction_review.jsonl", out / "annotations" / "blind_key.json")
    selected = manifest["l1_sample_ids"] if layer == "l1" else manifest["l2_candidate_doc_ids"]
    units_by_model = {model_id: [] for model_id in config["inference"]["models"]}
    pending = defaultdict(int)
    for unit_id in selected:
        gold = gold_rows.get(unit_id)
        if not gold or gold.get("complete") is not True:
            pending["gold_incomplete"] += 1
            continue
        ready = {}
        for model_id in config["inference"]["models"]:
            review = reviews.get((layer, unit_id, model_id))
            if not review or review.get("reviewed") is not True:
                pending[f"{model_id}_review_incomplete"] += 1
                continue
            source_layer = "l0" if layer == "l1" else "l2"
            prediction_source = prediction_path(out, source_layer, model_id, unit_id)
            if not prediction_source.is_file():
                pending[f"{model_id}_prediction_missing"] += 1
                continue
            raw = json.loads(prediction_source.read_text(encoding="utf-8"))
            if raw.get("status") != "completed":
                pending[f"{model_id}_prediction_failed"] += 1
                continue
            ready[model_id] = (review, raw)
        if len(ready) != len(config["inference"]["models"]):
            pending["not_three_way_complete"] += 1
            continue
        for model_id, (review, raw) in ready.items():
            units_by_model[model_id].append(_unit_score(gold, review, raw))
    scores = {model_id: _aggregate(units, config["metrics"], layer) for model_id, units in units_by_model.items()}
    strata = {}
    for model_id, units in units_by_model.items():
        by_skill, by_family, by_type = defaultdict(list), defaultdict(list), defaultdict(lambda: {"g": 0, "D": 0, "A": 0})
        for unit in units:
            if unit["skill_id"]:
                by_skill[unit["skill_id"]].append(unit)
            if unit["task_family"]:
                by_family[unit["task_family"]].append(unit)
            for error_type, counts in unit["by_error_type"].items():
                for key in ("g", "D", "A"):
                    by_type[error_type][key] += counts[key]
        strata[model_id] = {
            "by_skill": {key: _aggregate(group, config["metrics"], layer) for key, group in by_skill.items()},
            "by_task_family": {key: _aggregate(group, config["metrics"], layer) for key, group in by_family.items()},
            "by_error_type": {key: dict(value, diagnosis_recall=_ratio(value["D"], value["g"]), corrected_coverage=_ratio(value["A"], value["g"])) for key, value in by_type.items()},
        }
    paired = _paired_ci(units_by_model, config["metrics"], layer)
    detail = [dict(row, model_id=model_id) for model_id, units in units_by_model.items() for row in units]
    return {"layer": layer, "scores": scores, "strata": strata, "base_to_sft_bootstrap_95ci": paired, "pending": dict(pending), "per_unit": detail}


def runtime(config: dict, manifest: dict) -> dict:
    out = output_root(config)
    result = {}
    for layer, unit_ids in (("l0", [item["sample_id"] for item in manifest["l0"]]), ("l2", manifest["l2_candidate_doc_ids"])):
        result[layer] = {}
        for model_id in config["inference"]["models"]:
            prices = (config.get("pricing_per_million_tokens") or {}).get(model_id) or {}
            completed, failed, latency, input_tokens, output_tokens, agent_tokens = 0, 0, [], 0, 0, 0
            for unit_id in unit_ids:
                source = prediction_path(out, layer, model_id, unit_id)
                if not source.is_file():
                    continue
                row = json.loads(source.read_text(encoding="utf-8"))
                if row.get("status") != "completed":
                    failed += 1
                    continue
                completed += 1
                if isinstance(row.get("latency_seconds"), (int, float)):
                    latency.append(row["latency_seconds"])
                usage = row.get("usage") or {}
                input_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                output_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                agent_tokens += int(usage.get("llm_tokens") or 0)
            cost = None
            if layer == "l0" and prices.get("input") is not None and prices.get("output") is not None:
                cost = (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000
            elif layer == "l2" and prices.get("agent_total") is not None and agent_tokens:
                cost = agent_tokens * prices["agent_total"] / 1_000_000
            latency.sort()
            result[layer][model_id] = {
                "expected": len(unit_ids), "completed": completed, "failed": failed,
                "missing": len(unit_ids) - completed - failed,
                "latency_p50_seconds": latency[int(0.5 * (len(latency) - 1))] if latency else None,
                "latency_p90_seconds": latency[int(0.9 * (len(latency) - 1))] if latency else None,
                "input_tokens": input_tokens, "output_tokens": output_tokens,
                "agent_llm_tokens_reported": agent_tokens,
                "estimated_cost": cost,
                "cost_note": "L2 仅在 Agent 报告总 token 且配置总 token 单价时估算；不含 VL/其他工具费用。",
            }
    return result


def score(config: dict) -> None:
    manifest = require_manifest(config)
    out = output_root(config) / "scores"
    l0 = silver(config, manifest)
    l1 = gold_score(config, manifest, "l1")
    l2 = gold_score(config, manifest, "l2")
    operations = runtime(config, manifest)
    write_json(out / "l0_silver.json", l0)
    write_json(out / "l1_gold.json", l1)
    write_json(out / "l2_gold.json", l2)
    write_json(out / "runtime.json", operations)
    lines = [
        f"# Benchmark {config['version']}", "",
        "L0 是银标参考诊断，不是专家准确率。L1 使用片段单位适配公式；L2 仅对完整文档 Gold 使用论文原式 CMCS/DMTR。", "",
        "| 层 | 模型 | 已计分单元 | Diagnosis Recall | CMCS | Corrected Coverage | Correction Precision |", 
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    def show(value):
        return "N/A" if value is None else f"{value:.4f}"
    for layer, result in (("L1 片段适配", l1), ("L2 文档原式", l2)):
        for model_id, metrics in result["scores"].items():
            lines.append(f"| {layer} | {model_id} | {metrics['units_scored']} | {show(metrics['diagnosis_recall'])} | {show(metrics['paper_cmcs'])} | {show(metrics['corrected_coverage'])} | {show(metrics['correction_precision'])} |")
    lines += ["", "缺失和未核验数量见 l1_gold.json、l2_gold.json；分子分母和逐单元结果也保存在这些文件中。", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"评分结果：{out}")
