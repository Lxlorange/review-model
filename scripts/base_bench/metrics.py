# -*- coding: utf-8 -*-
"""从审查结果计算可复核的量化指标。没有专家金标时不编造精确率。"""

import re
from collections import defaultdict

CLAUSE_NUMBER = re.compile(r"第\s*[0-9０-９]+(?:\.[0-9０-９]+)*\s*[条章]")
TASK_OF_SKILL = {
    "01_essential_elements": "规范性审查",
    "02_structure_numbering": "规范性审查",
    "03_document_title": "规范性审查",
    "04_scope": "规范性审查",
    "05_normative_references": "规范性审查",
    "06_terms_definitions": "规范性审查",
    "07_main_text_elements": "规范性审查",
    "08_clause_types": "语言表达",
    "09_references_citations": "内部一致性",
    "10_annexes": "规范性审查",
    "11_figures": "内部一致性",
    "12_tables": "内部一致性",
    "13_values_formulas": "规范性审查",
    "14_notes_examples_footnotes": "规范性审查",
}
ABSENT_IF_MISSING = {
    "10_annexes": r"附录\s*[A-ZＡ-Ｚ]",
    "11_figures": r"图\s*[A-ZＡ-Ｚ]?\s*\d",
    "12_tables": r"表\s*[A-ZＡ-Ｚ]?\s*\d",
    "14_notes_examples_footnotes": r"(?:^|\n)\s*注\s*[:：\d]",
}


def _norm(text):
    return re.sub(r"\s+", "", text or "")


def _field(finding, *keys):
    for key in keys:
        value = finding.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _quote(finding):
    return _field(finding, "original_text", "quote", "original_text_verbatim")


def _location(finding):
    return _field(finding, "chapter", "location")


def _quote_in_doc(quote, document):
    needle = _norm(quote)
    if len(needle) < 4:
        return False
    return needle in _norm(document)


def _complete(finding):
    return all([
        _location(finding),
        _quote(finding),
        _field(finding, "problem"),
        _field(finding, "suggestion"),
    ])


def _percentile(values, ratio):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * ratio)))
    return round(ordered[index], 3)


def _gold_hit(finding, gold_items):
    quote = _norm(_quote(finding))
    for item in gold_items:
        needle = _norm(item.get("quote"))
        if len(needle) >= 4 and (needle in quote or quote in needle):
            return item
    return None


def summarize(documents, jobs, skill_names, gold=None, reference_id=None):
    by_doc = {doc.doc_id: doc for doc in documents}
    grouped = defaultdict(list)
    for job in jobs:
        grouped[(job["model_id"], job["doc_id"])].append(job)

    models = []
    per_model = {}
    for (model_id, _), rows in grouped.items():
        if model_id not in per_model:
            per_model[model_id] = rows
            models.append(model_id)
        else:
            per_model[model_id].extend(rows)

    model_reports = {}
    for model_id in models:
        rows = per_model[model_id]
        docs = {row["doc_id"] for row in rows}
        covered = defaultdict(set)
        finding_n = grounded = complete = clause_leaks = 0
        absent_cases = absent_false = 0
        errors = leaked = 0
        latencies = []
        prompt_tokens = completion_tokens = 0
        by_skill = {name: {"jobs": 0, "findings": 0, "grounded": 0, "errors": 0} for name in skill_names}
        by_task = defaultdict(lambda: {"findings": 0, "grounded": 0})
        for row in rows:
            covered[row["doc_id"]].add(row["skill"])
            latencies.append(row["latency_s"])
            prompt_tokens += row["usage"].get("prompt_tokens", 0)
            completion_tokens += row["usage"].get("completion_tokens", 0)
            skill_stat = by_skill[row["skill"]]
            skill_stat["jobs"] += 1
            if row["error"]:
                errors += 1
                skill_stat["errors"] += 1
            if row["thinking_leaked"]:
                leaked += 1
            doc_entry = by_doc.get(row["doc_id"])
            document = doc_entry.text if doc_entry else ""
            pattern = ABSENT_IF_MISSING.get(row["skill"])
            topic_missing = bool(pattern) and re.search(pattern, document) is None
            if topic_missing:
                absent_cases += 1
                if row["findings"]:
                    absent_false += 1
            task_name = TASK_OF_SKILL.get(row["skill"], "规范性审查")
            for finding in row["findings"]:
                if not isinstance(finding, dict):
                    continue
                finding_n += 1
                skill_stat["findings"] += 1
                by_task[task_name]["findings"] += 1
                if _quote_in_doc(_quote(finding), document):
                    grounded += 1
                    skill_stat["grounded"] += 1
                    by_task[task_name]["grounded"] += 1
                if _complete(finding):
                    complete += 1
                blob = f"{finding.get('problem', '')}{finding.get('suggestion', '')}"
                if CLAUSE_NUMBER.search(blob):
                    clause_leaks += 1
        skill_cover = []
        for doc_id in docs:
            hit = len(covered[doc_id] & set(skill_names))
            skill_cover.append(hit / len(skill_names))
        parsed = sum(1 for row in rows if row["parsed"])
        model_reports[model_id] = {
            "jobs": len(rows),
            "documents": len(docs),
            "skill_coverage": _rate(sum(skill_cover), len(skill_cover)),
            "parse_rate": _rate(parsed, len(rows)),
            "error_rate": _rate(errors, len(rows)),
            "thinking_leak_rate": _rate(leaked, len(rows)),
            "findings": finding_n,
            "grounding_rate": _rate(grounded, finding_n),
            "field_complete_rate": _rate(complete, finding_n),
            "clause_number_leak_rate": _rate(clause_leaks, finding_n),
            "absent_false_alarm_rate": _rate(absent_false, absent_cases),
            "latency_p50_s": _percentile(latencies, 0.5),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "by_skill": by_skill,
            "by_task": dict(by_task),
            "is_reference": model_id == reference_id,
            "gold": _gold_scores(rows, by_doc, gold, model_id) if gold else None,
        }
    agreement = _agreement(jobs, models, reference_id)
    per_model_jaccard = agreement.get("per_model") or {}
    for model_id in model_reports:
        model_reports[model_id]["jaccard_vs_reference"] = per_model_jaccard.get(model_id)
    return {
        "models": model_reports,
        "agreement": agreement,
    }


def _gold_scores(rows, by_doc, gold, model_id):
    """gold: {doc_id: [{"quote": "...", "skill": "..."}]}"""
    tp = fp = fn = 0
    for row in rows:
        items = [item for item in gold.get(row["doc_id"], []) if item.get("skill") in (None, "", row["skill"])]
        doc_entry = by_doc.get(row["doc_id"])
        document = doc_entry.text if doc_entry else ""
        matched = set()
        for finding in row["findings"]:
            if not isinstance(finding, dict):
                continue
            if not _quote_in_doc(_quote(finding), document):
                fp += 1
                continue
            hit = _gold_hit(finding, items)
            if hit:
                matched.add(id(hit))
                tp += 1
            else:
                fp += 1
        fn += len(items) - len(matched)
    return {
        "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _jaccard(a, b):
    """两模型某篇文档上的引用原文重合度。双方都为空时无交集可算，返回 None 跳过。"""
    union = len(a | b)
    if not union:
        return None
    return len(a & b) / union


def _agreement(jobs, models, reference_id=None):
    """模型间引用原文重合度。有参照模型时算各候选与参照的 Jaccard，否则两两对称。"""
    bucket = defaultdict(lambda: defaultdict(set))
    for job in jobs:
        quotes = {_norm(_quote(item)) for item in job["findings"] if isinstance(item, dict)}
        quotes.discard("")
        bucket[job["doc_id"]][job["model_id"]].update(quotes)
    if reference_id:
        per_model = defaultdict(list)
        for per_doc in bucket.values():
            ref = per_doc.get(reference_id)
            if ref is None:
                continue
            for name, cand in per_doc.items():
                if name == reference_id:
                    continue
                score = _jaccard(cand, ref)
                if score is not None:
                    per_model[name].append(score)
        averaged = {name: round(sum(v) / len(v), 4) for name, v in per_model.items() if v}
        overall = round(sum(averaged.values()) / len(averaged), 4) if averaged else None
        return {"mean_jaccard": overall, "reference": reference_id, "per_model": averaged}
    scores = []
    for per_doc in bucket.values():
        names = [name for name in models if name in per_doc]
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                score = _jaccard(per_doc[names[left]], per_doc[names[right]])
                if score is not None:
                    scores.append(score)
    return {"mean_jaccard": round(sum(scores) / len(scores), 4) if scores else None}


def _rate(num, den):
    if not den:
        return None
    return round(num / den, 4)
