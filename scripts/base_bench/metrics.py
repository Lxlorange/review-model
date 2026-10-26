# -*- coding: utf-8 -*-
"""从完整审查结果计算可复核的指标。生产报告作为对照参考，不是专家金标。"""

import re
from collections import defaultdict
from pathlib import Path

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
SKILL_RE = re.compile(r"(?:0[1-9]|1[0-4])_[a-z0-9_]+")
_REPORT_FIELD = re.compile(r"^- \*\*(.+?)\*\*[：:]\s*(.*)$")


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


def _bigrams(text):
    norm = _norm(text)
    return {norm[i:i + 2] for i in range(len(norm) - 1)} if len(norm) >= 2 else set()


def _similar(a, b):
    """字符二元组包含率。表格金标只有问题描述，没有原文，只能按描述近似匹配。"""
    left, right = _bigrams(a), _bigrams(b)
    if not left or not right:
        return False
    return len(left & right) / min(len(left), len(right)) >= 0.5


def _gold_hit(finding, gold_items):
    quote = _norm(_quote(finding))
    problem = _field(finding, "problem")
    for item in gold_items:
        needle = _norm(item.get("quote"))
        if len(needle) >= 4 and (needle in quote or quote in needle):
            return item
        if _similar(problem, item.get("problem") or item.get("quote") or ""):
            return item
    return None


def _skills_in_finding(finding):
    return set(SKILL_RE.findall(str(finding.get("skill_used") or "")))


def _requested(row, skill_names):
    names = set(row.get("skills_requested") or []) & set(skill_names)
    if names:
        return names
    for finding in row.get("findings") or []:
        if isinstance(finding, dict):
            names.update(_skills_in_finding(finding))
    return names & set(skill_names)


def _has_tool(row, name):
    return name in (row.get("tools") or [])


def load_production_gold(report_dir, doc_ids):
    """生产报告就是金标。按文档 id 读取「问题原文」。"""
    root = Path(report_dir)
    gold = {}
    if not root.is_dir():
        return gold
    wanted = set(doc_ids)
    for path in root.glob("*.md"):
        if path.stem not in wanted:
            continue
        items = _parse_report(path.read_text(encoding="utf-8", errors="replace"))
        if items:
            gold[path.stem] = items
    return gold


def _parse_report(text):
    """生产报告有两种格式：#### 小节，或「问题清单」表格。都要能读。"""
    items = []
    for chunk in re.split(r"\n(?=#### \d+\. )", text):
        if not chunk.startswith("####"):
            continue
        fields = {}
        for line in chunk.splitlines():
            matched = _REPORT_FIELD.match(line.strip())
            if matched:
                fields[matched.group(1)] = matched.group(2).strip()
        quote = fields.get("问题原文", "")
        if len(_norm(quote)) < 4:
            continue
        items.append(
            {
                "quote": quote,
                "problem": fields.get("存在的问题", ""),
                "chapter": fields.get("所处章节", ""),
            }
        )
    if items:
        return items
    return _parse_tables(text)


def _parse_tables(text):
    """读「| # | 章节 | 问题 | ... |」问题清单。表格报告没有原文列，用问题列做匹配。"""
    items = []
    header = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            header = None
            continue
        if not line.startswith("|"):
            header = None
            continue
        cells = [cell.strip().strip("*").strip() for cell in line.strip("|").split("|")]
        if not cells:
            continue
        if header is None:
            if cells[0] == "#" and any("问题" in cell for cell in cells):
                header = cells
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        if not cells[0].isdigit():
            continue

        def column(*names):
            for name in names:
                for index, title in enumerate(header):
                    if name in title and index < len(cells):
                        return cells[index]
            return ""

        quote = column("问题原文", "问题简述", "问题描述", "问题")
        if len(_norm(quote)) < 4:
            continue
        items.append(
            {
                "quote": quote,
                "problem": quote,
                "chapter": column("章节", "位置"),
            }
        )
    return items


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
        finding_n = grounded = complete = clause_leaks = 0
        reviewed = visual = located = 0
        absent_cases = absent_false = 0
        errors = leaked = 0
        parallel_n = coverage_n = supplement_n = 0
        latencies = []
        prompt_tokens = completion_tokens = vl_tokens = 0
        by_skill = {name: {"jobs": 0, "findings": 0, "grounded": 0, "errors": 0} for name in skill_names}
        by_task = defaultdict(lambda: {"findings": 0, "grounded": 0})
        skill_cover = []
        for row in rows:
            requested = _requested(row, skill_names)
            skill_cover.append(len(requested) / len(skill_names) if skill_names else 0)
            for name in requested:
                by_skill[name]["jobs"] += 1
            latencies.append(row["latency_s"])
            usage = row.get("usage") or {}
            prompt_tokens += usage.get("prompt_tokens", 0)
            completion_tokens += usage.get("completion_tokens", 0)
            vl_tokens += usage.get("vl_tokens", 0)
            if row["error"]:
                errors += 1
            if row["thinking_leaked"]:
                leaked += 1
            if _has_tool(row, "run_subagents_parallel"):
                parallel_n += 1
            if _has_tool(row, "assess_coverage"):
                coverage_n += 1
            if _has_tool(row, "supplement_review"):
                supplement_n += 1
            doc_entry = by_doc.get(row["doc_id"])
            document = doc_entry.text if doc_entry else ""
            present = set()
            for finding in row["findings"]:
                if not isinstance(finding, dict):
                    continue
                present.update(_skills_in_finding(finding))
            for name, pattern in ABSENT_IF_MISSING.items():
                if re.search(pattern, document):
                    continue
                absent_cases += 1
                if name in present:
                    absent_false += 1
            for finding in row["findings"]:
                if not isinstance(finding, dict):
                    continue
                finding_n += 1
                names = _skills_in_finding(finding) or set()
                hit_ground = _quote_in_doc(_quote(finding), document)
                if finding.get("review_confidence"):
                    reviewed += 1
                if finding.get("vl_confidence") or finding.get("vl_note"):
                    visual += 1
                if finding.get("location"):
                    located += 1
                if hit_ground:
                    grounded += 1
                if _complete(finding):
                    complete += 1
                blob = f"{finding.get('problem', '')}{finding.get('suggestion', '')}"
                if CLAUSE_NUMBER.search(blob):
                    clause_leaks += 1
                for name in names:
                    if name not in by_skill:
                        continue
                    by_skill[name]["findings"] += 1
                    task_name = TASK_OF_SKILL.get(name, "规范性审查")
                    by_task[task_name]["findings"] += 1
                    if hit_ground:
                        by_skill[name]["grounded"] += 1
                        by_task[task_name]["grounded"] += 1
        parsed = sum(1 for row in rows if row["parsed"])
        model_reports[model_id] = {
            "jobs": len(rows),
            "documents": len(docs),
            "skill_coverage": _rate(sum(skill_cover), len(skill_cover)),
            "parallel_rate": _rate(parallel_n, len(rows)),
            "coverage_check_rate": _rate(coverage_n, len(rows)),
            "supplement_rate": _rate(supplement_n, len(rows)),
            "parse_rate": _rate(parsed, len(rows)),
            "error_rate": _rate(errors, len(rows)),
            "thinking_leak_rate": _rate(leaked, len(rows)),
            "findings": finding_n,
            "grounding_rate": _rate(grounded, finding_n),
            "field_complete_rate": _rate(complete, finding_n),
            "clause_number_leak_rate": _rate(clause_leaks, finding_n),
            "review_rate": _rate(reviewed, finding_n),
            "vision_rate": _rate(visual, finding_n),
            "location_rate": _rate(located, finding_n),
            "absent_false_alarm_rate": _rate(absent_false, absent_cases),
            "latency_p50_s": _percentile(latencies, 0.5),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "vl_tokens": vl_tokens,
            "by_skill": by_skill,
            "by_task": dict(by_task),
            "is_reference": model_id == reference_id,
            "gold": _gold_scores(rows, by_doc, gold) if gold else None,
        }
    agreement = _agreement(jobs, models, reference_id)
    per_model_jaccard = agreement.get("per_model") or {}
    for model_id in model_reports:
        model_reports[model_id]["jaccard_vs_reference"] = per_model_jaccard.get(model_id)
    return {
        "models": model_reports,
        "agreement": agreement,
    }


def _gold_scores(rows, by_doc, gold):
    """gold: {doc_id: [{"quote": "..."}]}，来自已有生产报告。"""
    tp = fp = fn = 0
    used = 0
    for row in rows:
        items = gold.get(row["doc_id"]) or []
        if not items:
            continue
        used += 1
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
        "documents": used,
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
