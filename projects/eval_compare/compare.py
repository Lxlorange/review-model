# -*- coding: utf-8 -*-
"""把基线模型报告和生产摘要对比，输出问题集匹配分数与预期微调后目标。

    cd projects/eval_compare
    python compare.py --limit 5 --stats
    python compare.py --model-dir data/runs/eval/qwen/<stamp>/qwen3.8-27b

生产参考：data/inputs/prod_review/summaries_train/*.md
模型结果：<model-dir>/<doc_id>.job.json 或 <doc_id>.md
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT.parents[1]
TRAIN = ROOT / "data/inputs/prod_review/splits/train_306.jsonl"
PRODUCTION = ROOT / "data/inputs/prod_review/summaries_train"
SUMMARY_ITEMS = ROOT / "data/inputs/prod_review/summary_items_train.jsonl"
DOCS = ROOT / "data/inputs/prod_review/docs/train"
OUT = ROOT / "data/runs/eval/compare"
DEFAULT_THRESHOLD = 0.55
DEFAULT_TARGET = {
    "precision": 0.80,
    "recall": 0.85,
    "f1": 0.82,
    "grounding_rate": 0.95,
    "field_complete_rate": 0.95,
    "empty_rate": 0.05,
}

FIELD = re.compile(r"(?m)^-\s+\*\*(.+?)\*\*[：:]\s*(.*)$")
HEAD = re.compile(r"(?m)^####\s+(.+)$")


def _norm(text):
    return re.sub(r"\s+", "", text or "")


def _bigrams(text):
    text = _norm(text)
    return {text[i:i + 2] for i in range(len(text) - 1)} if len(text) >= 2 else set()


def _similar(a, b):
    left, right = _bigrams(a), _bigrams(b)
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _f1(precision, recall):
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


CONFIDENCE_RANK = {"unknown": 0, "low": 1, "medium": 2, "high": 3}


def _normalize_finding(f):
    """job.json 的 original_text/review_confidence 映射到对比字段。"""
    return {
        "title": f.get("title") or f.get("problem") or "",
        "chapter": f.get("chapter") or "",
        "quote": f.get("quote") or f.get("original_text") or f.get("original_text_verbatim") or "",
        "problem": f.get("problem") or f.get("title") or "",
        "suggestion": f.get("suggestion") or "",
        "confidence": f.get("confidence") or f.get("review_confidence") or "",
        "note": f.get("note") or f.get("review_note") or "",
        "skill_used": f.get("skill_used") or "",
    }


def parse_md(path):
    path = Path(path)
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    if "详细问题清单" not in text:
        return []
    body = text.split("详细问题清单", 1)[1]
    blocks = re.split(r"(?m)^####\s+", body)[1:]
    findings = []
    for block in blocks:
        lines = block.splitlines()
        title = lines[0].strip() if lines else ""
        fields = {m.group(1).strip(): m.group(2).strip() for m in FIELD.finditer(block)}
        findings.append({
            "title": title,
            "chapter": fields.get("所处章节", ""),
            "quote": fields.get("问题原文", ""),
            "problem": fields.get("存在的问题", title),
            "suggestion": fields.get("修改建议", ""),
            "confidence": fields.get("置信度", ""),
            "note": fields.get("复核说明", ""),
        })
    return findings


def parse_job(path):
    path = Path(path)
    if not path.is_file():
        return [], {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], {}
    return [_normalize_finding(f) for f in (data.get("findings") or [])], data


def parse_summary_items(path):
    by_doc = defaultdict(list)
    for line in Path(path).open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        by_doc[row.get("doc_id")].append({
            "title": row.get("problem") or "",
            "chapter": row.get("chapter") or "",
            "quote": "",
            "problem": row.get("problem") or "",
            "suggestion": "",
            "confidence": "",
            "note": "",
        })
    return by_doc


def load_split(path, limit=0, only_doc=""):
    rows = []
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    if only_doc:
        rows = [row for row in rows if row.get("doc_id") == only_doc]
    if limit:
        rows = rows[:limit]
    return rows


def _score(prod, model, threshold):
    pq, mq = _norm(prod.get("quote")), _norm(model.get("quote"))
    if pq and mq and (pq in mq or mq in pq):
        return 1.0
    score = 0.0
    if pq and mq:
        score = max(score, _similar(pq, mq))
    score = max(score, _similar(prod.get("problem"), model.get("problem")))
    pc, mc = _norm(prod.get("chapter")), _norm(model.get("chapter"))
    if pc and pc == mc and _similar(prod.get("problem"), model.get("problem")) >= 0.4:
        score = max(score, 0.85)
    return score if score >= threshold else 0.0


def match_findings(prod, model, threshold):
    pairs = []
    for i, left in enumerate(prod):
        for j, right in enumerate(model):
            score = _score(left, right, threshold)
            if score:
                pairs.append((score, i, j))
    pairs.sort(reverse=True)
    used_left, used_right, matched = set(), set(), []
    for score, i, j in pairs:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        matched.append({"score": round(score, 4), "prod": i, "model": j})
    return matched


def _quote_in_doc(quote, doc_text):
    needle = _norm(quote)
    return len(needle) >= 4 and needle in _norm(doc_text)


def _complete(finding):
    return all(str(finding.get(key) or "").strip() for key in ("chapter", "quote", "problem", "suggestion"))


def _safe_div(a, b):
    return a / b if b else 0.0


def evaluate(rows, production_dir, summary_items, docs_dir, model_dir, threshold, min_confidence="all"):
    per_doc = []
    by_skill = Counter()
    by_skill_matched = Counter()
    min_rank = CONFIDENCE_RANK.get(min_confidence, 0)
    for row in rows:
        doc_id = row["doc_id"]
        prod = parse_md(Path(production_dir) / f"{doc_id}.md") or summary_items.get(doc_id, [])
        findings, job = parse_job(Path(model_dir) / f"{doc_id}.job.json")
        if not findings:
            findings = parse_md(Path(model_dir) / f"{doc_id}.md")
        if min_rank:
            findings = [
                f for f in findings
                if CONFIDENCE_RANK.get(str(f.get("confidence") or "").lower().split()[-1], 0) >= min_rank
            ]
        doc_path = Path(docs_dir) / f"{doc_id}.txt"
        doc_text = doc_path.read_text(encoding="utf-8", errors="replace") if doc_path.is_file() else ""
        matched = match_findings(prod, findings, threshold)
        precision = _safe_div(len(matched), len(findings))
        recall = _safe_div(len(matched), len(prod))
        grounding = _safe_div(sum(1 for item in findings if _quote_in_doc(item.get("quote"), doc_text)), len(findings))
        complete = _safe_div(sum(1 for item in findings if _complete(item)), len(findings))
        for item in findings:
            skill = str(item.get("skill_used") or "unknown")
            by_skill[skill] += 1
        for pair in matched:
            item = findings[pair["model"]]
            by_skill_matched[str(item.get("skill_used") or "unknown")] += 1
        per_doc.append({
            "doc_id": doc_id,
            "prod": len(prod),
            "model": len(findings),
            "matched": len(matched),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(_f1(precision, recall), 4),
            "grounding_rate": round(grounding, 4),
            "field_complete_rate": round(complete, 4),
            "empty": 0 if findings else 1,
            "error": 1 if job.get("error") or job.get("status") not in (None, "completed") else 0,
            "status": job.get("status") or "",
        })
    prod_total = sum(item["prod"] for item in per_doc)
    model_total = sum(item["model"] for item in per_doc)
    matched_total = sum(item["matched"] for item in per_doc)
    precision = _safe_div(matched_total, model_total)
    recall = _safe_div(matched_total, prod_total)
    overall = {
        "docs": len(per_doc),
        "production_findings": prod_total,
        "model_findings": model_total,
        "matched": matched_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_f1(precision, recall), 4),
        "grounding_rate": round(_safe_div(sum(item["grounding_rate"] * item["model"] for item in per_doc), model_total), 4),
        "field_complete_rate": round(_safe_div(sum(item["field_complete_rate"] * item["model"] for item in per_doc), model_total), 4),
        "empty_rate": round(_safe_div(sum(item["empty"] for item in per_doc), len(per_doc)), 4),
        "error_rate": round(_safe_div(sum(item["error"] for item in per_doc), len(per_doc)), 4),
    }
    skills = {
        skill: {
            "findings": count,
            "matched": by_skill_matched.get(skill, 0),
            "precision": round(_safe_div(by_skill_matched.get(skill, 0), count), 4),
        }
        for skill, count in by_skill.most_common()
    }
    return {"overall": overall, "by_doc": per_doc, "by_skill": skills}


def expected_scores(overall, target):
    payload = {}
    for key in ("precision", "recall", "f1", "grounding_rate", "field_complete_rate", "empty_rate"):
        base = overall.get(key, 0.0)
        goal = target.get(key, 0.0)
        payload[key] = {
            "baseline": base,
            "target": goal,
            "gap": round(goal - base, 4),
            "note": "target, not measured",
        }
    return payload


def _write(out, report, expected, html=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps({"metrics": report, "expected": expected}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    overall = report["overall"]
    lines = [
        "# 基线 vs Production 问题集对比",
        "",
        f"- 文档：{overall['docs']}",
        f"- Production findings：{overall['production_findings']}",
        f"- 模型 findings：{overall['model_findings']}",
        f"- 匹配：{overall['matched']}",
        f"- precision：{overall['precision']:.4f}",
        f"- recall：{overall['recall']:.4f}",
        f"- f1：{overall['f1']:.4f}",
        f"- 原文可回溯率：{overall['grounding_rate']:.4f}",
        f"- 字段齐全率：{overall['field_complete_rate']:.4f}",
        f"- 空结果率：{overall['empty_rate']:.4f}",
        f"- 错误率：{overall['error_rate']:.4f}",
        "",
        "## 预期微调后（target，不是实测）",
        "",
        "| 指标 | 基线 | 目标 | 差距 |",
        "|---|---:|---:|---:|",
    ]
    for key, item in expected.items():
        lines.append(f"| {key} | {item['baseline']:.4f} | {item['target']:.4f} | {item['gap']:+.4f} |")
    lines += ["", "## 按 Skill", "", "| Skill | findings | matched | precision |", "|---|---:|---:|---:|"]
    for skill, item in report.get("by_skill", {}).items():
        lines.append(f"| {skill} | {item['findings']} | {item['matched']} | {item['precision']:.4f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["doc_id", "prod", "model", "matched", "precision", "recall", "f1",
                  "grounding_rate", "field_complete_rate", "empty", "error", "status"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["by_doc"]:
            writer.writerow({key: row.get(key, "") for key in fields})

    if html:
        body = "\n".join(f"<tr><td>{key}</td><td>{item['baseline']:.4f}</td><td>{item['target']:.4f}</td><td>{item['gap']:+.4f}</td></tr>" for key, item in expected.items())
        html_text = f"""<!doctype html><meta charset="utf-8"><title>基线对比</title>
<h1>基线 vs Production</h1>
<p>docs={overall['docs']} prod={overall['production_findings']} model={overall['model_findings']} matched={overall['matched']}</p>
<p>P={overall['precision']:.4f} R={overall['recall']:.4f} F1={overall['f1']:.4f}</p>
<table border="1"><tr><th>指标</th><th>基线</th><th>目标</th><th>差距</th></tr>{body}</table>"""
        (out / "report.html").write_text(html_text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="基线模型 vs Production 问题集评分")
    parser.add_argument("--split", default=str(TRAIN))
    parser.add_argument("--production", default=str(PRODUCTION))
    parser.add_argument("--summary-items", default=str(SUMMARY_ITEMS))
    parser.add_argument("--docs", default=str(DOCS))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-confidence", choices=("all", "low", "medium", "high"), default="all",
                        help="只统计不低于该置信度的模型 findings；旧 production 已过滤 low")
    parser.add_argument("--expected", default="", help="目标 JSON；留空用内置 target")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--doc", default="")
    parser.add_argument("--html", action="store_true")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = load_split(args.split, args.limit, args.doc)
    summary_items = parse_summary_items(args.summary_items)
    target = json.loads(Path(args.expected).read_text(encoding="utf-8")) if args.expected else DEFAULT_TARGET
    if args.dry_run:
        print(f"docs={len(rows)} model_dir={args.model_dir}")
        for row in rows[:10]:
            print(row["doc_id"])
        return
    report = evaluate(rows, args.production, summary_items, args.docs, args.model_dir,
                      args.threshold, args.min_confidence)
    expected = expected_scores(report["overall"], target)
    if args.stats:
        print(json.dumps({"metrics": report["overall"], "expected": expected}, ensure_ascii=False, indent=2))
    _write(args.out, report, expected, html=args.html)
    print(f"metrics -> {Path(args.out) / 'metrics.json'}")
    print(f"report  -> {Path(args.out) / 'report.md'}")
    print(f"summary -> {Path(args.out) / 'summary.csv'}")


if __name__ == "__main__":
    main()
