"""将同一份审查结果写成结构化行及 Markdown 报告。"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from core.skill_store import SKILL_DIR


def confirmed(item):
    return (item.get("verify_status") in ("verified", "vision_checked")
            and (item.get("locate_status") in ("exact", "partial") or
                 (item.get("locate_status") == "object" and item.get("source") == "vision"
                  and bool(item.get("object_id")) and bool(item.get("visual_evidence")))))


def to_eval_rows(doc, doc_id: str, segments, findings, run_id: str, *, records=(),
                 incomplete_segments=(), parse_only=False) -> list[dict]:
    """转成 test_*.jsonl 同构的行。一个审查单元一行。"""
    by_segment: dict[str, list[dict]] = {}
    for item in findings:
        offset = int(item.get("char_offset") or 0)
        if item.get("locate_status") in ("exact", "partial") and item.get("char_end") is not None:
            end = item["char_end"]
            page = doc.page_for(offset, end)
            if page:
                item["page"] = page
            evidence = doc.layout_context(offset, end)
            if evidence:
                item["layout_evidence"] = evidence
        owner = None
        for segment in segments:
            if segment.char_start <= offset < max(segment.char_end,
                                                  segment.char_start + 1):
                owner = segment
                break
        if owner is None and segments:
            owner = min(segments, key=lambda s: abs(s.char_start - offset))
        key = owner.segment_id if owner else "seg_0"
        by_segment.setdefault(key, []).append(item)

    rows = []
    for number, segment in enumerate(segments, 1):
        items = by_segment.get(segment.segment_id, [])
        findings_json = [{
            "判断": "违规" if confirmed(item) else "待确认",
            "所处位置": segment.heading or segment.segment_id,
            "问题原文": str(item.get("问题原文") or ""),
            "存在的问题": str(item.get("存在的问题") or ""),
            "修改建议": str(item.get("修改建议") or ""),
            "错误类型": str(item.get("错误类型") or item.get("error_type") or ""),
            "严重程度": str(item.get("严重程度") or item.get("severity") or ""),
            "规则依据": str(item.get("规则依据") or ""),
            "skill_used": str(item.get("skill_used") or ""),
            "char_offset": None if item.get("locate_status") == "object" else item.get("char_offset"),
            "char_end": item.get("char_end"),
            "source": item.get("source") or "model",
            "locate_status": item.get("locate_status") or "",
            "skill_source": item.get("skill_source") or "",
            "verify_status": item.get("verify_status") or "",
            "verification": item.get("verification"),
            **{key: item[key] for key in ("trace_id", "object_id", "page", "layout_evidence", "visual_evidence", "visual_pages") if key in item},
        } for item in items]
        checks = [r for r in records if segment.segment_id in
                  ([r["segment_id"]] if r.get("segment_id") else r.get("segments", []))]
        incomplete = segment.segment_id in incomplete_segments or any(
            r["status"] in ("insufficient_evidence", "error", "not_requested") for r in checks)
        unresolved = any(not confirmed(f) for f in findings_json)
        if parse_only or not segment.skills:
            outcome = "未审查"
        elif incomplete or unresolved:
            outcome = "待确认"
        else:
            outcome = "违规" if findings_json else "合规"
        prediction = {
            "checks": [{"检查项": segment.heading or segment.segment_id,
                        "结果": outcome}],
            "visual_checks": checks,
            "findings": findings_json,
        }
        rows.append({
            "run_id": run_id,
            "sample_id": f"{doc_id}:{segment.segment_id}",
            "source_line": number,
            "meta": json.dumps({
                "sample_id": f"{doc_id}:{segment.segment_id}",
                "job_id": doc_id,
                "split": "test",
                "skill_id": ",".join(segment.skills),
                "rule_ids": [],
                "label": outcome,
                "negative_type": ("positive" if outcome == "违规" else
                                  "compliant" if outcome == "合规" else "unknown"),
                "char_start": segment.char_start,
                "char_end": segment.char_end,
                "heading": segment.heading,
                "kind": segment.kind,
                "degraded": doc.degraded,
            }, ensure_ascii=False),
            "prediction": json.dumps(prediction, ensure_ascii=False),
            "prediction_json": prediction,
            "generation_status": "partial" if incomplete else "ok",
            "prompt_tokens": None,
            "completion_tokens": None,
            "finish_reason": "stop",
        })
    return rows


CONFIDENCE = {"high": "🟢 high", "low": "🔴 low", "unknown": "⚪ unknown"}


def _inline(value):
    return " ".join(str(value or "").splitlines()).strip()


def _skill_names():
    names = {}
    for path in SKILL_DIR.glob("[0-9][0-9]_*.md"):
        with path.open(encoding="utf-8") as handle:
            title = handle.readline().strip()
        names[path.stem] = title.removeprefix("# GB/T 1.1-2020 ").removesuffix("审查")
    return names


def _report_data(rows):
    # 保持原文章节顺序。相同规则、缺陷及整改等级可合并，各处原文和建议仍分别保留。
    groups = defaultdict(list)
    dimensions = set()
    incomplete = set()
    for row in rows:
        meta = row["meta"]
        if isinstance(meta, str):
            meta = json.loads(meta)
        skills = set(filter(None, meta.get("skill_id", "").split(",")))
        prediction = row["prediction_json"]
        dimensions.update(skills)
        if row.get("generation_status") != "ok" or prediction["checks"][0]["结果"] == "未审查":
            incomplete.update(skills)
        for item in sorted(prediction["findings"], key=lambda f: f.get("char_offset") or 0):
            skill = item.get("skill_used") or "未归类"
            dimensions.add(skill)
            confidence = "high" if confirmed(item) else "unknown"
            severity = _inline(item.get("严重程度"))
            category = _inline(item.get("错误类型"))
            key = (skill, item.get("规则依据"), category or _inline(item.get("存在的问题")),
                   severity, confidence)
            groups[key].append(item)
    return groups, sorted(dimensions), incomplete


def _detail(template, number, items, confidence):
    def collect(field):
        values = [_inline(item.get(field)) for item in items]
        return "；".join(dict.fromkeys(v for v in values if v))

    locations, quotes, observations = [], [], []
    for item in items:
        location = _inline(item.get("所处位置")) or "章节待确认"
        if item.get("page"):
            location += f"（PDF 第 {item['page']} 页）"
        quote = _inline(item.get("问题原文"))
        if item.get("object_id"):
            location += " · " + _inline(item["object_id"])
        locations.append(location)
        quotes.append(quote or "无文字引文，见页面对象")
        note = (item.get("verification") or {}).get("note")
        if not note:
            note = f"定位 {item.get('locate_status') or '未知'}，复核 {item.get('verify_status') or '未执行'}"
        observations.append(_inline(note))
        for field, label in (("规则依据", "依据"), ("visual_evidence", "视觉观察"),
                             ("layout_evidence", "版面旁证")):
            if item.get(field):
                observations.append(f"{label}：{_inline(item[field])}")
    problem = collect("存在的问题")
    title = collect("错误类型") or _inline(items[0].get("存在的问题"))
    suggestion = collect("修改建议") or "待补充具体修改建议"
    fields = {"1": str(number), "问题简述": title, "章条号": "；".join(dict.fromkeys(locations)),
              "原始写法": "；".join(f"{loc}：{q}" for loc, q in zip(locations, quotes))
                         if len(items) > 1 else quotes[0],
              "违反了什么规则": problem, "应改成什么": suggestion,
              "具体缺陷类别；不可用 Skill 名代替": collect("错误类型") or "待核定",
              "high/low/unknown": CONFIDENCE[confidence],
              "复核意见": "；".join(dict.fromkeys(observations))}
    rendered = re.sub(r"\{([^{}]+)\}", lambda match: fields[match[1]],
                      template.replace("🟢/🔴/⚪ ", ""))
    return rendered, f"第 {number} 项 {title} — {suggestion}"


def write_report(path, source, rows, notes, records, parse_only, *, trace=None):
    template = (SKILL_DIR / "00_report_template.md").read_text(encoding="utf-8")
    block = template.split("```markdown\n", 1)[1].split("\n```", 1)[0]
    header, overview, dimension, details, actions = block.strip().split("\n\n---\n\n")
    groups, skills, incomplete = _report_data(rows)
    names = _skill_names()
    dimensions = "、".join(names.get(s, s) for s in skills) if not parse_only else ""
    header = header.format_map({"文件名": _inline(source.name),
                                "日期": datetime.now(timezone(timedelta(hours=8))).date().isoformat(),
                                "模型名": "未调用" if parse_only else os.getenv("MODEL_NAME") or "未记录",
                                "涉及的 skill 列表": dimensions or "未审查"})
    confidence_counts = Counter()
    per_skill = Counter()
    severe = set()
    priority = defaultdict(list)
    ungraded = []
    detail_lines = []
    example = "#### " + details.split("\n#### ", 1)[1]
    for number, ((skill, _, _, severity, confidence), items) in enumerate(groups.items(), 1):
        confidence_counts[confidence] += 1
        per_skill[skill] += 1
        rendered, action = _detail(example, number, items, confidence)
        detail_lines.append(rendered)
        if confidence != "high" or severity not in ("严重", "一般", "建议"):
            ungraded.append(str(number))
        else:
            priority[severity].append(action)
            if severity == "严重":
                severe.add(skill)

    conclusion = (f"本次审查确认 {confidence_counts['high']} 项问题，"
                  f"另有 {len(groups) - confidence_counts['high']} 项待核实。")
    if parse_only or not rows or not skills:
        conclusion = "仅完成文档解析，尚无审查结论。"
    elif incomplete:
        conclusion += "部分审查单元执行不完整。"
    summary = [overview.splitlines()[0], "", conclusion, "", "| 置信度 | 数量 |", "|--------|-----:|"]
    summary.extend(f"| {label} | {confidence_counts[key]} |" for key, label in CONFIDENCE.items())
    summary.append(f"| **合计** | **{len(groups)}** |")
    for note in notes:
        summary.append(f"\n> 解析说明：{_inline(note)}")
    for record in records:
        pages = "、".join(map(str, record.get("pages", ()))) or "未定位"
        summary.append(f"\n> 视觉核验（{record['status']}，页 {pages}）："
                       f"{_inline(record.get('question'))} {_inline(record.get('observation'))}")

    table = dimension.splitlines()[:4]
    for skill in skills:
        if parse_only:
            rating = "未审查"
        elif skill in severe:
            rating = "❌"
        elif per_skill[skill] or skill in incomplete:
            rating = "⚠️"
        else:
            rating = "✅"
        table.append(f"| {names.get(skill, skill)} | {per_skill[skill]} | {rating} |")
    if not skills:
        table.append("| 未审查 | 0 | — |")
    detail_text = details.splitlines()[0] + "\n\n" + ("\n\n".join(detail_lines) or "无。")
    action_lines = [actions.splitlines()[0]]
    if ungraded:
        action_lines.extend(["", "第 " + "、".join(ungraded) + " 项需先核实问题或整改等级。"])
    headings = [line for line in actions.splitlines() if line.startswith("### ")]
    for heading, level in zip(headings, ("严重", "一般", "建议")):
        action_lines.extend(["", heading, ""])
        action_lines.extend([f"{i}. {value}" for i, value in enumerate(priority[level], 1)] or ["无。"])
    sections = (header, "\n".join(summary), "\n".join(table), detail_text, "\n".join(action_lines))
    markdown = "\n\n---\n\n".join(sections) + "\n"
    path.write_text(markdown, encoding="utf-8")
    if trace is not None:
        trace.write("report_rendered", template=SKILL_DIR / "00_report_template.md", path=path,
                    report_findings={number: [item.get("trace_id") for item in items]
                                     for number, items in enumerate(groups.values(), 1)},
                    output=markdown)
