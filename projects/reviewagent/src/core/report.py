"""将同一份审查结果写成结构化行及 Markdown 报告。"""

from __future__ import annotations

import json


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
            "规则依据": str(item.get("规则依据") or ""),
            "skill_used": str(item.get("skill_used") or ""),
            "char_offset": None if item.get("locate_status") == "object" else item.get("char_offset"),
            "char_end": item.get("char_end"),
            "source": item.get("source") or "model",
            "locate_status": item.get("locate_status") or "",
            "skill_source": item.get("skill_source") or "",
            "verify_status": item.get("verify_status") or "",
            "verification": item.get("verification"),
            **{key: item[key] for key in ("object_id", "page", "layout_evidence", "visual_evidence", "visual_pages") if key in item},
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


def write_report(path, source, rows, notes, records, parse_only):
    predictions = [r["prediction_json"] for r in rows]
    findings = [f for p in predictions for f in p["findings"]]
    checked = [f for f in findings if confirmed(f)]
    pending = [f for f in findings if f not in checked]
    partial = [r["sample_id"] for r in rows if r["prediction_json"]["checks"][0]["结果"] == "待确认"]
    skipped = sum(p["checks"][0]["结果"] == "未审查" for p in predictions)
    lines = ["# GB/T 1.1-2020 标准符合性审查报告", "", source.name, "", "## 总体结论", ""]
    if parse_only:
        lines.append("仅完成文档解析。")
    else:
        lines.append(f"已确认违规 {len(checked)} 项，未复核或定位待确认的候选 {len(pending)} 项。"
                     f"证据或执行不完整的单元 {len(partial)} 个，未审查单元 {skipped} 个。")
    for title, group in (("详细问题清单", checked), ("待确认候选", pending)):
        lines.extend(["", f"## {title}", ""])
        if not group:
            lines.append("无。")
        for i, f in enumerate(group, 1):
            location = f["所处位置"] + (f"（PDF 第 {f['page']} 页）" if f.get("page") else "")
            lines.extend([f"### {i}. {location}", "", f"- 规则依据　{f['规则依据']}",
                          (f"- 页面对象　{f['object_id']}" if f.get("object_id") else f"- 问题原文　{f['问题原文']}"), f"- 存在的问题　{f['存在的问题']}",
                          f"- 修改建议　{f['修改建议']}", f"- 定位 / 复核　{f['locate_status']} / {f['verify_status']}"])
            note = (f.get("verification") or {}).get("note")
            if note:
                lines.append(f"- 复核说明　{note}")
            for key, label in (("layout_evidence", "样式及版面旁证"), ("visual_evidence", "视觉观察")):
                if f.get(key):
                    lines.extend(["", f"{label}", "", str(f[key])])
            lines.append("")
    lines.extend(["", "## 视觉核验记录", ""])
    if not records:
        lines.append("未执行视觉调用。" if parse_only else "无视觉核验请求。")
    for r in records:
        pages = "、".join(map(str, r.get("pages", []))) or "未定位"
        status = {"checked": "核验完成", "insufficient_evidence": "证据不足", "error": "执行失败", "not_requested": "请求未执行"}[r["status"]]
        lines.extend([f"- {status} · {r.get('rule') or r.get('skill', '')} · 页 {pages} · "
                      f"「{r.get('object_id') or r.get('quote', '')}」 {r.get('question', '')}　{r['observation']}"])
    if notes or partial:
        lines.extend(["", "## 解析与审查范围", ""])
        lines.extend("- " + note for note in notes)
        if partial:
            lines.append("- 待确认单元　" + "、".join(partial))
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
