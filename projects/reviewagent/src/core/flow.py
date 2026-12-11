"""单文档审查编排。"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core import index as index_mod
from core.passes import add_layer, dedupe_findings, subtract_layer, visual_request
from core.report import to_eval_rows, write_report
from core.source import ROOT, parse_source, sha256_of
from core.segments import split


def review_one(source: Path, run_dir: Path, args, *, doc_id=None) -> dict:
    started = time.perf_counter()
    doc_id = doc_id or source.stem
    work = run_dir / "work" / doc_id
    outputs = run_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)

    from core.trace import Trace
    from core import vision
    trace = Trace(work / "trace.jsonl")
    trace.write("input", doc_id=doc_id, path=str(source.resolve()), parse_only=args.no_model,
                verify=args.verify, use_judge=args.judge)
    paged_source = source.suffix.lower() in (".docx", ".pdf")
    if not args.no_model and paged_source:
        ready, reason = vision.available(source)
        trace.write("vision_preflight", source=source, available=ready, reason=reason)
        if not ready:
            return {"input": str(source), "trace": str(trace.path), "status": "failed", "error": f"视觉核验未就绪：{reason}"}

    try:
        doc, parsed_path = parse_source(source, work, trace=trace)
        trace.write("parse_output", parsed_text=parsed_path, rendered_pdf=doc.rendered_pdf)
        if not args.no_model and source.suffix.lower() == ".docx" and not doc.rendered_pdf:
            raise RuntimeError("未取得 DOCX 核验用 PDF。" + "；".join(doc.notes))
    except Exception as exc:  # noqa: BLE001
        trace.write("parse_error", source=source, error=str(exc))
        return {"input": str(source), "trace": str(trace.path), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:300]}

    run_id = sha256_of(source)[:12] + "-" + datetime.now(
        timezone(timedelta(hours=8))).strftime("%y%m%d%H%M")
    try:
        rows, segments, records, stats = review_document(doc, doc_id, source, work, trace, run_id,
                                                         parse_only=args.no_model, verify=args.verify,
                                                         use_judge=args.judge)
    except Exception as exc:
        trace.write("review_error", error=str(exc))
        return {"trace": str(trace.path), "doc_id": doc_id, "input": str(source), "status": "failed", "error": str(exc),
                "parser_notes": doc.notes}
    report_path = outputs / f"{doc_id}_审查报告.md"
    write_report(report_path, source, rows, doc.notes, records, args.no_model, trace=trace)

    out_path = outputs / f"{doc_id}.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {**stats, "doc_id": doc_id, "input": str(source), "input_sha256": sha256_of(source),
               "output": str(out_path), "report": str(report_path), "parsed_text": str(parsed_path),
               "trace": str(trace.path), "latency_s": round(time.perf_counter() - started, 1)}
    trace.write("done", **{k: v for k, v in summary.items() if k != "trace"})
    return summary


def review_document(doc, doc_id, source, work, trace, run_id, *, parse_only=False, verify=True, use_judge=False):
    from core import vision
    paged_source = source.suffix.lower() in (".docx", ".pdf")
    parsed = trace.write("parsed_document", doc_id=doc_id, run_id=run_id, input=source, output=doc)
    segments = split(doc, 3000)
    trace.write("segments", input_step=parsed, max_chars=3000, count=len(segments), output=segments)
    if not segments and not parse_only:
        raise ValueError("解析未产生可审查的原文单元")

    # split 已为每段挂载所有启用的 Skill。此处只记录覆盖范围。
    pairs = sum(len(seg.skills) for seg in segments)
    routing = {"mode": "full", "policy": "parse_only" if parse_only else "full",
               "baseline_pairs": pairs, "selected_pairs": pairs, "calls": 0,
               "prompt_tokens": 0, "completion_tokens": 0, "fallback_segments": 0}
    trace.write("routing", **routing, assignments={s.segment_id: s.skills for s in segments})
    doc_index = index_mod.build(doc)
    trace.write("index", definitions=len(doc_index.definitions),
                references=len(doc_index.references), input_step=parsed, output=doc_index)

    # 索引只作上下文：给模型提供全篇章节/图表清单，不自己出 finding。
    # 确定性规则例外太多（缩略语、术语出现次数等），全部交给模型判断。
    visual_requests = []
    additions, add_stats = add_layer(doc, segments, not parse_only, doc_index, trace, visual_requests)

    trace.write("add_output", enabled=not parse_only, findings=additions, requests=visual_requests, stats=add_stats)
    vision_stats = {"status": "parse_only", "available": False, "requests": 0,
                    "calls": 0, "errors": 0, "inconclusive": 0, "skipped": 0, "findings": 0}
    records = []
    vision_source = Path(doc.rendered_pdf) if doc.rendered_pdf else source

    def check_pages(requests):
        request_step = trace.write("vision_requests", source=vision_source, input=requests)
        result = vision.run(vision_source, work / "render", requests, trace)
        trace.write("vision_output", input_step=request_step, output=result)
        records.extend(result["records"])
        for key in ("requests", "calls", "errors", "inconclusive", "skipped"):
            vision_stats[key] += result[key]
        vision_stats["findings"] += len(result["findings"])
        return result["findings"]

    if not parse_only:
        visual_findings = check_pages(visual_requests)
        outcomes = {vision.request_key(record): record for record in records}
        by_anchor = {}
        for record in records:
            if record.get("char_end") is not None:
                key = (record["skill"], record["rule"], record["char_start"], record["char_end"])
                by_anchor.setdefault(key, []).append(record)
        for item in additions:
            request = item.pop("_visual_request", None)
            key = (item["skill_used"], str(item.get("规则依据") or ""), item["char_offset"], item["char_end"])
            related = [outcomes[vision.request_key(request)]] if request else by_anchor.get(key, [])
            if not related:
                continue
            incomplete = [r for r in related if r["status"] != "checked"]
            if incomplete:
                item.update(verify_status="unverified",
                            verification={"note": "；".join(r["observation"] for r in incomplete)})
            else:
                pages = sorted({page for r in related for page in r["pages"]})
                item.update(page=related[0]["page"], visual_pages=pages,
                            visual_evidence="\n".join(f"{r['question']}　{r['observation']}" for r in related))
        additions.extend(visual_findings)
    judge = None
    if use_judge:
        sys.path.insert(0, str(ROOT / "projects/tools"))
        from semantic_judge import Judge
        judge = Judge(trace=trace)
    trace.write("dedup_input", input=additions, semantic=use_judge)
    additions, dedup_dropped = dedupe_findings(additions, judge=judge, trace=trace)
    if judge is not None:
        judge.finish()
    trace.write("add_total", output=additions, count=len(additions), dedup_dropped=dedup_dropped)

    pending = []
    kept, sub_stats = subtract_layer(additions, doc, verify, trace, doc_index, pending)
    trace.write("verify_pass", enabled=verify, kept=kept, pending=pending, stats=sub_stats)
    if pending:
        requests = []
        for item, need in pending:
            start = item["char_offset"]
            owner = next(seg for seg in segments if seg.char_start <= start < seg.char_end)
            request = visual_request(doc, [owner], {**need, "segment_id": owner.segment_id,
                                     "quote": item["问题原文"], "规则依据": item.get("规则依据")},
                                     item["skill_used"], known_span=(start, item["char_end"], item["locate_status"]))
            request["claim"] = str(item.get("存在的问题") or "")
            if "evidence" in request:
                request["evidence"] += "\n待复核主张（须自行核实）：" + str(item.get("存在的问题") or "")
            requests.append(request)
        # 对原候选完成裁定。视觉模型可以证实或推翻规则前提，即使它自身没有报告违规。
        before = len(records)
        check_pages(requests)
        observed = {vision.request_key(record): record for record in records[before:]}
        candidates = []
        for (item, _), request in zip(pending, requests):
            record = observed[vision.request_key(request)]
            if record["status"] == "checked":
                item.update(page=record["page"], visual_pages=record["pages"], visual_evidence=record["observation"])
                candidates.append(item)
            else:
                item.update(verify_status="unverified", verification={"note": record["observation"]})
                sub_stats["unverified"] += 1
                kept.append(item)
        trace.write("verify_after_vision", input=candidates)
        final_items, final_stats = subtract_layer(candidates, doc, True, trace, doc_index)
        kept.extend(final_items)
        for key, value in final_stats.items():
            sub_stats[key] += value
        kept, extra = dedupe_findings(kept, trace=trace)
        dedup_dropped += extra
    if not parse_only:
        vision_stats["available"] = paged_source
        vision_stats["status"] = ("failed" if vision_stats["errors"] else
                                  "inconclusive" if vision_stats["inconclusive"] else
                                  "completed" if records else "not_requested")
        trace.write("vision", **vision_stats)
    trace.write("subtract", output=kept, kept=len(kept), **sub_stats)

    rows = to_eval_rows(doc, doc_id, segments, kept, run_id, records=records,
                        incomplete_segments=set(add_stats.get("incomplete_segments", [])),
                        parse_only=parse_only)
    trace.write("structured_rows", output=rows)
    stats = {
        "page_graph_nodes": len(doc.page_nodes),
        "chars": len(doc.text),
        "degraded": doc.degraded,
        "segments": len(segments),
        "headings": len(doc.headings()),
        "rendered_pdf": doc.rendered_pdf,
        "parser_notes": doc.notes,
        "headings_with_pdf_label": sum(bool(block.display_label) for block in doc.headings()),
        "headings_with_pdf_location": sum(bool(block.page_regions) for block in doc.headings()),
        "routing": routing,
        "routed_skills": sorted({skill for segment in segments for skill in segment.skills}),
        "tables": len(doc.tables()),
        "parsed_sha256": doc.sha256,
        "index_definitions": len(doc_index.definitions),
        "findings_before_verify": len(additions),
        "findings_after_verify": len(kept),
        "add_stats": add_stats,
        "dedup_dropped": dedup_dropped,
        "sub_stats": sub_stats,
        "vision": vision_stats,
    }
    # 视觉是补充通道：它失败不影响已完成的初审与复核结果
    errors = add_stats["errors"] + sub_stats["errors"]
    if errors:
        stats.update(status="failed", error=f"有 {errors} 次审查执行失败，详见 {trace.path}")
    elif vision_stats["errors"]:
        stats.update(status="partial", error=f"视觉核验有 {vision_stats['errors']} 次失败，文本审查结果有效")
    return rows, segments, records, stats
