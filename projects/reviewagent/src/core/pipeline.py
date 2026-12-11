"""为评估运行器适配公共审查流程和结果格式。"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core.document import plain_document
from core.flow import review_document
from core.report import confirmed, write_report
from core.segmenter import segments_to_json
from core.trace import Trace


def data_dir() -> Path:
    return Path(os.environ["DATA_DIR"])


def _dirs() -> tuple[Path, Path, Path, Path]:
    base = data_dir()
    uploads, tasks, reports, traces = (base / "uploads", base / "tasks",
                                       base / "reports", base / "traces")
    for directory in (uploads, tasks, reports, traces):
        directory.mkdir(parents=True, exist_ok=True)
    return uploads, tasks, reports, traces


def _eval_findings(rows, content):
    findings = []
    for row in rows:
        for item in row["prediction_json"]["findings"]:
            start, end = item["char_offset"], item["char_end"]
            quote = item["问题原文"]
            verification = item.get("verification") or {}
            findings.append({
                "finding_id": f"f{len(findings) + 1}", "trace_id": item.get("trace_id"), "chapter": item["所处位置"],
                "original_text": quote, "original_text_verbatim": quote,
                "error_type": item["错误类型"], "severity": item["严重程度"],
                "problem": item["存在的问题"], "suggestion": item["修改建议"],
                "rule_ref": item["规则依据"], "skill_used": item["skill_used"],
                "source": item["source"], "char_offset": start, "char_end": end,
                "grounded": end is not None and bool(quote) and content[start:end] == quote,
                "verify_status": item["verify_status"], "locate_status": item["locate_status"],
                "review_confidence": "high" if confirmed(item) else "unknown",
                "review_note": verification.get("note", ""),
                "suggestion_minimal": verification.get("suggestion_minimal"),
            })
    return findings


def review(job_id: str, file_name: str, file_content: str) -> dict[str, Any]:
    """返回结构化结果；由 agent_job 落盘。"""
    started = time.perf_counter()
    uploads, tasks, reports, traces = _dirs()
    upload_path = uploads / f"{job_id}.txt"
    upload_path.write_bytes(file_content.encode("utf-8"))
    trace = Trace(traces / f"{job_id}.jsonl")
    trace.write("input", file_name=file_name, chars=len(file_content),
                upload=str(upload_path))

    try:
        doc = plain_document(file_content, str(upload_path))
        rows, segments, records, summary = review_document(
            doc, job_id, upload_path, traces / job_id, trace, job_id)
    except Exception as exc:
        trace.write("review_error", error=str(exc))
        raise
    verified = _eval_findings(rows, file_content)
    add, sub = summary["add_stats"], summary["sub_stats"]
    stats = {
        **summary, "deterministic": 0, "segment_findings": summary["findings_before_verify"],
        "combined": summary["findings_before_verify"], "kept": len(verified),
        "calls": add["calls"] + sub["verify_calls"], "segment_calls": add["calls"],
        "verify_calls": sub["verify_calls"],
        "prompt_tokens": add["prompt_tokens"] + sub["verify_prompt_tokens"],
        "completion_tokens": add["completion_tokens"] + sub["verify_completion_tokens"],
        "parse_errors": add["errors"] + sub["errors"] + summary["vision"]["errors"],
        "latency_s": round(time.perf_counter() - started, 3),
    }
    safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in file_name)[:80]
    report_path = reports / f"{safe_name}_{job_id}.md"
    write_report(report_path, Path(file_name), rows, doc.notes, records, False, trace=trace)
    trace.write("report", path=str(report_path), stats=stats)

    payload = {
        "job_id": job_id,
        "file_name": file_name,
        "status": summary.get("status", "completed"),
        "error": summary.get("error", ""),
        "findings": verified,
        "stats": stats,
        "segments": segments_to_json(segments),
        "report_path": str(report_path),
        "trace_path": str(trace.path),
        "completed_at": datetime.now().isoformat(),
    }
    (tasks / f"{job_id}_result.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    trace.write("done", output=payload)
    return payload