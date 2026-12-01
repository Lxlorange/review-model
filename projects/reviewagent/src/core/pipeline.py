"""固定编排的单文档审查：切分 → 规则检查 → 段落快审 → 合并 → 复核 → 报告。"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core import lint, merge
from core.ai_client import LightAIClient
from core.segment_review import run as run_segments
from core.segmenter import split_document, segments_to_json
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


def build_report(file_name: str, findings: list[dict[str, Any]], stats: dict[str, Any]) -> str:
    lines = [
        "# 标准审查报告",
        "",
        f"- **文档**：{file_name}",
        "- **审查范围**：GB/T 1.1—2020 纯文本审查（01–14、16 号 Skill）",
        f"- **分段数**：{stats.get('segments', 0)}；**模型调用**：{stats.get('calls', 0)} 次",
        "",
    ]
    if not findings:
        lines.extend(["## 审查结论", "", "未发现可在纯文本中核实的问题。", ""])
        return "\n".join(lines)
    lines.extend(["## 问题清单", ""])
    for index, item in enumerate(findings, 1):
        lines.append(f"### {index}. {str(item.get('problem') or '')[:60]}")
        lines.append("")
        if item.get("chapter"):
            lines.append(f"- **位置**：{item['chapter']}")
        if item.get("original_text"):
            lines.append(f"- **问题原文**：{item['original_text']}")
        if item.get("problem"):
            lines.append(f"- **存在的问题**：{item['problem']}")
        if item.get("suggestion"):
            lines.append(f"- **修改建议**：{item['suggestion']}")
        if item.get("rule_ref"):
            lines.append(f"- **规则依据**：{item['rule_ref']}")
        lines.append(f"- **置信度**：{item.get('review_confidence', 'unknown')}")
        if item.get("review_note"):
            lines.append(f"- **复核说明**：{item['review_note']}")
        lines.append("")
    return "\n".join(lines)


def _check_offsets(findings: list[dict[str, Any]], content: str) -> None:
    """逐字可回溯自检：偏移处必须与问题原文完全一致。"""
    for finding in findings:
        offset = finding.get("char_offset")
        original = finding.get("original_text") or ""
        start = offset if isinstance(offset, int) else content.find(original)
        finding["grounded"] = bool(original) and content[start:start + len(original)] == original


def review(job_id: str, file_name: str, file_content: str) -> dict[str, Any]:
    """返回结构化结果；由 agent_job 落盘。"""
    started = time.perf_counter()
    uploads, tasks, reports, traces = _dirs()
    upload_path = uploads / f"{job_id}.txt"
    upload_path.write_text(file_content, encoding="utf-8")
    trace = Trace(traces / f"{job_id}.jsonl")
    trace.write("input", file_name=file_name, chars=len(file_content),
                upload=str(upload_path))

    model = os.environ.get("MODEL_NAME") or ""
    segments = split_document(file_content)
    trace.write("segments", count=len(segments),
                items=[{"id": s.segment_id, "kind": s.kind, "heading": s.heading,
                        "chars": len(s.text), "skills": s.skills} for s in segments])
    print(f"[pipeline] {len(file_content)} 字 → {len(segments)} 段", flush=True)

    deterministic = lint.run(segments)
    trace.write("lint", findings=deterministic)
    print(f"[pipeline] 规则检查 {len(deterministic)} 条", flush=True)

    client = LightAIClient()
    model_findings, segment_stats = run_segments(
        segments, client, model,
        max_workers=int(os.environ.get("SEGMENT_WORKERS", "8")),
        trace=trace,
    )
    print(f"[pipeline] 段落审查 {len(model_findings)} 条，{segment_stats['calls']} 次调用", flush=True)

    combined = merge.dedupe(deterministic + model_findings)
    trace.write("merged", findings=combined)
    verified, verify_stats = merge.verify(
        combined, segments, client, model,
        max_workers=int(os.environ.get("VERIFY_WORKERS", "8")),
        trace=trace,
    )
    verified = merge.number(merge.dedupe(verified))
    _check_offsets(verified, file_content)
    print(f"[pipeline] 复核保留 {len(verified)}/{len(combined)} 条", flush=True)

    stats = {
        "segments": len(segments),
        "deterministic": len(deterministic),
        "segment_findings": len(model_findings),
        "combined": len(combined),
        "kept": len(verified),
        "calls": segment_stats["calls"] + verify_stats["calls"],
        "segment_calls": segment_stats["calls"],
        "verify_calls": verify_stats["calls"],
        "prompt_tokens": segment_stats["prompt_tokens"] + verify_stats["prompt_tokens"],
        "completion_tokens": segment_stats["completion_tokens"] + verify_stats["completion_tokens"],
        "parse_errors": segment_stats["errors"] + verify_stats["errors"],
        "latency_s": round(time.perf_counter() - started, 3),
    }

    report_text = build_report(file_name, verified, stats)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in file_name)[:80]
    report_path = reports / f"{safe_name}_{job_id}.md"
    report_path.write_text(report_text, encoding="utf-8")
    trace.write("report", path=str(report_path), stats=stats)

    payload = {
        "job_id": job_id,
        "file_name": file_name,
        "status": "completed",
        "error": "",
        "findings": verified,
        "stats": stats,
        "segments": segments_to_json(segments),
        "report_path": str(report_path),
        "trace_path": str(trace.path),
        "completed_at": datetime.now().isoformat(),
    }
    (tasks / f"{job_id}_result.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload