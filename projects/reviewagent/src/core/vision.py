# -*- coding: utf-8 -*-
"""仅执行审查模型提出的、具有文档锚点的视觉核验请求。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TOOLS = ROOT / "projects/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def available(source: Path | None = None) -> tuple[bool, str]:
    """渲染与端点是否就绪。"""
    try:
        import render
    except Exception as exc:  # noqa: BLE001
        return False, f"导入渲染模块失败：{exc}"[:120]
    if not render.has_pymupdf():
        return False, "缺少 PyMuPDF"
    if (source is None or source.suffix.lower() != ".pdf") and not render.find_soffice():
        return False, "未找到 LibreOffice（可用 SOFFICE_BIN 指定）"
    missing = [k for k in ("VL_API_BASE_URL", "VL_MODEL_NAME") if not os.environ.get(k)]
    if not (os.environ.get("VL_API_KEYS") or os.environ.get("VL_API_KEY")):
        missing.append("VL_API_KEYS")
    if missing:
        return False, f"缺少环境变量：{', '.join(missing)}"
    return True, ""


def request_key(request):
    return (request.get("segment_id"), tuple(request.get("segments", ())),
            request.get("char_start"), request.get("char_end"), request.get("quote"),
            request.get("object_id"), request.get("skill"), request.get("rule"), request.get("question"),
            str(request.get("page_context")), request.get("claim"), request.get("error"))


def run(source: Path, out_dir: Path, requests: list[dict], trace) -> dict:
    unique = {}
    for request in requests:
        unique.setdefault(request_key(request), request)
    records = []
    stats = {"requests": len(unique), "calls": 0, "errors": 0, "inconclusive": 0, "skipped": 0}
    findings = []
    pdf = None
    images = {}
    page_count = 0
    conf = None
    for request in unique.values():
        record = {k: request[k] for k in ("segment_id", "quote", "skill", "rule", "question",
                                                 "char_start", "char_end", "object_id", "segments", "page_context", "claim", "error") if k in request}
        request_step = trace.write("vision_request", input=request, source=source)
        record["request_step"] = request_step
        records.append(record)
        try:
            if request.get("error"):
                # 模型提出的核验请求本身不可执行（引文定位不到等），不算执行失败
                record.update(status="insufficient_evidence", observation=str(request["error"])[:200])
                stats["skipped"] += 1
                stats["inconclusive"] += 1
                trace.write("vision_result", **record)
                continue
            if source.suffix.lower() not in (".docx", ".pdf"):
                record.update(status="insufficient_evidence", observation="纯文本材料未提供可核验的原始页面")
                stats["inconclusive"] += 1
                trace.write("vision_result", **record)
                continue
            import render
            import visual_check
            from core.skill_store import get_skill
            if conf is None:
                conf = visual_check.endpoint()
            if not conf:
                raise ValueError("缺少视觉端点配置")
            if pdf is None:
                if source.suffix.lower() == ".pdf":
                    pdf = source
                else:
                    from core.fodt import convert_docx
                    pdf = convert_docx(source, out_dir, "pdf")
                try:
                    import pymupdf
                except ImportError:
                    import fitz as pymupdf
                with pymupdf.open(str(pdf)) as document:
                    page_count = len(document)
            quote = request["quote"]
            page = request["page_hint"]
            if page is None:
                hits = render.locate(pdf, quote, all_pages=True) if page_count > 1 else []
                candidate_pages = {h["page"] for h in hits} if page_count > 1 else {1}
                trace.write("vision_locate", input_step=request_step, candidate_pages=sorted(candidate_pages), hits=hits)
                if len(candidate_pages) != 1:
                    record.update(status="insufficient_evidence",
                                  observation=f"引文无法定位到唯一页面，候选页数 {len(candidate_pages)}")
                    stats["inconclusive"] += 1
                    trace.write("vision_result", **record)
                    continue
                page = candidate_pages.pop()
            context = request.get("page_context", "current")
            first = page - int(context in ("previous", "both") and page > 1)
            last = page + int(context in ("next", "both") and page < page_count)
            pages = {}
            for number in range(first, last + 1):
                if number not in images:
                    images[number] = render.pdf_to_images(pdf, out_dir, page_number=number)[0]
                pages[number] = images[number]
            record.update(page=page, pages=list(pages))
            skill = request["skill"]
            stats["calls"] += 1
            record["http"] = {}
            result = visual_check.call_vision(images[page], skill, conf,
                                              question=request["question"], anchor=request.get("object_id") or quote,
                                              rules=(get_skill(skill) or "") + "\n本次规则：" + (request.get("rule") or skill),
                                              evidence=request.get("evidence", ""),
                                              pages=pages, anchor_page=page, metrics=record["http"],
                                              trace=trace, request_step=request_step)
            trace.write("vision_parsed", input_step=request_step, output=result)
            items = result.get("findings")
            outcome = result.get("status")
            observation = result.get("observation")
            if (not isinstance(observation, str) or not observation.strip() or result.get("parse_error") or outcome not in ("checked", "insufficient_evidence")
                    or not isinstance(items, list) or (outcome == "insufficient_evidence" and items)
                    or any(not isinstance(item, dict) or any(
                        not isinstance(item.get(k), str) or not item[k].strip()
                        for k in ("observation", "problem")) for item in items)):
                raise ValueError("视觉响应缺少有效的核验状态、观察记录或 findings")
            if outcome == "insufficient_evidence":
                stats["inconclusive"] += 1
            record.update(status=outcome, observation=observation, findings=len(items))
            trace.write("vision_result", **record)
            for ordinal, item in enumerate(items, 1):
                findings.append({
                    "trace_id": f"vision-{request_step}-{ordinal}",
                    "判断": "违规", "所处位置": request["heading"], "问题原文": quote,
                    "存在的问题": item["problem"], "修改建议": item.get("suggestion") or "",
                    "错误类型": item.get("error_type") or "", "严重程度": item.get("severity") or "",
                    "规则依据": request.get("rule") or skill, "skill_used": skill, "source": "vision",
                    "char_offset": request["char_start"], "char_end": request["char_end"],
                    "locate_status": request["locate_status"], "page": page,
                    **({"object_id": request["object_id"]} if request.get("object_id") else {}),
                    "visual_evidence": item["observation"], "visual_pages": list(pages),
                })
        except Exception as exc:
            stats["errors"] += 1
            record.update(status="error", observation=str(exc)[:300])
            trace.write("vision_error", **record)
    return {**stats, "findings": findings, "records": records}
