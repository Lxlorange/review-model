# -*- coding: utf-8 -*-
"""视觉补充轮：Hybrid Trigger。

两条触发路径，最多补一轮：
  1. 程序触发：段落里有表格、图片、公式占位，或索引诊断提示图/表异常
  2. 模型请求：第一轮 prompt 里允许模型返回 need_vision，指明要看哪一页/问什么

不采用 agent loop：只补一次，成本有上限。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TOOLS = ROOT / "projects/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def available() -> tuple[bool, str]:
    """渲染与端点是否就绪。"""
    try:
        import render
    except Exception as exc:  # noqa: BLE001
        return False, f"导入渲染模块失败：{exc}"[:120]
    if not render.has_pymupdf():
        return False, "缺少 PyMuPDF"
    if not render.find_soffice() and os.environ.get("SOFFICE_BIN", "") == "":
        return False, "未找到 LibreOffice（可用 SOFFICE_BIN 指定）"
    missing = [k for k in ("VL_API_KEYS", "VL_API_BASE_URL", "VL_MODEL_NAME")
               if not os.environ.get(k)]
    if missing:
        return False, f"缺少环境变量：{', '.join(missing)}"
    return True, ""


def program_triggers(segments, doc_index) -> list[dict]:
    """程序规则：哪些段落值得看一眼。"""
    requests = []
    for segment in segments:
        text = segment.text
        reasons = []
        if "|" in text and text.count("|") >= 4:
            reasons.append("表格")
        if "[图片" in text or "[image" in text:
            reasons.append("图片")
        if "[公式" in text:
            reasons.append("公式")
        if not reasons:
            continue
        requests.append({
            "segment_id": segment.segment_id,
            "heading": segment.heading,
            "char_start": segment.char_start,
            "char_end": segment.char_end,
            "reason": "、".join(reasons),
            "question": _question_for(reasons, segment),
        })
    # 索引里的图表定义也各看一次：文本里只有占位，实际内容要看图
    for item in doc_index.definitions:
        if item.kind not in ("figure", "table"):
            continue
        requests.append({
            "segment_id": "",
            "heading": f"{item.key} {item.title}".strip(),
            "char_start": item.char_start,
            "char_end": item.char_end,
            "reason": "图表定义",
            "question": (f"按原文找到 {item.key} 的定义位置，确认编号与标题是否正确。"
                         if item.kind == "table" else
                         f"找到 {item.key}，确认图内标引序号是否连续、图注与图内文字是否一致。"),
        })
    return requests


def _question_for(reasons: list[str], segment) -> str:
    parts = []
    if "表格" in reasons:
        parts.append("这张表的表头是否完整、是否有整列为空、跨页续表是否重复了表头？")
    if "图片" in reasons:
        parts.append("图中的标引序号是否连续、图注与图内文字是否一致？")
    if "公式" in reasons:
        parts.append("公式的符号、上下标、单位是否清晰正确？")
    heading = segment.heading.strip()
    if heading:
        return f"这是「{heading}」这一节。" + "".join(parts)
    return "".join(parts)


def model_requests(findings: list[dict]) -> list[dict]:
    """模型在第一轮里主动提出的视觉请求。"""
    out = []
    for item in findings:
        need = item.get("need_vision")
        if not isinstance(need, dict):
            continue
        out.append({
            "segment_id": "",
            "heading": str(need.get("page") or ""),
            "char_start": 0,
            "char_end": 0,
            "reason": "模型请求",
            "question": str(need.get("question") or ""),
            "page_hint": need.get("page"),
        })
    return out


def run(source: Path, out_dir: Path, segments, doc_index,
        first_round: list[dict], trace, max_regions: int = 12) -> dict:
    """执行视觉补充轮，返回 {available, findings, requests, reason}。"""
    ready, reason = available()
    if not ready:
        return {"available": False, "reason": reason, "findings": [], "requests": []}

    import render
    import visual_check

    conf = visual_check.endpoint()
    if not conf:
        return {"available": False, "reason": "端点未配置", "findings": [], "requests": []}

    requests = program_triggers(segments, doc_index) + model_requests(first_round)
    # 去重：同一段落同一问题只问一次
    seen, unique = set(), []
    for item in requests:
        key = (item["char_start"], item["question"][:40])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    requests = unique[:max_regions]
    if not requests:
        return {"available": True, "reason": "无需视觉补充", "findings": [], "requests": []}

    rendered = render.render(source, out_dir)
    if not rendered.available:
        return {"available": False, "reason": rendered.reason, "findings": [], "requests": requests}

    pdf = Path(rendered.pdf)
    findings, regions = [], []
    page_count = len(rendered.images)
    for index, request in enumerate(requests, 1):
        quote = str(request.get("heading") or "")
        hits = render.locate(pdf, quote) if quote and len(quote) >= 3 else []
        target = out_dir / f"region_{index:02d}.png"
        page_no = 1
        if hits:
            page_no = hits[0]["page"]
            try:
                render.crop(pdf, hits[0], target, padding=200)
            except Exception as exc:  # noqa: BLE001
                trace.write("crop_error", index=index, error=str(exc)[:120])
                hits = []
        if not hits:
            # 定位不到就用整页，索引夹在有效范围内
            page_no = min(max(int(request.get("page_hint") or 1), 1), page_count)
            if page_count:
                target = Path(rendered.images[page_no - 1])
            else:
                continue
        skill = "12_tables" if "表格" in request["reason"] else "11_figures"
        try:
            result = visual_check.call_vision(target, skill, conf)
        except Exception as exc:  # noqa: BLE001
            regions.append({"question": request["question"][:60],
                            "error": f"{type(exc).__name__}: {exc}"[:160]})
            trace.write("vision_error", index=index, error=str(exc)[:160])
            continue
        items = result.get("findings") or []
        regions.append({"question": request["question"][:60],
                        "page": page_no, "findings": len(items)})
        for item in items:
            findings.append({
                "判断": "违规",
                "所处位置": request.get("heading") or "",
                "问题原文": "",
                "存在的问题": str(item.get("problem") or ""),
                "修改建议": str(item.get("suggestion") or ""),
                "规则依据": f"{skill}#视觉",
                "skill_used": skill,
                "char_offset": request.get("char_start") or 0,
                "source": "vision",
            })
    return {"available": True, "reason": "", "findings": findings,
            "requests": requests, "regions": regions, "pages": rendered.pages}