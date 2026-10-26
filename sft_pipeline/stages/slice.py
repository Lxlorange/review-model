# -*- coding: utf-8 -*-
"""确定性内容切片：材料直接取自源文本，保证可溯源。

对应原 CT-01 到 CT-07 的素材类型，但不再让教师改写材料。
教师只在种子/细化阶段出题和写答案。
"""

import hashlib
import re
from collections import Counter

from ..io_util import append_jsonl, log
from ..schema import Material

SPECIAL = re.compile(r"^(前\s*言|引\s*言|目\s*次|参\s*考\s*文\s*献|索\s*引|附\s*录\s*[A-ZＡ-Ｚ])")
NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s*(\S.*)$")
TERM_NUMBER = re.compile(r"^(\d{1,2}\.\d{1,2})\s*(\S.*)$")
FIGURE = re.compile(r"图\s*[A-ZＡ-Ｚ]?\s*\d+")
TABLE = re.compile(r"表\s*[A-ZＡ-Ｚ]?\s*\d+")
FORMULA = re.compile(r"公式\s*\(?\s*\d+\s*\)?")
FIGURE_CAPTION = re.compile(r"^\s*#?\s*图\s*[A-ZＡ-Ｚ]?\s*\d+(\s|$)")
TABLE_CAPTION = re.compile(r"^\s*#?\s*表\s*[A-ZＡ-Ｚ]?\s*\d+(\s|$)")
REFERENCE = re.compile(r"(?:GB|JT|JB)(?:/T)?\s*\d+")
MAX_SINGLE = 6000
MAX_CROSS_PART = 2500


def run(sources, path, done=None):
    done = done or set()
    counts = Counter()
    written = 0
    written_materials = []
    for doc in sources:
        if doc.source_kind != "published" or doc.text_status != "ready" or doc.truncated or not doc.text.strip():
            continue
        for material in build_materials(doc):
            if material.material_id in done:
                continue
            append_jsonl(path, material.to_dict())
            written += 1
            written_materials.append(material)
            counts[f"{material.agent_id}:{material.kind}"] += 1
    log(f"内容切片完成：新增 {written} 条，{dict(counts)}")
    return written_materials


def build_materials(doc):
    text = doc.text
    outline = set(doc.outline or [])
    body_start = _body_start(text, outline)
    units = _units(text, outline, body_start)
    materials = []

    cover = (0, body_start, text[:body_start]) if body_start > 20 else None
    if cover:
        materials.append(_single(doc, "CT-01", "cover", *cover))

    terms = []
    for unit in units:
        heading = unit["heading"]
        # CT-01 要素块
        if _match(unit, "目次", "前言", "引言", "1", "范围", "2", "规范性引用文件"):
            materials.append(_single(doc, "CT-01", "element", unit["start"], unit["end"]))
        # CT-03 条款与列项
        if (not heading or NUMBERED.match(heading)) and not _match(
            unit, "1", "2", "3", "10", "附录", "参考文献", "索引"
        ):
            body = "\n".join(unit["text"].splitlines()[1:]).strip()
            if len(body) >= 20:
                for piece in _split_long(unit):
                    materials.append(_single(doc, "CT-03", "clause", piece["start"], piece["end"]))
        # CT-07 附录、参考文献、索引
        if _match(unit, "附录", "参考文献", "索引"):
            for piece in _split_long(unit):
                materials.append(_single(doc, "CT-07", "annex", piece["start"], piece["end"]))
        # CT-04 图、表、公式
        kind = _caption_kind(unit["text"])
        if kind:
            for piece in _split_long(unit):
                materials.append(_single(doc, "CT-04", kind, piece["start"], piece["end"]))
        # CT-02 术语条目
        if _match(unit, "3", "术语和定义"):
            entries = _term_entries(doc, unit)
            materials.extend(entries)
            terms.extend(entries)

    for entry in terms[:20]:
        name = _term_name(entry)
        if len(name) < 2:
            continue
        for start, end in _occurrences(text, name, limit=2):
            materials.append(_single(doc, "CT-02", "term_usage", start, end, note=f"术语出现：{name}"))

    materials.extend(_cross(doc, units, terms, cover))
    return _dedupe(materials)


def _clean_heading(text):
    """去掉 OCR/Markdown 的行首 #。"""
    return re.sub(r"^#+\s*", "", (text or "").strip())


def _norm_heading(text):
    return re.sub(r"\s+", "", _clean_heading(text))


def _body_start(text, outline):
    """找到正文起点，跳过目次里的同名条目。"""
    lines = []
    pos = 0
    for line in text.splitlines(keepends=True):
        lines.append((pos, line))
        pos += len(line)
    toc_index = None
    for index, (_, line) in enumerate(lines):
        if _norm_heading(line) == "目次":
            toc_index = index
            break
    for target in ("前言", "引言", "1范围"):
        hits = [
            (index, start)
            for index, (start, line) in enumerate(lines)
            if _norm_heading(line) == target and (toc_index is None or index > toc_index)
        ]
        if toc_index is not None and len(hits) >= 2:
            return hits[1][1]
        if toc_index is None and hits:
            return hits[0][1]
    for start, line in lines:
        if _heading(line, outline):
            return start
    return 0


def _units(text, outline, body_start=0):
    rows = []
    pos = 0
    for line in text.splitlines(keepends=True):
        rows.append((pos, pos + len(line), line))
        pos += len(line)
    headings = []
    for start, end, line in rows:
        if start < body_start:
            continue
        title = _heading(line, outline)
        if title:
            headings.append((start, end, title))
    if not headings:
        return [{"start": 0, "end": len(text), "text": text, "heading": ""}]
    units = []
    for index, (start, end, title) in enumerate(headings):
        next_start = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        units.append({"start": start, "end": next_start, "text": text[start:next_start], "heading": title})
    return units


def _heading(line, outline):
    title = _clean_heading(line)
    if not title:
        return None
    if title in outline or SPECIAL.match(title):
        return title
    matched = NUMBERED.match(title)
    if not matched:
        return None
    rest = matched.group(2)
    if not rest or not ("一" <= rest[0] <= "鿿" or rest[0].isalpha()):
        return None
    if len(title) > 60 or "。" in title or title.endswith(("；", "，", ",", ";", "：", ":")):
        return None
    return title


def _match(unit, *prefixes):
    heading = _norm_heading(unit["heading"])
    for prefix in prefixes:
        target = _norm_heading(prefix)
        if heading == target:
            return True
        if heading.startswith(target) and (len(heading) == len(target) or not heading[len(target)].isdigit()):
            return True
    return False


def _caption_kind(text):
    for line in (text or "").splitlines():
        if FIGURE_CAPTION.match(line):
            return "figure"
        if TABLE_CAPTION.match(line):
            return "table"
    if FORMULA.search(text or ""):
        return "formula"
    return ""


def _split_long(unit, limit=MAX_SINGLE):
    text = unit["text"]
    if len(text) <= limit:
        return [unit]
    pieces = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            cut = text.rfind("\n\n", start + limit // 2, end)
            if cut < 0:
                cut = text.rfind("\n", start + limit // 2, end)
            if cut > start:
                end = cut + 1
        pieces.append({
            "start": unit["start"] + start,
            "end": unit["start"] + end,
            "text": text[start:end],
            "heading": unit["heading"],
        })
        start = end
    return pieces


def _term_entries(doc, unit):
    text = unit["text"]
    rows = []
    pos = 0
    for line in text.splitlines(keepends=True):
        start = pos
        pos += len(line)
        if TERM_NUMBER.match(_clean_heading(line)):
            rows.append(start)
    entries = []
    for index, rel_start in enumerate(rows):
        rel_end = rows[index + 1] if index + 1 < len(rows) else len(text)
        entries.append(_single(doc, "CT-02", "term", unit["start"] + rel_start, unit["start"] + rel_end))
    return entries


def _term_name(entry):
    first = _clean_heading(entry.text.splitlines()[0]) if entry.text.strip() else ""
    matched = TERM_NUMBER.match(first)
    if matched and matched.group(2).strip():
        return matched.group(2).strip()
    lines = [_clean_heading(line) for line in entry.text.splitlines() if _clean_heading(line)]
    for index, line in enumerate(lines):
        if TERM_NUMBER.match(line) and index + 1 < len(lines):
            return lines[index + 1]
    return ""


def _occurrences(text, term, limit=2):
    found = []
    start = 0
    while len(found) < limit:
        index = text.find(term, start)
        if index < 0:
            break
        left = max(0, index - 300)
        right = min(len(text), index + len(term) + 300)
        found.append((left, right))
        start = index + len(term)
    return found


def _cross(doc, units, terms, cover):
    materials = []
    qianyan = next((unit for unit in units if _match(unit, "前言")), None)
    toc = next((unit for unit in units if _match(unit, "目次")), None)
    refs = next((unit for unit in units if _match(unit, "2", "规范性引用文件")), None)
    scope = next((unit for unit in units if _match(unit, "1", "范围")), None)

    if cover and qianyan:
        materials.append(_pair(doc, "封面与前言", cover, _slice(qianyan)))
    if cover and scope:
        materials.append(_pair(doc, "范围与封面", cover, _slice(scope)))
    if cover:
        for unit in [item for item in units if _match(item, "4", "5", "6", "7", "8", "9")][:3]:
            materials.append(_pair(doc, "目次与正文", cover, _slice(unit)))
    if toc:
        for unit in [item for item in units if _match(item, "4", "5", "6", "7", "8", "9")][:3]:
            materials.append(_pair(doc, "目次与正文", _slice(toc), _slice(unit)))
    if refs:
        used = [unit for unit in units if unit is not refs and REFERENCE.search(unit["text"])][:3]
        for unit in used:
            materials.append(_pair(doc, "引用清单与正文", _slice(refs), _slice(unit)))
    for entry in terms[:5]:
        name = _term_name(entry)
        if len(name) < 2:
            continue
        found = _occurrences(doc.text, name, limit=1)
        if found:
            start, end = found[0]
            materials.append(_pair(doc, "术语与正文", _material_slice(entry), (start, end, doc.text[start:end])))
    return materials


def _slice(unit):
    return unit["start"], unit["end"], unit["text"]


def _material_slice(material):
    return material.span_start, material.span_end, material.text


def _clip(start, end, text, limit=MAX_CROSS_PART):
    if len(text) <= limit:
        return start, end, text
    return start, start + limit, text[:limit]


def _pair(doc, kind, left, right):
    s1, e1, t1 = _clip(*left)
    s2, e2, t2 = _clip(*right)
    parts = [
        {"label": "位置1", "text": t1, "start": s1, "end": e1},
        {"label": "位置2", "text": t2, "start": s2, "end": e2},
    ]
    body = f"【位置1】\n{t1}\n\n【位置2】\n{t2}"
    digest = hashlib.sha1(f"{doc.doc_id}|CT-05|{kind}|{s1}|{e1}|{s2}|{e2}".encode("utf-8")).hexdigest()[:12]
    return Material(
        material_id=f"CT-05-{digest}",
        doc_id=doc.doc_id,
        standard_id=doc.standard_id,
        agent_id="CT-05",
        text=body,
        status="ready",
        source_kind=doc.source_kind,
        truncated=doc.truncated,
        kind=kind,
        span_start=min(s1, s2),
        span_end=max(e1, e2),
        parts=parts,
        grounded=True,
    )


def _single(doc, agent_id, kind, start, end, text=None, note=""):
    start, end, text = _clip(start, end, doc.text[start:end] if text is None else text)
    digest = hashlib.sha1(f"{doc.doc_id}|{agent_id}|{kind}|{start}|{end}".encode("utf-8")).hexdigest()[:12]
    return Material(
        material_id=f"{agent_id}-{digest}",
        doc_id=doc.doc_id,
        standard_id=doc.standard_id,
        agent_id=agent_id,
        text=text,
        status="ready",
        source_kind=doc.source_kind,
        truncated=doc.truncated,
        kind=kind,
        span_start=start,
        span_end=end,
        grounded=True,
        note=note,
    )


def _dedupe(materials):
    seen = set()
    kept = []
    for material in materials:
        key = (material.agent_id, material.kind, material.span_start, material.span_end)
        if key in seen:
            continue
        seen.add(key)
        kept.append(material)
    return kept
