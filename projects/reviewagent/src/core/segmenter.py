"""按 GB/T 1.1 结构把整篇 TXT 切成可审查段落。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any


TOC_TITLES = {"目次", "目录"}

CHAPTER_RE = re.compile(r"^(\d+)\s+([一-鿿].*)$")
SUBCLAUSE_RE = re.compile(r"^(\d+(?:\.\d+)+)\s*(\S.*)$")
ANNEX_RE = re.compile(r"^附录\s*([A-Z])\s*(?:[（(]\s*(?:规范性|资料性)\s*[)）])?\s*(.*)$")
NAMED_RE = re.compile(r"^(前言|参考文献|引言|索引)$")

KEYWORD_SKILLS = (
    ("13_values_formulas", re.compile(r"\d\s*(?:[%‰℃]|mm|cm|km|kg|MPa|kW|Hz|dB|m/s|m²|m³)|\d+\.\d{2,}|公式")),
    ("08_clause_types", re.compile(r"不应|不宜|必须|宜[^于]|应[^用力变急答该有予当届酬聘缴运市征试时对]")),
    ("12_tables", re.compile(r"(?:^|\n)\s*表\s*[A-Z0-9]|\|[^\n]*\|")),
    ("11_figures", re.compile(r"(?:^|\n)\s*图\s*[A-Z0-9]")),
    ("09_references_citations", re.compile(r"参见|见\s*(?:第|附录|图|表|公式)")),
    ("14_notes_examples_footnotes", re.compile(r"(?:^|\n)\s*(?:注|示例)\s*[:：\d]")),
    ("02_structure_numbering", re.compile(r"(?:^|\n)\s*[a-z][)）]|\n\s*[—–]{1,2}\s|\d+[)）]")),
)



@dataclass
class Segment:
    segment_id: str
    kind: str
    heading: str
    text: str
    char_start: int
    char_end: int
    skills: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "kind": self.kind,
            "heading": self.heading,
            "text": self.text,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


def _offsets(lines: list[str]) -> list[int]:
    result, cursor = [], 0
    for line in lines:
        result.append(cursor)
        cursor += len(line) + 1
    return result


def _mark_toc(lines: list[str]) -> set[int]:
    """目次区行号；页码可为阿拉伯或罗马数字。"""
    marked: set[int] = set()
    page = re.compile(r"(?:\t|\.{2,}|\s{2,})\s*(?:\d+|[IVX]+|[ivx]+)\s*$")
    in_toc = False
    for index, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            if in_toc:
                marked.add(index)
            continue
        if stripped in TOC_TITLES:
            in_toc = True
            marked.add(index)
            continue
        if in_toc and page.search(raw):
            marked.add(index)
            continue
        in_toc = False
    return marked


def _heading_of(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 40:
        return None
    named = NAMED_RE.match(re.sub(r"\s+", "", stripped))
    if named:
        return ("front" if named.group(1) == "前言" else "back", stripped)
    if ANNEX_RE.match(stripped):
        return "annex", stripped
    if SUBCLAUSE_RE.match(stripped):
        return "clause", stripped
    if CHAPTER_RE.match(stripped):
        return "chapter", stripped
    return None


def detect_skills(text: str) -> list[str]:
    """段落局部规则：只按文本特征触发。"""
    return [skill for skill, pattern in KEYWORD_SKILLS if pattern.search(text)]


def denied_skills() -> set:
    """MODEL_SKILL_DENY 里的 Skill 不交给模型。"""
    raw = os.environ.get("MODEL_SKILL_DENY", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def route_skills(segment: "Segment") -> list[str]:
    """把全篇规则按内容归属分配到具体段落，每条全篇规则只审一次材料。"""
    skills = set(detect_skills(segment.text))
    kind = segment.kind
    heading = segment.heading or ""
    if kind == "preamble":
        skills.update({"01_essential_elements", "03_document_title"})
    if kind == "front":
        skills.add("01_essential_elements")
    if kind in {"back", "annex"}:
        skills.add("10_annexes")
    if kind == "chapter":
        # 编号优先；Word 文档常见无编号的章标题，退回到标题文字
        title = re.sub(r"^[\d.]+\s*", "", heading).strip()
        if re.match(r"^\s*1\s", heading) or title in ("范围", "适用范围"):
            skills.add("04_scope")
        elif re.match(r"^\s*2\s", heading) or "规范性引用文件" in title:
            skills.add("05_normative_references")
        elif re.match(r"^\s*3\s", heading) or title in ("术语和定义", "术语", "基本术语"):
            skills.add("06_terms_definitions")
    if kind in {"chapter", "clause"}:
        skills.add("07_main_text_elements")
    # 语言表达含大量格式规则，已交给确定性代码；是否交给模型可配置
    skills.add("16_language_expression")
    return sorted(skills - denied_skills())


def _line_at(offsets: list[int], position: int) -> int:
    index = 0
    for i, offset in enumerate(offsets):
        if offset <= position:
            index = i
        else:
            break
    return index


def split_document(content: str, max_chars: int = 3000, min_chars: int = 600) -> list[Segment]:
    """按标题切出原子单元，贪心打包到 max_chars；超长单元按行硬切。"""
    lines = content.split("\n")
    offsets = _offsets(lines)
    total = len(content)

    def take(start_line: int, end_line: int) -> tuple[str, int, int]:
        start = offsets[start_line]
        end = offsets[end_line] if end_line < len(lines) else total
        return "\n".join(lines[start_line:end_line]), start, min(end, total)

    def hard_split(start_line: int, end_line: int, kind: str, heading: str) -> list[Segment]:
        pieces: list[Segment] = []
        cursor = start_line
        while cursor < end_line:
            probe, chars = cursor, 0
            while probe < end_line and chars + len(lines[probe]) + 1 <= max_chars:
                chars += len(lines[probe]) + 1
                probe += 1
            if probe == cursor:
                probe = cursor + 1
            text, start, end = take(cursor, probe)
            pieces.append(Segment("", kind, heading if cursor == start_line else "", text, start, end))
            cursor = probe
        return pieces

    toc = _mark_toc(lines)
    bounds: list[tuple[int, str, str]] = []
    for index, line in enumerate(lines):
        if index in toc:
            continue
        heading = _heading_of(line)
        if heading:
            bounds.append((index, heading[0], heading[1]))

    if not bounds:
        segments = hard_split(0, len(lines), "whole", "")
        return _finalize(_merge_short(segments, min_chars, max_chars))

    # 首个章级标题前若已有「前言/目次之外的正文」，说明是封面区
    preamble_limit = next((index for index, kind, _ in bounds if kind in {"chapter", "front", "annex"}), 0)
    if preamble_limit > 0 and content[:offsets[preamble_limit]].strip():
        bounds.insert(0, (0, "preamble", ""))

    units: list[Segment] = []
    for position, (start_line, kind, heading) in enumerate(bounds):
        end_line = bounds[position + 1][0] if position + 1 < len(bounds) else len(lines)
        text, start, end = take(start_line, end_line)
        units.append(Segment("", kind, heading, text, start, end))

    packed: list[Segment] = []
    for unit in units:
        if len(unit.text) > max_chars:
            packed.extend(hard_split(_line_at(offsets, unit.char_start),
                                     _line_at(offsets, unit.char_end), unit.kind, unit.heading))
            continue
        if packed and len(packed[-1].text) + len(unit.text) + 1 <= max_chars:
            packed[-1].text += "\n" + unit.text
            packed[-1].char_end = unit.char_end
            continue
        packed.append(unit)

    return _finalize(_merge_short(packed, min_chars, max_chars))


def _merge_short(segments: list[Segment], min_chars: int, max_chars: int) -> list[Segment]:
    """标题行（仅标题、无正文）并入下一段；其余短段并前一段，均不超 max_chars。"""
    merged: list[Segment] = []
    carry: Segment | None = None
    for segment in segments:
        if carry is not None and len(carry.text) + len(segment.text) + 1 <= max_chars:
            segment.text = carry.text + "\n" + segment.text
            segment.char_start = carry.char_start
            carry = None
        elif carry is not None:
            if merged and len(merged[-1].text) + len(carry.text) + 1 <= max_chars:
                merged[-1].text += "\n" + carry.text
                merged[-1].char_end = carry.char_end
            else:
                merged.append(carry)
            carry = None
        if len(segment.text) < min_chars and segment.kind != "preamble":
            carry = segment
            continue
        merged.append(segment)
    if carry is not None:
        if merged:
            merged[-1].text += "\n" + carry.text
            merged[-1].char_end = carry.char_end
        else:
            merged.append(carry)
    return merged


def _finalize(segments: list[Segment]) -> list[Segment]:
    for index, segment in enumerate(segments):
        segment.segment_id = f"seg_{index + 1}"
        segment.skills = route_skills(segment)
    return segments


def segments_to_json(segments: list[Segment]) -> list[dict[str, Any]]:
    return [segment.to_dict() for segment in segments]