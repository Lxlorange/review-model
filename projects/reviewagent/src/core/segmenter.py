"""按原文边界与长度切分纯文本审查单元。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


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


def denied_skills() -> set:
    """MODEL_SKILL_DENY 里的 Skill 不交给模型。"""
    raw = os.environ.get("MODEL_SKILL_DENY", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


ALL_SKILLS = (
    "01_essential_elements", "02_structure_numbering", "03_document_title", "04_scope",
    "05_normative_references", "06_terms_definitions", "07_main_text_elements", "08_clause_types",
    "09_references_citations", "10_annexes", "11_figures", "12_tables",
    "13_values_formulas", "14_notes_examples_footnotes", "16_language_expression",
)


def route_skills(segment: "Segment") -> list[str]:
    """将所有启用的审查规则交给每个审查单元。"""
    return sorted(set(ALL_SKILLS) - denied_skills())


def split_document(content: str, max_chars: int = 3000, min_chars: int = 600) -> list[Segment]:
    """纯文本缺少大纲。优先在空行、其次在换行处分段，保留原始区间。"""
    if max_chars < 1:
        raise ValueError("max_chars 必须大于 0")
    segments = []
    start = 0
    while start < len(content):
        end = min(start + max_chars, len(content))
        if end < len(content):
            lower = start + min(max(1, min_chars), max_chars) - 1
            for separator in ("\n\n", "\r\n\r\n", "\n"):
                boundary = content.rfind(separator, lower, end)
                if boundary >= 0:
                    end = boundary + len(separator)
                    break
        text = content[start:end]
        if text.strip():
            segments.append(Segment("", "whole", "", text, start, end))
        start = end
    return _finalize(segments)


def _finalize(segments: list[Segment]) -> list[Segment]:
    for index, segment in enumerate(segments):
        segment.segment_id = f"seg_{index + 1}"
        segment.skills = route_skills(segment)
    return segments


def segments_to_json(segments: list[Segment]) -> list[dict[str, Any]]:
    return [segment.to_dict() for segment in segments]