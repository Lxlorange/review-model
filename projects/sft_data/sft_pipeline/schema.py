# -*- coding: utf-8 -*-
"""各阶段之间传递的记录。后一阶段只读上一阶段写出的 JSONL。"""

from dataclasses import asdict, dataclass, field
from typing import Optional


FAMILIES = ("规范性审查", "语言表达", "内部一致性")
LABELS = ("违规", "合规", "不适用")
VERIFY_STATUSES = ("pass", "fail", "uncertain", "repaired", "conflict", "resolved")
ANSWER_KEYS = ("判断", "所处位置", "问题原文", "存在的问题", "修改建议", "任务编码", "规则依据")


@dataclass
class SourceDoc:
    """published 是已发布标准，用来出题。draft 是一次送审，只配调用记录，不拿去出新题。"""

    doc_id: str
    standard_id: str
    path: str
    text: str
    outline: list = field(default_factory=list)
    truncated: bool = False
    source_kind: str = "published"
    pdf_path: str = ""
    text_status: str = "ready"

    def to_dict(self):
        return asdict(self)


@dataclass
class Material:
    material_id: str
    doc_id: str
    standard_id: str
    agent_id: str
    text: str
    status: str = "pending"
    source_kind: str = "published"
    truncated: bool = False
    kind: str = ""
    span_start: int = 0
    span_end: int = 0
    parts: list = field(default_factory=list)
    grounded: bool = True
    note: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Sample:
    """一条候选问答。清洗通过后才进入训练集。"""

    sample_id: str
    doc_id: str
    standard_id: str
    source_kind: str
    truncated: bool
    task_family: str
    task_code: str
    agent_id: str
    label: str
    material: str
    instruction: str
    answer: dict
    parent_id: str = ""
    status: str = "ready"
    confidence: Optional[float] = None
    skill_used: str = ""
    verify_status: str = ""
    verify_reason: str = ""
    verify_confidence: Optional[float] = None
    findings: list = field(default_factory=list)
    source_sample_ids: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def sample_from_dict(row):
    answer = row.get("answer") or {}
    confidence = row.get("confidence")
    verify_confidence = row.get("verify_confidence")
    return Sample(
        sample_id=str(row.get("sample_id") or ""),
        doc_id=str(row.get("doc_id") or ""),
        standard_id=str(row.get("standard_id") or ""),
        source_kind=str(row.get("source_kind") or "published"),
        truncated=bool(row.get("truncated")),
        task_family=str(row.get("task_family") or ""),
        task_code=str(row.get("task_code") or ""),
        agent_id=str(row.get("agent_id") or ""),
        label=str(row.get("label") or ""),
        material=str(row.get("material") or ""),
        instruction=str(row.get("instruction") or ""),
        answer={key: str(answer.get(key) or "") for key in ANSWER_KEYS},
        parent_id=str(row.get("parent_id") or ""),
        status=str(row.get("status") or "ready"),
        confidence=None if confidence is None else float(confidence),
        skill_used=str(row.get("skill_used") or ""),
        verify_status=str(row.get("verify_status") or ""),
        verify_reason=str(row.get("verify_reason") or ""),
        verify_confidence=None if verify_confidence is None else float(verify_confidence),
        findings=[item for item in (row.get("findings") or []) if isinstance(item, dict)],
        source_sample_ids=[str(item) for item in (row.get("source_sample_ids") or []) if item],
    )


def empty_answer():
    return {key: "" for key in ANSWER_KEYS}
