# -*- coding: utf-8 -*-
"""入库：已发布标准出题素材、送审稿、历史发现。"""

import re
from pathlib import Path

from ..io_util import garbled_reason
from ..schema import SourceDoc

MAX_CHARS = 100000
TRUNCATION_MARKERS = ("【截断】", "[TRUNCATED]")

HEADING = re.compile(
    r"^(前言|引言|参考文献|索引|目次|附录\s*[A-ZＡ-Ｚ]|[0-9]{1,2}(?:\.[0-9]{1,2}){0,3})\s+\S"
)
STANDARD = re.compile(
    r"((?:GB|JT|JB)(?:/T)?)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
FILENAME_ID = re.compile(
    r"^(GB(?:/?T)?|JT(?:/?T)?|JB(?:/?T)?)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def load_published(standards_dir, max_docs=0):
    root = Path(standards_dir) if standards_dir else None
    if root is None or not root.exists():
        return []
    paths = sorted(item for item in root.glob("*.pdf") if not _is_rule_file(item.name))
    if max_docs:
        paths = paths[:max_docs]
    return [read_published(path) for path in paths]


def read_published(path):
    path = Path(path)
    sidecar = path.with_suffix(".txt")
    text = sidecar.read_text(encoding="utf-8", errors="replace") if sidecar.exists() else ""
    status = "ready" if text.strip() else "pending"
    if status == "ready" and garbled_reason(text):
        status = "garbled"
    return SourceDoc(
        doc_id=path.stem,
        standard_id=standard_id_from_name(path.name) or find_standard_id(text) or path.stem,
        path=str(path),
        text=text,
        outline=list_outline(text),
        source_kind="published",
        pdf_path=str(path),
        text_status=status,
    )


def load_drafts(uploads_dir, max_docs=0):
    root = Path(uploads_dir) if uploads_dir else None
    if root is None or not root.exists():
        return []
    grouped = {}
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in {".txt", ".pdf"}:
            grouped.setdefault(path.stem, {})[path.suffix.lower()] = path
    stems = sorted(grouped)
    if max_docs:
        stems = stems[:max_docs]
    drafts = []
    for stem in stems:
        pair = grouped[stem]
        txt = pair.get(".txt")
        pdf = pair.get(".pdf")
        text = txt.read_text(encoding="utf-8", errors="replace") if txt else ""
        status = "ready" if text.strip() else "missing"
        if status == "ready" and garbled_reason(text):
            status = "garbled"
        drafts.append(
            SourceDoc(
                doc_id=stem,
                standard_id=find_standard_id(text) or stem,
                path=str(txt or pdf),
                text=text,
                outline=list_outline(text),
                truncated=text_is_truncated(text) if text else True,
                source_kind="draft",
                pdf_path=str(pdf) if pdf else "",
                text_status=status,
            )
        )
    return drafts


def find_standard_id(text):
    """先从封面附近找文件自己的编号，跳过前言里对 GB/T 1.1 的引用。"""
    text = text or ""
    for scope in (text[:3000], text):
        for matched in STANDARD.finditer(scope):
            candidate = _normalize_id(matched.group(1), matched.group(2))
            if candidate != "GB/T 1.1":
                return candidate
    return ""


def standard_id_from_name(name):
    matched = FILENAME_ID.match(name.replace("_", " "))
    if not matched:
        return ""
    return _normalize_id(matched.group(1), matched.group(2))


def list_outline(text, limit=40):
    found = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if HEADING.match(stripped):
            found.append(stripped[:80])
        if len(found) >= limit:
            break
    return found


def text_is_truncated(text):
    if any(marker in (text or "") for marker in TRUNCATION_MARKERS):
        return True
    return len(text or "") >= MAX_CHARS


def _normalize_id(prefix, number):
    token = prefix.upper().replace(" ", "").replace("/", "")
    table = {"GBT": "GB/T", "GB": "GB", "JTT": "JT/T", "JT": "JT", "JBT": "JB/T", "JB": "JB"}
    return f"{table.get(token, prefix.upper())} {number}"


def _is_rule_file(name):
    compact = name.replace(" ", "")
    return "1.1-2020" in compact or "100案例" in compact or "怎样写好国家标准" in compact
