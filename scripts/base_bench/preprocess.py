# -*- coding: utf-8 -*-
"""把 data/inputs/uploads 里的解析文本整理成可送审的文档。"""

import re
from dataclasses import dataclass, field
from pathlib import Path


HEADING = re.compile(
    r"^(前言|引言|参考文献|索引|附录\s*[A-ZＡ-Ｚ]|[0-9]{1,2}(?:\.[0-9]{1,2}){0,3})\s+\S"
)


@dataclass
class Document:
    doc_id: str
    path: str
    title: str
    text: str
    outline: list = field(default_factory=list)

    @property
    def n_chars(self):
        return len(self.text)


def _title_of(text):
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= 4 and not line.startswith("ICS"):
            return line[:80]
    return ""


def _outline(text, limit):
    found = []
    for line in text.splitlines():
        stripped = line.strip()
        if HEADING.match(stripped):
            found.append(stripped[:80])
        if len(found) >= limit:
            break
    return found


def load_uploads(uploads_dir, max_docs=0, min_bytes=2000, only=None, outline_limit=40, max_bytes=0):
    """只读 .txt。max_docs 为 0 时全部读入，否则按文件大小分层取样，覆盖短到长。

    min_bytes 以下当作解析失败的残片丢掉。uploads 里有解析只剩两句话的文件，
    模型在上面会一直调工具空转，还产不出任何有效结论。
    only 给定时只从中取，一般传有生产报告的文档 id，这样每篇都能对标。
    max_bytes 大于 0 时排除超大文档，用于先跑一轮快速对照。
    """
    root = Path(uploads_dir)
    paths = sorted(
        p for p in root.glob("*.txt")
        if p.stat().st_size >= min_bytes
        and (not max_bytes or p.stat().st_size <= max_bytes)
        and (only is None or p.stem in only)
    )
    if 0 < max_docs < len(paths):
        paths = _sample_paths_by_size(paths, max_docs)
    documents = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
        if not text:
            continue
        documents.append(
            Document(
                doc_id=path.stem,
                path=str(path),
                title=_title_of(text),
                text=text,
                outline=_outline(text, outline_limit),
            )
        )
    return documents


def _sample_paths_by_size(paths, k):
    """按文件字节数排序后等距取 k 个，作为正文长度的近似，避免读入全部文件再丢弃。"""
    ordered = sorted(paths, key=lambda p: (p.stat().st_size, p.name))
    if k <= 1:
        return [ordered[len(ordered) // 2]]
    indexes = {round(i * (len(ordered) - 1) / (k - 1)) for i in range(k)}
    return [ordered[i] for i in sorted(indexes)]


def window(text, start, limit):
    start = max(0, int(start or 0))
    limit = max(200, int(limit or 2000))
    piece = text[start : start + limit]
    return {
        "start": start,
        "end": start + len(piece),
        "total": len(text),
        "text": piece,
    }
