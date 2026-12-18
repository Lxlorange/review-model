"""按解析到的标题和块边界切分原文，保留文档坐标。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.document import Block, StructuredDocument, load  # noqa: E402
from core.segmenter import Segment, route_skills, split_document  # noqa: E402


def _kind_of(block: Block) -> str:
    if block.kind != "heading":
        return ""
    order = block.order
    style = block.style or ""
    title = block.text.strip()
    if order.startswith("附录") or "附录" in style:
        return "annex"
    if order.isdigit():
        return "chapter"
    if order in ("前言", "引言", "目次", "参考文献", "索引") or \
            title in ("前言", "引言", "目次", "参考文献", "索引"):
        return "front"
    if "章标题" in style:
        return "chapter"
    if "条标题" in style or "节标题" in style:
        return "clause"
    if not order:
        return ""
    return "clause"


def _sentence_heading(text: str) -> bool:
    """带句号或分号的长标题是条款正文，不另起审查段。"""
    body = text.strip()
    return len(body) >= 20 and ("。" in body or "；" in body)


def split(doc: StructuredDocument, max_chars: int = 3000) -> list[Segment]:
    """按短标题切分；超长单元只在表格之外切。"""
    if max_chars < 1:
        raise ValueError("max_chars 必须大于 0")
    if doc.source == "txt":
        return split_document(doc.text, max_chars)
    segments = []
    kind, heading = ("preamble" if doc.headings() else "whole"), ""
    start = end = 0

    def flush():
        body = doc.text[start:end]
        if body.strip():
            segments.append(Segment("", kind, heading, body, start, end))

    for block in doc.blocks:
        opens = block.kind == "heading" and not _sentence_heading(block.text)
        if opens or block.char_end - start > max_chars:
            flush()
            start = block.char_start
        if opens:
            kind = _kind_of(block) or "heading"
            heading = block.display_heading.strip()
        end = block.char_end
    flush()

    for index, segment in enumerate(segments, 1):
        segment.segment_id = f"seg_{index}"
        segment.skills = route_skills(segment)
    return segments


def main():
    parser = argparse.ArgumentParser(description="结构化切分")
    parser.add_argument("--path", required=True)
    parser.add_argument("--max-chars", type=int, default=3000)
    parser.add_argument("--dump", action="store_true")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    doc = load(args.path)
    segments = split(doc, args.max_chars)
    empty = sum(1 for s in segments if not s.skills)
    print(f"{doc.source}  块 {len(doc.blocks)}  →  单元 {len(segments)}  "
          f"无 Skill {empty}")
    from collections import Counter
    print("单元类型：", Counter(s.kind for s in segments))
    print("长度 p50：", sorted(len(s.text) for s in segments)[len(segments) // 2] if segments else 0)
    if args.dump:
        for segment in segments[:25]:
            print(f"  {segment.segment_id:8} {segment.kind:10} "
                  f"{len(segment.text):>5}字 {','.join(segment.skills)[:60]}")
            print(f"      {segment.text[:70]!r}")
    if args.json:
        payload = [{"segment_id": s.segment_id, "kind": s.kind, "heading": s.heading,
                    "chars": len(s.text), "skills": s.skills,
                    "char_start": s.char_start, "char_end": s.char_end}
                   for s in segments]
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        print(f"已写 {args.json}")


if __name__ == "__main__":
    main()