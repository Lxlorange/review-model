# -*- coding: utf-8 -*-
"""把结构化文档切成审查单元，供 segment_review 使用。

与旧 `segmenter.split_document` 的区别：
  - 结构来自解析器（Word 的编号 / Markdown 的标题），不靠正则猜
  - 不跨标题合并，避免一个单元里混多个 Skill
  - 超长单元在表格外切，保护表头

    python -m projects.reviewagent.core.segments --path x.docx --dump
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.document import Block, StructuredDocument, load  # noqa: E402
from core.segmenter import Segment, route_skills  # noqa: E402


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


def split(doc: StructuredDocument, max_chars: int = 3000) -> list[Segment]:
    """按标题切分；超长单元只在表格之外切。"""
    units: list[tuple[str, str, list[Block]]] = []
    current: list[Block] = []
    current_kind, current_heading = "preamble", ""

    def flush():
        nonlocal current, current_kind, current_heading
        if current:
            units.append((current_kind, current_heading, current))
        current = []

    for block in doc.blocks:
        if block.kind == "heading":
            flush()
            current_kind = _kind_of(block) or "front"
            current_heading = block.text.strip()
            current.append(block)
        else:
            current.append(block)
    flush()

    segments: list[Segment] = []
    for kind, heading, blocks in units:
        text = "\n".join(b.text for b in blocks).strip()
        if not text:
            continue
        start = blocks[0].char_start
        end = blocks[-1].char_end
        if len(text) <= max_chars:
            segments.append(Segment("", kind, heading, text, start, end))
            continue
        # 超长：按块累积，表格不拆
        bucket, size = [], 0
        for block in blocks:
            if bucket and size + len(block.text) > max_chars:
                body = "\n".join(b.text for b in bucket).strip()
                segments.append(Segment("", kind, heading if bucket[0] is blocks[0] else "",
                                        body, bucket[0].char_start, bucket[-1].char_end))
                bucket, size = [], 0
            bucket.append(block)
            size += len(block.text)
        if bucket:
            body = "\n".join(b.text for b in bucket).strip()
            segments.append(Segment("", kind, heading if bucket[0] is blocks[0] else "",
                                    body, bucket[0].char_start, bucket[-1].char_end))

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
    print("长度 p50：", sorted(len(s.text) for s in segments)[len(segments) // 2])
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