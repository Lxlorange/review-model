# -*- coding: utf-8 -*-
"""为模型索引显式章节和图表、附录编号的原文出现位置。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.document import StructuredDocument, load  # noqa: E402

# 匹配可查找的显式标识。行首记录是候选，不能单凭编号确定图表归属。
IDENTIFIER = re.compile(r"(图|表)\s*([A-Z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)*)|附录\s*([A-Z])(?![A-Za-z])")


@dataclass
class Item:
    kind: str            # figure / table / appendix
    key: str             # 图3 / 表2 / 附录A
    char_start: int
    char_end: int
    title: str = ""
    nature: str = ""     # 附录的规范性/资料性

    def to_dict(self):
        return asdict(self)


@dataclass
class DocumentIndex:
    definitions: list[Item] = field(default_factory=list)
    references: list[Item] = field(default_factory=list)
    sections: list[tuple[str, int]] = field(default_factory=list)  # (标题, 偏移)

    def by_kind(self, kind: str) -> list[Item]:
        return [d for d in self.definitions if d.kind == kind]

    def summary(self, max_items: int = 40) -> str:
        """压缩成一段文字，塞进段落审查的 prompt。"""
        lines = []
        if self.sections:
            titles = "、".join(title for title, _ in self.sections[:max_items])
            lines.append(f"- 解析到的章级标题候选：{titles}" + ("…" if len(self.sections) > max_items else ""))
        for kind, label in (("figure", "图"), ("table", "表"), ("appendix", "附录")):
            items = self.by_kind(kind)
            if not items:
                continue
            names = "、".join(item.key for item in items[:max_items])
            lines.append(f"- 由行文格式提取的{label}编号候选：{names}"
                         + ("…" if len(items) > max_items else ""))
        return "\n".join(lines)

    def context_for(self, start: int, end: int, radius: int = 3000) -> str:
        return self.context_for_ranges([(start, end)], radius)

    def context_for_ranges(self, ranges, radius: int = 3000) -> str:
        """给定范围，返回附近相关的定义清单，供该段落审查使用。"""
        mentioned = {r.key for r in self.references
                     if any(start <= r.char_start < end for start, end in ranges)}
        near = [item for item in self.definitions
                if item.key in mentioned or any(start - radius <= item.char_start <= end + radius for start, end in ranges)]
        near.sort(key=lambda item: item.key not in mentioned)
        if not near:
            return ""
        lines = ["【本批引用或附近出现的行首编号候选（含同一行的后续原文）】"]
        for item in near[:20]:
            excerpt = item.title[:80] + ("…" if len(item.title) > 80 else "")
            title = f"「{excerpt}」" if excerpt else ""
            lines.append(f"- {item.key}{title}（位置 {item.char_start}）")
        if len(near) > 20:
            lines.append("…")
        return "\n".join(lines)

    def to_dict(self):
        return {
            "sections": [{"title": t, "char_start": p} for t, p in self.sections],
            "definitions": [d.to_dict() for d in self.definitions],
            "references": [r.to_dict() for r in self.references],
        }


def build(doc: StructuredDocument) -> DocumentIndex:
    index = DocumentIndex()
    for block in doc.blocks:
        if block.kind == "toc":
            continue
        if block.kind == "heading" and block.level == 1:
            index.sections.append((block.display_heading, block.char_start))
        start = block.char_start
        for line in doc.text[start:block.char_end].splitlines(keepends=True):
            first = len(line) - len(line.lstrip())
            for match in IDENTIFIER.finditer(line):
                label = match[1] or "附录"
                key = label + (match[2] or match[3])
                item = Item({"图": "figure", "表": "table", "附录": "appendix"}[label],
                            key, start + match.start(), start + match.end())
                if match.start() == first:
                    item.title = line[match.end():].strip()
                    index.definitions.append(item)
                else:
                    index.references.append(item)
            start += len(line)
    return index


def main():
    parser = argparse.ArgumentParser(description="构建文档索引")
    parser.add_argument("--path", required=True)
    parser.add_argument("--dump", action="store_true")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    doc = load(args.path)
    index = build(doc)
    print(f"{doc.source}  {len(doc.text)} 字")
    print(f"定义 {len(index.definitions)}  引用 {len(index.references)}")
    by_kind: dict[str, int] = {}
    for item in index.definitions:
        by_kind[item.kind] = by_kind.get(item.kind, 0) + 1
    print("定义构成：", by_kind)
    if args.dump:
        print("\n--- 定义 ---")
        for item in index.definitions[:20]:
            print(f"  {item.key:10} [{item.char_start}] {item.title[:30]}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(index.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"\n已写 {args.json}")


if __name__ == "__main__":
    main()