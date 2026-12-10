# -*- coding: utf-8 -*-
"""文档索引：抽取图/表/附录/术语/引用的定义与使用位置。

用途有两个：
  1. 给每个段落审查附加「全篇上下文」，解决切分导致的上下文丢失；
  2. 做确定性差分（前向引用、未引用、编号断档），这些不需要模型。

    python -m projects.reviewagent.core.index --path x.md --dump
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.document import StructuredDocument, load  # noqa: E402

# 定义行：行首「图 3」「表 2」「附录 A」，后跟分隔与标题
DEFINE = re.compile(r"^\s*(图|表)\s*([A-Z0-9]+(?:\.\d+)?)\s*[\s　\t]+(\S.*)$")
DEFINE_STRICT = re.compile(r"^\s*(图|表)\s*([A-Z0-9]+(?:\.\d+)?)\s*[\s　\t]+(\S{2,40})\s*$")
APPENDIX_DEF = re.compile(
    r"^\s*附录\s*([A-Z])\s*(?:[（(]\s*(规范性|资料性)\s*[)）])?\s*(.*)$")
NATURE_ONLY = re.compile(r"^[（(]\s*(规范性|资料性)\s*[)）]$")
# 引用：引导词后 N 字内出现图/表编号
REFERENCE = re.compile(
    r"(?:见|参见|详见|按照|符合|满足|如下|所示|规定|依据)[^。；\n]{0,12}?"
    r"(图|表)\s*([A-Z0-9]+(?:\.\d+)?)")
# 任意位置出现的图/表编号（用于覆盖「表5的备注列」这类）
ANY_REF = re.compile(r"(图|表)\s*([A-Z0-9]+(?:\.\d+)?)")
APPENDIX_REF = re.compile(r"附录\s*([A-Z])(?![A-Za-z])")
# 目次行：编号 + 点线/多空格 + 页码
TOC_LIKE = re.compile(r"(\.{2,}|…{2,}|\s{2,})\s*(?:\d+|[IVX]+)\s*$")
FIRST_IS_DEF = re.compile(r"^\s*(图|表)\s*[A-Z0-9]+(?:\.\d+)?\s*[\s　	]+\S")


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
            lines.append(f"- 全篇章级标题：{titles}" + ("…" if len(self.sections) > max_items else ""))
        for kind, label in (("figure", "图"), ("table", "表"), ("appendix", "附录")):
            items = self.by_kind(kind)
            if not items:
                continue
            names = "、".join(item.key for item in items[:max_items])
            lines.append(f"- 全篇定义的{label}：{names}"
                         + ("…" if len(items) > max_items else ""))
        return "\n".join(lines)

    def context_for(self, start: int, end: int, radius: int = 3000) -> str:
        """给定范围，返回附近相关的定义清单，供该段落审查使用。"""
        near = [item for item in self.definitions
                if start - radius <= item.char_start <= end + radius]
        if not near:
            return ""
        lines = ["【本段附近出现的图表/附录定义】"]
        for item in near[:20]:
            title = f"「{item.title}」" if item.title else ""
            lines.append(f"- {item.key}{title}（位置 {item.char_start}）")
        return "\n".join(lines)

    def to_dict(self):
        return {
            "sections": [{"title": t, "char_start": p} for t, p in self.sections],
            "definitions": [d.to_dict() for d in self.definitions],
            "references": [r.to_dict() for r in self.references],
        }


def build(doc: StructuredDocument) -> DocumentIndex:
    index = DocumentIndex()
    in_toc = False
    blocks = doc.blocks

    for position, block in enumerate(blocks):
        text = block.text.strip()
        if not text:
            continue
        if block.kind == "heading" and re.match(r"^目\s*次$", text):
            in_toc = True
            continue
        if block.kind == "heading" and not TOC_LIKE.search(text):
            in_toc = False
        if in_toc or TOC_LIKE.search(text):
            continue

        first_line = text.split("\n", 1)[0]

        # 附录定义：MinerU 常把「附录 A」「(规范性)」「标题」拆成三块
        match = APPENDIX_DEF.match(first_line)
        if match and len(first_line) <= 20:
            nature = match.group(2) or ""
            title = match.group(3).strip()
            for offset in (1, 2):
                if title or position + offset >= len(blocks):
                    break
                nxt = blocks[position + offset]
                nxt_text = nxt.text.strip()
                if not nxt_text:
                    continue
                if not nature and NATURE_ONLY.match(nxt_text):
                    nature = NATURE_ONLY.match(nxt_text).group(1)
                    continue
                if not title and len(nxt_text) <= 40:
                    title = nxt_text
                    break
            index.definitions.append(Item(
                "appendix", f"附录{match.group(1)}", block.char_start,
                block.char_start + min(80, len(text)),
                title=title[:40], nature=nature))
            continue

        # 图/表定义：必须以「图N」「表N」开头，后跟分隔和短标题
        if block.kind in ("paragraph", "heading", "caption"):
            match = DEFINE_STRICT.match(first_line)
            if match and not first_line.endswith(("。", "；", "，", "：", ":")):
                kind = "figure" if match.group(1) == "图" else "table"
                index.definitions.append(Item(
                    kind, f"{match.group(1)}{match.group(2)}", block.char_start,
                    block.char_start + len(first_line), title=match.group(3)))
                continue

        # 引用：段落内出现「图N/表N/附录N」，且不是该图表的定义行
        if block.kind == "paragraph":
            defined_here = any(item.key in first_line and item.char_start == block.char_start
                               for item in index.definitions[-3:])
            if not (defined_here and FIRST_IS_DEF.match(first_line)):
                for match in ANY_REF.finditer(text):
                    kind = "figure" if match.group(1) == "图" else "table"
                    key = f"{match.group(1)}{match.group(2)}"
                    offset = block.char_start + match.start()
                    index.references.append(Item(kind, key, offset,
                                                 offset + len(match.group(0))))
            # 附录引用：正文「按照附录A」「见附录 A」
            for match in APPENDIX_REF.finditer(text):
                offset = block.char_start + match.start()
                index.references.append(Item("appendix", f"附录{match.group(1)}",
                                             offset, offset + len(match.group(0))))

    # 章级标题清单：01 号「必备要素齐全」需要全篇视野
    for block in blocks:
        if block.kind != "heading":
            continue
        style = block.style or ""
        text = block.text.strip()
        if not text:
            continue
        if "章标题" in style or block.level == 1 or text in ("前言", "引言", "目次", "参考文献", "索引"):
            index.sections.append((text, block.char_start))

    index.definitions.sort(key=lambda x: x.char_start)
    index.references.sort(key=lambda x: x.char_start)
    # 同一 key 只保留第一次定义（MinerU 可能把标题行重复输出）
    unique: dict[str, Item] = {}
    for item in index.definitions:
        unique.setdefault(f"{item.kind}:{item.key}", item)
    index.definitions = sorted(unique.values(), key=lambda x: x.char_start)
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