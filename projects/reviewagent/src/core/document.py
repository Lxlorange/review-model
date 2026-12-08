# -*- coding: utf-8 -*-
"""把 Word / PDF / TXT 统一解析成结构化文档对象。

设计意图：格式类审查应当作用在结构上，而不是在 OCR 之后的纯文本上猜。
  Word  → 直接读编号层级、样式、表格单元格
  PDF   → 走 MinerU 出 Markdown，保留表格边界与公式
  TXT   → 兼容旧输入，但会标记为 degraded

    python -m projects.reviewagent.core.document --path x.docx --dump
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

CHAPTER_RE = re.compile(r"^(\d+)\s+(\S.*)$")
SUBCLAUSE_RE = re.compile(r"^(\d+(?:\.\d+)+)\s*(\S.*)$")
ANNEX_RE = re.compile(r"^附录\s*([A-Z])\s*(?:[（(]\s*(?:规范性|资料性)\s*[)）])?\s*(.*)$")
FRONT_RE = re.compile(r"^(前言|引言|目次|目\s*次|参考文献|索引)$")
TOC_LINE_RE = re.compile(r"(\.{2,}|…{2,}|\t)\s*(?:\d+|[IVX]+)\s*$")
# 「1  总则:李俊毅  曹忠露」「附录A:李俊毅」——章节起草人名单，不是标题
_NAME = r"[一-鿿]{1,3}(?:[ 　]{1,3}[一-鿿]{1,3})?"
ROSTER_LINE = re.compile(
    rf"^(\d+(?:\.\d+)*|附录\s*[A-Z])\s*[^\n:：]{{0,40}}[:：]\s*"
    rf"{_NAME}(?:[\s、]+{_NAME})*[\s、]*$")


@dataclass
class Block:
    """文档里的一个原子块。"""

    kind: str                    # heading / paragraph / table / formula / image / list_item
    text: str
    char_start: int
    char_end: int
    level: int = 0               # heading 层级；list_item 嵌套深度
    order: str = ""              # "1"、"2.1"、"A.1" 这类编号
    style: str = ""              # Word 样式名，便于诊断
    rows: list[list[str]] = field(default_factory=list)
    numbering: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuredDocument:
    source: str                  # docx / pdf / txt
    path: str
    text: str                    # 归一化后的纯文本，偏移以此为准
    blocks: list[Block] = field(default_factory=list)
    degraded: bool = False       # True 表示经过了 OCR/TXT 降级
    notes: list[str] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def headings(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "heading"]

    def tables(self) -> list[Block]:
        return [b for b in self.blocks if b.kind == "table"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "path": self.path,
            "degraded": self.degraded,
            "notes": self.notes,
            "sha256": self.sha256,
            "chars": len(self.text),
            "blocks": [b.to_dict() for b in self.blocks],
        }


class _Cursor:
    """按顺序往 text 里追加内容，记录每块起止偏移。"""

    def __init__(self):
        self.parts: list[str] = []
        self.pos = 0

    def add(self, text: str) -> tuple[int, int]:
        start = self.pos
        self.parts.append(text)
        self.pos += len(text)
        return start, self.pos

    @property
    def text(self) -> str:
        return "".join(self.parts)


def _heading_of(line: str) -> tuple[str, str] | None:
    """按 GB/T 1.1 的编号形态判断标题，返回 (order, title)。"""
    line = line.strip()
    if not line:
        return None
    if ROSTER_LINE.match(line):
        return None
    match = ANNEX_RE.match(line)
    if match:
        return f"附录{match.group(1)}", match.group(2)
    match = CHAPTER_RE.match(line)
    if match and len(match.group(2)) <= 40:
        return match.group(1), match.group(2)
    match = SUBCLAUSE_RE.match(line)
    if match and len(match.group(2)) <= 40 and not match.group(2).endswith(("。", "；")):
        return match.group(1), match.group(2)
    # 「前言 Ⅲ」「目次 i」这类带页码的前置标题
    front_page = re.match(r"^(前言|引言|目\s*次|参考文献|索引)\s+(?:\d+|[IVXivx]+)$", line)
    if front_page:
        return front_page.group(1).replace(" ", ""), line
    if FRONT_RE.match(line):
        return line.replace(" ", ""), line
    return None


# ---------------------------------------------------------------- Word


def _docx_numbering(paragraph) -> dict[str, Any]:
    pPr = paragraph._p.pPr
    numpr = pPr.numPr if pPr is not None else None
    if numpr is None:
        return {}
    out = {}
    if numpr.numId is not None and numpr.numId.val is not None:
        out["numId"] = numpr.numId.val
    if numpr.ilvl is not None and numpr.ilvl.val is not None:
        out["ilvl"] = numpr.ilvl.val
    return out


def parse_docx(path: Path) -> StructuredDocument:
    try:
        import docx
    except ImportError as exc:
        raise RuntimeError("需要 python-docx：pip install python-docx") from exc

    document = docx.Document(str(path))
    cursor = _Cursor()
    blocks: list[Block] = []
    notes: list[str] = []

    body = document.element.body
    para_index = 0
    table_index = 0
    paragraphs = document.paragraphs
    tables = document.tables

    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            if para_index >= len(paragraphs):
                continue
            paragraph = paragraphs[para_index]
            para_index += 1
            text = paragraph.text
            style = paragraph.style.name if paragraph.style is not None else ""
            stripped = text.strip()
            if not stripped:
                start, end = cursor.add("\n")
                continue
            if style.lower().startswith("toc") or TOC_LINE_RE.search(text):
                notes.append(f"跳过目次行：{stripped[:40]}")
                continue

            numbering = _docx_numbering(paragraph)
            heading = _heading_of(stripped)
            level = 0
            if style.lower().startswith("heading"):
                digits = re.findall(r"\d+", style)
                level = int(digits[0]) if digits else 1
            elif numbering.get("ilvl") is not None:
                level = numbering["ilvl"] + 1

            start, end = cursor.add(stripped + "\n")
            if heading and (level or re.match(r"^(\d+(\.\d+)*|附录\s*[A-Z])", heading[0])):
                blocks.append(Block("heading", stripped, start, end, level=level or
                                    (heading[0].count(".") + 1),
                                    order=heading[0], style=style))
            elif numbering:
                blocks.append(Block("list_item", stripped, start, end,
                                    level=numbering.get("ilvl", 0), style=style,
                                    numbering=numbering))
            else:
                blocks.append(Block("paragraph", stripped, start, end, style=style))

        elif tag == "tbl":
            if table_index >= len(tables):
                continue
            table = tables[table_index]
            table_index += 1
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            rendered = "\n".join(" | ".join(row) for row in rows)
            start, end = cursor.add(rendered + "\n")
            blocks.append(Block("table", rendered, start, end, rows=rows))

    return StructuredDocument(
        source="docx", path=str(path), text=cursor.text.strip() + "\n",
        blocks=blocks, degraded=False, notes=notes[:20],
    )


# ---------------------------------------------------------------- Markdown


def parse_markdown(text: str, path: str = "<markdown>") -> StructuredDocument:
    """MinerU 输出的 Markdown：保留表格边界、公式与图片引用。"""
    cursor = _Cursor()
    blocks: list[Block] = []
    lines = text.split("\n")
    buffer: list[str] = []
    table_buffer: list[list[str]] = []
    in_toc = False

    def flush_paragraph():
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        buffer.clear()
        if not body:
            return
        start, end = cursor.add(body + "\n")
        if re.fullmatch(r"\$\$.*\$\$", body, re.S) or body.startswith("\\begin{"):
            blocks.append(Block("formula", body, start, end))
        elif body.startswith("!["):
            blocks.append(Block("image", body, start, end))
        else:
            heading = _heading_of(body)
            if heading:
                blocks.append(Block("heading", body, start, end, order=heading[0],
                                    level=heading[0].count(".") + 1))
            else:
                blocks.append(Block("paragraph", body, start, end))

    def flush_table():
        nonlocal table_buffer
        if not table_buffer:
            return
        rows = table_buffer
        table_buffer = []
        rendered = "\n".join(" | ".join(row) for row in rows)
        start, end = cursor.add(rendered + "\n")
        blocks.append(Block("table", rendered, start, end, rows=rows))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells if c):
                continue  # 分隔行
            table_buffer.append(cells)
            continue
        flush_table()
        if not stripped:
            flush_paragraph()
            continue
        if stripped.startswith("#"):
            flush_paragraph()
            title = stripped.lstrip("#").strip()
            start, end = cursor.add(title + "\n")
            level = len(stripped) - len(stripped.lstrip("#"))
            heading = _heading_of(title)
            blocks.append(Block("heading", title, start, end, level=level,
                                order=heading[0] if heading else ""))
            in_toc = bool(re.match(r"^目\s*次$", title))
            continue
        # 目次区：标题后带页码，跳过
        if in_toc or TOC_LINE_RE.search(stripped):
            continue
        buffer.append(stripped)

    flush_paragraph()
    flush_table()
    return StructuredDocument(
        source="pdf", path=path, text=cursor.text.strip() + "\n",
        blocks=blocks, degraded=True,
        notes=["PDF 经 MinerU 转 Markdown，公式与表格可能有损失"],
    )


# ---------------------------------------------------------------- TXT


def parse_txt(path: Path) -> StructuredDocument:
    text = path.read_text(encoding="utf-8", errors="ignore")
    cursor = _Cursor()
    blocks: list[Block] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cursor.add("\n")
            continue
        start, end = cursor.add(stripped + "\n")
        if "|" in stripped and stripped.count("|") >= 2:
            rows = [[c.strip() for c in stripped.split("|")]]
            blocks.append(Block("table", stripped, start, end, rows=rows))
            continue
        heading = _heading_of(stripped)
        if heading:
            blocks.append(Block("heading", stripped, start, end, order=heading[0],
                                level=heading[0].count(".") + 1))
        else:
            blocks.append(Block("paragraph", stripped, start, end))
    return StructuredDocument(
        source="txt", path=str(path), text=cursor.text, blocks=blocks,
        degraded=True, notes=["纯文本输入，无结构信息，格式类问题无法可靠判断"],
    )


# ---------------------------------------------------------------- entry


def load(path: str | Path) -> StructuredDocument:
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".docx":
        return parse_docx(target)
    if suffix in {".md", ".markdown"}:
        return parse_markdown(target.read_text(encoding="utf-8", errors="ignore"),
                              str(target))
    if suffix == ".txt":
        return parse_txt(target)
    if suffix in {".pdf", ".doc"}:
        raise SystemExit(f"{suffix} 需要先转 Markdown（MinerU），不支持直接解析：{target}")
    raise SystemExit(f"不支持的格式：{suffix}")


def main():
    parser = argparse.ArgumentParser(description="解析结构化文档")
    parser.add_argument("--path", required=True)
    parser.add_argument("--dump", action="store_true", help="输出块结构摘要")
    parser.add_argument("--json", default="", help="写出完整 JSON")
    args = parser.parse_args()

    document = load(args.path)
    print(f"{document.source}  {document.path}")
    print(f"字符 {len(document.text)}  块 {len(document.blocks)}  "
          f"降级 {document.degraded}")
    if document.notes:
        for note in document.notes[:5]:
            print(f"  注：{note}")
    kinds: dict[str, int] = {}
    for block in document.blocks:
        kinds[block.kind] = kinds.get(block.kind, 0) + 1
    print("块类型：", kinds)
    if args.dump:
        for block in document.blocks[:40]:
            tag = f"{block.kind}/{block.order}" if block.order else block.kind
            print(f"  [{block.char_start}:{block.char_end}] {tag:22} "
                  f"{block.text[:60]!r}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(document.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"已写 {args.json}")


if __name__ == "__main__":
    main()