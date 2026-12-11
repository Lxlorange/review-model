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

# 从已确认的标题读取手写编号。编号本身不赋予正文标题层级。
HEADING_PREFIX = re.compile(r"^(附录\s*[A-Z](?![A-Za-z0-9])|[0-9]+(?:\.[0-9]+)*)(?=\s|$|[\u3400-\u9fff（(])")


def heading_order(title: str) -> str:
    match = HEADING_PREFIX.match(title.lstrip())
    return "".join(match[1].split()) if match else ""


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

    # 结构证据的区间相对本块原文；页码从 1 起，坐标为 PDF 点。
    layout: list[tuple[int, int, str]] = field(default_factory=list)
    # 每个已匹配区域记录块内区间、PDF 页和矩形。同一张表可跨页。
    page_regions: list[tuple[int, int, int, tuple]] = field(default_factory=list)
    display_label: str = ""
    # (起, 止, 原件是否为列表项)，用于在表内逐段核实 PDF 显示标签。
    cell_paragraphs: list[tuple[int, int, bool]] = field(default_factory=list)

    object_types: tuple[str, ...] = ()  # 正文 XML 中实际存在的对象，可在同一块共存

    @property
    def display_heading(self) -> str:
        return f"{self.display_label} {self.text}" if self.display_label else self.text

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
    rendered_pdf: str = ""
    style_legend: dict[str, str] = field(default_factory=dict)
    page_nodes: dict[str, dict] = field(default_factory=dict)
    page_sizes: dict[int, tuple] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def layout_nodes(self, start, end):
        regions = {}
        for block in self.blocks:
            if block.char_end <= start or block.char_start >= end:
                continue
            for lo, hi, ref in block.layout:
                left, right = max(start, block.char_start + lo), min(end, block.char_start + hi)
                if left < right and ref in self.page_nodes:
                    regions.setdefault(ref, []).append((left, right))
        visible = dict.fromkeys(regions)
        for ref in regions:
            visible.update(dict.fromkeys(self.page_nodes[ref]["edges"].values()))
        return regions, visible

    def layout_context(self, start: int, end: int, style_book: dict | None = None) -> str:
        """只列出与当前引文范围相交的旁证，不向可引用正文插入标签。"""
        facts = []
        styles = {}
        regions, neighbors = self.layout_nodes(start, end)
        for block in self.blocks:
            if block.char_end <= start or block.char_start >= end:
                continue
            for lo, hi, description in block.layout:
                left = max(block.char_start + lo, start)
                right = min(block.char_start + hi, end)
                if left >= right:
                    continue
                snippet = self.text[left:min(right, left + 48)].replace("\n", " ")
                if description in self.style_legend:
                    styles.setdefault(description, []).append(f"[{left},{right})「{snippet[:18]}」")
                elif description not in self.page_nodes:
                    facts.append(f"- [{left},{right})「{snippet}」{description}")
        for ref, spans in styles.items():
            if style_book is None:
                facts.append(f"{ref} {' '.join(spans)}：{self.style_legend[ref]}")
            else:
                style_book[ref] = self.style_legend[ref]
                facts.append(f"{ref} {' '.join(spans)}")
        for page in sorted({self.page_nodes[ref]["page"] for ref in neighbors}):
            facts.append(f"PDF 第 {page} 页宽高 {self.page_sizes[page]} pt")
        for ref in neighbors:
            node = self.page_nodes[ref]
            anchor = ",".join(f"[{a},{b})" for a, b in regions.get(ref, ()))
            edges = " ".join(f"{rel}={other}" for rel, other in node["edges"].items()) if anchor else ""
            facts.append(f"{ref} {anchor} {node['kind']}「{node['text'][:30]}」"
                         f" 框{node['box']} {edges}".rstrip())
        return "\n".join(facts)

    def page_for(self, start: int, end: int) -> int | None:
        pages = {page for b in self.blocks if b.char_start <= start < b.char_end
                 for lo, hi, page, _ in b.page_regions
                 if b.char_start + lo <= start and end <= b.char_start + hi}
        return pages.pop() if len(pages) == 1 else None

    def section_at(self, offset: int) -> str:
        path = []
        for block in self.blocks:
            if block.char_start > offset:
                break
            if block.kind == "heading":
                while path and path[-1].level >= block.level:
                    path.pop()
                path.append(block)
        return " / ".join(b.display_heading for b in path)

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
            "style_legend": self.style_legend,
            "page_nodes": self.page_nodes,
            "page_sizes": self.page_sizes,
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


def _outline_level(paragraph) -> int:
    """OOXML 0–8 对应标题 1–9，9 是正文；段落直接设置优先于基样式。"""
    from docx.oxml.ns import qn

    def declared(element):
        properties = element.find(qn("w:pPr"))
        node = properties.find(qn("w:outlineLvl")) if properties is not None else None
        return node.get(qn("w:val")) if node is not None else None

    value = declared(paragraph._p)
    style = paragraph.style
    seen = set()
    while value is None and style is not None and style.style_id not in seen:
        seen.add(style.style_id)
        value = declared(style.element)
        style = style.base_style
    if value is not None and value.isdecimal() and int(value) < 9:
        return int(value) + 1
    return 0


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


M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _relation_images(document) -> dict[str, str]:
    """rId -> media/xxx.png"""
    out = {}
    for rel_id, rel in getattr(document.part, "rels", {}).items():
        if "image" in str(getattr(rel, "reltype", "")):
            target = str(getattr(rel, "target_ref", "") or "")
            if target:
                out[rel_id] = target.split("/")[-1]
    return out


def _paragraph_content(paragraph, images: dict[str, str]) -> tuple[str, list[dict]]:
    """按「接受所有修订」视图取段落文字，并收集图片/公式占位。

    w:ins 内的文字保留（作者新写的内容），w:del 内丢弃（已删除）。
    """
    pieces: list[str] = []
    placeholders: list[dict] = []

    def walk(node):
        tag = node.tag
        local = tag.rsplit("}", 1)[-1]
        if local == "del":
            return  # 整段删除内容跳过
        if local == "t":
            pieces.append(node.text or "")
            return
        if local == "delText":
            return
        if local == "drawing" or local == "object" or local == "pict":
            for blip in node.iter(f"{A_NS}blip"):
                rel_id = blip.get(f"{R_NS}embed") or blip.get(f"{R_NS}link")
                name = images.get(rel_id or "", "")
                placeholders.append({"kind": "image", "ref": name})
                pieces.append(f"[图片{':' + name if name else ''}]")
                break
            else:
                if local == "drawing":
                    placeholders.append({"kind": "image", "ref": ""})
                    pieces.append("[图片]")
                else:
                    placeholders.append({"kind": "object", "ref": ""})
                    pieces.append("[嵌入对象]")
            return
        if tag.startswith(M_NS) and local in ("oMath", "oMathPara"):
            text = "".join(t.text or "" for t in node.iter(f"{M_NS}t"))
            placeholders.append({"kind": "formula", "ref": ""})
            pieces.append(f"[公式{':' + text if text else ''}]")
            return
        for child in node:
            walk(child)

    walk(paragraph._p)
    return "".join(pieces), placeholders


def parse_docx(path: Path) -> StructuredDocument:
    try:
        import docx
    except ImportError as exc:
        raise RuntimeError("需要 python-docx：pip install python-docx") from exc

    document = docx.Document(str(path))
    cursor = _Cursor()
    blocks: list[Block] = []
    notes: list[str] = []
    images = _relation_images(document)

    body = document.element.body

    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text, placeholders = _paragraph_content(paragraph, images)
            style = paragraph.style.name if paragraph.style is not None else ""
            stripped = text.strip()
            if not stripped:
                cursor.add("\n")
                continue
            level = _outline_level(paragraph)
            numbering = _docx_numbering(paragraph)
            start, end = cursor.add(stripped + "\n")
            if level:
                blocks.append(Block("heading", stripped, start, end, level=level,
                                    order=heading_order(stripped), style=style, numbering=numbering))
            elif numbering:
                blocks.append(Block("list_item", stripped, start, end,
                                    level=numbering.get("ilvl", 0), style=style, numbering=numbering))
            else:
                blocks.append(Block("paragraph", stripped, start, end, style=style))
            if placeholders:
                blocks[-1].object_types = tuple(sorted({p["kind"] for p in placeholders}))
                blocks[-1].numbering["placeholders"] = placeholders

        elif tag == "tbl":
            table = Table(child, document)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            rendered = "\n".join(" | ".join(row) for row in rows)
            start, end = cursor.add(rendered + "\n")
            blocks.append(Block("table", rendered, start, end, rows=rows))

    return StructuredDocument(
        source="docx", path=str(path), text=cursor.text,
        blocks=blocks, degraded=False, notes=notes[:20],
    )


# ---------------------------------------------------------------- Markdown


def _html_rows(table_html: str) -> list[list[str]]:
    """只展开普通二维表。合并、嵌套或解析不全时保留输入标记。"""
    from xml.etree import ElementTree as ET

    try:
        table = ET.fromstring(table_html)
    except ET.ParseError:
        return []
    if (table.tag.lower() != "table" or any(node is not table and node.tag.lower() == "table"
                                            for node in table.iter())):
        return []
    rows = []
    for node in table.iter():
        if (node.tag.lower() not in ("table", "tbody", "tr", "td", "th") or node.attrib):
            return []
        if node.tag.lower() == "tr":
            cells = ["".join(cell.itertext()).strip() for cell in node if cell.tag.lower() in ("td", "th")]
            if not cells:
                return []
            rows.append(cells)
    return rows


def _render_table(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(row) for row in rows)


def parse_markdown(text: str, path: str = "<markdown>") -> StructuredDocument:
    """MinerU 输出的 Markdown：表格可能是管道表或 HTML 表，两者都保留结构。"""
    cursor = _Cursor()
    blocks: list[Block] = []
    lines = text.split("\n")
    buffer: list[str] = []
    table_rows: list[list[str]] = []
    html_table: list[str] = []
    html_depth = 0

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
            blocks.append(Block("paragraph", body, start, end))

    def flush_pipe_table():
        nonlocal table_rows
        if not table_rows:
            return
        rendered = _render_table(table_rows)
        start, end = cursor.add(rendered + "\n")
        blocks.append(Block("table", rendered, start, end, rows=table_rows))
        table_rows = []

    def flush_html_table():
        nonlocal html_table
        if not html_table:
            return
        markup = "\n".join(html_table)
        html_table = []
        rows = _html_rows(markup)
        rendered = _render_table(rows) if rows else markup
        start, end = cursor.add(rendered + "\n")
        blocks.append(Block("table", rendered, start, end, rows=rows))

    for line in lines:
        stripped = line.strip()

        # HTML 表格：MinerU 常见输出
        markup = stripped.lower()
        if html_table or "<table" in markup:
            if not html_table:
                flush_paragraph()
                flush_pipe_table()
            html_table.append(line)
            html_depth += markup.count("<table") - markup.count("</table>")
            if html_depth <= 0:
                flush_html_table()
                html_depth = 0
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            cells = [c.strip() for c in stripped[1:-1].split("|")]
            if len(table_rows) == 1 and all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue  # 分隔行
            table_rows.append(cells)
            continue
        flush_pipe_table()
        if not stripped:
            flush_paragraph()
            continue
        heading = re.fullmatch(r"(#{1,6})(?:[ \t]+(.*)|$)", stripped)
        if heading:
            flush_paragraph()
            title = (heading[2] or "").strip()
            start, end = cursor.add(title + "\n")
            blocks.append(Block("heading", title, start, end, level=len(heading[1]),
                                order=heading_order(title)))
            continue
        buffer.append(stripped)

    flush_paragraph()
    flush_pipe_table()
    flush_html_table()
    return StructuredDocument(
        source="markdown", path=path, text=cursor.text,
        blocks=blocks, degraded=True,
        notes=["输入为 Markdown，仅包含标记中呈现的结构，未提供原始页面或样式。"],
    )


# ---------------------------------------------------------------- TXT


def plain_document(text: str, path: str) -> StructuredDocument:
    blocks = []
    start = 0
    for line in text.splitlines(keepends=True):
        end = start + len(line)
        body = line.rstrip("\r\n")
        if body.strip():
            blocks.append(Block("paragraph", body, start, end))
        start = end
    return StructuredDocument(
        source="txt", path=path, text=text, blocks=blocks, degraded=True,
        notes=["纯文本输入未提供原始页面、样式或表格结构。"],
    )


def parse_txt(path: Path) -> StructuredDocument:
    with path.open(encoding="utf-8", newline="") as handle:
        return plain_document(handle.read(), str(path))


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