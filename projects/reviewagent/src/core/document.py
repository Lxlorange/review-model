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
import html as html_lib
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

# 公文/标准类文档常用自定义样式名，比文本正则更可靠
STYLE_ROLES = (
    ("章标题", "chapter"),
    ("条标题", "clause"),
    ("节标题", "clause"),
    ("一级标题", "chapter"),
    ("二级标题", "clause"),
    ("三级标题", "clause"),
    ("附录标题", "annex"),
    ("目录标题", "front"),
    ("目次标题", "front"),
    ("前言、引言标题", "front"),
    ("前言标题", "front"),
    ("引言标题", "front"),
    ("参考文献标题", "front"),
    ("索引标题", "front"),
    ("图标题", "caption"),
    ("表标题", "caption"),
    ("图 题", "caption"),
    ("表 题", "caption"),
    ("注", "note"),
    ("示例", "note"),
    ("段", "body"),
)


def style_role(style: str) -> str:
    """把 Word 样式名映射成语义角色。"""
    if not style:
        return ""
    if style.lower().startswith("heading"):
        return "heading"
    for key, role in STYLE_ROLES:
        if key in style:
            return role
    return ""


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


W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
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

    def walk(node, deleted=False):
        tag = node.tag
        local = tag.rsplit("}", 1)[-1]
        if local == "del":
            return  # 整段删除内容跳过
        if local == "t" and not deleted:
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
            pieces.append(f"[公式{':' + text[:40] if text else ''}]")
            return
        for child in node:
            walk(child, deleted)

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
    notes: list[str] = []
    images = _relation_images(document)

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
                # 纯图片/公式段落没有文字，仍要保留占位，否则视觉通道找不到它
                if placeholders:
                    start, end = cursor.add("[图片]\n" if placeholders[0]["kind"] == "image"
                                            else "[公式]\n")
                    kind = "image" if placeholders[0]["kind"] == "image" else "formula"
                    blocks.append(Block(kind, "[图片]" if kind == "image" else "[公式]",
                                        start, end, style=style,
                                        numbering={"placeholders": placeholders}))
                else:
                    cursor.add("\n")
                continue
            if style.lower().startswith("toc") or TOC_LINE_RE.search(text):
                notes.append(f"跳过目次行：{stripped[:40]}")
                continue

            numbering = _docx_numbering(paragraph)
            role = style_role(style)
            heading = _heading_of(stripped)

            # 样式优先：Word 的「标准文件_章标题」这类样式名本身就是可靠结构
            if role in ("chapter", "clause", "annex", "front"):
                level = {"chapter": 1, "clause": 2, "annex": 1, "front": 0}[role]
                start, end = cursor.add(stripped + "\n")
                order = heading[0] if heading else ""
                blocks.append(Block("heading", stripped, start, end, level=level,
                                    order=order, style=style))
            elif role == "caption":
                start, end = cursor.add(stripped + "\n")
                blocks.append(Block("caption", stripped, start, end, style=style,
                                    numbering={"role": "caption"}))
            elif heading and role != "body":
                # 没有专用样式时退回文本判断
                level = 0
                if style.lower().startswith("heading"):
                    digits = re.findall(r"\d+", style)
                    level = int(digits[0]) if digits else 1
                elif numbering.get("ilvl") is not None:
                    level = numbering["ilvl"] + 1
                start, end = cursor.add(stripped + "\n")
                if level or re.match(r"^(\d+(\.\d+)*|附录\s*[A-Z])", heading[0]):
                    blocks.append(Block("heading", stripped, start, end,
                                        level=level or (heading[0].count(".") + 1),
                                        order=heading[0], style=style))
                elif numbering:
                    blocks.append(Block("list_item", stripped, start, end,
                                        level=numbering.get("ilvl", 0), style=style,
                                        numbering=numbering))
                else:
                    blocks.append(Block("paragraph", stripped, start, end, style=style))
            elif numbering:
                start, end = cursor.add(stripped + "\n")
                blocks.append(Block("list_item", stripped, start, end,
                                    level=numbering.get("ilvl", 0), style=style,
                                    numbering=numbering))
            else:
                start, end = cursor.add(stripped + "\n")
                blocks.append(Block("paragraph", stripped, start, end, style=style))
            # 含图片/公式的段落，额外产出一条占位块，供视觉通道定位
            media = [p for p in placeholders if p["kind"] in ("image", "formula")]
            if media:
                kind = media[0]["kind"]
                options = "、".join(p.get("ref") or p["kind"] for p in media)
                blocks.append(Block(
                    kind, f"[{kind}:{options}]", start, end, style=style,
                    numbering={"placeholders": media}))

        elif tag == "tbl":
            table = Table(child, document)
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            rendered = "\n".join(" | ".join(row) for row in rows)
            start, end = cursor.add(rendered + "\n")
            blocks.append(Block("table", rendered, start, end, rows=rows))

    return StructuredDocument(
        source="docx", path=str(path), text=cursor.text.strip() + "\n",
        blocks=blocks, degraded=False, notes=notes[:20],
    )


# ---------------------------------------------------------------- Markdown


def _expand_html_table(table_html: str) -> list[list[str]]:
    """把 MinerU 的 <table> 摊成二维网格，合并单元格按跨度重复填充。"""
    rows: list[list[str]] = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, re.S):
        cells: list[str] = []
        for cell in re.findall(r"<t[dh]([^>]*)>(.*?)</t[dh]>", tr, re.S):
            attrs, body = cell
            text = re.sub(r"<[^>]+>", "", body)
            text = html_lib.unescape(text).replace("\n", " ").strip()
            span_match = re.search(r'colspan\s*=\s*"(\d+)"', attrs)
            span = int(span_match.group(1)) if span_match else 1
            cells.extend([text] * min(span, 12))
        if cells:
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

    def flush_pipe_table():
        nonlocal table_rows
        if not table_rows:
            return
        rendered = _render_table(table_rows)
        table_rows = []
        start, end = cursor.add(rendered + "\n")
        blocks.append(Block("table", rendered, start, end, rows=table_rows or []))

    def flush_html_table():
        nonlocal html_table
        if not html_table:
            return
        rows = _expand_html_table("\n".join(html_table))
        html_table = []
        if not rows:
            return
        rendered = _render_table(rows)
        start, end = cursor.add(rendered + "\n")
        blocks.append(Block("table", rendered, start, end, rows=rows))

    for line in lines:
        stripped = line.strip()

        # HTML 表格：MinerU 常见输出
        if "<table" in stripped and not html_table:
            flush_paragraph()
            flush_pipe_table()
            html_table = [stripped]
            if "</table>" in stripped:
                flush_html_table()
            continue
        if html_table:
            html_table.append(stripped)
            if "</table>" in stripped:
                flush_html_table()
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells if c):
                continue  # 分隔行
            table_rows.append(cells)
            continue
        flush_pipe_table()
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
    flush_pipe_table()
    flush_html_table()
    return StructuredDocument(
        source="pdf", path=path, text=cursor.text.strip() + "\n",
        blocks=blocks, degraded=True,
        notes=["PDF 经 MinerU 转 Markdown：表格结构保留，标点与公式可能有识别误差"],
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