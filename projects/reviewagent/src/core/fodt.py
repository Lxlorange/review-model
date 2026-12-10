# -*- coding: utf-8 -*-
"""FODT（ODF 扁平 XML）解析器。

换掉 python-docx 的原因：内容控件（w:sdt）里的文字会被 python-docx 静默丢弃。
实测 302KB 的样本文档，三句关键引导语（第 2 章、第 3 章各一句，以及文件名称）
全部藏在 sdt 里，python-docx 一条都没读到。

LibreOffice 转 FODT 后：
  - 内容控件展开为普通段落，文字不丢
  - 表格结构完整（6/6）
  - 样式名保留（如 标准文件_一级条标题），可据此判断标题层级

    python -m projects.reviewagent.src.core.fodt --path x.docx --dump
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.document import Block, StructuredDocument, _Cursor, _heading_of  # noqa: E402


def find_soffice() -> str:
    import os
    env = os.environ.get("SOFFICE_BIN", "")
    if env and Path(env).is_file():
        return env
    for name in ("soffice", "libreoffice", "/usr/bin/soffice",
                 r"C:\Program Files\LibreOffice\program\soffice.exe",
                 r"D:\software\LibreOffice\program\soffice.exe"):
        if Path(name).is_file():
            return name
        import shutil
        if shutil.which(name):
            return name
    return ""


def docx_to_fodt(source: Path, out_dir: Path) -> Path:
    soffice = find_soffice()
    if not soffice:
        raise RuntimeError("未找到 LibreOffice（可用 SOFFICE_BIN 指定）")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{source.stem}.fodt"
    with tempfile.TemporaryDirectory(dir=out_dir) as staging, tempfile.TemporaryDirectory() as profile:
        cmd = [soffice, "--headless", "--norestore",
               f"-env:UserInstallation={Path(profile).as_uri()}",
               "--convert-to", "fodt", "--outdir", str(Path(staging).resolve()), str(source.resolve())]
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
        converted = Path(staging) / target.name
        if result.returncode or not converted.is_file():
            raise RuntimeError(f"FODT 转换失败：{(result.stderr or result.stdout)[:300]}")
        converted.replace(target)
    return target


# ---------------------------------------------------------------- 样式表


NS = {prefix: f"urn:oasis:names:tc:opendocument:xmlns:{prefix}:1.0"
      for prefix in ("office", "style", "text", "table", "drawing")}
OFFICE, STYLE, TEXT, TABLE, DRAW = ("{" + NS[key] + "}" for key in ("office", "style", "text", "table", "drawing"))


def paragraph_styles(root, section):
    return {node.get(STYLE + "name"): node
            for node in root.findall(f"office:{section}/style:style", NS)
            if node.get(STYLE + "family") == "paragraph"}


def resolve_style(name, automatic, named):
    """正文先查自动样式；parent-style-name 始终引用具名样式。"""
    node = automatic.get(name)
    if node is None:
        node = named.get(name)
    names, level, seen = [], 0, set()
    while node is not None and node not in seen:
        seen.add(node)
        label = node.get(STYLE + "display-name")
        if not label:
            label = re.sub(r"_([0-9a-fA-F]{2})_",
                           lambda m: chr(int(m[1], 16)), node.get(STYLE + "name", ""))
        names.append(label)
        level = level or int(node.get(STYLE + "default-outline-level") or 0)
        node = named.get(node.get(STYLE + "parent-style-name"))
    return names or [name], level


def paragraph_text(node):
    """读取混合内容，保留子节点后的正文以及 ODF 的显式空白。"""
    if node.tag in (OFFICE + "annotation", TEXT + "note", TEXT + "label"):
        return ""
    if node.tag == DRAW + "image":
        return "[图片]"
    if node.tag == OFFICE + "binary-data":
        return ""
    if node.tag == TEXT + "s":
        return " " * int(node.get(TEXT + "c", "1"))
    if node.tag == TEXT + "tab":
        return "\t"
    if node.tag == TEXT + "line-break":
        return "\n"
    if node.tag == TEXT + "drop-down":
        for label in node.findall("text:label", NS):
            if label.get(TEXT + "current-selected") in ("true", "1"):
                return label.get(TEXT + "value", "")
    return (node.text or "") + "".join(paragraph_text(child) + (child.tail or "")
                                       for child in node)


def body_blocks(node):
    for child in node:
        if child.tag in (TEXT + "p", TEXT + "h", TABLE + "table"):
            yield child
        elif child.tag == TEXT + "table-of-content":
            for title in child.findall("text:index-body/text:index-title", NS):
                yield from body_blocks(title)
        elif child.tag not in (TEXT + "tracked-changes", OFFICE + "annotation",
                               TEXT + "note", TEXT + "forms", OFFICE + "forms"):
            yield from body_blocks(child)


def parse_table(table):
    rows = []

    def read_rows(container):
        for row in container:
            if row.tag in (TABLE + "table-header-rows", TABLE + "table-row-group",
                           TABLE + "table-rows"):
                read_rows(row)
            if row.tag != TABLE + "table-row":
                continue
            cells = []
            for cell in row:
                if cell.tag not in (TABLE + "table-cell", TABLE + "covered-table-cell"):
                    continue
                pieces = []
                for block in body_blocks(cell):
                    if block.tag == TABLE + "table":
                        pieces.extend(" | ".join(inner) for inner in parse_table(block))
                    else:
                        pieces.append(paragraph_text(block).strip())
                cells.extend(["\n".join(pieces)] * int(cell.get(TABLE + "number-columns-repeated", "1")))
            if cells:
                rows.extend([cells] * int(row.get(TABLE + "number-rows-repeated", "1")))

    read_rows(table)
    return rows


def parse_fodt(path: Path) -> StructuredDocument:
    root = ET.parse(path).getroot()
    body = root.find("office:body/office:text", NS)
    if body is None:
        raise ValueError("FODT 缺少 office:body/office:text")
    automatic = paragraph_styles(root, "automatic-styles")
    named = paragraph_styles(root, "styles")
    cursor = _Cursor()
    blocks = []
    for node in body_blocks(body):
        if node.tag == TABLE + "table":
            rows = parse_table(node)
            if rows:
                rendered = "\n".join(" | ".join(row) for row in rows)
                blocks.append(Block("table", rendered, *cursor.add(rendered + "\n"), rows=rows))
            continue
        text = paragraph_text(node).strip()
        if not text:
            cursor.add("\n")
            continue
        names, level = resolve_style(node.get(TEXT + "style-name", ""), automatic, named)
        toc_title = "".join(text.split()) in ("目次", "目录")
        if not toc_title and any(h in name for name in names
                                 for h in ("页眉", "页脚", "Footer", "Header", "Contents", "目录")):
            continue
        heading = _heading_of(text)
        kind, style = "paragraph", names[0]
        for name in names:
            if any(h in name for h in ("图题", "表题", "图标题", "表标题", "图 题", "表 题", "Caption")):
                kind, style = "caption", name
                break
            if "标题" in name or name.lower().startswith("heading"):
                kind, style = "heading", name
                break
        if kind != "caption" and (node.tag == TEXT + "h" or level or heading or toc_title):
            kind = "heading"
        order = heading[0] if kind == "heading" and heading else ""
        if kind == "heading":
            level = int(node.get(TEXT + "outline-level") or level or (order.count(".") + 1))
        blocks.append(Block(kind, text, *cursor.add(text + "\n"), style=style,
                            order=order, level=level if kind == "heading" else 0))
    return StructuredDocument(source="docx", path=str(path), text=cursor.text, blocks=blocks)


def load_docx(source: Path, work: Path) -> StructuredDocument:
    """DOCX → FODT → StructuredDocument。"""
    fodt = docx_to_fodt(source, work)
    doc = parse_fodt(fodt)
    doc.path = str(source)
    return doc


def main():
    parser = argparse.ArgumentParser(description="FODT 解析")
    parser.add_argument("--path", required=True)
    parser.add_argument("--dump", action="store_true")
    args = parser.parse_args()

    source = Path(args.path)
    with tempfile.TemporaryDirectory() as tmp:
        doc = load_docx(source, Path(tmp))
    print(f"{len(doc.text)} 字 / {len(doc.blocks)} 块")
    from collections import Counter
    print(Counter(b.kind for b in doc.blocks))
    if args.dump:
        for block in doc.blocks[:30]:
            print(f"  [{block.char_start}:{block.char_end}] {block.kind:10} "
                  f"{block.style[:22]:22} {block.text[:50]!r}")


if __name__ == "__main__":
    main()