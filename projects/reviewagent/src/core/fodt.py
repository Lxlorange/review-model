# -*- coding: utf-8 -*-
"""FODT（ODF 扁平 XML）解析器。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from xml.etree import ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.document import Block, StructuredDocument, _Cursor, heading_order  # noqa: E402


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


def convert_docx(source: Path, out_dir: Path, extension: str) -> Path:
    soffice = find_soffice()
    if not soffice:
        raise RuntimeError("未找到 LibreOffice（可用 SOFFICE_BIN 指定）")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{source.stem}.{extension}"
    with tempfile.TemporaryDirectory(dir=out_dir) as staging, tempfile.TemporaryDirectory() as profile:
        cmd = [soffice, "--headless", "--norestore",
               f"-env:UserInstallation={Path(profile).as_uri()}",
               "--convert-to", extension, "--outdir", str(Path(staging).resolve()), str(source.resolve())]
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
        converted = Path(staging) / target.name
        if result.returncode or not converted.is_file():
            raise RuntimeError(f"{extension} 转换失败：{(result.stderr or result.stdout)[:300]}")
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
    names, level, seen = [], None, set()
    while node is not None and node not in seen:
        seen.add(node)
        label = node.get(STYLE + "display-name")
        if not label:
            label = re.sub(r"_([0-9a-fA-F]{2})_",
                           lambda m: chr(int(m[1], 16)), node.get(STYLE + "name", ""))
        names.append(label)
        if level is None:
            level = node.get(STYLE + "default-outline-level")
        node = named.get(node.get(STYLE + "parent-style-name"))
    return names or [name], int(level or 0)


class ReviewStyles:
    """解析 FODT 的显式级联。未声明、相对值和渲染器字体替换留给审查端区分。"""

    def __init__(self, root):
        self.named = {}
        self.automatic = {}
        self.defaults = {}
        self.faces = {n.get(STYLE + "name"): n.get(
            "{urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0}font-family")
            for n in root.findall("office:font-face-decls/style:font-face", NS)}
        for section, dest in (("styles", self.named), ("automatic-styles", self.automatic)):
            for node in root.findall(f"office:{section}/style:style", NS):
                dest[node.get(STYLE + "family"), node.get(STYLE + "name")] = node
        for node in root.findall("office:styles/style:default-style", NS):
            self.defaults[node.get(STYLE + "family")] = node
        self.ids = {}
        self.legend = {}

    def apply(self, props, node):
        if node is None:
            return
        for group in ("paragraph-properties", "text-properties"):
            child = node.find(STYLE + group)
            if child is None:
                continue
            for key, value in child.attrib.items():
                name = key.rsplit("}", 1)[-1]
                if name in ("font-name", "font-name-asian", "font-name-complex"):
                    value = self.faces.get(value) or value
                # 保留单位、脚本及相对值。忽略与审查无关的内部样式标识。
                if name.startswith(("font-", "text-", "margin-", "break-", "keep-", "line-",
                                    "border", "padding", "letter-", "background-")) or name in (
                        "color", "writing-mode", "vertical-align", "widows", "orphans"):
                    props[name] = value

    def reference(self, chain):
        if chain in self.ids:
            return self.ids[chain]
        props = {}
        labels = []
        self.apply(props, self.defaults.get("text"))
        self.apply(props, self.defaults.get("paragraph"))
        for family, name in chain:
            node = self.automatic.get((family, name))
            if node is None:
                node = self.named.get((family, name))
            lineage = []
            while node is not None and node not in lineage:
                lineage.append(node)
                node = self.named.get((family, node.get(STYLE + "parent-style-name")))
            for node in reversed(lineage):
                self.apply(props, node)
                labels.append(node.get(STYLE + "display-name") or node.get(STYLE + "name"))
            if name and not lineage:
                labels.append(name + "（定义未解析）")
        ref = f"S{len(self.ids) + 1}"
        self.ids[chain] = ref
        self.legend[ref] = (" → ".join(labels) or "文档默认") + " | " + " ".join(
            f"{key}={value}" for key, value in sorted(props.items()))
        return ref


def paragraph_content(node, style_names, styles):
    cursor = _Cursor()
    marks = []
    notes = []

    runs = []

    def walk(element, chain=()):
        if element.tag in (TEXT + "p", TEXT + "h"):
            chain = (("paragraph", element.get(TEXT + "style-name", "")),)
        elif element.tag in (TEXT + "span", TEXT + "a") and element.get(TEXT + "style-name"):
            chain += (("text", element.get(TEXT + "style-name")),)

        def add(value):
            if not value:
                return
            lo, hi = cursor.add(value)
            if chain:
                ref = styles.reference(chain)
                if runs and runs[-1][1:] == (lo, ref):
                    runs[-1] = (runs[-1][0], hi, ref)
                else:
                    runs.append((lo, hi, ref))

        start = cursor.pos
        tag = element.tag
        if tag in (OFFICE + "annotation", OFFICE + "binary-data", TEXT + "label"):
            return
        if tag == DRAW + "image":
            add("[图片]")
        elif tag == TEXT + "s":
            add(" " * int(element.get(TEXT + "c", "1")))
        elif tag in (TEXT + "tab", TEXT + "line-break"):
            add("\t" if tag == TEXT + "tab" else "\n")
        elif tag == TEXT + "note":
            citation = element.find("text:note-citation", NS)
            marker = "".join(citation.itertext()) if citation is not None else ""
            add(marker)
            notes.append((element, marker))
        else:
            if tag == TEXT + "drop-down":
                for label in element.findall("text:label", NS):
                    if label.get(TEXT + "current-selected") in ("true", "1"):
                        add(label.get(TEXT + "value", ""))
                        return
            add(element.text or "")
            for child in element:
                if child.tag in (TEXT + "p", TEXT + "h") and cursor.pos > start:
                    add("\n")
                walk(child, chain)
                add(child.tail or "")
        if tag == DRAW + "text-box":
            marks.append((start, cursor.pos, "位于绘图文本框内，具体对象归属需结合图题和页面"))
        if tag in (TEXT + "p", TEXT + "h"):
            names = style_names(element)
            hints = [name for name in names if any(s in name.lower()
                     for s in ("脚注", "图注", "表注", "图题", "表题", "footnote", "caption"))]
            if hints:
                marks.append((start, cursor.pos, "原件段落样式：" + " → ".join(hints)))

    walk(node)
    for note, marker in notes:
        body = note.find("text:note-body", NS)
        if body is None:
            continue
        cursor.add("\n")
        start = cursor.pos
        walk(body)
        kind = "尾注" if note.get(TEXT + "note-class") == "endnote" else "文档脚注"
        marks.append((start, cursor.pos, f"{kind}正文，原件注号「{marker}」"))
    raw = cursor.text
    text = raw.strip()
    if not text and "drawing" in object_types(node):
        return "[绘图对象]", [(0, len("[绘图对象]"), "原件含绘图，解析器生成的定位占位")]
    shift = len(raw) - len(raw.lstrip())
    return text, [(max(0, lo - shift), min(len(text), hi - shift), label)
                  for lo, hi, label in marks + runs if max(0, lo - shift) < min(len(text), hi - shift)]


DRAW_OBJECTS = {DRAW + name for name in ("frame", "g", "image", "object", "object-ole",
                                         "custom-shape", "rect", "circle", "ellipse", "line",
                                         "path", "polygon", "polyline", "connector", "text-box")}


def object_types(node):
    tags = {element.tag for element in node.iter()}
    types = set()
    if tags & DRAW_OBJECTS:
        types.add("drawing")
    if TABLE + "table" in tags:
        types.add("table")
    if TEXT + "note" in tags:
        types.add("note")
    if "{http://www.w3.org/1998/Math/MathML}math" in tags:
        types.add("formula")
    return tuple(sorted(types))


def body_blocks(node):
    for child in node:
        if child.tag in (TEXT + "p", TEXT + "h", TABLE + "table"):
            yield child
        elif child.tag in DRAW_OBJECTS and not any(
                n.tag in (TEXT + "p", TEXT + "h", TABLE + "table") for n in child.iter()):
            yield child
        elif child.tag == TEXT + "table-of-content":
            for index_body in child.findall("text:index-body", NS):
                yield from body_blocks(index_body)
        elif child.tag not in (TEXT + "tracked-changes", OFFICE + "annotation",
                               TEXT + "note", TEXT + "forms", OFFICE + "forms"):
            yield from body_blocks(child)


def parse_table(table, style_names, styles, in_list):
    rows = []
    cursor = _Cursor()
    marks = []
    paragraphs = []
    name = table.get(TABLE + "name") or "未命名表格"

    def read_rows(container):
        for row in container:
            if row.tag in (TABLE + "table-header-rows", TABLE + "table-row-group", TABLE + "table-rows"):
                read_rows(row)
            if row.tag != TABLE + "table-row":
                continue
            cells = []
            details = []
            cell_paragraphs = []
            for cell in row:
                if cell.tag not in (TABLE + "table-cell", TABLE + "covered-table-cell"):
                    continue
                content = _Cursor()
                spans = []
                parts = []
                for block in body_blocks(cell):
                    if block.tag == TABLE + "table":
                        _, value, inner, ranges = parse_table(block, style_names, styles, in_list)
                    else:
                        value, inner = paragraph_content(block, style_names, styles)
                        ranges = [(0, len(value), in_list(block))] if value else []
                        if value and ranges[0][2]:
                            names = style_names(block)
                            inner.append((0, len(value), "表内列表段，段落样式：" + " → ".join(names[:2])))
                    if content.pos:
                        content.add("\n")
                    shift, _ = content.add(value)
                    spans.extend((lo + shift, hi + shift, label) for lo, hi, label in inner)
                    parts.extend((lo + shift, hi + shift, listed) for lo, hi, listed in ranges)
                repeat = int(cell.get(TABLE + "number-columns-repeated", "1"))
                cells.extend([content.text] * repeat)
                details.extend([spans] * repeat)
                cell_paragraphs.extend([parts] * repeat)
            if not cells:
                continue
            for _ in range(int(row.get(TABLE + "number-rows-repeated", "1"))):
                if rows:
                    cursor.add("\n")
                row_start = cursor.pos
                rows.append(cells)
                for column, (value, spans, parts) in enumerate(zip(cells, details, cell_paragraphs), 1):
                    if column > 1:
                        cursor.add(" | ")
                    shift, _ = cursor.add(value)
                    marks.extend((lo + shift, hi + shift, label) for lo, hi, label in spans)
                    if value:
                        marks.append((shift, shift + len(value),
                                      f"单元格（{name}，行 {len(rows)}，列 {column}）"))
                    paragraphs.extend((lo + shift, hi + shift, listed) for lo, hi, listed in parts)
                marks.append((row_start, cursor.pos, f"位于表对象「{name}」第 {len(rows)} 行"))
    read_rows(table)
    if rows:
        lo, hi, label = marks[-1]
        marks[-1] = (lo, hi, label + "（末行）")
    return rows, cursor.text, marks, paragraphs


def parse_fodt(path: Path) -> StructuredDocument:
    root = ET.parse(path).getroot()
    body = root.find("office:body/office:text", NS)
    if body is None:
        raise ValueError("FODT 缺少 office:body/office:text")
    automatic = paragraph_styles(root, "automatic-styles")
    named = paragraph_styles(root, "styles")
    @lru_cache(maxsize=None)
    def resolved(name):
        return resolve_style(name, automatic, named)

    def style_names(node):
        return resolved(node.get(TEXT + "style-name", ""))[0]

    styles = ReviewStyles(root)
    parents = {child: parent for parent in body.iter() for child in parent}

    def in_list(node):
        ancestor = parents.get(node)
        while ancestor is not None and ancestor.tag != TABLE + "table-cell":
            if ancestor.tag == TEXT + "list-item":
                return True
            ancestor = parents.get(ancestor)
        return False

    def block_object_types(node):
        types = set(object_types(node))
        ancestor = parents.get(node)
        while ancestor is not None:
            if ancestor.tag in DRAW_OBJECTS:
                types.add("drawing")
                break
            ancestor = parents.get(ancestor)
        return tuple(sorted(types))

    cursor = _Cursor()
    blocks = []
    for node in body_blocks(body):
        if node.tag == TABLE + "table":
            rows, rendered, marks, ranges = parse_table(node, style_names, styles, in_list)
            if rows:
                blocks.append(Block("table", rendered, *cursor.add(rendered + "\n"), rows=rows,
                                    layout=marks, cell_paragraphs=ranges, object_types=block_object_types(node)))
            continue
        text, marks = paragraph_content(node, style_names, styles)
        if not text:
            cursor.add("\n")
            continue
        names, level = resolved(node.get(TEXT + "style-name", ""))
        style = names[0]
        level = int(node.get(TEXT + "outline-level") or level or (1 if node.tag == TEXT + "h" else 0))
        kind = "heading" if level else "paragraph"
        order = heading_order(text) if level else ""
        ancestor = parents.get(node)
        while ancestor is not None:
            if ancestor.tag == TEXT + "table-of-content":
                kind, level, order = "toc", 0, ""
                marks.append((0, len(text), "位于 XML 自动目录内"))
            if ancestor.tag == DRAW + "text-box":
                marks.append((0, len(text), "位于绘图文本框内"))
            ancestor = parents.get(ancestor)
        blocks.append(Block(kind, text, *cursor.add(text + "\n"), style=style,
                            numbering={"in_list": True} if in_list(node) else {}, layout=marks,
                            order=order, level=level if kind == "heading" else 0, object_types=block_object_types(node)))
    return StructuredDocument(source="docx", path=str(path), text=cursor.text, blocks=blocks,
                              style_legend=styles.legend)


def docx_to_fodt(source: Path, out_dir: Path) -> Path:
    return convert_docx(source, out_dir, "fodt")


def load_docx(source: Path, work: Path, *, trace=None) -> StructuredDocument:
    """DOCX → FODT → StructuredDocument。"""
    fodt = docx_to_fodt(source, work)
    if trace is not None:
        trace.write("docx_to_fodt", input=source, output=fodt)
    doc = parse_fodt(fodt)
    if trace is not None:
        trace.write("fodt_blocks", input=fodt, output=doc.blocks, styles=doc.style_legend)
    from core.docx_layout import attach_page_evidence
    try:
        pdf = convert_docx(source, work, "pdf")
        doc.rendered_pdf = str(pdf)
        if trace is not None:
            trace.write("docx_to_pdf", input=source, output=pdf)
        attach_page_evidence(doc, pdf)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError, ET.ParseError) as exc:
        doc.notes.append(f"PDF 版面证据不可用：{exc}")
    unknown = sum(b.numbering.get("in_list", False) and not (b.order or b.display_label)
                  for b in doc.headings())
    if unknown:
        doc.notes.append(f"有 {unknown} 个列表标题的显示编号未能确认")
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
