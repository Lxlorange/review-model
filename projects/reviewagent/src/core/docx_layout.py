"""将 FODT 区间与 PDF 文字、位图及其空间位置对齐。"""

from __future__ import annotations

import re
import shutil
import subprocess
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET


@dataclass(frozen=True)
class Line:
    page: int
    box: tuple[float, float, float, float]
    text: str


LABEL = re.compile(
    r"^(附录\s*[A-Z]|[A-Z]\.\d+(?:\.\d+)*|\d+(?:[.．]\d+)*|[a-zA-Z]|[一二三四五六七八九十]+)"
    r"([)）、.]|\s+|(?=[\u3400-\u9fff]))\s*(.+)$"
)


def compact(text):
    return "".join(text.split())


def union_box(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def visual_lines(fragments):
    """同一基线上的编号和标题有时由 PDF 提取器分成两行。"""
    result = sorted(fragments, key=lambda l: ((l.box[1] + l.box[3]) / 2, l.box[0]))
    # 合并基线接近的相邻片段；较宽栏间距留作独立行。
    bands = []
    for line in result:
        middle = (line.box[1] + line.box[3]) / 2
        if not bands or abs(middle - bands[-1][0]) > 2.5:
            bands.append((middle, []))
        bands[-1][1].append(line)
    for _, band in bands:
        current = None
        ordered = sorted(band, key=lambda l: l.box[0])
        for part in ordered:
            if current and -1 <= part.box[0] - current.box[2] <= 3 * (part.box[3] - part.box[1]):
                current = Line(part.page, union_box(current.box, part.box), current.text + " " + part.text)
            else:
                if current:
                    yield current
                current = part
        if current:
            yield current


def read_pages(pdf):
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError:
            pymupdf = None
    lines, pictures, fonts = [], defaultdict(list), defaultdict(list)
    sizes = {}
    if pymupdf is not None:
        with pymupdf.open(str(pdf)) as document:
            for page_no, page in enumerate(document, 1):
                sizes[page_no] = (round(page.cropbox.width, 1), round(page.cropbox.height, 1))
                words = defaultdict(list)
                for x0, y0, x1, y1, word, block, line, _ in page.get_text("words"):
                    words[block, line].append(((x0, y0, x1, y1), word))
                fragments = []
                for group in words.values():
                    box = group[0][0]
                    for bounds, _ in group[1:]:
                        box = union_box(box, bounds)
                    fragments.append(Line(page_no, box, " ".join(word for _, word in group)))
                lines.extend(visual_lines(fragments))
                # 原生文字层中的字体名和磅值能补充 FODT 声明，字体子集名称按 PDF 原样保留。
                flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
                for block in page.get_text("dict", flags=flags)["blocks"]:
                    for line in block.get("lines", []):
                        for span in line["spans"]:
                            fonts[page_no].append((span["bbox"], span["text"], span["font"], span["size"]))
                if hasattr(page, "get_image_info"):
                    pictures[page_no] = [tuple(info["bbox"]) for info in page.get_image_info()]
        return lines, pictures, fonts, sizes

    binary = shutil.which("pdftotext")
    if not binary:
        raise RuntimeError("缺少 PyMuPDF 或 pdftotext，无法读取 PDF 文字位置")
    output = subprocess.run([binary, "-bbox-layout", "-enc", "UTF-8", str(pdf), "-"],
                            capture_output=True, check=True, timeout=180)
    root = ET.fromstring(output.stdout)
    for page_no, page in enumerate(root.findall(".//{*}page"), 1):
        fragments = []
        sizes[page_no] = tuple(round(float(page.attrib[k]), 1) for k in ("width", "height"))
        for node in page.findall(".//{*}line"):
            text = " ".join((w.text or "") for w in node.findall("{*}word"))
            bounds = tuple(float(node.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax"))
            fragments.append(Line(page_no, bounds, text))
        lines.extend(visual_lines(fragments))
    return lines, pictures, fonts, sizes


@dataclass(frozen=True)
class Hit:
    first: int
    last: int
    label: str
    box: tuple[float, float, float, float]


def match_candidates(lines, keys):
    # 仅展开仍可能匹配完整块的前缀；不使用短子串或模糊文本确定位置。
    starts = defaultdict(set)
    for key in keys:
        starts[key[:8]].add(key)
    hits = defaultdict(list)
    for i, line in enumerate(lines):
        first = line.text.strip()
        options = [("", first)]
        match = LABEL.match(first)
        if match:
            label = match[1] + match[2].strip()
            options.append((label, match[3]))
        for label, raw in options:
            value = compact(raw)
            if not value:
                continue
            box = line.box
            for j in range(i, len(lines)):
                part = lines[j]
                if j > i:
                    previous = lines[j - 1]
                    if (part.page != line.page or part.box[1] < previous.box[1] + 1
                            or part.box[1] - previous.box[3] > 1.5 * (previous.box[3] - previous.box[1])):
                        break
                    value += compact(part.text)
                    box = union_box(box, part.box)
                if value in keys:
                    hits[value].append(Hit(i, j, label, box))
                if len(value) >= 8 and not any(k.startswith(value) and len(k) > len(value)
                                              for k in starts.get(value[:8], ())):
                    break
    return hits


def attach_rendered_fonts(doc, matches, lines, fonts):
    ids = {}
    for block, lo, hi, hit in matches:
        pieces = []
        candidates = fonts[lines[hit.first].page]
        for line in lines[hit.first:hit.last + 1]:
            x0, y0, x1, y1 = line.box
            spans = []
            for box, text, font, size in candidates:
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    spans.append((box[0], compact(text), font, size))
            pieces.extend(sorted(spans, key=lambda span: span[0]))
        original = block.text[lo:hi]
        positions = [lo + i for i, char in enumerate(original) if not char.isspace()]
        label = compact(hit.label)
        # 必须包含同一显示编号且整段逐字对齐；字体不从邻行或近似命中借用。
        if "".join(piece[1] for piece in pieces) != label + compact(original):
            continue
        offset = -len(label)
        runs = []
        for _, value, font, size in pieces:
            start = max(0, offset)
            offset += len(value)
            if offset <= start:
                continue
            key = (font, round(size, 2))
            if key not in ids:
                ref = ids[key] = f"R{len(ids) + 1}"
                doc.style_legend[ref] = f"PDF 字体资源={font} 字号={size:.2f}pt"
            left, right = positions[start], positions[offset - 1] + 1
            if runs and runs[-1][2] == ids[key] and runs[-1][1] == left:
                runs[-1] = (runs[-1][0], right, ids[key])
            else:
                runs.append((left, right, ids[key]))
        block.layout.extend(runs)


def spatial_neighbors(node, others):
    """每个轴向选择投影重叠且间距最小的区域；相交单独记录，不推断语义归属。"""
    x0, y0, x1, y1 = node["box"]
    ranks = {}
    for ref, other in others:
        if other is node:
            continue
        a, b, c, d = other["box"]
        dx = min(x1, c) - max(x0, a)
        dy = min(y1, d) - max(y0, b)
        if dx > 0 and dy > 0:
            direction, rank = "相交", (-dx * dy, abs(x0-a) + abs(y0-b))
        elif dx > 0:
            direction = "上邻" if d <= y0 else "下邻"
            rank = (max(y0-d, b-y1), -dx)
        elif dy > 0:
            direction = "左邻" if c <= x0 else "右邻"
            rank = (max(x0-c, a-x1), -dy)
        else:
            continue
        if direction not in ranks or rank < ranks[direction][0]:
            ranks[direction] = rank, ref
    return {key: pair[1] for key, pair in ranks.items()}


def build_page_graph(doc, lines, pictures, matches, probes):
    # 匹配段落作为区域；周围尚未匹配的 PDF 文字行和位图仍可提供页面上下文。
    pages = defaultdict(list)
    occupied = set()
    locations = {}

    def add(page, kind, box, text):
        ref = f"P{page}N{len(pages[page]) + 1}"
        node = {"kind": kind, "box": tuple(round(v, 1) for v in box), "text": text,
                "page": page, "edges": {}}
        doc.page_nodes[ref] = node
        pages[page].append((ref, node))
        return ref

    for block, lo, hi, hit in matches:
        page = lines[hit.first].page
        kind = {"table": "XML单元格文字", "caption": "题注候选（段落样式）",
                "heading": "标题候选（段落解析）"}.get(block.kind, block.kind)
        ref = add(page, kind, hit.box, block.text[lo:hi])
        block.layout.append((lo, hi, ref))
        locations[id(block), lo, hi] = ref
        occupied.update(range(hit.first, hit.last + 1))
    for i, line in enumerate(lines):
        if i not in occupied:
            add(line.page, "PDF文字行", line.box, line.text)
    for page, boxes in pictures.items():
        for box in boxes:
            add(page, "PDF位图", box, "")
    for nodes in pages.values():
        for _, node in nodes:
            node["edges"] = spatial_neighbors(node, nodes)
    previous = None
    for block, lo, hi, _, _ in probes:
        current = locations.get((id(block), lo, hi))
        if current and previous:
            doc.page_nodes[previous]["edges"]["文序后项"] = current
            doc.page_nodes[current]["edges"]["文序前项"] = previous
        previous = current


def attach_page_evidence(doc, pdf: Path):
    lines, pictures, fonts, doc.page_sizes = read_pages(pdf)
    if not lines:
        raise ValueError("PDF 没有可读取的文字行")
    # 表中每个段落独立定位，包括表末跨列单元格内的编号脚注。
    probes = []
    for block in doc.blocks:
        if block.kind == "table":
            for lo, hi, listed in block.cell_paragraphs:
                probes.append((block, lo, hi, compact(block.text[lo:hi]), listed))
        else:
            probes.append((block, 0, len(block.text), compact(block.text),
                           block.kind == "heading" or block.numbering.get("in_list")))
    keys = [key for _, _, _, key, _ in probes]
    hits = match_candidates(lines, set(keys))
    choices = []
    occurrences = defaultdict(list)
    for i, (_, _, _, key, listed) in enumerate(probes):
        occurrences[key].append(i)
        choices.append([h for h in hits[key] if not h.label or listed])
    anchors = [i for i, key in enumerate(keys)
               if len(key) >= 4 and len(occurrences[key]) == 1 and len(choices[i]) == 1]
    matches = []
    for i, (block, lo, hi, _, _) in enumerate(probes):
        candidates = choices[i]
        place = bisect_left(anchors, i)
        lower = choices[anchors[place - 1]][0].last if place else -1
        after = place + 1 if place < len(anchors) and anchors[place] == i else place
        upper = choices[anchors[after]][0].first if after < len(anchors) else len(lines)
        eligible = [h for h in candidates if lower < h.first and h.last < upper]
        if len(eligible) != 1:
            continue
        # 一个 PDF 位置不能解释同一锚点区间内多个同名段落。
        left = anchors[place - 1] if place else -1
        right = anchors[after] if after < len(anchors) else len(probes)
        if any(left < other < right and other != i for other in occurrences[keys[i]]):
            continue
        hit = eligible[0]
        matches.append((block, lo, hi, hit))
    # 相交的文本候选不能同时认领同一条 PDF 文字行。
    counts = Counter(i for *_, hit in matches for i in range(hit.first, hit.last + 1))
    matches = [m for m in matches if all(counts[i] == 1 for i in range(m[3].first, m[3].last + 1))]
    build_page_graph(doc, lines, pictures, matches, probes)
    attach_rendered_fonts(doc, matches, lines, fonts)
    if len(matches) < len(probes):
        doc.notes.append(f"页面定位仅确认 {len(matches)}/{len(probes)} 个文字区域；未匹配处版面未知")
    for block, lo, hi, hit in matches:
        page = lines[hit.first].page
        block.page_regions.append((lo, hi, page, hit.box))
        if hit.label and block.kind == "heading":
            block.display_label = hit.label
            block.order = hit.label
        where = f"文字对齐至 PDF 第 {page} 页"
        if hit.label:
            where += f"，PDF 匹配行前缀「{hit.label}」"
        if any(x0 <= hit.box[0] and hit.box[2] <= x1 and y0 <= hit.box[1] and hit.box[3] <= y1
               for x0, y0, x1, y1 in pictures[page]):
            where += "，文字框落在 PDF 图像矩形内"
        if block.kind in ("heading", "caption") or hit.label or "，" in where:
            block.layout.append((lo, hi, where))
