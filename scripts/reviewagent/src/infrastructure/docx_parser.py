"""
docx/doc 文件解析基础设施
------------------------

职责：
- 纯解析功能，不涉及 agent 逻辑
- 提供统一的接口：read_document(path)

可被 AI 直接调用，或被其他工具模块引用。
"""

import logging
import os
import re
import copy
import zipfile
import subprocess
from pathlib import Path
from collections import defaultdict
from lxml import etree


logger = logging.getLogger(__name__)

try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

NS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
    'v': 'urn:schemas-microsoft-com:vml',
    'wp': 'http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'pic': 'http://schemas.openxmlformats.org/drawingml/2006/picture',
}


def extract_form_field(ffdata_element):
    """提取旧版 Word 表单域的值（下拉框、文本框）"""
    if ffdata_element is None:
        return None
    
    name_elem = ffdata_element.find('.//w:name', namespaces=NS)
    field_name = name_elem.get('{%s}val' % NS['w']) if name_elem is not None else None
    
    ddlist = ffdata_element.find('.//w:ddList', namespaces=NS)
    if ddlist is not None:
        result = ddlist.find('.//w:result', namespaces=NS)
        selected_idx = None
        if result is not None:
            idx_val = result.get('{%s}val' % NS['w'])
            if idx_val and idx_val.isdigit():
                selected_idx = int(idx_val)
        
        list_items = ddlist.xpath('.//w:listEntry', namespaces=NS)
        if selected_idx is not None and 0 <= selected_idx < len(list_items):
            selected_item = list_items[selected_idx]
            item_value = selected_item.get('{%s}val' % NS['w'])
            if item_value:
                return item_value
    
    text_input = ffdata_element.find('.//w:textInput', namespaces=NS)
    if text_input is not None:
        default_elem = text_input.find('.//w:default', namespaces=NS)
        if default_elem is not None:
            default_value = default_elem.get('{%s}val' % NS['w'])
            if default_value:
                return default_value
    
    return field_name if field_name else None


def extract_text_from_element(element):
    """从 XML 元素提取文本内容（递归）"""
    texts = []
    
    for child in element.iter():
        tag_ns = etree.QName(child.tag)
        
        if tag_ns.localname == 't':
            if child.text:
                texts.append(child.text)
        
        elif tag_ns.localname == 'instrText':
            pass
        
        elif tag_ns.localname == 'sym':
            pass
        
        elif tag_ns.localname == 'tab':
            texts.append('    ')
    
    return ''.join(texts)


def extract_media_info(zip_file):
    """从 docx 提取媒体文件信息"""
    media_info = {}
    
    try:
        rels_xml = zip_file.read('word/_rels/document.xml.rels')
        rels_root = etree.fromstring(rels_xml)
        
        for rel in rels_root.xpath('//*[local-name()="Relationship"]'):
            rid = rel.get('Id')
            target = rel.get('Target')
            if target and target.startswith('media/'):
                media_info[rid] = target
    except Exception as e:
        logger.warning("提取媒体信息失败: %s", e)
    
    return media_info


def extract_images_from_element(element, media_info):
    """从元素中提取图片引用"""
    images = []
    for child in element.iter():
        tag_ns = etree.QName(child.tag)
        if tag_ns.localname == 'blip':
            embed = child.get('{%s}embed' % NS['r'])
            if embed and embed in media_info:
                images.append('[图片: ' + media_info[embed] + ']')
        elif tag_ns.localname == 'imagedata':
            rid = child.get('{%s}id' % NS['r'])
            if rid and rid in media_info:
                images.append('[图片: ' + media_info[rid] + ']')
    return images


def get_numbering_definitions(zip_file):
    """
    解析 numbering.xml 获取自动编号定义
    
    返回:
    - numbering: numId -> {ilvl: lvl_def} （应用 lvlOverride 后）
    - abstract_num: abstractNumId -> {ilvl: lvl_def}
    - pstyle_to_num_info: style_id -> (abstractNumId, ilvl) 从 abstractNum 中的 pStyle 链接
    - num_to_abs: numId -> abstractNumId
    - abs_to_nums: abstractNumId -> [numId, ...]
    """
    numbering = {}
    abstract_num = {}
    pstyle_to_num_info = {}
    num_to_abs = {}
    abs_to_nums = defaultdict(list)
    
    try:
        xml_content = zip_file.read('word/numbering.xml')
        root = etree.fromstring(xml_content)
        
        for abs_num in root.xpath('//w:abstractNum', namespaces=NS):
            abs_id = abs_num.get('{%s}abstractNumId' % NS['w'])
            levels = {}
            for lvl in abs_num.xpath('.//w:lvl', namespaces=NS):
                lvl_idx = lvl.get('{%s}ilvl' % NS['w'])
                fmt = lvl.find('w:numFmt', namespaces=NS)
                fmt_val = fmt.get('{%s}val' % NS['w']) if fmt is not None else 'decimal'
                text = lvl.find('w:lvlText', namespaces=NS)
                text_val = text.get('{%s}val' % NS['w']) if text is not None else '%1.'
                start = lvl.find('w:start', namespaces=NS)
                start_val = int(start.get('{%s}val' % NS['w'])) if start is not None else 1
                
                lvl_def = {
                    'fmt': fmt_val,
                    'text': text_val,
                    'start': start_val,
                    'abs_id': abs_id,
                    'ilvl': lvl_idx,
                }
                levels[lvl_idx] = lvl_def
                
                pStyle = lvl.find('w:pStyle', namespaces=NS)
                if pStyle is not None:
                    style_id = pStyle.get('{%s}val' % NS['w'])
                    pstyle_to_num_info[style_id] = (abs_id, lvl_idx)
            
            abstract_num[abs_id] = levels
        
        for num in root.xpath('//w:num', namespaces=NS):
            num_id = num.get('{%s}numId' % NS['w'])
            abs_ref = num.find('w:abstractNumId', namespaces=NS)
            if abs_ref is not None:
                abs_id = abs_ref.get('{%s}val' % NS['w'])
                if abs_id in abstract_num:
                    numbering[num_id] = copy.deepcopy(abstract_num[abs_id])
                    num_to_abs[num_id] = abs_id
                    abs_to_nums[abs_id].append(num_id)
                    
                    for lvl_override in num.xpath('.//w:lvlOverride', namespaces=NS):
                        override_ilvl = lvl_override.get('{%s}ilvl' % NS['w'])
                        if override_ilvl is None:
                            continue
                        
                        start_override = lvl_override.find('w:startOverride', namespaces=NS)
                        if start_override is not None:
                            new_start = int(start_override.get('{%s}val' % NS['w']))
                            if override_ilvl in numbering[num_id]:
                                numbering[num_id][override_ilvl]['start'] = new_start
                        
                        lvl_override_def = lvl_override.find('w:lvl', namespaces=NS)
                        if lvl_override_def is not None:
                            fmt = lvl_override_def.find('w:numFmt', namespaces=NS)
                            fmt_val = fmt.get('{%s}val' % NS['w']) if fmt is not None else 'decimal'
                            text = lvl_override_def.find('w:lvlText', namespaces=NS)
                            text_val = text.get('{%s}val' % NS['w']) if text is not None else '%1.'
                            start = lvl_override_def.find('w:start', namespaces=NS)
                            start_val = int(start.get('{%s}val' % NS['w'])) if start is not None else 1
                            
                            numbering[num_id][override_ilvl] = {
                                'fmt': fmt_val,
                                'text': text_val,
                                'start': start_val,
                                'abs_id': abs_id,
                                'ilvl': override_ilvl,
                            }
    except KeyError as e:
        logger.debug("读取编号定义 KeyError: %s", e)
    except Exception as e:
        logger.warning("解析编号定义失败: %s", e)
    
    return numbering, abstract_num, pstyle_to_num_info, num_to_abs, abs_to_nums


def get_style_numbering(zip_file):
    """从 styles.xml 读取样式的编号继承"""
    style_num = {}
    try:
        styles_xml = zip_file.read('word/styles.xml')
        root = etree.fromstring(styles_xml)
        for style in root.xpath('//w:style', namespaces=NS):
            style_id = style.get('{%s}styleId' % NS['w'])
            if style_id:
                p_pr = style.find('.//w:pPr', namespaces=NS)
                if p_pr is not None:
                    num_pr = p_pr.find('.//w:numPr', namespaces=NS)
                    if num_pr is not None:
                        num_id_elem = num_pr.find('w:numId', namespaces=NS)
                        ilvl_elem = num_pr.find('w:ilvl', namespaces=NS)
                        if num_id_elem is not None:
                            num_id = num_id_elem.get('{%s}val' % NS['w'])
                            ilvl = ilvl_elem.get('{%s}val' % NS['w']) if ilvl_elem is not None else '0'
                            style_num[style_id] = {'num_id': num_id, 'ilvl': ilvl}
    except KeyError as e:
        logger.debug("读取样式编号 KeyError: %s", e)
    except Exception as e:
        logger.warning("解析样式编号失败: %s", e)
    return style_num


def format_counter_value(counter, fmt):
    """将计数器值格式化为指定格式"""
    if fmt == 'bullet':
        return '•'
    num_str = str(counter)
    
    if fmt == 'roman' or fmt == 'lowerRoman':
        roman_map = [(1000, 'm'), (900, 'cm'), (500, 'd'), (400, 'cd'),
                     (100, 'c'), (90, 'xc'), (50, 'l'), (40, 'xl'),
                     (10, 'x'), (9, 'ix'), (5, 'v'), (4, 'iv'), (1, 'i')]
        n = counter
        result = []
        for value, letter in roman_map:
            while n >= value:
                result.append(letter)
                n -= value
        num_str = ''.join(result)
    elif fmt == 'upperRoman':
        roman_map = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'),
                     (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),
                     (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]
        n = counter
        result = []
        for value, letter in roman_map:
            while n >= value:
                result.append(letter)
                n -= value
        num_str = ''.join(result)
    elif fmt == 'lowerLetter':
        num_str = chr(ord('a') + counter - 1) if counter <= 26 else str(counter)
    elif fmt == 'upperLetter':
        num_str = chr(ord('A') + counter - 1) if counter <= 26 else str(counter)
    
    return num_str


def format_number(lvl_def, all_counters, current_ilvl, lvl_defs):
    """格式化编号：支持多级编号（如 1.1, 1.1.1）"""
    text_template = lvl_def['text']
    result = text_template
    
    for level_idx in range(9):
        placeholder = f'%{level_idx + 1}'
        counter_ilvl = str(level_idx)
        
        if counter_ilvl in all_counters and all_counters[counter_ilvl] > 0:
            counter_value = all_counters[counter_ilvl]
        elif counter_ilvl in lvl_defs:
            counter_value = lvl_defs[counter_ilvl].get('start', 1)
        else:
            counter_value = 1
        
        fmt = 'decimal'
        if str(level_idx) in lvl_def.get('all_levels', {}):
            fmt = lvl_def['all_levels'][str(level_idx)].get('fmt', 'decimal')
        
        formatted = format_counter_value(counter_value, fmt)
        result = result.replace(placeholder, formatted)
    
    return result


def get_all_levels(numbering_entry, ilvl):
    """获取所有级别的编号定义"""
    levels = {}
    for i in range(9):
        lvl_key = str(i)
        if lvl_key in numbering_entry:
            levels[lvl_key] = numbering_entry[lvl_key]
    return levels


def increment_counter(counters, ilvl, lvl_defs):
    """递增计数器，同时重置子级计数器"""
    ilvl_int = int(ilvl)
    
    for i in range(ilvl_int + 1, 9):
        if str(i) in counters:
            counters[str(i)] = 0
    
    counters[ilvl] += 1
    
    if 'start' in lvl_defs.get(ilvl, {}):
        if counters[ilvl] == 1:
            counters[ilvl] = lvl_defs[ilvl].get('start', 1)
    
    return counters[ilvl]


def extract_table(table_element):
    """提取表格内容"""
    rows = []
    for tr in table_element.xpath('.//w:tr', namespaces=NS):
        row = []
        for tc in tr.xpath('.//w:tc', namespaces=NS):
            cell_texts = []
            for p in tc.xpath('.//w:p', namespaces=NS):
                t = extract_text_from_element(p)
                if t.strip():
                    cell_texts.append(t.strip())
            row.append(" ".join(cell_texts))
        if any(cell.strip() for cell in row):
            rows.append(row)
    return rows


def format_table_as_markdown(rows):
    """将表格转换为 Markdown 格式"""
    if not rows:
        return ""
    lines = []
    lines.append("| " + " | ".join(cell if cell else " " for cell in rows[0]) + " |")
    lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
    for row in rows[1:]:
        while len(row) < len(rows[0]):
            row.append("")
        lines.append("| " + " | ".join(cell if cell else " " for cell in row) + " |")
    return "\n".join(lines)


def find_best_num_id_for_ilvl(abs_id, target_ilvl, numbering, abs_to_nums, num_to_abs):
    """
    为指定的 abstractNumId 和 ilvl 查找最佳的 numId
    
    优先级：
    1. 查找该组中 ilvl=target_ilvl 且 start=1 的 numId
    2. 如果找不到，返回 None（调用者使用活动 numId）
    """
    if abs_id not in abs_to_nums:
        return None
    
    target_ilvl_str = str(target_ilvl)
    
    # 首先尝试查找 start=1 的 numId
    for num_id in abs_to_nums[abs_id]:
        if num_id in numbering:
            lvl_defs = numbering[num_id]
            if target_ilvl_str in lvl_defs:
                if lvl_defs[target_ilvl_str].get('start') == 1:
                    return num_id
    
    # 然后尝试查找存在该 ilvl 定义的 numId（无论 start 值）
    for num_id in abs_to_nums[abs_id]:
        if num_id in numbering:
            if target_ilvl_str in numbering[num_id]:
                return num_id
    
    return None


def read_docx(path: str) -> str:
    """
    解析 .docx 文件，返回带结构的文本内容
    
    支持：
    - 多级编号（1.1, 1.1.1）
    - 样式继承的编号（包括 pStyle 链接的编号）
    - 活动 numId 跟踪（模拟 Word 的智能编号继承）
    - 旧版表单域（下拉框、文本框）
    - 表格（转换为 Markdown）
    - 图片（标记为 [图片: media/xxx.png]）
    - 公式（标记为 [公式: ...]）
    """
    p = Path(path)
    if not p.exists():
        return f"Error: File not found: {path}"
    if p.suffix.lower() == ".doc":
        return read_doc(path)
    if p.suffix.lower() != ".docx":
        return "Error: Not a .docx or .doc file"
    
    try:
        zip_file = zipfile.ZipFile(str(p), 'r')
        
        numbering, abstract_num, pstyle_to_num_info, num_to_abs, abs_to_nums = get_numbering_definitions(zip_file)
        style_numbering = get_style_numbering(zip_file)
        media_info = extract_media_info(zip_file)
        
        counters = defaultdict(lambda: defaultdict(int))
        
        active_num_for_abs = {}
        
        xml_content = zip_file.read('word/document.xml')
        root = etree.fromstring(xml_content)
        
        lines = []
        
        for body in root.xpath('//w:body', namespaces=NS):
            for child in body.iterchildren():
                tag = etree.QName(child.tag).localname
                
                if tag == 'p':
                    p_pr = child.find('w:pPr', namespaces=NS)
                    style = None
                    is_heading = False
                    heading_level = 1
                    num_id = None
                    ilvl = None
                    
                    if p_pr is not None:
                        p_style = p_pr.find('w:pStyle', namespaces=NS)
                        if p_style is not None:
                            style = p_style.get('{%s}val' % NS['w'])
                            if style and style.startswith('Heading'):
                                is_heading = True
                                level_part = style.replace('Heading', '')
                                if level_part.isdigit():
                                    heading_level = int(level_part)
                        
                        num_pr = p_pr.find('w:numPr', namespaces=NS)
                        
                        has_explicit_numPr = False
                        explicit_num_id = None
                        explicit_ilvl = None
                        
                        if num_pr is not None:
                            num_id_elem = num_pr.find('w:numId', namespaces=NS)
                            ilvl_elem = num_pr.find('w:ilvl', namespaces=NS)
                            
                            if num_id_elem is not None:
                                temp_num_id = num_id_elem.get('{%s}val' % NS['w'])
                                if temp_num_id in numbering:
                                    has_explicit_numPr = True
                                    explicit_num_id = temp_num_id
                                    explicit_ilvl = ilvl_elem.get('{%s}val' % NS['w']) if ilvl_elem is not None else '0'
                        
                        has_pstyle_link = False
                        pstyle_abs_id = None
                        pstyle_ilvl = None
                        
                        if style is not None and style in pstyle_to_num_info:
                            has_pstyle_link = True
                            pstyle_abs_id, pstyle_ilvl = pstyle_to_num_info[style]
                        
                        if has_pstyle_link:
                            ilvl = pstyle_ilvl
                            
                            if pstyle_ilvl == '0':
                                if has_explicit_numPr:
                                    num_id = explicit_num_id
                                    active_num_for_abs[pstyle_abs_id] = explicit_num_id
                                elif pstyle_abs_id in active_num_for_abs:
                                    num_id = active_num_for_abs[pstyle_abs_id]
                                elif pstyle_abs_id in abs_to_nums and len(abs_to_nums[pstyle_abs_id]) > 0:
                                    for nid in abs_to_nums[pstyle_abs_id]:
                                        if '0' in numbering.get(nid, {}):
                                            num_id = nid
                                            active_num_for_abs[pstyle_abs_id] = nid
                                            break
                            else:
                                best_num_id = find_best_num_id_for_ilvl(
                                    pstyle_abs_id, int(pstyle_ilvl),
                                    numbering, abs_to_nums, num_to_abs
                                )
                                
                                if best_num_id is not None:
                                    num_id = best_num_id
                                elif pstyle_abs_id in active_num_for_abs:
                                    num_id = active_num_for_abs[pstyle_abs_id]
                                elif has_explicit_numPr:
                                    num_id = explicit_num_id
                                    ilvl = explicit_ilvl
                                elif pstyle_abs_id in abs_to_nums and len(abs_to_nums[pstyle_abs_id]) > 0:
                                    num_id = abs_to_nums[pstyle_abs_id][0]
                        elif has_explicit_numPr:
                            num_id = explicit_num_id
                            ilvl = explicit_ilvl
                            
                            if num_id in num_to_abs:
                                abs_id = num_to_abs[num_id]
                                active_num_for_abs[abs_id] = num_id
                        else:
                            if style is not None and style in style_numbering:
                                style_num = style_numbering[style]
                                temp_num_id = style_num['num_id']
                                if temp_num_id in numbering:
                                    num_id = temp_num_id
                                    ilvl = style_num['ilvl']
                                    
                                    if num_id in num_to_abs:
                                        abs_id = num_to_abs[num_id]
                                        active_num_for_abs[abs_id] = num_id
                    
                    text = extract_text_from_element(child)
                    images = extract_images_from_element(child, media_info)
                    
                    if not text.strip() and not images:
                        continue
                    
                    prefix = ""
                    lvl_defs = None
                    
                    if num_id is not None and ilvl is not None:
                        if num_id in numbering:
                            lvl_defs = numbering[num_id]
                    
                    if lvl_defs is not None and ilvl in lvl_defs:
                        all_levels = get_all_levels(lvl_defs, ilvl)
                        current_lvl_def = lvl_defs[ilvl].copy()
                        current_lvl_def['all_levels'] = all_levels
                        
                        increment_counter(counters[num_id], ilvl, lvl_defs)
                        prefix = format_number(current_lvl_def, counters[num_id], ilvl, lvl_defs)
                        
                        if not prefix.endswith(' '):
                            prefix = prefix + ' '
                    
                    parts = []
                    if prefix:
                        parts.append(prefix)
                    if text.strip():
                        parts.append(text)
                    if images:
                        parts.extend(images)
                    
                    full_text = ''.join(parts)
                    
                    if is_heading:
                        md_prefix = "#" * heading_level
                        lines.append(f"{md_prefix} {full_text}")
                    else:
                        lines.append(full_text)
                
                elif tag == 'tbl':
                    table_rows = extract_table(child)
                    if table_rows:
                        table_md = format_table_as_markdown(table_rows)
                        lines.append("")
                        lines.append(table_md)
                        lines.append("")
        
        zip_file.close()
        content = "\n".join(lines)
        return content[:100000] if content else "(empty document)"
    except Exception as e:
        return f"Error reading docx: {e}"


def read_doc(path: str) -> str:
    """
    解析旧版 .doc 文件（使用 macOS textutil）
    
    注意：只能提取纯文本，无法提取编号、表格等结构信息。
    """
    p = Path(path)
    if not p.exists():
        return f"Error: File not found: {path}"
    if p.suffix.lower() != ".doc":
        return "Error: Not a .doc file"
    
    import tempfile
    tmp_dir = tempfile.mkdtemp()
    txt_path = Path(tmp_dir) / f"{p.stem}_textutil.txt"
    try:
        r = subprocess.run(
            ["textutil", "-convert", "txt", "-output", str(txt_path), str(p)],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0:
            return f"Error converting .doc: {r.stderr}"
        
        content = txt_path.read_text(encoding="utf-8")
        content = re.sub(r"FORMTEXT\s*", "", content)
        content = re.sub(r"HYPERLINK[^\n]*", "", content)
        content = re.sub(r"PAGEREF[^\n]*", "", content)
        content = re.sub(r"TOC[^\n]*", "", content)
        content = re.sub(r"\\\\\* MERGEFORMAT", "", content)
        content = re.sub(r"[ \t]+", " ", content)
        
        return content[:100000] if content.strip() else "(empty after conversion)"
    except subprocess.TimeoutExpired:
        return "Error: textutil timed out"
    except Exception as e:
        return f"Error reading .doc: {e}"
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def read_pdf(path: str, page_start: int = 1, page_end: int = 10) -> str:
    """
    从 PDF 文件提取文本
    
    参数：
    - page_start: 起始页码（1-based）
    - page_end: 结束页码
    """
    if not PDF_AVAILABLE:
        return "Error: pdfplumber not installed"
    
    p = Path(path)
    if not p.exists():
        return f"Error: File not found: {path}"
    
    try:
        lines = []
        with pdfplumber.open(str(p)) as pdf:
            total = len(pdf.pages)
            end = min(page_end or total, total)
            start = max(page_start, 1)
            
            if start > end or start > total:
                return "Error: Invalid page range"
            
            for i in range(start - 1, min(end, start + 49)):
                page = pdf.pages[i]
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    lines.append(f"--- Page {i + 1} ---")
                    lines.append(text)
        
        result = "\n".join(lines)
        return result[:100000] if result else "(empty page)"
    except Exception as e:
        return f"Error reading PDF: {e}"


def read_file(path: str) -> str:
    """
    读取任意文本文件（.md, .txt, .py 等）
    
    用于读取参考文档、skill 文件、源代码等。
    """
    p = Path(path)
    if not p.exists():
        return f"Error: File not found: {path}"
    try:
        content = p.read_text(encoding="utf-8")
        return content[:100000] if content else "(empty file)"
    except Exception as e:
        return f"Error reading file: {e}"


def read_document(path: str) -> str:
    """
    统一入口：根据文件类型选择解析器
    
    支持：
    - .docx: 完整解析（编号、表格、图片、公式、表单域）
    - .doc: 纯文本提取
    - .pdf: 文本提取
    - 其他: 纯文本读取
    """
    p = Path(path)
    if not p.exists():
        return f"Error: File not found: {path}"
    
    ext = p.suffix.lower()
    
    if ext == ".docx":
        return read_docx(path)
    elif ext == ".doc":
        return read_doc(path)
    elif ext == ".pdf":
        return read_pdf(path)
    else:
        return read_file(path)
