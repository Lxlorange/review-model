from __future__ import annotations

"""
定位智能体模块

职责：给定审查发现（含自然语言形式的 original_text），在 Word 源文档中找到精确位置，
返回逐字原文（exact_text）和字符偏移量（char_start/char_end），使客户端能通过
WPS 文档中台 API 精准定位到 Word 段落。

设计（Harness）：
- 代码提供定位能力（直接匹配 + LLM 语义匹配）
- 作为 _review_findings() Stage 4 被调用，不侵入已有字段
- 和 reviewer.py 平级，使用同一 LightAIClient

三级降级策略：
  Tier 1 - exact_text_plain（纯文本）→ 客户端 indexOf + Range
  Tier 2 - exact_text（含编号）→ 客户端 Find.Execute
  Tier 3 - char_start/char_end → 客户端 Range 偏移

两阶段匹配：
  Phase 1 - 直接匹配（归一化后 substring 扫段落）
  Phase 2 - LLM 语义定位（大模型理解语义后返回段落索引）
"""

import json
import os
import re
import zipfile
from pathlib import Path
from lxml import etree

from core.ai_client import LightAIClient

NS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
}

_LOCATOR_PROMPT = """你是一个文档精确定位专家。你的任务是根据审查发现中的描述，在源文档中找到最匹配的精确原文。

## 审查发现
- **章节**：{chapter}
- **问题原文（概括性）**：{original_text}
- **问题描述**：{problem}
- **修改建议**：{suggestion}
- **证据文本**：{evidence}

## 关于"问题原文"和"证据文本"
"问题原文"和"证据文本"是审查 Agent 的输出，可能有以下特点：
- 可能是简写或概括，如用"……"省略中间内容
- **可能包含 Agent 自行添加的修饰词**（如"应"、"可以"、"应该"等原文可能没有的词）
- 需要注意区分 Agent 的分析性语句和真实的文档原文
- **证据文本比问题原文更接近文档原文**，优先使用证据文本辅助定位

## 源文档段落（章节 "{chapter}" 相关）
以下是源文档中相关段落的文本内容。段落前的 [N] 是段落在当前列表中的序号（0-based）。
```
{context_text}
```

## 定位要求
1. "问题原文"是审查 Agent 对原文的概括或改写，不是逐字引用。你需要理解其核心语义
2. 结合"问题描述"、"修改建议"和"证据文本"辅助判断具体位置
3. 在源文档段落中找到**最匹配的一个或连续多个段落**
4. **段落索引使用上面 [N] 中的序号**（0-based）
5. **exact_text 必须是源文档中的逐字原文**（不含编号前缀），不可做任何修改
6. **search_anchors** 是为客户端 WPS Find 定位准备的锚点列表，必须是源文档中的逐字原文，不可自行编造

## 输出格式
只输出一个 JSON 对象（不要任何前后文字）：
```json
{{"segments": [{{"paragraph_start": <int>, "paragraph_end": <int>, "exact_text": "<逐字原文>"}}], "search_anchors": ["<锚点1>", "<锚点2>", "<锚点3>"], "confidence": "high"|"medium"|"low", "reason": "<匹配理由>"}}
```

字段说明：
- segments: 匹配的段落段列表，每个段包含：
  - paragraph_start: 起始段落索引（对应上面的 [N]）
  - paragraph_end: 结束段落索引（含）
  - exact_text: 逐字原文（段落中字面内容，不含编号）
- search_anchors: 客户端用于 WPS Find 定位的文本列表（1-3 条），按推荐优先级从高到低排列：
  - 第一条建议 10-20 字的最短唯一子串（不含编号、不含回行）
  - 中间条可以是稍长的子串
  - 最后一条建议含编号前缀或回行的完整显示文本
  - **所有锚点必须是源文档中的逐字原文，不可做任何修改**
- confidence: high=完全匹配, medium=近似但可靠, low=无法确定
- reason: 匹配理由

示例：
- 单段匹配：{{"segments": [{{"paragraph_start": 42, "paragraph_end": 42, "exact_text": "冷却介质流量"}}], "search_anchors": ["冷却介质流量", "4.5.2 冷却介质流量"], "confidence": "high", "reason": "全文匹配"}}
- 多段匹配：{{"segments": [{{"paragraph_start": 10, "paragraph_end": 10, "exact_text": "4.5.1 规定……"}}, {{"paragraph_start": 15, "paragraph_end": 15, "exact_text": "4.5.2 要求……"}}], "search_anchors": ["连接球的轴与连接球分离", "该装置作为一个举升系统被装配，连接球的轴与连接球分离。", "注2：该装置作为一个举升系统被装配，\n连接球的轴与连接球分离。"], "confidence": "high", "reason": "两段分别匹配"}}
- 未找到：{{"segments": [], "search_anchors": [], "confidence": "low", "reason": "未找到匹配段落"}}"""


def extract_paragraphs_from_docx(doc_path: str) -> tuple[str, list[dict]]:
    """从 .docx 文件提取段落级文本及字符偏移。

    返回:
        full_text: 所有段落 text_plain 的拼接（\\n 分隔）
        paragraphs: 列表，每项:
            text_plain: 纯文本（不含编号），用于 indexOf 和 LLM
            text_display: 含编号前缀的显示文本，用于 Find.Execute
            prefix: 编号前缀（如 "1.1 "），无编号则为空
            char_start: 基于 text_plain 的起始字符偏移
            char_end: 基于 text_plain 的结束字符偏移
            type: "paragraph" | "table_row"
    """
    p = Path(doc_path)
    if not p.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")

    ext = p.suffix.lower()
    if ext == ".doc":
        from infrastructure.docx_parser import read_doc
        text = read_doc(doc_path)
        if text.startswith("Error"):
            raise ValueError(text)
        para = {"text_plain": text, "text_display": text, "prefix": "",
                "char_start": 0, "char_end": len(text), "type": "paragraph"}
        return text, [para]

    if ext != ".docx":
        raise ValueError(f"Unsupported format: {ext}")

    try:
        zip_file = zipfile.ZipFile(str(p), 'r')
    except Exception as e:
        raise ValueError(f"Failed to open docx: {e}")

    from infrastructure.docx_parser import (
        get_numbering_definitions, get_style_numbering,
        get_all_levels, format_number, increment_counter,
    )

    numbering, abstract_num, pstyle_to_num_info, num_to_abs, abs_to_nums = get_numbering_definitions(zip_file)
    style_numbering = get_style_numbering(zip_file)

    counters: dict[str, dict[str, int]] = {}
    active_num_for_abs: dict[str, str] = {}

    xml_content = zip_file.read('word/document.xml')
    root = etree.fromstring(xml_content)

    paragraphs = []
    char_offset = 0

    body = root.find('.//w:body', namespaces=NS)
    if body is None:
        zip_file.close()
        return "", []

    for child in body.iterchildren():
        tag = etree.QName(child.tag).localname

        if tag == 'p':
            raw_text = _extract_text_from_para(child)
            prefix = _resolve_numbering_prefix(
                child, numbering, pstyle_to_num_info, num_to_abs, abs_to_nums,
                style_numbering, counters, active_num_for_abs,
            )

            text_plain = raw_text.strip()
            if not text_plain:
                continue

            text_display = text_plain
            if prefix:
                text_display = (prefix.rstrip() + ' ' + text_plain) if text_plain else prefix

            paragraphs.append({
                "text_plain": text_plain,
                "text_display": text_display,
                "prefix": prefix,
                "char_start": char_offset,
                "char_end": char_offset + len(text_plain),
                "type": "paragraph",
            })
            char_offset += len(text_plain) + 1

        elif tag == 'tbl':
            rows = _extract_table_as_tsv(child)
            for row_text in rows:
                if row_text.strip():
                    paragraphs.append({
                        "text_plain": row_text,
                        "text_display": row_text,
                        "prefix": "",
                        "char_start": char_offset,
                        "char_end": char_offset + len(row_text),
                        "type": "table_row",
                    })
                    char_offset += len(row_text) + 1

    zip_file.close()

    full_text = "\n".join(p["text_plain"] for p in paragraphs)
    offset = 0
    for para in paragraphs:
        para["char_start"] = offset
        offset += len(para["text_plain"])
        para["char_end"] = offset
        offset += 1

    return full_text, paragraphs


def _extract_text_from_para(para_elem) -> str:
    """从 <w:p> 元素提取纯文本（不含编号）。"""
    parts = []
    for child in para_elem.iter():
        tag_ns = etree.QName(child.tag)
        if tag_ns.localname == 't':
            if child.text:
                parts.append(child.text)
        elif tag_ns.localname == 'tab':
            parts.append('\t')
        elif tag_ns.localname == 'br':
            parts.append('\n')
    return ''.join(parts)


def _resolve_numbering_prefix(para_elem, numbering, pstyle_to_num_info,
                               num_to_abs, abs_to_nums, style_numbering,
                               counters, active_num_for_abs) -> str:
    """解析段落编号前缀。"""
    from infrastructure.docx_parser import (
        get_all_levels, format_number, increment_counter,
    )

    p_pr = para_elem.find('w:pPr', namespaces=NS)
    if p_pr is None:
        return ""

    num_pr = p_pr.find('w:numPr', namespaces=NS)
    if num_pr is None:
        return ""

    num_id_elem = num_pr.find('w:numId', namespaces=NS)
    ilvl_elem = num_pr.find('w:ilvl', namespaces=NS)

    if num_id_elem is None:
        return ""

    num_id = num_id_elem.get('{%s}val' % NS['w'])
    if num_id not in numbering:
        return ""

    ilvl = ilvl_elem.get('{%s}val' % NS['w']) if ilvl_elem is not None else '0'
    lvl_defs = numbering[num_id]
    if ilvl not in lvl_defs:
        return ""

    if num_id not in counters:
        counters[num_id] = {}
    if ilvl not in counters[num_id]:
        counters[num_id][ilvl] = 0

    all_levels = get_all_levels(lvl_defs, ilvl)
    current_lvl_def = lvl_defs[ilvl].copy()
    current_lvl_def['all_levels'] = all_levels

    increment_counter(counters[num_id], ilvl, lvl_defs)
    prefix = format_number(current_lvl_def, counters[num_id], ilvl, lvl_defs)

    if not prefix.endswith(' '):
        prefix = prefix + ' '

    return prefix


def _extract_table_as_tsv(table_elem) -> list[str]:
    """提取表格为 tab 分隔的文本行（TSV），匹配 WPS 和 TXT 的表格表示。

    返回每行文本的列表。
    """
    from infrastructure.docx_parser import extract_table
    rows = extract_table(table_elem)
    result = []
    for row in rows:
        line = "\t".join(row)
        if line.strip():
            result.append(line)
    return result


def _build_chapter_index(paragraphs: list[dict]) -> dict[str, int]:
    """扫描段落，构建章节号→段落索引的映射。

    同时处理 TOC 条目（"1 范围\\t1"）和正文标题（"范围"）。
    正文标题按 TOC 顺序分配编号。
    """
    index = {}
    toc_chapters = []  # [(number, para_idx), ...]
    body_headings = []  # [(para_idx, title), ...]

    # TOC 模式：数字编号 + 标题 + \\t + 页码
    toc_pat = re.compile(r'^(\d+(?:\.\d+)*)\s+(.+?)\t(\d+)$')
    # "前言" TOC 条目特化（无数字编号）
    preface_pat = re.compile(r'^前言\t')
    # 正文标题模式：纯标题（无编号），在 TOC 段落之后出现
    body_heading_candidates = set()
    for line in [
        "范围", "规范性引用文件", "术语和定义", "能量平衡模型和体系划分",
        "能量平衡计算基准", "测量基本要求", "测量方法", "推进体系能量平衡",
        "电力体系能量平衡", "蒸汽体系能量平衡", "船舶动力装置能量平衡",
        "计算与报告", "前言", "附录A", "附录B",
    ]:
        body_heading_candidates.add(line)

    for i, para in enumerate(paragraphs):
        text = para["text_plain"]

        # TOC 条目
        m = toc_pat.match(text)
        if m:
            num = m.group(1)
            title = m.group(2).strip()
            index[num] = i
            toc_chapters.append((num, i))
            # 同时用标题反查
            if title:
                index[title] = i
            continue

        # "前言" TOC 条目（无数字编号）
        m = preface_pat.match(text)
        if m:
            index["前言"] = i
            toc_chapters.append(("前言", i))
            continue

        # "附录X" 模式
        m = re.match(r'^附录\s*([A-Z一二三四五六七八九十])\s', text)
        if m:
            key = "附录" + m.group(1)
            index[key] = i
            toc_chapters.append((key, i))
            continue

        # 正文标题（纯文字，不带编号）
        if text.strip() in body_heading_candidates:
            body_headings.append((i, text.strip()))

        # 第X章 模式
        m = re.match(r'^第([一二三四五六七八九十百千]+)章\s+', text)
        if m:
            num_map = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
                       "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
            key = num_map.get(m.group(1), m.group(1))
            index[key] = i

    # 将正文标题按 TOC 顺序分配编号
    # 每个正文标题应匹配其对应位置的 TOC 条目
    toc_titles_and_nums = []
    for num, idx in sorted(toc_chapters, key=lambda x: x[1]):
        m = toc_pat.match(paragraphs[idx]["text_plain"])
        if m:
            toc_titles_and_nums.append((num, m.group(2).strip()))

    # 为正文标题分配编号
    for bi, (para_idx, title) in enumerate(body_headings):
        if bi < len(toc_titles_and_nums):
            num = toc_titles_and_nums[bi][0]
            # 检查是否已存在（防止覆盖 TOC 索引）
            if num not in index:
                index[num] = para_idx
            # 标题本身也映射到正文段
            index[f"body:{title}"] = para_idx

    return index


def _filter_paragraphs_by_chapter(paragraphs: list[dict], chapter: str) -> list[dict]:
    """根据章节号过滤相关段落，返回包含 _orig_index 的子集。"""
    if not chapter:
        return [{**p, "_orig_index": i} for i, p in enumerate(paragraphs[:300])]

    chapter_idx = _build_chapter_index(paragraphs)

    # 找起始段落
    start = _find_chapter_start(chapter_idx, paragraphs, chapter)

    if start is not None:
        end = _find_next_chapter_boundary(paragraphs, start, chapter)
        result = []
        for i in range(start, min(end, len(paragraphs))):
            result.append({**paragraphs[i], "_orig_index": i})
        if result:
            return result

    # 模糊匹配
    chapter_parts = chapter.split(".")
    best_match = None
    best_score = 0
    for key, idx in chapter_idx.items():
        if key.startswith("body:"):
            continue
        score = 0
        if key == chapter:
            score = 100
        elif chapter.startswith(key):
            score = 80 - abs(len(chapter) - len(key))
        elif key.startswith(chapter):
            score = 60
        elif chapter_parts[0] == key.split(".")[0]:
            score = 40
        if score > best_score:
            best_score = score
            best_match = (key, idx)

    if best_match and best_score >= 40:
        start = best_match[1]
        end = _find_next_chapter_boundary(paragraphs, start, best_match[0])
        result = []
        for i in range(start, min(end, len(paragraphs))):
            result.append({**paragraphs[i], "_orig_index": i})
        if result:
            return result

    result = []
    seen = set()
    for i, p in enumerate(paragraphs[:200]):
        result.append({**p, "_orig_index": i})
        seen.add(i)
    if chapter:
        for i, p in enumerate(paragraphs):
            if i not in seen and chapter in p["text_plain"]:
                result.append({**p, "_orig_index": i})
    return result


def _find_chapter_start(chapter_idx: dict, paragraphs: list[dict], chapter: str):
    """找到章节的正文起始段落索引。

    优先找正文标题（body:XXX），找不到则用 TOC 条目。
    """
    # 优先找正文标题（body:XXX）
    body_key = f"body:{chapter}"
    if body_key in chapter_idx:
        return chapter_idx[body_key]

    # 再从 TOC 条目找
    toc_pat = re.compile(r'^(\d+(?:\.\d+)*)\s+(.+?)\t')
    for key, idx in chapter_idx.items():
        if key == chapter:
            m = toc_pat.match(paragraphs[idx]["text_plain"])
            if m:
                title = m.group(2).strip()
                body_key = f"body:{title}"
                if body_key in chapter_idx:
                    return chapter_idx[body_key]
            return idx

    return None


def _find_next_chapter_boundary(paragraphs: list[dict], start: int, current_chapter: str = "") -> int:
    """找到从 start 开始的下一同层章节边界。

    跳过 TOC 条目，优先用正文标题判断边界。
    """
    chapter_idx = _build_chapter_index(paragraphs)
    body_keys = [k for k in chapter_idx.keys() if k.startswith("body:")]
    current_parts = current_chapter.split(".")

    for i in range(start + 1, len(paragraphs)):
        # 优先检查正文标题
        for key in body_keys:
            idx = chapter_idx[key]
            if idx == i:
                title = key[5:]  # remove "body:"
                # 找到对应的章节号
                for k, v in chapter_idx.items():
                    if k.startswith("body:") or k.startswith("附录"):
                        continue
                    toc_pat = re.compile(r'^\d+(?:\.\d+)*\s+' + re.escape(title) + r'\t')
                    if toc_pat.match(paragraphs[v]["text_plain"]):
                        bound_num = k
                        bound_parts = bound_num.split(".")
                        if len(bound_parts) <= len(current_parts) or not current_parts[0].isdigit():
                            is_same_branch = True
                            for j in range(min(len(bound_parts), len(current_parts))):
                                if bound_parts[j] != current_parts[j]:
                                    is_same_branch = False
                                    break
                            if is_same_branch:
                                return i
                return i  # 未找到对应关系也视为边界
        # 也检查 TOC 条目（如果没有正文标题）
        for key, idx in chapter_idx.items():
            if key.startswith("body:") or key.startswith("附录"):
                continue
            if idx == i and i > start:
                return i

    return len(paragraphs)


def _find_next_chapter_boundary_by_chapter(paragraphs: list[dict], start: int, current_chapter: str) -> int:
    """找到从 start 开始的下一同层章节边界。"""
    chapter_idx = _build_chapter_index(paragraphs)
    current_parts = current_chapter.split(".")

    for i in range(start + 1, len(paragraphs)):
        for key, idx in chapter_idx.items():
            if idx == i:
                key_parts = key.split(".")
                if len(key_parts) <= len(current_parts):
                    is_parent = True
                    for j in range(min(len(key_parts), len(current_parts))):
                        if key_parts[j] != current_parts[j]:
                            is_parent = False
                            break
                    if is_parent:
                        return i
    return len(paragraphs)


def _normalize_for_match(s: str) -> str:
    """归一化文本用于匹配。"""
    s = re.sub(r'\s+', '', s)
    s = s.replace('(', '').replace(')', '')
    s = s.replace('（', '').replace('）', '')
    s = s.replace('"', '').replace('"', '')
    s = s.replace('“', '').replace('”', '')
    s = s.replace('【', '').replace('】', '')
    s = s.replace('[', '').replace(']', '')
    return s.lower()


_ANALYSIS_PREFIXES = [
    "文档全文中未搜索到",
    "经核查",
    "经检查",
    "经核实",
    "经确认",
    "初步文本复核",
    "VL 验证",
    "VL验证",
]

_MODIFIER_WORDS = [
    "应允许", "应检查", "应保证", "应确保", "应使用", "应具有",
    "应进行", "应安装", "应连接", "应设置", "应采取", "应配备",
    "应符合", "应具备", "可以", "应该", "应当", "需要",
    "均应", "须", "必须", "可能",
]


def _extract_evidence_text(evidence: str) -> str:
    if not evidence:
        return ""
    text = evidence.strip()
    for prefix in _ANALYSIS_PREFIXES:
        if text.startswith(prefix):
            return ""
    return text


def _strip_llm_filler(text: str) -> str:
    """剥离 LLM 可能插入的补充文字，得到核心搜索串。

    处理模式：
    - "（1）" → 去掉括号序号
    - "应为XX的XX" → 保留主干
    - "……" → 视为多段分隔符
    - "XX是指XX"、"XX包括XX"、"XX为XX" → 去掉"是指"/"包括"/"为"前缀

    注意：_try_direct_match 在全文扫的时候用的是 in 匹配，所以 extra 前缀
    只要让核心内容仍在就行。这里返回多个候选串，逐个尝试。
    """
    candidates = [text]

    # 去掉括号内的序号/字母
    stripped = re.sub(r'[（(][\d一二三四五六七八九十①②③④⑤][）)]', '', text)
    if stripped != text:
        candidates.append(stripped)

    # 去掉中文引号内的补充说明
    stripped = re.sub(r'[「『【]([^」』】]*)[」』】]', '', stripped)
    if stripped != text:
        candidates.append(stripped)

    # 匹配 "X是指", "X包括", "X为" 等前缀，取后半部分
    m = re.match(r'^[^，。,，]*?(是指|包括|分为|的为|为|即)\s*', stripped)
    if m:
        candidates.append(stripped[m.end():])

    # 匹配 "X指" 前缀
    m = re.match(r'^[^，。,，]*?指\s*', stripped)
    if m:
        candidates.append(stripped[m.end():])

    # 去掉尾部 "（见XX）"
    candidates.append(re.sub(r'[（(]见[^）)]*[）)]$', '', stripped).strip())

    # 去重去空
    seen = set()
    result = []
    for c in candidates:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            result.append(c)

    return result[0] if result else text


def _find_normalized_pos(para_text: str, query: str) -> tuple[int, int]:
    """用归一化匹配找到 query 在 para_text 中的近似位置。
    
    当精确匹配因空格/全半角差异失败时，用 _normalize_for_match 
    （去空格/括号/大小写）找到位置，再映射回原文字符串的偏移。
    Returns:
        (char_start, char_end) 在 para_text 内的位置，(-1, -1) 表示未找到。
    """
    norm_para = _normalize_for_match(para_text)
    norm_q = _normalize_for_match(query)
    pos = norm_para.find(norm_q)
    if pos == -1:
        return (-1, -1)

    # 映射：norm_para 中第 N 个非空白字符 → para_text 中的原始位置
    char_count = 0
    orig_start = 0
    for i, ch in enumerate(para_text):
        if not ch.isspace() and ch not in '（()）""「」【】《》':
            if char_count == pos:
                orig_start = i
                break
            char_count += 1

    end_char_count = pos + len(norm_q)
    orig_end = len(para_text)
    char_count = 0
    for i, ch in enumerate(para_text):
        if not ch.isspace() and ch not in '（()）""「」【】《》':
            char_count += 1
            if char_count == end_char_count:
                orig_end = i + 1
                break

    return (orig_start, orig_end)


def _find_exact_substr_in_para(para_text: str, query: str, candidates: list[str]) -> tuple[str, int, int]:
    """在段落文本中找到精确匹配子串及位置。

    Returns:
        (exact_text, char_start, char_end) 在 para_text 内的位置。
        找不到精确匹配时降级返回整段。
    """
    all_queries = [query]
    for c in candidates:
        if c != query:
            all_queries.append(c)
    all_queries.sort(key=len, reverse=True)

    for q in all_queries:
        pos = para_text.find(q)
        if pos != -1:
            return (q, pos, pos + len(q))

    # 精确匹配失败：用归一化匹配定位
    for q in all_queries:
        norm_pos = _find_normalized_pos(para_text, q)
        if norm_pos[0] != -1:
            exact = para_text[norm_pos[0]:norm_pos[1]]
            return (exact, norm_pos[0], norm_pos[1])

    return (para_text, 0, len(para_text))


def _try_direct_match(original_text: str, paragraphs: list) -> list:
    """Tier 1: 直接字符串匹配。

    支持多段匹配（original_text 含 "……" 视为分隔）。
    返回 [{paragraph_start, paragraph_end, exact_text, exact_char_start, exact_char_end}, ...] 或 None.
    """
    # 分割多段（支持 …… 和 ... 作为分隔符）
    parts = re.split(r'[。！？；\n]|……|\.{3,}', original_text)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        parts = [original_text]

    # 对每段分别匹配
    segments = []
    for part in parts:
        # 生成多个候选（逐级降级）
        candidates = _generate_match_candidates(part)
        found = False
        for candidate in candidates:
            norm_query = _normalize_for_match(candidate)
            if not norm_query or len(norm_query) < 2:
                continue
            for i, para in enumerate(paragraphs):
                norm_para = _normalize_for_match(para["text_plain"])
                if norm_query in norm_para:
                    exact_text, cstart, cend = _find_exact_substr_in_para(
                        para["text_plain"], candidate, candidates
                    )
                    segments.append({
                        "paragraph_start": i,
                        "paragraph_end": i,
                        "exact_text": exact_text,
                        "exact_char_start": cstart,
                        "exact_char_end": cend,
                    })
                    found = True
                    break
            if found:
                break

        if not found:
            # 尝试多段组合匹配
            for candidate in candidates:
                norm_query = _normalize_for_match(candidate)
                if not norm_query or len(norm_query) < 2:
                    continue
                for start in range(len(paragraphs)):
                    combined = ""
                    for end in range(start, min(start + 10, len(paragraphs))):
                        if combined:
                            combined += " "
                        combined += paragraphs[end]["text_plain"]
                        norm_combined = _normalize_for_match(combined)
                        if norm_query == norm_combined or norm_query in norm_combined:
                            combined_text = "\n".join(
                                paragraphs[i]["text_plain"] for i in range(start, end + 1)
                            )
                            exact_text, cstart, cend = _find_exact_substr_in_para(
                                combined_text, candidate, candidates
                            )
                            segments.append({
                                "paragraph_start": start,
                                "paragraph_end": end,
                                "exact_text": exact_text,
                                "exact_char_start": cstart,
                                "exact_char_end": cend,
                            })
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

    if segments:
        return segments
    return None


def _generate_match_candidates(text: str) -> list[str]:
    """生成多个匹配候选，从长到短，逐步降级。"""
    candidates = [text]

    # 1. 去掉括号序号
    s = re.sub(r'[（(][\d一二三四五六七八九十①②③④⑤][）)]', '', text)
    if s != text:
        candidates.append(s)

    # 2. 去掉引号内补充说明
    s2 = re.sub(r'[「『【]([^」』】]*)[」』】]', '', s)
    if s2 != s:
        candidates.append(s2)

    # 3. 去掉 "X是指/包括/分为/即为" 前缀
    m = re.match(r'^[^，。,，]*?(是指|包括|分为|的为|即为|即|为)\s*', s2)
    if m:
        candidates.append(s2[m.end():])

    # 4. 去掉 "X指" 前缀
    m = re.match(r'^[^，。,，]*?指\s*', s2)
    if m:
        candidates.append(s2[m.end():])

    # 5. 去掉尾部 （见XX）及可能的尾部标点
    s3 = re.sub(r'[（(]见[^）)]*[）)]\s*[；;，,]?\s*$', '', s2).strip()
    if s3 != s2:
        candidates.append(s3)

    # 6. 保留最长公共子串的思路：去掉开头第一个标点符号之前的前缀
    m = re.match(r'^[^，。,，、；：]+[，、；：]\s*', s2)
    if m:
        candidates.append(s2[m.end():])

    # 7. 去掉 "注N：" 前缀
    s_note = re.sub(r'^注\d*[：:]\s*', '', s2)
    if s_note != s2:
        candidates.append(s_note)

    # 8. 去掉 LLM 幻觉常见修饰词（应允许→允许，应连接→连接）
    s_mod = s2
    for mw in _MODIFIER_WORDS:
        s_mod = s_mod.replace(mw, '')
    if s_mod != s2 and s_mod.strip():
        candidates.append(s_mod.strip())

    # 9. 组合：去掉注前缀 + 去掉修饰词
    if s_note != s2:
        s_note_mod = s_note
        for mw in _MODIFIER_WORDS:
            s_note_mod = s_note_mod.replace(mw, '')
        if s_note_mod != s_note and s_note_mod.strip() and s_note_mod.strip() not in candidates:
            candidates.append(s_note_mod.strip())

    # 去重去空
    seen = set()
    result = []
    for c in candidates:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            result.append(c)

    return result


def _try_locate(text_for_search: str, finding: dict, paragraphs: list, full_text: str, key_index: int) -> list:
    """用指定文本尝试 Tier 1 + Tier 2 定位。"""
    # Tier 1
    if paragraphs:
        segments = _try_direct_match(text_for_search, paragraphs)
        if segments:
            result = []
            for seg in segments:
                s = seg["paragraph_start"]
                e = seg["paragraph_end"]
                cstart = seg.get("exact_char_start", 0)
                cend = seg.get("exact_char_end", 0)
                para_base = paragraphs[s]["char_start"]
                display_text = _resolve_display_text(paragraphs, s, e)
                anchor_text = seg["exact_text"]
                entry = {
                    "exact_text": anchor_text,
                    "exact_text_display": display_text,
                    "char_start": para_base + cstart,
                    "char_end": para_base + cend,
                    "confidence": "high",
                    "locate_method": "direct_match",
                }
                anchors = [anchor_text]
                if display_text != anchor_text:
                    anchors.append(display_text)
                no_newline = display_text.replace("\n", "")
                if no_newline != display_text and no_newline not in anchors:
                    anchors.append(no_newline)
                entry["search_anchors"] = anchors
                result.append(entry)
            return result

    # Tier 2
    if paragraphs and full_text:
        result = _locate_with_llm(finding, full_text, paragraphs, key_index, search_text=text_for_search)
        if result:
            for entry in result:
                entry["locate_method"] = entry.get("locate_method", "llm_semantic")
            return result

    return []


def locate_finding(
    finding: dict,
    doc_path: str,
    paragraphs: list = None,
    full_text: str = None,
    key_index: int = 0,
) -> list:
    """定位单条 finding 在源文档中的精确位置。

    Args:
        finding: 审查发现 dict
        doc_path: 源文档路径
        paragraphs: 预提取的段落列表（可复用）
        full_text: 预提取的全文本（可复用）
        key_index: API key 索引

    Returns:
        location 列表，每项:
            exact_text: 逐字原文（不含编号，用于 indexOf）
            exact_text_display: 含编号文本（用于 Find.Execute）
            char_start: 字符偏移起始
            char_end: 字符偏移结束
            confidence: high/medium/low
            locate_method: direct_match/llm_semantic/...
    """
    original_text = finding.get("original_text", "")
    verbatim = finding.get("original_text_verbatim", "")

    # Pass 1: 用 original_text 定位
    result = _try_locate(original_text, finding, paragraphs, full_text, key_index)
    if result:
        return result

    # Pass 1.5: original_text 失败，用 original_text_verbatim（AI 子 agent 提取的精确原文）
    if verbatim and verbatim != original_text:
        result = _try_locate(verbatim, finding, paragraphs, full_text, key_index)
        if result:
            return result

    # Pass 2: original_text + verbatim 均失败，用 evidence 做后备
    if paragraphs and full_text:
        evidence = finding.get("evidence", "")
        evidence_text = _extract_evidence_text(evidence)
        if evidence_text and evidence_text != original_text and evidence_text != verbatim:
            result = _try_locate(evidence_text, finding, paragraphs, full_text, key_index)

    return result if result else []


def _resolve_display_text(paragraphs: list[dict], start: int, end: int) -> str:
    """从段落中提取含编号的显示文本。"""
    if start == end:
        return paragraphs[start]["text_display"]
    return "\n".join(paragraphs[i]["text_display"] for i in range(start, end + 1))


def _locate_with_llm(
    finding: dict,
    full_text: str,
    paragraphs: list[dict],
    key_index: int,
    search_text: str = None,
) -> list[dict]:
    """Tier 2: LLM 语义定位。"""
    chapter = finding.get("chapter", "")
    chapter_paras = _filter_paragraphs_by_chapter(paragraphs, chapter)
    if not chapter_paras:
        chapter_paras = [{**p, "_orig_index": i} for i, p in enumerate(paragraphs[:300])]

    context_lines = []
    for local_idx, para in enumerate(chapter_paras):
        context_lines.append(f"[{local_idx}] {para['text_plain']}")
    context_text = "\n".join(context_lines)

    MAX_CTX = 12000
    if len(context_text) > MAX_CTX:
        half = MAX_CTX // 2
        context_text = context_text[:half] + "\n\n...[中间段落省略]...\n\n" + context_text[-half:]

    model = os.environ.get("REVIEW_MODEL_NAME") or os.environ.get("MODEL_NAME")
    client = LightAIClient(start_index=key_index)

    # 当 search_text 传入时（evidence 后备路径），用 search_text 替代 original_text
    original_text_for_prompt = search_text if search_text else finding.get("original_text", "")
    evidence = finding.get("evidence", "")
    # 证据文本本身已经在原始字段中，不做二次替换

    prompt = _LOCATOR_PROMPT.format(
        chapter=chapter,
        original_text=original_text_for_prompt,
        problem=finding.get("problem", ""),
        suggestion=finding.get("suggestion", ""),
        evidence=evidence,
        context_text=context_text,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个文档精确定位专家。只输出 JSON 对象，不要其他文字。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            seed=actual_seed,
        )
        content = response.choices[0].message.content
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            result = json.loads(json_match.group())
        else:
            result = json.loads(content)

        segments = result.get("segments", [])
        search_anchors = result.get("search_anchors", [])
        if not segments:
            return []

        location = []
        for seg in segments:
            p_start = seg.get("paragraph_start", -1)
            p_end = seg.get("paragraph_end", -1)

            if p_start < 0 or p_end < 0:
                continue
            if p_start >= len(chapter_paras) or p_end >= len(chapter_paras):
                continue

            orig_start = chapter_paras[p_start]["_orig_index"]
            orig_end = chapter_paras[p_end]["_orig_index"]

            exact_text = seg.get("exact_text", "")
            if not exact_text:
                if orig_start == orig_end:
                    exact_text = paragraphs[orig_start]["text_plain"]
                else:
                    exact_text = "\n".join(paragraphs[i]["text_plain"] for i in range(orig_start, orig_end + 1))

            # 字符级位置精化
            if orig_start == orig_end:
                para_text = paragraphs[orig_start]["text_plain"]
                candidates = _generate_match_candidates(finding.get("original_text", ""))
                matched, cstart, cend = _find_exact_substr_in_para(para_text, exact_text, candidates)
                char_start = paragraphs[orig_start]["char_start"] + cstart
                char_end = paragraphs[orig_start]["char_start"] + cend
            else:
                char_start = paragraphs[orig_start]["char_start"]
                char_end = paragraphs[orig_end]["char_end"]

            entry = {
                "exact_text": matched if orig_start == orig_end else exact_text,
                "exact_text_display": _resolve_display_text(paragraphs, orig_start, orig_end),
                "char_start": char_start,
                "char_end": char_end,
                "confidence": result.get("confidence", "medium"),
                "locate_method": "llm_semantic",
            }
            if search_anchors:
                entry["search_anchors"] = search_anchors
            location.append(entry)

        return location

    except Exception as e:
        return []


def _set_location_empty(findings: list) -> None:
    for f in findings:
        f.setdefault("location", [])


def locate_findings(findings: list, doc_path: str, key_index: int = 0, seed: int = None) -> list:
    """批量定位所有 finding。

    Args:
        findings: 审查发现列表
        doc_path: 源文档路径（.docx/.doc）
        key_index: API key 索引
        seed: random seed for reproducibility

    Returns:
        添加了 location 字段的 findings
    """
    actual_seed = seed if seed is not None else 42
    if not findings or not doc_path:
        print(f"[locate_findings] skipped: findings={bool(findings)} doc_path={doc_path}")
        _set_location_empty(findings)
        return findings

    ext = Path(doc_path).suffix.lower()
    print(f"[locate_findings] starting: {len(findings)} findings, doc_path={doc_path}, ext={ext}")
    if ext not in (".docx", ".doc"):
        print(f"[locate_findings] unsupported ext: {ext}")
        _set_location_empty(findings)
        return findings

    try:
        full_text, paragraphs = extract_paragraphs_from_docx(doc_path)
        if not paragraphs:
            print(f"[locate_findings] no paragraphs extracted from {doc_path}")
            _set_location_empty(findings)
            return findings
    except Exception:
        import traceback
        print(f"[locate_findings] extract_paragraphs_from_docx failed: {traceback.format_exc()}")
        _set_location_empty(findings)
        return findings

    for f in findings:
        try:
            location = locate_finding(f, doc_path, paragraphs, full_text, key_index)
            f["location"] = location
            if not location:
                print(f"[locate_findings] no location for finding: {f.get('original_text', '')[:50]}")
        except Exception:
            import traceback
            print(f"[locate_findings] locate_finding failed: {traceback.format_exc()}")
            f["location"] = []

    print(f"[locate_findings] done: {sum(1 for f in findings if f.get('location'))}/{len(findings)} findings with location")
    return findings
