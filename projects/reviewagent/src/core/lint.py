"""确定性格式检查，不调用模型。"""

from __future__ import annotations

import re
from typing import Any

from core.segmenter import Segment


STD_NO = re.compile(r"(?<![A-Za-z/])(GB/T|GB|JT/T|JTS|ISO/IEC|ISO|IEC|HJ|CJ|JTG|JTS)\s*(\d+(?:\.\d+)*)")
DASH_FORM = re.compile(r"(GB/T|GB|JT/T|JTS|ISO|IEC|HJ|CJ)\s*(\d+(?:\.\d+)*)\s*([-–])\s*(\d{4})")
LIST_MARK = re.compile(r"^[ \t]*([a-z])\s*([)）])(?=\s|\S)", re.MULTILINE)
CHINESE_NUM = re.compile(r"(?<![\d第])([二三四五六七八九十]+)(个|只|件|台|套|根|层)(?![\s]?的)")
CLAUSE_NO = re.compile(r"(?m)^[ \t]*(\d+(?:\.\d+)+)[ \t　]")
REF_GUIDE = re.compile(r"下列文件中的内容通过文中的规范性引用|本文件没有规范性引用文件")
REF_ENTRY = re.compile(r"^([A-Za-z]+(?:/[A-Za-z]+)?)\s+(\d+(?:\.\d+)*)(?=\s|$)")


def _finding(segment: Segment, skill: str, rule: str, problem: str, suggestion: str,
             original: str, offset: int) -> dict[str, Any]:
    return {
        "chapter": segment.heading,
        "original_text": original,
        "problem": problem,
        "suggestion": suggestion,
        "skill_used": skill,
        "error_type": "格式不规范",
        "rule_ref": rule,
        "source": "deterministic",
        "char_offset": offset,
    }


def check_dash(segment: Segment) -> list[dict[str, Any]]:
    """标准编号中的年份连接符：半字线或短横线应改为一字线。"""
    findings = []
    for match in DASH_FORM.finditer(segment.text):
        findings.append(_finding(
            segment, "05_normative_references", "05_normative_references#2",
            f"引用标准编号的年份连接符使用了“{match.group(3)}”，应为一字线“—”。",
            f"将“{match.group(0)}”改为“{match.group(1)} {match.group(2)}—{match.group(4)}”。",
            match.group(0), segment.char_start + match.start()))
    return findings


def check_space(segment: Segment) -> list[dict[str, Any]]:
    """文件代号与顺序号之间缺空格。"""
    findings = []
    for match in STD_NO.finditer(segment.text):
        head = match.group(1)
        if head in {"ISO/IEC"}:
            continue
        prefix = match.group(0)[:len(head)]
        rest = match.group(0)[len(head):]
        if not rest[:1].isspace():
            findings.append(_finding(
                segment, "05_normative_references", "05_normative_references#1",
                f"文件代号“{head}”与顺序号之间缺少空格。",
                f"改为“{head} {match.group(2)}”。",
                match.group(0), segment.char_start + match.start()))
    return findings


def check_list_paren(segment: Segment) -> list[dict[str, Any]]:
    """列项符号括号全角/半角混用。"""
    marks = LIST_MARK.findall(segment.text)
    if not marks:
        return []
    kinds = {paren for _, paren in marks}
    if len(kinds) < 2:
        return []
    # 以首次出现的写法为准
    preferred = marks[0][1]
    findings = []
    for match in LIST_MARK.finditer(segment.text):
        if match.group(2) == preferred:
            continue
        findings.append(_finding(
            segment, "02_structure_numbering", "02_structure_numbering#4",
            f"列项编号使用了“{match.group(1)}{match.group(2)}”，与同文件其他列项的写法不一致。",
            f"统一改为“{match.group(1)}{preferred}”。",
            match.group(0).strip(), segment.char_start + match.start()))
    return findings


def check_chinese_number(segment: Segment) -> list[dict[str, Any]]:
    """量词前的汉字数字，应使用阿拉伯数字。"""
    findings = []
    for match in CHINESE_NUM.finditer(segment.text):
        findings.append(_finding(
            segment, "13_values_formulas", "13_values_formulas#1",
            f"计数使用了汉字数字“{match.group(0)}”，应使用阿拉伯数字。",
            f"将“{match.group(0)}”改为阿拉伯数字加量词。",
            match.group(0), segment.char_start + match.start()))
    return findings


def check_clause_sequence(segment: Segment) -> list[dict[str, Any]]:
    """同一父条下子条编号的连续性。只看同父下全部序号，标题行不计缺口。"""
    findings = []
    groups: dict[str, list[tuple[int, str, int]]] = {}
    for match in CLAUSE_NO.finditer(segment.text):
        number = match.group(1)
        tail = int(number.rsplit(".", 1)[1])
        parent = number.rsplit(".", 1)[0]
        groups.setdefault(parent, []).append((tail, number, match.start()))
    for parent, items in groups.items():
        tails = [item[0] for item in items]
        duplicates = len(tails) != len(set(tails))
        # 只看段内首尾之间的缺口，段边界截断不算
        gaps = tails != sorted(tails) or sorted(tails) != list(range(tails[0], tails[0] + len(tails)))
        if duplicates or (gaps and len(tails) >= 3 and tails[0] == 1):
            findings.append(_finding(
                segment, "02_structure_numbering", "02_structure_numbering#2",
                f"{parent} 下的条编号不连续或重复：{'、'.join(item[1] for item in items)}。",
                "按升序连续编号。",
                items[0][1], segment.char_start + items[0][2]))
    return findings


def check_reference_order(segment: Segment) -> list[dict[str, Any]]:
    """第 2 章引用清单排序：按代号字母、再按顺序号数值。"""
    if not REF_GUIDE.search(segment.text):
        return []
    entries = []
    for match in REF_ENTRY.finditer(segment.text):
        line_start = segment.text.rfind("\n", 0, match.start()) + 1
        entries.append((match.group(1), tuple(int(x) for x in match.group(2).split(".")),
                        segment.text[line_start:match.end()].strip(), line_start))
    if len(entries) < 3:
        return []
    findings = []
    for previous, current in zip(entries, entries[1:]):
        if (previous[0], previous[1]) > (current[0], current[1]):
            findings.append(_finding(
                segment, "05_normative_references", "05_normative_references#3",
                f"文件清单顺序错误：“{current[2][:40]}”应排在“{previous[2][:40]}”之前。",
                "按文件代号字母顺序、再按顺序号数值升序排列。",
                current[2], segment.char_start + current[3]))
    return findings


CHECKS = (check_dash, check_space, check_list_paren, check_chinese_number, check_clause_sequence, check_reference_order)


def run(segments: list[Segment]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for segment in segments:
        for check in CHECKS:
            findings.extend(check(segment))
    return _dedup(findings)


def _dedup(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, output = set(), []
    for finding in findings:
        key = (finding.get("char_offset"), finding.get("rule_ref"), finding.get("original_text"))
        if key in seen:
            continue
        seen.add(key)
        output.append(finding)
    return output