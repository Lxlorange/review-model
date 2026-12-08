# -*- coding: utf-8 -*-
"""在结构化文档上做确定性格式检查，不调用模型。

    python -m projects.tools.format_check --path x.docx

这些规则本来就不需要模型：模型判断只会引入方差，而且会被 OCR 噪声骗。
每条 finding 带固定偏移，便于回溯。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects/reviewagent/src"))

from core.document import StructuredDocument, load, ROSTER_LINE  # noqa: E402


@dataclass
class Finding:
    rule: str
    skill: str
    char_start: int
    char_end: int
    original_text: str
    problem: str
    suggestion: str

    def to_dict(self):
        return {
            "rule_ref": self.rule, "skill_used": self.skill,
            "char_offset": self.char_start, "char_end": self.char_end,
            "original_text": self.original_text, "problem": self.problem,
            "suggestion": self.suggestion, "source": "deterministic",
        }


def _mk(rule, skill, start, end, text, problem, suggestion):
    return Finding(rule, skill, start, end, text, problem, suggestion)


# 人名片段：允许「张  鹏」这类对齐空格
_NAME = r"[一-鿿]{1,3}(?:[ 　]{1,3}[一-鿿]{1,3})?"
ROSTER = re.compile(
    rf"^(\d+(?:\.\d+)*|附录\s*[A-Z])\s+\S[^:：\n]{{0,40}}[:：]\s*"
    rf"{_NAME}(?:[\s、]+{_NAME})*[\s、]*$")
# 起草人名单：「姓名，单位」
NAME_AFFIL = re.compile(rf"^{_NAME}[，,][^，,]{{2,60}}$")
PERSONNEL = re.compile(
    rf"^(组\s*长|副\s*组\s*长|成\s*员|主\s*编|主\s*审|审\s*查|起\s*草\s*人|编\s*制\s*人|主要起草人)"
    rf"|^[一-鿿]{{1,12}}[:：][\s\S]*$")
# 姓名用两字间隔对齐（如「张  鹏」），规范性写法，不做空格检查
ALIGNED_NAME = re.compile(r"^[一-鿿]{1,3}( {1,3}[一-鿿]{1,3})+$")


def _skip_block(block) -> bool:
    """前置要素、署名、名单等非正文块。"""
    text = block.text.strip()
    if not text:
        return True
    if (PERSONNEL.match(text) or ALIGNED_NAME.match(text)
            or ROSTER_LINE.match(text) or NAME_AFFIL.match(text)):
        return True
    return False


def check_punctuation_width(doc: StructuredDocument) -> list[Finding]:
    """中文正文里的半角标点。跳过表格、公式、英文段落、署名行。"""
    out = []
    pattern = re.compile(r"([一-鿿])[,;:!?]([一-鿿\"'“”‘’])")
    for block in doc.blocks:
        if block.kind in ("table", "formula", "image") or _skip_block(block):
            continue
        if not re.search(r"[一-鿿]", block.text):
            continue
        for match in pattern.finditer(block.text):
            offset = block.char_start + match.start() + 1
            char = block.text[match.start() + 1]
            full = {"，": ",", "；": ";", "：": ":", "！": "!", "？": "?"}
            out.append(_mk(
                "16_language_expression#1", "16_language_expression",
                offset, offset + 1, block.text[match.start():match.end()],
                f"中文正文中使用了半角标点「{char}」，应使用全角。",
                f"将「{char}」改为「{full.get(char, char)}」。"))
    return out


def check_fullwidth_paren(doc: StructuredDocument) -> list[Finding]:
    """中文后的半角括号。"""
    out = []
    pattern = re.compile(r"([一-鿿])\(([^()]{1,40})\)")
    for block in doc.blocks:
        if block.kind in ("table", "formula", "image"):
            continue
        for match in pattern.finditer(block.text):
            offset = block.char_start + match.start() + 1
            out.append(_mk(
                "16_language_expression#1", "16_language_expression",
                offset, offset + 1, match.group(0),
                "中文正文中使用了半角圆括号，应使用全角括号。",
                "将「(…」改为「（…）」"))
    return out


def check_double_space(doc: StructuredDocument) -> list[Finding]:
    """汉字之间的连续空格。表格、公式、标题跳过；名单区整段跳过。"""
    out = []
    pattern = re.compile(r"([一-鿿])( {2,})([一-鿿])")
    spaced_title = re.compile(r"^(目\s*次|术\s*语|前\s*言|引\s*言|范\s*围)$")
    roster_names = re.compile(r"^(组\s*[长员]|副\s*组\s*长|成\s*员|主\s*编|主\s*审|审\s*查)")
    for block in doc.blocks:
        if block.kind in ("table", "formula", "image", "heading") or _skip_block(block):
            continue
        text = block.text.strip()
        if spaced_title.match(text) or roster_names.match(text):
            continue
        # 整块就是「姓名 姓名」形式的名单行
        if ALIGNED_NAME.match(text) or re.fullmatch(r"([一-鿿]{1,3}\s+){1,}[一-鿿]{1,3}[，,].*", text):
            continue
        for match in pattern.finditer(block.text):
            offset = block.char_start + match.start() + 1
            out.append(_mk(
                "16_language_expression#1", "16_language_expression",
                offset, offset + len(match.group(2)), match.group(0),
                "汉字之间存在连续空格。",
                "删除多余空格。"))
    return out


def check_list_symbol(doc: StructuredDocument) -> list[Finding]:
    """同一层级列项符号全半角混用。"""
    out = []
    half = re.compile(r"(?m)^\s*([a-z])\)\s")
    full = re.compile(r"(?m)^\s*([a-z])）\s")
    for block in doc.blocks:
        if block.kind not in ("paragraph", "list_item"):
            continue
        has_half = bool(half.search(block.text))
        has_full = bool(full.search(block.text))
        if has_half and has_full:
            match = full.search(block.text) or half.search(block.text)
            offset = block.char_start + match.start()
            out.append(_mk(
                "16_language_expression#2", "16_language_expression",
                offset, offset + 3, match.group(0).strip(),
                "同一材料内列项符号全角与半角括号混用。",
                "统一改用半角「a)」形式。"))
    return out


def check_numbering_sequence(doc: StructuredDocument) -> list[Finding]:
    """一级条号是否连续、是否从 1 开始。"""
    out = []
    chapters = []
    for block in doc.blocks:
        if block.kind != "heading" or not block.order.isdigit():
            continue
        chapters.append((int(block.order), block))
    seen = [n for n, _ in chapters]
    unique = []
    for n in seen:
        if n not in unique:
            unique.append(n)
    for expected, actual in enumerate(unique, start=1):
        if actual != expected:
            block = next(b for n, b in chapters if n == actual)
            out.append(_mk(
                "02_structure_numbering#1", "02_structure_numbering",
                block.char_start, block.char_end, block.text[:60],
                f"章编号不连续：期望第 {expected} 章，实际为 {actual}。",
                f"检查第 {actual} 章前后的编号。"))
            break
    return out


def check_subclause_sequence(doc: StructuredDocument) -> list[Finding]:
    """条号在同一父节点下是否连续。只取每个条号首次出现的位置。"""
    out = []
    groups: dict[str, dict[int, object]] = {}
    for block in doc.blocks:
        if block.kind != "heading" or block.order.count(".") != 1:
            continue
        parent, child = block.order.split(".")
        if not child.isdigit():
            continue
        groups.setdefault(parent, {}).setdefault(int(child), block)
    for parent, seen in groups.items():
        numbers = sorted(seen)
        if not numbers:
            continue
        for expected, actual in enumerate(range(numbers[0], numbers[0] + len(numbers)), start=0):
            if numbers[expected] != actual:
                block = seen[numbers[expected]]
                out.append(_mk(
                    "02_structure_numbering#1", "02_structure_numbering",
                    block.char_start, block.char_end, block.text[:60],
                    f"{parent} 下的条号不连续：出现 {parent}.{numbers[expected]}，"
                    f"但缺少 {parent}.{actual}。",
                    "检查该章的条编号。"))
                break
    return out


def check_annex_mark(doc: StructuredDocument) -> list[Finding]:
    """附录标注应写「（规范性）」而不是「（规范性附录）」。"""
    out = []
    pattern = re.compile(r"[（(]\s*(规范性|资料性)\s*附录\s*[)）]")
    for block in doc.blocks:
        for match in pattern.finditer(block.text):
            offset = block.char_start + match.start()
            out.append(_mk(
                "10_annexes#1", "10_annexes",
                offset, offset + len(match.group(0)), match.group(0),
                "附录性质标注重复了「附录」二字。",
                "改为「（规范性）」或「（资料性）」。"))
    return out


def check_empty_table_cell(doc: StructuredDocument) -> list[Finding]:
    """表格整列为空（只在能读到真实单元格时生效）。"""
    out = []
    for block in doc.blocks:
        if block.kind != "table" or not block.rows:
            continue
        if len(block.rows) < 2:
            continue
        width = max(len(row) for row in block.rows)
        if width < 2:
            continue
        for col in range(width):
            values = [row[col] if col < len(row) else "" for row in block.rows[1:]]
            if values and all(not v.strip() for v in values):
                header = block.rows[0][col] if col < len(block.rows[0]) else ""
                if not header.strip():
                    continue
                out.append(_mk(
                    "12_tables#1", "12_tables",
                    block.char_start, block.char_start + min(80, len(block.text)),
                    f"列「{header}」",
                    f"表格「{header}」列整列为空。",
                    "删除该列，或补充内容。"))
    return out


CHECKS = (
    check_punctuation_width,
    check_fullwidth_paren,
    check_double_space,
    check_list_symbol,
    check_numbering_sequence,
    check_subclause_sequence,
    check_annex_mark,
    check_empty_table_cell,
)


def run(doc: StructuredDocument) -> list[Finding]:
    out: list[Finding] = []
    for check in CHECKS:
        try:
            out.extend(check(doc))
        except Exception as exc:  # 单条规则失败不影响其它规则
            print(f"规则 {check.__name__} 失败：{exc}", file=sys.stderr)
    out.sort(key=lambda f: f.char_start)
    return out


def main():
    parser = argparse.ArgumentParser(description="确定性格式检查")
    parser.add_argument("--path", required=True)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    doc = load(args.path)
    findings = run(doc)
    print(f"{doc.source}  字符 {len(doc.text)}  块 {len(doc.blocks)}  "
          f"降级 {doc.degraded}")
    print(f"确定性规则命中 {len(findings)} 条\n")
    for item in findings[:40]:
        print(f"  [{item.char_start}] {item.skill:26} {item.problem[:56]}")
        print(f"      原文：{item.original_text[:70]!r}")
    if len(findings) > 40:
        print(f"  ... 另 {len(findings) - 40} 条")
    if args.json:
        Path(args.json).write_text(
            json.dumps([f.to_dict() for f in findings], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"\n已写 {args.json}")


if __name__ == "__main__":
    main()