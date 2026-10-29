# -*- coding: utf-8 -*-
"""GB/T 1.1 规则文本的按条号切分。

从原 base_bench 的 prompts.py 复制，避免 sft_data 再跨项目 import。
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

_HEADING = re.compile(r"^((?:1[0-4]|[6-9]|[CD])(?:\.\d+)*)(.*)$")
SKILL_CLAUSES = {}


@dataclass
class StandardBook:
    """第6到第10章、附录 C/D 全文，以及按条号切开的段落。"""

    text: str
    sections: list = field(default_factory=list)

    def outline(self):
        rows = []
        for number, lines in self.sections:
            if number.count(".") > 1:
                continue
            title = lines[0].strip()
            if re.fullmatch(r"(?:1[0-4]|[6-9]|[CD])(?:\.\d+)*", title) and len(lines) > 1:
                nxt = lines[1].strip()
                if nxt and len(nxt) <= 24:
                    title = f"{title} {nxt}"
            rows.append(title[:48])
        return "\n".join(rows)

    def clause(self, number):
        number = _canon(str(number).strip().strip("."))
        chunks = []
        for current, lines in self.sections:
            if current == number or current.startswith(number + "."):
                chunks.append("\n".join(lines).strip())
        return "\n\n".join(chunks)

    def _join(self, prefixes):
        chunks = []
        for number, lines in self.sections:
            if any(number == prefix or number.startswith(prefix + ".") for prefix in prefixes):
                chunks.append("\n".join(lines).strip())
        return "\n\n".join(chunks)

    def for_skill(self, skill_name, limit):
        prefixes = SKILL_CLAUSES.get(skill_name, [])
        outline = "【第8章、第9章条目】\n" + self.outline()
        if prefixes:
            body = self._join(prefixes) or "未切出对应条款，请用 read_gb 读取。"
        else:
            body = "本 Skill 的直接依据在第6章或第7章，已经写在 Skill 正文里。"
        room = max(0, limit - len(outline) - 24)
        return outline + "\n\n【本 Skill 对应条款】\n" + clip(body, room)


def clip(text, limit):
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: limit - 20].rstrip() + "\n…（以下因上下文预算截断）"


def _canon(number):
    """把文字层丢失的点补回去，例如 8.81 视为 8.8.1。10 到 14 是真条号，不拆。"""
    parts = []
    for piece in number.split("."):
        if len(piece) == 2 and piece.isdigit() and int(piece) not in range(10, 15):
            parts.extend([piece[0], piece[1]])
        else:
            parts.append(piece)
    return ".".join(parts)


def _heading_number(line):
    matched = _HEADING.match(line.strip())
    if not matched:
        return None
    rest = matched.group(2)
    if rest.startswith((")", "）")):
        return None
    if rest and not rest[0].isspace() and not ("一" <= rest[0] <= "鿿") and rest[0] not in "“\"'「":
        return None
    return _canon(matched.group(1))


def _split_sections(text):
    sections = []
    current_number = None
    current_lines = []
    for line in text.splitlines():
        number = _heading_number(line)
        if number:
            if current_number:
                sections.append((current_number, current_lines))
            current_number = number
            current_lines = [line]
        elif current_number:
            current_lines.append(line)
    if current_number:
        sections.append((current_number, current_lines))
    return sections


def load_gb11(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    sections = _split_sections(text)
    if not sections:
        raise RuntimeError(f"{path} 里没有识别到第6章到第10章或附录 C/D 条号")
    return StandardBook(text, sections)
