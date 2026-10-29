# -*- coding: utf-8 -*-
"""生产审查约束、14 个 Skill、GB/T 1.1 第8章和第9章，以及本地工具。"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .preprocess import window

SKILL_NAMES = [
    "01_essential_elements",
    "02_structure_numbering",
    "03_document_title",
    "04_scope",
    "05_normative_references",
    "06_terms_definitions",
    "07_main_text_elements",
    "08_clause_types",
    "09_references_citations",
    "10_annexes",
    "11_figures",
    "12_tables",
    "13_values_formulas",
    "14_notes_examples_footnotes",
]

# 条号对应第8章、第9章里该 Skill 真正要用的条款。02、03 的依据在第6、7章，已经写在 Skill 正文里。
SKILL_CLAUSES = {
    "01_essential_elements": ["8.1", "8.2", "8.3", "8.4", "8.13", "8.14"],
    "02_structure_numbering": [],
    "03_document_title": [],
    "04_scope": ["8.5"],
    "05_normative_references": ["8.6", "9.5"],
    "06_terms_definitions": ["8.7"],
    "07_main_text_elements": ["8.8", "8.9", "8.10", "8.11", "8.12", "9.3", "9.4"],
    "08_clause_types": ["9.1", "9.2", "9.4"],
    "09_references_citations": ["9.5"],
    "10_annexes": ["9.6"],
    "11_figures": ["9.7"],
    "12_tables": ["9.8"],
    "13_values_formulas": ["9.4", "9.9"],
    "14_notes_examples_footnotes": ["9.2", "9.10", "9.11", "9.12"],
}

BRIDGE = """本次请求相当于生产环境 run_subagents_parallel 里的一个子任务，只审查用户指定的那一个 Skill。
不要调用 session_create、run_subagents_parallel、assess_coverage、report_save，这些工具这里没有。
Skill 全文已经放在用户消息里。GB/T 1.1-2020 第8章「要素的编写」和第9章「要素的表述」按本 Skill 附上对应条款，其他条款用 read_gb 读取。
Skill 写明的「可审查的内容 / 不应审查的内容」优先于国标摘录。没有相关内容就提交空数组。
发现使用 chapter、original_text、problem、suggestion、rule_ref。original_text 必须是待审文本中的原句。problem 和 suggestion 不要写「第 x.x 条」。

以下是生产系统提示词里，对单次审查仍然有效的硬约束：
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "再次读取本请求指定的那一个 Skill。全文通常已经在用户消息里。",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "按字符偏移读取待审文本。长文不要一次读完。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_gb",
            "description": "按条号阅读 GB/T 1.1-2020 第8章或第9章，例如 8.7 或 9.5.4。",
            "parameters": {
                "type": "object",
                "properties": {"clause": {"type": "string"}},
                "required": ["clause"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_findings",
            "description": "提交本 Skill 的审查结果。没有问题时 findings 用空数组。",
            "parameters": {
                "type": "object",
                "properties": {
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "chapter": {"type": "string", "description": "待审文件中的章条位置"},
                                "original_text": {"type": "string", "description": "待审文本中的原句"},
                                "problem": {"type": "string"},
                                "suggestion": {"type": "string"},
                                "rule_ref": {"type": "string", "description": "Skill 中支持这条发现的规则，不要写国标章条号"},
                            },
                            "required": ["chapter", "original_text", "problem", "suggestion"],
                        },
                    }
                },
                "required": ["findings"],
            },
        },
    },
]

_HEADING = re.compile(r"^((?:1[0-4]|[6-9]|[CD])(?:\.\d+)*)(.*)$")


@dataclass
class Skill:
    name: str
    text: str


@dataclass
class StandardBook:
    """第8章、第9章全文，以及按条号切开的段落。"""

    text: str
    sections: list = field(default_factory=list)

    def outline(self):
        rows = []
        for number, lines in self.sections:
            if number.count(".") > 1:
                continue
            title = lines[0].strip()
            if re.fullmatch(r"[89](?:\.\d+)*", title) and len(lines) > 1:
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

    def for_skill(self, skill_name, limit):
        prefixes = SKILL_CLAUSES.get(skill_name, [])
        outline = "【第8章、第9章条目】\n" + self.outline()
        if prefixes:
            body = self._join(prefixes) or "未切出对应条款，请用 read_gb 读取。"
        else:
            body = (
                "本 Skill 的直接依据在第6章或第7章，已经写在 Skill 正文里。"
                "第8章、第9章不整章贴上。需要某条时调用 read_gb，clause 填条号，例如 8.5。"
            )
        room = max(0, limit - len(outline) - 24)
        return outline + "\n\n【本 Skill 对应条款】\n" + clip(body, room)

    def _join(self, prefixes):
        chunks = []
        for number, lines in self.sections:
            if any(number == prefix or number.startswith(prefix + ".") for prefix in prefixes):
                chunks.append("\n".join(lines).strip())
        return "\n\n".join(chunks)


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
    if rest and not rest[0].isspace() and not ("\u4e00" <= rest[0] <= "\u9fff") and rest[0] not in "“\"'「":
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


def load_system_prompt(agent_py):
    source = Path(agent_py).read_text(encoding="utf-8")
    matched = re.search(r'SYSTEM_PROMPT = """(.*?)"""\s*\nHEARTBEAT_STALE_SECONDS', source, re.S)
    if not matched:
        raise RuntimeError(f"未能从 {agent_py} 提取 SYSTEM_PROMPT")
    return matched.group(1).strip()


def review_rules(system_prompt):
    """只取单次审查的硬约束。总控流程要求调用本试验没有的工具，不放进子任务。"""
    start = system_prompt.find("### Phase 2: Review")
    end = system_prompt.find("### ⛔ HARD CONSTRAINT")
    if start < 0 or end <= start:
        raise RuntimeError("系统提示词里没有找到 Phase 2 审查硬约束")
    return system_prompt[start:end].strip()


def load_skills(skill_dir):
    root = Path(skill_dir)
    return [Skill(name, (root / f"{name}.md").read_text(encoding="utf-8")) for name in SKILL_NAMES]


def load_gb11(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    sections = _split_sections(text)
    if not sections:
        raise RuntimeError(f"{path} 里没有识别到第8章或第9章条号")
    return StandardBook(text, sections)


def focus_skill(text):
    """超长时从审查边界起保留，避免只剩下文首说明。"""
    markers = ("不应审查的内容", "可审查的内容")
    indexes = [text.find(marker) for marker in markers if text.find(marker) >= 0]
    if not indexes:
        return text
    start = max(0, min(indexes) - 200)
    return text[start:]


def fit_skill(text, limit):
    if len(text) <= limit:
        return text
    focused = focus_skill(text)
    return clip(focused if len(focused) < len(text) else text, limit)


def build_messages(doc, skill, system_prompt, book, budgets):
    """返回 (messages, tools)。文档过长时只给开头，其余交给 read_file。"""
    rules = clip(review_rules(system_prompt), max(0, budgets["system_chars"] - len(BRIDGE) - 80))
    system = (
        BRIDGE
        + "\n"
        + rules
        + "\n\n上面列出的 14 个 Skill 由试验逐个发起。本次只完成用户消息里指定的那一个。"
    )
    preview = doc.text if len(doc.text) <= budgets["doc_chars"] else ""
    outline = "\n".join(f"- {line}" for line in doc.outline) or "（未识别到章节标题）"
    body = [
        f"文件名称：{doc.title or doc.doc_id}",
        f"只审查 Skill：{skill.name}",
        f"全文 {doc.n_chars} 字。",
        "章节：",
        outline,
        "Skill 全文：",
        fit_skill(skill.text, budgets["skill_chars"]),
        book.for_skill(skill.name, budgets["gb11_chars"]),
    ]
    if preview:
        body.append("待审全文如下：\n" + preview)
    else:
        body.append(
            "正文超过本轮预算。下面是开头，其余请用 read_file(start, limit) 读取。\n"
            + clip(doc.text, budgets["doc_chars"])
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(body)},
    ]
    return messages, TOOLS


def execute_tool(name, arguments, doc, skill, budgets, book):
    """执行本地工具。submit_findings 由调用方结束循环。"""
    if name == "load_skill":
        requested = (arguments or {}).get("name") or skill.name
        if requested != skill.name:
            return f"本请求只允许读取 {skill.name}"
        return fit_skill(skill.text, budgets["skill_chars"])
    if name == "read_file":
        args = arguments or {}
        piece = window(doc.text, args.get("start", 0), args.get("limit", budgets["doc_chars"]))
        return json.dumps(piece, ensure_ascii=False)
    if name == "read_gb":
        clause = (arguments or {}).get("clause") or ""
        text = book.clause(clause)
        if not text:
            return "未找到该条。可查第8章、第9章，例如 8.5 或 9.7。"
        return clip(text, budgets["gb11_chars"])
    if name == "submit_findings":
        return "received"
    return f"未知工具 {name}"
