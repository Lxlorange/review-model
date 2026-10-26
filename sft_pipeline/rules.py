# -*- coding: utf-8 -*-
"""规则摘录、任务表和案例方向，供种子与细化提示词使用。"""

import json
import re
import sys
from pathlib import Path

from .catalog import (
    CASES,
    CASE_TITLES,
    CLAUSES,
    EXCLUDED_DIRECTIONS,
    SKILLS_OF_AGENT,
    TASKS,
    TASK_BY_CODE,
    tasks_for,
)

_OUTSIDE = re.compile(r"(?<![.\d])((?:[67]|10)(?:\.\d+)+|[CD](?:\.\d+)+)")
_ANY_CLAUSE = re.compile(r"(?<![.\d])((?:\d{1,2})(?:\.\d+)+|[CD](?:\.\d+)+)")

_ROOT = Path(__file__).resolve().parents[1]


def _load_skills_dir():
    """技能目录优先取 config.json 的 paths.skills。"""
    config_path = Path(__file__).resolve().parent / "config.json"
    try:
        value = (json.loads(config_path.read_text(encoding="utf-8")).get("paths") or {}).get("skills")
        if value:
            return _ROOT / value
    except (OSError, json.JSONDecodeError):
        pass
    return Path(__file__).resolve().parent / "skills"


_SKILLS_DIR = _load_skills_dir()
_SKILL_CACHE = {}
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def load_rulebook(path):
    """读取已经从可搜索文字层抽出的第 8 章、第 9 章。"""
    from scripts.base_bench.prompts import load_gb11

    file_path = Path(path)
    if not file_path.exists():
        return None
    return load_gb11(file_path)


def task_text(agent_id):
    rows = tasks_for(agent_id)
    if not rows:
        return "（本智能体没有可用任务）"
    return "\n".join(
        f"- {item['code']} {item['element']}/{item['subelement']} 依据：{item['basis']}"
        for item in rows
    )


def task_line(code):
    item = TASK_BY_CODE.get(code)
    if not item:
        return "（任务表里没有这个编码）"
    return f"{item['code']} {item['element']}/{item['subelement']} 依据：{item['basis']}"


def task_clause_text(code, book, limit=4000):
    """按单条任务的依据取条款原文，供验证者判断规则前提。"""
    item = TASK_BY_CODE.get(code)
    if not item:
        return "（任务表里没有这个编码）"
    basis = item.get("basis") or ""
    numbers = []
    for number in _ANY_CLAUSE.findall(basis):
        number = number.strip(".")
        if number and number not in numbers:
            numbers.append(number)
    if book is None:
        return f"依据：{basis}\n规则摘录文件没有读到，不要凭记忆编造章条号。"
    chunks = [book.clause(number) for number in numbers]
    text = "\n\n".join(chunk for chunk in chunks if chunk)
    if not text:
        return f"依据：{basis}\n规则摘录里没有切出对应条款，不要凭记忆编造章条号。"
    if len(text) > limit:
        text = text[: limit - 20].rstrip() + "\n…（规则摘录在此截断）"
    return f"依据：{basis}\n\n{text}"


def skill_text(agent_id, limit=6000):
    """取该任务智能体对应的现网 Skill 全文，供验证者判断规则前提。

    多个 Skill 时按数量均分长度，避免第一个 Skill 把后面的挤掉。
    """
    names = SKILLS_OF_AGENT.get(agent_id) or []
    if not names:
        return "（这个任务没有直接对应的现网 Skill，按任务表和国标条款判断）"
    per_skill = max(1200, limit // len(names))
    chunks = []
    for name in names:
        path = _SKILLS_DIR / f"{name}.md"
        if not path.exists():
            continue
        if name not in _SKILL_CACHE:
            _SKILL_CACHE[name] = path.read_text(encoding="utf-8")
        text = _SKILL_CACHE[name].strip()
        if len(text) > per_skill:
            text = text[: per_skill - 20].rstrip() + "\n…（Skill 规则在此截断）"
        chunks.append(text)
    if not chunks:
        return "（没有读到对应的 Skill 文件，按任务表和国标条款判断）"
    return "\n\n".join(chunks)


def case_text(agent_id):
    parts = []
    for case in CASES.get(agent_id, []):
        title = CASE_TITLES.get(case)
        parts.append(f"{case} {title}" if title else case)
    return "；".join(parts) or "（没有指定案例）"


def clause_text(agent_id, book, limit=5000):
    prefixes = CLAUSES.get(agent_id) or []
    if not prefixes:
        text = "本智能体的依据在第 6、7、10 章或附录中，当前摘录没有对应条款；按任务表和案例出题。"
    elif book is None:
        text = "规则摘录文件没有读到，出题时不要凭记忆编造章条号。"
    else:
        chunks = [book.clause(prefix) for prefix in _dedupe(prefixes)]
        text = "\n\n".join(chunk for chunk in chunks if chunk)
        if len(text) > limit:
            text = text[: limit - 20].rstrip() + "\n…（规则摘录在此截断）"
        if not text:
            text = "规则摘录里没有切出对应条款，出题时不要凭记忆编造章条号。"
    missing = _unavailable(agent_id)
    if missing:
        text += "\n\n任务表中的以下依据不在第 8、9 章摘录中：" + "、".join(missing) + "。出题时不要凭记忆编造具体条文。"
    return text


def exclusion_text():
    lines = ["事实性引用核查和明确排除的方向不要出题：", EXCLUDED_DIRECTIONS]
    for item in TASKS:
        if item["included"] == "不纳入":
            lines.append(f"- {item['code']} {item['element']}/{item['subelement']} 不纳入")
    return "\n".join(lines)


def _unavailable(agent_id):
    found = []
    for item in tasks_for(agent_id):
        for clause in _OUTSIDE.findall(item.get("basis") or ""):
            if clause not in found:
                found.append(clause)
    return found


def _dedupe(prefixes):
    """去掉被更短条款包含的长前缀，避免同一条重复贴。"""
    kept = []
    for prefix in sorted(set(prefixes), key=lambda item: (len(item), item)):
        if not any(prefix == other or prefix.startswith(other + ".") for other in kept):
            kept.append(prefix)
    return kept
