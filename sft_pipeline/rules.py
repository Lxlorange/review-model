# -*- coding: utf-8 -*-
"""规则摘录、任务表和案例方向，供种子与细化提示词使用。"""

import re
import sys
from pathlib import Path

from .catalog import CASES, CASE_TITLES, CLAUSES, EXCLUDED_DIRECTIONS, TASKS, tasks_for

_OUTSIDE = re.compile(r"(?<![.\d])((?:[67]|10)(?:\.\d+)+|[CD](?:\.\d+)+)")

_ROOT = Path(__file__).resolve().parents[1]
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
