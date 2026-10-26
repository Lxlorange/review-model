# -*- coding: utf-8 -*-
"""在同一次训练的检查点里挑交付版本。分数由外部评测填入，这里只按规则取舍。"""

import json
from pathlib import Path


def load_table(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and payload.get("example"):
        raise SystemExit("这是示例表，填入真实检查点评测后再选择")
    rows = payload.get("checkpoints") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise SystemExit("评测表里没有 checkpoints")
    return rows


def choose(rows):
    rejected = []
    eligible = []
    for row in rows:
        reason = _reject(row)
        if reason:
            rejected.append({"checkpoint": row.get("checkpoint"), "reason": reason})
            continue
        eligible.append(row)
    if not eligible:
        return None, rejected
    eligible.sort(key=_score, reverse=True)
    return eligible[0], rejected


def _reject(row):
    if row.get("thinking_leak_rate") not in (0, 0.0):
        return "思考泄漏不为 0"
    if row.get("protocol_ok") is not True:
        return "未确认与现网消息和工具协议兼容"
    complete = row.get("field_complete_rate")
    if complete is not None and complete < 0.95:
        return "字段齐全率低于 95%"
    families = row.get("by_family") or {}
    if families and len(families) < 3:
        return "三类任务没有分开报告"
    return ""


def _score(row):
    families = row.get("by_family") or {}
    scores = []
    for item in families.values():
        if isinstance(item, dict) and item.get("score") is not None:
            scores.append(float(item["score"]))
    if scores:
        return sum(scores) / len(scores)
    grounding = row.get("grounding_rate")
    return float(grounding) if grounding is not None else 0.0
