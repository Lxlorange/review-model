# -*- coding: utf-8 -*-
"""在同一次训练的检查点里挑交付版本。分数由外部评测填入，这里只按规则取舍。"""

import json
import math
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
    if not isinstance(row.get("checkpoint"), str) or not row["checkpoint"].strip():
        return "缺少检查点路径"
    if not _rate(row.get("thinking_leak_rate")) or row["thinking_leak_rate"] != 0:
        return "思考泄漏不为 0"
    if row.get("protocol_ok") is not True:
        return "未确认与现网消息和工具协议兼容"
    complete = row.get("field_complete_rate")
    if not _rate(complete) or complete < 0.95:
        return "字段齐全率低于 95%"
    grounding = row.get("grounding_rate")
    if not _rate(grounding) or grounding < 0.95:
        return "原文回溯率低于 95%"
    families = row.get("by_family")
    required = {"规范性审查", "语言表达", "内部一致性"}
    if not isinstance(families, dict) or not required.issubset(families):
        return "缺少三类任务的单独评分"
    if any(not isinstance(families[name], dict) or not _rate(families[name].get("score")) for name in required):
        return "三类任务的 score 必须是 0 到 1 的数值"
    return ""


def _score(row):
    scores = [row["by_family"][name]["score"] for name in ("规范性审查", "语言表达", "内部一致性")]
    return (sum(scores) / len(scores), min(scores), row["grounding_rate"])


def _rate(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
