# -*- coding: utf-8 -*-
"""训练前核对清洗结果，并写下不可随手改动的冻结记录。"""

import hashlib
import json
from collections import Counter
from pathlib import Path


def inspect(path):
    file_path = Path(path)
    if not file_path.exists():
        return None
    digest = hashlib.sha256()
    count = 0
    families = Counter()
    splits = Counter()
    thinking = 0
    with file_path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            stripped = line.strip()
            if not stripped:
                continue
            count += 1
            row = json.loads(stripped.decode("utf-8"))
            meta = row.get("meta") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except json.JSONDecodeError:
                    meta = {}
            families[str(meta.get("task_family") or "未标")] += 1
            splits[str(meta.get("split") or "")] += 1
            if _has_thinking(row):
                thinking += 1
    return {
        "path": str(file_path),
        "sha256": digest.hexdigest(),
        "rows": count,
        "families": dict(families),
        "splits": dict(splits),
        "thinking_rows": thinking,
    }


def problems(train, dev, accept):
    found = []
    if train is None:
        found.append("缺少 train.jsonl")
        return found
    if train["rows"] == 0:
        found.append("训练集是空的")
    if train["thinking_rows"]:
        found.append(f"训练集有 {train['thinking_rows']} 条带思考内容")
    bad_split = [name for name in train["splits"] if name not in {"", "train"}]
    if bad_split:
        found.append("训练集里混入了其他划分：" + "、".join(bad_split))
    if dev is None:
        found.append("缺少 dev.jsonl，无法按检查点做开发集评估")
    elif any(name not in {"", "dev"} for name in dev["splits"]):
        found.append("开发集里混入了训练或验收样本")
    if accept is not None and _same_file(train, accept):
        found.append("验收集和训练集是同一个文件")
    return found


def manifest(train, dev, accept, config):
    return {
        "train": train,
        "dev": dev,
        "accept": accept,
        "model_name_or_path": config.get("model_name_or_path") or "",
        "template": config.get("template") or "",
        "cutoff_len": config.get("cutoff_len"),
        "note": "冻结后不要再改这些 jsonl。要改数据就重新清洗并重新冻结。",
    }


def _has_thinking(row):
    for message in row.get("messages") or []:
        content = str(message.get("content") or "")
        if message.get("reasoning_content") or "<think>" in content:
            return True
    return False


def _same_file(left, right):
    return left and right and left["sha256"] == right["sha256"] and left["rows"]
