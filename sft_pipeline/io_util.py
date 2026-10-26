# -*- coding: utf-8 -*-
"""JSONL 读写和进度输出。阶段之间只通过这些文件交接。"""

import json
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def dump_text(base_path, name, raw):
    """把教师原始输出写到 <output>/debug/，用于排查解析失败。"""
    debug_dir = Path(base_path).parent / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    path = debug_dir / f"{name}.txt"
    path.write_text(raw or "", encoding="utf-8")
    return path


def parse_object(raw):
    """从纯 JSON 或 ```json 代码块里取一个对象。"""
    text = (raw or "").strip()
    for candidate in (text, _between(text, "{", "}"), _repair_missing_quote(text)):
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def parse_samples(raw):
    """兼容 {"samples": [...]}、顶层数组和 ```json 代码块。"""
    text = (raw or "").strip()
    for candidate in (text, _between(text, "{", "}"), _between(text, "[", "]"), _repair_missing_quote(text)):
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, list):
            return [row for row in payload if isinstance(row, dict)]
        if isinstance(payload, dict):
            rows = payload.get("samples")
            if isinstance(rows, str):
                try:
                    rows = json.loads(rows)
                except json.JSONDecodeError:
                    rows = None
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
    return []


def _repair_missing_quote(text):
    """模型常漏掉最后一个字符串的结束引号，例如 {"suggestion": "...。}。"""
    repaired = re.sub(r",\s*([}\]])", r"\1", text.strip())
    if repaired.count('"') % 2 == 1:
        index = max(repaired.rfind("}"), repaired.rfind("]"))
        if index >= 0:
            repaired = repaired[:index] + '"' + repaired[index:]
        else:
            repaired += '"'
    return repaired


def _between(text, left, right):
    start = text.find(left)
    end = text.rfind(right)
    return text[start:end + 1] if start >= 0 and end > start else ""


def _gb2312_ok(char):
    try:
        char.encode("gb2312")
        return True
    except UnicodeEncodeError:
        return False


@lru_cache(maxsize=256)
def garbled_reason(text, max_run=20, max_ratio=0.05):
    """自定义字体常被抽成「伪汉字」（如 犛犪犳犲）。连续过长或占比过高就判为乱码。"""
    dense = [char for char in (text or "") if "一" <= char <= "鿿"]
    if not dense:
        return ""
    bad = 0
    run = longest = 0
    for char in dense:
        if _gb2312_ok(char):
            run = 0
        else:
            bad += 1
            run += 1
            longest = max(longest, run)
    if longest >= max_run:
        return "连续乱码"
    if bad / len(dense) > max_ratio:
        return "乱码占比高"
    return ""


def read_jsonl(path):
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def write_jsonl(path, rows):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    if body:
        body += "\n"
    file_path.write_text(body, encoding="utf-8")
    return file_path


def append_jsonl(path, row):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
