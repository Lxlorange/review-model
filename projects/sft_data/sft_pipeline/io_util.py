# -*- coding: utf-8 -*-
"""JSONL 读写和进度输出。阶段之间只通过这些文件交接。"""

import json
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


SAVE_DEBUG = False


def dump_text(base_path, name, raw):
    """把教师原始输出写到 <output>/debug/；默认关闭，config.save_debug 打开。"""
    if not SAVE_DEBUG:
        return ""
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


# 自定义字体把拉丁字母映射成汉字码位时，常出现这些伪汉字。
# 单个字符可能碰巧是正常生僻字，所以只在连续出现或已知序列时判定。
_FAKE_HANZI = set(
    "犲狋犅犌犻狊狀犪狉狅犱狌犾犐犳犵犃犮犿狆狔犆犡犺犇犛狏犚狓狑犫犔犈狇犘犽犎犜"
)
_FAKE_SEQUENCES = ("犌犅", "犐犆犛")


def _fake_hanzi_reason(text):
    run = 0
    for char in text or "":
        if char in _FAKE_HANZI:
            run += 1
            if run >= 3:
                return "连续伪汉字"
        else:
            run = 0
    if any(seq in (text or "") for seq in _FAKE_SEQUENCES):
        return "伪汉字序列"
    return ""


def has_fake_hanzi(text):
    """出现任意一个伪汉字字符就判为不干净；用于清洗时兜底。"""
    return any(char in _FAKE_HANZI for char in (text or ""))


@lru_cache(maxsize=256)
def garbled_reason(text, max_run=20, max_ratio=0.05):
    """自定义字体常被抽成「伪汉字」（如 犛犪犳犲）。连续过长、出现已知伪汉字序列或占比过高就判为乱码。"""
    fake = _fake_hanzi_reason(text)
    if fake:
        return fake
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
    # 短文本（例如只有一两个字的原文）不做占比判断，避免把正常生僻字误判。
    if len(dense) >= 20 and bad / len(dense) > max_ratio:
        return "乱码占比高"
    return ""


def drop_garbled_lines(text):
    """丢掉含伪汉字/连续乱码的行，保留干净中文正文。"""
    kept = []
    for line in (text or "").splitlines():
        if _fake_hanzi_reason(line) or garbled_reason(line):
            continue
        kept.append(line)
    return "\n".join(kept)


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
