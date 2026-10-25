"""逐次模型调用的记录。

每次模型调用写两行 JSONL 到 {data_dir}/traces/{job_id}.jsonl：发请求前一行，
返回后一行。写完即落盘，同时打到控制台。
core/trajectory.py 记的是 agent 的语义步骤，整篇跑完才落盘；这里记每次调用的
原始输入输出，跑的时候就能实时看。
"""

import json
import os
import threading
import time
from pathlib import Path


class _Step(threading.local):
    # 记住本线程这一步的序号，让"发出请求"和"返回结果"两行对上号
    seq = 0


_lock = threading.Lock()
_path = None
_seq = 0
_step = _Step()


def console_on():
    return os.environ.get("TRACE_CONSOLE") == "1"


def start_trace(job_id, data_dir, file_name="", model="", base_url=""):
    """开始一次任务，清空旧文件并写入元数据。"""
    global _path, _seq
    _seq = 0
    _path = Path(data_dir) / "traces" / f"{job_id}.jsonl"
    _path.parent.mkdir(parents=True, exist_ok=True)
    _path.write_text("", encoding="utf-8")
    _write(
        {
            "ts": time.time(),
            "kind": "job_start",
            "job_id": job_id,
            "file_name": file_name,
            "model": model,
            "base_url": base_url,
        }
    )
    if console_on():
        print(f"开始审查 {model} {base_url}", flush=True)


def finish_trace():
    """结束当前任务，之后 record 不再写。"""
    global _path
    _path = None


def request_sent(kind, model="", base_url=""):
    """请求发出前记一行，调用挂住时 trace 里能留下痕迹。"""
    global _seq
    if _path is None:
        return
    _seq += 1
    _step.seq = _seq
    _write(
        {
            "ts": time.time(),
            "kind": "request",
            "call_kind": kind,
            "model": model,
            "base_url": base_url,
            "thread": threading.current_thread().name,
        }
    )
    if console_on():
        print(f"  {_seq}  {_clock()}  {kind}  发出请求", flush=True)


def record(kind, model="", base_url="", messages=None, response=None, usage=None, error="", elapsed_ms=0):
    """记一次模型调用的结果。"""
    if _path is None:
        return
    entry = {
        "ts": time.time(),
        "kind": kind,
        "model": model,
        "base_url": base_url,
        "thread": threading.current_thread().name,
        "elapsed_ms": round(elapsed_ms, 1),
        "usage": usage or {},
    }
    if messages is not None:
        entry["messages"] = _sanitize(messages)
    if response is not None:
        entry["response"] = _sanitize(response)
    if error:
        entry["error"] = error
    _write(entry)
    if console_on():
        _print_result(_step.seq, kind, entry, error)


def _print_result(seq, kind, entry, error):
    usage = entry["usage"]
    tokens = f"输入 {usage.get('prompt_tokens', 0)} 输出 {usage.get('completion_tokens', 0)}"
    elapsed = f"{entry['elapsed_ms'] / 1000:.1f}s"
    note = ("失败 " + " ".join(error.split())) if error else _note(entry.get("response"))
    print(f"  {seq}  {_clock()}  {kind}  {elapsed}  {tokens}  {note}"[:400], flush=True)


def _note(response):
    """这一步模型在干什么，优先列工具，其次给正文开头。"""
    choices = (response or {}).get("choices") or [{}]
    message = choices[0].get("message") or {}
    names = [call["function"]["name"] for call in message.get("tool_calls") or []]
    if names:
        return "调用 " + ", ".join(names)
    content = " ".join((message.get("content") or "").split())
    return "返回 " + content[:80] if content else "返回空"


def _clock():
    return time.strftime("%H:%M:%S")


def _write(entry):
    with _lock:
        with open(_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def _sanitize(obj):
    """把图片 base64 换成占位符。视觉调用每次带整张页面 PNG，不换文件会有几十 MB。"""
    if isinstance(obj, dict):
        return {key: _sanitize(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(item) for item in obj]
    if isinstance(obj, str) and obj.startswith("data:image/"):
        return f"图片 base64 共 {len(obj)} 字符"
    return obj
