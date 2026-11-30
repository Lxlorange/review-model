"""Shared configuration and line-oriented I/O for L1."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


CONFIG_FILE = Path(__file__).with_name("config.json")
ROOT = Path(__file__).resolve().parents[2]


def settings() -> dict[str, Any]:
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    for key in ("l1", "judge", "metrics"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"benchmark/config.json 缺少 {key} 对象")
    return config


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def prediction_run_dir(config: dict[str, Any]) -> Path:
    """Create a fresh timestamped run, or explicitly resume one."""
    root = resolve_path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    resume = config.get("resume_run_dir")
    if resume:
        path = resolve_path(resume)
        if path.parent != root or not path.is_dir():
            raise ValueError("eval_resume_run_dir 必须是 predict_output_dir 下已有的运行目录")
        return path
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%y%m%d%H%M")
    for number in range(1, 1000):
        name = f"pred_{stamp}" if number == 1 else f"pred_{stamp}_{number:02d}"
        path = root / name
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"同一分钟内运行目录过多: {root}")


def read_env(name: str) -> str:
    import os

    if os.environ.get(name):
        return os.environ[name]
    path = CONFIG_FILE.with_name(".env")
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip('"\'')
    return ""


def fingerprint(config: dict[str, Any]) -> str:
    fields = {key: config[key] for key in (
        "test_files", "model_name_or_path", "adapter_name_or_path",
        "max_model_len", "max_output_tokens",
    )}
    fields["test_sha256"] = [
        hashlib.sha256(resolve_path(path).read_bytes()).hexdigest()
        for path in config["test_files"]
    ]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def load_inputs(paths: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按配置顺序读取多个 JSONL；sample_id 跨文件唯一。"""
    rows: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in paths:
        path = resolve_path(value)
        if not path.is_file():
            raise FileNotFoundError(f"L1 输入不存在: {path}")
        start = len(rows)
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = row.get("messages")
                if not isinstance(messages, list) or len(messages) != 2:
                    raise ValueError(f"{path}:{line_number}: 需要 user/assistant 两条消息")
                user, assistant = messages
                if user.get("role") != "user" or assistant.get("role") != "assistant":
                    raise ValueError(f"{path}:{line_number}: 消息角色不正确")
                if not isinstance(user.get("content"), str) or not isinstance(assistant.get("content"), str):
                    raise ValueError(f"{path}:{line_number}: 消息内容必须为字符串")
                meta = row.get("meta") or {}
                if isinstance(meta, str):
                    meta = json.loads(meta)
                if not isinstance(meta, dict):
                    raise ValueError(f"{path}:{line_number}: meta 必须为对象")
                raw_id = meta.get("sample_id")
                sample_id = str(raw_id if raw_id is not None else f"line-{line_number}")
                if sample_id in seen:
                    raise ValueError(f"重复 sample_id: {sample_id}")
                seen.add(sample_id)
                rows.append({"sample_id": sample_id, "source_file": str(path),
                             "source_line": line_number,
                             "prompt": user["content"], "gt": assistant["content"],
                             "meta": meta})
        files.append({
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(rows) - start,
        })
    if not rows:
        raise ValueError("L1 输入为空")
    return rows, files


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)