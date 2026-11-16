"""Shared configuration and line-oriented I/O for both commands."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


CONFIG_FILE = Path(__file__).with_name("config.json")
TRAIN_CONFIG_FILE = Path(__file__).resolve().parents[1] / "train" / "config.json"


def settings() -> dict[str, Any]:
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    train = json.loads(TRAIN_CONFIG_FILE.read_text(encoding="utf-8"))
    config.update({
        "model_name_or_path": train.get("model_name_or_path"),
        "adapter_name_or_path": train.get("adapter_name_or_path"),
        "gpu_ids": train.get("eval_gpu_ids"),
        "max_model_len": train.get("eval_max_model_len"),
        "max_output_tokens": train.get("eval_max_output_tokens"),
        "gpu_memory_utilization": train.get("eval_gpu_memory_utilization"),
        "output_root": train.get("predict_output_dir"),
        "resume_run_dir": train.get("eval_resume_run_dir"),
    })
    for key in ("test_file", "output_root", "model_name_or_path", "adapter_name_or_path"):
        if not config.get(key):
            raise ValueError(f"train/config.json 或 benchmark/config.json 缺少 {key}")
    for key in ("max_model_len", "max_output_tokens", "gpu_memory_utilization"):
        if config.get(key) is None:
            raise ValueError(f"train/config.json 缺少 eval_{key}")
    return config


def prediction_run_dir(config: dict[str, Any]) -> Path:
    """Create a fresh timestamped run, or explicitly resume one."""
    root = Path(config["output_root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    resume = config.get("resume_run_dir")
    if resume:
        path = Path(resume).resolve()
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
    test_hash = hashlib.sha256(Path(config["test_file"]).read_bytes()).hexdigest()
    fields = {key: config[key] for key in (
        "test_file", "model_name_or_path", "adapter_name_or_path",
        "max_model_len", "max_output_tokens",
    )}
    fields["test_sha256"] = test_hash
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def load_test(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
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
            rows.append({"sample_id": sample_id, "source_line": line_number,
                         "prompt": user["content"], "gt": assistant["content"],
                         "meta": meta})
    if not rows:
        raise ValueError(f"空 test 集: {path}")
    return rows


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
