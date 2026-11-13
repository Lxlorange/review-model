"""Configuration and durable file IO. No API credentials enter saved manifests."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def path(value: str) -> Path:
    item = Path(value)
    return item if item.is_absolute() else ROOT / item


def load_config() -> dict:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    if not config.get("version") or not config.get("paths"):
        raise ValueError("config.json 缺少 version 或 paths")
    if set(config["inference"]["models"]) != {"base", "sft", "dsv4f"}:
        raise ValueError("必须配置 base、sft、dsv4f 三个模型")
    for name, model in config["inference"]["models"].items():
        if model.get("api_style") not in {"chat", "responses"}:
            raise ValueError(f"{name}.api_style 必须为 chat 或 responses")
        if not all(model.get(key) for key in ("base_url", "model", "api_key_env")):
            raise ValueError(f"{name} 缺少端点、模型或密钥变量名")
    metrics = config["metrics"]
    if (metrics.get("lambda"), metrics.get("alpha"), metrics.get("beta")) != (1.0, 0.15, 100.0):
        raise ValueError("论文原式 CMCS 参数必须固定为 lambda=1、alpha=0.15、beta=100")
    return config


def output_root(config: dict) -> Path:
    return path(config["paths"]["output"]) / config["version"]


def load_env() -> None:
    source = HERE / ".env"
    if not source.is_file():
        return
    for raw in source.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def credential(model: dict) -> str:
    name = model["api_key_env"]
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"缺少 {name}；在 projects/benchmark/.env 或运行环境中配置")
    return value


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(source: Path) -> str:
    sha = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def digest_tree(source: Path) -> str:
    files = []
    for item in source.rglob("*"):
        if item.is_file() and not any(part in {"__pycache__", "input", "tasks", "reports", "sessions", "uploads"} for part in item.relative_to(source).parts) and item.name != ".env" and item.suffix != ".pyc":
            files.append((item.relative_to(source).as_posix(), digest_file(item)))
    return digest_json(sorted(files))


def digest_json(value: object) -> str:
    return digest_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def read_jsonl(source: Path):
    with source.open("r", encoding="utf-8-sig") as handle:
        for number, raw in enumerate(handle, 1):
            if raw.strip():
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{source}:{number} JSON 无效") from exc


def write_json(target: Path, value: object) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def write_jsonl(target: Path, rows) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(target)


def write_once_jsonl(target: Path, rows) -> None:
    if not target.exists():
        write_jsonl(target, rows)


def require_manifest(config: dict) -> dict:
    source = output_root(config) / "manifest.json"
    if not source.is_file():
        raise FileNotFoundError(f"先运行 prepare：{source}")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("version") != config["version"]:
        raise ValueError("manifest 与当前 version 不一致")
    if manifest.get("config_sha256") != digest_json(config):
        raise ValueError("配置已变化；请新建 benchmark version 并重新 prepare")
    if manifest.get("agent_source_sha256") != digest_tree(path(config["paths"]["agent_source"])):
        raise ValueError("Review Agent 源码或 Skill 已变化；请新建 benchmark version")
    for key in ("test", "train", "dev", "documents"):
        if digest_file(path(config["paths"][key])) != manifest["sources"][key]["sha256"]:
            raise ValueError(f"{key} 数据已变化；请新建 benchmark version 并重新 prepare")
    return manifest
