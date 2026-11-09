"""Validate SFT splits and bind a training run to their exact contents."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Scan:
    summary: dict
    sample_ids: set[str]
    prompt_hashes: set[str]
    job_ids: set[str]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect(path, split):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {split} 数据：{path}")
    families = Counter()
    meta_splits = Counter()
    sample_ids = set()
    prompt_hashes = set()
    job_ids = set()
    rows = 0
    allowed_splits = {split, "accept"} if split == "test" else {split}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row["messages"]
            if len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
                raise ValueError(f"{path}:{line_number} 必须是 user/assistant 两条消息")
            prompt, answer_text = (m["content"] for m in messages)
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer_text, str) or not answer_text.strip():
                raise ValueError(f"{path}:{line_number} 消息内容必须是非空字符串")
            answer = json.loads(answer_text)
            if not isinstance(answer, dict) or not isinstance(answer.get("checks"), list) or not isinstance(answer.get("findings"), list):
                raise ValueError(f"{path}:{line_number} 助手答案缺少 checks/findings 数组")
            meta = json.loads(row["meta"])
            if not isinstance(meta, dict):
                raise ValueError(f"{path}:{line_number} meta 必须是 JSON 对象")
            actual_split = meta.get("split")
            if actual_split not in allowed_splits:
                raise ValueError(f"{path}:{line_number} meta.split={actual_split!r}，应属于 {sorted(allowed_splits)}")
            sample_id = meta["sample_id"]
            job_id = meta["job_id"]
            if not sample_id or not job_id:
                raise ValueError(f"{path}:{line_number} 缺少 sample_id 或 job_id")
            if sample_id in sample_ids:
                raise ValueError(f"{path}:{line_number} 重复 sample_id：{sample_id}")
            if any(m.get("reasoning_content") or "<think>" in m["content"] for m in messages):
                raise ValueError(f"{path}:{line_number} 含思考内容")
            sample_ids.add(sample_id)
            job_ids.add(job_id)
            prompt_hashes.add(hashlib.sha256(prompt.encode("utf-8")).hexdigest())
            families[str(meta.get("task_family") or "未标")] += 1
            meta_splits[actual_split] += 1
            rows += 1
    if rows == 0:
        raise ValueError(f"{path} 是空数据集")
    return Scan(
        summary={"path": str(path), "sha256": sha256(path), "rows": rows,
                 "families": dict(families), "meta_splits": dict(meta_splits)},
        sample_ids=sample_ids, prompt_hashes=prompt_hashes, job_ids=job_ids,
    )


def check_splits(scans):
    names = list(scans)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            for label, attr in (("sample_id", "sample_ids"), ("输入", "prompt_hashes"), ("文档", "job_ids")):
                shared = getattr(scans[left], attr) & getattr(scans[right], attr)
                if shared:
                    raise ValueError(f"{left}/{right} 存在跨划分重复{label}：{len(shared)} 个")


def manifest(scans, config, files):
    return {
        "config": config,
        "datasets": {name: scan.summary for name, scan in scans.items()},
        "files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in files.items()},
    }


def verify_manifest(path, config):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record["config"] != config:
        raise ValueError("训练配置与冻结记录不同，请重新运行 prepare")
    for name, entry in record["files"].items():
        file_path = Path(entry["path"])
        if not file_path.is_file() or sha256(file_path) != entry["sha256"]:
            raise ValueError(f"冻结后文件已变化：{name} ({file_path})")
    return record
