"""轻量过程轨迹：按阶段追加 JSONL，不改动模型调用。"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


class Trace:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.step = 0

    def write(self, stage: str, **fields: Any) -> int:
        self.step += 1
        record = {"step": self.step, "stage": stage,
                  "at": datetime.now().isoformat(), **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=_serialize) + "\n")
        return self.step


def _serialize(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported trace value: {type(value).__name__}")
