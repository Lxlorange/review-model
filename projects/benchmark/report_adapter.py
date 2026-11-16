"""Boundary between Review Agent report files and benchmark findings.

Review Agent does not run here. Change this adapter if its exported JSON changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED_FINDING_FIELDS = (
    "section", "dimension", "error_type", "problem_description",
    "suggested_correction",
)


def load_report(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".json":
        raise ValueError(f"L2 目前只接收 UTF-8 JSON 报告: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("findings"), list):
        raise ValueError(f"报告必须是含 findings 数组的 JSON 对象: {path}")
    findings = value["findings"]
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            raise ValueError(f"{path}: findings[{index}] 必须是对象")
        for key in REQUIRED_FINDING_FIELDS:
            if not isinstance(finding.get(key), str) or not finding[key].strip():
                raise ValueError(f"{path}: findings[{index}] 缺少非空字符串 {key}")
    return {"findings": findings}
