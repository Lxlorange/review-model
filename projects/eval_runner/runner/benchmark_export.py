# -*- coding: utf-8 -*-
"""将已完成的 Review Agent job 导出为 L2 的文档级输入。"""

import json
import os
import re
import tempfile
from pathlib import Path


FIELD_MAP = {
    "section": "chapter",
    "dimension": "skill_used",
    "error_type": "error_type",
    "problem_description": "problem",
    "suggested_correction": "suggestion",
}
ROLES = {"base", "lora", "dsv4f"}


def _required_text(finding, source, doc_id, index, target):
    value = finding.get(source)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{doc_id}: findings[{index}] 缺少 {source}，无法导出 L2 字段 {target}")
    value = value.strip()
    if source == "skill_used" and value in {"auto_extracted", "unknown"}:
        raise ValueError(f"{doc_id}: findings[{index}] 的 skill_used 没有具体审查维度")
    return value


def normalize_job(job, role):
    if role not in ROLES:
        raise ValueError(f"无效的 benchmark 角色: {role}")
    if job.get("status") != "completed" or not job.get("parsed") or job.get("error"):
        raise ValueError(f"{job.get('doc_id')}: 仅能导出成功完成的审查 job")
    if not job.get("report_path") or not Path(job["report_path"]).is_file():
        raise ValueError(f"{job.get('doc_id')}: 审查报告文件不存在，不能导出 L2")
    digest = job.get("input_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{job.get('doc_id')}: 缺少输入 TXT 的 SHA-256，不能导出 L2")
    findings = job.get("findings")
    if not isinstance(findings, list):
        raise ValueError(f"{job.get('doc_id')}: job.findings 必须是数组")
    output = []
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            raise ValueError(f"{job.get('doc_id')}: findings[{index}] 必须是对象")
        mapped = {target: _required_text(finding, source, job.get("doc_id"), index, target)
                  for target, source in FIELD_MAP.items()}
        for source in ("original_text", "rule_ref", "review_confidence", "review_note"):
            if isinstance(finding.get(source), str) and finding[source].strip():
                mapped[source] = finding[source].strip()
        output.append(mapped)
    return {
        "document_id": job["doc_id"],
        "model_role": role,
        "model_id": job["model_id"],
        "input_sha256": digest,
        "source_report": job.get("report_path", ""),
        "findings": output,
    }


class BenchmarkExporter:
    def __init__(self, root, role):
        self.root = Path(root)
        if not self.root.is_absolute():
            raise ValueError("benchmark_export_root 必须是绝对路径")
        if role not in ROLES:
            raise ValueError(f"无效的 benchmark 角色: {role}")
        self.role = role
        self.folder = self.root / f"{role}_review"

    def export(self, job):
        doc_id = job.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id or Path(doc_id).name != doc_id or doc_id in {".", ".."}:
            raise ValueError(f"无效的 doc_id: {doc_id!r}")
        payload = normalize_job(job, self.role)
        target = self.folder / f"{doc_id}.json"
        for peer in ROLES - {self.role}:
            peer_path = self.root / f"{peer}_review" / f"{doc_id}.json"
            if peer_path.exists():
                other = json.loads(peer_path.read_text(encoding="utf-8"))
                if other.get("input_sha256") != payload["input_sha256"]:
                    raise ValueError(f"{doc_id}: {self.role} 与 {peer} 的输入 TXT 不同")
        self.folder.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if json.loads(target.read_text(encoding="utf-8")) != payload:
                raise ValueError(f"L2 导出文件已存在且来自不同运行: {target}；请改用新的 benchmark_export_root")
            return target
        fd, temporary = tempfile.mkstemp(prefix=f".{doc_id}.", suffix=".tmp", dir=self.folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            # Linux 下原子创建，且并发运行也不能覆盖已存在的报告。
            try:
                os.link(temporary, target)
            except FileExistsError as exc:
                raise ValueError(f"L2 导出文件已存在: {target}") from exc
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return target
