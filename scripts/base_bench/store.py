# -*- coding: utf-8 -*-
"""按模型、文档、Skill 分目录落盘。"""

import json
from datetime import datetime
from pathlib import Path


def job_key(model_id, doc_id, skill):
    """一次审查任务的 (模型, 文档, Skill) 主键；续跑跳过与落盘路径共用，避免字段漂移。"""
    return (model_id, doc_id, skill)


class RunStore:
    def __init__(self, output_root, stamp=None):
        stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.root = Path(output_root) / stamp
        self.root.mkdir(parents=True, exist_ok=True)

    def write_json(self, relative, payload):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def job_path(self, model_id, doc_id, skill):
        return self.root / "by_model" / model_id / doc_id / f"{skill}.json"

    def load_jobs(self):
        """续跑时把已落盘的请求结果读回来，用于跳过已完成项并重算指标。"""
        jobs = []
        for path in self.root.glob("by_model/*/*/*.json"):
            try:
                jobs.append(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        return jobs

    def save_job(self, job):
        path = self.job_path(job["model_id"], job["doc_id"], job["skill"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_document_view(self, doc_id, jobs):
        by_model = {}
        for job in jobs:
            by_model.setdefault(job["model_id"], {})[job["skill"]] = {
                "findings": job["findings"],
                "error": job["error"],
                "parsed": job["parsed"],
            }
        return self.write_json(Path("by_document") / f"{doc_id}.json", by_model)

    def save_html(self, html):
        path = self.root / "report.html"
        path.write_text(html, encoding="utf-8")
        return path
