# -*- coding: utf-8 -*-
"""按模型、文档、Skill 分目录落盘。"""

import json
from datetime import datetime
from pathlib import Path


class RunStore:
    def __init__(self, output_root):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.root = Path(output_root) / stamp
        self.root.mkdir(parents=True, exist_ok=True)

    def write_json(self, relative, payload):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_job(self, job):
        relative = Path("by_model") / job["model_id"] / job["doc_id"] / f"{job['skill']}.json"
        return self.write_json(relative, job)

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
