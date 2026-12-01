# -*- coding: utf-8 -*-
"""一次运行的文件布局：<stamp>/<模型>/<文档>.md + .job.json + .trace.jsonl，中间产物在 _work/。"""

import json
from datetime import datetime
from pathlib import Path


def job_key(model_id, doc_id):
    return (model_id, doc_id)


class RunStore:
    def __init__(self, output_root, stamp=None):
        stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.root = Path(output_root) / stamp
        self.output_root = Path(output_root)
        self.work = self.root / "_work"
        self.root.mkdir(parents=True, exist_ok=True)

    def model_dir(self, model_id):
        path = self.root / model_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def work_dir(self, model_id, doc_id):
        return self.work / model_id / doc_id

    def job_path(self, model_id, doc_id):
        return self.model_dir(model_id) / f"{doc_id}.job.json"

    def report_path(self, model_id, doc_id):
        return self.model_dir(model_id) / f"{doc_id}.md"

    def trace_path(self, model_id, doc_id):
        return self.model_dir(model_id) / f"{doc_id}.trace.jsonl"

    def load_jobs(self):
        jobs = []
        for path in self.root.glob("*/*.job.json"):
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        return jobs

    def save_job(self, job):
        path = self.job_path(job["model_id"], job["doc_id"])
        path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def write_json(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_html(self, html):
        path = self.root / "report.html"
        path.write_text(html, encoding="utf-8")
        return path
