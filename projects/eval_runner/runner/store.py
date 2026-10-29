# -*- coding: utf-8 -*-
"""一次运行的落盘布局。

    <stamp>/
      metrics.json                     所有指标和结论
      report.html                      汇总页
      <模型>/<文档>.md                  审查报告
      <模型>/<文档>.trace.jsonl         逐次模型调用
      <模型>/<文档>.job.json            findings、耗时、token、错误
      _work/<模型>/<文档>/              reviewagent 自己的中间产物
"""

import json
from datetime import datetime
from pathlib import Path


def job_key(model_id, doc_id):
    """一次完整审查的 (模型, 文档) 主键。续跑和落盘都用它。"""
    return (model_id, doc_id)


class RunStore:
    def __init__(self, output_root, stamp=None):
        stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.root = Path(output_root) / stamp
        self.work = self.root / "_work"
        self.root.mkdir(parents=True, exist_ok=True)

    def model_dir(self, model_id):
        path = self.root / model_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def work_dir(self, model_id, doc_id):
        """交给 reviewagent 当 DATA_DIR 的工作目录。"""
        return self.work / model_id / doc_id

    def job_path(self, model_id, doc_id):
        return self.model_dir(model_id) / f"{doc_id}.job.json"

    def report_path(self, model_id, doc_id):
        return self.model_dir(model_id) / f"{doc_id}.md"

    def trace_path(self, model_id, doc_id):
        return self.model_dir(model_id) / f"{doc_id}.trace.jsonl"

    def load_jobs(self):
        """续跑时把已落盘的审查结果读回来，用于跳过已完成项并重算指标。"""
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
