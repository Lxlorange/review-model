# -*- coding: utf-8 -*-
"""按候选模型拉起生产审查进程。每个进程只看到自己的文本模型，视觉模型来自 .env。"""

import json
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .store import job_key

ROOT = Path(__file__).resolve().parents[2]
AGENT_JOB = Path(__file__).resolve().parent / "agent_job.py"


def _siblings(doc):
    folder = Path(doc.path).parent
    pdf = folder / f"{doc.doc_id}.pdf"
    for suffix in (".docx", ".doc"):
        word = folder / f"{doc.doc_id}{suffix}"
        if word.is_file():
            return (str(pdf) if pdf.is_file() else str(word)), str(word)
    if pdf.is_file():
        return str(pdf), None
    return None, None


def review_document(endpoint, doc, num_runs, work_dir):
    """一篇文档、一个文本模型，走完整的生产审查。"""
    started = time.perf_counter()
    data_dir = Path(work_dir) / endpoint["id"] / doc.doc_id
    data_dir.mkdir(parents=True, exist_ok=True)
    result_path = data_dir / "result.json"
    spec_path = data_dir / "spec.json"
    log_path = data_dir / "run.log"
    doc_path, location_doc_path = _siblings(doc)
    spec = {
        "job_id": uuid.uuid4().hex,
        "file_name": f"{doc.doc_id}.txt",
        "file_content": Path(doc.path).read_text(encoding="utf-8", errors="replace"),
        "doc_path": doc_path,
        "location_doc_path": location_doc_path,
        "num_runs": num_runs,
        "data_dir": str(data_dir),
        "result_path": str(result_path),
    }
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    env = os.environ.copy()
    env["MODEL_NAME"] = endpoint["model"]
    env["API_BASE_URL"] = endpoint["base_url"]
    env["API_KEYS"] = endpoint["api_key"]
    env["DATA_DIR"] = str(data_dir)
    env["MODEL_ENABLE_THINKING"] = ""
    env["FORWARD_TARGET_URL"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    extra = endpoint.get("extra") or {}
    env["MODEL_EXTRA_BODY"] = json.dumps(extra, ensure_ascii=False) if extra else ""
    print(f"开始 {endpoint['id']}  {doc.doc_id}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, str(AGENT_JOB), str(spec_path)],
            cwd=str(ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result_path.is_file():
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {"status": "failed", "error": "结果不是合法 JSON", "findings": []}
    else:
        payload = {"status": "failed", "error": f"进程退出码 {proc.returncode}，没有写出结果", "findings": []}
    if proc.returncode != 0 and not payload.get("error"):
        payload["error"] = f"进程退出码 {proc.returncode}，详见 {log_path.name}"
    findings = payload.get("findings") or []
    usage = payload.get("usage") or {}
    print(
        f"结束 {endpoint['id']}  {doc.doc_id}  {payload.get('status')}  发现 {len(findings)} 条",
        flush=True,
    )
    return {
        "doc_id": doc.doc_id,
        "model_id": endpoint["id"],
        "findings": findings if isinstance(findings, list) else [],
        "skills_requested": payload.get("skills_requested") or [],
        "tools": payload.get("tools") or [],
        "thinking_leaked": bool(payload.get("thinking_leaked")),
        "latency_s": round(time.perf_counter() - started, 3),
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "vl_tokens": int(usage.get("vl_tokens") or 0),
        },
        "error": payload.get("error") or "",
        "parsed": payload.get("status") == "completed" and not payload.get("error"),
        "location_note": payload.get("location_note") or "",
        "report_path": payload.get("report_path") or "",
    }


def run_all(endpoints, documents, num_runs, work_dir, workers, skip=None):
    """文档 × 模型 并发。skip 里是已经成功的 (模型, 文档)。"""
    skip = skip or set()
    jobs = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = []
        for doc in documents:
            for endpoint in endpoints:
                if job_key(endpoint["id"], doc.doc_id) in skip:
                    continue
                futures.append(pool.submit(review_document, endpoint, doc, num_runs, work_dir))
        for future in as_completed(futures):
            jobs.append(future.result())
    return jobs
