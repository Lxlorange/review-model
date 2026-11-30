# -*- coding: utf-8 -*-
"""按候选模型拉起生产审查进程。"""

import json
import hashlib
import os
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .store import job_key

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_JOB = Path(__file__).resolve().parent / "agent_job.py"


def _promote(src, dst):
    if not src or not Path(src).is_file():
        return ""
    shutil.move(src, dst)
    return str(dst)


def review_document(endpoint, doc, num_runs, store):
    started = time.perf_counter()
    model_id = endpoint["id"]
    data_dir = store.work_dir(model_id, doc.doc_id)
    data_dir.mkdir(parents=True, exist_ok=True)
    result_path = data_dir / "result.json"
    spec_path = data_dir / "spec.json"
    log_path = data_dir / "run.log"
    input_text = Path(doc.path).read_text(encoding="utf-8")
    spec = {
        "job_id": uuid.uuid4().hex,
        "file_name": f"{doc.doc_id}.txt",
        "file_content": input_text,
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
    env["MODEL_MAX_TOKENS"] = str(endpoint["max_tokens"])
    env["MODEL_CONTEXT_TOKENS"] = str(endpoint["context_tokens"])
    env["MODEL_OUTPUT_RESERVE"] = str(endpoint["reserve_tokens"])
    env["API_TIMEOUT_S"] = str(endpoint["timeout"])
    env["TRACE_CONSOLE"] = "1"
    env["MODEL_EXTRA_BODY"] = json.dumps(endpoint["extra"], ensure_ascii=False) if endpoint["extra"] else ""
    # 基准测试模式：默认关闭思考模式（Qwen 模板参数），显著缩短单次调用耗时
    env["MODEL_CHAT_TEMPLATE_KWARGS"] = json.dumps(
        {"enable_thinking": False}, ensure_ascii=False
    )
    env["MODEL_API_STYLE"] = endpoint["api_style"]
    env["MODEL_TIMEOUT_S"] = str(endpoint["timeout"])
    env["MODEL_EXTRA_HEADERS"] = json.dumps(endpoint["extra_headers"], ensure_ascii=False) if endpoint["extra_headers"] else ""

    print(f"开始 {model_id}  {doc.doc_id}", flush=True)
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(AGENT_JOB), str(spec_path)],
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)
        proc.wait()

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        payload = {"status": "failed", "error": f"进程退出码 {proc.returncode}，没有写出结果", "findings": []}
    except json.JSONDecodeError:
        payload = {"status": "failed", "error": "结果不是合法 JSON", "findings": []}
    if proc.returncode != 0 and not payload.get("error"):
        payload["error"] = f"进程退出码 {proc.returncode}，详见 {data_dir}/run.log"

    findings = payload.get("findings") or []
    usage = payload.get("usage") or {}
    print(f"结束 {model_id}  {doc.doc_id}  {payload.get('status')}  发现 {len(findings)} 条", flush=True)
    return {
        "doc_id": doc.doc_id,
        "model_id": model_id,
        "input_sha256": hashlib.sha256(input_text.encode("utf-8")).hexdigest(),
        "status": payload.get("status") or "",
        "findings": findings if isinstance(findings, list) else [],
        "skills_requested": payload.get("skills_requested") or [],
        "tools": payload.get("tools") or [],
        "thinking_leaked": bool(payload.get("thinking_leaked")),
        "latency_s": round(time.perf_counter() - started, 3),
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        },
        "error": payload.get("error") or "",
        "parsed": payload.get("status") == "completed" and not payload.get("error"),
        "report_path": _promote(payload.get("report_path"), store.report_path(model_id, doc.doc_id)),
        "trace_path": _promote(payload.get("trace_path"), store.trace_path(model_id, doc.doc_id)),
        "work_dir": str(data_dir),
    }


def run_all(endpoints, documents, num_runs, store, workers, skip=None, exporter=None):
    skip = skip or set()
    jobs = []
    export_errors = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = []
        for doc in documents:
            for endpoint in endpoints:
                if job_key(endpoint["id"], doc.doc_id) in skip:
                    continue
                futures.append(pool.submit(review_document, endpoint, doc, num_runs, store))
        for future in as_completed(futures):
            job = future.result()
            store.save_job(job)
            jobs.append(job)
            if exporter and job.get("parsed"):
                try:
                    exporter.export(job)
                except (ValueError, OSError) as exc:
                    export_errors.append(str(exc))
                    print(f"L2 导出失败 {job['doc_id']}: {exc}", flush=True)
    if export_errors:
        raise ValueError(f"{len(export_errors)} 份 L2 报告未能导出，详情见上方错误")
    return jobs
