"""Run three fixed model profiles on L0 and approved L2 documents."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .common import HERE, credential, digest_file, digest_json, output_root, path, read_jsonl, require_manifest, write_json
from .model import request
from .normalize import findings_of, l0_quality, material_of, parse_json
from .prepare import _meta, _user


def _profile_lock(folder: Path, profile: dict) -> None:
    lock = folder / "profile.json"
    expected = {"sha256": digest_json(profile), "model": profile["model"], "api_style": profile["api_style"]}
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"模型配置已变化，不能混入同一输出目录：{folder}")
    else:
        write_json(lock, expected)


def run_l0(config: dict, manifest: dict) -> None:
    out = output_root(config)
    rows = {}
    for row in read_jsonl(path(config["paths"]["test"])):
        sample_id = str(_meta(row).get("sample_id") or "")
        rows[sample_id] = row
    for model_id, profile in config["inference"]["models"].items():
        credential(profile)
        folder = out / "predictions" / "l0" / model_id
        _profile_lock(folder, profile)
        for index, item in enumerate(manifest["l0"], 1):
            sample_id = item["sample_id"]
            target = folder / f"{sample_id}.json"
            if target.exists():
                previous = json.loads(target.read_text(encoding="utf-8"))
                if previous.get("status") == "completed":
                    continue
            user = _user(rows[sample_id])
            if digest_json(user) != item["input_sha256"]:
                raise ValueError(f"输入已变化：{sample_id}")
            record = {
                "layer": "l0", "unit_id": sample_id, "model_id": model_id,
                "requested_model": profile["model"], "status": "failed", "error": "",
                "raw": "", "actual_model": "", "usage": {}, "latency_seconds": None,
                "answer": {}, "findings": [], "quality": {},
            }
            try:
                response = request(profile, [{"role": "user", "content": user}])
                answer = parse_json(response["content"])
                record.update({
                    "status": "completed", "raw": response["content"],
                    "actual_model": response["actual_model"], "usage": response["usage"],
                    "latency_seconds": response["latency_seconds"], "answer": answer or {},
                    "findings": findings_of(answer, "l0", item["skill_id"]),
                    "quality": l0_quality(answer, material_of(user)),
                })
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            write_json(target, record)
            if index % 50 == 0:
                print(f"L0 {model_id}: {index}/{len(manifest['l0'])}", flush=True)
            gap = float(config["inference"].get("request_gap_seconds") or 0)
            if gap:
                time.sleep(gap)


def _agent_snapshot(config: dict) -> Path:
    source = path(config["paths"]["agent_source"])
    target = output_root(config) / "agent_snapshot"
    if not target.exists():
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "input", "tasks", "reports", "sessions", "uploads", ".env"
        ))
        (target / ".env").write_text("", encoding="utf-8")
    return target


def _source_document(source_text: Path, doc_id: str) -> str:
    for suffix in (".pdf", ".docx", ".doc"):
        candidate = source_text.parent / (doc_id + suffix)
        if candidate.is_file():
            return str(candidate)
    return ""


def _agent_env(config: dict, profile: dict, work_dir: Path) -> dict:
    env = os.environ.copy()
    env.update({
        "API_BASE_URL": profile["base_url"], "API_KEYS": credential(profile),
        "MODEL_NAME": profile["model"], "MODEL_API_STYLE": profile["api_style"],
        "MODEL_MAX_TOKENS": str(config["agent"]["max_output_tokens"]),
        "MODEL_CONTEXT_TOKENS": str(config["agent"]["context_tokens"]),
        "MODEL_OUTPUT_RESERVE": str(config["agent"]["reserve_tokens"]),
        "MODEL_TIMEOUT_S": str(profile.get("timeout_seconds") or config["agent"]["timeout_seconds"]),
        "API_TIMEOUT_S": str(profile.get("timeout_seconds") or config["agent"]["timeout_seconds"]),
        "MODEL_EXTRA_BODY": json.dumps(profile.get("extra_body") or {}, ensure_ascii=False),
        "MODEL_EXTRA_HEADERS": json.dumps(profile.get("extra_headers") or {}, ensure_ascii=False),
        "DATA_DIR": str(work_dir), "FORWARD_TARGET_URL": "", "PYTHONIOENCODING": "utf-8",
    })
    env.update({str(key): str(value) for key, value in config["agent"].get("environment", {}).items()})
    return env


def run_l2(config: dict, manifest: dict) -> None:
    if not config["agent"].get("enabled", True):
        return
    out = output_root(config)
    approval_path = out / "annotations" / "l2_approval.jsonl"
    approvals = list(read_jsonl(approval_path))
    approved = [row for row in approvals if row.get("approved") is True and row.get("leakage_review") == "clear"]
    allowed = set(manifest["l2_candidate_doc_ids"])
    if any(row.get("doc_id") not in allowed for row in approvals):
        raise ValueError("l2_approval 出现 manifest 外的文档")
    if not approved:
        print("L2 尚无人工确认无泄漏的文档；跳过整篇 Agent。", flush=True)
        return
    snapshot = _agent_snapshot(config)
    for model_id, profile in config["inference"]["models"].items():
        credential(profile)
        folder = out / "predictions" / "l2" / model_id
        _profile_lock(folder, profile)
        for item in approved:
            doc_id = item["doc_id"]
            source = Path(item["source_text"])
            if digest_file(source) != item["source_sha256"]:
                raise ValueError(f"整篇输入已变化：{doc_id}")
            work = folder / doc_id
            target = work / "prediction.json"
            if target.exists() and json.loads(target.read_text(encoding="utf-8")).get("status") == "completed":
                continue
            work.mkdir(parents=True, exist_ok=True)
            spec = {
                "job_id": uuid.uuid4().hex, "agent_source": str(snapshot),
                "source_text": str(source), "source_document": _source_document(source, doc_id),
                "num_runs": config["agent"]["num_runs"], "result_path": str(work / "agent_result.json"),
            }
            write_json(work / "spec.json", spec)
            started = time.perf_counter()
            with (work / "run.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    [sys.executable, str(HERE / "agent_worker.py"), str(work / "spec.json")],
                    cwd=snapshot, env=_agent_env(config, profile, work / "agent_data"),
                    stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            agent_result = json.loads((work / "agent_result.json").read_text(encoding="utf-8")) if (work / "agent_result.json").exists() else {}
            report = Path(agent_result["report_path"]) if agent_result.get("report_path") else None
            if report and report.is_file():
                shutil.copy2(report, work / "report.md")
            status = "completed" if proc.returncode == 0 and agent_result.get("status") == "completed" and (work / "report.md").exists() else "failed"
            write_json(target, {
                "layer": "l2", "unit_id": doc_id, "model_id": model_id,
                "requested_model": profile["model"], "status": status,
                "error": agent_result.get("error") or (f"worker exit={proc.returncode}" if status != "completed" else ""),
                "actual_model": "", "usage": agent_result.get("usage") or {},
                "latency_seconds": round(time.perf_counter() - started, 3),
                "findings": findings_of(agent_result, "l2"),
                "raw_result_path": str(work / "agent_result.json"),
                "report_path": str(work / "report.md") if (work / "report.md").exists() else "",
            })
            print(f"L2 {model_id} {doc_id}: {status}", flush=True)


def run(config: dict) -> None:
    manifest = require_manifest(config)
    run_l0(config, manifest)
    run_l2(config, manifest)
