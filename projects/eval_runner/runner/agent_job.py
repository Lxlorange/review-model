# -*- coding: utf-8 -*-
"""跑一遍 scripts/reviewagent 里的生产审查。由 run.py 配好环境后再启动。"""

import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "reviewagent" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SKILL_RE = re.compile(r"(?:0[1-9]|1[0-4])_[a-z0-9_]+")


def _pdf_to_docx(pdf_path, out_dir):
    """生产定位只接受 docx/doc。送审文件是 pdf 时，用 LibreOffice 转一份给定位。"""
    from core.doc_verifier import _find_libreoffice

    lo = _find_libreoffice()
    if not lo:
        return None, "未找到 LibreOffice，字符定位未运行"
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = out_dir / "lo_profile"
    profile.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            lo,
            f"-env:UserInstallation={profile.resolve().as_uri()}",
            "--headless",
            "--norestore",
            "--convert-to",
            "docx",
            "--outdir",
            str(out_dir),
            pdf_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    expected = out_dir / (Path(pdf_path).stem + ".docx")
    if expected.is_file():
        return str(expected), "已用 LibreOffice 把 pdf 转成 docx，再做字符定位"
    tail = (proc.stderr or proc.stdout or "").strip()[-400:]
    return None, f"LibreOffice 未生成 docx：{tail}"


def _skills_from_args(raw, skills):
    if raw is None:
        return
    if not isinstance(raw, str):
        raw = json.dumps(raw, ensure_ascii=False)
    skills.update(SKILL_RE.findall(raw))


def _walk(node, tools, skills, leak):
    if isinstance(node, dict):
        name = node.get("tool_name")
        if isinstance(name, str) and name:
            tools.append(name)
            _skills_from_args(node.get("tool_arguments"), skills)
        function = node.get("function")
        if isinstance(function, dict) and function.get("name"):
            tools.append(function["name"])
            _skills_from_args(function.get("arguments"), skills)
        reasoning = node.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            leak[0] = True
        content = node.get("content")
        if isinstance(content, str) and "<think>" in content:
            leak[0] = True
        for value in node.values():
            _walk(value, tools, skills, leak)
    elif isinstance(node, list):
        for item in node:
            _walk(item, tools, skills, leak)


def _scan(data_dir, job_id):
    tools = []
    skills = set()
    leak = [False]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "vl_tokens": 0}
    tasks = Path(data_dir) / "tasks"
    if not tasks.is_dir():
        return tools, sorted(skills), leak[0], usage
    for path in tasks.glob(f"{job_id}*"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if path.name == f"{job_id}_trajectory.json":
            total = data.get("total_usage") or {}
            vl = data.get("vl_usage") or {}
            usage = {
                "prompt_tokens": int(total.get("prompt_tokens") or 0),
                "completion_tokens": int(total.get("completion_tokens") or 0),
                "vl_tokens": int(vl.get("total_tokens") or 0),
            }
        _walk(data, tools, skills, leak)
    return tools, sorted(skills), leak[0], usage


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result_path = Path(spec["result_path"])
    out = {
        "status": "failed",
        "error": "",
        "findings": [],
        "tools": [],
        "skills_requested": [],
        "thinking_leaked": False,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "vl_tokens": 0},
        "location_note": "",
        "report_path": "",
        # 逐次模型调用的 trace，由 reviewagent 的 core/trace.py 写入（DATA_DIR/traces）。
        "trace_path": str(Path(spec["data_dir"]) / "traces" / f"{spec['job_id']}.jsonl"),
    }
    try:
        doc_path = spec.get("doc_path") or None
        location = spec.get("location_doc_path") or None
        if location:
            out["location_note"] = "使用同名 docx/doc 做字符定位"
        elif doc_path and str(doc_path).lower().endswith(".pdf"):
            converted, note = _pdf_to_docx(doc_path, Path(spec["data_dir"]) / "location_docx")
            location = converted
            out["location_note"] = note
        else:
            out["location_note"] = "没有 pdf 或 docx，字符定位未运行"

        from api.main import _load_task, run_external_review_sync

        run_external_review_sync(
            spec["job_id"],
            spec["file_name"],
            spec["file_content"],
            doc_path=doc_path,
            location_doc_path=location,
            num_runs=int(spec.get("num_runs") or 2),
        )
        task = _load_task(spec["job_id"]) or {}
        findings = (task.get("result") or {}).get("issues") or []
        tools, skills, leaked, usage = _scan(spec["data_dir"], spec["job_id"])
        if not usage["prompt_tokens"]:
            usage["prompt_tokens"] = int(task.get("llm_tokens") or 0)
            usage["vl_tokens"] = int(task.get("vl_tokens") or 0)
        error = task.get("error") or ""
        status = task.get("status") or "failed"
        if status != "completed" and not error:
            error = "审查未完成"
        out.update(
            {
                "status": status,
                "error": error,
                "findings": findings if isinstance(findings, list) else [],
                "tools": tools,
                "skills_requested": skills,
                "thinking_leaked": leaked,
                "usage": usage,
                "report_path": task.get("report_path") or "",
            }
        )
    except Exception as exc:
        out["error"] = f"{exc}\n{traceback.format_exc()[-1500:]}"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
