# -*- coding: utf-8 -*-
"""执行一次审查，写出 result.json。实现由 agent 目录的 agent.json 决定。"""

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGENT = PROJECT_ROOT.parent / "reviewagent"

SKILL_RE = re.compile(r"(?:0[1-9]|1[0-4]|16)_[a-z0-9_]+")
RUNNERS = ("pipeline", "agent_loop")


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
        if isinstance(content, str) and " thinking" in content:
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
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for path in (Path(data_dir) / "tasks").glob(f"{job_id}*"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if path.name == f"{job_id}_trajectory.json":
            total = data.get("total_usage") or {}
            usage = {
                "prompt_tokens": int(total.get("prompt_tokens") or 0),
                "completion_tokens": int(total.get("completion_tokens") or 0),
            }
        _walk(data, tools, skills, leak)
    return tools, sorted(skills), leak[0], usage


def _run_agent_loop(agent, spec):
    src = agent / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        from legacy.review_job import _load_task, run_external_review_sync
    except ModuleNotFoundError:
        # 基线目录保留第一版布局：实现在 core 下
        from core.review_job import _load_task, run_external_review_sync

    run_external_review_sync(
        spec["job_id"], spec["file_name"], spec["file_content"],
        num_runs=int(spec.get("num_runs") or 2),
    )
    task = _load_task(spec["job_id"]) or {}
    findings = (task.get("result") or {}).get("issues") or []
    tools, skills, leaked, usage = _scan(spec["data_dir"], spec["job_id"])
    if not usage["prompt_tokens"]:
        usage["prompt_tokens"] = int(task.get("llm_tokens") or 0)
    return {
        "status": task.get("status") or "failed",
        "error": task.get("error") or "",
        "findings": findings if isinstance(findings, list) else [],
        "tools": tools,
        "skills_requested": skills,
        "thinking_leaked": leaked,
        "usage": usage,
        "report_path": task.get("report_path") or "",
        "trace_path": str(Path(spec["data_dir"]) / "tasks" / f"{spec['job_id']}_traces.json"),
        "stats": {},
        "segments": [],
    }


def _run_pipeline(agent, spec):
    src = agent / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from core.pipeline import review

    payload = review(spec["job_id"], spec["file_name"], spec["file_content"])
    findings = payload.get("findings") or []
    stats = payload.get("stats") or {}
    return {
        "status": payload.get("status") or "completed",
        "error": payload.get("error") or "",
        "findings": findings,
        "tools": [name for name, calls in (("add_layer", stats.get("segment_calls")),
                                           ("subtract_layer", stats.get("verify_calls"))) if calls],
        "skills_requested": stats.get("routed_skills", []),
        "thinking_leaked": False,
        "usage": {"prompt_tokens": int(stats.get("prompt_tokens") or 0),
                  "completion_tokens": int(stats.get("completion_tokens") or 0)},
        "report_path": payload.get("report_path") or "",
        "trace_path": payload.get("trace_path") or "",
        "stats": stats,
        "segments": payload.get("segments") or [],
    }


def _implementation(agent: Path) -> str:
    config_path = agent / "agent.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"缺少 {config_path}")
    value = json.loads(config_path.read_text(encoding="utf-8")).get("implementation")
    if value not in RUNNERS:
        raise ValueError(f"{config_path} 的 implementation 必须是 {RUNNERS} 之一")
    return value


def main():
    parser = argparse.ArgumentParser(description="执行一次整篇审查")
    parser.add_argument("spec")
    parser.add_argument("--agent", default=str(DEFAULT_AGENT))
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    result_path = Path(spec["result_path"])
    out = {
        "status": "failed",
        "error": "",
        "findings": [],
        "tools": [],
        "skills_requested": [],
        "thinking_leaked": False,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        "report_path": "",
        "trace_path": "",
        "stats": {},
        "segments": [],
    }
    try:
        implementation = _implementation(Path(args.agent))
        runner = _run_pipeline if implementation == "pipeline" else _run_agent_loop
        out.update(runner(Path(args.agent), spec))
        if out["status"] != "completed" and not out["error"]:
            out["error"] = "审查未完成"
    except Exception as exc:
        partial_trace = Path(spec["data_dir"]) / "traces" / f"{spec['job_id']}.jsonl"
        if partial_trace.is_file():
            out["trace_path"] = str(partial_trace)
        out["error"] = f"{exc}\n{traceback.format_exc()[-1500:]}"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()