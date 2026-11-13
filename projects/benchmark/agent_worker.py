"""One isolated Review Agent job. Called by runner in a child process."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(spec["agent_source"]) / "src"))
    result_path = Path(spec["result_path"])
    result = {"status": "failed", "error": "", "findings": [], "report_path": "", "usage": {}}
    try:
        from api.main import _load_task, run_external_review_sync

        run_external_review_sync(
            spec["job_id"],
            Path(spec["source_text"]).name,
            Path(spec["source_text"]).read_text(encoding="utf-8", errors="replace"),
            doc_path=spec.get("source_document"),
            num_runs=spec["num_runs"],
        )
        task = _load_task(spec["job_id"]) or {}
        issues = (task.get("result") or {}).get("issues") or []
        result.update({
            "status": task.get("status") or "failed",
            "error": task.get("error") or "",
            "findings": issues if isinstance(issues, list) else [],
            "report_path": task.get("report_path") or "",
            "usage": {"llm_tokens": task.get("llm_tokens") or 0, "vl_tokens": task.get("vl_tokens") or 0},
        })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
