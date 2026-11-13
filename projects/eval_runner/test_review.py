"""用 reviewagent-dev 原版代码审查一篇 PDF；运行产物写入 OUTPUT_ROOT。"""

import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path


# 输入、输出和运行参数集中在这里。
REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_PDF = REPO_ROOT / "data/inputs/standards_gb2020/GBT 39657-2020-反铲挖泥船疏浚监控系统.pdf"
OUTPUT_ROOT = REPO_ROOT / "data/runs/test"
AGENT_SOURCE = Path(__file__).resolve().parent / "reviewagent"
ENV_FILE = Path(__file__).resolve().parent / ".env"
NUM_RUNS = 1
MAX_OUTPUT_TOKENS = 16384


def _load_ds_v4_config() -> dict:
    if not ENV_FILE.is_file():
        raise SystemExit(f"配置文件不存在：{ENV_FILE}")
    values = {}
    for raw in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip().strip('"').strip("'")
    required = ("DS_V4_API_BASE", "DS_V4_API_KEY", "DS_V4_MODEL", "DS_V4_API_STYLE")
    missing = [name for name in required if not values.get(name)]
    if missing:
        raise SystemExit(f"{ENV_FILE} 缺少配置：{', '.join(missing)}")
    if values["DS_V4_API_STYLE"].lower() != "responses":
        raise SystemExit("DS_V4_API_STYLE 必须为 responses")
    return values


def _extract_all_pages(pdf_path: Path) -> tuple[str, int]:
    import fitz

    with fitz.open(str(pdf_path)) as pdf:
        pages = len(pdf)
        text = "\n\n".join(
            f"--- Page {index + 1} ---\n{page.get_text('text', sort=True)}"
            for index, page in enumerate(pdf)
        )
    if not text.strip() or len(text.strip()) < pages * 20:
        raise SystemExit("PDF 提取出的文字过少，请先确认是否需要 OCR")
    return text, pages


def _worker(run_dir: Path) -> int:
    staged_src = run_dir / "reviewagent" / "src"
    sys.path.insert(0, str(staged_src))
    from api.main import _load_task, run_external_review_sync

    job_id = uuid.uuid4().hex
    content = (run_dir / "input.txt").read_text(encoding="utf-8")
    run_external_review_sync(
        job_id,
        INPUT_PDF.name,
        content,
        doc_path=str(INPUT_PDF),
        num_runs=NUM_RUNS,
    )
    task = _load_task(job_id) or {}
    result = task.get("result") or {}
    issues = result.get("issues") or []
    report_path = Path(task["report_path"]) if task.get("report_path") else None
    if report_path and report_path.is_file():
        shutil.copy2(report_path, run_dir / "report.md")
    (run_dir / "findings.json").write_text(
        json.dumps(issues, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "job_id": job_id,
        "status": task.get("status", "failed"),
        "error": task.get("error") or "",
        "model": os.environ["MODEL_NAME"],
        "api_base_url": os.environ["API_BASE_URL"],
        "num_runs": NUM_RUNS,
        "input_pdf": str(INPUT_PDF),
        "input_chars": len(content),
        "findings": len(issues),
        "report_path": str(run_dir / "report.md") if report_path and report_path.is_file() else "",
        "llm_tokens": task.get("llm_tokens", 0),
        "vl_tokens": task.get("vl_tokens", 0),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0 if summary["status"] == "completed" and summary["report_path"] else 1


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return _worker(Path(sys.argv[2]).resolve())
    if len(sys.argv) != 1:
        raise SystemExit("用法：python projects/eval_runner/test_review.py")
    if not INPUT_PDF.is_file():
        raise SystemExit(f"PDF 不存在：{INPUT_PDF}")
    if not AGENT_SOURCE.is_dir():
        raise SystemExit(f"reviewagent 不存在：{AGENT_SOURCE}")
    config = _load_ds_v4_config()
    content, pages = _extract_all_pages(INPUT_PDF)

    run_name = f"qwen_gbt39657_{datetime.now():%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}"
    run_dir = (OUTPUT_ROOT / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "input.txt").write_text(content, encoding="utf-8")
    staged_agent = run_dir / "reviewagent"
    shutil.copytree(
        AGENT_SOURCE,
        staged_agent,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "input", "tasks", "reports", "sessions", "uploads"),
    )
    # 阻止 python-dotenv 向上查找其他项目的 .env 并覆盖本次配置。
    (staged_agent / ".env").write_text("", encoding="utf-8")

    child_env = os.environ.copy()
    child_env.update({
        "API_BASE_URL": config["DS_V4_API_BASE"],
        "API_KEYS": config["DS_V4_API_KEY"],
        "MODEL_NAME": config["DS_V4_MODEL"],
        "MODEL_API_STYLE": config["DS_V4_API_STYLE"],
        "MODEL_EXTRA_BODY": config.get("DS_V4_EXTRA_BODY", ""),
        "MODEL_EXTRA_HEADERS": config.get("DS_V4_EXTRA_HEADERS", ""),
        "MODEL_TIMEOUT_S": config.get("DS_V4_TIMEOUT_S") or "600",
        "MODEL_MAX_TOKENS": str(MAX_OUTPUT_TOKENS),
        "DATA_DIR": str(run_dir / "data"),
        "FORWARD_TARGET_URL": "",
        "PYTHONIOENCODING": "utf-8",
    })
    print(f"PDF：{pages} 页，提取 {len(content)} 字；输出：{run_dir}", flush=True)
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(run_dir)],
            cwd=str(staged_agent), env=child_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)
        return_code = proc.wait()
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print(f"状态：{summary['status']}；发现：{summary['findings']}；报告：{summary['report_path'] or '未生成'}")
    else:
        print(f"未生成结果摘要，请查看 {log_path}")
    return return_code


if __name__ == "__main__":
    sys.exit(main())
