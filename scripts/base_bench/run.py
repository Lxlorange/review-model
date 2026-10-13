# -*- coding: utf-8 -*-
"""基模对比入口。

在仓库根目录先填好 .env 里的 API key，然后：

    python scripts/base_bench/run.py
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.base_bench.client import run_all
from scripts.base_bench.metrics import load_production_gold, summarize
from scripts.base_bench.preprocess import load_uploads
from scripts.base_bench.prompts import SKILL_NAMES
from scripts.base_bench.report import _pct, render
from scripts.base_bench.store import RunStore, job_key

ENV_PATH = ROOT / ".env"


def _load_env(path):
    if not path.is_file():
        raise SystemExit(f"没有找到 {path}。请在仓库根目录保留 .env，并填入 API key。")
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _endpoints():
    dashscope = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    dash_url = os.environ.get("DASHSCOPE_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
    zhipu = os.environ.get("ZHIPU_API_KEY", "").strip()
    zhipu_url = os.environ.get("ZHIPU_API_BASE", "https://open.bigmodel.cn/api/paas/v4").strip()
    production = os.environ.get("PRODUCTION_API_KEY", "").strip()
    production_url = os.environ.get(
        "PRODUCTION_API_BASE", "https:///api/compatible/v1"
    ).strip()
    specs = [
        (
            "qwen3.6-35b-a3b",
            os.environ.get("QWEN36_MODEL", "qwen3.6-35b-a3b"),
            dash_url,
            dashscope,
            {"enable_thinking": False},
            False,
        ),
        (
            "qwen3.8-27b",
            os.environ.get("QWEN38_MODEL", "qwen3.8-27b"),
            dash_url,
            dashscope,
            {"enable_thinking": False},
            False,
        ),
        (
            "glm-4.7-flash",
            os.environ.get("GLM_MODEL", "glm-4.7-flash"),
            zhipu_url,
            zhipu,
            {"thinking": {"type": "disabled"}},
            False,
        ),
        (
            "production",
            os.environ.get("PRODUCTION_MODEL", "jiaorong-deepseek-v4-pro"),
            production_url,
            production,
            {},
            True,
        ),
    ]
    usable = []
    for model_id, model, base_url, api_key, extra, reference in specs:
        if not api_key:
            print(f"跳过 {model_id}：.env 里没有对应的 API key")
            continue
        usable.append(
            {
                "id": model_id,
                "model": model,
                "base_url": base_url,
                "api_key": api_key,
                "extra": extra,
                "reference": reference,
            }
        )
    return usable


def _require_runtime():
    missing = []
    for package, module in (
        ("httpx", "httpx"),
        ("fastapi", "fastapi"),
        ("python-dotenv", "dotenv"),
        ("python-docx", "docx"),
        ("pymupdf", "fitz"),
        ("lxml", "lxml"),
    ):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        raise SystemExit(
            "缺少依赖："
            + ", ".join(missing)
            + "\n请先执行：pip install -r scripts/reviewagent/requirements.txt"
        )
    if not os.environ.get("VL_API_KEYS", "").strip():
        raise SystemExit("请在 .env 里填写 VL_API_KEYS。看图统一走硅基流动的 Qwen/Qwen3-VL-32B-Instruct。")
    if not os.environ.get("VL_MODEL_NAME", "").strip():
        raise SystemExit("请在 .env 里填写 VL_MODEL_NAME。")


def _resolve_resume(output_root, name):
    root = Path(output_root)
    if name:
        if not (root / name).is_dir():
            raise SystemExit(f"--resume 指定的运行目录不存在：{root / name}")
        return name
    runs = sorted(path for path in root.glob("*") if path.is_dir())
    if not runs:
        raise SystemExit(f"没有可续跑的运行目录：{root}")
    return runs[-1].name


def _secs(value):
    return "—" if value is None else f"{value:.1f}s"


def _print_summary(summary):
    models = summary["models"]
    if not models:
        return
    agreement = summary["agreement"]
    print("\n模型对比（与 metrics.json 同源）：")
    print("指标  |  " + "  |  ".join(models))
    rows = [
        ("Skill 调用覆盖", "skill_coverage", _pct),
        ("并行审查", "parallel_rate", _pct),
        ("覆盖检查", "coverage_check_rate", _pct),
        ("补查", "supplement_rate", _pct),
        ("可解析率", "parse_rate", _pct),
        ("错误率", "error_rate", _pct),
        ("原文可回溯率", "grounding_rate", _pct),
        ("字段齐全率", "field_complete_rate", _pct),
        ("复核率", "review_rate", _pct),
        ("看图率", "vision_rate", _pct),
        ("字符定位率", "location_rate", _pct),
        ("章条号外泄率", "clause_number_leak_rate", _pct),
        ("思考泄漏率", "thinking_leak_rate", _pct),
        ("疑似误报率", "absent_false_alarm_rate", _pct),
        ("时延中位", "latency_p50_s", _secs),
        ("发现条数", "findings", str),
    ]
    for label, key, fmt in rows:
        cells = "  |  ".join(fmt(models[name].get(key)) for name in models)
        print(f"{label}  |  {cells}")
    if agreement.get("reference"):
        print(f"Jaccard 参照：{agreement['reference']}")
        for name in models:
            value = models[name].get("jaccard_vs_reference")
            if value is not None:
                print(f"  {name}: {_pct(value)}")
    for name in models:
        gold = models[name].get("gold")
        if not gold:
            continue
        print(
            f"相对生产报告 {name}：精确率 {_pct(gold['precision'])}，"
            f"召回率 {_pct(gold['recall'])}（{gold.get('documents', 0)} 篇）"
        )


def main():
    parser = argparse.ArgumentParser(description="用生产审查链路对比候选基模")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        help="续跑：复用 data/bench 下最近一次运行目录并跳过已完成文档，可指定运行目录名",
    )
    args = parser.parse_args()
    _load_env(ENV_PATH)
    _require_runtime()

    uploads = ROOT / os.environ.get("BENCH_UPLOADS", "data/uploads")
    output = ROOT / os.environ.get("BENCH_OUTPUT", "data/bench")
    gold_dir = ROOT / os.environ.get("BENCH_GOLD_REPORTS", "data/审查数据/prod_生产 5001/报告")
    max_docs = _env_int("BENCH_MAX_DOCS", 5)
    workers = _env_int("BENCH_WORKERS", 1)
    num_runs = _env_int("DEFAULT_NUM_RUNS", 2)

    documents = load_uploads(uploads, max_docs=max_docs)
    endpoints = _endpoints()
    if not documents:
        raise SystemExit(f"{uploads} 中没有可用 txt")
    if not endpoints:
        raise SystemExit("没有可运行的模型。请在 .env 里至少填写一把文本模型 API key。")

    lo = os.environ.get("LIBREOFFICE_PATH", "")
    if lo and Path(lo).is_file():
        print(f"LibreOffice：{lo}")
    else:
        print(f"LibreOffice 路径当前不可用：{lo or '（未配置）'}。pdf 转 docx 做字符定位时会再找一遍。")
    print(f"视觉模型：{os.environ.get('VL_MODEL_NAME')}  {os.environ.get('VL_API_BASE_URL')}")
    print(f"文档 {len(documents)} 篇，外层审查轮数 {num_runs}，并发 {workers}")

    store = RunStore(output, stamp=_resolve_resume(output, args.resume) if args.resume is not None else None)
    existing_jobs = store.load_jobs() if args.resume is not None else []
    done = {job_key(job["model_id"], job["doc_id"]) for job in existing_jobs if job.get("parsed") and not job.get("error")}
    reference_id = next((item["id"] for item in endpoints if item.get("reference")), None)

    new_jobs = run_all(
        endpoints,
        documents,
        num_runs,
        store.root / "agent_data",
        workers,
        skip=done,
    )
    fresh = {(job["model_id"], job["doc_id"]) for job in new_jobs}
    jobs = [job for job in existing_jobs if (job["model_id"], job["doc_id"]) not in fresh] + new_jobs
    gold = load_production_gold(gold_dir, [doc.doc_id for doc in documents])

    for job in new_jobs:
        store.save_job(job)
    by_doc = {}
    for job in jobs:
        by_doc.setdefault(job["doc_id"], []).append(job)
    for doc_id, rows in by_doc.items():
        store.save_document_view(doc_id, rows)

    summary = summarize(documents, jobs, SKILL_NAMES, gold, reference_id)
    store.write_json("metrics.json", summary)
    store.write_json(
        "manifest.json",
        {
            "documents": [doc.doc_id for doc in documents],
            "models": [item["id"] for item in endpoints],
            "skills": SKILL_NAMES,
            "reference": reference_id,
            "num_runs": num_runs,
            "vl_model": os.environ.get("VL_MODEL_NAME"),
            "gold_documents": sorted(gold),
        },
    )
    html_path = store.save_html(render(documents, jobs, summary, SKILL_NAMES))
    print(html_path)
    _print_summary(summary)


if __name__ == "__main__":
    main()
