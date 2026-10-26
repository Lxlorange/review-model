# -*- coding: utf-8 -*-
"""基模对比入口。

在仓库根目录先填好 .env 里的 API key，然后：

    python scripts/base_bench/run.py
"""

import argparse
import json
import os
import sys
from datetime import datetime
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
CONFIG_PATH = ROOT / "sft_pipeline" / "config.json"


def _config_paths():
    """基模对比的默认路径也从 sft_pipeline/config.json 读，环境变量优先。"""
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("paths") or {}
    except (OSError, json.JSONDecodeError):
        return {}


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
            "production",
            os.environ.get("PRODUCTION_MODEL", "jiaorong-deepseek-v4-pro"),
            production_url,
            production,
            {},
            True,
        ),
    ]
    only = {item.strip() for item in os.environ.get("BENCH_MODELS", "").split(",") if item.strip()}
    usable = []
    for model_id, model, base_url, api_key, extra, reference in specs:
        if only and model_id not in only:
            continue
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


def _print_verdict(summary):
    """按与生产报告的 F1 排序，生产对照模型排除在外。"""
    reference = summary["agreement"].get("reference")
    scored = []
    for name, metrics in summary["models"].items():
        gold = metrics.get("gold") or {}
        precision, recall = gold.get("precision"), gold.get("recall")
        if name == reference or precision is None or recall is None:
            continue
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        scored.append((f1, name, precision, recall, gold.get("documents", 0)))
    if not scored:
        print("\n没有可对标的生产报告，看上面的对照表自行判断。")
        return
    scored.sort(reverse=True)
    print(f"\n结论，按与生产报告的 F1 排序，{scored[0][4]} 篇有生产报告：")
    for rank, (f1, name, precision, recall, _) in enumerate(scored, 1):
        print(f"  {rank}. {name}  F1 {_pct(f1)}  精确率 {_pct(precision)}  召回率 {_pct(recall)}")
    print(f"  最优：{scored[0][1]}")


def _trace_path(run_root, model_id, doc_id):
    return Path(run_root) / model_id / f"{doc_id}.trace.jsonl"


def _clock(ts):
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _tokens(entry):
    usage = entry["usage"]
    return f"输入 {usage.get('prompt_tokens', 0)} 输出 {usage.get('completion_tokens', 0)}"


def _total_tokens(entry):
    return int(entry["usage"].get("total_tokens") or 0)


def _note(entry):
    """这一步模型在干什么。"""
    if entry.get("error"):
        return "失败 " + " ".join(entry["error"].split())
    choices = (entry.get("response") or {}).get("choices") or [{}]
    message = choices[0].get("message") or {}
    names = [call["function"]["name"] for call in message.get("tool_calls") or []]
    if names:
        return "调用 " + ", ".join(names)
    content = " ".join((message.get("content") or "").split())
    return "返回 " + content[:80] if content else "返回空"


def _print_trace(model_id, doc_id, run_root, show=None):
    path = _trace_path(run_root, model_id, doc_id)
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    calls = [entry for entry in entries if entry["kind"] not in ("job_start", "request")]

    print(f"trace {path}")
    print(f"模型 {model_id}  文档 {doc_id}")
    print(f"模型调用 {len(calls)} 次，失败 {sum(1 for e in calls if e.get('error'))} 次，"
          f"合计 {sum(_total_tokens(e) for e in calls)} token")
    print()
    for index, entry in enumerate(calls, 1):
        elapsed = f"{entry['elapsed_ms'] / 1000:.1f}s"
        print(f"{index:>4}  {_clock(entry['ts'])}  {entry['kind']:<7}  {elapsed:>7}  "
              f"{_tokens(entry)}  {_note(entry)}")
    if show is not None:
        print()
        print(json.dumps(calls[show - 1], ensure_ascii=False, indent=2, default=str))


def _finalize(store, documents, jobs, gold, reference_id, model_ids, num_runs):
    summary = summarize(documents, jobs, SKILL_NAMES, gold, reference_id)
    summary["run"] = {
        "documents": [doc.doc_id for doc in documents],
        "models": model_ids,
        "skills": SKILL_NAMES,
        "reference": reference_id,
        "num_runs": num_runs,
        "vl_model": os.environ.get("VL_MODEL_NAME"),
    }
    store.write_json("metrics.json", summary)
    html_path = store.save_html(render(documents, jobs, summary, SKILL_NAMES))
    print(html_path)
    _print_summary(summary)
    _print_verdict(summary)


def main():
    parser = argparse.ArgumentParser(description="用生产审查链路对比候选基模")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        help="续跑：复用 data/runs/bench 下最近一次运行目录并跳过已完成文档，可指定运行目录名",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="不跑模型，按已落盘的 job.json 重算指标",
    )
    parser.add_argument(
        "--trace",
        nargs=2,
        metavar=("模型", "文档"),
        help="查看某次审查的逐次模型调用 trace（谁调的、耗时、token、报错）",
    )
    parser.add_argument(
        "--run",
        default="",
        help="--trace / --summary 用：指定运行目录名，默认 data/runs/bench 下最近一次",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=None,
        help="--trace 用：展开第 N 条调用的完整输入和输出",
    )
    args = parser.parse_args()
    _load_env(ENV_PATH)

    # 看 trace 不需要任何运行依赖和 API key，所以放在 _require_runtime 之前。
    if args.trace:
        paths = _config_paths()
        output_root = ROOT / os.environ.get("BENCH_OUTPUT", paths.get("bench_output") or "data/runs/bench")
        run_name = _resolve_resume(output_root, args.run)
        _print_trace(args.trace[0], args.trace[1], output_root / run_name, show=args.show)
        return

    paths = _config_paths()
    uploads = ROOT / os.environ.get("BENCH_UPLOADS", paths.get("uploads") or "data/inputs/uploads")
    output = ROOT / os.environ.get("BENCH_OUTPUT", paths.get("bench_output") or "data/runs/bench")
    gold_dir = ROOT / os.environ.get("BENCH_GOLD_REPORTS", paths.get("gold_reports") or "data/inputs/review_data/prod_生产 5001/报告")
    max_docs = _env_int("BENCH_MAX_DOCS", 5)
    min_bytes = _env_int("BENCH_MIN_BYTES", 2000)
    max_bytes = _env_int("BENCH_MAX_DOC_BYTES", 0)
    workers = _env_int("BENCH_WORKERS", 1)
    num_runs = _env_int("DEFAULT_NUM_RUNS", 2)

    # 只从有生产报告的文档里取样，这样每篇都能对标，样本量也不会被残片稀释
    gold_ids = {path.stem for path in gold_dir.glob("*.md")}
    doc_filter = {item.strip() for item in os.environ.get("BENCH_DOCS", "").split(",") if item.strip()}
    only = (gold_ids & doc_filter) if doc_filter else (gold_ids or None)
    documents = load_uploads(
        uploads, max_docs=max_docs, min_bytes=min_bytes, only=only, max_bytes=max_bytes
    )
    if not documents:
        raise SystemExit(f"{uploads} 里没有符合字节数范围且有生产报告的 txt")

    if args.summary:
        run_name = _resolve_resume(output, args.run)
        store = RunStore(output, stamp=run_name)
        jobs = store.load_jobs()
        model_ids = sorted({job["model_id"] for job in jobs})
        reference_id = "production" if "production" in model_ids else None
        gold = load_production_gold(gold_dir, [doc.doc_id for doc in documents])
        _finalize(store, documents, jobs, gold, reference_id, model_ids, num_runs)
        return

    _require_runtime()
    endpoints = _endpoints()
    if not endpoints:
        raise SystemExit("没有可运行的模型。请在 .env 里至少填写一把文本模型 API key。")

    lo = os.environ.get("LIBREOFFICE_PATH", "")
    if lo and Path(lo).is_file():
        print(f"LibreOffice：{lo}")
    else:
        print(f"LibreOffice 路径当前不可用：{lo or '（未配置）'}。pdf 转 docx 做字符定位时会再找一遍。")
    print(f"视觉模型：{os.environ.get('VL_MODEL_NAME')}  {os.environ.get('VL_API_BASE_URL')}")
    size_note = f"{min_bytes}–{max_bytes} 字节" if max_bytes else f"不小于 {min_bytes} 字节"
    print(f"文档 {len(documents)} 篇（候选 {len(gold_ids)} 篇有生产报告，且 {size_note}），"
          f"外层审查轮数 {num_runs}，并发 {workers}")

    store = RunStore(output, stamp=_resolve_resume(output, args.resume) if args.resume is not None else None)
    existing_jobs = store.load_jobs() if args.resume is not None else []
    done = {job_key(job["model_id"], job["doc_id"]) for job in existing_jobs if job.get("parsed") and not job.get("error")}
    reference_id = next((item["id"] for item in endpoints if item.get("reference")), None)

    # run_all 每完成一个 (模型, 文档) 就落盘 job.json，中断后 --resume 才能跳过。
    new_jobs = run_all(endpoints, documents, num_runs, store, workers, skip=done)
    fresh = {(job["model_id"], job["doc_id"]) for job in new_jobs}
    jobs = [job for job in existing_jobs if (job["model_id"], job["doc_id"]) not in fresh] + new_jobs
    gold = load_production_gold(gold_dir, [doc.doc_id for doc in documents])
    _finalize(
        store, documents, jobs, gold, reference_id,
        [item["id"] for item in endpoints], num_runs,
    )


if __name__ == "__main__":
    main()
