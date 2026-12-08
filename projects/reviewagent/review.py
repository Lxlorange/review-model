# -*- coding: utf-8 -*-
"""审查命令行：输入 PDF/DOCX，输出审查结果与路径配对记录。

    python -m projects.reviewagent.review --input doc.pdf --out runs/r1
    python -m projects.reviewagent.review --input docs/ --out runs/r1 --no-model

产出一个运行目录，结构固定：

    runs/r1/
      manifest.json          ← 输入输出配对，标注器的唯一入口
      inputs/doc.pdf          ← 原始文件副本
      outputs/doc.json        ← findings
      outputs/doc.md          ← 解析后的文本（标注器用来定位）
      outputs/doc.report.md   ← 可读报告
      trace/doc.jsonl         ← 分步轨迹

`--no-model` 只跑确定性检查，不调用任何模型，适合先验证输入链路。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "projects/reviewagent/src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.document import load  # noqa: E402
from core.segments import split  # noqa: E402
from core import format_rules  # noqa: E402

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}
PROFILES = ROOT / "projects/eval_runner/config.json"
ENV_FILE = ROOT / "projects/eval_runner/.env"


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def apply_profile(name: str) -> None:
    """把 profiles.<name> 映射成 ai_client 认的环境变量。"""
    load_env_file(ENV_FILE)
    profile = json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"][name]
    key_env = profile.get("api_key_env") or "DS_V4_API_KEY"
    key = os.environ.get(key_env) or ""
    if not key:
        raise SystemExit(f"缺少 {key_env}，检查 {ENV_FILE}")
    os.environ["API_KEYS"] = key
    os.environ["API_BASE_URL"] = profile.get("base_url") or ""
    os.environ["MODEL_NAME"] = profile.get("model") or ""
    os.environ["MODEL_MAX_TOKENS"] = str(profile.get("max_tokens") or 8192)
    os.environ["MODEL_TIMEOUT_S"] = str(profile.get("timeout") or 180)
    os.environ["MODEL_API_STYLE"] = profile.get("api_style") or "chat"
    extra = profile.get("extra_body") or {}
    os.environ["MODEL_EXTRA_BODY"] = json.dumps(extra, ensure_ascii=False) if extra else ""
    headers = profile.get("extra_headers") or {}
    if headers:
        os.environ["MODEL_EXTRA_HEADERS"] = json.dumps(headers, ensure_ascii=False)


# ------------------------------------------------------------------ 转换


def mineru_convert(pdf: Path) -> str:
    """PDF → Markdown，走 MinerU。先查本地缓存避免重复调用。"""
    cache_dir = ROOT / "data/minerU"
    index_path = cache_dir / "index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            index = {}
        for key, item in index.items():
            if not isinstance(item, dict):
                continue
            if item.get("name") == pdf.name:
                md = cache_dir / str(item.get("md") or "")
                if md.is_file():
                    print(f"    MinerU 缓存命中：{md.name}", flush=True)
                    return md.read_text(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(ROOT / "projects/sft_data"))
    from sft_pipeline.mineru import MineruClient  # type: ignore

    print("    MinerU 解析中（首次较慢）", flush=True)
    return MineruClient().parse(pdf)


def to_markdown(source: Path, work: Path) -> Path:
    suffix = source.suffix.lower()
    target = work / f"{source.stem}.md"
    if suffix == ".pdf":
        target.write_text(mineru_convert(source), encoding="utf-8")
        return target
    raise RuntimeError(f"需要转换的格式不支持：{suffix}")


# ------------------------------------------------------------------ 审查


def run_text_review(doc, use_model: bool, out_dir: Path) -> dict:
    from core import merge, segment_review, trace as trace_mod
    from core.ai_client import LightAIClient

    trace = trace_mod.Trace(out_dir / "trace.jsonl")
    segments = split(doc, 3000)
    trace.write("segments", count=len(segments),
                items=[{"id": s.segment_id, "kind": s.kind, "heading": s.heading,
                        "chars": len(s.text), "skills": s.skills} for s in segments])

    deterministic = format_rules.run(doc)
    trace.write("deterministic", count=len(deterministic))
    deterministic = [f.to_dict() if hasattr(f, "to_dict") else f for f in deterministic]

    model_findings, stats = [], {"calls": 0, "prompt_tokens": 0,
                                 "completion_tokens": 0, "errors": 0}
    verified = []
    if use_model:
        model = os.environ.get("MODEL_NAME") or ""
        if not model:
            raise RuntimeError("启用模型审查时必须设置 MODEL_NAME")
        client = LightAIClient()
        model_findings, stats = segment_review.run(
            segments, client, model,
            max_workers=int(os.environ.get("SEGMENT_WORKERS", "8")), trace=trace)
        combined = merge.dedupe(deterministic + model_findings)
        verified, verify_stats = merge.verify(
            combined, segments, client, model,
            max_workers=int(os.environ.get("VERIFY_WORKERS", "8")), trace=trace)
        verified = merge.number(merge.dedupe(verified))
        stats["verify_calls"] = verify_stats["calls"]
        stats["prompt_tokens"] += verify_stats["prompt_tokens"]
        stats["completion_tokens"] += verify_stats["completion_tokens"]
    else:
        verified = merge.number(merge.dedupe(deterministic))

    return {
        "findings": verified,
        "stats": {
            "segments": len(segments),
            "deterministic": len(deterministic),
            "model_findings": len(model_findings),
            "kept": len(verified),
            **stats,
        },
    }


# ------------------------------------------------------------------ 入口


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def review_one(source: Path, index: int, run_dir: Path, args) -> dict:
    stem = source.stem
    work = run_dir / "work" / stem
    work.mkdir(parents=True, exist_ok=True)
    inputs = run_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    outputs = run_dir / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)

    original_copy = inputs / source.name
    if not original_copy.exists():
        shutil.copy2(source, original_copy)

    started = time.perf_counter()
    record = {
        "index": index,
        "input": str(original_copy),
        "input_name": source.name,
        "input_sha256": sha256_of(source),
        "status": "failed",
    }

    try:
        suffix = source.suffix.lower()
        if suffix == ".docx":
            # Word 直接解析，不经过 OCR
            parsed_path = work / f"{stem}.md"
            doc = load(source)
            parsed_path.write_text(doc.text, encoding="utf-8")
        elif suffix == ".txt":
            parsed_path = work / f"{stem}.md"
            shutil.copy2(source, parsed_path)
            doc = load(parsed_path)
        else:
            parsed_path = work / f"{stem}.md"
            if suffix == ".pdf":
                parsed_path.write_text(to_markdown(source, work).read_text(encoding="utf-8"),
                                       encoding="utf-8")
            else:
                shutil.copy2(source, parsed_path)
            doc = load(parsed_path)
        result = run_text_review(doc, use_model=not args.no_model, out_dir=work)

        findings_path = outputs / f"{stem}.json"
        findings_path.write_text(
            json.dumps({
                "source": str(original_copy),
                "source_sha256": record["input_sha256"],
                "degraded": doc.degraded,
                "notes": doc.notes,
                "stats": result["stats"],
                "findings": result["findings"],
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        text_path = outputs / f"{stem}.md"
        shutil.copy2(parsed_path, text_path)

        report_path = outputs / f"{stem}.report.md"
        report_path.write_text(build_report(source.name, doc, result), encoding="utf-8")

        record.update({
            "status": "ok",
            "parsed_text": str(text_path),
            "findings": str(findings_path),
            "report": str(report_path),
            "trace": str(work / "trace.jsonl"),
            "chars": len(doc.text),
            "degraded": doc.degraded,
            "notes": doc.notes,
            "stats": result["stats"],
            "latency_s": round(time.perf_counter() - started, 3),
        })
    except Exception as exc:  # noqa: BLE001
        record.update({"error": f"{type(exc).__name__}: {exc}"[:400],
                       "latency_s": round(time.perf_counter() - started, 3)})

    (work / "record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def build_report(name: str, doc, result: dict) -> str:
    stats = result["stats"]
    lines = [f"# 审查结果：{name}", "",
             f"- 字符数：{len(doc.text)}",
             f"- 结构：{stats['segments']} 个审查单元",
             f"- 降级输入：{'是' if doc.degraded else '否'}",
             f"- 确定性检查：{stats['deterministic']} 条",
             f"- 模型审查：{stats.get('model_findings', 0)} 条",
             f"- 最终保留：{stats['kept']} 条", ""]
    if doc.notes:
        lines += ["## 输入说明", ""]
        lines += [f"- {note}" for note in doc.notes]
        lines.append("")
    if not result["findings"]:
        lines.append("未发现问题。")
        return "\n".join(lines) + "\n"
    lines += ["## 问题列表", ""]
    for index, item in enumerate(result["findings"], 1):
        lines.append(f"### {index}. {item.get('skill_used') or '未分类'}")
        lines.append("")
        lines.append(f"- 原文：`{str(item.get('original_text') or '')[:160]}`")
        lines.append(f"- 问题：{item.get('problem') or ''}")
        lines.append(f"- 建议：{item.get('suggestion') or ''}")
        lines.append(f"- 位置：{item.get('char_offset')}")
        lines.append("")
    return "\n".join(lines) + "\n"


def collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    files = [p for p in sorted(target.rglob("*")) if p.is_file()
             and p.suffix.lower() in SUPPORTED]
    return files


def main():
    parser = argparse.ArgumentParser(description="文档审查命令行")
    parser.add_argument("--input", required=True, help="文件或目录")
    parser.add_argument("--out", required=True, help="运行目录")
    parser.add_argument("--no-model", action="store_true",
                        help="只跑确定性检查，不调用模型")
    parser.add_argument("--limit", type=int, default=0, help="最多处理几个文件")
    parser.add_argument("--profile", default="dsv4f",
                        choices=("dsv4f", "qwen", "lora"),
                        help="模型配置，默认 dsv4f")
    args = parser.parse_args()

    if not args.no_model:
        apply_profile(args.profile)

    sources = collect_inputs(Path(args.input))
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit(f"{args.input} 下没有可处理的文件")

    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")

    records = []
    for index, source in enumerate(sources, 1):
        print(f"[{index}/{len(sources)}] {source.name}", flush=True)
        record = review_one(source, index, run_dir, args)
        records.append(record)
        if record["status"] == "ok":
            stats = record["stats"]
            print(f"    -> {stats['kept']} 条 finding，"
                  f"{record['chars']} 字，降级={record['degraded']}", flush=True)
        else:
            print(f"    -> 失败：{record.get('error')}", flush=True)

    manifest = {
        "created_at": started,
        "tool": "projects.reviewagent.review",
        "use_model": not args.no_model,
        "count": len(records),
        "ok": sum(1 for r in records if r["status"] == "ok"),
        "items": records,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n完成 {manifest['ok']}/{manifest['count']}")
    print(f"配对记录：{manifest_path}")
    print(f"给专家的命令：python -m projects.tools.annotator --manifest {manifest_path}")


if __name__ == "__main__":
    main()