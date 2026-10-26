# -*- coding: utf-8 -*-
"""标准审查 SFT 数据流水线。

    python -m sft_pipeline            真跑，从头开始
    python -m sft_pipeline --resume   接着上次的进度
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from .io_util import log, read_jsonl, write_jsonl
from .rules import load_rulebook
from .schema import Material, SourceDoc, sample_from_dict
from .stages import clean as clean_stage
from .stages import extract, ingest, refine, seed, slice as slice_stage, verify
from .stages.traces import load_historical
from .teacher import Teacher

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="标准审查 SFT 数据流水线")
    parser.add_argument("--config", default="sft_pipeline/config.json")
    parser.add_argument("--resume", action="store_true", help="跳过已经生成的材料、种子、细化和验证")
    parser.add_argument("--max-docs", type=int, default=None, help="覆盖 config.max_docs；0 为全部")
    parser.add_argument("--max-samples", type=int, default=None, help="覆盖 verify.max_samples；0 为全部")
    parser.add_argument(
        "--drop-garbled",
        action="store_true",
        help="丢弃上次标记为乱码的文档：改名 txt，删除对应材料/种子/细化/验证，随后重抽",
    )
    args = parser.parse_args()
    _load_env(ROOT / ".env")
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if args.max_docs is not None:
        config["max_docs"] = args.max_docs
    if args.max_samples is not None:
        config.setdefault("verify", {})["max_samples"] = args.max_samples
    paths = config["paths"]
    out = ROOT / paths["output"]
    out.mkdir(parents=True, exist_ok=True)
    resume = args.resume or args.drop_garbled
    if not resume:
        for name in ("materials.jsonl", "seeds.jsonl", "refined.jsonl", "verified.jsonl", "review.jsonl"):
            (out / name).unlink(missing_ok=True)
        shutil.rmtree(out / "clean", ignore_errors=True)
    if args.drop_garbled:
        _drop_garbled(out)

    max_docs = int(config.get("max_docs") or 0)
    max_drafts = int(config.get("max_drafts") or 0)
    log(f"输出目录：{out}；max_docs={max_docs or '全部'}；max_drafts={max_drafts or '全部'}；resume={resume}")
    extract.run(ROOT / paths["standards"], out, max_docs, config.get("ocr"), ROOT / paths.get("ocr_cache", "data/minerU"))

    log("入库")
    published = ingest.load_published(ROOT / paths["standards"], max_docs)
    drafts = ingest.load_drafts(ROOT / paths["uploads"], max_drafts)
    historical, skipped = load_historical(ROOT / paths["tasks"], drafts)
    write_jsonl(out / "sources.jsonl", [item.to_dict() for item in published])
    write_jsonl(out / "drafts.jsonl", [item.to_dict() for item in drafts])
    write_jsonl(out / "historical_samples.jsonl", [item.to_dict() for item in historical])
    ready = sum(1 for item in published if item.text_status == "ready")
    garbled = sum(1 for item in published if item.text_status == "garbled")
    log(f"入库完成：已发布标准 {len(published)} 篇（可用 {ready}，乱码 {garbled}，缺文本 {len(published) - ready - garbled}），"
        f"送审稿 {len(drafts)} 份，历史发现 {len(historical)} 条（跳过 {skipped}）")

    teacher = _teacher(config)
    log(f"教师：{teacher.model} {teacher.base_url}")
    book = load_rulebook(ROOT / paths["rules"]) if paths.get("rules") else None
    log("内容切片")
    slice_stage.run(_sources(out), out / "materials.jsonl", _done_materials(out / "materials.jsonl"))
    log("种子出题")
    seed.run(
        _materials(out), teacher, book, out / "seeds.jsonl", _done_seeds(out / "seeds.jsonl"),
        family_passes=config.get("family_passes"),
    )
    log("细化")
    refine.run(
        _samples(out / "seeds.jsonl"), teacher, book,
        out / "refined.jsonl", _done_refine(out / "refined.jsonl"),
    )
    log("验证")
    verify_samples = _samples(out / "seeds.jsonl") + _samples(out / "refined.jsonl") + _samples(out / "historical_samples.jsonl")
    _apply_standard_ids(verify_samples, out)
    verify.run(
        verify_samples,
        _verifier(config, teacher), book,
        out / "verified.jsonl", _done_verify(out / "verified.jsonl"),
        config.get("verify"),
    )
    log("清洗")
    _clean(out, use_verified=bool((config.get("verify") or {}).get("enabled", True)))


def _drop_garbled(out):
    sources = read_jsonl(out / "sources.jsonl")
    garbled = {row["doc_id"] for row in sources if row.get("text_status") == "garbled"}
    if not garbled:
        log("没有标记为乱码的文档，跳过去除")
        return
    for row in sources:
        if row.get("doc_id") not in garbled:
            continue
        sidecar = Path(row.get("path") or "").with_suffix(".txt")
        if sidecar.is_file():
            sidecar.rename(sidecar.with_suffix(".txt.garbled"))
    for name in ("materials.jsonl", "seeds.jsonl", "refined.jsonl", "verified.jsonl", "review.jsonl"):
        rows = read_jsonl(out / name)
        kept = [row for row in rows if row.get("doc_id") not in garbled]
        write_jsonl(out / name, kept)
        log(f"{name}: {len(rows)} -> {len(kept)}")
    log(f"已丢弃乱码文档 {len(garbled)} 篇；原 txt 改名为 .garbled，下次运行会重抽")


def _sources(out):
    return [SourceDoc(**row) for row in read_jsonl(out / "sources.jsonl")]


def _materials(out):
    return [Material(**row) for row in read_jsonl(out / "materials.jsonl")]


def _samples(path):
    return [sample_from_dict(row) for row in read_jsonl(path)]


def _doc_standard_ids(out):
    """用本次入库结果修正样本里的标准号，避免旧种子沿用上次的错误编号。"""
    mapping = {}
    for name in ("sources.jsonl", "drafts.jsonl"):
        for row in read_jsonl(out / name):
            doc_id = str(row.get("doc_id") or "")
            if doc_id:
                mapping[doc_id] = str(row.get("standard_id") or "")
    return mapping


def _apply_standard_ids(samples, out):
    mapping = _doc_standard_ids(out)
    for sample in samples:
        fixed = mapping.get(sample.doc_id)
        if fixed:
            sample.standard_id = fixed


def _done_materials(path):
    return {row["material_id"] for row in read_jsonl(path)}


def _done_seeds(path):
    return {row["sample_id"].rsplit("-", 1)[0] for row in read_jsonl(path)}


def _done_refine(path):
    return {row["parent_id"] for row in read_jsonl(path) if row.get("parent_id")}


def _done_verify(path):
    return {row.get("sample_id") for row in read_jsonl(path) if row.get("sample_id")}


def _clean(out, use_verified=True):
    verified_path = out / "verified.jsonl"
    if use_verified and verified_path.exists():
        samples = _samples(verified_path)
    else:
        samples = _samples(out / "seeds.jsonl") + _samples(out / "refined.jsonl") + _samples(out / "historical_samples.jsonl")
    _apply_standard_ids(samples, out)
    kept, reasons = clean_stage.prepare(samples)
    splits = clean_stage.assign_splits(kept)
    by_split = {"train": [], "dev": [], "accept": [], "probe": []}
    for sample in kept:
        split = splits[sample.standard_id or sample.doc_id]
        by_split[split].append(clean_stage.to_messages(sample, split))
    for name, rows in by_split.items():
        write_jsonl(out / "clean" / f"{name}.jsonl", rows)
    summary = clean_stage.report(kept, splits, reasons)
    report_path = out / "clean" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"清洗完成：保留 {summary['kept']} 条，丢弃 {sum(summary['dropped'].values())} 条；"
        f"{summary['by_split_standards']}；{summary['family_share']}")
    log(f"报告：{report_path}")


def _teacher(config):
    item = config["teacher"]
    api_key = os.environ.get(item.get("api_key_env") or "", "")
    return Teacher(
        base_url=item.get("base_url") or os.environ.get("PRODUCTION_API_BASE") or "",
        api_key=api_key,
        model=item.get("model") or os.environ.get("PRODUCTION_MODEL") or "",
        max_tokens=item.get("max_tokens", 8192),
    )


def _verifier(config, teacher):
    """验证者默认复用教师；配置了独立模型时另建一个客户端。"""
    item = config.get("verify") or {}
    if not item.get("model") and not item.get("base_url"):
        return teacher
    teacher_item = config["teacher"]
    api_key = os.environ.get(item.get("api_key_env") or teacher_item.get("api_key_env") or "", "")
    return Teacher(
        base_url=item.get("base_url") or teacher_item.get("base_url") or os.environ.get("PRODUCTION_API_BASE") or "",
        api_key=api_key,
        model=item.get("model") or teacher_item.get("model") or os.environ.get("PRODUCTION_MODEL") or "",
        max_tokens=item.get("max_tokens", 1024),
    )


def _load_env(path):
    """读仓库根目录 .env；已有的 shell 环境变量优先。"""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and not os.environ.get(key):
            os.environ[key] = value


if __name__ == "__main__":
    main()
