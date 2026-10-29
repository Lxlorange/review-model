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

from . import io_util
from .io_util import log, read_jsonl, write_jsonl
from .rules import load_rulebook
from .schema import Material, sample_from_dict
from .stages import clean as clean_stage
from .stages import extract, ingest, refine, seed, slice as slice_stage, verify
from .stages.traces import load_historical
from .teacher import Teacher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description="标准审查 SFT 数据流水线")
    parser.add_argument("--config", default="sft_pipeline/config.json")
    parser.add_argument("--resume", action="store_true", help="跳过已经生成的材料、种子、细化和验证")
    parser.add_argument("--max-docs", type=int, default=None, help="覆盖 config.max_docs；0 为全部")
    parser.add_argument("--max-samples", type=int, default=None, help="覆盖 verify.max_samples；0 为全部")
    parser.add_argument("--batch-docs", type=int, default=None, help="覆盖 config.batch_docs；0 为不分批")
    parser.add_argument("--clean-only", action="store_true", help="只用现有 verified.jsonl 重跑清洗，不调教师")
    parser.add_argument(
        "--drop-garbled",
        action="store_true",
        help="丢弃上次标记为乱码的文档：改名 txt，删除对应材料/种子/细化/验证，随后重抽",
    )
    args = parser.parse_args()
    _load_env(ROOT / ".env")
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.max_docs is not None:
        config["max_docs"] = args.max_docs
    if args.max_samples is not None:
        config.setdefault("verify", {})["max_samples"] = args.max_samples
    io_util.SAVE_DEBUG = bool(config.get("save_debug", False))
    paths = config["paths"]
    out = ROOT / paths["output"]
    out.mkdir(parents=True, exist_ok=True)
    if args.clean_only:
        _clean(out, use_verified=True, quota=config.get("quota"))
        return
    resume = args.resume or args.drop_garbled
    if not resume:
        for name in ("materials.jsonl", "seeds.jsonl", "refined.jsonl", "verified.jsonl", "review.jsonl", "sources.jsonl"):
            (out / name).unlink(missing_ok=True)
        shutil.rmtree(out / "clean", ignore_errors=True)
    if args.drop_garbled:
        _drop_garbled(out)

    max_docs = int(config.get("max_docs") or 0)
    max_drafts = int(config.get("max_drafts") or 0)
    batch_size = int(config.get("batch_docs") or 0)
    if args.batch_docs is not None:
        batch_size = args.batch_docs
    log(f"输出目录：{out}；max_docs={max_docs or '全部'}；max_drafts={max_drafts or '全部'}；batch_docs={batch_size or '不分批'}；resume={resume}")

    all_pdfs = extract.list_pdfs(ROOT / paths["standards"], max_docs)
    if batch_size > 0:
        batches = [all_pdfs[index:index + batch_size] for index in range(0, len(all_pdfs), batch_size)]
    else:
        batches = [all_pdfs] if all_pdfs else []
    if not batches:
        log("没有可处理的已发布标准")
        return
    log(f"分批：{len(all_pdfs)} 篇，共 {len(batches)} 批")

    drafts = ingest.load_drafts(ROOT / paths["uploads"], max_drafts)
    historical, skipped = load_historical(ROOT / paths["tasks"], drafts)
    write_jsonl(out / "drafts.jsonl", [item.to_dict() for item in drafts])
    write_jsonl(out / "historical_samples.jsonl", [item.to_dict() for item in historical])
    sources_by_id = {row.get("doc_id"): row for row in read_jsonl(out / "sources.jsonl") if row.get("doc_id")}
    log(f"入库准备：送审稿 {len(drafts)} 份，历史发现 {len(historical)} 条（跳过 {skipped}）")

    teacher = _teacher(config)
    verifier = _verifier(config, teacher)
    log(f"教师：{teacher.model} {teacher.base_url}")
    book = load_rulebook(ROOT / paths["rules"]) if paths.get("rules") else None

    done_materials = _done_materials(out / "materials.jsonl")
    done_seeds = _done_seeds(out / "seeds.jsonl")
    done_refine = _done_refine(out / "refined.jsonl")
    done_verify = _done_verify(out / "verified.jsonl")

    verify_config = dict(config.get("verify") or {})
    max_samples = int(verify_config.get("max_samples") or 0)
    budget = max_samples if max_samples > 0 else None

    for batch_index, batch in enumerate(batches, 1):
        log(f"=== 批次 {batch_index}/{len(batches)}：{len(batch)} 篇 ===")
        extract.run(
            ROOT / paths["standards"], out, 0, config.get("ocr"),
            ROOT / paths.get("ocr_cache", "data/minerU"), paths=batch,
        )
        published = [ingest.read_published(path) for path in batch]
        for doc in published:
            sources_by_id[doc.doc_id] = doc.to_dict()
        write_jsonl(out / "sources.jsonl", list(sources_by_id.values()))
        ready = sum(1 for doc in published if doc.text_status == "ready")
        log(f"本批入库：{len(published)} 篇，可用 {ready} 篇")
        batch_ids = {doc.doc_id for doc in published}

        slice_stage.run(published, out / "materials.jsonl", done_materials)
        batch_materials = [
            item for item in _materials(out)
            if item.doc_id in batch_ids and item.status == "ready"
        ]

        batch_seeds = []
        batch_refined = []
        if batch_materials:
            log("种子出题")
            seed.run(
                batch_materials, teacher, book, out / "seeds.jsonl", done_seeds,
                family_passes=config.get("family_passes"),
            )
            batch_seeds = [item for item in _samples(out / "seeds.jsonl") if item.doc_id in batch_ids]

            log("细化")
            refine.run(
                batch_seeds, teacher, book,
                out / "refined.jsonl", done_refine,
            )
            batch_refined = [item for item in _samples(out / "refined.jsonl") if item.doc_id in batch_ids]
        else:
            log("本批没有可用材料，跳过出题")

        verify_samples = batch_seeds + batch_refined + (historical if batch_index == 1 else [])
        if verify_samples:
            log("验证")
            _apply_standard_ids(verify_samples, out)
            batch_verify_config = dict(verify_config)
            if budget is not None:
                batch_verify_config["max_samples"] = budget
            counts = verify.run(
                verify_samples, verifier, book,
                out / "verified.jsonl", done_verify, batch_verify_config,
            )
            if budget is not None:
                budget -= sum(counts.values())
                log(f"验证预算剩余 {budget}")
                if budget <= 0:
                    log("达到 max_samples，停止后续批次")
                    break

    log("清洗")
    _clean(out, use_verified=bool((config.get("verify") or {}).get("enabled", True)), quota=config.get("quota"))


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


def _clean(out, use_verified=True, quota=None):
    verified_path = out / "verified.jsonl"
    if use_verified and verified_path.exists():
        samples = _samples(verified_path)
    else:
        samples = _samples(out / "seeds.jsonl") + _samples(out / "refined.jsonl") + _samples(out / "historical_samples.jsonl")
    _apply_standard_ids(samples, out)
    kept, reasons = clean_stage.prepare(samples, quota)
    splits = clean_stage.assign_splits(kept)
    by_split = {"train": [], "dev": [], "accept": [], "probe": []}
    for sample in kept:
        split = splits[sample.standard_id or sample.doc_id]
        by_split[split].append(clean_stage.to_messages(sample, split))
    for name, rows in by_split.items():
        write_jsonl(out / "clean" / f"{name}.jsonl", rows)
    summary = clean_stage.report(kept, splits, reasons, quota)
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
