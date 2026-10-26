# -*- coding: utf-8 -*-
"""用 MinerU 重抽乱码或缺文本的已发布标准。

默认处理 sources.jsonl 里 text_status 为 garbled/pending 的文档：
  1. 旧 .txt 改名为 .txt.garbled；
  2. 调 MinerU 重新解析；
  3. 过汉字占比和伪汉字检查后写回 .txt；
  4. --purge 时把材料/种子/细化/验证里这些文档的旧行清掉，并先备份。

在仓库根目录执行：
    python scripts/tools/reocr_garbled.py --purge
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sft_pipeline.io_util import drop_garbled_lines, garbled_reason, log, read_jsonl, write_jsonl
from sft_pipeline.stages.extract import OcrCache, OcrClient, _quality_reason

PURGE_FILES = ("materials.jsonl", "seeds.jsonl", "refined.jsonl", "verified.jsonl", "review.jsonl")


def main():
    parser = argparse.ArgumentParser(description="用 MinerU 重抽乱码/缺文本的已发布标准")
    parser.add_argument("--sources", default="data/runs/sft/sources.jsonl")
    parser.add_argument("--output", default="data/runs/sft")
    parser.add_argument("--base-url", default="http://10.100.100.99:8000")
    parser.add_argument("--cache", default="data/minerU")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--docs", default="", help="逗号分隔的 doc_id 片段；留空表示 garbled/pending 全部")
    parser.add_argument("--purge", action="store_true", help="清理这些文档在材料/种子/细化/验证里的旧行")
    args = parser.parse_args()

    sources = read_jsonl(ROOT / args.sources)
    wanted = [item.strip() for item in args.docs.split(",") if item.strip()]
    docs = []
    for row in sources:
        if wanted:
            if any(item in (row.get("doc_id") or "") for item in wanted):
                docs.append(row)
        elif row.get("text_status") in ("garbled", "pending"):
            docs.append(row)
    if not docs:
        log("没有需要重抽的文档")
        return

    client = OcrClient(args.base_url, timeout_s=args.timeout)
    cache = OcrCache(ROOT / args.cache)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    report = []
    log(f"待重抽 {len(docs)} 篇")
    for index, row in enumerate(docs, 1):
        pdf = Path(row.get("pdf_path") or "")
        if not pdf.is_absolute():
            pdf = ROOT / pdf
        doc_id = str(row.get("doc_id") or pdf.stem)
        txt = pdf.with_suffix(".txt")
        if txt.exists():
            backup = txt.with_suffix(".txt.garbled")
            if backup.exists():
                backup.unlink()
            txt.rename(backup)
            log(f"[{index}/{len(docs)}] {doc_id} 旧 txt 已备份为 .txt.garbled")
        started = time.monotonic()
        text = cache.get(pdf)
        source = "cache"
        reason = ""
        if not text:
            source = "ocr"
            try:
                text = client.parse(pdf)
            except Exception as exc:
                text = ""
                reason = f"{type(exc).__name__}: {exc}"
            if text:
                text = drop_garbled_lines(text)
            if text and not reason:
                reason = _quality_reason(text) or garbled_reason(text)
            if text and not reason:
                cache.put(pdf, text)
        elapsed = round(time.monotonic() - started, 1)
        if not text or reason:
            report.append({"doc_id": doc_id, "status": "failed", "reason": reason or "空文本", "seconds": elapsed})
            log(f"[{index}/{len(docs)}] {doc_id} -> 失败：{reason or '空文本'} ({elapsed}s)")
            continue
        txt.write_text(text, encoding="utf-8")
        report.append({"doc_id": doc_id, "status": "ok", "source": source, "chars": len(text), "seconds": elapsed})
        log(f"[{index}/{len(docs)}] {doc_id} -> {source} {len(text)} 字 ({elapsed}s)")

    report_path = output / "ocr_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"重抽完成：成功 {sum(1 for item in report if item['status'] == 'ok')}，失败 {sum(1 for item in report if item['status'] != 'ok')}；报告 {report_path}")

    if args.purge:
        ok_docs = {item["doc_id"] for item in report if item["status"] == "ok"}
        _purge(output, ok_docs)


def _purge(output, doc_ids):
    if not doc_ids:
        return
    backup_dir = output.parent / f"_backup_before_ocr_{time.strftime('%Y%m%d_%H%M%S')}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in PURGE_FILES:
        path = output / name
        if not path.exists():
            continue
        shutil.copy2(path, backup_dir / name)
        rows = read_jsonl(path)
        kept = [row for row in rows if str(row.get("doc_id") or "") not in doc_ids]
        write_jsonl(path, kept)
        log(f"{name}: {len(rows)} -> {len(kept)}")
    log(f"旧样本已备份到 {backup_dir}；下次 --resume 会按新文本重生成这些文档的材料/种子/细化")


if __name__ == "__main__":
    main()
