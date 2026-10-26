# -*- coding: utf-8 -*-
"""OCR 批处理后的收尾：失败文档按行清洗兜底，并把结果回填 data/minerU 缓存。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sft_pipeline.io_util import drop_garbled_lines, garbled_reason, log
from sft_pipeline.stages.extract import OcrCache, _quality_reason

REPORT = ROOT / "data/runs/sft/ocr_report.json"
STANDARDS = ROOT / "data/inputs/standards"
CACHE = ROOT / "data/minerU"


def main():
    if not REPORT.exists():
        log(f"没有 {REPORT}，跳过")
        return
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    cache = OcrCache(CACHE)
    for item in report:
        doc_id = item.get("doc_id") or ""
        pdf = STANDARDS / f"{doc_id}.pdf"
        txt = pdf.with_suffix(".txt")
        if not pdf.exists():
            log(f"{doc_id} -> 找不到 PDF，跳过")
            continue
        if item.get("status") == "ok" and txt.exists():
            cache.put(pdf, txt.read_text(encoding="utf-8"))
            continue
        backup = txt.with_suffix(".txt.garbled")
        if txt.exists():
            text = txt.read_text(encoding="utf-8", errors="replace")
        elif backup.exists():
            text = drop_garbled_lines(backup.read_text(encoding="utf-8", errors="replace"))
        else:
            log(f"{doc_id} -> 没有可兜底的文本")
            continue
        reason = _quality_reason(text) or garbled_reason(text)
        if reason:
            log(f"{doc_id} -> 兜底仍不合格：{reason}")
            continue
        txt.write_text(text, encoding="utf-8")
        cache.put(pdf, text)
        item["status"] = "salvaged"
        item["chars"] = len(text)
        log(f"{doc_id} -> 兜底成功 {len(text)} 字")
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"收尾完成；报告 {REPORT}")


if __name__ == "__main__":
    main()
