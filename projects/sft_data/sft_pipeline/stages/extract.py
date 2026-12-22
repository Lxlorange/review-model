# -*- coding: utf-8 -*-
"""已发布标准 PDF 的文本抽取：只走 MinerU（vlm-engine），不再用 PyMuPDF/LibreOffice。

流程：已有同名 txt -> 缓存 -> MinerU 提交/轮询/取 markdown -> 质量检查 -> 写 txt + 缓存。
"""

import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from ..io_util import drop_garbled_lines, garbled_reason, log
from ..mineru import MineruClient
from .ingest import _is_rule_file

CJK = re.compile(r"[㐀-鿿]")
MIN_CJK = 500
MIN_CJK_RATIO = 0.2


def list_pdfs(standards_dir, max_docs=0):
    root = Path(standards_dir) if standards_dir else None
    if root is None or not root.exists():
        return []
    paths = sorted(item for item in root.glob("*.pdf") if not _is_rule_file(item.name))
    return paths[:max_docs] if max_docs else paths


def run(standards_dir, out, max_docs=0, ocr_config=None, cache_dir=None, paths=None):
    report = {"pdf": 0, "existing": 0, "ocr": 0, "cache": 0, "garbled_existing": 0, "rejected": {}}
    if paths is None:
        paths = list_pdfs(standards_dir, max_docs)
    else:
        paths = [Path(item) for item in paths]
    if not paths:
        log("没有可抽取的 PDF，跳过文本抽取")
        return report
    ocr_config = ocr_config or {}
    ocr_base = ocr_config.get("base_url") or os.environ.get("MINERU_BASE_URL") or ""
    ocr = MineruClient(
        ocr_base,
        timeout_s=ocr_config.get("timeout_s", 7200),
        backend=ocr_config.get("backend", ""),
        lang=ocr_config.get("lang", "ch"),
        formula_enable=ocr_config.get("formula_enable", True),
        table_enable=ocr_config.get("table_enable", True),
        priority=ocr_config.get("priority", 100),
    ) if ocr_base else None
    cache = OcrCache(cache_dir) if cache_dir else None
    report["pdf"] = len(paths)
    rejected = Counter()
    log(f"抽文本：{len(paths)} 份 PDF；已有同名 txt 的跳过；其余走 MinerU")
    for index, path in enumerate(paths, 1):
        sidecar = path.with_suffix(".txt")
        if sidecar.exists():
            report["existing"] += 1
            if garbled_reason(sidecar.read_text(encoding="utf-8", errors="replace")):
                report["garbled_existing"] += 1
            continue
        if cache:
            cached = cache.get(path)
            if cached:
                sidecar.write_text(cached, encoding="utf-8")
                report["cache"] += 1
                log(f"[{index}/{len(paths)}] {path.name} -> 缓存 {len(cached)} 字")
                continue
        if ocr is None:
            rejected["未配置 MinerU"] += 1
            log(f"[{index}/{len(paths)}] {path.name} -> 未配置 MinerU")
            continue
        log(f"[{index}/{len(paths)}] {path.name} -> 提交 MinerU {ocr.backend}")
        try:
            text = drop_garbled_lines(ocr.parse(path))
        except Exception as exc:
            rejected[f"OCR失败: {type(exc).__name__}"] += 1
            log(f"[{index}/{len(paths)}] {path.name} -> OCR失败：{type(exc).__name__}: {exc}")
            continue
        reason = _quality_reason(text) or garbled_reason(text)
        if reason:
            rejected[reason] += 1
            log(f"[{index}/{len(paths)}] {path.name} -> 未通过：{reason}")
            continue
        sidecar.write_text(text, encoding="utf-8")
        report["ocr"] += 1
        if cache:
            cache.put(path, text)
        log(f"[{index}/{len(paths)}] {path.name} -> OCR {len(text)} 字")
    report["rejected"] = dict(rejected)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "extract_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"抽文本完成：OCR {report['ocr']} 份，缓存 {report['cache']} 份，已有 {report['existing']} 份")
    if report["garbled_existing"]:
        log(f"警告：已有 txt 中 {report['garbled_existing']} 份疑似乱码，建议删除同名 txt 后重抽")
    if rejected:
        log("未通过：" + json.dumps(dict(rejected), ensure_ascii=False))
    log(f"抽取报告：{report_path}")
    return report


def _quality_reason(text):
    if not text:
        return "空白"
    if "�" in text:
        return "含替换字符"
    cjk = len(CJK.findall(text))
    if cjk < MIN_CJK:
        return "汉字不足"
    dense = re.sub(r"\s+", "", text)
    if cjk / max(1, len(dense)) < MIN_CJK_RATIO:
        return "汉字占比低"
    return ""


class OcrCache:
    """data/minerU 下的 MinerU 结果缓存，索引写 index.json。"""

    def __init__(self, root):
        self.root = Path(root) if root else None
        self.index_path = self.root / "index.json" if self.root else None
        self.index = self._load()

    def _load(self):
        if not self.index_path or not self.index_path.is_file():
            return {}
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def key(self, path):
        stat = Path(path).stat()
        raw = f"{Path(path).name}|{stat.st_size}|{int(stat.st_mtime)}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def get(self, path):
        if not self.root:
            return ""
        item = self.index.get(self.key(path))
        if not isinstance(item, dict):
            return ""
        md = self.root / str(item.get("md") or "")
        if not md.is_file():
            return ""
        text = drop_garbled_lines(md.read_text(encoding="utf-8", errors="replace"))
        if _quality_reason(text) or garbled_reason(text):
            return ""
        return text

    def put(self, path, text):
        if not self.root:
            return
        text = drop_garbled_lines(text)
        self.root.mkdir(parents=True, exist_ok=True)
        key = self.key(path)
        md = self.root / f"{key}.md"
        md.write_text(text, encoding="utf-8")
        stat = Path(path).stat()
        self.index[key] = {
            "name": Path(path).name,
            "md": md.name,
            "chars": len(text),
            "size": stat.st_size,
            "mtime": int(stat.st_mtime),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.index_path.write_text(json.dumps(self.index, ensure_ascii=False, indent=2), encoding="utf-8")
