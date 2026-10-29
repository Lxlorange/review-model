# -*- coding: utf-8 -*-
"""已发布标准 PDF 的文本抽取：先读文字层，不合格再走天枢 OCR。"""

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from ..io_util import drop_garbled_lines, garbled_reason, log
from .ingest import _is_rule_file

CJK = re.compile(r"[㐀-鿿]")
MIN_CJK = 500
MIN_CJK_RATIO = 0.2
POLL_SECONDS = 10


def list_pdfs(standards_dir, max_docs=0):
    root = Path(standards_dir) if standards_dir else None
    if root is None or not root.exists():
        return []
    paths = sorted(item for item in root.glob("*.pdf") if not _is_rule_file(item.name))
    return paths[:max_docs] if max_docs else paths


def run(standards_dir, out, max_docs=0, ocr_config=None, cache_dir=None, paths=None):
    report = {"pdf": 0, "existing": 0, "text": 0, "ocr": 0, "cache": 0, "garbled_existing": 0, "rejected": {}}
    if paths is None:
        paths = list_pdfs(standards_dir, max_docs)
    else:
        paths = [Path(item) for item in paths]
    if not paths:
        log("没有可抽取的 PDF，跳过文本抽取")
        return report
    ocr_config = ocr_config or {}
    ocr = OcrClient(ocr_config["base_url"], ocr_config.get("timeout_s", 7200)) if ocr_config.get("base_url") else None
    cache = OcrCache(cache_dir) if cache_dir else None
    report["pdf"] = len(paths)
    rejected = Counter()
    log(f"抽文本：{len(paths)} 份 PDF，已有同名 txt 的会跳过")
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
        started = time.monotonic()
        source, text, reason = "text", "", ""
        try:
            text = drop_garbled_lines(_extract(path))
            reason = _quality_reason(text) or garbled_reason(text)
        except Exception as exc:
            reason = f"抽取失败: {type(exc).__name__}"
        if reason and ocr is not None:
            log(f"[{index}/{len(paths)}] {path.name} -> 提交 MinerU OCR")
            try:
                text = drop_garbled_lines(ocr.parse(path))
                reason = _quality_reason(text) or garbled_reason(text)
                source = "ocr"
            except Exception as exc:
                reason = f"OCR失败: {type(exc).__name__}"
                text = ""
        elapsed = time.monotonic() - started
        if reason:
            rejected[reason] += 1
            log(f"[{index}/{len(paths)}] {path.name} -> 未通过：{reason} ({elapsed:.1f}s)")
            continue
        sidecar.write_text(text, encoding="utf-8")
        report[source] += 1
        if source == "ocr" and cache:
            cache.put(path, text)
        label = "文字层" if source == "text" else "OCR"
        log(f"[{index}/{len(paths)}] {path.name} -> {label} {len(text)} 字 ({elapsed:.1f}s)")
    report["rejected"] = dict(rejected)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "extract_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"抽文本完成：文字层 {report['text']} 份，OCR {report['ocr']} 份，已有 {report['existing']} 份")
    if report["garbled_existing"]:
        log(f"警告：已有 txt 中 {report['garbled_existing']} 份疑似乱码，建议删除同名 txt 后重抽")
    if rejected:
        log("未通过：" + json.dumps(dict(rejected), ensure_ascii=False))
    log(f"抽取报告：{report_path}")
    return report


def _extract(path):
    import fitz

    with fitz.open(str(path)) as doc:
        text = "\n".join(page.get_text() for page in doc)
    return text.replace("\r\n", "\n").strip()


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


class OcrClient:
    """天枢解析服务：提交 → 轮询 → 取 markdown。"""

    def __init__(self, base_url, timeout_s=7200):
        self.base = str(base_url or "").rstrip("/")
        self.timeout = float(timeout_s)

    def parse(self, path):
        task_id = self._submit(path)
        try:
            self._wait(task_id)
            return self._fetch(task_id)
        except Exception:
            try:
                self._request("DELETE", f"/api/v1/tasks/{task_id}")
            except Exception:
                pass
            raise

    def _submit(self, path):
        body, boundary = _multipart(Path(path))
        payload = self._request(
            "POST",
            "/api/v1/tasks/submit",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        task_id = payload.get("task_id")
        if not task_id:
            raise RuntimeError(f"提交 OCR 失败：{str(payload)[:200]}")
        return str(task_id)

    def _wait(self, task_id):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            payload = self._request("GET", f"/api/v1/tasks/{task_id}")
            status = str(payload.get("status") or (payload.get("data") or {}).get("status") or "").lower()
            if status == "completed":
                return
            if status == "failed":
                raise RuntimeError(f"OCR 任务失败：{str(payload)[:200]}")
            time.sleep(POLL_SECONDS)
        raise TimeoutError(f"OCR 任务 {task_id} 超时")

    def _fetch(self, task_id):
        payload = self._request("GET", f"/api/v1/tasks/{task_id}/data")
        data = payload.get("data") or {}
        content = (data.get("markdown") or {}).get("content") or ""
        if content:
            return str(content).strip()
        items = (data.get("content_list") or {}).get("content") or []
        return "\n".join(
            str(item.get("text") or "") for item in items
            if isinstance(item, dict) and item.get("text")
        ).strip()

    def _request(self, method, path, data=None, headers=None):
        request = urllib.request.Request(self.base + path, data=data, headers=headers or {}, method=method)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


class OcrCache:
    """data/minerU 下的 OCR 结果缓存，索引写 index.json。"""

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


def _multipart(path):
    boundary = "----sft" + uuid.uuid4().hex
    fields = {
        "backend": "pipeline",
        "lang": "ch",
        "method": "auto",
        "formula_enable": "true",
        "table_enable": "true",
        "priority": "100",
    }
    chunks = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode("utf-8")
        for key, value in fields.items()
    ]
    chunks.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="upload.pdf"\r\n'
        f"Content-Type: application/pdf\r\n\r\n".encode("utf-8")
    )
    chunks.append(path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), boundary
