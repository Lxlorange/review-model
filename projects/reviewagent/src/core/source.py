"""审查输入转换、清单和文件标识。"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from core.document import load

ROOT = Path(__file__).resolve().parents[4]
SUPPORTED = {".pdf", ".docx", ".md", ".txt"}


def mineru_convert(pdf: Path) -> str:
    cache_dir = ROOT / "data/minerU"
    cache_index_path = cache_dir / "index.json"
    if cache_index_path.is_file():
        try:
            cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache_index = {}
        stat = pdf.stat()
        for item in cache_index.values() if isinstance(cache_index, dict) else ():
            if not isinstance(item, dict) or item.get("name") != pdf.name:
                continue
            if item.get("size") != stat.st_size or item.get("mtime") != int(stat.st_mtime):
                continue
            md = cache_dir / str(item.get("md") or "")
            if md.is_file():
                print(f"    MinerU 缓存命中：{md.name}", flush=True)
                return md.read_text(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(ROOT / "projects/sft_data"))
    from sft_pipeline.mineru import MineruClient  # type: ignore

    print("    MinerU 解析中（首次较慢）", flush=True)
    return MineruClient().parse(pdf)


def parse_source(source: Path, work: Path, *, trace=None):
    """返回 (StructuredDocument, 解析后文本路径)。

    DOCX 走 LibreOffice → FODT：python-docx 会静默丢掉内容控件（w:sdt）里的
    文字，实测关键引导语和文件名称都藏在控件里。页图和段落来自同一份输入。
    """
    suffix = source.suffix.lower()
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"{source.stem}.md"
    if suffix == ".docx":
        from core.fodt import load_docx
        doc = load_docx(source, work, trace=trace)
        path.write_bytes(doc.text.encode("utf-8"))
        return doc, path
    if suffix == ".txt":
        doc = load(source)
        path.write_bytes(doc.text.encode("utf-8"))
        return doc, path
    if suffix == ".pdf":
        path.write_text(mineru_convert(source), encoding="utf-8")
    else:
        shutil.copy2(source, path)
    doc = load(path)
    if suffix == ".pdf":
        doc.source = "pdf"
        doc.notes = ["PDF 经 MinerU 转 Markdown，识别文字和表格结构需结合原页核实。"]
    path.write_bytes(doc.text.encode("utf-8"))
    return doc, path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_inputs(target: Path) -> list[Path]:
    if target.is_file():
        if target.suffix.lower() == ".jsonl":
            # 清单文件：每行 {"doc_id" 或 "source_text"}
            base = target.parent
            out = []
            for line in target.open(encoding="utf-8"):
                if not line.strip():
                    continue
                item = json.loads(line)
                name = item.get("source_text") or item.get("path") or ""
                if not name and item.get("doc_id"):
                    name = f"{item['doc_id']}.docx"
                path = Path(name) if Path(name).is_absolute() else base / name
                if path.is_file():
                    out.append(path)
                else:
                    raise FileNotFoundError(f"清单里的文件不存在：{path}")
            return out
        return [target]
    return [p for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED]
