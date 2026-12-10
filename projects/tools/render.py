# -*- coding: utf-8 -*-
"""把 DOCX/PDF 渲染成页面图，并支持按原文定位裁剪。

    python -m projects.tools.render --path x.docx --out runs/r1/render
    python -m projects.tools.render --path x.docx --out r --quote "表 A.1"

依赖：
  DOCX → PDF 需要 LibreOffice（soffice）
  PDF  → 图   需要 PyMuPDF
两者缺任意一个时返回 available=False，调用方应跳过而非报错。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

SOFFICE_CANDIDATES = (
    "soffice", "libreoffice",
    "/usr/bin/soffice", "/usr/lib/libreoffice/program/soffice",
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
)


def find_soffice() -> str:
    env = os.environ.get("SOFFICE_BIN", "")
    if env and Path(env).is_file():
        return env
    for name in SOFFICE_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
        if Path(name).is_file():
            return name
    return ""


def has_pymupdf() -> bool:
    try:
        import pymupdf  # noqa: F401
        return True
    except ImportError:
        try:
            import fitz  # noqa: F401
            return True
        except ImportError:
            return False


@dataclass
class Rendered:
    available: bool
    pdf: str = ""
    pages: int = 0
    images: list[str] = None
    reason: str = ""

    def to_dict(self):
        return {"available": self.available, "pdf": self.pdf, "pages": self.pages,
                "images": self.images or [], "reason": self.reason}


def docx_to_pdf(docx_path: Path, out_dir: Path) -> Path:
    soffice = find_soffice()
    if not soffice:
        raise RuntimeError("未找到 LibreOffice，无法渲染 DOCX")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        # Windows 下必须用 file:/// 加正斜杠，否则 LibreOffice 会写临时文件失败
        profile_uri = Path(profile).as_uri()
        cmd = [soffice, "--headless", "--norestore",
               f"-env:UserInstallation={profile_uri}",
               "--convert-to", "pdf", "--outdir", str(out_dir), str(docx_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    target = out_dir / f"{docx_path.stem}.pdf"
    if not target.is_file():
        raise RuntimeError(
            f"LibreOffice 转换失败：{result.stderr[:200] or result.stdout[:200]}")
    return target


def pdf_to_images(pdf_path: Path, out_dir: Path, dpi: int = 150, *, page_number: int | None = None) -> list[Path]:
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    out_dir.mkdir(parents=True, exist_ok=True)
    images = []
    scale = dpi / 72.0
    with pymupdf.open(str(pdf_path)) as document:
        if page_number is not None and not 1 <= page_number <= len(document):
            raise ValueError(f"核验页 {page_number} 超出 PDF 范围")
        numbers = (page_number,) if page_number is not None else range(1, len(document) + 1)
        for number in numbers:
            pixmap = document[number - 1].get_pixmap(matrix=pymupdf.Matrix(scale, scale))
            target = out_dir / f"page_{number:03d}.png"
            pixmap.save(str(target))
            images.append(target)
    return images


def locate(pdf_path: Path, quote: str, dpi: int = 150, *, all_pages: bool = False) -> list[dict]:
    """在 PDF 里找原文，返回所在页与像素 bbox。"""
    if not quote.strip():
        return []
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    scale = dpi / 72.0
    hits = []
    document = pymupdf.open(str(pdf_path))
    for number, page in enumerate(document, 1):
        for rect in page.search_for(quote if all_pages else quote[:60]):
            hits.append({
                "page": number,
                "bbox": [round(rect.x0 * scale), round(rect.y0 * scale),
                         round(rect.x1 * scale), round(rect.y1 * scale)],
            })
        if hits and not all_pages:
            break
    document.close()
    return hits


def crop(pdf_path: Path, hit: dict, out_path: Path, padding: int = 120, dpi: int = 150) -> Path:
    """裁出问题区域，带上下文留白。区域无效时退化为整页。"""
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf
    scale = dpi / 72.0
    document = pymupdf.open(str(pdf_path))
    page = document[hit["page"] - 1]
    x0, y0, x1, y1 = hit["bbox"]
    box = pymupdf.Rect(max(0, x0 - padding) / scale, max(0, y0 - padding) / scale,
                       min(page.rect.width, x1 + padding) / scale,
                       min(page.rect.height, y1 + padding) / scale)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if box.width < 1 or box.height < 1:
        # 定位失败或 bbox 无效，退化为整页
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
    else:
        pixmap = page.get_pixmap(clip=box, matrix=pymupdf.Matrix(scale, scale))
    pixmap.save(str(out_path))
    document.close()
    return out_path


def render(source: Path, out_dir: Path, dpi: int = 150) -> Rendered:
    """DOCX/PDF → 页面图。不可用时返回 available=False，不抛异常。"""
    if not has_pymupdf():
        return Rendered(False, reason="缺少 PyMuPDF")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix.lower()
    try:
        if suffix == ".pdf":
            pdf = source
        elif suffix == ".docx":
            if not find_soffice():
                return Rendered(False, reason="未找到 LibreOffice，DOCX 无法渲染")
            pdf = docx_to_pdf(source, out_dir)
        else:
            return Rendered(False, reason=f"不支持的格式 {suffix}")
        images = pdf_to_images(pdf, out_dir, dpi)
        return Rendered(True, pdf=str(pdf), pages=len(images),
                        images=[str(p) for p in images])
    except Exception as exc:  # noqa: BLE001
        return Rendered(False, reason=f"{type(exc).__name__}: {exc}"[:200])


def main():
    parser = argparse.ArgumentParser(description="渲染文档为页面图")
    parser.add_argument("--path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--quote", default="", help="定位这段文字并裁剪")
    args = parser.parse_args()

    source = Path(args.path)
    result = render(source, Path(args.out), args.dpi)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    if not result.available:
        print(f"\n渲染不可用：{result.reason}")
        print("DOCX 需要 LibreOffice（装好后可用 SOFFICE_BIN 指定路径）")
        return
    if args.quote:
        hits = locate(Path(result.pdf), args.quote, args.dpi)
        print(f"\n定位「{args.quote}」：{len(hits)} 处")
        for index, hit in enumerate(hits[:3], 1):
            target = Path(args.out) / f"crop_{index}.png"
            crop(Path(result.pdf), hit, target, dpi=args.dpi)
            print(f"  第 {hit['page']} 页 bbox={hit['bbox']} -> {target}")


if __name__ == "__main__":
    main()