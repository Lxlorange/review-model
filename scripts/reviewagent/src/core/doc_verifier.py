"""
文档页面视觉验证模块

用途：
- 当 txt 提取丢失表、公式、图片、封面内容、编号、终结线等信息时
- 用多模态模型直接"看"原始文档页面来验证

工作流：
1. 将 docx/doc/pdf 指定页转为 PNG 图片（base64）
2. 调用多模态 VL 模型回答问题

管线：
- 通用: docx → LibreOffice(SO) → PDF → PyMuPDF(fitz) → PNG → base64
- macOS fallback: qlmanage（仅封面页缩略图）
"""

import logging
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path


logger = logging.getLogger(__name__)

from infrastructure.otel_tracer import get_tracer


def _find_pdftoppm() -> str:
    candidates = [
        "pdftoppm",
        "/Users/wangshang/miniconda3/bin/pdftoppm",
        "/usr/bin/pdftoppm",
        "/usr/local/bin/pdftoppm",
    ]
    for c in candidates:
        try:
            subprocess.run([c, "--version"], capture_output=True, timeout=5)
            return c
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            continue
    return None


def _find_libreoffice() -> str:
    """优先用 .env 里的 LIBREOFFICE_PATH。文件存在就直接用，不再跑 --version。"""
    configured = os.environ.get("LIBREOFFICE_PATH", "").strip().strip('"')
    candidates = [
        configured,
        "soffice",
        "soffice.com",
        "soffice.exe",
        "libreoffice",
        r"C:\Program Files\LibreOffice\program\soffice.com",
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.com",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/usr/bin/libreoffice",
        "/usr/local/bin/libreoffice",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if Path(candidate).is_file():
            return str(Path(candidate))
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _docx_to_pdf(docx_path: str, output_dir: str) -> str:
    lo = _find_libreoffice()
    if not lo:
        raise RuntimeError("LibreOffice not found. Cannot convert docx to PDF.")

    profile = Path(output_dir) / "lo_profile"
    profile.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [
            lo,
            f"-env:UserInstallation={profile.resolve().as_uri()}",
            "--headless",
            "--norestore",
            "--convert-to",
            "pdf",
            "--outdir",
            output_dir,
            docx_path,
        ],
        capture_output=True, text=True, timeout=300,
    )
    if r.returncode != 0:
        raise RuntimeError(f"LibreOffice conversion failed: {r.stderr}")

    pdf_path = Path(output_dir) / f"{Path(docx_path).stem}.pdf"
    if not pdf_path.exists():
        raise RuntimeError(f"PDF not generated at expected path: {pdf_path}")
    return str(pdf_path)


def _is_macos() -> bool:
    return sys.platform == "darwin"


def _sips_pdf_to_png(pdf_path: str, output_dir: str) -> str:
    """macOS built-in: convert first page of PDF to PNG via sips"""
    out_png = Path(output_dir) / f"{Path(pdf_path).stem}.png"
    r = subprocess.run(
        ["sips", "-s", "format", "png", "--resampleWidth", "1200",
         pdf_path, "--out", str(out_png)],
        capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"sips failed: {r.stderr}")
    if not out_png.exists():
        raise RuntimeError("sips did not produce output PNG")
    return str(out_png)


def _pdf_page_to_png(pdf_path: str, page: int, output_dir: str) -> str:
    """Convert PDF page to PNG using PyMuPDF (primary) with pdftoppm fallback."""
    doc = None
    try:
        import fitz
        doc = fitz.open(pdf_path)
        if page < 0 or page >= len(doc):
            raise RuntimeError(
                f"Page {page} out of range. PDF has {len(doc)} pages."
            )
        pix = doc[page].get_pixmap(dpi=200)
        out_png = Path(output_dir) / f"{Path(pdf_path).stem}-p{page}.png"
        pix.save(str(out_png))
        return str(out_png)
    except ImportError:
        logger.debug("PyMuPDF 不可用，尝试 pdftoppm 降级")
    finally:
        if doc:
            doc.close()

    # Fallback: pdftoppm
    pdftoppm = _find_pdftoppm()
    if pdftoppm:
        pdf_stem = Path(pdf_path).stem
        output_prefix = Path(output_dir) / pdf_stem
        r = subprocess.run(
            [pdftoppm, "-png", "-f", str(page + 1), "-l", str(page + 1), "-r", "200",
             pdf_path, str(output_prefix)],
            capture_output=True, text=True, timeout=60,
        )
        if r.returncode == 0:
            expected = Path(output_dir) / f"{pdf_stem}-{page + 1}.png"
            if expected.exists():
                return str(expected)
            pngs = sorted(Path(output_dir).glob("*.png"))
            if pngs:
                return str(pngs[-1])

    # Fallback: macOS sips (first page only)
    if _is_macos() and page == 0:
        return _sips_pdf_to_png(pdf_path, output_dir)

    raise RuntimeError(
        "Cannot render PDF page. Install PyMuPDF:\n"
        "  pip install pymupdf"
    )


def _docx_page_thumbnail(docx_path: str, output_dir: str) -> str:
    r = subprocess.run(
        ["qlmanage", "-t", "-s", "1024", "-o", output_dir, docx_path],
        capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"qlmanage failed: {r.stderr}")

    png_path = Path(output_dir) / f"{Path(docx_path).stem}.png"
    if png_path.exists():
        return str(png_path)

    pngs = sorted(Path(output_dir).glob("*.png"))
    if pngs:
        return str(pngs[-1])

    raise RuntimeError("qlmanage did not produce any PNG output")


@lru_cache(maxsize=128)
def get_page_image(doc_path: str, page: int = 0) -> str:
    """将文档指定页转为 base64 PNG 图片。

    Args:
        doc_path: 文档路径（.docx, .doc, .pdf）
        page: 页码（0=封面/第1页）

    Returns:
        base64 编码的 PNG 图片
    """
    path = Path(doc_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {doc_path}")

    with tempfile.TemporaryDirectory(prefix="doc_verify_") as tmpdir:
        ext = path.suffix.lower()

        if ext == ".pdf":
            png_path = _pdf_page_to_png(doc_path, page, tmpdir)

        elif ext in (".docx", ".doc"):
            lo = _find_libreoffice()
            if lo:
                pdf_path = _docx_to_pdf(doc_path, tmpdir)
                png_path = _pdf_page_to_png(pdf_path, page, tmpdir)
            else:
                if page == 0:
                    png_path = _docx_page_thumbnail(doc_path, tmpdir)
                else:
                    raise RuntimeError(
                        f"LibreOffice not installed. Cannot render page {page} of {ext} file. "
                        "Only page 0 (cover/first page) available via qlmanage.\n"
                        "Install LibreOffice for multi-page rendering:\n"
                        "  macOS: brew install --cask libreoffice\n"
                        "  Linux: apt-get install libreoffice-writer"
                    )
        else:
            raise ValueError(f"Unsupported file type: {ext} (supported: .docx, .doc, .pdf)")

        with open(png_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")


def verify_page(doc_path: str, question: str, page: int = 0, model: str = None):
    """用多模态模型验证文档某页的视觉内容。

    AI 自行判断何时调用：当你从 txt 提取的文档内容中发现信息缺失，
    或对封面/编号/表/图/公式等视觉内容有疑问时。

    Args:
        doc_path: 文档路径
        question: 验证问题，如 "封面是否有ICS号和CCS号？"
        page: 页码（0=封面/第1页）
        model: 多模态模型名称（默认取环境变量 VL_MODEL_NAME）

    Returns:
        (content: str, vl_usage: dict) — VL 模型的回答和 token 消耗字典
    """
    vl_model = model or os.environ.get("VL_MODEL_NAME")
    if not vl_model:
        return "错误：未配置多模态模型。请在 .env 中设置 VL_MODEL_NAME。", {}

    b64 = get_page_image(doc_path, page)

    from core.ai_client import LightAIClient
    vl_base = os.environ.get("VL_API_BASE_URL") or os.environ.get("API_BASE_URL", "")
    vl_keys_env = os.environ.get("VL_API_KEYS", "")
    vl_api_keys = [k.strip() for k in vl_keys_env.split(",") if k.strip()] if vl_keys_env else None
    client = LightAIClient(base_url=vl_base, api_keys=vl_api_keys, trace_kind="vision")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": question},
            ],
        }
    ]

    response = client.chat.completions.create(
        model=vl_model,
        messages=messages,
        temperature=0,
        seed=42,
        # VL_MAX_TOKENS 未配置时传空串，表示不发送 max_tokens（不回退到 MODEL_MAX_TOKENS）
        max_tokens=os.environ.get("VL_MAX_TOKENS", ""),
    )

    vl_usage = {}
    try:
        u = getattr(response, "usage", None) or {}
        vl_usage = {"prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0), "total_tokens": u.get("total_tokens", 0)}
    except Exception as e:
        logger.debug("提取 VL usage 失败: %s", e)

    # OTel: VL 调用 span
    _vl_tracer = get_tracer()
    if _vl_tracer:
        try:
            from infrastructure.otel_tracer import messages_to_otlp_json, assistant_output_to_otlp_json
            _vl_out_content = ""
            try:
                if response.choices:
                    _vl_out_content = response.choices[0].message.content or ""
            except Exception:
                pass
            _vl_span = _vl_tracer.start_span(
                f"chat {vl_model}",
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": os.environ.get("VL_PROVIDER_NAME", ""),
                    "gen_ai.request.model": vl_model,
                    "gen_ai.request.temperature": 0,
                    "gen_ai.input.messages": messages_to_otlp_json(messages, truncate=800),
                    "gen_ai.output.messages": assistant_output_to_otlp_json("assistant", _vl_out_content, truncate=800),
                    "gen_ai.usage.input_tokens": vl_usage.get("prompt_tokens", 0),
                    "gen_ai.usage.output_tokens": vl_usage.get("completion_tokens", 0),
                    "gen_ai.usage.total_tokens": vl_usage.get("total_tokens", 0),
                },
            )
            _vl_span.end()
        except Exception:
            pass

    vl_usage = {}
    try:
        u = getattr(response, "usage", None) or {}
        vl_usage = {"prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0), "total_tokens": u.get("total_tokens", 0)}
    except Exception as e:
        logger.debug("提取 VL usage 失败: %s", e)

    if response.choices:
        return (response.choices[0].message.content or ""), vl_usage
    return "", vl_usage


def _is_heading_candidate(text: str, font_size: float, is_bold: bool, page_texts: list) -> bool:
    text = text.strip()
    if not text or len(text) > 100:
        return False
    
    has_number = bool(re.match(r'^\d+(\.\d+)*(\s|$)', text))
    is_chapter = bool(re.match(r'^第[一二三四五六七八九十百]+章', text))
    
    if not (has_number or is_chapter):
        return False
    
    avg_font = sum(t.get("font_size", 0) for t in page_texts) / max(len(page_texts), 1)
    return font_size >= avg_font * 1.05 or is_bold


def _heading_sort_key(text: str) -> tuple:
    """为标题生成排序键，按章条层级排列。"""
    m = re.match(r'(\d+)(?:\.(\d+))?(?:\.(\d+))?', text)
    if m:
        parts = [int(g or 0) for g in m.groups()]
        return (0, parts[0], parts[1], parts[2])
    return (1, 0, 0, 0)


def _flatten_layout_pages(layout_data: dict) -> str:
    """将 PyMuPDF 布局数据压缩为 AI 易读的文本摘要。"""
    lines = ["【文档版面布局信息（PyMuPDF 确定性提取）】"]
    pages = layout_data.get("pages", [])
    if not pages:
        lines.append("（无布局数据）")
        return "\n".join(lines)

    cover = layout_data.get("cover", {})
    cover_parts = []
    for k in ("category", "ics", "ccs", "standard_number", "supersedes",
              "chinese_name", "english_name", "issue_date", "implement_date", "publisher"):
        v = cover.get(k)
        if v:
            cover_parts.append(f"{k}={v.strip()}")
    if cover_parts:
        lines.append("封面: " + ", ".join(cover_parts))

    all_headings = []
    for p in pages:
        pn = p.get("page_number", "?")
        info = [f"第{pn}页"]

        texts = p.get("text_blocks", [])
        heading_texts = [t["text"] for t in texts if t.get("is_heading")]
        if heading_texts:
            info.append(f"标题: {' | '.join(heading_texts)}")
            all_headings.extend(heading_texts)

        tables = p.get("tables", [])
        for tbl in tables:
            h = " | ".join(tbl.get("headers", [])[:5])
            r = tbl.get("rows", 0)
            info.append(f"表({r}行): [{h}]")

        figures = p.get("figures", [])
        for fig in figures:
            cap = fig.get("caption", "")[:40]
            info.append(f"{fig.get('label', '图')}: {cap}" if cap else fig.get("label", ""))

        formulas = p.get("formulas", [])
        for fmt in formulas:
            info.append(f"公式{fmt.get('label', '')}")

        lines.append("  ".join(info))

    lines.append("")
    if all_headings:
        all_headings.sort(key=_heading_sort_key)
        lines.append(f"全文标题列表: {' | '.join(all_headings)}")
    else:
        lines.append("全文标题列表: (无)")

    if layout_data.get("termination_line"):
        lines.append("")
        lines.append("终结线: 存在")

    lines.append("")
    lines.append("提示：以上信息由 PyMuPDF 从 PDF 中确定性提取（非模型预测），准确可靠。当 txt 提取的表结构、图编号、公式格式等视觉信息不足时，仍可调用 verify_doc_page 工具查看原始页面图片。")
    return "\n".join(lines)


def extract_layout_pymupdf(doc_path: str) -> dict:
    """用 PyMuPDF 秒级提取文档版面布局信息（标题层级、封面信息、终结线等）。

    替代 extract_all_pages_structure（原多模态 VL 预扫描），
    纯代码确定性提取，不调任何模型，不消耗 token。

    Args:
        doc_path: 文档路径（.docx/.doc/.pdf）

    Returns:
        {
            "cover": {"ics": "...", "ccs": "...", "standard_number": "...", "standard_name": "..."},
            "pages": [
                {
                    "page_number": 0,
                    "text_blocks": [
                        {"text": "...", "font_size": 16.0, "is_bold": true, "is_heading": true, "bbox": [x0, y0, x1, y1]}
                    ]
                }
            ],
            "termination_line": true/false,
            "total_pages": N
        }
        或 {"error": "错误说明"}
    """
    path = Path(doc_path)
    if not path.exists():
        return {"error": f"File not found: {doc_path}"}

    ext = path.suffix.lower()
    if ext not in (".docx", ".doc", ".pdf"):
        return {"error": f"Unsupported file type: {ext}"}

    try:
        import fitz
    except ImportError:
        return {"error": "PyMuPDF not installed. Run: pip install pymupdf"}

    own_tempdir = None
    try:
        if ext in (".docx", ".doc"):
            own_tempdir = tempfile.mkdtemp(prefix="layout_")
            pdf_path = _docx_to_pdf(doc_path, own_tempdir)
        else:
            pdf_path = doc_path

        pdf_doc = fitz.open(pdf_path)
        total_pages = len(pdf_doc)
        pages = []

        # 第一页提取封面信息
        cover = {"category": None, "ics": None, "ccs": None, "standard_number": None,
                 "supersedes": None, "chinese_name": None, "english_name": None,
                 "issue_date": None, "implement_date": None, "publisher": None}
        if total_pages > 0:
            first_page_text = pdf_doc[0].get_text("text")
            lines = [l.strip() for l in first_page_text.split("\n") if l.strip()]

            # 标准类别：包含"标准"二字且不以ICS/CCS/数字开头的行
            for l in lines:
                if re.match(r'^[^ICS\d].*标准', l) and len(l) < 30:
                    cover["category"] = l
                    break

            ics_m = re.search(r'ICS\s*[\d.]+\s*', first_page_text)
            if ics_m:
                cover["ics"] = ics_m.group().strip()
            ccs_m = re.search(r'CCS\s*[\w\d]+\s*', first_page_text)
            if ccs_m:
                cover["ccs"] = ccs_m.group().strip()

            # 标准编号：如 GB/T 1.1—2020, T/XXX 001-2024, 或报批稿的 XXXX
            sn_m = re.search(r'(?:ICS|CCS).*?((?:GB|GB/T|GB/Z|DB|Q/|T/|YY|JT|DL|JB|HG|SH|SY|NB|DL|YC)\s*[/\w\d]*[\s\u2013-]+\d{4}|XXXX)', first_page_text, re.DOTALL)
            if sn_m:
                cover["standard_number"] = sn_m.group(1).strip()

            # 被代替标准："代替"后跟的编号
            sup_m = re.search(r'代替\s*([^\d]*[\d]+[.\d]*[\s\u2013-]+[\dX]{4}[^\n]*)', first_page_text)
            if sup_m:
                cover["supersedes"] = sup_m.group(1).strip()

            # 中英文名称：通常在上半区、多于5个字、不含"ICS/CCS/GB/代替/发布/实施"的行
            candidates = []
            for l in lines:
                if len(l) >= 8 and not re.search(r'ICS|CCS|代替|发布|实施|标准$|^\d|^GB|^[A-Z]+/', l):
                    # 不是iccs/ccs/gb开头的行
                    if not re.match(r'^(ICS|CCS)\s', l):
                        candidates.append(l)

            # 英文名称：包含英文单词的行
            en_name = None
            cn_name = None
            for l in candidates:
                if re.search(r'[a-zA-Z]{4,}', l):
                    en_name = l
                    break
            # 中文名称：英文名称之前的候选行中字数最长的
            en_idx = candidates.index(en_name) if en_name and en_name in candidates else -1
            if en_idx > 0:
                cn_candidates = [c for c in candidates[:en_idx] if not re.search(r'\d{4}', c)]
                if cn_candidates:
                    cn_name = max(cn_candidates, key=len)

            if cn_name:
                cover["chinese_name"] = cn_name
            if en_name:
                cover["english_name"] = en_name

            # 发布/实施日期
            date_m = re.search(r'(\d{4}[\u2013-]\d{2}[\u2013-]\d{2})\s*发布', first_page_text)
            if date_m:
                cover["issue_date"] = date_m.group(1)
            date_m = re.search(r'(\d{4}[\u2013-]\d{2}[\u2013-]\d{2})\s*实施', first_page_text)
            if date_m:
                cover["implement_date"] = date_m.group(1)

            # 发布机构：最后几行中不含数字/ICS/CCS且多于2字的行
            for l in reversed(lines):
                if re.search(r'发布|委员会|总局|局$', l):
                    cover["publisher"] = l
                    break

        # 如果标准编号未找到（如报批稿封面复杂），fallback：从当前位置附近的文本块提取
        if not cover["standard_number"]:
            cover_blocks = pdf_doc[0].get_text("dict")["blocks"]
            for b in cover_blocks:
                if b.get("type") != 0:
                    continue
                for line in b.get("lines", []):
                    t = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                    m = re.search(r'\b\d+[.\u2013-]\d+[.\u2013-]\d{4}\b|\b\d{4}\b', t)
                    if m and "ICS" not in t and "CCS" not in t and len(t) < 30:
                        cover["standard_number"] = t
                        break

        # 逐页提取文本块并识别标题
        for i in range(total_pages):
            page = pdf_doc[i]
            blocks = page.get_text("dict")["blocks"]
            text_blocks = []
            for b in blocks:
                if b.get("type") != 0:
                    continue
                for line in b.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    line_text = "".join(s.get("text", "") for s in spans).strip()
                    if not line_text:
                        continue
                    max_font = max(s.get("size", 0) for s in spans)
                    is_bold = any("Bold" in s.get("font", "") for s in spans)
                    text_blocks.append({
                        "text": line_text,
                        "font_size": max_font,
                        "is_bold": is_bold,
                        "bbox": list(spans[0].get("bbox", [0, 0, 0, 0])),
                    })

            # 在当前页的所有文本块中识别标题
            for tb in text_blocks:
                tb["is_heading"] = _is_heading_candidate(
                    tb["text"], tb["font_size"], tb["is_bold"],
                    text_blocks
                )
            
            # 二次扫描：漏掉的纯编号标题（如 "4.5" 单独一行，font 误判）
            for tb in text_blocks:
                if tb["is_heading"]:
                    continue
                if re.match(r'^\d+(\.\d+)+$', tb["text"].strip()):
                    if tb["font_size"] >= 10:
                        tb["is_heading"] = True
            
            # 三次扫描：任何匹配章条编号模式的文本（不依赖 font），确保不遗漏
            seen = {tb["text"] for tb in text_blocks if tb["is_heading"]}
            for tb in text_blocks:
                if tb["is_heading"]:
                    continue
                t = tb["text"].strip()
                if t in seen:
                    continue
                if re.match(r'^\d+(\.\d+)*\s+\S', t) or re.match(r'^第[一二三四五六七八九十百]+章', t):
                    tb["is_heading"] = True
                    seen.add(t)

            pages.append({
                "page_number": i,
                "text_blocks": text_blocks,
            })

        # 二次遍历：提取表、公式、图题（需要 page 对象）
        for i in range(total_pages):
            page = pdf_doc[i]
            page_text = page.get_text("text")

            # 表：用 PyMuPDF 内置表格检测
            tables = []
            try:
                found = page.find_tables()
                for t in found.tables:
                    data = t.extract()
                    if not data or not data[0]:
                        continue
                    header = [str(c).strip() for c in data[0] if str(c).strip()]
                    row_count = max(0, len(data) - 1)
                    tables.append({
                        "headers": header,
                        "rows": row_count,
                    })
            except Exception as e:
                logger.debug("页面表格提取失败: %s", e)

            # 图题：匹配 "图 X" 或 "图X.X"
            figures = []
            for m in re.finditer(r'图\s*(\d+(?:\.\d+)?)\s*(.*?)(?=\n|$)', page_text):
                label = m.group(0).strip()
                caption = m.group(2).strip()
                if caption:
                    figures.append({"label": label.split()[0], "caption": caption})
                else:
                    figures.append({"label": label.strip()})

            # 公式编号：匹配 "(N)" 单独成行的模式
            formulas = []
            for m in re.finditer(r'\((\d+)\)\s*$', page_text, re.MULTILINE):
                num = m.group(1)
                formulas.append({"label": f"({num})"})

            pages[i]["tables"] = tables
            pages[i]["figures"] = figures
            pages[i]["formulas"] = formulas

        # 识别终结线（最后一页包含长破折号或水平线）
        has_termination_line = False
        if total_pages > 0:
            last_text = pdf_doc[-1].get_text("text")
            if re.search(r'_{4,}|——{2,}|\-{8,}|____', last_text):
                has_termination_line = True

        pdf_doc.close()

        return {
            "cover": cover,
            "pages": pages,
            "termination_line": has_termination_line,
            "total_pages": total_pages,
        }

    except Exception as e:
        return {"error": str(e)}

    finally:
        if own_tempdir and Path(own_tempdir).exists():
            import shutil
            try:
                shutil.rmtree(own_tempdir)
            except Exception as e:
                logger.warning("清理临时目录失败 %s: %s", own_tempdir, e)
