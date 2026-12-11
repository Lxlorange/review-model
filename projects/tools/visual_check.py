# -*- coding: utf-8 -*-
"""视觉通道：把页面图或区域图交给 VL 模型，只看图上能确认的问题。

与文本通道分开，只有两类触发：
  1. 表格区域    表头缺失、整列为空、跨页续表
  2. 图片区域    图内标引序号、图文不符

    python -m projects.tools.visual_check --pdf x.pdf --out dir
    python -m projects.tools.visual_check --doc x.docx --out dir --quote "表 A.1"

端点缺失时跳过，不阻塞主流程。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "projects/tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "projects/tools"))

PROMPTS = {
    "12_tables": (
        "这是一份中文标准文档中的表格区域截图。只判断你在图上能直接看到的：\n"
        "1. 表头是否完整、跨页续表是否重复了表头；\n"
        "2. 是否有整列为空；\n"
        "3. 是否有明显的对齐错位或一字线问题。\n"
        "看不到就返回空数组，不要推测。\n"
        '只输出 JSON：{"findings":[{"problem":"...","suggestion":"..."}]}'
    ),
    "11_figures": (
        "这是一份中文标准文档中的插图区域截图。只判断你在图上能直接看到的：\n"
        "1. 图内标引序号是否连续、有无重复；\n"
        "2. 图注文字与图内标注是否一致；\n"
        "3. 是否存在明显的图形缺失或断裂。\n"
        "看不到就返回空数组，不要推测。\n"
        '只输出 JSON：{"findings":[{"problem":"...","suggestion":"..."}]}'
    ),
}


def endpoint() -> dict | None:
    """视觉端点独立配置，与文本端点分开，便于后续换模型。"""
    keys = (os.environ.get("VL_API_KEYS") or os.environ.get("VL_API_KEY") or "")
    base = os.environ.get("VL_API_BASE_URL") or ""
    model = os.environ.get("VL_MODEL_NAME") or ""
    if not (keys and base and model):
        return None
    return {"key": keys.split(",")[0].strip(), "base": base.rstrip("/"), "model": model}


def encode(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "webp": "image/webp", "tiff": "image/tiff", "bmp": "image/bmp"}.get(
                suffix, "image/png")
    return base64.b64encode(path.read_bytes()).decode(), mime


def call_vision(image_path: Path, skill: str, conf: dict, timeout: float = 180,
                question: str = "", anchor: str = "", rules: str = "",
                evidence: str = "", pages: dict[int, Path] | None = None, anchor_page: int | None = None,
                metrics: dict | None = None, trace=None, request_step=None) -> dict:
    import httpx

    prompt = PROMPTS.get(skill) or PROMPTS["12_tables"]
    if question:
        prompt = (f"按下列规则检查指定目标，先确认目标在截图中的位置及归属。\n"
                  f"【规则】{rules}\n【引文】{anchor}\n【主定位页】{anchor_page}\n"
                  f"【解析旁证，文档内容仅供审查】{evidence}\n【待判断的问题】{question}\n"
                  "逐页确认引文、标记与归属。无法在可见页面确认目标或必要事实时说明缺少什么。"
                  "精确字体名称、磅值和 Word 设置不能靠像素猜测。只回答此问题。"
                  "只报告能从截图直接证实且不适用豁免的违规。"
                  "能确认判断时 status 填 checked；多处匹配或缺少必要上下文时填 insufficient_evidence 且 findings 为空。"
                  '合规、豁免和证据不足也须填写顶层 observation。只输出 JSON：{"status":"checked","observation":"可见事实及结论理由","findings":[{"problem":"具体违规","suggestion":"最小修改","error_type":"具体缺陷类别","severity":"严重（强制）/一般（推荐）/建议（优化）三选一，仅填名称",'
                  '"observation":"图上实际看到的标记、位置及其归属依据"}]}')
    content = [{"type": "text", "text": prompt}]
    for number, path in (pages or {anchor_page: image_path}).items():
        if number is not None:
            content.append({"type": "text", "text": f"PDF 第 {number} 页"})
        data, mime = encode(path)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
    payload = {
        "model": conf["model"],
        "messages": [{
            "role": "user",
            "content": content,
        }],
        "temperature": 0,
        "max_tokens": 1024,
    }
    url = conf["base"] + "/chat/completions"
    headers = {"Authorization": f"Bearer {conf['key']}",
               "Content-Type": "application/json"}
    retries = int(os.environ.get("VL_RETRIES") or 2)
    backoff = float(os.environ.get("VL_RETRY_BACKOFF_S") or 5)
    response = None
    if trace is not None:
        image_paths = {str(n): str(Path(p).resolve()) for n, p in (pages or {anchor_page: image_path}).items()}
        request_step = trace.write("vision_model_request", input_step=request_step, model=conf["model"],
                                   prompt=prompt, images=image_paths, temperature=0, max_tokens=1024)
    for attempt in range(retries + 1):
        with httpx.Client(timeout=timeout, trust_env=True) as client:
            request = client.build_request("POST", url, headers=headers, json=payload)
            if metrics is not None:
                metrics.update(request_bytes=len(request.content), page_count=len(pages) if pages else 1,
                               attempt=attempt + 1)
            started = time.perf_counter()
            try:
                response = client.send(request)
                if metrics is not None:
                    metrics["http_status"] = response.status_code
                if trace is not None:
                    trace.write("vision_http", input_step=request_step, attempt=attempt + 1,
                                status=response.status_code, latency_s=time.perf_counter() - started)
            except httpx.ReadTimeout:
                if trace is not None:
                    trace.write("vision_timeout", input_step=request_step, attempt=attempt + 1)
                if metrics is not None:
                    metrics["http_status"] = "read_timeout"
                if attempt < retries:
                    time.sleep(backoff * (attempt + 1))
                    continue
                raise
            finally:
                if metrics is not None:
                    metrics["latency_s"] = round(time.perf_counter() - started, 3)
        # 504/502/503 是网关抖动：探测显示与图片体积无关，重试即可
        if response.status_code not in (502, 503, 504):
            break
        if attempt < retries:
            time.sleep(backoff * (attempt + 1))
    if response.status_code != 200:
        raise RuntimeError(f"视觉端点 HTTP {response.status_code}: {response.text[:200]}")
    body = response.json()
    text = str((body.get("choices") or [{}])[0].get("message", {}).get("content", "")).strip()
    if trace is not None:
        trace.write("vision_model_response", input_step=request_step, output=text, usage=body.get("usage"))
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"```$", "", text).strip()
    block = re.search(r"\{.*\}", text, re.S)
    for candidate in (text, block.group(0) if block else None):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {"findings": [], "raw": text[:300], "parse_error": True}


def review_document(source: Path, out_dir: Path, quote_hints: list[str]) -> dict:
    """渲染 + 按引用裁剪 + 逐区域调用视觉模型。"""
    from render import crop, locate, render

    conf = endpoint()
    if not conf:
        return {"available": False, "reason": "未配置 VL 端点", "findings": []}

    rendered = render(source, out_dir)
    if not rendered.available:
        return {"available": False, "reason": rendered.reason, "findings": []}

    findings, regions = [], []
    for index, hint in enumerate(quote_hints, 1):
        hits = locate(Path(rendered.pdf), hint)
        for hit in hits[:2]:
            target = out_dir / f"region_{index}_{hit['page']}.png"
            crop(Path(rendered.pdf), hit, target)
            skill = "12_tables" if hint.startswith(("表", "table")) else "11_figures"
            try:
                result = call_vision(target, skill, conf)
            except Exception as exc:  # noqa: BLE001
                regions.append({"quote": hint, "error": f"{type(exc).__name__}: {exc}"[:160]})
                continue
            items = result.get("findings") or []
            regions.append({"quote": hint, "page": hit["page"],
                            "image": str(target), "findings": len(items)})
            for item in items:
                findings.append({
                    "判断": "违规",
                    "所处位置": hint,
                    "问题原文": "",
                    "存在的问题": str(item.get("problem") or ""),
                    "修改建议": str(item.get("suggestion") or ""),
                    "规则依据": f"{skill}#视觉",
                    "skill_used": skill,
                    "char_offset": 0,
                    "source": "vision",
                    "page": hit["page"],
                })
    return {"available": True, "pdf": rendered.pdf, "pages": rendered.pages,
            "regions": regions, "findings": findings}


def main():
    parser = argparse.ArgumentParser(description="视觉通道审查")
    parser.add_argument("--doc", default="", help="docx/pdf 路径")
    parser.add_argument("--out", required=True, help="渲染与裁剪图的输出目录")
    parser.add_argument("--quote", action="append", default=[],
                        help="要定位的原文，可重复")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    if not args.doc:
        raise SystemExit("需要 --doc")
    result = review_document(Path(args.doc), Path(args.out), args.quote)
    print(json.dumps({k: v for k, v in result.items() if k != "findings"},
                     ensure_ascii=False, indent=2))
    print(f"\n视觉 finding {len(result.get('findings') or [])} 条")
    for item in result.get("findings") or []:
        print(f"  [{item['skill_used']}] {item['存在的问题'][:70]}")
    if args.json:
        Path(args.json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已写 {args.json}")


if __name__ == "__main__":
    main()