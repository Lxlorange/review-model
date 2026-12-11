# -*- coding: utf-8 -*-
"""探测视觉端点的能力边界。

依次改变分辨率、图像边长、请求超时，记录成功/失败与耗时。
    python -m projects.tools.probe_vision --doc data/inputs/docx_sources/xxx.docx --page 7
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "projects/tools"
sys.path.insert(0, str(TOOLS))


def load_env():
    for line in (ROOT / "projects/eval_runner/.env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def endpoint(timeout: float) -> dict:
    keys = os.environ.get("VL_API_KEYS") or os.environ.get("VL_API_KEY") or ""
    return {"key": keys.split(",")[0].strip(),
            "base": (os.environ.get("VL_API_BASE_URL") or "").rstrip("/"),
            "model": os.environ.get("VL_MODEL_NAME") or "",
            "timeout": timeout}


def ask(image: Path, conf: dict, question: str) -> dict:
    import httpx
    data = base64.b64encode(image.read_bytes()).decode()
    payload = {
        "model": conf["model"],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
        ]}],
        "temperature": 0,
        "max_tokens": 256,
    }
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=conf["timeout"], trust_env=True) as client:
            response = client.post(f"{conf['base']}/chat/completions",
                                   headers={"Authorization": f"Bearer {conf['key']}",
                                            "Content-Type": "application/json"},
                                   json=payload)
        elapsed = time.perf_counter() - started
        if response.status_code != 200:
            return {"ok": False, "seconds": round(elapsed, 1),
                    "error": f"HTTP {response.status_code}: {response.text[:80]}"}
        body = response.json()
        text = str((body.get("choices") or [{}])[0].get("message", {}).get("content", ""))
        usage = body.get("usage") or {}
        return {"ok": True, "seconds": round(elapsed, 1), "answer": text.strip()[:120],
                "prompt_tokens": usage.get("prompt_tokens")}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "seconds": round(time.perf_counter() - started, 1),
                "error": f"{type(exc).__name__}: {str(exc)[:80]}"}


def render_pages(source: Path, out: Path, dpi: int, page: int) -> Path:
    import render
    pdf = render.docx_to_pdf(source, out) if source.suffix.lower() == ".docx" else source
    return render.pdf_to_images(pdf, out, dpi=dpi, page_number=page)[0]


def main():
    parser = argparse.ArgumentParser(description="视觉端点能力边界探测")
    parser.add_argument("--doc", required=True)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--out", default="data/runs/probe_vision")
    parser.add_argument("--question", default="这一页上有什么？只回答你确实看到的内容。")
    args = parser.parse_args()

    load_env()
    source = Path(args.doc)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"{'dpi':>5}{'KB':>8}{'超时':>6}{'耗时':>7}  结果")
    rows = []
    for dpi, timeout in ((150, 180), (120, 180), (100, 180), (80, 180),
                         (72, 180), (60, 180), (100, 60), (100, 30)):
        try:
            image = render_pages(source, out / f"dpi{dpi}", dpi, args.page)
        except Exception as exc:  # noqa: BLE001
            print(f"{dpi:>5}  渲染失败: {str(exc)[:60]}")
            continue
        size_kb = image.stat().st_size // 1024
        result = ask(image, endpoint(timeout), args.question)
        status = f"OK {result.get('answer', '')[:46]}" if result["ok"] else result["error"][:52]
        print(f"{dpi:>5}{size_kb:>8}{timeout:>6}{result['seconds']:>7}  {status}")
        rows.append({"dpi": dpi, "size_kb": size_kb, "timeout": timeout, **result})

    (out / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n明细 {out / 'result.json'}")


if __name__ == "__main__":
    main()