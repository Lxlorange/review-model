# -*- coding: utf-8 -*-
"""视觉通道：对表格截图和插图做单独审查。

与文本通道分开：它不参与段落审查，只处理「文本看不到的东西」——
表头是否重复、单元格是否为空、图的标引序号与图内是否一致。

    python -m projects.tools.visual_check --image table.png --skill 12_tables
    python -m projects.tools.visual_check --doc x.docx --skill 11_figures

没有配置视觉端点时不报错，只是跳过并说明原因。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PROMPTS = {
    "11_figures": (
        "这是一份中文标准文档中的插图区域。只判断你能直接看到的：\n"
        "1. 图内标引序号（1、2、3…）是否连续、是否有重复；\n"
        "2. 图中文字与图题是否一致；\n"
        "3. 是否存在明显的图形缺失或断裂。\n"
        "看不到就返回空数组，不要推测。\n"
        '只输出 JSON：{"findings":[{"problem":"...","suggestion":"..."}]}'
    ),
    "12_tables": (
        "这是一份中文标准文档中的表格区域。只判断你能直接看到的：\n"
        "1. 表头是否完整、跨页续表是否重复了表头；\n"
        "2. 是否有整列为空；\n"
        "3. 是否有明显的对齐错位或一字线问题。\n"
        "看不到就返回空数组，不要推测。\n"
        '只输出 JSON：{"findings":[{"problem":"...","suggestion":"..."}]}'
    ),
}


def endpoint() -> dict | None:
    keys = os.environ.get("VL_API_KEYS") or os.environ.get("VL_API_KEY") or ""
    base = os.environ.get("VL_API_BASE_URL") or ""
    model = os.environ.get("VL_MODEL_NAME") or ""
    if not (keys and base and model):
        return None
    return {"key": keys.split(",")[0].strip(), "base": base.rstrip("/"), "model": model}


def encode(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "webp": "image/webp"}.get(suffix, "image/png")
    return base64.b64encode(path.read_bytes()).decode(), mime


def call_vision(image_path: Path, skill: str, conf: dict, timeout: float = 120) -> dict:
    import httpx

    prompt = PROMPTS.get(skill) or PROMPTS["12_tables"]
    data, mime = encode(image_path)
    payload = {
        "model": conf["model"],
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
            ],
        }],
        "temperature": 0,
        "max_tokens": 1024,
    }
    url = conf["base"] + "/chat/completions"
    headers = {"Authorization": f"Bearer {conf['key']}", "Content-Type": "application/json"}
    with httpx.Client(timeout=timeout, trust_env=True) as client:
        response = client.post(url, headers=headers, json=payload)
    if response.status_code != 200:
        raise RuntimeError(f"视觉端点 HTTP {response.status_code}: {response.text[:200]}")
    body = response.json()
    text = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
    text = str(text).strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text[text.find("{"):] if "{" in text else text
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"findings": [], "raw": text[:400], "parse_error": True}
    return parsed if isinstance(parsed, dict) else {"findings": [], "raw": text[:400]}


def main():
    parser = argparse.ArgumentParser(description="视觉通道审查")
    parser.add_argument("--image", default="")
    parser.add_argument("--skill", default="12_tables",
                        choices=sorted(PROMPTS))
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    if not args.image:
        raise SystemExit("需要 --image")

    conf = endpoint()
    image_path = Path(args.image)
    if not conf:
        print("未配置视觉端点（VL_API_KEYS / VL_API_BASE_URL / VL_MODEL_NAME），")
        print("视觉通道已跳过。这不影响文本通道。")
        result = {"skipped": True, "reason": "no_endpoint"}
    elif not image_path.is_file():
        print(f"图片不存在：{image_path}")
        result = {"skipped": True, "reason": "no_image"}
    else:
        result = call_vision(image_path, args.skill, conf)
        findings = result.get("findings") or []
        print(f"{image_path.name}  {args.skill}  命中 {len(findings)} 条")
        for item in findings:
            print(f"  - {str(item.get('problem'))[:80]}")

    if args.json:
        Path(args.json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"已写 {args.json}")


if __name__ == "__main__":
    main()