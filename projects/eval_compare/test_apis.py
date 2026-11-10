# -*- coding: utf-8 -*-
"""临时脚本：测试 Qwen base 和裁判 API 连通性。"""

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENV = Path(__file__).with_name(".env")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/159.0 Safari/537.36"


def load_env():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def request(url, body, key, browser=False, timeout=60):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "User-Agent": UA,
    }
    if browser:
        parsed = urllib.parse.urlsplit(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        headers.update({
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "X-Requested-With": "XMLHttpRequest",
            "Origin": origin,
            "Referer": origin + "/",
        })
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, time.monotonic() - started, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, time.monotonic() - started, raw


def main():
    load_env()
    qwen_base = os.environ["QWEN38_API_BASE"].rstrip("/")
    qwen_model = os.environ["QWEN38_MODEL"]
    qwen_key = os.environ["DASHSCOPE_API_KEY"]
    judge_base = os.environ["JUDGE_API_BASE"].rstrip("/")
    judge_model = os.environ["JUDGE_MODEL"]
    judge_key = os.environ["JUDGE_API_KEY"]

    status, elapsed, raw = request(
        qwen_base + "/chat/completions",
        {
            "model": qwen_model,
            "messages": [{"role": "user", "content": "只回复 OK"}],
            "temperature": 0,
            "max_tokens": 16,
        },
        qwen_key,
    )
    print(f"Qwen {qwen_model} {qwen_base}/chat/completions")
    print(f"  status={status} elapsed={elapsed:.2f}s")
    print(f"  body={raw[:500]}")
    print()

    if "" in judge_base or "responses" in judge_base:
        url = judge_base if judge_base.endswith("/responses") else judge_base + "/responses"
        body = {
            "model": judge_model,
            "instructions": "只回复 OK",
            "input": "测试",
            "temperature": 0,
            "max_output_tokens": 64,
        }
    else:
        url = judge_base + "/chat/completions"
        body = {
            "model": judge_model,
            "messages": [{"role": "user", "content": "只回复 OK"}],
            "temperature": 0,
            "max_tokens": 16,
        }
    status, elapsed, raw = request(url, body, judge_key, browser=True)
    print(f"Judge {judge_model} {url}")
    print(f"  status={status} elapsed={elapsed:.2f}s")
    print(f"  body={raw[:500]}")


if __name__ == "__main__":
    main()
