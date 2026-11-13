"""Single request transport for Chat Completions and Responses endpoints."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .common import credential


def _url(base: str, style: str) -> str:
    suffix = "/responses" if style == "responses" else "/chat/completions"
    return base if base.rstrip("/").endswith(suffix) else base.rstrip("/") + suffix


def _payload(profile: dict, messages: list[dict]) -> dict:
    style = profile["api_style"]
    if style == "chat":
        payload = {
            "model": profile["model"],
            "messages": messages,
            "max_tokens": profile["max_output_tokens"],
        }
    else:
        instructions = "\n\n".join(str(item["content"]) for item in messages if item["role"] in {"system", "developer"})
        payload = {
            "model": profile["model"],
            "input": [item for item in messages if item["role"] not in {"system", "developer"}],
            "max_output_tokens": profile["max_output_tokens"],
        }
        if instructions:
            payload["instructions"] = instructions
    if profile.get("temperature") is not None:
        payload["temperature"] = profile["temperature"]
    for key, value in (profile.get("extra_body") or {}).items():
        if key not in {"model", "messages", "input", "instructions"}:
            payload[key] = value
    return payload


def _content(data: dict, style: str) -> str:
    if data.get("error"):
        raise RuntimeError(f"API 错误：{str(data['error'])[:400]}")
    if style == "chat":
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("Chat API 未返回 choices")
        content = (choices[0].get("message") or {}).get("content")
        if isinstance(content, list):
            content = "".join(part.get("text") or "" for part in content if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chat API 正文为空")
        return content
    parts = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                parts.append(part.get("text") or "")
    content = "".join(parts) or data.get("output_text") or ""
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Responses API 正文为空，状态={data.get('status')}")
    return content


def request(profile: dict, messages: list[dict]) -> dict:
    started = time.perf_counter()
    body = json.dumps(_payload(profile, messages), ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {credential(profile)}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    headers.update({str(key): str(value) for key, value in (profile.get("extra_headers") or {}).items()})
    req = urllib.request.Request(_url(profile["base_url"], profile["api_style"]), data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=profile.get("timeout_seconds", 600)) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(1000).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    return {
        "content": _content(data, profile["api_style"]),
        "actual_model": data.get("model") or "",
        "usage": data.get("usage") or {},
        "response_id": data.get("id") or "",
        "latency_seconds": round(time.perf_counter() - started, 3),
    }
