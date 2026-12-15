"""把 Responses API 的请求和结果接到现有 Chat Completions Agent 接口。"""

import json
import os
import time
from urllib.parse import urlsplit

import httpx

from core.ai_client import ChatCompletionResponse, Choice, Message, ToolCall, ToolCallFunction


def _input_items(messages):
    instructions = []
    items = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content") or ""
        if role == "user" and isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
                elif part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                else:
                    raise ValueError(f"Unsupported user content type: {part['type']}")
            items.append({"role": "user", "content": parts})
            continue
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if role in ("system", "developer"):
            instructions.append(content)
        elif role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": message.get("tool_call_id", ""),
                "output": content,
            })
        elif role == "assistant":
            if content:
                items.append({"role": "assistant", "content": content})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                items.append({
                    "type": "function_call",
                    "call_id": call.get("id", ""),
                    "name": function.get("name", ""),
                    "arguments": function.get("arguments", "{}"),
                })
        else:
            items.append({"role": "user", "content": content})
    return "\n\n".join(instructions), items


def _tools_for_responses(tools):
    result = []
    for tool in tools or []:
        function = tool.get("function") or {}
        if not function.get("name"):
            continue
        item = {
            "type": "function",
            "name": function["name"],
            "description": function.get("description", ""),
            "parameters": function.get("parameters") or {"type": "object", "properties": {}},
        }
        if "strict" in function:
            item["strict"] = function["strict"]
        result.append(item)
    return result


def _payload(model, messages, tools, temperature, response_format, max_tokens):
    instructions, items = _input_items(messages)
    payload = {"model": model, "input": items, "temperature": temperature}
    if instructions:
        payload["instructions"] = instructions
    converted_tools = _tools_for_responses(tools)
    if converted_tools:
        payload["tools"] = converted_tools
    output_limit = max_tokens if max_tokens is not None else os.environ.get("MODEL_MAX_TOKENS")
    if output_limit:
        payload["max_output_tokens"] = int(output_limit)
    if response_format:
        payload["text"] = {"format": response_format}
    raw_extra = os.environ.get("MODEL_EXTRA_BODY", "").strip()
    if raw_extra:
        extra = json.loads(raw_extra)
        if not isinstance(extra, dict):
            raise ValueError("MODEL_EXTRA_BODY 必须是 JSON 对象")
        for key, value in extra.items():
            if key not in ("model", "input", "instructions", "tools"):
                payload[key] = value
    return payload


def _headers(api_key, base_url):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "User-Agent": os.environ.get("MODEL_USER_AGENT") or (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/159.0.0.0 Safari/537.36"
        ),
    }
    parsed = urlsplit(base_url)
    if parsed.scheme and parsed.netloc:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        headers["Origin"] = origin
        headers["Referer"] = origin + "/"
    raw_extra = os.environ.get("MODEL_EXTRA_HEADERS", "").strip()
    if raw_extra:
        extra = json.loads(raw_extra)
        if not isinstance(extra, dict):
            raise ValueError("MODEL_EXTRA_HEADERS 必须是 JSON 对象")
        headers.update({str(key): str(value) for key, value in extra.items()})
    return headers


def _to_chat_response(data, requested_model):
    if data.get("error"):
        raise RuntimeError(f"Responses API 返回错误：{str(data['error'])[:400]}")
    content_parts = []
    tool_calls = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call":
            arguments = item.get("arguments") or "{}"
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            tool_calls.append(ToolCall(
                id=item.get("call_id") or item.get("id") or "",
                function=ToolCallFunction(name=item.get("name") or "", arguments=arguments),
            ))
        elif item.get("type") == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    content_parts.append(part.get("text") or "")
    content = "".join(content_parts) or data.get("output_text") or ""
    if not content and not tool_calls:
        reason = (data.get("incomplete_details") or {}).get("reason") or data.get("status") or "empty_output"
        raise RuntimeError(f"Responses API 没有返回正文或工具调用：{reason}")
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or 0)
    normalized_usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
    }
    message = Message(role="assistant", content=content, tool_calls=tool_calls)
    finish_reason = "tool_calls" if tool_calls else "stop"
    if data.get("status") == "incomplete":
        finish_reason = "length"
    choice = Choice(message, finish_reason=finish_reason)
    return ChatCompletionResponse([choice], usage=normalized_usage, model=data.get("model") or requested_model)


def create_response(client, model, messages, tools=None, temperature=0, response_format=None, max_tokens=None):
    base_url = client.base_url.rstrip("/")
    url = base_url if base_url.endswith("/responses") else base_url + "/responses"
    payload = _payload(model, messages, tools, temperature, response_format, max_tokens)
    timeout = float(os.environ.get("MODEL_TIMEOUT_S", "600"))
    attempts = 3
    last_error = None
    for _ in range(client.get_key_count()):
        headers = _headers(client.get_current_key(), base_url)
        for attempt in range(attempts):
            try:
                with httpx.Client(timeout=timeout, trust_env=True) as http_client:
                    response = http_client.post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = RuntimeError(f"Responses API 请求失败：{type(exc).__name__}: {exc}")
            else:
                if response.status_code == 200:
                    return _to_chat_response(response.json(), model)
                last_error = RuntimeError(
                    f"Responses API HTTP {response.status_code}: {response.text[:400]}"
                )
                retriable = response.status_code == 429 or response.status_code >= 500
                if response.status_code == 403 and "text/html" in response.headers.get("Content-Type", "").lower():
                    retriable = True
                if not retriable:
                    raise last_error
            if attempt < attempts - 1:
                time.sleep(min(30, 2 ** attempt * 2))
        if not client.next_key():
            break
    raise last_error or RuntimeError("Responses API 请求失败")
