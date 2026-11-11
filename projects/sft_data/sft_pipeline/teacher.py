# -*- coding: utf-8 -*-
"""教师接口：兼容 OpenAI Chat Completions 和 Responses API。

    .env:
      PRODUCTION_API_BASE=https:///gateway/v1
      PRODUCTION_MODEL=deepseek-v4.1-flash-1017
      PRODUCTION_API_KEY=...
      PRODUCTION_API_STYLE=responses   # 可选；不填时按域名自动判断
"""

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class TeacherNotConfigured(RuntimeError):
    pass


class TeacherError(RuntimeError):
    pass


class TeacherLengthError(TeacherError):
    """输出额度被 reasoning 或长正文耗尽，需要加大 max_output_tokens。"""
    pass


DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
)

BROWSER_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
}

_LAST_REQUEST = 0.0
_THROTTLE_LOCK = threading.Lock()


def _headers(api_key, base_url=""):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **BROWSER_HEADERS,
        "User-Agent": os.environ.get("TEACHER_USER_AGENT") or DEFAULT_UA,
    }
    parsed = urllib.parse.urlsplit(base_url or "")
    if parsed.scheme and parsed.netloc:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        headers["Origin"] = origin
        headers["Referer"] = origin + "/"
    extra = os.environ.get("TEACHER_EXTRA_HEADERS", "").strip()
    if extra:
        try:
            data = json.loads(extra)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            headers.update({str(k): str(v) for k, v in data.items()})
    return headers


def _throttle():
    global _LAST_REQUEST
    interval = float(os.environ.get("TEACHER_REQUEST_INTERVAL_S", "1.0") or "0")
    if interval <= 0:
        return
    with _THROTTLE_LOCK:
        wait = _LAST_REQUEST + interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST = time.monotonic()


def _text_from_responses(data):
    if not isinstance(data, dict):
        raise TeacherError("教师响应不是 JSON 对象")
    if data.get("error"):
        raise TeacherError(f"教师返回错误：{str(data['error'])[:300]}")
    incomplete = data.get("incomplete_details") or {}
    if isinstance(incomplete, dict) and incomplete.get("reason") == "length":
        kinds = [item.get("type") for item in (data.get("output") or []) if isinstance(item, dict)]
        raise TeacherLengthError(f"教师输出被截断（output={kinds}），max_output_tokens 不够")
    text = data.get("output_text")
    if isinstance(text, str) and text.strip():
        return text
    parts = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("output_text", "text") and isinstance(part.get("text"), str):
                parts.append(part["text"])
    if parts:
        return "".join(parts)
    kinds = [item.get("type") for item in (data.get("output") or []) if isinstance(item, dict)]
    if "reasoning" in kinds:
        raise TeacherLengthError(f"教师只返回了 reasoning（output={kinds}），没有正文")
    raise TeacherError(f"教师响应没有 output_text：{str(data)[:300]}")


def _text_from_chat(data):
    if not isinstance(data, dict):
        raise TeacherError("教师响应不是 JSON 对象")
    if data.get("error"):
        raise TeacherError(f"教师返回错误：{str(data['error'])[:300]}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise TeacherError(f"教师响应没有 choices：{str(data)[:300]}")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise TeacherError(f"教师响应缺少 message：{str(choices[0])[:300]}")
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise TeacherError("教师返回空正文")
    return text


def _content(data):
    if isinstance(data, dict) and (data.get("output") is not None or data.get("output_text") is not None):
        return _text_from_responses(data)
    return _text_from_chat(data)


class Teacher:
    def __init__(self, base_url, api_key, model, max_tokens=8192):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.max_tokens = int(max_tokens or 8192)
        style = (os.environ.get("PRODUCTION_API_STYLE") or "").strip().lower()
        if not style:
            style = "responses" if ("" in self.base_url or self.base_url.endswith("/responses")) else "chat"
        self.api_style = style

    def _payload(self, system_prompt, user_prompt, max_tokens=None):
        limit = int(max_tokens or self.max_tokens)
        if self.api_style == "responses":
            payload = {
                "model": self.model,
                "instructions": system_prompt,
                "input": user_prompt,
                "temperature": 0,
                "max_output_tokens": limit,
            }
        else:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "max_tokens": limit,
            }
        extra = os.environ.get("TEACHER_EXTRA_BODY", "").strip()
        if extra:
            try:
                data = json.loads(extra)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict):
                for key, value in data.items():
                    if key not in ("model", "input", "messages"):
                        payload[key] = value
        return payload

    def _url(self):
        if self.api_style == "responses":
            return self.base_url if self.base_url.endswith("/responses") else self.base_url + "/responses"
        return self.base_url + "/chat/completions"

    def complete(self, system_prompt, user_prompt):
        if not (self.base_url and self.api_key and self.model):
            raise TeacherNotConfigured("教师接口未配置 base_url、api_key 或 model")
        attempts = max(1, int(os.environ.get("TEACHER_MAX_RETRIES", "4")))
        base_delay = max(1.0, float(os.environ.get("TEACHER_RETRY_DELAY", "5")))
        timeout = max(10.0, float(os.environ.get("TEACHER_TIMEOUT_S", "180")))
        max_output = max(self.max_tokens, int(os.environ.get("TEACHER_MAX_OUTPUT_TOKENS", "65536")))
        current_max = self.max_tokens
        length_retries = 0
        last_error = ""
        for attempt in range(attempts):
            body = json.dumps(self._payload(system_prompt, user_prompt, current_max), ensure_ascii=False).encode("utf-8")
            _throttle()
            request = urllib.request.Request(
                self._url(),
                data=body,
                headers=_headers(self.api_key, self.base_url),
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return _content(data)
            except TeacherLengthError as exc:
                last_error = str(exc)
                if current_max < max_output and length_retries < 1:
                    current_max = max_output
                    length_retries += 1
                    print(f"[teacher] {exc}；max_output_tokens -> {current_max}", flush=True)
                    continue
                raise
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
                content_type = (exc.headers.get("Content-Type") if exc.headers else "") or ""
                if exc.code == 403 and "text/html" in content_type.lower():
                    wait = max(1.0, float(os.environ.get("TEACHER_403_RETRY_DELAY_S", "30")))
                    retry_after = (exc.headers.get("Retry-After") or "").strip() if exc.headers else ""
                    if retry_after:
                        try:
                            wait = max(wait, float(retry_after))
                        except ValueError:
                            pass
                    if attempt < attempts - 1:
                        print(f"[teacher] 403 网关拦截，等待 {wait:.0f}s 后重试", flush=True)
                        time.sleep(min(120.0, wait))
                        continue
                    raise TeacherError(last_error) from exc
                if exc.code in (401, 403, 404):
                    raise TeacherError(last_error) from exc
                wait = base_delay * (2 ** attempt)
                retry_after = (exc.headers.get("Retry-After") or "").strip()
                if retry_after:
                    try:
                        wait = max(wait, float(retry_after))
                    except ValueError:
                        pass
                if attempt < attempts - 1:
                    time.sleep(min(120.0, wait))
                    continue
                raise TeacherError(last_error) from exc
            except TeacherError as exc:
                last_error = str(exc)
                if attempt < attempts - 1:
                    time.sleep(min(120.0, base_delay * (2 ** attempt)))
                    continue
                raise
            except (OSError, http.client.HTTPException, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts - 1:
                    time.sleep(min(120.0, base_delay * (2 ** attempt)))
                    continue
                raise TeacherError(last_error) from exc
        raise TeacherError(last_error or "教师调用失败")
