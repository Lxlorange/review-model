# -*- coding: utf-8 -*-
"""DeepSeek 教师接口。OpenAI 兼容，temperature=0，带基础重试。"""

import http.client
import json
import time
import urllib.error
import urllib.request


class TeacherNotConfigured(RuntimeError):
    pass


class TeacherError(RuntimeError):
    pass


class Teacher:
    def __init__(self, base_url, api_key, model, max_tokens=8192):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.max_tokens = int(max_tokens or 8192)

    def complete(self, system_prompt, user_prompt):
        if not (self.base_url and self.api_key and self.model):
            raise TeacherNotConfigured("教师接口未配置 base_url、api_key 或 model")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error = ""
        for attempt in range(3):
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return data["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
                if exc.code in (401, 403, 404):
                    raise
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise TeacherError(last_error) from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # OSError 覆盖 URLError、超时和连接重置；HTTPException 覆盖 IncompleteRead。
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise TeacherError(last_error) from exc
        raise TeacherError(last_error or "教师调用失败")
