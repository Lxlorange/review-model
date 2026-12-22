# -*- coding: utf-8 -*-
"""MinerU 解析客户端：带 VL 的 vlm-engine，提交 -> 轮询 -> 取 markdown。

供 sft_pipeline 和命令行工具共用。
"""

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_BASE = ""
DEFAULT_BACKEND = "vlm-engine"
DEFAULT_TIMEOUT = 7200.0
POLL_SECONDS = 5.0


class MineruError(RuntimeError):
    pass


class MineruClient:
    def __init__(self, base_url="", timeout_s=None, backend="", lang="ch",
                 formula_enable=True, table_enable=True, priority=100):
        self.base = str(base_url or os.environ.get("MINERU_BASE_URL") or DEFAULT_BASE).rstrip("/")
        if not self.base:
            raise MineruError("未配置 MinerU 地址：设置 ocr.base_url 或 MINERU_BASE_URL")
        self.timeout = float(timeout_s or os.environ.get("MINERU_TIMEOUT_S") or DEFAULT_TIMEOUT)
        self.backend = backend or os.environ.get("MINERU_BACKEND") or DEFAULT_BACKEND
        self.lang = lang
        self.formula_enable = bool(formula_enable)
        self.table_enable = bool(table_enable)
        self.priority = int(priority)

    def health(self):
        payload = self._request("GET", "/api/v1/health", timeout=10)
        return payload

    def parse(self, path):
        task_id = self.submit(path)
        try:
            self.wait(task_id)
            return self.fetch(task_id)
        except Exception:
            try:
                self._request("DELETE", f"/api/v1/tasks/{task_id}", timeout=10)
            except Exception:
                pass
            raise

    def submit(self, path):
        body, boundary = _multipart(
            Path(path),
            backend=self.backend,
            lang=self.lang,
            formula_enable="true" if self.formula_enable else "false",
            table_enable="true" if self.table_enable else "false",
            priority=str(self.priority),
        )
        payload = self._request(
            "POST",
            "/api/v1/tasks/submit",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        task_id = payload.get("task_id")
        if not task_id:
            raise MineruError(f"提交失败：{str(payload)[:200]}")
        return str(task_id)

    def wait(self, task_id):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            payload = self._request("GET", f"/api/v1/tasks/{task_id}", timeout=60)
            status = str(
                payload.get("status")
                or (payload.get("data") or {}).get("status")
                or ""
            ).lower()
            if status == "completed":
                return
            if status == "failed":
                raise MineruError(f"解析失败：{str(payload)[:300]}")
            time.sleep(POLL_SECONDS)
        raise TimeoutError(f"MinerU 任务 {task_id} 超时")

    def fetch(self, task_id):
        payload = self._request("GET", f"/api/v1/tasks/{task_id}/data", timeout=300)
        data = payload.get("data") or {}
        content = (data.get("markdown") or {}).get("content") or ""
        if content:
            return str(content).strip()
        items = (data.get("content_list") or {}).get("content") or []
        return "\n".join(
            str(item.get("text") or "") for item in items
            if isinstance(item, dict) and item.get("text")
        ).strip()

    def _request(self, method, path, data=None, headers=None, timeout=None):
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers or {}, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise MineruError(f"HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise MineruError(f"连接失败：{exc.reason}") from exc
        return json.loads(raw) if raw.strip() else {}


def _multipart(path, backend, lang, formula_enable, table_enable, priority):
    boundary = "----sft" + uuid.uuid4().hex
    fields = {
        "backend": backend,
        "lang": lang,
        "method": "auto",
        "formula_enable": formula_enable,
        "table_enable": table_enable,
        "priority": priority,
    }
    chunks = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode("utf-8")
        for key, value in fields.items()
    ]
    chunks.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: application/pdf\r\n\r\n".encode("utf-8")
    )
    chunks.append(path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), boundary
