# -*- coding: utf-8 -*-
"""语义去重：用同一个裁判模型判断两条 finding 是不是同一个问题。

    python -m projects.tools.semantic_judge --run data/runs/saturation_one

裁判模型默认 kimi-k3，可通过 VARIANTS_JUDGE_MODEL 覆盖。
同一对 finding 的判定结果按内容哈希缓存，重复运行不再付费。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / "projects/eval_runner/.env"
CACHE = ROOT / "data/runs/judge_cache.json"

PROMPT = (
    "你是标准审查结果的去重裁判。判断下面两条 finding 是否在说同一处同一个问题。\n"
    "规则：\n"
    "- 问题原文指向同一处文字，且指出的是同一种缺陷 → same\n"
    "- 同一处文字但指出的是不同缺陷（如表题缺失 vs 表头斜线）→ different\n"
    "- 不同位置，即使问题描述相似 → different\n"
    '只输出 JSON：{"same": true/false, "reason": "一句话"}\n\n'
    "【A】\n原文：%s\n问题：%s\n"
    "【B】\n原文：%s\n问题：%s\n"
)


def load_env() -> None:
    if not ENV_FILE.is_file():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def judge_model() -> str:
    return os.environ.get("VARIANTS_JUDGE_MODEL") or "kimi-k3"


def _key(a: dict, b: dict) -> str:
    raw = f"{a.get('问题原文','')}|{a.get('存在的问题','')}||{b.get('问题原文','')}|{b.get('存在的问题','')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class Judge:
    def __init__(self, trace=None):
        self.trace = trace
        load_env()
        self.model = judge_model()
        self.base = os.environ.get("DS_V4_API_BASE", "").rstrip("/")
        self.key = os.environ.get("DS_V4_API_KEY", "")
        self.cache = {}
        if CACHE.is_file():
            try:
                self.cache = json.loads(CACHE.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.cache = {}
        self.calls = 0
        self.hits = 0

    def _save(self) -> None:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def same(self, a: dict, b: dict) -> bool:
        key = _key(a, b)
        step = None
        if self.trace is not None:
            step = self.trace.write("dedup_compare", inputs=[a, b], cache_key=key, model=self.model)
        if key in self.cache:
            if self.trace is not None:
                self.trace.write("dedup_cached", input_step=step, same=self.cache[key])
            self.hits += 1
            return bool(self.cache[key])
        if not (self.base and self.key):
            if self.trace is not None:
                self.trace.write("dedup_skipped", input_step=step, reason="缺少裁判端点")
            return False
        import httpx
        prompt = PROMPT % (
            str(a.get("问题原文") or "")[:120],
            str(a.get("存在的问题") or "")[:200],
            str(b.get("问题原文") or "")[:120],
            str(b.get("存在的问题") or "")[:200])
        if self.trace is not None:
            self.trace.write("dedup_model_request", input_step=step, prompt=prompt, temperature=0, max_tokens=300)
        try:
            response = httpx.post(
                f"{self.base}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}",
                         "Content-Type": "application/json"},
                json={"model": self.model, "temperature": 0, "max_tokens": 300,
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=60)
            self.calls += 1
            if response.status_code != 200:
                if self.trace is not None:
                    self.trace.write("dedup_error", input_step=step, status=response.status_code)
                return False
            text = str(response.json()["choices"][0]["message"]["content"])
            if self.trace is not None:
                self.trace.write("dedup_model_response", input_step=step, output=text)
            block = re.search(r"\{[^{}]*\}", text, re.S)
            if not block:
                block = re.search(r"\{.*\}", text, re.S)
            parsed = json.loads(block.group(0)) if block else {}
            verdict = bool(parsed.get("same"))
        except Exception as exc:  # noqa: BLE001
            if self.trace is not None:
                self.trace.write("dedup_error", input_step=step, error=str(exc))
            return False
        if self.trace is not None:
            self.trace.write("dedup_decision", input_step=step, same=verdict)
        self.cache[key] = verdict
        if self.calls % 20 == 0:
            self._save()
        return verdict

    def finish(self) -> None:
        self._save()
        print(f"  裁判调用 {self.calls} 次，缓存命中 {self.hits} 次", flush=True)