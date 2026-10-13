# -*- coding: utf-8 -*-
"""向多个 OpenAI 兼容接口并发发请求，并跑完单 Skill 的工具循环。"""

import json
import socket
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .prompts import execute_tool
from .store import job_key


_RETRYABLE = (429, 500, 502, 503, 504)


@dataclass
class RequestPolicy:
    """一次审查请求共用的超时、输出上限与重试策略，避免逐层透传散落参数。"""

    timeout: int = 120
    max_tokens: int = 4096
    retries: int = 2
    retry_sleep: float = 2.0


def _post(endpoint, payload, policy):
    """发一次 chat/completions。限流和瞬时 5xx/超时做退避重试，避免单点抖动拉高错误率。"""
    url = endpoint["base_url"].rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {endpoint['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last = None
    for attempt in range(max(0, policy.retries) + 1):
        try:
            with urllib.request.urlopen(request, timeout=policy.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in _RETRYABLE:
                raise
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            last = exc
        if attempt >= policy.retries:
            break
        time.sleep(policy.retry_sleep * (2 ** attempt))
    raise last


def _message_text(message):
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    leaked = bool(message.get("reasoning_content")) or ("<think>" in content)
    return content, leaked


def _parse_arguments(raw):
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def review_skill(endpoint, doc, skill, messages, tools, budgets, max_rounds, book, policy):
    """一个模型、一篇文档、一个 Skill。工具在本地执行，直到提交或轮次用尽。"""
    started = time.perf_counter()
    trace = []
    leaked = False
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    findings = None
    error = ""
    history = list(messages)
    try:
        for _ in range(max_rounds):
            extra = dict(endpoint.get("extra") or {})
            extra.update(extra.pop("extra_body", None) or {})
            body = _post(
                endpoint,
                {
                    "model": endpoint["model"],
                    "messages": history,
                    "tools": tools,
                    "temperature": 0,
                    "max_tokens": policy.max_tokens,
                    **extra,
                },
                policy,
            )
            choice = body["choices"][0]["message"]
            text, this_leak = _message_text(choice)
            leaked = leaked or this_leak
            billed = body.get("usage") or {}
            usage["prompt_tokens"] += int(billed.get("prompt_tokens") or 0)
            usage["completion_tokens"] += int(billed.get("completion_tokens") or 0)
            tool_calls = choice.get("tool_calls") or []
            history.append(choice)
            if not tool_calls:
                findings = _findings_from_text(text)
                break
            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name")
                args = _parse_arguments(fn.get("arguments"))
                trace.append(name)
                if name == "submit_findings":
                    findings = args.get("findings") or []
                result = execute_tool(name, args, doc, skill, budgets, book)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", name),
                        "content": result,
                    }
                )
            if findings is not None:
                break
        if findings is None:
            error = "未提交 findings"
            findings = []
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
        findings = []
    except Exception as exc:
        error = str(exc) or type(exc).__name__
        findings = []
    return {
        "doc_id": doc.doc_id,
        "model_id": endpoint["id"],
        "skill": skill.name,
        "findings": findings if isinstance(findings, list) else [],
        "tool_trace": trace,
        "thinking_leaked": leaked,
        "latency_s": round(time.perf_counter() - started, 3),
        "usage": usage,
        "error": error,
        "parsed": findings is not None and not error,
    }


def _findings_from_text(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return payload.get("findings") or []
    return None


def run_all(endpoints, documents, skills, message_builder, budgets, workers, max_rounds, book, policy, skip=None):
    """(文档 × 模型 × Skill) 一并提交，由线程池并发打到各自的 API。skip 里的组合不再发送。"""
    skip = skip or set()
    jobs = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = []
        for doc in documents:
            for endpoint in endpoints:
                if not endpoint.get("api_key"):
                    continue
                for skill in skills:
                    if job_key(endpoint["id"], doc.doc_id, skill.name) in skip:
                        continue
                    messages, tools = message_builder(doc, skill)
                    futures.append(
                        pool.submit(
                            review_skill,
                            endpoint,
                            doc,
                            skill,
                            messages,
                            tools,
                            budgets,
                            max_rounds,
                            book,
                            policy,
                        )
                    )
        for future in as_completed(futures):
            jobs.append(future.result())
    return jobs
