"""
OpenAI Compatible /v1/chat/completions 端点 — 大赛动态评测接入层

功能：
- 接收 OpenAI 兼容格式请求（messages + tools + forbidden_tools）
- 用现有 agent_loop 处理任意指令（保留审查能力 + 通用对话）
- forbidden_tools 请求级过滤工具（P2 工具禁用测试）
- 每个请求生成独立 OTel trace，合并导出到 traces-dynamic.json
- 返回 OpenAI 格式响应

设计原则：纯旁路，不影响现有 /api/v1/external/review/* 端点与静态 traces.json 导出。
"""

import copy
import json
import logging
import os
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Depends

logger = logging.getLogger(__name__)

from infrastructure.otel_tracer import init_tracer, Tracer

from core.agent import agent_loop, SYSTEM_PROMPT
from core.tools import ALL_TOOLS
from api.config import settings
from api.auth import verify_api_key

# ── 动态 trace 合并存储（全局）──
# 所有动态评测请求的 spans 累积在这里，导出到 traces-dynamic.json
_dynamic_lock = threading.Lock()
_dynamic_spans = []          # 累积的所有 span
_dynamic_resource = {"service.name": "standard-review-agent"}
_dynamic_trace_ids = set()   # 已记录的 traceId（去重）

DYNAMIC_TRACES_PATH = settings.data_dir / "traces-dynamic.json"


def _filter_tools(forbidden: list) -> list:
    """按 forbidden_tools 过滤工具列表（P2 工具禁用测试）。"""
    if not forbidden:
        return ALL_TOOLS
    forbidden_set = set(forbidden)
    filtered = []
    for tool in ALL_TOOLS:
        name = tool.get("function", {}).get("name", "")
        if name and name not in forbidden_set:
            filtered.append(tool)
    return filtered


def _extract_final_content(messages: list) -> str:
    """从 agent 运行后的 messages 提取最终 assistant 回复。"""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            content = m.get("content")
            if content:
                return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            tc = m.get("tool_calls")
            if tc:
                return json.dumps(tc, ensure_ascii=False)[:2000]
    return ""


def _append_dynamic_trace(tracer: Tracer):
    """把一次动态请求的 tracer 合并到全局动态 traces。"""
    global _dynamic_spans
    if tracer.trace_id in _dynamic_trace_ids:
        return
    with _dynamic_lock:
        _dynamic_trace_ids.add(tracer.trace_id)
        all_spans = []
        for span in tracer._spans:
            all_spans.extend(span.flatten())
        _dynamic_spans.extend(all_spans)
        _write_dynamic_traces()


def _write_dynamic_traces():
    """把累积的动态 spans 写为 traces-dynamic.json（合并格式）。"""
    resource_attrs = [
        {"key": k, "value": {"stringValue": str(v)}} for k, v in _dynamic_resource.items()
    ]
    traces_data = {
        "resourceSpans": [
            {
                "resource": {"attributes": resource_attrs},
                "scopeSpans": [
                    {
                        "scope": {"name": "standard-review-agent", "version": "1.0.0"},
                        "spans": _dynamic_spans,
                    }
                ],
            }
        ]
    }
    DYNAMIC_TRACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DYNAMIC_TRACES_PATH, "w", encoding="utf-8") as f:
        json.dump(traces_data, f, ensure_ascii=False, indent=2)


router = APIRouter()


class _ChatRequest:
    """轻量请求解析（不依赖严格 pydantic，兼容评测平台各种字段）。"""

    @staticmethod
    def parse(body: dict) -> dict:
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail={"error": "invalid request body"})
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail={"error": {"message": "messages 不能为空", "code": "invalid_request_error"}})
        tools = body.get("tools")
        forbidden = body.get("forbidden_tools") or []
        model = body.get("model", "") or settings.model_name
        test_id = body.get("test_id") or body.get("trace_id")
        return {
            "messages": messages,
            "tools": tools,
            "forbidden_tools": forbidden if isinstance(forbidden, list) else [],
            "model": model,
            "test_id": test_id,
        }


async def _verify_openai_auth(
    authorization: str = Header(None),
    x_api_key: str = Header(None),
):
    """OpenAI 兼容鉴权：支持 Authorization: Bearer <key> 或 x-api-key <key>。"""
    if not settings.dynamic_api_keys:
        raise HTTPException(status_code=503, detail="Server not configured for dynamic eval access (DYNAMIC_API_KEYS missing)")
    key = x_api_key
    if authorization and authorization.startswith("Bearer "):
        key = authorization[len("Bearer "):].strip()
    if not key or key not in settings.dynamic_api_keys:
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key", "code": "invalid_api_key"}})
    return key


@router.post("/v1/chat/completions")
async def chat_completions(body: dict, _auth: str = Depends(_verify_openai_auth)):
    """OpenAI 兼容对话端点 — 大赛动态评测入口。"""
    try:
        req = _ChatRequest.parse(body)
    except HTTPException:
        raise

    # 独立 tracer：每个动态请求一个 trace，互不干扰静态评测
    otel_tracer = init_tracer(service_name="standard-review-agent")
    otel_tracer.set_attribute("gen_ai.operation.name", "invoke_agent")
    if req["test_id"]:
        otel_tracer.set_attribute("test_id", req["test_id"])
    otel_tracer.set_attribute("model", req["model"])

    root_span = otel_tracer.start_span(
        "invoke_agent",
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.request.model": req["model"],
        },
    )

    # 构造 agent 消息：SYSTEM_PROMPT + 用户消息
    agent_messages = []
    for m in req["messages"]:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, list):
            # 多模态 parts → 提取文本
            parts_text = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts_text.append(p.get("text", ""))
                elif isinstance(p, dict) and p.get("type") == "file":
                    parts_text.append("[文件引用: %s]" % json.dumps(p, ensure_ascii=False))
            content = "\n".join(parts_text)
        if role == "system":
            continue  # 用我们自己的 SYSTEM_PROMPT
        agent_messages.append({"role": role if role in ("user", "assistant") else "user", "content": content or ""})

    if not agent_messages:
        agent_messages = [{"role": "user", "content": ""}]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + agent_messages

    # forbidden_tools 过滤
    active_tools = _filter_tools(req["forbidden_tools"])

    try:
        from core.trajectory import TrajectoryRecorder
        traj = TrajectoryRecorder(session_id=f"dynamic_{uuid.uuid4().hex[:8]}", model=req["model"], auto_save=False)
        agent_loop(
            messages,
            verbose=False,
            tools=active_tools,
            key_index=0,
            seed=42,
            trajectory=traj,
            _otel_tracer=otel_tracer,
        )
    except Exception as e:
        logger.error("动态评测 agent_loop 异常: %s", e)
        root_span.set_status("STATUS_CODE_ERROR", str(e))
    finally:
        try:
            root_span.end()
        except Exception:
            pass
        # 合并 trace 到 traces-dynamic.json
        try:
            _append_dynamic_trace(otel_tracer)
        except Exception as e:
            logger.error("写入 traces-dynamic.json 失败: %s", e)

    final_content = _extract_final_content(messages)

    # OpenAI 兼容响应
    resp = {
        "id": "chatcmpl-%s" % uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(__import__("time").time()),
        "model": req["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": final_content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "trace_id": otel_tracer.get_trace_id(),
    }
    return resp
