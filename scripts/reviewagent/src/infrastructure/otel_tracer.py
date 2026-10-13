"""
轻量级 OTLP Traces JSON 生成器

输出格式完全符合 OpenTelemetry OTLP JSON 规范：
  resourceSpans[0].scopeSpans[0].spans[]

设计原则：
- 零外部依赖（不用 opentelemetry SDK），纯 Python 标准库
- 与现有 TrajectoryRecorder 并行工作，不替换、不修改
- 只在调用点加 span = tracer.start_span("name") ... span.end()
- 任务结束时调用 export_traces(task_id) 写出 traces.json
"""

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _new_id(bits: int = 64) -> str:
    """生成 hex span/trace ID。64-bit spanId，128-bit traceId。"""
    return uuid.uuid4().hex[: bits // 4]


def _now_ns() -> int:
    """当前时间的纳秒时间戳（OTLP 标准）。"""
    return int(time.time() * 1e9)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Span:
    """单个 OTLP Span，支持嵌套子 span。"""

    def __init__(
        self,
        name: str,
        trace_id: str,
        span_id: str = None,
        parent_span_id: str = None,
        attributes: Dict[str, Any] = None,
        _tracer: "Tracer" = None,
    ):
        self.name = name
        self.trace_id = trace_id
        self.span_id = span_id or _new_id(64)
        self.parent_span_id = parent_span_id
        self.attributes: Dict[str, Any] = {}
        for _k, _v in (attributes or {}).items():
            self.set_attribute(_k, _v)
        self.start_time_unix_nano = _now_ns()
        self.end_time_unix_nano: Optional[int] = None
        self.status_code = "STATUS_CODE_UNSET"  # 导出时映射为 OTLP 数字 code (0=unset 1=error 2=ok)
        self.status_message = ""
        self.events: List[dict] = []
        self._children: List["Span"] = []
        self._ended = False
        self._tracer = _tracer

    # ── 属性写入 ──

    def set_attribute(self, key: str, value: Any):
        if value is None:
            return
        if isinstance(value, str):
            self.attributes[key] = value
        elif isinstance(value, bool):
            self.attributes[key] = {"boolValue": value}
        elif "temperature" in key:
            # 模板 all_fields_example.json 中 temperature 用 doubleValue
            self.attributes[key] = {"doubleValue": str(float(value))}
        elif isinstance(value, int):
            # 模板 all_fields_example.json 中 intValue 值为字符串
            self.attributes[key] = {"intValue": str(value)}
        elif isinstance(value, float):
            self.attributes[key] = {"doubleValue": str(value)}
        else:
            # 复杂对象 → JSON 字符串
            self.attributes[key] = {"stringValue": json.dumps(value, ensure_ascii=False)}

    def set_status(self, code: str, message: str = ""):
        _CODE_MAP = {
            "STATUS_CODE_UNSET": 0,
            "STATUS_CODE_ERROR": 1,
            "STATUS_CODE_OK": 2,
            "STATUS_OK": 2,
        }
        if code in _CODE_MAP:
            self.status_code = _CODE_MAP[code]
        elif isinstance(code, int):
            self.status_code = code
        else:
            self.status_code = 0
        self.status_message = message

    def record_exception(self, exc: Exception):
        self.set_status("STATUS_CODE_ERROR", str(exc))
        self.add_event(
            "exception",
            {
                "exception.type": type(exc).__name__,
                "exception.message": str(exc),
            },
        )

    def add_event(self, name: str, attributes: Dict[str, str] = None):
        event = {
            "timeUnixNano": str(_now_ns()),
            "name": name,
        }
        if attributes:
            event["attributes"] = [
                {"key": k, "value": {"stringValue": v}} for k, v in attributes.items()
            ]
        self.events.append(event)

    # ── 生命周期 ──

    def end(self):
        if not self._ended:
            self.end_time_unix_nano = _now_ns()
            self._ended = True
            # 从 tracer 的活跃栈中移除自身
            if self._tracer and self in self._tracer._active_spans:
                self._tracer._active_spans.remove(self)

    # ── 子 span 管理 ──

    def create_child(self, name: str, attributes: Dict[str, Any] = None) -> "Span":
        child = Span(
            name=name,
            trace_id=self.trace_id,
            parent_span_id=self.span_id,
            attributes=attributes,
        )
        self._children.append(child)
        return child

    # ── 序列化 ──

    def to_dict(self) -> dict:
        self.end()
        _status_code_map = {
            "STATUS_CODE_UNSET": 0,
            "STATUS_CODE_ERROR": 1,
            "STATUS_CODE_OK": 2,
            "STATUS_OK": 2,
        }
        _code = self.status_code
        if isinstance(_code, str):
            _code = _status_code_map.get(_code, 0)
        span_dict = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id or "",
            "name": self.name,
            "kind": 1,  # SPAN_KIND_INTERNAL
            "startTimeUnixNano": str(self.start_time_unix_nano),
            "endTimeUnixNano": str(self.end_time_unix_nano or self.start_time_unix_nano),
            "status": {
                "code": _code,
            },
        }
        if self.status_message:
            span_dict["status"]["message"] = self.status_message

        if self.attributes:
            span_dict["attributes"] = [
                {"key": k, "value": v if isinstance(v, dict) else {"stringValue": v}}
                for k, v in self.attributes.items()
            ]
        if self.events:
            span_dict["events"] = self.events
        return span_dict

    def flatten(self) -> List[dict]:
        """返回自身 + 所有子 span 的扁平列表（深度优先）。"""
        result = [self.to_dict()]
        for child in self._children:
            result.extend(child.flatten())
        return result


class Tracer:
    """
    会话级 Tracer，管理一个 traceId 下的所有 span。

    用法：
        tracer = Tracer(service_name="standard-review-agent")
        root = tracer.start_span("invoke_agent", attributes={"gen_ai.operation.name": "invoke_agent"})
        child = tracer.start_span("chat", parent=root)
        child.set_attribute("gen_ai.request.model", "<MODEL_NAME>")
        child.end()
        root.end()
        tracer.export_traces(output_path)
    """

    def __init__(self, service_name: str = "standard-review-agent"):
        self.service_name = service_name
        self.trace_id = _new_id(128)
        self._spans: List[Span] = []
        self._active_spans: List[Span] = []  # 栈，用于 start_as_current_span
        self.attributes: Dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any):
        """设置任务级属性（job_id、file_name 等），随 traces 导出。"""
        if value is None:
            return
        if isinstance(value, str):
            self.attributes[key] = value
        elif isinstance(value, bool):
            self.attributes[key] = {"boolValue": value}
        elif isinstance(value, int):
            # 模板 all_fields_example.json 中 intValue 值为字符串
            self.attributes[key] = {"intValue": str(value)}
        elif isinstance(value, float):
            self.attributes[key] = {"doubleValue": str(value)}
        else:
            self.attributes[key] = json.dumps(value, ensure_ascii=False)

    def start_span(
        self,
        name: str,
        parent: Span = None,
        attributes: Dict[str, Any] = None,
    ) -> Span:
        # 自动推断 parent：显式传入 > 栈顶活跃 span
        if parent is None and self._active_spans:
            parent = self._active_spans[-1]
        parent_id = parent.span_id if parent else None
        span = Span(
            name=name,
            trace_id=self.trace_id,
            parent_span_id=parent_id,
            attributes=attributes,
            _tracer=self,
        )
        self._spans.append(span)
        # 自动管理活跃栈：创建后入栈，end() 时出栈
        self._active_spans.append(span)
        return span

    @contextmanager
    def start_as_current_span(
        self,
        name: str,
        parent: Span = None,
        attributes: Dict[str, Any] = None,
    ):
        span = self.start_span(name, parent=parent, attributes=attributes)
        self._active_spans.append(span)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            raise
        finally:
            span.end()
            self._active_spans.pop()

    def export_traces(self, output_path: str) -> str:
        """导出完整 traces.json（OTLP JSON 格式）。"""
        all_spans = []
        for span in self._spans:
            all_spans.extend(span.flatten())

        traces_data = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": self.service_name},
                            }
                        ]
                        + [
                            {
                                "key": k,
                                "value": {"stringValue": str(v)}
                                if not isinstance(v, dict)
                                else v,
                            }
                            for k, v in self.attributes.items()
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {
                                "name": "standard-review-agent",
                                "version": "1.0.0",
                            },
                            "spans": all_spans,
                        }
                    ],
                }
            ]
        }

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(traces_data, f, ensure_ascii=False, indent=2)
        return output_path

    def get_trace_id(self) -> str:
        return self.trace_id


# ── 模块级单例 + 线程安全 ──

import threading

_tracer_local = threading.local()


def get_tracer() -> Optional[Tracer]:
    """获取当前线程的 tracer（无则返回 None）。"""
    return getattr(_tracer_local, "tracer", None)


def set_tracer(tracer: Tracer):
    """设置当前线程的 tracer。"""
    _tracer_local.tracer = tracer


def init_tracer(service_name: str = "standard-review-agent") -> Tracer:
    """初始化并设置当前线程的 tracer，返回 tracer 实例。"""
    tracer = Tracer(service_name=service_name)
    set_tracer(tracer)
    return tracer


# ── OTLP gen_ai.* messages 序列化 ──
# 模板要求 gen_ai.input.messages / gen_ai.output.messages 的 stringValue
# 必须是"消息数组的 JSON 字符串"，例如：
#   "[{\"role\": \"user\", \"parts\": [{\"type\": \"text\", \"content\": \"...\"}]}]"
# 本函数把内部 messages 列表转换为该格式。

def _otlp_content_to_parts(content) -> list:
    """把消息 content 转成 parts 数组（模板格式）。

    支持 OpenAI vision 格式（image_url/text）到 OTLP 格式的转换：
    - {"type": "text", "text": "..."} -> {"type": "text", "content": "..."}
    - {"type": "image_url", "image_url": {"url": "data:...;base64,..."}} -> {"type": "blob", "modality": "image", ...}
    """
    if isinstance(content, str):
        return [{"type": "text", "content": content}]
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                ptype = p.get("type", "")
                if ptype == "text":
                    text_val = p.get("text", p.get("content", ""))
                    parts.append({"type": "text", "content": text_val})
                elif ptype == "image_url":
                    url = (p.get("image_url") or {}).get("url", "")
                    if url.startswith("data:"):
                        header, b64data = url.split(",", 1)
                        mime = header.split(";")[0].split(":")[1] if ":" in header else "image/png"
                        modality = "image"
                        if "video" in mime: modality = "video"
                        elif "audio" in mime: modality = "audio"
                        parts.append({"type": "blob", "modality": modality, "content": b64data, "mime_type": mime})
                    else:
                        parts.append({"type": "uri", "modality": "image", "uri": url})
                else:
                    parts.append(p)
            else:
                parts.append({"type": "text", "content": str(p)})
        return parts
    return [{"type": "text", "content": str(content)}]


def messages_to_otlp_json(messages: list, truncate: int = None) -> str:
    """把内部 messages 列表序列化为 OTLP 模板要求的 JSON 数组字符串。

    支持 role: system/user/assistant/tool。
    assistant 含 tool_calls 时转成 tool_call part；
    tool 消息转成 tool_call_response part。
    truncate: 截断单条 content 长度（字符），避免超大字段。
    """
    out = []
    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            continue
        entry = {"role": role}
        parts = []
        content = m.get("content")
        if role == "tool":
            tc_id = m.get("tool_call_id", "")
            resp = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            if truncate:
                resp = resp[:truncate]
            parts.append({"type": "tool_call_response", "id": tc_id, "response": resp})
        elif content is not None and content != "":
            if isinstance(content, str) and truncate:
                content = content[:truncate]
            for part in _otlp_content_to_parts(content):
                parts.append(part)
        # assistant 的 tool_calls
        tool_calls = m.get("tool_calls") or []
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function", {})
                parts.append({
                    "type": "tool_call",
                    "id": tc.get("id", ""),
                    "name": fn.get("name", "") if isinstance(fn, dict) else "",
                    "arguments": fn.get("arguments", {}) if isinstance(fn, dict) else {},
                })
        if parts:
            entry["parts"] = parts
        out.append(entry)
    return json.dumps(out, ensure_ascii=False)


def assistant_output_to_otlp_json(role: str, content, tool_calls: list = None, finish_reason: str = "stop", truncate: int = None) -> str:
    """把单轮 assistant 输出序列化为 OTLP output.messages 格式。

    tool_calls 非空时用 tool_call part + finish_reason=tool_calls。
    """
    parts = []
    if content:
        if isinstance(content, str) and truncate:
            content = content[:truncate]
        for part in _otlp_content_to_parts(content):
            parts.append(part)
    for tc in (tool_calls or []):
        if isinstance(tc, dict):
            fn = tc.get("function", {})
            parts.append({
                "type": "tool_call",
                "id": tc.get("id", ""),
                "name": fn.get("name", "") if isinstance(fn, dict) else "",
                "arguments": fn.get("arguments", {}) if isinstance(fn, dict) else {},
            })
    entry = {"role": "assistant", "parts": parts}
    if finish_reason:
        entry["finish_reason"] = finish_reason
    return json.dumps([entry], ensure_ascii=False)
