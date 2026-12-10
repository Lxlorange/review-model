"""
兼容 OpenAI API 的轻量级客户端
使用 httpx 直接调用，避免 openai 库的依赖问题

支持多 API key 自动切换：
- 当收到 499 (token usage limited) 时自动切换到下一个 key
- 从环境变量 API_KEYS 读取多个 key，用逗号分隔
- 或者从 API_KEY + API_KEY_FALLBACK 读取

混合策略：
- 代码层：自动切换（兜底策略）
- AI 层：可主动查询状态和切换
"""

import logging
import os
import json
import re
from typing import Optional, List, Dict, Any


logger = logging.getLogger(__name__)

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    logger.debug("python-dotenv 未安装，跳过 .env 配置加载")


_global_client: Optional["LightAIClient"] = None


def get_api_keys() -> List[str]:
    """
    从环境变量获取 API key 列表
    
    优先级：
    1. API_KEYS (逗号分隔多个 key)
    2. API_KEY + API_KEY_FALLBACK
    3. API_KEY (单个)
    """
    keys = []
    
    api_keys_env = os.environ.get("API_KEYS", "")
    if api_keys_env:
        for k in api_keys_env.split(","):
            k = k.strip()
            if k:
                keys.append(k)
    
    if not keys:
        primary_key = os.environ.get("API_KEY", "")
        if primary_key:
            keys.append(primary_key)
        
        fallback_keys = os.environ.get("API_KEY_FALLBACK", "")
        if fallback_keys:
            for k in fallback_keys.split(","):
                k = k.strip()
                if k:
                    keys.append(k)
    
    if not keys:
        raise ValueError("No API keys found. Set API_KEYS or API_KEY environment variable.")
    
    return keys


class Message:
    def __init__(self, role: str, content: str = "", tool_calls: List = None, reasoning_content: str = None):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls or []
        self.reasoning_content = reasoning_content


class Choice:
    def __init__(self, message: Message, finish_reason: str, index: int = 0):
        self.message = message
        self.finish_reason = finish_reason
        self.index = index


class ChatCompletionResponse:
    def __init__(self, choices: List[Choice], usage: dict = None, model: str = ""):
        self.choices = choices
        self.usage = usage or {}
        self.model = model


class ToolCallFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class ToolCall:
    def __init__(self, id: str, function: ToolCallFunction):
        self.id = id
        self.function = function
        self.type = "function"


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _collect_stream(streamed) -> Dict[str, Any]:
    """把 SSE 增量拼回非流式响应结构，供下游按原格式解析。"""
    content, reasoning = [], []
    tool_calls: Dict[int, Dict[str, Any]] = {}
    finish_reason, usage, model = "stop", {}, ""
    for line in streamed.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if not chunk or chunk == "[DONE]":
            continue
        try:
            event = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        model = event.get("model") or model
        usage = event.get("usage") or usage
        for choice in event.get("choices") or []:
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            for position, call in enumerate(delta.get("tool_calls") or []):
                index = call.get("index", position)
                slot = tool_calls.setdefault(index, {"id": "", "type": "function",
                                                     "function": {"name": "", "arguments": ""}})
                slot["id"] = call.get("id") or slot["id"]
                func = call.get("function") or {}
                slot["function"]["name"] += func.get("name") or ""
                slot["function"]["arguments"] += func.get("arguments") or ""
    message: Dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = [tool_calls[k] for k in sorted(tool_calls)]
    return {"model": model, "choices": [{"message": message, "finish_reason": finish_reason,
                                         "index": 0}], "usage": usage}


def _parse_inline_tool_calls(msg_data: Dict[str, Any]):
    """
    解析 Qwen3 系模型的内联工具调用格式。

    部分模型（如 Qwen3-VL 系列）不以标准 tool_calls 字段返回工具请求，
    而是将
        <tool_call>
        {"name": "xxx", "arguments": {...}}
        </tool_call>
    写在 reasoning_content（或 content）中，且 finish_reason 为 "stop"。

    这里将其归一化为标准 ToolCall 列表，并返回清理后的 content。

    Returns:
        (tool_calls: List[ToolCall], cleaned_content: str)
    """
    source = msg_data.get("reasoning_content") or ""
    inline_blocks = _TOOL_CALL_RE.findall(source)
    cleaned_content = msg_data.get("content", "") or ""

    if not inline_blocks and cleaned_content:
        inline_blocks = _TOOL_CALL_RE.findall(cleaned_content)
        if inline_blocks:
            cleaned_content = _TOOL_CALL_RE.sub("", cleaned_content).strip()

    tool_calls = []
    for i, block in enumerate(inline_blocks):
        try:
            data = json.loads(block.strip())
        except (json.JSONDecodeError, TypeError):
            continue
        name = data.get("name")
        if not name:
            continue
        args = data.get("arguments")
        if args is None:
            args = data.get("parameters", {})
        try:
            args_json = json.dumps(args, ensure_ascii=False) if isinstance(args, (dict, list)) else str(args)
        except (TypeError, ValueError):
            args_json = "{}"
        tool_calls.append(
            ToolCall(
                id=f"inline_call_{i}",
                function=ToolCallFunction(name=name, arguments=args_json),
            )
        )
    return tool_calls, cleaned_content


class ChatCompletions:
    def __init__(self, client: "LightAIClient"):
        self._client = client

    def create(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] = None,
        temperature: float = 0,
        seed: int = None,
        response_format: dict = None,
        max_tokens: int = None,
        **kwargs,
    ) -> ChatCompletionResponse:
        if os.environ.get("MODEL_API_STYLE", "chat").strip().lower() == "responses":
            from core.responses_compat import create_response

            return create_response(
                self._client, model, messages, tools=tools,
                temperature=temperature, response_format=response_format,
                max_tokens=max_tokens,
            )
        url = f"{self._client.base_url.rstrip('/')}/chat/completions"
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if seed is not None:
            payload["seed"] = seed
        if response_format is not None:
            payload["response_format"] = response_format
        
        if tools:
            payload["tools"] = tools

        # 模型请求参数全部由环境变量控制，不按模型名硬编码：
        #   MODEL_MAX_TOKENS        主模型/调用方最大输出 token（未配置则不发送该字段）
        #   MODEL_ENABLE_THINKING   是否开启思考模式（true/false）
        #   MODEL_REASONING_EFFORT  思考强度（如 low/medium/high，可选）
        if os.environ.get("MODEL_ENABLE_THINKING", "").strip().lower() in ("1", "true", "yes", "on"):
            payload["thinking"] = {"type": "enabled"}
            _effort = os.environ.get("MODEL_REASONING_EFFORT")
            if _effort:
                payload["reasoning_effort"] = _effort
        _mt = max_tokens if max_tokens is not None else os.environ.get("MODEL_MAX_TOKENS")
        if _mt:
            try:
                payload["max_tokens"] = int(_mt)
            except (TypeError, ValueError):
                pass

        # 基准测试模式：关闭思考模式，避免输出大量推理文本拖慢单次调用
        _ctk = os.environ.get("MODEL_CHAT_TEMPLATE_KWARGS")
        if _ctk:
            try:
                _parsed_ctk = json.loads(_ctk)
                if isinstance(_parsed_ctk, dict):
                    payload["chat_template_kwargs"] = _parsed_ctk
            except json.JSONDecodeError:
                pass

        raw_extra = os.environ.get("MODEL_EXTRA_BODY")
        if raw_extra:
            extra = json.loads(raw_extra)
            if not isinstance(extra, dict):
                raise ValueError("MODEL_EXTRA_BODY 必须是 JSON 对象")
            for name, value in extra.items():
                if name not in ("model", "messages", "tools", "max_tokens"):
                    payload[name] = value
        extra_headers = json.loads(os.environ.get("MODEL_EXTRA_HEADERS") or "{}")
        if not isinstance(extra_headers, dict):
            raise ValueError("MODEL_EXTRA_HEADERS 必须是 JSON 对象")

        keys_attempted = []
        max_retries_per_key = 1
        retry_delay = 2
        
        while True:
            current_key = self._client.get_current_key()
            key_masked = self._client.get_current_key_masked()
            
            if key_masked not in keys_attempted:
                keys_attempted.append(key_masked)
            
            headers = {
                "Authorization": f"Bearer {current_key}",
                "Content-Type": "application/json",
                **extra_headers,
            }
            
            for retry_count in range(max_retries_per_key + 1):
                try:
                    import time as _t
                    _req_start = _t.time()
                    _msgs = payload.get("messages") or []
                    _chars = sum(len(str(m.get("content", ""))) for m in _msgs)
                    print(f"[api] -> POST attempt {retry_count + 1}/{max_retries_per_key + 1} "
                          f"messages={len(_msgs)} chars={_chars} max_tokens={payload.get('max_tokens')}", flush=True)
                    with httpx.Client(timeout=float(os.environ.get("API_TIMEOUT_S") or os.environ.get("MODEL_TIMEOUT_S") or 600), trust_env=False) as http_client:
                        response = http_client.post(
                            url,
                            headers=headers,
                            json=payload,
                        )
                        # 网关对长请求回 502/504；同样内容改流式再试一次
                        if response.status_code in (502, 503, 504):
                            print(f"[api]    {response.status_code} 非流式，改流式重试", flush=True)
                            stream_payload = {**payload, "stream": True,
                                              "stream_options": {"include_usage": True}}
                            with http_client.stream("POST", url, headers=headers,
                                                    json=stream_payload) as streamed:
                                if streamed.status_code == 200:
                                    response = None
                                    data = _collect_stream(streamed)
                                else:
                                    response.read()
                                    data = None
                        elif response.status_code == 200:
                            data = response.json()
                        else:
                            data = None
                    print(f"[api] <- {'stream' if response is None else response.status_code} in {_t.time() - _req_start:.1f}s", flush=True)

                    if data is not None:
                        choices = []
                        for choice_data in data.get("choices", []):
                            msg_data = choice_data.get("message", {})
                            
                            tool_calls = []
                            if "tool_calls" in msg_data:
                                for tc_data in msg_data["tool_calls"]:
                                    func_data = tc_data.get("function", {})
                                    tool_call = ToolCall(
                                        id=tc_data.get("id", ""),
                                        function=ToolCallFunction(
                                            name=func_data.get("name", ""),
                                            arguments=func_data.get("arguments", "{}"),
                                        ),
                                    )
                                    tool_calls.append(tool_call)
                            
                            finish_reason = choice_data.get("finish_reason", "stop")
                            if not tool_calls:
                                inline_tool_calls, cleaned_content = _parse_inline_tool_calls(msg_data)
                                if inline_tool_calls:
                                    tool_calls = inline_tool_calls
                                    finish_reason = "tool_calls"
                                    msg_data = {**msg_data, "content": cleaned_content}
                            
                            message = Message(
                                role=msg_data.get("role", "assistant"),
                                content=msg_data.get("content", ""),
                                tool_calls=tool_calls if tool_calls else None,
                                reasoning_content=msg_data.get("reasoning_content"),
                            )
                            
                            choice = Choice(
                                message=message,
                                finish_reason=finish_reason,
                                index=choice_data.get("index", 0),
                            )
                            choices.append(choice)
                        
                        usage = data.get("usage", {})
                        resp_model = data.get("model", "")
                        return ChatCompletionResponse(choices, usage=usage, model=resp_model)
                    
                    elif response is not None and response.status_code in [429, 499]:
                        error_reasons = {
                            429: "Rate limit exceeded",
                            499: "Token usage limited",
                        }
                        reason = error_reasons.get(response.status_code, f"HTTP {response.status_code}")
                        
                        import time
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        key_short = key_masked
                        
                        print(f"\033[33m[{timestamp}] [API Key] {reason} ({response.status_code}), Key: {key_short}..., switching to next key...\033[0m")
                        
                        if not self._client.next_key():
                            raise Exception(
                                f"[{timestamp}] All API keys exhausted. Tried keys: {keys_attempted}\n"
                                f"Last error: {response.status_code} - {reason}, Key: {key_short}..."
                            )
                        
                        break
                    
                    elif response is not None and 500 <= response.status_code < 600:
                        error_reasons = {
                            500: "Internal Server Error",
                            502: "Bad Gateway",
                            503: "Service Unavailable",
                            504: "Gateway Timeout",
                        }
                        reason = error_reasons.get(response.status_code, f"HTTP {response.status_code}")
                        
                        import time
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        key_short = key_masked
                        
                        if retry_count < max_retries_per_key:
                            print(f"\033[33m[{timestamp}] [API Error] {reason} ({response.status_code}), Key: {key_short}..., retry {retry_count + 1}/{max_retries_per_key}...\033[0m")
                            time.sleep(retry_delay)
                            continue
                        else:
                            print(f"\033[31m[{timestamp}] [API Error] {reason} ({response.status_code}), Key: {key_short}..., all retries failed for current key.\033[0m")
                            print(f"\033[33m[{timestamp}] [API Key] Trying next key...\033[0m")
                            
                            if not self._client.next_key():
                                raise Exception(
                                    f"[{timestamp}] All API keys exhausted or failed. Tried keys: {keys_attempted}\n"
                                    f"Last error: {response.status_code} - {reason}, Key: {key_short}..."
                                )
                            
                            break
                    
                    else:
                        import time
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        key_short = key_masked
                        raise Exception(f"[{timestamp}] API Error: {response.status_code} - {response.text[:300]}, Key: {key_short}...")
                        
                except httpx.TimeoutException:
                    import time
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    key_short = key_masked
                    
                    if retry_count < max_retries_per_key:
                        print(f"\033[33m[{timestamp}] [API Timeout] Request timed out after {time.time() - _req_start:.0f}s, Key: {key_short}..., retry {retry_count + 1}/{max_retries_per_key}...\033[0m")
                        time.sleep(retry_delay)
                        continue
                    else:
                        print(f"\033[31m[{timestamp}] [API Timeout] All retries failed for current key, Key: {key_short}...\033[0m")
                        print(f"\033[33m[{timestamp}] [API Key] Trying next key...\033[0m")
                        
                        if not self._client.next_key():
                            raise Exception(
                                f"[{timestamp}] All API keys exhausted or timed out. Tried keys: {keys_attempted}\n"
                                f"Last error: API request timed out after {max_retries_per_key + 1} attempts per key, Key: {key_short}..."
                            )
                        
                        break
                
                except Exception as e:
                    raise e


class LightAIClient:
    def __init__(self, base_url: str = None, api_keys: List[str] = None, start_index: int = 0):
        if not HTTPX_AVAILABLE:
            raise ImportError("httpx is required. Install with: pip install httpx")
        
        self.base_url = base_url or os.environ.get("API_BASE_URL")
        
        if api_keys:
            self._api_keys = api_keys
        else:
            self._api_keys = get_api_keys()
        
        if not self._api_keys:
            raise ValueError("api_keys is required")
        self._current_index = start_index % len(self._api_keys)
        self._switch_count = 0
        self._last_error = None
        
        if not self.base_url:
            raise ValueError("base_url is required (or set API_BASE_URL env)")
        
        self.chat = ChatCompletions(self)
        self.chat.completions = self.chat
    
    def get_current_key(self) -> str:
        """获取当前使用的 API key"""
        return self._api_keys[self._current_index]
    
    def get_current_key_masked(self) -> str:
        """获取脱敏后的当前 API key"""
        return f"key-{self._current_index + 1}"
    
    def next_key(self) -> bool:
        """
        切换到下一个 API key
        
        Returns:
            True: 成功切换到下一个 key
            False: 所有 key 都用完了
        """
        if self._current_index < len(self._api_keys) - 1:
            self._current_index += 1
            self._switch_count += 1
            import time
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            key_short = self.get_current_key_masked()
            print(f"\033[33m[{timestamp}] [API Key] Switched to key {self._current_index + 1}/{len(self._api_keys)}, Key: {key_short}...\033[0m")
            return True
        return False
    
    def manual_switch(self) -> Dict[str, Any]:
        """
        手动切换到下一个 API key（供 AI 主动调用）
        
        Returns:
            状态信息字典
        """
        if self.next_key():
            return {
                "success": True,
                "message": f"Switched to key {self._current_index + 1}/{len(self._api_keys)}",
                "current_index": self._current_index,
                "total_keys": len(self._api_keys),
            }
        else:
            return {
                "success": False,
                "message": "No more keys to switch to. All keys exhausted.",
                "current_index": self._current_index,
                "total_keys": len(self._api_keys),
            }
    
    def get_key_count(self) -> int:
        """获取可用的 API key 数量"""
        return len(self._api_keys)
    
    def get_current_index(self) -> int:
        """获取当前 key 的索引"""
        return self._current_index
    
    def reset(self) -> Dict[str, Any]:
        """
        重置客户端状态：回到第一个 key，重置 switch_count
        
        用于：所有 key 都失败后，想从头再试一遍
        """
        old_index = self._current_index
        self._current_index = 0
        self._switch_count = 0
        return {
            "success": True,
            "message": f"Reset from key {old_index + 1} to key 1",
            "current_index": 0,
            "total_keys": len(self._api_keys),
        }
    
    def get_status(self) -> Dict[str, Any]:
        """
        获取当前 API key 状态（供 AI 查询）
        
        Returns:
            状态信息字典
        """
        return {
            "current_index": self._current_index,
            "current_key": self.get_current_key_masked(),
            "total_keys": len(self._api_keys),
            "switch_count": self._switch_count,
            "remaining_keys": len(self._api_keys) - self._current_index - 1,
            "keys_info": [
                {
                    "index": i,
                    "is_current": i == self._current_index,
                    "key_masked": f"key-{i + 1}",
                }
                for i in range(len(self._api_keys))
            ],
        }


def get_client() -> LightAIClient:
    """获取全局单例客户端"""
    global _global_client
    if _global_client is None:
        _global_client = LightAIClient()
    return _global_client


def reset_client():
    """重置全局客户端（用于测试）"""
    global _global_client
    _global_client = None


def api_key_status() -> str:
    """
    获取当前 API key 状态（工具函数）
    
    Returns:
        JSON 格式的状态信息
    """
    try:
        client = get_client()
        status = client.get_status()
        return json.dumps(status, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"Error: {e}"


def api_key_switch() -> str:
    """
    手动切换到下一个 API key（工具函数）
    
    Returns:
        JSON 格式的切换结果
    """
    try:
        client = get_client()
        result = client.manual_switch()
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"Error: {e}"
