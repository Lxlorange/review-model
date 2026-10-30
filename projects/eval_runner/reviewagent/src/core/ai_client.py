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
import time
import threading
from typing import Optional, List, Dict, Any, Iterator

from core import trace


logger = logging.getLogger(__name__)

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    logger.debug("python-dotenv 未安装，跳过 .env 配置加载")


_global_client: Optional["LightAIClient"] = None

# 撞限流后在同一把 key 上退避重试的基数，秒。第 n 次重试等 RATE_LIMIT_DELAY * n。
RATE_LIMIT_DELAY = float(os.environ.get("RATE_LIMIT_DELAY", "5"))

# 进程级限流冷却：任一请求撞 429 后，所有线程一起等，避免并发线程轮番撞墙。
_rate_guard = threading.Lock()
_rate_cooldown_until = 0.0


def _wait_rate_cooldown():
    while True:
        with _rate_guard:
            wait = _rate_cooldown_until - time.monotonic()
        if wait <= 0:
            return
        time.sleep(min(wait, 2.0))


def _note_rate_limit(wait_s):
    global _rate_cooldown_until
    with _rate_guard:
        _rate_cooldown_until = max(_rate_cooldown_until, time.monotonic() + wait_s)


def _retry_after_seconds(response, default):
    """优先按服务端 Retry-After 等，最长 120 秒。"""
    raw = (response.headers.get("Retry-After") or "").strip()
    if not raw:
        return default
    try:
        return max(1.0, min(float(raw), 120.0))
    except ValueError:
        return default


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


def _record_trace(kind, model, base_url, messages, started, response=None, usage=None, error=""):
    trace.record(
        kind=kind,
        model=model,
        base_url=base_url,
        messages=messages,
        response=response,
        usage=usage,
        error=error,
        elapsed_ms=(time.monotonic() - started) * 1000,
    )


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
        extra_body: dict = None,
        **kwargs,
    ) -> ChatCompletionResponse:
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
                requested = int(_mt)
                # 按模型上下文动态收紧 max_tokens，避免 input + output 超过 64k。
                # 中文按 1 字符≈1 token 保守估计；英文/JSON 通常更少，留出 reserve。
                context = int(os.environ.get("MODEL_CONTEXT_TOKENS", "65536"))
                reserve = int(os.environ.get("MODEL_OUTPUT_RESERVE", "2048"))
                # 下限：模型思考也占输出额度，压到几百 token 只会得到空正文。
                # 输入真的超长时由 agent 循环裁剪历史工具结果，不在这里无限压缩输出。
                min_output = int(os.environ.get("MODEL_MIN_OUTPUT_TOKENS", "2048"))
                input_chars = sum(len(str(m.get("content") or "")) for m in messages)
                for m in messages:
                    for tc in m.get("tool_calls") or []:
                        input_chars += len(str((tc.get("function") or {}).get("arguments") or ""))
                if tools:
                    input_chars += len(json.dumps(tools, ensure_ascii=False))
                cap = context - input_chars - reserve
                if cap < min_output:
                    payload["max_tokens"] = min_output
                    print(
                        f"[ai_client] 输入过长：context={context}, input≈{input_chars}, "
                        f"reserve={reserve}，输出仍保底 {min_output} token；"
                        "应在 agent 循环里裁剪历史工具结果",
                        flush=True,
                    )
                else:
                    payload["max_tokens"] = max(min_output, min(requested, cap))
                if requested > cap >= min_output:
                    print(
                        f"[ai_client] max_tokens {requested} -> {payload['max_tokens']} "
                        f"(context={context}, input≈{input_chars}, reserve={reserve})",
                        flush=True,
                    )
            except (TypeError, ValueError):
                pass

        # 各候选模型关闭思考的写法不同，由试验进程写入 MODEL_EXTRA_BODY。
        extra_raw = os.environ.get("MODEL_EXTRA_BODY", "").strip()
        if extra_raw:
            try:
                extra = json.loads(extra_raw)
            except json.JSONDecodeError:
                extra = None
            if isinstance(extra, dict):
                nested = extra.pop("extra_body", None)
                if isinstance(nested, dict):
                    extra.update(nested)
                for key, value in extra.items():
                    if key not in ("model", "messages", "tools"):
                        payload[key] = value

        # 单次调用的额外参数，优先于全局 MODEL_EXTRA_BODY。
        if isinstance(extra_body, dict):
            for key, value in extra_body.items():
                if key not in ("model", "messages", "tools"):
                    payload[key] = value

        trace_kind = self._client.trace_kind
        trace_base_url = self._client.base_url

        keys_attempted = []
        max_retries_per_key = int(os.environ.get("API_MAX_RETRIES_PER_KEY", "2"))
        retry_delay = float(os.environ.get("API_RETRY_DELAY", "2"))
        request_timeout = float(os.environ.get("API_TIMEOUT_S", "600"))

        while True:
            current_key = self._client.get_current_key()
            key_masked = current_key[:8] + "..." if len(current_key) > 8 else current_key

            if key_masked not in keys_attempted:
                keys_attempted.append(key_masked)

            headers = {
                "Authorization": f"Bearer {current_key}",
                "Content-Type": "application/json",
            }

            for retry_count in range(max_retries_per_key + 1):
                _wait_rate_cooldown()
                attempt_started = time.monotonic()
                trace.request_sent(trace_kind, model, trace_base_url)
                try:
                    with httpx.Client(timeout=request_timeout, trust_env=False) as http_client:
                        response = http_client.post(
                            url,
                            headers=headers,
                            json=payload,
                        )
                    
                    if response.status_code == 200:
                        data = response.json()
                        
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
                        _record_trace(trace_kind, resp_model or model, trace_base_url, messages,
                                      attempt_started, response=data, usage=usage)
                        return ChatCompletionResponse(choices, usage=usage, model=resp_model)
                    
                    elif response.status_code in [429, 499]:
                        reason = {429: "Rate limit exceeded", 499: "Token usage limited"}[response.status_code]
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        key_short = current_key[:10] if len(current_key) > 10 else current_key

                        # 限流先在同一把 key 上退避重试。只有一把 key 时切 key 是无解的，
                        # 立刻抛错会让所有后续调用连环失败。冷却对进程内所有线程生效。
                        wait = _retry_after_seconds(response, RATE_LIMIT_DELAY * (retry_count + 1))
                        _note_rate_limit(wait)
                        if retry_count < max_retries_per_key:
                            print(f"\033[33m[{timestamp}] [API Key] {reason} ({response.status_code}), "
                                  f"Key: {key_short}..., {wait:.0f} 秒后重试同一把 key...\033[0m")
                            continue

                        print(f"\033[33m[{timestamp}] [API Key] {reason} ({response.status_code}), "
                              f"Key: {key_short}..., 重试已用尽，切换下一把 key...\033[0m")

                        if not self._client.next_key():
                            exhausted = (
                                f"[{timestamp}] All API keys exhausted. Tried keys: {keys_attempted}\n"
                                f"Last error: {response.status_code} - {reason}, Key: {key_short}..."
                            )
                            _record_trace(trace_kind, model, trace_base_url, messages, attempt_started,
                                          error=exhausted)
                            raise Exception(exhausted)

                        _record_trace("key_fallback", model, trace_base_url, messages, attempt_started,
                                      error=f"{reason}（HTTP {response.status_code}），切换到下一个 key")
                        break
                    
                    elif 500 <= response.status_code < 600:
                        error_reasons = {
                            500: "Internal Server Error",
                            502: "Bad Gateway",
                            503: "Service Unavailable",
                            504: "Gateway Timeout",
                        }
                        reason = error_reasons.get(response.status_code, f"HTTP {response.status_code}")
                        
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        key_short = current_key[:10] if len(current_key) > 10 else current_key
                        
                        if retry_count < max_retries_per_key:
                            print(f"\033[33m[{timestamp}] [API Error] {reason} ({response.status_code}), Key: {key_short}..., retry {retry_count + 1}/{max_retries_per_key}...\033[0m")
                            time.sleep(retry_delay)
                            continue
                        else:
                            print(f"\033[31m[{timestamp}] [API Error] {reason} ({response.status_code}), Key: {key_short}..., all retries failed for current key.\033[0m")
                            print(f"\033[33m[{timestamp}] [API Key] Trying next key...\033[0m")
                            
                            if not self._client.next_key():
                                exhausted = (
                                    f"[{timestamp}] All API keys exhausted or failed. Tried keys: {keys_attempted}\n"
                                    f"Last error: {response.status_code} - {reason}, Key: {key_short}..."
                                )
                                _record_trace(trace_kind, model, trace_base_url, messages,
                                              attempt_started, error=exhausted)
                                raise Exception(exhausted)

                            break
                    
                    else:
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        key_short = current_key[:10] if len(current_key) > 10 else current_key
                        fatal = f"[{timestamp}] API Error: {response.status_code} - {response.text}, Key: {key_short}..."
                        _record_trace(trace_kind, model, trace_base_url, messages, attempt_started,
                                      error=fatal)
                        raise Exception(fatal)
                        
                except httpx.TimeoutException:
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    key_short = current_key[:10] if len(current_key) > 10 else current_key
                    
                    if retry_count < max_retries_per_key:
                        print(f"\033[33m[{timestamp}] [API Timeout] Request timed out, Key: {key_short}..., retry {retry_count + 1}/{max_retries_per_key}...\033[0m")
                        time.sleep(retry_delay)
                        continue
                    else:
                        print(f"\033[31m[{timestamp}] [API Timeout] All retries failed for current key, Key: {key_short}...\033[0m")
                        print(f"\033[33m[{timestamp}] [API Key] Trying next key...\033[0m")
                        
                        if not self._client.next_key():
                            exhausted = (
                                f"[{timestamp}] All API keys exhausted or timed out. Tried keys: {keys_attempted}\n"
                                f"Last error: API request timed out after {max_retries_per_key + 1} attempts per key, Key: {key_short}..."
                            )
                            _record_trace(trace_kind, model, trace_base_url, messages,
                                          attempt_started, error=exhausted)
                            raise Exception(exhausted)

                        break
                
                except Exception as e:
                    raise e


class LightAIClient:
    def __init__(self, base_url: str = None, api_keys: List[str] = None, start_index: int = 0,
                 trace_kind: str = "chat"):
        if not HTTPX_AVAILABLE:
            raise ImportError("httpx is required. Install with: pip install httpx")

        self.base_url = base_url or os.environ.get("API_BASE_URL")
        # trace 里区分文本调用和视觉调用，默认文本。
        self.trace_kind = trace_kind

        if api_keys:
            self._api_keys = api_keys
        else:
            self._api_keys = get_api_keys()
        
        self._current_index = start_index % len(self._api_keys)
        self._switch_count = 0
        self._last_error = None
        
        if not self.base_url:
            raise ValueError("base_url is required (or set API_BASE_URL env)")
        if not self._api_keys:
            raise ValueError("api_keys is required")
        
        self.chat = ChatCompletions(self)
        self.chat.completions = self.chat
    
    def get_current_key(self) -> str:
        """获取当前使用的 API key"""
        return self._api_keys[self._current_index]
    
    def get_current_key_masked(self) -> str:
        """获取脱敏后的当前 API key"""
        key = self.get_current_key()
        if len(key) > 12:
            return key[:8] + "..." + key[-4:]
        return "***"
    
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
            key_short = self.get_current_key()[:10] if len(self.get_current_key()) > 10 else self.get_current_key()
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
                    "key_masked": (self._api_keys[i][:8] + "..." + self._api_keys[i][-4:]) if len(self._api_keys[i]) > 12 else "***",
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
