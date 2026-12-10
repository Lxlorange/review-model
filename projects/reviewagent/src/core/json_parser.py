"""
JSON Parser with robust error handling and auto-fix capabilities.

Handles common issues:
- Chinese quotes “” → ""
- Single quotes '' → ""
- Markdown code blocks ```json ... ```
- Trailing commas
- Missing quotes around keys
- Control characters
- Escape issues
"""

import re
import json
from typing import Any, Optional, Tuple


def extract_json_from_markdown(text: str) -> str:
    """
    Extract JSON content from markdown code blocks.
    
    Handles:
    - ```json ... ```
    - ``` ... ```
    - Single backticks `...`
    """
    if not text:
        return text
    
    patterns = [
        r'```json\s*([\s\S]*?)\s*```',
        r'```\s*([\s\S]*?)\s*```',
        r'`([\s\S]*?)`',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    
    return text


def fix_chinese_quotes(text: str) -> str:
    """
    Replace Chinese quotes with standard quotes.
    “” → ""
    ‘’ → ''
    
    Only replaces Chinese quotes that are OUTSIDE JSON strings (structural quotes),
    to avoid breaking valid JSON where Chinese quotes appear as string content.
    """
    if not text:
        return text
    
    result = []
    in_str = False
    escape = False
    for ch in text:
        if escape:
            escape = False
            result.append(ch)
            continue
        if ch == '\\' and in_str:
            escape = True
            result.append(ch)
            continue
        if ch == '"':
            in_str = not in_str
            result.append(ch)
            continue
        if in_str:
            result.append(ch)
        else:
            if ch in '""':
                result.append('"')
            elif ch in '\'\u2018\u2019':
                result.append("'")
            else:
                result.append(ch)
    
    return ''.join(result)


def fix_single_quotes(text: str) -> str:
    """
    Replace single quotes with double quotes where appropriate.
    
    This is tricky because single quotes can appear inside strings.
    We try to intelligently replace only the structural single quotes.
    """
    if not text:
        return text
    
    if '"' not in text:
        text = text.replace("'", '"')
        return text
    
    return text


def remove_trailing_commas(text: str) -> str:
    """
    Remove trailing commas in JSON objects and arrays.
    
    Handles:
    - {"a": 1,} → {"a": 1}
    - [1, 2,] → [1, 2]
    """
    if not text:
        return text
    
    text = re.sub(r',\s*}', '}', text)
    text = re.sub(r',\s*]', ']', text)
    
    return text


def fix_unquoted_keys(text: str) -> str:
    """
    Add quotes around unquoted keys in JSON objects.
    
    Handles:
    - {key: "value"} → {"key": "value"}
    """
    if not text:
        return text
    
    pattern = r'([{,])\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:'
    
    def add_quotes(match):
        prefix = match.group(1)
        key = match.group(2)
        return f'{prefix}"{key}":'
    
    text = re.sub(pattern, add_quotes, text)
    
    return text


def fix_control_chars(text: str) -> str:
    """
    Remove or escape control characters that would break JSON parsing.
    
    Handles:
    - Newlines inside strings
    - Tabs
    - Other control characters
    """
    if not text:
        return text
    
    lines = text.split('\n')
    in_string = False
    result = []
    
    for line in lines:
        new_line = []
        for char in line:
            if char == '"':
                in_string = not in_string
                new_line.append(char)
            elif in_string:
                if char == '\n':
                    new_line.append('\\n')
                elif char == '\t':
                    new_line.append('\\t')
                elif ord(char) < 32:
                    pass
                else:
                    new_line.append(char)
            else:
                new_line.append(char)
        
        result.append(''.join(new_line))
    
    return '\n'.join(result)


def _find_balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Find the matching close character for an open character at position `start`."""
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == '\\' and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_json_array_or_object(text: str) -> str:
    """
    Extract the outermost JSON array [...] or object {...} from text.
    
    Determines which bracket opens first (ignoring strings), then extracts
    the complete balanced structure. This handles cases where a subagent
    wraps JSON in natural language without markdown code blocks.
    """
    if not text:
        return text

    # Find the first [ and { that are NOT inside a quoted string
    first_bracket = -1
    first_brace = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == '\\' and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == '[' and first_bracket < 0:
            first_bracket = i
        elif ch == '{' and first_brace < 0:
            first_brace = i

    # Decide which to extract: prefer the earlier one
    if first_bracket >= 0 and (first_brace < 0 or first_bracket < first_brace):
        end = _find_balanced(text, first_bracket, '[', ']')
        if end >= 0:
            return text[first_bracket:end + 1]
    elif first_brace >= 0:
        end = _find_balanced(text, first_brace, '{', '}')
        if end >= 0:
            return text[first_brace:end + 1]

    # Fallback: try the other bracket type
    if first_brace >= 0 and first_bracket >= 0:
        if first_bracket < first_brace:
            end = _find_balanced(text, first_brace, '{', '}')
            if end >= 0:
                return text[first_brace:end + 1]
        else:
            end = _find_balanced(text, first_bracket, '[', ']')
            if end >= 0:
                return text[first_bracket:end + 1]

    return text


def try_parse_json(text: str) -> Tuple[Optional[Any], str]:
    """
    Try to parse JSON with multiple fallback strategies.
    
    Returns:
        Tuple of (parsed_value, error_message)
        If successful, error_message is empty
        If failed, parsed_value is None and error_message contains details
    """
    if not text:
        return None, "Empty input"
    
    try:
        return json.loads(text), ""
    except json.JSONDecodeError as exc:
        last_error = exc

    strategies = (
        ("extract markdown", extract_json_from_markdown),
        ("extract array/object", extract_json_array_or_object),
        ("chinese quotes", fix_chinese_quotes),
        ("single quotes", fix_single_quotes),
        ("trailing commas", remove_trailing_commas),
        ("unquoted keys", fix_unquoted_keys),
        ("control chars", fix_control_chars),
    )
    current = text
    applied = []
    for name, repair in strategies:
        candidate = repair(current)
        if candidate == current:
            continue
        current = candidate
        applied.append(name)
        try:
            return json.loads(current), f"Parsed successfully after applying: {', '.join(applied)}"
        except json.JSONDecodeError as exc:
            last_error = exc
    excerpt = text[:500] + ("..." if len(text) > 500 else "")
    return None, f"JSON parse error: {last_error}\n\nOriginal content:\n{excerpt}"
