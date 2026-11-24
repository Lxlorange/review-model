"""Compare a generated review with the fixed GT using the DSV4F gateway."""

from __future__ import annotations

import json
import hashlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


INSTRUCTIONS = """你是标准审查报告的一致性裁判。只比较给定参照与预测，不重新审查原文。
同一错误允许不同措辞；问题描述和修改建议允许改写，只要错误类型、定位及具体问题、修改后效果相同。空字符串表示原报告没有提供该信息，不得猜测。
对 findings 做一对一匹配，索引从 0 开始；一个 finding 只能配一次。只配确实指向同一处具体错误的条目。
返回严格 JSON 对象，不要 Markdown：
{"conclusion_same":true,"matches":[{"gt_index":0,"pred_index":0,"same_dimension":true,"same_error_type":true,"same_location_issue":true,"same_fix_effect":true,"reason":"简短原因"}],"reason":"整体判断"}
conclusion_same 表示整体有无问题的结论一致。same_dimension 表示审查维度一致；same_error_type 表示错误类别一致；same_location_issue 表示位置及具体问题一致；same_fix_effect 表示建议带来的修改效果一致。字段缺失时 same_dimension 为 false。
不同错误不要为提高匹配率而配对。"""


def extract_json(text: str | None) -> Any | None:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    for block in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    found = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found = value
    return found


def parse_answer(text: str | None) -> dict[str, Any] | None:
    value = extract_json(text)
    if not isinstance(value, dict) or not isinstance(value.get("findings"), list):
        return None
    return value


def response_text(data: dict[str, Any]) -> str:
    if data.get("error"):
        raise ValueError(f"网关错误: {data['error']}")
    if data.get("status") == "incomplete" or data.get("incomplete_details"):
        raise ValueError(f"裁判输出不完整: {data.get('incomplete_details')}")
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"]
    parts = []
    for item in data.get("output", []):
        if not isinstance(item, dict) or item.get("type") == "reasoning":
            continue
        for part in item.get("content", []):
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("reasoning_text", "summary_text"):
                continue
            if isinstance(part.get("text"), str):
                parts.append(part["text"])
    if not parts:
        raise ValueError("裁判响应没有正文")
    return "".join(parts)


def validate(value: Any, gt_count: int, pred_count: int) -> dict[str, Any]:
    if not isinstance(value, dict) or type(value.get("conclusion_same")) is not bool:
        raise ValueError("裁判缺少 conclusion_same 布尔值")
    matches = value.get("matches")
    if not isinstance(matches, list):
        raise ValueError("裁判缺少 matches 数组")
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for match in matches:
        if not isinstance(match, dict):
            raise ValueError("match 必须为对象")
        gi, pi = match.get("gt_index"), match.get("pred_index")
        if type(gi) is not int or type(pi) is not int or not 0 <= gi < gt_count or not 0 <= pi < pred_count:
            raise ValueError("裁判 match 索引越界")
        if gi in used_gt or pi in used_pred:
            raise ValueError("裁判 match 非一对一")
        used_gt.add(gi)
        used_pred.add(pi)
        for key in ("same_dimension", "same_error_type", "same_location_issue", "same_fix_effect"):
            if type(match.get(key)) is not bool:
                raise ValueError(f"裁判 match 缺少 {key} 布尔值")
    value["unmatched_gt"] = sorted(set(range(gt_count)) - used_gt)
    value["unmatched_prediction"] = sorted(set(range(pred_count)) - used_pred)
    return value


class Judge:
    def __init__(self, config: dict[str, Any], api_key: str, *, level: str = "l1"):
        if not api_key:
            raise ValueError("projects/benchmark/.env 缺少 DS_V4_API_KEY")
        self.config = config
        self.api_key = api_key
        self.level = level
        self.last_request = 0.0
        if level == "l1":
            scope = "参照是 test.jsonl 的真实 GT。该题未给精确位置时，以是否指向同一具体问题判断 same_location_issue；若双方提供位置，位置也须一致。"
        elif level == "l2":
            scope = "参照是 DSV4F 的整篇审查报告，只衡量预测与它的一致性，不判断报告是否真的正确。same_location_issue 必须同时满足位置和具体问题一致；任一方缺少位置或问题描述时为 false。任一方缺少维度、错误类型或修改建议时，对应的 same_dimension、same_error_type、same_fix_effect 为 false。"
        else:
            raise ValueError(f"不支持的裁判层级: {level}")
        self.instructions = INSTRUCTIONS + "\n" + scope
        self.judge_id = hashlib.sha256(json.dumps({
            "config": config,
            "instructions": self.instructions,
        }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _request(self, gt: dict[str, Any], prediction: dict[str, Any]) -> tuple[dict[str, Any], str]:
        base = self.config["judge_api_base"].rstrip("/")
        parsed = urllib.parse.urlsplit(base)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        url = base if base.endswith("/responses") else base + "/responses"
        body_fields = {
            "model": self.config["judge_model"], "instructions": self.instructions,
            "input": json.dumps({"reference": gt, "prediction": prediction}, ensure_ascii=False),
            "temperature": 0,
            "max_output_tokens": int(self.config["judge_max_output_tokens"]),
        }
        extra = self.config.get("judge_extra_body") or {}
        if isinstance(extra, dict):
            for key, value in extra.items():
                if key not in ("model", "instructions", "input"):
                    body_fields[key] = value
        body = json.dumps(body_fields, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9", "Cache-Control": "no-cache",
            "Pragma": "no-cache", "Origin": origin, "Referer": origin + "/",
            "Sec-Fetch-Dest": "empty", "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        }
        attempts = max(1, int(self.config["judge_max_retries"]))
        for attempt in range(attempts):
            interval = float(self.config["judge_request_interval_s"])
            time.sleep(max(0, self.last_request + interval - time.monotonic()))
            self.last_request = time.monotonic()
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=float(self.config["judge_timeout_s"])) as response:
                    data = json.loads(response.read().decode("utf-8"))
                raw = response_text(data)
                return data, raw
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                if exc.code not in (403, 408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                    raise RuntimeError(f"DSV4F HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == attempts - 1:
                    raise RuntimeError(f"DSV4F 网络失败: {exc}") from exc
            time.sleep(min(30, 2 ** attempt))
        raise RuntimeError("DSV4F 请求失败")

    def compare(self, gt: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
        gf, pf = gt["findings"], prediction["findings"]
        if gt == prediction:
            verdict = {"conclusion_same": True, "matches": [
                {"gt_index": i, "pred_index": i, "same_dimension": True, "same_error_type": True,
                 "same_location_issue": True, "same_fix_effect": True,
                 "reason": "JSON 完全一致"} for i in range(len(gf))],
                "reason": "JSON 完全一致"}
            return {"source": "exact", "verdict": self._qualify_l2(validate(verdict, len(gf), len(pf)), gf, pf)}
        if not gf and not pf:
            return {"source": "empty_findings", "verdict": validate(
                {"conclusion_same": True, "matches": [], "reason": "双方均无 finding"}, 0, 0)}
        if not gf or not pf:
            return {"source": "different_conclusion", "verdict": validate(
                {"conclusion_same": False, "matches": [], "reason": "只有一方有 finding"},
                len(gf), len(pf))}
        response, raw = self._request(gt, prediction)
        verdict = extract_json(raw)
        if verdict is None:
            raise ValueError(f"裁判响应无效: 无法解析 JSON; raw={raw[:500]}")
        try:
            verdict = validate(verdict, len(gf), len(pf))
        except ValueError as exc:
            raise ValueError(f"裁判响应无效: {str(exc)}; raw={raw[:500]}") from exc
        return {"source": "dsv4f", "verdict": self._qualify_l2(verdict, gf, pf),
                "judge_response_id": response.get("id"), "judge_raw": raw}

    def _qualify_l2(self, verdict: dict[str, Any], reference: list, prediction: list) -> dict[str, Any]:
        if self.level != "l2":
            return verdict
        fields = {
            "same_location_issue": ("section", "problem_description"),
            "same_dimension": ("dimension",),
            "same_error_type": ("error_type",),
            "same_fix_effect": ("suggested_correction",),
        }
        for match in verdict["matches"]:
            gt = reference[match["gt_index"]]
            pred = prediction[match["pred_index"]]
            for flag, required in fields.items():
                if any(not str(item.get(key, "")).strip() for item in (gt, pred) for key in required):
                    match[flag] = False
        return verdict
