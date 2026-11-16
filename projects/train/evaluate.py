"""Evaluate Base/LoRA teacher-forced loss and generated JSON with vLLM."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from array import array
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AWQ_MODEL = "/path/to/awq_model"


def _read_meta(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("每条样本的 meta 必须是 JSON 对象或 JSON 字符串")
    return value


def _normalize_token_ids(value: Any, source: Path, line_number: int) -> list[int]:
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise ValueError(f"{source}:{line_number} tokenizer 结果缺少 input_ids")
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"{source}:{line_number} 预期单条样本的 tokenizer 结果")
        value = value[0]
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{source}:{line_number} tokenizer 未返回 token ID 列表")
    return [int(token_id) for token_id in value]


def load_prompts(test_file: Path, tokenizer: Any) -> list[dict[str, Any]]:
    prompts = []
    with test_file.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{test_file}:{line_number} 缺少非空 messages 列表")
            first = messages[0]
            if not isinstance(first, dict) or first.get("role") != "user":
                raise ValueError(f"{test_file}:{line_number} 第一条消息必须是 user")
            if len(messages) < 2 or not isinstance(messages[1], dict) or messages[1].get("role") != "assistant":
                raise ValueError(f"{test_file}:{line_number} 缺少 assistant 标准答案，无法计算 test loss")
            content = first.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"{test_file}:{line_number} user.content 必须是非空字符串")
            gold_answer = messages[1].get("content")
            if not isinstance(gold_answer, str) or not gold_answer.strip():
                raise ValueError(f"{test_file}:{line_number} assistant.content 必须是非空字符串")

            user_messages = [{"role": "user", "content": content}]
            input_ids = _normalize_token_ids(
                tokenizer.apply_chat_template(
                    user_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                test_file,
                line_number,
            )
            meta = _read_meta(row.get("meta"))
            prompts.append({
                "sample_index": len(prompts),
                "source_line": line_number,
                "sample_id": meta.get("sample_id"),
                "prompt_tokens": len(input_ids),
                "prompt_token_ids": array("I", input_ids),
                "prompt_text": content,
                "gold_answer": gold_answer,
                "task_family": meta.get("task_family"),
                "skill_id": meta.get("skill_id"),
                "label": meta.get("label"),
            })
    if not prompts:
        raise ValueError(f"测试集没有有效样本：{test_file}")
    return prompts


def prepare_loss_examples(
    prompts: list[dict[str, Any]],
    tokenizer: Any,
    max_model_len: int,
    test_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    examples = []
    over_context = 0
    for item in prompts:
        if item["prompt_tokens"] >= max_model_len:
            over_context += 1
            continue
        messages = [
            {"role": "user", "content": item["prompt_text"]},
            {"role": "assistant", "content": item["gold_answer"]},
        ]
        input_ids = _normalize_token_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            ),
            test_file,
            item["source_line"],
        )
        prompt_ids = list(item["prompt_token_ids"])
        if input_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                f"测试集第 {item['source_line']} 行：完整对话 token 序列不以 user prompt 的 "
                "generation prefix 开头，无法安全计算 assistant-only loss"
            )
        if len(input_ids) > max_model_len:
            over_context += 1
            continue
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
        target_tokens = sum(token_id != -100 for token_id in labels[1:])
        if target_tokens == 0:
            raise ValueError(f"测试集第 {item['source_line']} 行没有可计分的 assistant token")
        examples.append({
            "sample_index": item["sample_index"],
            "sample_id": item["sample_id"],
            "task_family": item["task_family"],
            "skill_id": item["skill_id"],
            "label": item["label"],
            "input_ids": array("I", input_ids),
            "labels": array("q", labels),
            "target_tokens": target_tokens,
        })
    return examples, {
        "input_total": len(prompts),
        "scored_samples": len(examples),
        "filtered_over_context": over_context,
        "max_model_len": max_model_len,
        "target_tokens": sum(example["target_tokens"] for example in examples),
    }


def select_prompts(
    prompts: list[dict[str, Any]],
    max_model_len: int,
    max_tokens: int,
    long_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    prompt_budget = max_model_len - max_tokens
    if prompt_budget <= 0:
        raise ValueError("max_tokens 必须小于 max_model_len")

    selected = []
    long_count = 0
    over_model_limit_count = 0
    no_output_room_count = 0
    short_count = 0
    for item in prompts:
        is_long = item["prompt_tokens"] > 8192
        if is_long:
            long_count += 1
        else:
            short_count += 1
        if long_only and not is_long:
            continue
        if item["prompt_tokens"] > max_model_len:
            over_model_limit_count += 1
            continue
        if item["prompt_tokens"] > prompt_budget:
            no_output_room_count += 1
            continue
        selected.append(item)

    return selected, {
        "input_total": len(prompts),
        "prompt_le_8192": short_count,
        "prompt_gt_8192": long_count,
        "selected": len(selected),
        "filtered_over_model_limit": over_model_limit_count,
        "filtered_for_output_budget": no_output_room_count,
    }


def parse_json_output(text: str) -> Any | None:
    def reject_constant(value: str) -> None:
        raise ValueError(f"非标准 JSON 常量：{value}")

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"重复 JSON 字段：{key}")
            result[key] = value
        return result

    try:
        value = json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    if not isinstance(value.get("checks"), list) or not isinstance(value.get("findings"), list):
        return None
    return value


def _result_record(item: dict[str, Any], request_output: Any) -> dict[str, Any]:
    text = request_output.outputs[0].text
    parsed = parse_json_output(text)
    return {
        "sample_index": item["sample_index"],
        "sample_id": item["sample_id"],
        "task_family": item["task_family"],
        "skill_id": item["skill_id"],
        "label": item["label"],
        "prompt_tokens": item["prompt_tokens"],
        "predict": text,
        "valid_json": parsed is not None,
        "json_value": parsed,
        "completion_tokens": len(request_output.outputs[0].token_ids),
        "finish_reason": request_output.outputs[0].finish_reason,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid = sum(record["valid_json"] for record in records)
    result = {
        "total": total,
        "valid_json": valid,
        "json_success_rate": valid / total if total else None,
        "finish_reason_counts": dict(Counter(
            str(record["finish_reason"]) for record in records
        )),
    }
    dimensions = {}
    for field in ("task_family", "skill_id", "label"):
        groups: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            key = str(record.get(field) or "未标注")
            groups.setdefault(key, []).append(record)
        dimensions[field] = {
            key: {
                "total": len(group),
                "valid_json": sum(record["valid_json"] for record in group),
                "json_success_rate": sum(record["valid_json"] for record in group) / len(group),
            }
            for key, group in sorted(groups.items())
        }
    result["by_dimension"] = dimensions
    return result


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_test_loss(
    model_path: str,
    examples: list[dict[str, Any]],
    adapter_path: str | None = None,
    device_map: Any = "auto",
    max_memory: Any = None,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("test loss 评测需要 CUDA GPU")

    model = None
    try:
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
        }
        if max_memory is not None:
            model_kwargs["max_memory"] = max_memory
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        model.eval()
        input_device = model.get_input_embeddings().weight.device
        records = []
        with torch.inference_mode():
            for example in examples:
                input_ids = torch.tensor(
                    [list(example["input_ids"])],
                    dtype=torch.long,
                    device=input_device,
                )
                labels = torch.tensor(
                    [list(example["labels"])],
                    dtype=torch.long,
                    device=input_device,
                )
                try:
                    output = model(input_ids=input_ids, labels=labels, use_cache=False)
                except torch.cuda.OutOfMemoryError as exc:
                    raise RuntimeError(
                        "CUDA OOM during test-loss evaluation "
                        f"(sample_index={example['sample_index']}); lower "
                        "eval_loss_max_model_len or configure "
                        "eval_device_map/eval_max_memory."
                    ) from exc
                mean_loss = float(output.loss.float().item())
                target_tokens = example["target_tokens"]
                records.append({
                    "sample_index": example["sample_index"],
                    "sample_id": example["sample_id"],
                    "task_family": example["task_family"],
                    "skill_id": example["skill_id"],
                    "label": example["label"],
                    "target_tokens": target_tokens,
                    "loss": mean_loss,
                    "negative_log_likelihood": mean_loss * target_tokens,
                })
                del output, input_ids, labels
        return records
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA OOM during test-loss evaluation (model loading or sample forward); "
            "configure eval_device_map/eval_max_memory or use a shorter "
            "eval_loss_max_model_len."
        ) from exc
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        time.sleep(2)


def summarize_loss(records: list[dict[str, Any]]) -> dict[str, Any]:
    token_count = sum(record["target_tokens"] for record in records)
    if token_count == 0:
        return {
            "samples": len(records),
            "target_tokens": 0,
            "mean_token_loss": None,
            "perplexity": None,
        }
    mean_loss = sum(record["negative_log_likelihood"] for record in records) / token_count
    return {
        "samples": len(records),
        "target_tokens": token_count,
        "mean_token_loss": mean_loss,
        "perplexity": math.exp(mean_loss),
    }


def run_inference(
    model_path: str,
    prompts: list[dict[str, Any]],
    max_model_len: int,
    max_tokens: int,
    gpu_memory_utilization: float,
    max_num_seqs: int,
    lora_path: str | None = None,
    quantization: str | None = None,
    max_lora_rank: int = 8,
    tensor_parallel_size: int = 1,
    inference_batch_size: int = 1,
) -> list[dict[str, Any]]:
    import torch
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("vLLM 评测需要 CUDA GPU")
    if tensor_parallel_size <= 0:
        raise ValueError("tensor_parallel_size 必须是正整数")
    if inference_batch_size <= 0:
        raise ValueError("inference_batch_size 必须是正整数")
    if max_num_seqs <= 0:
        raise ValueError("max_num_seqs 必须是正整数")

    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "trust_remote_code": True,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_num_seqs": max_num_seqs,
        "tensor_parallel_size": tensor_parallel_size,
        "enforce_eager": True,
    }
    if lora_path:
        llm_kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank)
    if quantization:
        llm_kwargs["quantization"] = quantization

    for item in prompts:
        if item["prompt_tokens"] + max_tokens > max_model_len:
            raise ValueError(
                f"样本 {item['sample_index']} 的提示词为 {item['prompt_tokens']} tokens，"
                f"加上 max_tokens={max_tokens} 后超过 max_model_len={max_model_len}"
            )

    llm = None
    try:
        llm = LLM(**llm_kwargs)
        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
        )
        kwargs: dict[str, Any] = {}
        if lora_path:
            from vllm.lora.request import LoRARequest

            kwargs["lora_request"] = LoRARequest("review-lora", 1, lora_path)
        records = []
        for start in range(0, len(prompts), inference_batch_size):
            batch = prompts[start:start + inference_batch_size]
            token_prompts = [
                {"prompt_token_ids": list(item["prompt_token_ids"])}
                for item in batch
            ]
            outputs = llm.generate(token_prompts, sampling_params, **kwargs)
            if len(outputs) != len(batch):
                raise RuntimeError(
                    f"vLLM 返回 {len(outputs)} 条结果，预期 {len(batch)} 条"
                )
            records.extend(
                _result_record(item, output)
                for item, output in zip(batch, outputs, strict=True)
            )
        return records
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA OOM during vLLM evaluation; reduce eval_max_num_seqs or "
            "eval_max_tokens/use a smaller scenario. If the GPU is shared, lower "
            "eval_gpu_memory_utilization; if model weights or the KV cache do not "
            "fit, increase eval_tensor_parallel_size across available GPUs."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        raise RuntimeError(
            "vLLM reported an out-of-memory error; reduce eval_max_num_seqs or "
            "eval_max_tokens/use a smaller scenario. If the GPU is shared, lower "
            "eval_gpu_memory_utilization; if model weights or the KV cache do not "
            "fit, increase eval_tensor_parallel_size across available GPUs."
        ) from exc
    finally:
        engine = getattr(llm, "llm_engine", None) if llm is not None else None
        shutdown = getattr(engine, "shutdown", None)
        try:
            if callable(shutdown):
                shutdown()
        finally:
            del shutdown
            del engine
            del llm
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            time.sleep(2)


def compare_records(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> dict[str, Any]:
    if [item["sample_index"] for item in left] != [item["sample_index"] for item in right]:
        raise ValueError("对比结果的样本索引不一致")
    total = len(left)
    exact_text = sum(a["predict"] == b["predict"] for a, b in zip(left, right, strict=True))
    exact_json = sum(
        a["valid_json"] and b["valid_json"] and a["json_value"] == b["json_value"]
        for a, b in zip(left, right, strict=True)
    )
    return {
        "compared": total,
        "exact_text_match": exact_text,
        "exact_text_match_rate": exact_text / total if total else None,
        "same_json_value": exact_json,
        "same_json_value_rate": exact_json / total if total else None,
    }


def _write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "vllm_evaluation_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# vLLM 微调效果评测报告", ""]
    loss_result = report.get("test_loss")
    if loss_result:
        lines.extend([
            "## Test set 交叉熵",
            "",
            f"- 样本筛选：{json.dumps(loss_result['selection'], ensure_ascii=False)}",
        ])
        for model_name in ("base", "lora"):
            if model_name in loss_result:
                stats = loss_result[model_name]
                mean_loss = stats["mean_token_loss"]
                perplexity = stats["perplexity"]
                lines.append(
                    f"- {model_name}：token-level loss="
                    f"{mean_loss:.6f}, perplexity={perplexity:.6f}, "
                    f"{stats['samples']} 样本 / {stats['target_tokens']} 个答案 token"
                )
        lines.append("")
    for name, result in report.get("scenarios", {}).items():
        lines.extend([f"## {name}", ""])
        if "selection" in result:
            lines.append(f"- 样本筛选：{json.dumps(result['selection'], ensure_ascii=False)}")
        for model_name in ("base", "lora", "awq"):
            if model_name in result:
                stats = result[model_name]
                rate = stats["json_success_rate"]
                rate_text = "N/A" if rate is None else f"{rate:.2%}"
                lines.append(
                    f"- {model_name}：{stats['valid_json']}/{stats['total']} "
                    f"JSON 格式成功（{rate_text}）"
                )
                lines.append(
                    f"  - 达到生成长度上限："
                    f"{stats['finish_reason_counts'].get('length', 0)} 条"
                )
                for dimension, groups in stats.get("by_dimension", {}).items():
                    breakdown = ", ".join(
                        f"{key} {group['valid_json']}/{group['total']} "
                        f"({group['json_success_rate']:.2%})"
                        for key, group in groups.items()
                    )
                    lines.append(f"  - 按 {dimension}：{breakdown}")
        if "comparison" in result:
            comparison = result["comparison"]
            exact = comparison["exact_text_match_rate"]
            exact_text = "N/A" if exact is None else f"{exact:.2%}"
            json_equal = comparison["same_json_value_rate"]
            json_equal_text = "N/A" if json_equal is None else f"{json_equal:.2%}"
            lines.extend([
                f"- 输出文本完全一致率：{exact_text}",
                f"- 解析后 JSON 值一致率：{json_equal_text}",
            ])
        lines.append("")
    lines.extend([
        "JSON 格式成功定义为：输出本身可被 `json.loads` 解析为对象，且包含数组类型的 "
        "`checks` 和 `findings` 字段；代码围栏或 JSON 外的说明文本均计为失败。",
        "",
    ])
    (output_dir / "vllm_evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"vLLM 对比报告：{json_path}")


def _create_evaluation_dir(run_dir: Path) -> Path:
    tests_dir = run_dir / "tests"
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    for suffix in range(1000):
        run_name = f"eval_{stamp}_{time.time_ns()}"
        if suffix:
            run_name = f"{run_name}_{suffix}"
        output_dir = tests_dir / run_name
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return output_dir
    raise RuntimeError(f"无法在 {tests_dir} 下创建唯一的评测结果目录")


def run_evaluation(
    config: dict[str, Any],
    scenario: str = "8k",
    awq_model: str | None = None,
    include_loss: bool = True,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    model_path = config["model_name_or_path"]
    adapter_path = config.get("adapter_name_or_path")
    if not adapter_path:
        raise ValueError("评测 LoRA 前请在配置中设置 adapter_name_or_path")
    test_file = Path(config.get("test_file", Path(config["clean_dir"]) / "test.jsonl"))
    output_dir = _create_evaluation_dir(Path(config["run_dir"]))
    max_tokens = int(config.get("eval_max_tokens", 1024))
    gpu_memory_utilization = float(config.get("eval_gpu_memory_utilization", 0.70))
    max_num_seqs = int(config.get("eval_max_num_seqs", 1))
    inference_batch_size = int(config.get("eval_batch_size", 1))
    tensor_parallel_size = int(config.get("eval_tensor_parallel_size", 1))
    long_gpu_memory_utilization = float(
        config.get("eval_long_gpu_memory_utilization", gpu_memory_utilization)
    )
    device_map = config.get("eval_device_map", "auto")
    max_memory = config.get("eval_max_memory")
    if max_tokens <= 0:
        raise ValueError("eval_max_tokens 必须是正整数")
    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("eval_gpu_memory_utilization 必须在 (0, 1] 范围内")
    if not 0 < long_gpu_memory_utilization <= 1:
        raise ValueError("eval_long_gpu_memory_utilization 必须在 (0, 1] 范围内")
    if max_num_seqs <= 0:
        raise ValueError("eval_max_num_seqs 必须是正整数")
    if inference_batch_size <= 0:
        raise ValueError("eval_batch_size 必须是正整数")
    if tensor_parallel_size <= 0:
        raise ValueError("eval_tensor_parallel_size 必须是正整数")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = load_prompts(test_file, tokenizer)
    loss_max_model_len = int(
        config.get("eval_loss_max_model_len", min(int(config.get("cutoff_len", 8192)), 8192))
    )
    if loss_max_model_len <= 0:
        raise ValueError("eval_loss_max_model_len 必须是正整数")
    loss_examples, loss_selection = prepare_loss_examples(
        prompts,
        tokenizer,
        loss_max_model_len,
        test_file,
    )
    report: dict[str, Any] = {
        "model": model_path,
        "adapter": adapter_path,
        "test_file": str(test_file),
        "max_tokens": max_tokens,
        "output_dir": str(output_dir),
        "scenarios": {},
    }
    print(f">>> 本次评测结果目录：{output_dir}")

    if include_loss:
        if not loss_examples:
            raise ValueError(
                f"没有完整样本可用于 test loss；loss 上下文上限为 {loss_max_model_len} tokens"
            )
        loss_result: dict[str, Any] = {"selection": loss_selection}
        print(
            f">>> Base test loss：{len(loss_examples)}/{len(prompts)} 条完整样本，"
            f"上下文上限 {loss_max_model_len}"
        )
        base_loss_records = run_test_loss(
            model_path, loss_examples, device_map=device_map, max_memory=max_memory
        )
        base_loss_file = output_dir / "test_loss_base.jsonl"
        write_jsonl(base_loss_file, base_loss_records)
        loss_result["base"] = summarize_loss(base_loss_records)
        loss_result["files"] = {"base": str(base_loss_file)}

        print(">>> Base test loss 完成并释放显存，开始 LoRA test loss")
        lora_loss_records = run_test_loss(
            model_path, loss_examples, adapter_path=adapter_path,
            device_map=device_map, max_memory=max_memory,
        )
        lora_loss_file = output_dir / "test_loss_lora.jsonl"
        write_jsonl(lora_loss_file, lora_loss_records)
        loss_result["lora"] = summarize_loss(lora_loss_records)
        loss_result["files"]["lora"] = str(lora_loss_file)
        report["test_loss"] = loss_result

    del tokenizer
    gc.collect()

    if scenario in ("all", "8k"):
        selected, selection = select_prompts(prompts, 8192, max_tokens)
        report["scenarios"]["base_vs_lora_8k"] = {"selection": selection}
        if selected:
            print(f">>> Base 8K：{len(selected)} 条样本")
            base_records = run_inference(
                model_path, selected, 8192, max_tokens,
                gpu_memory_utilization, max_num_seqs,
                tensor_parallel_size=tensor_parallel_size,
                inference_batch_size=inference_batch_size,
            )
            base_file = output_dir / "test_base_8k.jsonl"
            write_jsonl(base_file, base_records)

            print(">>> Base 已卸载并清理 CUDA 缓存，开始 LoRA 8K")
            lora_records = run_inference(
                model_path, selected, 8192, max_tokens,
                gpu_memory_utilization, max_num_seqs,
                lora_path=adapter_path, max_lora_rank=int(config.get("lora_rank", 8)),
                tensor_parallel_size=tensor_parallel_size,
                inference_batch_size=inference_batch_size,
            )
            lora_file = output_dir / "test_lora_8k.jsonl"
            write_jsonl(lora_file, lora_records)
            report["scenarios"]["base_vs_lora_8k"].update({
                "base": summarize_records(base_records),
                "lora": summarize_records(lora_records),
                "comparison": compare_records(base_records, lora_records),
                "files": {"base": str(base_file), "lora": str(lora_file)},
            })
        else:
            report["scenarios"]["base_vs_lora_8k"]["note"] = "没有满足上下文预算的样本"

    if scenario in ("all", "long32k"):
        selected, selection = select_prompts(prompts, 32768, max_tokens, long_only=True)
        result: dict[str, Any] = {"selection": selection}
        if selected:
            print(f">>> LoRA 32K 长文本压力测试：{len(selected)} 条样本")
            records = run_inference(
                model_path, selected, 32768, max_tokens,
                long_gpu_memory_utilization, 1,
                lora_path=adapter_path, max_lora_rank=int(config.get("lora_rank", 8)),
                tensor_parallel_size=tensor_parallel_size,
                inference_batch_size=inference_batch_size,
            )
            long_file = output_dir / "test_lora_32k.jsonl"
            write_jsonl(long_file, records)
            result.update({
                "lora": summarize_records(records),
                "file": str(long_file),
            })
        else:
            result["note"] = "没有位于 (8192, max_model_len - max_tokens] 的长文本样本"
        report["scenarios"]["long_context_lora_32k"] = result

    if scenario == "quantization":
        awq_model = awq_model or DEFAULT_AWQ_MODEL
        if awq_model == DEFAULT_AWQ_MODEL and not Path(awq_model).exists():
            raise FileNotFoundError(
                f"请通过 --awq-model 指定可用的 AWQ 模型路径；默认占位路径为 {DEFAULT_AWQ_MODEL}"
            )
        selected, selection = select_prompts(prompts, 8192, max_tokens)
        result = {"selection": selection, "awq_model": awq_model}
        if selected:
            reference = run_inference(
                model_path, selected, 8192, max_tokens,
                gpu_memory_utilization, max_num_seqs,
                lora_path=adapter_path, max_lora_rank=int(config.get("lora_rank", 8)),
                tensor_parallel_size=tensor_parallel_size,
                inference_batch_size=inference_batch_size,
            )
            reference_file = output_dir / "test_lora_awq_reference_8k.jsonl"
            write_jsonl(reference_file, reference)
            quantized = run_inference(
                awq_model, selected, 8192, max_tokens,
                gpu_memory_utilization, max_num_seqs,
                quantization="awq",
                tensor_parallel_size=tensor_parallel_size,
                inference_batch_size=inference_batch_size,
            )
            awq_file = output_dir / "test_awq_8k.jsonl"
            write_jsonl(awq_file, quantized)
            result.update({
                "lora": summarize_records(reference),
                "awq": summarize_records(quantized),
                "comparison": compare_records(reference, quantized),
                "files": {"lora": str(reference_file), "awq": str(awq_file)},
            })
        report["scenarios"]["awq_quantization_8k"] = result

    _write_report(output_dir, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 vLLM 评估 Base/LoRA 和长文本 JSON 输出")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.json")),
        help="训练配置 JSON",
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "8k", "long32k", "quantization"),
        default="8k",
        help="运行全部、8K 对比（默认）、32K 长文本或 AWQ 量化对比",
    )
    parser.add_argument(
        "--awq-model",
        default=None,
        help=f"AWQ 模型路径（量化测试可用，默认占位：{DEFAULT_AWQ_MODEL}）",
    )
    parser.add_argument(
        "--skip-loss",
        action="store_true",
        help="仅运行生成式 benchmark；默认先计算 Base/LoRA 的 test loss",
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_evaluation(
        config,
        scenario=args.scenario,
        awq_model=args.awq_model,
        include_loss=not args.skip_loss,
    )


if __name__ == "__main__":
    main()
