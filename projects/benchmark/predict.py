"""Generate one Base/LoRA answer and GT token loss for every test sample.

Run from the repository root: python -m projects.benchmark.predict
GPU visibility is set before importing torch or vLLM.
"""

from __future__ import annotations

import gc
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from projects.benchmark.common import (
    append_jsonl, fingerprint, load_inputs, prediction_run_dir, read_jsonl, write_json,
)


def evaluation_settings() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "train" / "config.json"
    train = json.loads(path.read_text(encoding="utf-8"))
    config = {
        "test_files": train["eval_test_files"],
        "model_name_or_path": train["model_name_or_path"],
        "adapter_name_or_path": train["adapter_name_or_path"],
        "gpu_ids": train["eval_gpu_ids"],
        "max_model_len": train["eval_max_model_len"],
        "max_output_tokens": train["eval_max_output_tokens"],
        "gpu_memory_utilization": train["eval_gpu_memory_utilization"],
        "output_root": train["predict_output_dir"],
        "resume_run_dir": train.get("eval_resume_run_dir"),
    }
    return config


def token_ids(tokenizer: Any, messages: list[dict[str, str]], *, generation: bool) -> list[int]:
    value = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=generation,
        enable_thinking=False,
    )
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def prepare(rows: list[dict[str, Any]], tokenizer: Any) -> None:
    for row in rows:
        user = {"role": "user", "content": row["prompt"]}
        row["prompt_ids"] = token_ids(tokenizer, [user], generation=True)
        row["full_ids"] = token_ids(
            tokenizer, [user, {"role": "assistant", "content": row["gt"]}],
            generation=False,
        )
        if row["full_ids"][:len(row["prompt_ids"])] != row["prompt_ids"]:
            raise ValueError(f"{row['sample_id']}: chat template 的 prompt prefix 不一致")


def stage(path: Path, rows: list[dict[str, Any]], compute: Any) -> list[dict[str, Any]]:
    existing = read_jsonl(path)
    if len(existing) > len(rows):
        raise ValueError(f"{path}: 已有行数超过 test 行数")
    for index, old in enumerate(existing):
        if old.get("sample_id") != rows[index]["sample_id"]:
            raise ValueError(f"{path}: 第 {index + 1} 行 sample_id 不匹配")
    for row in rows[len(existing):]:
        result = compute(row)
        append_jsonl(path, {"sample_id": row["sample_id"], **result})
        existing.append({"sample_id": row["sample_id"], **result})
    return existing


def loss_stage(
    model: Any, rows: list[dict[str, Any]], path: Path, max_len: int,
) -> list[dict[str, Any]]:
    import torch

    device = model.get_input_embeddings().weight.device
    model.eval()

    def compute(row: dict[str, Any]) -> dict[str, Any]:
        full = row["full_ids"]
        prompt_len = len(row["prompt_ids"])
        target_tokens = len(full) - prompt_len
        if not target_tokens or len(full) > max_len:
            return {"loss": None, "target_tokens": target_tokens,
                    "loss_status": "over_context" if len(full) > max_len else "no_target"}
        ids = torch.tensor([full], dtype=torch.long, device=device)
        labels = ids.clone()
        labels[:, :prompt_len] = -100
        oom = False
        try:
            with torch.inference_mode():
                output = model(input_ids=ids, labels=labels, use_cache=False)
            value = float(output.loss.float().item())
            if not math.isfinite(value):
                return {"loss": None, "target_tokens": target_tokens,
                        "loss_status": "non_finite"}
            return {"loss": value, "target_tokens": target_tokens,
                    "negative_log_likelihood": value * target_tokens,
                    "loss_status": "ok"}
        except torch.cuda.OutOfMemoryError:
            oom = True
            return {"loss": None, "target_tokens": target_tokens,
                    "loss_status": "oom"}
        finally:
            del ids, labels
            if oom:
                torch.cuda.empty_cache()

    return stage(path, rows, compute)


def generation_stage(
    engine: Any, rows: list[dict[str, Any]], path: Path,
    max_len: int, max_output: int, published_path: Path, run_id: str,
    lora_request: Any = None,
) -> list[dict[str, Any]]:
    from vllm import SamplingParams

    def compute(row: dict[str, Any]) -> dict[str, Any]:
        prompt_len = len(row["prompt_ids"])
        available = max_len - prompt_len
        if available <= 0:
            return {"prediction": None, "prediction_json": None,
                    "generation_status": "over_context", "prompt_tokens": prompt_len,
                    "completion_tokens": 0, "finish_reason": None}
        params = SamplingParams(temperature=0, top_p=1, max_tokens=min(max_output, available))
        try:
            kwargs = {"lora_request": lora_request} if lora_request is not None else {}
            output = engine.generate(
                [{"prompt_token_ids": row["prompt_ids"]}], params, **kwargs,
            )[0].outputs[0]
            prediction = output.text
            try:
                parsed = json.loads(prediction)
                if not isinstance(parsed, dict):
                    parsed = None
            except json.JSONDecodeError:
                parsed = None
            return {"prediction": prediction, "prediction_json": parsed,
                    "generation_status": "ok", "prompt_tokens": prompt_len,
                    "completion_tokens": len(output.token_ids),
                    "finish_reason": output.finish_reason}
        except Exception as exc:
            if "out of memory" not in str(exc).lower():
                raise
            import torch

            torch.cuda.empty_cache()
            return {"prediction": None, "prediction_json": None,
                    "generation_status": "oom", "prompt_tokens": prompt_len,
                    "completion_tokens": 0, "finish_reason": None}

    existing = read_jsonl(path)
    published = read_jsonl(published_path)
    if len(existing) > len(rows) or len(published) > len(existing):
        raise ValueError(f"{path}: 生成进度与已发布预测行数不一致")
    for index, item in enumerate(existing):
        if item.get("sample_id") != rows[index]["sample_id"]:
            raise ValueError(f"{path}: 第 {index + 1} 行 sample_id 不匹配")
    for index, item in enumerate(published):
        if item.get("sample_id") != rows[index]["sample_id"] or item.get("run_id") != run_id:
            raise ValueError(f"{published_path}: 第 {index + 1} 行与本次运行不匹配")
    for index, row in enumerate(rows):
        if index < len(existing):
            result = existing[index]
        else:
            result = {"sample_id": row["sample_id"], **compute(row)}
            append_jsonl(path, result)
            existing.append(result)
        if index >= len(published):
            provisional = {
                "run_id": run_id, "sample_id": row["sample_id"],
                "source_file": row["source_file"], "source_line": row["source_line"],
                "meta": row["meta"],
                "loss": None, "loss_status": "pending",
                **{key: value for key, value in result.items() if key != "sample_id"},
            }
            append_jsonl(published_path, provisional)
            published.append(provisional)
        if (index + 1) % 100 == 0:
            print(f"{published_path.name}: {index + 1}/{len(rows)}", flush=True)
    return existing


def merge(
    rows: list[dict[str, Any]], losses: list[dict[str, Any]],
    generations: list[dict[str, Any]], path: Path, run_id: str,
) -> None:
    if len(rows) != len(losses) or len(rows) != len(generations):
        raise ValueError("评估阶段没有覆盖全部 test 样本")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row, loss, generated in zip(rows, losses, generations, strict=True):
            if row["sample_id"] != loss["sample_id"] or row["sample_id"] != generated["sample_id"]:
                raise ValueError("loss 和生成输出的 sample_id 未对齐")
            result = {"run_id": run_id, "sample_id": row["sample_id"],
                      "source_file": row["source_file"],
                      "source_line": row["source_line"], "meta": row["meta"],
                      **{k: v for k, v in loss.items() if k != "sample_id"},
                      **{k: v for k, v in generated.items() if k != "sample_id"}}
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    temporary.replace(path)


def assert_lora_loaded(model: Any) -> None:
    values = [
        parameter.detach().float().abs().max().item()
        for name, parameter in model.named_parameters() if "lora_B" in name
    ]
    if not values or max(values) == 0:
        raise RuntimeError("LoRA B 全为 0：adapter 未真正加载，请检查基座类与 adapter key 是否匹配")


def assert_losses_differ(
    base_loss: list[dict[str, Any]], lora_loss: list[dict[str, Any]],
) -> None:
    pairs = [
        (base.get("loss"), lora.get("loss"))
        for base, lora in zip(base_loss, lora_loss)
        if base.get("loss") is not None and lora.get("loss") is not None
    ]
    if pairs and all(base == lora for base, lora in pairs):
        raise RuntimeError("LoRA loss 与 Base 完全相同：adapter 未生效，请检查加载类与 adapter 是否匹配")


def main() -> None:
    config = evaluation_settings()
    gpu_ids = config.get("gpu_ids")
    if not isinstance(gpu_ids, list) or not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("projects/train/config.json 的 eval_gpu_ids 必须是不重复的 GPU 编号列表，例如 [0]")
    if any(not isinstance(value, int) or value < 0 or value > 7 for value in gpu_ids):
        raise ValueError("eval_gpu_ids 只接受服务器 GPU 编号 0 到 7")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    if torch.cuda.device_count() != len(gpu_ids):
        raise RuntimeError("指定的 GPU 不可见；请检查 eval_gpu_ids 和 CUDA_VISIBLE_DEVICES")
    adapter = Path(config["adapter_name_or_path"])
    if not adapter.is_dir():
        raise FileNotFoundError(f"LoRA checkpoint 不存在: {adapter}")
    test_files = config["test_files"]
    run_id = fingerprint(config)
    output_dir = prediction_run_dir(config)
    print(f"本次输出目录: {output_dir}", flush=True)
    manifest = output_dir / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old.get("run_id") != run_id:
            raise ValueError("续跑目录的 test/模型/adapter 与当前配置不一致")
    else:
        if any(output_dir.glob("*.jsonl")):
            raise ValueError("续跑目录已有未标记的 JSONL；请检查 eval_resume_run_dir")
    write_json(manifest, {"run_id": run_id, "status": "running", "config": config})

    rows, test_file_records = load_inputs(test_files)
    print(f"输入：{'、'.join(Path(p).name for p in test_files)}，共 {len(rows)} 条", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"], trust_remote_code=True)
    prepare(rows, tokenizer)
    max_len = int(config["max_model_len"])
    max_output = int(config["max_output_tokens"])
    long_gt = sum(
        len(row["full_ids"]) - len(row["prompt_ids"]) > max_output
        for row in rows
    )
    if long_gt:
        print(
            f"提示：{long_gt} 条 GT 答案超过 eval_max_output_tokens={max_output}；"
            "可在 projects/train/config.json 调大该值。", flush=True,
        )
    engine = LLM(
        model=config["model_name_or_path"], trust_remote_code=True,
        max_model_len=max_len, gpu_memory_utilization=float(config["gpu_memory_utilization"]),
        max_num_seqs=1, tensor_parallel_size=len(gpu_ids),
        enable_lora=True, max_lora_rank=8, enforce_eager=True,
    )
    print(f"Base generation: {len(rows)} samples", flush=True)
    base_generated = generation_stage(
        engine, rows, output_dir / "generation_base.jsonl", max_len,
        max_output, output_dir / "test_base.jsonl", run_id,
    )
    print("LoRA generation", flush=True)
    lora_generated = generation_stage(
        engine, rows, output_dir / "generation_lora.jsonl", max_len,
        max_output, output_dir / "test_lora.jsonl", run_id,
        LoRARequest("review-lora", 1, str(adapter)),
    )
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForImageTextToText.from_pretrained(
        config["model_name_or_path"], trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True,
    )
    print("Base GT loss", flush=True)
    base_loss = loss_stage(model, rows, output_dir / "loss_base.jsonl", max_len)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    assert_lora_loaded(model)
    print("LoRA GT loss", flush=True)
    lora_loss = loss_stage(model, rows, output_dir / "loss_lora.jsonl", max_len)
    assert_losses_differ(base_loss, lora_loss)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    merge(rows, base_loss, base_generated, output_dir / "test_base.jsonl", run_id)
    merge(rows, lora_loss, lora_generated, output_dir / "test_lora.jsonl", run_id)
    manifest_record = {"run_id": run_id, "status": "complete", "config": config,
                       "inputs": test_file_records}
    write_json(manifest, manifest_record)
    print(f"完成: {output_dir / 'test_base.jsonl'}; {output_dir / 'test_lora.jsonl'}")


if __name__ == "__main__":
    main()
