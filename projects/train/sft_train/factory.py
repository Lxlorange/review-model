# -*- coding: utf-8 -*-
"""写出 LLaMA-Factory 能直接读取的数据登记和训练配置。"""

import json
from pathlib import Path


ATTENTION_TARGETS = "q_proj,k_proj,v_proj,o_proj"
# Qwen3.6-35B-A3B 的 token mixer 不是普通注意力，上轮同基模训练必须带上这些层。
A3B_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj"
)


def write_dataset_info(clean_dir):
    path = Path(clean_dir) / "dataset_info.json"
    current = {}
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
    current["standard_review_train"] = _entry("train.jsonl")
    current["standard_review_dev"] = _entry("dev.jsonl")
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_deepspeed(dest):
    source = Path(__file__).resolve().parent / "ds_zero2.json"
    target = Path(dest)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def write_sft_yaml(path, config, clean_dir, deepspeed_path):
    """参数取自方案第 4 节。模型路径和对话模板留空时不写这个文件。"""
    model = (config.get("model_name_or_path") or "").strip()
    template = (config.get("template") or "").strip()
    if not model or not template:
        return None
    a3b = _is_a3b(model)
    payload = {
        "model_name_or_path": model,
        "trust_remote_code": True,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "lora_rank": int(config.get("lora_rank") or 32),
        "lora_alpha": int(config.get("lora_alpha") or 64),
        "lora_dropout": float(config.get("lora_dropout") or 0.05),
        "lora_target": _lora_target(config, a3b),
        "dataset_dir": _posix(clean_dir),
        "dataset": "standard_review_train",
        "eval_dataset": "standard_review_dev",
        "template": template,
        "enable_thinking": False,
        "train_on_prompt": False,
        "cutoff_len": int(config.get("cutoff_len") or 8192),
        "learning_rate": float(config.get("learning_rate") or 2e-5),
        "num_train_epochs": float(config.get("epochs") or 2),
        "lr_scheduler_type": "cosine",
        "warmup_ratio": float(config.get("warmup_ratio") or 0.03),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(config.get("gradient_accumulation_steps") or 8),
        "bf16": True,
        "tf32": True,
        "flash_attn": "fa2",
        "disable_gradient_checkpointing": False,
        "deepspeed": _posix(deepspeed_path),
        "packing": False,
        "overwrite_cache": False,
        "overwrite_output_dir": False,
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": int(config.get("save_steps") or 100),
        "eval_strategy": "steps",
        "eval_steps": int(config.get("eval_steps") or 100),
        "save_total_limit": 3,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch_fused",
        "seed": int(config.get("seed") or 20261010),
        "ddp_timeout": 180000000,
        "output_dir": _posix(config.get("output_dir") or "data/sft/train/checkpoints"),
        "report_to": "none",
        "plot_loss": True,
    }
    if a3b:
        payload = {
            "model_name_or_path": payload["model_name_or_path"],
            "trust_remote_code": True,
            "freeze_vision_tower": True,
            "freeze_multi_modal_projector": True,
            "freeze_language_model": False,
            **{key: value for key, value in payload.items() if key not in {"model_name_or_path", "trust_remote_code"}},
        }
    header = (
        "# 方案第4节：r32 / alpha64，2 epoch，学习率 2e-5，长度 8192，关闭思考。\n"
        "# 同机 4×A800 训练 Qwen3.6-35B-A3B 时，8192 会显存不足，上轮降到 3072。若 OOM，先改 cutoff_len。\n"
    )
    text = header + "\n".join(f"{key}: {_yaml_value(value)}" for key, value in payload.items()) + "\n"
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(text, encoding="utf-8")
    return file_path


def launch_command(yaml_path):
    return f"FORCE_TORCHRUN=1 llamafactory-cli train {_posix(yaml_path)}"


def _is_a3b(model):
    name = model.lower()
    return "a3b" in name or "35b-a3b" in name


def _lora_target(config, a3b):
    if a3b:
        return config.get("lora_target_a3b") or A3B_TARGETS
    return config.get("lora_target") or ATTENTION_TARGETS


def _entry(file_name):
    return {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }


def _yaml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".10g")
    return str(value)


def _posix(path):
    return str(path).replace("\\", "/")
