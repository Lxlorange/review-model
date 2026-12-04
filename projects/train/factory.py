# -*- coding: utf-8 -*-
"""写出 LLaMA-Factory 能直接读取的数据登记和训练配置。"""

import json
from pathlib import Path


def write_dataset_info(clean_dir):
    path = Path(clean_dir) / "dataset_info.json"
    current = {
        "standard_review_train": _entry("train.jsonl"),
        "standard_review_dev": _entry("dev.jsonl"),
        "standard_review_test": _entry("test.jsonl"),
    }
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_deepspeed(dest):
    target = Path(dest)
    config = {
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "zero_allow_untested_optimizer": True,
        "bf16": {"enabled": "auto"},
        "zero_optimization": {
            "stage": 3,
            "allgather_partitions": True,
            "allgather_bucket_size": 5e8,
            "overlap_comm": False,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "contiguous_gradients": True,
            "round_robin_gradients": True,
        },
    }
    target.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return target


def write_sft_yaml(path, config, clean_dir, deepspeed_path, root):
    """Write paths independent of the shell's current directory."""
    payload = {
        "model_name_or_path": config["model_name_or_path"],
        "trust_remote_code": True,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "lora_rank": config["lora_rank"],
        "lora_alpha": config["lora_alpha"],
        "lora_dropout": config["lora_dropout"],
        "lora_target": config["lora_target"],
        "dataset_dir": _posix(clean_dir),
        "dataset": "standard_review_train",
        "eval_dataset": "standard_review_dev",
        "template": config["template"],
        "enable_thinking": False,
        "train_on_prompt": False,
        "cutoff_len": config["cutoff_len"],
        "learning_rate": config["learning_rate"],
        "num_train_epochs": config["epochs"],
        "lr_scheduler_type": "cosine",
        "warmup_ratio": config["warmup_ratio"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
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
        "save_steps": config["save_steps"],
        "eval_strategy": "steps",
        "eval_steps": config["eval_steps"],
        "save_total_limit": config["save_total_limit"],
        "load_best_model_at_end": config["load_best_model_at_end"],
        "metric_for_best_model": config["metric_for_best_model"],
        "greater_is_better": config["greater_is_better"],
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch_fused",
        "seed": config["seed"],
        "ddp_timeout": 180000000,
        "output_dir": _posix(Path(root) / config["output_dir"]),
        "report_to": "none",
        "plot_loss": True,
        "resume_from_checkpoint": config.get("resume_from_checkpoint"),
    }
    text = "\n".join(f"{key}: {_yaml_value(value)}" for key, value in payload.items() if value is not None) + "\n"
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(text, encoding="utf-8")
    return file_path

def write_predict_yaml(path, config, clean_dir, root):
    """生成用于 test 推理的 YAML 配置（基于 llamafactory-cli）"""
    payload = {
        "model_name_or_path": config["model_name_or_path"],
        "adapter_name_or_path": config.get("adapter_name_or_path"),
        "trust_remote_code": True,
        "stage": "sft",
        "do_predict": True,
        "finetuning_type": "lora",
        "dataset_dir": _posix(clean_dir),
        "dataset": "standard_review_test",
        "template": config["template"],
        "enable_thinking": False,
        "cutoff_len": 16384, 
        "per_device_eval_batch_size": 4,
        "predict_with_generate": True,
        "output_dir": _posix(Path(root) / config["predict_output_dir"]),
    }
    text = "\n".join(f"{key}: {_yaml_value(value)}" for key, value in payload.items() if value is not None) + "\n"
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(text, encoding="utf-8")
    return file_path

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
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _posix(path):
    return str(path).replace("\\", "/")

