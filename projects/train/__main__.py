"""Prepare, run and select a Qwen LoRA training run.

Run from the repository root: python -m projects.train prepare
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

# 确保导入了 write_predict_yaml
from .factory import write_dataset_info, write_deepspeed, write_sft_yaml, write_predict_yaml
from .freeze import check_splits, inspect, manifest, verify_manifest
from .select import choose, load_table


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_name("config.json")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def validate_config(config, require_model=False):
    for key in ("clean_dir", "run_dir", "output_dir", "template", "lora_target"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"训练配置缺少 {key}")
    if require_model and not config.get("model_name_or_path", "").strip():
        raise ValueError("训练前请在 projects/train/config.json 填写 model_name_or_path，并重新运行 prepare")
    for key in ("cutoff_len", "lora_rank", "lora_alpha", "gradient_accumulation_steps", "save_steps", "eval_steps", "save_total_limit", "seed"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"训练配置 {key} 必须是正整数")
    for key in ("epochs", "learning_rate"):
        if type(config.get(key)) not in (int, float) or config[key] <= 0:
            raise ValueError(f"训练配置 {key} 必须大于 0")
    for key in ("warmup_ratio", "lora_dropout"):
        if type(config.get(key)) not in (int, float) or not 0 <= config[key] < 1:
            raise ValueError(f"训练配置 {key} 必须在 [0, 1) 内")
    for key in ("load_best_model_at_end", "greater_is_better"):
        if type(config.get(key)) is not bool:
            raise ValueError(f"训练配置 {key} 必须是布尔值")
    if config.get("metric_for_best_model") != "eval_loss":
        raise ValueError("当前训练流水线只支持按 eval_loss 选择最佳模型")
    if config["save_steps"] % config["eval_steps"] != 0 and config["load_best_model_at_end"]:
        raise ValueError("选择最佳模型时，save_steps 必须是 eval_steps 的整数倍")
    if "adapter_name_or_path" in config and not isinstance(config["adapter_name_or_path"], str):
        raise ValueError("adapter_name_or_path 必须是字符串")
    if "predict_output_dir" in config and not isinstance(config["predict_output_dir"], str):
        raise ValueError("predict_output_dir 必须是字符串")
    files = config.get("eval_test_files")
    if not isinstance(files, list) or not files or any(not isinstance(item, str) or not item.strip() for item in files):
        raise ValueError("eval_test_files 必须是非空字符串列表")
    for key in ("train_gpu_ids", "eval_gpu_ids"):
        values = config.get(key)
        if not isinstance(values, list) or not values or any(type(item) is not int or item < 0 for item in values):
            raise ValueError(f"训练配置 {key} 必须是非负整数列表")


def prepare(config):
    validate_config(config)
    clean = resolve(config["clean_dir"])
    run = resolve(config["run_dir"])
    scans = {split: inspect(clean / f"{split}.jsonl", split) for split in ("train", "dev", "test")}
    check_splits(scans)
    run.mkdir(parents=True, exist_ok=True)
    info = write_dataset_info(clean)
    deepspeed = write_deepspeed(run / "ds_zero2.json")
    files = {split: clean / f"{split}.jsonl" for split in scans}
    files.update({"dataset_info": info, "deepspeed": deepspeed})
    yaml_path = run / "sft.yaml"
    if config.get("model_name_or_path", "").strip():
        write_sft_yaml(yaml_path, config, clean, deepspeed, ROOT)
        files["sft_yaml"] = yaml_path
    else:
        yaml_path.unlink(missing_ok=True)
    frozen = run / "freeze.json"
    frozen.write_text(json.dumps(manifest(scans, config, files), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"数据：train={scans['train'].summary['rows']} dev={scans['dev'].summary['rows']} test={scans['test'].summary['rows']}")
    print(f"冻结记录：{frozen}")
    if "sft_yaml" in files:
        print(f"训练配置：{yaml_path}")
        print("下一步：python -m projects.train train")
    else:
        print("数据检查通过。填写 model_name_or_path 后重新运行 prepare，生成训练 YAML。")


def train(config):
    validate_config(config, require_model=True)
    run = resolve(config["run_dir"])
    verify_manifest(run / "freeze.json", config)
    env = os.environ.copy()
    env["FORCE_TORCHRUN"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in config["train_gpu_ids"])
    subprocess.run(["llamafactory-cli", "train", str(run / "sft.yaml")], check=True, env=env, cwd=ROOT)


def select(config, eval_path):
    validate_config(config)
    run = resolve(config["run_dir"])
    verify_manifest(run / "freeze.json", config)
    path = resolve(eval_path) if eval_path else run / "eval.json"
    winner, rejected = choose(load_table(path))
    result = {"selected": winner, "rejected": rejected, "eval_file": str(path)}
    dest = run / "selection.json"
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if winner is None:
        raise SystemExit(f"没有满足交付条件的检查点；原因见 {dest}")
    print(f"选择结果：{dest}")
    print(f"交付检查点：{winner['checkpoint']}")


def predict(config):
    validate_config(config)
    clean = resolve(config["clean_dir"])
    run = resolve(config["run_dir"])
    
    yaml_path = run / "predict.yaml"
    write_predict_yaml(yaml_path, config, clean, ROOT)
    print(f"推理配置已生成：{yaml_path}")
    
    env = os.environ.copy()
    env["FORCE_TORCHRUN"] = "1"
    subprocess.run(["llamafactory-cli", "train", str(yaml_path)], check=True, env=env, cwd=ROOT)


def test_vllm(config):
    """Compatibility entry point for the shared benchmark configuration."""
    from projects.benchmark.predict import main as evaluate_main

    evaluate_main()


def main():
    parser = argparse.ArgumentParser(description="Qwen3.8-27B LoRA 训练")
    parser.add_argument("stage", choices=("prepare", "train", "select", "predict", "test"))
    parser.add_argument("--config", default=str(CONFIG_PATH), help="默认 projects/train/config.json")
    parser.add_argument("--eval", help="select 的评测表，默认 run_dir/eval.json")
    args = parser.parse_args()
    config = json.loads(resolve(args.config).read_text(encoding="utf-8"))
    
    if args.stage == "prepare":
        prepare(config)
    elif args.stage == "train":
        train(config)
    elif args.stage == "predict":
        predict(config)
    elif args.stage == "test":
        test_vllm(config)
    else:
        select(config, args.eval)


if __name__ == "__main__":
    main()
