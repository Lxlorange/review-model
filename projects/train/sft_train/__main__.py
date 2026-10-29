# -*- coding: utf-8 -*-
"""在仓库根目录执行：

    python -m sft_train --config sft_train/config.example.json --stage prepare
    python -m sft_train --config sft_train/config.example.json --stage select --eval 评测表.json
"""

import argparse
import json
from pathlib import Path

from .factory import launch_command, write_dataset_info, write_deepspeed, write_sft_yaml
from .freeze import inspect, manifest, problems
from .select import choose, load_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description="标准审查模型 LoRA 微调骨架")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=("prepare", "select"))
    parser.add_argument("--eval", default="")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if args.stage == "prepare":
        _prepare(config)
    else:
        _select(config, args.eval)


def _prepare(config):
    clean = ROOT / config["clean_dir"]
    run = ROOT / config["run_dir"]
    run.mkdir(parents=True, exist_ok=True)
    train = inspect(clean / "train.jsonl")
    dev = inspect(clean / "dev.jsonl")
    accept = inspect(clean / "accept.jsonl")
    found = problems(train, dev, accept)
    record = manifest(train, dev, accept, config)
    freeze_path = run / "freeze.json"
    freeze_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(freeze_path)
    if found:
        for item in found:
            print("不能开训：" + item)
        return
    info = write_dataset_info(clean)
    print(info)
    _warn_balance(train["families"])
    deepspeed = write_deepspeed(run / "ds_zero2.json")
    yaml_path = write_sft_yaml(run / "sft.yaml", config, clean, deepspeed)
    if yaml_path is None:
        print("还不能写训练配置：先填 model_name_or_path 和 template")
        return
    print(yaml_path)
    print(launch_command(yaml_path))


def _select(config, eval_path):
    if not eval_path:
        raise SystemExit("选择检查点需要 --eval 指向评测表")
    winner, rejected = choose(load_table(ROOT / eval_path))
    run = ROOT / config["run_dir"]
    run.mkdir(parents=True, exist_ok=True)
    payload = {"selected": winner, "rejected": rejected}
    path = run / "selection.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
    if winner is None:
        print("没有检查点同时满足思考关闭、协议兼容和三类分开报告")


def _warn_balance(families):
    total = sum(families.values())
    if total < 3:
        return
    for name in ("规范性审查", "语言表达", "内部一致性"):
        share = families.get(name, 0) / total
        if share < 0.2 or share > 0.5:
            print(f"三类占比偏离初期均分：{name} {share:.2%}")


if __name__ == "__main__":
    main()
