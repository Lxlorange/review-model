"""Small, configuration-driven entry point: prepare, run, export, score."""

import argparse

from .common import load_config, load_env


def main() -> None:
    parser = argparse.ArgumentParser(description="标准审查三模型 Benchmark")
    parser.add_argument("stage", choices=("prepare", "run", "export", "score"))
    args = parser.parse_args()
    config = load_config()
    load_env()
    if args.stage == "prepare":
        from .prepare import prepare
        prepare(config)
    elif args.stage == "run":
        from .run import run
        run(config)
    elif args.stage == "export":
        from .annotations import export
        export(config)
    else:
        from .score import score
        score(config)


if __name__ == "__main__":
    main()
