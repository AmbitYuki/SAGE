#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.config_io import dump_yaml, load_config
from sage.training.pipeline import Pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable training pipeline for SAGE")
    ap.add_argument("--preset", choices=["full", "tiny"], default="full")
    ap.add_argument("--config", default=None, help="JSON or YAML file overriding the preset")
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.FIELD=VALUE", help="dotted config overrides")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1, help="processes used for teacher data collection")
    ap.add_argument("--tensorboard", action="store_true")
    ap.add_argument("--steps", nargs="+", default=["collect", "stage1", "stage2", "calibrate", "stage3"],
                    choices=["collect", "stage1", "stage2", "calibrate", "stage3"])
    ap.add_argument("--scenes", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.preset, args.set)
    pipe = Pipeline(cfg, args.out, args.device, args.workers, args.tensorboard)
    dump_yaml(cfg, str(Path(args.out) / "config.yaml"))
    for step in args.steps:
        print(f"== {step}", flush=True)
        if step == "collect":
            pipe.collect(args.scenes)
        elif step == "stage1":
            pipe.stage1(args.iters)
        elif step == "stage2":
            pipe.stage2(args.iters)
        elif step == "calibrate":
            pipe.calibrate(args.scenes)
        elif step == "stage3":
            pipe.stage3(args.rounds, args.scenes, args.iters)


if __name__ == "__main__":
    main()
