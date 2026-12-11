#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.agents.factory import load_calibration
from sage.config import SAGEConfig
from sage.eval.benchmark import run_benchmark
from sage.models.system import SAGEModels


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop evaluation of SAGE and baselines")
    ap.add_argument("--run", required=True, help="directory produced by run_pipeline.py")
    ap.add_argument("--methods", nargs="+", default=["sage", "diff_gauss", "teacher"])
    ap.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3", "S4"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--uav", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    models = SAGEModels.load(str(run / "models.pt"), args.device)
    cfg = models.cfg
    cal = load_calibration(str(run / "calibration.pkl")) if (run / "calibration.pkl").exists() else None
    run_benchmark(cfg, args.methods, args.scenarios, list(range(args.seed0, args.seed0 + args.seeds)), models, cal, args.device, args.uav, args.out or str(run / "eval.json"))


if __name__ == "__main__":
    main()
