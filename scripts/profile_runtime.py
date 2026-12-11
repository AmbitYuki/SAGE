#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.agents.factory import make_agent
from sage.config_io import load_config
from sage.env.scenarios import SceneGenerator
from sage.eval.runner import run_episode
from sage.models.system import SAGEModels
from sage.theory.complexity import measure


def main() -> None:
    ap = argparse.ArgumentParser(description="Parameter counts, FLOPs and per-module latency")
    ap.add_argument("--preset", choices=["full", "tiny"], default="tiny")
    ap.add_argument("--run", default=None)
    ap.add_argument("--scenario", default="S2")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--uav", type=int, default=6)
    args = ap.parse_args()
    models = SAGEModels.load(str(Path(args.run) / "models.pt")) if args.run else None
    cfg = models.cfg if models else load_config(None, args.preset)
    print(measure(cfg, args.uav).format())
    models = models or SAGEModels(cfg)
    agent = make_agent("sage", cfg, models)
    res = run_episode(cfg, agent, SceneGenerator(cfg).generate(args.scenario, 0, args.uav), 0, max_steps=args.steps)
    lat = np.array(res.latency_ms)
    print(f"step latency: mean {lat.mean():.1f} ms, p95 {np.percentile(lat, 95):.1f} ms, p99 {np.percentile(lat, 99):.1f} ms")
    for k, v in res.module_ms.items():
        print(f"  {k:>8s}: {v:.2f} ms per call")


if __name__ == "__main__":
    main()
