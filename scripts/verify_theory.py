#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.config import SAGEConfig
from sage.theory.conformal_bound import adversarial_scores, check_lemma, simulate_delayed_aci
from sage.theory.safety import adversarial_closed_loop


def main() -> None:
    ap = argparse.ArgumentParser(description="Numerical verification of the delayed-ACI lemma and the conditional safety proposition")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--length", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    print("delayed ACI lemma")
    ok = True
    for kind in ("stationary", "shift", "alternating", "burst"):
        sc = adversarial_scores(kind, args.length, 6.0, rng)
        for gamma, delay in ((0.005, 30), (0.02, 10), (0.05, 60)):
            r = check_lemma(simulate_delayed_aci(sc, 0.02, gamma, delay, 500, 6.0), 0.02, gamma, delay)
            ok &= bool(r["alpha_range_ok"]) and bool(r["bound_ok"])
            print(f"  {kind:12s} gamma={gamma:<6} d={delay:<3} alpha in range: {bool(r['alpha_range_ok'])}  deviation {r['deviation']:.4f} <= bound {r['bound']:.3f}: {bool(r['bound_ok'])}")
    print("conditional safety under adversarial nominal commands")
    rep = adversarial_closed_loop(SAGEConfig(), args.trials, args.steps, args.seed)
    print(f"  trials={rep.trials} steps={rep.steps} obstacle violations={rep.obstacle_violations} pair violations={rep.pair_violations}")
    print(f"  min obstacle margin={rep.min_obstacle_margin:.3f} m, min pair margin={rep.min_pair_margin:.3f} m, tiers={rep.tier_counts}")
    sys.exit(0 if ok and rep.safe else 1)


if __name__ == "__main__":
    main()
