from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def summarize_plan_log(log: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate candidate-level statistics recorded by ``SAGEAgent`` at planning events."""
    if not log:
        return {}
    arr = lambda k: np.array([r[k] for r in log], dtype=float)
    strat = arr("strategy").astype(int)
    used = strat[strat >= 0]
    out = dict(
        events=len(log),
        feasible_share=float(arr("feasible_share").mean()),
        hold_share=float(arr("hold").mean()),
        mean_projection_shift=float(np.nanmean(arr("mean_shift"))) if np.isfinite(arr("mean_shift")).any() else float("nan"),
        mean_cvar_spread=float(arr("cvar_spread").mean()),
        plan_time_ms=1000 * float(arr("time").mean()),
    )
    if len(used):
        p = np.bincount(used) / len(used)
        out["strategy_perplexity"] = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
        out["strategy_switch_rate"] = float((np.diff(used) != 0).mean()) if len(used) > 1 else 0.0
    return out
