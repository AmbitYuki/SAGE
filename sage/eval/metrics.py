from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .runner import EpisodeResult


def _ms(x: Sequence[float]) -> str:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return "n/a"
    return f"{x.mean():.2f}±{x.std():.2f}"


def summarize(results: Sequence[EpisodeResult], num_groups: int = 1) -> Dict[str, float]:
    n = len(results)
    succ = np.array([r.stats.success for r in results], dtype=float)
    coll = np.array([r.stats.collision for r in results], dtype=float)
    dead = 1.0 - succ - coll
    out: Dict[str, float] = dict(
        episodes=n,
        success=100 * succ.mean(),
        collision=100 * coll.mean(),
        deadlock=100 * dead.mean(),
        t_goal=float(np.nanmean([r.stats.t_goal for r in results])) if succ.any() else float("nan"),
        clearance=float(np.mean([r.stats.min_clearance for r in results if np.isfinite(r.stats.min_clearance)] or [float("nan")])),
        lambda2=float(np.mean([r.mean_lambda2 for r in results])),
        lambda2_low=100 * float(np.mean([r.stats.lambda2_low / max(r.stats.steps, 1) for r in results])),
    )
    lat = np.concatenate([r.latency_ms for r in results]) if results else np.zeros(1)
    out["latency_mean_ms"] = float(lat.mean())
    out["latency_p95_ms"] = float(np.percentile(lat, 95))
    out["viol_50ms_pct"] = 100 * float((lat > 50.0).mean())
    gate = [r for r in results if r.gate_feasible is not None]
    if gate:
        att = np.array([r.stats.gate_attempted for r in gate])
        feas = np.array([bool(r.gate_feasible) for r in gate])
        out["gate_acc"] = 100 * float(((att == feas)).mean())
        out["gate_false_pass"] = 100 * float((att & ~feas).sum() / max((~feas).sum(), 1))
        out["gate_false_block"] = 100 * float((~att & feas).sum() / max(feas.sum(), 1))
    tiers = np.sum([r.tier_counts for r in results], axis=0)
    out["tier_relaxed_pct"] = 100 * float(tiers[1:].sum() / max(tiers.sum(), 1))
    ev: Dict[str, int] = {}
    for r in results:
        for k, v in r.plan_events.items():
            ev[k] = ev.get(k, 0) + v
    tot = max(sum(ev.values()), 1)
    for k, v in ev.items():
        out[f"trigger_{k}_pct"] = 100 * v / tot
    covs: Dict[int, List[float]] = {}
    for r in results:
        for k, v in r.coverage.items():
            covs.setdefault(k, []).append(v)
    for k in (5, 15, 30):
        if k in covs:
            out[f"coverage_k{k}"] = 100 * float(np.mean(covs[k]))
    out["strategy_switches"] = float(np.mean([r.switches for r in results]))
    return out


def format_summary(name: str, summary: Dict[str, float]) -> str:
    keys = ["episodes", "success", "collision", "deadlock", "t_goal", "clearance", "lambda2", "latency_mean_ms", "latency_p95_ms"]
    parts = [f"{k}={summary[k]:.2f}" for k in keys if k in summary and np.isfinite(summary[k])]
    extra = [f"{k}={v:.1f}" for k, v in summary.items() if k.startswith(("gate_", "coverage_"))]
    return f"[{name}] " + " ".join(parts + extra)
