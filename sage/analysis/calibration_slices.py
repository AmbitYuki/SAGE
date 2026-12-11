from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from ..training.aggregate import ScoreTable


def static_quantiles(cal: ScoreTable, eps: float, ks: Sequence[int]) -> Dict[int, float]:
    """Split-conformal quantile of the pooled calibration scores at every lookahead."""
    out = {}
    for k in ks:
        s = cal.score[cal.k == k]
        out[k] = float(np.quantile(s, 1.0 - eps)) if len(s) else float("nan")
    return out


def coverage_by_slice(test: ScoreTable, q: Dict[int, float], k: int) -> Dict[str, float]:
    """Coverage of a fixed quantile at lookahead ``k`` on slices: motion type, semantic group, seen/held-out."""
    m = test.k == k
    if not m.any():
        return {}
    hit = test.score[m] <= q[k]
    kind, grp, ho = test.kind[m], test.group[m], test.held_out[m]
    out = {"all": 100 * float(hit.mean())}
    for v in np.unique(kind):
        out[f"motion:{v}"] = 100 * float(hit[kind == v].mean())
    for g in np.unique(grp):
        out[f"group:{int(g)}"] = 100 * float(hit[grp == g].mean())
    for flag, name in ((False, "seen"), (True, "held-out")):
        if (ho == flag).any():
            out[f"class:{name}"] = 100 * float(hit[ho == flag].mean())
    return out


def reliability_levels(cal: ScoreTable, test: ScoreTable, k: int, levels: Sequence[float]) -> np.ndarray:
    """Empirical coverage at several nominal levels using quantiles of the calibration scores."""
    c, t = cal.score[cal.k == k], test.score[test.k == k]
    return np.array([float(np.mean(t <= np.quantile(c, lv))) for lv in levels])


def worst_slice_gap(slices: Dict[str, float], nominal: float) -> float:
    """Largest under-coverage (nominal minus slice coverage) over all slices, in points."""
    vals = [nominal - v for k, v in slices.items() if k != "all"]
    return max(vals) if vals else 0.0
