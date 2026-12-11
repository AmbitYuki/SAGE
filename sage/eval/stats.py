from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sps


def wilson_interval(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = sps.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def clopper_pearson(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    """Exact binomial interval."""
    if n == 0:
        return float("nan"), float("nan")
    a = 1 - level
    lo = 0.0 if k == 0 else float(sps.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(sps.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def bootstrap_ci(x: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean, level: float = 0.95, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], level: float = 0.95, n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Paired bootstrap of the mean difference a - b over matched episodes, with a two-sided bootstrap p-value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    centred = means - means.mean()
    p = float((np.abs(centred) >= abs(d.mean())).mean())
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=max(p, 1.0 / n_boot))


def holm_bonferroni(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact McNemar test for paired binary outcomes (two-sided)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * sps.binom.cdf(min(n01, n10), n, 0.5)))


def rate_with_ci(flags: Sequence[bool], level: float = 0.95) -> Dict[str, float]:
    f = np.asarray(flags, dtype=bool)
    lo, hi = clopper_pearson(int(f.sum()), len(f), level)
    return dict(rate=100 * float(f.mean()) if len(f) else float("nan"), lo=100 * lo, hi=100 * hi, n=len(f))


def cohens_h(p1: float, p2: float) -> float:
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))
