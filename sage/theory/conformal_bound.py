from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from ..calibration.conformal import SortedWindow


def aci_alpha_range(gamma: float, eps: float, delay: int) -> tuple[float, float]:
    """Open interval containing every alpha_t under the delayed recursion (Lemma, Appendix)."""
    return -gamma * (1.0 - eps) * (delay + 1), 1.0 + gamma * eps * (delay + 1)


def aci_error_bound(gamma: float, delay: int, horizon: int) -> float:
    """|mean_{t=d+1..T} e_t - eps| <= (1 + gamma (d + 1)) / (gamma (T - d))."""
    return (1.0 + gamma * (delay + 1)) / (gamma * (horizon - delay))


@dataclass
class ACITrace:
    alpha: np.ndarray
    err: np.ndarray
    q: np.ndarray


def simulate_delayed_aci(
    scores: np.ndarray,
    eps: float,
    gamma: float,
    delay: int,
    window: int,
    q_max: float,
    q_init: float = 3.0,
) -> ACITrace:
    """Run the delayed recursion on a fixed score sequence with the cap rules of the lemma.

    The region at step s is empty (miss for every score) if alpha_s >= 1 and equals the cap (no miss) if alpha_s <= 0;
    otherwise it is the (1 - alpha_s) quantile of the last ``window`` observed scores. ``err[t]`` is the miss indicator
    of the region issued at ``t``.
    """
    n = len(scores)
    alpha = np.zeros(n + 1)
    alpha[0] = eps
    q = np.zeros(n)
    err = np.zeros(n)
    win = SortedWindow(window)
    for t in range(n):
        a = alpha[t]
        if a >= 1.0:
            q[t] = 0.0
        elif a <= 0.0:
            q[t] = q_max
        else:
            qt = win.quantile(1.0 - a)
            q[t] = q_init if np.isnan(qt) else min(q_max, qt)
        err[t] = float(scores[t] > q[t])
        if t >= delay:
            alpha[t + 1] = alpha[t] + gamma * (eps - err[t - delay])
            win.push(float(scores[t - delay]))
        else:
            alpha[t + 1] = alpha[t]
    return ACITrace(alpha[:-1], err, q)


def check_lemma(trace: ACITrace, eps: float, gamma: float, delay: int) -> Dict[str, float]:
    """Verify both claims of the lemma on a trace; returns the observed slack of each inequality."""
    lo, hi = aci_alpha_range(gamma, eps, delay)
    t_total = len(trace.err)
    avg = trace.err[: t_total - delay].mean() if t_total > delay else float("nan")
    dev = abs(avg - eps)
    bound = aci_error_bound(gamma, delay, t_total)
    return dict(
        alpha_min=float(trace.alpha.min()),
        alpha_max=float(trace.alpha.max()),
        alpha_range_ok=float(trace.alpha.min() > lo and trace.alpha.max() < hi),
        deviation=float(dev),
        bound=float(bound),
        bound_ok=float(dev <= bound),
    )


def adversarial_scores(kind: str, n: int, q_max: float, rng: np.random.Generator) -> np.ndarray:
    """Score sequences used to stress the lemma: stationary, level shift, alternating extremes, and all-miss runs."""
    if kind == "stationary":
        return np.minimum(np.abs(rng.normal(size=n)) * 1.2 + 0.1, q_max)
    if kind == "shift":
        s = np.abs(rng.normal(size=n)) * 1.0 + 0.1
        s[n // 2 :] *= 3.0
        return np.minimum(s, q_max)
    if kind == "alternating":
        s = np.where(np.arange(n) % 2 == 0, 0.05, q_max * 0.99)
        return s.astype(float)
    if kind == "burst":
        s = np.abs(rng.normal(size=n)) + 0.1
        for start in range(200, n, 600):
            s[start : start + 80] = q_max * 0.99
        return np.minimum(s, q_max)
    raise ValueError(kind)
