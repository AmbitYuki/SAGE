from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CalibrationConfig, ForecastConfig


def epsilon_schedule(eps_ep: float, n_uav: int, n_ent: int, horizon: int, kappa: float, floor: float) -> np.ndarray:
    """Per-term miscoverage levels epsilon_k of Eq. (alloc), floored at ``floor``; index 0 is unused (k = 1..H_f)."""
    k = np.arange(0, horizon + 1)
    w = np.exp(-kappa * k)
    w = w / w.sum()
    eps = eps_ep * w / max(1, n_uav * max(1, n_ent))
    return np.maximum(eps, floor)


class SortedWindow:
    """Sliding window of the last W scores with O(log W) rank queries."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.fifo: Deque[float] = deque()
        self.sorted: List[float] = []

    def __len__(self) -> int:
        return len(self.fifo)

    def push(self, x: float) -> None:
        self.fifo.append(x)
        bisect.insort(self.sorted, x)
        if len(self.fifo) > self.capacity:
            old = self.fifo.popleft()
            del self.sorted[bisect.bisect_left(self.sorted, old)]

    def quantile(self, level: float) -> float:
        n = len(self.sorted)
        if n == 0:
            return float("nan")
        rank = int(np.ceil(level * (n + 1))) - 1
        return self.sorted[min(max(rank, 0), n - 1)]

    def extend(self, xs: Sequence[float]) -> None:
        for x in xs:
            self.push(float(x))


@dataclass
class ForecastRecord:
    uid: int
    group: int
    mu: np.ndarray
    sigma: np.ndarray
    q_used: np.ndarray


class ConformalCalibrator:
    """Delayed adaptive conformal inference per lookahead k and semantic group, Eq. (aci).

    The outcome of a k-step forecast becomes available 2k control steps after it is issued
    (forecast step = 2 control steps), so every update uses the region that was active at issue time.
    """

    def __init__(self, cal: CalibrationConfig, fc: ForecastConfig, steps_per_forecast: int = 2, alpha_floor: Optional[float] = None):
        self.cal = cal
        self.fc = fc
        self.spf = steps_per_forecast
        self.alpha_floor = alpha_floor
        g, h = cal.num_groups, fc.horizon
        self.alpha = np.full((g, h + 1), cal.eps_floor)
        self.q = np.full((g, h + 1), cal.q_init)
        self.win = [[SortedWindow(cal.window) for _ in range(h + 1)] for _ in range(g)]
        self.history: Dict[int, Dict[int, ForecastRecord]] = {}
        self.step_idx = 0
        self.last_err: Dict[Tuple[int, int], float] = {}
        self.coverage_log: Dict[int, List[float]] = {k: [] for k in range(1, h + 1)}
        self.n_uav = 6
        self.n_ent = 4
        self.breach_ratio = 0.0
        self.group_cov: Dict[Tuple[int, int], List[float]] = {}

    def set_context(self, n_uav: int, n_ent: int) -> None:
        self.n_uav, self.n_ent = n_uav, n_ent

    def eps(self) -> np.ndarray:
        c = self.cal
        return epsilon_schedule(c.eps_ep, self.n_uav, self.n_ent, self.fc.horizon, c.kappa_omega, c.eps_floor)

    def quantile(self, group: int, k: int) -> float:
        if self.cal.mode == "gaussian":
            return self.cal.gaussian_q
        return float(self.q[group, min(max(k, 0), self.fc.horizon)] if k > 0 else self.q[group, 1])

    def quantiles(self, group: int) -> np.ndarray:
        if self.cal.mode == "gaussian":
            return np.full(self.fc.horizon + 1, self.cal.gaussian_q)
        q = self.q[group].copy()
        q[0] = q[1]
        return q

    def initialize(self, scores: Dict[Tuple[int, int], np.ndarray]) -> None:
        eps = self.eps()
        for (g, k), s in scores.items():
            if len(s) == 0:
                continue
            self.win[g][k].extend(np.asarray(s)[-self.cal.window :])
            self.alpha[g, k] = eps[k]
            self.q[g, k] = min(self.cal.q_max, self.win[g][k].quantile(1.0 - eps[k]))
        for g in range(self.cal.num_groups):
            for k in range(1, self.fc.horizon + 1):
                if len(self.win[g][k]) == 0:
                    self.q[g, k] = self.cal.q_init

    def record(self, step_idx: int, records: Sequence[ForecastRecord]) -> None:
        self.history[step_idx] = {r.uid: r for r in records}
        horizon_steps = self.spf * self.fc.horizon + 1
        stale = step_idx - horizon_steps
        for key in [k for k in self.history if k < stale]:
            del self.history[key]

    def resolve(self, step_idx: int, observed: Dict[int, np.ndarray]) -> Dict[int, float]:
        """Score forecasts whose target time is now, update (alpha, q); returns per-k coverage of this step."""
        cov: Dict[int, float] = {}
        eps = self.eps()
        self.breach_ratio = 0.0
        for k in range(1, self.fc.horizon + 1):
            issue = step_idx - self.spf * k
            recs = self.history.get(issue)
            if not recs:
                continue
            per_group: Dict[int, List[Tuple[float, float]]] = {}
            hits = []
            for uid, rec in recs.items():
                if uid not in observed:
                    continue
                r = observed[uid] - rec.mu[k - 1]
                try:
                    s = float(np.sqrt(r @ np.linalg.solve(rec.sigma[k - 1], r)))
                except np.linalg.LinAlgError:
                    continue
                err = float(s > rec.q_used[k])
                if k <= 3:
                    self.breach_ratio = max(self.breach_ratio, s / max(rec.q_used[k], 1e-6))
                hits.append(1.0 - err)
                per_group.setdefault(rec.group, []).append((s, err))
            if hits:
                cov[k] = float(np.mean(hits))
                self.coverage_log[k].append(cov[k])
            for g, items in per_group.items():
                self.group_cov.setdefault((g, k), []).append(1.0 - float(np.mean([e for _, e in items])))
            if self.cal.mode == "gaussian":
                continue
            for g, items in per_group.items():
                err_mean = float(np.mean([e for _, e in items]))
                a = self.alpha[g, k] + self.cal.gamma * (eps[k] - err_mean)
                if self.alpha_floor is not None:
                    a = max(a, self.alpha_floor)
                self.alpha[g, k] = a
                for s, _ in items:
                    self.win[g][k].push(s)
                if a <= 0.0:
                    self.q[g, k] = self.cal.q_max
                else:
                    self.q[g, k] = min(self.cal.q_max, self.win[g][k].quantile(min(1.0, 1.0 - a)))
        self.step_idx = step_idx
        return cov
