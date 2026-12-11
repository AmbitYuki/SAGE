from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import CubicSpline

from ..config import SAGEConfig


class PlanTracker:
    """Cubic-spline reference extraction and PD tracking law producing the nominal command a^nom."""

    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg
        self.plan_world: Optional[np.ndarray] = None
        self.t0 = 0.0
        self.spline: Optional[CubicSpline] = None

    def set_plan(self, plan_world: np.ndarray, t_start: float) -> None:
        self.plan_world = plan_world.copy()
        self.t0 = float(t_start)
        h = plan_world.shape[1]
        grid = self.t0 + self.cfg.planner.dt_p * np.arange(h)
        self.spline = CubicSpline(grid, plan_world, axis=1, bc_type="natural")

    @property
    def t_end(self) -> float:
        return self.t0 + self.cfg.planner.dt_p * (self.plan_world.shape[1] - 1)

    def has_plan(self) -> bool:
        return self.plan_world is not None

    def reference(self, t: float):
        tq = min(max(t, self.t0), self.t_end)
        p, v, a = self.spline(tq), self.spline(tq, 1), self.spline(tq, 2)
        if t > self.t_end:
            v = v * 0.0
            a = a * 0.0
        return p, v, a

    def command(self, t: float, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        s = self.cfg.safety
        p_ref, v_ref, a_ref = self.reference(t)
        a = a_ref + s.kp * (p_ref - pos) + s.kv * (v_ref - vel)
        return np.clip(a, -self.cfg.dynamics.a_max, self.cfg.dynamics.a_max)
