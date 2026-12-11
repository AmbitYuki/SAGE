from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
import torch

from ..calibration.conformal import ConformalCalibrator, ForecastRecord
from ..calibration.margins import EntityForecastSummary, MarginEngine, isotropic_radius
from ..config import SAGEConfig
from ..control.safety_filter import SafetyFilter
from ..control.tracking import PlanTracker
from ..env.scenarios import Scene
from ..env.simulator import Observation
from ..teacher.bootstrap import ConstantVelocityForecaster
from ..teacher.mppi import MPPITeacher
from .base import Agent, AgentInfo


class CPMPCAgent(Agent):
    """Conformal-prediction MPC baseline: constant-velocity forecasts, isotropic adaptive regions, sampling-based MPC.

    No semantic increment, no strategy variable, and no connectivity row; the same certified filter is applied.
    """

    name = "cp_mpc"

    def __init__(self, cfg: SAGEConfig, replan_every: int = 5, perception_stride: int = 2):
        c = cfg.copy()
        c.ablation.region = "isotropic"
        c.ablation.semantic_increment = False
        c.ablation.connectivity_row = False
        c.calibration.num_groups = 1
        self.cfg = c
        self.replan_every = replan_every
        self.stride = perception_stride
        self.engine = MarginEngine(c)
        self.filter = SafetyFilter(c, self.engine, use_connectivity=False)
        self.cv = ConstantVelocityForecaster(c)
        self.tracker = PlanTracker(c)
        self.planner: Optional[MPPITeacher] = None
        self.k = 0
        self.calib = ConformalCalibrator(c.calibration, c.forecast, steps_per_forecast=perception_stride)
        self.forecasts: List[EntityForecastSummary] = []
        self.members: tuple = ()

    def reset(self, scene: Scene) -> None:
        self.planner = MPPITeacher(self.cfg, scene)
        self.tracker = PlanTracker(self.cfg)
        self.calib = ConformalCalibrator(self.cfg.calibration, self.cfg.forecast, steps_per_forecast=self.stride)
        self.filter.reset_stats()
        self.k = 0
        self.forecasts = []
        self.members = ()
        self.coverage_trace = {}

    def _perceive(self, obs: Observation) -> None:
        f_cfg = self.cfg.forecast
        raw = self.cv.forecast(obs.obstacles)
        recs, out = [], []
        for f in raw:
            q = self.calib.quantiles(0)
            f.q = q
            f.group = 0
            out.append(f)
            recs.append(ForecastRecord(f.uid, 0, f.mu, f.sigma, q))
        cov = self.calib.resolve(self.k, {o.uid: o.pos for o in obs.obstacles})
        for kk, v in cov.items():
            self.coverage_trace.setdefault(kk, []).append(v)
        self.calib.set_context(int(obs.alive.sum()), max(1, len(out)))
        self.calib.record(self.k, recs)
        self.forecasts = out

    def _obstacle_tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.cfg.planner.horizon
        span = self.cfg.calibration.extrapolation_span
        pos, rad = [], []
        for f in self.forecasts:
            mu, sig, q = f.extended(h - 1, span)
            mu = np.concatenate([f.pos0[None], mu], axis=0)
            rho = np.concatenate([[0.0], q * np.sqrt(np.linalg.eigvalsh(sig)[:, -1])])
            pos.append(mu)
            rad.append(f.radius + rho)
        if not pos:
            return torch.zeros(1, 0, h, 3), torch.zeros(0)
        return torch.as_tensor(np.stack(pos), dtype=torch.float32).unsqueeze(0), torch.as_tensor(np.stack(rad), dtype=torch.float32)

    def act(self, obs: Observation) -> Tuple[np.ndarray, AgentInfo]:
        info = AgentInfo()
        alive = np.flatnonzero(obs.alive)
        if self.k % self.stride == 0:
            self._perceive(obs)
        members = tuple(alive.tolist())
        if self.k % self.replan_every == 0 or not self.tracker.has_plan() or members != self.members:
            self.members = members
            t0 = time.perf_counter()
            plan = self.planner.plan(obs.t, obs.uav_pos, obs.uav_vel, obs.alive, self._obstacle_tensors())
            self.tracker.set_plan(plan[alive], obs.t)
            info.plan_time, info.plan_event = time.perf_counter() - t0, "periodic"
        self.k += 1
        a_nom = self.tracker.command(obs.t, obs.uav_pos[alive], obs.uav_vel[alive])
        pts, rad = [], []
        for g in obs.gates:
            for p in g.posts():
                pts.append(p)
                rad.append(g.post_radius + self.cfg.dynamics.r_d + self.cfg.safety.delta_est)
        res = self.filter.filter(obs.uav_pos[alive], obs.uav_vel[alive], a_nom, self.forecasts, np.array(pts) if pts else np.zeros((0, 3)), np.array(rad), obs.walls)
        acc = np.zeros((obs.num_uav0, 3))
        acc[alive] = res.accel
        info.tier, info.lam2, info.filter_time, info.correction = res.tier, res.lam2, res.solve_time, res.corrected
        return acc, info
