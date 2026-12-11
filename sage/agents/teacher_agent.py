from __future__ import annotations

import time
from typing import Tuple

import numpy as np

from ..calibration.margins import MarginEngine
from ..config import SAGEConfig
from ..control.safety_filter import SafetyFilter
from ..control.tracking import PlanTracker
from ..env.scenarios import Scene
from ..env.simulator import Observation
from ..teacher.mppi import MPPITeacher, oracle_forecasts
from .base import Agent, AgentInfo


class TeacherAgent(Agent):
    """Privileged teacher: MPPI over true obstacle futures followed by the same certified filter with exact regions."""

    name = "teacher"

    def __init__(self, cfg: SAGEConfig, replan_every: int = 5):
        self.cfg = cfg
        self.replan_every = replan_every
        self.engine = MarginEngine(cfg)
        self.filter = SafetyFilter(cfg, self.engine, use_connectivity=True)
        self.tracker = PlanTracker(cfg)
        self.planner: MPPITeacher | None = None
        self.scene: Scene | None = None
        self.k = 0
        self.last_plan_world: np.ndarray | None = None
        self.members: tuple = ()

    def reset(self, scene: Scene) -> None:
        self.scene = scene
        self.planner = MPPITeacher(self.cfg, scene)
        self.tracker = PlanTracker(self.cfg)
        self.filter.reset_stats()
        self.k = 0
        self.members = ()

    def act(self, obs: Observation) -> Tuple[np.ndarray, AgentInfo]:
        info = AgentInfo()
        alive = np.flatnonzero(obs.alive)
        members = tuple(alive.tolist())
        if self.k % self.replan_every == 0 or not self.tracker.has_plan() or members != self.members:
            self.members = members
            t0 = time.perf_counter()
            plan = self.planner.plan(obs.t, obs.uav_pos, obs.uav_vel, obs.alive)
            self.last_plan_world = plan
            self.tracker.set_plan(plan[alive], obs.t)
            info.plan_time = time.perf_counter() - t0
            info.plan_event = "teacher"
        self.k += 1
        a_nom = self.tracker.command(obs.t, obs.uav_pos[alive], obs.uav_vel[alive])
        forecasts = oracle_forecasts(self.scene, obs.t, self.cfg)
        pts, rad = [], []
        for g in obs.gates:
            for p in g.posts():
                pts.append(p)
                rad.append(g.post_radius + self.cfg.dynamics.r_d + self.cfg.safety.delta_est)
        res = self.filter.filter(
            obs.uav_pos[alive], obs.uav_vel[alive], a_nom, forecasts,
            np.array(pts) if pts else np.zeros((0, 3)), np.array(rad), obs.walls,
        )
        acc = np.zeros((obs.num_uav0, 3))
        acc[alive] = res.accel
        info.tier, info.lam2, info.filter_time, info.correction = res.tier, res.lam2, res.solve_time, res.corrected
        return acc, info
