from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..calibration.margins import EntityForecastSummary
from ..config import SAGEConfig
from ..env.scenarios import Scene
from ..env.simulator import Observation
from .costs import CostScene, make_cost_scene, plan_cost


def rollout(p0: torch.Tensor, v0: torch.Tensor, acc: torch.Tensor, dt: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Semi-implicit Euler rollout of double integrators. acc: (K, H-1, N, 3); returns positions/velocities (K, N, H, 3)."""
    k, hm1, n, _ = acc.shape
    p = p0.expand(k, n, 3).clone()
    v = v0.expand(k, n, 3).clone()
    ps, vs = [p], [v]
    for h in range(hm1):
        v = v + acc[:, h] * dt
        p = p + v * dt
        ps.append(p)
        vs.append(v)
    return torch.stack(ps, dim=2), torch.stack(vs, dim=2)


class MPPITeacher:
    """Privileged sampling-based planner with access to the true obstacle futures; its rollouts are the imitation targets."""

    def __init__(self, cfg: SAGEConfig, scene: Scene, seed: int = 0):
        self.cfg = cfg
        self.scene = scene
        self.cs: CostScene = make_cost_scene(scene)
        self.gen = torch.Generator().manual_seed(seed)
        self.mean: Optional[torch.Tensor] = None
        self.n = scene.num_uav

    def reset(self) -> None:
        self.mean = None

    def _obstacle_futures(self, t: float, horizon: int) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = self.cfg.planner.dt_p
        times = t + dt * np.arange(horizon)
        if not self.scene.obstacles:
            return torch.zeros(1, 0, horizon, 3), torch.zeros(0)
        pos = np.stack([o.track.position(times) for o in self.scene.obstacles])
        rad = np.array([o.radius for o in self.scene.obstacles])
        return torch.as_tensor(pos, dtype=torch.float32).unsqueeze(0), torch.as_tensor(rad, dtype=torch.float32)

    @torch.no_grad()
    def plan(self, t: float, pos: np.ndarray, vel: np.ndarray, alive: np.ndarray, obstacles: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> np.ndarray:
        """Return the optimized position plan (N, H, 3) for the alive vehicles (world frame)."""
        cfg, tc = self.cfg, self.cfg.teacher
        h = cfg.planner.horizon
        dt = cfg.planner.dt_p
        idx = np.flatnonzero(alive)
        n = len(idx)
        self.cs.slots = torch.as_tensor(self.scene.slot_offsets[idx], dtype=torch.float32)
        p0 = torch.as_tensor(pos[idx], dtype=torch.float32)
        v0 = torch.as_tensor(vel[idx], dtype=torch.float32)
        if self.mean is None or self.mean.shape[1] != n:
            self.mean = torch.zeros(h - 1, n, 3)
            direction = (self.cs.goal + self.cs.slots.mean(0) - p0.mean(0))
            direction = direction / direction.norm().clamp_min(1e-6)
            self.mean[:] = 0.4 * direction
        obs_pos, obs_rad = obstacles if obstacles is not None else self._obstacle_futures(t, h)
        k = tc.num_rollouts
        for _ in range(tc.iterations):
            eps_team = torch.randn(k, h - 1, 1, 3, generator=self.gen) * tc.sigma_team
            eps_ag = torch.randn(k, h - 1, n, 3, generator=self.gen) * tc.sigma_agent
            eps = eps_team + eps_ag
            acc = (self.mean.unsqueeze(0) + eps).clamp(-0.6 * cfg.dynamics.a_max, 0.6 * cfg.dynamics.a_max)
            ps, vs = rollout(p0, v0, acc, dt)
            cost = plan_cost(ps, self.cs, obs_pos, obs_rad, cfg)
            vel_c = vs.mean(1)
            goal_c = self.cs.goal + self.cs.slots.mean(0)
            goal_dir = (goal_c - ps.mean(1)).clone()
            goal_dir = goal_dir / goal_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v_des = tc.cruise_speed * goal_dir * torch.clamp((ps.mean(1) - goal_c).norm(dim=-1, keepdim=True) / 6.0, 0.0, 1.0)
            speed = vs.norm(dim=-1)
            cost = cost + tc.w_speed * (vel_c - v_des).pow(2).sum(-1).sum(-1) * dt + tc.w_speed * 2.0 * torch.relu(speed - 1.4 * tc.cruise_speed).pow(2).sum((1, 2)) * dt + tc.w_effort * acc.pow(2).sum((1, 2, 3)) * dt
            w = torch.softmax(-(cost - cost.min()) / (tc.temperature * cost.std().clamp_min(1e-3)), dim=0)
            self.mean = self.mean + (w.view(-1, 1, 1, 1) * (acc - self.mean.unsqueeze(0))).sum(0)
        acc = self.mean.unsqueeze(0)
        ps, _ = rollout(p0, v0, acc, dt)
        plan = np.zeros((self.n, h, 3))
        plan[idx] = ps[0].numpy()
        shifted = torch.cat([self.mean[1:], self.mean[-1:]], dim=0)
        self.mean = shifted
        return plan

    def shift_mean(self, steps: int) -> None:
        if self.mean is None:
            return
        for _ in range(steps):
            self.mean = torch.cat([self.mean[1:], self.mean[-1:]], dim=0)


def oracle_forecasts(scene: Scene, t: float, cfg: SAGEConfig, deltas: Optional[Sequence[float]] = None) -> List[EntityForecastSummary]:
    """Exact obstacle futures wrapped as forecast summaries with a degenerate covariance (privileged information)."""
    f = cfg.forecast
    out = []
    ks = np.arange(1, f.horizon + 1) * f.dt_f
    for j, o in enumerate(scene.obstacles):
        mu = o.track.position(t + ks)
        sig = np.tile(1e-6 * np.eye(3), (f.horizon, 1, 1))
        out.append(
            EntityForecastSummary(
                o.uid, 0, mu, sig, np.zeros(f.horizon + 1), o.radius, 0.0 if deltas is None else deltas[j],
                o.track.velocity(t), o.track.acceleration(t), o.track.position(t),
            )
        )
    return out
