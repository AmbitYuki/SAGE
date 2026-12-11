from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..calibration.margins import EntityForecastSummary, MarginEngine, varpi
from ..config import SAGEConfig
from ..env.scenarios import GateSpec, WallSpec
from ..env.simulator import Observation
from ..utils.geometry import FormationFrame


@dataclass
class PlanningContext:
    """Scene constants required by the guidance energy, the projection, and the plan verification (world frame)."""

    cfg: SAGEConfig
    frame: FormationFrame
    start: np.ndarray
    alive: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    q: np.ndarray
    base_radius: np.ndarray
    varpi_h: np.ndarray
    static_pts: np.ndarray
    static_radius: np.ndarray
    walls: List[WallSpec]
    horizon: int
    rho_iso: Optional[np.ndarray] = None
    iso: bool = False

    @property
    def num_dyn(self) -> int:
        return self.mu.shape[0]

    def tensors(self, device="cpu", dtype=torch.float32):
        t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
        return dict(
            mu=t(self.mu), sigma=t(self.sigma), q=t(self.q), base=t(self.base_radius), varpi=t(self.varpi_h),
            spts=t(self.static_pts), srad=t(self.static_radius), R=t(self.frame.R), c=t(self.frame.center),
            rho_iso=t(self.rho_iso) if self.rho_iso is not None else None, iso=self.iso,
        )


def build_context(
    cfg: SAGEConfig,
    obs: Observation,
    forecasts: Sequence[EntityForecastSummary],
    frame: FormationFrame,
    engine: MarginEngine,
    horizon: Optional[int] = None,
) -> PlanningContext:
    h = horizon or cfg.planner.horizon
    span = cfg.calibration.extrapolation_span
    n_dyn = len(forecasts)
    mu = np.zeros((n_dyn, h, 3))
    sigma = np.tile(np.eye(3), (n_dyn, h, 1, 1)) * (cfg.forecast.sigma_f ** 2)
    q = np.zeros((n_dyn, h))
    base = np.zeros(n_dyn)
    vp = np.zeros((n_dyn, h))
    alive_idx = np.flatnonzero(obs.alive)
    mean_v = obs.uav_vel[alive_idx].mean(axis=0) if len(alive_idx) else np.zeros(3)
    centroid = obs.uav_pos[alive_idx].mean(axis=0) if len(alive_idx) else np.zeros(3)
    for e, f in enumerate(forecasts):
        m, sg, qq = f.extended(h - 1, span)
        p0 = f.pos0 if f.pos0 is not None else f.mu[0] - f.vel * cfg.forecast.dt_f
        mu[e] = np.concatenate([p0[None], m], axis=0)
        sigma[e] = np.concatenate([((cfg.forecast.sigma_f ** 2) * np.eye(3))[None], sg], axis=0)
        q[e] = np.concatenate([[f.q[0]], qq])
        base[e] = engine.base_radius(f.radius, f.delta_e)
        for k in range(h):
            vp[e, k] = varpi(q[e, k], sigma[e, k], mean_v, f.vel, cfg.dynamics.dt, float(np.linalg.norm(centroid - mu[e, k])) + 1e-3)
    pts, rad = [], []
    for g in obs.gates:
        for post in g.posts():
            pts.append(post)
            rad.append(g.post_radius + cfg.dynamics.r_d + cfg.safety.delta_est)
    lam_max = np.linalg.eigvalsh(sigma)[..., -1]
    rho_iso = q * np.sqrt(np.maximum(lam_max, 0.0))
    return PlanningContext(
        cfg, frame, obs.uav_pos.copy(), obs.alive.copy(), mu, sigma, q, base, vp,
        np.array(pts) if pts else np.zeros((0, 3)), np.array(rad), list(obs.walls), h,
        rho_iso=rho_iso, iso=cfg.ablation.region == "isotropic",
    )
