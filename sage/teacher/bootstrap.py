from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ..calibration.margins import EntityForecastSummary
from ..config import SAGEConfig
from ..env import taxonomy as tx
from ..env.perception import TrackedObstacle


def hazard_delta(post: np.ndarray, delta_max: float) -> float:
    """Analytic stand-in for Eq. (delta) using the annotated hazards, used before the semantic head is trained."""
    p = np.clip(post, 1e-9, None)
    u = float(-(post * np.log(p)).sum() / np.log(len(post)))
    eta = float(post @ tx.HAZARD)
    return delta_max * (u + (1.0 - u) * eta)


class ConstantVelocityForecaster:
    """Constant-velocity forecasts with an anisotropic covariance growing with the lookahead (bootstrap for data collection)."""

    def __init__(self, cfg: SAGEConfig, q: float = 3.0):
        self.cfg = cfg
        self.q = q

    def forecast(self, obstacles: Sequence[TrackedObstacle]) -> List[EntityForecastSummary]:
        f = self.cfg.forecast
        ks = np.arange(1, f.horizon + 1) * f.dt_f
        out = []
        for o in obstacles:
            speed = np.linalg.norm(o.vel)
            heading = o.vel / speed if speed > 1e-3 else np.array([1.0, 0.0, 0.0])
            lat = np.cross(heading, np.array([0.0, 0.0, 1.0]))
            lat = lat / max(np.linalg.norm(lat), 1e-6) if np.linalg.norm(lat) > 1e-6 else np.array([0.0, 1.0, 0.0])
            vert = np.cross(heading, lat)
            B = np.stack([heading, lat, vert], axis=1)
            mu = o.pos + o.vel * ks[:, None] + 0.5 * np.clip(o.acc, -2, 2) * ks[:, None] ** 2
            s_par = 0.10 + (0.12 + 0.10 * speed) * ks
            s_perp = 0.05 + 0.05 * ks
            sig = np.zeros((len(ks), 3, 3))
            for h in range(len(ks)):
                sig[h] = B @ np.diag([s_par[h] ** 2, s_perp[h] ** 2, s_perp[h] ** 2]) @ B.T + 1e-6 * np.eye(3)
            q = np.full(f.horizon + 1, self.q)
            out.append(
                EntityForecastSummary(o.uid, int(tx.GROUP_OF[int(np.argmax(o.posterior))]), mu, sig, q, o.radius,
                                      hazard_delta(o.posterior, self.cfg.safety.delta_max), o.vel, o.acc, o.pos)
            )
        return out
