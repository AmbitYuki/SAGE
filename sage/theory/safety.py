from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..calibration.margins import EntityForecastSummary, MarginEngine
from ..config import SAGEConfig
from ..control.safety_filter import SafetyFilter
from ..utils.geometry import unit


@dataclass
class SafetyReport:
    trials: int
    steps: int
    obstacle_violations: int
    pair_violations: int
    min_obstacle_margin: float
    min_pair_margin: float
    tier_counts: List[int] = field(default_factory=list)
    skipped_initial: int = 0

    @property
    def safe(self) -> bool:
        return self.obstacle_violations == 0 and self.pair_violations == 0


def initial_condition_ok(cfg: SAGEConfig, pos: np.ndarray, vel: np.ndarray, obst_pos: np.ndarray, obst_vel: np.ndarray, radius: float) -> bool:
    """Condition (iv) of the proposition at t = 0: h >= 0 and dh/dt + alpha_1 h >= 0 for every obstacle and pair constraint."""
    s, d = cfg.safety, cfg.dynamics
    a1 = s.alpha1
    for i in range(len(pos)):
        p, v = pos[i] - obst_pos, vel[i] - obst_vel
        h = p @ p - radius ** 2
        if h < 0 or 2 * p @ v + a1 * h < 0:
            return False
        for j in range(i + 1, len(pos)):
            p, v = pos[i] - pos[j], vel[i] - vel[j]
            h = p @ p - (d.d_s + 2 * s.delta_est) ** 2
            if h < 0 or 2 * p @ v + a1 * h < 0:
                return False
    return True


def adversarial_closed_loop(cfg: SAGEConfig, trials: int = 20, steps: int = 200, seed: int = 0, n_uav: int = 4) -> SafetyReport:
    """Closed loop of the HOCBF-QP against reference commands that steer at the obstacle and at teammates.

    Disturbances are bounded by d_bar; the obstacle follows a constant-velocity path that crosses the team.
    The certified region covers the obstacle (event E of the proposition).
    """
    rng = np.random.default_rng(seed)
    d, s = cfg.dynamics, cfg.safety
    engine = MarginEngine(cfg)
    filt = SafetyFilter(cfg, engine, use_connectivity=False)
    h_f = cfg.forecast.horizon
    obst_viol = pair_viol = 0
    min_o = min_p = np.inf
    total_steps = 0
    skipped = 0
    done = 0
    while done < trials:
        radius = float(rng.uniform(0.2, 0.9))
        centre = np.array([0.0, 0.0, d.cruise_altitude])
        ang = rng.uniform(0, 2 * np.pi)
        o_pos = centre + np.array([np.cos(ang), np.sin(ang), 0.0]) * rng.uniform(5.0, 9.0)
        o_vel = -unit(o_pos - centre) * rng.uniform(0.2, 1.5)
        offs = rng.normal(size=(n_uav, 3)) * np.array([1.2, 1.2, 0.2])
        pos = centre + offs - np.array([np.cos(ang), np.sin(ang), 0.0]) * 0.0
        vel = rng.normal(size=(n_uav, 3)) * np.array([0.3, 0.3, 0.05])
        fc_radius = radius
        r_full = fc_radius + d.r_d + s.delta_est + s.delta_lat
        if not initial_condition_ok(cfg, pos, vel, o_pos, o_vel, r_full) or np.linalg.norm(pos - o_pos, axis=1).min() < r_full + 1.0:
            skipped += 1
            if skipped > 500 * trials:
                break
            continue
        done += 1
        for k in range(steps):
            o_now = o_pos + o_vel * k * d.dt
            h = np.arange(1, h_f + 1) * cfg.forecast.dt_f
            mu = o_now + o_vel * h[:, None]
            sig = np.tile(0.01 * np.eye(3), (h_f, 1, 1))
            fc = EntityForecastSummary(0, 0, mu, sig, np.full(h_f + 1, 3.0), fc_radius, 0.0, o_vel, np.zeros(3), o_now)
            target = o_now + rng.normal(size=(n_uav, 3)) * 0.2
            a_nom = d.a_max * np.stack([unit(target[i] - pos[i]) for i in range(n_uav)])
            mate = (np.arange(n_uav) + 1) % n_uav
            a_nom = np.where(rng.random((n_uav, 1)) < 0.3, d.a_max * np.stack([unit(pos[mate[i]] - pos[i]) for i in range(n_uav)]), a_nom)
            res = filt.filter(pos, vel, a_nom, [fc], np.zeros((0, 3)), np.zeros(0), [])
            wind = rng.normal(size=(n_uav, 3))
            wind = d.d_bar * wind / np.maximum(np.linalg.norm(wind, axis=1, keepdims=True), 1e-9) * rng.random((n_uav, 1))
            vel = vel + (res.accel + wind) * d.dt
            pos = pos + vel * d.dt
            m_obs = float(np.min(np.linalg.norm(pos - o_now, axis=1) - (fc_radius + d.r_d)))
            dd = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(n_uav) * 1e9
            m_pair = float(dd.min() - d.d_s)
            min_o, min_p = min(min_o, m_obs), min(min_p, m_pair)
            obst_viol += int(m_obs < 0)
            pair_viol += int(m_pair < 0)
            total_steps += 1
    return SafetyReport(done, total_steps, obst_viol, pair_viol, float(min_o), float(min_p), filt.tier_counts.tolist(), skipped)
