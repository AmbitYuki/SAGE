from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import SAGEConfig
from ..env.scenarios import GateSpec
from ..utils.geometry import extend_horizon, unit


def directional_radius(q: np.ndarray | float, sigma: np.ndarray, n: np.ndarray) -> np.ndarray:
    """rho(n) = q sqrt(n^T Sigma n), Eq. (support); broadcasts over leading dimensions."""
    quad = np.einsum("...i,...ij,...j->...", n, sigma, n)
    return np.asarray(q) * np.sqrt(np.maximum(quad, 0.0))


def isotropic_radius(q: np.ndarray | float, sigma: np.ndarray) -> np.ndarray:
    lam = np.linalg.eigvalsh(sigma)[..., -1]
    return np.asarray(q) * np.sqrt(np.maximum(lam, 0.0))


def varpi(q: float, sigma: np.ndarray, v_i: np.ndarray, v_e: np.ndarray, dt: float, dist: float) -> float:
    """Inter-sample bound of the support function, Eq. (varpi)."""
    lam = float(np.linalg.eigvalsh(sigma)[-1])
    ratio = np.linalg.norm(v_i - v_e) * dt / max(dist, 1e-6)
    return float(q * np.sqrt(max(lam, 0.0)) * min(2.0, ratio))


@dataclass
class EntityForecastSummary:
    uid: int
    group: int
    mu: np.ndarray
    sigma: np.ndarray
    q: np.ndarray
    radius: float
    delta_e: float
    vel: np.ndarray
    acc: np.ndarray
    pos0: Optional[np.ndarray] = None

    def extended(self, horizon: int, span: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu, sig = extend_horizon(self.mu, self.sigma, horizon, span)
        q = np.concatenate([self.q[1 : 1 + self.mu.shape[0]], np.full(max(0, horizon - self.mu.shape[0]), self.q[-1])])
        return mu, sig, q[:horizon]


@dataclass
class MarginSet:
    uids: List[int] = field(default_factory=list)
    base_radius: np.ndarray = field(default_factory=lambda: np.zeros(0))
    radius0: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    b_cert: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    gate_margin: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gate_state: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    gate_k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    t_viol: np.ndarray = field(default_factory=lambda: np.zeros(0))
    delta_e: np.ndarray = field(default_factory=lambda: np.zeros(0))


class MarginEngine:
    """Certified radii, clearances, passability margins and time-to-violation, Eqs. (cert), (pass)."""

    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg

    def base_radius(self, r_geo: float, delta_e: float) -> float:
        s, d = self.cfg.safety, self.cfg.dynamics
        return r_geo + delta_e + d.r_d + s.delta_est + s.delta_lat

    def radius_at(self, fc: EntityForecastSummary, k: int, p_i: np.ndarray, v_i: np.ndarray, mu: np.ndarray, sigma: np.ndarray, q: float) -> float:
        n = unit(p_i - mu)
        rho = float(isotropic_radius(q, sigma)) if self.cfg.ablation.region == "isotropic" else float(directional_radius(q, sigma, n))
        dist = float(np.linalg.norm(p_i - mu))
        vp = varpi(q, sigma, v_i, fc.vel, self.cfg.dynamics.dt, dist)
        return self.base_radius(fc.radius, fc.delta_e) + rho + vp

    def passability(self, gate: GateSpec, obstacles: Sequence[EntityForecastSummary], k_j: int, delta_gate: float | None = None) -> Tuple[float, int, float]:
        s, d = self.cfg.safety, self.cfg.dynamics
        occ = self.lateral_occupancy(gate, obstacles, k_j) if delta_gate is None else delta_gate
        sig_g = (self.cfg.forecast.sigma_f ** 2) * np.eye(3)
        q = np.mean([f.q[min(max(k_j, 1), len(f.q) - 1)] for f in obstacles]) if obstacles else self.cfg.calibration.q_init
        rho_g = float(isotropic_radius(q, sig_g)) if self.cfg.ablation.region == "isotropic" else float(directional_radius(q, sig_g, gate.lateral))
        m = gate.half_aperture - d.r_d - s.delta_trk - occ - rho_g
        if m >= s.m_min:
            state = 0
        elif m >= 0.0:
            state = 1
        else:
            state = 2
        return float(m), state, float(occ)

    def lateral_occupancy(self, gate: GateSpec, obstacles: Sequence[EntityForecastSummary], k_j: int) -> float:
        """Lateral length of the aperture covered by certified obstacle regions at the expected crossing step (Delta_g)."""
        w = gate.half_aperture
        total = 0.0
        for f in obstacles:
            kk = min(max(k_j, 1), f.mu.shape[0]) - 1
            mu, sig, q = f.mu[kk], f.sigma[kk], f.q[kk + 1]
            rho_g = float(isotropic_radius(q, sig)) if self.cfg.ablation.region == "isotropic" else float(directional_radius(q, sig, gate.normal))
            rad = self.base_radius(f.radius, f.delta_e) + rho_g
            dn = abs(float(np.dot(mu - gate.center, gate.normal)))
            if dn >= rad:
                continue
            half_chord = np.sqrt(rad ** 2 - dn ** 2)
            ell = float(np.dot(mu - gate.center, gate.lateral))
            lo, hi = max(ell - half_chord, -w), min(ell + half_chord, w)
            total += max(0.0, hi - lo)
        return 0.5 * total

    def time_to_violation(self, p_i: np.ndarray, v_i: np.ndarray, forecasts: Sequence[EntityForecastSummary], horizon: int) -> float:
        dt_f = self.cfg.forecast.dt_f
        best = horizon * dt_f
        for f in forecasts:
            mu, sig, q = f.extended(horizon, self.cfg.calibration.extrapolation_span)
            for k in range(1, horizon + 1):
                p = p_i + v_i * k * dt_f
                rad = self.radius_at(f, k, p, v_i, mu[k - 1], sig[k - 1], q[k - 1])
                if np.linalg.norm(p - mu[k - 1]) <= rad:
                    best = min(best, k * dt_f)
                    break
        return best

    def compute(
        self,
        uav_pos: np.ndarray,
        uav_vel: np.ndarray,
        alive: np.ndarray,
        forecasts: Sequence[EntityForecastSummary],
        gates: Sequence[GateSpec],
        cruise_speed: float = 1.5,
        ttv_horizon: Optional[int] = None,
    ) -> MarginSet:
        n_uav, n_obs = len(uav_pos), len(forecasts)
        ms = MarginSet(uids=[f.uid for f in forecasts])
        ms.base_radius = np.array([self.base_radius(f.radius, f.delta_e) for f in forecasts])
        ms.delta_e = np.array([f.delta_e for f in forecasts])
        ms.radius0 = np.zeros((n_uav, n_obs))
        ms.b_cert = np.zeros((n_uav, n_obs))
        for j, f in enumerate(forecasts):
            mu0 = f.pos0 if f.pos0 is not None else f.mu[0] - f.vel * self.cfg.forecast.dt_f
            sig0 = (self.cfg.forecast.sigma_f ** 2) * np.eye(3)
            q0 = float(f.q[0])
            for i in range(n_uav):
                if not alive[i]:
                    continue
                r0 = self.radius_at(f, 0, uav_pos[i], uav_vel[i], mu0, sig0, q0)
                ms.radius0[i, j] = r0
                ms.b_cert[i, j] = float(np.linalg.norm(uav_pos[i] - mu0) - r0)
        horizon = ttv_horizon or self.cfg.forecast.horizon
        ms.t_viol = np.full(n_uav, horizon * self.cfg.forecast.dt_f)
        if forecasts:
            for i in range(n_uav):
                if alive[i]:
                    ms.t_viol[i] = self.time_to_violation(uav_pos[i], uav_vel[i], forecasts, horizon)
        ms.gate_margin = np.zeros(len(gates))
        ms.gate_state = np.zeros(len(gates), dtype=np.int64)
        ms.gate_k = np.zeros(len(gates), dtype=np.int64)
        centroid = uav_pos[alive].mean(axis=0) if alive.any() else uav_pos.mean(axis=0)
        for g_idx, g in enumerate(gates):
            dist = float(np.dot(g.center - centroid, g.normal))
            k_j = int(np.clip(np.ceil(max(dist, 0.0) / (cruise_speed * self.cfg.forecast.dt_f)), 1, self.cfg.forecast.horizon))
            m, st, _ = self.passability(g, forecasts, k_j)
            ms.gate_margin[g_idx], ms.gate_state[g_idx], ms.gate_k[g_idx] = m, st, k_j
        return ms
