from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

try:
    import clarabel
except ImportError:
    clarabel = None

from ..calibration.margins import EntityForecastSummary, MarginEngine
from ..config import SAGEConfig
from ..env.scenarios import WallSpec
from ..graph.connectivity import lambda2_derivatives, lambda2_np
from ..utils.geometry import unit


@dataclass
class FilterResult:
    accel: np.ndarray
    tier: int
    slack_conn: float
    solve_time: float
    corrected: float
    lam2: float
    status: str


@dataclass
class _Row:
    coef: np.ndarray
    rhs: float
    kind: str
    owner: int = -1


class SafetyFilter:
    """Certified QP filter: obstacle and pair HOCBF rows (Eqs. hocbf, pair), connectivity row (Eq. conn), tiers of Eq. (qp)."""

    def __init__(self, cfg: SAGEConfig, engine: MarginEngine, use_connectivity: bool = True):
        self.cfg = cfg
        self.engine = engine
        self.use_connectivity = use_connectivity
        self.tier_counts = np.zeros(4, dtype=np.int64)
        self.calls = 0

    def reset_stats(self) -> None:
        self.tier_counts[:] = 0
        self.calls = 0

    def _obstacle_rows(
        self, pos, vel, forecasts: Sequence[EntityForecastSummary], static_pts, static_rad, floor: bool
    ) -> List[_Row]:
        c, s, n_cfg = self.cfg, self.cfg.safety, self.cfg.network
        a1, a2 = s.alpha1, s.alpha2
        dbar = c.dynamics.d_bar
        n = len(pos)
        rows: List[_Row] = []
        for f in forecasts:
            p_e0 = f.pos0 if f.pos0 is not None else f.mu[0] - f.vel * c.forecast.dt_f
            a_e = np.clip(f.acc, -c.dynamics.a_max, c.dynamics.a_max)
            sig0 = (c.forecast.sigma_f ** 2) * np.eye(3)
            for i in range(n):
                p = pos[i] - p_e0
                v = vel[i] - f.vel
                if floor:
                    R = f.radius + c.dynamics.r_d + s.delta_est
                else:
                    R = self.engine.radius_at(f, 0, pos[i], vel[i], p_e0, sig0, float(f.q[0]))
                h = float(p @ p - R * R)
                hd = float(2 * p @ v)
                b = 2 * dbar * np.linalg.norm(p) + 2 * float(p @ a_e) - 2 * float(v @ v) - (a1 + a2) * hd - a1 * a2 * h
                coef = np.zeros(3 * n)
                coef[3 * i : 3 * i + 3] = 2 * p
                rows.append(_Row(coef, b, "obs", i))
        for pt, rad in zip(static_pts, static_rad):
            for i in range(n):
                p = pos[i] - pt
                v = vel[i]
                h = float(p @ p - rad * rad)
                hd = float(2 * p @ v)
                b = 2 * dbar * np.linalg.norm(p) - 2 * float(v @ v) - (a1 + a2) * hd - a1 * a2 * h
                coef = np.zeros(3 * n)
                coef[3 * i : 3 * i + 3] = 2 * p
                rows.append(_Row(coef, b, "obs", i))
        return rows

    def _wall_rows(self, pos, vel, walls: Sequence[WallSpec]) -> List[_Row]:
        c, s = self.cfg, self.cfg.safety
        a1, a2 = s.alpha1, s.alpha2
        rows = []
        n = len(pos)
        need = c.dynamics.r_d + s.delta_est
        for w in walls:
            for i in range(n):
                probe = pos[i] + 0.3 * vel[i]
                if not (bool(w.active(pos[i])) or bool(w.active(probe))):
                    continue
                h = float(w.normal @ (pos[i] - w.point) - need)
                hd = float(w.normal @ vel[i])
                b = c.dynamics.d_bar - (a1 + a2) * hd - a1 * a2 * h
                coef = np.zeros(3 * n)
                coef[3 * i : 3 * i + 3] = w.normal
                rows.append(_Row(coef, b, "wall", i))
        return rows

    def _pair_rows(self, pos, vel) -> List[_Row]:
        c, s = self.cfg, self.cfg.safety
        a1, a2 = s.alpha1, s.alpha2
        n = len(pos)
        rows = []
        d_min = c.dynamics.d_s + 2 * s.delta_est
        for i in range(n):
            for j in range(i + 1, n):
                p = pos[i] - pos[j]
                v = vel[i] - vel[j]
                h = float(p @ p - d_min ** 2)
                hd = float(2 * p @ v)
                b = 4 * c.dynamics.d_bar * np.linalg.norm(p) - 2 * float(v @ v) - (a1 + a2) * hd - a1 * a2 * h
                coef = np.zeros(3 * n)
                coef[3 * i : 3 * i + 3] = 2 * p
                coef[3 * j : 3 * j + 3] = -2 * p
                rows.append(_Row(coef, b, "pair"))
        return rows

    def _conn_row(self, pos, vel) -> Optional[Tuple[_Row, float]]:
        n_cfg, s, c = self.cfg.network, self.cfg.safety, self.cfg
        n = len(pos)
        if n < 3:
            return None
        lam, g, hv = lambda2_derivatives(pos, vel, n_cfg.comm_beta, n_cfg.comm_range, (n_cfg.softmin_gap, n_cfg.softmin_sharpness))
        a1, a2 = s.alpha1, s.alpha2
        b = -float(np.sum(vel * hv)) - (a1 + a2) * float(np.sum(g * vel)) - a1 * a2 * (lam - n_cfg.lambda_min)
        b += c.dynamics.d_bar * float(np.linalg.norm(g, axis=1).sum())
        return _Row(g.reshape(-1), b, "conn"), lam

    def _solve(self, a_nom: np.ndarray, rows: List[_Row], conn: Optional[_Row], tier: int):
        c, s = self.cfg, self.cfg.safety
        n = len(a_nom)
        nv_a = 3 * n
        w = np.tile(np.array(s.w_diag), n)
        obs_idx = [k for k, r in enumerate(rows) if r.kind in ("obs",)] if tier >= 2 else []
        slack_c = conn is not None and tier >= 1
        nv = nv_a + int(slack_c) + len(obs_idx)
        P = np.zeros(nv)
        P[:nv_a] = w
        q = np.zeros(nv)
        q[:nv_a] = -w * a_nom.reshape(-1)
        if slack_c:
            P[nv_a] = s.lambda_c
        for m in range(len(obs_idx)):
            P[nv_a + int(slack_c) + m] = s.lambda_obs_slack
        G, h = [], []
        slack_map = {k: m for m, k in enumerate(obs_idx)}
        for k, r in enumerate(rows):
            row = np.zeros(nv)
            row[:nv_a] = -r.coef
            if k in slack_map:
                row[nv_a + int(slack_c) + slack_map[k]] = -1.0
            G.append(row)
            h.append(-r.rhs)
        if conn is not None:
            row = np.zeros(nv)
            row[:nv_a] = -conn.coef
            if slack_c:
                row[nv_a] = -1.0
            G.append(row)
            h.append(-conn.rhs)
        eye = np.eye(nv)
        a_max = c.dynamics.a_max
        for k in range(nv_a):
            G.append(eye[k])
            h.append(a_max)
            G.append(-eye[k])
            h.append(a_max)
        if slack_c:
            G.append(-eye[nv_a])
            h.append(0.0)
        for m in range(len(obs_idx)):
            G.append(-eye[nv_a + int(slack_c) + m])
            h.append(0.0)
        G = sp.csc_matrix(np.array(G))
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 100
        solver = clarabel.DefaultSolver(sp.diags(P, format="csc"), q, G, np.array(h), [clarabel.NonnegativeConeT(G.shape[0])], settings)
        sol = solver.solve()
        ok = str(sol.status) in ("Solved", "AlmostSolved") and np.all(np.isfinite(np.asarray(sol.x)))
        if not ok:
            return None, 0.0
        x = np.asarray(sol.x)
        return x[:nv_a].reshape(n, 3), float(x[nv_a]) if slack_c else 0.0

    def filter(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        a_nom: np.ndarray,
        forecasts: Sequence[EntityForecastSummary],
        static_pts: np.ndarray,
        static_rad: np.ndarray,
        walls: Sequence[WallSpec],
    ) -> FilterResult:
        t0 = time.perf_counter()
        n = len(pos)
        net = self.cfg.network
        a_nom = np.clip(a_nom, -self.cfg.dynamics.a_max, self.cfg.dynamics.a_max)
        lam = lambda2_np(pos, net.comm_beta, net.comm_range) if n >= 2 else 0.0
        conn_pack = self._conn_row(pos, vel) if self.use_connectivity else None
        conn = conn_pack[0] if conn_pack else None
        base = self._pair_rows(pos, vel) + self._wall_rows(pos, vel, walls)
        full = self._obstacle_rows(pos, vel, forecasts, static_pts, static_rad, floor=False) + base
        floor = self._obstacle_rows(pos, vel, forecasts, static_pts, static_rad, floor=True) + base
        order = [(0, full), (1, full), (2, floor)]
        a, slack, tier = None, 0.0, 3
        for tr, rows in order:
            a, slack = self._tier_solve(a_nom, rows, conn, tr)
            if a is not None:
                tier = tr
                break
        status = "ok"
        if a is None:
            a = np.clip(-self.cfg.safety.kv * vel, -self.cfg.dynamics.a_max, self.cfg.dynamics.a_max)
            slack, tier, status = 0.0, 3, "hold"
        self.tier_counts[tier] += 1
        self.calls += 1
        return FilterResult(a, tier, slack, time.perf_counter() - t0, float(np.abs(a - a_nom).max()), lam, status)

    def _tier_solve(self, a_nom, rows, conn, tier):
        if tier == 0 and conn is not None:
            return self._solve_hard_conn(a_nom, rows, conn)
        return self._solve(a_nom, rows, conn, tier)

    def _solve_hard_conn(self, a_nom, rows, conn):
        r = _Row(conn.coef, conn.rhs, "conn")
        return self._solve(a_nom, rows + [r], None, 0)
