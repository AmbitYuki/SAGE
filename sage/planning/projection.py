from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

try:
    import clarabel
except ImportError:
    clarabel = None
try:
    import osqp
except ImportError:
    osqp = None

from ..calibration.margins import directional_radius
from ..config import SAGEConfig
from ..utils.geometry import unit
from .context import PlanningContext


@dataclass
class ProjectionResult:
    plan: Optional[np.ndarray]
    feasible: bool
    iterations: int
    shift: float


def plan_margins(p: np.ndarray, ctx: PlanningContext, d_s: float, skip_first: bool = True) -> dict:
    """Constraint margins of a plan p (n, H, 3) in the world frame, with the exact directional radius."""
    sl = slice(1, None) if skip_first else slice(None)
    p = p[:, sl]
    n = p.shape[0]
    out = {}
    if ctx.num_dyn:
        mu, sg, q, vp = ctx.mu[:, sl], ctx.sigma[:, sl], ctx.q[:, sl], ctx.varpi_h[:, sl]
        d = p[:, None] - mu[None]
        dist = np.linalg.norm(d, axis=-1)
        nn = d / np.maximum(dist[..., None], 1e-9)
        rho = ctx.rho_iso[:, sl][None] if ctx.iso else directional_radius(q[None], sg[None], nn)
        radius = ctx.base_radius[None, :, None] + rho + vp[None]
        out["obs"] = dist - radius
    if len(ctx.static_pts):
        out["static"] = np.linalg.norm(p[:, None] - ctx.static_pts[None, :, None], axis=-1) - ctx.static_radius[None, :, None]
    if n > 1:
        dd = np.linalg.norm(p[:, None] - p[None], axis=-1) - d_s
        iu = np.triu_indices(n, 1)
        out["pair"] = dd[iu[0], iu[1]]
    return out


class ConvexProjector:
    """Convex inner approximation of Eq. (proj), solved with an operator-splitting QP (OSQP)."""

    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg

    def _assemble(self, p0: np.ndarray, ctx: PlanningContext, start: np.ndarray, vmask: np.ndarray):
        cfg = self.cfg
        n, h, _ = p0.shape
        nv = n * h * 3
        d_s = cfg.dynamics.d_s
        rows, cols, vals, lo, hi = [], [], [], [], []
        r = 0

        def idx(i, k, c):
            return (i * h + k) * 3 + c

        def add_row(entries, lower, upper):
            nonlocal r
            for col, v in entries:
                rows.append(r)
                cols.append(col)
                vals.append(v)
            lo.append(lower)
            hi.append(upper)
            r += 1

        for i in range(n):
            for c in range(3):
                add_row([(idx(i, 0, c), 1.0)], start[i, c], start[i, c])
        for e in range(ctx.num_dyn):
            for i in range(n):
                for k in range(1, h):
                    d = p0[i, k] - ctx.mu[e, k]
                    nrm = unit(d)
                    rho = float(ctx.rho_iso[e, k]) if ctx.iso else float(directional_radius(ctx.q[e, k], ctx.sigma[e, k], nrm))
                    rad = ctx.base_radius[e] + rho + ctx.varpi_h[e, k]
                    add_row([(idx(i, k, c), nrm[c]) for c in range(3)], rad + float(nrm @ ctx.mu[e, k]), np.inf)
        for s in range(len(ctx.static_pts)):
            for i in range(n):
                for k in range(1, h):
                    nrm = unit(p0[i, k] - ctx.static_pts[s])
                    add_row([(idx(i, k, c), nrm[c]) for c in range(3)], ctx.static_radius[s] + float(nrm @ ctx.static_pts[s]), np.inf)
        for w in ctx.walls:
            need = cfg.dynamics.r_d + cfg.safety.delta_est
            for i in range(n):
                for k in range(1, h):
                    if bool(w.active(p0[i, k])):
                        add_row([(idx(i, k, c), w.normal[c]) for c in range(3)], need + float(w.normal @ w.point), np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(1, h):
                    nrm = unit(p0[i, k] - p0[j, k])
                    ent = [(idx(i, k, c), nrm[c]) for c in range(3)] + [(idx(j, k, c), -nrm[c]) for c in range(3)]
                    add_row(ent, d_s, np.inf)
        bound = cfg.dynamics.a_max * cfg.planner.dt_p ** 2
        for i in range(n):
            for k in range(1, h - 1):
                for c in range(3):
                    add_row([(idx(i, k + 1, c), 1.0), (idx(i, k, c), -2.0), (idx(i, k - 1, c), 1.0)], -bound, bound)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nv))
        return A, np.array(lo), np.array(hi)

    def _accel_ok(self, p: np.ndarray, tol: float = 1e-6) -> bool:
        bound = self.cfg.dynamics.a_max * self.cfg.planner.dt_p ** 2
        acc = p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]
        return bool(np.abs(acc).max() <= bound + tol)

    def _solve(self, p0: np.ndarray, ctx: PlanningContext, start: np.ndarray, vmask, max_iter: int, warm: Optional[np.ndarray]):
        n, h, _ = p0.shape
        A, lo, hi = self._assemble(p0, ctx, start, vmask)
        backend = self.cfg.planner.projection_backend
        if backend == "clarabel" and clarabel is not None:
            return self._solve_clarabel(p0, A, lo, hi, max_iter)
        return self._solve_osqp(p0, A, lo, hi, max_iter, warm)

    def _solve_clarabel(self, p0: np.ndarray, A: sp.csc_matrix, lo: np.ndarray, hi: np.ndarray, max_iter: int):
        nv = p0.size
        eq = np.isclose(lo, hi)
        blocks, rhs, cones = [], [], []
        if eq.any():
            blocks.append(A[eq])
            rhs.append(hi[eq])
            cones.append(clarabel.ZeroConeT(int(eq.sum())))
        up = np.isfinite(hi) & ~eq
        if up.any():
            blocks.append(A[up])
            rhs.append(hi[up])
            cones.append(clarabel.NonnegativeConeT(int(up.sum())))
        low = np.isfinite(lo) & ~eq
        if low.any():
            blocks.append(-A[low])
            rhs.append(-lo[low])
            cones.append(clarabel.NonnegativeConeT(int(low.sum())))
        Aall = sp.vstack(blocks, format="csc")
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = max(50, min(max_iter, 200))
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-8
        solver = clarabel.DefaultSolver(sp.identity(nv, format="csc"), -p0.reshape(-1), Aall, np.concatenate(rhs), cones, settings)
        sol = solver.solve()
        solved = str(sol.status) in ("Solved", "AlmostSolved") and np.all(np.isfinite(np.asarray(sol.x)))
        x = np.asarray(sol.x).reshape(p0.shape) if solved else None
        return x, bool(solved), int(sol.iterations)

    def _solve_osqp(self, p0: np.ndarray, A, lo, hi, max_iter: int, warm: Optional[np.ndarray]):
        nv = p0.size
        prob = osqp.OSQP()
        tol = self.cfg.planner.admm_tol
        prob.setup(sp.identity(nv, format="csc"), -p0.reshape(-1), A, lo, hi, verbose=False, eps_abs=tol * 0.1, eps_rel=tol * 0.1,
                   max_iter=max_iter, rho=self.cfg.planner.admm_rho, polish=True, adaptive_rho=True)
        prob.warm_start(x=(warm if warm is not None else p0).reshape(-1))
        res = prob.solve()
        solved = res.info.status_val in (1, 2) and res.x is not None and np.all(np.isfinite(res.x))
        x = res.x.reshape(p0.shape) if solved else None
        return x, bool(solved), int(res.info.iter)

    def project(
        self,
        tau_world: np.ndarray,
        ctx: PlanningContext,
        start: np.ndarray,
        outer: int = 3,
        warm: Optional[np.ndarray] = None,
        tol: float = 1e-3,
    ) -> ProjectionResult:
        """Project a candidate (n, H, 3) given in the world frame; infeasible candidates return feasible=False."""
        d_s = self.cfg.dynamics.d_s
        p = tau_world.copy()
        p[:, 0] = start
        total_iters = 0
        m = plan_margins(p, ctx, d_s)
        if (min([v.min() for v in m.values()] + [0.0]) >= -tol) and self._accel_ok(p):
            return ProjectionResult(p, True, 0, float(np.sqrt(np.mean((p - tau_world) ** 2))))
        budget = max(self.cfg.planner.admm_iters * 10, 200)
        for _ in range(outer):
            x, ok, it = self._solve(p, ctx, start, None, budget, warm)
            total_iters += it
            if not ok:
                x, ok, it = self._solve(p, ctx, start, None, budget * 10, warm)
                total_iters += it
            if not ok:
                return ProjectionResult(None, False, total_iters, 0.0)
            m = plan_margins(x, ctx, d_s)
            worst = min([v.min() for v in m.values()] + [0.0]) if m else 0.0
            if worst >= -tol:
                return ProjectionResult(x, True, total_iters, float(np.sqrt(np.mean((x - tau_world) ** 2))))
            p = x
        return ProjectionResult(None, False, total_iters, 0.0)
