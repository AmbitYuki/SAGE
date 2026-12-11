from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from scipy.interpolate import CubicSpline


def rot_z(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_z_torch(psi: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(psi), torch.sin(psi)
    zero, one = torch.zeros_like(psi), torch.ones_like(psi)
    return torch.stack(
        [torch.stack([c, -s, zero], -1), torch.stack([s, c, zero], -1), torch.stack([zero, zero, one], -1)], -2
    )


class FormationFrame:
    """Formation-aligned frame of Eq. (3): origin at the centroid, x-axis toward the goal."""

    def __init__(self, center: np.ndarray, psi: float):
        self.center = np.asarray(center, dtype=np.float64)
        self.psi = float(psi)
        self.R = rot_z(psi)

    @classmethod
    def from_state(cls, positions: np.ndarray, alive: np.ndarray, goal: np.ndarray) -> "FormationFrame":
        pts = positions[alive] if alive.any() else positions
        c = pts.mean(axis=0)
        d = goal - c
        psi = float(np.arctan2(d[1], d[0]))
        return cls(c, psi)

    def to_local(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) - self.center) @ self.R

    def vec_to_local(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v) @ self.R

    def to_world(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p) @ self.R.T + self.center

    def vec_to_world(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v) @ self.R.T


def softplus_eta(x: torch.Tensor, eta: float) -> torch.Tensor:
    return eta * torch.nn.functional.softplus(x / eta)


def unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def cubic_reference(
    plan_world: np.ndarray, dt_p: float, t_start: float, t_query: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic interpolation of a plan (N, H, 3) sampled at spacing dt_p; returns position, velocity, acceleration at t_query."""
    n, h, _ = plan_world.shape
    t_grid = t_start + dt_p * np.arange(h)
    tq = float(np.clip(t_query, t_grid[0], t_grid[-1]))
    spline = CubicSpline(t_grid, plan_world, axis=1, bc_type="natural")
    return spline(tq), spline(tq, 1), spline(tq, 2)


def extend_horizon(mean: np.ndarray, cov: np.ndarray, target: int, span: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extend per-step forecasts (H_f, 3), (H_f, 3, 3) to ``target`` steps.

    The mean continues with the terminal velocity and the covariance grows linearly with the
    average increment of the last ``span`` steps.
    """
    hf = mean.shape[0]
    if target <= hf:
        return mean[:target], cov[:target]
    span = max(1, min(span, hf - 1))
    vel = mean[-1] - mean[-2] if hf > 1 else np.zeros(3)
    dcov = (cov[-1] - cov[-1 - span]) / span if hf > span else np.zeros((3, 3))
    extra = target - hf
    steps = np.arange(1, extra + 1)
    mean_ext = mean[-1] + steps[:, None] * vel
    cov_ext = cov[-1] + steps[:, None, None] * dcov
    cov_ext = psd_project(cov_ext)
    return np.concatenate([mean, mean_ext], 0), np.concatenate([cov, cov_ext], 0)


def psd_factor(sigma: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    """Symmetric square-root factor of (batched) covariance matrices after clipping negative eigenvalues."""
    sym = 0.5 * (sigma + np.swapaxes(sigma, -1, -2))
    w, v = np.linalg.eigh(sym)
    return v * np.sqrt(np.maximum(w, floor))[..., None, :]


def psd_project(sigma: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    sym = 0.5 * (sigma + np.swapaxes(sigma, -1, -2))
    w, v = np.linalg.eigh(sym)
    return (v * np.maximum(w, floor)[..., None, :]) @ np.swapaxes(v, -1, -2)


def make_frame(formation_frame: bool, positions: np.ndarray, alive: np.ndarray, goal: np.ndarray) -> "FormationFrame":
    """Formation-aligned frame (default) or the fixed global frame used by the corresponding ablation."""
    if formation_frame:
        return FormationFrame.from_state(positions, alive, goal)
    return FormationFrame(np.zeros(3), 0.0)
