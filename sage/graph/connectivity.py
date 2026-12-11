from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def link_weights_np(pos: np.ndarray, beta: float, r_c: float) -> np.ndarray:
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    w = 1.0 / (1.0 + np.exp(-beta * (r_c - d)))
    np.fill_diagonal(w, 0.0)
    return w


def laplacian_np(w: np.ndarray) -> np.ndarray:
    return np.diag(w.sum(axis=1)) - w


def lambda2_np(pos: np.ndarray, beta: float, r_c: float) -> float:
    if len(pos) < 2:
        return 0.0
    ev = np.linalg.eigvalsh(laplacian_np(link_weights_np(pos, beta, r_c)))
    return float(ev[1])


def fiedler_np(pos: np.ndarray, beta: float, r_c: float) -> Tuple[float, np.ndarray, float]:
    ev, U = np.linalg.eigh(laplacian_np(link_weights_np(pos, beta, r_c)))
    lam3 = float(ev[2]) if len(ev) > 2 else float(ev[1])
    return float(ev[1]), U[:, 1], lam3


def lambda2_grad_np(pos: np.ndarray, beta: float, r_c: float) -> np.ndarray:
    """Closed-form gradient of lambda_2 w.r.t. the positions, Eq. (lam2grad)."""
    w = link_weights_np(pos, beta, r_c)
    _, u, _ = fiedler_np(pos, beta, r_c)
    diff = pos[:, None] - pos[None]
    dist = np.linalg.norm(diff, axis=-1) + np.eye(len(pos))
    coef = (u[:, None] - u[None]) ** 2 * w * (1.0 - w) / dist
    return -beta * (coef[..., None] * diff).sum(axis=1)


def lambda2_torch(pos: torch.Tensor, beta: float, r_c: float, soft: Tuple[float, float] | None = None) -> torch.Tensor:
    """Differentiable lambda_2 for positions (..., N, 3); optional soft minimum of the two smallest nonzero eigenvalues."""
    d = (pos.unsqueeze(-2) - pos.unsqueeze(-3)).pow(2).sum(-1).add(1e-12).sqrt()
    w = torch.sigmoid(beta * (r_c - d))
    eye = torch.eye(pos.shape[-2], device=pos.device, dtype=pos.dtype)
    w = w * (1.0 - eye)
    lap = torch.diag_embed(w.sum(-1)) - w
    ev = torch.linalg.eigvalsh(lap)
    lam2 = ev[..., 1]
    if soft is None or pos.shape[-2] < 3:
        return lam2
    gap_thr, sharp = soft
    lam3 = ev[..., 2]
    smin = -torch.logsumexp(torch.stack([-sharp * lam2, -sharp * lam3], -1), -1) / sharp
    return torch.where((lam3 - lam2) < gap_thr, smin, lam2)


def lambda2_derivatives(pos: np.ndarray, vel: np.ndarray, beta: float, r_c: float, soft: Tuple[float, float] | None):
    """Return lambda_2, its gradient, and the Hessian-vector product H v via double backpropagation."""
    with torch.enable_grad():
        p = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
        lam = lambda2_torch(p, beta, r_c, soft)
        (g,) = torch.autograd.grad(lam, p, create_graph=True)
        v = torch.tensor(vel, dtype=torch.float64)
        (hv,) = torch.autograd.grad((g * v).sum(), p)
    return float(lam.detach()), g.detach().numpy(), hv.detach().numpy()
