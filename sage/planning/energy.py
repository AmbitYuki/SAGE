from __future__ import annotations

from typing import Dict, Optional

import torch

from ..config import SAGEConfig
from ..graph.connectivity import lambda2_torch
from ..utils.geometry import softplus_eta
from .context import PlanningContext


def to_world(tau: torch.Tensor, tens: Dict[str, torch.Tensor]) -> torch.Tensor:
    return tau @ tens["R"].T + tens["c"]


def obstacle_margins(p: torch.Tensor, tens: Dict[str, torch.Tensor]) -> torch.Tensor:
    """b_{ie,h} = ||p_{i,h} - mu_{e,h}|| - R_{ie,h}(n) for p of shape (S, N, H, 3); returns (S, N, E, H)."""
    mu = tens["mu"]
    if mu.shape[0] == 0:
        return p.new_zeros(p.shape[0], p.shape[1], 0, p.shape[2])
    d = p.unsqueeze(2) - mu.unsqueeze(0).unsqueeze(0)
    dist = d.norm(dim=-1).clamp_min(1e-6)
    n = d / dist.unsqueeze(-1)
    quad = torch.einsum("sneha,sneha->sneh", n, torch.einsum("ehab,snehb->sneha", tens["sigma"], n))
    rho = tens["q"].unsqueeze(0).unsqueeze(0) * quad.clamp_min(0.0).sqrt()
    if tens.get("iso"):
        rho = tens["rho_iso"].unsqueeze(0).unsqueeze(0).expand_as(rho)
    radius = tens["base"].view(1, 1, -1, 1) + rho + tens["varpi"].unsqueeze(0).unsqueeze(0)
    return dist - radius


def static_margins(p: torch.Tensor, tens: Dict[str, torch.Tensor]) -> torch.Tensor:
    pts = tens["spts"]
    if pts.shape[0] == 0:
        return p.new_zeros(p.shape[0], p.shape[1], 0, p.shape[2])
    d = (p.unsqueeze(2) - pts.view(1, 1, -1, 1, 3)).norm(dim=-1)
    return d - tens["srad"].view(1, 1, -1, 1)


def pair_margins(p: torch.Tensor, d_s: float) -> torch.Tensor:
    d = (p.unsqueeze(1) - p.unsqueeze(2)).norm(dim=-1).clamp_min(1e-6)
    return d - d_s


class GuidanceEnergy:
    """Barrier energy J(tau) of Eq. (energy) evaluated on plans in the formation frame."""

    def __init__(self, cfg: SAGEConfig, ctx: PlanningContext, device="cpu"):
        self.cfg = cfg
        self.ctx = ctx
        self.tens = ctx.tensors(device)
        self.alive = torch.as_tensor(ctx.alive[: cfg.encoder.max_uav], device=device)
        n = cfg.encoder.max_uav
        a = torch.zeros(n, dtype=torch.bool, device=device)
        a[: min(n, len(self.alive))] = self.alive[:n]
        self.vm = a

    def terms(self, tau: torch.Tensor) -> Dict[str, torch.Tensor]:
        c, p_cfg, n_cfg = self.cfg, self.cfg.planner, self.cfg.network
        p = to_world(tau, self.tens)
        eta = p_cfg.softplus_eta
        vm = self.vm
        pv = p[:, vm]
        b_obs = obstacle_margins(pv, self.tens)
        b_sta = static_margins(pv, self.tens)
        out = {
            "obs": softplus_eta(-b_obs, eta).sum((1, 2, 3)),
            "static": softplus_eta(-b_sta, eta).sum((1, 2, 3)),
        }
        n = pv.shape[1]
        if n > 1:
            b_pair = pair_margins(pv, c.dynamics.d_s)
            iu = torch.triu_indices(n, n, 1, device=p.device)
            out["pair"] = softplus_eta(-b_pair[:, iu[0], iu[1]], eta).sum((1, 2)) * 2.0
            lam = lambda2_torch(pv.permute(0, 2, 1, 3), n_cfg.comm_beta, n_cfg.comm_range, (n_cfg.softmin_gap, n_cfg.softmin_sharpness))
            weight = p_cfg.lambda_cn if c.ablation.connectivity_row else 0.0
            out["conn"] = weight * softplus_eta(n_cfg.lambda_min - lam, eta).sum(1)
        else:
            out["pair"] = p.new_zeros(p.shape[0])
            out["conn"] = p.new_zeros(p.shape[0])
        acc = pv[:, :, 2:] - 2 * pv[:, :, 1:-1] + pv[:, :, :-2]
        out["smooth"] = p_cfg.lambda_sm * acc.pow(2).sum((1, 2, 3))
        return out

    def __call__(self, tau: torch.Tensor) -> torch.Tensor:
        return sum(self.terms(tau).values())
