from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SAGEConfig
from .common import MLP


class QuantileCritic(nn.Module):
    """Quantile critic Q_psi(Z_t, tau) returning J_q ordered quantiles of the closed-loop cost-to-go."""

    def __init__(self, cfg: SAGEConfig):
        super().__init__()
        p = cfg.planner
        d, dz = p.denoiser_dim // 2 if p.denoiser_dim >= 128 else p.denoiser_dim, cfg.encoder.d_model
        self.Jq = p.num_quantiles
        self.tok = nn.Linear(dz, d)
        self.plan = MLP([p.horizon * 3, d, d])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, p.critic_heads, 2 * d, batch_first=True, norm_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, p.critic_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, p.num_quantiles)
        levels = (2 * torch.arange(1, p.num_quantiles + 1, dtype=torch.float32) - 1) / (2 * p.num_quantiles)
        self.register_buffer("levels", levels)

    def forward(self, z: torch.Tensor, z_global: torch.Tensor, node_mask: torch.Tensor, tau: torch.Tensor, veh_mask: torch.Tensor) -> torch.Tensor:
        b, n, h, _ = tau.shape
        plan_tok = self.plan(tau.reshape(b, n, h * 3))
        tokens = torch.cat([self.cls.expand(b, -1, -1), self.tok(z_global).unsqueeze(1), self.tok(z), plan_tok], dim=1)
        pad = torch.cat(
            [torch.zeros(b, 2, dtype=torch.bool, device=z.device), ~node_mask, ~veh_mask], dim=1
        )
        out = self.enc(tokens, src_key_padding_mask=pad)[:, 0]
        raw = self.head(out)
        base = raw[:, :1]
        inc = F.softplus(raw[:, 1:])
        return torch.cat([base, base + torch.cumsum(inc, dim=1)], dim=1)

    def quantile_huber_loss(self, theta: torch.Tensor, cost: torch.Tensor, kappa: float) -> torch.Tensor:
        u = cost.unsqueeze(-1) - theta
        huber = torch.where(u.abs() <= kappa, 0.5 * u ** 2, kappa * (u.abs() - 0.5 * kappa))
        w = (self.levels.unsqueeze(0) - (u < 0).float()).abs()
        return (w * huber / kappa).sum(-1).mean()


def cvar_from_quantiles(theta: torch.Tensor, alpha_c: float) -> torch.Tensor:
    """CVaR_{alpha_c} from the upper quantiles, Eq. (cvar)."""
    jq = theta.shape[-1]
    start = int(torch.floor(torch.tensor(jq * (1.0 - alpha_c))).item())
    return theta[..., start:].mean(-1)
