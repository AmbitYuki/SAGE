from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SAGEConfig
from .common import MLP


@dataclass
class MixtureForecast:
    logits: torch.Tensor
    mu: torch.Tensor
    sigma: torch.Tensor


class MixtureForecaster(nn.Module):
    """Head predicting a Gaussian mixture over future positions, Eq. (gmm).

    Means are residuals around the constant-velocity extrapolation of the filtered state; covariances are
    LL^T + sigma_f^2 I with a softplus diagonal.
    """

    def __init__(self, cfg: SAGEConfig):
        super().__init__()
        d, f = cfg.encoder.d_model, cfg.forecast
        self.H, self.M, self.dt_f, self.sigma_f = f.horizon, f.num_modes, f.dt_f, f.sigma_f
        self.net = MLP([d, f.hidden, self.H * self.M * 10])
        tri = torch.tril_indices(3, 3, offset=-1)
        self.register_buffer("tri", tri)

    def forward(self, z: torch.Tensor, anchor: torch.Tensor, anchor_vel: torch.Tensor) -> MixtureForecast:
        b, v, _ = z.shape
        raw = self.net(z).view(b, v, self.H, self.M, 10)
        logits = raw[..., 0]
        offset = raw[..., 1:4]
        diag = F.softplus(raw[..., 4:7]) + 1e-3
        off = raw[..., 7:10]
        k = torch.arange(1, self.H + 1, device=z.device, dtype=z.dtype).view(1, 1, self.H, 1, 1) * self.dt_f
        base = anchor.view(b, v, 1, 1, 3) + anchor_vel.view(b, v, 1, 1, 3) * k
        mu = base + offset * (0.3 * k.sqrt() + 0.1)
        chol = torch.zeros(b, v, self.H, self.M, 3, 3, device=z.device, dtype=z.dtype)
        chol[..., 0, 0], chol[..., 1, 1], chol[..., 2, 2] = diag[..., 0], diag[..., 1], diag[..., 2]
        chol[..., self.tri[0], self.tri[1]] = off
        sigma = chol @ chol.transpose(-1, -2) + (self.sigma_f ** 2) * torch.eye(3, device=z.device, dtype=z.dtype)
        return MixtureForecast(logits, mu, sigma)

    def nll(self, out: MixtureForecast, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Mixture negative log-likelihood; target (B, V, H, 3), valid (B, V, H)."""
        diff = target.unsqueeze(3) - out.mu
        chol = torch.linalg.cholesky(out.sigma)
        sol = torch.linalg.solve_triangular(chol, diff.unsqueeze(-1), upper=False).squeeze(-1)
        maha = sol.pow(2).sum(-1)
        logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        logp = -0.5 * (maha + logdet + 3.0 * math.log(2.0 * math.pi))
        ll = torch.logsumexp(F.log_softmax(out.logits, dim=-1) + logp, dim=-1)
        w = valid.to(ll.dtype)
        return -(ll * w).sum() / w.sum().clamp_min(1.0)


def moment_match(out: MixtureForecast) -> Tuple[torch.Tensor, torch.Tensor]:
    """Moment matching of the mixture, Eq. (mm)."""
    pi = torch.softmax(out.logits, dim=-1)
    mu_bar = (pi.unsqueeze(-1) * out.mu).sum(-2)
    dev = out.mu - mu_bar.unsqueeze(-2)
    spread = dev.unsqueeze(-1) * dev.unsqueeze(-2)
    sig_bar = (pi.unsqueeze(-1).unsqueeze(-1) * (out.sigma + spread)).sum(-3)
    return mu_bar, sig_bar
