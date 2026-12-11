from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SAGEConfig
from .common import MLP


@dataclass
class VQOutput:
    code: torch.Tensor
    index: torch.Tensor
    loss: torch.Tensor
    z_e: torch.Tensor


class StrategyCodebook(nn.Module):
    """Learned discrete strategy variable: trajectory/graph encoder E_phi, VQ codebook, and prior pi_phi (Eq. vq)."""

    def __init__(self, cfg: SAGEConfig):
        super().__init__()
        p, d = cfg.planner, cfg.encoder.d_model
        self.M = p.num_strategies
        self.d = d
        self.beta = p.vq_commit
        self.dead_steps = p.dead_code_steps
        self.traj_in = nn.Linear(p.horizon * 3, d)
        self.fuse = MLP([2 * d + d, 2 * d, d])
        self.codes = nn.Embedding(self.M, d)
        nn.init.uniform_(self.codes.weight, -1.0 / self.M, 1.0 / self.M)
        self.null = nn.Parameter(torch.zeros(d))
        self.prior = nn.Linear(d, self.M)
        self.register_buffer("usage", torch.zeros(self.M))
        self.register_buffer("idle", torch.zeros(self.M))

    def encode(self, tau: torch.Tensor, veh_mask: torch.Tensor, z_global: torch.Tensor) -> torch.Tensor:
        b, n, h, _ = tau.shape
        x = F.gelu(self.traj_in(tau.reshape(b, n, h * 3)))
        m = veh_mask.unsqueeze(-1).to(x.dtype)
        mean = (x * m).sum(1) / m.sum(1).clamp_min(1.0)
        mx = (x.masked_fill(m == 0, -1e4)).max(1).values
        return self.fuse(torch.cat([mean, mx, z_global], dim=-1))

    def quantize(self, z_e: torch.Tensor) -> VQOutput:
        dist = (z_e.unsqueeze(1) - self.codes.weight.unsqueeze(0)).pow(2).sum(-1)
        idx = dist.argmin(dim=1)
        e = self.codes(idx)
        loss = F.mse_loss(e, z_e.detach()) + self.beta * F.mse_loss(z_e, e.detach())
        code = z_e + (e - z_e).detach()
        if self.training:
            with torch.no_grad():
                counts = torch.bincount(idx, minlength=self.M).float()
                self.usage.mul_(0.99).add_(0.01 * counts)
                self.idle = torch.where(counts > 0, torch.zeros_like(self.idle), self.idle + 1)
        return VQOutput(code, idx, loss, z_e)

    def prior_logits(self, z_global: torch.Tensor) -> torch.Tensor:
        return self.prior(z_global)

    def lookup(self, idx: torch.Tensor) -> torch.Tensor:
        return self.codes(idx)

    @torch.no_grad()
    def restart_dead_codes(self, z_batch: torch.Tensor) -> int:
        dead = (self.idle >= self.dead_steps).nonzero().flatten()
        for m in dead.tolist():
            j = torch.randint(0, z_batch.shape[0], (1,), device=z_batch.device)
            self.codes.weight[m] = z_batch[j].squeeze(0).detach()
            self.idle[m] = 0
        return int(dead.numel())

    def perplexity(self) -> float:
        p = self.usage / self.usage.sum().clamp_min(1e-9)
        return float(torch.exp(-(p * (p + 1e-9).log()).sum()))
