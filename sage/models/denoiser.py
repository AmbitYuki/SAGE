from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import SAGEConfig
from ..utils.embeddings import diffusion_embedding
from .common import MLP


class AdaLNBlock(nn.Module):
    """Temporal self-attention, cross-vehicle attention, cross-attention to Z_t, and FFN, each modulated by AdaLN."""

    def __init__(self, d: int, heads: int, cond_dim: int):
        super().__init__()
        self.ln = nn.ModuleList([nn.LayerNorm(d, elementwise_affine=False) for _ in range(4)])
        self.temporal = nn.MultiheadAttention(d, heads, batch_first=True)
        self.agents = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 8 * d))
        nn.init.zeros_(self.mod[1].weight)
        nn.init.zeros_(self.mod[1].bias)
        self.d = d

    def forward(self, x: torch.Tensor, cond: torch.Tensor, tokens: torch.Tensor, tok_pad: torch.Tensor, veh_pad: torch.Tensor) -> torch.Tensor:
        b, n, h, d = x.shape
        g = self.mod(cond).view(b, 1, 1, 8, d)
        gam, bet = g[..., :4, :], g[..., 4:, :]

        def mod(i, y):
            return (1.0 + gam[..., i, :]) * self.ln[i](y) + bet[..., i, :]

        y = mod(0, x).reshape(b * n, h, d)
        x = x + self.temporal(y, y, y, need_weights=False)[0].reshape(b, n, h, d)
        y = mod(1, x).permute(0, 2, 1, 3).reshape(b * h, n, d)
        pad = veh_pad.unsqueeze(1).expand(-1, h, -1).reshape(b * h, n)
        att = self.agents(y, y, y, key_padding_mask=pad, need_weights=False)[0]
        x = x + att.reshape(b, h, n, d).permute(0, 2, 1, 3)
        y = mod(2, x).reshape(b, n * h, d)
        x = x + self.cross(y, tokens, tokens, key_padding_mask=tok_pad, need_weights=False)[0].reshape(b, n, h, d)
        return x + self.ffn(mod(3, x))


class ConditionalDenoiser(nn.Module):
    """Spatio-temporal transformer epsilon_theta(tau^n, n, Z_t, e_m) with a null strategy token for guidance."""

    def __init__(self, cfg: SAGEConfig):
        super().__init__()
        p = cfg.planner
        d, dz = p.denoiser_dim, cfg.encoder.d_model
        self.d, self.H, self.N = d, p.horizon, cfg.encoder.max_uav
        self.in_proj = nn.Linear(3, d)
        self.pos_t = nn.Parameter(0.02 * torch.randn(1, 1, p.horizon, d))
        self.pos_a = nn.Parameter(0.02 * torch.randn(1, cfg.encoder.max_uav, 1, d))
        self.tok_proj = nn.Linear(dz, d)
        self.code_proj = nn.Linear(dz, d)
        self.time_mlp = MLP([d, d, d])
        self.blocks = nn.ModuleList([AdaLNBlock(d, p.denoiser_heads, d) for _ in range(p.denoiser_blocks)])
        self.out_ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        tau_n: torch.Tensor,
        n: torch.Tensor,
        z: torch.Tensor,
        z_global: torch.Tensor,
        node_mask: torch.Tensor,
        veh_mask: torch.Tensor,
        code: Optional[torch.Tensor],
        null_code: torch.Tensor,
        drop: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = tau_n.shape[0]
        if code is None:
            code = null_code.unsqueeze(0).expand(b, -1)
        elif drop is not None:
            code = torch.where(drop.unsqueeze(-1), null_code.unsqueeze(0).expand(b, -1), code)
        x = self.in_proj(tau_n) + self.pos_t[:, :, : tau_n.shape[2]] + self.pos_a[:, : tau_n.shape[1]]
        cond = self.time_mlp(diffusion_embedding(n, self.d)) + self.code_proj(code)
        tokens = torch.cat([self.tok_proj(z), self.tok_proj(z_global).unsqueeze(1)], dim=1)
        tok_pad = torch.cat([~node_mask, torch.zeros(b, 1, dtype=torch.bool, device=z.device)], dim=1)
        veh_pad = ~veh_mask
        for blk in self.blocks:
            x = blk(x, cond, tokens, tok_pad, veh_pad)
        return self.out(self.out_ln(x)) * veh_mask.view(b, -1, 1, 1)
