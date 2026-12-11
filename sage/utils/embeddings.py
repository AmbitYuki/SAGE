from __future__ import annotations

import math

import torch


def fourier_features(x: torch.Tensor, octaves: int) -> torch.Tensor:
    """gamma_F(x) = [x, sin(2^k pi x), cos(2^k pi x)]_{k < octaves}; output dim = dim * (1 + 2 * octaves)."""
    freqs = (2.0 ** torch.arange(octaves, device=x.device, dtype=x.dtype)) * math.pi
    ang = x.unsqueeze(-1) * freqs
    feats = torch.cat([x.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)
    return feats.flatten(-2)


def time_encoding(delta: torch.Tensor, num_freqs: int, t_min: float = 0.05, t_max: float = 10.0) -> torch.Tensor:
    """gamma_T(Delta) = [sin(w_k Delta), cos(w_k Delta)] at geometrically spaced frequencies."""
    w = 2.0 * math.pi / torch.logspace(
        math.log10(t_min), math.log10(t_max), num_freqs, device=delta.device, dtype=delta.dtype
    )
    ang = delta.unsqueeze(-1) * w
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def diffusion_embedding(n: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=n.device, dtype=torch.float32) / half)
    ang = n.float().unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    if dim % 2:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb
