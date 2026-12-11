from __future__ import annotations

import numpy as np
import torch


def cosine_alpha_bar(num_steps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative signal level \\bar\\alpha_n for n = 0..N_d (cosine schedule), with \\bar\\alpha_0 = 1."""
    n = torch.arange(num_steps + 1, dtype=torch.float64)
    f = torch.cos((n / num_steps + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    return ab.clamp(1e-5, 1.0).float()


def ddim_timesteps(num_steps: int, ddim_steps: int, start: int | None = None) -> np.ndarray:
    """Uniform-stride DDIM subsequence from ``start`` (default N_d) to 0, length ddim_steps + 1."""
    top = num_steps if start is None else start
    seq = np.round(np.linspace(top, 0, ddim_steps + 1)).astype(int)
    return seq
