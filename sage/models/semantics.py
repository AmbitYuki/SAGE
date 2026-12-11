from __future__ import annotations

import math

import torch
import torch.nn as nn

from .common import MLP


class SemanticModule(nn.Module):
    """Semantic descriptor of Eq. (sem) and increment of Eq. (delta)."""

    def __init__(self, text_dim: int, sem_dim: int, delta_max: float):
        super().__init__()
        self.W_s = nn.Linear(text_dim, sem_dim, bias=False)
        self.g = MLP([text_dim, 128, 1])
        self.delta_max = delta_max
        self.sem_dim = sem_dim

    @staticmethod
    def entropy(post: torch.Tensor, num_classes: int | None = None) -> torch.Tensor:
        c = post.shape[-1] if num_classes is None else num_classes
        p = post.clamp_min(1e-9)
        h = -(post * p.log()).sum(-1)
        return (h / math.log(c)).clamp(0.0, 1.0)

    def mean_embedding(self, post: torch.Tensor, label_emb: torch.Tensor) -> torch.Tensor:
        return post @ label_emb

    def descriptor(self, post: torch.Tensor, label_emb: torch.Tensor) -> torch.Tensor:
        t_bar = self.mean_embedding(post, label_emb)
        u = self.entropy(post)
        return torch.cat([self.W_s(t_bar), u.unsqueeze(-1)], dim=-1)

    def hazard(self, emb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.g(emb)).squeeze(-1)

    def delta(self, post: torch.Tensor, label_emb: torch.Tensor) -> torch.Tensor:
        t_bar = self.mean_embedding(post, label_emb)
        u = self.entropy(post)
        return self.delta_max * (u + (1.0 - u) * self.hazard(t_bar))

    def loss_sem(self, label_emb: torch.Tensor, eta: torch.Tensor, seen_mask: torch.Tensor) -> torch.Tensor:
        pred = self.hazard(label_emb)
        return ((pred - eta) ** 2 * seen_mask.to(pred.dtype)).sum()
