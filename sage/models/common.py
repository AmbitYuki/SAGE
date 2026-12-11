from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn


class TypedLinear(nn.Module):
    """Linear map with a separate weight matrix per node type."""

    def __init__(self, num_types: int, d_in: int, d_out: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_types, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(num_types, d_out)) if bias else None
        bound = 1.0 / math.sqrt(d_in)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        w = self.weight[types]
        out = torch.einsum("...i,...io->...o", x, w)
        if self.bias is not None:
            out = out + self.bias[types]
        return out


class MLP(nn.Module):
    def __init__(self, dims: Sequence[int], act: type = nn.GELU, final_act: bool = False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2 or final_act:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    neg = torch.finfo(scores.dtype).min
    s = scores.masked_fill(~mask, neg)
    out = torch.softmax(s, dim=dim)
    return out * mask.to(out.dtype)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
