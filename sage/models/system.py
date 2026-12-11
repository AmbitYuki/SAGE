from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..config import SAGEConfig
from .codebook import StrategyCodebook
from .critic import QuantileCritic
from .denoiser import ConditionalDenoiser
from .encoder import HeteroEncoder
from .forecaster import MixtureForecaster
from .semantics import SemanticModule
from .text import LabelBank


class SAGEModels(nn.Module):
    """Container of all learned components: encoder, semantic head, forecaster, codebook, denoiser, and critic."""

    def __init__(self, cfg: SAGEConfig, label_bank: Optional[LabelBank] = None):
        super().__init__()
        self.cfg = cfg
        self.labels = label_bank or LabelBank.build(cfg.encoder.text_dim)
        self.semantic = SemanticModule(cfg.encoder.text_dim, cfg.encoder.sem_dim, cfg.safety.delta_max)
        self.encoder = HeteroEncoder(cfg, self.semantic, self.labels.emb)
        self.forecaster = MixtureForecaster(cfg)
        self.codebook = StrategyCodebook(cfg)
        self.denoiser = ConditionalDenoiser(cfg)
        self.critic = QuantileCritic(cfg)

    def stage_modules(self, stage: int):
        if stage == 1:
            return [self.encoder, self.semantic, self.forecaster]
        if stage == 2:
            return [self.codebook, self.denoiser, self.critic]
        return [self.encoder, self.semantic, self.forecaster, self.codebook, self.denoiser, self.critic]

    def save(self, path: str) -> None:
        torch.save({"cfg": self.cfg.to_dict(), "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SAGEModels":
        blob = torch.load(path, map_location=device)
        cfg = SAGEConfig.from_dict(blob["cfg"])
        m = cls(cfg)
        m.load_state_dict(blob["state"])
        return m.to(device)

    def num_parameters(self) -> Dict[str, int]:
        return {
            n: sum(p.numel() for p in getattr(self, n).parameters())
            for n in ("encoder", "semantic", "forecaster", "codebook", "denoiser", "critic")
        }
