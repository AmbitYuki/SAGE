from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..config import SAGEConfig
from ..models.critic import QuantileCritic, cvar_from_quantiles


@dataclass
class Candidate:
    strategy: int
    plan_world: np.ndarray
    plan_local: np.ndarray
    cvar: float = float("nan")
    quantiles: Optional[np.ndarray] = None
    shift: float = 0.0
    is_hold: bool = False


class RiskAwareSelector:
    """Selection by CVaR over critic quantiles with hysteresis, Eq. (select)."""

    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg
        self.prev_strategy: Optional[int] = None
        self.prev_score: Optional[float] = None
        self.switches = 0

    def reset(self) -> None:
        self.prev_strategy, self.prev_score, self.switches = None, None, 0

    @torch.no_grad()
    def score(self, critic: QuantileCritic, z, z_global, node_mask, veh_mask, cands: Sequence[Candidate]) -> None:
        if not cands:
            return
        plans = torch.as_tensor(np.stack([c.plan_local for c in cands]), dtype=torch.float32, device=z.device)
        n = len(cands)
        theta = critic(z.expand(n, -1, -1), z_global.expand(n, -1), node_mask.expand(n, -1), plans, veh_mask.expand(n, -1))
        cv = theta.mean(-1) if self.cfg.ablation.selection == "mean" else cvar_from_quantiles(theta, self.cfg.planner.cvar_alpha)
        for c, q, v in zip(cands, theta.cpu().numpy(), cv.cpu().numpy()):
            c.quantiles, c.cvar = q, float(v)

    def select(self, cands: Sequence[Candidate]) -> Candidate:
        valid = [c for c in cands if np.isfinite(c.cvar)]
        if not valid:
            return cands[0]
        best = min(valid, key=lambda c: c.cvar)
        kh = self.cfg.planner.hysteresis
        if self.prev_strategy is not None:
            incumbents = [c for c in valid if c.strategy == self.prev_strategy and not c.is_hold]
            if incumbents:
                inc = min(incumbents, key=lambda c: c.cvar)
                if best.strategy != self.prev_strategy and best.cvar > (1.0 - kh) * inc.cvar:
                    best = inc
        if not best.is_hold:
            if best.strategy != self.prev_strategy:
                self.switches += int(self.prev_strategy is not None)
            self.prev_strategy = best.strategy
            self.prev_score = best.cvar
        return best
