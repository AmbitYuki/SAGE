from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from ..config import SAGEConfig
from ..graph.builder import Layout
from ..models.system import SAGEModels


@dataclass
class ComplexityReport:
    params: Dict[str, int]
    gflops: Dict[str, float]

    def format(self) -> str:
        rows = [f"{k:>12s}: {v / 1e6:7.3f} M params" for k, v in self.params.items()]
        rows += [f"{k:>12s}: {v:7.3f} GFLOPs" for k, v in self.gflops.items()]
        return "\n".join(rows)


@torch.no_grad()
def _flops(fn) -> float:
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def measure(cfg: SAGEConfig, n_uav: int = 6, n_obs: int = 4) -> ComplexityReport:
    """Parameter counts and measured forward GFLOPs of the learned modules for one planning event."""
    models = SAGEModels(cfg).eval()
    lay = Layout.from_config(cfg)
    v, d, h = lay.size, cfg.encoder.d_model, cfg.planner.horizon
    n_max = cfg.encoder.max_uav
    batch = dict(
        node_feat=torch.randn(1, v, 16), node_type=torch.as_tensor(lay.types).unsqueeze(0), node_mask=torch.ones(1, v, dtype=torch.bool),
        post=torch.softmax(torch.randn(1, v, 17), -1), rel=torch.randint(-1, 8, (1, v, v)), edge_feat=torch.randn(1, v, v, 7),
        anchor=torch.randn(1, v, 3), anchor_vel=torch.randn(1, v, 3), lam2=torch.ones(1), n_ratio=torch.ones(1),
        elapsed=torch.zeros(1, v), time=torch.zeros(1),
    )
    enc_out = models.encoder(batch)
    gf = {}
    gf["encoder"] = _flops(lambda: models.encoder(batch))
    gf["forecaster"] = _flops(lambda: models.forecaster(enc_out.z, batch["anchor"], batch["anchor_vel"]))
    vm = torch.zeros(1, n_max, dtype=torch.bool)
    vm[:, :n_uav] = True
    tau = torch.randn(1, n_max, h, 3)
    gf["denoiser"] = _flops(lambda: models.denoiser(tau, torch.tensor([10]), enc_out.z, enc_out.z_global, batch["node_mask"], vm, enc_out.z_global, models.codebook.null))
    gf["critic"] = _flops(lambda: models.critic(enc_out.z, enc_out.z_global, batch["node_mask"], tau, vm))
    p = cfg.planner
    cand = p.top_strategies * p.samples_per_strategy
    steps = p.warm_start_steps if p.use_warm_start else p.ddim_steps
    gf["planning_event"] = gf["denoiser"] * 2 * steps * cand + gf["critic"] * cand
    return ComplexityReport(models.num_parameters(), gf)
