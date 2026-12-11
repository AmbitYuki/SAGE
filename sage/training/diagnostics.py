from __future__ import annotations

from collections import Counter
from typing import Dict

import numpy as np
import torch

from ..config import SAGEConfig
from ..models.system import SAGEModels
from .dataset import PlanDataset


def dataset_statistics(ds: PlanDataset) -> Dict[str, object]:
    """Counts of samples, team sizes, obstacle visibility, plan displacement, and cost spread."""
    n = len(ds)
    scen = Counter(s.scenario for s in ds.samples)
    team = Counter(int(s.veh_mask.sum()) for s in ds.samples)
    obs_vis = [int(s.fc_valid.any(axis=1).sum()) for s in ds.samples]
    disp = [float(np.linalg.norm(s.plan[s.veh_mask][:, -1] - s.plan[s.veh_mask][:, 0], axis=-1).mean()) for s in ds.samples]
    spread = [float(s.costs.std(axis=1).mean()) for s in ds.samples]
    return dict(
        samples=n, scenarios=dict(scen), team_sizes=dict(sorted(team.items())), obstacles_mean=float(np.mean(obs_vis)),
        displacement_mean=float(np.mean(disp)), cost_spread_mean=float(np.mean(spread)),
    )


@torch.no_grad()
def codebook_usage(models: SAGEModels, ds: PlanDataset, cfg: SAGEConfig, batches: int = 20, seed: int = 0) -> Dict[str, object]:
    """Empirical strategy usage and perplexity of the learned codebook on teacher plans."""
    rng = np.random.default_rng(seed)
    counts = np.zeros(cfg.planner.num_strategies)
    models.eval()
    for _ in range(batches):
        idx = rng.integers(0, len(ds), size=min(cfg.train.batch_size, len(ds)))
        b = ds.batch(idx, rng, "cpu")
        out = models.encoder.encode_sequence(b["hist"])
        z_e = models.codebook.encode(b["plan"] / cfg.planner.plan_scale, b["veh_mask"], out.z_global)
        vq = models.codebook.quantize(z_e)
        counts += np.bincount(vq.index.numpy(), minlength=len(counts))
    p = counts / counts.sum()
    ppl = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    return dict(usage=p.tolist(), perplexity=ppl, dead=int((counts == 0).sum()))


@torch.no_grad()
def forecast_error(models: SAGEModels, ds: PlanDataset, cfg: SAGEConfig, batches: int = 20, seed: int = 0) -> Dict[str, float]:
    """ADE/FDE of the moment-matched mean on valid obstacle nodes."""
    from ..models.forecaster import moment_match

    rng = np.random.default_rng(seed)
    models.eval()
    errs = []
    for _ in range(batches):
        idx = rng.integers(0, len(ds), size=min(cfg.train.batch_size, len(ds)))
        b = ds.batch(idx, rng, "cpu")
        last = b["hist"][-1]
        out = models.encoder.encode_sequence(b["hist"])
        mu, _ = moment_match(models.forecaster(out.z, last["anchor"], last["anchor_vel"]))
        e = (mu - b["fc_target"]).norm(dim=-1)
        errs.append(e[b["fc_valid"]])
    allv = torch.cat(errs) if errs else torch.zeros(1)
    return dict(ade=float(allv.mean()), p90=float(allv.quantile(0.9)) if len(allv) else float("nan"))
