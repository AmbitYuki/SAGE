from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import SAGEConfig
from ..graph.builder import GraphBuilder, collate
from .collect import PlanSample


class PlanDataset(Dataset):
    def __init__(self, shards: Sequence[str] | str, cfg: SAGEConfig, augment: bool = True):
        if isinstance(shards, str):
            p = Path(shards)
            shards = sorted(str(x) for x in p.glob("*.pkl")) if p.is_dir() else [shards]
        self.samples: List[PlanSample] = []
        for s in shards:
            with open(s, "rb") as f:
                self.samples.extend(pickle.load(f))
        self.cfg = cfg
        self.augment = augment
        self.builder = GraphBuilder(cfg)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> PlanSample:
        return self.samples[idx]

    def batch(self, idx: Sequence[int], rng: np.random.Generator, device: str = "cpu") -> Dict[str, object]:
        return collate_samples([self.samples[i] for i in idx], self.cfg, self.builder, rng, self.augment, device)

    def sampler(self, batch_size: int, rng: np.random.Generator):
        while True:
            yield rng.integers(0, len(self), size=batch_size)


def collate_samples(samples: Sequence[PlanSample], cfg: SAGEConfig, builder: GraphBuilder, rng: np.random.Generator, augment: bool, device: str = "cpu") -> Dict[str, object]:
    e = cfg.encoder
    k = len(samples[0].history)
    hist_per_k: List[List] = [[] for _ in range(k)]
    veh_masks = []
    for s in samples:
        seed = int(rng.integers(0, 2 ** 31 - 1))
        node_p = rng.uniform(*e.node_dropout) if augment else 0.0
        link_p = rng.uniform(*e.link_dropout) if augment else 0.0
        for j, snap in enumerate(s.history):
            if augment:
                snap = builder.augment(snap, np.random.default_rng(seed), node_p, link_p)
            hist_per_k[j].append(snap)
        alive = hist_per_k[-1][-1].node_mask[: e.max_uav]
        veh_masks.append(alive & s.veh_mask)
    hist = [collate(h, device) for h in hist_per_k]
    veh_mask = torch.as_tensor(np.stack(veh_masks), dtype=torch.bool, device=device)
    plan = torch.as_tensor(np.stack([s.plan for s in samples]), dtype=torch.float32, device=device) * veh_mask.unsqueeze(-1).unsqueeze(-1)
    node_mask = hist[-1]["node_mask"]
    fc_valid = torch.as_tensor(np.stack([s.fc_valid for s in samples]), dtype=torch.bool, device=device) & node_mask.unsqueeze(-1)
    return dict(
        hist=hist,
        plan=plan,
        veh_mask=veh_mask,
        fc_target=torch.as_tensor(np.stack([s.fc_target for s in samples]), dtype=torch.float32, device=device),
        fc_valid=fc_valid,
        variants=torch.as_tensor(np.stack([s.variants for s in samples]), dtype=torch.float32, device=device) * veh_mask.view(len(samples), 1, -1, 1, 1),
        costs=torch.as_tensor(np.stack([s.costs for s in samples]), dtype=torch.float32, device=device),
    )
