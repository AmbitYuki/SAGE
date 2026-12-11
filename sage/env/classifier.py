from __future__ import annotations

import numpy as np

from typing import Tuple

from . import taxonomy as tx


class ConfusionClassifier:
    """Noisy classifier posterior with class-wise top-1 accuracy of Table (taxonomy)."""

    def __init__(self, seen_only: bool = False, sharpness: Tuple[float, float] = (1.5, 3.5)):
        self.seen_only = seen_only
        self.sharpness = sharpness
        mask = np.zeros(tx.NUM_CLASSES, dtype=bool)
        mask[list(tx.SEEN_IDX) if seen_only else list(range(tx.NUM_CLASSES))] = True
        self.mask = mask

    def posterior(self, true_cls: int, rng: np.random.Generator) -> np.ndarray:
        acc = tx.TOP1[true_cls]
        allowed = np.flatnonzero(self.mask)
        if rng.random() < acc:
            pred = true_cls
        else:
            w = np.where(tx.GROUP_OF[allowed] == tx.GROUP_OF[true_cls], 3.0, 1.0)
            w = np.where(allowed == true_cls, 0.0, w)
            pred = int(rng.choice(allowed, p=w / w.sum()))
        logits = rng.normal(0.0, 0.5, tx.NUM_CLASSES)
        logits[pred] += rng.uniform(*self.sharpness)
        if pred != true_cls and self.mask[true_cls]:
            logits[true_cls] += rng.uniform(0.3, 1.2)
        logits[~self.mask] = -np.inf
        z = np.exp(logits - logits[self.mask].max())
        return (z / z.sum()).astype(np.float32)

    def refresh(self, base: np.ndarray, rng: np.random.Generator, jitter: float = 0.05) -> np.ndarray:
        noise = rng.normal(0.0, jitter, base.shape).astype(np.float32)
        out = np.clip(base + noise * (base > 1e-6), 1e-6, None) * self.mask
        return (out / out.sum()).astype(np.float32)
