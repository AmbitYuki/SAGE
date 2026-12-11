from __future__ import annotations

import numpy as np

from ..env import taxonomy as tx


class GroupAssigner:
    """Semantic calibration groups (Table taxonomy); held-out labels inherit the nearest seen group in text space."""

    def __init__(self, label_emb: np.ndarray, num_groups: int = 4):
        emb = label_emb / np.linalg.norm(label_emb, axis=1, keepdims=True)
        sim = emb @ emb.T
        seen = np.array(tx.SEEN_IDX)
        self.sim_to_group = np.zeros((tx.NUM_CLASSES, num_groups))
        for g in range(num_groups):
            members = seen[tx.GROUP_OF[seen] == g]
            self.sim_to_group[:, g] = sim[:, members].max(axis=1) if len(members) else -1.0
        self.num_groups = num_groups

    def group_of(self, posterior: np.ndarray) -> int:
        score = posterior @ self.sim_to_group
        return int(np.argmax(score))
