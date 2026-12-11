from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class TrackedObstacle:
    uid: int
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    radius: float
    age: float
    posterior: np.ndarray


class ObstacleTracker:
    """Constant-gain alpha-beta-gamma filter producing the filtered state used as forecast anchor (k = 0)."""

    def __init__(self, dt: float, gains=(0.55, 0.25, 0.04)):
        self.dt = dt
        self.g = gains
        self.state: Dict[int, dict] = {}

    def reset(self) -> None:
        self.state.clear()

    def update(self, detections: List[dict]) -> List[TrackedObstacle]:
        seen = set()
        out: List[TrackedObstacle] = []
        a, b, c = self.g
        dt = self.dt
        for d in detections:
            uid = d["uid"]
            seen.add(uid)
            z = d["pos"]
            if uid not in self.state:
                self.state[uid] = dict(p=z.copy(), v=np.zeros(3), a=np.zeros(3), r=d["radius"], post=d["posterior"], age=0.0)
            else:
                s = self.state[uid]
                p_pred = s["p"] + s["v"] * dt + 0.5 * s["a"] * dt ** 2
                v_pred = s["v"] + s["a"] * dt
                res = z - p_pred
                s["p"] = p_pred + a * res
                s["v"] = v_pred + b * res / dt
                s["a"] = s["a"] + c * res / (0.5 * dt ** 2) * 0.05
                s["r"] = 0.95 * s["r"] + 0.05 * d["radius"]
                s["post"] = 0.9 * s["post"] + 0.1 * d["posterior"]
                s["age"] = 0.0
        for uid in list(self.state):
            if uid not in seen:
                s = self.state[uid]
                s["age"] += dt
                s["p"] = s["p"] + s["v"] * dt
                if s["age"] > 2.0:
                    del self.state[uid]
        for uid, s in self.state.items():
            out.append(TrackedObstacle(uid, s["p"].copy(), s["v"].copy(), s["a"].copy(), float(s["r"]), float(s["age"]), s["post"].copy()))
        return out
