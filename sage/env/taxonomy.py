from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

GROUPS = ("G1_aerial_agile", "G2_ground_mobile", "G3_articulated_tethered", "G4_passive_thin")


@dataclass(frozen=True)
class ObstacleClass:
    name: str
    split: str
    group: int
    hazard: float
    radius: Tuple[float, float]
    speed: Tuple[float, float]
    top1: float
    tags: Tuple[str, ...]


_CLASSES: List[ObstacleClass] = [
    ObstacleClass("small drone", "seen", 0, 0.55, (0.20, 0.30), (0.5, 3.0), 0.88, ("aerial", "agile", "rotor", "small")),
    ObstacleClass("single bird", "seen", 0, 0.40, (0.10, 0.20), (1.0, 4.0), 0.79, ("aerial", "agile", "animal", "small")),
    ObstacleClass("helicopter", "seen", 0, 0.90, (1.0, 1.4), (0.5, 2.5), 0.90, ("aerial", "rotor", "large", "vehicle")),
    ObstacleClass("kite", "seen", 0, 0.35, (0.40, 0.60), (0.3, 1.5), 0.76, ("aerial", "light", "tethered", "passive")),
    ObstacleClass("pedestrian", "seen", 1, 0.85, (0.30, 0.40), (0.5, 1.8), 0.85, ("ground", "person", "mobile", "small")),
    ObstacleClass("cyclist", "seen", 1, 0.80, (0.45, 0.60), (1.0, 3.0), 0.81, ("ground", "person", "mobile", "vehicle")),
    ObstacleClass("car", "seen", 1, 0.75, (0.90, 1.10), (1.0, 3.0), 0.91, ("ground", "mobile", "vehicle", "large")),
    ObstacleClass("truck", "seen", 1, 0.80, (1.20, 1.60), (0.8, 2.5), 0.89, ("ground", "mobile", "vehicle", "large")),
    ObstacleClass("crane arm", "seen", 2, 0.85, (0.70, 0.90), (0.2, 1.2), 0.80, ("articulated", "structure", "large", "heavy")),
    ObstacleClass("wind-turbine blade", "seen", 2, 0.95, (0.80, 1.00), (0.5, 1.5), 0.83, ("articulated", "structure", "rotating", "large")),
    ObstacleClass("tree branch", "seen", 2, 0.45, (0.30, 0.50), (0.1, 0.8), 0.74, ("articulated", "plant", "swaying", "passive")),
    ObstacleClass("plastic debris", "seen", 3, 0.30, (0.20, 0.30), (0.2, 1.5), 0.68, ("passive", "light", "drifting", "small")),
    ObstacleClass("bird flock", "held-out", 0, 0.60, (0.60, 1.00), (1.0, 3.5), 0.66, ("aerial", "agile", "animal", "group")),
    ObstacleClass("tethered balloon", "held-out", 2, 0.45, (0.50, 0.70), (0.1, 1.0), 0.64, ("aerial", "tethered", "light", "passive")),
    ObstacleClass("suspended load", "held-out", 2, 0.80, (0.40, 0.50), (0.2, 1.2), 0.58, ("articulated", "tethered", "heavy", "swaying")),
    ObstacleClass("thin cable", "held-out", 3, 0.90, (0.03, 0.06), (0.0, 0.5), 0.52, ("passive", "thin", "tethered", "structure")),
    ObstacleClass("glass panel", "held-out", 3, 0.50, (0.50, 0.70), (0.0, 0.3), 0.65, ("passive", "transparent", "structure", "flat")),
]

CLASSES: Tuple[ObstacleClass, ...] = tuple(_CLASSES)
NUM_CLASSES = len(CLASSES)
CLASS_NAMES: Tuple[str, ...] = tuple(c.name for c in CLASSES)
SEEN_IDX: Tuple[int, ...] = tuple(i for i, c in enumerate(CLASSES) if c.split == "seen")
HELD_OUT_IDX: Tuple[int, ...] = tuple(i for i, c in enumerate(CLASSES) if c.split == "held-out")
HAZARD = np.array([c.hazard for c in CLASSES], dtype=np.float32)
GROUP_OF = np.array([c.group for c in CLASSES], dtype=np.int64)
TOP1 = np.array([c.top1 for c in CLASSES], dtype=np.float64)
CLASS_INDEX: Dict[str, int] = {c.name: i for i, c in enumerate(CLASSES)}
ALL_TAGS: Tuple[str, ...] = tuple(sorted({t for c in CLASSES for t in c.tags}))


def prompt(name: str) -> str:
    return f"an aerial obstacle: {name}"


def sample_radius(cls_idx: int, rng: np.random.Generator) -> float:
    lo, hi = CLASSES[cls_idx].radius
    return float(rng.uniform(lo, hi))


def sample_speed(cls_idx: int, rng: np.random.Generator, cap: Tuple[float, float] | None = None) -> float:
    lo, hi = CLASSES[cls_idx].speed
    if cap is not None:
        lo, hi = max(lo, cap[0]), min(hi, cap[1])
        if lo > hi:
            lo, hi = cap
    return float(rng.uniform(lo, hi))
