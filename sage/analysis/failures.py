from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..eval.recorder import EpisodeRecord
from ..eval.runner import EpisodeResult

COLLISION_CAUSES = (
    "calibration breach not absorbed",
    "relaxation or solver failure",
    "falling vehicle hits teammate",
    "pair contact at switch or hold",
    "gate or wall contact",
    "obstacle contact (other)",
)
DEADLOCK_CAUSES = (
    "waiting for a blocked gate (correct)",
    "waiting for gate or corridor",
    "strategy oscillation",
    "incomplete reconfiguration after vehicle loss",
    "hold persists",
    "time limit",
)


def classify_collision(res: EpisodeResult, rec: Optional[EpisodeRecord]) -> str:
    st = res.stats
    kind = st.collision_kind
    if kind in ("gate", "wall"):
        return COLLISION_CAUSES[4]
    if kind == "pair":
        if rec is not None and rec.scene.failures and rec.t[-1] >= min(t for _, t in rec.scene.failures):
            return COLLISION_CAUSES[2]
        return COLLISION_CAUSES[3]
    if rec is not None:
        t_end = rec.t[-1]
        recent = [k for t, k in rec.events if t_end - 1.5 <= t <= t_end]
        if "calibration_breach" in recent:
            return COLLISION_CAUSES[0]
        if rec.tier[-30:].max(initial=0) >= 2:
            return COLLISION_CAUSES[1]
    return COLLISION_CAUSES[5]


def classify_deadlock(res: EpisodeResult, rec: Optional[EpisodeRecord]) -> str:
    st = res.stats
    if res.gate_feasible is not None and not st.gate_attempted:
        return DEADLOCK_CAUSES[0] if not res.gate_feasible else DEADLOCK_CAUSES[1]
    if res.switches >= 8:
        return DEADLOCK_CAUSES[2]
    if rec is not None and rec.scene.failures and rec.alive[-1].sum() < rec.scene.num_uav:
        return DEADLOCK_CAUSES[3]
    if rec is not None and len(rec.t) > 40:
        speed = np.linalg.norm(np.diff(rec.uav[:, rec.alive[-1]].mean(axis=1), axis=0), axis=-1) / np.diff(rec.t)
        if np.mean(speed[-200:] < 0.15) > 0.6:
            return DEADLOCK_CAUSES[4]
    return DEADLOCK_CAUSES[5]


def failure_breakdown(results: Sequence[EpisodeResult], records: Optional[Sequence[Optional[EpisodeRecord]]] = None) -> Dict[str, Dict[str, int]]:
    """Counts of collision and deadlock causes over a set of episodes."""
    recs = records or [None] * len(results)
    col: Counter = Counter()
    dead: Counter = Counter()
    for r, rec in zip(results, recs):
        if r.stats.collision:
            col[classify_collision(r, rec)] += 1
        elif not r.stats.success:
            dead[classify_deadlock(r, rec)] += 1
    return {"collision": dict(col), "deadlock": dict(dead)}
