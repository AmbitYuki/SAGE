from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..agents.base import AgentInfo
from ..env.scenarios import Scene
from ..env.simulator import Observation, Simulator


@dataclass
class EpisodeRecord:
    scene: Scene
    t: np.ndarray
    uav: np.ndarray
    alive: np.ndarray
    obstacles: np.ndarray
    lam2: np.ndarray
    clearance: np.ndarray
    pair_clearance: np.ndarray
    correction: np.ndarray
    tier: np.ndarray
    events: List[tuple] = field(default_factory=list)
    strategy: np.ndarray = field(default_factory=lambda: np.zeros(0))
    forecast_q: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0


class EpisodeRecorder:
    """Callback for ``run_episode`` that stores per-step team state and safety quantities."""

    def __init__(self, scene: Scene, r_d: float = 0.15, d_s: float = 0.5):
        self.scene = scene
        self.r_d = r_d
        self.d_s = d_s
        self.rows: Dict[str, list] = {k: [] for k in ("t", "uav", "alive", "obs", "lam2", "clr", "pair", "corr", "tier", "strategy", "q")}
        self.events: List[tuple] = []
        self.last_strategy = -1

    def __call__(self, sim: Simulator, obs: Observation, info: AgentInfo) -> None:
        r = self.rows
        net = sim.net
        t = sim.t
        r["t"].append(t)
        r["uav"].append(net.pos.copy())
        r["alive"].append(net.alive.copy())
        op = self.scene.obstacle_positions(t)
        r["obs"].append(op)
        rad = np.array([o.radius for o in self.scene.obstacles]) if self.scene.obstacles else np.zeros(0)
        if len(op) and net.alive.any():
            d = np.linalg.norm(net.pos[net.alive][:, None] - op[None], axis=-1) - rad[None] - self.r_d
            r["clr"].append(float(d.min()))
        else:
            r["clr"].append(float("nan"))
        al = net.pos[net.alive]
        if len(al) > 1:
            dd = np.linalg.norm(al[:, None] - al[None], axis=-1) + np.eye(len(al)) * 1e9
            r["pair"].append(float(dd.min()))
        else:
            r["pair"].append(float("nan"))
        r["lam2"].append(info.lam2)
        r["corr"].append(info.correction)
        r["tier"].append(info.tier)
        if info.plan_event:
            self.events.append((t, info.plan_event))
            if info.strategy >= 0:
                self.last_strategy = info.strategy
        r["strategy"].append(self.last_strategy)
        r["q"].append(info.extra.get("q_mean", float("nan")))

    def finish(self) -> EpisodeRecord:
        r = self.rows
        return EpisodeRecord(
            self.scene, np.array(r["t"]), np.stack(r["uav"]), np.stack(r["alive"]),
            np.stack(r["obs"]) if self.scene.obstacles else np.zeros((len(r["t"]), 0, 3)),
            np.array(r["lam2"]), np.array(r["clr"]), np.array(r["pair"]), np.array(r["corr"]), np.array(r["tier"]), list(self.events),
            np.array(r["strategy"]), np.array(r["q"]),
        )
