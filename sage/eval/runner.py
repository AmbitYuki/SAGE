from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..agents.base import Agent
from ..config import SAGEConfig
from ..env.scenarios import Scene, SceneGenerator
from ..env.simulator import EpisodeStats, Simulator


@dataclass
class EpisodeResult:
    scenario: str
    seed: int
    stats: EpisodeStats
    mean_lambda2: float
    plan_events: Dict[str, int] = field(default_factory=dict)
    tier_counts: np.ndarray = field(default_factory=lambda: np.zeros(4))
    latency_ms: List[float] = field(default_factory=list)
    gate_feasible: Optional[bool] = None
    switches: int = 0
    coverage: Dict[int, float] = field(default_factory=dict)
    group_coverage: Dict[tuple, float] = field(default_factory=dict)
    module_ms: Dict[str, float] = field(default_factory=dict)


def run_episode(cfg: SAGEConfig, agent: Agent, scene: Scene, seed: int = 0, max_steps: Optional[int] = None, callback: Optional[Callable] = None) -> EpisodeResult:
    sim = Simulator(cfg, scene, seed)
    agent.reset(scene)
    obs = sim.observe()
    events: Dict[str, int] = {}
    lat: List[float] = []
    steps = 0
    limit = max_steps or int(scene.time_limit / cfg.dynamics.dt) + 1
    while not sim.done and steps < limit:
        t0 = time.perf_counter()
        acc, info = agent.act(obs)
        lat.append(1000.0 * (time.perf_counter() - t0))
        if info.plan_event:
            events[info.plan_event] = events.get(info.plan_event, 0) + 1
        obs, done, stats = sim.step(acc)
        if callback is not None:
            callback(sim, obs, info)
        steps += 1
    st = sim.stats
    if not st.success and not st.collision:
        st.timeout = True
    tiers = getattr(getattr(agent, "filter", None), "tier_counts", np.zeros(4)).copy()
    sw = getattr(getattr(agent, "selector", None), "switches", 0)
    cov = {k: float(np.mean(v)) for k, v in getattr(agent, "coverage_trace", {}).items() if len(v)}
    gcov = {k: float(np.mean(v)) for k, v in getattr(getattr(agent, "calib", None), "group_cov", {}).items() if len(v)}
    mods = {k: 1000.0 * float(np.mean(v)) for k, v in getattr(agent, "timing", {}).items() if len(v)}
    return EpisodeResult(scene.scenario, scene.seed, st, sim.mean_lambda2(), events, tiers, lat, scene.gate_feasible, sw, cov, gcov, mods)


def evaluate(cfg: SAGEConfig, make_agent: Callable[[], Agent], scenario: str, seeds: List[int], num_uav: int = 6) -> List[EpisodeResult]:
    gen = SceneGenerator(cfg)
    agent = make_agent()
    out = []
    for s in seeds:
        scene = gen.generate(scenario, s, num_uav)
        out.append(run_episode(cfg, agent, scene, seed=s))
    return out
