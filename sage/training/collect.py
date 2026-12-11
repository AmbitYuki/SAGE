from __future__ import annotations

import pickle
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..agents.teacher_agent import TeacherAgent
from ..calibration.margins import MarginEngine
from ..config import SAGEConfig
from ..env.scenarios import Scene, SceneGenerator
from ..env.simulator import Simulator
from ..graph.builder import GraphBuilder, GraphSnapshot
from ..teacher.bootstrap import ConstantVelocityForecaster
from ..teacher.costs import make_cost_scene, plan_cost
from ..utils.geometry import FormationFrame, psd_factor, make_frame


@dataclass
class PlanSample:
    """One planning instance: graph history, imitation target, forecast targets and cost distributions of plan variants."""

    history: List[GraphSnapshot]
    plan: np.ndarray
    veh_mask: np.ndarray
    fc_target: np.ndarray
    fc_valid: np.ndarray
    variants: np.ndarray
    costs: np.ndarray
    scenario: str
    seed: int
    t: float


def plan_variants(plan_world: np.ndarray, rng: np.random.Generator, k: int = 3) -> List[np.ndarray]:
    """Teacher plan plus perturbed alternatives (lateral shifts, slow-down) used to train the critic."""
    n, h, _ = plan_world.shape
    out = [plan_world]
    ramp = np.sin(np.linspace(0.0, np.pi, h))[None, :, None]
    start = plan_world[:, :1]
    for _ in range(k):
        kind = rng.integers(0, 3)
        if kind == 0:
            off = np.array([0.0, rng.choice([-1, 1]) * rng.uniform(0.6, 2.0), 0.0])
            out.append(plan_world + ramp * off)
        elif kind == 1:
            off = np.array([0.0, 0.0, rng.choice([-1, 1]) * rng.uniform(0.4, 1.2)])
            out.append(plan_world + ramp * off)
        else:
            scale = rng.uniform(0.3, 0.8)
            out.append(start + (plan_world - start) * scale)
    return out


def mc_cost_samples(plan_world: np.ndarray, scene: Scene, forecasts, cfg: SAGEConfig, rng: np.random.Generator, n_mc: int = 48) -> np.ndarray:
    """Monte-Carlo distribution of the shaping cost under obstacle futures sampled from the forecast mixture."""
    cs = make_cost_scene(scene)
    n, h, _ = plan_world.shape
    cs.slots = torch.as_tensor(scene.slot_offsets[:n], dtype=torch.float32)
    pos = torch.as_tensor(plan_world, dtype=torch.float32).unsqueeze(0).expand(n_mc, -1, -1, -1)
    if forecasts:
        samples = []
        rad = []
        for f in forecasts:
            mu, sig, _ = f.extended(h, cfg.calibration.extrapolation_span)
            mu = np.concatenate([f.pos0[None], mu[: h - 1]], axis=0)
            sig = np.concatenate([np.eye(3)[None] * 1e-6, sig[: h - 1]], axis=0)
            L = psd_factor(sig)
            z = rng.standard_normal((n_mc, 1, 3))
            walk = np.einsum("hab,sb->sha", L, z[:, 0])
            samples.append(mu[None] + walk)
            rad.append(f.radius + f.delta_e)
        obs_pos = torch.as_tensor(np.stack(samples, axis=1), dtype=torch.float32)
        obs_rad = torch.as_tensor(rad, dtype=torch.float32)
    else:
        obs_pos, obs_rad = torch.zeros(n_mc, 0, h, 3), torch.zeros(0)
    return plan_cost(pos, cs, obs_pos, obs_rad, cfg, clear_margin=0.2).numpy()


class TeacherDataCollector:
    def __init__(self, cfg: SAGEConfig, replan_every: int = 5, record_every: int = 4):
        self.cfg = cfg
        self.replan_every = replan_every
        self.record_every = record_every
        self.builder = GraphBuilder(cfg)
        self.engine = MarginEngine(cfg)
        self.cv = ConstantVelocityForecaster(cfg)

    def collect_scene(self, scene: Scene, seed: int, rng: np.random.Generator) -> List[PlanSample]:
        cfg = self.cfg
        k_hist = cfg.encoder.memory_window + 1
        sim = Simulator(cfg, scene, seed)
        agent = TeacherAgent(cfg, self.replan_every)
        agent.reset(scene)
        obs = sim.observe()
        hist: Deque[GraphSnapshot] = deque(maxlen=k_hist)
        samples: List[PlanSample] = []
        n_max = cfg.encoder.max_uav
        step = 0
        n_plans = 0
        while not sim.done and step < int(scene.time_limit / cfg.dynamics.dt):
            alive = np.flatnonzero(obs.alive)
            frame = make_frame(cfg.encoder.formation_frame, obs.uav_pos, obs.alive, obs.goal)
            forecasts = self.cv.forecast(obs.obstacles)
            if step % 2 == 0:
                margins = self.engine.compute(obs.uav_pos, obs.uav_vel, obs.alive, forecasts, obs.gates, cfg.teacher.cruise_speed)
                hist.append(self.builder.build(obs, margins, frame))
            acc, info = agent.act(obs)
            if info.plan_event and len(hist) == k_hist:
                n_plans += 1
                if n_plans % self.record_every == 0:
                    samples.append(self._make_sample(scene, seed, obs, frame, alive, forecasts, list(hist), agent.last_plan_world, rng))
            obs, _, _ = sim.step(acc)
            step += 1
        return samples

    def _make_sample(self, scene, seed, obs, frame, alive, forecasts, hist, plan_world, rng) -> PlanSample:
        cfg = self.cfg
        n_max, h = cfg.encoder.max_uav, cfg.planner.horizon
        lay = self.builder.layout
        frame = FormationFrame(hist[-1].center, hist[-1].psi)
        plan_local = np.zeros((n_max, h, 3), dtype=np.float32)
        plan_local[alive] = frame.to_local(plan_world[alive])
        veh_mask = np.zeros(n_max, dtype=bool)
        veh_mask[alive] = True
        hf = cfg.forecast.horizon
        target = np.zeros((lay.size, hf, 3), dtype=np.float32)
        valid = np.zeros((lay.size, hf), dtype=bool)
        times = obs.t + cfg.forecast.dt_f * np.arange(1, hf + 1)
        by_uid = {o.uid: o for o in scene.obstacles}
        last = hist[-1]
        for node in lay.obs:
            uid = int(last.uid[node])
            if uid >= 0:
                target[node] = frame.to_local(by_uid[uid].track.position(times))
                valid[node] = True
        variants = plan_variants(plan_world[alive], rng)
        costs = np.stack([mc_cost_samples(v, scene, forecasts, cfg, rng) for v in variants])
        var_local = np.zeros((len(variants), n_max, h, 3), dtype=np.float32)
        for i, v in enumerate(variants):
            var_local[i, alive] = frame.to_local(v)
        return PlanSample(hist, plan_local, veh_mask, target, valid, var_local, costs.astype(np.float32), scene.scenario, seed, obs.t)


def collect_dataset(cfg: SAGEConfig, num_scenes: int, out_dir: str, scenarios=("S1", "S2", "S3", "S4"), seed0: int = 0, shard: int = 20) -> List[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen = SceneGenerator(cfg)
    col = TeacherDataCollector(cfg)
    rng = np.random.default_rng(seed0)
    paths, buf = [], []
    for i in range(num_scenes):
        scen = scenarios[i % len(scenarios)]
        scene = gen.generate(scen, seed0 + i, num_uav=int(rng.integers(4, cfg.encoder.max_uav - 1)))
        buf.extend(col.collect_scene(scene, seed0 + i, rng))
        if len(buf) >= shard or i == num_scenes - 1:
            path = out / f"shard_{len(paths):04d}.pkl"
            with open(path, "wb") as f:
                pickle.dump(buf, f)
            paths.append(str(path))
            buf = []
    return paths
