from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..agents.sage_agent import SAGEAgent
from ..agents.teacher_agent import TeacherAgent
from ..calibration.margins import MarginEngine
from ..config import SAGEConfig
from ..env import taxonomy as tx
from ..env.scenarios import Scene, SceneGenerator
from ..env.simulator import Simulator
from ..graph.builder import GraphBuilder
from ..models.forecaster import moment_match
from ..models.system import SAGEModels
from ..teacher.bootstrap import ConstantVelocityForecaster
from ..teacher.mppi import MPPITeacher
from ..utils.geometry import FormationFrame, make_frame
from .collect import PlanSample, TeacherDataCollector


def collect_closed_loop(cfg: SAGEConfig, models: SAGEModels, scenes: Sequence[Scene], device: str = "cpu", record_every: int = 2, seed0: int = 0) -> List[PlanSample]:
    """Closed-loop aggregation: execute the learned policy and label the visited states with the privileged teacher."""
    collector = TeacherDataCollector(cfg)
    out: List[PlanSample] = []
    rng = np.random.default_rng(seed0)
    for scene in scenes:
        agent = SAGEAgent(cfg, models, device)
        agent.reset(scene)
        teacher = MPPITeacher(cfg, scene, seed=scene.seed)
        sim = Simulator(cfg, scene, scene.seed)
        obs = sim.observe()
        n_events = 0
        while not sim.done:
            acc, info = agent.act(obs)
            if info.plan_event and len(agent.snap_hist) == agent.snap_hist.maxlen:
                n_events += 1
                if n_events % record_every == 0:
                    alive = np.flatnonzero(obs.alive)
                    plan = teacher.plan(obs.t, obs.uav_pos, obs.uav_vel, obs.alive)
                    frame = make_frame(cfg.encoder.formation_frame, obs.uav_pos, obs.alive, obs.goal)
                    out.append(collector._make_sample(scene, scene.seed, obs, frame, alive, agent.forecasts, list(agent.snap_hist), plan, rng))
            obs, _, _ = sim.step(acc)
    return out


@dataclass
class ScoreTable:
    """Nonconformity scores with the metadata needed for sliced analyses (one row per scored forecast)."""

    k: np.ndarray
    group: np.ndarray
    kind: np.ndarray
    held_out: np.ndarray
    score: np.ndarray
    scenario: np.ndarray

    def by_group_and_k(self) -> Dict[Tuple[int, int], np.ndarray]:
        out: Dict[Tuple[int, int], np.ndarray] = {}
        for g in np.unique(self.group):
            for k in np.unique(self.k):
                m = (self.group == g) & (self.k == k)
                if m.any():
                    out[(int(g), int(k))] = self.score[m]
        return out


@torch.no_grad()
def collect_forecast_scores(cfg: SAGEConfig, models: SAGEModels, scenes: Sequence[Scene], device: str = "cpu", stride: int = 2) -> ScoreTable:
    """Run the trained forecaster alongside teacher episodes and score every forecast against the realized position."""
    from ..calibration.groups import GroupAssigner
    from ..graph.builder import collate

    models = models.to(device).eval()
    groups = GroupAssigner(models.labels.numpy(), cfg.calibration.num_groups)
    builder, engine, cv = GraphBuilder(cfg), MarginEngine(cfg), ConstantVelocityForecaster(cfg)
    rows: Dict[str, list] = {c: [] for c in ("k", "group", "kind", "held_out", "score", "scenario")}
    hf = cfg.forecast.horizon
    for scene in scenes:
        meta = {o.uid: (o.track.kind, o.cls in tx.HELD_OUT_IDX) for o in scene.obstacles}
        sim = Simulator(cfg, scene, scene.seed)
        teacher = TeacherAgent(cfg)
        teacher.reset(scene)
        obs = sim.observe()
        mem = None
        issued: Dict[int, Dict[int, Tuple[int, np.ndarray, np.ndarray]]] = {}
        step = 0
        while not sim.done:
            if step % stride == 0:
                frame = make_frame(cfg.encoder.formation_frame, obs.uav_pos, obs.alive, obs.goal)
                margins = engine.compute(obs.uav_pos, obs.uav_vel, obs.alive, cv.forecast(obs.obstacles), obs.gates)
                snap = builder.build(obs, margins, frame)
                batch = collate([snap], device)
                out = models.encoder(batch, mem)
                mem = out.state
                fc = models.forecaster(out.z, batch["anchor"], batch["anchor_vel"])
                mu, sig = moment_match(fc)
                mu, sig = mu[0].cpu().numpy(), sig[0].cpu().numpy()
                rec = {}
                for j, o in enumerate(obs.obstacles[: builder.layout.n_obs]):
                    node = builder.layout.obs[j]
                    rec[o.uid] = (groups.group_of(o.posterior), frame.to_world(mu[node]), np.einsum("ab,hbc,dc->had", frame.R, sig[node], frame.R))
                issued[step] = rec
            for k in range(1, hf + 1):
                s0 = step - stride * k
                if s0 in issued:
                    for o in obs.obstacles:
                        if o.uid in issued[s0]:
                            g, m, sg = issued[s0][o.uid]
                            r = o.pos - m[k - 1]
                            rows["k"].append(k)
                            rows["group"].append(g)
                            rows["kind"].append(meta[o.uid][0])
                            rows["held_out"].append(meta[o.uid][1])
                            rows["score"].append(float(np.sqrt(r @ np.linalg.solve(sg[k - 1], r))))
                            rows["scenario"].append(scene.scenario)
            for key in [s for s in issued if s < step - stride * hf - 1]:
                del issued[key]
            acc, _ = teacher.act(obs)
            obs, _, _ = sim.step(acc)
            step += 1
    return ScoreTable(
        np.array(rows["k"], dtype=np.int64), np.array(rows["group"], dtype=np.int64), np.array(rows["kind"]),
        np.array(rows["held_out"], dtype=bool), np.array(rows["score"]), np.array(rows["scenario"]),
    )


def compute_calibration_scores(cfg: SAGEConfig, models: SAGEModels, scenes: Sequence[Scene], device: str = "cpu", stride: int = 2) -> Dict[Tuple[int, int], np.ndarray]:
    """Scores grouped by (semantic group, lookahead) for the initialization of the conformal windows, Eq. (score)."""
    return collect_forecast_scores(cfg, models, scenes, device, stride).by_group_and_k()
