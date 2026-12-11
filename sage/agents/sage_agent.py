from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..calibration.conformal import ConformalCalibrator, ForecastRecord
from ..calibration.groups import GroupAssigner
from ..calibration.margins import EntityForecastSummary, MarginEngine, MarginSet
from ..config import SAGEConfig
from ..control.safety_filter import SafetyFilter
from ..control.tracking import PlanTracker
from ..env import taxonomy as tx
from ..env.scenarios import Scene
from ..env.simulator import Observation
from ..graph.builder import GraphBuilder, GraphSnapshot, collate
from ..models.encoder import MemoryState
from ..models.forecaster import moment_match
from ..models.system import SAGEModels
from ..planning.context import PlanningContext, build_context
from ..planning.energy import GuidanceEnergy
from ..planning.projection import ConvexProjector
from ..planning.sampler import GuidedDDIMSampler, SamplerInputs
from ..planning.selection import Candidate, RiskAwareSelector
from ..planning.trigger import EventTrigger
from ..utils.geometry import FormationFrame, make_frame
from .base import Agent, AgentInfo


def hold_plan(pos: np.ndarray, vel: np.ndarray, horizon: int, dt: float, a_brake: float) -> np.ndarray:
    """Deceleration plan to hover, preserving the current relative geometry (hold template)."""
    n = pos.shape[0]
    plan = np.zeros((n, horizon, 3))
    for i in range(n):
        speed = np.linalg.norm(vel[i])
        if speed < 1e-6:
            plan[i] = pos[i]
            continue
        t_stop = speed / a_brake
        t = dt * np.arange(horizon)
        tt = np.minimum(t, t_stop)
        plan[i] = pos[i] + (vel[i] / speed)[None] * (speed * tt - 0.5 * a_brake * tt ** 2)[:, None]
    return plan


class SAGEAgent(Agent):
    """Semantics-aware planner of Algorithm 1: perceive, forecast, calibrate, plan on events, certify, execute."""

    name = "sage"

    def __init__(self, cfg: SAGEConfig, models: SAGEModels, device: str = "cpu", alpha_floor: Optional[float] = None, perception_stride: int = 2):
        cfg = cfg.copy()
        cfg.planner.use_warm_start = cfg.planner.use_warm_start and cfg.ablation.warm_start
        if not cfg.ablation.conformal:
            cfg.calibration.mode = "gaussian"
        self.cfg = cfg
        self.m = models.to(device).eval()
        self.device = device
        self.stride = perception_stride
        self.builder = GraphBuilder(cfg)
        self.engine = MarginEngine(cfg)
        self.filter = SafetyFilter(cfg, self.engine, use_connectivity=cfg.ablation.connectivity_row)
        self.tracker = PlanTracker(cfg)
        self.projector = ConvexProjector(cfg)
        self.sampler = GuidedDDIMSampler(cfg, self.m.denoiser, self.m.codebook)
        self.selector = RiskAwareSelector(cfg)
        self.trigger = EventTrigger(cfg)
        self.groups = GroupAssigner(self.m.labels.numpy(), cfg.calibration.num_groups)
        self.alpha_floor = alpha_floor
        self.calib = ConformalCalibrator(cfg.calibration, cfg.forecast, steps_per_forecast=perception_stride, alpha_floor=alpha_floor)
        self.scene: Optional[Scene] = None
        self.reset_state()

    def reset_state(self) -> None:
        self.k = 0
        self.mem: Optional[MemoryState] = None
        self.forecasts: List[EntityForecastSummary] = []
        self.margins: Optional[MarginSet] = None
        self.enc_out = None
        self.last_tokens = None
        self.plan_world: Optional[np.ndarray] = None
        self.plan_members: Tuple[int, ...] = ()
        self.plan_t = 0.0
        self.warm: Optional[Tuple[np.ndarray, float]] = None
        self.members: Tuple[int, ...] = ()
        self.breach = False
        self.coverage_trace: Dict[int, List[float]] = {}
        self.plan_log: List[Dict[str, float]] = []
        self.snap_hist: Deque[GraphSnapshot] = deque(maxlen=self.cfg.encoder.memory_window + 1)
        self.timing: Dict[str, List[float]] = {"encode": [], "plan": [], "filter": []}

    def reset(self, scene: Scene) -> None:
        self.scene = scene
        self.reset_state()
        self.filter.reset_stats()
        self.tracker = PlanTracker(self.cfg)
        self.selector.reset()
        self.trigger.reset()
        self.calib = ConformalCalibrator(self.cfg.calibration, self.cfg.forecast, steps_per_forecast=self.stride, alpha_floor=self.alpha_floor)
        if getattr(self, "calib_init", None) is not None:
            self.calib.initialize(self.calib_init)

    def load_calibration(self, scores: Dict[Tuple[int, int], np.ndarray]) -> None:
        self.calib_init = scores
        self.calib.initialize(scores)

    @torch.no_grad()
    def _perceive(self, obs: Observation, frame: FormationFrame, alive_idx: np.ndarray) -> None:
        t0 = time.perf_counter()
        cfg = self.cfg
        snap = self.builder.build(obs, self.margins, frame)
        self.snap_hist.append(snap)
        batch = collate([snap], self.device)
        out = self.m.encoder(batch, self.mem)
        self.mem = out.state
        self.enc_out, self.last_batch = out, batch
        fc = self.m.forecaster(out.z, batch["anchor"], batch["anchor_vel"])
        mu_bar, sig_bar = moment_match(fc)
        mu_bar, sig_bar = mu_bar[0].cpu().numpy(), sig_bar[0].cpu().numpy()
        post = batch["post"]
        delta_all = self.m.semantic.delta(post, self.m.labels.emb)[0].cpu().numpy()
        if not cfg.ablation.semantic_increment:
            delta_all = np.zeros_like(delta_all)
        lay = self.builder.layout
        obs_nodes = lay.obs
        R = frame.R
        forecasts: List[EntityForecastSummary] = []
        records: List[ForecastRecord] = []
        for j, o in enumerate(obs.obstacles[: lay.n_obs]):
            node = obs_nodes[j]
            mu_w = frame.to_world(mu_bar[node])
            sig_w = np.einsum("ab,hbc,dc->had", R, sig_bar[node], R)
            sig_w = 0.5 * (sig_w + sig_w.transpose(0, 2, 1))
            g = self.groups.group_of(o.posterior)
            q = self.calib.quantiles(g)
            fcs = EntityForecastSummary(o.uid, g, mu_w, sig_w, q, o.radius, float(delta_all[node]), o.vel, o.acc, o.pos)
            forecasts.append(fcs)
            records.append(ForecastRecord(o.uid, g, mu_w, sig_w, q))
        observed = {o.uid: o.pos for o in obs.obstacles}
        cov = self.calib.resolve(self.k, observed)
        for kk, v in cov.items():
            self.coverage_trace.setdefault(kk, []).append(v)
        self.calib.set_context(int(obs.alive.sum()), max(1, len(forecasts)))
        self.calib.record(self.k, records)
        self.breach = self.calib.breach_ratio > 1.0
        self.forecasts = forecasts
        self.margins = self.engine.compute(obs.uav_pos, obs.uav_vel, obs.alive, forecasts, obs.gates, cfg.teacher.cruise_speed)
        self.timing["encode"].append(time.perf_counter() - t0)

    def _refresh_forecasts(self, obs: Observation) -> None:
        by_uid = {o.uid: o for o in obs.obstacles}
        for f in self.forecasts:
            o = by_uid.get(f.uid)
            if o is not None:
                f.pos0, f.vel, f.acc = o.pos, o.vel, o.acc

    @torch.no_grad()
    def _plan(self, obs: Observation, frame: FormationFrame, alive_idx: np.ndarray, cause: str) -> AgentInfo:
        t0 = time.perf_counter()
        cfg, p = self.cfg, self.cfg.planner
        n_max = cfg.encoder.max_uav
        ctx = build_context(cfg, obs, self.forecasts, frame, self.engine)
        energy = GuidanceEnergy(cfg, ctx, self.device) if cfg.ablation.barrier_guidance else None
        out = self.enc_out
        batch = self.last_batch
        veh_mask = batch["node_mask"][:, :n_max]
        z, zg, nm = out.z, out.z_global, batch["node_mask"]
        prior = torch.softmax(self.m.codebook.prior_logits(zg), dim=-1)[0]
        n_top = 1 if cfg.ablation.single_strategy else min(p.top_strategies, p.num_strategies)
        top = torch.topk(prior, n_top).indices.tolist()
        if not cfg.ablation.single_strategy and self.selector.prev_strategy is not None and self.selector.prev_strategy not in top:
            top.append(self.selector.prev_strategy)
        s_n = p.samples_per_strategy
        num = len(top) * s_n
        codes = torch.cat([self.m.codebook.lookup(torch.tensor([m], device=self.device)).expand(s_n, -1) for m in top], dim=0)
        inp = SamplerInputs(z.expand(num, -1, -1), zg.expand(num, -1), nm.expand(num, -1), veh_mask.expand(num, -1))
        tau_init = None
        if self.warm is not None and p.use_warm_start:
            prev_world, t_prev = self.warm
            tau_init = self._warm_start(prev_world, t_prev, obs.t, frame, alive_idx, n_max)
            if tau_init is not None:
                tau_init = torch.as_tensor(tau_init, dtype=torch.float32, device=self.device).expand(num, -1, -1, -1)
        taus = self.sampler.sample(inp, codes, num, energy, tau_init)
        cands: List[Candidate] = []
        start = obs.uav_pos[alive_idx]
        for idx in range(num):
            local = taus[idx].cpu().numpy()
            world = frame.to_world(local[alive_idx])
            if cfg.ablation.projection:
                res = self.projector.project(world, ctx, start)
                if not res.feasible:
                    continue
                plan_world, shift = res.plan, res.shift
            else:
                plan_world, shift = world.copy(), 0.0
                plan_world[:, 0] = start
            plan_local = np.zeros((n_max, p.horizon, 3), dtype=np.float32)
            plan_local[alive_idx] = frame.to_local(plan_world)
            cands.append(Candidate(top[idx // s_n], plan_world, plan_local, shift=shift))
        hold_world = hold_plan(start, obs.uav_vel[alive_idx], p.horizon, p.dt_p, 0.5 * cfg.dynamics.a_max)
        hold_local = np.zeros((n_max, p.horizon, 3), dtype=np.float32)
        hold_local[alive_idx] = frame.to_local(hold_world)
        cands.append(Candidate(-1, hold_world, hold_local, is_hold=True))
        self.selector.score(self.m.critic, z, zg, nm, veh_mask, cands)
        chosen = self.selector.select(cands)
        self.plan_world = chosen.plan_world
        self.plan_members = tuple(alive_idx.tolist())
        self.plan_t = obs.t
        self.warm = (chosen.plan_world.copy(), obs.t)
        self.tracker.set_plan(chosen.plan_world, obs.t)
        dt_plan = time.perf_counter() - t0
        self.timing["plan"].append(dt_plan)
        feasible = [c for c in cands if not c.is_hold]
        self.plan_log.append(
            dict(
                t=obs.t, cause=cause, sampled=num, feasible=len(feasible), feasible_share=len(feasible) / max(num, 1),
                mean_shift=float(np.mean([c.shift for c in feasible])) if feasible else float("nan"),
                cvar_spread=float(np.ptp([c.cvar for c in cands if np.isfinite(c.cvar)])) if len(cands) > 1 else 0.0,
                strategy=chosen.strategy, hold=float(chosen.is_hold), time=dt_plan,
            )
        )
        return AgentInfo(plan_event=cause, plan_time=dt_plan, strategy=chosen.strategy, extra={"candidates": float(len(cands)), "cvar": chosen.cvar})

    def _warm_start(self, prev_world: np.ndarray, t_prev: float, t_now: float, frame: FormationFrame, alive_idx: np.ndarray, n_max: int):
        p = self.cfg.planner
        if prev_world.shape[0] != len(alive_idx):
            return None
        shift = int(round((t_now - t_prev) / p.dt_p))
        h = p.horizon
        if shift >= h - 1:
            return None
        plan = prev_world[:, shift:]
        vel = plan[:, -1] - plan[:, -2]
        pad = plan[:, -1:] + vel[:, None] * np.arange(1, shift + 1)[None, :, None]
        plan = np.concatenate([plan, pad], axis=1)
        local = np.zeros((1, n_max, h, 3), dtype=np.float32)
        local[0, alive_idx] = frame.to_local(plan)
        return local

    def act(self, obs: Observation) -> Tuple[np.ndarray, AgentInfo]:
        cfg = self.cfg
        info = AgentInfo()
        alive_idx = np.flatnonzero(obs.alive)
        frame = make_frame(cfg.encoder.formation_frame, obs.uav_pos, obs.alive, obs.goal)
        if self.k % self.stride == 0:
            self._perceive(obs, frame, alive_idx)
            if self.k == 0 or len(alive_idx) != len(self.members):
                self.calib.set_context(len(alive_idx), max(1, len(self.forecasts)))
            members = set(alive_idx.tolist())
            gate_states = self.margins.gate_state if self.margins is not None else np.zeros(0, dtype=np.int64)
            t_viol = float(self.margins.t_viol[alive_idx].min()) if self.margins is not None and len(alive_idx) else cfg.safety.t_max
            speed = float(np.linalg.norm(obs.uav_vel[alive_idx].mean(axis=0))) if len(alive_idx) else 0.0
            cause = self.trigger.check(obs.t, self.breach, t_viol, members, gate_states, speed, self.tracker.has_plan())
            self.members = tuple(alive_idx.tolist())
            if cause:
                info = self._plan(obs, frame, alive_idx, cause)
        else:
            self._refresh_forecasts(obs)
        self.k += 1
        a_nom = self.tracker.command(obs.t, obs.uav_pos[alive_idx], obs.uav_vel[alive_idx])
        pts, rad = [], []
        for g in obs.gates:
            for post in g.posts():
                pts.append(post)
                rad.append(g.post_radius + cfg.dynamics.r_d + cfg.safety.delta_est)
        res = self.filter.filter(
            obs.uav_pos[alive_idx], obs.uav_vel[alive_idx], a_nom, self.forecasts,
            np.array(pts) if pts else np.zeros((0, 3)), np.array(rad), obs.walls,
        )
        self.timing["filter"].append(res.solve_time)
        acc = np.zeros((obs.num_uav0, 3))
        acc[alive_idx] = res.accel
        info.tier, info.lam2, info.filter_time, info.correction = res.tier, res.lam2, res.solve_time, res.corrected
        if self.forecasts:
            info.extra["q_mean"] = float(np.mean([f.q[min(15, len(f.q) - 1)] for f in self.forecasts]))
        return acc, info
