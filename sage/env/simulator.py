from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..config import SAGEConfig
from ..graph.connectivity import lambda2_np
from .classifier import ConfusionClassifier
from collections import deque

from .dynamics import QuadNetwork
from .shifts import apply_shift
from .perception import ObstacleTracker, TrackedObstacle
from .scenarios import GateSpec, Scene, WallSpec


@dataclass
class Observation:
    t: float
    uav_pos: np.ndarray
    uav_vel: np.ndarray
    alive: np.ndarray
    zeta: np.ndarray
    msg_age: np.ndarray
    prev_cmd: np.ndarray
    obstacles: List[TrackedObstacle]
    gates: List[GateSpec]
    walls: List[WallSpec]
    goal: np.ndarray
    goal_radius: float
    slot_offsets: np.ndarray
    num_uav0: int


@dataclass
class EpisodeStats:
    success: bool = False
    collision: bool = False
    timeout: bool = False
    t_goal: float = float("nan")
    min_clearance: float = float("inf")
    lambda2_sum: float = 0.0
    lambda2_low: int = 0
    steps: int = 0
    gate_attempted: bool = False
    collision_kind: str = ""
    coverage: Dict[int, List[float]] = field(default_factory=dict)

    @property
    def outcome(self) -> str:
        if self.collision:
            return "collision"
        return "success" if self.success else "deadlock"


class Simulator:
    def __init__(self, cfg: SAGEConfig, scene: Scene, seed: int = 0):
        self.cfg = cfg
        scene = apply_shift(scene, cfg.shift, seed)
        self.scene = scene
        self.rng = np.random.default_rng(np.random.SeedSequence([scene.seed, seed, 17]))
        seen_only = scene.scenario in ("S1", "S2", "S4") and not scene.open_vocab
        self.classifier = ConfusionClassifier(seen_only=seen_only)
        self.tracker = ObstacleTracker(cfg.dynamics.dt)
        self.net: Optional[QuadNetwork] = None
        self.posteriors: Dict[int, np.ndarray] = {}
        self.stats = EpisodeStats()
        self.prev_cmd = np.zeros((scene.num_uav, 3))
        self.done = False
        self.reset()

    def reset(self) -> Observation:
        self.net = QuadNetwork(self.cfg, self.scene, self.rng)
        self.net.reset_links()
        self.tracker.reset()
        self.posteriors = {o.uid: self.classifier.posterior(o.cls, self.rng) for o in self.scene.obstacles}
        self.stats = EpisodeStats()
        self.prev_cmd = np.zeros((self.scene.num_uav, 3))
        self.done = False
        self.cmd_buffer = deque([np.zeros((self.scene.num_uav, 3))] * (int(round(self.cfg.robustness.actuation_latency / self.cfg.dynamics.dt)) + 1))
        return self.observe()

    @property
    def t(self) -> float:
        return self.net.t

    def observe(self) -> Observation:
        d = self.cfg.dynamics
        net = self.net
        det = []
        centroid = net.pos[net.alive].mean(axis=0) if net.alive.any() else net.pos.mean(axis=0)
        for o in self.scene.obstacles:
            p = o.track.position(net.t)
            if np.linalg.norm(p - centroid) > d.sensing_range:
                continue
            det.append(
                dict(
                    uid=o.uid,
                    pos=p + self.rng.normal(0.0, d.obs_pos_noise * self.cfg.robustness.obs_noise_scale, 3),
                    radius=o.radius + self.rng.normal(0.0, 0.02),
                    posterior=self.classifier.refresh(self.posteriors[o.uid], self.rng),
                )
            )
        tracked = self.tracker.update(det)
        noise = self.cfg.safety.delta_est / 3.0
        return Observation(
            t=net.t,
            uav_pos=net.pos + self.rng.normal(0.0, noise, net.pos.shape),
            uav_vel=net.vel + self.rng.normal(0.0, noise, net.vel.shape),
            alive=net.alive.copy(),
            zeta=net.zeta.copy(),
            msg_age=net.message_age(),
            prev_cmd=self.prev_cmd.copy(),
            obstacles=tracked,
            gates=self.scene.gates,
            walls=self.scene.walls,
            goal=self.scene.goal,
            goal_radius=self.scene.goal_radius,
            slot_offsets=self.scene.slot_offsets,
            num_uav0=self.scene.num_uav,
        )

    def step(self, accel: np.ndarray):
        cmd = np.where(self.net.alive[:, None], accel, 0.0)
        self.cmd_buffer.append(cmd)
        applied = self.cmd_buffer.popleft()
        self.net.step(applied)
        self.prev_cmd = cmd
        self._update_stats()
        obs = self.observe()
        return obs, self.done, self.stats

    def _update_stats(self) -> None:
        st = self.stats
        net = self.net
        rd = self.cfg.dynamics.r_d
        st.steps += 1
        pos = net.pos
        op = self.scene.obstacle_positions(net.t)
        alive_idx = np.flatnonzero(net.alive)
        for i in range(net.n):
            if net.alive[i] or net.falling[i]:
                for k, o in enumerate(self.scene.obstacles):
                    clr = np.linalg.norm(pos[i] - op[k]) - o.radius - rd
                    if net.alive[i]:
                        st.min_clearance = min(st.min_clearance, clr)
                    if clr < 0.0 and net.alive[i]:
                        st.collision, st.collision_kind = True, "obstacle"
                for g in self.scene.gates:
                    for post in g.posts():
                        if np.linalg.norm(pos[i] - post) < g.post_radius + rd and net.alive[i]:
                            st.collision, st.collision_kind = True, "gate"
                for w in self.scene.walls:
                    if net.alive[i] and bool(w.active(pos[i])) and np.dot(w.normal, pos[i] - w.point) < rd:
                        st.collision, st.collision_kind = True, "wall"
        mobile = np.flatnonzero(net.alive | net.falling)
        for a in range(len(mobile)):
            for b in range(a + 1, len(mobile)):
                i, j = mobile[a], mobile[b]
                if np.linalg.norm(pos[i] - pos[j]) < 2 * rd and (net.alive[i] or net.alive[j]):
                    st.collision, st.collision_kind = True, "pair"
        if self.scene.gates:
            g = self.scene.gates[0]
            for i in alive_idx:
                rel = pos[i] - g.center
                if abs(np.dot(rel, g.normal)) < 0.3 and abs(np.dot(rel, g.lateral)) < g.half_aperture + 0.4:
                    st.gate_attempted = True
        if len(alive_idx) >= 2:
            lam = lambda2_np(pos[alive_idx], self.cfg.network.comm_beta, self.cfg.network.comm_range)
            st.lambda2_sum += lam
            st.lambda2_low += int(lam < self.cfg.network.lambda_min)
        goals = self.scene.goal + self.scene.slot_offsets
        reached = np.linalg.norm(pos - goals, axis=1) <= self.scene.goal_radius
        if len(alive_idx) > 0 and reached[alive_idx].all() and not st.collision:
            st.success = True
            st.t_goal = net.t
            self.done = True
        if st.collision:
            self.done = True
        if net.t >= self.scene.time_limit:
            st.timeout = True
            self.done = True
        if len(alive_idx) == 0:
            self.done = True

    def mean_lambda2(self) -> float:
        return self.stats.lambda2_sum / max(1, self.stats.steps)
