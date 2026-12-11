from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import zlib

import numpy as np

from ..config import SAGEConfig
from . import taxonomy as tx
from .obstacles import ObstacleTrack, build_track


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    num_obstacles: Tuple[int, int]
    speed: Tuple[float, float]
    motion_mix: Tuple[float, float, float]
    gate_aperture: Optional[Tuple[float, float]]
    corridor_width: Optional[float]
    start_goal: Tuple[float, float]
    extra_packet_loss: float
    failures: Tuple[int, int]
    open_vocab: bool
    seen_only: bool
    feasible_gate_fraction: float


SCENARIOS: Dict[str, ScenarioSpec] = {
    "S1": ScenarioSpec("S1", (2, 4), (0.8, 2.0), (0.40, 0.35, 0.25), (0.7, 1.1), None, (36.0, 42.0), 0.0, (0, 0), False, True, 0.58),
    "S2": ScenarioSpec("S2", (4, 6), (0.8, 2.5), (0.35, 0.35, 0.30), None, 3.0, (38.0, 44.0), 0.0, (0, 0), False, True, 1.0),
    "S3": ScenarioSpec("S3", (4, 6), (0.8, 2.5), (0.30, 0.35, 0.35), None, 3.0, (38.0, 44.0), 0.0, (0, 0), True, False, 1.0),
    "S4": ScenarioSpec("S4", (2, 4), (0.8, 2.0), (0.40, 0.35, 0.25), (0.7, 1.1), None, (36.0, 42.0), 0.20, (1, 2), False, True, 0.58),
}


@dataclass
class ObstacleSpec:
    uid: int
    cls: int
    radius: float
    track: ObstacleTrack
    blocker: bool = False


@dataclass
class GateSpec:
    center: np.ndarray
    normal: np.ndarray
    lateral: np.ndarray
    half_aperture: float
    post_radius: float = 0.06

    def posts(self) -> np.ndarray:
        return np.stack([self.center + self.half_aperture * self.lateral, self.center - self.half_aperture * self.lateral])


@dataclass
class WallSpec:
    point: np.ndarray
    normal: np.ndarray
    x_min: float
    x_max: float
    lat_axis: Optional[np.ndarray] = None
    lat_min: float = 0.0

    def active(self, p: np.ndarray) -> np.ndarray:
        """Boolean activation of the wall constraint for points p (..., 3)."""
        ok = (p[..., 0] >= self.x_min) & (p[..., 0] <= self.x_max)
        if self.lat_axis is not None:
            ok = ok & (np.abs((p - self.point) @ self.lat_axis) >= self.lat_min)
        return ok


@dataclass
class Scene:
    scenario: str
    seed: int
    num_uav: int
    start: np.ndarray
    slot_offsets: np.ndarray
    goal: np.ndarray
    goal_radius: float
    gates: List[GateSpec]
    walls: List[WallSpec]
    obstacles: List[ObstacleSpec]
    failures: List[Tuple[int, float]]
    extra_packet_loss: float
    gate_feasible: Optional[bool]
    time_limit: float
    open_vocab: bool = False

    def obstacle_positions(self, t: float) -> np.ndarray:
        if not self.obstacles:
            return np.zeros((0, 3))
        return np.stack([o.track.position(t) for o in self.obstacles])

    def obstacle_velocities(self, t: float) -> np.ndarray:
        if not self.obstacles:
            return np.zeros((0, 3))
        return np.stack([o.track.velocity(t) for o in self.obstacles])


def gate_panel(gate: GateSpec, cfg: SAGEConfig) -> WallSpec:
    """Thin panel surrounding the aperture: constrains vehicles on the approach side outside the opening."""
    lat_min = gate.half_aperture - cfg.dynamics.r_d - cfg.safety.delta_est
    return WallSpec(gate.center.copy(), -gate.normal, gate.center[0] - 4.0, gate.center[0] + 0.05, gate.lateral.copy(), lat_min)


def formation_offsets(n: int, spacing: float = 1.0) -> np.ndarray:
    base = np.array(
        [[0.0, 0.0, 0.0], [-0.9, 0.9, 0.0], [-0.9, -0.9, 0.0], [-1.8, 1.8, 0.0], [-1.8, -1.8, 0.0], [-1.8, 0.0, 0.0],
         [-2.7, 0.9, 0.0], [-2.7, -0.9, 0.0]]
    )
    return base[:n] * spacing


class SceneGenerator:
    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg

    def generate(self, scenario: str, seed: int, num_uav: int = 6, overrides: Optional[Dict[str, object]] = None) -> Scene:
        ov = overrides or {}
        spec = SCENARIOS[scenario]
        if "aperture" in ov and spec.gate_aperture is not None:
            spec = replace(spec, gate_aperture=tuple(ov["aperture"]))
        rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(scenario.encode()), seed]))
        alt = self.cfg.dynamics.cruise_altitude
        length = rng.uniform(*spec.start_goal)
        offsets = formation_offsets(num_uav)
        start = np.array([0.0, 0.0, alt])
        goal = np.array([length, 0.0, alt])
        gates: List[GateSpec] = []
        walls: List[WallSpec] = []
        x_c = length * rng.uniform(0.42, 0.55)
        if spec.gate_aperture is not None:
            w = rng.uniform(*spec.gate_aperture)
            gate = GateSpec(np.array([x_c, 0.0, alt]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), float(w))
            gates.append(gate)
            walls.append(gate_panel(gate, self.cfg))
        if spec.corridor_width is not None:
            half = spec.corridor_width / 2
            for sgn in (1.0, -1.0):
                walls.append(
                    WallSpec(np.array([x_c, sgn * half, alt]), np.array([0.0, -sgn, 0.0]), x_c - 5.0, x_c + 5.0)
                )
        n_obs = int(ov["num_obstacles"]) if "num_obstacles" in ov else int(rng.integers(spec.num_obstacles[0], spec.num_obstacles[1] + 1))
        speed_scale = float(ov.get("speed_scale", 1.0))
        gate_feasible = None
        want_feasible = rng.random() < spec.feasible_gate_fraction
        obstacles: List[ObstacleSpec] = []
        classes = self._draw_classes(spec, n_obs, rng)
        kinds = rng.choice(["cv", "curved", "stop_go"], size=n_obs, p=np.array(spec.motion_mix) / sum(spec.motion_mix))
        if "motion" in ov:
            kinds = np.array([str(ov["motion"])] * n_obs)
        blocker_idx = -1
        if spec.gate_aperture is not None and not want_feasible:
            blocker_idx = int(rng.integers(0, n_obs))
        for i in range(n_obs):
            c = classes[i]
            r = tx.sample_radius(c, rng)
            v = tx.sample_speed(c, rng, spec.speed) * speed_scale
            if i == blocker_idx:
                big = [k for k in tx.SEEN_IDX if tx.CLASSES[k].radius[0] >= 0.6]
                c = int(rng.choice(big))
                r = tx.sample_radius(c, rng)
                side = rng.choice([-1.0, 1.0])
                p0 = np.array([x_c + rng.uniform(-1.5, 1.5), side * rng.uniform(5.0, 8.0), alt + rng.uniform(-0.2, 0.2)])
                target = gates[0].center + np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0.0])
                tr = build_track("blocker", p0, 0.0, 0.0, rng, stop_target=target, stop_time=rng.uniform(6.0, 12.0))
                obstacles.append(ObstacleSpec(i, c, r, tr, blocker=True))
                continue
            side = rng.choice([-1.0, 1.0])
            t_cross = rng.uniform(8.0, 24.0)
            x0 = x_c + rng.uniform(-4.0, 4.0)
            z0 = alt + rng.uniform(-0.5, 0.5)
            heading = -side * np.pi / 2 + rng.uniform(-0.25, 0.25)
            dist = v * (1.6 if kinds[i] == "stop_go" else 1.0) * t_cross * (0.62 if kinds[i] == "stop_go" else 1.0)
            p0 = np.array([x0 - dist * np.cos(heading), -dist * np.sin(heading), z0])
            tr = build_track(str(kinds[i]), p0, heading, v, rng)
            obstacles.append(ObstacleSpec(i, c, r, tr))
        failures: List[Tuple[int, float]] = []
        nf = int(rng.integers(spec.failures[0], spec.failures[1] + 1))
        if nf > 0:
            idx = rng.choice(np.arange(1, num_uav), size=min(nf, num_uav - 2), replace=False)
            failures = [(int(j), float(rng.uniform(5.0, 25.0))) for j in idx]
        scene = Scene(
            scenario, seed, num_uav, start, offsets, goal, 1.2, gates, walls, obstacles, failures,
            spec.extra_packet_loss, None, self.cfg.dynamics.time_limit,
        )
        if gates:
            scene.gate_feasible = self.oracle_gate_feasible(scene)
        return scene

    def _draw_classes(self, spec: ScenarioSpec, n: int, rng: np.random.Generator) -> List[int]:
        pool = list(range(tx.NUM_CLASSES)) if spec.open_vocab else list(tx.SEEN_IDX)
        return [int(rng.choice(pool)) for _ in range(n)]

    def oracle_gate_feasible(self, scene: Scene) -> bool:
        """A gate is feasible if a compressed formation can cross at a time with clearance to all obstacles."""
        g = scene.gates[0]
        need = self.cfg.dynamics.r_d + self.cfg.safety.delta_trk
        if g.half_aperture - need < 0.3:
            return False
        t_min = np.linalg.norm(g.center - scene.start) / 1.8
        times = np.arange(t_min, scene.time_limit - 6.0, 0.25)
        for t in times:
            ok = True
            for tau in np.linspace(t - 0.75, t + 0.75, 7):
                for o in scene.obstacles:
                    d = np.linalg.norm(o.track.position(tau) - g.center)
                    if d < o.radius + need + 0.6:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return True
        return False
