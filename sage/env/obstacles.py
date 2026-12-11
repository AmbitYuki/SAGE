from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

MOTION_KINDS = ("cv", "curved", "stop_go", "random_walk", "blocker")
_TABLE_DT = 0.02
_TABLE_T = 80.0


@dataclass
class ObstacleTrack:
    kind: str
    times: np.ndarray
    pos: np.ndarray

    def position(self, t: float | np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        tc = np.clip(t, 0.0, self.times[-1])
        return np.stack([np.interp(tc, self.times, self.pos[:, k]) for k in range(3)], axis=-1)

    def velocity(self, t: float | np.ndarray, h: float = 0.02) -> np.ndarray:
        return (self.position(np.asarray(t) + h) - self.position(np.asarray(t) - h)) / (2 * h)

    def acceleration(self, t: float | np.ndarray, h: float = 0.05) -> np.ndarray:
        return (self.position(np.asarray(t) + h) - 2 * self.position(t) + self.position(np.asarray(t) - h)) / h ** 2


def _integrate(heading: np.ndarray, speed: np.ndarray, p0: np.ndarray, vz: float = 0.0) -> np.ndarray:
    vx = speed * np.cos(heading)
    vy = speed * np.sin(heading)
    vel = np.stack([vx, vy, np.full_like(vx, vz)], axis=-1)
    steps = np.concatenate([np.zeros((1, 3)), np.cumsum(vel[:-1] * _TABLE_DT, axis=0)], axis=0)
    return p0 + steps


def build_track(
    kind: str,
    p0: np.ndarray,
    heading: float,
    speed: float,
    rng: np.random.Generator,
    turn_rate: Optional[float] = None,
    stop_target: Optional[np.ndarray] = None,
    stop_time: Optional[float] = None,
) -> ObstacleTrack:
    times = np.arange(0.0, _TABLE_T + _TABLE_DT, _TABLE_DT)
    n = len(times)
    p0 = np.asarray(p0, dtype=np.float64)
    if kind == "cv":
        hd = np.full(n, heading)
        sp = np.full(n, speed)
        pos = _integrate(hd, sp, p0)
    elif kind == "curved":
        w = turn_rate if turn_rate is not None else rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.25)
        hd = heading + w * times
        sp = np.full(n, speed)
        pos = _integrate(hd, sp, p0)
    elif kind == "random_walk":
        steps = rng.normal(0.0, 0.35 * np.sqrt(_TABLE_DT), n)
        hd = heading + np.cumsum(steps)
        sp = np.full(n, speed)
        pos = _integrate(hd, sp, p0)
    elif kind == "stop_go":
        go = rng.uniform(1.5, 3.5)
        stop = rng.uniform(1.0, 2.5)
        phase = rng.uniform(0, go + stop)
        cyc = (times + phase) % (go + stop)
        ramp = 0.4
        prof = np.clip(np.minimum(cyc, go - cyc) / ramp, 0.0, 1.0) * (cyc < go)
        hd = np.full(n, heading)
        sp = speed * 1.6 * prof
        pos = _integrate(hd, sp, p0)
    elif kind == "blocker":
        assert stop_target is not None and stop_time is not None
        path = np.asarray(stop_target, dtype=np.float64) - p0
        s = np.clip(times / stop_time, 0.0, 1.0)
        s = s * s * (3 - 2 * s)
        pos = p0 + s[:, None] * path
    else:
        raise ValueError(kind)
    return ObstacleTrack(kind=kind, times=times, pos=pos)
