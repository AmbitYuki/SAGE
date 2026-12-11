from __future__ import annotations

import copy
from dataclasses import replace
from typing import List

import numpy as np

from ..config import ShiftConfig
from . import taxonomy as tx
from .obstacles import ObstacleTrack
from .scenarios import ObstacleSpec, Scene

SHIFT_KINDS = ("none", "speed", "stop_go", "noise", "unseen_class", "speed_noise")


def _time_index(track: ObstacleTrack, t0: float) -> int:
    return int(np.searchsorted(track.times, t0))


def _speed(track: ObstacleTrack, t0: float, scale: float) -> ObstacleTrack:
    i0 = _time_index(track, t0)
    pos = track.pos.copy()
    base = pos[i0].copy()
    t = track.times
    src = t0 + scale * (t[i0:] - t0)
    for k in range(3):
        pos[i0:, k] = np.interp(np.minimum(src, t[-1]), t, track.pos[:, k])
    pos[i0:] = pos[i0:]
    return ObstacleTrack(track.kind, track.times, pos)


def _stop_go(track: ObstacleTrack, t0: float, rng: np.random.Generator) -> ObstacleTrack:
    i0 = _time_index(track, t0)
    dt = float(track.times[1] - track.times[0])
    vel = np.gradient(track.pos, dt, axis=0)
    go, stop = rng.uniform(1.2, 2.5), rng.uniform(0.8, 2.0)
    phase = rng.uniform(0.0, go + stop)
    cyc = (track.times + phase) % (go + stop)
    gate = np.clip(np.minimum(cyc, go - cyc) / 0.4, 0.0, 1.0) * (cyc < go)
    gate[:i0] = 1.0
    vel = vel * gate[:, None]
    pos = track.pos[0] + np.concatenate([np.zeros((1, 3)), np.cumsum(vel[:-1] * dt, axis=0)], axis=0)
    pos[:i0] = track.pos[:i0]
    pos[i0:] += track.pos[i0] - pos[i0]
    return ObstacleTrack("stop_go", track.times, pos)


def _noise(track: ObstacleTrack, t0: float, sigma_a: float, rng: np.random.Generator) -> ObstacleTrack:
    i0 = _time_index(track, t0)
    dt = float(track.times[1] - track.times[0])
    n = len(track.times) - i0
    decay = np.exp(-dt / 1.0)
    a = np.zeros((n, 3))
    for k in range(1, n):
        a[k] = decay * a[k - 1] + np.sqrt(1 - decay ** 2) * sigma_a * rng.standard_normal(3)
    v = np.cumsum(a, axis=0) * dt
    d = np.cumsum(v, axis=0) * dt
    pos = track.pos.copy()
    pos[i0:] += d
    return ObstacleTrack(track.kind, track.times, pos)


def apply_shift(scene: Scene, shift: ShiftConfig, seed: int = 0) -> Scene:
    """Return a copy of ``scene`` whose obstacle population changes at ``shift.time`` (Section IV-C protocol)."""
    if shift.kind == "none":
        return scene
    if shift.kind not in SHIFT_KINDS:
        raise ValueError(f"unknown shift kind {shift.kind}")
    rng = np.random.default_rng(np.random.SeedSequence([scene.seed, seed, 4242]))
    out = copy.copy(scene)
    sigma_a = shift.accel_noise if shift.accel_noise > 0 else 0.45 * max(shift.noise_scale - 1.0, 0.0)
    obstacles: List[ObstacleSpec] = []
    for o in scene.obstacles:
        track, cls, radius = o.track, o.cls, o.radius
        if o.blocker:
            obstacles.append(o)
            continue
        if shift.kind in ("speed", "speed_noise"):
            track = _speed(track, shift.time, shift.speed_scale)
        if shift.kind == "stop_go":
            track = _stop_go(track, shift.time, rng)
        if shift.kind in ("noise", "speed_noise"):
            track = _noise(track, shift.time, sigma_a, rng)
        if shift.kind == "unseen_class":
            cls = int(rng.choice(tx.HELD_OUT_IDX))
            radius = tx.sample_radius(cls, rng)
        obstacles.append(replace(o, cls=cls, radius=radius, track=track))
    out.obstacles = obstacles
    out.open_vocab = scene.open_vocab or shift.kind == "unseen_class"
    return out
