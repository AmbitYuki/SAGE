from __future__ import annotations

from typing import Tuple

import numpy as np

from ..config import SAGEConfig
from .scenarios import Scene


class QuadNetwork:
    """Point-mass quadrotor team with bounded wind, vehicle failures and stochastic links (Eq. 1 and the link model)."""

    def __init__(self, cfg: SAGEConfig, scene: Scene, rng: np.random.Generator):
        self.cfg = cfg
        self.scene = scene
        self.rng = rng
        n = scene.num_uav
        self.n = n
        self.pos = scene.start + scene.slot_offsets
        self.vel = np.zeros((n, 3))
        self.alive = np.ones(n, dtype=bool)
        self.falling = np.zeros(n, dtype=bool)
        self.wind = np.zeros((n, 3))
        self.t = 0.0
        self.last_msg = np.zeros((n, n))
        self.zeta = np.zeros((n, n), dtype=bool)

    def _wind_step(self, dt: float) -> None:
        d, rb = self.cfg.dynamics, self.cfg.robustness
        decay = np.exp(-dt / d.wind_tau)
        drive = np.sqrt(1.0 - decay ** 2) * d.wind_std * rb.wind_scale * rb.disturbance_scale * self.rng.standard_normal(self.wind.shape)
        self.wind = decay * self.wind + drive
        bound = d.d_bar * rb.disturbance_scale
        nrm = np.linalg.norm(self.wind, axis=1, keepdims=True)
        self.wind = np.where(nrm > bound, self.wind * bound / np.maximum(nrm, 1e-9), self.wind)

    def step(self, accel: np.ndarray) -> None:
        d = self.cfg.dynamics
        sub = d.physics_substeps
        h = d.dt / sub
        for _ in range(sub):
            self._wind_step(h)
            a = np.clip(accel, -d.a_max, d.a_max)
            a_eff = np.where(self.alive[:, None], a + self.wind, 0.0)
            a_eff[self.falling] = np.array([0.0, 0.0, -d.gravity])
            self.vel = self.vel + a_eff * h
            self.pos = self.pos + self.vel * h
            ground = self.falling & (self.pos[:, 2] <= 0.0)
            self.pos[ground, 2] = 0.0
            self.vel[ground] = 0.0
            self.falling &= ~ground
        self.t += d.dt
        for j, tf in self.scene.failures:
            if self.alive[j] and self.t >= tf:
                self.alive[j] = False
                self.falling[j] = True
        self._sample_links()

    def link_weights(self) -> np.ndarray:
        net = self.cfg.network
        dist = np.linalg.norm(self.pos[:, None] - self.pos[None], axis=-1)
        w = 1.0 / (1.0 + np.exp(-net.comm_beta * (net.comm_range - dist)))
        np.fill_diagonal(w, 0.0)
        mask = self.alive[:, None] & self.alive[None]
        return w * mask

    def _sample_links(self) -> None:
        w = self.link_weights()
        draw = self.rng.random(w.shape)
        z = np.triu(draw < w, 1)
        loss = min(0.95, self.scene.extra_packet_loss + self.cfg.robustness.packet_loss)
        if loss > 0:
            z &= self.rng.random(w.shape) >= loss
        z = z | z.T
        self.zeta = z
        self.last_msg = np.where(z, self.t, self.last_msg)

    def message_age(self) -> np.ndarray:
        return np.clip(self.t - self.last_msg, 0.0, self.cfg.network.max_message_age)

    def reset_links(self) -> None:
        self._sample_links()
