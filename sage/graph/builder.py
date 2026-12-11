from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from ..calibration.margins import MarginSet
from ..config import SAGEConfig
from ..env import taxonomy as tx
from ..env.simulator import Observation
from ..utils.geometry import FormationFrame, unit
from .connectivity import lambda2_np

UAV, OBS, GATE, ZONE, GOAL = range(5)
COMM, RISK, AFFORD, TASK = range(4)
NUM_NODE_TYPES = 5
NUM_RELATIONS = 8
NODE_FEAT_DIM = 16
EDGE_FEAT_DIM = 7
RAW_DIMS = {UAV: 16, OBS: 8, GATE: 7, ZONE: 10, GOAL: 7}


class Layout:
    """Fixed slot layout of a graph snapshot: [uav | obstacle | gate | zone | goal]."""

    def __init__(self, n_uav: int, n_obs: int, n_gate: int, n_zone: int):
        self.n_uav, self.n_obs, self.n_gate, self.n_zone = n_uav, n_obs, n_gate, n_zone
        self.uav = np.arange(n_uav)
        self.obs = n_uav + np.arange(n_obs)
        self.gate = n_uav + n_obs + np.arange(n_gate)
        self.zone = n_uav + n_obs + n_gate + np.arange(n_zone)
        self.goal = n_uav + n_obs + n_gate + n_zone
        self.size = self.goal + 1
        types = np.concatenate(
            [np.full(n_uav, UAV), np.full(n_obs, OBS), np.full(n_gate, GATE), np.full(n_zone, ZONE), [GOAL]]
        )
        self.types = types.astype(np.int64)

    @classmethod
    def from_config(cls, cfg: SAGEConfig) -> "Layout":
        e = cfg.encoder
        return cls(e.max_uav, e.max_obs, e.max_gate, e.max_zone)


@dataclass
class GraphSnapshot:
    t: float
    node_feat: np.ndarray
    node_type: np.ndarray
    node_mask: np.ndarray
    post: np.ndarray
    rel: np.ndarray
    edge_feat: np.ndarray
    anchor: np.ndarray
    anchor_vel: np.ndarray
    uid: np.ndarray
    uav_local: np.ndarray
    lam2: float
    n_alive: int
    n0: int
    center: np.ndarray
    psi: float
    elapsed: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def copy(self) -> "GraphSnapshot":
        return GraphSnapshot(
            self.t, self.node_feat.copy(), self.node_type.copy(), self.node_mask.copy(), self.post.copy(), self.rel.copy(),
            self.edge_feat.copy(), self.anchor.copy(), self.anchor_vel.copy(), self.uid.copy(), self.uav_local.copy(),
            self.lam2, self.n_alive, self.n0, self.center.copy(), self.psi, self.elapsed.copy(),
        )


class GraphBuilder:
    def __init__(self, cfg: SAGEConfig):
        self.cfg = cfg
        self.layout = Layout.from_config(cfg)

    def build(self, obs: Observation, margins: Optional[MarginSet], frame: Optional[FormationFrame] = None, delta_e: Optional[Dict[int, float]] = None) -> GraphSnapshot:
        cfg, lay = self.cfg, self.layout
        s_cfg, n_cfg = cfg.safety, cfg.network
        n0 = obs.num_uav0
        frame = frame or FormationFrame.from_state(obs.uav_pos, obs.alive, obs.goal)
        v = lay.size
        feat = np.zeros((v, NODE_FEAT_DIM), dtype=np.float32)
        mask = np.zeros(v, dtype=bool)
        post = np.zeros((v, tx.NUM_CLASSES), dtype=np.float32)
        rel = np.full((v, v), -1, dtype=np.int8)
        efeat = np.zeros((v, v, EDGE_FEAT_DIM), dtype=np.float32)
        anchor = np.zeros((v, 3), dtype=np.float32)
        anchor_vel = np.zeros((v, 3), dtype=np.float32)
        uid = np.full(v, -1, dtype=np.int64)
        elapsed = np.zeros(v, dtype=np.float32)
        n_alive = int(obs.alive.sum())
        pl = frame.to_local(obs.uav_pos)
        vl = frame.vec_to_local(obs.uav_vel)
        cl = frame.vec_to_local(obs.prev_cmd)
        goal_l = frame.to_local(obs.goal)
        for i in range(min(n0, lay.n_uav)):
            if not obs.alive[i]:
                continue
            node = lay.uav[i]
            mask[node] = True
            slot = np.zeros(4, dtype=np.float32)
            slot[i % 4] = 1.0
            age = float(np.max(obs.msg_age[i][obs.zeta[i]])) if obs.zeta[i].any() else n_cfg.max_message_age
            feat[node, :16] = np.concatenate([pl[i], vl[i], cl[i], [1.0], slot, [age / n_cfg.max_message_age], [n_alive / n0]])
            anchor[node] = pl[i]
            anchor_vel[node] = vl[i]
            elapsed[node] = age
        for j, o in enumerate(obs.obstacles[: lay.n_obs]):
            node = lay.obs[j]
            mask[node] = True
            p, vv = frame.to_local(o.pos), frame.vec_to_local(o.vel)
            feat[node, :8] = np.concatenate([p, vv, [o.radius], [min(o.age, 2.0)]])
            post[node] = o.posterior
            anchor[node] = p
            anchor_vel[node] = vv
            uid[node] = o.uid
        for j, g in enumerate(obs.gates[: lay.n_gate]):
            node = lay.gate[j]
            mask[node] = True
            feat[node, :7] = np.concatenate([frame.to_local(g.center), frame.vec_to_local(g.normal), [g.half_aperture]])
            anchor[node] = frame.to_local(g.center)
        node = lay.goal
        mask[node] = True
        feat[node, :7] = np.concatenate([goal_l, [obs.goal_radius], np.zeros(3)])
        anchor[node] = goal_l

        def add(u, w, r, f):
            rel[u, w] = r
            efeat[u, w, : len(f)] = f

        for a in range(min(n0, lay.n_uav)):
            if not obs.alive[a]:
                continue
            ua = lay.uav[a]
            for b in range(a + 1, min(n0, lay.n_uav)):
                if not (obs.alive[b] and obs.zeta[a, b]):
                    continue
                ub = lay.uav[b]
                d = float(np.linalg.norm(pl[a] - pl[b]))
                brg = unit(pl[b] - pl[a])
                age = float(obs.msg_age[a, b]) / n_cfg.max_message_age
                add(ua, ub, COMM, np.concatenate([[d / n_cfg.comm_range], brg, [age], [1.0]]))
                add(ub, ua, COMM + 4, np.concatenate([[d / n_cfg.comm_range], -brg, [age], [1.0]]))
        for j, o in enumerate(obs.obstacles[: lay.n_obs]):
            un = lay.obs[j]
            po, vo = frame.to_local(o.pos), frame.vec_to_local(o.vel)
            for i in range(min(n0, lay.n_uav)):
                if not obs.alive[i]:
                    continue
                d = float(np.linalg.norm(pl[i] - po))
                if d > n_cfg.risk_activation:
                    continue
                brg = unit(po - pl[i])
                ddot = float(np.dot(pl[i] - po, vl[i] - vo) / max(d, 1e-6))
                tc = d / max(-ddot, s_cfg.eps0)
                b = float(margins.b_cert[i, j]) if margins is not None and j < margins.b_cert.shape[1] else 0.0
                f = np.concatenate([[d / n_cfg.risk_activation], brg, [ddot / 4.0], [min(tc, s_cfg.t_max) / s_cfg.t_max], [np.clip(b / s_cfg.b_ref, -3.0, 3.0)]])
                add(un, lay.uav[i], RISK, f)
                f_inv = f.copy()
                f_inv[1:4] = -brg
                add(lay.uav[i], un, RISK + 4, f_inv)
        for j, g in enumerate(obs.gates[: lay.n_gate]):
            ng = lay.gate[j]
            m = float(margins.gate_margin[j]) if margins is not None and j < len(margins.gate_margin) else 0.0
            st = int(margins.gate_state[j]) if margins is not None and j < len(margins.gate_state) else 0
            oh = np.zeros(3)
            oh[st] = 1.0
            for i in range(min(n0, lay.n_uav)):
                if not obs.alive[i]:
                    continue
                rel_p = obs.uav_pos[i] - g.center
                lat = float(np.dot(rel_p, g.lateral)) / max(g.half_aperture, 1e-3)
                lon = float(np.dot(rel_p, g.normal)) / 10.0
                f = np.concatenate([[np.clip(m / s_cfg.m_ref, -1.0, 1.0)], [lat], [lon], oh])
                add(ng, lay.uav[i], AFFORD, f)
                add(lay.uav[i], ng, AFFORD + 4, f)
        speed_des = 1.5
        for i in range(min(n0, lay.n_uav)):
            if not obs.alive[i]:
                continue
            slot_err = frame.to_local(obs.goal + obs.slot_offsets[i]) - pl[i]
            gd = float(np.linalg.norm(slot_err))
            ratio = float(np.linalg.norm(vl[i]) / speed_des)
            f = np.concatenate([slot_err / 10.0, [gd / 40.0], [ratio]])
            add(lay.goal, lay.uav[i], TASK, f)
            add(lay.uav[i], lay.goal, TASK + 4, f)
        alive_idx = np.flatnonzero(obs.alive[: lay.n_uav])
        lam2 = lambda2_np(obs.uav_pos[alive_idx], n_cfg.comm_beta, n_cfg.comm_range) if len(alive_idx) >= 2 else 0.0
        uav_local = np.zeros((lay.n_uav, 3), dtype=np.float32)
        uav_local[: len(pl[: lay.n_uav])] = pl[: lay.n_uav]
        return GraphSnapshot(obs.t, feat, lay.types.copy(), mask, post, rel, efeat, anchor, anchor_vel, uid, uav_local, lam2, n_alive, n0, frame.center.copy(), frame.psi, elapsed)

    def augment(self, snap: GraphSnapshot, rng: np.random.Generator, node_p: float, link_p: float, keep_min: int = 2) -> GraphSnapshot:
        """Random node deletion and communication-edge dropout used in training (Section III-A)."""
        out = snap.copy()
        lay = self.layout
        uav_nodes = [n for n in lay.uav if out.node_mask[n]]
        n_drop = min(int(round(node_p * len(uav_nodes))), max(0, len(uav_nodes) - keep_min))
        if n_drop > 0:
            for n in rng.choice(uav_nodes, size=n_drop, replace=False):
                out.node_mask[n] = False
                out.rel[n, :] = -1
                out.rel[:, n] = -1
        comm = np.argwhere((out.rel == COMM) | (out.rel == COMM + 4))
        for u, w in comm:
            if u < w and rng.random() < link_p:
                out.rel[u, w] = -1
                out.rel[w, u] = -1
        alive = [n for n in lay.uav if out.node_mask[n]]
        out.n_alive = len(alive)
        if len(alive) >= 2:
            world = out.uav_local[alive]
            out.lam2 = lambda2_np(world, self.cfg.network.comm_beta, self.cfg.network.comm_range)
        else:
            out.lam2 = 0.0
        return out


def collate(snaps: Sequence[GraphSnapshot], device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    def t(x, dtype=None):
        return torch.as_tensor(np.stack(x), dtype=dtype, device=device)

    return dict(
        node_feat=t([s.node_feat for s in snaps], torch.float32),
        node_type=t([s.node_type for s in snaps], torch.long),
        node_mask=t([s.node_mask for s in snaps], torch.bool),
        post=t([s.post for s in snaps], torch.float32),
        rel=t([s.rel for s in snaps], torch.long),
        edge_feat=t([s.edge_feat for s in snaps], torch.float32),
        anchor=t([s.anchor for s in snaps], torch.float32),
        anchor_vel=t([s.anchor_vel for s in snaps], torch.float32),
        lam2=torch.as_tensor([s.lam2 for s in snaps], dtype=torch.float32, device=device),
        n_ratio=torch.as_tensor([s.n_alive / max(s.n0, 1) for s in snaps], dtype=torch.float32, device=device),
        elapsed=t([s.elapsed for s in snaps], torch.float32),
        time=torch.as_tensor([s.t for s in snaps], dtype=torch.float32, device=device),
    )
