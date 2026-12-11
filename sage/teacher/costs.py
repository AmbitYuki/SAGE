from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import SAGEConfig
from ..env.scenarios import GateSpec, Scene, WallSpec


@dataclass
class CostScene:
    """Constants of the shaping cost shared by the MPPI teacher and the Monte-Carlo plan-cost model."""

    goal: torch.Tensor
    slots: torch.Tensor
    posts: torch.Tensor
    post_r: float
    walls: List[WallSpec]
    gate_x: Optional[float]
    gate_w: Optional[float]
    corridor_half: Optional[float]
    corridor_x: Optional[Tuple[float, float]]


def make_cost_scene(scene: Scene) -> CostScene:
    gate = scene.gates[0] if scene.gates else None
    posts = torch.as_tensor(gate.posts(), dtype=torch.float32) if gate else torch.zeros(0, 3)
    corridor = next((w for w in scene.walls if w.lat_axis is None), None)
    return CostScene(
        goal=torch.as_tensor(scene.goal, dtype=torch.float32),
        slots=torch.as_tensor(scene.slot_offsets, dtype=torch.float32),
        posts=posts,
        post_r=gate.post_radius if gate else 0.0,
        walls=scene.walls,
        gate_x=float(gate.center[0]) if gate else None,
        gate_w=float(gate.half_aperture) if gate else None,
        corridor_half=float(abs(corridor.point[1])) if corridor else None,
        corridor_x=(corridor.x_min + 3.0, corridor.x_max - 3.0) if corridor else None,
    )


def formation_targets(cs: CostScene, centroid: torch.Tensor, cfg: SAGEConfig) -> torch.Tensor:
    """Slot offsets compressed laterally when the team approaches a gate or a corridor. centroid: (..., 3)."""
    d, s = cfg.dynamics, cfg.safety
    slots = cs.slots.expand(*centroid.shape[:-1], *cs.slots.shape)
    scale = torch.ones_like(centroid[..., 0])
    lat_max = cs.slots[:, 1].abs().max().clamp_min(1e-3)
    if cs.gate_x is not None:
        room = cs.gate_w - d.r_d - s.delta_trk - 0.25
        near = torch.exp(-0.5 * ((centroid[..., 0] - cs.gate_x) / 3.5) ** 2)
        scale = scale * (1 - near * (1 - torch.clamp(torch.as_tensor(room / lat_max), 0.15, 1.0)))
    if cs.corridor_half is not None and cs.corridor_x is not None:
        room = cs.corridor_half - d.r_d - s.delta_est - 0.25
        lo, hi = cs.corridor_x
        near = torch.sigmoid((centroid[..., 0] - (lo - 3.0)) / 1.0) * torch.sigmoid(((hi + 3.0) - centroid[..., 0]) / 1.0)
        scale = scale * (1 - near * (1 - torch.clamp(torch.as_tensor(room / lat_max), 0.15, 1.0)))
    out = slots.clone()
    out[..., 1] = out[..., 1] * scale.unsqueeze(-1)
    return out


def barrier(dist: torch.Tensor, limit: torch.Tensor | float, width: float = 0.12) -> torch.Tensor:
    return F.softplus((limit - dist) / width) * width


def plan_cost(
    pos: torch.Tensor,
    cs: CostScene,
    obs_pos: torch.Tensor,
    obs_rad: torch.Tensor,
    cfg: SAGEConfig,
    teacher: bool = True,
    clear_margin: Optional[float] = None,
    reduce: bool = True,
) -> torch.Tensor:
    """Shaping cost of position rollouts pos (K, N, H, 3) against obstacle futures obs_pos (K or 1, E, H, 3)."""
    tc, d = cfg.teacher, cfg.dynamics
    margin = tc.clear_margin if clear_margin is None else clear_margin
    k, n, h, _ = pos.shape
    centroid = pos.mean(1)
    goal_c = cs.goal + cs.slots.mean(0)
    goal_d = (centroid - goal_c).norm(dim=-1)
    c_goal = tc.w_goal * (goal_d.sum(-1) * cfg.planner.dt_p + 4.0 * goal_d[:, -1])
    tgt = formation_targets(cs, centroid, cfg).permute(0, 2, 1, 3)
    form_err = (pos - centroid.unsqueeze(1) - tgt).pow(2).sum(-1)
    c_form = tc.w_form * form_err.mean(1).sum(-1) * cfg.planner.dt_p
    c = c_goal + c_form
    if obs_pos.shape[1] > 0:
        dist = (pos.unsqueeze(2) - obs_pos.unsqueeze(1)).norm(dim=-1)
        lim = (obs_rad + d.r_d + margin).view(1, 1, -1, 1) if obs_rad.dim() == 1 else (obs_rad + d.r_d + margin).unsqueeze(0).unsqueeze(0)
        c = c + tc.w_clear * barrier(dist, lim).sum((1, 2, 3)) * cfg.planner.dt_p
    if cs.posts.shape[0] > 0:
        dist = (pos.unsqueeze(2) - cs.posts.view(1, 1, -1, 1, 3)).norm(dim=-1)
        c = c + tc.w_clear * barrier(dist, cs.post_r + d.r_d + 0.25).sum((1, 2, 3)) * cfg.planner.dt_p
    if n > 1:
        pd = (pos.unsqueeze(1) - pos.unsqueeze(2)).norm(dim=-1)
        iu = torch.triu_indices(n, n, 1)
        c = c + tc.w_clear * barrier(pd[:, iu[0], iu[1]], d.d_s + 0.3).sum((1, 2)) * cfg.planner.dt_p
    for w in cs.walls:
        nrm = torch.as_tensor(w.normal, dtype=pos.dtype)
        pt = torch.as_tensor(w.point, dtype=pos.dtype)
        dist = ((pos - pt) * nrm).sum(-1)
        active = ((pos[..., 0] > w.x_min) & (pos[..., 0] < w.x_max)).to(pos.dtype)
        if w.lat_axis is not None:
            lat = ((pos - pt) * torch.as_tensor(w.lat_axis, dtype=pos.dtype)).sum(-1).abs()
            active = active * torch.sigmoid((lat - w.lat_min) / 0.08)
        c = c + tc.w_clear * (barrier(dist, d.r_d + 0.3) * active).sum((1, 2)) * cfg.planner.dt_p
    return c
