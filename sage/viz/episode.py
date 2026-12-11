from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection

from ..eval.recorder import EpisodeRecord
from .style import CYCLE, PALETTE, apply_style, panel_title, save

EVENT_COLORS = {
    "init": "#777777", "calibration_breach": "#C0392B", "time_to_violation": "#4292C6", "membership": "#E69F00",
    "passability": "#2A9D8F", "stall": "#7B5EA7", "periodic": "#BBBBBB", "teacher": "#BBBBBB", "always": "#BBBBBB",
}


def plot_topdown(rec: EpisodeRecord, ax=None, snapshots: int = 4):
    apply_style()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
    sc = rec.scene
    for i in range(rec.uav.shape[1]):
        xy = rec.uav[:, i, :2]
        seg = np.stack([xy[:-1], xy[1:]], axis=1)
        lc = LineCollection(seg, array=rec.t[:-1], cmap="viridis", lw=1.1)
        ax.add_collection(lc)
    for j, o in enumerate(sc.obstacles):
        xy = rec.obstacles[:, j, :2]
        ax.plot(xy[:, 0], xy[:, 1], ls=":", lw=0.7, color=PALETTE["sage"], alpha=0.7)
        for k in np.linspace(0, len(rec.t) - 1, snapshots).astype(int):
            ax.add_patch(Circle(xy[k], o.radius, fc="#F4D9D6", ec=PALETTE["sage"], lw=0.5, alpha=0.5))
    for g in sc.gates:
        for post in g.posts():
            ax.plot(*post[:2], "ks", ms=3.5)
    for w in sc.walls:
        if w.lat_axis is None:
            ax.axhline(w.point[1], color="#555555", lw=0.6)
    ax.plot(*sc.goal[:2], "k*", ms=9)
    allx = rec.uav[:, :, 0]
    ax.set_xlim(allx.min() - 3, sc.goal[0] + 4)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    if own:
        save(fig, "topdown.png")
    return ax


def plot_timeline(rec: EpisodeRecord, path: str, lambda_min: float = 0.5) -> None:
    """Team connectivity, safety margins, filter correction, and planning events along one episode."""
    apply_style()
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 6.0), sharex=True, gridspec_kw={"hspace": 0.28, "height_ratios": [1.0, 1.0, 0.8, 0.5]})
    t = rec.t
    ax = axs[0]
    ax.plot(t, rec.lam2, color=PALETTE["sage"])
    ax.axhline(lambda_min, color=PALETTE["ink"], lw=0.7, ls=":")
    ax.set_ylabel(r"$\lambda_2$")
    panel_title(ax, "a", "Algebraic connectivity")
    ax = axs[1]
    ax.plot(t, rec.clearance, color=PALETTE["isotropic"], label="obstacle surface distance")
    ax.plot(t, rec.pair_clearance - 0.5, color=PALETTE["static"], label="pair margin $\\|p_{ij}\\|-d_s$")
    ax.axhline(0, color=PALETTE["collision"], lw=0.8)
    ax.set_ylabel("margin (m)")
    ax.legend(loc="upper right", ncol=2)
    panel_title(ax, "b", "Safety margins")
    ax = axs[2]
    ax.plot(t, rec.correction, color=PALETTE["diff_gauss"])
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.step(t, rec.tier, where="post", color=PALETTE["ink"], lw=0.8)
    ax2.set_ylim(-0.2, 3.4)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_ylabel("relaxation tier")
    ax.set_ylabel(r"$\max\|a-a^{\mathrm{nom}}\|$")
    panel_title(ax, "c", "Filter correction and relaxation tier")
    ax = axs[3]
    kinds = sorted({k for _, k in rec.events})
    for ti, kind in rec.events:
        ax.vlines(ti, 0, 1, color=EVENT_COLORS.get(kind, "#999999"), lw=0.9)
    handles = [plt.Line2D([], [], color=EVENT_COLORS.get(k, "#999999"), lw=1.5, label=k.replace("_", " ")) for k in kinds]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.4), ncol=max(1, len(handles)), fontsize=6.5)
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    panel_title(ax, "d", "Planning events")
    save(fig, path)
