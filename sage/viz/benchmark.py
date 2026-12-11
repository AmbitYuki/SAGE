from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from ..eval.protocols import Records
from ..eval.runner import EpisodeResult
from ..eval.stats import clopper_pearson
from .style import CYCLE, PALETTE, apply_style, panel_title, save


def outcome_bars(records: Records, scenario: str, path: str, order: Optional[Sequence[str]] = None) -> None:
    """Stacked success / deadlock / collision shares with exact 95% intervals on the success rate."""
    apply_style()
    keys = [k for k in records if k[2] == scenario]
    if order:
        keys = [k for name in order for k in keys if k[1] == name]
    fig, ax = plt.subplots(figsize=(max(4.5, 0.55 * len(keys) + 1.5), 2.8))
    for i, key in enumerate(keys):
        res: List[EpisodeResult] = records[key]
        n = len(res)
        s = sum(r.stats.success for r in res)
        c = sum(r.stats.collision for r in res)
        d = n - s - c
        ax.bar(i, 100 * s / n, color=PALETTE["success"], width=0.65)
        ax.bar(i, 100 * d / n, bottom=100 * s / n, color=PALETTE["deadlock"], width=0.65)
        ax.bar(i, 100 * c / n, bottom=100 * (s + d) / n, color=PALETTE["collision"], width=0.65)
        lo, hi = clopper_pearson(s, n)
        ax.plot([i, i], [100 * lo, 100 * hi], color="k", lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k[1].replace("_", "\n") for k in keys], fontsize=6.5)
    ax.set_ylabel("episodes (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PALETTE[k]) for k in ("success", "deadlock", "collision")], labels=["success", "deadlock", "collision"],
              loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    save(fig, path)


def delta_heatmap(table: Dict[str, Dict[str, Dict[str, float]]], metric: str, reference: str, path: str, cmap: str = "RdBu") -> None:
    """Change of ``metric`` of every condition relative to ``reference`` for every scenario."""
    apply_style()
    names = [n for n in table if n != reference]
    scens = sorted(table[reference])
    data = np.array([[table[n].get(s, {}).get(metric, np.nan) - table[reference][s][metric] for s in scens] for n in names])
    fig, ax = plt.subplots(figsize=(1.2 + 0.7 * len(scens), 0.35 * len(names) + 1.0))
    vmax = np.nanmax(np.abs(data)) or 1.0
    im = ax.imshow(data, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:+.1f}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(len(scens)))
    ax.set_xticklabels(scens)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n.split(":")[-1].replace("_", " ") for n in names], fontsize=6.5)
    ax.grid(False)
    ax.set_title(f"change of {metric} vs. {reference.split(':')[-1]}", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    save(fig, path)


def sweep_lines(table: Dict[str, Dict[str, Dict[str, float]]], scenario: str, metrics: Sequence[str], x_labels: Sequence[str], path: str) -> None:
    """Metrics versus an ordered list of conditions (e.g. team size or disturbance scale)."""
    apply_style()
    fig, axs = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 2.3))
    axs = np.atleast_1d(axs)
    names = list(table)
    for ax, m in zip(axs, metrics):
        ax.plot(range(len(names)), [table[n][scenario].get(m, np.nan) for n in names], marker="o", ms=3.5, color=PALETTE["sage"])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(x_labels, fontsize=6.5, rotation=30)
        ax.set_ylabel(m.replace("_", " "))
    save(fig, path)
