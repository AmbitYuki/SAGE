from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from ..eval.runner import EpisodeResult
from .style import CYCLE, PALETTE, apply_style, panel_title, save


def coverage_vs_lookahead(results: Sequence[EpisodeResult], path: str, nominal: float = 98.0) -> None:
    apply_style()
    ks = sorted({k for r in results for k in r.coverage})
    mat = np.array([[r.coverage.get(k, np.nan) for k in ks] for r in results]) * 100
    m, s = np.nanmean(mat, 0), np.nanstd(mat, 0)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(ks, m, color=PALETTE["sage"])
    ax.fill_between(ks, m - s, np.minimum(100, m + s), color=PALETTE["sage"], alpha=0.15, lw=0)
    ax.axhline(nominal, color=PALETTE["ink"], lw=0.7, ls=":")
    ax.set_xlabel("lookahead $k$ (forecast steps)")
    ax.set_ylabel("coverage (%)")
    save(fig, path)


def reliability(levels: Sequence[float], cal_scores: np.ndarray, test_scores: np.ndarray, path: str) -> Dict[str, np.ndarray]:
    """Empirical coverage of split-conformal quantiles at several nominal levels, calibrated on ``cal_scores``."""
    apply_style()
    emp = np.array([np.mean(test_scores <= np.quantile(cal_scores, lv)) for lv in levels])
    fig, ax = plt.subplots(figsize=(2.8, 2.6))
    ax.plot([min(levels) * 100, 100], [min(levels) * 100, 100], color=PALETTE["ink"], lw=0.7, ls=":")
    ax.plot(np.array(levels) * 100, emp * 100, marker="o", ms=3.5, color=PALETTE["sage"])
    ax.set_xlabel("nominal level (%)")
    ax.set_ylabel("empirical coverage (%)")
    ax.set_aspect("equal")
    save(fig, path)
    return dict(levels=np.array(levels), empirical=emp)


def group_coverage_heatmap(results: Sequence[EpisodeResult], path: str, k_list: Sequence[int] = (5, 15, 30), groups: Sequence[str] = ("G1", "G2", "G3", "G4")) -> None:
    apply_style()
    mat = np.full((len(groups), len(k_list)), np.nan)
    for gi in range(len(groups)):
        for ki, k in enumerate(k_list):
            vals = [r.group_coverage[(gi, k)] for r in results if (gi, k) in r.group_coverage]
            if vals:
                mat[gi, ki] = 100 * np.mean(vals)
    fig, ax = plt.subplots(figsize=(2.8, 2.2))
    im = ax.imshow(mat, vmin=85, vmax=100, cmap="YlGnBu", aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if mat[i, j] > 96 else PALETTE["ink"])
    ax.set_xticks(range(len(k_list)))
    ax.set_xticklabels([f"k={k}" for k in k_list])
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    save(fig, path)
