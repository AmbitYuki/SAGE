from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "sage": "#B2182B", "teacher": "#2B2B2B", "diff_gauss": "#E69F00", "isotropic": "#4292C6", "static": "#2A9D8F",
    "success": "#5B8DB8", "deadlock": "#E3B04B", "collision": "#C0392B", "grid": "#E3E3E3", "ink": "#333333",
}
CYCLE = ["#B2182B", "#4292C6", "#2A9D8F", "#E69F00", "#7B5EA7", "#6AAE75", "#9ECAE1", "#A0A0A0"]


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.4, "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 1.2, "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 130, "axes.prop_cycle": mpl.cycler(color=CYCLE),
    })


def panel_title(ax, tag: str, text: str) -> None:
    ax.set_title(f"({tag}) {text}", loc="left", fontsize=8.5, pad=4)


def save(fig, path: str) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
