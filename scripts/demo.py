#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sage.agents.factory import load_calibration, make_agent
from sage.config import SAGEConfig
from sage.env.scenarios import SceneGenerator
from sage.eval.runner import run_episode
from sage.models.system import SAGEModels


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one episode and plot the top-down trajectories")
    ap.add_argument("--agent", default="teacher", choices=["sage", "diff_gauss", "teacher"])
    ap.add_argument("--run", default=None, help="run directory with models.pt (required for sage agents)")
    ap.add_argument("--scenario", default="S1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uav", type=int, default=6)
    ap.add_argument("--out", default="episode.png")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    models, cal = None, None
    if args.agent != "teacher":
        run = Path(args.run)
        models = SAGEModels.load(str(run / "models.pt"), args.device)
        cfg = models.cfg
        cal = load_calibration(str(run / "calibration.pkl")) if (run / "calibration.pkl").exists() else None
    else:
        cfg = SAGEConfig()
    scene = SceneGenerator(cfg).generate(args.scenario, args.seed, args.uav)
    agent = make_agent(args.agent, cfg, models, cal, args.device)
    trace = {"t": [], "uav": [], "obs": [], "lam2": []}

    def cb(sim, obs, info):
        trace["t"].append(sim.t)
        trace["uav"].append(sim.net.pos.copy())
        trace["obs"].append(scene.obstacle_positions(sim.t))
        trace["lam2"].append(info.lam2)

    res = run_episode(cfg, agent, scene, args.seed, callback=cb)
    st = res.stats
    print(f"outcome={st.outcome} t_goal={st.t_goal:.1f} min_clearance={st.min_clearance:.2f} mean_lambda2={res.mean_lambda2:.2f} "
          f"events={res.plan_events} tiers={res.tier_counts.tolist()}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    uav = np.stack(trace["uav"])
    obs = np.stack(trace["obs"]) if scene.obstacles else np.zeros((len(uav), 0, 3))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for i in range(uav.shape[1]):
        ax.plot(uav[:, i, 0], uav[:, i, 1], lw=1.0, label=f"UAV {i}")
    for j, o in enumerate(scene.obstacles):
        ax.plot(obs[:, j, 0], obs[:, j, 1], ls="--", lw=0.8, color="#B2182B")
        ax.add_patch(Circle(obs[len(obs) // 2, j, :2], o.radius, fc="#F4D9D6", ec="#B2182B", alpha=0.5))
    for g in scene.gates:
        for post in g.posts():
            ax.plot(*post[:2], "ks", ms=4)
    for w in scene.walls:
        if w.lat_axis is None:
            ax.axhline(w.point[1], xmin=0, xmax=1, color="#555", lw=0.6)
    ax.plot(*scene.goal[:2], "k*", ms=10)
    ax.set_xlim(uav[:, :, 0].min() - 3, scene.goal[0] + 4)
    ax.set_ylim(-9, 9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{args.agent} on {args.scenario} (seed {args.seed}): {st.outcome}")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
