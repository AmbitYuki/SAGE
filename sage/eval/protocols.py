from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agents.factory import make_agent
from ..config import SAGEConfig
from ..config_io import apply_overrides
from ..env.scenarios import SceneGenerator
from ..models.system import SAGEModels
from .metrics import format_summary, summarize
from .runner import EpisodeResult, run_episode
from .stats import mcnemar_exact, paired_bootstrap


@dataclass
class Variant:
    """One evaluation condition: config overrides, scene overrides, and team size."""

    name: str
    overrides: List[str] = field(default_factory=list)
    scene: Dict[str, object] = field(default_factory=dict)
    num_uav: int = 6
    needs_retraining: bool = False


Records = Dict[Tuple[str, str, str], List[EpisodeResult]]


def run_variants(
    cfg: SAGEConfig,
    variants: Sequence[Variant],
    scenarios: Sequence[str],
    seeds: Sequence[int],
    method: str = "sage",
    models: Optional[SAGEModels] = None,
    calibration=None,
    device: str = "cpu",
    verbose: bool = True,
    skip_retraining: bool = True,
) -> Records:
    records: Records = {}
    for v in variants:
        if v.needs_retraining and skip_retraining:
            continue
        vcfg = apply_overrides(cfg.copy(), v.overrides)
        n_obs = int(v.scene.get("num_obstacles", 0))
        if n_obs > vcfg.encoder.max_obs:
            vcfg.encoder.max_obs = n_obs
        agent = make_agent(method, vcfg, models, calibration, device)
        gen = SceneGenerator(vcfg)
        for scen in scenarios:
            res = []
            for s in seeds:
                scene = gen.generate(scen, s, v.num_uav, overrides=v.scene or None)
                res.append(run_episode(vcfg, agent, scene, seed=s))
            records[(method, v.name, scen)] = res
            if verbose:
                print(format_summary(f"{method}/{v.name}/{scen}", summarize(res)), flush=True)
    return records


def records_to_table(records: Records) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (method, name, scen), res in records.items():
        out.setdefault(f"{method}:{name}", {})[scen] = summarize(res)
    return out


def paired_comparison(records: Records, reference: Tuple[str, str], scenarios: Sequence[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Paired tests of every condition against ``reference`` = (method, variant) on matched seeds.

    ``delta_success`` is the change of the success rate of the condition relative to the reference, in points.
    """
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (method, name, scen), res in records.items():
        if (method, name) == reference or scen not in scenarios:
            continue
        ref = records.get((reference[0], reference[1], scen))
        if not ref or len(ref) != len(res):
            continue
        a = np.array([r.stats.success for r in ref], dtype=float)
        b = np.array([r.stats.success for r in res], dtype=float)
        pb = paired_bootstrap(b * 100, a * 100)
        out.setdefault(f"{method}:{name}", {})[scen] = dict(
            delta_success=pb["diff"], lo=pb["lo"], hi=pb["hi"], p_boot=pb["p"], p_mcnemar=mcnemar_exact(a > 0, b > 0)
        )
    return out


def ablation_variants() -> List[Variant]:
    return [
        Variant("full"),
        Variant("no_semantic_increment", ["ablation.semantic_increment=false"]),
        Variant("isotropic_radius", ["ablation.region=isotropic"]),
        Variant("gaussian_region", ["ablation.conformal=false"]),
        Variant("no_connectivity_row", ["ablation.connectivity_row=false"]),
        Variant("periodic_trigger", ["ablation.trigger=periodic"]),
        Variant("always_replan", ["ablation.trigger=always"]),
        Variant("single_strategy", ["ablation.single_strategy=true"]),
        Variant("no_projection", ["ablation.projection=false"]),
        Variant("no_barrier_guidance", ["ablation.barrier_guidance=false"]),
        Variant("mean_selection", ["ablation.selection=mean"]),
        Variant("no_warm_start", ["ablation.warm_start=false"]),
    ]


def encoder_variants() -> List[Variant]:
    """Encoder ablations change the learned architecture and need a retrained model."""
    keys = [
        ("homogeneous_graph", "encoder.homogeneous=true"),
        ("untyped_relations", "encoder.typed_relations=false"),
        ("no_edge_bias", "encoder.edge_bias=false"),
        ("no_edge_gate", "encoder.edge_gate=false"),
        ("no_fourier_edges", "encoder.fourier_edges=false"),
        ("no_temporal_memory", "encoder.use_memory=false"),
        ("no_lambda_token", "encoder.lambda_token=false"),
        ("global_frame", "encoder.formation_frame=false"),
    ]
    return [Variant(n, [o], needs_retraining=True) for n, o in keys]


def shift_variants(time: float = 20.0) -> List[Variant]:
    base = [f"shift.time={time}"]
    return [
        Variant("nominal"),
        Variant("speed_x1.5", base + ["shift.kind=speed", "shift.speed_scale=1.5"]),
        Variant("stop_and_go", base + ["shift.kind=stop_go"]),
        Variant("noise_x2", base + ["shift.kind=noise", "shift.noise_scale=2.0"]),
        Variant("unseen_class", base + ["shift.kind=unseen_class"]),
        Variant("speed_noise", base + ["shift.kind=speed_noise", "shift.speed_scale=1.5", "shift.noise_scale=2.0"]),
    ]


def ood_variants() -> List[Variant]:
    return [
        Variant("nominal"),
        Variant("speed_x1.4", scene={"speed_scale": 1.4}),
        Variant("speed_x1.8", scene={"speed_scale": 1.8}),
        Variant("crossing_8", scene={"num_obstacles": 8}),
        Variant("narrow_gates", scene={"aperture": (0.55, 0.65)}),
        Variant("random_walk", scene={"motion": "random_walk"}),
        Variant("wind_x2", ["robustness.wind_scale=2.0"]),
        Variant("composite", ["robustness.wind_scale=2.0"], scene={"speed_scale": 1.4, "num_obstacles": 8, "motion": "random_walk"}),
    ]


def scale_variants(sizes: Sequence[int] = (3, 4, 5, 6, 7, 8)) -> List[Variant]:
    return [Variant(f"N{n}", num_uav=n) for n in sizes]


def robustness_variants() -> List[Variant]:
    out = [Variant("nominal")]
    out += [Variant(f"dist_x{s:g}", [f"robustness.disturbance_scale={s}"]) for s in (2.0, 3.0, 4.0, 5.0)]
    out += [Variant(f"latency_{int(1000 * l)}ms", [f"robustness.actuation_latency={l}"]) for l in (0.05, 0.1, 0.2)]
    out += [Variant(f"obsnoise_x{s:g}", [f"robustness.obs_noise_scale={s}"]) for s in (2.0, 3.0, 4.0)]
    out += [Variant(f"packet_loss_{int(100 * p)}", [f"robustness.packet_loss={p}"]) for p in (0.1, 0.3)]
    return out


PROTOCOLS: Dict[str, Callable[[], List[Variant]]] = {
    "ablation": ablation_variants,
    "shift": shift_variants,
    "ood": ood_variants,
    "scale": scale_variants,
    "robustness": robustness_variants,
}
