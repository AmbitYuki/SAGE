from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..agents.factory import make_agent
from ..config import SAGEConfig
from ..env.scenarios import SceneGenerator
from ..models.system import SAGEModels
from .metrics import format_summary, summarize
from .runner import EpisodeResult, run_episode


def run_benchmark(
    cfg: SAGEConfig,
    methods: Sequence[str],
    scenarios: Sequence[str],
    seeds: Sequence[int],
    models: Optional[SAGEModels] = None,
    calibration=None,
    device: str = "cpu",
    num_uav: int = 6,
    out_json: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    gen = SceneGenerator(cfg)
    table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in methods:
        agent = make_agent(m, cfg, models, calibration, device)
        table[m] = {}
        for scen in scenarios:
            res: List[EpisodeResult] = []
            for s in seeds:
                scene = gen.generate(scen, s, num_uav)
                res.append(run_episode(cfg, agent, scene, seed=s))
            table[m][scen] = summarize(res)
            if verbose:
                print(format_summary(f"{m}/{scen}", table[m][scen]), flush=True)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(table, f, indent=1)
    return table
