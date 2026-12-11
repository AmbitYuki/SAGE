from __future__ import annotations

import multiprocessing as mp
import pickle
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from ..config import SAGEConfig
from ..env.scenarios import SceneGenerator
from .collect import TeacherDataCollector


def _worker(args: Tuple[dict, List[Tuple[str, int, int]], str, int]) -> str:
    cfg_dict, jobs, out_path, seed = args
    import torch

    torch.set_num_threads(1)
    cfg = SAGEConfig.from_dict(cfg_dict)
    gen = SceneGenerator(cfg)
    col = TeacherDataCollector(cfg)
    rng = np.random.default_rng(seed)
    samples = []
    for scen, sd, n_uav in jobs:
        samples.extend(col.collect_scene(gen.generate(scen, sd, n_uav), sd, rng))
    with open(out_path, "wb") as f:
        pickle.dump(samples, f)
    return out_path


def collect_parallel(
    cfg: SAGEConfig,
    num_scenes: int,
    out_dir: str,
    workers: int = 4,
    scenarios: Sequence[str] = ("S1", "S2", "S3", "S4"),
    seed0: int = 0,
    scenes_per_shard: int = 4,
) -> List[str]:
    """Distribute teacher episodes over worker processes; each worker writes independent shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed0)
    jobs = [(scenarios[i % len(scenarios)], seed0 + i, int(rng.integers(4, cfg.encoder.max_uav - 1))) for i in range(num_scenes)]
    chunks = [jobs[i : i + scenes_per_shard] for i in range(0, len(jobs), scenes_per_shard)]
    tasks = [(cfg.to_dict(), c, str(out / f"shard_p{i:05d}.pkl"), seed0 + 7919 * i) for i, c in enumerate(chunks)]
    if workers <= 1:
        return [_worker(t) for t in tasks]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        return list(pool.imap_unordered(_worker, tasks))
