from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from ..config import SAGEConfig
from ..env.scenarios import SceneGenerator
from ..models.system import SAGEModels
from ..utils.seeding import seed_everything
from .aggregate import collect_closed_loop, compute_calibration_scores
from .collect import collect_dataset
from .dataset import PlanDataset
from .logging import MetricLogger
from .parallel import collect_parallel
from .trainer import Trainer


class Pipeline:
    """Resumable training pipeline: data -> stage 1 -> stage 2 -> calibration split -> stage 3 aggregation rounds."""

    def __init__(self, cfg: SAGEConfig, out_dir: str, device: str = "cpu", workers: int = 1, tensorboard: bool = False):
        self.cfg = cfg
        self.workers = workers
        self.tensorboard = tensorboard
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = device
        seed_everything(cfg.train.seed)
        cfg.to_json(str(self.out / "config.json"))
        self.models = SAGEModels(cfg)
        if (self.out / "models.pt").exists():
            blob = torch.load(self.out / "models.pt", map_location=device)
            self.models.load_state_dict(blob["state"])
        self.trainer = Trainer(cfg, self.models, device)

    def _save(self) -> None:
        self.trainer.apply_ema()
        self.models.save(str(self.out / "models.pt"))

    def _log(self, name: str, logs) -> None:
        with open(self.out / f"log_{name}.json", "w") as f:
            json.dump(logs, f, indent=1)

    def collect(self, scenes: Optional[int] = None) -> List[str]:
        n = scenes or self.cfg.train.teacher_scenes
        if self.workers > 1:
            return collect_parallel(self.cfg, n, str(self.out / "teacher_data"), self.workers)
        return collect_dataset(self.cfg, n, str(self.out / "teacher_data"))

    def _logger(self, name: str) -> MetricLogger:
        tb = str(self.out / "tb" / name) if self.tensorboard else None
        return MetricLogger(str(self.out / f"metrics_{name}.jsonl"), tb)

    def stage1(self, iters: Optional[int] = None) -> None:
        ds = PlanDataset(str(self.out / "teacher_data"), self.cfg)
        logs = self.trainer.fit_stage(1, ds, iters or self.cfg.train.stage1_iters, ckpt_path=str(self.out / "ckpt_stage1.pt"), ckpt_every=500, logger=self._logger("stage1"))
        self._log("stage1", logs)
        self._save()

    def stage2(self, iters: Optional[int] = None) -> None:
        ds = PlanDataset(str(self.out / "teacher_data"), self.cfg)
        t = self.cfg.train
        logs = self.trainer.fit_stage(2, ds, iters or t.stage2_iters, freeze_iters=t.stage2_freeze_encoder, ckpt_path=str(self.out / "ckpt_stage2.pt"), ckpt_every=500, logger=self._logger("stage2"))
        self._log("stage2", logs)
        self._save()

    def calibrate(self, scenes: Optional[int] = None, seed0: int = 90_000) -> None:
        n = scenes or self.cfg.train.calibration_scenes
        gen = SceneGenerator(self.cfg)
        sc = [gen.generate(("S1", "S2", "S3", "S4")[i % 4], seed0 + i) for i in range(n)]
        scores = compute_calibration_scores(self.cfg, self.models, sc, self.device)
        with open(self.out / "calibration.pkl", "wb") as f:
            pickle.dump(scores, f)

    def stage3(self, rounds: Optional[int] = None, scenes: Optional[int] = None, iters: Optional[int] = None, seed0: int = 50_000) -> None:
        t = self.cfg.train
        gen = SceneGenerator(self.cfg)
        data_dir = self.out / "teacher_data"
        for r in range(rounds or t.stage3_rounds):
            n = scenes or t.aggregation_scenes
            sc = [gen.generate(("S1", "S2", "S3", "S4")[i % 4], seed0 + 1000 * r + i) for i in range(n)]
            samples = collect_closed_loop(self.cfg, self.models, sc, self.device, seed0=r)
            with open(data_dir / f"shard_agg_{r:03d}.pkl", "wb") as f:
                pickle.dump(samples, f)
            ds = PlanDataset(str(data_dir), self.cfg)
            logs = self.trainer.fit_stage(3, ds, iters or t.stage3_iters, logger=self._logger(f"stage3_round{r}"))
            self._log(f"stage3_round{r}", logs)
            self._save()
        self.calibrate()
