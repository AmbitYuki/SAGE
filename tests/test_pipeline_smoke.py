import numpy as np
import pytest
import torch

from sage.config import SAGEConfig
from sage.training.collect import collect_dataset
from sage.training.dataset import PlanDataset
from sage.training.trainer import Trainer
from sage.models.system import SAGEModels


@pytest.mark.slow
def test_collect_train_one_step_per_stage(tmp_path):
    cfg = SAGEConfig.tiny()
    cfg.train.batch_size = 4
    paths = collect_dataset(cfg, 1, str(tmp_path), scenarios=("S2",), shard=5)
    ds = PlanDataset(str(tmp_path), cfg)
    assert len(ds) > 0
    s = ds[0]
    assert len(s.history) == cfg.encoder.memory_window + 1
    assert s.plan.shape == (cfg.encoder.max_uav, cfg.planner.horizon, 3)
    assert s.costs.shape[0] == s.variants.shape[0]
    tr = Trainer(cfg, SAGEModels(cfg))
    l1 = tr.fit_stage(1, ds, 3, log_every=1)
    l2 = tr.fit_stage(2, ds, 3, log_every=1, freeze_iters=1)
    assert all(np.isfinite(x["total"]) for x in l1 + l2)
