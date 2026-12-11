import json
import os

import numpy as np
import pytest

from sage.config import SAGEConfig
from sage.models.system import SAGEModels
from sage.training.checkpoint import TrainState, load_checkpoint, save_checkpoint
from sage.training.logging import MetricLogger


def test_metric_logger_writes_running_means(tmp_path):
    lg = MetricLogger(str(tmp_path / "m.jsonl"), window=3)
    for v in (1.0, 2.0, 3.0, 4.0):
        lg.update({"loss": v})
    rec = lg.log(10, 1)
    assert abs(rec["loss"] - 3.0) < 1e-9
    assert json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])["step"] == 10


def test_checkpoint_roundtrip_is_atomic(tmp_path):
    m = SAGEModels(SAGEConfig.tiny())
    st = TrainState(1, 7, m.state_dict(), {}, {}, {"numpy": np.random.default_rng(0).bit_generator.state, "torch": __import__("torch").get_rng_state()})
    path = str(tmp_path / "c.pt")
    save_checkpoint(path, st)
    back = load_checkpoint(path)
    assert back.iteration == 7 and not os.path.exists(path + ".tmp")
    assert load_checkpoint(str(tmp_path / "missing.pt")) is None


@pytest.mark.slow
def test_trainer_resumes_from_checkpoint(tmp_path):
    from sage.training.collect import collect_dataset
    from sage.training.dataset import PlanDataset
    from sage.training.trainer import Trainer

    cfg = SAGEConfig.tiny()
    cfg.train.batch_size = 4
    collect_dataset(cfg, 1, str(tmp_path / "d"), scenarios=("S2",), shard=3)
    ds = PlanDataset(str(tmp_path / "d"), cfg)
    ck = str(tmp_path / "ck.pt")
    Trainer(cfg, SAGEModels(cfg)).fit_stage(1, ds, 6, log_every=1, ckpt_path=ck, ckpt_every=3)
    logs = Trainer(cfg, SAGEModels(cfg)).fit_stage(1, ds, 10, log_every=1, ckpt_path=ck, ckpt_every=3)
    assert logs[0]["iter"] >= 6
