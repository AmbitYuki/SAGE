import numpy as np

from sage.config import SAGEConfig, ShiftConfig
from sage.env.scenarios import SceneGenerator
from sage.env.shifts import SHIFT_KINDS, apply_shift
from sage.env.simulator import Simulator


def _scene(seed=3):
    return SceneGenerator(SAGEConfig()).generate("S2", seed)


def test_shift_leaves_the_past_untouched():
    sc = _scene()
    for kind in SHIFT_KINDS[1:]:
        out = apply_shift(sc, ShiftConfig(kind=kind, time=20.0), 0)
        for a, b in zip(sc.obstacles, out.obstacles):
            assert np.allclose(a.track.position(15.0), b.track.position(15.0), atol=1e-9)


def test_speed_shift_scales_displacement():
    sc = _scene()
    out = apply_shift(sc, ShiftConfig(kind="speed", time=20.0, speed_scale=1.5), 0)
    ratios = []
    for a, b in zip(sc.obstacles, out.obstacles):
        da = np.linalg.norm(a.track.position(24.0) - a.track.position(20.0))
        db = np.linalg.norm(b.track.position(24.0) - b.track.position(20.0))
        if da > 1.0:
            ratios.append(db / da)
    assert ratios and abs(np.mean(ratios) - 1.5) < 0.2


def test_unseen_class_shift_changes_labels_and_opens_vocabulary():
    from sage.env import taxonomy as tx

    sc = _scene()
    out = apply_shift(sc, ShiftConfig(kind="unseen_class"), 0)
    assert out.open_vocab and all(o.cls in tx.HELD_OUT_IDX for o in out.obstacles if not o.blocker)


def test_stop_go_shift_reduces_travelled_distance():
    sc = _scene()
    out = apply_shift(sc, ShiftConfig(kind="stop_go", time=10.0), 0)
    d0 = sum(np.linalg.norm(o.track.position(30.0) - o.track.position(10.0)) for o in sc.obstacles)
    d1 = sum(np.linalg.norm(o.track.position(30.0) - o.track.position(10.0)) for o in out.obstacles)
    assert d1 < d0


def test_platform_mismatch_hooks():
    cfg = SAGEConfig()
    cfg.robustness.actuation_latency = 0.1
    cfg.robustness.disturbance_scale = 3.0
    sim = Simulator(cfg, _scene(), 0)
    assert len(sim.cmd_buffer) == 3
    for _ in range(60):
        sim.step(np.zeros((sim.scene.num_uav, 3)))
    assert np.linalg.norm(sim.net.wind, axis=1).max() <= cfg.dynamics.d_bar * 3.0 + 1e-9
    assert np.linalg.norm(sim.net.wind, axis=1).max() > cfg.dynamics.d_bar * 0.5
