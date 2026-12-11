import numpy as np

from sage.config import SAGEConfig
from sage.env import taxonomy as tx
from sage.env.classifier import ConfusionClassifier
from sage.env.scenarios import SCENARIOS, SceneGenerator
from sage.env.simulator import Simulator


def test_taxonomy_matches_paper_split():
    assert tx.NUM_CLASSES == 17 and len(tx.SEEN_IDX) == 12 and len(tx.HELD_OUT_IDX) == 5
    assert abs(tx.TOP1[list(tx.SEEN_IDX)].mean() - 0.82) < 0.01
    assert abs(tx.TOP1[list(tx.HELD_OUT_IDX)].mean() - 0.61) < 0.01


def test_scene_generation_is_deterministic_and_within_ranges():
    gen = SceneGenerator(SAGEConfig())
    for name, spec in SCENARIOS.items():
        a, b = gen.generate(name, 11), gen.generate(name, 11)
        assert np.allclose(a.goal, b.goal) and len(a.obstacles) == len(b.obstacles)
        assert spec.num_obstacles[0] <= len(a.obstacles) <= spec.num_obstacles[1]
        if spec.gate_aperture:
            assert spec.gate_aperture[0] <= a.gates[0].half_aperture <= spec.gate_aperture[1]
        if spec.seen_only:
            assert all(o.cls in tx.SEEN_IDX for o in a.obstacles)


def test_gate_feasibility_fraction_near_paper_value():
    gen = SceneGenerator(SAGEConfig())
    feas = [gen.generate("S1", s).gate_feasible for s in range(120)]
    assert 0.45 < np.mean(feas) < 0.7


def test_classifier_accuracy_tracks_taxonomy():
    clf = ConfusionClassifier()
    rng = np.random.default_rng(0)
    acc = np.mean([np.argmax(clf.posterior(k, rng)) == k for k in tx.SEEN_IDX for _ in range(200)])
    assert abs(acc - 0.82) < 0.05


def test_simulator_step_and_failure_handling():
    cfg = SAGEConfig()
    scene = SceneGenerator(cfg).generate("S4", 2)
    sim = Simulator(cfg, scene, 0)
    for _ in range(int(max(t for _, t in scene.failures) / cfg.dynamics.dt) + 5 if scene.failures else 20):
        sim.step(np.zeros((scene.num_uav, 3)))
    if scene.failures:
        assert sim.net.alive.sum() == scene.num_uav - len(scene.failures)
    assert np.all(np.isfinite(sim.net.pos))
