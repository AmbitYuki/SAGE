import numpy as np
import pytest
import torch

from sage.calibration.margins import EntityForecastSummary, MarginEngine
from sage.config import SAGEConfig
from sage.config_io import apply_overrides
from sage.env.scenarios import SceneGenerator
from sage.env.simulator import Simulator
from sage.graph.builder import GraphBuilder, collate
from sage.models.system import SAGEModels
from sage.planning.trigger import EventTrigger


def _fc(sigma_scale=1.0):
    h = 10
    sig = np.tile(np.diag([4.0, 0.25, 0.25]) * sigma_scale, (h, 1, 1))
    return EntityForecastSummary(0, 0, np.zeros((h, 3)), sig, np.full(h + 1, 3.0), 0.4, 0.1, np.zeros(3), np.zeros(3), np.zeros(3))


def test_isotropic_region_is_never_tighter_than_directional():
    d = SAGEConfig()
    i = apply_overrides(SAGEConfig(), ["ablation.region=isotropic"])
    p, v = np.array([0.0, 4.0, 0.0]), np.zeros(3)
    fc = _fc()
    r_d = MarginEngine(d).radius_at(fc, 1, p, v, np.zeros(3), fc.sigma[0], 3.0)
    r_i = MarginEngine(i).radius_at(fc, 1, p, v, np.zeros(3), fc.sigma[0], 3.0)
    assert r_i > r_d


def test_trigger_modes():
    kw = dict(breach=True, t_viol=0.2, members={0, 1}, gate_states=np.zeros(0, dtype=np.int64), centroid_speed=1.0, plan_exists=True)
    ev = EventTrigger(SAGEConfig())
    ev.state.members = {0, 1}
    assert ev.check(5.0, **kw) == "calibration_breach"
    per = EventTrigger(apply_overrides(SAGEConfig(), ["ablation.trigger=periodic"]))
    per.state.last_plan_t = 4.8
    assert per.check(5.0, **kw) == ""
    assert per.check(6.0, **kw) == "periodic"
    alw = EventTrigger(apply_overrides(SAGEConfig(), ["ablation.trigger=always"]))
    assert alw.check(1.0, **kw) == "always"


@pytest.mark.parametrize("field,value", [
    ("homogeneous", True), ("typed_relations", False), ("edge_bias", False), ("edge_gate", False),
    ("fourier_edges", False), ("use_memory", False), ("lambda_token", False),
])
def test_encoder_variants_run_forward_and_backward(field, value):
    cfg = SAGEConfig.tiny()
    setattr(cfg.encoder, field, value)
    scene = SceneGenerator(cfg).generate("S2", 3)
    sim = Simulator(cfg, scene, 0)
    for _ in range(60):
        obs, _, _ = sim.step(np.tile([0.2, 0, 0], (scene.num_uav, 1)))
    b = collate([GraphBuilder(cfg).build(obs, None)])
    out = SAGEModels(cfg).encoder(b)
    out.z.sum().backward()
    assert torch.isfinite(out.z).all()


def test_global_frame_builder_uses_identity_rotation():
    from sage.utils.geometry import make_frame

    pos = np.random.default_rng(0).normal(size=(4, 3)) + 5.0
    f = make_frame(False, pos, np.ones(4, bool), np.array([30.0, 0, 1.5]))
    assert np.allclose(f.R, np.eye(3)) and np.allclose(f.center, 0)


@pytest.mark.slow
@pytest.mark.parametrize("override", [
    "ablation.region=isotropic", "ablation.semantic_increment=false", "ablation.conformal=false", "ablation.connectivity_row=false",
    "ablation.trigger=periodic", "ablation.single_strategy=true", "ablation.projection=false", "ablation.barrier_guidance=false",
    "ablation.selection=mean", "ablation.warm_start=false",
])
def test_agent_runs_with_each_ablation(override):
    from sage.agents.factory import make_agent
    from sage.eval.runner import run_episode

    cfg = apply_overrides(SAGEConfig.tiny(), [override])
    models = SAGEModels(SAGEConfig.tiny())
    agent = make_agent("sage", cfg, models)
    res = run_episode(cfg, agent, SceneGenerator(cfg).generate("S2", 2), 0, max_steps=24)
    assert res.stats.steps == 24 and np.isfinite(res.latency_ms).all()
