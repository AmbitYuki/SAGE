import numpy as np
import torch

from sage.config import SAGEConfig
from sage.env.scenarios import SceneGenerator
from sage.env.simulator import Simulator
from sage.graph.builder import GraphBuilder, collate
from sage.models.critic import cvar_from_quantiles
from sage.models.forecaster import MixtureForecast, moment_match
from sage.models.system import SAGEModels
from sage.planning.sampler import GuidedDDIMSampler, SamplerInputs


def _batch(cfg, steps=60):
    scene = SceneGenerator(cfg).generate("S2", 3)
    sim = Simulator(cfg, scene, 0)
    builder = GraphBuilder(cfg)
    for _ in range(steps):
        obs, _, _ = sim.step(np.tile([0.2, 0, 0], (scene.num_uav, 1)))
    return collate([builder.build(obs, None)])


def test_encoder_output_shapes_and_masked_nodes_are_zero():
    cfg = SAGEConfig.tiny()
    m = SAGEModels(cfg).eval()
    b = _batch(cfg)
    out = m.encoder(b)
    assert out.z.shape == (1, b["node_mask"].shape[1], cfg.encoder.d_model)
    assert torch.all(out.z[~b["node_mask"]] == 0)


def test_encoder_is_invariant_to_inactive_node_content():
    cfg = SAGEConfig.tiny()
    m = SAGEModels(cfg).eval()
    b = _batch(cfg)
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    dead = ~b["node_mask"]
    b2["node_feat"][dead] = torch.randn_like(b2["node_feat"][dead])
    o1, o2 = m.encoder(b), m.encoder(b2)
    assert torch.allclose(o1.z[b["node_mask"]], o2.z[b["node_mask"]], atol=1e-5)
    assert torch.allclose(o1.z_global, o2.z_global, atol=1e-5)


def test_moment_matching_matches_mixture_moments():
    torch.manual_seed(0)
    pi_logits = torch.randn(1, 1, 2, 3)
    mu = torch.randn(1, 1, 2, 3, 3)
    a = torch.randn(1, 1, 2, 3, 3, 3)
    sigma = a @ a.transpose(-1, -2) + 0.1 * torch.eye(3)
    out = MixtureForecast(pi_logits, mu, sigma)
    mb, sb = moment_match(out)
    pi = torch.softmax(pi_logits, -1)[0, 0, 0]
    samples = []
    g = torch.Generator().manual_seed(1)
    for m_ in range(3):
        n = int(60000 * pi[m_])
        L = torch.linalg.cholesky(sigma[0, 0, 0, m_])
        samples.append(mu[0, 0, 0, m_] + torch.randn(n, 3, generator=g) @ L.T)
    s = torch.cat(samples)
    assert torch.allclose(s.mean(0), mb[0, 0, 0], atol=0.05)
    assert torch.allclose(torch.cov(s.T), sb[0, 0, 0], atol=0.15)


def test_critic_quantiles_sorted_and_cvar_ge_mean():
    cfg = SAGEConfig.tiny()
    m = SAGEModels(cfg).eval()
    b = 3
    z = torch.randn(b, 18, cfg.encoder.d_model)
    zg = torch.randn(b, cfg.encoder.d_model)
    nm = torch.ones(b, 18, dtype=torch.bool)
    vm = torch.zeros(b, cfg.encoder.max_uav, dtype=torch.bool)
    vm[:, :4] = True
    tau = torch.randn(b, cfg.encoder.max_uav, cfg.planner.horizon, 3)
    th = m.critic(z, zg, nm, tau, vm)
    assert torch.all(th[:, 1:] >= th[:, :-1])
    assert torch.all(cvar_from_quantiles(th, 0.1) >= th.mean(-1) - 1e-6)


def test_sampler_output_shape_and_masking():
    cfg = SAGEConfig.tiny()
    m = SAGEModels(cfg).eval()
    sam = GuidedDDIMSampler(cfg, m.denoiser, m.codebook)
    n_max, h, d = cfg.encoder.max_uav, cfg.planner.horizon, cfg.encoder.d_model
    num = 3
    vm = torch.zeros(num, n_max, dtype=torch.bool)
    vm[:, :5] = True
    inp = SamplerInputs(torch.randn(num, 18, d), torch.randn(num, d), torch.ones(num, 18, dtype=torch.bool), vm)
    code = m.codebook.lookup(torch.zeros(num, dtype=torch.long))
    x = sam.sample(inp, code, num)
    assert x.shape == (num, n_max, h, 3) and torch.all(x[:, 5:] == 0)
