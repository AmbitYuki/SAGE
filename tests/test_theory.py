import numpy as np

from sage.config import SAGEConfig
from sage.theory.complexity import measure
from sage.theory.conformal_bound import (
    aci_alpha_range,
    aci_error_bound,
    adversarial_scores,
    check_lemma,
    simulate_delayed_aci,
)
from sage.theory.mixture import directional_variance_terms, lipschitz_gap, mixture_moments, radius_ratio_planar
from sage.theory.safety import adversarial_closed_loop, initial_condition_ok


def test_alpha_range_and_bound_formula():
    lo, hi = aci_alpha_range(0.005, 0.02, 30)
    assert lo == -0.005 * 0.98 * 31 and hi == 1 + 0.005 * 0.02 * 31
    assert np.isclose(aci_error_bound(0.005, 30, 1030), 1.155 / 5.0)


def test_lemma_holds_on_adversarial_score_sequences():
    rng = np.random.default_rng(0)
    for kind in ("stationary", "shift", "alternating", "burst"):
        sc = adversarial_scores(kind, 3000, 6.0, rng)
        for gamma, d in ((0.005, 30), (0.02, 10), (0.05, 60)):
            r = check_lemma(simulate_delayed_aci(sc, 0.02, gamma, d, 500, 6.0), 0.02, gamma, d)
            assert r["alpha_range_ok"] == 1.0 and r["bound_ok"] == 1.0, (kind, gamma, d, r)


def test_mixture_directional_decomposition_and_moments():
    rng = np.random.default_rng(1)
    pi = np.array([0.5, 0.3, 0.2])
    mu = rng.normal(size=(3, 3))
    a = rng.normal(size=(3, 3, 3))
    sg = a @ a.transpose(0, 2, 1) + 0.1 * np.eye(3)
    t = directional_variance_terms(pi, mu, sg, np.array([1.0, 2.0, -1.0]))
    assert np.isclose(t["total"], t["within"] + t["between"])
    mean, cov = mixture_moments(pi, mu, sg)
    assert np.allclose(cov, cov.T) and np.all(np.linalg.eigvalsh(cov) > 0)


def test_planar_radius_ratio_and_lipschitz():
    assert np.isclose(radius_ratio_planar(9.0, 1.0, 0.0), 1.0) and np.isclose(radius_ratio_planar(9.0, 1.0, np.pi / 2), 1.0 / 3.0)
    rng = np.random.default_rng(2)
    s = np.diag([4.0, 1.0, 0.5])
    for _ in range(50):
        n1, n2 = rng.normal(size=3), rng.normal(size=3)
        n1, n2 = n1 / np.linalg.norm(n1), n2 / np.linalg.norm(n2)
        g = lipschitz_gap(3.0, s, n1, n2)
        assert g["lhs"] <= g["rhs"] + 1e-9


def test_initial_condition_check_rejects_closing_pairs():
    cfg = SAGEConfig()
    pos = np.array([[0.0, 0.0, 1.5], [1.2, 0.0, 1.5]])
    vel = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert not initial_condition_ok(cfg, pos, vel, np.array([20.0, 0, 1.5]), np.zeros(3), 0.5)
    assert initial_condition_ok(cfg, pos, np.zeros((2, 3)), np.array([20.0, 0, 1.5]), np.zeros(3), 0.5)


def test_adversarial_closed_loop_has_no_violations():
    rep = adversarial_closed_loop(SAGEConfig(), trials=3, steps=120, seed=5)
    assert rep.trials == 3 and rep.safe


def test_complexity_report_is_positive_and_scales_with_width():
    small = measure(SAGEConfig.tiny())
    cfg = SAGEConfig.tiny()
    cfg.planner.denoiser_dim = 128
    big = measure(cfg)
    assert small.gflops["denoiser"] > 0 and big.gflops["denoiser"] > small.gflops["denoiser"]
    assert all(v > 0 for v in small.params.values())
