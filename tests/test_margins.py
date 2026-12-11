import numpy as np

from sage.calibration.margins import MarginEngine, EntityForecastSummary, directional_radius, isotropic_radius, varpi
from sage.config import SAGEConfig
from sage.env.scenarios import GateSpec


def _spd(rng, n):
    a = rng.normal(size=(n, 3, 3))
    return a @ a.transpose(0, 2, 1) + 0.05 * np.eye(3)


def test_directional_radius_bounded_by_isotropic():
    rng = np.random.default_rng(0)
    sig = _spd(rng, 300)
    n = rng.normal(size=(300, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert np.all(directional_radius(3.0, sig, n) <= isotropic_radius(3.0, sig) + 1e-9)


def test_directional_radius_attains_support_along_principal_axis():
    sig = np.diag([4.0, 0.25, 0.25])
    assert np.isclose(directional_radius(2.0, sig, np.array([1.0, 0, 0])), 4.0)
    assert np.isclose(directional_radius(2.0, sig, np.array([0, 1.0, 0])), 1.0)


def test_support_function_is_sublinear():
    rng = np.random.default_rng(1)
    s = _spd(rng, 1)[0]
    a, b = rng.normal(size=3), rng.normal(size=3)
    assert directional_radius(1.0, s, a + b) <= directional_radius(1.0, s, a) + directional_radius(1.0, s, b) + 1e-9


def test_varpi_zero_for_static_pair_and_capped():
    s = np.eye(3)
    assert varpi(3.0, s, np.zeros(3), np.zeros(3), 0.05, 2.0) == 0.0
    assert varpi(3.0, s, np.array([50.0, 0, 0]), np.zeros(3), 0.05, 0.01) <= 3.0 * 2.0 + 1e-9


def _summary(mu, sig, q=3.0, radius=0.4, delta=0.1):
    h = mu.shape[0]
    return EntityForecastSummary(0, 0, mu, sig, np.full(h + 1, q), radius, delta, np.zeros(3), np.zeros(3), mu[0])


def test_passability_monotone_in_aperture_and_occlusion():
    cfg = SAGEConfig()
    eng = MarginEngine(cfg)
    h = 10
    far = _summary(np.tile([0.0, 8.0, 1.5], (h, 1)), np.tile(0.01 * np.eye(3), (h, 1, 1)))
    near = _summary(np.tile([0.0, 0.0, 1.5], (h, 1)), np.tile(0.01 * np.eye(3), (h, 1, 1)))
    g_small = GateSpec(np.array([0.2, 0, 1.5]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.7)
    g_large = GateSpec(np.array([0.2, 0, 1.5]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.1)
    m_small, _, _ = eng.passability(g_small, [far], 5)
    m_large, _, _ = eng.passability(g_large, [far], 5)
    m_blocked, st, _ = eng.passability(g_large, [near], 5)
    assert m_large > m_small and m_blocked < m_large and st == 2


def test_certified_radius_grows_with_uncertainty_and_semantics():
    cfg = SAGEConfig()
    eng = MarginEngine(cfg)
    p, v = np.array([3.0, 0, 0]), np.zeros(3)
    mu = np.zeros(3)
    small = _summary(np.zeros((2, 3)), np.tile(0.01 * np.eye(3), (2, 1, 1)), delta=0.0)
    big = _summary(np.zeros((2, 3)), np.tile(0.5 * np.eye(3), (2, 1, 1)), delta=0.3)
    r_small = eng.radius_at(small, 1, p, v, mu, small.sigma[0], 3.0)
    r_big = eng.radius_at(big, 1, p, v, mu, big.sigma[0], 3.0)
    assert r_big > r_small
