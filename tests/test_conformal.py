import numpy as np

from sage.calibration.conformal import ConformalCalibrator, ForecastRecord, SortedWindow, epsilon_schedule
from sage.config import CalibrationConfig, ForecastConfig


def test_sorted_window_quantile_matches_numpy():
    rng = np.random.default_rng(0)
    w = SortedWindow(50)
    xs = rng.random(200)
    for x in xs:
        w.push(float(x))
    last = np.sort(xs[-50:])
    assert len(w) == 50
    assert w.quantile(0.9) == last[min(int(np.ceil(0.9 * 51)) - 1, 49)]


def test_epsilon_schedule_floor_and_monotone_weights():
    eps = epsilon_schedule(0.05, 6, 4, 30, 0.1, 0.02)
    assert np.all(eps >= 0.02) and eps.shape == (31,)
    eps_hi = epsilon_schedule(0.5, 1, 1, 30, 0.1, 0.0)
    assert np.all(np.diff(eps_hi) <= 1e-12)


def _run(scales, steps_per_phase, gamma=0.005, seed=0, floor=None):
    cal = CalibrationConfig(window=300, gamma=gamma, q_init=3.0)
    fc = ForecastConfig(horizon=3)
    cc = ConformalCalibrator(cal, fc, steps_per_forecast=2, alpha_floor=floor)
    rng = np.random.default_rng(seed)
    cc.set_context(1, 1)
    step, cov_phase = 0, []
    mu = np.zeros((3, 3))
    sig = np.tile(np.eye(3), (3, 1, 1))
    for scale in scales:
        hits = []
        for _ in range(steps_per_phase):
            rec = ForecastRecord(0, 0, mu, sig, cc.quantiles(0))
            cc.record(step, [rec])
            cov = cc.resolve(step, {0: rng.normal(size=3) * scale})
            if 2 in cov:
                hits.append(cov[2])
            step += 1
        cov_phase.append(float(np.mean(hits)))
    return cov_phase


def test_aci_long_run_coverage_close_to_nominal():
    cov = _run([1.0], 6000)[0]
    assert cov > 0.93


def test_aci_recovers_after_scale_shift():
    stat, shifted = _run([1.0, 2.0], 4000, floor=0.002)
    assert stat > 0.9 and shifted > 0.85


def test_gaussian_mode_ignores_feedback():
    cal = CalibrationConfig(mode="gaussian", gaussian_q=2.0)
    cc = ConformalCalibrator(cal, ForecastConfig(horizon=3))
    assert np.all(cc.quantiles(0) == 2.0)
