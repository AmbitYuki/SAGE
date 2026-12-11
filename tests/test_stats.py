import numpy as np

from sage.eval.stats import (
    bootstrap_ci,
    clopper_pearson,
    cohens_h,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap,
    rate_with_ci,
    wilson_interval,
)


def test_interval_edge_cases_and_ordering():
    assert clopper_pearson(0, 20)[0] == 0.0 and clopper_pearson(20, 20)[1] == 1.0
    lo, hi = clopper_pearson(45, 50)
    wl, wh = wilson_interval(45, 50)
    assert lo < 0.9 < hi and wl < 0.9 < wh and (hi - lo) >= (wh - wl) - 1e-9


def test_clopper_pearson_coverage_is_at_least_nominal():
    rng = np.random.default_rng(0)
    p, n, hits = 0.9, 60, 0
    for _ in range(600):
        k = rng.binomial(n, p)
        lo, hi = clopper_pearson(k, n)
        hits += lo <= p <= hi
    assert hits / 600 >= 0.93


def test_paired_bootstrap_detects_a_shift_and_is_antisymmetric():
    rng = np.random.default_rng(1)
    b = rng.normal(size=80)
    a = b + 0.8 + 0.2 * rng.normal(size=80)
    r = paired_bootstrap(a, b, seed=2)
    r_rev = paired_bootstrap(b, a, seed=2)
    assert r["lo"] > 0 and r["p"] < 0.01 and abs(r["diff"] + r_rev["diff"]) < 1e-9


def test_holm_is_monotone_and_dominates_raw_p():
    p = np.array([0.001, 0.02, 0.04, 0.5])
    adj = holm_bonferroni(p)
    assert np.all(adj >= p) and np.all(np.diff(adj[np.argsort(p)]) >= -1e-12) and adj.max() <= 1.0


def test_mcnemar_symmetric_and_null():
    a = np.array([1, 1, 1, 0, 0, 1, 0, 1], bool)
    assert mcnemar_exact(a, a) == 1.0
    b = ~a
    assert abs(mcnemar_exact(a, b) - mcnemar_exact(b, a)) < 1e-12


def test_rate_with_ci_and_effect_size():
    r = rate_with_ci([True] * 18 + [False] * 2)
    assert r["rate"] == 90.0 and r["lo"] < 90.0 < r["hi"]
    assert cohens_h(0.9, 0.8) > 0 and bootstrap_ci(np.arange(20.0))[0] < 9.5 < bootstrap_ci(np.arange(20.0))[1]
