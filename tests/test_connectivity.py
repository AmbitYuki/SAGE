import numpy as np
import torch

from sage.graph.connectivity import (
    lambda2_derivatives,
    lambda2_grad_np,
    lambda2_np,
    lambda2_torch,
    link_weights_np,
)

BETA, RC = 1.5, 6.0


def _team(seed=0, n=6):
    return np.random.default_rng(seed).normal(size=(n, 3)) * 2.0


def test_closed_form_gradient_matches_autograd():
    pos = _team()
    p = torch.tensor(pos, requires_grad=True)
    lambda2_torch(p, BETA, RC).backward()
    assert np.allclose(lambda2_grad_np(pos, BETA, RC), p.grad.numpy(), atol=1e-9)


def test_hessian_vector_product_matches_finite_difference():
    pos, vel = _team(1), np.random.default_rng(2).normal(size=(6, 3))
    _, _, hv = lambda2_derivatives(pos, vel, BETA, RC, None)
    eps = 1e-5
    gp = lambda2_grad_np(pos + eps * vel, BETA, RC)
    gm = lambda2_grad_np(pos - eps * vel, BETA, RC)
    assert np.allclose(hv, (gp - gm) / (2 * eps), atol=1e-5)


def test_lambda2_permutation_invariant_and_monotone_in_range():
    pos = _team(3)
    perm = np.random.default_rng(4).permutation(len(pos))
    assert abs(lambda2_np(pos, BETA, RC) - lambda2_np(pos[perm], BETA, RC)) < 1e-10
    assert lambda2_np(pos * 0.5, BETA, RC) > lambda2_np(pos, BETA, RC)


def test_link_weights_symmetric_bounded():
    w = link_weights_np(_team(5), BETA, RC)
    assert np.allclose(w, w.T) and np.all((w >= 0) & (w <= 1)) and np.all(np.diag(w) == 0)


def test_softmin_not_above_lambda2():
    pos = _team(6)
    p = torch.tensor(pos)
    plain = lambda2_torch(p, BETA, RC)
    soft = lambda2_torch(p, BETA, RC, (10.0, 20.0))
    assert float(soft) <= float(plain) + 1e-12
