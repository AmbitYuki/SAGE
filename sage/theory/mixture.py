from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..calibration.margins import directional_radius, isotropic_radius


def mixture_moments(pi: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a Gaussian mixture, pi (M,), mu (M, d), sigma (M, d, d)."""
    mean = (pi[:, None] * mu).sum(0)
    dev = mu - mean
    cov = (pi[:, None, None] * (sigma + dev[:, :, None] * dev[:, None, :])).sum(0)
    return mean, cov


def directional_variance_terms(pi: np.ndarray, mu: np.ndarray, sigma: np.ndarray, n: np.ndarray) -> Dict[str, float]:
    """Decomposition n^T Sigma_bar n = sum_m pi_m n^T Sigma_m n + Var_m(n^T mu_m) of the mixture lemma."""
    n = n / np.linalg.norm(n)
    _, cov = mixture_moments(pi, mu, sigma)
    within = float((pi * np.einsum("i,mij,j->m", n, sigma, n)).sum())
    proj = mu @ n
    between = float((pi * (proj - (pi * proj).sum()) ** 2).sum())
    return dict(total=float(n @ cov @ n), within=within, between=between)


def radius_ratio_planar(lambda1: float, lambda2: float, theta: float) -> float:
    """rho(n) / rho_iso for a bearing at angle theta to the major axis of a planar covariance with eigenvalues lambda1 >= lambda2."""
    return float(np.sqrt(np.cos(theta) ** 2 + (lambda2 / lambda1) * np.sin(theta) ** 2))


def lipschitz_gap(q: float, sigma: np.ndarray, n1: np.ndarray, n2: np.ndarray) -> Dict[str, float]:
    """Both sides of |rho(n1) - rho(n2)| <= q sqrt(lambda_max) ||n1 - n2||."""
    lhs = abs(float(directional_radius(q, sigma, n1) - directional_radius(q, sigma, n2)))
    rhs = float(isotropic_radius(q, sigma)) * float(np.linalg.norm(n1 - n2))
    return dict(lhs=lhs, rhs=rhs)
