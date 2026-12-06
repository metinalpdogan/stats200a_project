"""Closed-form quantities for the Gaussian flow-matching example.

Setting (STATS 200A, topic T09):
    X0 ~ N(0, 1),  X1 ~ N(m, s^2) independent,  s > 0,
    X_t = (1 - t) X0 + t X1,   D = X1 - X0,   0 <= t <= 1.

Everything below is derived in Section 2 of the report and checked
numerically in ``tests/test_gaussian.py``.
"""
from __future__ import annotations

import numpy as np


def mean_xt(t, m):
    """E[X_t] = t m."""
    return np.asarray(t, dtype=float) * m


def var_xt(t, s):
    """sigma_t^2 = Var(X_t) = (1 - t)^2 + t^2 s^2."""
    t = np.asarray(t, dtype=float)
    return (1.0 - t) ** 2 + t ** 2 * s ** 2


def sd_xt(t, s):
    """sigma_t = sqrt(Var X_t)."""
    return np.sqrt(var_xt(t, s))


def dsd_xt(t, s):
    """d sigma_t / dt = (t s^2 - (1 - t)) / sigma_t."""
    t = np.asarray(t, dtype=float)
    return (t * s ** 2 - (1.0 - t)) / sd_xt(t, s)


def cov_d_xt(t, s):
    """Cov(D, X_t) = t s^2 - (1 - t)."""
    t = np.asarray(t, dtype=float)
    return t * s ** 2 - (1.0 - t)


def slope(t, s):
    """a_t = Cov(D, X_t) / Var(X_t) = sigma_t' / sigma_t."""
    return cov_d_xt(t, s) / var_xt(t, s)


def intercept(t, m, s):
    """b_t = E D - a_t E X_t = m (1 - t) / sigma_t^2."""
    t = np.asarray(t, dtype=float)
    return m * (1.0 - t) / var_xt(t, s)


def velocity(t, x, m, s):
    """Exact conditional velocity v_t(x) = E[D | X_t = x] = a_t x + b_t."""
    return slope(t, s) * np.asarray(x, dtype=float) + intercept(t, m, s)


def cond_var(t, s):
    """Var(D | X_t) = s^2 / sigma_t^2 (does not depend on x or m)."""
    return s ** 2 / var_xt(t, s)


def integrated_min_loss(s):
    """int_0^1 E[(D - v_t(X_t))^2] dt = pi s / 2."""
    return np.pi * s / 2.0


def flow_map(t, z, m, s):
    """Solution of dZ/dt = v_t(Z), Z_0 = z:  psi_t(z) = t m + sigma_t z."""
    return mean_xt(t, m) + sd_xt(t, s) * np.asarray(z, dtype=float)


def euler_affine(a_grid, b_grid, h):
    """Run Euler for an affine field v_k(x) = a_k x + b_k exactly.

    Because the field is affine, n Euler steps map Z_0 to A Z_0 + B.  We return
    (A, B), so the output law from Z_0 ~ N(0,1) is exactly N(B, A^2).
    """
    A, B = 1.0, 0.0
    for a, b in zip(a_grid, b_grid):
        A, B = A * (1.0 + h * a), B * (1.0 + h * a) + h * b
    return A, B


def w2_gauss(mu1, sd1, mu2, sd2):
    """W2 distance between N(mu1, sd1^2) and N(mu2, sd2^2) in 1-D."""
    return np.sqrt((mu1 - mu2) ** 2 + (np.abs(sd1) - np.abs(sd2)) ** 2)


def sample_pairs(rng, n, m, s, t=None):
    """Draw training tuples (t, X_t, D).  If t is None, t ~ U[0, 1]."""
    x0 = rng.standard_normal(n)
    x1 = m + s * rng.standard_normal(n)
    if t is None:
        t = rng.uniform(0.0, 1.0, n)
    xt = (1.0 - t) * x0 + t * x1
    return t, xt, x1 - x0, x0, x1


def ols(x, y):
    """Ordinary least squares fit y ~ c + a x.  Returns (a, c)."""
    xm, ym = x.mean(), y.mean()
    a = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    return a, ym - a * xm
