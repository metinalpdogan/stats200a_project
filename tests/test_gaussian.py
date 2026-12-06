"""Numerical checks of every closed-form formula used in the report.

Run with:  python -m pytest -q
"""
import numpy as np
import pytest

from flowreg import gaussian as g
from flowreg.mixture import GaussianMixture1D
from flowreg.ode import euler

M, S = 2.0, 0.5
N = 2_000_000


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("t", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_moments(rng, t):
    _, xt, d, _, _ = g.sample_pairs(rng, N, M, S, t=np.full(N, t))
    tol = 5 / np.sqrt(N)
    assert abs(xt.mean() - g.mean_xt(t, M)) < tol * 3
    assert abs(xt.var() - g.var_xt(t, S)) < tol * 5
    assert abs(np.cov(d, xt)[0, 1] - g.cov_d_xt(t, S)) < tol * 5


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_velocity_is_conditional_mean_and_residual_variance(rng, t):
    _, xt, d, _, _ = g.sample_pairs(rng, N, M, S, t=np.full(N, t))
    a, b = g.ols(xt, d)
    assert abs(a - g.slope(t, S)) < 0.01
    assert abs(b - g.intercept(t, M, S)) < 0.01
    resid = d - g.velocity(t, xt, M, S)
    assert abs(resid.mean()) < 0.01
    assert abs(resid.var() - g.cond_var(t, S)) < 0.01
    # residual uncorrelated with any function of X_t (projection property)
    assert abs(np.mean(resid * np.sin(xt))) < 0.01
    # binned conditional mean agrees with the formula (non-parametric check)
    sd = g.sd_xt(t, S)
    for q in (-1.0, 0.0, 1.0):
        x = g.mean_xt(t, M) + q * sd
        sel = np.abs(xt - x) < 0.02 * sd
        assert abs(d[sel].mean() - g.velocity(t, x, M, S)) < 0.05


def test_integrated_min_loss(rng):
    t, xt, d, _, _ = g.sample_pairs(rng, N, M, S)
    loss = np.mean((d - g.velocity(t, xt, M, S)) ** 2)
    assert abs(loss - g.integrated_min_loss(S)) < 0.01


def test_flow_map_and_euler(rng):
    z0 = rng.standard_normal(200_000)
    z1 = euler(lambda t, z: g.velocity(t, z, M, S), z0, 4000)
    assert np.max(np.abs(z1 - g.flow_map(1.0, z0, M, S))) < 1e-3
    h = 1 / 50
    grid = np.arange(50) * h
    A, B = g.euler_affine(g.slope(grid, S), g.intercept(grid, M, S), h)
    z50 = euler(lambda t, z: g.velocity(t, z, M, S), z0, 50)
    assert np.max(np.abs(z50 - (A * z0 + B))) < 1e-10


def test_mixture_reduces_to_gaussian():
    mix = GaussianMixture1D([1.0], [M], [S])
    t = np.linspace(0, 1, 11)[:, None]
    x = np.linspace(-3, 4, 9)[None, :]
    assert np.allclose(mix.velocity(t, x), g.velocity(t, x, M, S))


def test_mixture_velocity_matches_binned_mean(rng):
    mix = GaussianMixture1D([0.3, 0.7], [-2.0, 2.0], [0.5, 0.5])
    n, t = N, 0.6
    x0 = rng.standard_normal(n)
    x1 = mix.sample(rng, n)
    xt = (1 - t) * x0 + t * x1
    d = x1 - x0
    for x in (-1.5, 0.0, 0.4, 1.5):
        sel = np.abs(xt - x) < 0.01
        se = d[sel].std() / np.sqrt(sel.sum())
        assert abs(d[sel].mean() - mix.velocity(t, x)) < 4 * se + 0.02
