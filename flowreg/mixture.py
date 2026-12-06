"""Exact conditional velocity for a Gaussian-mixture target.

Target X1 ~ sum_k w_k N(m_k, s_k^2), source X0 ~ N(0, 1), independent.
Conditionally on the component label K = k we are back in the Gaussian case,
so with the tower property

    v_t(x) = sum_k P(K = k | X_t = x) * v_t^{(k)}(x),
    P(K = k | X_t = x)  propto  w_k * N(x; t m_k, sigma_{k,t}^2),

where v_t^{(k)} is the Gaussian velocity of ``flowreg.gaussian.velocity``.
"""
from __future__ import annotations

import numpy as np

from . import gaussian as g


class GaussianMixture1D:
    def __init__(self, weights, means, sds):
        self.w = np.asarray(weights, dtype=float)
        self.w = self.w / self.w.sum()
        self.m = np.asarray(means, dtype=float)
        self.s = np.asarray(sds, dtype=float)

    # --- target law -----------------------------------------------------
    def sample(self, rng, n):
        k = rng.choice(len(self.w), size=n, p=self.w)
        return self.m[k] + self.s[k] * rng.standard_normal(n)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)[..., None]
        z = (x - self.m) / self.s
        return np.sum(self.w * np.exp(-0.5 * z ** 2) / (np.sqrt(2 * np.pi) * self.s), axis=-1)

    @property
    def mean(self):
        return float(np.sum(self.w * self.m))

    @property
    def var(self):
        return float(np.sum(self.w * (self.s ** 2 + self.m ** 2)) - self.mean ** 2)

    # --- marginal of X_t and exact velocity -----------------------------
    def _component_terms(self, t, x):
        t = np.asarray(t, dtype=float)[..., None]
        x = np.asarray(x, dtype=float)[..., None]
        var = (1 - t) ** 2 + t ** 2 * self.s ** 2
        logp = np.log(self.w) - 0.5 * (x - t * self.m) ** 2 / var - 0.5 * np.log(2 * np.pi * var)
        vk = ((t * self.s ** 2 - (1 - t)) / var) * x + self.m * (1 - t) / var
        return logp, vk

    def marginal_pdf(self, t, x):
        logp, _ = self._component_terms(t, x)
        return np.exp(logp).sum(axis=-1)

    def velocity(self, t, x):
        logp, vk = self._component_terms(t, x)
        logp = logp - logp.max(axis=-1, keepdims=True)
        post = np.exp(logp)
        post /= post.sum(axis=-1, keepdims=True)
        return np.sum(post * vk, axis=-1)

    def best_affine_velocity(self, t, x):
        """Best predictor of D that is affine in x (moment-matched Gaussian field)."""
        return g.velocity(t, x, self.mean, np.sqrt(self.var))
