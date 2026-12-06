"""Explicit Euler solver for dZ/dt = v(t, Z) on [0, 1]."""
from __future__ import annotations

import numpy as np


def euler(v, z0, n_steps, return_path=False):
    """Integrate dZ/dt = v(t, Z) from t=0 to t=1 with n_steps Euler steps.

    ``v(t, z)`` receives a scalar t and an array z of shape (n,) or (n, d).
    """
    h = 1.0 / n_steps
    z = np.array(z0, dtype=float, copy=True)
    path = [z.copy()] if return_path else None
    for k in range(n_steps):
        z = z + h * v(k * h, z)
        if return_path:
            path.append(z.copy())
    if return_path:
        return z, np.linspace(0.0, 1.0, n_steps + 1), np.stack(path)
    return z
