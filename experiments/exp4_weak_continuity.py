"""Experiment 4: numerical check of the weak continuity equation

    d/dt E phi(X_t) = E[phi'(X_t) D] = E[phi'(X_t) v_t(X_t)]

for a smooth compactly supported bump phi.  The left side is a finite
difference of an exact quadrature; the right side is computed (i) by
quadrature and (ii) by two Monte Carlo estimators that use either the noisy
label D or its conditional mean v_t(X_t).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, stats

from common import M, S, SEED, dump
from flowreg import gaussian as g
from flowreg import style

C, R = 1.0, 1.5   # bump centre and half-width: supp(phi) = [C - R, C + R]


def phi(x):
    u = (np.asarray(x, dtype=float) - C) / R
    out = np.zeros_like(u)
    inside = np.abs(u) < 1
    out[inside] = np.exp(-1.0 / (1.0 - u[inside] ** 2))
    return out


def dphi(x):
    u = (np.asarray(x, dtype=float) - C) / R
    out = np.zeros_like(u)
    inside = np.abs(u) < 1
    ui = u[inside]
    out[inside] = np.exp(-1.0 / (1.0 - ui ** 2)) * (-2.0 * ui / (1.0 - ui ** 2) ** 2) / R
    return out


def expect(f, t):
    """E f(X_t) for X_t ~ N(tm, sigma_t^2), by adaptive quadrature over supp(phi)."""
    mu, sd = g.mean_xt(t, M), g.sd_xt(t, S)
    val, _ = integrate.quad(lambda x: f(np.array([x]))[0] * stats.norm.pdf(x, mu, sd),
                            C - R, C + R, epsabs=1e-13, epsrel=1e-11, limit=200)
    return val


def main():
    style.setup()
    rng = np.random.default_rng(SEED + 4)
    ts = np.linspace(0.0, 1.0, 21)
    h = 1e-4
    lhs, rhs = [], []
    for t in ts:
        if t - h < 0:      # second-order one-sided differences at the endpoints
            d = (-3 * expect(phi, t) + 4 * expect(phi, t + h) - expect(phi, t + 2 * h)) / (2 * h)
        elif t + h > 1:
            d = (3 * expect(phi, t) - 4 * expect(phi, t - h) + expect(phi, t - 2 * h)) / (2 * h)
        else:              # central difference in the interior
            d = (expect(phi, t + h) - expect(phi, t - h)) / (2 * h)
        lhs.append(d)
        rhs.append(expect(lambda x: dphi(x) * g.velocity(t, x, M, S), t))
    lhs, rhs = np.array(lhs), np.array(rhs)
    print("max |LHS - RHS| over t grid:", np.max(np.abs(lhs - rhs)), "at t =", ts[np.argmax(np.abs(lhs - rhs))])
    print("range of RHS values:", rhs.min(), rhs.max())

    n, reps = 1000, 2000
    mc_d = np.empty((len(ts), reps))
    mc_v = np.empty((len(ts), reps))
    for i, t in enumerate(ts):
        for r in range(reps):
            _, xt, d, _, _ = g.sample_pairs(rng, n, M, S, t=np.full(n, t))
            w = dphi(xt)
            mc_d[i, r] = np.mean(w * d)
            mc_v[i, r] = np.mean(w * g.velocity(t, xt, M, S))
    bias_d = np.abs(mc_d.mean(1) - rhs) / (mc_d.std(1, ddof=1) / np.sqrt(reps))
    bias_v = np.abs(mc_v.mean(1) - rhs) / (mc_v.std(1, ddof=1) / np.sqrt(reps))
    ratio = mc_d.std(1) / mc_v.std(1)
    print("max |MC mean - exact| in standard errors: D-label", bias_d.max(), " v-label", bias_v.max())
    print("sd ratio (D-label / v-label): min", ratio.min(), "median", np.median(ratio), "max", ratio.max())
    dump("exp4_weak_continuity", dict(
        t=ts.tolist(), lhs=lhs.tolist(), rhs=rhs.tolist(),
        max_abs_diff=float(np.max(np.abs(lhs - rhs))), n=n, reps=reps,
        max_z_D=float(bias_d.max()), max_z_v=float(bias_v.max()),
        sd_ratio_min=float(ratio.min()), sd_ratio_median=float(np.median(ratio)),
        sd_ratio_max=float(ratio.max())))

    # ---------------- figure ----------------
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.28, width_ratios=[1.6, 1]))
    ax = axs[0]
    for mc, col, lab in [(mc_d, style.ORANGE, r"MC of $\mathbb{E}[\varphi'(X_t)D]$"),
                         (mc_v, style.AQUA, r"MC of $\mathbb{E}[\varphi'(X_t)v_t(X_t)]$")]:
        lo, hi = np.percentile(mc, [2.5, 97.5], axis=1)
        ax.fill_between(ts, lo, hi, color=col, alpha=0.25, lw=0, label=lab + " (95% band)")
    tt = np.linspace(0, 1, 201)
    ax.plot(ts, lhs, "o", ms=4, color=style.INK, label=r"$\frac{d}{dt}\mathbb{E}\varphi(X_t)$ (finite diff.)")
    ax.plot(ts, rhs, "-", color=style.BLUE, lw=1.6, label=r"$\mathbb{E}[\varphi'(X_t)v_t(X_t)]$ (quadrature)")
    ax.set_xlabel("$t$")
    ax.set_title(r"weak continuity equation, bump $\varphi$ on $[-0.5,\,2.5]$")
    ax.legend(fontsize=6.5, loc="lower left")
    ax = axs[1]
    ax.plot(ts, ratio, "o-", ms=3.5, color=style.BLUE)
    ax.axhline(1, color=style.INK2, lw=0.8, ls=":")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("$t$")
    ax.set_title("MC sd ratio: label $D$ / label $v_t(X_t)$")
    style.save(fig, "fig_weak_continuity")


if __name__ == "__main__":
    main()
