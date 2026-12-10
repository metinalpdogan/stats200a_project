"""Experiment 2: separate regression error from Euler discretisation error.

Four ways to produce samples at t = 1 from Z_0 ~ N(0, 1):
    exact flow      Z_1 = psi_1(Z_0) = m + s Z_0                (no error)
    exact field + Euler(N)                                       (discretisation only)
    fitted field + (essentially exact) Euler with N = 4096       (regression only)
    fitted field + Euler(N)                                      (both)

Every field here is affine in x, so N Euler steps map Z_0 to A Z_0 + B and the
output law is exactly N(B, A^2).  Hence the W2 distance to the target N(m, s^2)
is available in closed form and no sampling noise enters the comparison other
than the regression noise itself.  The fitted field is built ONCE: an OLS fit
of D on X_t with n fresh tuples at each of 51 equally spaced times, linearly
interpolated in t.  The same fitted field is then used for every step count N.
"""
import numpy as np
import matplotlib.pyplot as plt

from common import M, S, SEED, dump
from flowreg import gaussian as g
from flowreg import style
from flowreg.ode import euler

STEPS = [2, 4, 8, 16, 32, 64, 128, 256, 512]
NS = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
REPS = 200
KNOTS = np.linspace(0.0, 1.0, 51)   # times where the regression is fitted
FINE = 4096                          # "essentially exact" ODE solve


def fit_field(rng, n):
    """Fit OLS of D on X_t at each knot time (n fresh tuples per knot).

    The fitted field is the piecewise-linear interpolation in t of the fitted
    slopes and intercepts.  It is fitted ONCE and then reused for every Euler
    step size, so regression error and discretisation error are separated.
    """
    a = np.empty(len(KNOTS))
    b = np.empty(len(KNOTS))
    for k, t in enumerate(KNOTS):
        _, xt, d, _, _ = g.sample_pairs(rng, n, M, S, t=np.full(n, t))
        a[k], b[k] = g.ols(xt, d)
    return a, b


def euler_out(a_knots, b_knots, N):
    """Law N(B, A^2) of Euler(N) applied to the interpolated affine field."""
    h = 1.0 / N
    grid = np.arange(N) * h
    return g.euler_affine(np.interp(grid, KNOTS, a_knots), np.interp(grid, KNOTS, b_knots), h)


def w2_affine(a, b, h):
    A, B = g.euler_affine(a, b, h)
    return g.w2_gauss(B, A, M, S), A, B


def main():
    style.setup()
    rng = np.random.default_rng(SEED + 2)

    # (1) discretisation error of the exact field
    disc = []
    for N in STEPS:
        h = 1.0 / N
        grid = np.arange(N) * h
        w, A, B = w2_affine(g.slope(grid, S), g.intercept(grid, M, S), h)
        disc.append(dict(N=N, w2=float(w), mean=float(B), sd=float(A)))
        print(f"exact field, N={N:4d}: output N({B:.4f}, {A:.4f}^2), W2={w:.2e}")

    # sanity check of the affine shortcut against actual sample Euler
    z0 = rng.standard_normal(100_000)
    z = euler(lambda t, x: g.velocity(t, x, M, S), z0, 16)
    print("sample Euler N=16 mean/sd:", z.mean(), z.std(), " closed form:", disc[3]["mean"], disc[3]["sd"])

    # (2) fitted fields: regression-only error (fine ODE solve) and total error
    a_ex, b_ex = g.slope(KNOTS, S), g.intercept(KNOTS, M, S)
    A, B = euler_out(a_ex, b_ex, FINE)
    interp_bias = float(g.w2_gauss(B, A, M, S))
    print(f"exact coefficients at knots, interpolated, N={FINE}: W2={interp_bias:.2e} (interpolation+Euler floor)")
    N_SHOW = [8, 32, 512]
    table = {"reg": [], **{str(N): [] for N in N_SHOW}}
    for n in NS:
        errs = {k: np.empty(REPS) for k in table}
        for r in range(REPS):
            a, b = fit_field(rng, n)
            A, B = euler_out(a, b, FINE)
            errs["reg"][r] = g.w2_gauss(B, A, M, S)
            for N in N_SHOW:
                A, B = euler_out(a, b, N)
                errs[str(N)][r] = g.w2_gauss(B, A, M, S)
        for k in table:
            table[k].append(dict(n=n, mean=float(errs[k].mean()), sd=float(errs[k].std(ddof=1))))
        print(f"n={n:6d}  " + "  ".join(f"{k}:{errs[k].mean():.4f}" for k in table))
    disc_at = {str(N): float(g.w2_gauss(*euler_out(a_ex, b_ex, N)[::-1], M, S)) for N in N_SHOW}
    print("discretisation error of the (interpolated) exact field:", disc_at)
    # empirical slope of regression error vs n for the fine grid
    xs = np.log([r["n"] for r in table["reg"]])
    ys = np.log([r["mean"] for r in table["reg"]])
    slope_n = float(np.polyfit(xs, ys, 1)[0])
    xs = np.log([d["N"] for d in disc])
    ys = np.log([d["w2"] for d in disc])
    slope_N = float(np.polyfit(xs[3:], ys[3:], 1)[0])
    print(f"log-log slope: regression error vs n = {slope_n:.3f}, Euler error vs N = {slope_N:.3f}")
    dump("exp2_error_decomposition", dict(disc=disc, table=table, disc_at=disc_at, interp_bias=interp_bias,
                                          knots=len(KNOTS),
                                          slope_n=slope_n, slope_N=slope_N, reps=REPS))

    # ---------------- figure ----------------
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    Ns = np.array([d["N"] for d in disc])
    ax.loglog(Ns, [d["w2"] for d in disc], "o-", color=style.BLUE, ms=4, label="exact field + Euler")
    ax.loglog(Ns, disc[3]["w2"] * Ns[3] / Ns, ":", color=style.INK2, lw=1, label=r"reference $\propto N^{-1}$")
    ax.set_xlabel("Euler steps $N$")
    ax.set_ylabel(r"$W_2(\mathrm{law}(\hat Z_1),\,\mathcal{N}(m,s^2))$")
    ax.set_title("discretisation error only")
    ax.legend(fontsize=7)

    ax = axs[1]
    ns = np.array(NS)
    colors = {"8": style.AQUA, "32": style.ORANGE}
    for N in ["8", "32"]:
        ax.loglog(ns, [r["mean"] for r in table[N]], "o-", ms=3.5, color=colors[N],
                  label=f"fitted field, Euler $N={N}$")
        ax.axhline(disc_at[N], color=colors[N], lw=0.9, ls="--")
    ax.loglog(ns, [r["mean"] for r in table["reg"]], "o-", ms=3.5, color=style.BLUE,
              label="fitted field, exact ODE")
    ref = table["reg"][0]["mean"] * np.sqrt(NS[0] / ns)
    ax.loglog(ns, ref, ":", color=style.INK2, lw=1, label=r"reference $\propto n^{-1/2}$")
    ax.set_xlabel("regression samples $n$ per fitting time")
    ax.set_title("fitted field (dashed: exact field, same $N$)")
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    style.save(fig, "fig_error_decomposition")


if __name__ == "__main__":
    main()
