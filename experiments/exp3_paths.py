"""Experiment 3: same marginals, different paths.

(a) training interpolations X_t = (1-t) X0 + t X1 (straight, crossing lines)
(b) ODE trajectories Z_t started from the same X0 (curved, never crossing)
(c) marginal check: histograms of X_t and of Euler-evolved Z_t vs N(tm, sigma_t^2)
Also prints the coupling statistics of (X0, X1) versus (Z0, Z1).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.integrate import trapezoid

from common import M, S, SEED, dump
from flowreg import gaussian as g
from flowreg import style
from flowreg.ode import euler

N_STEPS = 1000


def density_background(ax, tt, xs):
    T, X = np.meshgrid(tt, xs)
    dens = stats.norm.pdf(X, g.mean_xt(T, M), g.sd_xt(T, S))
    dens = dens / dens.max(axis=0, keepdims=True)  # normalise per time column
    ax.imshow(dens, origin="lower", aspect="auto", cmap="Greys", alpha=0.35,
              extent=[tt[0], tt[-1], xs[0], xs[-1]], vmin=0, vmax=1.4)


def main():
    style.setup()
    rng = np.random.default_rng(SEED + 3)

    # ---- large-sample checks ----
    n = 200_000
    x0 = rng.standard_normal(n)
    x1 = M + S * rng.standard_normal(n)
    z1, ts, path = euler(lambda t, z: g.velocity(t, z, M, S), x0, N_STEPS, return_path=True)
    checks = []
    for t in [0.25, 0.5, 0.75, 1.0]:
        k = int(round(t * N_STEPS))
        xt = (1 - t) * x0 + t * x1
        zt = path[k]
        ks_x = stats.kstest(xt, "norm", args=(g.mean_xt(t, M), g.sd_xt(t, S))).statistic
        ks_z = stats.kstest(zt, "norm", args=(g.mean_xt(t, M), g.sd_xt(t, S))).statistic
        checks.append(dict(t=t, mean_exact=float(g.mean_xt(t, M)), sd_exact=float(g.sd_xt(t, S)),
                           mean_X=float(xt.mean()), sd_X=float(xt.std()),
                           mean_Z=float(zt.mean()), sd_Z=float(zt.std()),
                           ks_X=float(ks_x), ks_Z=float(ks_z)))
        print(checks[-1])

    # Kinetic energies int_0^1 E|velocity|^2 dt
    tt = np.linspace(0, 1, 20001)
    ke_ode = float(trapezoid(g.dsd_xt(tt, S) ** 2 + M ** 2, tt))
    coupling = dict(
        corr_X=float(np.corrcoef(x0, x1)[0, 1]), corr_Z=float(np.corrcoef(x0, z1)[0, 1]),
        msd_X=float(np.mean((x1 - x0) ** 2)), msd_X_theory=M ** 2 + S ** 2 + 1,
        msd_Z=float(np.mean((z1 - x0) ** 2)), msd_Z_theory=M ** 2 + (1 - S) ** 2,
        ke_ode=ke_ode, ke_straight=M ** 2 + S ** 2 + 1, w2sq=M ** 2 + (1 - S) ** 2,
        max_err_flow_map=float(np.max(np.abs(z1 - g.flow_map(1.0, x0, M, S)))),
    )
    print(coupling)
    dump("exp3_paths", dict(checks=checks, coupling=coupling, n=n, steps=N_STEPS))

    # ---------------- figure ----------------
    k_show = 30
    r2 = np.random.default_rng(7)
    a0 = r2.standard_normal(k_show)
    a1 = M + S * r2.standard_normal(k_show)
    tt = np.linspace(0, 1, 101)
    xs = np.linspace(-3.2, 4.0, 300)
    _, tz, zpath = euler(lambda t, z: g.velocity(t, z, M, S), a0, 100, return_path=True)

    fig = plt.figure(figsize=(7.0, 4.1))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.5, wspace=0.42)
    ax1 = fig.add_subplot(gs[0, :2])
    ax2 = fig.add_subplot(gs[0, 2:], sharey=ax1)
    for ax in (ax1, ax2):
        density_background(ax, tt, xs)
        ax.set_xlabel("$t$")
        ax.set_xlim(0, 1)
        ax.set_ylim(xs[0], xs[-1])
        ax.grid(False)
    for i in range(k_show):
        ax1.plot([0, 1], [a0[i], a1[i]], color=style.ORANGE, lw=0.8, alpha=0.8)
        ax2.plot(tz, zpath[:, i], color=style.BLUE, lw=0.8, alpha=0.9)
    ax1.set_ylabel("position")
    ax1.set_title(r"training paths $X_t=(1-t)X_0+tX_1$ (cross)")
    ax2.set_title(r"ODE paths $\dot Z_t=v_t(Z_t)$, $Z_0=X_0$ (never cross)")
    plt.setp(ax2.get_yticklabels(), visible=False)

    for j, t in enumerate([0.25, 0.5, 0.75, 1.0]):
        ax = fig.add_subplot(gs[1, j])
        k = int(round(t * N_STEPS))
        xt = (1 - t) * x0[:50_000] + t * x1[:50_000]
        bins = np.linspace(g.mean_xt(t, M) - 4 * g.sd_xt(t, S), g.mean_xt(t, M) + 4 * g.sd_xt(t, S), 45)
        ax.hist(xt, bins=bins, density=True, histtype="step", color=style.ORANGE, lw=1.3, label="$X_t$")
        ax.hist(path[k][:50_000], bins=bins, density=True, histtype="step", color=style.BLUE, lw=1.3,
                ls="--", label="$Z_t$ (Euler)")
        u = np.linspace(bins[0], bins[-1], 300)
        ax.plot(u, stats.norm.pdf(u, g.mean_xt(t, M), g.sd_xt(t, S)), color=style.INK, lw=0.9,
                label=r"$\mathcal{N}(tm,\sigma_t^2)$")
        ax.set_title(f"$t={t}$")
        ax.set_yticks([])
        ax.grid(False)
        if j == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3,
                       bbox_to_anchor=(0.5, -0.05), fontsize=7.5)
    style.save(fig, "fig_paths")


if __name__ == "__main__":
    main()
