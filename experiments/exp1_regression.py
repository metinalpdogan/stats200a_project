"""Experiment 1: affine regression of D on X_t at fixed times.

For each selected t we draw n training tuples, fit OLS  D ~ b + a X_t,  and
repeat R times.  We compare the fitted (a, b) with the exact slope/intercept
and the empirical spread with the textbook OLS standard errors

    se(a) ~ sqrt(Var(D|X_t) / (n Var X_t)) = s / (sigma_t^2 sqrt n),
    se(b) ~ sqrt(Var(D|X_t) (1 + (E X_t)^2 / Var X_t) / n).
"""
import numpy as np
import matplotlib.pyplot as plt

from common import M, S, SEED, dump
from flowreg import gaussian as g
from flowreg import style

TIMES = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
N_TRAIN = 1000
REPS = 2000


def main():
    style.setup()
    rng = np.random.default_rng(SEED)
    rows = []
    for t in TIMES:
        a_hat, b_hat, mse = np.empty(REPS), np.empty(REPS), np.empty(REPS)
        for r in range(REPS):
            _, xt, d, _, _ = g.sample_pairs(rng, N_TRAIN, M, S, t=np.full(N_TRAIN, t))
            a_hat[r], b_hat[r] = g.ols(xt, d)
            mse[r] = np.mean((d - (a_hat[r] * xt + b_hat[r])) ** 2)
        cv = g.cond_var(t, S)
        se_a = np.sqrt(cv / (N_TRAIN * g.var_xt(t, S)))
        se_b = np.sqrt(cv * (1 + g.mean_xt(t, M) ** 2 / g.var_xt(t, S)) / N_TRAIN)
        rows.append(dict(
            t=t,
            a_exact=float(g.slope(t, S)), a_mean=float(a_hat.mean()),
            a_sd=float(a_hat.std(ddof=1)), a_se_theory=float(se_a),
            b_exact=float(g.intercept(t, M, S)), b_mean=float(b_hat.mean()),
            b_sd=float(b_hat.std(ddof=1)), b_se_theory=float(se_b),
            resid_mse=float(mse.mean()), cond_var=float(cv),
            a_cover=float(np.mean(np.abs(a_hat - g.slope(t, S)) < 1.96 * se_a)),
        ))
        r_ = rows[-1]
        print(f"t={t:4.2f}  a={r_['a_exact']:+.4f} fit {r_['a_mean']:+.4f}±{r_['a_sd']:.4f} (se {se_a:.4f})"
              f"  b={r_['b_exact']:+.4f} fit {r_['b_mean']:+.4f}±{r_['b_sd']:.4f} (se {se_b:.4f})"
              f"  MSE {r_['resid_mse']:.4f} vs {cv:.4f}")

    # integrated (flow-matching) loss: exact field vs. a few wrong fields
    t, xt, d, _, _ = g.sample_pairs(rng, 2_000_000, M, S)
    losses = {
        "exact v_t": float(np.mean((d - g.velocity(t, xt, M, S)) ** 2)),
        "constant m (ignore x)": float(np.mean((d - M) ** 2)),
        "v_t with slope +10%": float(np.mean((d - (1.1 * g.slope(t, S) * xt + g.intercept(t, M, S))) ** 2)),
        "pi*s/2 (theory)": float(g.integrated_min_loss(S)),
    }
    print(losses)
    dump("exp1_regression", dict(m=M, s=S, n=N_TRAIN, reps=REPS, rows=rows, losses=losses))

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(7.0, 4.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.32)
    show_t = [0.25, 0.5, 0.75]
    for j, t in enumerate(show_t):
        ax = fig.add_subplot(gs[0, j])
        _, xt, d, _, _ = g.sample_pairs(rng, 400, M, S, t=np.full(400, t))
        a_hat, b_hat = g.ols(xt, d)
        ax.scatter(xt, d, s=5, color=style.INK2, alpha=0.35, lw=0, label="samples $(X_t,D)$")
        xs = np.linspace(xt.min(), xt.max(), 50)
        ax.plot(xs, g.velocity(t, xs, M, S), color=style.BLUE, lw=2, label="exact $v_t$")
        ax.plot(xs, a_hat * xs + b_hat, color=style.ORANGE, lw=1.6, ls="--", label="OLS fit (n=400)")
        ax.set_title(f"$t={t}$")
        ax.set_xlabel("$X_t$")
        if j == 0:
            ax.set_ylabel("$D=X_1-X_0$")
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3,
                       bbox_to_anchor=(0.5, 1.03), fontsize=7.5, markerscale=2)

    tt = np.linspace(0, 1, 300)
    for j, (key, lab, fn) in enumerate([("a", "slope $a_t$", lambda t: g.slope(t, S)),
                                        ("b", "intercept $b_t$", lambda t: g.intercept(t, M, S))]):
        ax = fig.add_subplot(gs[1, j])
        ax.plot(tt, fn(tt), color=style.BLUE, lw=2, label="exact")
        ts = [r["t"] for r in rows]
        ax.errorbar(ts, [r[f"{key}_mean"] for r in rows], yerr=[2 * r[f"{key}_sd"] for r in rows],
                    fmt="o", ms=4, color=style.ORANGE, capsize=2, lw=1.2,
                    label=f"OLS mean $\\pm$2 sd ({REPS} reps)")
        ax.set_xlabel("$t$")
        ax.set_title(lab)
        if j == 0:
            ax.legend(loc="upper left", fontsize=6.5)

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(tt, g.cond_var(tt, S), color=style.BLUE, lw=2, label=r"$\mathrm{Var}(D\mid X_t)=s^2/\sigma_t^2$")
    ax.plot([r["t"] for r in rows], [r["resid_mse"] for r in rows], "o", ms=4, color=style.ORANGE,
            label="OLS residual MSE")
    ax.set_xlabel("$t$")
    ax.set_title("irreducible loss")
    ax.legend(loc="upper left", fontsize=6.5)
    style.save(fig, "fig_regression")


if __name__ == "__main__":
    main()
