"""Experiment 5: two-Gaussian mixture target.

Target X1 ~ 0.3 N(-2, 0.5^2) + 0.7 N(2, 0.5^2), source X0 ~ N(0, 1).
We compare three velocity fields, each integrated with Euler:
    (Euler with N = 200 steps for all three)
    exact     v_t(x) = E[D | X_t = x] in closed form (flowreg.mixture)
    MLP       small neural net (2 hidden layers of 64) trained on (t, X_t) -> D
    affine    OLS of D on X_t at 51 times (the best predictor that is affine in x)
"""
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.neural_network import MLPRegressor

from common import SEED, dump
from flowreg import gaussian as g
from flowreg import style
from flowreg.mixture import GaussianMixture1D
from flowreg.ode import euler

MIX = GaussianMixture1D([0.3, 0.7], [-2.0, 2.0], [0.5, 0.5])
N_TRAIN = 200_000
N_GEN = 50_000
N_STEPS = 200
KNOTS = np.linspace(0, 1, 51)


def training_data(rng, n, t=None):
    x0 = rng.standard_normal(n)
    x1 = MIX.sample(rng, n)
    if t is None:
        t = rng.uniform(0, 1, n)
    return t, (1 - t) * x0 + t * x1, x1 - x0


def main():
    style.setup()
    rng = np.random.default_rng(SEED + 5)

    # ---- train MLP ----
    t, xt, d = training_data(rng, N_TRAIN)
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", solver="adam",
                       learning_rate_init=2e-3, batch_size=512, max_iter=60, tol=0,
                       n_iter_no_change=1000, random_state=0)
    t0 = time.time()
    with warnings.catch_warnings():  # we deliberately run a fixed number of epochs
        warnings.simplefilter("ignore")
        mlp.fit(np.column_stack([t, xt]), d)
    print(f"MLP trained in {time.time() - t0:.1f}s, final training loss {mlp.loss_curve_[-1] * 2:.4f}")

    def v_mlp(tt, x):
        return mlp.predict(np.column_stack([np.full_like(x, tt), x]))

    # ---- fit affine model ----
    a_k, b_k = np.empty(len(KNOTS)), np.empty(len(KNOTS))
    for k, tk in enumerate(KNOTS):
        _, x_, d_ = training_data(rng, 4000, t=np.full(4000, tk))
        a_k[k], b_k[k] = g.ols(x_, d_)

    def v_aff(tt, x):
        return np.interp(tt, KNOTS, a_k) * x + np.interp(tt, KNOTS, b_k)

    def v_exact(tt, x):
        return MIX.velocity(tt, x)

    # sanity: fitted affine coefficients vs closed-form best affine field
    sd1 = np.sqrt(MIX.var)
    aff_err = np.max(np.abs(a_k - g.slope(KNOTS, sd1)))
    print(f"affine fit: max |a_hat - a_best| = {aff_err:.3f}")

    # ---- held-out regression loss of each field ----
    t, xt, d = training_data(rng, 500_000)
    fields = {"exact": lambda: MIX.velocity(t, xt),
              "MLP": lambda: mlp.predict(np.column_stack([t, xt])),
              "affine": lambda: np.interp(t, KNOTS, a_k) * xt + np.interp(t, KNOTS, b_k)}
    losses = {k: float(np.mean((d - f()) ** 2)) for k, f in fields.items()}
    v_true = MIX.velocity(t, xt)
    field_err = {k: float(np.mean((f() - v_true) ** 2)) for k, f in fields.items()}
    print("held-out FM loss:", losses)
    print("E|v_hat - v|^2:", field_err)

    # ---- generate ----
    z0 = rng.standard_normal(N_GEN)
    target_big = MIX.sample(rng, 1_000_000)
    # sampling floor: W1 between a fresh exact target sample of size N_GEN and the
    # reference sample (averaged over 20 draws, since a single draw is noisy)
    floors = [stats.wasserstein_distance(MIX.sample(rng, N_GEN), target_big) for _ in range(20)]
    floor, floor_sd = float(np.mean(floors)), float(np.std(floors, ddof=1))
    out, paths = {}, {}
    for name, v in [("exact", v_exact), ("MLP", v_mlp), ("affine", v_aff)]:
        z1, ts, path = euler(v, z0, N_STEPS, return_path=True)
        paths[name] = path[:, :40]
        out[name] = dict(
            w1=float(stats.wasserstein_distance(z1, target_big)),
            right_mode=float(np.mean(z1 > 0)),
            mean=float(z1.mean()), var=float(z1.var()),
            loss=losses[name], field_err=field_err[name], samples=z1)
        print(name, {k: round(v, 4) for k, v in out[name].items() if k != "samples"})
    print(f"W1 noise floor (fresh target sample of size {N_GEN}): {floor:.4f} +- {floor_sd:.4f}")
    print(f"target mean {MIX.mean:.3f} var {MIX.var:.3f} right-mode weight 0.7")
    dump("exp5_mixture", dict(
        n_train=N_TRAIN, n_gen=N_GEN, steps=N_STEPS, w1_floor=floor, w1_floor_sd=floor_sd,
        target=dict(mean=MIX.mean, var=MIX.var, right_mode=0.7),
        mlp_epochs=len(mlp.loss_curve_), affine_coef_err=float(aff_err),
        results={k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in out.items()}))

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(7.0, 4.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1], hspace=0.5, wspace=0.3)
    tt = np.linspace(0, 1, 121)
    xs = np.linspace(-4, 4, 300)
    T, X = np.meshgrid(tt, xs)
    dens = MIX.marginal_pdf(T, X)
    dens = dens / dens.max(axis=0, keepdims=True)
    cols = {"exact": style.BLUE, "MLP": style.ORANGE, "affine": style.AQUA}
    titles = {"exact": "exact field $v_t$", "MLP": "learned field (MLP)", "affine": "best affine field"}
    for j, name in enumerate(["exact", "MLP", "affine"]):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(dens, origin="lower", aspect="auto", cmap="Greys", alpha=0.35,
                  extent=[0, 1, xs[0], xs[-1]], vmin=0, vmax=1.4)
        ax.plot(np.linspace(0, 1, N_STEPS + 1), paths[name], color=cols[name], lw=0.7, alpha=0.9)
        ax.set_xlim(0, 1)
        ax.set_ylim(xs[0], xs[-1])
        ax.grid(False)
        ax.set_title(titles[name])
        ax.set_xlabel("$t$")
        if j == 0:
            ax.set_ylabel("position (grey: law of $X_t$)")
        else:
            ax.set_yticklabels([])
        ax2 = fig.add_subplot(gs[1, j])
        bins = np.linspace(-4, 4, 70)
        ax2.hist(out[name]["samples"], bins=bins, density=True, color=cols[name], alpha=0.55, lw=0)
        ax2.plot(xs, MIX.pdf(xs), color=style.INK, lw=1.1)
        ax2.set_title(f"$Z_1$: $W_1$ = {out[name]['w1']:.3f}, P($Z_1>0$) = {out[name]['right_mode']:.2f}",
                      fontsize=7.5)
        ax2.set_yticks([])
        ax2.grid(False)
        ax2.set_xlabel("$x$")
    style.save(fig, "fig_mixture")


if __name__ == "__main__":
    main()
