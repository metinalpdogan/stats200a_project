"""Experiment 6: a toy robot task -- choosing a waypoint around an obstacle.

A robot goes from START = (-3, 0) to GOAL = (3, 0) through one waypoint w, i.e.
along the two segments START -> w -> GOAL.  A round obstacle of radius 0.8 sits
at (c, 0), where the context c ~ U[-1, 1] is observed.  Demonstrations pass
either ABOVE or BELOW the obstacle with probability 1/2 each, so for a given c
the waypoint distribution has two modes.

    ordinary regression:  predict w from c by least squares (MLP).  It learns
                          E[w | c], which is the average of the two modes and
                          lies inside the obstacle.
    flow matching:        learn v_t(x | c) = E[w - X0 | X_t = x, c] by least
                          squares, then sample w by solving the ODE from X0 ~ N(0, I).
Both models use the same network, the same number of training epochs and the
same squared-error loss; only the regression target differs.
"""
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.neural_network import MLPRegressor

from common import SEED, dump
from flowreg import style
from flowreg.ode import euler

START = np.array([-3.0, 0.0])
GOAL = np.array([3.0, 0.0])
RADIUS = 0.8
N_DEMO = 100_000
N_STEPS = 100


def seg_dist(p, a, b):
    """Distance from points p (n,2) to segments a->b (a, b of shape (n,2) or (2,))."""
    ab = b - a
    u = np.clip(np.sum((p - a) * ab, axis=-1) / np.sum(ab * ab, axis=-1), 0, 1)
    return np.linalg.norm(p - (a + u[..., None] * ab), axis=-1)


def collides(w, c):
    centre = np.column_stack([c, np.zeros_like(c)])
    d1 = seg_dist(centre, START, w)
    d2 = seg_dist(centre, w, GOAL)
    return np.minimum(d1, d2) < RADIUS


def demonstrations(rng, n):
    """Collision-free demo waypoints; rejection sampling keeps only valid ones."""
    out_c, out_w = [], []
    while sum(len(x) for x in out_c) < n:
        c = rng.uniform(-1, 1, n)
        side = rng.choice([-1.0, 1.0], n)
        w = np.column_stack([c + 0.25 * rng.standard_normal(n),
                             side * (1.6 + 0.15 * rng.standard_normal(n))])
        ok = ~collides(w, c)
        out_c.append(c[ok])
        out_w.append(w[ok])
    return np.concatenate(out_c)[:n], np.concatenate(out_w)[:n]


def mlp(epochs=150):
    return MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh", solver="adam",
                        learning_rate_init=2e-3, batch_size=512, max_iter=epochs, tol=0,
                        n_iter_no_change=1000, random_state=0)


def main():
    style.setup()
    rng = np.random.default_rng(SEED + 6)
    c, w = demonstrations(rng, N_DEMO)
    print("demo collision rate (should be 0):", collides(w, c).mean(),
          " fraction above:", np.mean(w[:, 1] > 0))

    with warnings.catch_warnings():  # fixed number of epochs on purpose
        warnings.simplefilter("ignore")
        t0 = time.time()
        reg = mlp().fit(c[:, None], w)
        print(f"ordinary regression trained in {time.time() - t0:.1f}s")

        # flow-matching training tuples
        x0 = rng.standard_normal((N_DEMO, 2))
        t = rng.uniform(0, 1, N_DEMO)
        xt = (1 - t)[:, None] * x0 + t[:, None] * w
        t0 = time.time()
        fm = mlp().fit(np.column_stack([t, xt, c]), w - x0)
        print(f"flow-matching field trained in {time.time() - t0:.1f}s")

    def sample_fm(cval, n, rng_):
        cc = np.full(n, cval)
        z0 = rng_.standard_normal((n, 2))
        v = lambda tt, z: fm.predict(np.column_stack([np.full(n, tt), z, cc]))
        return euler(v, z0, N_STEPS)

    # ---- evaluation on a grid of contexts ----
    rows = []
    for cval in np.linspace(-1, 1, 9):
        wr = reg.predict(np.array([[cval]]))
        ws = sample_fm(cval, 1000, rng)
        cc = np.full(len(ws), cval)
        rows.append(dict(c=float(cval),
                         reg_w=wr[0].tolist(), reg_collides=bool(collides(wr, np.array([cval]))[0]),
                         fm_collision_rate=float(collides(ws, cc).mean()),
                         fm_frac_above=float(np.mean(ws[:, 1] > 0)),
                         fm_mean_abs_y=float(np.mean(np.abs(ws[:, 1])))))
        print(rows[-1])
    summary = dict(
        reg_collision_rate=float(np.mean([r["reg_collides"] for r in rows])),
        fm_collision_rate=float(np.mean([r["fm_collision_rate"] for r in rows])),
        fm_frac_above=float(np.mean([r["fm_frac_above"] for r in rows])),
        reg_max_abs_y=float(np.max([abs(r["reg_w"][1]) for r in rows])),
    )
    print(summary)
    dump("exp6_robot", dict(n_demo=N_DEMO, steps=N_STEPS, radius=RADIUS, rows=rows, summary=summary))

    # ---------------- figure ----------------
    cshow = 0.3
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True, gridspec_kw=dict(wspace=0.08))
    sel = np.abs(c - cshow) < 0.03
    demo_w = w[sel][:60]
    wr = reg.predict(np.array([[cshow]]))[0]
    ws = sample_fm(cshow, 60, np.random.default_rng(3))
    panels = [("demonstrations", demo_w, style.INK2),
              ("ordinary regression  $\\hat{\\mathbb{E}}[w\\mid c]$", wr[None, :], style.ORANGE),
              ("flow matching samples", ws, style.BLUE)]
    for ax, (title, pts, col) in zip(axs, panels):
        ax.add_patch(Circle((cshow, 0), RADIUS, color=style.OBST, alpha=0.5, lw=0))
        for p in pts:
            ax.plot([START[0], p[0], GOAL[0]], [START[1], p[1], GOAL[1]], color=col,
                    lw=1.6 if len(pts) == 1 else 0.6, alpha=1 if len(pts) == 1 else 0.55)
        ax.plot(pts[:, 0], pts[:, 1], "o", ms=4 if len(pts) == 1 else 2.2, color=col)
        ax.plot(*START, "s", color=style.INK, ms=4)
        ax.plot(*GOAL, "*", color=style.INK, ms=7)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(-2.4, 2.4)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].text(cshow, 0, "obstacle", ha="center", va="center", fontsize=7, color=style.INK)
    axs[1].text(0.0, -2.2, "path goes through the obstacle", ha="center", fontsize=7, color=style.INK)
    style.save(fig, "fig_robot")


if __name__ == "__main__":
    main()
