"""Animated GIF of the robot waypoint task (Experiment 6), for the slides.

Trains the same two models as exp6_robot.py (same seed, data and network), then animates:
  1. flow matching: noise points X_0 ~ N(0, I) follow the learned velocity and split into
     the two valid modes (above / below the obstacle); ordinary regression gives one answer,
     the average E[w | c], which lies inside the obstacle;
  2. both robots drive START -> waypoint -> GOAL; the regression robot hits the obstacle.

    python experiments/make_robot_gif.py        # writes figures/robot_flow.gif (~1 min)
"""
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from common import SEED
from exp6_robot import GOAL, N_DEMO, N_STEPS, RADIUS, START, demonstrations, mlp
from flowreg import style

C_SHOW = 0.3      # obstacle position shown (as in the report figure)
N_PART = 200      # flow-matching particles shown in phase 1
N_ROBOT = 40      # of which this many are driven in phase 2
FPS = 12
SUB = 2           # show every SUB-th Euler step


def train():
    """Identical to exp6_robot.main() up to and including model fitting."""
    rng = np.random.default_rng(SEED + 6)
    c, w = demonstrations(rng, N_DEMO)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg = mlp().fit(c[:, None], w)
        x0 = rng.standard_normal((N_DEMO, 2))
        t = rng.uniform(0, 1, N_DEMO)
        xt = (1 - t)[:, None] * x0 + t[:, None] * w
        fm = mlp().fit(np.column_stack([t, xt, c]), w - x0)
    return c, w, reg, fm


def drive(wp, s):
    """Robot position at progress s in [0, 1] along START -> wp -> GOAL (half the time per leg),
    stopped at the first point inside the obstacle. Returns (positions, crashed)."""
    s_grid = np.linspace(0, 1, 201)
    s_grid = s_grid[s_grid <= s + 1e-12]
    first = np.clip(2 * s_grid, 0, 1)[:, None, None]
    second = np.clip(2 * s_grid - 1, 0, 1)[:, None, None]
    pts = np.where(s_grid[:, None, None] <= 0.5,
                   START + first * (wp - START), wp + second * (GOAL - wp))   # (len, n, 2)
    inside = np.linalg.norm(pts - np.array([C_SHOW, 0.0]), axis=-1) < RADIUS
    crashed = inside.any(axis=0)
    k_hit = np.where(crashed, inside.argmax(axis=0), len(s_grid) - 1)
    pos = pts[k_hit, np.arange(pts.shape[1])]
    return pos, crashed


def main():
    style.setup()
    c, w, reg, fm = train()
    rng = np.random.default_rng(11)

    # flow-matching trajectories for c = C_SHOW
    cc = np.full(N_PART, C_SHOW)
    v = lambda tt, z: fm.predict(np.column_stack([np.full(N_PART, tt), z, cc]))
    from flowreg.ode import euler
    _, _, path = euler(v, rng.standard_normal((N_PART, 2)), N_STEPS, return_path=True)
    ws = path[-1]
    w_reg = reg.predict(np.array([[C_SHOW]]))[0]
    demo = w[np.abs(c - C_SHOW) < 0.03][:200]

    flow_frames = [0] * 10 + list(range(0, N_STEPS + 1, SUB))   # pause on the noise first
    hold1, drive_n, hold2 = 12, 40, 30
    n_frames = len(flow_frames) + hold1 + drive_n + hold2

    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.7), dpi=110,
                            gridspec_kw=dict(wspace=0.05, left=0.01, right=0.99, top=0.80, bottom=0.03))
    titles = ["Ordinary regression: predict $w$ from $c$", "Flow matching: follow the learned velocity"]
    for ax, title in zip(axs, titles):
        ax.add_patch(Circle((C_SHOW, 0), RADIUS, color=style.OBST, alpha=0.45, lw=0))
        ax.text(C_SHOW, -0.45, "obstacle", ha="center", va="center", fontsize=8, color=style.INK2)
        ax.plot(demo[:, 0], demo[:, 1], ".", ms=2.5, color=style.INK2, alpha=0.25)
        ax.plot(*START, "s", color=style.INK, ms=6)
        ax.plot(*GOAL, "*", color=style.INK, ms=11)
        ax.text(START[0], -0.35, "start", ha="center", va="top", fontsize=8, color=style.INK)
        ax.text(GOAL[0], -0.35, "goal", ha="center", va="top", fontsize=8, color=style.INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_aspect("equal")
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-2.6, 2.6)
        ax.axis("off")
    axs[0].text(-3.3, 2.45, "grey dots: demonstrated waypoints", fontsize=7.5, color=style.INK2, va="top")
    header = fig.text(0.5, 0.95, "", ha="center", va="center", fontsize=12, color=style.INK)

    # artists
    reg_dot, = axs[0].plot([], [], "o", ms=8, color=style.ORANGE, zorder=5)
    reg_lbl = axs[0].annotate("", xy=(0, 0), xytext=(2.05, 0.95), fontsize=8.5, color=style.ORANGE,
                              ha="center", va="center", zorder=6,
                              arrowprops=dict(arrowstyle="->", color=style.ORANGE, lw=1.0, shrinkB=5))
    reg_lbl.arrow_patch.set_visible(False)
    reg_line, = axs[0].plot([], [], color=style.ORANGE, lw=2.2, zorder=4)
    reg_bot, = axs[0].plot([], [], "o", ms=9, color=style.ORANGE, mec=style.INK, zorder=7)
    crash_txt = axs[0].text(-1.75, 0.45, "", ha="center", fontsize=11, color="#c0392b",
                            fontweight="bold", zorder=8)
    trails = [axs[1].plot([], [], color=style.BLUE, lw=0.5, alpha=0.25)[0] for _ in range(N_PART)]
    parts, = axs[1].plot([], [], "o", ms=2.6, color=style.BLUE, zorder=5)
    fm_lines = [axs[1].plot([], [], color=style.BLUE, lw=0.8, alpha=0.5)[0] for _ in range(N_ROBOT)]
    fm_bots, = axs[1].plot([], [], "o", ms=5, color=style.BLUE, mec=style.INK, mew=0.5, zorder=7)
    fm_txt = axs[1].text(0, -2.45, "", ha="center", fontsize=9, color=style.INK)

    def update(f):
        if f < len(flow_frames):                           # phase 1: generate the waypoint
            k = flow_frames[f]
            t = k / N_STEPS
            header.set_text(f"Step 1: choose a waypoint      (flow time $t$ = {t:.2f})")
            seg = path[max(0, k - 12):k + 1]
            for i, tr in enumerate(trails):
                tr.set_data(seg[:, i, 0], seg[:, i, 1])
            parts.set_data(path[k, :, 0], path[k, :, 1])
            fm_txt.set_text("noise $X_0\\sim N(0,I)$" if k == 0 else
                            ("two groups: above and below" if t == 1 else ""))
            reg_dot.set_data([w_reg[0]], [w_reg[1]])
            reg_lbl.xy = (w_reg[0], w_reg[1])
            reg_lbl.set_text("one answer: the average\n$\\mathbb{E}[w\\mid c]$, inside the obstacle")
            reg_lbl.arrow_patch.set_visible(True)
            return
        f -= len(flow_frames)
        if f < hold1:
            return
        f -= hold1
        s = min(1.0, f / (drive_n - 1))                    # phase 2: drive
        header.set_text("Step 2: drive  start $\\to$ waypoint $\\to$ goal")
        for tr in trails:
            tr.set_data([], [])
        parts.set_data(ws[:, 0], ws[:, 1])
        parts.set_alpha(0.35)
        fm_txt.set_text("")
        reg_lbl.set_text("")
        reg_lbl.arrow_patch.set_visible(False)
        pos, crashed = drive(w_reg[None, :], s)
        reg_line.set_data([START[0], w_reg[0], GOAL[0]], [START[1], w_reg[1], GOAL[1]])
        reg_line.set_alpha(0.35)
        reg_bot.set_data(pos[:, 0], pos[:, 1])
        if crashed[0]:
            reg_bot.set_color("#c0392b")
            crash_txt.set_text("collision!")
        wsel = ws[:N_ROBOT]
        for i, ln in enumerate(fm_lines):
            ln.set_data([START[0], wsel[i, 0], GOAL[0]], [START[1], wsel[i, 1], GOAL[1]])
        pos, crashed = drive(wsel, s)
        fm_bots.set_data(pos[:, 0], pos[:, 1])
        if s >= 1.0:
            fm_txt.set_text(f"{N_ROBOT - crashed.sum()} of {N_ROBOT} robots reach the goal, "
                            f"{np.sum(wsel[:, 1] > 0)} above / {np.sum(wsel[:, 1] < 0)} below")

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / FPS)
    out = style.FIG_DIR / "robot_flow.gif"
    anim.save(out, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
