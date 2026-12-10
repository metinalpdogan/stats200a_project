# Learning Transport by Regression

STATS 200A (Applied Probability, Fall 2026), final project, topic **T09**.
Metin Alp Doğan and Jingyi Liu.

**Question.** How can a velocity field learned by least-squares regression transport one probability
distribution into another?

We draw $X_0 \sim N(0,1)$ and an independent $X_1 \sim N(m, s^2)$, set
$X_t = (1-t)X_0 + tX_1$ and $D = X_1 - X_0$, and regress $D$ on $(t, X_t)$. The report
([`report/report.pdf`](report/report.pdf)) shows that:

1. the best squared-error predictor is $v_t(x) = E[D \mid X_t = x] = a_t x + b_t$ with
   $a_t = \sigma_t'/\sigma_t$, $b_t = m(1-t)/\sigma_t^2$ and $\sigma_t^2 = (1-t)^2 + t^2 s^2$;
2. $\frac{d}{dt} E\varphi(X_t) = E[\varphi'(X_t) D] = E[\varphi'(X_t) v_t(X_t)]$ (the weak continuity equation);
3. solving $\dot Z_t = v_t(Z_t)$ from fresh noise gives $Z_t = tm + \sigma_t Z_0$, which has the same law as
   $X_t$ at every time, although the paths are different.

The experiments check every formula numerically, separate regression error from Euler error, extend to a
two-Gaussian mixture target (exact field vs. a small neural network vs. the best affine field), and show a toy
robot waypoint task where ordinary regression drives into an obstacle but flow matching does not.

## Layout

```
flowreg/            closed-form Gaussian formulas, exact mixture velocity, Euler solver, plot style
experiments/        one script per experiment (exp1 ... exp6)
tests/              Monte Carlo checks of every closed-form formula
figures/            figures used in the report (PDF + PNG)
results/            all numbers quoted in the report (JSON)
report/report.pdf   compiled report
run_all.py          reproduces every figure and number
```

| Script | What it does | Figure |
|---|---|---|
| `exp1_regression.py` | OLS of $D$ on $X_t$ at fixed times vs. exact slope/intercept | `fig_regression` |
| `exp2_error_decomposition.py` | regression error ($n^{-1/2}$) vs. Euler error ($N^{-1}$), in closed form | `fig_error_decomposition` |
| `exp3_paths.py` | training paths vs. ODE paths; same marginals, different couplings | `fig_paths` |
| `exp4_weak_continuity.py` | numerical check of the weak continuity equation | `fig_weak_continuity` |
| `exp5_mixture.py` | two-Gaussian mixture target: exact, neural-network and affine fields | `fig_mixture` |
| `exp6_robot.py` | toy robot waypoints: ordinary regression vs. flow matching | `fig_robot` |
| `make_robot_gif.py` | animation of the robot task for the slides (not part of `run_all.py`, ~2 min) | `robot_flow.gif` |

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q        # checks all formulas (about 2 s)
python run_all.py          # all experiments (about 3 minutes on a laptop)
```

All random seeds are fixed, so the outputs match the report exactly. Only NumPy, SciPy, Matplotlib and
scikit-learn are needed.

## References

- Y. Lipman et al., *Flow Matching Guide and Code*, arXiv:2412.06264 (2024).
- Y. Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023.
- X. Liu, C. Gong, Q. Liu, *Flow Straight and Fast: Rectified Flow*, ICLR 2023.
- M. Albergo, E. Vanden-Eijnden, *Building Normalizing Flows with Stochastic Interpolants*, ICLR 2023.
