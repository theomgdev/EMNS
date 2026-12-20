"""E2. Does resistance learn which parameters matter?

Part A audits the released code (and the README's own figures).
Part B asks the real question with a control group: every run carries 100
"ghost" parameters that mutate and get selected like the rest but never touch
the output.  If resistance encodes importance, real high-curvature parameters
must end up more resistant than ghosts.  We also fix the hand-set initial
resistances to one value (0.15) so that any structure has to emerge.

Factors: order of mutation ("post" = released code, resistance changed after
it was used; "pre" = classic ES self-adaptation, resistance changed first) and
resistance step (0.02 = released code; 1.0 = Eq. 2 of the original paper).
"""
import numpy as np

from common import regression_data, save, mean_sd
from emns import EMNS
from emns.importance import fd_curvature


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def part_a(seeds=range(10)):
    out = []
    for s in seeds:
        X, y, Xt, yt = regression_data(s)
        net = EMNS([3, 8, 5, 1], 0.01, rng=np.random.RandomState(s))
        r0 = net.r.copy()
        h = net.train(X, y, epochs=10_000, patience=100)
        dr = net.r - r0
        H = fd_curvature(lambda t: net.mse(X, y, t), net.theta)
        kept = np.array(h["kept"]); mu = np.array(h["mutation_rate"])
        # selection-blind prediction: sd of a random walk made of the kept increments
        pred_sd = np.sqrt(np.sum((mu[kept] * 0.02) ** 2)) * (1 - r0)
        out.append({"seed": s, "corr_init_final": float(np.corrcoef(r0, net.r)[0, 1]),
                    "max_abs_dr": float(np.abs(dr).max()), "mean_abs_dr": float(np.abs(dr).mean()),
                    "sd_dr_over_pred": float(np.std(dr / pred_sd)),
                    "mean_dr_over_pred": float(np.mean(dr / pred_sd)),
                    "spearman_dr_curv": spearman(dr, H),
                    "spearman_rfinal_curv": spearman(net.r, H),
                    "epochs": h["epochs_run"]})
    return out


def part_b(seeds=range(8), epochs=10_000):
    cells = {}
    for order in ("post", "pre"):
        for step in (0.02, 1.0):
            rows = []
            for s in seeds:
                X, y, Xt, yt = regression_data(s)
                net = EMNS([3, 8, 5, 1], 0.01, rng=np.random.RandomState(s), n_ghost=100,
                           ghost_resistance=0.15)
                net.r[:] = 0.15
                h = net.train(X, y, epochs=epochs, patience=10 ** 9, resistance_step=step, order=order)
                real = net.r[: net.n_real]; ghost = net.r[net.n_real:]
                H = fd_curvature(lambda t: net.mse(X, y, t), net.theta[: net.n_real].copy()
                                 if False else net.theta)[: net.n_real]
                top = H >= np.quantile(H, 0.9)
                rows.append({"seed": s, "test_mse": net.mse(Xt, yt),
                             "r_real_mean": float(real.mean()), "r_ghost_mean": float(ghost.mean()),
                             "r_top10_curv_mean": float(real[top].mean()),
                             "r_real_sd": float(real.std()), "r_ghost_sd": float(ghost.std()),
                             "spearman_r_curv": spearman(real, H),
                             "frac_at_cap": float(np.mean(real >= 0.949))})
            cells[f"{order}/step={step}"] = rows
            agg = {k: mean_sd([r[k] for r in rows]) for k in rows[0] if k != "seed"}
            print(order, step, {k: f"{m:.3f}±{sd:.3f}" for k, (m, sd) in agg.items()})
    return cells


if __name__ == "__main__":
    a = part_a()
    for k in ("corr_init_final", "max_abs_dr", "mean_abs_dr", "sd_dr_over_pred", "mean_dr_over_pred",
              "spearman_dr_curv", "spearman_rfinal_curv"):
        print(k, "%.4f ± %.4f" % mean_sd([r[k] for r in a]))
    b = part_b()
    save("e2_resistance", {"part_a": a, "part_b": b})
