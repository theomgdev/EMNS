"""E4b. Why does a diagonal quadratic anchor fail for the EMNS learner?

For each seed: learn A, take the finite-difference diagonal curvature h at
theta_A, learn B without protection, and compare the predicted rise of task A's
training loss, 1/2 sum h_i d_i^2, with the real rise.  We also report the same
ratio with the full quadratic form computed by finite differences on the
parameters that moved the most (off-diagonal terms included).
"""
import numpy as np

from common import save, mean_sd
from e4_continual import split_data, EPOCHS
from emns import EMNS
from emns.importance import fd_curvature


def main(seeds=range(8)):
    rows = []
    for s in seeds:
        XA, yA, XB, yB, *_ = split_data(s)
        net = EMNS([2, 8, 4, 1], 0.01, rng=np.random.RandomState(s))
        net.train(XA, yA, epochs=EPOCHS, patience=10 ** 9)
        thA = net.theta.copy(); LA = lambda t: net.mse(XA, yA, t)
        h = fd_curvature(LA, thA)
        net.train(XB, yB, epochs=EPOCHS, patience=10 ** 9)
        d = net.theta - thA
        real = LA(net.theta) - LA(thA)
        diag = 0.5 * np.sum(h * d * d)
        # along the actual displacement: exact 1-D quadratic, includes all cross terms
        e = 1e-3
        u = d / np.linalg.norm(d)
        curv_dir = (LA(thA + e * u) + LA(thA - e * u) - 2 * LA(thA)) / e ** 2
        full = 0.5 * curv_dir * np.dot(d, d)
        rows.append({"seed": s, "real_rise": real, "diag_pred": diag, "full_quad_pred": full,
                     "step_norm": float(np.linalg.norm(d)), "frac_h_negative": float(np.mean(h < 0))})
        print(rows[-1], flush=True)
    out = {k: mean_sd([r[k] for r in rows]) for k in rows[0] if k != "seed"}
    out["median_real_over_diag"] = float(np.median([r["real_rise"] / r["diag_pred"] for r in rows]))
    out["median_real_over_full"] = float(np.median([r["real_rise"] / r["full_quad_pred"] for r in rows]))
    print(out)
    save("e4b_anchor_diagnostic", {"rows": rows, "summary": out})


if __name__ == "__main__":
    main()
