"""E4. Continual learning: can mutation statistics protect old knowledge?

Part A (the original demo).  Task 1 asks for 0.5 tanh(sin x1), task 2 for
0.5 tanh(cos x2), on the same inputs.  No single function can do both, so the
demo cannot measure forgetting.  We compute the best possible compromise and
place the original numbers next to it.

Part B (a fair split).  One function, 0.5 tanh(sin x1 + 0.5 cos x2), seen in
two halves of input space: task A is x1 < 0, task B is x1 >= 0.  A network
that does both exists, so whatever is lost is forgetting.

Methods on the EMNS network (EMNS learner, 6,000 proposals per task):
  released     resistance carries over as in the original code
  ZO-resist    after A, resistance <- f(zeroth-order curvature), frozen in B
  rand-resist  same resistance values, randomly shuffled (control)
  FD-resist    same, from finite-difference curvature (oracle)
  ZO-anchor    penalty 1/2 sum_i h_i (theta_i - theta_A,i)^2: the quadratic
               model of task A's loss, so lambda is not tuned (lambda = 1/2)
  FD-anchor    same with the oracle curvature
  joint        trains on A and B together (upper reference)
Gradient references on a tanh MLP with Adam: sequential, EWC with the
Gauss-Newton diagonal (same lambda = 1/2), joint.
"""
import numpy as np

from common import save, mean_sd
from emns import EMNS
from emns.baselines import MLP
from emns.importance import (zo_curvature_from_stream, zo_curvature_probe, fd_curvature,
                             importance_to_resistance)

EPOCHS = 6000
SEEDS = range(8)


def f2(X):
    return (0.5 * np.tanh(np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1]))).reshape(-1, 1)


def split_data(seed, n=200, nt=2000):
    rs = np.random.RandomState(2000 + seed)
    def half(sign, m):
        X = rs.randn(4 * m, 2); X = X[(X[:, 0] < 0) if sign < 0 else (X[:, 0] >= 0)][:m]
        return X
    XA, XB = half(-1, n), half(+1, n)
    yA = f2(XA) + 0.05 * rs.randn(n, 1); yB = f2(XB) + 0.05 * rs.randn(n, 1)
    XAt, XBt = half(-1, nt), half(+1, nt)
    return XA, yA, XB, yB, XAt, f2(XAt), XBt, f2(XBt)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def part_a():
    """Contradictory tasks: E[(f-a)^2] + E[(f-b)^2] >= 1/2 E[(a-b)^2], equality at f=(a+b)/2."""
    rs = np.random.RandomState(0)
    X = rs.uniform(-np.pi, np.pi, size=(200_000, 2))
    a = 0.5 * np.tanh(np.sin(X[:, 0])); b = 0.5 * np.tanh(np.cos(X[:, 1]))
    return {"var_task1": float(a.var()), "var_task2": float(b.var()),
            "mse_task1_if_predict_zero": float(np.mean(a ** 2)),
            "mse_task2_if_predict_zero": float(np.mean(b ** 2)),
            "best_possible_sum_of_both_mse": float(0.5 * np.mean((a - b) ** 2)),
            "original_readme_task1_retention_mse": 0.055470,
            "original_readme_task2_mse": 0.117894}


def emns_seq(data, seed, method):
    XA, yA, XB, yB, XAt, yAt, XBt, yBt = data
    net = EMNS([2, 8, 4, 1], 0.01, rng=np.random.RandomState(seed))
    out = {}
    if method == "joint":
        net.train(np.r_[XA, XB], np.r_[yA, yB], epochs=2 * EPOCHS, patience=10 ** 9)
        return {"A_after_A": np.nan, "A_after_B": net.mse(XAt, yAt), "B_after_B": net.mse(XBt, yBt)}
    hA = net.train(XA, yA, epochs=EPOCHS, patience=10 ** 9, record=True)
    out["A_after_A"] = net.mse(XAt, yAt)
    thA = net.theta.copy()
    lossA = lambda t: net.mse(XA, yA, t)
    half = len(hA["dL"]) // 2
    h_zo = zo_curvature_from_stream(hA["Z"][half:], hA["sigma"][half:], hA["dL"][half:])
    h_fd = fd_curvature(lossA, thA)
    out["spearman_zo_fd"] = spearman(h_zo, h_fd)
    for K in (250, 1000, 3000):
        sub = slice(len(hA["dL"]) - K, None)
        out[f"spearman_zo_fd_K{K}"] = spearman(
            zo_curvature_from_stream(hA["Z"][sub], hA["sigma"][sub], hA["dL"][sub]), h_fd)
    h_probe, _ = zo_curvature_probe(lossA, thA, 0.003, 500, np.random.RandomState(seed + 7))
    out["spearman_probe500_fd"] = spearman(h_probe, h_fd)
    kw = dict(epochs=EPOCHS, patience=10 ** 9)
    if method in ("ZO-resist", "FD-resist", "rand-resist"):
        h = h_fd if method == "FD-resist" else h_zo
        r = importance_to_resistance(h)
        if method == "rand-resist":
            r = np.random.RandomState(seed + 99).permutation(r)
        net.r[:] = r; kw["freeze_resistance"] = True
    elif method in ("ZO-anchor", "FD-anchor"):
        h = h_fd if method == "FD-anchor" else h_zo
        net.anchor, net.anchor_weight = thA, 0.5 * np.maximum(h, 0.0)
    net.train(XB, yB, **kw)
    out["A_after_B"] = net.mse(XAt, yAt); out["B_after_B"] = net.mse(XBt, yBt)
    return out


def adam_seq(data, seed, method, steps=1500):
    XA, yA, XB, yB, XAt, yAt, XBt, yBt = data
    m = MLP([2, 16, 16, 1], np.random.RandomState(seed))
    if method == "Adam joint":
        m.train_adam(np.r_[XA, XB], np.r_[yA, yB], steps=2 * steps)
        return {"A_after_A": np.nan, "A_after_B": m.mse(XAt, yAt), "B_after_B": m.mse(XBt, yBt)}
    m.train_adam(XA, yA, steps=steps)
    out = {"A_after_A": m.mse(XAt, yAt)}
    thA = m.theta.copy(); m.reset_optimizer()
    if method == "Adam + EWC (GN)":
        m.train_adam(XB, yB, steps=steps, anchor=thA, fisher=m.gauss_newton_diag(XA), lam=0.5)
    else:
        m.train_adam(XB, yB, steps=steps)
    out["A_after_B"] = m.mse(XAt, yAt); out["B_after_B"] = m.mse(XBt, yBt)
    return out


def main():
    a = part_a(); print(a)
    methods = ["released", "rand-resist", "ZO-resist", "FD-resist", "ZO-anchor", "FD-anchor", "joint"]
    gmethods = ["Adam sequential", "Adam + EWC (GN)", "Adam joint"]
    rows = {k: [] for k in methods + gmethods}
    for s in SEEDS:
        data = split_data(s)
        for mth in methods:
            rows[mth].append(emns_seq(data, s, mth))
        for mth in gmethods:
            rows[mth].append(adam_seq(data, s, mth))
        print("seed", s, {k: round(v[-1]["A_after_B"], 4) for k, v in rows.items()})
    summary = []
    for k, v in rows.items():
        d = {"method": k}
        for key in v[0]:
            vals = [x[key] for x in v]
            d[key] = mean_sd(vals) if not np.any(np.isnan(vals)) else None
        d["forgetting"] = mean_sd([x["A_after_B"] - x["A_after_A"] for x in v]) if not np.isnan(v[0]["A_after_A"]) else None
        d["avg_final"] = mean_sd([(x["A_after_B"] + x["B_after_B"]) / 2 for x in v])
        summary.append(d)
        print(k, {kk: (f"{vv[0]:.4f}±{vv[1]:.4f}" if isinstance(vv, tuple) else vv) for kk, vv in d.items() if kk != "method"})
    save("e4_continual", {"part_a": a, "part_b_summary": summary, "part_b_raw": rows})


if __name__ == "__main__":
    main()
