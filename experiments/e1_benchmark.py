"""E1. How good is EMNS on its own demo task, measured honestly?

The original README reported a test MSE of 0.004533.  That number is real (we
reproduce it to the last digit), but it is the mean over three hand-picked
inputs.  Here every method gets the same 200 noisy training points and is
scored on 5,000 fresh, noise-free inputs, over 10 seeds.
"""
import time

import numpy as np

from common import regression_data, save, mean_sd
from emns import EMNS
from emns.baselines import MLP, one_plus_one_es

SEEDS = range(10)
BUDGET = 10_000


def run_emns(X, y, Xt, yt, seed, variant):
    net = EMNS([3, 8, 5, 1], 0.01, rng=np.random.RandomState(seed))
    kw = dict(epochs=BUDGET, patience=100)
    if variant == "frozen_r":
        kw["freeze_resistance"] = True
    if variant == "no_r":
        net.r[:] = 0.0; kw["freeze_resistance"] = True
    if variant == "fixed_basis":
        net.frozen[np.isin(net.kinds, ["agg_quadratic", "agg_sqrt", "agg_sin", "agg_gaussian",
                                        "act_sigmoid", "act_relu", "act_swish", "act_linear"])] = True
    if variant == "full_budget":
        kw["patience"] = 10 ** 9
    h = net.train(X, y, **kw)
    return net.mse(Xt, yt), h["proposals"] + 1, net.n_params


def adam_with_val(X, y, Xt, yt, sizes, seed, max_steps=3000, every=10):
    """Adam on 160 points, early-stopped on the other 40 (standard practice)."""
    m = MLP(sizes, np.random.RandomState(seed))
    Xa, ya, Xv, yv = X[:160], y[:160], X[160:], y[160:]
    best, best_th, steps = np.inf, m.theta.copy(), 0
    for k in range(max_steps // every):
        m.train_adam(Xa, ya, steps=every, lr=0.01)  # optimizer state carries over
        v = m.mse(Xv, yv)
        if v < best:
            best, best_th, steps = v, m.theta.copy(), (k + 1) * every
    return (m.mse(Xt, yt, best_th), 3 * steps, m.n_params)


def main():
    rows = {}
    t0 = time.time()
    for s in SEEDS:
        X, y, Xt, yt = regression_data(s)
        res = {}
        res["mean predictor"] = (float(np.mean((yt - y.mean()) ** 2)), 0, 1)
        A = np.c_[X, np.ones(len(X))]; w = np.linalg.lstsq(A, y, rcond=None)[0]
        res["linear least squares"] = (float(np.mean((np.c_[Xt, np.ones(len(Xt))] @ w - yt) ** 2)), 1, 4)
        for v, name in [("original", "EMNS (released code)"), ("frozen_r", "EMNS, resistance frozen"),
                        ("no_r", "EMNS, no resistance (r=0)"), ("fixed_basis", "EMNS, fixed tanh neurons"),
                        ("full_budget", "EMNS, no early stop")]:
            res[name] = run_emns(X, y, Xt, yt, s, v)
        # textbook (1+1)-ES with the 1/5 rule on the same EMNS architecture
        net = EMNS([3, 8, 5, 1], 0.01, rng=np.random.RandomState(s))
        th, f, used, _ = one_plus_one_es(lambda t: net.mse(X, y, t), net.theta.copy(), BUDGET,
                                         sigma0=0.01, rng=np.random.RandomState(50 + s))
        res["(1+1)-ES, 1/5 rule, EMNS net"] = (net.mse(Xt, yt, th), used, net.n_params)
        m = MLP([3, 16, 16, 1], np.random.RandomState(s))
        th, f, used, _ = one_plus_one_es(lambda t: m.mse(X, y, t), m.theta.copy(), BUDGET,
                                         sigma0=0.05, rng=np.random.RandomState(50 + s))
        res["(1+1)-ES, 1/5 rule, tanh MLP"] = (m.mse(Xt, yt, th), used, m.n_params)
        for sizes in ([3, 8, 5, 1], [3, 16, 16, 1]):
            res[f"Adam, tanh MLP {sizes}, val. stop"] = adam_with_val(X, y, Xt, yt, sizes, s)
            m = MLP(sizes, np.random.RandomState(s)).train_adam(X, y, steps=2000, lr=0.01)
            res[f"Adam, tanh MLP {sizes}, 2000 steps"] = (m.mse(Xt, yt), 3 * 2000, m.n_params)
        for k, v in res.items():
            rows.setdefault(k, []).append(v)
        print(f"seed {s} done ({time.time() - t0:.0f}s)")
    table = []
    for k, v in rows.items():
        v = np.array(v, float)
        m, sd = mean_sd(v[:, 0])
        table.append({"method": k, "test_mse_mean": m, "test_mse_sd": sd,
                      "evals_mean": float(v[:, 1].mean()), "params": int(v[0, 2]),
                      "per_seed": v[:, 0].tolist()})
    save("e1_benchmark", {"note": "clean-target test MSE on 5000 points, 200 noisy train points (noise sd 0.1), 10 seeds",
                          "table": table})
    for r in table:
        print(f"{r['method']:38s} {r['test_mse_mean']:.4f} ± {r['test_mse_sd']:.4f}  evals {r['evals_mean']:.0f}  P={r['params']}")


if __name__ == "__main__":
    main()
