"""E5. The GPU question, answered on a CPU: how does the cost grow with size?

A mutation-only learner sees one number per evaluation, the loss.  Gradient
descent sees d numbers per backward pass.  Classic theory for the (1+1)-ES on
the sphere says the best normalised progress per evaluation is about 0.202/d
(Rechenberg, 1973; Beyer, 2001), so the number of evaluations to a fixed
accuracy should grow linearly in d.  We measure it on a teacher-student task:
a random tanh network with 8 inputs and 8 hidden units produces the targets,
and students of growing width must reach 5% of the target variance.
"""
import time

import numpy as np

from common import save
from emns import EMNS
from emns.baselines import MLP, one_plus_one_es

WIDTHS = [4, 8, 16, 32, 64, 128, 256]
EMNS_WIDTHS = [4, 8, 16]
EMNS_CAP = 30_000
SEEDS = range(3)
CAP = 300_000


def teacher_data(seed, n=512):
    rs = np.random.RandomState(seed)
    T = MLP([8, 8, 1], rs)
    T.theta *= 1.5
    X = rs.randn(n, 8)
    y = T.forward(X)
    return X, y, float(y.var())


def main():
    rows = []
    for s in SEEDS:
        X, y, vy = teacher_data(s)
        tgt = 0.05 * vy
        for h in WIDTHS:
            m = MLP([8, h, 1], np.random.RandomState(100 + s))
            t0 = time.time()
            _, f, used, _ = one_plus_one_es(lambda t: m.mse(X, y, t), m.theta.copy(), CAP,
                                            sigma0=0.05, rng=np.random.RandomState(s), target=tgt)
            es = used if f <= tgt else None
            # Adam: count steps; one step ~ 3 forward-equivalents (forward + backward)
            m2 = MLP([8, h, 1], np.random.RandomState(100 + s)); steps = None
            for k in range(1, 401):
                m2.train_adam(X, y, steps=25, lr=0.01)
                if m2.mse(X, y) <= tgt:
                    steps = 25 * k; break
            rows.append({"seed": s, "width": h, "params": m.n_params, "learner": "(1+1)-ES, 1/5 rule",
                         "evals_to_target": es, "final_mse_over_var": f / vy, "secs": time.time() - t0})
            rows.append({"seed": s, "width": h, "params": m.n_params, "learner": "Adam",
                         "evals_to_target": None if steps is None else 3 * steps, "steps": steps})
            print(s, h, m.n_params, "ES", es, "Adam steps", steps, f"{time.time() - t0:.0f}s", flush=True)
        for h in EMNS_WIDTHS:
            net = EMNS([8, h, 1], 0.01, rng=np.random.RandomState(100 + s))
            hit = {}
            def cb(nn, ep, hit=hit):
                if "e" not in hit and -nn.performance_history[-1] <= tgt:
                    hit["e"] = ep
            hist = net.train(X, y, epochs=EMNS_CAP, patience=10 ** 9,
                             callback=lambda nn, ep: cb(nn, ep) if ep % 50 == 0 else None)
            rows.append({"seed": s, "width": h, "params": net.n_params, "learner": "EMNS learner, EMNS net",
                         "evals_to_target": hit.get("e"), "final_mse_over_var": -hist["best"] / vy})
            print(s, h, net.n_params, "EMNS", hit.get("e"), -hist["best"] / vy, flush=True)
    # log-log slope for the ES
    es = [(r["params"], r["evals_to_target"]) for r in rows if r["learner"].startswith("(1+1)") and r["evals_to_target"]]
    P, E = np.log([p for p, _ in es]), np.log([e for _, e in es])
    slope, icpt = np.polyfit(P, E, 1)
    ad = [(r["params"], r["evals_to_target"]) for r in rows if r["learner"] == "Adam" and r["evals_to_target"]]
    sa, ia = np.polyfit(np.log([p for p, _ in ad]), np.log([e for _, e in ad]), 1)
    fit = {"es_slope": slope, "es_intercept": icpt, "adam_slope": sa, "adam_intercept": ia}
    # No extrapolation here on purpose: wider students make this target easier
    # (over-parameterisation), so the fitted slope is not a dimension law.
    # The clean dimension law is measured in e5b_quadratic_probe.py.
    print(fit)
    save("e5_scaling", {"rows": rows, "fit": fit, "target": "train MSE <= 5% of target variance",
                        "cap_evals": CAP})


if __name__ == "__main__":
    main()
