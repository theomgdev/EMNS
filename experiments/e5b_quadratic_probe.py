"""E5b. A clean probe of the dimension law, where difficulty does not change with d.

f(w) = sum_i lambda_i (w_i - w*_i)^2 with lambda log-spaced in [1, 10]
(condition number 10 at every size).  Target: f <= 1% of f(0).
(1+1)-ES with the 1/5 rule versus gradient descent with step 1/lambda_max.
"""
import numpy as np

from common import save
from emns.baselines import one_plus_one_es

DIMS = [10, 30, 100, 300, 1000, 3000, 10000]


def main():
    rows = []
    for d in DIMS:
        for s in range(3):
            rs = np.random.RandomState(s)
            lam = np.logspace(0, 1, d); ws = rs.randn(d)
            f = lambda w: float(np.sum(lam * (w - ws) ** 2))
            f0 = f(np.zeros(d)); tgt = 0.01 * f0
            _, fv, used, _ = one_plus_one_es(f, np.zeros(d), 400 * d + 1000, sigma0=1.0 / np.sqrt(d),
                                             rng=np.random.RandomState(10 + s), target=tgt)
            w = np.zeros(d); k = 0
            while f(w) > tgt:
                w = w - (1 / (2 * lam.max())) * 2 * lam * (w - ws); k += 1
            rows.append({"d": d, "seed": s, "es_evals": used if fv <= tgt else None, "gd_steps": k,
                         "es_evals_per_dim": used / d})
            print(d, s, used, k, used / d, flush=True)
    ok = [(r["d"], r["es_evals"]) for r in rows if r["es_evals"]]
    slope = float(np.polyfit(np.log([a for a, _ in ok]), np.log([b for _, b in ok]), 1)[0])
    save("e5b_quadratic_probe", {"rows": rows, "es_loglog_slope": slope})
    print("slope", slope)


if __name__ == "__main__":
    main()
