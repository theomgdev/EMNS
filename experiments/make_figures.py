"""Builds every figure in figures/ from results/*.json (plus one 5-second rerun)."""
import json

import numpy as np

from common import RESULTS, FIGURES, setup_matplotlib
from emns import EMNS, make_demo_data

plt = setup_matplotlib()
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                       "#ee7fac", "#008a17", "#6a4ce2")
GRAY, INK, INK2 = "#9a9a9a", "#191919", "#666666"


def load(n):
    return json.loads((RESULTS / f"{n}.json").read_text())


def fig_resistance_audit():
    X, y = make_demo_data(200, 3, 0.1)
    net = EMNS([3, 8, 5, 1], 0.01, rng=np.random)
    r0 = net.r.copy()
    h = net.train(X, y, epochs=10_000, patience=100)
    kept = np.array(h["kept"]); mu = np.array(h["mutation_rate"])
    pred = np.sqrt(np.sum((mu[kept] * 0.02) ** 2)) * (1 - r0)
    z = (net.r - r0) / pred
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    jit = np.random.RandomState(0).uniform(-0.006, 0.006, r0.size)
    ax[0].scatter(r0 + jit, net.r, s=10, color=ORANGE, alpha=0.7, edgecolor="white", linewidth=0.4)
    ax[0].plot([0, 0.35], [0, 0.35], color=INK2, lw=1, ls="--")
    ax[0].set_xlabel("resistance at initialisation (hand-set)")
    ax[0].set_ylabel("resistance after 6,986 epochs")
    ax[0].set_title("(a) The 'hierarchy' is the initialisation", loc="left", fontsize=10)
    ax[0].text(0.02, 0.31, f"r = {np.corrcoef(r0, net.r)[0, 1]:.4f}\nmax |Δr| = {np.abs(net.r - r0).max():.4f}",
               color=INK, fontsize=9, va="top")
    bins = np.linspace(-4, 4, 33)
    ax[1].hist(z, bins=bins, density=True, color=ORANGE, alpha=0.8, edgecolor="white", linewidth=1)
    xs = np.linspace(-4, 4, 200)
    ax[1].plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=2, label="selection-blind random walk")
    ax[1].set_xlabel("Δr divided by the predicted spread of a blind random walk")
    ax[1].set_ylabel("density")
    ax[1].set_title("(b) What change there is, is noise", loc="left", fontsize=10)
    ax[1].legend(loc="upper right", fontsize=8)
    fig.savefig(FIGURES / "fig1_resistance_audit.png"); plt.close(fig)


def fig_benchmark():
    t = load("e1_benchmark")["table"]
    keep = ["mean predictor", "linear least squares", "EMNS (released code)", "EMNS, resistance frozen",
            "EMNS, no resistance (r=0)", "EMNS, no early stop", "EMNS, fixed tanh neurons",
            "(1+1)-ES, 1/5 rule, EMNS net", "(1+1)-ES, 1/5 rule, tanh MLP",
            "Adam, tanh MLP [3, 8, 5, 1], val. stop", "Adam, tanh MLP [3, 16, 16, 1], val. stop"]
    rows = [next(r for r in t if r["method"] == k) for k in keep][::-1]
    fam = lambda m: GRAY if m in ("mean predictor", "linear least squares") else ORANGE if m.startswith("EMNS") \
        else AQUA if m.startswith("(1+1)") else BLUE
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ys = np.arange(len(rows))
    ax.barh(ys, [r["test_mse_mean"] for r in rows],
            color=[fam(r["method"]) for r in rows], height=0.62, edgecolor="white", linewidth=2, alpha=0.85)
    jr = np.random.RandomState(1)
    for y_, r in zip(ys, rows):
        ps = np.array(r["per_seed"])
        ax.scatter(ps, y_ + jr.uniform(-0.18, 0.18, ps.size), s=11, color=INK, zorder=3, linewidth=0)
    ax.set_yticks(ys); ax.set_yticklabels([r["method"] for r in rows], fontsize=8.5)
    ax.set_xlabel("test MSE on 5,000 fresh noise-free inputs (bar = mean, dots = 10 seeds)")
    ax.grid(axis="y", visible=False)
    for y_, r in zip(ys, rows):
        ax.text(max(r["per_seed"]) + 0.0015, y_, f"mean {r['test_mse_mean']:.4f}",
                va="center", fontsize=8, color=INK)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in
                       [(GRAY, "reference"), (ORANGE, "EMNS learner"), (AQUA, "textbook (1+1)-ES"), (BLUE, "gradient (Adam)")]],
              loc="lower right", fontsize=8)
    fig.savefig(FIGURES / "fig2_benchmark.png"); plt.close(fig)


def fig_ghosts():
    b = load("e2_resistance")["part_b"]
    cells = list(b.keys())
    lab = {"post/step=0.02": "released\nstep 0.02", "post/step=1.0": "released\nstep 1 (Eq. 2)",
           "pre/step=0.02": "self-adaptive\nstep 0.02", "pre/step=1.0": "self-adaptive\nstep 1"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(cells)); w = 0.26
    for k, (key, col, name) in enumerate([("r_top10_curv_mean", ORANGE, "top 10% curvature"),
                                          ("r_real_mean", BLUE, "all real parameters"),
                                          ("r_ghost_mean", GRAY, "ghosts (never used)")]):
        m = [np.mean([r[key] for r in b[c]]) for c in cells]
        s = [np.std([r[key] for r in b[c]], ddof=1) for c in cells]
        ax[0].bar(x + (k - 1) * w, m, w * 0.92, yerr=s, color=col, label=name, error_kw=dict(ecolor=INK2, lw=1))
    ax[0].set_xticks(x); ax[0].set_xticklabels([lab[c] for c in cells], fontsize=8)
    ax[0].set_ylim(0.13, 0.19); ax[0].set_ylabel("mean final resistance")
    ax[0].set_title("(a) Important, ordinary and useless parameters end alike", loc="left", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper left"); ax[0].grid(axis="x", visible=False)
    m = [np.mean([r["spearman_r_curv"] for r in b[c]]) for c in cells]
    s = [np.std([r["spearman_r_curv"] for r in b[c]], ddof=1) for c in cells]
    ax[1].bar(x, m, 0.55, yerr=s, color=BLUE, error_kw=dict(ecolor=INK2, lw=1))
    ax[1].axhline(0, color=INK2, lw=1)
    ax[1].set_xticks(x); ax[1].set_xticklabels([lab[c] for c in cells], fontsize=8)
    ax[1].set_ylim(-0.3, 0.3); ax[1].set_ylabel("Spearman(resistance, curvature)")
    ax[1].set_title("(b) Rank agreement with true importance", loc="left", fontsize=10)
    ax[1].grid(axis="x", visible=False)
    fig.savefig(FIGURES / "fig3_ghost_control.png"); plt.close(fig)


def fig_continual():
    s = load("e4_continual")["part_b_summary"]
    order = ["released", "rand-resist", "ZO-resist", "FD-resist", "ZO-anchor", "FD-anchor", "joint",
             "Adam sequential", "Adam + EWC (GN)", "Adam joint"]
    nice = {"released": "EMNS\nreleased", "rand-resist": "EMNS + shuffled\nresistance",
            "ZO-resist": "EMNS + ZO\nresistance", "FD-resist": "EMNS + FD\nresistance",
            "ZO-anchor": "EMNS + ZO\nanchor", "FD-anchor": "EMNS + FD\nanchor", "joint": "EMNS joint\n(reference)",
            "Adam sequential": "Adam\nsequential", "Adam + EWC (GN)": "Adam + EWC", "Adam joint": "Adam joint\n(reference)"}
    rows = [next(r for r in s if r["method"] == k) for k in order]
    fig, ax = plt.subplots(figsize=(11.5, 4))
    x = np.arange(len(rows)); w = 0.38
    a = [r["A_after_B"][0] for r in rows]; ae = [r["A_after_B"][1] / np.sqrt(8) for r in rows]
    bb = [r["B_after_B"][0] for r in rows]; be = [r["B_after_B"][1] / np.sqrt(8) for r in rows]
    ax.bar(x - w / 2, a, w * 0.94, yerr=ae, color=ORANGE, label="task A error after learning B (memory)",
           error_kw=dict(ecolor=INK2, lw=1))
    ax.bar(x + w / 2, bb, w * 0.94, yerr=be, color=BLUE, label="task B error after learning B (plasticity)",
           error_kw=dict(ecolor=INK2, lw=1))
    aa = rows[0]["A_after_A"][0]
    ax.axhline(aa, color=INK2, lw=1, ls="--")
    ax.text(-0.45, aa + 0.002, "EMNS on task A right after learning A", ha="left", fontsize=8, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([nice[r["method"]] for r in rows], fontsize=8)
    ax.set_ylabel("test MSE (mean ± s.e., 8 seeds)"); ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "fig4_continual.png"); plt.close(fig)


def fig_scaling():
    q = load("e5b_quadratic_probe")["rows"]
    n = load("e5_scaling")["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    d = sorted({r["d"] for r in q})
    es = [np.mean([r["es_evals"] for r in q if r["d"] == k]) for k in d]
    gd = [np.mean([r["gd_steps"] for r in q if r["d"] == k]) for k in d]
    ax[0].loglog(d, es, "o-", color=AQUA, lw=2, ms=6, label="(1+1)-ES evaluations")
    ax[0].loglog(d, gd, "s-", color=BLUE, lw=2, ms=6, label="gradient steps")
    ax[0].loglog(d, [15.3 * k for k in d], color=INK2, lw=1, ls="--", label="15.3 · d")
    ax[0].set_xlabel("dimension d"); ax[0].set_ylabel("cost to reach 1% of the initial loss")
    ax[0].set_title("(a) Quadratic, condition number 10", loc="left", fontsize=10)
    ax[0].legend(fontsize=8)
    for lr, col, mk, name in [("(1+1)-ES, 1/5 rule", AQUA, "o", "(1+1)-ES evaluations"),
                              ("Adam", BLUE, "s", "Adam, 3 × steps")]:
        P = sorted({r["params"] for r in n if r["learner"] == lr})
        E = [np.mean([r["evals_to_target"] for r in n if r["learner"] == lr and r["params"] == p
                      and r["evals_to_target"]] or [np.nan]) for p in P]
        ax[1].loglog(P, E, mk + "-", color=col, lw=2, ms=6, label=name)
    ax[1].set_xlabel("student parameters"); ax[1].set_ylabel("evaluations to 5% of target variance")
    ax[1].set_title("(b) Teacher-student tanh networks", loc="left", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.savefig(FIGURES / "fig5_scaling.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["audit", "bench", "ghost", "cl", "scale"]
    fns = {"audit": fig_resistance_audit, "bench": fig_benchmark, "ghost": fig_ghosts,
           "cl": fig_continual, "scale": fig_scaling}
    for w in which:
        fns[w](); print("figure", w)
