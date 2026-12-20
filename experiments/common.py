"""Shared helpers for the experiment scripts."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

from emns.core import target_fn  # noqa: E402


def regression_data(seed, n_train=200, n_test=5000, d=3, noise=0.1):
    """The original demo task: y = 0.5 tanh(sin x1 + 0.5 cos x2 + 0.2 tanh x3) + noise."""
    rs = np.random.RandomState(1000 + seed)
    X = rs.randn(n_train, d)
    y = (target_fn(X) + noise * rs.randn(n_train)).reshape(-1, 1)
    Xt = rs.randn(n_test, d)
    yt = target_fn(Xt).reshape(-1, 1)  # clean targets: we measure the learned function
    return X, y, Xt, yt


def save(name, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, default=conv))


def mean_sd(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else 0.0


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
    })
    return plt


PALETTE = {"emns": "#c2410c", "es": "#0f766e", "adam": "#1d4ed8", "ghost": "#6b7280",
           "zo": "#7c3aed", "oracle": "#15803d", "misc": "#a16207"}
