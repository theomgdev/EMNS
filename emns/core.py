"""Vectorised, faithful re-implementation of the original EMNS learner.

The original ``lib_and_demo.py`` (kept in ``archive/``) stores every number in
its own Python object and evaluates one sample at a time.  This module keeps the
exact same mathematics, the same parameter order and the same order of random
draws, but stores the network as two flat arrays (values and resistances) and
evaluates the whole batch at once.  ``tests/test_equivalence.py`` checks that,
given the same seed, both implementations produce the same training trajectory.

On top of the faithful default behaviour, a few switches let the experiments
ask sharper questions (resistance step size, frozen resistances, ghost
parameters, a quadratic anchor, recording the stream of proposals).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

# Per-neuron parameter layout, identical to the original object order:
#   5 aggregation coefficients (linear, quadratic, sqrt, sin, gaussian)
#   5 activation coefficients  (tanh, sigmoid, relu, swish, linear)
#   then for every input synapse: weight, bias, gain
AGG_INIT = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
AGG_RES = np.array([0.3, 0.1, 0.1, 0.05, 0.05])
ACT_INIT = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
ACT_RES = np.array([0.3, 0.1, 0.1, 0.05, 0.15])
SYN_RES = np.array([0.2, 0.1, 0.2])  # weight, bias, gain
KIND_NAMES = (
    ["agg_linear", "agg_quadratic", "agg_sqrt", "agg_sin", "agg_gaussian"]
    + ["act_tanh", "act_sigmoid", "act_relu", "act_swish", "act_linear"]
)


def _sigmoid_clipped(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))


class EMNS:
    """An EMNS network with its (1+1)-style resistance-modulated learner."""

    def __init__(self, layer_sizes: Sequence[int], mutation_rate: float = 0.01,
                 rng=None, n_ghost: int = 0, ghost_resistance: float = 0.1):
        self.layer_sizes = list(layer_sizes)
        self.mutation_rate = float(mutation_rate)
        self.rng = np.random.RandomState(0) if rng is None else rng
        values, res, kinds, self.slices = [], [], [], []
        start = 0
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            width = 10 + 3 * n_in
            for _ in range(n_out):
                # weights are drawn neuron by neuron, synapse by synapse, as in
                # the original constructor
                w = [self.rng.normal(0, 0.05) for _ in range(n_in)]
                syn = np.stack([np.array(w), np.zeros(n_in), np.ones(n_in)], 1)
                values.append(np.concatenate([AGG_INIT, ACT_INIT, syn.ravel()]))
                res.append(np.concatenate([AGG_RES, ACT_RES, np.tile(SYN_RES, n_in)]))
                kinds += KIND_NAMES + ["syn_weight", "syn_bias", "syn_gain"] * n_in
            self.slices.append((start, n_out, n_in))
            start += width * n_out
        self.n_real = start
        # Ghost parameters take part in mutation and selection like every other
        # parameter, but the forward pass never reads them.  They are a control
        # group: whatever happens to their resistance cannot be about importance.
        self.n_ghost = int(n_ghost)
        self.theta = np.concatenate(values + [np.zeros(n_ghost)])
        self.r = np.clip(np.concatenate(res + [np.full(n_ghost, ghost_resistance)]), 0.0, 1.0)
        self.kinds = np.array(kinds + ["ghost"] * n_ghost)
        # optional extras used by the experiments
        self.anchor: Optional[np.ndarray] = None      # quadratic penalty centre
        self.anchor_weight: Optional[np.ndarray] = None
        self.frozen = np.zeros(self.n_params, dtype=bool)  # never mutated
        self.last_performance = float("-inf")
        self.performance_history: List[float] = []

    # ------------------------------------------------------------------ forward
    @property
    def n_params(self) -> int:
        return self.n_real + self.n_ghost

    def forward(self, X: np.ndarray, theta: Optional[np.ndarray] = None) -> np.ndarray:
        th = self.theta if theta is None else theta
        h = np.asarray(X, dtype=float)
        for start, n_out, n_in in self.slices:
            P = th[start:start + n_out * (10 + 3 * n_in)].reshape(n_out, 10 + 3 * n_in)
            a, c = P[:, :5], P[:, 5:10]
            S = P[:, 10:].reshape(n_out, n_in, 3)
            gw = S[..., 2] * S[..., 0]                       # gain * weight
            s = np.clip(gw[None] * h[:, None, :] + S[..., 1][None], -10.0, 10.0)
            agg = (a[:, 0] * s.sum(-1) + a[:, 1] * (s ** 2).sum(-1)
                   + a[:, 2] * np.sqrt(np.abs(s)).sum(-1) + a[:, 3] * np.sin(s).sum(-1)
                   + a[:, 4] * np.exp(-s ** 2).sum(-1))
            x = np.clip(np.clip(agg, -5.0, 5.0), -15, 15)
            sg = _sigmoid_clipped(x)
            out = (c[:, 0] * np.tanh(x) + c[:, 1] * sg + c[:, 2] * np.maximum(0, x)
                   + c[:, 3] * x * sg + c[:, 4] * x)
            h = np.clip(out, -5.0, 5.0)
        return h

    def mse(self, X, y, theta=None) -> float:
        return float(np.mean((self.forward(X, theta) - np.asarray(y).reshape(len(X), -1)) ** 2))

    def penalty(self, theta) -> float:
        if self.anchor is None:
            return 0.0
        d = theta[: self.n_real] - self.anchor
        return float(np.sum(self.anchor_weight * d * d))

    def performance(self, X, y, theta=None) -> float:
        th = self.theta if theta is None else theta
        return -(self.mse(X, y, th) + self.penalty(th))

    # ------------------------------------------------------------------ learning
    def _adapt_mutation_rate(self, perf: float) -> None:
        if self.performance_history:
            change = perf - self.last_performance
            if change > 0.001:
                self.mutation_rate *= 0.98
            elif change < -0.001:
                self.mutation_rate *= 1.01
            else:
                self.mutation_rate *= 0.999
        self.mutation_rate = float(np.clip(self.mutation_rate, 0.001, 0.1))
        self.last_performance = perf
        self.performance_history.append(perf)

    def train(self, X, y, epochs: int = 10000, patience: int = 50,
              resistance_step: float = 0.02, revert_prob: float = 0.7,
              freeze_resistance: bool = False, record: bool = False,
              order: str = "post",
              verbose: bool = False, callback: Optional[Callable] = None) -> dict:
        """The original training loop, step for step.

        resistance_step: 0.02 in the released code; 1.0 is Eq. (2) of the
        original paper taken literally.
        record: keep (z, sigma, delta_loss) of every proposal, for the
        zeroth-order curvature estimate in :mod:`emns.importance`.
        order: "post" is the released code: the value is mutated with the old
        resistance and the resistance is mutated afterwards, so selection never
        sees the new resistance.  "pre" is the classic self-adaptive order of
        evolution strategies: mutate the resistance first, then use it.
        """
        rng = self.rng
        hist = {"performance": [], "mutation_rate": [], "r_mean": [], "r_std": [],
                "accepted": 0, "proposals": 0, "stopped_at": None, "kept": []}
        if record:
            hist["Z"], hist["sigma"], hist["dL"] = [], [], []
        cur = self.performance(X, y)
        best, best_state = cur, (self.theta.copy(), self.r.copy())
        stagnation = 0
        P = self.n_params
        for epoch in range(epochs):
            saved = (self.theta.copy(), self.r.copy())
            self._adapt_mutation_rate(cur)
            mu = self.mutation_rate
            z = rng.normal(0.0, 1.0, size=2 * P)
            zv, zr = z[0::2], z[1::2]
            live = ~self.frozen
            if order == "pre" and not freeze_resistance:
                self.r = np.where(live, np.clip(self.r + zr * mu * resistance_step * (1 - self.r), 0.0, 0.95), self.r)
            sigma = np.where(live, mu * (1 - self.r), 0.0)
            self.theta = np.clip(self.theta + zv * sigma, -10.0, 10.0)
            if order == "post" and not freeze_resistance:
                self.r = np.where(live, np.clip(self.r + zr * mu * resistance_step * (1 - self.r), 0.0, 0.95), self.r)
            new = self.performance(X, y)
            hist["proposals"] += 1
            if record:
                hist["Z"].append(zv[: self.n_real].astype(np.float32))
                hist["sigma"].append(sigma[: self.n_real].astype(np.float32))
                hist["dL"].append(cur - new)  # loss change (performance is -loss)
            kept = True
            if new > cur:
                cur = new
                hist["accepted"] += 1
                if new > best:
                    best, best_state = new, (self.theta.copy(), self.r.copy())
                    stagnation = 0
            else:
                if rng.random_sample() < revert_prob:
                    self.theta, self.r = saved
                    kept = False
                else:
                    cur = new
                    stagnation += 1
            hist["kept"].append(kept)
            hist["performance"].append(cur)
            hist["mutation_rate"].append(self.mutation_rate)
            hist["r_mean"].append(float(self.r[: self.n_real].mean()))
            hist["r_std"].append(float(self.r[: self.n_real].std()))
            if callback is not None:
                callback(self, epoch)
            if stagnation >= patience:
                hist["stopped_at"] = epoch
                break
            if verbose and epoch % 1000 == 0:
                print(f"epoch {epoch:6d}  perf {cur:.6f}  best {best:.6f}  mu {mu:.5f}")
        self.theta, self.r = best_state[0].copy(), best_state[1].copy()
        hist["best"] = best
        hist["epochs_run"] = epoch + 1
        if record:
            hist["Z"] = np.array(hist["Z"]); hist["sigma"] = np.array(hist["sigma"])
            hist["dL"] = np.array(hist["dL"])
        return hist


def make_demo_data(n_samples=100, n_features=2, noise=0.1, seed=42, rng=None):
    """``create_test_data`` from the original code.  With rng=None it reseeds the
    global NumPy generator exactly like the original did."""
    if rng is None:
        np.random.seed(seed)
        r = np.random
    else:
        r = rng
    X = r.randn(n_samples, n_features)
    y = target_fn(X)
    y = y + noise * r.randn(n_samples)
    return X, y.reshape(-1, 1)


def target_fn(X):
    X = np.asarray(X)
    if X.shape[1] >= 2:
        y = np.sin(X[:, 0]) + 0.5 * np.cos(X[:, 1])
        if X.shape[1] > 2:
            y = y + 0.2 * np.tanh(X[:, 2])
    else:
        y = np.sin(X[:, 0])
    return 0.5 * np.tanh(y)
