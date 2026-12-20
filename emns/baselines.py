"""Reference learners used in the experiments.

* :class:`MLP` a plain tanh multilayer perceptron with hand-written backprop,
  trained by full-batch Adam (Kingma & Ba, 2015), optionally with an EWC
  penalty (Kirkpatrick et al., 2017).
* :func:`one_plus_one_es` the textbook (1+1)-ES with Rechenberg's 1/5 success
  rule (Rechenberg, 1973), isotropic Gaussian mutations, any loss function.
"""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.sizes = list(sizes)
        self.shapes = []
        parts = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            parts.append(rng.normal(0, 1 / np.sqrt(a), size=(a, b)).ravel())
            parts.append(np.zeros(b))
            self.shapes += [(a, b), (b,)]
        self.theta = np.concatenate(parts)

    @property
    def n_params(self):
        return self.theta.size

    def _unpack(self, th):
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s)); out.append(th[i:i + n].reshape(s)); i += n
        return out

    def forward(self, X, theta=None, keep=False):
        th = self.theta if theta is None else theta
        Ws = self._unpack(th)
        h, acts = np.asarray(X, float), []
        L = len(Ws) // 2
        for l in range(L):
            acts.append(h)
            z = h @ Ws[2 * l] + Ws[2 * l + 1]
            h = np.tanh(z) if l < L - 1 else z
        return (h, acts) if keep else h

    def mse(self, X, y, theta=None):
        return float(np.mean((self.forward(X, theta) - y.reshape(len(X), -1)) ** 2))

    def grad(self, X, y, theta=None, per_sample=False):
        th = self.theta if theta is None else theta
        Ws = self._unpack(th)
        out, acts = self.forward(X, th, keep=True)
        N = len(X)
        d = 2 * (out - y.reshape(N, -1)) / (1 if per_sample else N)
        L = len(Ws) // 2
        grads = [None] * len(Ws)
        h_next = out
        for l in reversed(range(L)):
            a = acts[l]
            if per_sample:
                grads[2 * l] = np.einsum("ni,nj->nij", a, d).reshape(N, -1)
                grads[2 * l + 1] = d
            else:
                grads[2 * l] = (a.T @ d).ravel()
                grads[2 * l + 1] = d.sum(0)
            if l > 0:
                d = (d @ Ws[2 * l].T) * (1 - a ** 2)
        return np.concatenate(grads, axis=-1)

    def train_adam(self, X, y, steps=2000, lr=0.01, anchor=None, fisher=None, lam=0.0,
                   b1=0.9, b2=0.999, eps=1e-8):
        if getattr(self, "_adam", None) is None:
            self._adam = [np.zeros_like(self.theta), np.zeros_like(self.theta), 0]
        m, v, t0 = self._adam
        for t in range(t0 + 1, t0 + steps + 1):
            g = self.grad(X, y)
            if anchor is not None and lam > 0:
                g = g + 2 * lam * fisher * (self.theta - anchor)
            m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
            self.theta = self.theta - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        self._adam = [m, v, t0 + steps]
        return self

    def reset_optimizer(self):
        self._adam = None
        return self

    def gauss_newton_diag(self, X):
        """Diagonal of the Gauss-Newton matrix of the mean squared error,
        2 * mean_n (d f_n / d theta)^2.  For a good fit this is the curvature."""
        out = self.forward(X)
        J = self.grad(X, out - 0.5, per_sample=True)  # residual 0.5 -> per-sample grad = J
        return 2 * np.mean(J ** 2, axis=0)

    def fisher_diag(self, X, y):
        """Empirical Fisher of the Gaussian likelihood: mean squared per-sample gradient."""
        G = self.grad(X, y, per_sample=True)
        return np.mean(G ** 2, axis=0)


def one_plus_one_es(loss, theta0, evals, sigma0=0.05, rng=None, target=None):
    """(1+1)-ES with the 1/5 success rule.  Returns (theta, loss, evals_used, curve)."""
    rng = np.random.RandomState(0) if rng is None else rng
    th = theta0.copy(); f = loss(th); sigma = sigma0
    curve = [f]; succ = 0; c = 0.817  # Schwefel's constant for the 1/5 rule
    n = th.size; window = max(10, n // 5)
    used = 1
    for k in range(1, evals):
        cand = th + sigma * rng.normal(size=n)
        fc = loss(cand); used += 1
        if fc <= f:
            th, f = cand, fc; succ += 1
        if k % window == 0:
            rate = succ / window
            sigma = sigma / c if rate > 0.2 else sigma * c if rate < 0.2 else sigma
            succ = 0
        curve.append(f)
        if target is not None and f <= target:
            break
    return th, f, used, np.array(curve)
