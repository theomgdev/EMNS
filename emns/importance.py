"""Parameter importance without gradients.

A mutation-based learner already pays for one loss evaluation per proposal.
Each proposal ``eps_i = sigma_i z_i`` with ``z ~ N(0, I)`` changes the loss by

    dL = g^T eps + 1/2 eps^T H eps + O(|eps|^3).

For Gaussian ``z``, E[z_i^2 - 1] = 0, E[z_j (z_i^2-1)] = 0 and
E[z_j z_k (z_i^2 - 1)] = 2 delta_ij delta_ik, so

    E[ dL (z_i^2 - 1) ] / sigma_i^2 = H_ii + O(sigma).

This is the second-order Gaussian-smoothing (Stein) identity used in
zeroth-order optimisation (Nesterov & Spokoiny, 2017; Balasubramanian &
Ghadimi, 2022).  The diagonal curvature is what EWC's Fisher approximates for
a squared-error loss near a good fit, so the losses an evolution strategy
already computes contain an importance signal for free.
"""
from __future__ import annotations

import numpy as np


def zo_curvature_from_stream(Z, sigma, dL, control_variate=True):
    """Diagonal Hessian estimate from a recorded stream of proposals.

    Z: (K, d) standard-normal draws, sigma: (K, d) step sizes, dL: (K,) loss
    change of each proposal relative to its parent.
    """
    Z = np.asarray(Z, float); S = np.asarray(sigma, float); dL = np.asarray(dL, float)
    w = Z ** 2 - 1.0
    if control_variate:
        # subtracting a constant from dL leaves the estimator unbiased
        # (E[z_i^2 - 1] = 0) and removes most of its variance
        dL = dL - dL.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(S > 0, dL[:, None] * w / S ** 2, 0.0)
    cnt = np.maximum((S > 0).sum(0), 1)
    return h.sum(0) / cnt


def zo_curvature_probe(loss, theta, sigma, K, rng, antithetic=True):
    """Dedicated probe at a fixed point.  Antithetic pairs cancel the gradient term:
    q = L(th + e) + L(th - e) - 2 L(th) = e^T H e + O(|e|^4)."""
    d = theta.size; f0 = loss(theta); acc = np.zeros(d)
    sig = np.broadcast_to(np.asarray(sigma, float), (d,))
    evals = 1
    for _ in range(K):
        z = rng.normal(size=d)
        e = sig * z
        if antithetic:
            q = loss(theta + e) + loss(theta - e) - 2 * f0; evals += 2
            acc += q * (z ** 2 - 1) / (2 * np.where(sig > 0, sig ** 2, np.inf))
        else:
            q = loss(theta + e) - f0; evals += 1
            acc += q * (z ** 2 - 1) / np.where(sig > 0, sig ** 2, np.inf)
    return acc / K, evals


def fd_curvature(loss, theta, h=1e-3, idx=None):
    """Finite-difference diagonal Hessian (2 evaluations per coordinate). Oracle."""
    f0 = loss(theta); out = np.zeros(theta.size)
    for i in (range(theta.size) if idx is None else idx):
        e = np.zeros_like(theta); e[i] = h
        out[i] = (loss(theta + e) + loss(theta - e) - 2 * f0) / h ** 2
    return out


def importance_to_resistance(h, r_max=0.95, kappa=None):
    """Map curvature to a resistance in [0, r_max): r = r_max * h+ / (h+ + kappa)."""
    hp = np.maximum(h, 0.0)
    if kappa is None:
        pos = hp[hp > 0]
        kappa = np.median(pos) if pos.size else 1.0
    return r_max * hp / (hp + kappa)
