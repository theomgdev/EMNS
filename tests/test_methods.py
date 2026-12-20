"""Sanity checks for the estimators and baselines used in the paper."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from emns import EMNS  # noqa: E402
from emns.baselines import MLP, one_plus_one_es  # noqa: E402
from emns.importance import fd_curvature, zo_curvature_probe, importance_to_resistance  # noqa: E402


def test_mlp_gradient_matches_finite_differences():
    rs = np.random.RandomState(0)
    m = MLP([3, 5, 1], rs); X = rs.randn(20, 3); y = rs.randn(20, 1)
    g = m.grad(X, y); e = 1e-6; th = m.theta
    num = np.array([(m.mse(X, y, th + e * np.eye(th.size)[i]) - m.mse(X, y, th - e * np.eye(th.size)[i])) / (2 * e)
                    for i in range(th.size)])
    np.testing.assert_allclose(g, num, atol=1e-7)


def test_zo_probe_recovers_diagonal_curvature():
    lam = np.array([1.0, 2.0, 4.0, 8.0])
    f = lambda w: 0.5 * float(np.sum(lam * w ** 2))
    h, _ = zo_curvature_probe(f, np.zeros(4), 0.1, 20000, np.random.RandomState(0))
    np.testing.assert_allclose(h, lam, rtol=0.15)


def test_fd_curvature_exact_on_quadratic():
    lam = np.array([1.0, 3.0])
    h = fd_curvature(lambda w: 0.5 * float(np.sum(lam * w ** 2)), np.zeros(2))
    np.testing.assert_allclose(h, lam, rtol=1e-6)


def test_resistance_map_bounds():
    r = importance_to_resistance(np.array([-1.0, 0.0, 1.0, 100.0]))
    assert r[0] == 0 and r[1] == 0 and 0 < r[2] < r[3] < 0.95


def test_es_solves_small_quadratic():
    f = lambda w: float(np.sum((w - 1) ** 2))
    _, fv, _, _ = one_plus_one_es(f, np.zeros(5), 3000, sigma0=0.5, rng=np.random.RandomState(0))
    assert fv < 1e-6


def test_ghosts_do_not_change_output():
    a = EMNS([2, 3, 1], rng=np.random.RandomState(1))
    b = EMNS([2, 3, 1], rng=np.random.RandomState(1), n_ghost=7)
    b.theta[b.n_real:] = 123.0
    X = np.random.RandomState(2).randn(10, 2)
    np.testing.assert_array_equal(a.forward(X), b.forward(X))
