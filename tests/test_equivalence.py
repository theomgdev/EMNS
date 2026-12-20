"""The vectorised EMNS must retrace the original object-per-number code."""
import importlib.util
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emns import EMNS  # noqa: E402


def _load_original():
    spec = importlib.util.spec_from_file_location("lib_and_demo", ROOT / "archive" / "lib_and_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _flat(net):
    ps = net.get_all_parameters()
    return np.array([p.value for p in ps]), np.array([p.resistance for p in ps])


def test_same_trajectory():
    orig = _load_original()
    X, y = orig.create_test_data(n_samples=40, n_features=3, noise=0.1)
    state = np.random.get_state()
    a = orig.EMNSNetwork([3, 4, 3, 1], mutation_rate=0.01)
    ha = a.train(X, y, epochs=300, verbose=False, patience=10_000)
    np.random.set_state(state)
    b = EMNS([3, 4, 3, 1], mutation_rate=0.01, rng=np.random)
    tb, rb = b.theta.copy(), b.r.copy()
    hb = b.train(X, y, epochs=300, patience=10_000)
    va, ra = _flat(a)
    assert va.shape == b.theta.shape
    np.testing.assert_allclose(va, b.theta, rtol=0, atol=1e-9)
    np.testing.assert_allclose(ra, b.r, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ha["performance"], hb["performance"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(ha["mutation_rate"], hb["mutation_rate"], rtol=1e-12)
    assert len(tb) == len(rb)


def test_parameter_count_matches_paper():
    assert EMNS([3, 8, 5, 1]).n_params == 347
