"""PyTorch MLP used for runtime.device=cuda (exercised here on CPU).

torch is imported inside the tests, not at collection time: on macOS torch and XGBoost
bundle different libomp copies, and using both in one process crashes or hangs. On Linux
both use libgomp. Run this file on its own on macOS (``pytest tests/test_torch_mlp.py``).
"""

import sys

import numpy as np
import pytest
from sklearn.base import clone


@pytest.fixture
def mlp_cls():
    if sys.platform == "darwin" and "xgboost" in sys.modules:
        pytest.skip("macOS: torch + XGBoost libomp conflict in one process; run this file alone.")
    pytest.importorskip("torch")
    from src.torch_mlp import TorchMLPClassifier
    return TorchMLPClassifier


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


@pytest.mark.parametrize("early_stopping", [False, True])
def test_learns_separable_data_and_is_reproducible(mlp_cls, early_stopping):
    X, y = _data()
    kw = dict(hidden_layer_sizes=[16], batch_size=64, max_iter=50, random_state=42, device="cpu",
              early_stopping=early_stopping)
    p1 = mlp_cls(**kw).fit(X, y).predict_proba(X)
    p2 = mlp_cls(**kw).fit(X, y).predict_proba(X)
    assert p1.shape == (len(X), 2)
    np.testing.assert_allclose(p1.sum(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(p1, p2)
    assert ((p1[:, 1] >= 0.5).astype(int) == y).mean() > 0.95


def test_clone_and_set_params_like_sklearn(mlp_cls):
    est = mlp_cls(device="cpu")
    est2 = clone(est).set_params(hidden_layer_sizes=[8, 4], alpha=0.001)
    assert est2.get_params()["alpha"] == 0.001
    X, y = _data(200)
    assert list(est2.set_params(max_iter=5).fit(X, y).classes_) == [0, 1]
