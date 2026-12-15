import numpy as np

from advisor.model import OnlineLogit


def test_fresh_model_predicts_half():
    m = OnlineLogit(3)
    assert np.allclose(m.predict_proba(np.zeros((4, 3))), 0.5)
    assert np.allclose(m.predict_proba(np.ones((2, 3))), 0.5)


def test_learns_signal():
    rng = np.random.default_rng(1)
    m = OnlineLogit(4)
    for _ in range(300):
        X = rng.uniform(-1, 1, (30, 4))
        y = ((X[:, 0] + rng.normal(0, 0.3, 30)) > 0).astype(float)
        m.update(X, y)
    assert m.weights[0] > 0
    assert np.argmax(np.abs(m.weights)) == 0
    X = rng.uniform(-1, 1, (2000, 4))
    y = (X[:, 0] > 0).astype(float)
    acc = ((m.predict_proba(X) > 0.5) == y).mean()
    assert acc > 0.7


def test_roundtrip_dict():
    m = OnlineLogit(3)
    m.update(np.array([[1.0, -1.0, 0.5]]), np.array([1.0]))
    m2 = OnlineLogit.from_dict(m.to_dict())
    X = np.array([[0.2, 0.3, -0.4]])
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))
    assert m2.t == m.t


def test_update_ignores_nan_rows():
    m = OnlineLogit(2)
    m.update(np.array([[np.nan, 1.0], [1.0, 1.0]]), np.array([1.0, 1.0]))
    assert np.isfinite(m.weights).all() and np.isfinite(m.bias)
    m.update(np.array([[np.nan, 1.0]]), np.array([np.nan]))
    assert np.isfinite(m.weights).all()
