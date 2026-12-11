import json

import numpy as np
import pytest

from neuralens.model import NotFittedError, RegressionPredictor

NAMES = ["x1", "x2"]


def data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + 0.1 * rng.normal(size=n) > 0.5).astype(int)
    return X, y


def fitted():
    X, y = data()
    return RegressionPredictor(NAMES).fit(X, y), X, y


def test_learns_signal():
    m, X, y = fitted()
    p = m.predict_proba(X)
    assert p[y == 1].mean() > p[y == 0].mean() + 0.3


def test_probabilities_in_unit_interval():
    m, X, _ = fitted()
    p = m.predict_proba(X * 100)
    assert ((p >= 0) & (p <= 1)).all()


def test_importance_orders_by_magnitude():
    m, _, _ = fitted()
    assert list(m.importance())[0] == "x1"


def test_deterministic():
    X, y = data()
    a = RegressionPredictor(NAMES).fit(X, y).predict_proba(X)
    b = RegressionPredictor(NAMES).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)


def test_constant_feature_ok():
    X, y = data()
    X[:, 1] = 3.0
    assert np.isfinite(RegressionPredictor(NAMES).fit(X, y).predict_proba(X)).all()


@pytest.mark.parametrize("X,y", [
    (np.zeros((0, 2)), np.zeros(0)),
    (np.zeros((4, 3)), np.array([0, 1, 0, 1])),
    (np.zeros((4, 2)), np.array([0, 1, 0])),
    (np.array([[np.nan, 0], [1, 1]]), np.array([0, 1])),
    (np.array([[np.inf, 0], [1, 1]]), np.array([0, 1])),
    (np.zeros((4, 2)), np.zeros(4)),
    (np.zeros((4, 2)), np.ones(4)),
    (np.zeros(4), np.zeros(4)),
])
def test_fit_rejects_bad_input(X, y):
    with pytest.raises(ValueError):
        RegressionPredictor(NAMES).fit(X, y)


def test_unfitted_errors():
    m = RegressionPredictor(NAMES)
    assert not m.fitted
    for fn in (lambda: m.predict_proba([[0, 0]]), m.to_dict, m.importance):
        with pytest.raises(NotFittedError):
            fn()


@pytest.mark.parametrize("bad", [[[np.nan, 0]], [[np.inf, 1]], [[1, 2, 3]]])
def test_predict_rejects_bad_rows(bad):
    m, _, _ = fitted()
    with pytest.raises(ValueError):
        m.predict_proba(bad)


def test_1d_input_reshaped():
    m, _, _ = fitted()
    assert m.predict_proba([0.0, 0.0]).shape == (1,)


def test_save_load_roundtrip(tmp_path):
    m, X, _ = fitted()
    path = str(tmp_path / "m.json")
    m.save(path)
    assert np.allclose(RegressionPredictor.load(path).predict_proba(X), m.predict_proba(X))
    assert "w" in json.load(open(path))


def test_load_corrupt_dimension(tmp_path):
    m, _, _ = fitted()
    d = m.to_dict()
    d["w"] = d["w"][:1]
    with pytest.raises(ValueError):
        RegressionPredictor.from_dict(d)


def test_load_missing_key():
    with pytest.raises(KeyError):
        RegressionPredictor.from_dict({"feature_names": ["a"]})


def test_class_imbalance_still_scores_positives_higher():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 2))
    y = (X[:, 0] > 1.8).astype(int)
    m = RegressionPredictor(NAMES).fit(X, y)
    p = m.predict_proba(X)
    assert p[y == 1].mean() > p[y == 0].mean()
