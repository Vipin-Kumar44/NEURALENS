import numpy as np
import pytest

from neuralens.model import RegressionPredictor
from neuralens.selector import TestSelector, calibrate_threshold, evaluate_selection
from helpers import feats


@pytest.mark.parametrize("scores,target,expected", [
    ([], 0.95, 0.0), ([0.9], 0.95, 0.0), (list(np.linspace(0.1, 0.9, 19)), 0.95, 0.1),
    (list(np.linspace(0.1, 0.9, 39)), 0.95, 0.1 + 0.8 / 38), (list(np.linspace(0.1, 0.9, 20)), 0.5, None),
    ([0.2, 0.4, 0.6, 0.8], 1.0, 0.0), ([float("nan"), 0.5], 0.9, 0.0),
])
def test_calibrate_threshold(scores, target, expected):
    t = calibrate_threshold(scores, target)
    if expected is not None:
        assert t == pytest.approx(expected)
    else:
        assert 0.1 < t < 0.9


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_calibrate_rejects_bad_target(bad):
    with pytest.raises(ValueError):
        calibrate_threshold([0.5], bad)


def test_calibration_coverage_on_exchangeable_scores():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(1500):
        cal, new = rng.random(60), rng.random(200)
        t = calibrate_threshold(cal, 0.9)
        hits.append((new >= t).mean())
    # guarantee is in expectation: 1 - k/(n+1) = 0.9016 for n=60; allow Monte-Carlo noise
    assert np.mean(hits) >= 0.895


def _model():
    rng = np.random.default_rng(0)
    from neuralens.features import FEATURE_NAMES
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    y = (X[:, 0] > 0.3).astype(int)
    return RegressionPredictor().fit(X, y)


@pytest.mark.parametrize("model", [None, RegressionPredictor()])
def test_selector_fail_closed_without_model(model):
    d = TestSelector(model, 0.5).select({"a": feats(), "b": feats()})
    assert d.selected == ["a", "b"] and not d.skipped
    assert all(r == "fail-closed:no-model" for r in d.reasons.values())


def test_selector_fail_closed_on_bad_features():
    d = TestSelector(_model(), 0.99).select({"bad": {"n_files": 1.0}, "nan": feats(n_files=float("nan"))})
    assert sorted(d.selected) == ["bad", "nan"]
    assert set(d.reasons.values()) == {"fail-closed:feature-error"}


def test_selector_always_run_and_threshold():
    m = _model()
    rows = {"hi": feats(n_files=5.0), "lo": feats(n_files=-5.0), "must": feats(n_files=-5.0)}
    from neuralens.features import FEATURE_NAMES
    rows = {k: {**{n: 0.0 for n in FEATURE_NAMES}, "n_files": v["n_files"]} for k, v in rows.items()}
    d = TestSelector(m, 0.5).select(rows, always_run={"must"})
    assert "hi" in d.selected and "lo" in d.skipped and d.reasons["must"] == "always-run"


def test_evaluate_selection_basic():
    m = evaluate_selection([0.9, 0.2, 0.8, 0.1], [1, 1, 0, 0], ["a", "a", "b", "b"], 0.5)
    assert m["recall"] == 0.5 and m["missed"] == 1 and m["selection_rate"] == 0.5
    assert m["regression_commits"] == 1 and m["missed_commits"] == 1 and m["commit_recall"] == 0.0


@pytest.mark.parametrize("scores,labels", [([], []), ([0.1, 0.2], [0, 0])])
def test_evaluate_selection_degenerate(scores, labels):
    m = evaluate_selection(scores, labels, ["a"] * len(labels), 0.5)
    assert m["recall"] == 1.0 and m["missed"] == 0
