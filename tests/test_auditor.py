import copy

import pytest

from neuralens.auditor import ALL_CHECKS, LeakageAuditor, LeakageError
from neuralens.dataset import Dataset
from helpers import make_splits, sample


def by_name(results):
    return {r.name: r for r in results}


def test_nine_checks_registered():
    assert len(ALL_CHECKS) == 9 and len(LeakageAuditor().audit(*make_splits())) == 9


def test_clean_splits_pass():
    assert all(r.passed for r in LeakageAuditor().audit(*make_splits()))
    assert len(LeakageAuditor().assert_clean(*make_splits())) == 9


def test_temporal_overlap_detected():
    tr, ca, te = make_splits()
    te.samples[0].timestamp = 5
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["temporal_order"].passed


def test_train_calib_overlap_detected():
    tr, ca, te = make_splits()
    ca.samples[0].timestamp = 15
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["temporal_order"].passed


def test_shared_commit_detected():
    tr, ca, te = make_splits()
    te.samples.append(sample("c1", 50, "t::z"))
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["commit_disjoint"].passed


def test_duplicate_pairs_detected():
    tr, ca, te = make_splits()
    tr.samples.append(copy.copy(tr.samples[0]))
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["unique_samples"].passed


@pytest.mark.parametrize("name", ["label", "test_outcome", "has_failed", "Result_x", "status", "target_y"])
def test_label_like_feature_names_detected(name):
    tr, ca, te = make_splits()
    tr.samples[0].features[name] = 0.0
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["feature_names"].passed


def test_future_history_detected():
    tr, ca, te = make_splits()
    ca.samples[0].feature_cutoff = 999
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["feature_causality"].passed


def test_label_proxy_detected():
    tr, ca, te = make_splits()
    for ds in (tr, ca, te):
        for s in ds.samples:
            s.features["n_files"] = float(s.label)
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["label_proxy"].passed


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_detected(bad):
    tr, ca, te = make_splits()
    te.samples[0].features["n_files"] = bad
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["finite_features"].passed


def test_single_class_train_detected():
    tr, ca, te = make_splits()
    for s in tr.samples:
        s.label = 0
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["class_coverage"].passed


@pytest.mark.parametrize("which", ["train", "test"])
def test_empty_splits_fail(which):
    tr, ca, te = make_splits()
    kw = {"train": (Dataset(), ca, te), "test": (tr, ca, Dataset())}[which]
    assert not all(r.passed for r in LeakageAuditor().audit(*kw))


def test_calibration_without_positives_fails():
    tr, ca, te = make_splits()
    for s in ca.samples:
        s.label = 0
    assert not by_name(LeakageAuditor().audit(tr, ca, te))["calibration_isolated"].passed


def test_assert_clean_raises_with_details():
    tr, ca, te = make_splits()
    te.samples[0].timestamp = 1
    with pytest.raises(LeakageError, match="temporal_order"):
        LeakageAuditor().assert_clean(tr, ca, te)


def test_crashing_check_counts_as_failure():
    def boom(*a):
        raise RuntimeError("x")
    aud = LeakageAuditor()
    aud.checks = (boom,)
    r = aud.audit(*make_splits())
    assert not r[0].passed and "crashed" in r[0].detail
