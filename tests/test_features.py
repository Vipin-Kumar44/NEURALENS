import math

import pytest

from neuralens.features import FEATURE_NAMES, NEVER_TOUCHED_HOURS, HistoryState, extract_features, feature_vector
from neuralens.models import CommitInfo, FileChange
from neuralens.parsing import MAX_DISTANCE, RepoSnapshot, parse_source

FILES = {"pkg/a.py": "X=1", "pkg/b.py": "from pkg import a", "tests/test_b.py": "from pkg import b",
         "pkg/other.py": "Z=1"}
SNAP = RepoSnapshot({p: parse_source(s, p) for p, s in FILES.items()})
TEST = "tests/test_b.py::test_x"


def commit(paths, ts=1000, msg="m", added=2, deleted=1):
    return CommitInfo("sha", ("p",), ts, "a", msg, tuple(FileChange(p, added, deleted) for p in paths))


def feats(paths, state=None, **kw):
    return extract_features(commit(paths, **kw), TEST, SNAP, state or HistoryState())


def test_feature_names_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_every_feature_emitted_and_finite():
    f = feats(["pkg/a.py"])
    assert all(n in f and math.isfinite(f[n]) for n in FEATURE_NAMES)


def test_no_extra_features():
    assert set(feats(["pkg/a.py"])) == set(FEATURE_NAMES)


@pytest.mark.parametrize("paths,dist", [(["pkg/b.py"], 1), (["pkg/a.py"], 2), (["pkg/other.py"], MAX_DISTANCE + 1),
                                        (["pkg/a.py", "pkg/b.py"], 1), (["README.md"], MAX_DISTANCE + 1)])
def test_min_dep_distance(paths, dist):
    assert feats(paths)["min_dep_distance"] == dist


def test_direct_and_reachable_flags():
    f = feats(["pkg/b.py"])
    assert f["direct_dependency"] == 1 and f["reachable"] == 1
    f = feats(["pkg/other.py"])
    assert f["direct_dependency"] == 0 and f["reachable"] == 0


def test_n_reachable_changed():
    assert feats(["pkg/a.py", "pkg/b.py", "pkg/other.py"])["n_reachable_changed"] == 2


def test_touching_test_file_flags():
    f = feats(["tests/test_b.py"])
    assert f["touches_test_file"] == 1 and f["touches_any_test"] == 1
    f = feats(["tests/test_other.py"])
    assert f["touches_test_file"] == 0 and f["touches_any_test"] == 1


def test_size_features():
    f = feats(["pkg/a.py", "pkg/b.py"], added=5, deleted=2)
    assert (f["n_files"], f["lines_added"], f["lines_deleted"]) == (2, 10, 4)
    assert f["log_churn"] == pytest.approx(math.log1p(14))


@pytest.mark.parametrize("msg,v", [("fix bug", 1.0), ("add stuff", 0.0)])
def test_is_fix_feature(msg, v):
    assert feats(["pkg/a.py"], msg=msg)["is_fix"] == v


def test_cold_start_priors():
    f = feats(["pkg/a.py"])
    assert f["test_fail_rate"] == pytest.approx(0.1)
    assert f["log_test_runs"] == 0 and f["log_hours_since_touch"] == pytest.approx(math.log1p(NEVER_TOUCHED_HOURS))


def test_history_raises_fail_rate():
    st = HistoryState()
    st.update(commit(["pkg/a.py"], ts=500), {TEST: 1})
    st.update(commit(["pkg/a.py"], ts=600), {TEST: 1})
    f = feats(["pkg/a.py"], state=st)
    assert f["test_fail_rate"] > 0.1 and f["file_test_fail_rate"] > 0 and f["log_test_runs"] > 0


def test_history_state_counts_and_cutoff():
    st = HistoryState()
    st.update(commit(["a", "b"], ts=500), {"t1": 1, "t2": 0})
    assert st.test_runs["t1"] == 1 and st.test_fails["t1"] == 1 and st.test_fails["t2"] == 0
    assert st.file_touches["a"] == 1 and st.cutoff_ts == 500 and st.commits_seen == 1


def test_cutoff_is_monotonic():
    st = HistoryState()
    st.update(commit(["a"], ts=900), {})
    st.update(commit(["a"], ts=100), {})
    assert st.cutoff_ts == 900


def test_features_do_not_see_own_labels():
    st = HistoryState()
    before = feats(["pkg/a.py"], state=st)
    again = feats(["pkg/a.py"], state=st)  # extraction must not mutate state
    assert before == again


def test_hours_since_touch():
    st = HistoryState()
    st.update(commit(["pkg/a.py"], ts=0), {})
    f = feats(["pkg/a.py"], state=st, ts=7200)
    assert f["log_hours_since_touch"] == pytest.approx(math.log1p(2.0))


def test_hours_never_negative():
    st = HistoryState()
    st.update(commit(["pkg/a.py"], ts=9000), {})
    assert feats(["pkg/a.py"], state=st, ts=10)["log_hours_since_touch"] == 0.0


def test_feature_vector_order_and_custom_names():
    f = feats(["pkg/a.py"])
    assert feature_vector(f) == [f[n] for n in FEATURE_NAMES]
    assert feature_vector(f, ["n_files"]) == [1.0]


def test_feature_vector_missing_key():
    with pytest.raises(KeyError):
        feature_vector({}, ["n_files"])


def test_empty_commit():
    f = extract_features(commit([]), TEST, SNAP, HistoryState())
    assert f["n_files"] == 0 and f["log_max_file_touches"] == 0 and f["file_test_fail_rate"] == 0
