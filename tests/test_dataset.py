import numpy as np
import pytest

from neuralens.dataset import Dataset, build_dataset, chronological_split, label_commit
from neuralens.gitmining import mine_history
from neuralens.sandbox import RunResult
from helpers import sample


@pytest.mark.parametrize("prev,cur,expected", [
    ({"a": "passed"}, {"a": "failed"}, {"a": 1}),
    ({"a": "passed"}, {"a": "passed"}, {"a": 0}),
    ({"a": "failed"}, {"a": "failed"}, {"a": 0}),
    ({"a": "failed"}, {"a": "passed"}, {"a": 0}),
    ({"a": "passed"}, {"a": "skipped"}, {}),
    ({"a": "skipped"}, {"a": "failed"}, {}),
    ({}, {"a": "failed"}, {}),
    ({"a": "passed", "b": "passed"}, {"a": "failed"}, {"a": 1}),
])
def test_label_commit(prev, cur, expected):
    assert label_commit(prev, cur) == expected


class ScriptedRunner:
    """Returns scripted results in order; the directory is the exported commit."""
    def __init__(self, results):
        self.results, self.calls = list(results), 0

    def run_tests(self, workdir):
        r = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        if isinstance(r, Exception):
            raise r
        return r


def ok(**o):
    return RunResult("ok", outcomes=o)


def test_build_dataset_labels_and_skips_first(synth_repo):
    path, _ = synth_repo
    commits = mine_history(path)[:4]
    runner = ScriptedRunner([ok(**{"tests/test_core0.py::test_compute": "passed"}),
                             ok(**{"tests/test_core0.py::test_compute": "failed"}),
                             ok(**{"tests/test_core0.py::test_compute": "passed"}),
                             ok(**{"tests/test_core0.py::test_compute": "passed"})])
    ds = build_dataset(path, commits, runner)
    assert [s.label for s in ds.samples] == [1, 0, 0]
    assert ds.samples[0].commit == commits[1].sha


def test_error_commit_skipped_and_breaks_chain(synth_repo):
    path, _ = synth_repo
    commits = mine_history(path)[:5]
    good = ok(**{"tests/test_core0.py::test_compute": "passed"})
    runner = ScriptedRunner([good, good, RunResult("error", detail="timeout"), good, good])
    ds = build_dataset(path, commits, runner)
    assert [s.commit for s in ds.samples] == [commits[1].sha, commits[4].sha]
    assert ds.skipped_commits[0][0] == commits[2].sha and "timeout" in ds.skipped_commits[0][1]


def test_runner_exception_is_skip_not_crash(synth_repo):
    path, _ = synth_repo
    commits = mine_history(path)[:3]
    ds = build_dataset(path, commits, ScriptedRunner([RuntimeError("boom")]))
    assert len(ds) == 0 and len(ds.skipped_commits) == 3


def test_features_cutoff_never_exceeds_timestamp(synth_repo):
    path, _ = synth_repo
    commits = mine_history(path)[:6]
    good = ok(**{"tests/test_core0.py::test_compute": "passed"})
    ds = build_dataset(path, commits, ScriptedRunner([good]))
    assert ds.samples and all(s.feature_cutoff <= s.timestamp for s in ds.samples)


def test_dataset_matrix_shapes():
    ds = Dataset([sample("c1", 1, label=1), sample("c2", 2, label=0)])
    assert ds.X().shape[0] == 2 and ds.y().tolist() == [1, 0] and ds.n_positive == 1
    assert Dataset().X().shape == (0, len(ds.X()[0]))


def test_subset_and_commits_order():
    ds = Dataset([sample("c1", 1), sample("c2", 2), sample("c1", 1, test="t::z")])
    assert ds.commits() == ["c1", "c2"]
    assert len(ds.subset(["c1"])) == 2


def _ds(n):
    return Dataset([sample(f"c{i}", i, label=i % 2) for i in range(n)])


@pytest.mark.parametrize("n", [3, 5, 10, 50, 101])
def test_chronological_split_partitions_in_order(n):
    tr, ca, te = chronological_split(_ds(n))
    assert len(tr) + len(ca) + len(te) == n and len(tr) and len(ca) and len(te)
    assert max(s.timestamp for s in tr.samples) < min(s.timestamp for s in ca.samples)
    assert max(s.timestamp for s in ca.samples) < min(s.timestamp for s in te.samples)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_split_too_small(n):
    with pytest.raises(ValueError):
        chronological_split(_ds(n))


@pytest.mark.parametrize("tr,ca", [(0, 0.2), (1.0, 0.0), (0.6, 0.4), (0.9, 0.2), (-0.1, 0.2), (0.5, -0.1)])
def test_split_invalid_fractions(tr, ca):
    with pytest.raises(ValueError):
        chronological_split(_ds(10), tr, ca)
