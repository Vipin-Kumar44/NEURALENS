"""Labelled dataset construction: (commit, test) -> did the commit flip the test pass -> fail?"""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .features import FEATURE_NAMES, HistoryState, extract_features, feature_vector
from .gitmining import export_commit
from .parsing import parse_repo


@dataclass
class Sample:
    commit: str
    timestamp: int
    test_id: str
    features: dict
    label: int
    feature_cutoff: int = 0


@dataclass
class Dataset:
    samples: list = field(default_factory=list)
    skipped_commits: list = field(default_factory=list)
    commit_order: list = field(default_factory=list)

    def __len__(self):
        return len(self.samples)

    def X(self, names=None):
        names = names or FEATURE_NAMES
        if not self.samples:
            return np.zeros((0, len(names)))
        return np.array([feature_vector(s.features, names) for s in self.samples], dtype=float)

    def y(self):
        return np.array([s.label for s in self.samples], dtype=int)

    def commits(self) -> list:
        seen, out = set(), []
        for s in self.samples:
            if s.commit not in seen:
                seen.add(s.commit)
                out.append(s.commit)
        return out

    def subset(self, commit_shas) -> "Dataset":
        keep = set(commit_shas)
        return Dataset([s for s in self.samples if s.commit in keep],
                       commit_order=[c for c in self.commit_order if c in keep])

    @property
    def n_positive(self) -> int:
        return int(sum(s.label for s in self.samples))


def label_commit(prev: dict, cur: dict) -> dict:
    """Label = test passed at parent and fails at this commit. Only tests present in both runs."""
    out = {}
    for t, o in cur.items():
        p = prev.get(t)
        if p is None or o == "skipped" or p == "skipped":
            continue
        out[t] = int(p == "passed" and o == "failed")
    return out


def build_dataset(repo: str, commits: list, runner, work_root: str = None) -> Dataset:
    """Run the suite (via `runner`, normally the sandbox) at every commit and derive labelled samples.

    A commit whose run errors (timeout, sandbox failure, ...) is *skipped* and breaks the chain, so we never
    label across a gap or invent outcomes (fail-closed).
    """
    ds = Dataset(commit_order=[c.sha for c in commits])
    state = HistoryState()
    prev = None
    root = tempfile.mkdtemp(prefix="neuralens-", dir=work_root)
    try:
        for i, commit in enumerate(commits):
            dest = f"{root}/c{i}"
            try:
                export_commit(repo, commit.sha, dest)
                result = runner.run_tests(dest)
                snapshot = parse_repo(dest)
            except Exception as exc:  # noqa: BLE001 - any failure => skip, never guess
                ds.skipped_commits.append((commit.sha, f"{type(exc).__name__}: {exc}"))
                prev = None
                shutil.rmtree(dest, ignore_errors=True)
                continue
            shutil.rmtree(dest, ignore_errors=True)
            if result.status != "ok":
                ds.skipped_commits.append((commit.sha, result.detail or result.status))
                prev = None
                continue
            if prev is not None:
                labels = label_commit(prev, result.outcomes)
                for test_id, y in sorted(labels.items()):
                    feats = extract_features(commit, test_id, snapshot, state)
                    ds.samples.append(Sample(commit.sha, commit.timestamp, test_id, feats, y, state.cutoff_ts))
                state.update(commit, labels)
            else:
                state.update(commit, {})
            prev = result.outcomes
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return ds


def chronological_split(ds: Dataset, train: float = 0.6, calib: float = 0.2):
    """Split by whole commits in time order -> (train, calibration, test)."""
    if not 0 < train < 1 or not 0 <= calib < 1 or train + calib >= 1:
        raise ValueError("invalid split fractions")
    commits = ds.commits()
    n = len(commits)
    if n < 3:
        raise ValueError("need at least 3 commits with samples to split")
    a = max(1, int(n * train))
    b = max(a + 1, int(n * (train + calib)))
    b = min(b, n - 1)
    a = min(a, b - 1) if b - 1 >= 1 else a
    return ds.subset(commits[:a]), ds.subset(commits[a:b]), ds.subset(commits[b:])
