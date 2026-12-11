"""Leakage-safe feature extraction.

Every feature for commit C may only use (a) the contents of C itself and (b) outcomes of
commits strictly *before* C. `HistoryState.update` is called only after C's features are emitted.
"""
from __future__ import annotations

import math
from collections import defaultdict

from .parsing import MAX_DISTANCE, RepoSnapshot, is_test_path

NEVER_TOUCHED_HOURS = 24.0 * 365

FEATURE_NAMES = [
    "n_files",
    "lines_added",
    "lines_deleted",
    "log_churn",
    "n_src_files",
    "touches_test_file",
    "touches_any_test",
    "min_dep_distance",
    "direct_dependency",
    "reachable",
    "n_reachable_changed",
    "test_fail_rate",
    "log_test_runs",
    "file_test_fail_rate",
    "is_fix",
    "log_max_file_touches",
    "log_hours_since_touch",
]


class HistoryState:
    def __init__(self):
        self.test_runs = defaultdict(int)
        self.test_fails = defaultdict(int)
        self.file_touches = defaultdict(int)
        self.file_last_ts = {}
        self.pair_touches = defaultdict(int)  # (test, file) -> commits where file changed & test sampled
        self.pair_fails = defaultdict(int)
        self.cutoff_ts = 0
        self.commits_seen = 0

    def update(self, commit, labels: dict) -> None:
        """Fold a finished commit (and its test labels) into the history."""
        for test, y in labels.items():
            self.test_runs[test] += 1
            self.test_fails[test] += int(y)
            for f in commit.paths:
                self.pair_touches[(test, f)] += 1
                self.pair_fails[(test, f)] += int(y)
        for f in commit.paths:
            self.file_touches[f] += 1
            self.file_last_ts[f] = commit.timestamp
        self.cutoff_ts = max(self.cutoff_ts, commit.timestamp)
        self.commits_seen += 1


def extract_features(commit, test_id: str, snapshot: RepoSnapshot, state: HistoryState) -> dict:
    test_path = test_id.split("::")[0]
    paths = commit.paths
    src_files = [p for p in paths if p.endswith(".py") and not is_test_path(p)]
    dists = [snapshot.dependency_distance(test_path, p) for p in src_files]
    reach = [d for d in dists if d is not None]
    min_d = min(reach) if reach else MAX_DISTANCE + 1

    runs = state.test_runs.get(test_id, 0)
    fails = state.test_fails.get(test_id, 0)
    pair_rates = [
        state.pair_fails.get((test_id, p), 0) / (state.pair_touches.get((test_id, p), 0) + 1.0)
        for p in paths
    ]
    touches = [state.file_touches.get(p, 0) for p in paths]
    hours = [
        max(0.0, (commit.timestamp - state.file_last_ts[p]) / 3600.0)
        for p in paths if p in state.file_last_ts
    ]
    hrs = min(hours) if hours else NEVER_TOUCHED_HOURS

    return {
        "n_files": float(len(paths)),
        "lines_added": float(commit.lines_added),
        "lines_deleted": float(commit.lines_deleted),
        "log_churn": math.log1p(commit.churn),
        "n_src_files": float(len(src_files)),
        "touches_test_file": float(test_path in paths),
        "touches_any_test": float(any(is_test_path(p) for p in paths)),
        "min_dep_distance": float(min_d),
        "direct_dependency": float(min_d == 1),
        "reachable": float(bool(reach)),
        "n_reachable_changed": float(len(reach)),
        "test_fail_rate": (fails + 0.5) / (runs + 5.0),
        "log_test_runs": math.log1p(runs),
        "file_test_fail_rate": max(pair_rates) if pair_rates else 0.0,
        "is_fix": float(commit.is_fix),
        "log_max_file_touches": math.log1p(max(touches)) if touches else 0.0,
        "log_hours_since_touch": math.log1p(hrs),
    }


def feature_vector(features: dict, names=None) -> list:
    names = names or FEATURE_NAMES
    return [float(features[n]) for n in names]
