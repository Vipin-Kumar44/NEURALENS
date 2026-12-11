"""Risk-controlled test selection.

The threshold is a split-conformal-style quantile over *calibration positives*, so that the expected share of
true regressions that get skipped stays below `1 - target_recall`. Everything uncertain is run (fail-closed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .features import feature_vector


def calibrate_threshold(pos_scores, target_recall: float = 0.95) -> float:
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must be in (0, 1]")
    s = np.sort(np.asarray(list(pos_scores), dtype=float))
    if len(s) == 0 or not np.isfinite(s).all():
        return 0.0  # no evidence -> select everything
    alpha = 1.0 - target_recall
    k = int(math.floor(alpha * (len(s) + 1)))
    if k < 1:
        return 0.0  # too few positives to justify skipping anything
    return float(s[k - 1])


@dataclass
class SelectionDecision:
    selected: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    reasons: dict = field(default_factory=dict)


class TestSelector:
    __test__ = False  # not a pytest class

    def __init__(self, model, threshold: float):
        self.model = model
        self.threshold = threshold

    def select(self, rows: dict, always_run=()) -> SelectionDecision:
        dec = SelectionDecision()
        always = set(always_run)
        for test_id in sorted(rows):
            reason = None
            if test_id in always:
                reason = "always-run"
            elif self.model is None or not getattr(self.model, "fitted", False):
                reason = "fail-closed:no-model"
            else:
                try:
                    vec = np.array([feature_vector(rows[test_id], self.model.feature_names)], dtype=float)
                    p = float(self.model.predict_proba(vec)[0])
                    if not math.isfinite(p):
                        reason = "fail-closed:non-finite-score"
                    elif p >= self.threshold:
                        reason = f"risk>={self.threshold:.3f}"
                except Exception:  # noqa: BLE001
                    reason = "fail-closed:feature-error"
            if reason:
                dec.selected.append(test_id)
                dec.reasons[test_id] = reason
            else:
                dec.skipped.append(test_id)
        return dec


def evaluate_selection(scores, labels, commits, threshold: float) -> dict:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = len(labels)
    if n == 0:
        return {"n": 0, "recall": 1.0, "missed": 0, "selection_rate": 0.0, "reduction": 0.0,
                "commit_recall": 1.0, "regression_commits": 0, "missed_commits": 0}
    chosen = scores >= threshold
    pos = labels == 1
    caught = int((chosen & pos).sum())
    total_pos = int(pos.sum())
    by_commit = {}
    for c, p, ch in zip(commits, pos, chosen):
        d = by_commit.setdefault(c, [False, False])
        if p:
            d[0] = True
            if not ch:
                d[1] = True
    reg_commits = sum(1 for v in by_commit.values() if v[0])
    missed_commits = sum(1 for v in by_commit.values() if v[1])
    rate = float(chosen.mean())
    return {
        "n": n,
        "positives": total_pos,
        "recall": (caught / total_pos) if total_pos else 1.0,
        "missed": total_pos - caught,
        "selection_rate": rate,
        "reduction": 1.0 - rate,
        "regression_commits": reg_commits,
        "missed_commits": missed_commits,
        "commit_recall": 1.0 - (missed_commits / reg_commits) if reg_commits else 1.0,
    }
