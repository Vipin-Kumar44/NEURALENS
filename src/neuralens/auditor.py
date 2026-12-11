"""Nine-check data-leakage auditor for the train / calibration / test protocol."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FORBIDDEN_FEATURE_TOKENS = ("label", "outcome", "failed", "result", "status", "verdict", "target")


class LeakageError(RuntimeError):
    pass


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def _times(ds):
    return [s.timestamp for s in ds.samples]


def check_temporal_order(train, calib, test) -> CheckResult:
    if not len(train) or not len(test):
        return CheckResult("temporal_order", False, "train/test empty")
    t_end = max(_times(train))
    if len(calib) and max(_times(calib)) > min(_times(test)):
        return CheckResult("temporal_order", False, "calibration overlaps test period")
    if len(calib) and t_end > min(_times(calib)):
        return CheckResult("temporal_order", False, "train overlaps calibration period")
    if t_end > min(_times(test)):
        return CheckResult("temporal_order", False, "train overlaps test period")
    return CheckResult("temporal_order", True)


def check_commit_disjoint(train, calib, test) -> CheckResult:
    a, b, c = set(train.commits()), set(calib.commits()), set(test.commits())
    shared = (a & b) | (a & c) | (b & c)
    return CheckResult("commit_disjoint", not shared, f"{len(shared)} shared commits" if shared else "")


def check_unique_samples(train, calib, test) -> CheckResult:
    seen, dup = set(), 0
    for ds in (train, calib, test):
        for s in ds.samples:
            k = (s.commit, s.test_id)
            dup += k in seen
            seen.add(k)
    return CheckResult("unique_samples", dup == 0, f"{dup} duplicate (commit,test) pairs" if dup else "")


def check_feature_names(train, calib, test) -> CheckResult:
    names = set()
    for ds in (train, calib, test):
        for s in ds.samples:
            names.update(s.features)
    bad = sorted(n for n in names if any(tok in n.lower() for tok in FORBIDDEN_FEATURE_TOKENS))
    return CheckResult("feature_names", not bad, f"label-like feature names: {bad}" if bad else "")


def check_feature_causality(train, calib, test) -> CheckResult:
    bad = sum(1 for ds in (train, calib, test) for s in ds.samples if s.feature_cutoff > s.timestamp)
    return CheckResult("feature_causality", bad == 0, f"{bad} samples use history from the future" if bad else "")


def check_label_proxy(train, calib, test) -> CheckResult:
    samples = train.samples + calib.samples + test.samples
    if len(samples) < 3:
        return CheckResult("label_proxy", True, "too few samples to test")
    y = np.array([s.label for s in samples], dtype=float)
    if y.std() == 0:
        return CheckResult("label_proxy", True, "constant labels")
    flagged = []
    for name in sorted(samples[0].features):
        x = np.array([s.features.get(name, 0.0) for s in samples], dtype=float)
        if not np.isfinite(x).all() or x.std() == 0:
            continue
        if abs(float(np.corrcoef(x, y)[0, 1])) >= 0.999:
            flagged.append(name)
    return CheckResult("label_proxy", not flagged, f"features track the label: {flagged}" if flagged else "")


def check_finite(train, calib, test) -> CheckResult:
    bad = 0
    for ds in (train, calib, test):
        for s in ds.samples:
            bad += sum(1 for v in s.features.values() if not math.isfinite(v))
    return CheckResult("finite_features", bad == 0, f"{bad} non-finite values" if bad else "")


def check_class_coverage(train, calib, test) -> CheckResult:
    if not len(train) or not len(test):
        return CheckResult("class_coverage", False, "empty train or test split")
    if len({s.label for s in train.samples}) < 2:
        return CheckResult("class_coverage", False, "train split lacks both classes")
    return CheckResult("class_coverage", True)


def check_calibration_isolated(train, calib, test) -> CheckResult:
    if not len(calib):
        return CheckResult("calibration_isolated", False, "no calibration split")
    if calib.n_positive == 0:
        return CheckResult("calibration_isolated", False, "calibration split has no positives")
    return CheckResult("calibration_isolated", True)


ALL_CHECKS = (
    check_temporal_order, check_commit_disjoint, check_unique_samples, check_feature_names,
    check_feature_causality, check_label_proxy, check_finite, check_class_coverage,
    check_calibration_isolated,
)


class LeakageAuditor:
    """Runs the nine leakage checks; a crashing check counts as a failure (fail-closed)."""

    checks = ALL_CHECKS

    def audit(self, train, calib, test) -> list:
        results = []
        for chk in self.checks:
            try:
                results.append(chk(train, calib, test))
            except Exception as exc:  # noqa: BLE001 - an erroring check counts as a failure
                results.append(CheckResult(chk.__name__.replace("check_", ""), False, f"check crashed: {exc}"))
        return results

    def assert_clean(self, train, calib, test) -> list:
        results = self.audit(train, calib, test)
        failed = [r for r in results if not r.passed]
        if failed:
            raise LeakageError("; ".join(f"{r.name}: {r.detail}" for r in failed))
        return results
