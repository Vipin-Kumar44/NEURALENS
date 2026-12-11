"""End-to-end pipeline: mine -> label (sandboxed) -> split -> audit -> fit -> calibrate -> evaluate."""
from __future__ import annotations

from dataclasses import asdict

from .auditor import LeakageAuditor
from .dataset import build_dataset, chronological_split
from .gitmining import mine_history
from .model import RegressionPredictor
from .selector import calibrate_threshold, evaluate_selection


def run_pipeline(repo: str, runner, max_commits: int = None, target_recall: float = 0.95,
                 train_frac: float = 0.6, calib_frac: float = 0.2, auditor=None) -> dict:
    commits = mine_history(repo, max_commits=max_commits)
    ds = build_dataset(repo, commits, runner)
    train, calib, test = chronological_split(ds, train_frac, calib_frac)

    audit = (auditor or LeakageAuditor()).audit(train, calib, test)
    audit_ok = all(r.passed for r in audit)
    report = {
        "commits_mined": len(commits),
        "commits_skipped": len(ds.skipped_commits),
        "samples": {"train": len(train), "calibration": len(calib), "test": len(test)},
        "audit": [asdict(r) for r in audit],
        "audit_passed": audit_ok,
    }
    if not audit_ok:  # fail closed: never train/evaluate on data that failed the leakage audit
        report["status"] = "blocked-by-audit"
        return report

    model = RegressionPredictor().fit(train.X(), train.y())
    cal_scores = model.predict_proba(calib.X())
    thr = calibrate_threshold(cal_scores[calib.y() == 1], target_recall)
    test_scores = model.predict_proba(test.X())
    metrics = evaluate_selection(test_scores, test.y(), [s.commit for s in test.samples], thr)
    report.update(status="ok", threshold=thr, target_recall=target_recall, test_metrics=metrics,
                  feature_weights=model.importance())
    report["_model"] = model
    return report
