import json
import os

import pytest

from neuralens.auditor import LeakageAuditor
from neuralens.cli import main
from neuralens.pipeline import run_pipeline
from neuralens.sandbox import DockerSandbox, UnsafeLocalRunner
from neuralens.synth import generate_repo


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    repo = str(tmp_path_factory.mktemp("e2e") / "repo")
    generate_repo(repo, n_commits=60, seed=11)
    return run_pipeline(repo, UnsafeLocalRunner(acknowledge_untrusted_risk=True), target_recall=0.8)


def test_pipeline_ok_and_audited(report):
    assert report["status"] == "ok" and report["audit_passed"] and len(report["audit"]) == 9


def test_pipeline_selects_fewer_tests_without_missing_everything(report):
    m = report["test_metrics"]
    assert m["reduction"] > 0.3 and m["recall"] >= 0.5


def test_pipeline_blocked_when_audit_fails(tmp_path):
    repo = str(tmp_path / "r")
    generate_repo(repo, n_commits=20, seed=2)

    class Failing(LeakageAuditor):
        def audit(self, *a):
            res = super().audit(*a)
            res[0].passed = False
            return res

    rep = run_pipeline(repo, UnsafeLocalRunner(acknowledge_untrusted_risk=True), auditor=Failing())
    assert rep["status"] == "blocked-by-audit" and "test_metrics" not in rep


def test_pipeline_fail_closed_when_every_run_errors(tmp_path):
    repo = str(tmp_path / "r")
    generate_repo(repo, n_commits=10, seed=2)
    with pytest.raises(ValueError):  # nothing could be labelled -> refuse rather than guess
        run_pipeline(repo, DockerSandbox(exec_fn=lambda c, t: (125, "", "no daemon")))


def test_synth_is_deterministic(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert generate_repo(a, 25, seed=5) == generate_repo(b, 25, seed=5)


@pytest.mark.parametrize("kw", [{"n_commits": 1}, {"n_modules": 0}])
def test_synth_rejects_bad_args(tmp_path, kw):
    with pytest.raises(ValueError):
        generate_repo(str(tmp_path / "x"), **kw)


def test_cli_docker_runner_refuses_without_daemon(monkeypatch, tmp_path):
    monkeypatch.setattr(DockerSandbox, "is_available", lambda self: False)
    with pytest.raises(SystemExit) as e:
        main(["analyze", str(tmp_path), "--runner", "docker"])
    assert "fail-closed" in str(e.value)


def test_cli_sandbox_check(monkeypatch):
    monkeypatch.setattr(DockerSandbox, "is_available", lambda self: False)
    assert main(["sandbox-check"]) == 1


def test_cli_demo_writes_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["demo", "--runner", "local-unsafe", "--commits", "40", "--target-recall", "0.7",
               "--out", "r.json", "--model-out", "m.json"])
    assert rc in (0, 2) and json.load(open("r.json"))["audit"]
