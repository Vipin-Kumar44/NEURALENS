import subprocess

import pytest

from neuralens.sandbox import (DockerSandbox, SandboxError, UnsafeLocalRunner, interpret,
                               parse_pytest_output)

PASS_OUT = "PASSED t.py::a\nFAILED t.py::b - assert 1 == 2\nSKIPPED [1] t.py:3: no\n"


def test_parse_output_mapping():
    out = parse_pytest_output("PASSED t.py::a\nFAILED t.py::b - x\nERROR t.py::c\nSKIPPED t.py::d\n"
                              "XFAIL t.py::e\nXPASS t.py::f\nnoise line\n")
    assert out == {"t.py::a": "passed", "t.py::b": "failed", "t.py::c": "failed", "t.py::d": "skipped",
                   "t.py::e": "skipped", "t.py::f": "passed"}


@pytest.mark.parametrize("rc,out,status", [
    (0, "PASSED t::a\n", "ok"), (1, "PASSED t::a\nFAILED t::b\n", "ok"), (5, "", "ok"),
    (0, "", "error"), (1, "", "error"), (1, "PASSED t::a\n", "error"),
    (2, "PASSED t::a\n", "error"), (3, "", "error"), (4, "", "error"), (137, "PASSED t::a\n", "error"),
    (124, "", "error"), (-9, "", "error"), (255, "FAILED t::a\n", "error"),
])
def test_interpret_fail_closed(rc, out, status):
    assert interpret(rc, out).status == status


FLAGS = [["--network", "none"], ["--read-only"], ["--cap-drop", "ALL"], ["--security-opt", "no-new-privileges"],
         ["--pids-limit", "256"], ["--user", "65534:65534"], ["--memory", "512m"], ["--rm"]]


@pytest.mark.parametrize("flag", FLAGS, ids=lambda f: f[0])
def test_command_has_hardening_flags(tmp_path, flag):
    cmd = DockerSandbox().build_command(str(tmp_path), "n")
    i = cmd.index(flag[0])
    assert cmd[i:i + len(flag)] == flag


def test_command_mounts_readonly_and_no_shell(tmp_path):
    cmd = DockerSandbox().build_command(str(tmp_path), "n")
    mount = cmd[cmd.index("--mount") + 1]
    assert mount.endswith("dst=/work,readonly") and "sh" not in cmd and "-c" not in cmd


@pytest.mark.parametrize("name", ["a,b", "x\ny"])
def test_workdir_injection_rejected(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    with pytest.raises(SandboxError):
        DockerSandbox.validate_workdir(str(d))


def test_workdir_missing(tmp_path):
    with pytest.raises(SandboxError):
        DockerSandbox.validate_workdir(str(tmp_path / "nope"))


def test_run_ok(tmp_path):
    r = DockerSandbox(exec_fn=lambda c, t: (1, PASS_OUT, "")).run_tests(str(tmp_path))
    assert r.status == "ok" and r.outcomes["t.py::b"] == "failed"


def test_run_timeout_kills_container(tmp_path):
    calls = []

    def ex(cmd, t):
        calls.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, t)
        return 0, "", ""

    r = DockerSandbox(exec_fn=ex, timeout=5).run_tests(str(tmp_path))
    assert r.status == "error" and "timeout" in r.detail
    assert calls[-1][1] == "kill" and calls[-1][2] == calls[0][calls[0].index("--name") + 1]


@pytest.mark.parametrize("exc", [FileNotFoundError(), OSError("x"), subprocess.SubprocessError("y")])
def test_run_infrastructure_errors_fail_closed(tmp_path, exc):
    def ex(cmd, t):
        raise exc
    assert DockerSandbox(exec_fn=ex).run_tests(str(tmp_path)).status == "error"


@pytest.mark.parametrize("rc", [125, 126, 127])
def test_docker_start_failure(tmp_path, rc):
    r = DockerSandbox(exec_fn=lambda c, t: (rc, "", "err")).run_tests(str(tmp_path))
    assert r.status == "error" and "docker" in r.detail


def test_bad_workdir_returns_error_not_exception():
    assert DockerSandbox(exec_fn=lambda c, t: (0, "", "")).run_tests("/definitely/not/here").status == "error"


@pytest.mark.parametrize("kw", [{"timeout": 0}, {"pids_limit": 0}, {"timeout": -1}])
def test_invalid_limits(kw):
    with pytest.raises(ValueError):
        DockerSandbox(**kw)


def test_is_available():
    assert DockerSandbox(exec_fn=lambda c, t: (0, "", "")).is_available()
    assert not DockerSandbox(exec_fn=lambda c, t: (1, "", "")).is_available()

    def boom(c, t):
        raise FileNotFoundError()
    assert not DockerSandbox(exec_fn=boom).is_available()


def test_unsafe_runner_requires_acknowledgement(monkeypatch):
    monkeypatch.setenv("NEURALENS_ALLOW_UNSAFE", "1")
    with pytest.raises(SandboxError):
        UnsafeLocalRunner()
    monkeypatch.delenv("NEURALENS_ALLOW_UNSAFE")
    with pytest.raises(SandboxError):
        UnsafeLocalRunner(acknowledge_untrusted_risk=True)


def test_unsafe_runner_runs_and_times_out(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALENS_ALLOW_UNSAFE", "1")
    (tmp_path / "test_a.py").write_text("def test_ok():\n    assert True\n\ndef test_bad():\n    assert False\n")
    r = UnsafeLocalRunner(acknowledge_untrusted_risk=True).run_tests(str(tmp_path))
    assert r.status == "ok" and r.outcomes == {"test_a.py::test_ok": "passed", "test_a.py::test_bad": "failed"}
    (tmp_path / "test_a.py").write_text("import time\n\ndef test_slow():\n    time.sleep(30)\n")
    r = UnsafeLocalRunner(timeout=2, acknowledge_untrusted_risk=True).run_tests(str(tmp_path))
    assert r.status == "error" and "timeout" in r.detail


def test_unsafe_runner_collection_error_is_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALENS_ALLOW_UNSAFE", "1")
    (tmp_path / "test_a.py").write_text("def (:\n")
    assert UnsafeLocalRunner(acknowledge_untrusted_risk=True).run_tests(str(tmp_path)).status == "error"
