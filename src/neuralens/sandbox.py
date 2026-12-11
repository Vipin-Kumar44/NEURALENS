"""Sandboxed, fail-closed test execution.

Untrusted repository code only ever runs inside a locked-down Docker container: no network, read-only root FS
and source mount, all capabilities dropped, non-root, memory/CPU/PID limits and a hard wall-clock timeout.
Any problem (Docker missing, timeout, OOM, unparsable output, odd exit code) yields status="error" - never a
guess and never a silent fallback to running on the host.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field

_LINE_RE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)")
_OUTCOME = {"PASSED": "passed", "XPASS": "passed", "FAILED": "failed", "ERROR": "failed",
            "SKIPPED": "skipped", "XFAIL": "skipped"}
OK_EXIT_CODES = {0, 1, 5}  # pass, test failures, nothing collected
PYTEST_ARGS = ["-q", "-rA", "--tb=no", "-p", "no:cacheprovider", "--color=no"]


class SandboxError(RuntimeError):
    pass


@dataclass
class RunResult:
    status: str  # "ok" | "error"
    outcomes: dict = field(default_factory=dict)
    detail: str = ""
    duration: float = 0.0


def parse_pytest_output(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = _LINE_RE.match(line.strip())
        if m:
            out[m.group(2)] = _OUTCOME[m.group(1)]
    return out


def interpret(returncode: int, stdout: str, stderr: str = "") -> RunResult:
    """Turn a raw process result into a RunResult, failing closed on anything suspicious."""
    if returncode not in OK_EXIT_CODES:
        reason = "killed (timeout/OOM?)" if returncode in (137, 124, -9) else f"pytest exit code {returncode}"
        return RunResult("error", detail=reason)
    outcomes = parse_pytest_output(stdout)
    if returncode == 0 and not outcomes:
        return RunResult("error", detail="exit 0 but no parsable results")
    if returncode == 1 and not outcomes:
        return RunResult("error", detail="exit 1 but no parsable results")
    if returncode == 1 and "failed" not in outcomes.values():
        return RunResult("error", detail="exit 1 but no failing test reported")
    return RunResult("ok", outcomes=outcomes)


def _default_exec(cmd, timeout):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


class DockerSandbox:
    def __init__(self, image: str = "neuralens-sandbox:latest", memory: str = "512m", cpus: str = "1.0",
                 pids_limit: int = 256, timeout: int = 120, docker_bin: str = "docker", exec_fn=None):
        if timeout <= 0 or pids_limit <= 0:
            raise ValueError("timeout and pids_limit must be positive")
        self.image, self.memory, self.cpus = image, memory, cpus
        self.pids_limit, self.timeout, self.docker_bin = pids_limit, timeout, docker_bin
        self._exec = exec_fn or _default_exec

    @staticmethod
    def validate_workdir(workdir: str) -> str:
        path = os.path.abspath(workdir)
        if any(ch in path for ch in ",\n\r\x00"):
            raise SandboxError("unsafe characters in workdir path")
        if not os.path.isdir(path):
            raise SandboxError(f"workdir does not exist: {path}")
        return path

    def build_command(self, workdir: str, name: str) -> list:
        path = self.validate_workdir(workdir)
        return [
            self.docker_bin, "run", "--rm", "--name", name,
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", self.memory, "--memory-swap", self.memory,
            "--cpus", str(self.cpus),
            "--pids-limit", str(self.pids_limit),
            "--user", "65534:65534",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--mount", f"type=bind,src={path},dst=/work,readonly",
            "--workdir", "/work",
            self.image, "python", "-m", "pytest", *PYTEST_ARGS,
        ]

    def is_available(self) -> bool:
        try:
            rc, _, _ = self._exec([self.docker_bin, "info"], 20)
            return rc == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def run_tests(self, workdir: str) -> RunResult:
        start = time.time()
        name = f"neuralens-{uuid.uuid4().hex[:12]}"
        try:
            cmd = self.build_command(workdir, name)
        except SandboxError as exc:
            return RunResult("error", detail=str(exc))
        try:
            rc, out, err = self._exec(cmd, self.timeout)
        except subprocess.TimeoutExpired:
            self._kill(name)
            return RunResult("error", detail=f"timeout after {self.timeout}s", duration=time.time() - start)
        except FileNotFoundError:
            return RunResult("error", detail="docker executable not found")
        except (OSError, subprocess.SubprocessError) as exc:
            return RunResult("error", detail=f"sandbox failure: {exc}")
        if rc == 125 or rc == 126 or rc == 127:
            return RunResult("error", detail=f"docker could not start container (exit {rc})")
        res = interpret(rc, out, err)
        res.duration = time.time() - start
        return res

    def _kill(self, name: str) -> None:
        try:
            self._exec([self.docker_bin, "kill", name], 20)
        except Exception:  # noqa: BLE001 - best effort
            pass


class UnsafeLocalRunner:
    """Runs tests directly on the host. ONLY for trusted code (e.g. the synthetic demo repo).

    Needs both a constructor acknowledgement and NEURALENS_ALLOW_UNSAFE=1 in the environment.
    """

    def __init__(self, timeout: int = 120, acknowledge_untrusted_risk: bool = False):
        if not acknowledge_untrusted_risk or os.environ.get("NEURALENS_ALLOW_UNSAFE") != "1":
            raise SandboxError("UnsafeLocalRunner requires acknowledge_untrusted_risk=True and NEURALENS_ALLOW_UNSAFE=1")
        self.timeout = timeout

    def run_tests(self, workdir: str) -> RunResult:
        start = time.time()
        try:
            path = DockerSandbox.validate_workdir(workdir)
            p = subprocess.run([sys.executable, "-m", "pytest", *PYTEST_ARGS], cwd=path, capture_output=True,
                               text=True, timeout=self.timeout,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return RunResult("error", detail=f"timeout after {self.timeout}s")
        except (OSError, SandboxError) as exc:
            return RunResult("error", detail=str(exc))
        res = interpret(p.returncode, p.stdout, p.stderr)
        res.duration = time.time() - start
        return res
