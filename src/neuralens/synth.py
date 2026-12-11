"""Deterministic synthetic repository with a realistic commit mix (for demos and tests).

Layout: pkg/core0..coreN-1 form an import chain (coreK imports coreK-1); each has tests. A behaviour change in
coreK breaks the tests of coreK and every module downstream of it - which is exactly the signal the dependency
features should learn. Benign commits (comments, docs, unused helpers) never break anything.
"""
from __future__ import annotations

import os
import random
import subprocess

BASE_TS = 1_700_000_000


def _git(repo, *args, env=None):
    subprocess.run(["git", "-C", repo, "-c", "user.name=Synth", "-c", "user.email=synth@example.com",
                    "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True, env={**os.environ, **(env or {})})


def _write(repo, rel, text):
    full = os.path.join(repo, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:
        fh.write(text)


def _module_src(k, step, extra=""):
    head = f"from pkg import core{k-1}\n" if k else ""
    base = "0" if k == 0 else f"core{k-1}.compute()"
    return f"{head}STEP = {step}\n\n\ndef compute():\n    return {base} + STEP\n{extra}"


def _test_src(k, expected):
    return (f"from pkg import core{k}\n\n\n"
            f"def test_compute():\n    assert core{k}.compute() == {expected}\n\n\n"
            f"def test_positive():\n    assert core{k}.compute() > 0\n\n\n"
            f"def test_step_type():\n    assert isinstance(core{k}.STEP, int)\n")


def generate_repo(path: str, n_commits: int = 60, n_modules: int = 6, seed: int = 7) -> list:
    """Create a git repo at `path`; returns the list of commit kinds in order."""
    if n_commits < 2 or n_modules < 1:
        raise ValueError("need n_commits >= 2 and n_modules >= 1")
    rng = random.Random(seed)
    os.makedirs(path, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", path], check=True, capture_output=True)
    base_step = [k + 1 for k in range(n_modules)]
    cur_step = list(base_step)
    extras = [""] * n_modules
    _write(path, "conftest.py", "")
    _write(path, "pkg/__init__.py", "")
    _write(path, "README.md", "# synthetic repo\n")
    for k in range(n_modules):
        _write(path, f"pkg/core{k}.py", _module_src(k, cur_step[k]))
        _write(path, f"tests/test_core{k}.py", _test_src(k, sum(base_step[: k + 1])))
    kinds = []

    def commit(msg, i):
        ts = f"{BASE_TS + i * 3600} +0000"
        _git(path, "add", "-A")
        _git(path, "commit", "-q", "-m", msg, env={"GIT_AUTHOR_DATE": ts, "GIT_COMMITTER_DATE": ts})

    commit("initial import", 0)
    kinds.append("init")
    for i in range(1, n_commits):
        broken = [k for k in range(n_modules) if cur_step[k] != base_step[k]]
        roll = rng.random()
        k = rng.randrange(n_modules)
        if broken and (roll < 0.25 or len(broken) >= 2):
            k = broken[0]
            cur_step[k] = base_step[k]
            _write(path, f"pkg/core{k}.py", _module_src(k, cur_step[k], extras[k]))
            kind, msg = "fix", f"fix: restore expected behaviour in core{k}"
        elif roll < 0.50:
            cur_step[k] += 1
            _write(path, f"pkg/core{k}.py", _module_src(k, cur_step[k], extras[k]))
            kind, msg = "behavior", f"tune core{k}"
        elif roll < 0.70:
            extras[k] += f"\n# note {i}\n"
            _write(path, f"pkg/core{k}.py", _module_src(k, cur_step[k], extras[k]))
            kind, msg = "comment", f"comment core{k}"
        elif roll < 0.85:
            extras[k] += f"\n\ndef helper_{i}():\n    return {i}\n"
            _write(path, f"pkg/core{k}.py", _module_src(k, cur_step[k], extras[k]))
            kind, msg = "helper", f"add helper to core{k}"
        else:
            with open(os.path.join(path, "README.md"), "a", encoding="utf-8") as fh:
                fh.write(f"update {i}\n")
            kind, msg = "docs", "update docs"
        commit(msg, i)
        kinds.append(kind)
    return kinds
