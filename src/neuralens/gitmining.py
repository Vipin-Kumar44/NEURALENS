"""Git history mining."""
from __future__ import annotations

import io
import os
import subprocess
import tarfile
from collections import Counter
from itertools import combinations

from .models import CommitInfo, FileChange

RS = "\x1e"
US = "\x1f"


class GitError(RuntimeError):
    pass


def run_git(repo: str, *args: str, timeout: int = 120, binary: bool = False):
    try:
        proc = subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True,
            timeout=timeout,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except FileNotFoundError as exc:
        raise GitError("git executable not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {' '.join(args)} timed out") from exc
    if proc.returncode != 0:
        raise GitError(proc.stderr.decode("utf-8", "replace").strip() or f"git exited {proc.returncode}")
    return proc.stdout if binary else proc.stdout.decode("utf-8", "replace")


def parse_log(raw: str) -> list:
    """Parse output of `git log --numstat` produced with our format string."""
    commits = []
    for chunk in raw.split(RS):
        if not chunk.strip():
            continue
        lines = chunk.split("\n")
        head = lines[0].split(US)
        if len(head) < 5:
            continue
        sha, parents, ts, author, subject = head[0], head[1], head[2], head[3], US.join(head[4:])
        try:
            ts_i = int(ts)
        except ValueError:
            continue
        files = []
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            a, d, path = parts
            files.append(FileChange(path, int(a) if a.isdigit() else 0, int(d) if d.isdigit() else 0))
        commits.append(
            CommitInfo(sha=sha.strip(), parents=tuple(parents.split()), timestamp=ts_i,
                       author=author, message=subject, files=tuple(files))
        )
    return commits


def mine_history(repo: str, max_commits: int = None, ref: str = "HEAD") -> list:
    """Return commits oldest-first."""
    fmt = f"--format={RS}%H{US}%P{US}%ct{US}%an{US}%s"
    args = ["log", "--reverse", "--numstat", "--no-renames", fmt]
    if max_commits is not None:
        if max_commits < 1:
            raise ValueError("max_commits must be >= 1")
        args += ["-n", str(max_commits)]
    args.append(ref)
    return parse_log(run_git(repo, *args))


def cochange_counts(commits) -> Counter:
    """How often each unordered file pair changed together."""
    c = Counter()
    for cm in commits:
        for a, b in combinations(sorted(set(cm.paths)), 2):
            c[(a, b)] += 1
    return c


def export_commit(repo: str, sha: str, dest: str) -> None:
    """Materialise the tree of `sha` into `dest` (without .git), safely."""
    if not sha or sha.startswith("-") or not all(ch.isalnum() for ch in sha):
        raise GitError(f"invalid revision: {sha!r}")
    data = run_git(repo, "archive", "--format=tar", sha, binary=True)
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(dest, filter="data")
