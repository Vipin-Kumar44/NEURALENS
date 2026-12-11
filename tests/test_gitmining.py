import pytest

from neuralens.gitmining import (RS, US, GitError, cochange_counts, export_commit, mine_history, parse_log,
                                 run_git)
from neuralens.models import CommitInfo, FileChange


def _chunk(sha="a" * 40, parents="", ts="100", author="me", subject="msg", files=()):
    return f"{RS}{sha}{US}{parents}{US}{ts}{US}{author}{US}{subject}\n" + "".join(files)


def test_parse_log_empty():
    assert parse_log("") == []
    assert parse_log("   \n") == []


def test_parse_log_basic():
    c = parse_log(_chunk(files=["3\t1\tsrc/a.py\n", "0\t5\tb.py\n"]))[0]
    assert c.timestamp == 100 and c.churn == 9 and c.paths == ["src/a.py", "b.py"]


def test_parse_log_binary_numstat():
    c = parse_log(_chunk(files=["-\t-\timg.png\n"]))[0]
    assert c.files[0] == FileChange("img.png", 0, 0)


@pytest.mark.parametrize("raw", [RS + "short" + US + "header\n", RS + f"a{US}b{US}notint{US}au{US}s\n"])
def test_parse_log_malformed_skipped(raw):
    assert parse_log(raw) == []


def test_parse_log_subject_with_separator():
    c = parse_log(_chunk(subject=f"a{US}b"))[0]
    assert c.message == f"a{US}b"


def test_parse_log_merge_parents():
    assert parse_log(_chunk(parents="p1 p2"))[0].parents == ("p1", "p2")


@pytest.mark.parametrize("msg,expected", [
    ("fix: crash", True), ("Fixed the bug", True), ("hotfix prod", True), ("revert change", True),
    ("regression in parser", True), ("Bug report", True), ("add feature", False), ("prefix handling", False),
    ("update docs", False), ("", False),
])
def test_is_fix(msg, expected):
    assert CommitInfo("s", (), 0, "a", msg).is_fix is expected


def test_mine_history_order_and_count(synth_repo):
    path, kinds = synth_repo
    commits = mine_history(path)
    assert len(commits) == len(kinds)
    assert [c.timestamp for c in commits] == sorted(c.timestamp for c in commits)
    assert commits[0].parents == ()


def test_mine_history_max_commits(synth_repo):
    path, _ = synth_repo
    full = mine_history(path)
    last3 = mine_history(path, max_commits=3)
    assert [c.sha for c in last3] == [c.sha for c in full[-3:]]


@pytest.mark.parametrize("bad", [0, -1])
def test_mine_history_invalid_max(synth_repo, bad):
    with pytest.raises(ValueError):
        mine_history(synth_repo[0], max_commits=bad)


def test_run_git_error(tmp_path):
    with pytest.raises(GitError):
        run_git(str(tmp_path), "log")


def test_mine_history_not_a_repo(tmp_path):
    with pytest.raises(GitError):
        mine_history(str(tmp_path))


def test_cochange_counts():
    mk = lambda *p: CommitInfo("s", (), 0, "a", "m", tuple(FileChange(x, 1, 0) for x in p))
    c = cochange_counts([mk("a", "b"), mk("b", "a", "c"), mk("c")])
    assert c[("a", "b")] == 2 and c[("a", "c")] == 1 and c[("b", "c")] == 1


def test_export_commit(synth_repo, tmp_path):
    path, _ = synth_repo
    sha = mine_history(path)[0].sha
    export_commit(path, sha, str(tmp_path / "out"))
    assert (tmp_path / "out" / "pkg" / "core0.py").exists()
    assert not (tmp_path / "out" / ".git").exists()


@pytest.mark.parametrize("sha", ["", "--output=x", "abc;rm -rf", "HEAD~1", "-p"])
def test_export_commit_rejects_bad_rev(synth_repo, tmp_path, sha):
    with pytest.raises(GitError):
        export_commit(synth_repo[0], sha, str(tmp_path / "o"))


def test_export_commit_unknown_sha(synth_repo, tmp_path):
    with pytest.raises(GitError):
        export_commit(synth_repo[0], "deadbeef" * 5, str(tmp_path / "o"))
