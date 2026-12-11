import os

import pytest

from neuralens.parsing import (MAX_DISTANCE, RepoSnapshot, is_test_path, parse_repo, parse_source,
                               path_to_module)


@pytest.mark.parametrize("path,expected", [
    ("pkg/a.py", "pkg.a"), ("src/pkg/a.py", "pkg.a"), ("pkg/__init__.py", "pkg"),
    ("a.py", "a"), ("./pkg/a.py", "pkg.a"), ("pkg\\a.py", "pkg.a"),
    ("src/__init__.py", ""), ("a/b/c/d.py", "a.b.c.d"),
])
def test_path_to_module(path, expected):
    assert path_to_module(path) == expected


@pytest.mark.parametrize("path,expected", [
    ("tests/test_a.py", True), ("test_a.py", True), ("pkg/a_test.py", True), ("pkg/tests/helper.py", True),
    ("pkg/a.py", False), ("src/testing_utils.py", False), ("pkg/contest.py", False),
    ("tests/conftest.py", True), ("latest/a.py", False), ("pkg/test.py", False),
])
def test_is_test_path(path, expected):
    assert is_test_path(path) is expected


@pytest.mark.parametrize("src,imports", [
    ("import os", {"os"}), ("import a.b.c", {"a.b.c"}), ("from a import b", {"a", "a.b"}),
    ("from a.b import c, d", {"a.b", "a.b.c", "a.b.d"}), ("import a, b", {"a", "b"}),
    ("from a import *", {"a"}), ("def f():\n    import inner", {"inner"}),
])
def test_imports(src, imports):
    assert parse_source(src, "m.py").imports == imports


@pytest.mark.parametrize("src", ["def (", "x = (", "class", "\x00", "if True print(1)", "for in x:"])
def test_syntax_errors_recorded_not_raised(src):
    info = parse_source(src, "bad.py")
    assert info.parse_error is not None
    assert info.functions == [] and info.imports == set()


@pytest.mark.parametrize("path,src,expected", [
    ("pkg/m.py", "from . import x", {"pkg", "pkg.x"}),
    ("pkg/m.py", "from .x import y", {"pkg.x", "pkg.x.y"}),
    ("pkg/sub/m.py", "from .. import z", {"pkg", "pkg.z"}),
    ("pkg/__init__.py", "from . import m", {"pkg", "pkg.m"}),
    ("m.py", "from ... import q", set()),
])
def test_relative_imports(path, src, expected):
    assert parse_source(src, path).imports == expected


def test_functions_classes_and_test_ids():
    src = ("def helper(): pass\n\ndef test_one(): pass\n\nclass TestK:\n    def test_two(self): pass\n"
           "    def util(self): pass\n\nclass Plain:\n    def test_not_collected(self): pass\n")
    info = parse_source(src, "tests/test_x.py")
    assert info.is_test
    assert "helper" in info.functions and "TestK.test_two" in info.functions
    assert info.classes == ["TestK", "Plain"]
    assert info.test_ids == ["tests/test_x.py::test_one", "tests/test_x.py::TestK::test_two"]


def _snap(files):
    return RepoSnapshot({p: parse_source(s, p) for p, s in files.items()})


CHAIN = {"pkg/__init__.py": "", "pkg/a.py": "X=1", "pkg/b.py": "from pkg import a", "pkg/c.py": "from pkg import b",
         "tests/test_c.py": "from pkg import c", "pkg/lonely.py": "Y=2"}


@pytest.mark.parametrize("changed,expected", [
    ("pkg/c.py", 1), ("pkg/b.py", 2), ("pkg/a.py", 3), ("pkg/lonely.py", None), ("tests/test_c.py", 0),
])
def test_dependency_distance_chain(changed, expected):
    assert _snap(CHAIN).dependency_distance("tests/test_c.py", changed) == expected


def test_distance_unknown_test_path():
    assert _snap(CHAIN).dependency_distance("tests/nope.py", "pkg/a.py") is None


def test_cycles_terminate():
    s = _snap({"a.py": "import b", "b.py": "import a", "test_a.py": "import a"})
    assert s.dependency_distance("test_a.py", "b.py") == 2


def test_distance_capped():
    files = {f"m{i}.py": f"import m{i+1}" for i in range(MAX_DISTANCE + 5)}
    files[f"m{MAX_DISTANCE + 5}.py"] = ""
    s = _snap(files)
    assert s.dependency_distance("m0.py", f"m{MAX_DISTANCE}.py") == MAX_DISTANCE
    assert s.dependency_distance("m0.py", f"m{MAX_DISTANCE + 2}.py") is None


def test_self_import_ignored():
    assert _snap({"a.py": "import a"}).graph["a.py"] == set()


def test_parse_repo_skips_junk_dirs(tmp_path):
    for d in (".git", "__pycache__", "venv", "node_modules"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "x.py").write_text("a=1")
    (tmp_path / "ok.py").write_text("a=1")
    assert list(parse_repo(str(tmp_path)).modules) == ["ok.py"]


def test_parse_repo_skips_huge_and_symlink(tmp_path):
    (tmp_path / "big.py").write_text("#" * 1_000_100)
    (tmp_path / "real.py").write_text("a=1")
    os.symlink(str(tmp_path / "real.py"), str(tmp_path / "link.py"))
    assert sorted(parse_repo(str(tmp_path)).modules) == ["real.py"]


def test_parse_repo_tolerates_bad_file_and_bad_bytes(tmp_path):
    (tmp_path / "bad.py").write_text("def (")
    (tmp_path / "bytes.py").write_bytes(b"x = 1\n\xff\xfe\n")
    mods = parse_repo(str(tmp_path)).modules
    assert mods["bad.py"].parse_error and "bytes.py" in mods


def test_test_modules_listing():
    assert _snap(CHAIN).test_modules() == ["tests/test_c.py"]
