"""Repository parsing: AST-level module facts and the import dependency graph."""
from __future__ import annotations

import ast
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".tox", "build", "dist", ".mypy_cache"}
MAX_FILE_BYTES = 1_000_000
MAX_DISTANCE = 10


def is_test_path(path: str) -> bool:
    p = path.replace("\\", "/")
    base = p.rsplit("/", 1)[-1]
    return base.startswith("test_") or base.endswith("_test.py") or "/tests/" in "/" + p


def path_to_module(path: str) -> str:
    p = path.replace("\\", "/")
    if p.endswith(".py"):
        p = p[:-3]
    parts = [x for x in p.split("/") if x and x != "."]
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


@dataclass
class ModuleInfo:
    path: str
    name: str
    functions: list = field(default_factory=list)
    classes: list = field(default_factory=list)
    imports: set = field(default_factory=set)
    is_test: bool = False
    test_ids: list = field(default_factory=list)
    parse_error: Optional[str] = None


def _resolve_relative(module: Optional[str], level: int, current: str, is_package: bool) -> Optional[str]:
    if level == 0:
        return module
    parts = current.split(".") if current else []
    if not is_package:
        parts = parts[:-1]
    up = level - 1
    if up > len(parts):
        return None
    base = parts[: len(parts) - up] if up else parts
    if module:
        base = base + module.split(".")
    return ".".join(base) if base else None


def parse_source(source: str, path: str) -> ModuleInfo:
    """Parse one file. Never raises: syntax problems are recorded in parse_error."""
    name = path_to_module(path)
    info = ModuleInfo(path=path, name=name, is_test=is_test_path(path))
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        info.parse_error = f"{type(exc).__name__}: {exc}"
        return info
    is_pkg = path.replace("\\", "/").endswith("__init__.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                info.imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_relative(node.module, node.level, name, is_pkg)
            if base is None:
                continue
            info.imports.add(base)
            for alias in node.names:
                if alias.name != "*":
                    info.imports.add(f"{base}.{alias.name}")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.functions.append(node.name)
            if node.name.startswith("test"):
                info.test_ids.append(f"{path}::{node.name}")
        elif isinstance(node, ast.ClassDef):
            info.classes.append(node.name)
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info.functions.append(f"{node.name}.{sub.name}")
                    if node.name.startswith("Test") and sub.name.startswith("test"):
                        info.test_ids.append(f"{path}::{node.name}::{sub.name}")
    return info


class RepoSnapshot:
    """Parsed view of a working tree at one commit."""

    def __init__(self, modules: dict):
        self.modules = modules
        self._name_to_path = {}
        for p, m in sorted(modules.items()):
            self._name_to_path.setdefault(m.name, p)
        self.graph = {p: self._resolve(m) for p, m in modules.items()}
        self._dist_cache = {}

    def _resolve(self, m: ModuleInfo) -> set:
        out = set()
        for imp in m.imports:
            s = imp
            while s:
                hit = self._name_to_path.get(s)
                if hit is not None:
                    if hit != m.path:
                        out.add(hit)
                    break
                s = s.rpartition(".")[0]
        return out

    def distances_from(self, path: str) -> dict:
        """Hop count along import edges from `path` to every module it depends on."""
        if path in self._dist_cache:
            return self._dist_cache[path]
        dist = {}
        if path in self.graph:
            dist[path] = 0
            q = deque([path])
            while q:
                cur = q.popleft()
                if dist[cur] >= MAX_DISTANCE:
                    continue
                for nxt in self.graph.get(cur, ()):
                    if nxt not in dist:
                        dist[nxt] = dist[cur] + 1
                        q.append(nxt)
        self._dist_cache[path] = dist
        return dist

    def dependency_distance(self, test_path: str, changed_path: str) -> Optional[int]:
        return self.distances_from(test_path).get(changed_path)

    def test_modules(self) -> list:
        return sorted(p for p, m in self.modules.items() if m.is_test)


def parse_repo(root: str) -> RepoSnapshot:
    modules = {}
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            full = os.path.join(dirpath, fn)
            if os.path.islink(full):
                continue
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            try:
                if os.path.getsize(full) > MAX_FILE_BYTES:
                    continue
                with open(full, "r", encoding="utf-8", errors="replace") as fh:
                    src = fh.read()
            except OSError:
                continue
            modules[rel] = parse_source(src, rel)
    return RepoSnapshot(modules)
