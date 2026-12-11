"""Plain data containers shared across the pipeline."""
from __future__ import annotations

import re
from dataclasses import dataclass

_FIX_RE = re.compile(r"\b(fix(es|ed)?|bug|revert|hotfix|patch|regress\w*)\b", re.IGNORECASE)


@dataclass(frozen=True)
class FileChange:
    path: str
    added: int
    deleted: int


@dataclass(frozen=True)
class CommitInfo:
    sha: str
    parents: tuple
    timestamp: int
    author: str
    message: str
    files: tuple = ()

    @property
    def churn(self) -> int:
        return sum(f.added + f.deleted for f in self.files)

    @property
    def lines_added(self) -> int:
        return sum(f.added for f in self.files)

    @property
    def lines_deleted(self) -> int:
        return sum(f.deleted for f in self.files)

    @property
    def paths(self) -> list:
        return [f.path for f in self.files]

    @property
    def is_fix(self) -> bool:
        return bool(_FIX_RE.search(self.message or ""))
