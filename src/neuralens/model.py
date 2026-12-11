"""Dependency-light logistic regression (numpy), JSON-serialisable (no pickle)."""
from __future__ import annotations

import json

import numpy as np

from .features import FEATURE_NAMES


class NotFittedError(RuntimeError):
    pass


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class RegressionPredictor:
    def __init__(self, feature_names=None, l2: float = 1.0, lr: float = 0.2, iters: int = 800):
        self.feature_names = list(feature_names or FEATURE_NAMES)
        self.l2, self.lr, self.iters = l2, lr, iters
        self.mean = self.std = self.w = None
        self.b = 0.0

    @property
    def fitted(self) -> bool:
        return self.w is not None

    def fit(self, X, y) -> "RegressionPredictor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError("X has wrong shape for feature_names")
        if len(X) != len(y):
            raise ValueError("X and y length mismatch")
        if len(X) == 0:
            raise ValueError("cannot fit on empty data")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN/inf")
        if len(set(y.tolist())) < 2:
            raise ValueError("training data needs both classes")
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std < 1e-12, 1.0, std)
        Z = (X - self.mean) / self.std
        pos = y.sum()
        neg = len(y) - pos
        sw = np.where(y == 1, len(y) / (2.0 * pos), len(y) / (2.0 * neg))
        w = np.zeros(Z.shape[1])
        b = 0.0
        for _ in range(self.iters):
            p = _sigmoid(Z @ w + b)
            err = (p - y) * sw
            w -= self.lr * (Z.T @ err / len(y) + self.l2 * w / len(y))
            b -= self.lr * err.mean()
        self.w, self.b = w, float(b)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if not self.fitted:
            raise NotFittedError("model is not fitted")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.feature_names):
            raise ValueError("feature count mismatch")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN/inf")
        return _sigmoid(((X - self.mean) / self.std) @ self.w + self.b)

    def to_dict(self) -> dict:
        if not self.fitted:
            raise NotFittedError("model is not fitted")
        return {"feature_names": self.feature_names, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d: dict) -> "RegressionPredictor":
        m = cls(feature_names=d["feature_names"])
        m.mean, m.std, m.w, m.b = (np.array(d["mean"]), np.array(d["std"]), np.array(d["w"]), float(d["b"]))
        if not (len(m.mean) == len(m.std) == len(m.w) == len(m.feature_names)):
            raise ValueError("corrupt model: dimension mismatch")
        return m

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path: str) -> "RegressionPredictor":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def importance(self) -> dict:
        if not self.fitted:
            raise NotFittedError("model is not fitted")
        return dict(sorted(zip(self.feature_names, self.w.tolist()), key=lambda kv: -abs(kv[1])))
