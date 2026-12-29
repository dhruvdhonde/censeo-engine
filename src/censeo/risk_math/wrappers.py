from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class PrefitProba(BaseEstimator, ClassifierMixin):
    """Wraps precomputed calibrated PDs for MAPIE SplitConformalClassifier."""

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def fit(self, X: Any, y: Any = None) -> "PrefitProba":
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        p = np.clip(arr[:, 0], 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)