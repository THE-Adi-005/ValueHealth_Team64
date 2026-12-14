"""Pickle-safe Platt sigmoid calibrator kept in a dedicated non-__main__ module."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)


class PlattCalibrator:
    """Lightweight Platt sigmoid calibrator over raw model probabilities."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, max_iter=500)

    def fit(self, raw_probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self._lr.fit(_logit(raw_probs), y)
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        return self._lr.predict_proba(_logit(raw_probs))[:, 1]
