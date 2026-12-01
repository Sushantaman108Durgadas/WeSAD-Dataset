"""Fold-local subject baseline normalization without test-label lookahead."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SubjectBaselineNormalizer:
    """Normalize known subjects using only baseline windows supplied to ``fit``.

    An unseen subject is left in raw units. This is intentional for leave-one-
    subject-out evaluation: no labels or future samples from the held-out
    subject are used to estimate its calibration statistics.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.statistics_: dict[object, tuple[pd.Series, pd.Series]] = {}
        self.columns_: list[str] = []

    def fit(
        self,
        features: pd.DataFrame,
        subjects: np.ndarray,
        labels: np.ndarray,
        window_starts: np.ndarray | None = None,
    ) -> "SubjectBaselineNormalizer":
        if len(features) != len(subjects) or len(features) != len(labels):
            raise ValueError("features, subjects, and labels must have equal length")
        if window_starts is not None and len(features) != len(window_starts):
            raise ValueError("window_starts must have the same length as features")
        self.columns_ = list(features.columns)
        frame = features.replace([np.inf, -np.inf], np.nan).copy()
        frame["_subject"] = np.asarray(subjects)
        frame["_label"] = np.asarray(labels)
        if window_starts is not None:
            frame["_window_start"] = np.asarray(window_starts, dtype=float)
        for subject, group in frame.groupby("_subject"):
            baseline = group[group["_label"] == 1]
            if window_starts is not None:
                nonbaseline = group[group["_label"] != 1]
                if not nonbaseline.empty:
                    first_nonbaseline = nonbaseline["_window_start"].min()
                    baseline = baseline[baseline["_window_start"] < first_nonbaseline]
            if not baseline.empty:
                self.statistics_[subject] = (
                    baseline[self.columns_].mean(),
                    baseline[self.columns_].std(ddof=0),
                )
        return self

    def transform(self, features: pd.DataFrame, subjects: np.ndarray) -> pd.DataFrame:
        if len(features) != len(subjects):
            raise ValueError("features and subjects must have equal length")
        if list(features.columns) != self.columns_:
            raise ValueError("feature columns differ from the fitted baseline normalizer")
        result = features.replace([np.inf, -np.inf], np.nan).copy()
        for index, subject in enumerate(subjects):
            if subject not in self.statistics_:
                continue
            mean, std = self.statistics_[subject]
            row = result.iloc[index]
            result.iloc[index] = (row - mean) / (std + self.eps)
        return result

    def fit_transform(
        self,
        features: pd.DataFrame,
        subjects: np.ndarray,
        labels: np.ndarray,
        window_starts: np.ndarray | None = None,
    ) -> pd.DataFrame:
        return self.fit(features, subjects, labels, window_starts).transform(features, subjects)
