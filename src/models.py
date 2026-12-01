"""Reproducible classifier pipelines and the single-feature threshold baseline."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SingleFeatureThreshold(ClassifierMixin, BaseEstimator):
    """Choose one feature and ordered thresholds using training data only."""

    def __init__(self, candidate_quantiles: tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8)):
        self.candidate_quantiles = candidate_quantiles

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SingleFeatureThreshold":
        values = np.asarray(X, dtype=float)
        labels = np.asarray(y)
        self.classes_ = np.unique(labels)
        if len(self.classes_) < 2:
            raise ValueError("SingleFeatureThreshold requires at least two classes")
        best_score = -1.0
        self.feature_index_ = 0
        self.thresholds_: tuple[float, ...] = ()
        for column in range(values.shape[1]):
            finite = values[np.isfinite(values[:, column]), column]
            if not len(finite):
                continue
            candidates = np.unique(np.quantile(finite, self.candidate_quantiles))
            choices = combinations(candidates, len(self.classes_) - 1)
            for thresholds in choices:
                predicted = self.classes_[np.searchsorted(thresholds, values[:, column], side="right")]
                score = f1_score(labels, predicted, average="macro", zero_division=0)
                if score > best_score:
                    best_score = float(score)
                    self.feature_index_ = column
                    self.thresholds_ = tuple(float(value) for value in thresholds)
        if best_score < 0:
            raise ValueError("No finite values are available for threshold selection")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        return self.classes_[
            np.searchsorted(self.thresholds_, values[:, self.feature_index_], side="right")
        ]


def make_model(name: str, seed: int = 42) -> Pipeline:
    imputer = ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    if name == "majority":
        return Pipeline([
            imputer,
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ])
    if name == "single_feature_threshold":
        return Pipeline([
            imputer,
            ("classifier", SingleFeatureThreshold()),
        ])
    if name == "logistic":
        return Pipeline([
            imputer,
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced", max_iter=2000,
                solver="lbfgs", random_state=seed,
            )),
        ])
    if name == "hist_gradient_boosting":
        return Pipeline([
            imputer,
            ("classifier", HistGradientBoostingClassifier(
                class_weight="balanced", max_iter=150, learning_rate=0.05,
                min_samples_leaf=20, early_stopping=False, random_state=seed,
            )),
        ])
    if name == "random_forest":
        return Pipeline([
            imputer,
            ("classifier", RandomForestClassifier(
                n_estimators=250, class_weight="balanced_subsample",
                min_samples_leaf=3, n_jobs=1, random_state=seed,
            )),
        ])
    if name == "mlp":
        return Pipeline([
            imputer,
            ("scale", StandardScaler()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(32,), alpha=1e-3,
                max_iter=300, early_stopping=False, random_state=seed,
            )),
        ])
    raise ValueError(f"Unknown model: {name}")


def parameter_grid(name: str) -> list[dict[str, object]]:
    if name == "logistic":
        return [{"classifier__C": value} for value in (0.1, 1.0, 10.0)]
    if name == "hist_gradient_boosting":
        return [
            {"classifier__max_leaf_nodes": leaves, "classifier__l2_regularization": l2}
            for leaves in (7, 15) for l2 in (1.0, 5.0)
        ]
    if name == "random_forest":
        return [
            {"classifier__max_depth": depth, "classifier__max_features": fraction}
            for depth in (None, 12) for fraction in ("sqrt", 0.8)
        ]
    if name == "mlp":
        return [{"classifier__alpha": 1e-3}]
    return [{}]


def is_tunable(name: str) -> bool:
    return name in {"logistic", "hist_gradient_boosting", "random_forest"}
