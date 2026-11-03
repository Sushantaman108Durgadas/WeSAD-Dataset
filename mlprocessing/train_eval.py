#!/usr/bin/env python3
"""Train and evaluate WearTwin HGB models with recording-group holdouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

from feature_engineering.feature_validation import validate_feature_frame
from feature_engineering.features import FEATURE_COLUMNS
from mlprocessing.feature_importance import save_permutation_importance
from mlprocessing.models import make_hgb


def _group_splits(
    groups: np.ndarray,
    test_size: float,
    validation_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(
            "At least 3 distinct recording/session groups are required for "
            "train/validation/test evaluation; do not randomly split windows."
        )

    outer = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_validation_idx, test_idx = next(
        outer.split(np.zeros(len(groups)), groups=groups)
    )
    relative_validation_size = validation_size / (1.0 - test_size)
    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_validation_size,
        random_state=random_state + 1,
    )
    train_relative, validation_relative = next(
        inner.split(
            np.zeros(len(train_validation_idx)),
            groups=groups[train_validation_idx],
        )
    )
    return (
        train_validation_idx[train_relative],
        train_validation_idx[validation_relative],
        test_idx,
    )


def _metrics(labels, predictions, classes) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(
            precision_score(labels, predictions, labels=classes, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(labels, predictions, labels=classes, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, labels=classes, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
    }


def _save_confusion_matrix(output: Path, labels, predictions, classes) -> None:
    matrix = confusion_matrix(labels, predictions, labels=classes)
    class_names = [str(value) for value in classes]
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(classes)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("HGB 34-feature held-out test confusion matrix")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close(fig)


def run_training(
    input_path: Path,
    output: Path,
    target_column: str = "target",
    group_column: str = "session_id",
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 42,
    permutation_repeats: int = 10,
) -> dict:
    frame = pd.read_csv(input_path)
    if target_column not in frame.columns:
        raise ValueError(
            f"Supervised training stopped: '{target_column}' is absent. "
            "Supply genuine labels with timestamps aligned to this recording; "
            "do not infer labels from tags.csv or fabricate them."
        )
    if group_column not in frame.columns:
        raise ValueError(
            f"Grouped evaluation requires a '{group_column}' column identifying "
            "recording/session or subject."
        )
    validate_feature_frame(frame)

    frame = frame.dropna(subset=[target_column, group_column]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows have both genuine target labels and group identifiers")
    features = frame.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    labels = frame[target_column].to_numpy()
    groups = frame[group_column].astype(str).to_numpy()

    train_idx, validation_idx, test_idx = _group_splits(
        groups, test_size, validation_size, random_state
    )
    train_classes = np.unique(labels[train_idx])
    if len(train_classes) < 2:
        raise ValueError("Training groups contain fewer than two target classes")
    output.mkdir(parents=True, exist_ok=True)

    validation_model = make_hgb(random_state)
    validation_model.fit(features.iloc[train_idx], labels[train_idx])
    ranking = save_permutation_importance(
        validation_model,
        features.iloc[validation_idx],
        labels[validation_idx],
        output,
        random_state=random_state,
        repeats=permutation_repeats,
    )

    development_idx = np.concatenate((train_idx, validation_idx))
    classes = np.unique(labels)
    full_model = make_hgb(random_state)
    full_model.fit(features.iloc[development_idx], labels[development_idx])
    test_predictions = full_model.predict(features.iloc[test_idx])
    full_metrics = _metrics(labels[test_idx], test_predictions, classes)
    _save_confusion_matrix(output, labels[test_idx], test_predictions, classes)
    report = classification_report(
        labels[test_idx],
        test_predictions,
        labels=classes,
        zero_division=0,
    )
    (output / "classification_report.txt").write_text(report, encoding="utf-8")

    top_features = ranking["feature"].head(8).tolist()
    reduced_model = make_hgb(random_state)
    reduced_model.fit(features.loc[development_idx, top_features], labels[development_idx])
    reduced_predictions = reduced_model.predict(features.loc[test_idx, top_features])
    reduced_metrics = _metrics(labels[test_idx], reduced_predictions, classes)

    evaluation = {
        "target_column": target_column,
        "group_column": group_column,
        "split": {
            "train_groups": sorted(set(groups[train_idx])),
            "validation_groups": sorted(set(groups[validation_idx])),
            "test_groups": sorted(set(groups[test_idx])),
            "train_rows": len(train_idx),
            "validation_rows": len(validation_idx),
            "test_rows": len(test_idx),
        },
        "hgb_configuration": {
            "max_iter": 200,
            "learning_rate": 0.08,
            "max_leaf_nodes": 24,
            "min_samples_leaf": 80,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "class_weight": "balanced",
            "random_state": random_state,
            "scaling": "none; HGB handles feature scales and missing values",
        },
        "34_feature_test_metrics": full_metrics,
        "top_8_features": top_features,
        "top_8_feature_test_metrics": reduced_metrics,
        "feature_importance_validation_scoring": "macro-F1 permutation importance",
    }
    (output / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {
            "model": full_model,
            "feature_columns": list(FEATURE_COLUMNS),
            "target_column": target_column,
            "group_column": group_column,
        },
        output / "wearTwin_hgb_model.joblib",
    )
    print("Top 8 features by validation permutation importance:")
    print(ranking.head(8).to_string(index=False))
    print(json.dumps(evaluation, indent=2))
    return evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--group-column", default="session_id")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--permutation-repeats", type=int, default=10)
    args = parser.parse_args()
    if not 0 < args.test_size < 1 or not 0 < args.validation_size < 1:
        parser.error("test and validation sizes must be between 0 and 1")
    if args.test_size + args.validation_size >= 1:
        parser.error("test and validation sizes must sum to less than 1")
    try:
        run_training(
            args.input.expanduser().resolve(),
            args.output.expanduser().resolve(),
            args.target_column,
            args.group_column,
            args.test_size,
            args.validation_size,
            args.random_state,
            args.permutation_repeats,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
