#!/usr/bin/env python3
"""Subject-wise WearTwin state classification on WESAD window features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "label"
NON_PREDICTOR_COLUMNS = {
    "subject_id", "label", "window_start_s", "window_end_s", "label_purity",
}
CLASS_NAMES = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}


def make_models() -> dict[str, Pipeline]:
    return {
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=150, max_leaf_nodes=15,
                min_samples_leaf=30, l2_regularization=5.0, class_weight="balanced",
                early_stopping=True, random_state=42,
            )),
        ]),
        "logistic_baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1500, class_weight="balanced", C=1.0,
                solver="lbfgs", random_state=42,
            )),
        ]),
        "mlp": Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                batch_size=64,
                learning_rate_init=1e-3,
                max_iter=500,
                early_stopping=False,
                random_state=42,
            )),
        ]),
    }


def evaluate_model(model: Pipeline, features: pd.DataFrame, subjects: np.ndarray,
                   labels: np.ndarray, output: Path, model_name: str) -> dict:
    splitter = LeaveOneGroupOut()
    predictions = np.full(len(features), -1, dtype=int)
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(features, labels, subjects), 1):
        fold_model = clone(model)
        fold_model.fit(features.iloc[train_idx], labels[train_idx])
        pred = fold_model.predict(features.iloc[test_idx])
        predictions[test_idx] = pred
        y_test = labels[test_idx]
        held_out = np.unique(subjects[test_idx]).tolist()
        fold_rows.append({
            "fold": fold,
            "held_out_subject": held_out,
            "accuracy": float(np.mean(y_test == pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "windows": len(test_idx),
        })

    classes = sorted(set(labels.tolist()))
    names = [CLASS_NAMES[x] for x in classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=classes, zero_division=0,
    )
    report = {
        "model": model_name,
        "accuracy": float(np.mean(labels == predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "folds": fold_rows,
        "per_class": {
            CLASS_NAMES[class_id]: {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i]),
            }
            for i, class_id in enumerate(classes)
        },
    }

    cm = confusion_matrix(labels, predictions, labels=classes)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{model_name}: held-subject confusion matrix")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center",
                    color="white" if cm[row, col] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(output / f"{model_name}_confusion_matrix.png", dpi=180)
    plt.close(fig)

    pd.DataFrame(fold_rows).to_csv(output / f"{model_name}_subject_metrics.csv", index=False)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument(
        "--model",
        choices=("hist_gradient_boosting", "logistic_baseline", "mlp"),
        default="hist_gradient_boosting",
        help="Classifier to save after evaluating both models.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    required = {TARGET_COLUMN, "subject_id"}
    if not required.issubset(frame.columns):
        parser.error(f"Input missing columns: {required - set(frame.columns)}")
    if not {"window_start_s", "window_end_s"}.issubset(frame.columns):
        parser.error("Input must include window_start_s and window_end_s")
    if args.max_subjects:
        keep = sorted(frame["subject_id"].unique())[:args.max_subjects]
        frame = frame[frame["subject_id"].isin(keep)].copy()

    frame = frame[frame[TARGET_COLUMN].isin(CLASS_NAMES)].copy()
    window_durations = (
        frame["window_end_s"] - frame["window_start_s"]
    ).dropna().unique()
    if len(window_durations) != 1 or window_durations[0] <= 0:
        parser.error("Input must contain one consistent, positive window duration")
    window_seconds = float(window_durations[0])
    feature_columns = [column for column in frame.columns if column not in NON_PREDICTOR_COLUMNS]
    features = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    labels = frame[TARGET_COLUMN].astype(int).to_numpy()
    subjects = frame["subject_id"].to_numpy()
    if len(np.unique(subjects)) < 2:
        parser.error("At least two subjects are required for subject-wise evaluation")

    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for model_name, model in make_models().items():
        print(f"Evaluating {model_name}", flush=True)
        reports[model_name] = evaluate_model(
            model, features, subjects, labels, args.output, model_name,
        )

    selected_model = make_models()[args.model].fit(features, labels)
    artifact = {
        "pipeline": selected_model,
        "feature_columns": feature_columns,
        "class_names": CLASS_NAMES,
        "target_column": TARGET_COLUMN,
        "validation": "LeaveOneGroupOut (subject held out)",
        "window_seconds": window_seconds,
        "window_rule": f"one {window_seconds:g}-second window; >=80% pure label",
    }
    joblib.dump(artifact, args.output / "wearTwin_model.joblib")
    (args.output / "evaluation.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    with (args.output / "feature_schema.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_columns))
    print(json.dumps(reports, indent=2))
    print(f"Saved selected model ({args.model}) to {args.output / 'wearTwin_model.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
