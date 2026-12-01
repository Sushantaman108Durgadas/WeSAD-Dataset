"""Nested leave-one-subject-out evaluation and reproducible result reporting."""

from __future__ import annotations

import argparse
import json
import logging
import platform
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold

from src.data_loading import LABEL_NAMES, WESAD_SUBJECTS
from src.models import is_tunable, make_model, parameter_grid
from src.normalization import SubjectBaselineNormalizer

METADATA_COLUMNS = {
    "subject_id", "window_start", "window_end", "label", "label_purity",
}
TASKS = ("four_class", "stress_binary", "three_class")
VARIANTS = (
    "fused", "no_rolling", "no_acc", "no_eda", "chest_only",
    "wrist_only", "hardware_feasible", "no_temp",
)


def _task_labels(labels: np.ndarray, task: str) -> tuple[np.ndarray, list[int], dict[int, str]]:
    source = np.asarray(labels, dtype=int)
    if task == "four_class":
        return source, [1, 2, 3, 4], {key: value for key, value in LABEL_NAMES.items()}
    if task == "stress_binary":
        return (source == 2).astype(int), [0, 1], {0: "non_stress", 1: "stress"}
    if task == "three_class":
        mapped = np.select(
            [source == 2, source == 4], [1, 2], default=0
        ).astype(int)
        return mapped, [0, 1, 2], {0: "baseline_or_amusement", 1: "stress", 2: "meditation"}
    raise ValueError(f"Unknown evaluation task: {task}")


def feature_columns_for_variant(frame: pd.DataFrame, variant: str) -> list[str]:
    candidates = [
        column for column in frame.columns
        if column not in METADATA_COLUMNS
        and not any(token in column.lower() for token in ("timestamp", "label", "subject_id", "window_"))
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if variant in {"fused", "no_rolling"}:
        selected = candidates
    elif variant == "no_acc":
        selected = [column for column in candidates if "_acc_" not in column]
    elif variant == "no_eda":
        selected = [column for column in candidates if "_eda_" not in column]
    elif variant == "chest_only":
        selected = [column for column in candidates if column.startswith("chest_")]
    elif variant == "wrist_only":
        selected = [column for column in candidates if column.startswith("wrist_")]
    elif variant == "hardware_feasible":
        allowed = ("chest_ecg_", "chest_resp_", "wrist_ppg_", "_acc_", "_temp_")
        selected = [
            column for column in candidates
            if column.startswith(("chest_ecg_", "chest_resp_", "wrist_ppg_"))
            or any(token in column for token in allowed[3:])
        ]
    elif variant == "no_temp":
        selected = [column for column in candidates if "_temp_" not in column]
    else:
        raise ValueError(f"Unknown feature variant: {variant}")
    if variant == "no_rolling":
        selected = [column for column in selected if not column.startswith("rolling_")]
    if not selected:
        raise ValueError(f"Feature variant {variant} contains no predictor columns")
    return selected


def _normalize_fold(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    train_subjects: np.ndarray,
    test_subjects: np.ndarray,
    baseline_labels: np.ndarray,
    train_starts: np.ndarray,
    method: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if method == "none":
        return train_x, test_x
    if method != "subject_baseline":
        raise ValueError(f"Unknown normalization method: {method}")
    normalizer = SubjectBaselineNormalizer().fit(
        train_x, train_subjects, baseline_labels, train_starts
    )
    return (
        normalizer.transform(train_x, train_subjects),
        normalizer.transform(test_x, test_subjects),
    )


def _inner_score(
    model_name: str,
    params: dict[str, object],
    x: pd.DataFrame,
    y: np.ndarray,
    subjects: np.ndarray,
    starts: np.ndarray,
    baseline_labels: np.ndarray,
    seed: int,
    normalization: str,
) -> float:
    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < 2:
        return float("nan")
    splitter = GroupKFold(n_splits=min(3, len(unique_subjects)))
    scores = []
    for train_index, validation_index in splitter.split(x, y, subjects):
        inner_train_subjects = subjects[train_index]
        inner_validation_subjects = subjects[validation_index]
        _assert_no_subject_overlap(inner_train_subjects, inner_validation_subjects)
        inner_train_x, inner_validation_x = _normalize_fold(
            x.iloc[train_index], x.iloc[validation_index],
            inner_train_subjects, inner_validation_subjects,
            baseline_labels[train_index],
            starts[train_index],
            normalization,
        )
        estimator = make_model(model_name, seed).set_params(**params)
        estimator.fit(inner_train_x, y[train_index])
        predicted = estimator.predict(inner_validation_x)
        scores.append(f1_score(y[validation_index], predicted, average="macro", zero_division=0))
    return float(np.mean(scores))


def _assert_no_subject_overlap(train_subjects: np.ndarray, test_subjects: np.ndarray) -> None:
    overlap = set(np.asarray(train_subjects).tolist()) & set(np.asarray(test_subjects).tolist())
    if overlap:
        raise AssertionError(f"Subject leakage between train and test: {sorted(overlap)}")


def nested_loso(
    frame: pd.DataFrame,
    feature_columns: list[str],
    task: str,
    model_name: str,
    seed: int = 42,
    normalization: str = "none",
    tune_hyperparameters: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    baseline_labels = frame["label"].to_numpy(dtype=int)
    labels, classes, _ = _task_labels(baseline_labels, task)
    subjects = frame["subject_id"].astype(str).to_numpy()
    starts = frame["window_start"].to_numpy(dtype=float)
    features = frame[feature_columns].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    predictions = np.full(len(frame), -1, dtype=int)
    rows: list[dict[str, Any]] = []
    grid = (
        parameter_grid(model_name)
        if tune_hyperparameters and is_tunable(model_name)
        else [{}]
    )
    for fold, held_out in enumerate(np.unique(subjects), start=1):
        logging.info("Outer LOSO fold %d: held-out subject %s", fold, held_out)
        test_index = np.flatnonzero(subjects == held_out)
        train_index = np.flatnonzero(subjects != held_out)
        _assert_no_subject_overlap(subjects[train_index], subjects[test_index])
        train_subjects = subjects[train_index]
        best_params: dict[str, object] = {}
        if (
            tune_hyperparameters
            and is_tunable(model_name)
            and len(np.unique(train_subjects)) >= 2
        ):
            scores = [
                _inner_score(
                    model_name, params, features.iloc[train_index], labels[train_index],
                    train_subjects, starts[train_index], baseline_labels[train_index],
                    seed, normalization,
                )
                for params in grid
            ]
            best_params = grid[int(np.nanargmax(scores))]
        train_x, test_x = _normalize_fold(
            features.iloc[train_index], features.iloc[test_index],
            train_subjects, subjects[test_index], baseline_labels[train_index],
            starts[train_index], normalization,
        )
        estimator = make_model(model_name, seed).set_params(**best_params)
        estimator.fit(train_x, labels[train_index])
        predicted = estimator.predict(test_x).astype(int)
        predictions[test_index] = predicted
        fold_y = labels[test_index]
        recalls = recall_score(fold_y, predicted, labels=classes, average=None, zero_division=0)
        row: dict[str, Any] = {
            "fold": fold,
            "held_out_subject": held_out,
            "windows": len(test_index),
            "macro_f1": float(f1_score(fold_y, predicted, labels=classes, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(fold_y, predicted)),
            "best_params": json.dumps(best_params, sort_keys=True),
        }
        names = _task_labels(frame["label"].to_numpy(), task)[2]
        for class_id, recall in zip(classes, recalls):
            row[f"recall_{names[class_id]}"] = float(recall)
        rows.append(row)
    if np.any(predictions < 0):
        raise AssertionError("Every sample must receive exactly one held-out prediction")
    return pd.DataFrame(rows), predictions, classes


def _mean_ci(values: pd.Series) -> tuple[float, float, float]:
    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(clean.mean())
    if len(clean) == 1:
        return mean, mean, mean
    half_width = float(t.ppf(0.975, len(clean) - 1) * clean.std(ddof=1) / np.sqrt(len(clean)))
    return mean, mean - half_width, mean + half_width


def _plot_confusion(
    matrix: np.ndarray, class_names: list[str], title: str, output: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Observed")
    axis.set_title(title)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def _run_shuffle_sanity(
    frame: pd.DataFrame,
    columns: list[str],
    seed: int,
    output: Path,
    permutations: int,
) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    original_labels = frame["label"].to_numpy()
    results = []
    for number in range(permutations):
        shuffled = frame.copy()
        shuffled["label"] = generator.permutation(original_labels)
        rows, _, _ = nested_loso(
            shuffled, columns, "four_class", "logistic", seed + number, "none"
        )
        results.append({
            "permutation": number + 1,
            "macro_f1_mean": float(rows["macro_f1"].mean()),
            "balanced_accuracy_mean": float(rows["balanced_accuracy"].mean()),
            "chance_macro_f1_reference": 0.25,
        })
    result = pd.DataFrame(results)
    result.to_csv(output / "shuffled_label_sanity.csv", index=False)
    return result


def evaluate_table(
    frame: pd.DataFrame, config: dict[str, Any], output: str | Path
) -> pd.DataFrame:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 42))
    evaluation = config.get("evaluation", {})
    models = evaluation.get("models", ["logistic", "hist_gradient_boosting"])
    tasks = evaluation.get("tasks", list(TASKS))
    variants = evaluation.get("feature_variants", list(VARIANTS))
    normalization = config.get("normalization", "none")
    tune_hyperparameters = bool(evaluation.get("tune_hyperparameters", True))
    frame = frame[frame["label"].isin(LABEL_NAMES)].reset_index(drop=True)
    if frame["subject_id"].isna().any():
        raise ValueError("subject_id must be present for every window")
    if frame["subject_id"].nunique() < 3:
        raise ValueError("Nested grouped evaluation requires at least three subjects")

    summary_rows = []
    recall_rows = []
    for variant, task, model_name in product(variants, tasks, models):
        columns = feature_columns_for_variant(frame, variant)
        logging.info("Evaluating %s / %s / %s", variant, task, model_name)
        folds, predictions, _ = nested_loso(
            frame, columns, task, model_name, seed, normalization,
            tune_hyperparameters,
        )
        stem = f"{variant}__{task}__{model_name}"
        folds.insert(0, "feature_variant", variant)
        folds.insert(1, "task", task)
        folds.insert(2, "model", model_name)
        folds.to_csv(destination / f"{stem}_subject_metrics.csv", index=False)
        class_ids, names = _task_labels(frame["label"].to_numpy(), task)[1:]
        name_by_id = names
        matrix = confusion_matrix(
            _task_labels(frame["label"].to_numpy(), task)[0], predictions, labels=class_ids
        )
        matrix_frame = pd.DataFrame(
            matrix, index=[f"true_{name_by_id[item]}" for item in class_ids],
            columns=[f"pred_{name_by_id[item]}" for item in class_ids],
        )
        matrix_frame.to_csv(destination / f"{stem}_confusion_matrix.csv")
        _plot_confusion(
            matrix, [name_by_id[item] for item in class_ids],
            f"{variant} / {task} / {model_name}",
            destination / f"{stem}_confusion_matrix.png",
        )
        for metric in ("macro_f1", "balanced_accuracy"):
            mean, low, high = _mean_ci(folds[metric])
            summary_rows.append({
                "feature_variant": variant,
                "task": task,
                "model": model_name,
                "metric": metric,
                "mean": mean,
                "ci95_low": low,
                "ci95_high": high,
                "subjects": len(folds),
                "windows": len(frame),
                "features": len(columns),
            })
        recall_columns = [column for column in folds if column.startswith("recall_")]
        for _, fold in folds.iterrows():
            for column in recall_columns:
                recall_rows.append({
                    "feature_variant": variant,
                    "task": task,
                    "model": model_name,
                    "subject_id": fold["held_out_subject"],
                    "class": column.removeprefix("recall_"),
                    "recall": fold[column],
                })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(destination / "summary_metrics.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(destination / "per_subject_class_recall.csv", index=False)

    sanity_config = int(evaluation.get("sanity_permutations", 0))
    if sanity_config:
        default_columns = feature_columns_for_variant(frame, "fused")
        _run_shuffle_sanity(frame, default_columns, seed, destination, sanity_config)

    metadata = {
        "seed": seed,
        "normalization": normalization,
        "feature_config": config.get("features", {}),
        "evaluation_config": evaluation,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "subjects": sorted(frame["subject_id"].astype(str).unique().tolist()),
        "limitations": [
            "Lab WESAD stress/arousal classification only.",
            "Not validated for soldier fatigue, thermal strain, or readiness.",
            "No EDA is used by the hardware-feasible feature subset.",
        ],
    }
    (destination / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    _write_report(destination, summary, metadata)

    final_variant = evaluation.get("final_feature_variant", "fused")
    final_model = evaluation.get("final_model", "logistic")
    final_task = evaluation.get("final_task", "four_class")
    final_columns = feature_columns_for_variant(frame, final_variant)
    final_labels = _task_labels(frame["label"].to_numpy(), final_task)[0]
    full_x = frame[final_columns].replace([np.inf, -np.inf], np.nan)
    final_subjects = frame["subject_id"].astype(str).to_numpy()
    final_starts = frame["window_start"].to_numpy(dtype=float)
    final_params: dict[str, object] = {}
    if (
        tune_hyperparameters
        and is_tunable(final_model)
        and len(np.unique(final_subjects)) >= 2
    ):
        final_scores = [
            _inner_score(
                final_model, params, full_x, final_labels, final_subjects, final_starts,
                frame["label"].to_numpy(dtype=int), seed, normalization,
            )
            for params in parameter_grid(final_model)
        ]
        final_params = parameter_grid(final_model)[int(np.nanargmax(final_scores))]
    normalizer = None
    if normalization == "subject_baseline":
        normalizer = SubjectBaselineNormalizer().fit(
            full_x, final_subjects, frame["label"].to_numpy(dtype=int), final_starts
        )
        full_x = normalizer.transform(full_x, final_subjects)
    final_estimator = make_model(final_model, seed).set_params(**final_params).fit(
        full_x, final_labels
    )
    joblib.dump(
        {
            "pipeline": final_estimator,
            "normalizer": normalizer,
            "feature_columns": final_columns,
            "task": final_task,
            "class_names": _task_labels(frame["label"].to_numpy(), final_task)[2],
            "seed": seed,
            "feature_config": config.get("features", {}),
            "normalization": normalization,
            "window_seconds": config.get("features", {}).get("window_seconds", 60),
            "training_subjects": sorted(frame["subject_id"].astype(str).unique().tolist()),
            "validation": "nested leave-one-subject-out; see report.md",
        },
        destination / "final_model.joblib",
    )
    return summary


def train_single_subject(
    frame: pd.DataFrame, config: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Fit the configured final pipeline on one subject without claiming evaluation."""
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if not {"subject_id", "window_start", "label"}.issubset(frame.columns):
        raise ValueError("Training table must include subject_id, window_start, and label")
    frame = frame[frame["label"].isin(LABEL_NAMES)].reset_index(drop=True)
    subjects = frame["subject_id"].astype(str).unique()
    if len(subjects) != 1:
        raise ValueError(
            f"--train-only requires exactly one subject; found {len(subjects)}"
        )

    evaluation = config.get("evaluation", {})
    variant = evaluation.get("final_feature_variant", "fused")
    task = evaluation.get("final_task", "four_class")
    model_name = evaluation.get("final_model", "logistic")
    columns = feature_columns_for_variant(frame, variant)
    original_labels = frame["label"].to_numpy(dtype=int)
    labels, classes, class_names = _task_labels(original_labels, task)
    counts = pd.Series(labels).value_counts().reindex(classes, fill_value=0)
    if (counts == 0).any():
        missing = [class_names[item] for item in classes if counts[item] == 0]
        raise ValueError(f"Single-subject training data is missing target classes: {missing}")

    features = frame[columns].replace([np.inf, -np.inf], np.nan)
    normalizer = None
    normalization = config.get("normalization", "none")
    if normalization == "subject_baseline":
        normalizer = SubjectBaselineNormalizer().fit(
            features,
            frame["subject_id"].astype(str).to_numpy(),
            original_labels,
            frame["window_start"].to_numpy(dtype=float),
        )
        features = normalizer.transform(
            features, frame["subject_id"].astype(str).to_numpy()
        )
    elif normalization != "none":
        raise ValueError(f"Unknown normalization method: {normalization}")

    seed = int(config.get("seed", 42))
    pipeline = make_model(model_name, seed).fit(features, labels)
    joblib.dump(
        {
            "pipeline": pipeline,
            "normalizer": normalizer,
            "feature_columns": columns,
            "task": task,
            "class_names": class_names,
            "seed": seed,
            "feature_config": config.get("features", {}),
            "normalization": normalization,
            "window_seconds": config.get("features", {}).get("window_seconds", 60),
            "training_subjects": [str(subjects[0])],
            "validation": "none; trained on all windows from one subject",
        },
        destination / "final_model.joblib",
    )
    class_counts = pd.DataFrame({
        "class_id": classes,
        "class_name": [class_names[item] for item in classes],
        "windows": [int(counts[item]) for item in classes],
    })
    class_counts.to_csv(destination / "training_class_counts.csv", index=False)
    metadata = {
        "training_subject": str(subjects[0]),
        "windows": int(len(frame)),
        "features": len(columns),
        "model": model_name,
        "task": task,
        "seed": seed,
        "normalization": normalization,
        "evaluation": "not performed; a single subject cannot provide subject-independent validation",
        "limitations": [
            "Laboratory WESAD stress/arousal classification only.",
            "Not validated for fatigue, thermal strain, or readiness.",
            "Training fit metrics are not reported as generalization performance.",
        ],
    }
    (destination / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (destination / "training_report.md").write_text(
        "# Single-subject WESAD model\n\n"
        f"- Subject: `{metadata['training_subject']}`\n"
        f"- Windows: {metadata['windows']}\n"
        f"- Model: `{model_name}`; target: `{task}`\n"
        "- This artifact was fit on all selected subject windows. No held-out evaluation was performed.\n"
        "- It is not evidence of performance on new subjects and is not validated for fatigue, thermal strain, or readiness.\n",
        encoding="utf-8",
    )
    logging.info(
        "Saved single-subject model for %s (%d windows) to %s",
        subjects[0], len(frame), destination / "final_model.joblib",
    )
    return metadata


def evaluate_external_model(
    frame: pd.DataFrame,
    model_path: str | Path,
    test_subject: str,
    output: str | Path,
) -> dict[str, Any]:
    """Evaluate a saved model on one subject excluded from its training subjects."""
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if not {"subject_id", "label"}.issubset(frame.columns):
        raise ValueError("Test table must include subject_id and label")

    artifact = joblib.load(model_path)
    training_subjects = set(map(str, artifact.get("training_subjects", [])))
    if not training_subjects:
        raise ValueError("Model artifact does not record its training subjects")
    if str(test_subject) in training_subjects:
        raise ValueError(
            f"Test subject {test_subject} is included in model training subjects"
        )

    test = frame[frame["subject_id"].astype(str) == str(test_subject)].copy()
    test = test[test["label"].isin(LABEL_NAMES)].reset_index(drop=True)
    if test.empty:
        raise ValueError(f"No labeled test windows found for subject {test_subject}")

    feature_columns = artifact["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in test.columns]
    if missing_columns:
        raise ValueError(
            "Test table is missing model features: " + ", ".join(missing_columns)
        )
    features = test[feature_columns].replace([np.inf, -np.inf], np.nan)
    subjects = test["subject_id"].astype(str).to_numpy()
    normalizer = artifact.get("normalizer")
    if normalizer is not None:
        features = normalizer.transform(features, subjects)

    task = artifact["task"]
    raw_labels = test["label"].to_numpy(dtype=int)
    target, classes, class_names = _task_labels(raw_labels, task)
    predicted = artifact["pipeline"].predict(features).astype(int)
    recalls = recall_score(
        target, predicted, labels=classes, average=None, zero_division=0
    )
    metrics = {
        "training_subjects": sorted(training_subjects),
        "test_subject": str(test_subject),
        "task": task,
        "windows": int(len(test)),
        "features": len(feature_columns),
        "macro_f1": float(
            f1_score(target, predicted, labels=classes, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "per_class_recall": {
            class_names[class_id]: float(recall)
            for class_id, recall in zip(classes, recalls)
        },
        "limitations": [
            "External test is on one WESAD subject only.",
            "Lab stress/arousal classification only; not validated for fatigue, thermal strain, or readiness.",
        ],
    }

    predictions = pd.DataFrame({
        "subject_id": subjects,
        "window_start": test["window_start"] if "window_start" in test else np.nan,
        "true_label": raw_labels,
        "true_target": target,
        "predicted_target": predicted,
        "true_class": [class_names[value] for value in target],
        "predicted_class": [class_names.get(value, str(value)) for value in predicted],
    })
    predictions.to_csv(destination / "external_test_predictions.csv", index=False)
    matrix = confusion_matrix(target, predicted, labels=classes)
    pd.DataFrame(
        matrix,
        index=[f"true_{class_names[value]}" for value in classes],
        columns=[f"pred_{class_names[value]}" for value in classes],
    ).to_csv(destination / "external_test_confusion_matrix.csv")
    (destination / "external_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    logging.info(
        "External test: model trained on %s; tested on %s (%d windows)",
        sorted(training_subjects), test_subject, len(test),
    )
    return metrics


def _write_report(output: Path, summary: pd.DataFrame, metadata: dict[str, Any]) -> None:
    if metadata["evaluation_config"].get("tune_hyperparameters", True):
        evaluation_description = (
            "- Evaluation: nested grouped inner CV tunes hyperparameters; "
            "outer leave-one-subject-out folds estimate performance."
        )
    else:
        evaluation_description = (
            "- Evaluation: outer leave-one-subject-out; model hyperparameters "
            "were fixed in advance with no inner tuning."
        )
    lines = [
        "# WESAD lab stress/arousal evaluation",
        "",
        "This report concerns **lab stress/arousal detection on WESAD participants only**. ",
        "It is **not validated for soldier fatigue, thermal strain, or readiness**.",
        "",
        f"- Seed: `{metadata['seed']}`",
        f"- Subjects: {len(metadata['subjects'])} ({', '.join(metadata['subjects'])})",
        f"- Normalization: `{metadata['normalization']}`",
        f"- Python / NumPy / pandas / SciPy / scikit-learn: `{metadata['python']}` / "
        f"`{metadata['numpy']}` / `{metadata['pandas']}` / `{metadata['scipy']}` / "
        f"`{metadata['scikit_learn']}`",
        evaluation_description,
        "- Subject IDs, timestamps, label purity, labels, and label-derived data are excluded from predictors.",
        "- Confidence intervals are t-based 95% intervals over the outer per-subject scores.",
        "",
        "## Feature and evaluation configuration",
        "",
        "```json",
        json.dumps(
            {"features": metadata["feature_config"], "evaluation": metadata["evaluation_config"]},
            indent=2,
            default=str,
        ),
        "```",
        "",
        "## Results",
        "",
        "| Feature set | Task | Model | Metric | Mean | 95% CI | Subjects |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['feature_variant']} | {row['task']} | {row['model']} | {row['metric']} | "
            f"{row['mean']:.3f} | [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] | "
            f"{int(row['subjects'])} |"
        )
    lines.extend([
        "",
        "Per-subject scores, per-class recall, confusion-matrix CSVs/plots, and run metadata are stored beside this report.",
        "",
        "## Limitations",
        "",
        "- WESAD is a small laboratory dataset, not an operational or soldier field validation cohort.",
        "- These outputs must not be interpreted as fatigue, heat-strain, thermal-risk, or readiness estimates.",
        "- Respiration and PTT depend on synchronized chest/wrist acquisition timing; PTT is disabled by default.",
        "- The optional subject-baseline normalizer uses only baseline windows in the current training fold; unseen test subjects are not label-calibrated.",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results\\features.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs\\default.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Fit a model on one subject without producing evaluation metrics.",
    )
    parser.add_argument(
        "--test-model",
        type=Path,
        help="Evaluate a saved model artifact on one subject not used for training.",
    )
    parser.add_argument(
        "--test-subject",
        help="Subject ID to select from the input table when using --test-model.",
    )
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output / "run.log", encoding="utf-8"),
        ],
    )
    logging.info("Evaluating feature table %s with config %s", args.input, args.config)
    frame = pd.read_csv(args.input)
    if args.test_model:
        if args.train_only:
            parser.error("--test-model cannot be combined with --train-only")
        if not args.test_subject:
            parser.error("--test-subject is required with --test-model")
        evaluate_external_model(
            frame, args.test_model, args.test_subject, args.output
        )
        return 0
    if args.test_subject:
        parser.error("--test-subject requires --test-model")
    if args.train_only:
        train_single_subject(frame, config, args.output)
        return 0
    observed = set(frame.get("subject_id", pd.Series(dtype=str)).astype(str).unique())
    expected = set(WESAD_SUBJECTS)
    if observed != expected:
        raise ValueError(
            "A full WESAD evaluation requires exactly the 15 specified subjects; "
            f"missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)}"
        )
    evaluate_table(frame, config, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
