import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.data_loading import SubjectRecording, discover_subject_archives
from src.evaluate import (
    _assert_no_subject_overlap,
    evaluate_external_model,
    nested_loso,
    train_single_subject,
)
from src.features.ecg import detect_r_peaks, hrv_features
from src.normalization import SubjectBaselineNormalizer
from src.windowing import extract_recording, label_window


def test_synthetic_ecg_r_peak_detection_respects_250ms_refractory():
    sampling_rate = 250
    seconds = 12
    signal = np.zeros(sampling_rate * seconds)
    for beat in np.arange(0.7, seconds - 0.4, 1.0):
        center = int(beat * sampling_rate)
        positions = np.arange(len(signal)) - center
        signal += np.exp(-0.5 * (positions / (0.025 * sampling_rate)) ** 2)

    peaks = detect_r_peaks(signal, sampling_rate)

    assert 10 <= len(peaks) <= 12
    assert np.all(np.diff(peaks) >= int(0.25 * sampling_rate))
    assert np.allclose(np.diff(peaks) / sampling_rate, 1.0, atol=0.08)


def test_hrv_formulas_match_known_rr_values():
    result = hrv_features(np.array([1.0, 1.1, 0.9, 1.0]))

    assert result["hr_bpm"] == pytest.approx(60.0)
    assert result["sdnn_ms"] == pytest.approx(np.std([1.0, 1.1, 0.9, 1.0], ddof=1) * 1000)
    assert result["rmssd_ms"] == pytest.approx(np.sqrt(0.02) * 1000)
    assert result["pnn50_percent"] == pytest.approx(100.0)


def test_window_label_purity_counts_transient_samples_in_denominator():
    labels = np.ones(30 * 700, dtype=int)
    labels[24 * 700:] = 5

    assert label_window(labels, 0, 30, 0.8) == (1, 0.8)
    assert label_window(labels, 0, 30, 0.81) is None


def test_recording_retains_subject_and_never_uses_transition_windows():
    labels = np.repeat(np.array([1, 5, 2, 3]), 30 * 700)
    zeros = np.zeros(len(labels))
    recording = SubjectRecording(
        "S-test",
        chest={"ECG": zeros, "Resp": zeros, "EDA": zeros, "Temp": zeros, "ACC": np.zeros((len(labels), 3))},
        wrist={"BVP": np.zeros(len(labels) // 10), "ACC": np.zeros((len(labels) // 21, 3)),
               "EDA": np.zeros(len(labels) // 175), "TEMP": np.zeros(len(labels) // 175)},
        labels=labels,
    )

    windows = extract_recording(
        recording,
        {"device": "chest", "window_seconds": 30, "step_seconds": 30, "purity": 0.8,
         "use_eda": False, "use_acc": False, "use_temp": False, "use_temp_slope": False},
    )

    assert set(windows["subject_id"]) == {"S-test"}
    assert set(windows["label"]) == {1, 2, 3}


def test_subject_leakage_guard_rejects_overlapping_subjects():
    with pytest.raises(AssertionError, match="Subject leakage"):
        _assert_no_subject_overlap(np.array(["S2", "S3"]), np.array(["S3"]))


def test_subject_leakage_guard_allows_disjoint_splits():
    _assert_no_subject_overlap(np.array(["S2", "S3"]), np.array(["S4"]))


def test_nested_loso_emits_one_heldout_fold_per_subject():
    frame = pd.DataFrame({
        "subject_id": np.repeat(["S2", "S3", "S4"], 4),
        "window_start": np.tile([0.0, 30.0, 60.0, 90.0], 3),
        "label": np.tile([1, 2, 1, 2], 3),
        "feature": [0.0, 1.0, 0.1, 1.1, 2.0, 3.0, 2.1, 3.1, 4.0, 5.0, 4.1, 5.1],
    })

    folds, predictions, classes = nested_loso(
        frame, ["feature"], "stress_binary", "majority", seed=7
    )

    assert set(folds["held_out_subject"]) == {"S2", "S3", "S4"}
    assert len(predictions) == len(frame)
    assert set(classes) == {0, 1}


def test_loso_can_use_fixed_model_parameters_without_inner_search(monkeypatch):
    frame = pd.DataFrame({
        "subject_id": np.repeat(["S2", "S3", "S4"], 4),
        "window_start": np.tile([0.0, 30.0, 60.0, 90.0], 3),
        "label": np.tile([1, 2, 1, 2], 3),
        "feature": [0.0, 1.0, 0.1, 1.1, 2.0, 3.0, 2.1, 3.1, 4.0, 5.0, 4.1, 5.1],
    })

    def unexpected_grid(_model_name):
        raise AssertionError("Fixed-parameter LOSO must not tune a parameter grid")

    monkeypatch.setattr("src.evaluate.parameter_grid", unexpected_grid)
    folds, predictions, _ = nested_loso(
        frame,
        ["feature"],
        "stress_binary",
        "random_forest",
        seed=7,
        tune_hyperparameters=False,
    )

    assert len(folds) == 3
    assert len(predictions) == len(frame)


def test_baseline_normalizer_uses_only_initial_baseline_and_leaves_unseen_raw():
    features = pd.DataFrame({"signal": [1.0, 3.0, 7.0, 9.0]})
    subjects = np.array(["S2"] * 4)
    normalizer = SubjectBaselineNormalizer().fit(
        features, subjects, np.array([1, 1, 2, 1]), np.array([0.0, 30.0, 60.0, 90.0])
    )

    transformed = normalizer.transform(
        pd.DataFrame({"signal": [2.0, 10.0]}), np.array(["S2", "S3"])
    )

    assert transformed.loc[0, "signal"] == pytest.approx(0.0)
    assert transformed.loc[1, "signal"] == pytest.approx(10.0)


def test_subject_subset_discovery_does_not_require_other_archives(tmp_path):
    subject_dir = tmp_path / "S9"
    subject_dir.mkdir()
    archive = subject_dir / "S9.pkl"
    archive.touch()

    assert discover_subject_archives(tmp_path, ["S9"]) == [archive]


def test_single_subject_training_saves_model_without_validation_claim(tmp_path):
    frame = pd.DataFrame({
        "subject_id": ["S9"] * 8,
        "window_start": np.arange(8) * 30.0,
        "label": [1, 2] * 4,
        "wrist_ppg_pulse_rate_bpm": [60, 90, 62, 88, 59, 91, 61, 89],
    })
    config = {
        "seed": 42,
        "normalization": "none",
        "features": {"window_seconds": 60},
        "evaluation": {
            "final_feature_variant": "fused",
            "final_task": "stress_binary",
            "final_model": "logistic",
        },
    }

    metadata = train_single_subject(frame, config, tmp_path)

    assert metadata["training_subject"] == "S9"
    assert metadata["evaluation"].startswith("not performed")
    assert (tmp_path / "final_model.joblib").is_file()
    assert (tmp_path / "training_class_counts.csv").is_file()


def test_external_model_evaluation_scores_only_a_disjoint_subject(tmp_path):
    pipeline = DummyClassifier(strategy="most_frequent").fit(
        pd.DataFrame({"feature": [0.0, 1.0]}), np.array([1, 2])
    )
    model_path = tmp_path / "model.joblib"
    joblib.dump({
        "pipeline": pipeline,
        "normalizer": None,
        "feature_columns": ["feature"],
        "task": "four_class",
        "training_subjects": ["S9"],
    }, model_path)
    frame = pd.DataFrame({
        "subject_id": ["S2"] * 4,
        "window_start": [0.0, 30.0, 60.0, 90.0],
        "label": [1, 2, 1, 2],
        "feature": [0.0, 1.0, 0.1, 0.9],
    })

    metrics = evaluate_external_model(frame, model_path, "S2", tmp_path / "test")

    assert metrics["training_subjects"] == ["S9"]
    assert metrics["test_subject"] == "S2"
    assert metrics["windows"] == 4
    assert (tmp_path / "test" / "external_test_predictions.csv").is_file()


def test_external_model_evaluation_rejects_training_subject_as_test(tmp_path):
    pipeline = DummyClassifier(strategy="most_frequent").fit(
        pd.DataFrame({"feature": [0.0, 1.0]}), np.array([1, 2])
    )
    model_path = tmp_path / "model.joblib"
    joblib.dump({
        "pipeline": pipeline,
        "normalizer": None,
        "feature_columns": ["feature"],
        "task": "four_class",
        "training_subjects": ["S9"],
    }, model_path)
    frame = pd.DataFrame({
        "subject_id": ["S9"],
        "label": [1],
        "feature": [0.0],
    })

    with pytest.raises(ValueError, match="included in model training subjects"):
        evaluate_external_model(frame, model_path, "S9", tmp_path / "test")
