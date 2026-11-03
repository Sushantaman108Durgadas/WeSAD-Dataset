import numpy as np
import pandas as pd

from feature_engineering.feature_validation import validate_feature_frame
from feature_engineering.features import FEATURE_COLUMNS, build_features
from feature_engineering.preprocessing import load_and_preprocess


def _sensor_frame(seconds=720):
    times = np.arange(seconds, dtype=float)
    return pd.DataFrame(
        {
            "timestamp_s": times,
            "timestamp_unix": 1_500_000_000 + times,
            "ACC_X": np.zeros(seconds),
            "ACC_Y": np.zeros(seconds),
            "ACC_Z": np.full(seconds, 64.0),
            "BVP": np.sin(times / 10),
            "EDA": np.full(seconds, 0.5),
            "HR": 60 + times / 60,
            "TEMP": np.full(seconds, 32.0),
            "IBI_s": np.where(times % 10 == 0, 1.0, np.nan),
        }
    )


def test_feature_schema_and_timestamp_preservation():
    result, baseline = build_features(_sensor_frame(), session_id="S-test")
    assert validate_feature_frame(result) == 34
    assert tuple(column for column in result if column in FEATURE_COLUMNS) == FEATURE_COLUMNS
    assert result.loc[0, "timestamp_s"] == 59
    assert result.loc[0, "timestamp_unix"] == 1_500_000_059
    assert result.loc[0, "session_id"] == "S-test"
    assert "target" not in result
    assert len(result) == 12
    assert baseline["baseline_hr"] == np.median(60 + np.arange(600) / 60)


def test_ibi_zero_is_ignored_and_activity_uses_trailing_observed_samples():
    frame = _sensor_frame()
    frame.loc[10, "IBI_s"] = 0.0
    frame.loc[700:719, "ACC_Z"] = 80.0
    result, _ = build_features(frame, activity_threshold=6.4)
    assert result.loc[0, "ibi_mean"] == 1.0
    assert result.loc[0, "hr_from_ibi"] == 60.0
    assert np.isclose(result.loc[len(result) - 1, "active_min_10m"], 20 / 60)


def test_rolling_and_slope_use_current_and_prior_windows_only():
    result, _ = build_features(_sensor_frame())
    assert np.isclose(result.loc[0, "hr_mean_10m"], result.loc[0, "hr_mean"])
    assert np.isclose(
        result.loc[1, "hr_mean_3m"],
        result.loc[:1, "hr_mean"].mean(),
    )
    assert np.isclose(result.loc[1, "hr_slope_3m"], 1 / 60, atol=1e-10)


def test_preprocessing_sorts_deduplicates_and_does_not_fill_sensor_gaps(tmp_path):
    frame = _sensor_frame(4).iloc[[2, 0, 1, 1, 3]].copy()
    frame.loc[frame.index[0], "EDA"] = np.nan
    frame.loc[frame.index[1], "IBI_s"] = 0
    path = tmp_path / "combined.csv"
    frame.to_csv(path, index=False)
    processed, counts = load_and_preprocess(path)
    assert processed["timestamp_s"].is_monotonic_increasing
    assert processed["timestamp_s"].is_unique
    assert len(processed) == 4
    assert counts["input_rows"] == 5
    assert counts["duplicate_timestamp_rows"] == 2
    assert processed.loc[processed["timestamp_s"] == 2, "EDA"].isna().all()
    assert processed.loc[processed["timestamp_s"] == 0, "IBI_s"].isna().all()
