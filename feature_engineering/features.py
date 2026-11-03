"""Create exactly 34 timestamp-aware features from E4 sensor data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from feature_engineering.preprocessing import SENSOR_COLUMNS

FEATURE_COLUMNS = (
    "acc_x_mean",
    "acc_y_mean",
    "acc_z_mean",
    "acc_mag_mean",
    "acc_mag_std",
    "bvp_mean",
    "bvp_std",
    "eda_mean",
    "eda_std",
    "hr_mean",
    "hr_std",
    "temp_mean",
    "temp_std",
    "ibi_mean",
    "ibi_std",
    "hr_from_ibi",
    "hr_dev",
    "ibi_dev",
    "eda_dev",
    "temp_dev",
    "acc_mag_dev",
    "hr_mean_3m",
    "hr_mean_10m",
    "ibi_mean_3m",
    "ibi_mean_10m",
    "eda_mean_3m",
    "eda_mean_10m",
    "temp_mean_3m",
    "temp_mean_10m",
    "hr_slope_3m",
    "ibi_slope_3m",
    "eda_slope_3m",
    "temp_slope_3m",
    "active_min_10m",
)

BASELINE_SOURCES = {
    "hr_dev": ("hr_mean", "HR"),
    "ibi_dev": ("ibi_mean", "IBI_s"),
    "eda_dev": ("eda_mean", "EDA"),
    "temp_dev": ("temp_mean", "TEMP"),
    "acc_mag_dev": ("acc_mag_mean", "ACC_MAG"),
}
ROLLING_SOURCES = ("hr_mean", "ibi_mean", "eda_mean", "temp_mean")
SLOPE_SOURCES = {
    "hr_slope_3m": "hr_mean",
    "ibi_slope_3m": "ibi_mean",
    "eda_slope_3m": "eda_mean",
    "temp_slope_3m": "temp_mean",
}


def _mean(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else np.nan


def _std(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else np.nan


def _median(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else np.nan


def _slope(times: np.ndarray, values: np.ndarray) -> float:
    valid = np.isfinite(times) & np.isfinite(values)
    if valid.sum() < 2:
        return np.nan
    x = times[valid]
    y = values[valid]
    x_centered = x - x.mean()
    denominator = np.dot(x_centered, x_centered)
    if denominator <= 0:
        return np.nan
    return float(np.dot(x_centered, y - y.mean()) / denominator)


def _add_activity_durations(
    frame: pd.DataFrame, activity_threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    times = frame["timestamp_s"].to_numpy(dtype=float)
    axes = frame[["ACC_X", "ACC_Y", "ACC_Z"]].to_numpy(dtype=float)
    complete = np.isfinite(axes).all(axis=1)
    magnitude = np.full(len(frame), np.nan)
    magnitude[complete] = np.sqrt(np.square(axes[complete]).sum(axis=1))
    active = np.isfinite(magnitude) & (np.abs(magnitude - 64.0) > activity_threshold)

    gaps = np.diff(times)
    positive_gaps = gaps[np.isfinite(gaps) & (gaps > 0)]
    if not len(positive_gaps):
        return magnitude, np.zeros(len(frame), dtype=float)
    nominal_gap = float(np.median(positive_gaps))
    sample_durations = np.full(len(frame), nominal_gap, dtype=float)
    if len(frame) > 1:
        sample_durations[:-1] = np.minimum(gaps, 1.5 * nominal_gap)
    sample_durations = np.maximum(sample_durations, 0)
    sample_durations[~active] = 0.0
    return magnitude, sample_durations


def _active_minutes(
    window_end: float,
    times: np.ndarray,
    durations: np.ndarray,
) -> float:
    left = window_end - 600.0
    overlap = np.maximum(
        0.0,
        np.minimum(times + durations, window_end) - np.maximum(times, left),
    )
    return float(overlap.sum() / 60.0)


def _window_label(
    labels: pd.DataFrame | None,
    window_start: float,
    window_end: float,
    purity: float,
) -> object:
    if labels is None:
        return None
    selected = labels.loc[
        (labels["timestamp_s"] >= window_start)
        & (labels["timestamp_s"] < window_end),
        "target",
    ].dropna()
    if selected.empty:
        return np.nan
    counts = selected.value_counts(dropna=True)
    label = counts.index[0]
    return label if counts.iloc[0] / len(selected) >= purity else np.nan


def build_features(
    frame: pd.DataFrame,
    window_seconds: float = 60.0,
    baseline_seconds: float = 600.0,
    activity_threshold: float = 6.4,
    session_id: str | None = None,
    labels: pd.DataFrame | None = None,
    label_purity: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Build window features, baseline deviations, trailing metrics, and optional labels."""
    if window_seconds <= 0 or baseline_seconds <= 0 or activity_threshold < 0:
        raise ValueError("Window/baseline durations must be positive and threshold nonnegative")
    if not 0 < label_purity <= 1:
        raise ValueError("label_purity must be in (0, 1]")
    missing = set(SENSOR_COLUMNS + ("timestamp_s", "timestamp_unix")).difference(frame.columns)
    if missing:
        raise ValueError(f"Preprocessed sensor data is missing: {', '.join(sorted(missing))}")

    times = frame["timestamp_s"].to_numpy(dtype=float)
    origin = float(times[0])
    baseline = frame.loc[times < origin + baseline_seconds]
    acc_mag, active_durations = _add_activity_durations(frame, activity_threshold)
    baseline_acc_mag = acc_mag[times < origin + baseline_seconds]
    baseline_values = {
        "HR": _median(baseline["HR"].to_numpy(dtype=float)),
        "IBI_s": _median(baseline["IBI_s"].to_numpy(dtype=float)),
        "EDA": _median(baseline["EDA"].to_numpy(dtype=float)),
        "TEMP": _median(baseline["TEMP"].to_numpy(dtype=float)),
        "ACC_MAG": _median(baseline_acc_mag),
    }

    bin_ids = np.floor((times - origin) / window_seconds).astype(np.int64)
    rows: list[dict[str, object]] = []
    for bin_id, indices in pd.Series(np.arange(len(frame))).groupby(bin_ids, sort=True):
        positions = indices.to_numpy(dtype=int)
        window = frame.iloc[positions]
        start = origin + int(bin_id) * window_seconds
        end = start + window_seconds
        values = window.loc[:, SENSOR_COLUMNS].to_numpy(dtype=float)
        axes = values[:, :3]
        valid_axes = np.isfinite(axes).all(axis=1)
        mag_values = np.sqrt(np.square(axes[valid_axes]).sum(axis=1))
        bvp = values[:, 3]
        eda = values[:, 4]
        hr = values[:, 5]
        temp = values[:, 6]
        ibi = values[:, 7]
        valid_ibi = np.isfinite(ibi) & (ibi > 0)
        ibi_values = ibi[valid_ibi]
        ibi_hr = 60.0 / ibi_values if len(ibi_values) else np.array([])

        row: dict[str, object] = {
            "timestamp_s": float(window["timestamp_s"].iloc[-1]),
            "timestamp_unix": float(window["timestamp_unix"].iloc[-1]),
            "window_end_s": end,
            "acc_x_mean": _mean(axes[:, 0]),
            "acc_y_mean": _mean(axes[:, 1]),
            "acc_z_mean": _mean(axes[:, 2]),
            "acc_mag_mean": _mean(mag_values),
            "acc_mag_std": _std(mag_values),
            "bvp_mean": _mean(bvp),
            "bvp_std": _std(bvp),
            "eda_mean": _mean(eda),
            "eda_std": _std(eda),
            "hr_mean": _mean(hr),
            "hr_std": _std(hr),
            "temp_mean": _mean(temp),
            "temp_std": _std(temp),
            "ibi_mean": _mean(ibi_values),
            "ibi_std": _std(ibi_values),
            "hr_from_ibi": _mean(ibi_hr),
            "active_min_10m": _active_minutes(end, times, active_durations),
        }
        for feature, (source, baseline_key) in BASELINE_SOURCES.items():
            row[feature] = float(row[source]) - baseline_values[baseline_key]
        row["session_id"] = session_id
        if labels is not None:
            row["target"] = _window_label(labels, start, end, label_purity)
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No analysis windows could be generated")

    result = result.sort_values("window_end_s", kind="stable").reset_index(drop=True)
    indexed = result.set_index(pd.to_timedelta(result["window_end_s"], unit="s"))
    for source in ROLLING_SOURCES:
        for minutes in (3, 10):
            result[f"{source.removesuffix('_mean')}_mean_{minutes}m"] = (
                indexed[source]
                .rolling(f"{minutes}min", closed="right", min_periods=1)
                .mean()
                .to_numpy()
            )
    for feature, source in SLOPE_SOURCES.items():
        slopes = []
        end_times = result["window_end_s"].to_numpy(dtype=float)
        values = result[source].to_numpy(dtype=float)
        for end in end_times:
            selected = (end_times > end - 180.0) & (end_times <= end)
            slopes.append(_slope(end_times[selected], values[selected]))
        result[feature] = slopes
    result["active_min_10m"] = [
        _active_minutes(end, times, active_durations)
        for end in result["window_end_s"].to_numpy(dtype=float)
    ]

    base_columns = ["timestamp_s", "timestamp_unix"]
    metadata_columns = (["session_id"] if session_id is not None else [])
    output_columns = [*base_columns, *FEATURE_COLUMNS, *metadata_columns]
    if labels is not None:
        output_columns.append("target")
    result = result.loc[:, output_columns]
    baseline_report = {
        f"baseline_{key.lower()}": value for key, value in baseline_values.items()
    }
    return result, baseline_report
