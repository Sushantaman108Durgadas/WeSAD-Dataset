#!/usr/bin/env python3
"""Feature extraction for the WESAD wrist signals stored in subject pickle files."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

LABEL_NAMES = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
LABEL_RATE = 700.0
RATES = {"ACC": 32.0, "BVP": 64.0, "EDA": 4.0, "TEMP": 4.0}


def safe_stats(values: np.ndarray, sample_rate: float = 1.0) -> dict[str, float]:
    raw_values = np.asarray(values, dtype=float).ravel()
    coverage = float(np.isfinite(raw_values).sum() / len(raw_values)) if len(raw_values) else 0.0
    values = raw_values[np.isfinite(raw_values)]
    if not len(values):
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "p25": np.nan,
                "median": np.nan, "p75": np.nan, "max": np.nan,
                "range": np.nan, "slope": np.nan, "coverage": 0.0}
    time = np.arange(len(values), dtype=float)
    slope = np.polyfit(time, values, 1)[0] * sample_rate if len(values) > 1 else np.nan
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()), "p25": float(q25), "median": float(median),
            "p75": float(q75), "max": float(values.max()),
            "range": float(np.ptp(values)), "slope": float(slope), "coverage": coverage}


def signal_rows(wrist: dict, name: str) -> np.ndarray:
    value = np.asarray(wrist[name], dtype=float)
    return value[:, 0] if value.ndim > 1 else value.ravel()


def peak_intervals(bvp: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
    """Return valid PPI samples and the number of screened local maxima."""
    bvp = bvp[np.isfinite(bvp)]
    if len(bvp) < 2 * fs:
        return np.empty(0), 0
    detrended = bvp - np.convolve(bvp, np.ones(49) / 49, mode="same")
    peaks, properties = find_peaks(
        detrended,
        distance=max(1, int(fs * 60 / 200)),
        prominence=max(np.std(detrended) * 0.1, np.finfo(float).eps),
    )
    if len(peaks) < 2:
        return np.empty(0), len(peaks)
    intervals = np.diff(peaks) / fs
    valid = intervals[(intervals >= 0.3) & (intervals <= 1.5)]
    if len(valid) > 2:
        median = np.median(valid)
        valid = valid[(valid >= 0.5 * median) & (valid <= 1.5 * median)]
    return valid, len(peaks)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3 or np.std(a[valid]) == 0 or np.std(b[valid]) == 0:
        return np.nan
    return float(np.corrcoef(a[valid], b[valid])[0, 1])


def window_features(acc: np.ndarray, bvp: np.ndarray, eda: np.ndarray,
                    temp: np.ndarray, window_seconds: float) -> dict[str, float]:
    features: dict[str, float] = {}

    for name, values in (("eda", eda), ("temp", temp)):
        stats = safe_stats(values, RATES[name.upper()])
        for suffix, value in stats.items():
            features[f"{name}_{suffix}"] = value
        finite_values = values[np.isfinite(values)]
        features[f"{name}_abs_change"] = (
            float(finite_values[-1] - finite_values[0])
            if len(finite_values) > 1 else np.nan
        )

    acc = np.asarray(acc, dtype=float)
    if acc.shape[1] >= 3:
        ax, ay, az = acc[:, :3].T
        for axis_name, axis in zip("xyz", (ax, ay, az)):
            stats = safe_stats(axis, RATES["ACC"])
            for suffix, value in stats.items():
                features[f"acc_{axis_name}_{suffix}"] = value
        magnitude = np.sqrt(np.sum(acc[:, :3] ** 2, axis=1))
        finite_magnitude = magnitude[np.isfinite(magnitude)]
        stats = safe_stats(magnitude, RATES["ACC"])
        features.update({f"acc_magnitude_{key}": value for key, value in stats.items()})
        features["acc_magnitude_rms"] = float(np.sqrt(np.mean(finite_magnitude ** 2))) if len(finite_magnitude) else np.nan
        features["acc_energy"] = float(np.mean(finite_magnitude ** 2)) if len(finite_magnitude) else np.nan
        features["acc_magnitude_dynamic_rms"] = (
            float(np.sqrt(np.mean((finite_magnitude - np.median(finite_magnitude)) ** 2)))
            if len(finite_magnitude) else np.nan
        )
        features["acc_xy_corr"] = corr(ax, ay)
        features["acc_xz_corr"] = corr(ax, az)
        features["acc_yz_corr"] = corr(ay, az)
        if len(finite_magnitude) > 1:
            jerk = np.diff(finite_magnitude) * RATES["ACC"]
            features["acc_jerk_rms"] = float(np.sqrt(np.mean(jerk ** 2)))
        else:
            features["acc_jerk_rms"] = np.nan

    bvp = np.asarray(bvp, dtype=float)
    stats = safe_stats(bvp, RATES["BVP"])
    features.update({f"bvp_{key}": value for key, value in stats.items()})
    finite_bvp = bvp[np.isfinite(bvp)]
    features["bvp_abs_change"] = float(finite_bvp[-1] - finite_bvp[0]) if len(finite_bvp) > 1 else np.nan
    ppi, peak_count = peak_intervals(bvp, RATES["BVP"])
    features["bvp_peak_count"] = peak_count
    features["ppi_count"] = len(ppi)
    features["prv_count"] = len(ppi)
    features["ppi_mean_s"] = float(ppi.mean()) if len(ppi) else np.nan
    features["hr_bvp_bpm"] = float(60.0 / ppi.mean()) if len(ppi) else np.nan
    features["prv_rmssd_ms"] = float(np.sqrt(np.mean(np.diff(ppi) ** 2)) * 1000) if len(ppi) > 1 else np.nan
    features["prv_sdnn_ms"] = float(ppi.std(ddof=1) * 1000) if len(ppi) > 1 else np.nan
    features["prv_median_ms"] = float(np.median(ppi) * 1000) if len(ppi) else np.nan

    features["acc_eda_corr"] = corr(
        np.interp(np.linspace(0, window_seconds, len(eda), endpoint=False),
                  np.linspace(0, window_seconds, len(acc), endpoint=False), np.linalg.norm(acc[:, :3], axis=1)), eda)
    features["eda_temp_corr"] = corr(eda, temp)
    return features


def calibration_baseline(
    bvp: np.ndarray, eda: np.ndarray, temp: np.ndarray, seconds: float
) -> dict[str, float]:
    """Calculate baseline values from an initial, label-independent calibration period."""
    eda_values = eda[:int(seconds * RATES["EDA"])]
    temp_values = temp[:int(seconds * RATES["TEMP"])]
    bvp_values = bvp[:int(seconds * RATES["BVP"])]
    ppi, _ = peak_intervals(bvp_values, RATES["BVP"])
    prv_rmssd = (
        float(np.sqrt(np.mean(np.diff(ppi) ** 2)) * 1000)
        if len(ppi) > 1 else np.nan
    )
    return {
        "baseline_eda": float(np.nanmedian(eda_values)) if np.isfinite(eda_values).any() else np.nan,
        "baseline_temp": float(np.nanmedian(temp_values)) if np.isfinite(temp_values).any() else np.nan,
        "baseline_hr": float(60.0 / np.mean(ppi)) if len(ppi) else np.nan,
        "baseline_prv_rmssd_ms": prv_rmssd,
    }


def load_subject(path: Path) -> tuple[dict, np.ndarray]:
    with path.open("rb") as handle:
        data = pickle.load(handle, encoding="latin1")
    return data["signal"]["wrist"], np.asarray(data["label"])


def extract_subject(path: Path, window_seconds: float = 10.0,
                    label_purity: float = 0.8,
                    baseline_seconds: float = 60.0,
                    rolling_windows: tuple[int, ...] = (3, 6)) -> pd.DataFrame:
    wrist, labels = load_subject(path)
    duration = len(labels) / LABEL_RATE
    bvp = signal_rows(wrist, "BVP")
    acc = np.asarray(wrist["ACC"], dtype=float)
    eda = signal_rows(wrist, "EDA")
    temp = signal_rows(wrist, "TEMP")
    subject = path.stem
    rows: list[dict[str, float | str]] = []

    for left in np.arange(0, duration - window_seconds + 1e-9, window_seconds):
        right = left + window_seconds
        label_chunk = labels[int(np.floor(left * LABEL_RATE)):int(np.floor(right * LABEL_RATE))]
        valid_labels = label_chunk[np.isin(label_chunk, list(LABEL_NAMES))]
        if not len(valid_labels):
            continue
        counts = np.bincount(valid_labels.astype(int), minlength=5)
        label = int(np.argmax(counts))
        purity = counts[label] / len(label_chunk)
        if label not in LABEL_NAMES or purity < label_purity:
            continue

        acc0, acc1 = int(left * RATES["ACC"]), int(right * RATES["ACC"])
        bvp0, bvp1 = int(left * RATES["BVP"]), int(right * RATES["BVP"])
        eda0, eda1 = int(left * RATES["EDA"]), int(right * RATES["EDA"])
        temp0, temp1 = int(left * RATES["TEMP"]), int(right * RATES["TEMP"])
        features = window_features(acc[acc0:acc1], bvp[bvp0:bvp1], eda[eda0:eda1], temp[temp0:temp1], window_seconds)
        features.update(subject_id=subject, window_start_s=left, window_end_s=right,
                        label=label, label_purity=purity)
        rows.append(features)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    baseline = calibration_baseline(bvp, eda, temp, baseline_seconds)
    for source, prefix in (
        ("eda_mean", "eda"), ("temp_mean", "temp"), ("hr_bvp_bpm", "hr")
    ):
        value = baseline[f"baseline_{prefix}"]
        frame[f"baseline_{prefix}"] = value
        frame[f"delta_{prefix}"] = frame[source] - value
    frame["rel_hr"] = (frame["delta_hr"] / frame["baseline_hr"]).replace([np.inf, -np.inf], np.nan)
    valid_prv = frame["prv_rmssd_ms"] > 0
    baseline_prv = baseline["baseline_prv_rmssd_ms"]
    frame["baseline_prv_rmssd_ms"] = baseline_prv
    frame["log_rel_prv_rmssd"] = np.where(
        valid_prv & np.isfinite(baseline_prv) & (baseline_prv > 0),
        np.log(np.clip(frame["prv_rmssd_ms"] / baseline_prv, 0.25, 4.0)), np.nan)

    # Rolling summaries are previous-window only and reset naturally for the subject.
    numeric = frame.select_dtypes(include=[np.number])
    for source in ("hr_bvp_bpm", "eda_mean", "temp_mean", "acc_magnitude_mean"):
        for count in rolling_windows:
            prior = numeric[source].shift(1).rolling(count, min_periods=1)
            frame[f"roll{count}_{source}_mean"] = prior.mean()
            frame[f"roll{count}_{source}_std"] = prior.std(ddof=0)
    frame = frame.sort_values("window_start_s").reset_index(drop=True)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--subjects", nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=float, default=60.0)
    parser.add_argument("--purity", type=float, default=0.8)
    parser.add_argument(
        "--baseline-seconds",
        type=float,
        default=60.0,
        help="Initial label-independent sensor calibration duration.",
    )
    args = parser.parse_args()

    if args.window <= 0 or args.baseline_seconds <= 0:
        parser.error("--window and --baseline-seconds must be positive")
    if not 0 < args.purity <= 1:
        parser.error("--purity must be in the interval (0, 1]")

    subjects = args.subjects or [p.stem for p in sorted(args.data_root.glob("S*/S*.pkl"))]
    frames = []
    for subject in subjects:
        subject_dir = args.data_root / subject
        pickle_path = subject_dir / f"{subject}.pkl"
        if not pickle_path.exists():
            parser.error(f"missing subject archive: {pickle_path}")
        print(f"Extracting {subject} ({len(frames) + 1}/{len(subjects)})", flush=True)
        frame = extract_subject(
            pickle_path, args.window, args.purity, args.baseline_seconds
        )
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.8g")
    print(f"Wrote {args.output}: {len(result):,} rows x {len(result.columns)} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
