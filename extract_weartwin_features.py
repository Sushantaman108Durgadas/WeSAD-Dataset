#!/usr/bin/env python3
"""Extract window-level features from synchronized WESAD combined.csv.

Usage:
    python extract_weartwin_features.py --input S9/S9_E4_Data/combined.csv

Note:
    BVP-derived HR/PRV requires original high-frequency BVP samples.
    SpO2 is not estimated from BVP alone.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def colname(df, choices):
    mapping = {str(c).strip().lower(): c for c in df.columns}
    return next(
        (mapping[x.lower()] for x in choices if x.lower() in mapping),
        None,
    )


def series(df, choices):
    c = colname(df, choices)
    if c is None:
        return None, None
    return pd.to_numeric(df[c], errors="coerce"), c


def mean(x):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else np.nan


def std(x):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.std(a, ddof=1)) if len(a) > 1 else np.nan


def quantile(x, q):
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) else np.nan


def rmssd(x):
    a = np.asarray(x, dtype=float)
    differences = np.diff(a[np.isfinite(a)])
    return float(np.sqrt(np.mean(differences ** 2))) if len(differences) else np.nan


def cross_corr(t, a, b):
    t = np.asarray(t, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.isfinite(t) & np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3:
        return np.nan
    order = np.argsort(t[valid])
    return corr(a[valid][order], b[valid][order])


def slope(t, x):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(t) & np.isfinite(x)

    if valid.sum() < 2 or np.ptp(t[valid]) <= 0:
        return np.nan

    t_valid = t[valid]
    x_valid = x[valid]
    t_centered = t_valid - np.mean(t_valid)

    denominator = np.dot(t_centered, t_centered)
    if denominator == 0:
        return np.nan

    return float(
        np.dot(t_centered, x_valid - np.mean(x_valid)) / denominator
    )


def corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)

    if valid.sum() <= 2:
        return np.nan

    a = a[valid]
    b = b[valid]

    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan

    return float(np.corrcoef(a, b)[0, 1])


def detect_peaks(x, fs, min_hr=40, max_hr=200):
    """Basic local-peak detector; validate against reference annotations."""
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x)

    if valid.sum() < max(8, int(fs * 2)):
        return np.array([], dtype=int)

    idx = np.arange(len(x))
    x = x.copy()
    x[~valid] = np.interp(idx[~valid], idx[valid], x[valid])

    width = max(3, int(round(fs * 0.75)))
    if width % 2 == 0:
        width += 1

    baseline = np.convolve(
        x, np.ones(width, dtype=float) / width, mode="same"
    )
    y = x - baseline

    median_y = np.median(y)
    threshold = median_y + max(
        0.25 * np.std(y),
        0.5 * np.median(np.abs(y - median_y)),
        1e-12,
    )

    candidates = (
        np.where(
            (y[1:-1] > y[:-2])
            & (y[1:-1] >= y[2:])
            & (y[1:-1] > threshold)
        )[0]
        + 1
    )

    min_dist = max(1, int(fs * 60 / max_hr))
    chosen = []

    for i in candidates:
        if not chosen or i - chosen[-1] >= min_dist:
            chosen.append(int(i))
        elif y[i] > y[chosen[-1]]:
            chosen[-1] = int(i)

    return np.asarray(chosen, dtype=int)


def make_features(chunk, start, end, bvp_fs, acc_fs, raw_bvp):
    features = {
        "window_start_s": start,
        "window_end_s": end,
        "window_duration_s": end - start,
    }

    # Convert timestamps only once per window.
    timestamps = chunk["timestamp_s"].to_numpy(dtype=float)

    hr, _ = series(chunk, ["HR", "HR_bpm", "HR_existing_bpm"])
    if hr is not None:
        features.update(
            HR_existing_bpm=mean(hr),
            HR_std=std(hr),
            HR_min=quantile(hr, 0),
            HR_p25=quantile(hr, 0.25),
            HR_median=quantile(hr, 0.50),
            HR_p75=quantile(hr, 0.75),
            HR_max=quantile(hr, 1),
            HR_slope_per_s=slope(timestamps, hr),
            HR_coverage=float(hr.notna().mean()),
        )
        features["HR_range"] = (
            features["HR_max"] - features["HR_min"]
            if np.isfinite(features["HR_max"])
            else np.nan
        )

    bvp, _ = series(chunk, ["BVP", "BVP_CH1"])
    if bvp is not None:
        x = bvp.to_numpy(dtype=float)
        x = x[np.isfinite(x)]

        features.update(
            BVP_mean=mean(x),
            BVP_std=std(x),
            BVP_min=float(np.min(x)) if len(x) else np.nan,
            BVP_max=float(np.max(x)) if len(x) else np.nan,
            BVP_range=float(np.ptp(x)) if len(x) else np.nan,
        )

        if raw_bvp and len(x) >= max(8, int(bvp_fs * 2)):
            peaks = detect_peaks(x, bvp_fs)
            ppi = np.diff(peaks) / bvp_fs
            ppi = ppi[(ppi >= 0.3) & (ppi <= 1.5)]

            features["Pulse_peak_count"] = len(peaks)
            features["PPI_count"] = len(ppi)
            features["Mean_PPI_s"] = mean(ppi)
            features["Mean_PPI_ms"] = mean(ppi) * 1000
            features["HR_from_BVP_bpm"] = (
                60 / mean(ppi) if len(ppi) else np.nan
            )
            features["RMSSD_ms"] = (
                float(np.sqrt(np.mean(np.diff(ppi) ** 2)) * 1000)
                if len(ppi) >= 2 else np.nan
            )
            features["SDNN_ms"] = (
                std(ppi) * 1000 if len(ppi) >= 2 else np.nan
            )
        else:
            for key in [
                "Pulse_peak_count", "PPI_count", "Mean_PPI_s",
                "Mean_PPI_ms", "HR_from_BVP_bpm", "RMSSD_ms", "SDNN_ms",
            ]:
                features[key] = np.nan

    ibi, _ = series(chunk, ["IBI_mean_s"])
    if ibi is not None:
        features.update(
            IBI_mean_s=mean(ibi),
            IBI_mean_ms=mean(ibi) * 1000,
            IBI_std_ms=std(ibi) * 1000,
            IBI_min_ms=quantile(ibi, 0) * 1000,
            IBI_median_ms=quantile(ibi, 0.5) * 1000,
            IBI_max_ms=quantile(ibi, 1) * 1000,
            IBI_coverage=float(ibi.notna().mean()),
        )

    ibi_count, _ = series(chunk, ["IBI_count"])
    if ibi_count is not None:
        features["IBI_count"] = mean(ibi_count)

    axes = [
        series(chunk, [f"ACC_{axis}", f"acc_{axis.lower()}", f"ACC_CH{i}"])[0]
        for axis, i in [("X", 1), ("Y", 2), ("Z", 3)]
    ]

    if all(axis is not None for axis in axes):
        x, y, z = [axis.to_numpy(dtype=float) for axis in axes]

        for name, axis in zip("XYZ", (x, y, z)):
            features[f"ACC_{name}_mean"] = mean(axis)
            features[f"ACC_{name}_std"] = std(axis)

        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        magnitude = np.full(len(x), np.nan)
        magnitude[valid] = np.sqrt(
            x[valid] ** 2 + y[valid] ** 2 + z[valid] ** 2
        )
        finite_mag = magnitude[np.isfinite(magnitude)]

        features["ACC_magnitude_mean"] = mean(magnitude)
        features["ACC_magnitude_std"] = std(magnitude)
        features["ACC_magnitude_rms"] = (
            float(np.sqrt(np.mean(finite_mag ** 2)))
            if len(finite_mag) else np.nan
        )
        features["ACC_magnitude_range"] = (
            float(np.ptp(finite_mag)) if len(finite_mag) else np.nan
        )
        features["ACC_signal_energy"] = (
            float(np.mean(finite_mag ** 2)) if len(finite_mag) else np.nan
        )
        features["ACC_XY_corr"] = corr(x, y)
        features["ACC_XZ_corr"] = corr(x, z)
        features["ACC_YZ_corr"] = corr(y, z)
        features["ACC_jerk_rms"] = (
            float(np.sqrt(np.mean((np.diff(finite_mag) * acc_fs) ** 2)))
            if len(finite_mag) > 1 else np.nan
        )

    for name, choices in [
        ("EDA", ["EDA"]),
        ("TEMP", ["TEMP", "temperature"]),
    ]:
        values, _ = series(chunk, choices)

        if values is not None:
            a = values.to_numpy(dtype=float)
            finite = a[np.isfinite(a)]

            features[f"{name}_mean"] = mean(a)
            features[f"{name}_std"] = std(a)
            features[f"{name}_min"] = quantile(a, 0)
            features[f"{name}_p25"] = quantile(a, 0.25)
            features[f"{name}_median"] = quantile(a, 0.50)
            features[f"{name}_p75"] = quantile(a, 0.75)
            features[f"{name}_max"] = quantile(a, 1)
            features[f"{name}_range"] = (
                features[f"{name}_max"] - features[f"{name}_min"]
                if np.isfinite(features[f"{name}_max"])
                else np.nan
            )
            features[f"{name}_slope_per_s"] = slope(timestamps, a)
            features[f"{name}_abs_change"] = (
                float(finite[-1] - finite[0]) if len(finite) > 1 else np.nan
            )
            features[f"{name}_coverage"] = float(values.notna().mean())

    # Co-regulation features: only pair observations that share a timestamp.
    eda, _ = series(chunk, ["EDA"])
    temp, _ = series(chunk, ["TEMP", "temperature"])
    features["HR_EDA_corr"] = (
        cross_corr(timestamps, hr, eda)
        if hr is not None and eda is not None else np.nan
    )
    features["HR_TEMP_corr"] = (
        cross_corr(timestamps, hr, temp)
        if hr is not None and temp is not None else np.nan
    )
    features["EDA_TEMP_corr"] = (
        cross_corr(timestamps, eda, temp)
        if eda is not None and temp is not None else np.nan
    )

    if all(axis is not None for axis in axes):
        features["ACC_EDA_corr"] = cross_corr(timestamps, magnitude, eda)
        features["ACC_TEMP_corr"] = cross_corr(timestamps, magnitude, temp)

    tag, _ = series(chunk, ["tag", "tags", "label", "state"])
    if tag is not None and tag.notna().any():
        features["tag"] = float(tag.dropna().mode().iloc[0])

    return features


def main():
    parser = argparse.ArgumentParser(
        description="Extract WearTwin features from combined.csv"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--bvp-fs", type=float, default=64.0)
    parser.add_argument("--acc-fs", type=float, default=32.0)
    parser.add_argument(
        "--raw-bvp",
        action="store_true",
        help="Use only when BVP contains original raw samples at --bvp-fs",
    )

    args = parser.parse_args()
    src = Path(args.input).expanduser().resolve()

    if not src.is_file():
        parser.error(f"input file not found: {src}")

    if min(args.window, args.bvp_fs, args.acc_fs) <= 0:
        parser.error("window and sampling rates must be positive")

    print(f"Reading: {src}", flush=True)
    df = pd.read_csv(src)

    timestamp_col = colname(df, ["timestamp_s", "time_s", "elapsed_s"])
    if timestamp_col is None:
        parser.error("combined.csv must contain timestamp_s")

    df["timestamp_s"] = pd.to_numeric(
        df[timestamp_col], errors="coerce"
    )
    df = df.dropna(subset=["timestamp_s"])

    if df.empty:
        parser.error("no valid timestamps")

    if not df["timestamp_s"].is_monotonic_increasing:
        df = df.sort_values("timestamp_s")

    df = df.reset_index(drop=True)

    start = float(df["timestamp_s"].iloc[0])

    # Compute window IDs once rather than rescanning the full DataFrame
    # for every time window.
    df["_window_id"] = np.floor(
        (df["timestamp_s"].to_numpy(dtype=float) - start) / args.window
    ).astype(np.int64)

    total_windows = int(df["_window_id"].max()) + 1
    print(
        f"Rows: {len(df):,}; windows: {total_windows:,}; "
        f"window size: {args.window:g} s",
        flush=True,
    )

    rows = []
    for window_id, chunk in df.groupby("_window_id", sort=True):
        left = start + int(window_id) * args.window
        right = left + args.window

        rows.append(
            make_features(
                chunk,
                left,
                right,
                args.bvp_fs,
                args.acc_fs,
                args.raw_bvp,
            )
        )

    output = pd.DataFrame(rows)
    output["SpO2_percent"] = np.nan

    dest = (
        Path(args.output).expanduser().resolve()
        if args.output
        else src.with_name("features.csv")
    )

    output.to_csv(dest, index=False, float_format="%.8g")

    print(f"Wrote: {dest}")
    print(f"Windows: {len(output)}; columns: {len(output.columns)}")

    if not args.raw_bvp:
        print(
            "NOTE: BVP peak-derived HR and PRV features are disabled. "
            "Use original high-frequency BVP samples for these features."
        )

    print(
        "NOTE: SpO2_percent is NaN because wrist BVP alone "
        "does not provide the red/IR measurements required for SpO2."
    )


if __name__ == "__main__":
    main()