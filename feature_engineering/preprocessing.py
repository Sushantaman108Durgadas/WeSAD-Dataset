"""Validation and cleanup for timestamped E4 sensor recordings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TIMESTAMP_COLUMNS = ("timestamp_s", "timestamp_unix")
SENSOR_COLUMNS = (
    "ACC_X",
    "ACC_Y",
    "ACC_Z",
    "BVP",
    "EDA",
    "HR",
    "TEMP",
    "IBI_s",
)


def load_and_preprocess(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load sensor CSV, preserve time, remove invalid/duplicate rows, and report counts."""
    raw = pd.read_csv(path)
    required = {*TIMESTAMP_COLUMNS, *SENSOR_COLUMNS}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(sorted(missing))}")

    frame = raw.loc[:, [*TIMESTAMP_COLUMNS, *SENSOR_COLUMNS]].copy()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)

    raw_rows = len(frame)
    frame = frame.dropna(subset=["timestamp_s", "timestamp_unix"]).copy()
    timestamp_rows = len(frame)
    frame = frame.sort_values("timestamp_s", kind="stable")

    # E4 ACC is stored in 1/64 g counts, with a +/-2 g sensor range.
    for column in ("ACC_X", "ACC_Y", "ACC_Z"):
        frame.loc[~frame[column].between(-128, 128), column] = np.nan
    frame.loc[frame["EDA"] < 0, "EDA"] = np.nan
    frame.loc[frame["HR"] <= 0, "HR"] = np.nan
    frame.loc[frame["IBI_s"] <= 0, "IBI_s"] = np.nan

    duplicate_rows = int(frame.duplicated("timestamp_s", keep=False).sum())
    if duplicate_rows:
        frame = (
            frame.groupby("timestamp_s", as_index=False, sort=True)
            .agg({column: "mean" for column in ("timestamp_unix", *SENSOR_COLUMNS)})
        )

    has_sensor_value = frame.loc[:, SENSOR_COLUMNS].notna().any(axis=1)
    frame = frame.loc[has_sensor_value].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows with a valid timestamp and sensor measurement remain")

    counts = {
        "input_rows": raw_rows,
        "valid_timestamp_rows": timestamp_rows,
        "duplicate_timestamp_rows": duplicate_rows,
        "preprocessed_rows": len(frame),
    }
    return frame, counts


def load_timestamped_labels(
    path: Path,
    timestamp_column: str = "timestamp_s",
    target_column: str = "target",
) -> pd.DataFrame:
    """Load genuine labels keyed to elapsed seconds in the same recording."""
    labels = pd.read_csv(path)
    missing = {timestamp_column, target_column}.difference(labels.columns)
    if missing:
        raise ValueError(
            "Label input must contain timestamp and target columns: "
            + ", ".join(sorted(missing))
        )
    labels = labels.loc[:, [timestamp_column, target_column]].rename(
        columns={timestamp_column: "timestamp_s", target_column: "target"}
    )
    labels["timestamp_s"] = pd.to_numeric(labels["timestamp_s"], errors="coerce")
    labels = labels.dropna(subset=["timestamp_s", "target"])
    labels = labels.sort_values("timestamp_s", kind="stable")
    labels = labels.drop_duplicates("timestamp_s", keep="last").reset_index(drop=True)
    if labels.empty:
        raise ValueError("No timestamped target labels are available")
    return labels
