"""Schema checks for the WearTwin 34-feature dataset."""

from __future__ import annotations

import pandas as pd

from feature_engineering.features import FEATURE_COLUMNS

TIMESTAMP_METADATA = {"timestamp_s", "timestamp_unix"}
NON_FEATURE_METADATA = {"session_id", "subject_id", "target", "label"}


def validate_feature_frame(frame: pd.DataFrame) -> int:
    missing = set(FEATURE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing engineered features: {', '.join(sorted(missing))}")
    feature_columns = [
        column
        for column in frame.columns
        if column not in TIMESTAMP_METADATA | NON_FEATURE_METADATA
    ]
    if len(feature_columns) != 34 or set(feature_columns) != set(FEATURE_COLUMNS):
        raise ValueError(
            f"Expected exactly 34 features; found {len(feature_columns)} "
            f"feature columns"
        )
    return len(feature_columns)
