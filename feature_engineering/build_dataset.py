#!/usr/bin/env python3
"""Build a timestamp-preserving 34-feature CSV from one combined sensor recording."""

from __future__ import annotations

import argparse
from pathlib import Path

from feature_engineering.feature_validation import validate_feature_frame
from feature_engineering.features import build_features
from feature_engineering.preprocessing import (
    load_and_preprocess,
    load_timestamped_labels,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="combined.csv sensor input")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/processed_34_features.csv"),
        help="Feature CSV destination (never overwrites the sensor input by default)",
    )
    parser.add_argument("--window-seconds", type=float, default=60.0)
    parser.add_argument("--baseline-seconds", type=float, default=600.0)
    parser.add_argument(
        "--activity-threshold",
        type=float,
        default=6.4,
        help="Dynamic acceleration threshold in raw ACC counts (default 6.4 ~= 0.1 g)",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Recording/subject grouping key; defaults to the input folder name",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional genuine labels CSV with aligned timestamp_s and target columns",
    )
    parser.add_argument("--label-purity", type=float, default=0.8)
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    destination = args.output.expanduser().resolve()
    if source == destination:
        parser.error("output must not overwrite the original combined sensor CSV")
    if not source.is_file():
        parser.error(f"input file not found: {source}")
    if args.window_seconds <= 0 or args.baseline_seconds <= 0:
        parser.error("window and baseline durations must be positive")
    if args.activity_threshold < 0:
        parser.error("activity threshold must be nonnegative")
    if not 0 < args.label_purity <= 1:
        parser.error("--label-purity must be in (0, 1]")

    sensor_data, counts = load_and_preprocess(source)
    label_data = (
        load_timestamped_labels(args.labels.expanduser().resolve())
        if args.labels is not None
        else None
    )
    session_id = args.session_id or source.parent.name or source.stem
    result, baseline = build_features(
        sensor_data,
        window_seconds=args.window_seconds,
        baseline_seconds=args.baseline_seconds,
        activity_threshold=args.activity_threshold,
        session_id=session_id,
        labels=label_data,
        label_purity=args.label_purity,
    )
    feature_count = validate_feature_frame(result)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False, float_format="%.15g")

    print(f"Input rows: {counts['input_rows']:,}")
    print(f"Rows with valid timestamps: {counts['valid_timestamp_rows']:,}")
    print(f"Rows involved in duplicate timestamps: {counts['duplicate_timestamp_rows']:,}")
    print(f"Rows after preprocessing: {counts['preprocessed_rows']:,}")
    print(f"Output windows: {len(result):,} | feature columns: {feature_count}")
    print(f"Baseline medians from initial {args.baseline_seconds:g} seconds: {baseline}")
    print(f"Activity threshold: {args.activity_threshold:g} ACC counts (~{args.activity_threshold / 64:g} g)")
    print(f"Wrote {destination}")
    if label_data is None:
        print("No target column added; no timestamp-aligned genuine labels were supplied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
