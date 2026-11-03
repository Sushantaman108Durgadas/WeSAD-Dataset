#!/usr/bin/env python3
"""Interpolate WESAD sensor streams onto a shared 64 Hz timeline.

Install: pip install pandas numpy
Example:
  python synchronize_wesad.py --subject "C:\\path\\to\\WESAD\\S9\\S9_E4_Data"

Continuous sensor channels are linearly interpolated over the time range shared
by the available streams. IBI is event data and is not interpolated. tags.csv
timestamps are intentionally omitted from the combined sensor output.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read_uniform_stream(path, name):
    raw = pd.read_csv(path, header=None)
    if len(raw) < 3:
        raise ValueError(f"Expected timestamp, sample rate, and data in {path.name}")

    start_time = pd.to_numeric(raw.iloc[0, 0], errors="coerce")
    rate = pd.to_numeric(raw.iloc[1, 0], errors="coerce")
    if not np.isfinite(start_time) or not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid timestamp or sample rate in {path.name}")

    values = raw.iloc[2:].apply(pd.to_numeric, errors="coerce")
    values = values.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if values.empty:
        raise ValueError(f"No numeric sensor data in {path.name}")

    if name == "ACC" and values.shape[1] >= 3:
        columns = ["ACC_X", "ACC_Y", "ACC_Z"] + [
            f"ACC_CH{i + 4}" for i in range(values.shape[1] - 3)
        ]
    else:
        columns = [
            name if values.shape[1] == 1 else f"{name}_CH{i + 1}"
            for i in range(values.shape[1])
        ]
    values.columns = columns

    return {
        "start_time": float(start_time),
        "rate": float(rate),
        "values": values.to_numpy(dtype=float),
        "columns": columns,
    }


def interpolate_stream(stream, timeline_start, target_elapsed, target_rate):
    source_elapsed = (
        stream["start_time"]
        - timeline_start
        + np.arange(len(stream["values"]), dtype=float) / stream["rate"]
    )
    interpolated = {}
    for column_index, column in enumerate(stream["columns"]):
        values = stream["values"][:, column_index]
        finite = np.isfinite(values)
        if not finite.any():
            interpolated[column] = np.full(len(target_elapsed), np.nan)
            continue
        finite_times = source_elapsed[finite]
        within_samples = (target_elapsed >= finite_times[0]) & (target_elapsed <= finite_times[-1])
        interpolated_values = np.full(len(target_elapsed), np.nan)
        interpolated_values[within_samples] = np.interp(
            target_elapsed[within_samples], finite_times, values[finite]
        )
        interpolated[column] = interpolated_values
    return pd.DataFrame(interpolated)


def read_ibi_events(path):
    raw = pd.read_csv(path, header=None)
    if len(raw) < 2 or raw.shape[1] < 2:
        raise ValueError(f"Expected IBI timestamp header and two data columns in {path.name}")

    start_time = pd.to_numeric(raw.iloc[0, 0], errors="coerce")
    if not np.isfinite(start_time):
        raise ValueError(f"Invalid start timestamp in {path.name}")

    data = raw.iloc[1:, :2].apply(pd.to_numeric, errors="coerce").dropna()
    if data.empty:
        return float(start_time), np.array([]), np.array([])
    event_times = float(start_time) + data.iloc[:, 0].to_numpy(dtype=float)
    ibi_values = data.iloc[:, 1].to_numpy(dtype=float)
    return float(start_time), event_times, ibi_values


def main():
    parser = argparse.ArgumentParser(
        description="Interpolate WESAD sensor streams onto a shared timeline."
    )
    parser.add_argument(
        "--subject",
        required=True,
        help="Path to a folder containing ACC.csv, BVP.csv, etc.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path; defaults to <subject>/combined.csv",
    )
    parser.add_argument(
        "--target-rate",
        type=float,
        default=64.0,
        help="Output sampling rate in Hz (default: 64)",
    )
    parser.add_argument(
        "--skip-ibi",
        action="store_true",
        help="Do not include sparse IBI event values",
    )
    args = parser.parse_args()

    folder = Path(args.subject).expanduser().resolve()
    if not folder.is_dir():
        print(f"ERROR: subject folder not found: {folder}", file=sys.stderr)
        return 2
    if not np.isfinite(args.target_rate) or args.target_rate <= 0:
        print("ERROR: --target-rate must be positive", file=sys.stderr)
        return 2

    streams = []
    for name in ("ACC", "BVP", "EDA", "HR", "TEMP"):
        path = folder / f"{name}.csv"
        if not path.exists():
            print(f"WARNING: {path.name} not found; skipping", file=sys.stderr)
            continue
        try:
            streams.append((name, read_uniform_stream(path, name)))
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            print(f"WARNING: could not process {path.name}: {exc}", file=sys.stderr)

    if not streams:
        print("ERROR: no sensor streams could be read", file=sys.stderr)
        return 2

    timeline_start = max(stream["start_time"] for _, stream in streams)
    timeline_end = min(
        stream["start_time"] + (len(stream["values"]) - 1) / stream["rate"]
        for _, stream in streams
    )
    if timeline_end <= timeline_start:
        print("ERROR: sensor streams have no shared time range", file=sys.stderr)
        return 2

    sample_count = int(np.floor((timeline_end - timeline_start) * args.target_rate + 1e-9)) + 1
    target_elapsed = np.arange(sample_count, dtype=float) / args.target_rate
    combined = pd.concat(
        [
            interpolate_stream(stream, timeline_start, target_elapsed, args.target_rate)
            for _, stream in streams
        ],
        axis=1,
    )
    combined.insert(0, "timestamp_unix", timeline_start + target_elapsed)
    combined.insert(0, "timestamp_s", target_elapsed)

    if not args.skip_ibi:
        path = folder / "IBI.csv"
        if path.exists():
            try:
                _, ibi_times, ibi_values = read_ibi_events(path)
                ibi_column = np.full(sample_count, np.nan)
                offsets = np.rint((ibi_times - timeline_start) * args.target_rate).astype(np.int64)
                valid = (offsets >= 0) & (offsets < sample_count)
                for index, value in zip(offsets[valid], ibi_values[valid]):
                    ibi_column[index] = value
                if (~valid).any():
                    print(
                        f"WARNING: {int((~valid).sum())} IBI event(s) outside the shared sensor range",
                        file=sys.stderr,
                    )
                combined["IBI_s"] = ibi_column
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                print(f"WARNING: could not process {path.name}: {exc}", file=sys.stderr)

    output = Path(args.output).expanduser().resolve() if args.output else folder / "combined.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False, float_format="%.15g")
    print(f"Wrote {output}")
    print(f"Rows: {len(combined):,} | columns: {len(combined.columns)}")
    print(f"Rate: {args.target_rate:g} Hz | shared duration: {target_elapsed[-1]:.3f} s")
    print("Continuous sensor channels are linearly interpolated; tags.csv event timestamps are omitted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
