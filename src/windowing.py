"""Label-timeline windowing and native-rate feature extraction."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data_loading import (
    LABEL_NAMES,
    LABEL_RATE,
    SIGNAL_RATES,
    SubjectRecording,
    discover_subject_archives,
    load_subject,
)
from src.features.acc import extract_acc_features
from src.features.ecg import extract_ecg_features
from src.features.eda import extract_eda_features
from src.features.ppg import extract_ppg_features
from src.features.resp import extract_resp_features
from src.features.temp import extract_temp_features
from src.preprocessing import slice_by_time


def _generic_statistics(values: np.ndarray) -> dict[str, float]:
    from scipy.stats import kurtosis, skew

    signal = np.asarray(values, dtype=float)
    if signal.ndim == 1:
        signal = signal[:, None]
    stats: dict[str, float] = {}
    for channel in range(signal.shape[1]):
        samples = signal[:, channel]
        samples = samples[np.isfinite(samples)]
        suffix = "" if signal.shape[1] == 1 else f"_axis{channel + 1}"
        for name, value in (
            ("mean", np.mean(samples) if len(samples) else np.nan),
            ("std", np.std(samples, ddof=1) if len(samples) > 1 else np.nan),
            ("min", np.min(samples) if len(samples) else np.nan),
            ("max", np.max(samples) if len(samples) else np.nan),
            ("skew", skew(samples, bias=False) if len(samples) > 2 else np.nan),
            ("kurtosis", kurtosis(samples, bias=False) if len(samples) > 3 else np.nan),
        ):
            stats[f"{name}{suffix}"] = float(value)
    return stats


def _channel(recording: SubjectRecording, device: str, name: str) -> np.ndarray | None:
    signals = recording.chest if device == "chest" else recording.wrist
    value = signals.get(name)
    return None if value is None else np.asarray(value)


def _signal_window(
    recording: SubjectRecording, device: str, name: str, start: float, end: float
) -> np.ndarray | None:
    signal = _channel(recording, device, name)
    if signal is None:
        return None
    return slice_by_time(signal, SIGNAL_RATES[device][name], start, end)


def _add_features(
    row: dict[str, Any],
    device: str,
    family: str,
    values: dict[str, float],
) -> None:
    row.update({f"{device}_{family}_{key}": value for key, value in values.items()})


def extract_window_features(
    recording: SubjectRecording,
    start: float,
    end: float,
    options: dict[str, Any],
) -> dict[str, float]:
    device_option = options.get("device", "fused")
    devices = ("chest", "wrist") if device_option == "fused" else (device_option,)
    features: dict[str, float] = {}
    peaks: dict[str, np.ndarray] = {}
    for device in devices:
        if device == "chest":
            ecg = _signal_window(recording, "chest", "ECG", start, end)
            if ecg is not None:
                _add_features(features, "chest", "ecg_raw", _generic_statistics(ecg))
                values, peaks["ecg"] = extract_ecg_features(
                    ecg.reshape(-1), SIGNAL_RATES["chest"]["ECG"]
                )
                _add_features(features, "chest", "ecg", values)
            resp = _signal_window(recording, "chest", "Resp", start, end)
            if resp is not None:
                _add_features(
                    features, "chest", "resp",
                    extract_resp_features(resp.reshape(-1), SIGNAL_RATES["chest"]["Resp"]),
                )
        if options.get("use_eda", True):
            eda = _signal_window(recording, device, "EDA", start, end)
            if eda is not None:
                _add_features(features, device, "eda_raw", _generic_statistics(eda))
                _add_features(
                    features, device, "eda",
                    extract_eda_features(eda.reshape(-1), SIGNAL_RATES[device]["EDA"]),
                )
        if options.get("use_acc", True):
            acc = _signal_window(recording, device, "ACC", start, end)
            if acc is not None:
                scale = 1.0 / 64.0 if device == "wrist" else 1.0
                _add_features(features, device, "acc_raw", _generic_statistics(np.asarray(acc) * scale))
                _add_features(
                    features, device, "acc",
                    extract_acc_features(
                        np.asarray(acc) * scale, SIGNAL_RATES[device]["ACC"]
                    ),
                )
        if options.get("use_temp", True):
            temp_name = "Temp" if device == "chest" else "TEMP"
            temp = _signal_window(recording, device, temp_name, start, end)
            if temp is not None:
                _add_features(features, device, "temp_raw", _generic_statistics(temp))
                temp_features = extract_temp_features(
                    temp.reshape(-1),
                    SIGNAL_RATES[device][temp_name],
                    include_slope=bool(options.get("use_temp_slope", True)),
                )
                _add_features(features, device, "temp", temp_features)
        if device == "wrist":
            bvp = _signal_window(recording, "wrist", "BVP", start, end)
            if bvp is not None:
                _add_features(features, "wrist", "ppg_raw", _generic_statistics(bvp))
                values, peaks["ppg"] = extract_ppg_features(
                    bvp.reshape(-1), SIGNAL_RATES["wrist"]["BVP"]
                )
                _add_features(features, "wrist", "ppg", values)

    if options.get("use_ptt", False) and "ecg" in peaks and "ppg" in peaks:
        ecg_times = start + peaks["ecg"] / SIGNAL_RATES["chest"]["ECG"]
        ppg_times = start + peaks["ppg"] / SIGNAL_RATES["wrist"]["BVP"]
        delays = []
        for r_time in ecg_times:
            candidates = ppg_times[(ppg_times > r_time) & (ppg_times - r_time <= 0.6)]
            if len(candidates):
                delay = float(candidates[0] - r_time)
                if delay >= 0.1:
                    delays.append(delay)
        features["fusion_ptt_mean_ms"] = float(np.mean(delays) * 1000) if delays else float("nan")
        features["fusion_ptt_std_ms"] = float(np.std(delays, ddof=1) * 1000) if len(delays) > 1 else float("nan")
    return features


def label_window(
    labels: np.ndarray, start: float, end: float, purity_threshold: float
) -> tuple[int, float] | None:
    left = int(np.ceil(start * LABEL_RATE - 1e-9))
    right = int(np.ceil(end * LABEL_RATE - 1e-9))
    chunk = np.asarray(labels)[left:right]
    if not len(chunk):
        return None
    unique, counts = np.unique(chunk, return_counts=True)
    majority = int(unique[int(np.argmax(counts))])
    purity = float(np.max(counts) / len(chunk))
    if majority not in LABEL_NAMES or purity < purity_threshold:
        return None
    return majority, purity


def extract_recording(
    recording: SubjectRecording, options: dict[str, Any]
) -> pd.DataFrame:
    window_seconds = float(options.get("window_seconds", 60))
    step_seconds = float(options.get("step_seconds", 30))
    purity_threshold = float(options.get("purity", 0.8))
    if window_seconds not in (30.0, 60.0, 120.0):
        raise ValueError("window_seconds must be 30, 60, or 120")
    if step_seconds <= 0 or step_seconds > window_seconds:
        raise ValueError("step_seconds must be in (0, window_seconds]")
    if not 0 < purity_threshold <= 1:
        raise ValueError("purity must be in (0, 1]")
    duration = len(recording.labels) / LABEL_RATE
    rows: list[dict[str, Any]] = []
    starts = np.arange(0.0, duration - window_seconds + 1e-9, step_seconds)
    for start in starts:
        end = float(start + window_seconds)
        target = label_window(recording.labels, float(start), end, purity_threshold)
        if target is None:
            continue
        label, purity = target
        row: dict[str, Any] = {
            "subject_id": recording.subject_id,
            "window_start": float(start),
            "window_end": end,
            "label": label,
            "label_purity": purity,
        }
        row.update(extract_window_features(recording, float(start), end, options))
        if row.get("chest_ecg_beat_rejection_ratio", 0.0) > float(
            options.get("max_beat_rejection_ratio", 0.25)
        ):
            continue
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty or not options.get("use_rolling", False):
        return frame

    sources = [
        column for column in frame.columns
        if column.startswith(("chest_ecg_", "chest_resp_", "chest_eda_", "wrist_ppg_", "wrist_eda_"))
        and column not in {"subject_id"}
    ]
    for column in sources:
        prior = frame[column].shift(1)
        if not options.get("rolling_crosses_label_boundaries", False):
            raise ValueError(
                "Label-aware rolling resets are not inference-safe; set "
                "rolling_crosses_label_boundaries: true and compare the no_rolling ablation"
            )
        frame[f"rolling_prev_{column}"] = prior
    return frame


def build_feature_table(
    data_root: str | Path,
    config: dict[str, Any],
    subjects: list[str] | None = None,
) -> pd.DataFrame:
    frames = []
    for path in discover_subject_archives(data_root, subjects):
        logging.info("Extracting %s", path.parent.name)
        frames.append(extract_recording(load_subject(path, path.parent.name), config))
    result = pd.concat(frames, ignore_index=True)
    if result["subject_id"].isna().any():
        raise ValueError("Every feature row must have a subject_id")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("configs\\default.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results\\features.csv"))
    parser.add_argument(
        "--subjects",
        nargs="+",
        choices=tuple(f"S{number}" for number in range(2, 18) if number != 12),
        help="Extract only these subjects; by default all 15 required archives are used.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".log")
    logging.getLogger().addHandler(logging.FileHandler(log_path, encoding="utf-8"))
    logging.info("Building features using config %s", args.config)
    table = build_feature_table(args.data_root, config["features"], args.subjects)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table):,} windows and {len(table.columns)} columns to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
