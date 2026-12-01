"""Loading and validating the native-rate signals in WESAD subject archives."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LABEL_RATE = 700.0
SIGNAL_RATES = {
    "chest": {
        "ACC": 700.0,
        "ECG": 700.0,
        "EMG": 700.0,
        "EDA": 700.0,
        "Temp": 700.0,
        "Resp": 700.0,
    },
    "wrist": {"ACC": 32.0, "BVP": 64.0, "EDA": 4.0, "TEMP": 4.0},
}
LABEL_NAMES = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
WESAD_SUBJECTS = tuple(
    f"S{number}" for number in range(2, 18) if number != 12
)


@dataclass(frozen=True)
class SubjectRecording:
    """Native sensor samples whose timestamps are elapsed seconds from acquisition start."""

    subject_id: str
    chest: dict[str, np.ndarray]
    wrist: dict[str, np.ndarray]
    labels: np.ndarray


def _numeric_array(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if array.ndim > 2:
        raise ValueError(f"{name} must be a one- or two-dimensional signal")
    return array


def load_subject(path: str | Path, subject_id: str | None = None) -> SubjectRecording:
    """Load a trusted WESAD pickle; pickle files can execute code when deserialized."""
    archive_path = Path(path)
    with archive_path.open("rb") as stream:
        data = pickle.load(stream, encoding="latin1")

    try:
        signal = data["signal"]
        chest_source = signal["chest"]
        wrist_source = signal["wrist"]
        labels = np.asarray(data["label"]).reshape(-1)
    except (KeyError, TypeError) as error:
        raise ValueError(f"{archive_path} is not a valid WESAD subject archive") from error
    archive_subject = data.get("subject")
    if isinstance(archive_subject, bytes):
        archive_subject = archive_subject.decode("utf-8")
    if isinstance(archive_subject, (int, np.integer)):
        archive_subject = f"S{archive_subject}"
    archive_subject = str(archive_subject) if archive_subject is not None else archive_path.stem
    if subject_id is not None and archive_subject != subject_id:
        raise ValueError(
            f"Subject ID mismatch: archive contains {archive_subject}, expected {subject_id}"
        )

    chest = {
        name: _numeric_array(chest_source[name], f"chest/{name}")
        for name in SIGNAL_RATES["chest"]
        if name in chest_source
    }
    wrist = {
        name: _numeric_array(wrist_source[name], f"wrist/{name}")
        for name in SIGNAL_RATES["wrist"]
        if name in wrist_source
    }
    if not labels.size or not chest or not wrist:
        raise ValueError(f"{archive_path} must contain labels and chest/wrist signals")

    return SubjectRecording(
        subject_id=subject_id or archive_subject,
        chest=chest,
        wrist=wrist,
        labels=labels,
    )


def discover_subject_archives(
    data_root: str | Path, subjects: list[str] | None = None
) -> list[Path]:
    root = Path(data_root)
    selected = WESAD_SUBJECTS if subjects is None else tuple(subjects)
    if not selected:
        raise ValueError("At least one subject must be selected")
    unknown = sorted(set(selected) - set(WESAD_SUBJECTS))
    if unknown:
        raise ValueError(f"Unsupported WESAD subject IDs: {unknown}")
    if len(set(selected)) != len(selected):
        raise ValueError("Subject IDs must not contain duplicates")
    paths = [root / subject / f"{subject}.pkl" for subject in selected]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        missing_names = ", ".join(path.parent.name for path in missing)
        raise FileNotFoundError(
            f"Missing WESAD subject archives under {root}: {missing_names}. "
            "Provide the original S2-S17 archives (excluding S12)."
        )
    return paths
