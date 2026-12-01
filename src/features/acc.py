"""Motion context features from three-axis accelerometry."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def extract_acc_features(acc: np.ndarray, sampling_rate: float) -> dict[str, float]:
    values = np.asarray(acc, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.shape[1] < 3 or len(values) < 4:
        return {key: float("nan") for key in ("magnitude_mean", "magnitude_std", "enmo_mean", "dominant_hz")}
    valid = np.isfinite(values[:, :3]).all(axis=1)
    if valid.sum() < 4:
        return {key: float("nan") for key in ("magnitude_mean", "magnitude_std", "enmo_mean", "dominant_hz")}
    xyz = values[valid, :3]
    magnitude = np.linalg.norm(xyz, axis=1)
    # WESAD wrist ACC values are 1/64 g counts; chest ACC is recorded in g.
    # The caller provides the device-specific scale to this function.
    enmo = np.maximum(magnitude - 1.0, 0.0)
    centered = magnitude - np.mean(magnitude)
    if len(centered) >= 8 and np.std(centered) > np.finfo(float).eps:
        frequencies, power = welch(centered, fs=sampling_rate, nperseg=min(len(centered), 256))
        band = frequencies > 0
        dominant_hz = float(frequencies[band][np.argmax(power[band])]) if band.any() else float("nan")
    else:
        dominant_hz = float("nan")
    return {
        "magnitude_mean": float(np.mean(magnitude)),
        "magnitude_std": float(np.std(magnitude, ddof=1)) if len(magnitude) > 1 else 0.0,
        "enmo_mean": float(np.mean(enmo)),
        "dominant_hz": dominant_hz,
    }
