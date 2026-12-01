"""Tonic/phasic EDA summaries using a transparent low-pass decomposition."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.preprocessing import filter_signal


def extract_eda_features(eda: np.ndarray, sampling_rate: float) -> dict[str, float]:
    filtered = filter_signal(eda, sampling_rate, high_hz=min(1.0, sampling_rate * 0.45))
    finite = np.isfinite(filtered)
    empty = {
        "scl_mean": float("nan"),
        "scl_slope_per_s": float("nan"),
        "scr_count": float("nan"),
        "scr_amplitude_mean": float("nan"),
        "scr_area": float("nan"),
    }
    if finite.sum() < max(8, int(sampling_rate * 4)):
        return empty
    indices = np.arange(len(filtered))
    x = filtered.copy()
    x[~finite] = np.interp(np.flatnonzero(~finite), indices[finite], x[finite])
    tonic = filter_signal(x, sampling_rate, high_hz=min(0.05, sampling_rate * 0.2))
    if not np.isfinite(tonic).all():
        return empty
    phasic = x - tonic
    peaks, properties = find_peaks(
        phasic,
        distance=max(1, int(round(1.0 * sampling_rate))),
        prominence=0.02,
    )
    amplitudes = properties.get("prominences", np.array([], dtype=float))
    time = np.arange(len(tonic), dtype=float) / sampling_rate
    slope = float(np.polyfit(time, tonic, 1)[0]) if len(time) > 1 else float("nan")
    return {
        "scl_mean": float(np.mean(tonic[finite])),
        "scl_slope_per_s": slope,
        "scr_count": float(len(peaks)),
        "scr_amplitude_mean": float(np.mean(amplitudes)) if len(amplitudes) else 0.0,
        "scr_area": float(np.trapezoid(np.maximum(phasic, 0.0), dx=1.0 / sampling_rate)),
    }
