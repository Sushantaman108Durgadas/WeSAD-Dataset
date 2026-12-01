"""Respiration rate and amplitude features from the chest respiration channel."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, welch

from src.preprocessing import filter_signal


def extract_resp_features(resp: np.ndarray, sampling_rate: float = 700.0) -> dict[str, float]:
    filtered = filter_signal(resp, sampling_rate, 0.1, 0.5)
    finite = np.isfinite(filtered)
    empty = {
        "rate_peak_bpm": float("nan"),
        "rate_spectral_bpm": float("nan"),
        "interval_std_s": float("nan"),
        "amplitude_mean": float("nan"),
        "amplitude_std": float("nan"),
    }
    if finite.sum() < sampling_rate * 8:
        return empty
    x = filtered.copy()
    valid_idx = np.flatnonzero(finite)
    x[~finite] = np.interp(np.flatnonzero(~finite), valid_idx, x[finite])
    if np.std(x) <= np.finfo(float).eps:
        return empty
    peaks, _ = find_peaks(x, distance=max(1, int(1.5 * sampling_rate)), prominence=max(np.std(x) * 0.1, 1e-12))
    intervals = np.diff(peaks) / sampling_rate
    intervals = intervals[(intervals >= 2.0) & (intervals <= 10.0)]
    rate_peak = 60.0 / float(np.mean(intervals)) if len(intervals) else float("nan")
    interval_std = float(np.std(intervals, ddof=1)) if len(intervals) > 1 else float("nan")
    frequencies, power = welch(x, fs=sampling_rate, nperseg=min(len(x), max(256, int(30 * sampling_rate))))
    band = (frequencies >= 0.1) & (frequencies <= 0.5)
    rate_spectral = float(60.0 * frequencies[band][np.argmax(power[band])]) if band.any() else float("nan")
    values = x[finite]
    return {
        "rate_peak_bpm": rate_peak,
        "rate_spectral_bpm": rate_spectral,
        "interval_std_s": interval_std,
        "amplitude_mean": float(np.mean(values)),
        "amplitude_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }
