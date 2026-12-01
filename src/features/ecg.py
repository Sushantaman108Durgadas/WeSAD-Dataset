"""Chest ECG processing and time/frequency-domain HRV features."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, welch

from src.preprocessing import filter_signal


def detect_r_peaks(ecg: np.ndarray, sampling_rate: float = 700.0) -> np.ndarray:
    """Detect R peaks with a Pan-Tompkins-style energy envelope and 250 ms refractory."""
    signal = filter_signal(ecg, sampling_rate, 0.5, 40.0)
    valid = np.isfinite(signal)
    if valid.sum() < int(2 * sampling_rate):
        return np.array([], dtype=int)
    indices = np.arange(len(signal))
    signal[~valid] = np.interp(indices[~valid], indices[valid], signal[valid])
    derivative = np.diff(signal, prepend=signal[0])
    squared = derivative**2
    integration_width = max(1, int(round(0.15 * sampling_rate)))
    envelope = np.convolve(
        squared, np.ones(integration_width) / integration_width, mode="same"
    )
    baseline = float(np.median(envelope))
    spread = float(np.median(np.abs(envelope - baseline)))
    threshold = baseline + max(3.0 * spread, 0.12 * (float(envelope.max()) - baseline), 1e-12)
    candidates, _ = find_peaks(
        envelope, height=threshold, distance=max(1, int(round(0.25 * sampling_rate)))
    )
    search_radius = max(1, int(round(0.08 * sampling_rate)))
    refined: list[int] = []
    for candidate in candidates:
        left = max(0, int(candidate) - search_radius)
        right = min(len(signal), int(candidate) + search_radius + 1)
        peak = left + int(np.argmax(np.abs(signal[left:right])))
        if not refined or peak - refined[-1] >= int(round(0.25 * sampling_rate)):
            refined.append(peak)
        elif abs(signal[peak]) > abs(signal[refined[-1]]):
            refined[-1] = peak
    return np.asarray(refined, dtype=int)


def clean_rr_intervals(
    r_peaks: np.ndarray,
    sampling_rate: float,
    local_fraction: float = 0.25,
) -> tuple[np.ndarray, float]:
    peak_times = np.asarray(r_peaks, dtype=float) / sampling_rate
    intervals = np.diff(peak_times)
    if not intervals.size:
        return intervals, 0.0
    valid = np.isfinite(intervals) & (intervals >= 0.3) & (intervals <= 2.0)
    for index, interval in enumerate(intervals):
        neighbors = intervals[max(0, index - 5): min(len(intervals), index + 6)]
        neighbors = neighbors[
            (neighbors >= 0.3) & (neighbors <= 2.0) & np.isfinite(neighbors)
        ]
        if len(neighbors) > 1:
            median = float(np.median(neighbors))
            if median > 0 and abs(interval - median) / median > local_fraction:
                valid[index] = False
    return intervals[valid], float(1.0 - valid.mean())


def hrv_features(rr_seconds: np.ndarray) -> dict[str, float]:
    rr = np.asarray(rr_seconds, dtype=float)
    rr = rr[np.isfinite(rr) & (rr >= 0.3) & (rr <= 2.0)]
    empty = {
        key: float("nan")
        for key in ("hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_percent", "lf_ms2", "hf_ms2", "lf_hf")
    }
    if len(rr) < 2:
        return empty
    differences = np.diff(rr)
    features = {
        "hr_bpm": float(60.0 / np.mean(rr)),
        "sdnn_ms": float(np.std(rr, ddof=1) * 1000),
        "rmssd_ms": float(np.sqrt(np.mean(differences**2)) * 1000),
        "pnn50_percent": float(100.0 * np.mean(np.abs(differences) > 0.05)),
        "lf_ms2": float("nan"),
        "hf_ms2": float("nan"),
        "lf_hf": float("nan"),
    }
    if len(rr) < 4:
        return features
    beat_times = np.cumsum(rr)
    uniform_times = np.arange(beat_times[0], beat_times[-1], 0.25)
    if len(uniform_times) < 16:
        return features
    uniform_rr = np.interp(uniform_times, beat_times, rr)
    frequencies, power = welch(uniform_rr, fs=4.0, nperseg=min(256, len(uniform_rr)))
    low = float(np.trapezoid(power[(frequencies >= 0.04) & (frequencies < 0.15)],
                             frequencies[(frequencies >= 0.04) & (frequencies < 0.15)])) if np.any((frequencies >= 0.04) & (frequencies < 0.15)) else float("nan")
    high = float(np.trapezoid(power[(frequencies >= 0.15) & (frequencies <= 0.40)],
                              frequencies[(frequencies >= 0.15) & (frequencies <= 0.40)])) if np.any((frequencies >= 0.15) & (frequencies <= 0.40)) else float("nan")
    features.update(lf_ms2=low * 1e6, hf_ms2=high * 1e6)
    features["lf_hf"] = low / high if np.isfinite(low) and high > 0 else float("nan")
    return features


def extract_ecg_features(ecg: np.ndarray, sampling_rate: float = 700.0) -> tuple[dict[str, float], np.ndarray]:
    peaks = detect_r_peaks(ecg, sampling_rate)
    rr, rejection_ratio = clean_rr_intervals(peaks, sampling_rate)
    features = hrv_features(rr)
    features["beat_rejection_ratio"] = rejection_ratio
    features["r_peak_count"] = float(len(peaks))
    return features, peaks
