"""Wrist BVP pulse-rate variability and template-correlation quality features."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.features.ecg import hrv_features
from src.preprocessing import filter_signal


def extract_ppg_features(
    bvp: np.ndarray, sampling_rate: float = 64.0, min_sqi: float = 0.2
) -> tuple[dict[str, float], np.ndarray]:
    x = filter_signal(bvp, sampling_rate, 0.5, min(8.0, sampling_rate * 0.45))
    finite = np.isfinite(x)
    empty = {
        "pulse_rate_bpm": float("nan"),
        "prv_sdnn_ms": float("nan"),
        "prv_rmssd_ms": float("nan"),
        "prv_pnn50_percent": float("nan"),
        "sqi_mean": float("nan"),
        "pulse_rejection_ratio": float("nan"),
    }
    if finite.sum() < int(3 * sampling_rate):
        return empty, np.array([], dtype=int)
    indices = np.arange(len(x))
    x[~finite] = np.interp(np.flatnonzero(~finite), indices[finite], x[finite])
    peaks, _ = find_peaks(
        x,
        distance=max(1, int(round(sampling_rate * 60 / 200))),
        prominence=max(float(np.std(x)) * 0.1, 1e-12),
    )
    if len(peaks) < 2:
        return empty, peaks
    intervals = np.diff(peaks) / sampling_rate
    plausible = (intervals >= 0.3) & (intervals <= 2.0)
    valid_interval_values = intervals[plausible]
    if len(valid_interval_values) > 2:
        median = float(np.median(valid_interval_values))
        plausible &= np.abs(intervals - median) <= 0.25 * median
    accepted_peaks = np.zeros(len(peaks), dtype=bool)
    accepted_peaks[:-1] |= plausible
    accepted_peaks[1:] |= plausible
    accepted = peaks[accepted_peaks]

    pulse_length = max(3, int(round(0.6 * sampling_rate)))
    pulses: list[np.ndarray] = []
    pulse_peaks: list[int] = []
    for peak in accepted:
        left = int(peak) - pulse_length // 3
        right = left + pulse_length
        if left < 0 or right > len(x):
            continue
        pulse = x[left:right].astype(float)
        pulse -= pulse.mean()
        norm = np.linalg.norm(pulse)
        if norm > 0:
            pulses.append(pulse / norm)
            pulse_peaks.append(int(peak))
    if pulses:
        template = np.mean(pulses, axis=0)
        template_norm = np.linalg.norm(template)
        correlations = np.asarray([
            float(np.dot(pulse, template) / template_norm) if template_norm else 0.0
            for pulse in pulses
        ])
    else:
        correlations = np.array([], dtype=float)
    quality_mask = correlations >= min_sqi
    sqi = correlations[quality_mask]
    good_peaks = np.asarray(pulse_peaks, dtype=int)[quality_mask]
    good_intervals = np.diff(good_peaks) / sampling_rate
    good_intervals = good_intervals[(good_intervals >= 0.3) & (good_intervals <= 2.0)]
    result = hrv_features(good_intervals)
    return {
        "pulse_rate_bpm": result["hr_bpm"],
        "prv_sdnn_ms": result["sdnn_ms"],
        "prv_rmssd_ms": result["rmssd_ms"],
        "prv_pnn50_percent": result["pnn50_percent"],
        "sqi_mean": float(np.mean(sqi)) if len(sqi) else float("nan"),
        "pulse_rejection_ratio": float(1 - len(sqi) / max(1, len(accepted))),
    }, good_peaks
