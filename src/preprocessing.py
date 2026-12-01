"""Time-aware signal filtering and interval quality control."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def filter_signal(
    values: np.ndarray,
    sampling_rate: float,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    signal = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate must be positive and finite")
    if low_hz is None and high_hz is None:
        return signal.copy()
    nyquist = sampling_rate / 2
    if low_hz is not None and (low_hz <= 0 or low_hz >= nyquist):
        raise ValueError("low_hz must be between zero and Nyquist")
    if high_hz is not None and (high_hz <= 0 or high_hz >= nyquist):
        raise ValueError("high_hz must be between zero and Nyquist")
    if low_hz is not None and high_hz is not None:
        if low_hz >= high_hz:
            raise ValueError("low_hz must be smaller than high_hz")
        wn: float | tuple[float, float] = (low_hz, high_hz)
        band = "bandpass"
    elif low_hz is not None:
        wn, band = low_hz, "highpass"
    else:
        wn, band = high_hz, "lowpass"
    finite = np.isfinite(signal)
    if finite.sum() < max(16, 3 * (2 * order + 1)):
        return np.full(signal.shape, np.nan, dtype=float)
    indices = np.arange(len(signal))
    filled = signal.copy()
    filled[~finite] = np.interp(indices[~finite], indices[finite], signal[finite])
    sos = butter(order, wn, btype=band, fs=sampling_rate, output="sos")
    try:
        filtered = sosfiltfilt(sos, filled)
    except ValueError:
        return np.full(signal.shape, np.nan, dtype=float)
    filtered[~finite] = np.nan
    return filtered


def slice_by_time(
    signal: np.ndarray, sampling_rate: float, start_seconds: float, end_seconds: float
) -> np.ndarray:
    """Slice one stream by elapsed time, never by another stream's row indices."""
    if start_seconds < 0 or end_seconds <= start_seconds or sampling_rate <= 0:
        raise ValueError("Invalid time interval or sampling rate")
    start = int(np.ceil(start_seconds * sampling_rate - 1e-9))
    end = int(np.ceil(end_seconds * sampling_rate - 1e-9))
    return np.asarray(signal)[start:end]


def resample_to_label_time(
    signal: np.ndarray,
    source_rate: float,
    target_rate: float,
    start_seconds: float,
    end_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate onto label-timeline timestamps over the source's supported range."""
    if source_rate <= 0 or target_rate <= 0 or start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Invalid rates or time interval")
    source = np.asarray(signal, dtype=float)
    if source.ndim == 1:
        source = source[:, None]
    source_times = np.arange(len(source), dtype=float) / source_rate
    target_times = np.arange(
        int(np.ceil(start_seconds * target_rate - 1e-9)),
        int(np.ceil(end_seconds * target_rate - 1e-9)),
        dtype=float,
    ) / target_rate
    result = np.full((len(target_times), source.shape[1]), np.nan)
    for column in range(source.shape[1]):
        valid = np.isfinite(source[:, column])
        if valid.sum() < 2:
            continue
        inside = (target_times >= source_times[valid][0]) & (target_times <= source_times[valid][-1])
        result[inside, column] = np.interp(
            target_times[inside], source_times[valid], source[valid, column]
        )
    return target_times, result.squeeze()
