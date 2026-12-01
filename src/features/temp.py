"""Skin-temperature window summaries."""

from __future__ import annotations

import numpy as np


def extract_temp_features(temp: np.ndarray, sampling_rate: float, include_slope: bool = True) -> dict[str, float]:
    values = np.asarray(temp, dtype=float).reshape(-1)
    valid = np.isfinite(values)
    if not valid.any():
        result = {"mean": float("nan")}
        if include_slope:
            result["slope_per_s"] = float("nan")
        return result
    result = {"mean": float(np.mean(values[valid]))}
    if include_slope:
        times = np.arange(len(values), dtype=float)[valid] / sampling_rate
        result["slope_per_s"] = (
            float(np.polyfit(times, values[valid], 1)[0]) if len(times) > 1 else float("nan")
        )
    return result
