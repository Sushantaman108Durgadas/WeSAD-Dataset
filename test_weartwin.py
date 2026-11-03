import numpy as np
import pandas as pd

from weartwin_features import calibration_baseline, peak_intervals, safe_stats, window_features


def test_safe_stats_preserves_missing_values():
    result = safe_stats(np.array([1.0, np.nan, 3.0]))
    assert result["mean"] == 2.0
    assert np.isclose(result["coverage"], 2.0 / 3.0)


def test_empty_stats_are_nan():
    result = safe_stats([np.nan, np.nan])
    assert np.isnan(result["mean"])
    assert result["coverage"] == 0.0


def test_slope_uses_seconds():
    result = safe_stats(np.arange(4, dtype=float), sample_rate=2.0)
    assert result["slope"] == 2.0


def test_calibration_baseline_does_not_require_labels():
    bvp = np.sin(2 * np.pi * 1.2 * np.arange(64 * 60) / 64)
    eda = np.full(4 * 60, 0.5)
    temp = np.full(4 * 60, 32.0)
    baseline = calibration_baseline(bvp, eda, temp, 60)
    assert baseline["baseline_eda"] == 0.5
    assert baseline["baseline_temp"] == 32.0
    assert baseline["baseline_hr"] > 0


def test_synthetic_bvp_produces_prv_features():
    fs = 64.0
    t = np.arange(640) / fs
    bvp = 100 + 10 * np.sin(2 * np.pi * 1.2 * t)
    acc = np.column_stack([np.zeros(len(t)), np.zeros(len(t)), np.ones(len(t))])
    features = window_features(acc, bvp, np.ones(40), np.ones(40) * 30, 10.0)
    assert "ppi_count" in features
    assert features["acc_magnitude_mean"] == 1.0
    assert 0 <= features["eda_coverage"] <= 1


def test_peak_interval_is_reproducible():
    fs = 64.0
    t = np.arange(1280) / fs
    pulse = np.sin(2 * np.pi * 1.5 * t)
    ppi, count = peak_intervals(pulse, fs)
    assert len(ppi) > 1
    assert count > 1
    assert np.all((ppi >= 0.3) & (ppi <= 1.5))
