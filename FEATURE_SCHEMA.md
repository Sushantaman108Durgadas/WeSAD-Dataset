# WearTwin WESAD feature schema

Each row represents one configurable subject-local window (60 seconds by default). Feature extraction starts from the original `S*/S*.pkl` archive, not from the previously generated one-second CSV. Labels 1–4 are the WESAD conditions. Labels 0 and 5–7 are excluded.

## Window and target fields

- `subject_id`: source WESAD subject. Never passed to the classifier.
- `window_start_s`, `window_end_s`: elapsed second within the subject. Never passed to the classifier.
- `label`: 1 baseline, 2 stress, 3 amusement, 4 meditation. Used only as the target.
- `label_purity`: fraction of the 700 Hz label samples in the window represented by the selected label. Windows below 0.80 are excluded.

## PPG / pulse features

- `bvp_mean/std/min/p25/median/p75/max/range/slope/coverage`: raw 64 Hz BVP waveform statistics. Units are Empatica device units, not mmHg or a calibrated pressure unit.
- `bvp_abs_change`: last minus first finite BVP sample in the window.
- `bvp_peak_count`: number of local maxima found after simple detrending.
- `ppi_count`, `prv_count`: artifact-screened inter-pulse intervals retained between 300 and 1500 ms, with additional ±50% median screening.
- `ppi_mean_s`: mean inter-pulse interval.
- `hr_bvp_bpm = 60 / mean(PPI)`; pulse-derived estimate, not a separate Empatica HR channel.
- `prv_rmssd_ms`: root mean square of successive PPI differences, in milliseconds.
- `prv_sdnn_ms`: standard deviation of PPI intervals, in milliseconds.
- `prv_median_ms`: median PPI interval, in milliseconds.

PPG-derived PRV is not equivalent to ECG-derived HRV. The peak detector is intentionally conservative, but no clinical validation is claimed.

## Accelerometer features

ACC is 32 Hz in the WESAD wrist archive. The raw Empatica units are device counts divided by 64. Convert to g only when device conversion is explicitly applied.

- `acc_{x,y,z}_mean/std/min/p25/median/p75/max/range/slope/coverage`: per-axis summaries.
- `acc_magnitude_*`: mean, variability, quantiles, range, slope and coverage of `sqrt(x²+y²+z²)`.
- `acc_magnitude_rms`: root mean square magnitude.
- `acc_magnitude_dynamic_rms`: RMS of magnitude after subtracting its window median, as a simple motion-intensity summary.
- `acc_energy`: mean squared magnitude.
- `acc_xy_corr`, `acc_xz_corr`, `acc_yz_corr`: Pearson correlations between axes.
- `acc_jerk_rms`: root mean square of consecutive magnitude changes multiplied by 32 Hz.

## EDA and temperature

EDA is 4 Hz and is stored in microsiemens. TEMP is 4 Hz in degrees Celsius.

- `eda_*`, `temp_*`: mean, standard deviation, minimum, quartiles, median, maximum, range, slope and valid-sample coverage.
- `eda_abs_change`, `temp_abs_change`: last minus first finite sample in the window.
- `eda_temp_corr`: within-window correlation.
- `acc_eda_corr`: accelerometer magnitude and EDA correlation.

Tonic/phasic EDA decomposition is intentionally not claimed: no validated decomposition is performed in this implementation.

## Baseline and rolling features

- `baseline_eda`, `baseline_temp`, `baseline_hr`: median of the first 60 seconds of sensor data, independent of WESAD labels.
- `delta_eda`, `delta_temp`, `delta_hr`: current minus subject baseline.
- `rel_hr`: HR change divided by baseline HR.
- `baseline_prv_rmssd_ms`: PRV RMSSD from the same initial calibration period.
- `log_rel_prv_rmssd`: `log(clipped(PRV_RMSSD / baseline_PRV_RMSSD, 0.25, 4))`.
- `roll3_*`, `roll6_*`: previous three/six-window mean and standard deviation. These rolling summaries never include the current window and reset by subject extraction.

## Cross-sensor features

- `acc_eda_corr`: movement magnitude and EDA correlation.
- `eda_temp_corr`: EDA and skin temperature correlation.

## Explicitly unavailable

- Respiration rate
- SpO₂
- Humidity
- Ambient temperature
- Core body temperature
- ECG-derived HRV
- Validated soldier readiness score
- Per-clinical-grade diagnosis or risk label

No such values are fabricated.
