# WearTwin WESAD pipeline

## Native-rate stress/arousal research pipeline

The reproducible pipeline in `src\` extracts physiological features from the
original WESAD subject pickle files and evaluates subject-held-out models. It
estimates **laboratory stress/arousal conditions only**. It does not estimate
fatigue, heat strain, thermal risk, soldier readiness, or operational fitness.
No result from WESAD alone validates those capabilities.

The native acquisition rates in the official WESAD readme (`wesad_readme.pdf`)
are represented explicitly in `src\data_loading.py`:

| Stream | Sampling rate |
|---|---:|
| Chest ECG, respiration, EDA, EMG, temperature, ACC | 700 Hz |
| Wrist BVP | 64 Hz |
| Wrist ACC | 32 Hz |
| Wrist EDA, temperature | 4 Hz |
| WESAD labels | 700 Hz |

Pickle streams are represented on elapsed-time axes derived from these native
rates and aligned to the 700 Hz label clock; each window is sliced by elapsed
time, not by sharing row indices across devices. The pickle format does not
provide independent per-sensor wall-clock timestamps, so this alignment
assumes the documented common recording origin. PTT is disabled unless the
operator explicitly enables it. Native-rate samples are retained for
filtering/feature extraction rather than upsampled to create artificial
measurements.

### Run commands

Install the declared dependencies and extract the 60-second/30-second-step
feature table:

```powershell
if (-not (Test-Path .\.venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m src.windowing --data-root . --config configs\default.yaml --output results\features.csv
if ($LASTEXITCODE -ne 0) { throw "Feature extraction failed; fix that error before evaluating." }
& .\.venv\Scripts\python.exe -m src.evaluate --input results\features.csv --config configs\default.yaml --output results
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed." }
```

The full evaluation requires the original pickle files for all 15 subjects
S2-S17 excluding S12, arranged as `S2\S2.pkl`, `S3\S3.pkl`, and so on. They are
not bundled in this repository. For the hardware-feasible configuration
(ECG/RESP/PPG/TEMP/ACC only, with EDA disabled), use:

```powershell
& .\.venv\Scripts\python.exe -m src.windowing --data-root . --config configs\hardware.yaml --output results\hardware_features.csv
if ($LASTEXITCODE -ne 0) { throw "Hardware feature extraction failed; fix that error before evaluating." }
& .\.venv\Scripts\python.exe -m src.evaluate --input results\hardware_features.csv --config configs\hardware.yaml --output results\hardware
if ($LASTEXITCODE -ne 0) { throw "Hardware evaluation failed." }
```

The default configuration evaluates four-class, stress-vs-non-stress, and
three-class labels; majority, single-feature threshold, logistic regression,
HistGradientBoosting, random forest, and a small MLP; and fused, single-device,
sensor-removal, rolling-removal, temperature-removal, and hardware-feasible
feature sets. Nested grouped inner folds select model hyperparameters; each
outer fold holds out one whole subject. The final model refit on all available
subjects is configured as Random Forest; its training fit is not the LOSO
performance estimate. The shuffled-label sanity run is configured by
`sanity_permutations`.

### Train using only S9

For a subject-specific model, extract only S9 and fit the configured final
classifier. This does **not** run subject-independent evaluation or report
performance metrics:

```powershell
& .\.venv\Scripts\python.exe -m src.windowing --data-root . --subjects S9 --config configs\default.yaml --output results\S9_features.csv
if ($LASTEXITCODE -ne 0) { throw "S9 feature extraction failed." }

& .\.venv\Scripts\python.exe -m src.evaluate --train-only --input results\S9_features.csv --config configs\default.yaml --output results\S9_model
if ($LASTEXITCODE -ne 0) { throw "S9 model training failed." }
```

The model is saved as `results\S9_model\final_model.joblib`, with class counts
and an explicit no-evaluation limitation report. A single participant can
support a subject-specific training fit, but not a claim about performance on
new people.

### Test the S9 model on S2

If you have the official `S2\S2.pkl` archive, extract both subjects using the
same configuration, then evaluate the saved S9 model on S2 only:

```powershell
& .\.venv\Scripts\python.exe -m src.windowing --data-root . --subjects S9 S2 --config configs\default.yaml --output results\S9_S2_features.csv
if ($LASTEXITCODE -ne 0) { throw "Feature extraction failed." }

& .\.venv\Scripts\python.exe -m src.evaluate --input results\S9_S2_features.csv --config configs\default.yaml --test-model results\S9_model\final_model.joblib --test-subject S2 --output results\S9_to_S2_test
if ($LASTEXITCODE -ne 0) { throw "External test failed." }
```

This mode loads the saved S9 artifact, verifies S2 was not among its training
subjects, and uses S2 labels only to calculate test metrics. It writes metrics,
per-window predictions, and a confusion matrix under `results\S9_to_S2_test`.
This is a one-subject external check, not a population-level validation. The
standard evaluation mode still requires all 15 subjects for nested LOSO.

Results include per-subject metric CSVs, per-class recall, confusion-matrix
CSVs/plots, summary metrics with t-based 95% confidence intervals over subjects,
run logs, configuration and package versions, a markdown report, and a final
serialized pipeline. The report states dataset limitations. Results must be
interpreted as lab stress/arousal detection on 15 participants, not validated
fatigue/thermal/readiness performance.

For a concise Random Forest-only LOSO run on the fused four-class task, reuse
the extracted feature table and run:

```powershell
& .\.venv\Scripts\python.exe -m src.evaluate --input results\loso_features.csv --config configs\loso_rf_concise.yaml --output results\loso_rf_concise
if ($LASTEXITCODE -ne 0) { throw "Focused Random Forest LOSO failed." }
```

This uses outer leave-one-subject-out evaluation with Random Forest's fixed
configured parameters and no inner tuning. It omits the other feature
ablations and target tasks. The default configuration retains nested
hyperparameter tuning for the full comparison.

Feature switches and window options are in `configs\*.yaml`. Supported windows
are 30, 60, and 120 seconds; the default is 60 seconds with a 30-second step and
minimum 0.8 label purity. The default rolling feature uses only the prior
window, is explicitly allowed to span condition boundaries, and is compared
against the `no_rolling` ablation. It never uses the current/future window.
`normalization: subject_baseline` enables baseline
normalization fit only on baseline-label windows within the current training
fold. Unseen held-out subjects remain unnormalized rather than using their
labels or future observations. `normalization: none` is the reproducible
default.

Run the focused tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

The historical exploratory scripts below remain available, but their results
are separate from the native-rate nested-evaluation pipeline described above.

This project builds reproducible wrist-sensor windows from the WESAD subject pickle files and trains a subject-wise state classifier. Sixty-second windows are the current default because they performed better than 10- and 30-second windows in the workspace's exploratory subject-wise comparison.

## Scientific scope

The WESAD labels are:

- 1 = baseline
- 2 = stress
- 3 = amusement
- 4 = meditation

The raw label stream also contains label 0 (undefined/no condition) and labels 5–7 (transition/other intervals). Those values are excluded. A window is retained only when at least 80% of its 700 Hz label samples belong to one of labels 1–4. This purity rule and no-use of label-derived values in the feature matrix avoid ambiguous training samples.

The classifier estimates one of those four documented conditions. It does **not** output a validated soldier-readiness score. A transparent readiness heuristic or future readiness regressor should require a separately validated target.

## Expected workspace

Place the original WESAD archives under `S2/S2.pkl`, `S3/S3.pkl`, …, `S17/S17.pkl`. Each archive must contain `signal/wrist/{ACC,BVP,EDA,TEMP}` and `label` at 700 Hz.

Only S2 and S9 have separate `S*_E4_Data` CSVs in this workspace. Existing `combined.csv` files were produced by an older synchronizer and are unsuitable for labeling or high-frequency PPG processing. The `.pkl`-based pipeline preserves native 64 Hz BVP and 32 Hz accelerometer samples.

## Synchronize E4 exports

To create a time-aligned CSV from an E4 export folder:

```powershell
.\.venv\Scripts\python.exe .\synchronize_wesad.py --subject .\S9\S9_E4_Data --output .\S9\S9_E4_Data\combined_64hz.csv
```

The script reads each sensor's start timestamp and sample rate from its CSV header, then linearly interpolates continuous sensor channels onto a shared 64 Hz timeline. It only outputs the time range covered by every sensor stream it successfully reads. Upsampling (for example, ACC from 32 Hz to 64 Hz) creates interpolated values, not additional measurements or information. IBI values remain sparse in `IBI_s` rather than being interpolated. `tags.csv` contains Unix timestamps for physical button presses, not sensor readings or WESAD condition labels, so it is intentionally omitted from the combined sensor output. WESAD condition labels come from the subject pickle's `label` stream.

## 34-feature pipeline and grouped HGB evaluation

Build window features without modifying `combined.csv`:

```powershell
.\.venv\Scripts\python.exe -m feature_engineering.build_dataset --input .\S9\S9_E4_Data\combined.csv --output .\output\processed_34_features.csv
```

Defaults follow the existing WearTwin architecture: non-overlapping 60-second windows, a label-independent 600-second personal baseline, and 6.4 ACC counts as the movement threshold (0.1 g because raw E4 ACC counts are 1/64 g). You can change them with `--window-seconds`, `--baseline-seconds`, and `--activity-threshold`. Timestamp rows are sorted; invalid timestamps are discarded, duplicate timestamps are combined by channel mean, ACC readings outside the sensor's +/-2 g range and nonpositive HR/IBI or negative EDA are marked missing. Sensor dropouts remain missing and are never interpolated or forward-filled. Windows with some valid sensor measurement are retained. The timestamp columns in each output row are the original timestamps of the last observation in that window, so they represent when the window's features are available. `session_id` is metadata for grouped evaluation, not a feature.

The output contains exactly these 34 model features:

```text
acc_x_mean, acc_y_mean, acc_z_mean, acc_mag_mean, acc_mag_std,
bvp_mean, bvp_std, eda_mean, eda_std, hr_mean, hr_std, temp_mean,
temp_std, ibi_mean, ibi_std, hr_from_ibi,
hr_dev, ibi_dev, eda_dev, temp_dev, acc_mag_dev,
hr_mean_3m, hr_mean_10m, ibi_mean_3m, ibi_mean_10m,
eda_mean_3m, eda_mean_10m, temp_mean_3m, temp_mean_10m,
hr_slope_3m, ibi_slope_3m, eda_slope_3m, temp_slope_3m,
active_min_10m
```

Axis, BVP, EDA, HR, temperature, and IBI means/stds are calculated from finite samples in each window (sample standard deviation); `acc_mag` is `sqrt(ACC_X^2 + ACC_Y^2 + ACC_Z^2)`. `hr_from_ibi` is the mean of `60 / IBI_s` for positive finite intervals. Deviations subtract each channel's median over its valid observations in the recording's initial 10 minutes; acceleration uses the same magnitude formula. The 3- and 10-minute means are time-based trailing means of window measurements and include the current window. The four slopes are least-squares rates of change per second over available trailing 3-minute window means. `active_min_10m` sums observed sample durations where `abs(acc_mag - 64) > threshold`; durations across dropouts are capped at 1.5 times the median sample interval, so missing periods are not counted as activity. ACC magnitude and threshold are in raw 1/64 g counts.

To add labels, provide a genuine label CSV whose `timestamp_s` uses the same elapsed-time origin as the sensor recording and whose `target` values are the real labels:

```powershell
.\.venv\Scripts\python.exe -m feature_engineering.build_dataset --input .\S9\S9_E4_Data\combined.csv --labels .\path\to\timestamped_labels.csv --output .\output\processed_34_features.csv
```

Each feature window receives its majority label only when at least 80% of its timestamped label samples agree; otherwise `target` is missing. No labels are inferred from `tags.csv`. Although the WESAD subject pickle contains genuine labels (S9 has 5,223 seconds at 700 Hz), the separate E4 CSV timeline is about 6,218 seconds and this workspace provides no verified timestamp mapping between those sources. The pipeline therefore does not automatically attach the pickle labels to E4 rows.

After combining labeled feature outputs from at least three independently identified sessions/subjects, run grouped training:

```powershell
.\.venv\Scripts\python.exe -m mlprocessing.train_eval --input .\output\processed_34_features.csv --output .\output
```

The trainer requires a genuine `target` and `session_id` (or another group column supplied with `--group-column`), and stops if labels or enough groups are unavailable. It reserves whole groups for train/validation/test, calculates macro-F1 permutation importance on validation data, saves all 34 ranks and a plot, and compares an all-feature HGB model to a top-eight HGB model on the same held-out test groups. The ranking is interpretation, not feature selection; the initial model always uses all 34 features. HGB uses the requested configuration, handles missing feature values natively, and does not use a scaler. Evaluation outputs are created only when genuine labels and valid grouped splits are supplied.

## 1. Extract features

```powershell
.\.venv\Scripts\python.exe .\weartwin_features.py --data-root . --window 60 --purity 0.8 --baseline-seconds 60 --output .\artifacts\wesad_features_60s.csv
```

Extract one subject:

```powershell
.\.venv\Scripts\python.exe .\weartwin_features.py --data-root . --subjects S9 --window 60 --output .\artifacts\S9_features_60s.csv
```

The native sampling rates are 32 Hz ACC, 64 Hz BVP, 4 Hz EDA and 4 Hz TEMP. IBI in the E4 CSV is event based and is not converted to a uniform or per-beat waveform in this pipeline. A label-independent first 60 seconds of sensor data is used for calibration by default. Change it with `--baseline-seconds`.

## 2. Train and evaluate

```powershell
.\.venv\Scripts\python.exe .\train_weartwin_model.py --input .\artifacts\wesad_features_60s.csv --output .\artifacts\model --model hist_gradient_boosting
```

Evaluation uses Leave-One-Group-Out with `subject_id` as the group. Every window of a held-out subject remains outside that fold's training data. The script compares logistic regression, `HistGradientBoostingClassifier`, and a scaled `MLPClassifier` (128/64 hidden units). Select the saved model with `--model hist_gradient_boosting`, `--model logistic_baseline`, or `--model mlp`. The MLP uses median imputation, standardization, Adam, and a fixed 500-iteration budget without random-window early stopping. The cross-validation scores are for comparison and must not be used as a final external validation estimate after repeated model/feature changes.

### 30-second window experiment

Build and evaluate the 30-second WESAD pipeline without replacing the existing window-size outputs:

```powershell
.\.venv\Scripts\python.exe .\weartwin_features.py --data-root . --window 30 --purity 0.8 --baseline-seconds 60 --output .\artifacts\wesad_features_30s.csv
.\.venv\Scripts\python.exe .\train_weartwin_model.py --input .\artifacts\wesad_features_30s.csv --output .\artifacts\model_30s_all_models --model mlp
```

The current 30-second dataset contains 1,452 labeled windows from 15 subjects. Leave-One-Subject-Out results from the same feature file and folds:

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| HistGradientBoosting | 0.698 | 0.598 | 0.587 |
| Logistic regression | 0.643 | 0.593 | 0.592 |
| MLP (128, 64) | 0.636 | 0.563 | 0.559 |

The MLP did not outperform the simpler models on balanced accuracy or macro-F1. Amusement remains the weakest class: recall was 0.073 for HGB, 0.253 for logistic regression, and 0.107 for MLP. The run saves the selected MLP and all comparisons under `artifacts/model_30s_all_models`; `evaluation.json` contains per-class and fold results, and each model has a confusion-matrix plot. Treat these repeated WESAD cross-validation results as exploratory, not an independent external validation.

The same Leave-One-Subject-Out evaluation was also run for 10-, 30-, and 60-second feature windows:

| Window | Model | Accuracy | Balanced accuracy | Macro-F1 |
|---:|---|---:|---:|---:|
| 10 s | HGB | 0.654 | 0.548 | 0.540 |
| 10 s | Logistic regression | 0.593 | 0.551 | 0.549 |
| 10 s | MLP | 0.604 | 0.527 | 0.527 |
| 30 s | HGB | 0.698 | 0.598 | 0.587 |
| 30 s | Logistic regression | 0.643 | 0.593 | 0.592 |
| 30 s | MLP | 0.636 | 0.563 | 0.559 |
| 60 s | HGB | 0.750 | 0.653 | 0.649 |
| 60 s | Logistic regression | 0.712 | 0.659 | 0.659 |
| 60 s | MLP | 0.688 | 0.600 | 0.596 |

For four-class performance, logistic regression had the best macro-F1 and balanced accuracy at 60 seconds; HGB had the best raw accuracy. Amusement remains a limitation even at 60 seconds (recall: HGB 0.143, logistic regression 0.333, MLP 0.095). Longer windows yield fewer, slower predictions (704 labeled windows at 60 seconds versus 1,452 at 30 seconds and 4,439 at 10 seconds). These are exploratory comparisons on the same subjects and data used during model/window experimentation, not a held-out external validation.

Outputs:

- `evaluation.json`: overall and fold-level metrics
- `*_subject_metrics.csv`: subject holdout metrics
- `*_confusion_matrix.png`: held-subject confusion matrices
- `wearTwin_model.joblib`: serialized preprocessing/model pipeline (stores the required window duration)
- `feature_schema.txt`: exact ordered model features

## 3. Predict

The input must contain the engineered feature columns. Timestamps, subject ID and labels are not used as model inputs.

```powershell
.\.venv\Scripts\python.exe .\predict_weartwin.py --model .\artifacts\model\wearTwin_model.joblib --input .\artifacts\S9_features_60s.csv --output .\artifacts\S9_predictions.csv
```

The output includes a predicted state and one probability per class.

## Baseline and rolling rules

- Baseline features use a fixed initial sensor calibration period (60 seconds by default), without consulting labels.
- Rolling means and standard deviations use prior windows only.
- Histories reset for every subject.
- No timestamps, subject ID, target, label purity or label-derived proxy is used as a predictor.

## Feature rationale

See `FEATURE_SCHEMA.md` for formulas, units and the rationale for each feature family.
In exploratory leave-one-subject-out runs, HGB yielded balanced accuracy/macro-F1 of 0.548/0.540 with 10-second windows, 0.598/0.587 with 30-second windows, and 0.653/0.649 with 60-second windows. These scores are from the same dataset used to select the window size, not an independent final estimate. Four-class amusement recognition remains weak; inspect per-class recall in `evaluation.json`.

## Tests

Run:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q test_weartwin.py
```

The unit tests cover finite/missing statistics, PPG interval validity and acceleration magnitude. They do not replace physiological validation of the PPG detector.

## Known limitations

- PPG-derived pulse-rate variability is not equivalent to ECG-derived HRV.
- Peak detection is a screening step, not a clinical beat detector.
- Wrist BVP alone cannot estimate SpO₂ or respiration; those features are deliberately unavailable.
- TEMP is wrist skin temperature, not core body temperature.
- EDA is basic tonic-window summary only; no clinical phasic decomposition is claimed.
- The dataset has no scientifically validated soldier-readiness ground truth.
- Better subject transfer requires a dedicated, held-out external soldier population, wearable placement matching and sensor calibration.
