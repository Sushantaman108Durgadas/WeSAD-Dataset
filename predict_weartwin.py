#!/usr/bin/env python3
"""Predict a WearTwin state from already engineered feature rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    frame = pd.read_csv(args.input)
    if not {"window_start_s", "window_end_s"}.issubset(frame.columns):
        parser.error("Input must include window_start_s and window_end_s")
    durations = (
        frame["window_end_s"] - frame["window_start_s"]
    ).dropna().unique()
    if (
        len(durations) != 1
        or not pd.notna(artifact.get("window_seconds"))
        or abs(float(durations[0]) - artifact["window_seconds"]) > 1e-6
    ):
        parser.error(
            f"Input window size must match the model's "
            f"{artifact.get('window_seconds')} second windows"
        )
    missing = set(artifact["feature_columns"]).difference(frame.columns)
    if missing:
        parser.error(f"Missing model features: {sorted(missing)}")

    model = artifact["pipeline"]
    features = frame[artifact["feature_columns"]]
    prediction = model.predict(features)
    probabilities = model.predict_proba(features)
    class_names = artifact["class_names"]
    output = frame.copy()
    output["predicted_label"] = prediction
    output["predicted_state"] = [class_names[int(value)] for value in prediction]
    for index, model_class in enumerate(model.classes_):
        output[f"prob_{class_names[int(model_class)]}"] = probabilities[:, index]
    output.to_csv(args.output, index=False)
    print(json.dumps({
        "rows": len(output),
        "state_counts": output["predicted_state"].value_counts().to_dict(),
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
