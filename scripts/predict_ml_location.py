"""Run saved RSSI ML models on a dataset CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from host.ml.cell_mapping import manhattan_cell_distance
from host.ml.features import finite_float
from scripts.train_ml_models import LABEL_OCCUPIED, _load_ml_dependencies


def predict_ml_location(dataset: str | Path, model_dir: str | Path, output: str | Path) -> list[dict[str, Any]]:
    """Write per-window ML predictions to CSV."""
    deps = _load_ml_dependencies()
    model_path = Path(model_dir)
    presence_model = deps["joblib"].load(model_path / "presence_model.joblib")
    location_model = deps["joblib"].load(model_path / "location_model.joblib")
    feature_columns = json.loads((model_path / "feature_columns.json").read_text(encoding="utf-8"))["feature_columns"]

    rows = _load_rows(dataset)
    predictions: list[dict[str, Any]] = []
    for row in rows:
        features = [[finite_float(row.get(column, 0.0)) for column in feature_columns]]
        pred_presence = str(presence_model.predict(features)[0])
        pred_presence_proba = _predicted_probability(presence_model, features, pred_presence)

        pred_cell = ""
        pred_cell_proba = ""
        manhattan_error = ""
        if pred_presence == LABEL_OCCUPIED:
            pred_cell_value = int(location_model.predict(features)[0])
            pred_cell = pred_cell_value
            pred_cell_proba = _predicted_probability(location_model, features, pred_cell_value)
            true_cell = row.get("label_cell") or ""
            if true_cell:
                manhattan_error = manhattan_cell_distance(true_cell, pred_cell_value)

        predictions.append(
            {
                "session_id": row.get("session_id", ""),
                "window_start": row.get("window_start", ""),
                "true_label": row.get("label_binary", ""),
                "pred_presence": pred_presence,
                "pred_presence_proba": pred_presence_proba,
                "pred_cell": pred_cell,
                "pred_cell_proba": pred_cell_proba,
                "true_cell": row.get("label_cell", ""),
                "manhattan_error": manhattan_error,
            }
        )

    _write_predictions(output, predictions)
    return predictions


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict presence and occupied cell using saved RSSI ML models.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    predictions = predict_ml_location(args.dataset, args.model_dir, args.output)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


def _load_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _predicted_probability(model: Any, features: list[list[float]], predicted_class: Any) -> float:
    if not hasattr(model, "predict_proba"):
        return 0.0
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    if predicted_class not in classes:
        predicted_class = str(predicted_class)
    try:
        index = classes.index(predicted_class)
    except ValueError:
        return float(max(probabilities))
    return float(probabilities[index])


def _write_predictions(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "session_id",
        "window_start",
        "true_label",
        "pred_presence",
        "pred_presence_proba",
        "pred_cell",
        "pred_cell_proba",
        "true_cell",
        "manhattan_error",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
