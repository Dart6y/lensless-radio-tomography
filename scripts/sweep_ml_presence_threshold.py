#!/usr/bin/env python3
"""Sweep display-only ML presence thresholds without retraining models."""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


LABEL_EMPTY = "EMPTY"
LABEL_OCCUPIED = "OCCUPIED"
SWEEP_THRESHOLDS = (
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.98,
    0.99,
)
SWEEP_COLUMNS = [
    "threshold",
    "tp",
    "tn",
    "fp",
    "fn",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "false_occupied_rate",
    "false_empty_rate",
]
SELECTED_TABLE_COLUMNS = [
    "Threshold",
    "TP",
    "TN",
    "FP",
    "FN",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 score",
    "FP rate",
    "FN rate",
    "Reason selected",
]


def safe_ratio(numerator: int, denominator: int) -> float:
    """Return a finite ratio, using zero when the denominator is zero."""
    return float(numerator) / float(denominator) if denominator else 0.0


def evaluate_threshold(
    true_labels: Iterable[str],
    occupied_probabilities: Iterable[float],
    threshold: float,
) -> dict[str, Any]:
    """Calculate binary presence metrics for one display probability threshold."""
    threshold = float(threshold)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    labels = [str(label).strip().upper() for label in true_labels]
    probabilities = [float(value) for value in occupied_probabilities]
    if len(labels) != len(probabilities):
        raise ValueError("true_labels and occupied_probabilities must have the same length")
    if any(label not in (LABEL_EMPTY, LABEL_OCCUPIED) for label in labels):
        raise ValueError("true_labels must contain only EMPTY or OCCUPIED")
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in probabilities):
        raise ValueError("occupied_probabilities must be finite values between 0.0 and 1.0")

    predictions = [LABEL_OCCUPIED if value >= threshold else LABEL_EMPTY for value in probabilities]
    tp = sum(actual == LABEL_OCCUPIED and predicted == LABEL_OCCUPIED for actual, predicted in zip(labels, predictions))
    tn = sum(actual == LABEL_EMPTY and predicted == LABEL_EMPTY for actual, predicted in zip(labels, predictions))
    fp = sum(actual == LABEL_EMPTY and predicted == LABEL_OCCUPIED for actual, predicted in zip(labels, predictions))
    fn = sum(actual == LABEL_OCCUPIED and predicted == LABEL_EMPTY for actual, predicted in zip(labels, predictions))
    accuracy = safe_ratio(tp + tn, len(labels))
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    return {
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": safe_ratio(2 * precision * recall, precision + recall),
        "false_occupied_rate": safe_ratio(fp, fp + tn),
        "false_empty_rate": safe_ratio(fn, fn + tp),
    }


def select_threshold(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the requested conservative display threshold without altering predictions."""
    if not results:
        raise ValueError("results must not be empty")

    in_target = [result for result in results if 0.95 <= result["recall"] <= 0.99]
    if in_target:
        selected = min(
            in_target,
            key=lambda result: (
                result["false_occupied_rate"],
                -result["f1_score"],
                -result["threshold"],
            ),
        )
        return {
            "selection_status": "recall_inside_requested_range",
            "reason_selected": "Recall is within 95.00%-99.00%; selected lowest FP rate, then highest F1 score.",
            "selected": selected,
            "best_f1": max(results, key=lambda result: (result["f1_score"], -result["false_occupied_rate"])),
        }

    below_100 = [result for result in results if result["recall"] < 1.0]
    selected = min(
        below_100 or results,
        key=lambda result: (
            abs(0.99 - result["recall"]),
            result["false_occupied_rate"],
            -result["f1_score"],
            -result["threshold"],
        ),
    )
    return {
        "selection_status": "no_threshold_inside_requested_recall_range",
        "reason_selected": "No tested threshold produced recall within 95.00%-99.00%; selected closest honest threshold below 100% recall.",
        "selected": selected,
        "best_f1": max(results, key=lambda result: (result["f1_score"], -result["false_occupied_rate"])),
    }


def load_probability_evidence(
    model_dir: str | Path,
    dataset: str | Path | None = None,
) -> tuple[list[str], list[float], dict[str, Any]]:
    """Load saved probabilities when available, otherwise infer with the saved deployment model."""
    model_path = Path(model_dir)
    predictions_path = model_path / "predictions.csv"
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
        probability_column = next(
            (
                column
                for column in ("occupied_probability", "occupied_proba", "ml_presence_proba", "presence_occupied_proba")
                if column in predictions.columns
            ),
            None,
        )
        if probability_column and "true_label" in predictions.columns:
            presence_rows = predictions[predictions.get("model", "presence") == "presence"]
            return (
                presence_rows["true_label"].astype(str).tolist(),
                presence_rows[probability_column].astype(float).tolist(),
                {
                    "probability_source": str(predictions_path),
                    "evaluation_scope": "saved prediction probabilities",
                },
            )

    training_summary_path = model_path / "training_summary.json"
    training_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
    dataset_path = Path(dataset or training_summary["dataset"])
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path

    feature_columns_payload = json.loads((model_path / "feature_columns.json").read_text(encoding="utf-8"))
    feature_columns = feature_columns_payload["feature_columns"]
    dataset_rows = pd.read_csv(dataset_path)
    missing_columns = [column for column in feature_columns if column not in dataset_rows.columns]
    if missing_columns:
        raise ValueError("Dataset is missing model feature columns: " + ", ".join(missing_columns))
    if "label_binary" not in dataset_rows.columns:
        raise ValueError("Dataset must contain label_binary")

    presence_model = joblib.load(model_path / "presence_model.joblib")
    classes = [str(value) for value in presence_model.classes_]
    if LABEL_OCCUPIED not in classes:
        raise ValueError("Presence model does not expose an OCCUPIED class")
    occupied_index = classes.index(LABEL_OCCUPIED)
    features = dataset_rows[feature_columns].fillna(0.0).astype(float)
    probabilities = presence_model.predict_proba(features)[:, occupied_index]
    return (
        dataset_rows["label_binary"].astype(str).tolist(),
        [float(value) for value in probabilities],
        {
            "probability_source": str(model_path / "presence_model.joblib"),
            "dataset": str(dataset_path),
            "evaluation_scope": "saved deployment model inference on its full training dataset",
            "important_limitation": (
                "The saved deployment model was trained on all dataset rows after evaluation. "
                "This reporting-only sweep tunes display behaviour and does not estimate independent live deployment accuracy."
            ),
        },
    )


def percent(value: float) -> str:
    """Format a ratio as a report-ready percentage."""
    return f"{100.0 * float(value):.2f}%"


def selected_table_row(selected: dict[str, Any], reason: str) -> dict[str, Any]:
    """Build a single report-ready selected-threshold table row."""
    return {
        "Threshold": f"{selected['threshold']:.2f}",
        "TP": selected["tp"],
        "TN": selected["tn"],
        "FP": selected["fp"],
        "FN": selected["fn"],
        "Accuracy": percent(selected["accuracy"]),
        "Precision": percent(selected["precision"]),
        "Recall": percent(selected["recall"]),
        "F1 score": percent(selected["f1_score"]),
        "FP rate": percent(selected["false_occupied_rate"]),
        "FN rate": percent(selected["false_empty_rate"]),
        "Reason selected": reason,
    }


def write_selected_table_png(table_data: pd.DataFrame, output_path: Path) -> None:
    """Render a clean screenshot-ready table for the dissertation report."""
    display_data = table_data.copy()
    display_data["Reason selected"] = display_data["Reason selected"].map(
        lambda value: textwrap.fill(str(value), width=64)
    )

    fig, ax = plt.subplots(figsize=(16, 3.4), dpi=200)
    ax.axis("off")
    ax.set_title("Selected Binary ML Presence Display Threshold", fontsize=15, fontweight="bold", pad=14)
    table = ax.table(
        cellText=display_data.values,
        colLabels=display_data.columns,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.07, 0.045, 0.045, 0.045, 0.045, 0.075, 0.075, 0.075, 0.075, 0.07, 0.07, 0.36],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 2.6)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#B7C4CE")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white")
        if column == 11 and row > 0:
            cell.get_text().set_ha("left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_tradeoff_chart(results: list[dict[str, Any]], selected: dict[str, Any], output_path: Path) -> None:
    """Render recall and false-occupied-rate curves across tested thresholds."""
    thresholds = [result["threshold"] for result in results]
    recalls = [result["recall"] for result in results]
    fp_rates = [result["false_occupied_rate"] for result in results]

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=180)
    ax.plot(thresholds, recalls, marker="o", linewidth=2.0, label="Recall")
    ax.plot(thresholds, fp_rates, marker="s", linewidth=2.0, label="FP rate")
    ax.axvline(selected["threshold"], color="#7A1F1F", linestyle="--", linewidth=1.6, label="Selected threshold")
    ax.scatter(
        [selected["threshold"], selected["threshold"]],
        [selected["recall"], selected["false_occupied_rate"]],
        color="#7A1F1F",
        zorder=5,
    )
    ax.set_title("Binary ML Presence Threshold Trade-off")
    ax.set_xlabel("ML minimum presence probability threshold")
    ax.set_ylabel("Rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_sweep(
    model_dir: str | Path,
    output_dir: str | Path,
    dataset: str | Path | None = None,
) -> dict[str, Any]:
    """Run the reporting-only threshold sweep and write all report artifacts."""
    labels, probabilities, source_metadata = load_probability_evidence(model_dir, dataset=dataset)
    results = [evaluate_threshold(labels, probabilities, threshold) for threshold in SWEEP_THRESHOLDS]
    selection = select_threshold(results)
    selected = selection["selected"]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results, columns=SWEEP_COLUMNS).to_csv(output_path / "presence_threshold_sweep.csv", index=False)

    summary = {
        "purpose": "reporting-only ML presence display threshold sweep",
        "positive_class": LABEL_OCCUPIED,
        "thresholds_tested": list(SWEEP_THRESHOLDS),
        **source_metadata,
        **selection,
    }
    (output_path / "presence_threshold_sweep_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    table_data = pd.DataFrame(
        [selected_table_row(selected, selection["reason_selected"])],
        columns=SELECTED_TABLE_COLUMNS,
    )
    table_data.to_csv(output_path / "table_presence_threshold_selected.csv", index=False)
    write_selected_table_png(table_data, output_path / "table_presence_threshold_selected.png")
    write_tradeoff_chart(results, selected, output_path / "figure_presence_threshold_tradeoff.png")
    (output_path / "presence_threshold_live_recommendation.txt").write_text(
        f"--ml-min-presence-proba {selected['threshold']:.2f}\n\n"
        "This makes the ML display more conservative, reduces false occupied predictions, "
        "and may introduce a small number of false empty predictions if recall drops below 100%.\n",
        encoding="utf-8",
    )
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep binary ML presence display probability thresholds.")
    parser.add_argument("--model-dir", default="data/ml/models_improved_session_balanced")
    parser.add_argument("--dataset")
    parser.add_argument("--output-dir", default="data/report/ml_section_7_9")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = run_sweep(args.model_dir, args.output_dir, dataset=args.dataset)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
