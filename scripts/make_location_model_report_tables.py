"""Generate report-ready tables for the optional occupied-cell ML model."""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from host.ml.cell_mapping import cell_to_row_col, manhattan_cell_distance, row_col_to_cell


DATASET_PATH = ROOT / "data" / "ml" / "spunnn_ml_dataset_improved.csv"
MODEL_DIR = ROOT / "data" / "ml" / "models_improved_session_balanced"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_METRICS_PATH = MODEL_DIR / "random_split_metrics.json"
SESSION_METRICS_PATH = MODEL_DIR / "session_split_metrics.json"
LOCATION_CONFUSION_MATRIX_PATH = MODEL_DIR / "location_confusion_matrix.csv"
STABILITY_SWEEP_PATH = ROOT / "data" / "frames" / "ml_stability_threshold_sweep.csv"
STABILITY_SUMMARY_PATH = ROOT / "data" / "frames" / "ml_stability_threshold_sweep_summary.json"
PRACTICAL_SUMMARY_PATH = ROOT / "data" / "frames" / "ml_stability_static_cells_practical_summary.json"
MANIFEST_PATH = ROOT / "data" / "ml" / "ml_manifest_spunnn_draft.csv"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"
OUTPUT_DIR = ROOT / "data" / "report" / "ml_section_7_9"

SUMMARY_CSV = OUTPUT_DIR / "table_location_model_summary.csv"
SUMMARY_PNG = OUTPUT_DIR / "table_location_model_summary.png"
PER_CELL_CSV = OUTPUT_DIR / "table_location_per_cell_display.csv"
PER_CELL_PNG = OUTPUT_DIR / "table_location_per_cell_display.png"
SPLIT_CSV = OUTPUT_DIR / "table_location_split_explanation.csv"
SPLIT_PNG = OUTPUT_DIR / "table_location_split_explanation.png"
BALANCED_METRICS_CSV = OUTPUT_DIR / "table_location_model_balanced_metrics.csv"
BALANCED_METRICS_PNG = OUTPUT_DIR / "table_location_model_balanced_metrics.png"
CELL_SUPPORT_CSV = OUTPUT_DIR / "table_location_cell_support.csv"
CELL_SUPPORT_PNG = OUTPUT_DIR / "table_location_cell_support.png"
REPORTING_NOTES_PATH = OUTPUT_DIR / "location_model_reporting_notes.txt"
BALANCED_EVALUATION_JSON = OUTPUT_DIR / "location_model_balanced_evaluation_summary.json"
RESULTS_CSV = OUTPUT_DIR / "table_location_model_results.csv"
RESULTS_PNG = OUTPUT_DIR / "table_location_model_results.png"
PER_CELL_ACCURACY_CSV = OUTPUT_DIR / "table_location_per_cell_accuracy.csv"
PER_CELL_ACCURACY_PNG = OUTPUT_DIR / "table_location_per_cell_accuracy.png"
COMPACT_SUMMARY_CSV = OUTPUT_DIR / "table_location_model_summary_compact.csv"
COMPACT_SUMMARY_PNG = OUTPUT_DIR / "table_location_model_summary_compact.png"
WHOLE_SESSION_LIMITATION_PATH = OUTPUT_DIR / "location_whole_session_limitation.txt"
CAPTIONS_PATH = OUTPUT_DIR / "location_table_captions.txt"


def load_json(path: Path) -> dict[str, Any]:
    """Load one JSON object."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def format_percent(value: Any) -> str:
    """Format a ratio as a percentage, preserving unavailable values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{100.0 * number:.2f}%" if math.isfinite(number) else "N/A"


def occupied_dataset_rows(dataset: pd.DataFrame) -> pd.DataFrame:
    """Return occupied rows from the improved ML dataset."""
    if "label_binary" not in dataset.columns:
        raise ValueError("Dataset must contain label_binary")
    return dataset[dataset["label_binary"].astype(str).str.strip().str.upper() == "OCCUPIED"]


def occupied_target_classes(dataset: pd.DataFrame) -> list[int]:
    """Return sorted occupied-cell target labels found in the dataset."""
    occupied = occupied_dataset_rows(dataset)
    if "label_cell" not in occupied.columns:
        return []
    labels = pd.to_numeric(occupied["label_cell"], errors="coerce").dropna()
    return sorted({int(value) for value in labels})


def load_feature_columns(path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    """Load the persisted training feature order."""
    payload = load_json(path)
    columns = payload.get("feature_columns")
    if not isinstance(columns, list) or not columns or not all(isinstance(column, str) for column in columns):
        raise ValueError(f"{path} must contain a non-empty string list named feature_columns")
    return columns


def stratified_occupied_split(
    dataset: pd.DataFrame,
    test_size: float = 0.30,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split occupied windows by cell while retaining every class in train and test."""
    occupied = occupied_dataset_rows(dataset).copy()
    occupied["label_cell"] = pd.to_numeric(occupied["label_cell"], errors="raise").astype(int)
    counts = occupied["label_cell"].value_counts()
    if len(counts) < 2 or any(int(count) < 2 for count in counts):
        raise ValueError("Each occupied cell requires at least two windows for a stratified train/test split")
    train, test = train_test_split(
        occupied,
        test_size=float(test_size),
        random_state=int(random_seed),
        stratify=occupied["label_cell"],
    )
    expected = set(counts.index)
    if set(train["label_cell"]) != expected or set(test["label_cell"]) != expected:
        raise ValueError("Stratified occupied split must preserve every cell label in both train and test")
    return train.copy(), test.copy()


def balance_training_fold(
    train: pd.DataFrame,
    label_column: str = "label_cell",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Undersample only the training fold to the smallest occupied-cell class."""
    grouped = list(train.groupby(label_column, sort=True))
    if not grouped:
        raise ValueError("Training fold is empty")
    target = min(len(group) for _label, group in grouped)
    balanced = [
        group.sample(n=target, random_state=int(random_seed) + int(label))
        for label, group in grouped
    ]
    return pd.concat(balanced).sample(frac=1.0, random_state=int(random_seed)).reset_index(drop=True)


def _feature_matrix(rows: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    missing = [column for column in feature_columns if column not in rows.columns]
    if missing:
        raise ValueError("Dataset is missing model feature columns: " + ", ".join(missing))
    return rows[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def location_prediction_metrics(
    truth: list[int],
    predictions: list[int],
    probabilities: Any | None = None,
    probability_classes: list[int] | None = None,
    dataset_support: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Calculate occupied-cell metrics, including per-cell support and Manhattan error."""
    if len(truth) != len(predictions):
        raise ValueError("truth and predictions must have the same length")
    distances = [manhattan_cell_distance(actual, predicted) for actual, predicted in zip(truth, predictions)]
    labels = sorted(set(truth))
    per_cell = {}
    for label in labels:
        selected = [
            (predicted, distance)
            for actual, predicted, distance in zip(truth, predictions, distances)
            if actual == label
        ]
        support = len(selected)
        exact_correct = sum(predicted == label for predicted, _distance in selected)
        adjacent_correct = sum(distance <= 1 for _predicted, distance in selected)
        per_cell[str(label)] = {
            "dataset_windows": int((dataset_support or {}).get(label, 0)),
            "test_windows": support,
            "correct_exact_predictions": exact_correct,
            "correct_adjacent_predictions": adjacent_correct,
            "exact_cell_accuracy": exact_correct / support if support else 0.0,
            "adjacent_cell_accuracy": adjacent_correct / support if support else 0.0,
        }

    top_2_accuracy: float | str = "N/A"
    if probabilities is not None and probability_classes:
        class_values = [int(value) for value in probability_classes]
        correct = 0
        for actual, row in zip(truth, probabilities):
            ranked = sorted(zip(row, class_values), reverse=True)[:2]
            correct += int(actual in {cell for _proba, cell in ranked})
        top_2_accuracy = correct / len(truth) if truth else 0.0

    return {
        "test_windows": len(truth),
        "classes": len(labels),
        "exact_cell_accuracy": sum(actual == predicted for actual, predicted in zip(truth, predictions)) / len(truth) if truth else 0.0,
        "adjacent_cell_accuracy": sum(distance <= 1 for distance in distances) / len(distances) if distances else 0.0,
        "macro_f1": float(f1_score(truth, predictions, labels=labels, average="macro", zero_division=0)) if truth else 0.0,
        "weighted_f1": float(f1_score(truth, predictions, labels=labels, average="weighted", zero_division=0)) if truth else 0.0,
        "mean_manhattan_cell_error": float(mean(distances)) if distances else 0.0,
        "median_manhattan_cell_error": float(median(distances)) if distances else 0.0,
        "top_2_accuracy": top_2_accuracy,
        "per_cell": per_cell,
    }


def run_class_balanced_location_evaluation(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    test_size: float = 0.30,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run a reporting-only stratified occupied-window diagnostic without changing runtime models."""
    train, test = stratified_occupied_split(dataset, test_size=test_size, random_seed=random_seed)
    balanced_train = balance_training_fold(train, random_seed=random_seed)
    train_x = _feature_matrix(balanced_train, feature_columns)
    test_x = _feature_matrix(test, feature_columns)
    train_y = balanced_train["label_cell"].astype(int).tolist()
    test_y = test["label_cell"].astype(int).tolist()
    dataset_support = {
        int(label): int(count)
        for label, count in occupied_dataset_rows(dataset)["label_cell"].astype(int).value_counts().items()
    }

    cell_model = RandomForestClassifier(n_estimators=200, random_state=random_seed, class_weight="balanced")
    cell_model.fit(train_x, train_y)
    cell_predictions = [int(value) for value in cell_model.predict(test_x)]
    cell_metrics = location_prediction_metrics(
        test_y,
        cell_predictions,
        probabilities=cell_model.predict_proba(test_x),
        probability_classes=[int(value) for value in cell_model.classes_],
        dataset_support=dataset_support,
    )

    train_rows_cols = [cell_to_row_col(cell) for cell in train_y]
    row_model = RandomForestClassifier(n_estimators=200, random_state=random_seed, class_weight="balanced")
    col_model = RandomForestClassifier(n_estimators=200, random_state=random_seed, class_weight="balanced")
    row_model.fit(train_x, [row for row, _col in train_rows_cols])
    col_model.fit(train_x, [col for _row, col in train_rows_cols])
    row_predictions = [int(value) for value in row_model.predict(test_x)]
    col_predictions = [int(value) for value in col_model.predict(test_x)]
    row_col_predictions = [row_col_to_cell(row, col) for row, col in zip(row_predictions, col_predictions)]
    row_col_metrics = location_prediction_metrics(test_y, row_col_predictions, dataset_support=dataset_support)

    return {
        "evaluation": "class-balanced window-level location evaluation",
        "test_type": "stratified occupied-window split; balanced training fold; untouched test fold",
        "important_limitation": (
            "This is a preliminary window-level diagnostic. Windows from the same recording can be correlated, "
            "so it is not independent-session generalisation accuracy."
        ),
        "random_seed": int(random_seed),
        "test_size": float(test_size),
        "total_occupied_windows": len(occupied_dataset_rows(dataset)),
        "target_classes": occupied_target_classes(dataset),
        "training_windows_before_balancing": len(train),
        "training_windows_after_balancing": len(balanced_train),
        "test_windows": len(test),
        "train_classes": sorted({int(value) for value in train["label_cell"]}),
        "test_classes": sorted({int(value) for value in test["label_cell"]}),
        "cell_classifier": cell_metrics,
        "row_column_alternative": {
            **row_col_metrics,
            "tested": True,
            "used_for_live_inference": False,
            "comparison": (
                "alternative_improves_macro_f1_or_manhattan_error"
                if (
                    row_col_metrics["macro_f1"] > cell_metrics["macro_f1"]
                    or row_col_metrics["mean_manhattan_cell_error"] < cell_metrics["mean_manhattan_cell_error"]
                )
                else "alternative_does_not_improve_macro_f1_or_manhattan_error"
            ),
        },
    }


def _expanded_confusion_predictions(location_metrics: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Expand a stored confusion matrix into truth/prediction lists for report metrics."""
    matrix = location_metrics.get("confusion_matrix", {})
    labels = matrix.get("labels")
    values = matrix.get("values")
    if not isinstance(labels, list) or not isinstance(values, list):
        return [], []
    truth: list[int] = []
    predictions: list[int] = []
    for actual, row in zip(labels, values):
        for predicted, count in zip(labels, row):
            truth.extend([int(actual)] * int(count))
            predictions.extend([int(predicted)] * int(count))
    return truth, predictions


def location_diagnostic(metrics: dict[str, Any], session_metrics: dict[str, Any]) -> tuple[str, str]:
    """Return whole-session location validity and its evidence-backed reason."""
    diagnostic = metrics.get("location_evaluation")
    if isinstance(diagnostic, dict):
        valid = diagnostic.get("location_evaluation_valid")
        reason = diagnostic.get("reason")
        if valid is not None:
            return ("Valid" if bool(valid) else "Not valid"), str(reason or "N/A")

    valid = session_metrics.get("location_evaluation_valid")
    reason = session_metrics.get("location_evaluation_reason")
    if valid is not None:
        return ("Valid" if bool(valid) else "Not valid"), str(reason or "N/A")

    missing = session_metrics.get("location_split", {}).get("labels_missing_from_train")
    if missing:
        return "Not valid", "Held-out classes absent from training: " + ", ".join(map(str, missing))
    return "N/A", "N/A: location evaluation validity metadata is missing"


def build_location_model_summary(
    dataset: pd.DataFrame,
    metrics: dict[str, Any],
    random_metrics: dict[str, Any],
    session_metrics: dict[str, Any],
) -> pd.DataFrame:
    """Build the model-summary evidence table."""
    occupied_count = len(occupied_dataset_rows(dataset))
    classes = occupied_target_classes(dataset)
    random_location = random_metrics.get("location", {})
    whole_session_validity, whole_session_reason = location_diagnostic(metrics, session_metrics)
    class_text = f"{len(classes)} cells ({', '.join(map(str, classes))})" if classes else "N/A"

    return pd.DataFrame(
        [
            {"Item": "Model purpose", "Value": "Optional occupied-cell prediction for the 4 x 4 grid"},
            {"Item": "Input rows", "Value": len(dataset)},
            {"Item": "Total occupied windows", "Value": occupied_count},
            {"Item": "Target classes", "Value": class_text},
            {
                "Item": "Random window exact cell accuracy",
                "Value": format_percent(random_location.get("exact_cell_accuracy")),
            },
            {
                "Item": "Random window adjacent cell accuracy",
                "Value": format_percent(random_location.get("adjacent_cell_accuracy")),
            },
            {"Item": "Whole session location evaluation", "Value": whole_session_validity},
            {"Item": "Reason whole session is not valid", "Value": whole_session_reason},
            {
                "Item": "Report use",
                "Value": "Preliminary location evidence only; do not claim generalised 16-cell localisation accuracy",
            },
        ]
    )


def selected_stability_configuration(stability_summary: dict[str, Any]) -> dict[str, Any]:
    """Return the selected display-only replay configuration when available."""
    selected = stability_summary.get("best_configuration")
    return selected if isinstance(selected, dict) else {}


def build_per_cell_display_table(
    dataset: pd.DataFrame,
    stability_summary: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Build per-cell display rows from saved stability evidence."""
    selected = selected_stability_configuration(stability_summary)
    per_cell = selected.get("per_cell_displayed_accuracy")
    per_cell = per_cell if isinstance(per_cell, dict) else {}
    notes = [
        "Most displayed cell is N/A because the saved stability summary does not store per-cell predicted-cell frequency.",
        "Displayed cell switches is N/A because the saved stability summary does not store per-cell switch counts.",
    ]
    rows = []
    for cell in occupied_target_classes(dataset):
        values = per_cell.get(str(cell), {})
        displayed = values.get("displayed_cell_frame_count")
        hidden = values.get("hidden_frame_count")
        total = displayed + hidden if isinstance(displayed, int) and isinstance(hidden, int) else "N/A"
        rows.append(
            {
                "Ground truth cell": cell,
                "Total frames": total,
                "Displayed frames": displayed if displayed is not None else "N/A",
                "Hidden frames": hidden if hidden is not None else "N/A",
                "Most displayed cell": "N/A",
                "Exact displayed accuracy": format_percent(values.get("displayed_exact_cell_accuracy")),
                "Adjacent displayed accuracy": format_percent(values.get("displayed_adjacent_cell_accuracy")),
                "Displayed cell switches": "N/A",
            }
        )
    return pd.DataFrame(rows), notes


def build_split_explanation_table(
    metrics: dict[str, Any],
    random_metrics: dict[str, Any],
    session_metrics: dict[str, Any],
    stability_summary: dict[str, Any],
) -> pd.DataFrame:
    """Build a concise split-and-display interpretation table."""
    random_location = random_metrics.get("location", {})
    validity, reason = location_diagnostic(metrics, session_metrics)
    selected = selected_stability_configuration(stability_summary)
    stability_result = (
        "Exact displayed accuracy "
        f"{format_percent(selected.get('displayed_exact_cell_accuracy'))}; "
        "adjacent displayed accuracy "
        f"{format_percent(selected.get('displayed_adjacent_cell_accuracy'))}; "
        "coverage "
        f"{format_percent(selected.get('displayed_frame_coverage'))}; "
        "displayed switches "
        f"{selected.get('displayed_cell_switch_count', 'N/A')}"
    )
    return pd.DataFrame(
        [
            {
                "Split type": "Random window split",
                "What was divided": "Individual occupied windows",
                "What the model predicted": "Occupied cell 1..16",
                "Result": (
                    f"Exact {format_percent(random_location.get('exact_cell_accuracy'))}; "
                    f"adjacent {format_percent(random_location.get('adjacent_cell_accuracy'))}"
                ),
                "Interpretation": "Preliminary only: nearby windows from one recording can be correlated",
            },
            {
                "Split type": "Whole session split",
                "What was divided": "Complete occupied recording sessions",
                "What the model predicted": "Occupied cell 1..16",
                "Result": f"{validity}: {reason}",
                "Interpretation": "Do not claim generalised 16-cell localisation accuracy",
            },
            {
                "Split type": "Stabilised display replay",
                "What was divided": "Audited static-cell replay frames",
                "What the model predicted": "Display-facing occupied-cell outline",
                "Result": stability_result,
                "Interpretation": "Display-only replay evidence; not independent-session generalisation",
            },
        ]
    )


def build_balanced_metrics_table(
    metrics: dict[str, Any],
    random_metrics: dict[str, Any],
    session_metrics: dict[str, Any],
    balanced_evaluation: dict[str, Any],
) -> pd.DataFrame:
    """Build the compact main location-report table."""
    random_location = random_metrics.get("location", {})
    random_truth, random_predictions = _expanded_confusion_predictions(random_location)
    random_macro_f1 = (
        float(f1_score(random_truth, random_predictions, average="macro", zero_division=0))
        if random_truth
        else "N/A"
    )
    balanced = balanced_evaluation["cell_classifier"]
    validity, reason = location_diagnostic(metrics, session_metrics)
    session_location = session_metrics.get("location", {})
    session_truth, _session_predictions = _expanded_confusion_predictions(session_location)

    return pd.DataFrame(
        [
            {
                "Evaluation": "Random window location test",
                "Test type": "Window-level random split",
                "Occupied windows": len(random_truth) if random_truth else "N/A",
                "Classes": len(random_location.get("confusion_matrix", {}).get("labels", [])) or "N/A",
                "Exact accuracy": format_percent(random_location.get("exact_cell_accuracy")),
                "Adjacent accuracy": format_percent(random_location.get("adjacent_cell_accuracy")),
                "Macro F1": format_percent(random_macro_f1),
                "Mean Manhattan error": _format_number(random_location.get("mean_manhattan_cell_error")),
                "Interpretation": "Preliminary only: windows from one recording can be correlated",
            },
            {
                "Evaluation": "Class-balanced window-level location evaluation",
                "Test type": "Stratified occupied windows; balanced training fold",
                "Occupied windows": balanced["test_windows"],
                "Classes": balanced["classes"],
                "Exact accuracy": format_percent(balanced["exact_cell_accuracy"]),
                "Adjacent accuracy": format_percent(balanced["adjacent_cell_accuracy"]),
                "Macro F1": format_percent(balanced["macro_f1"]),
                "Mean Manhattan error": _format_number(balanced["mean_manhattan_cell_error"]),
                "Interpretation": "Preliminary diagnostic only: test fold is untouched, but windows can remain correlated",
            },
            {
                "Evaluation": "Whole session location test",
                "Test type": "Complete recording-session holdout",
                "Occupied windows": len(session_truth) if session_truth else "N/A",
                "Classes": len(session_location.get("confusion_matrix", {}).get("labels", [])) or "N/A",
                "Exact accuracy": "Not valid" if validity == "Not valid" else format_percent(session_location.get("exact_cell_accuracy")),
                "Adjacent accuracy": "Not valid" if validity == "Not valid" else format_percent(session_location.get("adjacent_cell_accuracy")),
                "Macro F1": "N/A",
                "Mean Manhattan error": "N/A",
                "Interpretation": f"{validity}: {reason}",
            },
        ]
    )


def build_cell_support_table(
    balanced_evaluation: dict[str, Any],
) -> pd.DataFrame:
    """Build the supporting per-cell table from the balanced diagnostic split."""
    per_cell = balanced_evaluation["cell_classifier"]["per_cell"]
    rows = []
    for cell in balanced_evaluation["target_classes"]:
        values = per_cell.get(str(cell), {})
        rows.append(
            {
                "Cell": cell,
                "Dataset windows": values.get("dataset_windows", "N/A"),
                "Test windows": values.get("test_windows", "N/A"),
                "Exact accuracy": format_percent(values.get("exact_cell_accuracy")),
                "Adjacent accuracy": format_percent(values.get("adjacent_cell_accuracy")),
            }
        )
    return pd.DataFrame(rows)


def build_reporting_notes(
    balanced_evaluation: dict[str, Any],
    metrics: dict[str, Any],
    session_metrics: dict[str, Any],
) -> str:
    """Return the required plain-text reporting limitation note."""
    validity, reason = location_diagnostic(metrics, session_metrics)
    alternative = balanced_evaluation["row_column_alternative"]
    return (
        "Occupied-cell ML location model reporting notes\n"
        "===============================================\n\n"
        "The location model predicts one of 16 occupied cells.\n"
        "Random-window and class-balanced window-level results are preliminary because windows from the same "
        "recording can be correlated.\n"
        f"Whole-session location accuracy is {validity.lower()}: {reason}\n"
        "More independent recordings per cell are required before reporting generalised localisation accuracy.\n\n"
        "Main table field omissions\n"
        "--------------------------\n"
        "Macro F1, weighted F1, mean Manhattan error, and median Manhattan error are omitted from the main "
        "three-row result table because the saved stabilised display replay output does not contain these metrics. "
        "The class-balanced diagnostic JSON retains the available model metrics.\n\n"
        "Alternative row/column diagnostic model\n"
        "---------------------------------------\n"
        "A reporting-only alternative model was tested using separate row and column classifiers on the same "
        "class-balanced window-level split. It is not used by live inference.\n"
        f"Alternative exact accuracy: {format_percent(alternative.get('exact_cell_accuracy'))}\n"
        f"Alternative adjacent accuracy: {format_percent(alternative.get('adjacent_cell_accuracy'))}\n"
        f"Alternative macro F1: {format_percent(alternative.get('macro_f1'))}\n"
        f"Alternative mean Manhattan error: {_format_number(alternative.get('mean_manhattan_cell_error'))}\n"
        f"Comparison: {alternative.get('comparison', 'N/A')}\n"
    )


def build_clean_results_table(
    random_metrics: dict[str, Any],
    balanced_evaluation: dict[str, Any],
    stability_summary: dict[str, Any],
) -> pd.DataFrame:
    """Build the concise main table using metrics shared by all evidence rows."""
    random_location = random_metrics.get("location", {})
    random_truth, _random_predictions = _expanded_confusion_predictions(random_location)
    balanced = balanced_evaluation["cell_classifier"]
    display = selected_stability_configuration(stability_summary)
    display_classes = len(display.get("per_cell_displayed_accuracy", {}))
    return pd.DataFrame(
        [
            {
                "Evaluation": "Random window location test",
                "Test type": "Preliminary window diagnostic",
                "Occupied test windows": len(random_truth),
                "Classes tested": len(random_location.get("confusion_matrix", {}).get("labels", [])),
                "Exact accuracy": format_percent(random_location.get("exact_cell_accuracy")),
                "Adjacent accuracy": format_percent(random_location.get("adjacent_cell_accuracy")),
                "Interpretation": "Preliminary: windows from one recording can be correlated",
            },
            {
                "Evaluation": "Class balanced window level location test",
                "Test type": "Preliminary stratified diagnostic",
                "Occupied test windows": balanced["test_windows"],
                "Classes tested": balanced["classes"],
                "Exact accuracy": format_percent(balanced["exact_cell_accuracy"]),
                "Adjacent accuracy": format_percent(balanced["adjacent_cell_accuracy"]),
                "Interpretation": "Preliminary: balanced training fold and untouched test fold",
            },
            {
                "Evaluation": "Stabilised display replay",
                "Test type": "Display only replay",
                "Occupied test windows": display.get("displayed_cell_frame_count", ""),
                "Classes tested": display_classes,
                "Exact accuracy": format_percent(display.get("displayed_exact_cell_accuracy")),
                "Adjacent accuracy": format_percent(display.get("displayed_adjacent_cell_accuracy")),
                "Interpretation": "Display only: confidence gated static replay",
            },
        ]
    )


def build_clean_per_cell_accuracy_table(
    balanced_evaluation: dict[str, Any],
) -> pd.DataFrame:
    """Build the per-cell support table with explicit correct-prediction counts."""
    per_cell = balanced_evaluation["cell_classifier"]["per_cell"]
    rows = []
    for cell in balanced_evaluation["target_classes"]:
        values = per_cell[str(cell)]
        rows.append(
            {
                "Cell": cell,
                "Dataset windows": values["dataset_windows"],
                "Test windows": values["test_windows"],
                "Correct exact predictions": values["correct_exact_predictions"],
                "Exact accuracy": format_percent(values["exact_cell_accuracy"]),
                "Correct adjacent predictions": values["correct_adjacent_predictions"],
                "Adjacent accuracy": format_percent(values["adjacent_cell_accuracy"]),
            }
        )
    return pd.DataFrame(rows)


def build_compact_summary_table(
    dataset: pd.DataFrame,
    random_metrics: dict[str, Any],
    balanced_evaluation: dict[str, Any],
) -> pd.DataFrame:
    """Build the short implementation-chapter location summary."""
    random_location = random_metrics.get("location", {})
    balanced = balanced_evaluation["cell_classifier"]
    candidates = [
        {
            "name": "random window diagnostic",
            "exact": float(random_location.get("exact_cell_accuracy", 0.0)),
            "adjacent": float(random_location.get("adjacent_cell_accuracy", 0.0)),
            "mean_error": float(random_location.get("mean_manhattan_cell_error", 0.0)),
        },
        {
            "name": "class balanced window diagnostic",
            "exact": float(balanced["exact_cell_accuracy"]),
            "adjacent": float(balanced["adjacent_cell_accuracy"]),
            "mean_error": float(balanced["mean_manhattan_cell_error"]),
        },
    ]
    best = max(candidates, key=lambda candidate: (candidate["exact"], candidate["adjacent"], -candidate["mean_error"]))
    return pd.DataFrame(
        [
            {"Item": "Model purpose", "Value": "Optional occupied cell prediction for the 4 x 4 grid"},
            {"Item": "Input data", "Value": "Audited occupied RSSI feature windows"},
            {"Item": "Total occupied windows", "Value": len(occupied_dataset_rows(dataset))},
            {"Item": "Target classes", "Value": len(occupied_target_classes(dataset))},
            {"Item": "Best preliminary exact accuracy", "Value": f"{format_percent(best['exact'])} ({best['name']})"},
            {"Item": "Best preliminary adjacent accuracy", "Value": f"{format_percent(best['adjacent'])} ({best['name']})"},
            {"Item": "Mean Manhattan error", "Value": f"{_format_number(best['mean_error'])} ({best['name']})"},
            {"Item": "Report use", "Value": "Preliminary occupied cell evidence and optional display aid"},
            {"Item": "Main limitation", "Value": "One independent static recording per cell; no generalised session level claim"},
        ]
    )


def whole_session_limitation_text(metrics: dict[str, Any], session_metrics: dict[str, Any]) -> str:
    """Return the separate whole-session limitation note."""
    _validity, stored_reason = location_diagnostic(metrics, session_metrics)
    return (
        "Whole session occupied-cell location evaluation limitation\n"
        "==========================================================\n\n"
        "Whole session 16 cell location evaluation is not valid with the current dataset.\n"
        "There is only one independent static recording session for each occupied cell.\n"
        "Holding out complete recording sessions can remove some cell labels from training.\n"
        "Repeated independent recordings per cell are required before claiming generalised 16 cell localisation accuracy.\n\n"
        f"Repository diagnostic: {stored_reason}\n"
    )


def captions_text() -> str:
    """Return short dissertation captions for the three current location tables."""
    return (
        "table_location_model_results.png\n"
        "Preliminary occupied-cell location results and display-only replay evidence. "
        "No generalised independent-session location accuracy is claimed.\n\n"
        "table_location_per_cell_accuracy.png\n"
        "Per-cell support and preliminary class-balanced window-level diagnostic accuracy. "
        "Support counts are shown to contextualise the percentages; no generalised independent-session claim is made.\n\n"
        "table_location_model_summary_compact.png\n"
        "Compact implementation summary for the optional occupied-cell model. "
        "Reported localisation values are preliminary and do not represent independent-session generalisation accuracy.\n"
    )


def _format_number(value: Any) -> str:
    """Format a finite report number or preserve N/A."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{number:.3f}" if math.isfinite(number) else "N/A"


def render_table(
    table_data: pd.DataFrame,
    output_path: Path,
    title: str,
    figsize: tuple[float, float],
    col_widths: list[float],
    wrap_widths: dict[str, int] | None = None,
    font_size: float = 9.0,
    row_scale: float = 1.75,
) -> None:
    """Render a clean report-ready PNG table."""
    display_data = table_data.copy()
    for column, width in (wrap_widths or {}).items():
        display_data[column] = display_data[column].map(lambda value: textwrap.fill(str(value), width=width))

    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=14)
    table = ax.table(
        cellText=display_data.values,
        colLabels=display_data.columns,
        cellLoc="center",
        colLoc="center",
        colWidths=col_widths,
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, row_scale)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#B7C4CE")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#F2F6F9" if row % 2 == 0 else "white")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    """Generate all three location-model report tables."""
    dataset = pd.read_csv(DATASET_PATH)
    metrics = load_json(METRICS_PATH)
    random_metrics = load_json(RANDOM_METRICS_PATH)
    session_metrics = load_json(SESSION_METRICS_PATH)
    stability_summary = load_json(STABILITY_SUMMARY_PATH)
    feature_columns = load_feature_columns()
    balanced_evaluation = run_class_balanced_location_evaluation(dataset, feature_columns)

    # Validate that the supporting evidence files remain available.
    pd.read_csv(LOCATION_CONFUSION_MATRIX_PATH)
    pd.read_csv(STABILITY_SWEEP_PATH)
    pd.read_csv(MANIFEST_PATH)
    if PRACTICAL_SUMMARY_PATH.exists():
        load_json(PRACTICAL_SUMMARY_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = build_clean_results_table(random_metrics, balanced_evaluation, stability_summary)
    per_cell_accuracy = build_clean_per_cell_accuracy_table(balanced_evaluation)
    compact_summary = build_compact_summary_table(dataset, random_metrics, balanced_evaluation)

    results.to_csv(RESULTS_CSV, index=False)
    per_cell_accuracy.to_csv(PER_CELL_ACCURACY_CSV, index=False)
    compact_summary.to_csv(COMPACT_SUMMARY_CSV, index=False)
    BALANCED_EVALUATION_JSON.write_text(json.dumps(balanced_evaluation, indent=2), encoding="utf-8")
    REPORTING_NOTES_PATH.write_text(
        build_reporting_notes(balanced_evaluation, metrics, session_metrics),
        encoding="utf-8",
    )
    WHOLE_SESSION_LIMITATION_PATH.write_text(
        whole_session_limitation_text(metrics, session_metrics),
        encoding="utf-8",
    )
    CAPTIONS_PATH.write_text(captions_text(), encoding="utf-8")

    render_table(
        results,
        RESULTS_PNG,
        "Occupied-cell ML Location Results",
        figsize=(15.0, 4.8),
        col_widths=[0.19, 0.16, 0.11, 0.09, 0.11, 0.12, 0.22],
        wrap_widths={"Evaluation": 34, "Test type": 30, "Interpretation": 46},
        font_size=8.5,
        row_scale=2.7,
    )
    render_table(
        per_cell_accuracy,
        PER_CELL_ACCURACY_PNG,
        "Occupied-cell ML Per-cell Diagnostic Accuracy",
        figsize=(13.5, 8.7),
        col_widths=[0.08, 0.15, 0.13, 0.18, 0.14, 0.19, 0.14],
        font_size=8.7,
    )
    render_table(
        compact_summary,
        COMPACT_SUMMARY_PNG,
        "Optional Occupied-cell ML Model Summary",
        figsize=(11.5, 5.8),
        col_widths=[0.31, 0.69],
        wrap_widths={"Value": 88},
        font_size=9.3,
    )

    for path in (
        RESULTS_CSV,
        RESULTS_PNG,
        PER_CELL_ACCURACY_CSV,
        PER_CELL_ACCURACY_PNG,
        COMPACT_SUMMARY_CSV,
        COMPACT_SUMMARY_PNG,
        BALANCED_EVALUATION_JSON,
        REPORTING_NOTES_PATH,
        WHOLE_SESSION_LIMITATION_PATH,
        CAPTIONS_PATH,
    ):
        print(path.relative_to(ROOT))
    print(f"Total occupied windows: {len(occupied_dataset_rows(dataset))}")
    print("Target classes: " + ", ".join(map(str, occupied_target_classes(dataset))))
    print("Class-balanced diagnostic metrics: " + json.dumps(balanced_evaluation["cell_classifier"], sort_keys=True))
    print("Row/column alternative metrics: " + json.dumps(balanced_evaluation["row_column_alternative"], sort_keys=True))


if __name__ == "__main__":
    main()
