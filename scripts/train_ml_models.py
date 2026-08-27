"""Train privacy-safe RSSI ML models for presence and cell localisation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.ml.cell_mapping import manhattan_cell_distance
from host.ml.features import finite_float, parse_bool
from host.ml.rti_features import build_rti_feature_config


LABEL_EMPTY = "EMPTY"
LABEL_OCCUPIED = "OCCUPIED"
LOCATION_SPLIT_MODES = ("session_aware", "class_covered_session_aware", "random_window")
BASIC_NON_FEATURE_COLUMNS = {
    "session_id",
    "window_start",
    "window_end",
    "source_csv",
    "split",
    "notes",
    "label_binary",
    "label_cell",
    "true_row",
    "true_col",
    "confidence",
    "delta_mode",
    "zscore_epsilon",
    "quality_status",
}


def train_ml_models(
    dataset: str | Path,
    output_dir: str | Path,
    random_seed: int = 42,
    test_size: float = 0.2,
    model: str = "random_forest",
    session_aware_split: bool = False,
    balance_train: bool = False,
    location_split_mode: str = "session_aware",
) -> dict[str, Any]:
    """Train presence and occupied-cell models and compare honest split strategies."""
    if model != "random_forest":
        raise ValueError("Only random_forest is supported for now")
    if location_split_mode not in LOCATION_SPLIT_MODES:
        raise ValueError(f"location_split_mode must be one of: {', '.join(LOCATION_SPLIT_MODES)}")

    deps = _load_ml_dependencies()
    rows, fieldnames = _load_dataset_rows(dataset)
    if not rows:
        raise ValueError("Dataset is empty")

    feature_columns = infer_feature_columns(fieldnames)
    if not feature_columns:
        raise ValueError("No numeric feature columns found")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    rti_feature_config = _load_dataset_rti_feature_config(dataset)

    x = _feature_matrix(rows, feature_columns)
    random_result = _train_and_evaluate(
        rows,
        x,
        test_size,
        random_seed,
        session_aware_split=False,
        balance_train=balance_train,
        location_split_mode="random_window",
        deps=deps,
    )
    session_result = _train_and_evaluate(
        rows,
        x,
        test_size,
        random_seed,
        session_aware_split=True,
        balance_train=balance_train,
        location_split_mode=location_split_mode,
        deps=deps,
    )
    selected_result = session_result if session_aware_split else random_result
    recommended_split = _recommended_split_name(session_result)
    deployment_result = _train_deployment_models(rows, x, random_seed, balance_train, deps)
    location_evaluation = _location_evaluation_diagnostic(rows, location_split_mode, session_result)
    cross_validation = _cross_validation_diagnostics(rows, x, random_seed, balance_train, deps)
    metrics = {
        "recommended_for_dissertation": recommended_split,
        "selected_model_split": selected_result["name"],
        "saved_model_training_scope": "all_dataset_rows_after_evaluation",
        "balance_train": bool(balance_train),
        "rti_feature_config": rti_feature_config,
        "location_evaluation": location_evaluation,
        "presence": selected_result["presence_metrics"],
        "location": selected_result["location_metrics"],
        "random_window_split": _result_metrics_payload(random_result),
        "session_aware_split": _result_metrics_payload(session_result),
        "reporting_note": (
            "Use session_aware_split for dissertation reporting when it is available. "
            "Random-window metrics are retained for comparison because nearby windows from one recording can be correlated."
        ),
    }

    deps["joblib"].dump(deployment_result["presence_model"], output_path / "presence_model.joblib")
    deps["joblib"].dump(deployment_result["location_model"], output_path / "location_model.joblib")
    _write_json(output_path / "feature_columns.json", {"feature_columns": feature_columns})
    _write_json(output_path / "rti_feature_config.json", rti_feature_config)
    _write_json(output_path / "cross_validation_diagnostics.json", cross_validation)
    _write_json(output_path / "random_split_metrics.json", _result_metrics_payload(random_result))
    _write_json(output_path / "session_split_metrics.json", _result_metrics_payload(session_result))
    _write_json(output_path / "metrics.json", metrics)
    _write_json(
        output_path / "training_summary.json",
        _training_summary(
            dataset,
            rows,
            feature_columns,
            model,
            random_seed,
            test_size,
            session_aware_split,
            balance_train,
            selected_result,
            random_result,
            session_result,
            recommended_split,
            deployment_result,
            location_split_mode,
            location_evaluation,
            rti_feature_config,
        ),
    )
    _write_confusion_matrix(
        output_path / "presence_confusion_matrix.csv",
        selected_result["presence_truth"],
        selected_result["presence_predictions"],
        [LABEL_EMPTY, LABEL_OCCUPIED],
        deps,
    )
    location_labels = sorted({int(row["label_cell"]) for row in rows if row.get("label_cell")})
    _write_confusion_matrix(
        output_path / "location_confusion_matrix.csv",
        selected_result["location_truth"],
        selected_result["location_predictions"],
        location_labels,
        deps,
    )
    _write_feature_importance(
        output_path / "feature_importance.csv",
        feature_columns,
        deployment_result["presence_model"],
        deployment_result["location_model"],
    )
    _write_predictions(output_path / "predictions.csv", selected_result)

    return metrics


def infer_feature_columns(fieldnames: list[str]) -> list[str]:
    """Infer numeric feature columns while excluding labels and metadata."""
    return [name for name in fieldnames if name not in BASIC_NON_FEATURE_COLUMNS]


def _train_and_evaluate(
    rows: list[dict[str, str]],
    x: list[list[float]],
    test_size: float,
    random_seed: int,
    session_aware_split: bool,
    balance_train: bool,
    location_split_mode: str,
    deps: dict[str, Any],
) -> dict[str, Any]:
    """Train both classifiers for one split strategy and retain evaluation evidence."""
    y_presence = [row["label_binary"] for row in rows]
    presence_split = _split_indices(
        rows,
        y_presence,
        test_size,
        random_seed,
        session_aware_split,
        deps,
        require_all_labels=True,
    )
    presence_train, presence_balance = _balance_training_indices(
        presence_split["train"],
        y_presence,
        random_seed,
        balance_train,
    )
    presence_split["balance"] = presence_balance
    presence_model = deps["RandomForestClassifier"](n_estimators=200, random_state=random_seed, class_weight="balanced")
    presence_model.fit([x[index] for index in presence_train], [y_presence[index] for index in presence_train])
    presence_predictions = [str(value) for value in presence_model.predict([x[index] for index in presence_split["test"]])]
    presence_truth = [y_presence[index] for index in presence_split["test"]]

    occupied_indices = [
        index for index, row in enumerate(rows) if row["label_binary"] == LABEL_OCCUPIED and row.get("label_cell")
    ]
    if len(occupied_indices) < 2:
        raise ValueError("At least two occupied samples are required to train the location model")
    location_rows = [rows[index] for index in occupied_indices]
    location_x = [x[index] for index in occupied_indices]
    y_location = [int(row["label_cell"]) for row in location_rows]
    if session_aware_split and location_split_mode == "class_covered_session_aware":
        location_split = _class_covered_session_split_indices(
            location_rows,
            y_location,
            random_seed,
        )
    else:
        location_split = _split_indices(
            location_rows,
            y_location,
            test_size,
            random_seed,
            session_aware_split,
            deps,
            require_all_labels=_labels_have_multiple_sessions(location_rows, y_location),
        )
    location_train, location_balance = _balance_training_indices(
        location_split["train"],
        y_location,
        random_seed,
        balance_train,
    )
    location_split["balance"] = location_balance
    location_model = deps["RandomForestClassifier"](n_estimators=200, random_state=random_seed, class_weight="balanced")
    location_model.fit([location_x[index] for index in location_train], [y_location[index] for index in location_train])
    location_predictions = [int(value) for value in location_model.predict([location_x[index] for index in location_split["test"]])]
    location_truth = [y_location[index] for index in location_split["test"]]

    return {
        "name": "session_aware_split" if session_aware_split else "random_window_split",
        "presence_model": presence_model,
        "location_model": location_model,
        "presence_metrics": _presence_metrics(presence_truth, presence_predictions, deps),
        "location_metrics": _location_metrics(location_truth, location_predictions, deps),
        "presence_truth": presence_truth,
        "presence_predictions": presence_predictions,
        "location_truth": location_truth,
        "location_predictions": location_predictions,
        "presence_split": presence_split,
        "location_split": location_split,
        "presence_test_rows": [rows[index] for index in presence_split["test"]],
        "location_test_rows": [location_rows[index] for index in location_split["test"]],
    }


def _train_deployment_models(
    rows: list[dict[str, str]],
    x: list[list[float]],
    random_seed: int,
    balance_train: bool,
    deps: dict[str, Any],
) -> dict[str, Any]:
    """Fit inference artifacts on all audited rows after held-out evaluation is complete."""
    y_presence = [row["label_binary"] for row in rows]
    presence_indices, presence_balance = _balance_training_indices(
        list(range(len(rows))),
        y_presence,
        random_seed,
        balance_train,
    )
    presence_model = deps["RandomForestClassifier"](n_estimators=200, random_state=random_seed, class_weight="balanced")
    presence_model.fit([x[index] for index in presence_indices], [y_presence[index] for index in presence_indices])

    occupied_indices = [
        index for index, row in enumerate(rows) if row["label_binary"] == LABEL_OCCUPIED and row.get("label_cell")
    ]
    y_location = [int(rows[index]["label_cell"]) for index in occupied_indices]
    location_local_indices, location_balance = _balance_training_indices(
        list(range(len(occupied_indices))),
        y_location,
        random_seed,
        balance_train,
    )
    location_indices = [occupied_indices[index] for index in location_local_indices]
    location_model = deps["RandomForestClassifier"](n_estimators=200, random_state=random_seed, class_weight="balanced")
    location_model.fit([x[index] for index in location_indices], [int(rows[index]["label_cell"]) for index in location_indices])
    return {
        "presence_model": presence_model,
        "location_model": location_model,
        "presence_balance": presence_balance,
        "location_balance": location_balance,
        "presence_training_row_count": len(presence_indices),
        "location_training_row_count": len(location_indices),
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ML models for RSSI presence and cell localisation.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--model", choices=["random_forest"], default="random_forest")
    parser.add_argument("--session-aware-split", type=parse_bool, default=False)
    parser.add_argument(
        "--balance-train",
        type=parse_bool,
        default=False,
        help="Undersample majority classes in training folds only. Test folds keep the recorded distribution.",
    )
    parser.add_argument("--location-split-mode", choices=LOCATION_SPLIT_MODES, default="session_aware")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    train_ml_models(
        dataset=args.dataset,
        output_dir=args.output_dir,
        random_seed=args.random_seed,
        test_size=args.test_size,
        model=args.model,
        session_aware_split=args.session_aware_split,
        balance_train=args.balance_train,
        location_split_mode=args.location_split_mode,
    )
    print(f"Saved ML models and metrics to {args.output_dir}")


def _load_ml_dependencies() -> dict[str, Any]:
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
        from sklearn.model_selection import GroupShuffleSplit, train_test_split
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn and joblib are required for ML training. "
            "Install them with: pip install -r requirements.txt"
        ) from exc
    return {
        "joblib": joblib,
        "RandomForestClassifier": RandomForestClassifier,
        "accuracy_score": accuracy_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "confusion_matrix": confusion_matrix,
        "f1_score": f1_score,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "GroupShuffleSplit": GroupShuffleSplit,
        "train_test_split": train_test_split,
    }


def _load_dataset_rows(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader]
        return rows, list(reader.fieldnames or [])


def _feature_matrix(rows: list[dict[str, str]], feature_columns: list[str]) -> list[list[float]]:
    return [[finite_float(row.get(column, 0.0)) for column in feature_columns] for row in rows]


def _split_indices(
    rows: list[dict[str, Any]],
    labels: list[Any],
    test_size: float,
    random_seed: int,
    session_aware_split: bool,
    deps: dict[str, Any],
    require_all_labels: bool = False,
) -> dict[str, Any]:
    indices = list(range(len(rows)))
    if len(indices) < 2:
        raise ValueError("At least two samples are required")

    warning = None
    if session_aware_split:
        groups = [row.get("session_id", "") for row in rows]
        if all(groups) and len(set(groups)) >= 2:
            splitter = deps["GroupShuffleSplit"](n_splits=64, test_size=test_size, random_state=random_seed)
            for train_idx, test_idx in splitter.split(indices, labels, groups):
                train = [indices[index] for index in train_idx]
                test = [indices[index] for index in test_idx]
                if require_all_labels and not _split_has_all_labels(labels, train, test):
                    continue
                return _split_result(rows, labels, train, test, "session_aware", None, enforce_no_leakage=True)
            warning = (
                "Session-aware split could not preserve required label coverage in both train and test folds; "
                "used random-window fallback."
            )
        else:
            warning = (
                "Session-aware split requested but fewer than two non-empty session IDs are available; "
                "used random-window fallback."
            )

    stratify = labels if _can_stratify(labels) else None
    train_idx, test_idx = deps["train_test_split"](
        indices,
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify,
    )
    return _split_result(rows, labels, list(train_idx), list(test_idx), "random_window", warning)


def _class_covered_session_split_indices(
    rows: list[dict[str, Any]],
    labels: list[Any],
    random_seed: int,
) -> dict[str, Any]:
    """Hold out one complete session per class while keeping every class in training."""
    sessions_by_label: dict[str, set[str]] = {}
    for row, label in zip(rows, labels):
        session_id = str(row.get("session_id", ""))
        if not session_id:
            raise ValueError("Class-covered session split requires non-empty session_id values")
        sessions_by_label.setdefault(str(label), set()).add(session_id)

    labels_without_repeats = sorted(label for label, sessions in sessions_by_label.items() if len(sessions) < 2)
    if labels_without_repeats:
        raise ValueError(
            "Class-covered session split requires at least two sessions for every label; "
            f"labels without repeats: {', '.join(labels_without_repeats)}"
        )

    rng = random.Random(random_seed)
    test_sessions = set()
    for label in sorted(sessions_by_label, key=str):
        sessions = sorted(sessions_by_label[label])
        test_sessions.add(rng.choice(sessions))

    indices = list(range(len(rows)))
    train = [index for index in indices if str(rows[index].get("session_id", "")) not in test_sessions]
    test = [index for index in indices if str(rows[index].get("session_id", "")) in test_sessions]
    return _split_result(
        rows,
        labels,
        train,
        test,
        "class_covered_session_aware",
        None,
        enforce_no_leakage=True,
    )


def _split_result(
    rows: list[dict[str, Any]],
    labels: list[Any],
    train: list[int],
    test: list[int],
    method: str,
    warning: str | None,
    enforce_no_leakage: bool = False,
) -> dict[str, Any]:
    train_sessions = sorted({str(rows[index].get("session_id", "")) for index in train})
    test_sessions = sorted({str(rows[index].get("session_id", "")) for index in test})
    leakage = sorted(set(train_sessions) & set(test_sessions))
    if enforce_no_leakage and leakage:
        raise ValueError(f"Session-aware split leaked session IDs across train/test: {', '.join(leakage)}")
    all_labels = {str(label) for label in labels}
    train_labels = {str(labels[index]) for index in train}
    test_labels = {str(labels[index]) for index in test}
    labels_missing_from_train = sorted(all_labels - train_labels)
    labels_missing_from_test = sorted(all_labels - test_labels)
    if warning is None and labels_missing_from_train:
        warning = "Some held-out labels are absent from training: " + ", ".join(labels_missing_from_train)
    return {
        "train": train,
        "test": test,
        "method": method,
        "warning": warning,
        "train_session_ids": train_sessions,
        "test_session_ids": test_sessions,
        "session_leakage_detected": bool(leakage),
        "overlapping_session_ids": leakage,
        "labels_missing_from_train": labels_missing_from_train,
        "labels_missing_from_test": labels_missing_from_test,
        "train_class_counts": _class_counts(labels[index] for index in train),
        "test_class_counts": _class_counts(labels[index] for index in test),
    }


def _split_has_all_labels(labels: list[Any], train: list[int], test: list[int]) -> bool:
    all_labels = set(labels)
    return {labels[index] for index in train} == all_labels and {labels[index] for index in test} == all_labels


def _labels_have_multiple_sessions(rows: list[dict[str, Any]], labels: list[Any]) -> bool:
    sessions_by_label: dict[str, set[str]] = {}
    for row, label in zip(rows, labels):
        sessions_by_label.setdefault(str(label), set()).add(str(row.get("session_id", "")))
    return bool(sessions_by_label) and all(len(sessions) >= 2 and "" not in sessions for sessions in sessions_by_label.values())


def _balance_training_indices(
    indices: list[int],
    labels: list[Any],
    random_seed: int,
    enabled: bool,
) -> tuple[list[int], dict[str, Any]]:
    """Undersample training classes deterministically while leaving test rows untouched."""
    before = _class_counts(labels[index] for index in indices)
    if not enabled or len(before) < 2:
        return list(indices), {
            "enabled": bool(enabled),
            "method": "undersample_majority" if enabled else "none",
            "before_class_counts": before,
            "after_class_counts": before,
        }

    by_class: dict[Any, list[int]] = {}
    for index in indices:
        by_class.setdefault(labels[index], []).append(index)
    target = min(len(class_indices) for class_indices in by_class.values())
    rng = random.Random(random_seed)
    balanced = []
    for label in sorted(by_class, key=str):
        class_indices = list(by_class[label])
        rng.shuffle(class_indices)
        balanced.extend(class_indices[:target])
    rng.shuffle(balanced)
    return balanced, {
        "enabled": True,
        "method": "undersample_majority",
        "before_class_counts": before,
        "after_class_counts": _class_counts(labels[index] for index in balanced),
    }


def _class_counts(values: Any) -> dict[str, int]:
    return dict(sorted((str(key), int(value)) for key, value in Counter(values).items()))


def _can_stratify(labels: list[Any]) -> bool:
    counts: dict[Any, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return len(counts) > 1 and all(count >= 2 for count in counts.values())


def _presence_metrics(truth: list[str], predictions: list[str], deps: dict[str, Any]) -> dict[str, Any]:
    cm = deps["confusion_matrix"](truth, predictions, labels=[LABEL_EMPTY, LABEL_OCCUPIED])
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    return {
        "accuracy": float(deps["accuracy_score"](truth, predictions)),
        "balanced_accuracy": float(deps["balanced_accuracy_score"](truth, predictions)),
        "precision": float(deps["precision_score"](truth, predictions, pos_label=LABEL_OCCUPIED, zero_division=0)),
        "recall": float(deps["recall_score"](truth, predictions, pos_label=LABEL_OCCUPIED, zero_division=0)),
        "f1": float(deps["f1_score"](truth, predictions, pos_label=LABEL_OCCUPIED, zero_division=0)),
        "false_occupied_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "false_empty_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": {
            "labels": [LABEL_EMPTY, LABEL_OCCUPIED],
            "values": [[int(value) for value in row] for row in cm],
        },
    }


def _location_metrics(truth: list[int], predictions: list[int], deps: dict[str, Any]) -> dict[str, Any]:
    distances = [manhattan_cell_distance(actual, predicted) for actual, predicted in zip(truth, predictions)]
    exact = [actual == predicted for actual, predicted in zip(truth, predictions)]
    adjacent = [distance <= 1 for distance in distances]
    labels = sorted({*truth, *predictions})
    cm = deps["confusion_matrix"](truth, predictions, labels=labels)
    per_cell_accuracy = {}
    for label in sorted(set(truth)):
        cell_predictions = [predicted for actual, predicted in zip(truth, predictions) if actual == label]
        per_cell_accuracy[str(label)] = (
            sum(predicted == label for predicted in cell_predictions) / len(cell_predictions) if cell_predictions else 0.0
        )
    return {
        "exact_cell_accuracy": sum(exact) / len(exact) if exact else 0.0,
        "adjacent_cell_accuracy": sum(adjacent) / len(adjacent) if adjacent else 0.0,
        "macro_f1": float(deps["f1_score"](truth, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(deps["f1_score"](truth, predictions, average="weighted", zero_division=0)),
        "mean_manhattan_cell_error": float(mean(distances)) if distances else 0.0,
        "median_manhattan_cell_error": float(median(distances)) if distances else 0.0,
        "per_cell_accuracy": per_cell_accuracy,
        "confusion_matrix": {
            "labels": labels,
            "values": [[int(value) for value in row] for row in cm],
        },
    }


def _write_confusion_matrix(path: Path, truth: list[Any], predictions: list[Any], labels: list[Any], deps: dict[str, Any]) -> None:
    cm = deps["confusion_matrix"](truth, predictions, labels=labels)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual\\predicted", *labels])
        for label, row in zip(labels, cm):
            writer.writerow([label, *[int(value) for value in row]])


def _write_feature_importance(path: Path, feature_columns: list[str], presence_model: Any, location_model: Any) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "feature", "importance"])
        writer.writeheader()
        for model_name, model in (("presence", presence_model), ("location", location_model)):
            for feature, importance in zip(feature_columns, model.feature_importances_):
                writer.writerow({"model": model_name, "feature": feature, "importance": float(importance)})


def _write_predictions(path: Path, result: dict[str, Any]) -> None:
    """Write selected-split test predictions for later inspection."""
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["model", "session_id", "true_label", "predicted_label"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, truth, prediction in zip(
            result["presence_test_rows"],
            result["presence_truth"],
            result["presence_predictions"],
        ):
            writer.writerow(
                {
                    "model": "presence",
                    "session_id": row.get("session_id", ""),
                    "true_label": truth,
                    "predicted_label": prediction,
                }
            )
        for row, truth, prediction in zip(
            result["location_test_rows"],
            result["location_truth"],
            result["location_predictions"],
        ):
            writer.writerow(
                {
                    "model": "location",
                    "session_id": row.get("session_id", ""),
                    "true_label": truth,
                    "predicted_label": prediction,
                }
            )


def _result_metrics_payload(result: dict[str, Any]) -> dict[str, Any]:
    missing_location_labels = result["location_split"]["labels_missing_from_train"]
    return {
        "split_name": result["name"],
        "presence": result["presence_metrics"],
        "location": result["location_metrics"],
        "presence_split": _split_summary(result["presence_split"]),
        "location_split": _split_summary(result["location_split"]),
        "location_evaluation_valid": not bool(missing_location_labels),
        "location_evaluation_reason": (
            "All held-out location labels are represented in the training fold."
            if not missing_location_labels
            else "Held-out location labels absent from training: " + ", ".join(missing_location_labels)
        ),
    }


def _split_summary(split: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in split.items() if key not in {"train", "test"}}


def _recommended_split_name(session_result: dict[str, Any]) -> str:
    presence_method = session_result["presence_split"]["method"]
    location_method = session_result["location_split"]["method"]
    valid_session_location_methods = {"session_aware", "class_covered_session_aware"}
    if presence_method == "session_aware" and location_method in valid_session_location_methods:
        return "session_aware_split"
    return "random_window_split_with_session_aware_warning"


def _training_summary(
    dataset: str | Path,
    rows: list[dict[str, str]],
    feature_columns: list[str],
    model: str,
    random_seed: int,
    test_size: float,
    session_aware_split: bool,
    balance_train: bool,
    selected_result: dict[str, Any],
    random_result: dict[str, Any],
    session_result: dict[str, Any],
    recommended_split: str,
    deployment_result: dict[str, Any],
    location_split_mode: str,
    location_evaluation: dict[str, Any],
    rti_feature_config: dict[str, Any],
) -> dict[str, Any]:
    occupied_sessions_by_cell: dict[str, set[str]] = {}
    for row in rows:
        if row.get("label_binary") == LABEL_OCCUPIED and row.get("label_cell"):
            occupied_sessions_by_cell.setdefault(row["label_cell"], set()).add(row.get("session_id", ""))
    repeated_occupied_sessions = all(len(sessions) > 1 for sessions in occupied_sessions_by_cell.values())
    limitation = (
        "Random-window metrics can overestimate accuracy because adjacent frames from the same recording are correlated. "
        "Session-aware metrics are preferred for dissertation reporting. The current occupied-cell dataset has one static "
        "recording session per cell, so a cell session held out for location evaluation is not represented in location training. "
        "Collect repeated independent recordings per cell for a stronger room-specific localisation estimate."
    )
    if repeated_occupied_sessions:
        limitation = (
            "Session-aware metrics are preferred for dissertation reporting. Multiple occupied sessions per cell appear to be "
            "available, but independent-session validation should still be described explicitly."
        )
    return {
        "dataset": str(dataset),
        "row_count": len(rows),
        "feature_count": len(feature_columns),
        "model": model,
        "random_seed": random_seed,
        "test_size": test_size,
        "session_aware_split_requested": session_aware_split,
        "balance_train": bool(balance_train),
        "rti_feature_config": rti_feature_config,
        "location_split_mode_requested": location_split_mode,
        "location_evaluation": location_evaluation,
        "cross_validation_diagnostics_file": "cross_validation_diagnostics.json",
        "selected_model_split": selected_result["name"],
        "recommended_for_dissertation": recommended_split,
        "saved_model_training_scope": "all_dataset_rows_after_evaluation",
        "deployment_training": {
            "presence_training_row_count": deployment_result["presence_training_row_count"],
            "location_training_row_count": deployment_result["location_training_row_count"],
            "presence_balance": deployment_result["presence_balance"],
            "location_balance": deployment_result["location_balance"],
        },
        "presence_split": _split_summary(selected_result["presence_split"]),
        "location_split": _split_summary(selected_result["location_split"]),
        "random_window_split": {
            "presence_split": _split_summary(random_result["presence_split"]),
            "location_split": _split_summary(random_result["location_split"]),
        },
        "session_aware_split": {
            "presence_split": _split_summary(session_result["presence_split"]),
            "location_split": _split_summary(session_result["location_split"]),
        },
        "occupied_sessions_per_cell": {
            cell: sorted(sessions) for cell, sessions in sorted(occupied_sessions_by_cell.items(), key=lambda item: int(item[0]))
        },
        "limitation": limitation,
    }


def _load_dataset_rti_feature_config(dataset: str | Path) -> dict[str, Any]:
    """Load RTI heat-map feature settings saved next to a built ML dataset."""
    dataset_path = Path(dataset)
    summary_path = dataset_path.with_name(f"{dataset_path.stem}_summary.json")
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        saved_config = payload.get("rti_feature_config")
        if isinstance(saved_config, dict):
            return build_rti_feature_config(**saved_config)
    return build_rti_feature_config()


def _location_evaluation_diagnostic(
    rows: list[dict[str, str]],
    location_split_mode: str,
    session_result: dict[str, Any],
) -> dict[str, Any]:
    """Describe whether an independent occupied-cell estimate is supportable."""
    occupied_sessions_by_cell: dict[str, set[str]] = {}
    for row in rows:
        if row.get("label_binary") == LABEL_OCCUPIED and row.get("label_cell"):
            occupied_sessions_by_cell.setdefault(row["label_cell"], set()).add(row.get("session_id", ""))
    sessions_per_cell = {
        cell: sorted(session for session in sessions if session)
        for cell, sessions in sorted(occupied_sessions_by_cell.items(), key=lambda item: int(item[0]))
    }
    cells_without_repeated_sessions = sorted(
        (cell for cell, sessions in sessions_per_cell.items() if len(sessions) < 2),
        key=int,
    )
    missing_training_cells = list(session_result["location_split"]["labels_missing_from_train"])

    if location_split_mode == "random_window":
        return {
            "mode": location_split_mode,
            "location_evaluation_valid": True,
            "reason": (
                "Random-window location evaluation is calculable but can be optimistic because adjacent windows "
                "from the same recording can appear in both train and test folds."
            ),
            "sessions_per_cell": sessions_per_cell,
            "cells_without_repeated_sessions": cells_without_repeated_sessions,
            "missing_training_cells_in_session_split": missing_training_cells,
        }

    if cells_without_repeated_sessions:
        return {
            "mode": location_split_mode,
            "location_evaluation_valid": False,
            "reason": (
                "Independent class-covered location evaluation is not possible: at least one occupied cell has "
                "fewer than two recording sessions. Collect repeated independent recordings for each cell."
            ),
            "sessions_per_cell": sessions_per_cell,
            "cells_without_repeated_sessions": cells_without_repeated_sessions,
            "missing_training_cells_in_session_split": missing_training_cells,
        }

    if missing_training_cells:
        return {
            "mode": location_split_mode,
            "location_evaluation_valid": False,
            "reason": "Session-aware location fold has held-out cells absent from training: " + ", ".join(missing_training_cells),
            "sessions_per_cell": sessions_per_cell,
            "cells_without_repeated_sessions": cells_without_repeated_sessions,
            "missing_training_cells_in_session_split": missing_training_cells,
        }

    return {
        "mode": location_split_mode,
        "location_evaluation_valid": True,
        "reason": "Every held-out location class is represented by an independent training session.",
        "sessions_per_cell": sessions_per_cell,
        "cells_without_repeated_sessions": [],
        "missing_training_cells_in_session_split": [],
    }


def _cross_validation_diagnostics(
    rows: list[dict[str, str]],
    x: list[list[float]],
    random_seed: int,
    balance_train: bool,
    deps: dict[str, Any],
) -> dict[str, Any]:
    """Write honest leave-one-session-out diagnostics without changing deploy models."""
    sessions = sorted({row.get("session_id", "") for row in rows if row.get("session_id")})
    presence_truth: list[str] = []
    presence_predictions: list[str] = []
    presence_folds = []
    for session in sessions:
        test_indices = [index for index, row in enumerate(rows) if row.get("session_id") == session]
        train_indices = [index for index, row in enumerate(rows) if row.get("session_id") != session]
        train_labels = [rows[index]["label_binary"] for index in train_indices]
        test_labels = [rows[index]["label_binary"] for index in test_indices]
        if len(set(train_labels)) < 2:
            presence_folds.append(
                {
                    "held_out_session": session,
                    "valid": False,
                    "reason": "Training fold does not contain both EMPTY and OCCUPIED classes.",
                    "test_row_count": len(test_indices),
                }
            )
            continue
        balanced_indices, balance = _balance_training_indices(
            train_indices,
            [row["label_binary"] for row in rows],
            random_seed,
            balance_train,
        )
        model = deps["RandomForestClassifier"](n_estimators=200, random_state=random_seed, class_weight="balanced")
        model.fit([x[index] for index in balanced_indices], [rows[index]["label_binary"] for index in balanced_indices])
        predictions = [str(value) for value in model.predict([x[index] for index in test_indices])]
        presence_truth.extend(test_labels)
        presence_predictions.extend(predictions)
        presence_folds.append(
            {
                "held_out_session": session,
                "valid": True,
                "test_row_count": len(test_indices),
                "test_class_counts": _class_counts(test_labels),
                "balance": balance,
                "metrics": _presence_metrics(test_labels, predictions, deps),
            }
        )

    occupied_rows = [
        row for row in rows if row.get("label_binary") == LABEL_OCCUPIED and row.get("label_cell")
    ]
    occupied_sessions = sorted({row.get("session_id", "") for row in occupied_rows if row.get("session_id")})
    location_folds = []
    for session in occupied_sessions:
        test_cells = sorted(
            {str(row["label_cell"]) for row in occupied_rows if row.get("session_id") == session},
            key=int,
        )
        train_cells = {
            str(row["label_cell"]) for row in occupied_rows if row.get("session_id") != session
        }
        missing_cells = [cell for cell in test_cells if cell not in train_cells]
        location_folds.append(
            {
                "held_out_session": session,
                "held_out_cells": test_cells,
                "missing_training_cells": missing_cells,
                "all_test_cells_present_in_training": not bool(missing_cells),
            }
        )
    location_coverage_valid = bool(location_folds) and all(
        fold["all_test_cells_present_in_training"] for fold in location_folds
    )

    return {
        "presence_leave_one_session_out": {
            "fold_count": len(presence_folds),
            "valid_fold_count": sum(bool(fold["valid"]) for fold in presence_folds),
            "aggregate_metrics": (
                _presence_metrics(presence_truth, presence_predictions, deps)
                if presence_truth
                else None
            ),
            "folds": presence_folds,
        },
        "location_leave_one_session_out_class_coverage": {
            "fold_count": len(location_folds),
            "location_evaluation_valid": location_coverage_valid,
            "reason": (
                "Every held-out cell remains represented in location training."
                if location_coverage_valid
                else "At least one held-out occupied session contains cell classes absent from location training."
            ),
            "folds": location_folds,
        },
    }


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


if __name__ == "__main__":
    main()
