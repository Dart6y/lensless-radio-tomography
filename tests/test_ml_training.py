import csv
import json

from host.ml.features import dataset_fieldnames
from scripts.train_ml_models import (
    _balance_training_indices,
    _class_covered_session_split_indices,
    _location_evaluation_diagnostic,
    _load_ml_dependencies,
    _recommended_split_name,
    _split_indices,
    build_argparser,
    train_ml_models,
)

import pytest


def write_synthetic_dataset(path, include_link_window_stats=False):
    fieldnames = dataset_fieldnames(
        include_heatmap_features=False,
        include_link_window_stats=include_link_window_stats,
    )
    rows = []
    for index in range(12):
        label = "EMPTY" if index < 6 else "OCCUPIED"
        cell = "" if label == "EMPTY" else (1 if index % 2 == 0 else 2)
        row = {
            "session_id": f"session_{index}",
            "window_start": float(index),
            "window_end": float(index + 1),
            "source_csv": "clean.csv",
            "split": "auto",
            "notes": "",
            "packet_count": 30,
            "active_measurement_count": 30,
            "active_link_ratio": 1.0,
            "presence_score_top5": 0.1 if label == "EMPTY" else 4.0,
            "mean_delta": 0.1 if label == "EMPTY" else 2.0,
            "max_delta": 0.2 if label == "EMPTY" else 5.0,
            "changed_link_count": 2 if label == "EMPTY" else 18,
            "confidence": "VALID",
            "delta_mode": "zscore",
            "zscore_epsilon": 1.0,
            "label_binary": label,
            "label_cell": cell,
            "true_row": "" if label == "EMPTY" else (3 if cell == 1 else 3),
            "true_col": "" if label == "EMPTY" else (3 if cell == 1 else 2),
        }
        for field in fieldnames:
            row.setdefault(field, 0.0)
        rows.append(row)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_train_script_writes_models_and_metrics(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")

    dataset_path = tmp_path / "dataset.csv"
    output_dir = tmp_path / "models"
    write_synthetic_dataset(dataset_path)

    train_ml_models(
        dataset=dataset_path,
        output_dir=output_dir,
        random_seed=42,
        test_size=0.25,
        session_aware_split=False,
    )

    assert (output_dir / "presence_model.joblib").exists()
    assert (output_dir / "location_model.joblib").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "training_summary.json").exists()
    assert (output_dir / "presence_confusion_matrix.csv").exists()
    assert (output_dir / "location_confusion_matrix.csv").exists()
    assert (output_dir / "feature_importance.csv").exists()
    assert (output_dir / "predictions.csv").exists()
    assert (output_dir / "random_split_metrics.json").exists()
    assert (output_dir / "session_split_metrics.json").exists()
    assert (output_dir / "rti_feature_config.json").exists()
    assert (output_dir / "cross_validation_diagnostics.json").exists()

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "presence" in metrics
    assert "location" in metrics
    assert "balanced_accuracy" in metrics["presence"]
    assert "per_cell_accuracy" in metrics["location"]
    assert metrics["recommended_for_dissertation"] == "session_aware_split"
    assert "random_window_split" in metrics
    assert "session_aware_split" in metrics
    assert metrics["rti_feature_config"]["weight_model"] == "binary"
    assert "location_evaluation" in metrics
    assert "macro_f1" in metrics["location"]
    assert "weighted_f1" in metrics["location"]


def test_training_accepts_richer_link_window_features(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")

    dataset_path = tmp_path / "richer_dataset.csv"
    output_dir = tmp_path / "richer_models"
    write_synthetic_dataset(dataset_path, include_link_window_stats=True)

    train_ml_models(dataset=dataset_path, output_dir=output_dir, random_seed=42, test_size=0.25)

    feature_columns = json.loads((output_dir / "feature_columns.json").read_text(encoding="utf-8"))["feature_columns"]
    assert "link_mean_rssi_1_2" in feature_columns
    assert "link_missing_ratio_6_5" in feature_columns


def test_session_aware_split_keeps_sessions_out_of_both_folds():
    deps = _load_ml_dependencies()
    rows = [
        {"session_id": "empty_a"},
        {"session_id": "empty_a"},
        {"session_id": "empty_b"},
        {"session_id": "empty_b"},
        {"session_id": "occupied_a"},
        {"session_id": "occupied_a"},
        {"session_id": "occupied_b"},
        {"session_id": "occupied_b"},
    ]
    labels = ["EMPTY", "EMPTY", "EMPTY", "EMPTY", "OCCUPIED", "OCCUPIED", "OCCUPIED", "OCCUPIED"]

    split = _split_indices(rows, labels, 0.5, 42, True, deps, require_all_labels=True)

    assert split["method"] == "session_aware"
    assert split["session_leakage_detected"] is False
    assert set(split["train_session_ids"]).isdisjoint(split["test_session_ids"])


def test_session_aware_split_falls_back_safely_with_warning():
    deps = _load_ml_dependencies()
    rows = [{"session_id": "only_session"} for _ in range(6)]
    labels = ["EMPTY", "EMPTY", "EMPTY", "OCCUPIED", "OCCUPIED", "OCCUPIED"]

    split = _split_indices(rows, labels, 0.33, 42, True, deps, require_all_labels=True)

    assert split["method"] == "random_window"
    assert "fewer than two" in split["warning"]


def test_class_covered_session_split_holds_out_one_session_per_label():
    rows = []
    labels = []
    for label in (1, 2, 3):
        for repeat in (1, 2):
            for _ in range(2):
                rows.append({"session_id": f"cell_{label}_repeat_{repeat}"})
                labels.append(label)

    split = _class_covered_session_split_indices(rows, labels, random_seed=42)

    assert split["method"] == "class_covered_session_aware"
    assert split["session_leakage_detected"] is False
    assert set(split["train_session_ids"]).isdisjoint(split["test_session_ids"])
    assert split["labels_missing_from_train"] == []
    assert split["labels_missing_from_test"] == []
    assert len(split["test_session_ids"]) == 3


def test_class_covered_session_split_is_recommended_for_reporting():
    result = {
        "presence_split": {"method": "session_aware"},
        "location_split": {"method": "class_covered_session_aware"},
    }

    assert _recommended_split_name(result) == "session_aware_split"


def test_balance_train_undersamples_training_only():
    indices = list(range(8))
    labels = ["EMPTY"] * 6 + ["OCCUPIED"] * 2

    balanced, summary = _balance_training_indices(indices, labels, random_seed=42, enabled=True)

    assert len(balanced) == 4
    assert summary["before_class_counts"] == {"EMPTY": 6, "OCCUPIED": 2}
    assert summary["after_class_counts"] == {"EMPTY": 2, "OCCUPIED": 2}
    assert set(balanced).issubset(indices)


def test_training_summary_records_sessions_and_training_balance(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")

    dataset_path = tmp_path / "dataset.csv"
    output_dir = tmp_path / "models"
    write_synthetic_dataset(dataset_path)

    train_ml_models(
        dataset=dataset_path,
        output_dir=output_dir,
        random_seed=42,
        test_size=0.25,
        session_aware_split=True,
        balance_train=True,
    )

    summary = json.loads((output_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["balance_train"] is True
    assert summary["saved_model_training_scope"] == "all_dataset_rows_after_evaluation"
    assert summary["presence_split"]["session_leakage_detected"] is False
    assert set(summary["presence_split"]["train_session_ids"]).isdisjoint(summary["presence_split"]["test_session_ids"])
    assert summary["presence_split"]["balance"]["enabled"] is True
    joblib = pytest.importorskip("joblib")
    location_model = joblib.load(output_dir / "location_model.joblib")
    assert set(location_model.classes_) == {1, 2}


def test_session_split_warns_when_held_out_labels_are_absent_from_training():
    deps = _load_ml_dependencies()
    rows = [{"session_id": f"cell_{label}"} for label in range(1, 5)]
    labels = [1, 2, 3, 4]

    split = _split_indices(rows, labels, 0.25, 42, True, deps)

    assert split["method"] == "session_aware"
    assert split["warning"].startswith("Some held-out labels are absent from training:")
    assert split["labels_missing_from_train"]


def test_argparser_accepts_balance_train():
    args = build_argparser().parse_args(
        [
            "--dataset",
            "dataset.csv",
            "--output-dir",
            "models",
            "--session-aware-split",
            "true",
            "--balance-train",
            "true",
            "--location-split-mode",
            "class_covered_session_aware",
        ]
    )

    assert args.session_aware_split is True
    assert args.balance_train is True
    assert args.location_split_mode == "class_covered_session_aware"


def test_class_covered_location_diagnostic_is_invalid_without_repeat_sessions():
    rows = [
        {"session_id": "empty", "label_binary": "EMPTY", "label_cell": ""},
        {"session_id": "cell_1", "label_binary": "OCCUPIED", "label_cell": "1"},
        {"session_id": "cell_2", "label_binary": "OCCUPIED", "label_cell": "2"},
    ]
    session_result = {
        "location_split": {
            "labels_missing_from_train": ["2"],
        }
    }

    diagnostic = _location_evaluation_diagnostic(rows, "class_covered_session_aware", session_result)

    assert diagnostic["location_evaluation_valid"] is False
    assert diagnostic["cells_without_repeated_sessions"] == ["1", "2"]
    assert "Collect repeated independent recordings" in diagnostic["reason"]
