import json

import pandas as pd

from scripts.make_ml_lavender_report_artifacts import (
    build_cell_results_table,
    build_class_distribution,
    build_presence_metrics_table,
    generate_artifacts,
)


def test_class_distribution_counts_and_percentages():
    dataset = pd.DataFrame({"label_binary": ["EMPTY", "OCCUPIED", "OCCUPIED"]})

    table = build_class_distribution(dataset)

    assert table.to_dict(orient="records") == [
        {"Class": "EMPTY", "Window count": 1, "Percentage": 1 / 3},
        {"Class": "OCCUPIED", "Window count": 2, "Percentage": 2 / 3},
    ]


def test_presence_metrics_include_confusion_counts_and_rates():
    metrics = {
        "accuracy": 0.9,
        "precision": 0.8,
        "recall": 0.7,
        "f1": 0.75,
        "false_occupied_rate": 0.2,
        "false_empty_rate": 0.3,
        "confusion_matrix": {
            "labels": ["EMPTY", "OCCUPIED"],
            "values": [[8, 2], [3, 7]],
        },
    }

    table = build_presence_metrics_table(metrics)
    by_metric = {row["Metric"]: row for row in table.to_dict(orient="records")}

    assert by_metric["False positive count"]["Value"] == 2
    assert by_metric["False negative count"]["Value"] == 3
    assert by_metric["False positive rate"]["Formatted value"] == "2 / 10 (20.00%)"
    assert by_metric["False negative rate"]["Formatted value"] == "3 / 10 (30.00%)"


def test_cell_results_use_occupied_dataset_support_and_session_metrics():
    dataset = pd.DataFrame(
        {
            "label_binary": ["OCCUPIED", "OCCUPIED", "OCCUPIED", "EMPTY"],
            "label_cell": [1, 1, 2, ""],
        }
    )
    location_metrics = {
        "per_cell_accuracy": {"1": 0.5, "2": 1.0},
        "confusion_matrix": {
            "labels": [1, 2],
            "values": [[1, 1], [0, 1]],
        },
    }

    table = build_cell_results_table(dataset, location_metrics)
    rows = {int(row["Cell"]): row for row in table.to_dict(orient="records")}

    assert rows[1]["Occupied feature windows"] == 2
    assert rows[1]["Test windows"] == 2
    assert rows[1]["Correct predictions"] == 1
    assert rows[2]["Occupied feature windows"] == 1
    assert rows[2]["Exact accuracy"] == 1.0


def test_generate_artifacts_writes_expected_files(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    summary_path = tmp_path / "dataset_summary.json"
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "out"
    model_dir.mkdir()
    dataset = pd.DataFrame(
        {
            "label_binary": ["EMPTY", "EMPTY", "OCCUPIED", "OCCUPIED"],
            "label_cell": ["", "", 1, 2],
        }
    )
    dataset.to_csv(dataset_path, index=False)
    summary_path.write_text(
        json.dumps({"sessions_used": ["empty_session", "cell_1", "cell_2"]}),
        encoding="utf-8",
    )
    session_metrics = {
        "presence": {
            "accuracy": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "false_occupied_rate": 0.0,
            "false_empty_rate": 0.0,
            "confusion_matrix": {
                "labels": ["EMPTY", "OCCUPIED"],
                "values": [[2, 0], [0, 2]],
            },
        },
        "location": {
            "exact_cell_accuracy": 1.0,
            "adjacent_cell_accuracy": 1.0,
            "macro_f1": 1.0,
            "weighted_f1": 1.0,
            "mean_manhattan_cell_error": 0.0,
            "per_cell_accuracy": {"1": 1.0, "2": 1.0},
            "confusion_matrix": {
                "labels": [1, 2],
                "values": [[1, 0], [0, 1]],
            },
        },
        "presence_split": {"method": "session_aware", "session_leakage_detected": False},
        "location_split": {"method": "class_covered_session_aware", "session_leakage_detected": False},
    }
    (model_dir / "session_split_metrics.json").write_text(json.dumps(session_metrics), encoding="utf-8")
    (model_dir / "metrics.json").write_text(json.dumps({"presence": session_metrics["presence"]}), encoding="utf-8")

    summary = generate_artifacts(dataset_path, summary_path, model_dir, output_dir)

    assert summary["total_windows"] == 4
    assert (output_dir / "ml_class_distribution_lavender.png").exists()
    assert (output_dir / "ml_presence_confusion_matrix_lavender.csv").exists()
    assert (output_dir / "ml_cell_prediction_results_lavender.md").exists()
    assert (output_dir / "ml_cell_overall_metrics_lavender.csv").exists()
    assert (output_dir / "ml_cell_overall_metrics_lavender.png").exists()
    assert (output_dir / "ml_lavender_results_note.md").exists()
