import json

import pandas as pd

from scripts.sweep_ml_presence_threshold import (
    SWEEP_THRESHOLDS,
    evaluate_threshold,
    run_sweep,
    select_threshold,
)


def test_evaluate_threshold_reports_binary_presence_metrics():
    result = evaluate_threshold(
        ["OCCUPIED", "OCCUPIED", "EMPTY", "EMPTY"],
        [0.95, 0.40, 0.80, 0.10],
        threshold=0.50,
    )

    assert result["tp"] == 1
    assert result["tn"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["accuracy"] == 0.5
    assert result["recall"] == 0.5
    assert result["false_occupied_rate"] == 0.5
    assert result["false_empty_rate"] == 0.5


def test_select_threshold_prefers_lowest_fp_rate_inside_recall_range():
    selection = select_threshold(
        [
            {"threshold": 0.60, "recall": 0.98, "false_occupied_rate": 0.20, "f1_score": 0.90},
            {"threshold": 0.70, "recall": 0.96, "false_occupied_rate": 0.10, "f1_score": 0.88},
            {"threshold": 0.80, "recall": 0.94, "false_occupied_rate": 0.05, "f1_score": 0.87},
        ]
    )

    assert selection["selection_status"] == "recall_inside_requested_range"
    assert selection["selected"]["threshold"] == 0.70


def test_select_threshold_reports_honest_fallback_when_range_is_unavailable():
    selection = select_threshold(
        [
            {"threshold": 0.60, "recall": 1.00, "false_occupied_rate": 0.20, "f1_score": 0.88},
            {"threshold": 0.70, "recall": 0.93, "false_occupied_rate": 0.10, "f1_score": 0.90},
        ]
    )

    assert selection["selection_status"] == "no_threshold_inside_requested_recall_range"
    assert selection["selected"]["threshold"] == 0.70


def test_run_sweep_creates_requested_artifacts_from_saved_probabilities(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    pd.DataFrame(
        [
            {"model": "presence", "true_label": "OCCUPIED", "occupied_probability": 0.96},
            {"model": "presence", "true_label": "OCCUPIED", "occupied_probability": 0.72},
            {"model": "presence", "true_label": "EMPTY", "occupied_probability": 0.65},
            {"model": "presence", "true_label": "EMPTY", "occupied_probability": 0.12},
        ]
    ).to_csv(model_dir / "predictions.csv", index=False)
    output_dir = tmp_path / "report"

    summary = run_sweep(model_dir, output_dir)

    assert summary["positive_class"] == "OCCUPIED"
    assert summary["thresholds_tested"] == list(SWEEP_THRESHOLDS)
    assert (output_dir / "presence_threshold_sweep.csv").exists()
    assert (output_dir / "presence_threshold_sweep_summary.json").exists()
    assert (output_dir / "table_presence_threshold_selected.csv").exists()
    assert (output_dir / "table_presence_threshold_selected.png").exists()
    assert (output_dir / "figure_presence_threshold_tradeoff.png").exists()
    assert (output_dir / "presence_threshold_live_recommendation.txt").exists()
    saved_summary = json.loads((output_dir / "presence_threshold_sweep_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["evaluation_scope"] == "saved prediction probabilities"
