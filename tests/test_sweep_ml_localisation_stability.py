import csv
import json

from scripts.sweep_ml_localisation_stability import (
    OUTPUT_COLUMNS,
    SWEEP_MIN_LOCATION_PROBAS,
    SWEEP_REQUIRE_RTI_CONSISTENCY,
    SWEEP_RTI_MAX_MANHATTAN_DISTANCES,
    SWEEP_SMOOTHING_WINDOWS,
    evaluate_configuration,
    select_best_configuration,
    write_sweep_outputs,
)


def occupied_frame(cell, probability=0.9, peak_cell=None):
    return {
        "ml_presence": "OCCUPIED",
        "ml_presence_after_threshold": "OCCUPIED",
        "ml_cell_raw": cell,
        "ml_location_proba": probability,
        "ml_cell_proba": probability,
        "peak_cell": peak_cell,
    }


def replay_sessions():
    return [
        {
            "session_id": "cell_7",
            "ground_truth_cell": 7,
            "frames": [
                occupied_frame(7, 0.90),
                occupied_frame(8, 0.40),
                occupied_frame(7, 0.85),
            ],
        }
    ]


def test_requested_sweep_grid_has_112_configurations():
    assert (
        len(SWEEP_SMOOTHING_WINDOWS)
        * len(SWEEP_MIN_LOCATION_PROBAS)
        * len(SWEEP_REQUIRE_RTI_CONSISTENCY)
        * len(SWEEP_RTI_MAX_MANHATTAN_DISTANCES)
        == 112
    )


def test_evaluate_configuration_reports_coverage_switches_and_accuracy():
    result = evaluate_configuration(
        replay_sessions(),
        smoothing_window=3,
        min_location_proba=0.5,
        require_rti_consistency=False,
        rti_max_manhattan_distance=1,
    )

    assert result["raw_cell_switch_count"] == 2
    assert result["smoothed_cell_switch_count"] == 0
    assert result["displayed_cell_switch_count"] == 0
    assert result["displayed_cell_frame_count"] == 2
    assert result["hidden_frame_count"] == 1
    assert result["displayed_frame_coverage"] == 2 / 3
    assert result["displayed_exact_cell_accuracy"] == 1.0


def test_selection_prefers_highest_coverage_inside_accuracy_range():
    legacy = {"displayed_cell_switch_count": 9}
    lower_coverage = {
        "displayed_exact_cell_accuracy": 0.98,
        "displayed_frame_coverage": 0.60,
        "displayed_cell_switch_count": 2,
        "ml_require_rti_consistency": False,
        "ml_cell_smoothing_window": 5,
        "ml_min_location_proba": 0.6,
        "ml_rti_max_manhattan_distance": 1,
    }
    higher_coverage = {
        **lower_coverage,
        "displayed_frame_coverage": 0.75,
        "displayed_cell_switch_count": 4,
    }

    selection = select_best_configuration([lower_coverage, higher_coverage], legacy)

    assert selection["selection_status"] == "inside_requested_accuracy_range"
    assert selection["best_configuration"] == higher_coverage


def test_write_sweep_outputs_creates_csv_and_summary(tmp_path):
    result = evaluate_configuration(
        replay_sessions(),
        smoothing_window=3,
        min_location_proba=0.5,
        require_rti_consistency=False,
        rti_max_manhattan_distance=1,
    )
    output_csv = tmp_path / "sweep.csv"
    output_summary = tmp_path / "summary.json"

    write_sweep_outputs([result], {"best_configuration": result}, output_csv, output_summary)

    saved_rows = list(csv.DictReader(output_csv.open("r", encoding="utf-8", newline="")))
    assert list(saved_rows[0]) == OUTPUT_COLUMNS
    assert json.loads(saved_rows[0]["per_cell_displayed_accuracy"])["7"]["session_id"] == "cell_7"
    assert json.loads(output_summary.read_text(encoding="utf-8"))["best_configuration"]["hidden_frame_count"] == 1
