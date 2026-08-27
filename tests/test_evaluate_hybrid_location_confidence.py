import csv

from scripts.evaluate_hybrid_location_confidence import (
    evaluate_display_method,
    load_static_sessions,
)


def test_static_session_loader_preserves_manifest_folder_encoded_coordinates(tmp_path):
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["session_id", "clean_csv", "label", "cell", "row", "col", "split", "notes", "quality_status"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "session_id": "ml_static_cell_15",
                "clean_csv": "wifi_sensing_logs/ml_static_cell_15_r2_c3_2min_1/processed/clean.csv",
                "label": "OCCUPIED",
                "cell": "15",
                "row": "2",
                "col": "3",
                "split": "auto",
                "notes": "",
                "quality_status": "OK",
            }
        )

    sessions = load_static_sessions(manifest)

    assert sessions[0]["ground_truth_cell"] == 15
    assert sessions[0]["ground_truth_row"] == 2
    assert sessions[0]["ground_truth_col"] == 3


def test_display_method_reports_exact_adjacent_hidden_and_coverage():
    frames = [
        {"_ground_truth_row": 2, "_ground_truth_col": 3, "coordinate": (2.0, 3.0)},
        {"_ground_truth_row": 2, "_ground_truth_col": 3, "coordinate": (2.0, 2.0)},
        {"_ground_truth_row": 2, "_ground_truth_col": 3, "coordinate": (0.0, 0.0)},
        {"_ground_truth_row": 2, "_ground_truth_col": 3, "coordinate": None},
    ]

    metrics = evaluate_display_method("test", frames, lambda frame: frame["coordinate"])

    assert metrics["Exact count"] == 1
    assert metrics["Adjacent count"] == 2
    assert metrics["Incorrect count"] == 1
    assert metrics["Hidden uncertain count"] == 1
    assert metrics["Displayed coverage"] == "75.00%"
