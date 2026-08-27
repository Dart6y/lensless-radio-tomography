import pandas as pd

from host.ml.features import DIRECTED_FEATURE_LINKS
from scripts.make_location_model_report_tables import (
    build_balanced_metrics_table,
    build_cell_support_table,
    build_clean_per_cell_accuracy_table,
    build_clean_results_table,
    build_compact_summary_table,
    location_prediction_metrics,
    render_table,
    run_class_balanced_location_evaluation,
    stratified_occupied_split,
)


def synthetic_dataset(samples_per_cell=8):
    rows = []
    for cell in range(1, 17):
        for sample in range(samples_per_cell):
            rows.append(
                {
                    "label_binary": "OCCUPIED",
                    "label_cell": cell,
                    "feature_cell": float(cell),
                    "feature_sample": float(sample),
                }
            )
    rows.append({"label_binary": "EMPTY", "label_cell": "", "feature_cell": 0.0, "feature_sample": 0.0})
    return pd.DataFrame(rows)


def test_stratified_occupied_split_preserves_all_16_classes():
    train, test = stratified_occupied_split(synthetic_dataset(), test_size=0.30, random_seed=42)

    assert sorted(train["label_cell"].unique()) == list(range(1, 17))
    assert sorted(test["label_cell"].unique()) == list(range(1, 17))
    assert set(train["label_binary"]) == {"OCCUPIED"}
    assert set(test["label_binary"]) == {"OCCUPIED"}


def test_location_metrics_include_macro_f1_and_manhattan_error():
    metrics = location_prediction_metrics([1, 1, 16], [1, 2, 12])

    assert metrics["exact_cell_accuracy"] == 1 / 3
    assert metrics["adjacent_cell_accuracy"] == 1.0
    assert metrics["mean_manhattan_cell_error"] == 2 / 3
    assert "macro_f1" in metrics
    assert metrics["per_cell"]["1"]["test_windows"] == 2


def test_reporting_only_balanced_evaluation_tests_row_column_alternative():
    evaluation = run_class_balanced_location_evaluation(
        synthetic_dataset(),
        ["feature_cell", "feature_sample"],
        test_size=0.30,
        random_seed=42,
    )

    assert evaluation["evaluation"] == "class-balanced window-level location evaluation"
    assert evaluation["train_classes"] == list(range(1, 17))
    assert evaluation["test_classes"] == list(range(1, 17))
    assert evaluation["cell_classifier"]["classes"] == 16
    assert evaluation["row_column_alternative"]["tested"] is True
    assert evaluation["row_column_alternative"]["used_for_live_inference"] is False


def test_report_table_uses_supplied_metrics_and_renders_png(tmp_path):
    balanced = {
        "cell_classifier": {
            "test_windows": 32,
            "classes": 16,
            "exact_cell_accuracy": 0.75,
            "adjacent_cell_accuracy": 0.875,
            "macro_f1": 0.70,
            "mean_manhattan_cell_error": 0.25,
            "per_cell": {
                str(cell): {
                    "dataset_windows": 4,
                    "test_windows": 2,
                    "exact_cell_accuracy": 0.5,
                    "adjacent_cell_accuracy": 1.0,
                }
                for cell in range(1, 17)
            },
        },
        "target_classes": list(range(1, 17)),
    }
    random_metrics = {
        "location": {
            "exact_cell_accuracy": 0.60,
            "adjacent_cell_accuracy": 0.80,
            "mean_manhattan_cell_error": 0.50,
            "confusion_matrix": {"labels": [1, 2], "values": [[2, 1], [0, 3]]},
        }
    }
    metrics = {"location_evaluation": {"location_evaluation_valid": False, "reason": "test reason"}}
    table = build_balanced_metrics_table(metrics, random_metrics, {}, balanced)
    support = build_cell_support_table(balanced)
    output = tmp_path / "table.png"

    render_table(
        table,
        output,
        "Test",
        figsize=(10.0, 3.0),
        col_widths=[0.16, 0.17, 0.08, 0.06, 0.09, 0.09, 0.08, 0.10, 0.22],
    )

    assert table.iloc[1]["Exact accuracy"] == "75.00%"
    assert support.iloc[0]["Dataset windows"] == 4
    assert output.exists()


def test_ml_directed_feature_links_still_exclude_ap_fallback_rx_zero():
    assert len(DIRECTED_FEATURE_LINKS) == 30
    assert all(not link.endswith("->0") for link in DIRECTED_FEATURE_LINKS)


def test_clean_report_tables_use_calculated_values_without_placeholders():
    balanced = {
        "cell_classifier": {
            "test_windows": 32,
            "classes": 16,
            "exact_cell_accuracy": 0.75,
            "adjacent_cell_accuracy": 0.875,
            "mean_manhattan_cell_error": 0.25,
            "per_cell": {
                str(cell): {
                    "dataset_windows": 4,
                    "test_windows": 2,
                    "correct_exact_predictions": 1,
                    "exact_cell_accuracy": 0.5,
                    "correct_adjacent_predictions": 2,
                    "adjacent_cell_accuracy": 1.0,
                }
                for cell in range(1, 17)
            },
        },
        "target_classes": list(range(1, 17)),
    }
    random_metrics = {
        "location": {
            "exact_cell_accuracy": 0.60,
            "adjacent_cell_accuracy": 0.80,
        }
    }
    stability = {
        "best_configuration": {
            "displayed_cell_frame_count": 24,
            "per_cell_displayed_accuracy": {str(cell): {} for cell in range(1, 17)},
            "displayed_exact_cell_accuracy": 0.70,
            "displayed_adjacent_cell_accuracy": 0.90,
        }
    }
    dataset = synthetic_dataset()

    results = build_clean_results_table(random_metrics, balanced, stability)
    per_cell = build_clean_per_cell_accuracy_table(balanced)
    compact = build_compact_summary_table(dataset, random_metrics, balanced)

    assert "N/A" not in results.to_csv(index=False)
    assert len(per_cell) == 16
    assert per_cell.iloc[0]["Correct exact predictions"] == 1
    assert compact.loc[compact["Item"] == "Target classes", "Value"].iloc[0] == 16
