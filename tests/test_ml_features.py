import csv

from host.ml.cell_mapping import cell_to_row_col
from host.ml.features import (
    DELTA_FEATURE_COLUMNS,
    DIRECTED_FEATURE_LINKS,
    LINK_WINDOW_STAT_FEATURE_COLUMNS,
    MANIFEST_COLUMNS,
    build_window_feature_row,
    dataset_fieldnames,
    directed_feature_links,
    load_manifest,
)


def record(tx, rx, rssi):
    return {"tx": str(tx), "rx": str(rx), "rssi": float(rssi), "link_key": f"{tx}->{rx}"}


def baseline_json():
    return {
        "link_means": {"1->2": -60.0, "2->1": -62.0},
        "link_stats": {"1->2": {"std_rssi": 2.0}, "2->1": {"std_rssi": 1.0}},
    }


def manifest_row(label="OCCUPIED", cell="1", row="0", col="0"):
    return {
        "session_id": "session",
        "clean_csv": "clean.csv",
        "label": label,
        "cell": cell,
        "row": row,
        "col": col,
        "split": "auto",
        "notes": "",
    }


def test_manifest_template_has_expected_columns():
    with open("data/ml/ml_manifest_template.csv", "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == MANIFEST_COLUMNS


def test_cell_mapping_is_correct():
    assert cell_to_row_col(1) == (0, 0)
    assert cell_to_row_col(16) == (3, 3)


def test_fixed_30_directed_feature_columns_are_created():
    links = directed_feature_links()

    assert len(links) == 30
    assert links[:5] == ["1->2", "1->3", "1->4", "1->5", "1->6"]
    assert links[-5:] == ["6->1", "6->2", "6->3", "6->4", "6->5"]
    assert len(DELTA_FEATURE_COLUMNS) == 30
    assert "delta_1_2" in dataset_fieldnames(include_heatmap_features=False)
    assert "missing_6_5" in dataset_fieldnames(include_heatmap_features=False)


def test_rx0_links_are_excluded_from_ml_features():
    row = build_window_feature_row(
        [record(1, 0, -40.0), record(1, 2, -64.0)],
        baseline_json(),
        manifest_row(),
        window_start=1.0,
        window_end=2.0,
        min_active_links=1,
        include_heatmap_features=False,
    )

    assert row["delta_1_2"] == 2.0
    assert row["missing_1_2"] == 0
    assert row["active_measurement_count"] == 1
    assert "delta_1_0" not in row


def test_missing_links_are_handled_with_zero_and_indicator():
    row = build_window_feature_row(
        [record(1, 2, -64.0)],
        baseline_json(),
        manifest_row(),
        window_start=1.0,
        window_end=2.0,
        min_active_links=1,
        include_heatmap_features=False,
    )

    assert row["delta_2_1"] == 0.0
    assert row["missing_2_1"] == 1
    assert row["active_link_ratio"] == 1 / len(DIRECTED_FEATURE_LINKS)


def test_optional_link_window_statistics_capture_rssi_detail_and_missing_links():
    row = build_window_feature_row(
        [record(1, 2, -64.0), record(1, 2, -60.0), record(2, 1, -63.0)],
        baseline_json(),
        manifest_row(),
        window_start=1.0,
        window_end=2.0,
        min_active_links=1,
        include_heatmap_features=False,
        include_link_window_stats=True,
    )

    assert row["link_mean_rssi_1_2"] == -62.0
    assert row["link_std_rssi_1_2"] == 2.0
    assert row["link_min_rssi_1_2"] == -64.0
    assert row["link_max_rssi_1_2"] == -60.0
    assert row["link_rssi_range_1_2"] == 4.0
    assert row["link_packet_count_1_2"] == 2
    assert row["link_missing_ratio_2_1"] == 0.5
    assert row["link_missing_ratio_1_3"] == 1.0
    assert row["link_delta_mean_from_baseline_1_2"] == -2.0
    assert row["link_delta_std_from_baseline_1_2"] == 2.0


def test_optional_link_window_stat_columns_are_stable_and_opt_in():
    basic = dataset_fieldnames(include_heatmap_features=False)
    richer = dataset_fieldnames(include_heatmap_features=False, include_link_window_stats=True)

    assert all(column not in basic for column in LINK_WINDOW_STAT_FEATURE_COLUMNS)
    assert len(LINK_WINDOW_STAT_FEATURE_COLUMNS) == 270
    assert richer[len(basic) - 4 : -4] == LINK_WINDOW_STAT_FEATURE_COLUMNS


def test_empty_samples_get_empty_label_fields():
    row = build_window_feature_row(
        [record(1, 2, -64.0)],
        baseline_json(),
        manifest_row(label="EMPTY", cell="", row="", col=""),
        window_start=1.0,
        window_end=2.0,
        include_heatmap_features=False,
    )

    assert row["label_binary"] == "EMPTY"
    assert row["label_cell"] == ""
    assert row["true_row"] == ""
    assert row["true_col"] == ""


def test_occupied_samples_get_cell_row_col():
    row = build_window_feature_row(
        [record(1, 2, -64.0)],
        baseline_json(),
        manifest_row(),
        window_start=1.0,
        window_end=2.0,
        include_heatmap_features=False,
    )

    assert row["label_binary"] == "OCCUPIED"
    assert row["label_cell"] == 1
    assert row["true_row"] == 0
    assert row["true_col"] == 0


def test_synthetic_manifest_loads_with_project_cell_mapping():
    rows = load_manifest("tests/fixtures/ml_manifest_all_cells.csv")

    assert len(rows) >= 17
    occupied_cells = {int(row["cell"]) for row in rows if row["label"] == "OCCUPIED"}
    assert occupied_cells == set(range(1, 17))
