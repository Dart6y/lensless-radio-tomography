import csv

from host.ml.cell_mapping import cell_to_row_col
from scripts.audit_ml_dataset import (
    MANIFEST_COLUMNS,
    audit_clean_csv,
    audit_dataset,
    infer_session_metadata,
)


FIELDNAMES = [
    "pc_time_iso",
    "pc_time_unix",
    "src_ip",
    "src_port",
    "format",
    "tx",
    "rx",
    "seq",
    "rssi",
    "node_ts",
    "payload_json",
]


def clean_row(tx, rx, seq, rssi, ts):
    return {
        "pc_time_iso": "2026-05-27T00:00:00",
        "pc_time_unix": str(ts),
        "src_ip": "192.0.2.2",
        "src_port": "5555",
        "format": "json",
        "tx": str(tx),
        "rx": str(rx),
        "seq": str(seq),
        "rssi": str(rssi),
        "node_ts": "123",
        "payload_json": "{}",
    }


def write_clean_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def test_audit_cell_number_to_row_col_mapping():
    assert cell_to_row_col(1) == (0, 0)
    assert cell_to_row_col(16) == (3, 3)


def test_audit_prefers_static_recording_folder_row_col(tmp_path):
    logs_root = tmp_path / "logs"
    clean_csv = logs_root / "ml_static_cell_04_r0_c3_2min_1" / "processed" / "clean_1.csv"

    metadata = infer_session_metadata(clean_csv, logs_root)

    assert metadata["cell"] == 4
    assert metadata["row"] == 0
    assert metadata["col"] == 3


def test_rx0_links_are_not_counted_as_directed_rti(tmp_path):
    logs_root = tmp_path / "logs"
    clean_csv = logs_root / "ml_static_cell_01_test" / "processed" / "clean_1.csv"
    write_clean_csv(clean_csv, [clean_row(1, 0, 1, -40, 1.0), clean_row(1, 2, 1, -60, 1.1)])

    result = audit_clean_csv(
        clean_csv,
        logs_root,
        node_ids=("1", "2"),
        expected_ap_links=["1->0", "2->0"],
        expected_rti_links=["1->2", "2->1"],
        expected_directed_links_count=2,
        expected_total_links=4,
        min_duration_seconds=0,
        min_active_links=1,
    )

    session = result["session"]
    assert session["ap_fallback_link_count"] == 1
    assert session["directed_rti_link_count"] == 1
    assert "1->0" not in session["missing_directed_rti_links"]


def test_missing_directed_links_are_detected(tmp_path):
    logs_root = tmp_path / "logs"
    clean_csv = logs_root / "ml_static_cell_01_test" / "processed" / "clean_1.csv"
    write_clean_csv(clean_csv, [clean_row(1, 2, 1, -60, 1.0)])

    result = audit_clean_csv(
        clean_csv,
        logs_root,
        node_ids=("1", "2"),
        expected_ap_links=["1->0", "2->0"],
        expected_rti_links=["1->2", "2->1"],
        expected_directed_links_count=2,
        expected_total_links=4,
        min_duration_seconds=0,
        min_active_links=1,
    )

    assert "2->1" in result["session"]["missing_directed_rti_links"]
    assert result["session"]["quality_status"] == "SUSPICIOUS"


def test_low_valid_frame_rate_is_flagged(tmp_path):
    logs_root = tmp_path / "logs"
    clean_csv = logs_root / "ml_static_cell_01_test" / "processed" / "clean_1.csv"
    write_clean_csv(clean_csv, [clean_row(1, 2, 1, -60, 1.0), clean_row(1, 2, 2, -61, 3.2)])

    result = audit_clean_csv(
        clean_csv,
        logs_root,
        node_ids=("1", "2"),
        expected_ap_links=["1->0", "2->0"],
        expected_rti_links=["1->2", "2->1"],
        expected_directed_links_count=2,
        expected_total_links=4,
        min_duration_seconds=0,
        window_seconds=2.0,
        min_active_links=2,
    )

    assert result["session"]["valid_frame_rate"] == 0.0
    assert "valid_frame_rate below 0.80" in result["session"]["suspicious_reasons"]


def test_short_static_session_is_flagged(tmp_path):
    logs_root = tmp_path / "logs"
    clean_csv = logs_root / "ml_static_cell_01_test" / "processed" / "clean_1.csv"
    write_clean_csv(clean_csv, [clean_row(1, 2, 1, -60, 1.0), clean_row(2, 1, 1, -60, 3.0)])

    result = audit_clean_csv(
        clean_csv,
        logs_root,
        node_ids=("1", "2"),
        expected_ap_links=["1->0", "2->0"],
        expected_rti_links=["1->2", "2->1"],
        expected_directed_links_count=2,
        expected_total_links=4,
        min_duration_seconds=90,
        min_active_links=1,
    )

    assert "static cell duration below 90s" in result["session"]["suspicious_reasons"]


def test_audit_script_writes_outputs_and_manifest_columns(tmp_path, monkeypatch):
    logs_root = tmp_path / "logs"
    output_dir = tmp_path / "audit"
    monkeypatch.chdir(tmp_path)
    write_clean_csv(
        logs_root / "empty_room_log" / "processed" / "clean_empty.csv",
        [
            clean_row(1, 0, 1, -40, 1.0),
            clean_row(2, 0, 1, -41, 1.1),
            clean_row(1, 2, 1, -60, 1.2),
            clean_row(2, 1, 1, -61, 1.3),
        ],
    )
    write_clean_csv(
        logs_root / "ml_static_cell_01_test" / "processed" / "clean_cell.csv",
        [
            clean_row(1, 0, 1, -40, 1.0),
            clean_row(2, 0, 1, -41, 1.1),
            clean_row(1, 2, 1, -60, 1.2),
            clean_row(2, 1, 1, -61, 1.3),
        ],
    )

    result = audit_dataset(
        logs_root=logs_root,
        output_dir=output_dir,
        expected_nodes=2,
        min_duration_seconds=0,
        expected_directed_links_count=2,
        expected_total_links=4,
        window_seconds=2.0,
        min_active_links=2,
    )

    assert result["summary"]["session_count"] == 2
    assert (output_dir / "dataset_audit_summary.json").exists()
    assert (output_dir / "dataset_audit_sessions.csv").exists()
    assert (output_dir / "dataset_audit_link_quality.csv").exists()
    assert (output_dir / "bad_or_suspicious_sessions.csv").exists()
    assert (output_dir / "link_coverage_overview.png").exists()

    with open("data/ml/ml_manifest_spunnn_draft.csv", "r", encoding="utf-8", newline="") as f:
        assert next(csv.reader(f)) == MANIFEST_COLUMNS
