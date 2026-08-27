import csv
import json

from scripts.build_ml_dataset import build_ml_dataset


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


def clean_row(tx, rx, rssi, seq=1, pc_time_unix=1.0):
    return {
        "pc_time_iso": "2026-05-26T23:00:00",
        "pc_time_unix": str(pc_time_unix),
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


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["session_id", "clean_csv", "label", "cell", "row", "col", "split", "notes", "quality_status"],
        )
        writer.writeheader()
        writer.writerows(rows)


def manifest_row(clean_csv, label="OCCUPIED", quality_status="OK", session_id="session", cell="1", row="0", col="0"):
    return {
        "session_id": session_id,
        "clean_csv": str(clean_csv),
        "label": label,
        "cell": "" if label == "EMPTY" else cell,
        "row": "" if label == "EMPTY" else row,
        "col": "" if label == "EMPTY" else col,
        "split": "auto",
        "notes": "",
        "quality_status": quality_status,
    }


def write_baseline(path):
    link_means = {}
    link_stats = {}
    for tx in range(1, 7):
        for rx in range(1, 7):
            if tx == rx:
                continue
            key = f"{tx}->{rx}"
            link_means[key] = -60.0
            link_stats[key] = {"std_rssi": 2.0}
    path.write_text(json.dumps({"link_means": link_means, "link_stats": link_stats}), encoding="utf-8")


def test_build_ml_dataset_from_manifest_excludes_rx0(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    write_clean_csv(clean_csv, [clean_row(1, 0, -40), clean_row(1, 2, -64)])
    baseline.write_text(json.dumps({"link_means": {"1->0": -40.0, "1->2": -60.0}, "link_stats": {"1->2": {"std_rssi": 2.0}}}), encoding="utf-8")
    write_manifest(manifest, [manifest_row(clean_csv, session_id="cell_01")])

    rows = build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        include_heatmap_features=False,
        trim_start_seconds=0,
        trim_end_seconds=0,
        min_active_links=1,
    )

    assert len(rows) == 1
    saved = list(csv.DictReader(output.open("r", encoding="utf-8", newline="")))
    assert saved[0]["delta_1_2"] == "2.0"
    assert saved[0]["missing_1_2"] == "0"
    assert saved[0]["active_measurement_count"] == "1"
    assert "delta_1_0" not in saved[0]


def test_suspicious_sessions_excluded_by_default_and_included_when_requested(tmp_path):
    ok_csv = tmp_path / "ok.csv"
    suspicious_csv = tmp_path / "suspicious.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    write_clean_csv(ok_csv, [clean_row(1, 2, -64)])
    write_clean_csv(suspicious_csv, [clean_row(1, 2, -66)])
    write_baseline(baseline)
    write_manifest(
        manifest,
        [
            manifest_row(ok_csv, session_id="ok_session", quality_status="OK"),
            manifest_row(suspicious_csv, session_id="bad_session", quality_status="SUSPICIOUS"),
        ],
    )

    rows = build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        include_heatmap_features=False,
        trim_start_seconds=0,
        trim_end_seconds=0,
    )
    assert {row["session_id"] for row in rows} == {"ok_session"}

    rows = build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        include_heatmap_features=False,
        trim_start_seconds=0,
        trim_end_seconds=0,
        include_suspicious=True,
    )
    assert {row["session_id"] for row in rows} == {"ok_session", "bad_session"}


def test_fixed_30_delta_and_missing_features_created(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    write_clean_csv(clean_csv, [clean_row(1, 2, -64)])
    write_baseline(baseline)
    write_manifest(manifest, [manifest_row(clean_csv)])

    build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        include_heatmap_features=False,
        trim_start_seconds=0,
        trim_end_seconds=0,
    )

    saved = list(csv.DictReader(output.open("r", encoding="utf-8", newline="")))
    delta_columns = [column for column in saved[0] if column.startswith("delta_") and column[6:7].isdigit()]
    missing_columns = [column for column in saved[0] if column.startswith("missing_")]
    assert len(delta_columns) == 30
    assert len(missing_columns) == 30
    assert delta_columns[:5] == ["delta_1_2", "delta_1_3", "delta_1_4", "delta_1_5", "delta_1_6"]
    assert missing_columns[-5:] == ["missing_6_1", "missing_6_2", "missing_6_3", "missing_6_4", "missing_6_5"]


def test_trimming_removes_start_and_end_windows(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    rows = [clean_row(1, 2, -64, seq=index, pc_time_unix=float(index)) for index in range(0, 11)]
    write_clean_csv(clean_csv, rows)
    write_baseline(baseline)
    write_manifest(manifest, [manifest_row(clean_csv)])

    dataset_rows = build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        window_seconds=2.0,
        include_heatmap_features=False,
        trim_start_seconds=2.0,
        trim_end_seconds=2.0,
    )

    assert dataset_rows[0]["window_start"] >= 2.0
    assert dataset_rows[-1]["window_end"] <= 10.0
    assert all(row["window_index"] == index for index, row in enumerate(dataset_rows))


def test_labels_and_summary_json_are_created(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    occupied_csv = tmp_path / "occupied.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    write_clean_csv(empty_csv, [clean_row(1, 2, -60)])
    write_clean_csv(occupied_csv, [clean_row(1, 2, -64)])
    write_baseline(baseline)
    write_manifest(
        manifest,
        [
            manifest_row(empty_csv, label="EMPTY", session_id="empty"),
            manifest_row(occupied_csv, label="OCCUPIED", session_id="cell_01"),
        ],
    )

    rows = build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        include_heatmap_features=False,
        trim_start_seconds=0,
        trim_end_seconds=0,
    )

    empty_row = next(row for row in rows if row["label_binary"] == "EMPTY")
    occupied_row = next(row for row in rows if row["label_binary"] == "OCCUPIED")
    assert empty_row["label_cell"] == ""
    assert occupied_row["label_cell"] == 1
    assert occupied_row["true_row"] == 0
    assert occupied_row["true_col"] == 0

    summary = json.loads((tmp_path / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["total_rows"] == 2
    assert summary["rows_by_label_binary"] == {"EMPTY": 1, "OCCUPIED": 1}
    assert summary["low_active_window_count"] == 2


def test_summary_records_improved_rti_heatmap_feature_configuration(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    write_clean_csv(clean_csv, [clean_row(1, 2, -64)])
    write_baseline(baseline)
    write_manifest(manifest, [manifest_row(clean_csv)])

    build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        include_heatmap_features=True,
        trim_start_seconds=0,
        trim_end_seconds=0,
        smoothing_alpha=0.6,
        link_weighting="baseline_std",
        link_weight_epsilon=1.0,
        weight_model="gradual",
        ellipse_lambda=0.5,
    )

    summary = json.loads((tmp_path / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["rti_feature_config"] == {
        "delta_mode": "zscore",
        "zscore_epsilon": 1.0,
        "smoothing_alpha": 0.6,
        "link_weighting": "baseline_std",
        "link_weight_epsilon": 1.0,
        "weight_model": "gradual",
        "ellipse_lambda": 0.5,
    }


def test_richer_dataset_records_link_stats_and_overlapping_window_step(tmp_path):
    clean_csv = tmp_path / "clean.csv"
    manifest = tmp_path / "manifest.csv"
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "dataset.csv"

    write_clean_csv(
        clean_csv,
        [clean_row(1, 2, -64, seq=index, pc_time_unix=float(index)) for index in range(4)],
    )
    write_baseline(baseline)
    write_manifest(manifest, [manifest_row(clean_csv)])

    rows = build_ml_dataset(
        manifest=manifest,
        baseline=baseline,
        output=output,
        window_seconds=2.0,
        window_step_seconds=0.5,
        include_heatmap_features=False,
        include_link_window_stats=True,
        trim_start_seconds=0,
        trim_end_seconds=0,
    )

    summary = json.loads((tmp_path / "dataset_summary.json").read_text(encoding="utf-8"))
    assert len(rows) == 7
    assert summary["window_step_seconds"] == 0.5
    assert summary["include_link_window_stats"] is True
    assert "link_mean_rssi_1_2" in rows[0]
