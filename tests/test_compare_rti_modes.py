import csv
import json

from scripts.compare_rti_modes import METRIC_COLUMNS, build_argparser, run_comparison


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


def clean_csv_row(tx="1", rx="2", seq="1", rssi="-61.0", pc_time_unix="1.0"):
    return {
        "pc_time_iso": "2026-05-25T18:48:11.000",
        "pc_time_unix": pc_time_unix,
        "src_ip": "192.0.2.10",
        "src_port": "5555",
        "format": "json",
        "tx": tx,
        "rx": rx,
        "seq": seq,
        "rssi": rssi,
        "node_ts": "123456",
        "payload_json": "{}",
    }


def write_clean_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def baseline_json():
    link_means = {
        "1->0": -40.0,
        "1->2": -60.0,
        "2->1": -61.0,
        "1->3": -62.0,
    }
    return {
        "created_at": "2026-05-25T00:00:00+00:00",
        "source_file": "baseline.csv",
        "min_samples_per_link": 1,
        "node_ids": ["1", "2", "3", "4", "5", "6"],
        "link_means": link_means,
        "link_counts": {key: 10 for key in link_means},
        "link_stats": {
            "1->2": {"std_rssi": 2.0},
            "2->1": {"std_rssi": 2.5},
            "1->3": {"std_rssi": 3.0},
        },
        "weak_links": [],
    }


def geometry_json():
    return {
        "area_width_m": 2.0,
        "area_height_m": 2.0,
        "grid_rows": 4,
        "grid_cols": 4,
        "nodes": {
            "1": [0.0, 0.0],
            "2": [1.0, 0.0],
            "3": [2.0, 0.0],
            "4": [2.0, 2.0],
            "5": [1.0, 2.0],
            "6": [0.0, 2.0],
        },
    }


def make_inputs(tmp_path):
    csv_path = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    geometry_path = tmp_path / "nodes.json"
    write_clean_csv(
        csv_path,
        [
            clean_csv_row(tx="1", rx="0", seq="1", rssi="-42.0", pc_time_unix="1.0"),
            clean_csv_row(tx="1", rx="2", seq="1", rssi="-64.0", pc_time_unix="1.1"),
            clean_csv_row(tx="2", rx="1", seq="1", rssi="-65.0", pc_time_unix="1.2"),
            clean_csv_row(tx="1", rx="3", seq="1", rssi="-66.0", pc_time_unix="1.3"),
            clean_csv_row(tx="1", rx="0", seq="2", rssi="-43.0", pc_time_unix="2.1"),
            clean_csv_row(tx="1", rx="2", seq="2", rssi="-63.0", pc_time_unix="2.2"),
            clean_csv_row(tx="2", rx="1", seq="2", rssi="-64.0", pc_time_unix="2.3"),
            clean_csv_row(tx="1", rx="3", seq="2", rssi="-65.0", pc_time_unix="2.4"),
        ],
    )
    write_json(baseline_path, baseline_json())
    write_json(geometry_path, geometry_json())
    return csv_path, baseline_path, geometry_path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_comparison_creates_outputs_and_excludes_rx0(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(tmp_path)
    output_dir = tmp_path / "comparison"

    summary = run_comparison(
        csv_path,
        baseline_path,
        geometry_path,
        output_dir,
        window_seconds=1.0,
        min_active_links=3,
        experiment_label="synthetic comparison",
        notes="unit test",
    )

    expected_files = [
        "basic_frames.jsonl",
        "improved_frames.jsonl",
        "comparison_summary.json",
        "comparison_metrics.csv",
        "comparison_overview.png",
    ]
    for name in expected_files:
        path = output_dir / name
        assert path.exists()
        assert path.stat().st_size > 0

    basic_frames = load_jsonl(output_dir / "basic_frames.jsonl")
    improved_frames = load_jsonl(output_dir / "improved_frames.jsonl")

    assert summary["basic"]["total_frames"] == len(basic_frames)
    assert summary["improved"]["total_frames"] == len(improved_frames)
    assert summary["mode_configurations"]["basic"]["delta_mode"] == "absolute"
    assert summary["mode_configurations"]["basic"]["weight_model"] == "binary"
    assert summary["mode_configurations"]["improved"]["delta_mode"] == "zscore"
    assert summary["mode_configurations"]["improved"]["weight_model"] == "gradual"
    assert all("->0" not in link for frame in basic_frames for link in frame["active_links"])
    assert all("->0" not in link for frame in improved_frames for link in frame["active_links"])


def test_comparison_summary_json_contains_both_configurations(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(tmp_path)
    output_dir = tmp_path / "comparison"

    run_comparison(csv_path, baseline_path, geometry_path, output_dir, min_active_links=3)

    summary = json.loads((output_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    assert "basic" in summary
    assert "improved" in summary
    assert "mode_configurations" in summary
    assert summary["mode_configurations"]["basic"]["link_weighting"] == "none"
    assert summary["mode_configurations"]["improved"]["link_weighting"] == "baseline_std"


def test_comparison_metrics_csv_contains_expected_columns(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(tmp_path)
    output_dir = tmp_path / "comparison"

    run_comparison(csv_path, baseline_path, geometry_path, output_dir, min_active_links=3)

    with (output_dir / "comparison_metrics.csv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert reader.fieldnames == METRIC_COLUMNS
    assert len(rows) >= 1


def test_compare_argparser_accepts_required_options():
    args = build_argparser().parse_args(
        [
            "--input",
            "clean.csv",
            "--baseline",
            "baseline.json",
            "--geometry",
            "nodes.json",
            "--output-dir",
            "comparison",
            "--window-seconds",
            "1.0",
            "--min-active-links",
            "20",
            "--experiment-label",
            "label",
            "--notes",
            "notes",
            "--ground-truth-row",
            "2",
            "--ground-truth-col",
            "1",
        ]
    )

    assert args.input == "clean.csv"
    assert args.experiment_label == "label"
    assert args.notes == "notes"
    assert args.ground_truth_row == 2
    assert args.ground_truth_col == 1
