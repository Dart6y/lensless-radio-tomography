import csv
import json

from scripts.tune_rti_improved import (
    TUNING_RESULT_COLUMNS,
    build_argparser,
    ground_truth_metrics,
    rank_candidates,
    run_tuning,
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


def test_ground_truth_metrics_exact_and_close_accuracy():
    frames = [
        {"confidence": "VALID", "peak_cell": [1, 1], "heatmap": [[0.0] * 4 for _ in range(4)]},
        {"confidence": "VALID", "peak_cell": [1, 2], "heatmap": [[0.1] * 4 for _ in range(4)]},
        {"confidence": "VALID", "peak_cell": [3, 3], "heatmap": [[0.2] * 4 for _ in range(4)]},
        {"confidence": "LOW_CONFIDENCE", "peak_cell": [1, 1], "heatmap": [[0.3] * 4 for _ in range(4)]},
    ]

    metrics = ground_truth_metrics(frames, ground_truth_row=1, ground_truth_col=1)

    assert metrics["valid_frame_count"] == 3
    assert metrics["low_confidence_count"] == 1
    assert metrics["exact_cell_accuracy"] == 100.0 / 3.0
    assert metrics["close_cell_accuracy"] == 200.0 / 3.0
    assert metrics["mean_manhattan_distance_to_ground_truth"] == 5.0 / 3.0
    assert metrics["peak_cell_switch_count"] == 2


def test_best_configuration_selection_uses_selection_rule():
    ranked = rank_candidates(
        [
            {
                "config": {"name": "stable"},
                "metrics": {
                    "exact_cell_accuracy": 50.0,
                    "close_cell_accuracy": 100.0,
                    "mean_manhattan_distance_to_ground_truth": 0.5,
                    "peak_cell_switch_count": 0,
                    "average_temporal_heatmap_difference": 0.2,
                },
            },
            {
                "config": {"name": "accurate"},
                "metrics": {
                    "exact_cell_accuracy": 75.0,
                    "close_cell_accuracy": 75.0,
                    "mean_manhattan_distance_to_ground_truth": 1.0,
                    "peak_cell_switch_count": 5,
                    "average_temporal_heatmap_difference": 0.5,
                },
            },
        ]
    )

    assert ranked[0]["config"]["name"] == "accurate"
    assert ranked[0]["rank"] == 1


def test_run_tuning_creates_outputs_and_excludes_rx0(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(tmp_path)
    output_dir = tmp_path / "tuning"
    candidates = [
        {
            "delta_mode": "absolute",
            "zscore_epsilon": 1.0,
            "smoothing_alpha": 0.0,
            "link_weighting": "none",
            "link_weight_epsilon": 1.0,
            "weight_model": "binary",
            "ellipse_lambda": 0.3,
        },
        {
            "delta_mode": "zscore",
            "zscore_epsilon": 1.0,
            "smoothing_alpha": 0.2,
            "link_weighting": "baseline_std",
            "link_weight_epsilon": 1.0,
            "weight_model": "gradual",
            "ellipse_lambda": 0.3,
        },
    ]

    summary = run_tuning(
        csv_path,
        baseline_path,
        geometry_path,
        ground_truth_row=3,
        ground_truth_col=1,
        output_dir=output_dir,
        window_seconds=1.0,
        min_active_links=3,
        candidates=candidates,
    )

    expected_files = [
        "tuning_results.csv",
        "tuning_summary.json",
        "best_config.json",
        "best_frames.jsonl",
        "basic_frames.jsonl",
        "basic_vs_best_overview.png",
    ]
    for name in expected_files:
        path = output_dir / name
        assert path.exists()
        assert path.stat().st_size > 0

    assert summary["candidate_count"] == 2
    assert "best_config" in summary
    assert "best_metrics" in summary

    best_frames = load_jsonl(output_dir / "best_frames.jsonl")
    basic_frames = load_jsonl(output_dir / "basic_frames.jsonl")
    assert all("->0" not in link for frame in best_frames for link in frame["active_links"])
    assert all("->0" not in link for frame in basic_frames for link in frame["active_links"])

    with (output_dir / "tuning_results.csv").open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == TUNING_RESULT_COLUMNS
    assert len(rows) == 2


def test_tune_argparser_accepts_required_options():
    args = build_argparser().parse_args(
        [
            "--input",
            "clean.csv",
            "--baseline",
            "baseline.json",
            "--geometry",
            "nodes.json",
            "--ground-truth-row",
            "2",
            "--ground-truth-col",
            "1",
            "--output-dir",
            "out",
            "--window-seconds",
            "2.0",
            "--min-active-links",
            "20",
        ]
    )

    assert args.ground_truth_row == 2
    assert args.ground_truth_col == 1
    assert args.output_dir == "out"
