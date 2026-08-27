import csv
import json

import matplotlib

matplotlib.use("Agg")

from scripts.run_replay import build_argparser, build_replay_frames, run_replay_ui, write_frames_jsonl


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
        "pc_time_iso": "2026-04-24T00:41:34.000",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def baseline_json(link_means, link_stds=None):
    link_stds = link_stds or {}
    return {
        "created_at": "2026-04-24T00:00:00+00:00",
        "source_file": "baseline.csv",
        "min_samples_per_link": 1,
        "node_ids": ["1", "2", "3", "4", "5", "6"],
        "link_means": link_means,
        "link_counts": {key: 1 for key in link_means},
        "link_stats": {key: {"std_rssi": value} for key, value in link_stds.items()},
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


def make_inputs(tmp_path, rows, baseline):
    csv_path = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    geometry_path = tmp_path / "nodes.json"
    write_clean_csv(csv_path, rows)
    write_json(baseline_path, baseline)
    write_json(geometry_path, geometry_json())
    return csv_path, baseline_path, geometry_path


def test_build_replay_frames_outputs_heatmap(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [clean_csv_row(tx="1", rx="2", rssi="-62.0")],
        baseline_json({"1->2": -60.0}),
    )

    frames = build_replay_frames(csv_path, baseline_path, geometry_path, min_active_links=1)

    assert len(frames) == 1
    assert len(frames[0]["heatmap"]) == 4
    assert all(len(row) == 4 for row in frames[0]["heatmap"])


def test_write_frames_jsonl(tmp_path):
    output_path = tmp_path / "frames" / "replay_frames.jsonl"
    frames = [{"frame_index": 0, "confidence": "VALID"}, {"frame_index": 1, "confidence": "LOW_CONFIDENCE"}]

    write_frames_jsonl(frames, output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["frame_index"] for line in lines] == [0, 1]


def test_replay_frame_contains_required_fields(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [clean_csv_row(tx="1", rx="2", rssi="-62.0")],
        baseline_json({"1->2": -60.0}),
    )

    frame = build_replay_frames(csv_path, baseline_path, geometry_path, min_active_links=1)[0]

    assert {
        "frame_index",
        "window_start_ts",
        "window_end_ts",
        "y",
        "active_links",
        "packet_count",
        "active_measurement_count",
        "confidence",
        "heatmap",
        "peak_cell",
        "frame_created_ts",
        "presence_score",
        "presence_threshold",
        "presence_top_k",
        "room_status",
        "display_status_source",
        "final_room_status",
        "display_heatmap_mode",
        "display_heatmap",
        "display_blob_row",
        "display_blob_col",
        "display_blob_source",
        "display_blob_valid",
        "display_blob_reason",
        "ui_updated",
        "held_previous_valid_frame",
    }.issubset(frame)
    assert frame["display_heatmap_mode"] == "raw"


def test_low_confidence_frame_is_saved(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [clean_csv_row(tx="1", rx="2", rssi="-62.0")],
        baseline_json({"1->2": -60.0}),
    )
    output_path = tmp_path / "frames.jsonl"

    frames = build_replay_frames(csv_path, baseline_path, geometry_path, min_active_links=6)
    write_frames_jsonl(frames, output_path)

    saved = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert saved[0]["confidence"] == "LOW_CONFIDENCE"
    assert saved[0]["room_status"] == "LOW_CONFIDENCE"
    assert saved[0]["final_room_status"] == "LOW_CONFIDENCE"
    assert saved[0]["ui_updated"] is False
    assert saved[0]["held_previous_valid_frame"] is False
    assert saved[0]["heatmap"]


def test_build_replay_frames_supports_zscore_delta_mode(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [clean_csv_row(tx="1", rx="2", rssi="-64.0")],
        baseline_json({"1->2": -60.0}, {"1->2": 2.0}),
    )

    frame = build_replay_frames(
        csv_path,
        baseline_path,
        geometry_path,
        min_active_links=1,
        delta_mode="zscore",
        zscore_epsilon=1.0,
    )[0]

    assert frame["delta_mode"] == "zscore"
    assert frame["zscore_epsilon"] == 1.0
    assert frame["y"] == [2.0]
    assert len(frame["heatmap"]) == 4


def test_build_replay_frames_supports_smoothing_alpha(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [
            clean_csv_row(tx="1", rx="2", rssi="-62.0", pc_time_unix="1.0"),
            clean_csv_row(tx="1", rx="2", rssi="-64.0", pc_time_unix="2.1"),
        ],
        baseline_json({"1->2": -60.0}),
    )

    frames = build_replay_frames(
        csv_path,
        baseline_path,
        geometry_path,
        window_seconds=1.0,
        min_active_links=1,
        smoothing_alpha=0.6,
    )

    assert len(frames) == 2
    assert frames[0]["smoothing_alpha"] == 0.6
    assert frames[0]["smoothing_enabled"]
    assert len(frames[1]["heatmap"]) == 4
    assert all(len(row) == 4 for row in frames[1]["heatmap"])


def test_build_replay_frames_supports_link_weighting(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [clean_csv_row(tx="1", rx="2", rssi="-64.0")],
        baseline_json({"1->2": -60.0}, {"1->2": 2.0}),
    )

    frame = build_replay_frames(
        csv_path,
        baseline_path,
        geometry_path,
        min_active_links=1,
        link_weighting="baseline_std",
        link_weight_epsilon=1.0,
    )[0]

    assert frame["link_weighting"] == "baseline_std"
    assert frame["link_weight_epsilon"] == 1.0
    assert frame["link_weights"] == {"1->2": 0.5}
    assert len(frame["heatmap"]) == 4


def test_build_replay_frames_supports_gradual_weight_model_and_excludes_rx0(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [
            clean_csv_row(tx="1", rx="0", rssi="-45.0"),
            clean_csv_row(tx="1", rx="2", rssi="-64.0"),
        ],
        baseline_json({"1->0": -40.0, "1->2": -60.0}),
    )

    frame = build_replay_frames(
        csv_path,
        baseline_path,
        geometry_path,
        min_active_links=1,
        weight_model="gradual",
    )[0]

    assert frame["weight_model"] == "gradual"
    assert frame["active_links"] == ["1->2"]
    assert frame["presence_score"] == 4.0
    assert len(frame["heatmap"]) == 4


def test_build_replay_frames_room_status_empty_and_occupied(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [
            clean_csv_row(tx="1", rx="2", rssi="-60.5", pc_time_unix="1.0"),
            clean_csv_row(tx="1", rx="2", rssi="-64.0", pc_time_unix="2.1"),
        ],
        baseline_json({"1->2": -60.0}),
    )

    frames = build_replay_frames(
        csv_path,
        baseline_path,
        geometry_path,
        window_seconds=1.0,
        min_active_links=1,
        presence_threshold=1.5,
        presence_top_k=5,
    )

    assert frames[0]["room_status"] == "EMPTY"
    assert frames[0]["presence_score"] == 0.5
    assert frames[1]["room_status"] == "OCCUPIED"
    assert frames[1]["presence_score"] == 4.0


def test_frame_jsonl_includes_weight_model(tmp_path):
    output_path = tmp_path / "frames.jsonl"
    frames = [{"frame_index": 0, "confidence": "VALID", "weight_model": "gradual"}]

    write_frames_jsonl(frames, output_path)

    saved = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert saved[0]["weight_model"] == "gradual"


def test_replay_ui_snapshots_are_saved(tmp_path):
    csv_path, baseline_path, geometry_path = make_inputs(
        tmp_path,
        [clean_csv_row(tx="1", rx="2", rssi="-62.0")],
        baseline_json({"1->2": -60.0}),
    )
    frames = build_replay_frames(csv_path, baseline_path, geometry_path, min_active_links=6)
    snapshot_dir = tmp_path / "snapshots"

    run_replay_ui(
        frames,
        show_ui=False,
        save_ui_snapshots=snapshot_dir,
        snapshot_every=1,
    )

    assert snapshot_dir.exists()
    assert (snapshot_dir / "frame_000000.png").exists()
    assert (snapshot_dir / "final.png").exists()
    assert (snapshot_dir / "frame_000000.png").stat().st_size > 0


def test_replay_argparser_accepts_smoothing_alpha():
    args = build_argparser().parse_args(
        [
            "--input",
            "in.csv",
            "--baseline",
            "baseline.json",
            "--output",
            "frames.jsonl",
            "--smoothing-alpha",
            "0.6",
            "--link-weighting",
            "baseline_std",
            "--link-weight-epsilon",
            "1.0",
            "--weight-model",
            "gradual",
            "--presence-threshold",
            "1.5",
            "--presence-top-k",
            "5",
            "--show-nodes",
            "--hold-last-valid",
            "--save-ui-snapshots",
            "snapshots",
            "--snapshot-every",
            "10",
            "--display-status-source",
            "combined",
            "--enable-presence-stabilisation",
            "true",
            "--presence-stability-window",
            "5",
            "--presence-occupied-votes",
            "3",
            "--presence-empty-votes",
            "5",
            "--presence-enter-threshold",
            "0.75",
            "--presence-exit-threshold",
            "0.45",
            "--hold-occupied-seconds",
            "3",
            "--enable-hybrid-position",
            "true",
            "--hybrid-position-display-mode",
            "blob",
            "--hybrid-ml-weight",
            "0.7",
            "--hybrid-rti-weight",
            "0.3",
            "--hybrid-min-ml-proba",
            "0.65",
            "--hybrid-min-proba-gap",
            "0.12",
            "--hybrid-max-ml-rti-distance",
            "1.25",
            "--hybrid-blob-sigma",
            "0.5",
            "--hybrid-hide-ml-outline",
            "true",
            "--hybrid-hide-rti-dot",
            "true",
            "--display-heatmap-mode",
            "ml_blob",
            "--blob-sigma",
            "0.55",
            "--blob-peak-value",
            "0.95",
            "--blob-min-location-proba",
            "0.35",
            "--hide-ml-outline-in-blob-mode",
            "true",
            "--hide-rti-dot-in-blob-mode",
            "true",
            "--fallback-to-raw-heatmap",
            "false",
        ]
    )

    assert args.smoothing_alpha == 0.6
    assert args.link_weighting == "baseline_std"
    assert args.link_weight_epsilon == 1.0
    assert args.weight_model == "gradual"
    assert args.presence_threshold == 1.5
    assert args.presence_top_k == 5
    assert args.show_nodes
    assert args.hold_last_valid
    assert args.save_ui_snapshots == "snapshots"
    assert args.snapshot_every == 10
    assert args.display_status_source == "combined"
    assert args.enable_presence_stabilisation is True
    assert args.presence_stability_window == 5
    assert args.presence_occupied_votes == 3
    assert args.presence_empty_votes == 5
    assert args.presence_enter_threshold == 0.75
    assert args.presence_exit_threshold == 0.45
    assert args.hold_occupied_seconds == 3
    assert args.enable_hybrid_position is True
    assert args.hybrid_position_display_mode == "blob"
    assert args.hybrid_ml_weight == 0.7
    assert args.hybrid_rti_weight == 0.3
    assert args.hybrid_min_ml_proba == 0.65
    assert args.hybrid_min_proba_gap == 0.12
    assert args.hybrid_max_ml_rti_distance == 1.25
    assert args.hybrid_blob_sigma == 0.5
    assert args.hybrid_hide_ml_outline is True
    assert args.hybrid_hide_rti_dot is True
    assert args.display_heatmap_mode == "ml_blob"
    assert args.blob_sigma == 0.55
    assert args.blob_peak_value == 0.95
    assert args.blob_min_location_proba == 0.35
    assert args.hide_ml_outline_in_blob_mode is True
    assert args.hide_rti_dot_in_blob_mode is True
    assert args.fallback_to_raw_heatmap is False
