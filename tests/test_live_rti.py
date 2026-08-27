import csv
import json
import time

from host.logger.wifi_logger import Config, WifiSensingUDPLogger
from scripts.run_live_rti import (
    LiveRTIFrameBuilder,
    build_argparser,
    build_live_rti_status,
    create_record_queue,
    drain_record_queue,
    enqueue_record,
    resolve_frames_output,
    write_frame_jsonl,
)


def baseline_json():
    link_means = {
        "1->2": -60.0,
        "2->1": -61.0,
        "1->0": -40.0,
    }
    return {
        "created_at": "2026-05-25T00:00:00+00:00",
        "source_file": "baseline.csv",
        "min_samples_per_link": 1,
        "node_ids": ["1", "2", "3", "4", "5", "6"],
        "link_means": link_means,
        "link_counts": {key: 1 for key in link_means},
        "link_stats": {
            "1->2": {"std_rssi": 2.0},
            "2->1": {"std_rssi": 3.0},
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


def record(link_key, rssi, pc_time_unix):
    tx, rx = link_key.split("->")
    return {
        "pc_time_iso": "2026-05-25T16:00:00.000",
        "pc_time_unix": pc_time_unix,
        "src_ip": "192.0.2.85",
        "src_port": 12345,
        "format": "json",
        "tx": tx,
        "rx": rx,
        "seq": 1,
        "rssi": rssi,
        "node_ts": "123456",
        "payload_json": "{}",
        "link_key": link_key,
    }


def test_live_rti_frame_has_4x4_heatmap_and_ignores_ap_fallback():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=2,
    )

    builder.add_record(record("1->0", -50.0, 10.0))
    builder.add_record(record("1->2", -62.0, 10.1))
    builder.add_record(record("2->1", -64.0, 10.2))
    frame = builder.flush()[0]

    assert len(frame["heatmap"]) == 4
    assert all(len(row) == 4 for row in frame["heatmap"])
    assert frame["packet_count"] == 3
    assert frame["active_links"] == ["1->2", "2->1"]
    assert frame["active_measurement_count"] == 2
    assert frame["confidence"] == "VALID"
    assert frame["room_status"] == "OCCUPIED"
    assert frame["presence_score"] == 2.5
    assert frame["final_room_status"] == "OCCUPIED"
    assert frame["display_heatmap_mode"] == "raw"
    assert frame["display_heatmap"] == frame["heatmap"]
    assert frame["display_blob_valid"] is False
    assert frame["ui_updated"] is False
    assert frame["held_previous_valid_frame"] is False


def test_live_rti_low_confidence_below_directed_link_threshold():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=2,
    )

    builder.add_record(record("1->0", -50.0, 10.0))
    builder.add_record(record("1->2", -62.0, 10.1))
    frame = builder.flush()[0]

    assert frame["active_links"] == ["1->2"]
    assert frame["confidence"] == "LOW_CONFIDENCE"
    assert frame["room_status"] == "LOW_CONFIDENCE"
    assert frame["final_room_status"] == "LOW_CONFIDENCE"


def test_live_rti_frame_supports_zscore_delta_mode():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=2,
        delta_mode="zscore",
        zscore_epsilon=1.0,
    )

    builder.add_record(record("1->0", -50.0, 10.0))
    builder.add_record(record("1->2", -64.0, 10.1))
    builder.add_record(record("2->1", -67.0, 10.2))
    frame = builder.flush()[0]

    assert frame["active_links"] == ["1->2", "2->1"]
    assert frame["y"] == [2.0, 2.0]
    assert frame["delta_mode"] == "zscore"
    assert frame["zscore_epsilon"] == 1.0
    assert len(frame["heatmap"]) == 4


def test_live_rti_frame_supports_smoothing_alpha():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=1,
        smoothing_alpha=0.6,
    )
    first_frames = builder.add_record(record("1->2", -62.0, 10.0))
    second_frames = builder.add_record(record("1->2", -64.0, 11.1))

    assert first_frames == []
    assert len(second_frames) == 1
    assert second_frames[0]["smoothing_alpha"] == 0.6
    assert second_frames[0]["smoothing_enabled"]
    assert len(second_frames[0]["heatmap"]) == 4


def test_live_rti_frame_supports_link_weighting():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=1,
        link_weighting="baseline_std",
        link_weight_epsilon=1.0,
    )

    builder.add_record(record("1->2", -64.0, 10.0))
    frame = builder.flush()[0]

    assert frame["link_weighting"] == "baseline_std"
    assert frame["link_weight_epsilon"] == 1.0
    assert frame["link_weights"] == {"1->2": 0.5}
    assert len(frame["heatmap"]) == 4


def test_live_rti_frame_supports_gradual_weight_model_and_excludes_rx0():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=1,
        weight_model="gradual",
    )

    builder.add_record(record("1->0", -50.0, 10.0))
    builder.add_record(record("1->2", -62.0, 10.1))
    frame = builder.flush()[0]

    assert frame["weight_model"] == "gradual"
    assert frame["active_links"] == ["1->2"]
    assert frame["presence_score"] == 2.0
    assert len(frame["heatmap"]) == 4


def test_live_rti_frame_room_status_empty():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=1,
        presence_threshold=1.5,
        presence_top_k=5,
    )

    builder.add_record(record("1->2", -60.5, 10.0))
    frame = builder.flush()[0]

    assert frame["confidence"] == "VALID"
    assert frame["room_status"] == "EMPTY"
    assert frame["presence_score"] == 0.5


def test_live_rti_argparser_accepts_smoothing_alpha():
    args = build_argparser().parse_args(
        [
            "--baseline",
            "baseline.json",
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
            "ml",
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
            "marker",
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
            "hybrid_blob",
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
    assert args.display_status_source == "ml"
    assert args.enable_presence_stabilisation is True
    assert args.presence_stability_window == 5
    assert args.presence_occupied_votes == 3
    assert args.presence_empty_votes == 5
    assert args.presence_enter_threshold == 0.75
    assert args.presence_exit_threshold == 0.45
    assert args.hold_occupied_seconds == 3
    assert args.enable_hybrid_position is True
    assert args.hybrid_position_display_mode == "marker"
    assert args.hybrid_ml_weight == 0.7
    assert args.hybrid_rti_weight == 0.3
    assert args.hybrid_min_ml_proba == 0.65
    assert args.hybrid_min_proba_gap == 0.12
    assert args.hybrid_max_ml_rti_distance == 1.25
    assert args.hybrid_blob_sigma == 0.5
    assert args.hybrid_hide_ml_outline is True
    assert args.hybrid_hide_rti_dot is True
    assert args.display_heatmap_mode == "hybrid_blob"
    assert args.blob_sigma == 0.55
    assert args.blob_peak_value == 0.95
    assert args.blob_min_location_proba == 0.35
    assert args.hide_ml_outline_in_blob_mode is True
    assert args.hide_rti_dot_in_blob_mode is True
    assert args.fallback_to_raw_heatmap is False


def test_live_rti_queue_drain_returns_completed_frame():
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=1,
    )
    record_queue = create_record_queue()

    assert enqueue_record(record_queue, record("1->2", -62.0, 10.0))
    assert enqueue_record(record_queue, record("2->1", -64.0, 11.1))
    frames = drain_record_queue(record_queue, builder)

    assert len(frames) == 1
    assert frames[0]["active_links"] == ["1->2"]


def test_live_rti_frame_jsonl_is_written(tmp_path):
    output_path = tmp_path / "frames" / "live_rti_frames.jsonl"
    frame = {"frame_index": 0, "heatmap": [[0.0] * 4 for _ in range(4)]}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as frames_file:
        write_frame_jsonl(frame, frames_file)

    saved = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert saved == [frame]


def test_resolve_frames_output_defaults_to_logger_session(tmp_path):
    session_dir = tmp_path / "live_rti_session"

    assert resolve_frames_output("", session_dir) == session_dir / "frames" / "live_rti_frames.jsonl"
    assert resolve_frames_output("custom.jsonl", session_dir).name == "custom.jsonl"


def test_embedded_logger_writes_clean_csv(tmp_path):
    logger = WifiSensingUDPLogger(
        Config(outdir=str(tmp_path), enable_fsync=False, clear_screen=False)
    )
    logger._rotate_files()
    logger._write_clean_csv(
        now=100.0,
        addr=("192.0.2.85", 12345),
        fmt="json",
        norm={"tx": "1", "rx": "2", "seq": 7, "rssi": -60.0, "node_ts": "123456"},
        payload_dict={"tx": 1, "rx": 2, "seq": 7, "rssi": -60, "node_ts": 123456},
    )
    logger._close_files()

    clean_files = list(logger.proc_dir.glob("clean_*.csv"))
    assert len(clean_files) == 1
    with clean_files[0].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert rows[0]["tx"] == "1"
    assert rows[0]["rx"] == "2"
    assert rows[0]["rssi"] == "-60.00"


def test_live_rti_status_counts_ap_and_directed_links(tmp_path):
    logger = WifiSensingUDPLogger(
        Config(outdir=str(tmp_path), enable_fsync=False, clear_screen=False)
    )
    now = time.time()
    logger._update_seq_and_stats(now, "192.0.2.1", "1", "0", 1, -40.0)
    logger._update_seq_and_stats(now, "192.0.2.1", "1", "2", 1, -60.0)
    logger._update_seq_and_stats(now, "192.0.2.2", "2", "1", 1, -61.0)
    frame = {
        "frame_index": 0,
        "confidence": "VALID",
        "packet_count": 3,
        "active_directed_measurement_count": 2,
        "peak_cell": [1, 2],
        "room_status": "OCCUPIED",
        "presence_score": 2.5,
        "presence_threshold": 1.5,
    }

    status = build_live_rti_status(logger, frame, queued_records=0)

    assert status["recv_ok_total"] == 3
    assert status["recv_bad_total"] == 0
    assert status["active_link_count"] == 3
    assert status["ap_fallback_link_count"] == 1
    assert status["directed_rti_link_count"] == 2
    assert status["latest_room_status"] == "OCCUPIED"
    assert status["latest_final_room_status"] == "OCCUPIED"
    assert status["latest_presence_score"] == 2.5
    assert status["latest_presence_threshold"] == 1.5
