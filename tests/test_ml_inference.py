import json

import matplotlib
import pytest

matplotlib.use("Agg")

from host.ml.inference import (
    MLModelBundle,
    build_feature_vector_from_window,
    load_ml_models,
    predict_presence_and_location,
    warn_if_runtime_rti_features_mismatch,
)
from host.ml.rti_features import build_rti_feature_config
from host.processing.presence import apply_final_room_status
from host.ui.app import HeatmapUI, frame_status_text
from scripts.run_live_rti import LiveRTIFrameBuilder, build_argparser as build_live_argparser
from scripts.run_replay import build_argparser as build_replay_argparser, build_replay_frames, write_frames_jsonl


class DummyPresenceModel:
    classes_ = ["EMPTY", "OCCUPIED"]

    def __init__(self, prediction="OCCUPIED", occupied_proba=0.82):
        self.prediction = prediction
        self.occupied_proba = occupied_proba

    def predict(self, features):
        return [self.prediction for _ in features]

    def predict_proba(self, features):
        empty_proba = 1.0 - self.occupied_proba
        return [[empty_proba, self.occupied_proba] for _ in features]


class DummyLocationModel:
    classes_ = [7]

    def predict(self, features):
        return [7 for _ in features]

    def predict_proba(self, features):
        return [[0.91] for _ in features]


class DummyRankedLocationModel:
    classes_ = [3, 7, 8, 9]

    def predict(self, features):
        return [7 for _ in features]

    def predict_proba(self, features):
        return [[0.08, 0.62, 0.21, 0.09] for _ in features]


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


def record(link_key, rssi, pc_time_unix=1.0):
    tx, rx = link_key.split("->")
    return {
        "pc_time_iso": "2026-05-27T00:00:00",
        "pc_time_unix": pc_time_unix,
        "src_ip": "192.0.2.2",
        "src_port": 5555,
        "format": "json",
        "tx": tx,
        "rx": rx,
        "seq": 1,
        "rssi": rssi,
        "node_ts": "123",
        "payload_json": "{}",
        "link_key": link_key,
    }


def baseline_json():
    return {
        "node_ids": ["1", "2", "3", "4", "5", "6"],
        "link_means": {"1->2": -60.0, "2->1": -62.0},
        "link_stats": {"1->2": {"std_rssi": 2.0}, "2->1": {"std_rssi": 2.0}},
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


def make_model_dir(tmp_path, feature_columns=None, occupied_proba=0.82, rti_feature_config=None):
    joblib = pytest.importorskip("joblib")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    joblib.dump(DummyPresenceModel(occupied_proba=occupied_proba), model_dir / "presence_model.joblib")
    joblib.dump(DummyLocationModel(), model_dir / "location_model.joblib")
    (model_dir / "feature_columns.json").write_text(
        json.dumps({"feature_columns": feature_columns or ["delta_1_2", "missing_2_1", "heatmap_0_0"]}),
        encoding="utf-8",
    )
    if rti_feature_config is not None:
        (model_dir / "rti_feature_config.json").write_text(json.dumps(rti_feature_config), encoding="utf-8")
    return model_dir


def test_ml_inference_loads_model_files(tmp_path):
    model_dir = make_model_dir(tmp_path)

    bundle = load_ml_models(model_dir)

    assert bundle.model_dir == model_dir
    assert bundle.feature_columns == ["delta_1_2", "missing_2_1", "heatmap_0_0"]


def test_feature_vector_order_follows_feature_columns_and_missing_zero(tmp_path):
    feature_columns = ["missing_2_1", "delta_1_2", "not_a_training_feature"]

    vector, feature_row = build_feature_vector_from_window(
        [record("1->0", -40.0), record("1->2", -64.0)],
        baseline_json(),
        geometry_json(),
        feature_columns,
        window_start=1.0,
        window_end=2.0,
        min_active_links=1,
        delta_mode="zscore",
        zscore_epsilon=1.0,
    )

    assert vector == [1.0, 2.0, 0.0]
    assert feature_row["active_measurement_count"] == 1
    assert "delta_1_0" not in feature_row


def test_feature_vector_uses_runtime_heatmap_override():
    vector, _feature_row = build_feature_vector_from_window(
        [record("1->2", -64.0)],
        baseline_json(),
        geometry_json(),
        ["heatmap_0_0", "heatmap_3_3"],
        window_start=1.0,
        window_end=2.0,
        min_active_links=1,
        heatmap_override=[[0.25, 0.0, 0.0, 0.0], [0.0] * 4, [0.0] * 4, [0.0, 0.0, 0.0, 0.75]],
    )

    assert vector == [0.25, 0.75]


def test_runtime_rti_feature_mismatch_warns(tmp_path):
    training_config = build_rti_feature_config(weight_model="gradual", smoothing_alpha=0.6)
    bundle = load_ml_models(make_model_dir(tmp_path, rti_feature_config=training_config))

    with pytest.warns(RuntimeWarning, match="RTI feature configuration differs"):
        differences = warn_if_runtime_rti_features_mismatch(bundle, build_rti_feature_config())

    assert differences["weight_model"] == {"training": "gradual", "runtime": "binary"}
    assert differences["smoothing_alpha"] == {"training": 0.6, "runtime": 0.0}


def test_predict_presence_and_location_maps_cell():
    bundle = MLModelBundle(
        model_dir="models",
        presence_model=DummyPresenceModel(),
        location_model=DummyLocationModel(),
        feature_columns=["delta_1_2"],
    )

    result = predict_presence_and_location(bundle, [1.0], min_presence_proba=0.5)

    assert result["ml_presence"] == "OCCUPIED"
    assert result["ml_presence_proba"] == 0.82
    assert result["ml_presence_raw"] == "OCCUPIED"
    assert result["ml_presence_raw_proba"] == 0.82
    assert result["ml_min_presence_proba"] == 0.5
    assert result["ml_presence_after_threshold"] == "OCCUPIED"
    assert result["ml_predicted_cell"] == 7
    assert result["ml_predicted_row"] == 2
    assert result["ml_predicted_col"] == 1
    assert result["ml_cell_proba"] == 0.91
    assert result["ml_cell_displayed"] is True


def test_ml_presence_below_threshold_clears_cell():
    bundle = MLModelBundle(
        model_dir="models",
        presence_model=DummyPresenceModel(prediction="OCCUPIED", occupied_proba=0.62),
        location_model=DummyLocationModel(),
        feature_columns=["delta_1_2"],
    )

    result = predict_presence_and_location(bundle, [1.0], min_presence_proba=0.85)

    assert result["ml_presence_raw"] == "OCCUPIED"
    assert result["ml_presence_raw_proba"] == 0.62
    assert result["ml_presence"] == "EMPTY"
    assert result["ml_presence_after_threshold"] == "EMPTY"
    assert result["ml_presence_proba"] == 0.62
    assert result["ml_min_presence_proba"] == 0.85
    assert result["ml_predicted_cell"] is None
    assert result["ml_location_proba"] is None
    assert result["ml_cell_proba"] is None
    assert result["ml_cell_displayed"] is False


def test_location_inference_records_top_three_candidates_and_probability_gap():
    bundle = MLModelBundle(
        model_dir="models",
        presence_model=DummyPresenceModel(),
        location_model=DummyRankedLocationModel(),
        feature_columns=["delta_1_2"],
    )

    result = predict_presence_and_location(bundle, [1.0])

    assert result["ml_cell_top1"] == 7
    assert result["ml_cell_top1_proba"] == 0.62
    assert result["ml_cell_top2"] == 8
    assert result["ml_cell_top2_proba"] == 0.21
    assert result["ml_cell_top3"] == 9
    assert result["ml_cell_top3_proba"] == 0.09
    assert result["ml_cell_probability_gap"] == pytest.approx(0.41)


def test_missing_model_dir_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing ML model files"):
        load_ml_models(tmp_path / "missing")


def test_replay_with_enable_ml_writes_ml_fields(tmp_path):
    import csv

    model_dir = make_model_dir(tmp_path)
    clean_csv = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    geometry_path = tmp_path / "geometry.json"

    with clean_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        row = record("1->2", -64.0)
        row.pop("link_key")
        writer.writerow(row)
    baseline_path.write_text(json.dumps(baseline_json()), encoding="utf-8")
    geometry_path.write_text(json.dumps(geometry_json()), encoding="utf-8")

    frames = build_replay_frames(
        clean_csv,
        baseline_path,
        geometry_path,
        min_active_links=1,
        delta_mode="zscore",
        enable_ml=True,
        ml_model_dir=model_dir,
    )

    assert frames[0]["ml_enabled"] is True
    assert frames[0]["ml_presence"] == "OCCUPIED"
    assert frames[0]["ml_predicted_cell"] == 7
    assert frames[0]["ml_cell_raw"] == 7
    assert frames[0]["ml_cell_smoothed"] == 7
    assert frames[0]["ml_location_passed_threshold"] is True
    assert frames[0]["ml_cell_display_reason"] == "DISPLAYED"
    assert frames[0]["ml_min_presence_proba"] == 0.5
    assert frames[0]["ml_cell_displayed"] is True
    assert frames[0]["final_room_status"] == frames[0]["room_status"]


def test_display_status_source_ml_can_show_empty_when_rti_is_occupied(tmp_path):
    import csv

    model_dir = make_model_dir(tmp_path, occupied_proba=0.62)
    clean_csv = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    geometry_path = tmp_path / "geometry.json"

    with clean_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        row = record("1->2", -66.0)
        row.pop("link_key")
        writer.writerow(row)
    baseline_path.write_text(json.dumps(baseline_json()), encoding="utf-8")
    geometry_path.write_text(json.dumps(geometry_json()), encoding="utf-8")

    frame = build_replay_frames(
        clean_csv,
        baseline_path,
        geometry_path,
        min_active_links=1,
        delta_mode="zscore",
        presence_threshold=1.5,
        enable_ml=True,
        ml_model_dir=model_dir,
        ml_min_presence_proba=0.85,
        display_status_source="ml",
    )[0]

    assert frame["room_status"] == "OCCUPIED"
    assert frame["ml_presence_after_threshold"] == "EMPTY"
    assert frame["final_room_status"] == "EMPTY"
    assert frame["display_status_source"] == "ml"


def test_display_status_source_rti_default_preserves_rti_status(tmp_path):
    import csv

    model_dir = make_model_dir(tmp_path, occupied_proba=0.62)
    clean_csv = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    geometry_path = tmp_path / "geometry.json"

    with clean_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        row = record("1->2", -66.0)
        row.pop("link_key")
        writer.writerow(row)
    baseline_path.write_text(json.dumps(baseline_json()), encoding="utf-8")
    geometry_path.write_text(json.dumps(geometry_json()), encoding="utf-8")

    frame = build_replay_frames(
        clean_csv,
        baseline_path,
        geometry_path,
        min_active_links=1,
        delta_mode="zscore",
        presence_threshold=1.5,
        enable_ml=True,
        ml_model_dir=model_dir,
        ml_min_presence_proba=0.85,
    )[0]

    assert frame["room_status"] == "OCCUPIED"
    assert frame["ml_presence_after_threshold"] == "EMPTY"
    assert frame["final_room_status"] == "OCCUPIED"
    assert frame["display_status_source"] == "rti"


def test_display_status_source_combined_keeps_low_confidence():
    frame = {
        "room_status": "LOW_CONFIDENCE",
        "ml_enabled": True,
        "ml_presence_after_threshold": "OCCUPIED",
    }

    apply_final_room_status(frame, "combined")

    assert frame["final_room_status"] == "LOW_CONFIDENCE"


def test_final_room_status_is_written_to_jsonl(tmp_path):
    output_path = tmp_path / "frames.jsonl"
    frame = {"frame_index": 0, "room_status": "OCCUPIED", "final_room_status": "EMPTY"}

    write_frames_jsonl([frame], output_path)

    saved = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert saved["final_room_status"] == "EMPTY"


def test_live_frame_builder_with_ml_includes_fields(tmp_path):
    bundle = load_ml_models(make_model_dir(tmp_path))
    builder = LiveRTIFrameBuilder(
        baseline=baseline_json(),
        geometry=geometry_json(),
        window_seconds=1.0,
        min_active_links=1,
        delta_mode="zscore",
        ml_bundle=bundle,
    )

    builder.add_record(record("1->2", -64.0, 10.0))
    frame = builder.flush()[0]

    assert frame["ml_enabled"] is True
    assert frame["ml_presence"] == "OCCUPIED"
    assert frame["ml_predicted_cell"] == 7
    assert frame["ml_cell_raw"] == 7
    assert frame["ml_cell_smoothed"] == 7
    assert frame["ml_min_presence_proba"] == 0.5
    assert frame["ml_cell_displayed"] is True
    assert frame["final_room_status"] == frame["room_status"]


def test_ui_accepts_ml_status_fields_without_crashing():
    ui = HeatmapUI()
    frame = {
        "confidence": "VALID",
        "heatmap": [[0.0] * 4 for _ in range(4)],
        "room_status": "OCCUPIED",
        "packet_count": 1,
        "active_measurement_count": 1,
        "peak_cell": [2, 1],
        "ml_enabled": True,
        "ml_presence": "OCCUPIED",
        "ml_presence_proba": 0.82,
        "ml_predicted_cell": 7,
        "ml_predicted_row": 2,
        "ml_predicted_col": 1,
        "ml_location_proba": 0.91,
        "ml_min_presence_proba": 0.5,
        "ml_cell_displayed": True,
    }

    assert ui.update(frame)
    assert "ML: OCCUPIED, cell 7" in frame_status_text(frame)
    assert ui.ml_cell_marker.get_visible()


def test_ui_does_not_draw_ml_cell_when_ml_presence_empty():
    ui = HeatmapUI()
    frame = {
        "confidence": "VALID",
        "heatmap": [[0.0] * 4 for _ in range(4)],
        "room_status": "EMPTY",
        "packet_count": 1,
        "active_measurement_count": 1,
        "peak_cell": None,
        "ml_enabled": True,
        "ml_presence": "EMPTY",
        "ml_presence_proba": 0.25,
        "ml_min_presence_proba": 0.85,
        "ml_predicted_cell": None,
        "ml_predicted_row": None,
        "ml_predicted_col": None,
        "ml_location_proba": None,
        "ml_cell_displayed": False,
    }

    assert ui.update(frame)
    assert "ML: EMPTY" in frame_status_text(frame)
    assert not ui.ml_cell_marker.get_visible()


def test_ui_does_not_draw_ml_cell_when_final_status_empty():
    ui = HeatmapUI()
    frame = {
        "confidence": "VALID",
        "heatmap": [[0.0] * 4 for _ in range(4)],
        "room_status": "OCCUPIED",
        "final_room_status": "EMPTY",
        "packet_count": 1,
        "active_measurement_count": 1,
        "peak_cell": None,
        "ml_enabled": True,
        "ml_presence": "OCCUPIED",
        "ml_presence_proba": 0.91,
        "ml_min_presence_proba": 0.85,
        "ml_predicted_cell": 7,
        "ml_predicted_row": 2,
        "ml_predicted_col": 1,
        "ml_location_proba": 0.88,
        "ml_cell_displayed": True,
    }

    assert ui.update(frame)
    assert "FINAL STATUS: EMPTY" in frame_status_text(frame)
    assert not ui.ml_cell_marker.get_visible()


def test_hold_last_valid_only_holds_low_confidence_not_empty():
    ui = HeatmapUI(hold_last_valid=True)
    occupied = {
        "confidence": "VALID",
        "heatmap": [[1.0] * 4 for _ in range(4)],
        "room_status": "OCCUPIED",
        "packet_count": 1,
        "active_measurement_count": 1,
    }
    empty = {
        "confidence": "VALID",
        "heatmap": [[0.0] * 4 for _ in range(4)],
        "room_status": "EMPTY",
        "packet_count": 1,
        "active_measurement_count": 1,
    }
    low_confidence = {
        "confidence": "LOW_CONFIDENCE",
        "heatmap": [[0.5] * 4 for _ in range(4)],
        "room_status": "LOW_CONFIDENCE",
        "packet_count": 1,
        "active_measurement_count": 1,
    }

    assert ui.update(occupied)
    assert ui.update(empty)
    assert empty["ui_updated"] is True
    assert empty["held_previous_valid_frame"] is False
    assert empty["ui_held_reason"] == "NONE"
    assert ui.current_heatmap == empty["heatmap"]

    assert not ui.update(low_confidence)
    assert low_confidence["held_previous_valid_frame"] is True
    assert low_confidence["ui_held_reason"] == "LOW_CONFIDENCE"


def test_clear_empty_heatmap_zeroes_display_only():
    ui = HeatmapUI(clear_empty_heatmap=True)
    frame = {
        "confidence": "VALID",
        "heatmap": [[0.7] * 4 for _ in range(4)],
        "room_status": "EMPTY",
        "packet_count": 1,
        "active_measurement_count": 1,
    }

    assert ui.update(frame)
    assert ui.current_heatmap == [[0.0] * 4 for _ in range(4)]
    assert frame["heatmap"] == [[0.7] * 4 for _ in range(4)]


def test_ml_disabled_mode_omits_ml_fields(tmp_path):
    import csv

    clean_csv = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    geometry_path = tmp_path / "geometry.json"

    with clean_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        row = record("1->2", -64.0)
        row.pop("link_key")
        writer.writerow(row)
    baseline_path.write_text(json.dumps(baseline_json()), encoding="utf-8")
    geometry_path.write_text(json.dumps(geometry_json()), encoding="utf-8")

    frame = build_replay_frames(clean_csv, baseline_path, geometry_path, min_active_links=1)[0]

    assert "ml_enabled" not in frame
    assert "ml_presence" not in frame


def test_replay_and_live_argparsers_accept_ml_options():
    replay_args = build_replay_argparser().parse_args(
        [
            "--input",
            "clean.csv",
            "--baseline",
            "baseline.json",
            "--output",
            "frames.jsonl",
            "--enable-ml",
            "--ml-model-dir",
            "data/ml/models",
            "--ml-min-presence-proba",
            "0.5",
            "--ml-show-cell",
            "true",
            "--ml-cell-smoothing-window",
            "3",
            "--ml-min-location-proba",
            "0.7",
            "--ml-require-rti-consistency",
            "true",
            "--ml-rti-max-manhattan-distance",
            "1",
            "--clear-empty-heatmap",
            "--debug-presence",
            "--display-status-source",
            "ml",
            "--enable-hybrid-location-confidence",
            "true",
            "--hybrid-min-location-proba",
            "0.6",
            "--hybrid-min-proba-gap",
            "0.1",
            "--hybrid-max-ml-rti-distance",
            "1",
            "--show-rti-dot",
            "true",
            "--rti-dot-threshold",
            "0.6",
            "--rti-dot-min-peak",
            "0.2",
            "--enable-blob-count",
            "true",
        ]
    )
    live_args = build_live_argparser().parse_args(
        [
            "--baseline",
            "baseline.json",
            "--enable-ml",
            "--ml-model-dir",
            "data/ml/models",
            "--ml-min-presence-proba",
            "0.5",
            "--ml-show-cell",
            "true",
            "--ml-cell-smoothing-window",
            "3",
            "--ml-min-location-proba",
            "0.7",
            "--ml-require-rti-consistency",
            "true",
            "--ml-rti-max-manhattan-distance",
            "1",
            "--clear-empty-heatmap",
            "--debug-presence",
            "--display-status-source",
            "combined",
            "--enable-hybrid-location-confidence",
            "true",
            "--hybrid-min-location-proba",
            "0.6",
            "--hybrid-min-proba-gap",
            "0.1",
            "--hybrid-max-ml-rti-distance",
            "1",
            "--show-rti-dot",
            "true",
            "--rti-dot-threshold",
            "0.6",
            "--rti-dot-min-peak",
            "0.2",
            "--enable-blob-count",
            "true",
        ]
    )

    assert replay_args.enable_ml
    assert replay_args.ml_model_dir == "data/ml/models"
    assert replay_args.ml_show_cell is True
    assert replay_args.ml_cell_smoothing_window == 3
    assert replay_args.ml_min_location_proba == 0.7
    assert replay_args.ml_require_rti_consistency is True
    assert replay_args.ml_rti_max_manhattan_distance == 1
    assert replay_args.clear_empty_heatmap
    assert replay_args.debug_presence
    assert replay_args.display_status_source == "ml"
    assert replay_args.enable_hybrid_location_confidence is True
    assert replay_args.show_rti_dot is True
    assert replay_args.enable_blob_count is True
    assert live_args.enable_ml
    assert live_args.ml_model_dir == "data/ml/models"
    assert live_args.ml_show_cell is True
    assert live_args.ml_cell_smoothing_window == 3
    assert live_args.ml_min_location_proba == 0.7
    assert live_args.ml_require_rti_consistency is True
    assert live_args.ml_rti_max_manhattan_distance == 1
    assert live_args.clear_empty_heatmap
    assert live_args.debug_presence
    assert live_args.display_status_source == "combined"
    assert live_args.enable_hybrid_location_confidence is True
    assert live_args.show_rti_dot is True
    assert live_args.enable_blob_count is True
