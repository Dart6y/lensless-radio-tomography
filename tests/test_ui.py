import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from host.ui.app import (
    HeatmapUI,
    display_room_status,
    frame_status_text,
    hybrid_blob_heatmap,
    is_valid_display_frame,
    node_label_positions,
    room_status_colour,
)


@pytest.fixture(autouse=True)
def close_test_figures():
    yield
    plt.close("all")


def valid_frame():
    return {
        "confidence": "VALID",
        "heatmap": [
            [0.0, 0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6, 0.7],
            [0.8, 0.9, 1.0, 0.2],
            [0.1, 0.0, 0.3, 0.4],
        ],
        "peak_cell": [2, 2],
        "packet_count": 12,
        "active_measurement_count": 8,
        "active_directed_measurement_count": 8,
        "room_status": "OCCUPIED",
        "presence_score": 2.5,
        "presence_threshold": 1.5,
    }


def test_is_valid_display_frame_valid():
    assert is_valid_display_frame(valid_frame())


def test_is_valid_display_frame_low_confidence():
    frame = valid_frame()
    frame["confidence"] = "LOW_CONFIDENCE"

    assert not is_valid_display_frame(frame)


def test_is_valid_display_frame_bad_shape():
    frame = valid_frame()
    frame["heatmap"] = [[0.0, 1.0], [0.5, 0.2]]

    assert not is_valid_display_frame(frame)


def test_frame_status_text_contains_fields():
    text = frame_status_text(valid_frame())

    assert "VALID" in text
    assert "OCCUPIED" in text
    assert "packets=12" in text
    assert "active_measurements=8" in text
    assert "row 2, col 2" in text
    assert "Presence score: 2.50" in text
    assert "Threshold: 1.50" in text


def test_valid_frame_updates_ui_and_metadata():
    ui = HeatmapUI()
    frame = valid_frame()

    assert ui.update(frame)
    assert frame["ui_updated"]
    assert not frame["held_previous_valid_frame"]


def test_low_confidence_before_valid_does_not_crash_or_update():
    ui = HeatmapUI(hold_last_valid=True)
    frame = valid_frame()
    frame["confidence"] = "LOW_CONFIDENCE"
    frame["room_status"] = "LOW_CONFIDENCE"

    assert not ui.update(frame)
    assert not frame["ui_updated"]
    assert not frame["held_previous_valid_frame"]
    assert "LOW_CONFIDENCE" in ui.room_status_text.get_text()
    assert "LOW_CONFIDENCE" in ui.status_text.get_text()


def test_low_confidence_after_valid_holds_previous_heatmap():
    ui = HeatmapUI(hold_last_valid=True)
    valid = valid_frame()
    low_confidence = valid_frame()
    low_confidence["confidence"] = "LOW_CONFIDENCE"
    low_confidence["room_status"] = "LOW_CONFIDENCE"
    low_confidence["heatmap"] = [[0.0] * 4 for _ in range(4)]

    ui.update(valid)
    assert not ui.update(low_confidence)

    assert not low_confidence["ui_updated"]
    assert low_confidence["held_previous_valid_frame"]
    assert ui.current_heatmap == valid["heatmap"]


def test_room_status_indicator_accepts_all_statuses():
    ui = HeatmapUI()
    for status in ["OCCUPIED", "EMPTY", "LOW_CONFIDENCE"]:
        frame = valid_frame()
        frame["room_status"] = status
        if status == "LOW_CONFIDENCE":
            frame["confidence"] = "LOW_CONFIDENCE"
        ui.update(frame)
        assert ui.room_badge.get_color() == room_status_colour(status)
        assert status in ui.room_status_text.get_text()


def test_room_status_indicator_uses_final_room_status():
    ui = HeatmapUI()
    frame = valid_frame()
    frame["room_status"] = "OCCUPIED"
    frame["final_room_status"] = "EMPTY"

    ui.update(frame)

    assert ui.room_badge.get_color() == room_status_colour("EMPTY")
    assert "FINAL STATUS: EMPTY" in ui.room_status_text.get_text()
    assert "RTI status: OCCUPIED" in ui.status_text.get_text()


def test_clear_empty_heatmap_uses_final_room_status():
    ui = HeatmapUI(clear_empty_heatmap=True)
    frame = valid_frame()
    frame["room_status"] = "OCCUPIED"
    frame["final_room_status"] = "EMPTY"
    frame["heatmap"] = [[0.8] * 4 for _ in range(4)]

    assert ui.update(frame)
    assert ui.current_heatmap == [[0.0] * 4 for _ in range(4)]


def test_node_label_positions_map_geometry_to_heatmap_coordinates():
    positions = node_label_positions(
        {
            "area_width_m": 2.0,
            "area_height_m": 2.0,
            "grid_rows": 4,
            "grid_cols": 4,
            "nodes": {"1": [0.0, 0.0], "4": [2.0, 2.0]},
        }
    )

    assert positions[0]["label"] == "Node 1"
    assert positions[0]["x"] == -0.5
    assert positions[0]["y"] == -0.5
    assert positions[1]["label"] == "Node 4"
    assert positions[1]["x"] == 3.5
    assert positions[1]["y"] == 3.5


def test_heatmap_ui_can_initialise_with_node_labels():
    ui = HeatmapUI(
        geometry_config={
            "area_width_m": 2.0,
            "area_height_m": 2.0,
            "grid_rows": 4,
            "grid_cols": 4,
            "nodes": {"1": [0.0, 0.0], "2": [1.0, 0.0]},
        },
        show_nodes=True,
    )

    assert ui.show_nodes
    assert len(ui.node_artists) >= 2


def test_ml_marker_hidden_when_localisation_gate_rejects_cell():
    ui = HeatmapUI()
    frame = valid_frame()
    frame.update(
        {
            "ml_enabled": True,
            "ml_presence": "OCCUPIED",
            "ml_presence_proba": 0.95,
            "ml_location_proba": 0.45,
            "ml_cell_raw": 7,
            "ml_cell_smoothed": 7,
            "ml_predicted_cell": None,
            "ml_predicted_row": None,
            "ml_predicted_col": None,
            "ml_cell_displayed": False,
            "ml_cell_display_reason": "LOW_LOCATION_PROBA",
        }
    )

    ui.update(frame)

    assert not ui.ml_cell_marker.get_visible()
    assert "LOW_LOCATION_PROBA" in ui.status_text.get_text()


def test_optional_rti_centroid_dot_is_drawn_only_for_valid_centroid():
    ui = HeatmapUI(show_rti_dot=True)
    frame = valid_frame()
    frame.update(
        {
            "rti_centroid_valid": True,
            "rti_centroid_x": 1.75,
            "rti_centroid_y": 2.0,
        }
    )

    ui.update(frame)

    assert ui.rti_centroid_marker.get_visible()


def test_optional_rti_centroid_dot_is_hidden_for_empty_or_invalid_frame():
    ui = HeatmapUI(show_rti_dot=True)
    frame = valid_frame()
    frame.update(
        {
            "rti_centroid_valid": True,
            "rti_centroid_x": 1.75,
            "rti_centroid_y": 2.0,
        }
    )
    ui.update(frame)
    frame["rti_centroid_valid"] = False
    frame["room_status"] = "EMPTY"

    ui.update(frame)

    assert not ui.rti_centroid_marker.get_visible()


def test_experimental_blob_markers_are_drawn_only_when_enabled():
    ui = HeatmapUI(enable_blob_count=True)
    frame = valid_frame()
    frame.update(
        {
            "people_count_experimental": True,
            "rti_blob_centres": [[0.0, 0.0], [3.0, 3.0]],
        }
    )

    ui.update(frame)

    assert ui.rti_blob_markers.get_visible()


def test_hybrid_blob_display_does_not_overwrite_raw_heatmap():
    ui = HeatmapUI(hybrid_position_display_mode="blob", hybrid_blob_sigma=0.5)
    frame = valid_frame()
    raw_heatmap = [row[:] for row in frame["heatmap"]]
    frame.update(
        {
            "enable_hybrid_position": True,
            "hybrid_position_valid": True,
            "hybrid_position_row": 1.0,
            "hybrid_position_col": 1.0,
            "hybrid_position_x": 1.0,
            "hybrid_position_y": 1.0,
            "hybrid_position_source": "ML_ONLY",
            "hybrid_position_confidence": 0.9,
        }
    )

    assert ui.update(frame)

    assert frame["heatmap"] == raw_heatmap
    assert ui.current_heatmap == hybrid_blob_heatmap(frame, sigma=0.5)
    assert ui.current_heatmap != raw_heatmap


def test_hybrid_raw_mode_keeps_existing_heatmap_and_markers_hidden():
    ui = HeatmapUI()
    frame = valid_frame()
    frame.update(
        {
            "enable_hybrid_position": True,
            "hybrid_position_valid": True,
            "hybrid_position_row": 1.0,
            "hybrid_position_col": 1.0,
            "hybrid_position_x": 1.0,
            "hybrid_position_y": 1.0,
        }
    )

    assert ui.update(frame)

    assert ui.current_heatmap == frame["heatmap"]
    assert not ui.hybrid_position_marker.get_visible()


def test_display_room_status_prefers_stable_status_when_enabled():
    frame = valid_frame()
    frame["final_room_status"] = "EMPTY"
    frame["presence_stabilised"] = True
    frame["stable_room_status"] = "OCCUPIED"

    assert display_room_status(frame) == "OCCUPIED"


def test_clear_empty_heatmap_follows_stable_status():
    ui = HeatmapUI(clear_empty_heatmap=True)
    frame = valid_frame()
    frame["final_room_status"] = "EMPTY"
    frame["presence_stabilised"] = True
    frame["stable_room_status"] = "OCCUPIED"

    ui.update(frame)

    assert ui.current_heatmap == frame["heatmap"]
    assert "Stable status: OCCUPIED" in ui.status_text.get_text()


def test_ml_marker_hidden_when_stable_status_empty():
    ui = HeatmapUI()
    frame = valid_frame()
    frame.update(
        {
            "final_room_status": "OCCUPIED",
            "presence_stabilised": True,
            "stable_room_status": "EMPTY",
            "ml_enabled": True,
            "ml_presence": "OCCUPIED",
            "ml_cell_displayed": True,
            "ml_predicted_row": 1,
            "ml_predicted_col": 1,
        }
    )

    ui.update(frame)

    assert not ui.ml_cell_marker.get_visible()


def test_blob_display_mode_uses_frame_display_heatmap():
    ui = HeatmapUI(display_heatmap_mode="ml_blob")
    frame = valid_frame()
    raw_heatmap = [row[:] for row in frame["heatmap"]]
    display_heatmap = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.2, 0.0],
        [0.0, 0.2, 0.1, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    frame.update(
        {
            "display_heatmap_mode": "ml_blob",
            "display_heatmap": display_heatmap,
            "display_blob_valid": True,
        }
    )

    ui.update(frame)

    assert frame["heatmap"] == raw_heatmap
    assert ui.current_heatmap == display_heatmap


def test_raw_display_mode_ignores_display_heatmap_layer():
    ui = HeatmapUI(display_heatmap_mode="raw")
    frame = valid_frame()
    frame.update(
        {
            "display_heatmap_mode": "ml_blob",
            "display_heatmap": [[0.0] * 4 for _ in range(4)],
            "display_blob_valid": True,
        }
    )

    ui.update(frame)

    assert ui.current_heatmap == frame["heatmap"]


def test_ml_outline_hidden_in_blob_mode_when_requested():
    ui = HeatmapUI(display_heatmap_mode="ml_blob", hide_ml_outline_in_blob_mode=True)
    frame = valid_frame()
    frame.update(
        {
            "display_heatmap_mode": "ml_blob",
            "display_heatmap": frame["heatmap"],
            "ml_enabled": True,
            "ml_presence": "OCCUPIED",
            "ml_cell_displayed": True,
            "ml_predicted_row": 1,
            "ml_predicted_col": 1,
        }
    )

    ui.update(frame)

    assert not ui.ml_cell_marker.get_visible()


def test_rti_dot_hidden_in_blob_mode_when_requested():
    ui = HeatmapUI(
        show_rti_dot=True,
        display_heatmap_mode="ml_blob",
        hide_rti_dot_in_blob_mode=True,
    )
    frame = valid_frame()
    frame.update(
        {
            "display_heatmap_mode": "ml_blob",
            "display_heatmap": frame["heatmap"],
            "rti_centroid_valid": True,
            "rti_centroid_x": 1.0,
            "rti_centroid_y": 1.0,
        }
    )

    ui.update(frame)

    assert not ui.rti_centroid_marker.get_visible()
