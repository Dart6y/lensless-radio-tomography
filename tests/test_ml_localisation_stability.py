from host.ml.localisation_stability import (
    DISPLAY_REASON_DISPLAYED,
    DISPLAY_REASON_LOW_LOCATION_PROBA,
    DISPLAY_REASON_RTI_INCONSISTENT,
    MLCellStabilizer,
    apply_display_heatmap,
    apply_hybrid_location_confidence,
    gaussian_display_blob_heatmap,
    ml_localisation_stability_metrics,
)


def occupied_frame(cell, probability=0.9, peak_cell=None):
    return {
        "ml_presence": "OCCUPIED",
        "ml_presence_after_threshold": "OCCUPIED",
        "ml_cell_raw": cell,
        "ml_location_proba": probability,
        "ml_cell_proba": probability,
        "peak_cell": peak_cell,
    }


def test_low_location_probability_hides_cell_but_keeps_occupied_presence():
    stabilizer = MLCellStabilizer(min_location_proba=0.8)
    frame = occupied_frame(7, probability=0.55)

    stabilizer.apply_to_frame(frame)

    assert frame["ml_presence_after_threshold"] == "OCCUPIED"
    assert frame["ml_cell_raw"] == 7
    assert frame["ml_cell_smoothed"] == 7
    assert frame["ml_location_passed_threshold"] is False
    assert frame["ml_cell_displayed"] is False
    assert frame["ml_predicted_cell"] is None
    assert frame["ml_cell_display_reason"] == DISPLAY_REASON_LOW_LOCATION_PROBA


def test_probability_weighted_vote_suppresses_single_frame_cell_jump():
    stabilizer = MLCellStabilizer(smoothing_window=3)

    first = occupied_frame(7, probability=0.9)
    second = occupied_frame(7, probability=0.8)
    third = occupied_frame(8, probability=0.95)
    stabilizer.apply_to_frame(first)
    stabilizer.apply_to_frame(second)
    stabilizer.apply_to_frame(third)

    assert third["ml_cell_raw"] == 8
    assert third["ml_cell_smoothed"] == 7
    assert third["ml_predicted_cell"] == 7
    assert third["ml_cell_display_reason"] == DISPLAY_REASON_DISPLAYED


def test_rti_consistency_gate_hides_distant_smoothed_cell():
    stabilizer = MLCellStabilizer(require_rti_consistency=True, rti_max_manhattan_distance=1)
    frame = occupied_frame(7, peak_cell=[0, 0])

    stabilizer.apply_to_frame(frame)

    assert frame["ml_rti_consistent"] is False
    assert frame["ml_cell_displayed"] is False
    assert frame["ml_cell_display_reason"] == DISPLAY_REASON_RTI_INCONSISTENT


def test_rti_consistency_gate_displays_nearby_cell():
    stabilizer = MLCellStabilizer(require_rti_consistency=True, rti_max_manhattan_distance=0)
    frame = occupied_frame(7, peak_cell=[2, 1])

    stabilizer.apply_to_frame(frame)

    assert frame["ml_rti_consistent"] is True
    assert frame["ml_predicted_cell"] == 7
    assert frame["ml_cell_displayed"] is True


def test_empty_frame_clears_previous_occupied_vote():
    stabilizer = MLCellStabilizer(smoothing_window=3)
    stabilizer.apply_to_frame(occupied_frame(7))
    empty = {"ml_presence": "EMPTY", "ml_presence_after_threshold": "EMPTY"}
    stabilizer.apply_to_frame(empty)
    new_occupied = occupied_frame(8)
    stabilizer.apply_to_frame(new_occupied)

    assert empty["ml_cell_smoothed"] is None
    assert new_occupied["ml_cell_smoothed"] == 8


def test_stability_metrics_report_raw_and_smoothed_switches():
    frames = [
        {"ml_cell_raw": 7, "ml_cell_smoothed": 7, "ml_predicted_cell": 7, "ml_cell_displayed": True},
        {"ml_cell_raw": 8, "ml_cell_smoothed": 7, "ml_predicted_cell": 7, "ml_cell_displayed": True},
        {"ml_cell_raw": 7, "ml_cell_smoothed": 7, "ml_predicted_cell": 7, "ml_cell_displayed": True},
    ]

    metrics = ml_localisation_stability_metrics(frames, ground_truth_cell=7)

    assert metrics["raw_cell_switch_count"] == 2
    assert metrics["smoothed_cell_switch_count"] == 0
    assert metrics["displayed_cell_percentage"] == 100.0
    assert metrics["displayed_exact_cell_accuracy"] == 1.0
    assert metrics["displayed_adjacent_cell_accuracy"] == 1.0


def test_hybrid_confidence_accepts_strong_adjacent_ml_and_rti_evidence():
    frame = occupied_frame(7, probability=0.91, peak_cell=[2, 1])
    frame.update(
        {
            "ml_cell_smoothed": 7,
            "ml_predicted_cell": 7,
            "ml_predicted_row": 2,
            "ml_predicted_col": 1,
            "ml_cell_displayed": True,
            "ml_cell_top1_proba": 0.91,
            "ml_cell_probability_gap": 0.35,
            "rti_heatmap_quality": "GOOD",
        }
    )

    apply_hybrid_location_confidence(frame, enabled=True)

    assert frame["ml_rti_distance"] == 0.0
    assert frame["ml_rti_agree"] is True
    assert frame["location_confidence_level"] == "HIGH"
    assert frame["ml_cell_displayed"] is True


def test_hybrid_confidence_hides_outline_when_ml_and_rti_disagree():
    frame = occupied_frame(7, probability=0.91, peak_cell=[0, 3])
    frame.update(
        {
            "ml_cell_smoothed": 7,
            "ml_predicted_cell": 7,
            "ml_predicted_row": 2,
            "ml_predicted_col": 1,
            "ml_cell_displayed": True,
            "ml_cell_top1_proba": 0.91,
            "ml_cell_probability_gap": 0.35,
            "rti_heatmap_quality": "GOOD",
        }
    )

    apply_hybrid_location_confidence(frame, enabled=True, max_ml_rti_distance=1)

    assert frame["ml_rti_distance"] == 4.0
    assert frame["ml_rti_agree"] is False
    assert frame["location_confidence_level"] == "LOW"
    assert frame["ml_predicted_cell"] is None
    assert frame["ml_cell_displayed"] is False


def test_disabled_hybrid_confidence_preserves_legacy_outline():
    frame = occupied_frame(7, probability=0.20, peak_cell=[0, 3])
    frame.update({"ml_predicted_cell": 7, "ml_cell_displayed": True})

    apply_hybrid_location_confidence(frame, enabled=False)

    assert frame["displayed_location_mode"] == "LEGACY"
    assert frame["ml_predicted_cell"] == 7
    assert frame["ml_cell_displayed"] is True


def display_frame(status="OCCUPIED"):
    return {
        "confidence": "VALID",
        "final_room_status": status,
        "room_status": status,
        "heatmap": [
            [0.2, 0.1, 0.0, 0.0],
            [0.3, 0.9, 0.4, 0.1],
            [0.2, 0.5, 0.8, 0.2],
            [0.0, 0.1, 0.2, 0.1],
        ],
    }


def test_empty_frame_in_blob_mode_produces_zero_display_heatmap():
    frame = display_frame(status="EMPTY")
    raw_heatmap = [row[:] for row in frame["heatmap"]]

    apply_display_heatmap(frame, mode="ml_blob", clear_empty_heatmap=True)

    assert frame["heatmap"] == raw_heatmap
    assert frame["display_heatmap"] == [[0.0] * 4 for _ in range(4)]
    assert frame["display_blob_valid"] is False
    assert frame["display_blob_reason"] == "ROOM_EMPTY"


def test_occupied_ml_cell_blob_is_centred_on_displayed_cell():
    frame = display_frame()
    frame.update(
        {
            "ml_cell_displayed": True,
            "ml_predicted_cell": 16,
            "ml_location_proba": 0.82,
        }
    )
    raw_heatmap = [row[:] for row in frame["heatmap"]]

    apply_display_heatmap(frame, mode="ml_blob", sigma=0.4, peak_value=1.0)

    assert frame["heatmap"] == raw_heatmap
    assert frame["display_heatmap_mode"] == "ml_blob"
    assert frame["display_blob_valid"] is True
    assert frame["display_blob_row"] == 3.0
    assert frame["display_blob_col"] == 3.0
    assert frame["display_blob_source"] == "ML_CELL"
    assert frame["display_heatmap"][3][3] == 1.0


def test_blob_display_has_single_peak():
    heatmap = gaussian_display_blob_heatmap(1.0, 2.0, sigma=0.35, peak_value=1.0)

    values = [value for row in heatmap for value in row]
    assert values.count(max(values)) == 1
    assert heatmap[1][2] == max(values)


def test_raw_display_mode_preserves_existing_heatmap_layer():
    frame = display_frame()

    apply_display_heatmap(frame, mode="raw")

    assert frame["display_heatmap_mode"] == "raw"
    assert frame["display_heatmap"] == frame["heatmap"]
    assert frame["display_blob_valid"] is False
