import pytest

from host.ml.localisation_stability import apply_hybrid_position


def occupied_frame():
    return {
        "confidence": "VALID",
        "room_status": "OCCUPIED",
        "final_room_status": "OCCUPIED",
        "ml_presence": "OCCUPIED",
        "ml_presence_after_threshold": "OCCUPIED",
        "ml_cell_smoothed": 6,
        "ml_predicted_cell": 6,
        "ml_cell_top1_proba": 0.85,
        "ml_cell_probability_gap": 0.20,
        "rti_centroid_valid": True,
        "rti_centroid_row": 1.2,
        "rti_centroid_col": 1.1,
        "rti_heatmap_quality": "GOOD",
        "rti_peak_value": 0.9,
        "rti_peak_gap": 0.2,
    }


def test_strong_ml_and_close_rti_gives_blended_position():
    frame = occupied_frame()

    apply_hybrid_position(frame, enabled=True, ml_weight=0.5, rti_weight=0.5)

    assert frame["hybrid_position_valid"] is True
    assert frame["hybrid_position_source"] == "ML_RTI_BLEND"
    assert frame["hybrid_position_row"] == pytest.approx(1.1)
    assert frame["hybrid_position_col"] == pytest.approx(1.05)
    assert frame["hybrid_position_x"] == frame["hybrid_position_col"]
    assert frame["hybrid_position_y"] == frame["hybrid_position_row"]


def test_strong_ml_and_far_rti_gives_ml_only_position():
    frame = occupied_frame()
    frame["rti_centroid_row"] = 3.0
    frame["rti_centroid_col"] = 3.0

    apply_hybrid_position(frame, enabled=True, max_ml_rti_distance=0.5)

    assert frame["hybrid_position_valid"] is True
    assert frame["hybrid_position_source"] == "ML_ONLY"
    assert frame["hybrid_position_row"] == 1.0
    assert frame["hybrid_position_col"] == 1.0


def test_strong_rti_and_weak_ml_gives_rti_only_position():
    frame = occupied_frame()
    frame["ml_cell_top1_proba"] = 0.25

    apply_hybrid_position(frame, enabled=True)

    assert frame["hybrid_position_valid"] is True
    assert frame["hybrid_position_source"] == "RTI_ONLY"
    assert frame["hybrid_position_row"] == 1.2
    assert frame["hybrid_position_col"] == 1.1


def test_both_weak_gives_no_exact_position():
    frame = occupied_frame()
    frame["ml_cell_top1_proba"] = 0.25
    frame["rti_heatmap_quality"] = "WEAK"
    frame["rti_centroid_valid"] = False

    apply_hybrid_position(frame, enabled=True)

    assert frame["hybrid_position_valid"] is False
    assert frame["hybrid_position_reason"] == "WEAK_OR_INCONSISTENT"


def test_empty_frame_gives_no_hybrid_position():
    frame = occupied_frame()
    frame["final_room_status"] = "EMPTY"

    apply_hybrid_position(frame, enabled=True)

    assert frame["hybrid_position_valid"] is False
    assert frame["hybrid_position_reason"] == "ROOM_NOT_OCCUPIED"


def test_disabled_hybrid_position_leaves_no_exact_position():
    frame = occupied_frame()

    apply_hybrid_position(frame, enabled=False)

    assert frame["hybrid_position_valid"] is False
    assert frame["hybrid_position_source"] == "DISABLED"
