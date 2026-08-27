from host.ml.localisation_stability import PresenceStabilizer


def frame(status, proba, index, confidence="VALID"):
    return {
        "frame_index": index,
        "window_end_ts": float(index),
        "confidence": confidence,
        "room_status": status if confidence == "VALID" else "LOW_CONFIDENCE",
        "final_room_status": status if confidence == "VALID" else "LOW_CONFIDENCE",
        "ml_enabled": True,
        "ml_presence": status,
        "ml_presence_after_threshold": status,
        "ml_presence_proba": proba,
        "ml_cell_displayed": status == "OCCUPIED",
        "ml_predicted_cell": 6 if status == "OCCUPIED" else None,
        "ml_predicted_row": 1 if status == "OCCUPIED" else None,
        "ml_predicted_col": 1 if status == "OCCUPIED" else None,
    }


def stabilizer():
    return PresenceStabilizer(
        enabled=True,
        stability_window=5,
        occupied_votes=3,
        empty_votes=5,
        enter_threshold=0.75,
        exit_threshold=0.45,
        hold_occupied_seconds=3,
    )


def test_flickering_sequence_becomes_stable_occupied_after_enough_votes():
    stable = stabilizer()
    sequence = [
        frame("EMPTY", 0.20, 0),
        frame("OCCUPIED", 0.90, 1),
        frame("EMPTY", 0.30, 2),
        frame("OCCUPIED", 0.86, 3),
        frame("OCCUPIED", 0.82, 4),
    ]

    for item in sequence:
        stable.apply_to_frame(item)

    assert sequence[-1]["stable_room_status"] == "OCCUPIED"
    assert sequence[-1]["final_room_status"] == "OCCUPIED"
    assert sequence[-1]["presence_history_occupied_count"] == 3


def test_leaving_room_becomes_empty_only_after_enough_empty_frames():
    stable = stabilizer()
    sequence = [
        frame("OCCUPIED", 0.90, 0),
        frame("OCCUPIED", 0.88, 1),
        frame("OCCUPIED", 0.86, 2),
        frame("EMPTY", 0.20, 6),
        frame("EMPTY", 0.20, 7),
        frame("EMPTY", 0.20, 8),
        frame("EMPTY", 0.20, 9),
        frame("EMPTY", 0.20, 10),
    ]

    for item in sequence[:7]:
        stable.apply_to_frame(item)
    assert sequence[6]["stable_room_status"] == "OCCUPIED"

    stable.apply_to_frame(sequence[7])
    assert sequence[7]["stable_room_status"] == "EMPTY"
    assert sequence[7]["presence_stabilisation_reason"] == "EXIT_EMPTY"
    assert sequence[7]["ml_cell_displayed"] is False
    assert sequence[7]["ml_predicted_cell"] is None


def test_low_confidence_frame_does_not_clear_stable_occupied():
    stable = stabilizer()
    for item in [frame("OCCUPIED", 0.90, 0), frame("OCCUPIED", 0.90, 1), frame("OCCUPIED", 0.90, 2)]:
        stable.apply_to_frame(item)
    low_confidence = frame("EMPTY", 0.0, 3, confidence="LOW_CONFIDENCE")

    stable.apply_to_frame(low_confidence)

    assert low_confidence["stable_room_status"] == "OCCUPIED"
    assert low_confidence["final_room_status"] == "OCCUPIED"
    assert low_confidence["presence_stabilisation_reason"] == "LOW_CONFIDENCE_HOLD"


def test_raw_ml_fields_are_preserved_when_stabilised():
    stable = stabilizer()
    item = frame("OCCUPIED", 0.91, 0)

    stable.apply_to_frame(item)

    assert item["ml_presence"] == "OCCUPIED"
    assert item["ml_presence_after_threshold"] == "OCCUPIED"
    assert item["ml_presence_proba"] == 0.91
    assert item["raw_ml_room_status"] == "OCCUPIED"
    assert item["raw_ml_presence_proba"] == 0.91


def test_disabled_presence_stabilisation_preserves_existing_final_status():
    stable = PresenceStabilizer(enabled=False)
    item = frame("EMPTY", 0.20, 0)
    item["final_room_status"] = "EMPTY"

    stable.apply_to_frame(item)

    assert item["presence_stabilised"] is False
    assert item["stable_room_status"] == "EMPTY"
    assert item["final_room_status"] == "EMPTY"
    assert item["presence_stabilisation_reason"] == "DISABLED"
