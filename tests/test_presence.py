from host.processing.presence import (
    ROOM_STATUS_EMPTY,
    ROOM_STATUS_LOW_CONFIDENCE,
    ROOM_STATUS_OCCUPIED,
    classify_room_presence,
    presence_score_from_y,
)


def test_presence_score_uses_mean_of_top_k_y_values():
    assert presence_score_from_y([0.5, 3.0, 1.0, 2.0], presence_top_k=2) == 2.5


def test_presence_score_uses_mean_when_fewer_than_top_k():
    assert presence_score_from_y([1.0, 2.0], presence_top_k=5) == 1.5


def test_occupied_when_score_exceeds_threshold_and_confidence_valid():
    frame = {"confidence": "VALID", "y": [0.5, 2.0, 3.0]}

    classify_room_presence(frame, presence_threshold=2.0, presence_top_k=2)

    assert frame["presence_score"] == 2.5
    assert frame["room_status"] == ROOM_STATUS_OCCUPIED


def test_empty_when_score_below_threshold_and_confidence_valid():
    frame = {"confidence": "VALID", "y": [0.5, 1.0, 1.2]}

    classify_room_presence(frame, presence_threshold=2.0, presence_top_k=2)

    assert frame["room_status"] == ROOM_STATUS_EMPTY


def test_low_confidence_overrides_score():
    frame = {"confidence": "LOW_CONFIDENCE", "y": [10.0, 9.0, 8.0]}

    classify_room_presence(frame, presence_threshold=2.0, presence_top_k=2)

    assert frame["room_status"] == ROOM_STATUS_LOW_CONFIDENCE
