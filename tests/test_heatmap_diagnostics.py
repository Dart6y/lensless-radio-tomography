import pytest

from host.processing.heatmap_diagnostics import (
    RTI_CENTROID_REASON_FLAT_HEATMAP,
    RTI_CENTROID_REASON_LOW_CONFIDENCE,
    RTI_CENTROID_REASON_ROOM_NOT_OCCUPIED,
    apply_heatmap_diagnostics,
    apply_blob_diagnostics,
)


def peaked_heatmap():
    return [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.7, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]


def test_centroid_uses_strong_cells_from_valid_occupied_heatmap():
    frame = {"confidence": "VALID", "room_status": "OCCUPIED", "heatmap": peaked_heatmap()}

    apply_heatmap_diagnostics(frame, centroid_threshold=0.60, centroid_min_peak=0.20)

    assert frame["rti_centroid_valid"] is True
    assert frame["rti_centroid_row"] == 1.0
    assert 1.5 < frame["rti_centroid_col"] < 2.0
    assert frame["rti_peak_value"] == 1.0
    assert frame["rti_second_peak_value"] == 0.7
    assert frame["rti_peak_gap"] == pytest.approx(0.3)


def test_flat_heatmap_does_not_produce_centroid():
    frame = {"confidence": "VALID", "room_status": "OCCUPIED", "heatmap": [[1.0] * 4 for _ in range(4)]}

    apply_heatmap_diagnostics(frame)

    assert frame["rti_centroid_valid"] is False
    assert frame["rti_centroid_reason"] == RTI_CENTROID_REASON_FLAT_HEATMAP
    assert frame["rti_heatmap_quality"] == "FLAT"


def test_invalid_confidence_and_empty_room_do_not_produce_centroid():
    low_confidence = {"confidence": "LOW_CONFIDENCE", "room_status": "LOW_CONFIDENCE", "heatmap": peaked_heatmap()}
    empty = {"confidence": "VALID", "room_status": "EMPTY", "heatmap": peaked_heatmap()}

    apply_heatmap_diagnostics(low_confidence)
    apply_heatmap_diagnostics(empty)

    assert low_confidence["rti_centroid_reason"] == RTI_CENTROID_REASON_LOW_CONFIDENCE
    assert empty["rti_centroid_reason"] == RTI_CENTROID_REASON_ROOM_NOT_OCCUPIED


def test_experimental_blob_detection_reports_separated_bright_regions():
    frame = {
        "confidence": "VALID",
        "room_status": "OCCUPIED",
        "heatmap": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.8],
        ],
    }
    apply_heatmap_diagnostics(frame)

    apply_blob_diagnostics(frame, enabled=True, blob_threshold=0.60, blob_min_confidence=0.40)

    assert frame["people_count_experimental"] is True
    assert frame["rti_blob_count"] == 2
    assert frame["possible_people_count"] == 2
    assert frame["rti_blob_centres"] == [[0.0, 0.0], [3.0, 3.0]]


def test_blob_detection_is_disabled_by_default():
    frame = {"confidence": "VALID", "room_status": "OCCUPIED", "heatmap": peaked_heatmap()}

    apply_blob_diagnostics(frame)

    assert frame["people_count_experimental"] is False
    assert frame["possible_people_count"] == 0
