import pytest

from host.processing.smoothing import TemporalHeatmapSmoother, validate_smoothing_alpha


def frame(heatmap, confidence="VALID"):
    return {
        "confidence": confidence,
        "heatmap": heatmap,
        "peak_cell": None,
    }


def test_smoothing_alpha_zero_preserves_current_heatmap():
    heatmap = [
        [0.0, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    smoother = TemporalHeatmapSmoother(smoothing_alpha=0.0)

    smoothed = smoother.apply_to_frame(frame(heatmap))

    assert smoothed["heatmap"] == heatmap
    assert smoothed["smoothing_alpha"] == 0.0
    assert not smoothed["smoothing_enabled"]


def test_first_valid_frame_is_not_damped():
    heatmap = [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.8, 0.0, 0.0],
        [0.0, 0.0, 0.4, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    smoother = TemporalHeatmapSmoother(smoothing_alpha=0.6)

    smoothed = smoother.apply_to_frame(frame(heatmap))

    assert smoothed["heatmap"] == heatmap
    assert smoothed["smoothing_enabled"]


def test_smoothing_blends_two_valid_heatmaps():
    previous = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    current = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    smoother = TemporalHeatmapSmoother(smoothing_alpha=0.6)

    smoother.apply_to_frame(frame(previous))
    smoothed = smoother.apply_to_frame(frame(current))

    assert smoothed["heatmap"][0][0] == pytest.approx(0.6)
    assert smoothed["heatmap"][0][1] == pytest.approx(0.4)
    assert len(smoothed["heatmap"]) == 4
    assert all(len(row) == 4 for row in smoothed["heatmap"])


def test_low_confidence_frame_does_not_update_smoothing_state():
    valid_a = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    low_confidence = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    valid_c = [
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    smoother = TemporalHeatmapSmoother(smoothing_alpha=0.6)

    smoother.apply_to_frame(frame(valid_a))
    low_frame = smoother.apply_to_frame(frame(low_confidence, confidence="LOW_CONFIDENCE"))
    smoothed = smoother.apply_to_frame(frame(valid_c))

    assert low_frame["heatmap"] == low_confidence
    assert smoothed["heatmap"][0][0] == pytest.approx(0.6)
    assert smoothed["heatmap"][0][1] == pytest.approx(0.0)
    assert smoothed["heatmap"][0][2] == pytest.approx(0.4)


def test_invalid_smoothing_alpha_raises():
    with pytest.raises(ValueError, match="0.0 <= smoothing_alpha < 1.0"):
        validate_smoothing_alpha(1.0)
