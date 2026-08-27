import pytest

from host.processing.geometry import WEIGHT_MODEL_GRADUAL
from host.processing.reconstruct import (
    build_weight_matrix,
    peak_cell_from_heatmap,
    reconstruct_heatmap,
)


def default_config():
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


def test_build_weight_matrix_shape():
    matrix = build_weight_matrix(default_config(), ["1->2", "2->3", "3->4"])

    assert len(matrix) == 3
    assert all(len(row) == 16 for row in matrix)


def test_build_weight_matrix_shape_with_gradual_model():
    matrix = build_weight_matrix(
        default_config(),
        ["1->2", "2->3", "3->4"],
        weight_model=WEIGHT_MODEL_GRADUAL,
    )

    assert len(matrix) == 3
    assert all(len(row) == 16 for row in matrix)


def test_reconstruct_heatmap_shape_4x4():
    result = reconstruct_heatmap([1.0, 2.0, 3.0], ["1->2", "2->3", "3->4"], default_config())

    assert len(result["heatmap"]) == 4
    assert all(len(row) == 4 for row in result["heatmap"])
    assert result["active_measurement_count"] == 3


def test_reconstruct_heatmap_normalised_0_to_1():
    result = reconstruct_heatmap([1.0, 2.0, 3.0], ["1->2", "2->3", "3->4"], default_config())
    values = [value for row in result["heatmap"] for value in row]

    assert min(values) >= 0.0
    assert max(values) <= 1.0
    assert max(values) == 1.0


def test_peak_cell_from_heatmap():
    heatmap = [
        [0.0, 0.2, 0.1, 0.0],
        [0.3, 0.4, 0.9, 0.0],
        [0.1, 0.2, 0.3, 0.4],
        [0.0, 0.0, 0.0, 0.0],
    ]

    assert peak_cell_from_heatmap(heatmap) == [1, 2]


def test_empty_input_returns_zero_heatmap():
    result = reconstruct_heatmap([], [], default_config())

    assert result["heatmap"] == [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    assert result["peak_cell"] is None
    assert result["active_measurement_count"] == 0


def test_mismatched_y_and_links_raises():
    with pytest.raises(ValueError, match="len\\(y\\) must match len\\(active_links\\)"):
        reconstruct_heatmap([1.0], ["1->2", "2->3"], default_config())


def test_directed_links_are_kept_separate():
    matrix = build_weight_matrix(default_config(), ["1->2", "2->1"])

    assert len(matrix) == 2
    assert matrix[0] == matrix[1]

    result = reconstruct_heatmap([1.0, 2.0], ["1->2", "2->1"], default_config())

    assert result["active_links"] == ["1->2", "2->1"]
    assert result["active_measurement_count"] == 2


def test_link_weights_none_matches_old_reconstruction():
    unweighted = reconstruct_heatmap([1.0, 2.0], ["1->2", "2->3"], default_config())
    weighted = reconstruct_heatmap(
        [1.0, 2.0],
        ["1->2", "2->3"],
        default_config(),
        link_weights=[1.0, 1.0],
    )

    assert weighted["heatmap"] == unweighted["heatmap"]
    assert weighted["peak_cell"] == unweighted["peak_cell"]


def test_weighted_reconstruction_accepts_aligned_weights():
    result = reconstruct_heatmap(
        [1.0, 2.0],
        ["1->2", "2->3"],
        default_config(),
        link_weights=[0.5, 1.0],
    )

    assert len(result["heatmap"]) == 4
    assert all(len(row) == 4 for row in result["heatmap"])


def test_mismatched_link_weights_raises():
    with pytest.raises(ValueError, match="len\\(link_weights\\) must match len\\(active_links\\)"):
        reconstruct_heatmap([1.0], ["1->2"], default_config(), link_weights=[1.0, 0.5])


def test_invalid_link_weight_value_raises():
    with pytest.raises(ValueError, match="link_weights must contain finite non-negative values"):
        reconstruct_heatmap([1.0], ["1->2"], default_config(), link_weights=[-1.0])


def test_reconstruct_heatmap_accepts_gradual_weight_model():
    result = reconstruct_heatmap(
        [1.0, 2.0, 3.0],
        ["1->2", "2->3", "3->4"],
        default_config(),
        weight_model=WEIGHT_MODEL_GRADUAL,
    )

    assert len(result["heatmap"]) == 4
    assert all(len(row) == 4 for row in result["heatmap"])


def test_invalid_weight_model_raises():
    with pytest.raises(ValueError, match="weight_model must be one of"):
        reconstruct_heatmap([1.0], ["1->2"], default_config(), weight_model="bad")


def test_gradual_reconstruction_requires_positive_ellipse_lambda():
    with pytest.raises(ValueError, match="ellipse_lambda must be greater than 0"):
        reconstruct_heatmap(
            [1.0],
            ["1->2"],
            default_config(),
            ellipse_lambda=0.0,
            weight_model=WEIGHT_MODEL_GRADUAL,
        )
