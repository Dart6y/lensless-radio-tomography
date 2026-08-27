import math

import pytest

from host.processing.geometry import (
    WEIGHT_MODEL_BINARY,
    WEIGHT_MODEL_GRADUAL,
    build_weight_row,
    get_node_position,
    grid_cell_centres,
    is_cell_inside_ellipse,
    link_distance,
    link_weights_for_grid,
    load_geometry_config,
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


def test_load_geometry_config(tmp_path):
    path = tmp_path / "nodes.json"
    path.write_text(
        '{"area_width_m": 2.0, "area_height_m": 2.0, "grid_rows": 4, "grid_cols": 4, "nodes": {"1": [0.0, 0.0]}}',
        encoding="utf-8",
    )

    config = load_geometry_config(path)

    assert config["area_width_m"] == 2.0
    assert config["nodes"]["1"] == [0.0, 0.0]


def test_get_node_position():
    assert get_node_position(default_config(), "4") == (2.0, 2.0)


def test_grid_cell_centres_4x4():
    centres = grid_cell_centres(2.0, 2.0, 4, 4)

    assert len(centres) == 16
    assert centres[:4] == [(0.25, 0.25), (0.75, 0.25), (1.25, 0.25), (1.75, 0.25)]
    assert centres[-4:] == [(0.25, 1.75), (0.75, 1.75), (1.25, 1.75), (1.75, 1.75)]


def test_link_distance():
    assert link_distance((0.0, 0.0), (2.0, 0.0)) == 2.0
    assert math.isclose(link_distance((0.0, 0.0), (1.0, 1.0)), math.sqrt(2.0))


def test_is_cell_inside_ellipse():
    assert is_cell_inside_ellipse((1.0, 0.1), (0.0, 0.0), (2.0, 0.0), 0.3)
    assert not is_cell_inside_ellipse((1.0, 1.9), (0.0, 0.0), (2.0, 0.0), 0.3)


def test_link_weights_for_grid_shape():
    centres = grid_cell_centres(2.0, 2.0, 4, 4)
    weights = link_weights_for_grid((0.0, 0.0), (2.0, 0.0), centres, 0.3)

    assert len(weights) == 16
    assert any(weight > 0.0 for weight in weights)
    assert all(weight >= 0.0 for weight in weights)


def test_binary_weight_model_matches_default():
    centres = grid_cell_centres(2.0, 2.0, 4, 4)

    default_weights = link_weights_for_grid((0.0, 0.0), (2.0, 0.0), centres, 0.3)
    binary_weights = link_weights_for_grid(
        (0.0, 0.0),
        (2.0, 0.0),
        centres,
        0.3,
        weight_model=WEIGHT_MODEL_BINARY,
    )

    assert binary_weights == default_weights


def test_gradual_weight_model_produces_non_binary_weight():
    centres = [(0.25, 0.25), (1.0, 1.9)]

    weights = link_weights_for_grid(
        (0.0, 0.0),
        (2.0, 0.0),
        centres,
        0.3,
        weight_model=WEIGHT_MODEL_GRADUAL,
    )
    binary_inside_weight = 1.0 / math.sqrt(2.0)

    assert 0.0 < weights[0] < binary_inside_weight


def test_gradual_weight_model_returns_zero_outside_ellipse():
    weights = link_weights_for_grid(
        (0.0, 0.0),
        (2.0, 0.0),
        [(1.0, 1.9)],
        0.3,
        weight_model=WEIGHT_MODEL_GRADUAL,
    )

    assert weights == [0.0]


def test_invalid_weight_model_raises():
    with pytest.raises(ValueError, match="weight_model must be one of"):
        link_weights_for_grid((0.0, 0.0), (2.0, 0.0), [(1.0, 0.1)], 0.3, weight_model="bad")


def test_gradual_weight_model_requires_positive_ellipse_lambda():
    with pytest.raises(ValueError, match="ellipse_lambda must be greater than 0"):
        link_weights_for_grid(
            (0.0, 0.0),
            (2.0, 0.0),
            [(1.0, 0.1)],
            0.0,
            weight_model=WEIGHT_MODEL_GRADUAL,
        )


def test_build_weight_row_returns_16_weights():
    weights = build_weight_row(default_config(), "1", "3", ellipse_lambda=0.3)

    assert len(weights) == 16
    assert any(weight > 0.0 for weight in weights)


def test_zero_distance_link_raises():
    with pytest.raises(ValueError, match="Zero-distance links are not valid"):
        link_weights_for_grid((1.0, 1.0), (1.0, 1.0), [(1.0, 1.0)], 0.3)
