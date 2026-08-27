"""Geometry helpers for the 2 m x 2 m RTI prototype grid."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


DEFAULT_AREA_WIDTH_M = 2.0
DEFAULT_AREA_HEIGHT_M = 2.0
DEFAULT_GRID_ROWS = 4
DEFAULT_GRID_COLS = 4
WEIGHT_MODEL_BINARY = "binary"
WEIGHT_MODEL_GRADUAL = "gradual"
WEIGHT_MODELS = (WEIGHT_MODEL_BINARY, WEIGHT_MODEL_GRADUAL)

Point = tuple[float, float]


def load_geometry_config(path: str | Path) -> dict[str, Any]:
    """Load a node and grid geometry configuration from JSON."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_node_position(config: dict[str, Any], node_id: str) -> Point:
    """Return a node position as an ``(x, y)`` tuple."""
    try:
        x, y = config["nodes"][str(node_id)]
    except KeyError as exc:
        raise KeyError(f"Node {node_id} is not present in geometry config") from exc
    return float(x), float(y)


def grid_cell_centres(
    area_width_m: float,
    area_height_m: float,
    grid_rows: int,
    grid_cols: int,
) -> list[Point]:
    """Return grid cell centre coordinates in row-major order."""
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError("grid_rows and grid_cols must be greater than 0")

    cell_width = area_width_m / grid_cols
    cell_height = area_height_m / grid_rows
    centres = []

    for row in range(grid_rows):
        y = (row + 0.5) * cell_height
        for col in range(grid_cols):
            x = (col + 0.5) * cell_width
            centres.append((x, y))

    return centres


def link_distance(tx_pos: Point, rx_pos: Point) -> float:
    """Return Euclidean distance between transmitter and receiver positions."""
    return math.dist(tx_pos, rx_pos)


def is_cell_inside_ellipse(
    cell_pos: Point,
    tx_pos: Point,
    rx_pos: Point,
    ellipse_lambda: float,
) -> bool:
    """Return whether a cell centre lies inside the link influence ellipse."""
    distance = link_distance(tx_pos, rx_pos)
    if distance == 0.0:
        raise ValueError("Zero-distance links are not valid")

    total_distance = link_distance(cell_pos, tx_pos) + link_distance(cell_pos, rx_pos)
    return total_distance < distance + ellipse_lambda


def validate_weight_model(weight_model: str) -> str:
    """Validate and return the geometry cell weight model name."""
    if weight_model not in WEIGHT_MODELS:
        raise ValueError(f"weight_model must be one of: {', '.join(WEIGHT_MODELS)}")
    return weight_model


def link_weights_for_grid(
    tx_pos: Point,
    rx_pos: Point,
    cell_centres: list[Point],
    ellipse_lambda: float,
    weight_model: str = WEIGHT_MODEL_BINARY,
) -> list[float]:
    """Return one weight per grid cell for a transmitter-receiver link."""
    weight_model = validate_weight_model(weight_model)
    distance = link_distance(tx_pos, rx_pos)
    if distance == 0.0:
        raise ValueError("Zero-distance links are not valid")
    if weight_model == WEIGHT_MODEL_GRADUAL and ellipse_lambda <= 0.0:
        raise ValueError("ellipse_lambda must be greater than 0 for gradual weight model")

    weight = 1.0 / math.sqrt(distance)
    if weight_model == WEIGHT_MODEL_BINARY:
        return [
            weight if is_cell_inside_ellipse(cell_pos, tx_pos, rx_pos, ellipse_lambda) else 0.0
            for cell_pos in cell_centres
        ]

    return [
        _gradual_ellipse_weight(cell_pos, tx_pos, rx_pos, distance, ellipse_lambda, weight)
        for cell_pos in cell_centres
    ]


def build_weight_row(
    config: dict[str, Any],
    tx: str,
    rx: str,
    ellipse_lambda: float = 0.3,
    weight_model: str = WEIGHT_MODEL_BINARY,
) -> list[float]:
    """Build a 16-cell default RTI weight row for one directed link."""
    cell_centres = grid_cell_centres(
        float(config.get("area_width_m", DEFAULT_AREA_WIDTH_M)),
        float(config.get("area_height_m", DEFAULT_AREA_HEIGHT_M)),
        int(config.get("grid_rows", DEFAULT_GRID_ROWS)),
        int(config.get("grid_cols", DEFAULT_GRID_COLS)),
    )
    tx_pos = get_node_position(config, tx)
    rx_pos = get_node_position(config, rx)
    return link_weights_for_grid(tx_pos, rx_pos, cell_centres, ellipse_lambda, weight_model=weight_model)


def _gradual_ellipse_weight(
    cell_pos: Point,
    tx_pos: Point,
    rx_pos: Point,
    tx_rx_distance: float,
    ellipse_lambda: float,
    max_weight: float,
) -> float:
    excess = link_distance(cell_pos, tx_pos) + link_distance(cell_pos, rx_pos) - tx_rx_distance
    excess = max(0.0, excess)
    if excess > ellipse_lambda:
        return 0.0
    return (1.0 - excess / ellipse_lambda) * max_weight
