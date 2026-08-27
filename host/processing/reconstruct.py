"""RTI reconstruction helpers for preprocessed RSSI-change frames."""

from __future__ import annotations

from typing import Any

import numpy as np

from host.processing.geometry import (
    DEFAULT_GRID_COLS,
    DEFAULT_GRID_ROWS,
    WEIGHT_MODEL_BINARY,
    WEIGHT_MODEL_GRADUAL,
    build_weight_row,
    validate_weight_model,
)


def build_weight_matrix(
    config: dict[str, Any],
    active_links: list[str],
    ellipse_lambda: float = 0.3,
    weight_model: str = WEIGHT_MODEL_BINARY,
) -> list[list[float]]:
    """Build one RTI weight row per active directed link."""
    weight_model = validate_weight_model(weight_model)
    if weight_model == WEIGHT_MODEL_GRADUAL and ellipse_lambda <= 0.0:
        raise ValueError("ellipse_lambda must be greater than 0 for gradual weight model")
    matrix = []
    for link_key in active_links:
        tx, rx = _parse_directed_link(link_key)
        matrix.append(build_weight_row(config, tx, rx, ellipse_lambda=ellipse_lambda, weight_model=weight_model))
    return matrix


def reconstruct_heatmap(
    y: list[float],
    active_links: list[str],
    config: dict[str, Any],
    alpha: float = 0.1,
    ellipse_lambda: float = 0.3,
    link_weights: list[float] | None = None,
    weight_model: str = WEIGHT_MODEL_BINARY,
) -> dict[str, Any]:
    """Reconstruct a normalised 4 x 4 RTI heat-map frame."""
    weight_model = validate_weight_model(weight_model)
    if weight_model == WEIGHT_MODEL_GRADUAL and ellipse_lambda <= 0.0:
        raise ValueError("ellipse_lambda must be greater than 0 for gradual weight model")
    if len(y) != len(active_links):
        raise ValueError("len(y) must match len(active_links)")
    if link_weights is not None and len(link_weights) != len(active_links):
        raise ValueError("len(link_weights) must match len(active_links)")

    grid_rows = int(config.get("grid_rows", DEFAULT_GRID_ROWS))
    grid_cols = int(config.get("grid_cols", DEFAULT_GRID_COLS))

    if not y or not active_links:
        heatmap = _zero_heatmap(grid_rows, grid_cols)
        return {
            "heatmap": heatmap,
            "peak_cell": None,
            "active_links": active_links,
            "active_measurement_count": len(active_links),
        }

    weight_matrix = build_weight_matrix(
        config,
        active_links,
        ellipse_lambda=ellipse_lambda,
        weight_model=weight_model,
    )
    w = np.array(weight_matrix, dtype=float)
    y_vec = np.array(y, dtype=float)
    if link_weights is not None:
        weight_vec = np.array(_validate_link_weights(link_weights), dtype=float)
        row_scales = np.sqrt(weight_vec)
        w = w * row_scales[:, np.newaxis]
        y_vec = y_vec * row_scales

    cell_count = grid_rows * grid_cols
    lhs = w.T @ w + alpha * np.eye(cell_count)
    rhs = w.T @ y_vec
    x_hat = np.linalg.solve(lhs, rhs)

    clipped = np.clip(x_hat, 0.0, None)
    normalised = normalise_heatmap_values(clipped.tolist())
    heatmap = _reshape_heatmap(normalised, grid_rows, grid_cols)

    return {
        "heatmap": heatmap,
        "peak_cell": peak_cell_from_heatmap(heatmap),
        "active_links": active_links,
        "active_measurement_count": len(active_links),
    }


def normalise_heatmap_values(values: list[float]) -> list[float]:
    """Normalise flat heat-map values to the range 0..1."""
    if not values:
        return []

    max_value = max(values)
    if max_value <= 0.0:
        return [0.0 for _ in values]
    return [float(value) / max_value for value in values]


def peak_cell_from_heatmap(heatmap: list[list[float]]) -> list[int] | None:
    """Return the ``[row, col]`` of the highest heat-map value."""
    best_cell = None
    best_value = None

    for row_index, row in enumerate(heatmap):
        for col_index, value in enumerate(row):
            if best_value is None or value > best_value:
                best_value = value
                best_cell = [row_index, col_index]

    if best_value is None or best_value <= 0.0:
        return None
    return best_cell


def _parse_directed_link(link_key: str) -> tuple[str, str]:
    parts = link_key.split("->", maxsplit=1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid directed link key: {link_key}")
    return parts[0], parts[1]


def _reshape_heatmap(values: list[float], rows: int, cols: int) -> list[list[float]]:
    return [values[row * cols:(row + 1) * cols] for row in range(rows)]


def _zero_heatmap(rows: int, cols: int) -> list[list[float]]:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _validate_link_weights(link_weights: list[float]) -> list[float]:
    validated = []
    for weight in link_weights:
        value = float(weight)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("link_weights must contain finite non-negative values")
        validated.append(value)
    return validated
