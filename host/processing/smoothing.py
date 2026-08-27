"""Temporal smoothing helpers for reconstructed heat-map frames."""

from __future__ import annotations

import math
from typing import Any

from host.processing.reconstruct import peak_cell_from_heatmap


def validate_smoothing_alpha(smoothing_alpha: float) -> float:
    """Validate and return the temporal smoothing alpha."""
    value = float(smoothing_alpha)
    if not math.isfinite(value) or value < 0.0 or value >= 1.0:
        raise ValueError("smoothing_alpha must satisfy 0.0 <= smoothing_alpha < 1.0")
    return value


def smooth_heatmap_values(
    current_heatmap: list[list[float]],
    previous_heatmap: list[list[float]],
    smoothing_alpha: float,
) -> list[list[float]]:
    """Blend a current heat map with the previous smoothed heat map."""
    alpha = validate_smoothing_alpha(smoothing_alpha)
    return [
        [
            alpha * float(previous_value) + (1.0 - alpha) * float(current_value)
            for current_value, previous_value in zip(current_row, previous_row)
        ]
        for current_row, previous_row in zip(current_heatmap, previous_heatmap)
    ]


class TemporalHeatmapSmoother:
    """Stateful temporal smoother for ordered RTI heat-map frames."""

    def __init__(self, smoothing_alpha: float = 0.0) -> None:
        self.smoothing_alpha = validate_smoothing_alpha(smoothing_alpha)
        self.previous_smoothed_heatmap: list[list[float]] | None = None

    @property
    def smoothing_enabled(self) -> bool:
        return self.smoothing_alpha > 0.0

    def apply_to_frame(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Apply smoothing metadata and update VALID frame heat maps."""
        frame["smoothing_alpha"] = self.smoothing_alpha
        frame["smoothing_enabled"] = self.smoothing_enabled

        if frame.get("confidence") != "VALID":
            return frame

        current_heatmap = frame.get("heatmap")
        if not _is_rectangular_heatmap(current_heatmap):
            return frame

        if not self.smoothing_enabled or self.previous_smoothed_heatmap is None:
            smoothed_heatmap = [list(row) for row in current_heatmap]
        else:
            smoothed_heatmap = smooth_heatmap_values(
                current_heatmap,
                self.previous_smoothed_heatmap,
                self.smoothing_alpha,
            )

        self.previous_smoothed_heatmap = [list(row) for row in smoothed_heatmap]
        frame["heatmap"] = smoothed_heatmap
        frame["peak_cell"] = peak_cell_from_heatmap(smoothed_heatmap)
        return frame


def _is_rectangular_heatmap(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    first_row_length = None
    for row in value:
        if not isinstance(row, list) or not row:
            return False
        if first_row_length is None:
            first_row_length = len(row)
        elif len(row) != first_row_length:
            return False
    return True
