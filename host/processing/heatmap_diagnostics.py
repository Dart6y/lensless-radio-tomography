"""RTI heat-map quality, centroid, and experimental blob diagnostics."""

from __future__ import annotations

import math
from collections import deque
from typing import Any


RTI_CENTROID_REASON_DISPLAYED = "DISPLAYED"
RTI_CENTROID_REASON_LOW_CONFIDENCE = "LOW_CONFIDENCE"
RTI_CENTROID_REASON_ROOM_NOT_OCCUPIED = "ROOM_NOT_OCCUPIED"
RTI_CENTROID_REASON_INVALID_HEATMAP = "INVALID_HEATMAP"
RTI_CENTROID_REASON_WEAK_PEAK = "WEAK_PEAK"
RTI_CENTROID_REASON_FLAT_HEATMAP = "FLAT_HEATMAP"

RTI_HEATMAP_QUALITY_INVALID = "INVALID"
RTI_HEATMAP_QUALITY_WEAK = "WEAK"
RTI_HEATMAP_QUALITY_FLAT = "FLAT"
RTI_HEATMAP_QUALITY_USABLE = "USABLE"
RTI_HEATMAP_QUALITY_GOOD = "GOOD"


def validate_rti_dot_threshold(value: float) -> float:
    """Validate the relative heat-map threshold used for the centroid."""
    threshold = float(value)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("rti_dot_threshold must be between 0.0 and 1.0")
    return threshold


def validate_rti_dot_min_peak(value: float) -> float:
    """Validate the minimum normalised RTI peak required for a centroid."""
    minimum = float(value)
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError("rti_dot_min_peak must be greater than or equal to 0.0")
    return minimum


def validate_blob_threshold(value: float) -> float:
    """Validate the relative threshold used by experimental blob detection."""
    threshold = float(value)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("blob_threshold must be between 0.0 and 1.0")
    return threshold


def validate_blob_min_separation(value: float) -> float:
    """Validate the minimum Manhattan separation between reported blob centres."""
    separation = float(value)
    if not math.isfinite(separation) or separation < 0.0:
        raise ValueError("blob_min_separation must be greater than or equal to 0.0")
    return separation


def validate_blob_min_confidence(value: float) -> float:
    """Validate the minimum component peak used by experimental blob detection."""
    confidence = float(value)
    if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
        raise ValueError("blob_min_confidence must be between 0.0 and 1.0")
    return confidence


def heatmap_quality_metrics(heatmap: Any) -> dict[str, Any]:
    """Return compact quality diagnostics for a normalised 4 x 4 RTI heat map."""
    values = _flatten_4x4_heatmap(heatmap)
    if values is None:
        return {
            "rti_peak_value": 0.0,
            "rti_second_peak_value": 0.0,
            "rti_peak_gap": 0.0,
            "rti_heatmap_entropy": 0.0,
            "rti_heatmap_spread": 0.0,
            "rti_heatmap_quality": RTI_HEATMAP_QUALITY_INVALID,
        }

    sorted_values = sorted(values, reverse=True)
    peak = sorted_values[0]
    second_peak = sorted_values[1] if len(sorted_values) > 1 else 0.0
    peak_gap = peak - second_peak
    total = sum(values)
    if total <= 0.0:
        entropy = 0.0
        spread = 0.0
    else:
        probabilities = [value / total for value in values if value > 0.0]
        entropy = -sum(probability * math.log(probability) for probability in probabilities)
        entropy /= math.log(len(values))
        centroid_row, centroid_col = _weighted_centroid(values)
        spread = math.sqrt(
            sum(
                value * ((row - centroid_row) ** 2 + (col - centroid_col) ** 2)
                for (row, col), value in zip(_grid_cells(), values)
            )
            / total
        )

    if peak <= 0.0:
        quality = RTI_HEATMAP_QUALITY_WEAK
    elif peak_gap < 0.05 or entropy >= 0.95:
        quality = RTI_HEATMAP_QUALITY_FLAT
    elif peak_gap < 0.15 or entropy >= 0.85:
        quality = RTI_HEATMAP_QUALITY_USABLE
    else:
        quality = RTI_HEATMAP_QUALITY_GOOD

    return {
        "rti_peak_value": float(peak),
        "rti_second_peak_value": float(second_peak),
        "rti_peak_gap": float(peak_gap),
        "rti_heatmap_entropy": float(entropy),
        "rti_heatmap_spread": float(spread),
        "rti_heatmap_quality": quality,
    }


def apply_heatmap_diagnostics(
    frame: dict[str, Any],
    centroid_threshold: float = 0.60,
    centroid_min_peak: float = 0.20,
) -> dict[str, Any]:
    """Add RTI quality and weighted-centroid fields to a frame in-place."""
    frame.update(heatmap_quality_metrics(frame.get("heatmap")))
    return apply_rti_centroid(
        frame,
        centroid_threshold=centroid_threshold,
        centroid_min_peak=centroid_min_peak,
    )


def apply_rti_centroid(
    frame: dict[str, Any],
    centroid_threshold: float = 0.60,
    centroid_min_peak: float = 0.20,
) -> dict[str, Any]:
    """Add a reliable weighted centroid derived from strong heat-map cells."""
    threshold = validate_rti_dot_threshold(centroid_threshold)
    minimum_peak = validate_rti_dot_min_peak(centroid_min_peak)
    frame["rti_centroid_threshold"] = threshold
    frame["rti_centroid_min_peak"] = minimum_peak
    frame["rti_centroid_row"] = None
    frame["rti_centroid_col"] = None
    frame["rti_centroid_x"] = None
    frame["rti_centroid_y"] = None
    frame["rti_centroid_valid"] = False

    values = _flatten_4x4_heatmap(frame.get("heatmap"))
    if frame.get("confidence") != "VALID":
        frame["rti_centroid_reason"] = RTI_CENTROID_REASON_LOW_CONFIDENCE
        return frame
    display_status = frame.get("final_room_status", frame.get("room_status"))
    if display_status != "OCCUPIED":
        frame["rti_centroid_reason"] = RTI_CENTROID_REASON_ROOM_NOT_OCCUPIED
        return frame
    if values is None:
        frame["rti_centroid_reason"] = RTI_CENTROID_REASON_INVALID_HEATMAP
        return frame

    peak = max(values)
    if peak < minimum_peak:
        frame["rti_centroid_reason"] = RTI_CENTROID_REASON_WEAK_PEAK
        return frame
    if frame.get("rti_heatmap_quality") == RTI_HEATMAP_QUALITY_FLAT:
        frame["rti_centroid_reason"] = RTI_CENTROID_REASON_FLAT_HEATMAP
        return frame

    selected = [
        ((row, col), value)
        for (row, col), value in zip(_grid_cells(), values)
        if value >= peak * threshold and value > 0.0
    ]
    if not selected:
        frame["rti_centroid_reason"] = RTI_CENTROID_REASON_WEAK_PEAK
        return frame

    total = sum(value for _cell, value in selected)
    row = sum(cell[0] * value for cell, value in selected) / total
    col = sum(cell[1] * value for cell, value in selected) / total
    frame["rti_centroid_row"] = float(row)
    frame["rti_centroid_col"] = float(col)
    frame["rti_centroid_x"] = float(col)
    frame["rti_centroid_y"] = float(row)
    frame["rti_centroid_valid"] = True
    frame["rti_centroid_reason"] = RTI_CENTROID_REASON_DISPLAYED
    return frame


def apply_blob_diagnostics(
    frame: dict[str, Any],
    enabled: bool = False,
    blob_threshold: float = 0.60,
    blob_min_separation: float = 1.0,
    blob_min_confidence: float = 0.40,
) -> dict[str, Any]:
    """Add opt-in experimental bright-region diagnostics to a frame."""
    threshold = validate_blob_threshold(blob_threshold)
    separation = validate_blob_min_separation(blob_min_separation)
    minimum_confidence = validate_blob_min_confidence(blob_min_confidence)
    frame["people_count_experimental"] = bool(enabled)
    frame["rti_blob_count"] = 0
    frame["rti_blob_centres"] = []
    frame["rti_blob_peak_values"] = []
    frame["possible_people_count"] = 0
    frame["people_count_confidence"] = "NOT_ENABLED" if not enabled else "LOW"
    if not enabled:
        return frame

    values = _flatten_4x4_heatmap(frame.get("heatmap"))
    if (
        values is None
        or frame.get("confidence") != "VALID"
        or frame.get("final_room_status", frame.get("room_status")) != "OCCUPIED"
    ):
        return frame

    peak = max(values)
    if peak <= 0.0:
        return frame
    active_cells = {
        cell
        for cell, value in zip(_grid_cells(), values)
        if value >= peak * threshold and value >= minimum_confidence
    }
    components = _connected_components(active_cells)
    blobs = []
    for component in components:
        component_values = [(cell, values[cell[0] * 4 + cell[1]]) for cell in component]
        total = sum(value for _cell, value in component_values)
        centre = [
            round(sum(cell[0] * value for cell, value in component_values) / total, 6),
            round(sum(cell[1] * value for cell, value in component_values) / total, 6),
        ]
        blobs.append({"centre": centre, "peak": max(value for _cell, value in component_values)})
    blobs.sort(key=lambda blob: blob["peak"], reverse=True)
    separated = []
    for blob in blobs:
        if all(_manhattan_points(blob["centre"], kept["centre"]) >= separation for kept in separated):
            separated.append(blob)

    frame["rti_blob_count"] = len(separated)
    frame["rti_blob_centres"] = [blob["centre"] for blob in separated]
    frame["rti_blob_peak_values"] = [float(blob["peak"]) for blob in separated]
    frame["possible_people_count"] = len(separated)
    frame["people_count_confidence"] = (
        "MEDIUM"
        if separated and frame.get("rti_heatmap_quality") in {RTI_HEATMAP_QUALITY_GOOD, RTI_HEATMAP_QUALITY_USABLE}
        else "LOW"
    )
    return frame


def _flatten_4x4_heatmap(heatmap: Any) -> list[float] | None:
    if not isinstance(heatmap, list) or len(heatmap) != 4:
        return None
    values = []
    for row in heatmap:
        if not isinstance(row, list) or len(row) != 4:
            return None
        for value in row:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number) or number < 0.0:
                return None
            values.append(number)
    return values


def _grid_cells() -> list[tuple[int, int]]:
    return [(row, col) for row in range(4) for col in range(4)]


def _weighted_centroid(values: list[float]) -> tuple[float, float]:
    total = sum(values)
    if total <= 0.0:
        return 0.0, 0.0
    row = sum(cell[0] * value for cell, value in zip(_grid_cells(), values)) / total
    col = sum(cell[1] * value for cell, value in zip(_grid_cells(), values)) / total
    return row, col


def _connected_components(cells: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    remaining = set(cells)
    components = []
    while remaining:
        start = remaining.pop()
        queue = deque([start])
        component = [start]
        while queue:
            row, col = queue.popleft()
            for neighbour in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    queue.append(neighbour)
                    component.append(neighbour)
        components.append(component)
    return components


def _manhattan_points(first: list[float], second: list[float]) -> float:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])
