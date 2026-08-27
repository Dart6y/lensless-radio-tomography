"""Simple room presence detection from directed RTI measurement strength."""

from __future__ import annotations

import math
from typing import Any


ROOM_STATUS_EMPTY = "EMPTY"
ROOM_STATUS_OCCUPIED = "OCCUPIED"
ROOM_STATUS_LOW_CONFIDENCE = "LOW_CONFIDENCE"
DISPLAY_STATUS_SOURCE_RTI = "rti"
DISPLAY_STATUS_SOURCE_ML = "ml"
DISPLAY_STATUS_SOURCE_COMBINED = "combined"
VALID_DISPLAY_STATUS_SOURCES = (
    DISPLAY_STATUS_SOURCE_RTI,
    DISPLAY_STATUS_SOURCE_ML,
    DISPLAY_STATUS_SOURCE_COMBINED,
)
DEFAULT_PRESENCE_THRESHOLD = 1.5
DEFAULT_PRESENCE_TOP_K = 5


def validate_presence_threshold(presence_threshold: float) -> float:
    """Validate and return the presence threshold."""
    value = float(presence_threshold)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("presence_threshold must be a finite value greater than or equal to 0")
    return value


def validate_presence_top_k(presence_top_k: int) -> int:
    """Validate and return the number of strongest links used for presence scoring."""
    value = int(presence_top_k)
    if value <= 0:
        raise ValueError("presence_top_k must be greater than 0")
    return value


def validate_display_status_source(display_status_source: str) -> str:
    """Validate the source used for final demo/display room status."""
    value = str(display_status_source).strip().lower()
    if value not in VALID_DISPLAY_STATUS_SOURCES:
        raise ValueError(
            "display_status_source must be one of: "
            + ", ".join(VALID_DISPLAY_STATUS_SOURCES)
        )
    return value


def presence_score_from_y(y: list[float], presence_top_k: int = DEFAULT_PRESENCE_TOP_K) -> float:
    """Return the mean of the top-k directed RSSI-change magnitudes."""
    top_k = validate_presence_top_k(presence_top_k)
    values = sorted((float(value) for value in y), reverse=True)
    if not values:
        return 0.0
    selected = values[:top_k]
    return sum(selected) / len(selected)


def classify_room_presence(
    frame: dict[str, Any],
    presence_threshold: float = DEFAULT_PRESENCE_THRESHOLD,
    presence_top_k: int = DEFAULT_PRESENCE_TOP_K,
) -> dict[str, Any]:
    """Add presence score and room status metadata to a frame."""
    threshold = validate_presence_threshold(presence_threshold)
    top_k = validate_presence_top_k(presence_top_k)
    score = presence_score_from_y([float(value) for value in frame.get("y", [])], top_k)

    if frame.get("confidence") != "VALID":
        room_status = ROOM_STATUS_LOW_CONFIDENCE
    elif score >= threshold:
        room_status = ROOM_STATUS_OCCUPIED
    else:
        room_status = ROOM_STATUS_EMPTY

    frame["presence_score"] = score
    frame["presence_threshold"] = threshold
    frame["presence_top_k"] = top_k
    frame["room_status"] = room_status
    return frame


def final_room_status_from_frame(
    frame: dict[str, Any],
    display_status_source: str = DISPLAY_STATUS_SOURCE_RTI,
) -> str:
    """Return the final display/demo status while preserving raw RTI and ML statuses."""
    source = validate_display_status_source(display_status_source)
    rti_status = frame.get("room_status")
    ml_enabled = bool(frame.get("ml_enabled"))
    ml_status = frame.get("ml_presence_after_threshold") or frame.get("ml_presence")

    if source == DISPLAY_STATUS_SOURCE_RTI:
        final_status = rti_status
    elif source == DISPLAY_STATUS_SOURCE_ML:
        final_status = ml_status if ml_enabled and ml_status else rti_status
    elif rti_status == ROOM_STATUS_LOW_CONFIDENCE:
        final_status = ROOM_STATUS_LOW_CONFIDENCE
    elif ml_enabled and ml_status == ROOM_STATUS_EMPTY:
        final_status = ROOM_STATUS_EMPTY
    elif ml_enabled and ml_status == ROOM_STATUS_OCCUPIED:
        final_status = ROOM_STATUS_OCCUPIED
    else:
        final_status = rti_status

    return str(final_status or "UNKNOWN")


def apply_final_room_status(
    frame: dict[str, Any],
    display_status_source: str = DISPLAY_STATUS_SOURCE_RTI,
) -> dict[str, Any]:
    """Add final display status metadata to a frame in-place."""
    source = validate_display_status_source(display_status_source)
    frame["display_status_source"] = source
    frame["final_room_status"] = final_room_status_from_frame(frame, source)
    return frame
