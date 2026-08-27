"""Display-only stabilisation for optional ML occupied-cell predictions."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from host.ml.cell_mapping import cell_to_row_col, manhattan_cell_distance, row_col_to_cell


DISPLAY_REASON_DISPLAYED = "DISPLAYED"
DISPLAY_REASON_ML_EMPTY = "ML_EMPTY"
DISPLAY_REASON_CELL_HIDDEN = "CELL_HIDDEN"
DISPLAY_REASON_LOW_LOCATION_PROBA = "LOW_LOCATION_PROBA"
DISPLAY_REASON_RTI_INCONSISTENT = "RTI_INCONSISTENT"
DISPLAY_REASON_NO_CELL = "NO_CELL"
HYBRID_REASON_DISABLED = "HYBRID_DISABLED"
HYBRID_REASON_ML_EMPTY = "ML_EMPTY"
HYBRID_REASON_NO_RTI_REFERENCE = "NO_RTI_REFERENCE"
HYBRID_REASON_LOW_LOCATION_PROBA = "LOW_LOCATION_PROBA"
HYBRID_REASON_LOW_PROBABILITY_GAP = "LOW_PROBABILITY_GAP"
HYBRID_REASON_RTI_DISAGREEMENT = "RTI_DISAGREEMENT"
HYBRID_REASON_WEAK_HEATMAP = "WEAK_HEATMAP"
HYBRID_REASON_ACCEPTED = "ACCEPTED"
HYBRID_POSITION_SOURCE_DISABLED = "DISABLED"
HYBRID_POSITION_SOURCE_ML_RTI_BLEND = "ML_RTI_BLEND"
HYBRID_POSITION_SOURCE_ML_ONLY = "ML_ONLY"
HYBRID_POSITION_SOURCE_RTI_ONLY = "RTI_ONLY"
HYBRID_POSITION_REASON_DISABLED = "HYBRID_POSITION_DISABLED"
HYBRID_POSITION_REASON_ROOM_NOT_OCCUPIED = "ROOM_NOT_OCCUPIED"
HYBRID_POSITION_REASON_BLEND = "STRONG_ML_RTI_CLOSE"
HYBRID_POSITION_REASON_ML_ONLY = "STRONG_ML_RTI_WEAK_OR_FAR"
HYBRID_POSITION_REASON_RTI_ONLY = "WEAK_ML_STRONG_RTI"
HYBRID_POSITION_REASON_INCONSISTENT = "WEAK_OR_INCONSISTENT"
PRESENCE_STABILISATION_DISABLED = "DISABLED"
PRESENCE_STABILISATION_ENTER_OCCUPIED = "ENTER_OCCUPIED"
PRESENCE_STABILISATION_STAY_OCCUPIED = "STAY_OCCUPIED"
PRESENCE_STABILISATION_EXIT_EMPTY = "EXIT_EMPTY"
PRESENCE_STABILISATION_STAY_EMPTY = "STAY_EMPTY"
PRESENCE_STABILISATION_HOLD_OCCUPIED = "HOLD_OCCUPIED"
PRESENCE_STABILISATION_LOW_CONFIDENCE_HOLD = "LOW_CONFIDENCE_HOLD"
DISPLAY_HEATMAP_RAW = "raw"
DISPLAY_HEATMAP_ML_BLOB = "ml_blob"
DISPLAY_HEATMAP_HYBRID_BLOB = "hybrid_blob"
DISPLAY_HEATMAP_MODES = {
    DISPLAY_HEATMAP_RAW,
    DISPLAY_HEATMAP_ML_BLOB,
    DISPLAY_HEATMAP_HYBRID_BLOB,
}
DISPLAY_BLOB_SOURCE_NONE = "NONE"
DISPLAY_BLOB_SOURCE_ML_CELL = "ML_CELL"
DISPLAY_BLOB_SOURCE_HYBRID_POSITION = "HYBRID_POSITION"
DISPLAY_BLOB_REASON_RAW_MODE = "RAW_MODE"
DISPLAY_BLOB_REASON_ROOM_EMPTY = "ROOM_EMPTY"
DISPLAY_BLOB_REASON_ML_CELL = "ML_CELL"
DISPLAY_BLOB_REASON_HYBRID_POSITION = "HYBRID_POSITION"
DISPLAY_BLOB_REASON_LOW_LOCATION_PROBA = "LOW_LOCATION_PROBA"
DISPLAY_BLOB_REASON_NO_VALID_POSITION = "NO_VALID_POSITION"
DISPLAY_BLOB_REASON_FALLBACK_RAW_HEATMAP = "FALLBACK_RAW_HEATMAP"
ZERO_DISPLAY_HEATMAP_4X4 = [
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
]


class MLCellStabilizer:
    """Smooth ML cell predictions and gate the display marker without changing presence."""

    def __init__(
        self,
        smoothing_window: int = 1,
        min_location_proba: float = 0.0,
        require_rti_consistency: bool = False,
        rti_max_manhattan_distance: int = 1,
    ) -> None:
        self.smoothing_window = validate_ml_cell_smoothing_window(smoothing_window)
        self.min_location_proba = validate_ml_min_location_proba(min_location_proba)
        self.require_rti_consistency = bool(require_rti_consistency)
        self.rti_max_manhattan_distance = validate_ml_rti_max_manhattan_distance(rti_max_manhattan_distance)
        self._occupied_predictions: deque[tuple[int, float]] = deque(maxlen=self.smoothing_window)

    def apply_to_frame(self, frame: dict[str, Any], show_cell: bool = True) -> dict[str, Any]:
        """Add stabilisation metadata and update the display-facing predicted cell fields."""
        raw_cell = _optional_int(frame.get("ml_cell_raw", frame.get("ml_predicted_cell")))
        location_proba = _optional_probability(frame.get("ml_location_proba", frame.get("ml_cell_proba")))
        occupied = frame.get("ml_presence_after_threshold", frame.get("ml_presence")) == "OCCUPIED"

        if occupied and raw_cell is not None:
            self._occupied_predictions.append((raw_cell, 0.0 if location_proba is None else location_proba))
        elif not occupied:
            self._occupied_predictions.clear()

        smoothed_cell = self._weighted_vote_cell()
        location_passed_threshold = location_proba is not None and location_proba >= self.min_location_proba
        rti_consistent = self._is_rti_consistent(smoothed_cell, frame.get("peak_cell"))

        frame["ml_cell_raw"] = raw_cell
        frame["ml_cell_smoothed"] = smoothed_cell
        frame["ml_cell_smoothing_window"] = self.smoothing_window
        frame["ml_min_location_proba"] = self.min_location_proba
        frame["ml_location_passed_threshold"] = location_passed_threshold
        frame["ml_require_rti_consistency"] = self.require_rti_consistency
        frame["ml_rti_max_manhattan_distance"] = self.rti_max_manhattan_distance
        frame["ml_rti_consistent"] = rti_consistent
        frame["ml_cell_displayed"] = False
        frame["ml_predicted_cell"] = None
        frame["ml_predicted_row"] = None
        frame["ml_predicted_col"] = None

        if not occupied:
            frame["ml_cell_display_reason"] = DISPLAY_REASON_ML_EMPTY
            return frame
        if not show_cell:
            frame["ml_cell_display_reason"] = DISPLAY_REASON_CELL_HIDDEN
            return frame
        if raw_cell is None or smoothed_cell is None:
            frame["ml_cell_display_reason"] = DISPLAY_REASON_NO_CELL
            return frame
        if not location_passed_threshold:
            frame["ml_cell_display_reason"] = DISPLAY_REASON_LOW_LOCATION_PROBA
            return frame
        if self.require_rti_consistency and not rti_consistent:
            frame["ml_cell_display_reason"] = DISPLAY_REASON_RTI_INCONSISTENT
            return frame

        row, col = cell_to_row_col(smoothed_cell)
        frame["ml_predicted_cell"] = smoothed_cell
        frame["ml_predicted_row"] = row
        frame["ml_predicted_col"] = col
        frame["ml_cell_displayed"] = True
        frame["ml_cell_display_reason"] = DISPLAY_REASON_DISPLAYED
        return frame

    def _weighted_vote_cell(self) -> int | None:
        if not self._occupied_predictions:
            return None
        weights: dict[int, float] = {}
        for cell, probability in self._occupied_predictions:
            weights[cell] = weights.get(cell, 0.0) + probability
        return min(weights, key=lambda cell: (-weights[cell], cell))

    def _is_rti_consistent(self, cell: int | None, peak_cell: Any) -> bool | None:
        if cell is None:
            return None
        try:
            peak_row, peak_col = peak_cell
            peak_physical_cell = row_col_to_cell(peak_row, peak_col)
        except (TypeError, ValueError):
            return None
        return manhattan_cell_distance(cell, peak_physical_cell) <= self.rti_max_manhattan_distance


class PresenceStabilizer:
    """Temporal hysteresis for display-facing EMPTY/OCCUPIED status."""

    def __init__(
        self,
        enabled: bool = False,
        stability_window: int = 5,
        occupied_votes: int = 3,
        empty_votes: int = 5,
        enter_threshold: float = 0.75,
        exit_threshold: float = 0.45,
        hold_occupied_seconds: float = 3.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.stability_window = validate_presence_stability_window(stability_window)
        self.occupied_votes = validate_presence_votes(occupied_votes, "presence_occupied_votes")
        self.empty_votes = validate_presence_votes(empty_votes, "presence_empty_votes")
        if self.occupied_votes > self.stability_window:
            raise ValueError("presence_occupied_votes must be <= presence_stability_window")
        if self.empty_votes > self.stability_window:
            raise ValueError("presence_empty_votes must be <= presence_stability_window")
        self.enter_threshold = validate_presence_probability_threshold(enter_threshold, "presence_enter_threshold")
        self.exit_threshold = validate_presence_probability_threshold(exit_threshold, "presence_exit_threshold")
        self.hold_occupied_seconds = validate_hold_occupied_seconds(hold_occupied_seconds)
        self._history: deque[dict[str, Any]] = deque(maxlen=self.stability_window)
        self._stable_status = "EMPTY"
        self._last_occupied_ts: float | None = None

    def apply_to_frame(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Apply temporal hysteresis to final_room_status while preserving raw fields."""
        raw_status = str(frame.get("ml_presence_after_threshold") or frame.get("ml_presence") or frame.get("final_room_status"))
        raw_proba = _optional_probability(frame.get("ml_presence_proba"))
        frame["raw_ml_room_status"] = raw_status
        frame["raw_ml_presence_proba"] = raw_proba
        frame["presence_stabilised"] = bool(self.enabled)
        frame["presence_history_size"] = len(self._history)
        frame["presence_history_occupied_count"] = sum(1 for item in self._history if item["occupied"])
        frame["presence_hold_active"] = False
        frame["stable_presence_score"] = raw_proba
        if not self.enabled:
            frame["stable_room_status"] = frame.get("final_room_status", frame.get("room_status"))
            frame["presence_stabilisation_reason"] = PRESENCE_STABILISATION_DISABLED
            return frame

        now_ts = _frame_time_seconds(frame)
        frame_status = str(frame.get("final_room_status", frame.get("room_status")))
        is_low_confidence = frame_status == "LOW_CONFIDENCE" or frame.get("confidence") == "LOW_CONFIDENCE"
        occupied_now = raw_status == "OCCUPIED" and raw_proba is not None and raw_proba >= self.enter_threshold
        empty_now = raw_status == "EMPTY" and (raw_proba is None or raw_proba <= self.exit_threshold)

        if not is_low_confidence:
            self._history.append({"occupied": occupied_now, "empty": empty_now, "proba": raw_proba})
            if occupied_now:
                self._last_occupied_ts = now_ts

        occupied_count = sum(1 for item in self._history if item["occupied"])
        empty_count = sum(1 for item in self._history if item["empty"])
        low_probability_count = sum(
            1
            for item in self._history
            if item["proba"] is not None and float(item["proba"]) <= self.exit_threshold
        )
        hold_active = self._hold_active(now_ts)

        reason = PRESENCE_STABILISATION_STAY_EMPTY
        if self._stable_status != "OCCUPIED":
            if occupied_count >= self.occupied_votes:
                self._stable_status = "OCCUPIED"
                reason = PRESENCE_STABILISATION_ENTER_OCCUPIED
            else:
                self._stable_status = "EMPTY"
        else:
            if is_low_confidence:
                reason = PRESENCE_STABILISATION_LOW_CONFIDENCE_HOLD
            elif occupied_now:
                reason = PRESENCE_STABILISATION_STAY_OCCUPIED
            elif hold_active:
                reason = PRESENCE_STABILISATION_HOLD_OCCUPIED
            elif empty_count >= self.empty_votes or low_probability_count >= self.empty_votes:
                self._stable_status = "EMPTY"
                reason = PRESENCE_STABILISATION_EXIT_EMPTY
            else:
                reason = PRESENCE_STABILISATION_STAY_OCCUPIED

        frame["stable_room_status"] = self._stable_status
        frame["final_room_status"] = self._stable_status
        frame["stable_presence_score"] = _mean_probability(self._history)
        frame["presence_stabilisation_reason"] = reason
        frame["presence_history_size"] = len(self._history)
        frame["presence_history_occupied_count"] = occupied_count
        frame["presence_hold_active"] = self._stable_status == "OCCUPIED" and hold_active
        if self._stable_status != "OCCUPIED":
            _hide_ml_cell_for_stable_empty(frame)
        return frame

    def _hold_active(self, now_ts: float) -> bool:
        if self._last_occupied_ts is None:
            return False
        return now_ts - self._last_occupied_ts <= self.hold_occupied_seconds


def validate_ml_cell_smoothing_window(value: int) -> int:
    """Validate the number of occupied frames included in the ML cell vote."""
    window = int(value)
    if window <= 0:
        raise ValueError("ml_cell_smoothing_window must be greater than 0")
    return window


def validate_ml_min_location_proba(value: float) -> float:
    """Validate the minimum location probability required to show a cell."""
    probability = float(value)
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise ValueError("ml_min_location_proba must be between 0.0 and 1.0")
    return probability


def validate_ml_rti_max_manhattan_distance(value: int) -> int:
    """Validate the optional RTI-to-ML cell consistency distance."""
    distance = int(value)
    if distance < 0:
        raise ValueError("ml_rti_max_manhattan_distance must be greater than or equal to 0")
    return distance


def validate_hybrid_min_location_proba(value: float) -> float:
    """Validate the minimum top-cell probability used by the hybrid display gate."""
    probability = float(value)
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise ValueError("hybrid_min_location_proba must be between 0.0 and 1.0")
    return probability


def validate_hybrid_min_proba_gap(value: float) -> float:
    """Validate the minimum top1-to-top2 probability gap used by the hybrid gate."""
    gap = float(value)
    if not math.isfinite(gap) or gap < 0.0 or gap > 1.0:
        raise ValueError("hybrid_min_proba_gap must be between 0.0 and 1.0")
    return gap


def validate_hybrid_max_ml_rti_distance(value: float) -> float:
    """Validate the maximum ML-to-RTI Manhattan distance used by the hybrid gate."""
    distance = float(value)
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("hybrid_max_ml_rti_distance must be greater than or equal to 0.0")
    return distance


def validate_hybrid_position_weight(value: float, name: str = "hybrid position weight") -> float:
    """Validate a non-negative fusion weight."""
    weight = float(value)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"{name} must be greater than or equal to 0.0")
    return weight


def validate_hybrid_blob_sigma(value: float) -> float:
    """Validate the visual-only hybrid blob width."""
    sigma = float(value)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("hybrid_blob_sigma must be greater than 0.0")
    return sigma


def validate_display_heatmap_mode(value: str) -> str:
    """Validate the display-only heatmap mode."""
    mode = str(value).lower()
    if mode not in DISPLAY_HEATMAP_MODES:
        raise ValueError(f"display_heatmap_mode must be one of: {', '.join(sorted(DISPLAY_HEATMAP_MODES))}")
    return mode


def validate_blob_sigma(value: float) -> float:
    """Validate the visual-only single-person blob width."""
    sigma = float(value)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("blob_sigma must be greater than 0.0")
    return sigma


def validate_blob_peak_value(value: float) -> float:
    """Validate the display blob peak intensity."""
    peak = float(value)
    if not math.isfinite(peak) or peak <= 0.0:
        raise ValueError("blob_peak_value must be greater than 0.0")
    return peak


def validate_blob_min_location_proba(value: float) -> float:
    """Validate the location probability gate for display blob mode."""
    probability = float(value)
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise ValueError("blob_min_location_proba must be between 0.0 and 1.0")
    return probability


def validate_presence_stability_window(value: int) -> int:
    window = int(value)
    if window <= 0:
        raise ValueError("presence_stability_window must be greater than 0")
    return window


def validate_presence_votes(value: int, name: str) -> int:
    votes = int(value)
    if votes <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return votes


def validate_presence_probability_threshold(value: float, name: str) -> float:
    probability = float(value)
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")
    return probability


def validate_hold_occupied_seconds(value: float) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError("hold_occupied_seconds must be greater than or equal to 0.0")
    return seconds


def apply_hybrid_position(
    frame: dict[str, Any],
    enabled: bool = False,
    ml_weight: float = 0.65,
    rti_weight: float = 0.35,
    min_ml_proba: float = 0.60,
    min_proba_gap: float = 0.10,
    max_ml_rti_distance: float = 1.0,
) -> dict[str, Any]:
    """Add a display-facing single fused person-position estimate to a frame."""
    ml_weight = validate_hybrid_position_weight(ml_weight, "hybrid_ml_weight")
    rti_weight = validate_hybrid_position_weight(rti_weight, "hybrid_rti_weight")
    min_ml_proba = validate_hybrid_min_location_proba(min_ml_proba)
    min_proba_gap = validate_hybrid_min_proba_gap(min_proba_gap)
    max_ml_rti_distance = validate_hybrid_max_ml_rti_distance(max_ml_rti_distance)
    frame["enable_hybrid_position"] = bool(enabled)
    frame["hybrid_ml_weight"] = ml_weight
    frame["hybrid_rti_weight"] = rti_weight
    frame["hybrid_min_ml_proba"] = min_ml_proba
    frame["hybrid_min_proba_gap"] = min_proba_gap
    frame["hybrid_max_ml_rti_distance"] = max_ml_rti_distance
    _set_hybrid_position(
        frame,
        valid=False,
        row=None,
        col=None,
        source=HYBRID_POSITION_SOURCE_DISABLED,
        confidence=0.0,
        reason=HYBRID_POSITION_REASON_DISABLED,
    )
    if not enabled:
        return frame

    if frame.get("final_room_status", frame.get("room_status")) != "OCCUPIED":
        frame["hybrid_position_source"] = HYBRID_POSITION_SOURCE_DISABLED
        frame["hybrid_position_reason"] = HYBRID_POSITION_REASON_ROOM_NOT_OCCUPIED
        return frame

    ml_cell = _hybrid_ml_cell(frame)
    ml_point = _cell_point(ml_cell)
    ml_probability = _optional_probability(frame.get("ml_cell_top1_proba", frame.get("ml_location_proba")))
    probability_gap = _optional_probability(frame.get("ml_cell_probability_gap"))
    ml_probability_strong = ml_cell is not None and ml_probability is not None and ml_probability >= min_ml_proba
    ml_gap_strong = probability_gap is None and min_proba_gap <= 0.0
    if probability_gap is not None:
        ml_gap_strong = probability_gap >= min_proba_gap
    ml_strong = ml_probability_strong and ml_gap_strong

    rti_point = _rti_centroid_point(frame)
    rti_strong = bool(frame.get("rti_centroid_valid")) and frame.get("rti_heatmap_quality") in {"GOOD", "USABLE"}
    distance = _continuous_distance(ml_point, rti_point)
    frame["hybrid_ml_rti_distance"] = distance

    if ml_strong and ml_point is not None:
        if rti_strong and rti_point is not None and distance is not None and distance <= max_ml_rti_distance:
            row, col = _weighted_position(ml_point, rti_point, ml_weight, rti_weight)
            confidence = _bounded_confidence((ml_probability or 0.0) * 0.7 + _rti_confidence(frame) * 0.3)
            return _set_hybrid_position(
                frame,
                valid=True,
                row=row,
                col=col,
                source=HYBRID_POSITION_SOURCE_ML_RTI_BLEND,
                confidence=confidence,
                reason=HYBRID_POSITION_REASON_BLEND,
            )
        return _set_hybrid_position(
            frame,
            valid=True,
            row=ml_point[0],
            col=ml_point[1],
            source=HYBRID_POSITION_SOURCE_ML_ONLY,
            confidence=_bounded_confidence(ml_probability or 0.0),
            reason=HYBRID_POSITION_REASON_ML_ONLY,
        )

    if rti_strong and rti_point is not None:
        return _set_hybrid_position(
            frame,
            valid=True,
            row=rti_point[0],
            col=rti_point[1],
            source=HYBRID_POSITION_SOURCE_RTI_ONLY,
            confidence=_rti_confidence(frame),
            reason=HYBRID_POSITION_REASON_RTI_ONLY,
        )

    frame["hybrid_position_reason"] = HYBRID_POSITION_REASON_INCONSISTENT
    return frame


def apply_display_heatmap(
    frame: dict[str, Any],
    mode: str = DISPLAY_HEATMAP_RAW,
    sigma: float = 0.45,
    peak_value: float = 1.0,
    min_location_proba: float = 0.30,
    fallback_to_raw_heatmap: bool = True,
    clear_empty_heatmap: bool = False,
) -> dict[str, Any]:
    """Add display-only heatmap fields without modifying the raw RTI heatmap."""
    mode = validate_display_heatmap_mode(mode)
    sigma = validate_blob_sigma(sigma)
    peak_value = validate_blob_peak_value(peak_value)
    min_location_proba = validate_blob_min_location_proba(min_location_proba)
    raw_heatmap = _copy_4x4_heatmap(frame.get("heatmap"))
    _set_display_heatmap(
        frame,
        mode=mode,
        heatmap=raw_heatmap,
        valid=False,
        row=None,
        col=None,
        source=DISPLAY_BLOB_SOURCE_NONE,
        reason=DISPLAY_BLOB_REASON_RAW_MODE,
    )
    if mode == DISPLAY_HEATMAP_RAW:
        return frame

    display_status = str(frame.get("stable_room_status") if frame.get("presence_stabilised") else frame.get("final_room_status", frame.get("room_status")))
    if display_status == "EMPTY" and clear_empty_heatmap:
        # Empty-room clearing affects only display fields; raw RTI evidence stays in frame["heatmap"].
        return _set_display_heatmap(
            frame,
            mode=mode,
            heatmap=_zero_display_heatmap(),
            valid=False,
            row=None,
            col=None,
            source=DISPLAY_BLOB_SOURCE_NONE,
            reason=DISPLAY_BLOB_REASON_ROOM_EMPTY,
        )
    if display_status != "OCCUPIED":
        return _display_heatmap_fallback(
            frame,
            mode=mode,
            raw_heatmap=raw_heatmap,
            fallback_to_raw_heatmap=fallback_to_raw_heatmap,
            reason=DISPLAY_BLOB_REASON_NO_VALID_POSITION,
        )

    if mode == DISPLAY_HEATMAP_ML_BLOB:
        point, reason = _display_ml_blob_point(frame, min_location_proba)
        if point is None:
            return _display_heatmap_fallback(
                frame,
                mode=mode,
                raw_heatmap=raw_heatmap,
                fallback_to_raw_heatmap=fallback_to_raw_heatmap,
                reason=reason,
            )
        row, col = point
        return _set_display_heatmap(
            frame,
            mode=mode,
            heatmap=gaussian_display_blob_heatmap(row, col, sigma=sigma, peak_value=peak_value),
            valid=True,
            row=row,
            col=col,
            source=DISPLAY_BLOB_SOURCE_ML_CELL,
            reason=DISPLAY_BLOB_REASON_ML_CELL,
        )

    point = _display_hybrid_blob_point(frame)
    if point is None:
        return _display_heatmap_fallback(
            frame,
            mode=mode,
            raw_heatmap=raw_heatmap,
            fallback_to_raw_heatmap=fallback_to_raw_heatmap,
            reason=DISPLAY_BLOB_REASON_NO_VALID_POSITION,
        )
    row, col = point
    return _set_display_heatmap(
        frame,
        mode=mode,
        heatmap=gaussian_display_blob_heatmap(row, col, sigma=sigma, peak_value=peak_value),
        valid=True,
        row=row,
        col=col,
        source=DISPLAY_BLOB_SOURCE_HYBRID_POSITION,
        reason=DISPLAY_BLOB_REASON_HYBRID_POSITION,
    )


def gaussian_display_blob_heatmap(
    centre_row: float,
    centre_col: float,
    sigma: float = 0.45,
    peak_value: float = 1.0,
) -> list[list[float]]:
    """Return a 4 x 4 Gaussian-like display blob centred on row/col coordinates."""
    sigma = validate_blob_sigma(sigma)
    peak_value = validate_blob_peak_value(peak_value)
    values = []
    for row in range(4):
        output_row = []
        for col in range(4):
            distance_squared = (row - float(centre_row)) ** 2 + (col - float(centre_col)) ** 2
            output_row.append(math.exp(-distance_squared / (2.0 * sigma * sigma)))
        values.append(output_row)
    peak = max(max(row) for row in values)
    if peak <= 0.0:
        return _zero_display_heatmap()
    return [[float(value / peak * peak_value) for value in row] for row in values]


def apply_hybrid_location_confidence(
    frame: dict[str, Any],
    enabled: bool = False,
    min_location_proba: float = 0.60,
    min_proba_gap: float = 0.10,
    max_ml_rti_distance: float = 1.0,
) -> dict[str, Any]:
    """Optionally hide the displayed ML outline when confidence evidence is weak."""
    minimum_probability = validate_hybrid_min_location_proba(min_location_proba)
    minimum_gap = validate_hybrid_min_proba_gap(min_proba_gap)
    maximum_distance = validate_hybrid_max_ml_rti_distance(max_ml_rti_distance)
    frame["enable_hybrid_location_confidence"] = bool(enabled)
    frame["hybrid_min_location_proba"] = minimum_probability
    frame["hybrid_min_proba_gap"] = minimum_gap
    frame["hybrid_max_ml_rti_distance"] = maximum_distance
    frame["ml_rti_distance"] = None
    frame["ml_rti_agree"] = None
    frame["location_confidence_level"] = "DISABLED" if not enabled else "LOW"
    frame["location_confidence_reason"] = HYBRID_REASON_DISABLED if not enabled else HYBRID_REASON_ML_EMPTY
    frame["displayed_location_mode"] = "LEGACY" if not enabled else "HIDDEN"
    if not enabled:
        return frame

    occupied = frame.get("ml_presence_after_threshold", frame.get("ml_presence")) == "OCCUPIED"
    if not occupied:
        return frame

    smoothed_cell = _optional_int(frame.get("ml_cell_smoothed", frame.get("ml_cell_raw")))
    top_probability = _optional_probability(frame.get("ml_cell_top1_proba", frame.get("ml_location_proba")))
    probability_gap = _optional_probability(frame.get("ml_cell_probability_gap"))
    rti_reference = _rti_reference_point(frame)
    distance = _ml_to_rti_distance(smoothed_cell, rti_reference)
    frame["ml_rti_distance"] = distance
    frame["ml_rti_agree"] = None if distance is None else distance <= maximum_distance

    reasons = []
    if smoothed_cell is None:
        reasons.append("NO_ML_CELL")
    if top_probability is None or top_probability < minimum_probability:
        reasons.append(HYBRID_REASON_LOW_LOCATION_PROBA)
    if probability_gap is None or probability_gap < minimum_gap:
        reasons.append(HYBRID_REASON_LOW_PROBABILITY_GAP)
    if distance is None:
        reasons.append(HYBRID_REASON_NO_RTI_REFERENCE)
    elif distance > maximum_distance:
        reasons.append(HYBRID_REASON_RTI_DISAGREEMENT)
    if frame.get("rti_heatmap_quality") not in {"GOOD", "USABLE"}:
        reasons.append(HYBRID_REASON_WEAK_HEATMAP)

    if reasons:
        frame["location_confidence_level"] = "LOW"
        frame["location_confidence_reason"] = ",".join(reasons)
        frame["displayed_location_mode"] = "HIDDEN_LOW_CONFIDENCE"
        frame["ml_predicted_cell"] = None
        frame["ml_predicted_row"] = None
        frame["ml_predicted_col"] = None
        frame["ml_cell_displayed"] = False
        return frame

    strong_probability = top_probability >= max(0.80, minimum_probability + 0.15)
    strong_gap = probability_gap >= max(0.20, minimum_gap + 0.10)
    strong_distance = distance <= min(1.0, maximum_distance)
    strong_heatmap = frame.get("rti_heatmap_quality") == "GOOD"
    frame["location_confidence_level"] = (
        "HIGH"
        if strong_probability and strong_gap and strong_distance and strong_heatmap
        else "MEDIUM"
    )
    frame["location_confidence_reason"] = HYBRID_REASON_ACCEPTED
    frame["displayed_location_mode"] = "ML_OUTLINE" if frame.get("ml_cell_displayed") else "HIDDEN_BY_CELL_GATE"
    return frame


def ml_localisation_stability_metrics(
    frames: list[dict[str, Any]],
    ground_truth_cell: int | None = None,
) -> dict[str, Any]:
    """Summarise raw/smoothed display stability for replay evidence."""
    raw_cells = [_optional_int(frame.get("ml_cell_raw")) for frame in frames]
    smoothed_cells = [_optional_int(frame.get("ml_cell_smoothed")) for frame in frames]
    displayed_cells = [
        _optional_int(frame.get("ml_predicted_cell"))
        for frame in frames
        if frame.get("ml_cell_displayed")
    ]
    metrics: dict[str, Any] = {
        "frame_count": len(frames),
        "raw_cell_switch_count": _switch_count(raw_cells),
        "smoothed_cell_switch_count": _switch_count(smoothed_cells),
        "displayed_cell_switch_count": _switch_count(displayed_cells),
        "displayed_cell_frame_count": len(displayed_cells),
        "hidden_frame_count": len(frames) - len(displayed_cells),
        "displayed_cell_percentage": (100.0 * len(displayed_cells) / len(frames)) if frames else 0.0,
    }
    if ground_truth_cell is not None:
        truth = int(ground_truth_cell)
        metrics["displayed_exact_cell_accuracy"] = (
            sum(cell == truth for cell in displayed_cells) / len(displayed_cells) if displayed_cells else 0.0
        )
        metrics["displayed_adjacent_cell_accuracy"] = (
            sum(manhattan_cell_distance(cell, truth) <= 1 for cell in displayed_cells) / len(displayed_cells)
            if displayed_cells
            else 0.0
        )
    return metrics


def _set_display_heatmap(
    frame: dict[str, Any],
    mode: str,
    heatmap: list[list[float]],
    valid: bool,
    row: float | None,
    col: float | None,
    source: str,
    reason: str,
) -> dict[str, Any]:
    frame["display_heatmap_mode"] = mode
    frame["display_heatmap"] = heatmap
    frame["display_blob_row"] = None if row is None else float(row)
    frame["display_blob_col"] = None if col is None else float(col)
    frame["display_blob_source"] = source
    frame["display_blob_valid"] = bool(valid)
    frame["display_blob_reason"] = reason
    return frame


def _display_heatmap_fallback(
    frame: dict[str, Any],
    mode: str,
    raw_heatmap: list[list[float]],
    fallback_to_raw_heatmap: bool,
    reason: str,
) -> dict[str, Any]:
    if fallback_to_raw_heatmap:
        return _set_display_heatmap(
            frame,
            mode=mode,
            heatmap=raw_heatmap,
            valid=False,
            row=None,
            col=None,
            source=DISPLAY_BLOB_SOURCE_NONE,
            reason=DISPLAY_BLOB_REASON_FALLBACK_RAW_HEATMAP,
        )
    return _set_display_heatmap(
        frame,
        mode=mode,
        heatmap=_zero_display_heatmap(),
        valid=False,
        row=None,
        col=None,
        source=DISPLAY_BLOB_SOURCE_NONE,
        reason=reason,
    )


def _display_ml_blob_point(
    frame: dict[str, Any],
    min_location_proba: float,
) -> tuple[tuple[float, float] | None, str]:
    if not frame.get("ml_cell_displayed"):
        return None, DISPLAY_BLOB_REASON_NO_VALID_POSITION
    location_probability = _optional_probability(frame.get("ml_location_proba", frame.get("ml_cell_top1_proba")))
    if location_probability is None or location_probability < min_location_proba:
        return None, DISPLAY_BLOB_REASON_LOW_LOCATION_PROBA
    cell = _optional_int(frame.get("ml_predicted_cell"))
    if cell is None:
        return None, DISPLAY_BLOB_REASON_NO_VALID_POSITION
    try:
        row, col = cell_to_row_col(cell)
    except ValueError:
        return None, DISPLAY_BLOB_REASON_NO_VALID_POSITION
    return (float(row), float(col)), DISPLAY_BLOB_REASON_ML_CELL


def _display_hybrid_blob_point(frame: dict[str, Any]) -> tuple[float, float] | None:
    if not frame.get("hybrid_position_valid"):
        return None
    try:
        row = float(frame["hybrid_position_row"])
        col = float(frame["hybrid_position_col"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(row) and math.isfinite(col)):
        return None
    return row, col


def _copy_4x4_heatmap(value: Any) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 4:
        return _zero_display_heatmap()
    copied = []
    for row in value:
        if not isinstance(row, list) or len(row) != 4:
            return _zero_display_heatmap()
        try:
            copied.append([float(item) for item in row])
        except (TypeError, ValueError):
            return _zero_display_heatmap()
    return copied


def _zero_display_heatmap() -> list[list[float]]:
    return [row[:] for row in ZERO_DISPLAY_HEATMAP_4X4]


def _switch_count(cells: list[int | None]) -> int:
    present_cells = [cell for cell in cells if cell is not None]
    return sum(current != previous for previous, current in zip(present_cells, present_cells[1:]))


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_probability(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    return probability if math.isfinite(probability) else None


def _rti_reference_point(frame: dict[str, Any]) -> tuple[float, float] | None:
    if frame.get("rti_centroid_valid"):
        try:
            return float(frame["rti_centroid_row"]), float(frame["rti_centroid_col"])
        except (KeyError, TypeError, ValueError):
            pass
    try:
        row, col = frame.get("peak_cell")
        return float(row), float(col)
    except (TypeError, ValueError):
        return None


def _ml_to_rti_distance(cell: int | None, rti_reference: tuple[float, float] | None) -> float | None:
    if cell is None or rti_reference is None:
        return None
    row, col = cell_to_row_col(cell)
    return abs(float(row) - rti_reference[0]) + abs(float(col) - rti_reference[1])


def _set_hybrid_position(
    frame: dict[str, Any],
    valid: bool,
    row: float | None,
    col: float | None,
    source: str,
    confidence: float,
    reason: str,
) -> dict[str, Any]:
    frame["hybrid_position_valid"] = bool(valid)
    frame["hybrid_position_row"] = None if row is None else float(row)
    frame["hybrid_position_col"] = None if col is None else float(col)
    frame["hybrid_position_x"] = None if col is None else float(col)
    frame["hybrid_position_y"] = None if row is None else float(row)
    frame["hybrid_position_source"] = source
    frame["hybrid_position_confidence"] = _bounded_confidence(confidence)
    frame["hybrid_position_reason"] = reason
    return frame


def _hybrid_ml_cell(frame: dict[str, Any]) -> int | None:
    for key in ("ml_cell_smoothed", "ml_predicted_cell", "ml_cell_top1", "ml_cell_raw"):
        cell = _optional_int(frame.get(key))
        if cell is not None:
            try:
                cell_to_row_col(cell)
            except ValueError:
                continue
            return cell
    return None


def _cell_point(cell: int | None) -> tuple[float, float] | None:
    if cell is None:
        return None
    try:
        row, col = cell_to_row_col(cell)
    except ValueError:
        return None
    return float(row), float(col)


def _rti_centroid_point(frame: dict[str, Any]) -> tuple[float, float] | None:
    if not frame.get("rti_centroid_valid"):
        return None
    try:
        row = float(frame["rti_centroid_row"])
        col = float(frame["rti_centroid_col"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(row) and math.isfinite(col)):
        return None
    return row, col


def _continuous_distance(
    first: tuple[float, float] | None,
    second: tuple[float, float] | None,
) -> float | None:
    if first is None or second is None:
        return None
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def _weighted_position(
    ml_point: tuple[float, float],
    rti_point: tuple[float, float],
    ml_weight: float,
    rti_weight: float,
) -> tuple[float, float]:
    total_weight = ml_weight + rti_weight
    if total_weight <= 0.0:
        return ml_point
    row = (ml_point[0] * ml_weight + rti_point[0] * rti_weight) / total_weight
    col = (ml_point[1] * ml_weight + rti_point[1] * rti_weight) / total_weight
    return row, col


def _rti_confidence(frame: dict[str, Any]) -> float:
    peak = _optional_probability(frame.get("rti_peak_value"))
    gap = _optional_probability(frame.get("rti_peak_gap"))
    quality_bonus = 0.2 if frame.get("rti_heatmap_quality") == "GOOD" else 0.1
    confidence = (peak or 0.0) * 0.7 + min(gap or 0.0, 1.0) * 0.2 + quality_bonus
    return _bounded_confidence(confidence)


def _bounded_confidence(value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def _frame_time_seconds(frame: dict[str, Any]) -> float:
    for key in ("window_end_ts", "frame_index"):
        try:
            return float(frame[key])
        except (KeyError, TypeError, ValueError):
            continue
    return 0.0


def _mean_probability(history: deque[dict[str, Any]]) -> float | None:
    probabilities = [float(item["proba"]) for item in history if item.get("proba") is not None]
    if not probabilities:
        return None
    return sum(probabilities) / len(probabilities)


def _hide_ml_cell_for_stable_empty(frame: dict[str, Any]) -> None:
    frame["ml_cell_displayed"] = False
    frame["ml_predicted_cell"] = None
    frame["ml_predicted_row"] = None
    frame["ml_predicted_col"] = None
    frame["ml_cell_display_reason"] = "STABLE_EMPTY"
