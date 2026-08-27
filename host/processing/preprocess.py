"""Preprocessing and time-window helpers for clean RSSI records."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean
from typing import Any

from host.processing.baseline import load_baseline
from host.processing.io import (
    DEFAULT_RTI_NODE_IDS,
    directed_link_key,
    is_directed_rti_record,
    load_clean_csv,
    sort_records_by_time,
)
from host.processing.link_weighting import (
    LINK_WEIGHTING_NONE,
    compute_link_weights,
    validate_link_weight_epsilon,
    validate_link_weighting_mode,
)


DELTA_MODE_ABSOLUTE = "absolute"
DELTA_MODE_ZSCORE = "zscore"
VALID_DELTA_MODES = {DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE}


def group_records_into_windows(
    records: list[dict[str, Any]],
    window_seconds: float = 1.0,
    window_step_seconds: float | None = None,
) -> list[list[dict[str, Any]]]:
    """Group records into deterministic time windows by PC Unix timestamp."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be greater than 0")
    if window_step_seconds is not None and window_step_seconds <= 0:
        raise ValueError("window_step_seconds must be greater than 0")
    if not records:
        return []

    sorted_records = sort_records_by_time(records)
    origin_ts = float(sorted_records[0]["pc_time_unix"])
    if window_step_seconds is not None:
        step_seconds = float(window_step_seconds)
        last_offset = float(sorted_records[-1]["pc_time_unix"]) - origin_ts
        windows = []
        for window_index in range(int(last_offset // step_seconds) + 1):
            start_offset = window_index * step_seconds
            end_offset = start_offset + float(window_seconds)
            window = [
                record
                for record in sorted_records
                if start_offset <= float(record["pc_time_unix"]) - origin_ts < end_offset
            ]
            if window:
                windows.append(window)
        return windows

    windows: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for record in sorted_records:
        offset = float(record["pc_time_unix"]) - origin_ts
        window_index = int(offset // window_seconds)
        windows[window_index].append(record)

    return [windows[index] for index in sorted(windows)]


def process_window(
    window_records: list[dict[str, Any]],
    baseline: dict[str, Any],
    min_active_links: int = 6,
    delta_mode: str = DELTA_MODE_ABSOLUTE,
    zscore_epsilon: float = 1.0,
    link_weighting: str = LINK_WEIGHTING_NONE,
    link_weight_epsilon: float = 1.0,
) -> dict[str, Any]:
    """Convert one record window into an RSSI-change frame."""
    delta_mode = _validate_delta_mode(delta_mode)
    zscore_epsilon = _validate_zscore_epsilon(zscore_epsilon)
    link_weighting = validate_link_weighting_mode(link_weighting)
    link_weight_epsilon = validate_link_weight_epsilon(link_weight_epsilon)

    if not window_records:
        return {
            "window_start_ts": None,
            "window_end_ts": None,
            "y": [],
            "active_links": [],
            "packet_count": 0,
            "active_measurement_count": 0,
            "confidence": "LOW_CONFIDENCE",
            "delta_mode": delta_mode,
            "zscore_epsilon": zscore_epsilon,
            "link_weighting": link_weighting,
            "link_weight_epsilon": link_weight_epsilon,
            "link_weights": {},
        }

    node_ids = baseline.get("node_ids") or DEFAULT_RTI_NODE_IDS
    link_means = baseline.get("link_means", {})
    grouped_rssi: dict[str, list[float]] = defaultdict(list)

    for record in window_records:
        # AP fallback records (rx=0) prove the node is alive, but RTI uses directed node-to-node links only.
        if not is_directed_rti_record(record, node_ids=node_ids):
            continue
        link_key = record.get("link_key") or directed_link_key(record["tx"], record["rx"])
        if link_key not in link_means:
            continue
        grouped_rssi[str(link_key)].append(float(record["rssi"]))

    active_links = sorted(grouped_rssi)
    link_weights = compute_link_weights(
        active_links,
        baseline,
        mode=link_weighting,
        epsilon=link_weight_epsilon,
    )
    y = []
    for link_key in active_links:
        current_mean = fmean(grouped_rssi[link_key])
        baseline_mean = float(link_means[link_key])
        y.append(
            _rssi_delta_value(
                current_mean,
                baseline_mean,
                baseline,
                link_key,
                delta_mode,
                zscore_epsilon,
            )
        )
    active_measurement_count = len(active_links)
    timestamps = [float(record["pc_time_unix"]) for record in window_records]

    return {
        "window_start_ts": min(timestamps),
        "window_end_ts": max(timestamps),
        "y": y,
        "active_links": active_links,
        "packet_count": len(window_records),
        "active_measurement_count": active_measurement_count,
        "confidence": "VALID" if active_measurement_count >= min_active_links else "LOW_CONFIDENCE",
        "delta_mode": delta_mode,
        "zscore_epsilon": zscore_epsilon,
        "link_weighting": link_weighting,
        "link_weight_epsilon": link_weight_epsilon,
        "link_weights": link_weights,
    }


def process_records(
    records: list[dict[str, Any]],
    baseline: dict[str, Any],
    window_seconds: float = 1.0,
    window_step_seconds: float | None = None,
    min_active_links: int = 6,
    delta_mode: str = DELTA_MODE_ABSOLUTE,
    zscore_epsilon: float = 1.0,
    link_weighting: str = LINK_WEIGHTING_NONE,
    link_weight_epsilon: float = 1.0,
) -> list[dict[str, Any]]:
    """Process clean records into ordered RSSI-change frames."""
    windows = group_records_into_windows(
        records,
        window_seconds=window_seconds,
        window_step_seconds=window_step_seconds,
    )
    return [
        process_window(
            window_records,
            baseline,
            min_active_links=min_active_links,
            delta_mode=delta_mode,
            zscore_epsilon=zscore_epsilon,
            link_weighting=link_weighting,
            link_weight_epsilon=link_weight_epsilon,
        )
        for window_records in windows
    ]


def process_csv_with_baseline(
    input_csv: str,
    baseline_json: str,
    window_seconds: float = 1.0,
    window_step_seconds: float | None = None,
    min_active_links: int = 6,
    delta_mode: str = DELTA_MODE_ABSOLUTE,
    zscore_epsilon: float = 1.0,
    link_weighting: str = LINK_WEIGHTING_NONE,
    link_weight_epsilon: float = 1.0,
) -> list[dict[str, Any]]:
    """Load clean CSV and baseline JSON, then return processed frames."""
    records = load_clean_csv(input_csv)
    baseline = load_baseline(baseline_json)
    return process_records(
        records,
        baseline,
        window_seconds=window_seconds,
        window_step_seconds=window_step_seconds,
        min_active_links=min_active_links,
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
    )


def _rssi_delta_value(
    current_mean: float,
    baseline_mean: float,
    baseline: dict[str, Any],
    link_key: str,
    delta_mode: str,
    zscore_epsilon: float,
) -> float:
    absolute_delta = abs(current_mean - baseline_mean)
    if delta_mode == DELTA_MODE_ABSOLUTE:
        return absolute_delta

    denominator = _baseline_std_for_link(baseline, link_key, zscore_epsilon)
    return absolute_delta / denominator


def _baseline_std_for_link(baseline: dict[str, Any], link_key: str, zscore_epsilon: float) -> float:
    link_stats = baseline.get("link_stats", {}).get(link_key, {})
    if not isinstance(link_stats, dict):
        return zscore_epsilon

    try:
        std_rssi = float(link_stats.get("std_rssi"))
    except (TypeError, ValueError):
        return zscore_epsilon

    if not math.isfinite(std_rssi) or std_rssi <= 0.0:
        return zscore_epsilon
    return max(std_rssi, zscore_epsilon)


def _validate_delta_mode(delta_mode: str) -> str:
    if delta_mode not in VALID_DELTA_MODES:
        valid = ", ".join(sorted(VALID_DELTA_MODES))
        raise ValueError(f"delta_mode must be one of: {valid}")
    return delta_mode


def _validate_zscore_epsilon(zscore_epsilon: float) -> float:
    value = float(zscore_epsilon)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("zscore_epsilon must be greater than 0")
    return value
