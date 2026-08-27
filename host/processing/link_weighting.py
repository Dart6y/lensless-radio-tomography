"""Link reliability weighting helpers for RTI reconstruction."""

from __future__ import annotations

import math
from typing import Any


LINK_WEIGHTING_NONE = "none"
LINK_WEIGHTING_BASELINE_STD = "baseline_std"
VALID_LINK_WEIGHTING_MODES = {LINK_WEIGHTING_NONE, LINK_WEIGHTING_BASELINE_STD}


def validate_link_weighting_mode(mode: str) -> str:
    """Validate and return a link weighting mode."""
    if mode not in VALID_LINK_WEIGHTING_MODES:
        valid = ", ".join(sorted(VALID_LINK_WEIGHTING_MODES))
        raise ValueError(f"link_weighting must be one of: {valid}")
    return mode


def validate_link_weight_epsilon(epsilon: float) -> float:
    """Validate and return a positive finite link-weight epsilon."""
    value = float(epsilon)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("link_weight_epsilon must be greater than 0")
    return value


def compute_link_weights(
    active_links: list[str],
    baseline: dict[str, Any],
    mode: str = LINK_WEIGHTING_NONE,
    epsilon: float = 1.0,
) -> dict[str, float]:
    """Return one reliability weight per active link, keyed by link."""
    mode = validate_link_weighting_mode(mode)
    epsilon = validate_link_weight_epsilon(epsilon)

    if mode == LINK_WEIGHTING_NONE:
        return {link_key: 1.0 for link_key in active_links}

    return {
        link_key: 1.0 / _std_denominator_for_link(baseline, link_key, epsilon)
        for link_key in active_links
    }


def ordered_link_weight_values(active_links: list[str], link_weights: dict[str, float]) -> list[float]:
    """Return link weights aligned with active_links order."""
    return [float(link_weights[link_key]) for link_key in active_links]


def _std_denominator_for_link(baseline: dict[str, Any], link_key: str, epsilon: float) -> float:
    link_stats = baseline.get("link_stats", {}).get(link_key, {})
    if not isinstance(link_stats, dict):
        return epsilon

    try:
        std_rssi = float(link_stats.get("std_rssi"))
    except (TypeError, ValueError):
        return epsilon

    if not math.isfinite(std_rssi) or std_rssi <= 0.0:
        return epsilon
    return max(std_rssi, epsilon)
