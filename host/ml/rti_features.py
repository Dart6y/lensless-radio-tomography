"""RTI feature-configuration helpers shared by ML dataset building and inference."""

from __future__ import annotations

import math
import warnings
from typing import Any

from host.processing.geometry import WEIGHT_MODEL_BINARY, validate_weight_model
from host.processing.link_weighting import (
    LINK_WEIGHTING_NONE,
    validate_link_weight_epsilon,
    validate_link_weighting_mode,
)
from host.processing.preprocess import DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE
from host.processing.smoothing import validate_smoothing_alpha


RTI_FEATURE_CONFIG_KEYS = (
    "delta_mode",
    "zscore_epsilon",
    "smoothing_alpha",
    "link_weighting",
    "link_weight_epsilon",
    "weight_model",
    "ellipse_lambda",
)


def build_rti_feature_config(
    delta_mode: str = DELTA_MODE_ZSCORE,
    zscore_epsilon: float = 1.0,
    smoothing_alpha: float = 0.0,
    link_weighting: str = LINK_WEIGHTING_NONE,
    link_weight_epsilon: float = 1.0,
    weight_model: str = WEIGHT_MODEL_BINARY,
    ellipse_lambda: float = 0.3,
) -> dict[str, Any]:
    """Return a validated, JSON-serialisable RTI feature configuration."""
    if delta_mode not in {DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE}:
        raise ValueError("delta_mode must be absolute or zscore")
    zscore_epsilon = float(zscore_epsilon)
    if not math.isfinite(zscore_epsilon) or zscore_epsilon <= 0.0:
        raise ValueError("zscore_epsilon must be greater than 0")
    ellipse_lambda = float(ellipse_lambda)
    if not math.isfinite(ellipse_lambda) or ellipse_lambda <= 0.0:
        raise ValueError("ellipse_lambda must be greater than 0")
    return {
        "delta_mode": delta_mode,
        "zscore_epsilon": zscore_epsilon,
        "smoothing_alpha": validate_smoothing_alpha(smoothing_alpha),
        "link_weighting": validate_link_weighting_mode(link_weighting),
        "link_weight_epsilon": validate_link_weight_epsilon(link_weight_epsilon),
        "weight_model": validate_weight_model(weight_model),
        "ellipse_lambda": ellipse_lambda,
    }


def rti_feature_config_differences(
    training_config: dict[str, Any] | None,
    runtime_config: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Return configuration values that differ between training and runtime."""
    if not training_config or not runtime_config:
        return {}
    differences = {}
    for key in RTI_FEATURE_CONFIG_KEYS:
        if training_config.get(key) != runtime_config.get(key):
            differences[key] = {
                "training": training_config.get(key),
                "runtime": runtime_config.get(key),
            }
    return differences


def warn_if_rti_feature_config_mismatch(
    training_config: dict[str, Any] | None,
    runtime_config: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Warn when live/replay inference does not match the model's RTI feature settings."""
    differences = rti_feature_config_differences(training_config, runtime_config)
    if differences:
        details = ", ".join(
            f"{key}: training={values['training']!r}, runtime={values['runtime']!r}"
            for key, values in sorted(differences.items())
        )
        warnings.warn(
            "ML runtime RTI feature configuration differs from training metadata: " + details,
            RuntimeWarning,
            stacklevel=2,
        )
    return differences
