"""Runtime ML inference helpers for replay and live RTI frames."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from host.ml.cell_mapping import cell_to_row_col
from host.ml.features import build_window_feature_row, finite_float
from host.ml.localisation_stability import MLCellStabilizer, apply_hybrid_location_confidence
from host.ml.rti_features import (
    build_rti_feature_config,
    warn_if_rti_feature_config_mismatch,
)


ML_PRESENCE_EMPTY = "EMPTY"
ML_PRESENCE_OCCUPIED = "OCCUPIED"


@dataclass
class MLModelBundle:
    """Loaded ML models and feature metadata."""

    model_dir: Path
    presence_model: Any
    location_model: Any
    feature_columns: list[str]
    training_rti_feature_config: dict[str, Any] | None = None


def load_ml_models(model_dir: str | Path) -> MLModelBundle:
    """Load presence/location models and feature column metadata."""
    deps = _load_ml_dependencies()
    path = Path(model_dir)
    required_files = {
        "presence_model": path / "presence_model.joblib",
        "location_model": path / "location_model.joblib",
        "feature_columns": path / "feature_columns.json",
    }
    missing = [str(file_path) for file_path in required_files.values() if not file_path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing ML model files: "
            + ", ".join(missing)
            + ". Train models first or pass the correct --ml-model-dir."
        )

    feature_payload = json.loads(required_files["feature_columns"].read_text(encoding="utf-8"))
    feature_columns = feature_payload.get("feature_columns")
    if not isinstance(feature_columns, list) or not all(isinstance(column, str) for column in feature_columns):
        raise ValueError(f"{required_files['feature_columns']} must contain a string list named feature_columns")

    rti_feature_config_path = path / "rti_feature_config.json"
    training_rti_feature_config = None
    if rti_feature_config_path.exists():
        payload = json.loads(rti_feature_config_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{rti_feature_config_path} must contain an RTI feature configuration object")
        training_rti_feature_config = build_rti_feature_config(**payload)

    return MLModelBundle(
        model_dir=path,
        presence_model=deps["joblib"].load(required_files["presence_model"]),
        location_model=deps["joblib"].load(required_files["location_model"]),
        feature_columns=feature_columns,
        training_rti_feature_config=training_rti_feature_config,
    )


def build_feature_vector_from_window(
    window_records: list[dict[str, Any]],
    baseline: dict[str, Any],
    geometry: dict[str, Any],
    feature_columns: list[str],
    window_start: float | None,
    window_end: float | None,
    min_active_links: int = 20,
    delta_mode: str = "zscore",
    zscore_epsilon: float = 1.0,
    smoothing_alpha: float = 0.0,
    link_weighting: str = "none",
    link_weight_epsilon: float = 1.0,
    weight_model: str = "binary",
    ellipse_lambda: float = 0.3,
    heatmap_override: list[list[float]] | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Build an ML feature vector in exactly the order from ``feature_columns``."""
    feature_row = build_window_feature_row(
        window_records,
        baseline,
        {
            "session_id": "runtime",
            "clean_csv": "",
            "label": ML_PRESENCE_EMPTY,
            "cell": "",
            "row": "",
            "col": "",
            "split": "auto",
            "notes": "runtime inference",
        },
        window_start=0.0 if window_start is None else float(window_start),
        window_end=0.0 if window_end is None else float(window_end),
        min_active_links=min_active_links,
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        include_heatmap_features=any(column.startswith("heatmap_") for column in feature_columns),
        include_link_window_stats=any(column.startswith("link_") for column in feature_columns),
        geometry=geometry,
        smoothing_alpha=smoothing_alpha,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
        weight_model=weight_model,
        ellipse_lambda=ellipse_lambda,
        heatmap_override=heatmap_override,
    )
    feature_vector = [finite_float(feature_row.get(column, 0.0)) for column in feature_columns]
    return feature_vector, feature_row


def predict_presence_and_location(
    bundle: MLModelBundle,
    feature_vector: list[float],
    min_presence_proba: float = 0.5,
    show_cell: bool = True,
) -> dict[str, Any]:
    """Predict EMPTY/OCCUPIED and, when occupied, one of 16 physical cells."""
    threshold = validate_ml_min_presence_proba(min_presence_proba)
    features = [feature_vector]
    raw_presence = str(bundle.presence_model.predict(features)[0])
    raw_presence_class_proba = _predicted_probability(bundle.presence_model, features, raw_presence)
    occupied_proba = _class_probability(bundle.presence_model, features, ML_PRESENCE_OCCUPIED)
    final_presence = (
        ML_PRESENCE_OCCUPIED
        if raw_presence == ML_PRESENCE_OCCUPIED and occupied_proba >= threshold
        else ML_PRESENCE_EMPTY
    )

    result: dict[str, Any] = {
        "ml_enabled": True,
        "ml_presence": final_presence,
        "ml_presence_proba": occupied_proba,
        "ml_presence_raw": raw_presence,
        "ml_presence_raw_proba": raw_presence_class_proba,
        "ml_min_presence_proba": threshold,
        "ml_presence_after_threshold": final_presence,
        "ml_predicted_cell": None,
        "ml_cell_raw": None,
        "ml_cell_smoothed": None,
        "ml_predicted_row": None,
        "ml_predicted_col": None,
        "ml_location_proba": None,
        "ml_cell_proba": None,
        "ml_cell_displayed": False,
        "ml_model_dir": str(bundle.model_dir),
        "ml_cell_top1": None,
        "ml_cell_top1_proba": None,
        "ml_cell_top2": None,
        "ml_cell_top2_proba": None,
        "ml_cell_top3": None,
        "ml_cell_top3_proba": None,
        "ml_cell_probability_gap": None,
    }

    if final_presence == ML_PRESENCE_OCCUPIED:
        pred_cell = int(bundle.location_model.predict(features)[0])
        pred_row, pred_col = cell_to_row_col(pred_cell)
        result["ml_cell_raw"] = pred_cell
        result["ml_predicted_cell"] = pred_cell
        result["ml_predicted_row"] = pred_row
        result["ml_predicted_col"] = pred_col
        location_proba = _predicted_probability(bundle.location_model, features, pred_cell)
        result["ml_location_proba"] = location_proba
        result["ml_cell_proba"] = location_proba
        result["ml_cell_displayed"] = bool(show_cell)
        result.update(_top_location_candidates(bundle.location_model, features))

    return result


def apply_ml_inference_to_frame(
    frame: dict[str, Any],
    window_records: list[dict[str, Any]],
    baseline: dict[str, Any],
    geometry: dict[str, Any],
    bundle: MLModelBundle,
    min_active_links: int = 20,
    delta_mode: str = "zscore",
    zscore_epsilon: float = 1.0,
    smoothing_alpha: float = 0.0,
    link_weighting: str = "none",
    link_weight_epsilon: float = 1.0,
    weight_model: str = "binary",
    ellipse_lambda: float = 0.3,
    min_presence_proba: float = 0.5,
    show_cell: bool = True,
    cell_stabilizer: MLCellStabilizer | None = None,
    enable_hybrid_location_confidence: bool = False,
    hybrid_min_location_proba: float = 0.60,
    hybrid_min_proba_gap: float = 0.10,
    hybrid_max_ml_rti_distance: float = 1.0,
) -> dict[str, Any]:
    """Add ML prediction metadata to a frame in-place."""
    feature_vector, _feature_row = build_feature_vector_from_window(
        window_records,
        baseline,
        geometry,
        bundle.feature_columns,
        frame.get("window_start_ts"),
        frame.get("window_end_ts"),
        min_active_links=min_active_links,
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        smoothing_alpha=smoothing_alpha,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
        weight_model=weight_model,
        ellipse_lambda=ellipse_lambda,
        heatmap_override=frame.get("heatmap"),
    )
    frame.update(
        predict_presence_and_location(
            bundle,
            feature_vector,
            min_presence_proba=min_presence_proba,
            show_cell=show_cell,
        )
    )
    (cell_stabilizer or MLCellStabilizer()).apply_to_frame(frame, show_cell=show_cell)
    apply_hybrid_location_confidence(
        frame,
        enabled=enable_hybrid_location_confidence,
        min_location_proba=hybrid_min_location_proba,
        min_proba_gap=hybrid_min_proba_gap,
        max_ml_rti_distance=hybrid_max_ml_rti_distance,
    )
    return frame


def warn_if_runtime_rti_features_mismatch(
    bundle: MLModelBundle,
    runtime_config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Warn when runtime RTI feature settings differ from the training recipe."""
    return warn_if_rti_feature_config_mismatch(bundle.training_rti_feature_config, runtime_config)


def validate_ml_min_presence_proba(value: float) -> float:
    """Validate ML presence probability threshold."""
    proba = float(value)
    if proba < 0.0 or proba > 1.0:
        raise ValueError("ml_min_presence_proba must be between 0.0 and 1.0")
    return proba


def _predicted_probability(model: Any, features: list[list[float]], predicted_class: Any) -> float:
    if not hasattr(model, "predict_proba"):
        return 0.0
    probabilities = model.predict_proba(features)[0]
    classes = list(getattr(model, "classes_", []))
    if predicted_class not in classes:
        predicted_class = str(predicted_class)
    try:
        index = classes.index(predicted_class)
    except ValueError:
        return float(max(probabilities))
    return float(probabilities[index])


def _class_probability(model: Any, features: list[list[float]], class_name: Any) -> float:
    if not hasattr(model, "predict_proba"):
        return 0.0
    probabilities = model.predict_proba(features)[0]
    classes = list(getattr(model, "classes_", []))
    if class_name not in classes:
        class_name = str(class_name)
    try:
        index = classes.index(class_name)
    except ValueError:
        return 0.0
    return float(probabilities[index])


def _top_location_candidates(model: Any, features: list[list[float]]) -> dict[str, Any]:
    """Return up to three occupied-cell candidates when model probabilities exist."""
    result = {
        "ml_cell_top1": None,
        "ml_cell_top1_proba": None,
        "ml_cell_top2": None,
        "ml_cell_top2_proba": None,
        "ml_cell_top3": None,
        "ml_cell_top3_proba": None,
        "ml_cell_probability_gap": None,
    }
    if not hasattr(model, "predict_proba"):
        return result
    probabilities = list(model.predict_proba(features)[0])
    classes = list(getattr(model, "classes_", []))
    if len(classes) != len(probabilities):
        return result
    ranked = sorted(
        ((int(cell), float(probability)) for cell, probability in zip(classes, probabilities)),
        key=lambda item: (-item[1], item[0]),
    )
    for rank, (cell, probability) in enumerate(ranked[:3], start=1):
        result[f"ml_cell_top{rank}"] = cell
        result[f"ml_cell_top{rank}_proba"] = probability
    if len(ranked) >= 2:
        result["ml_cell_probability_gap"] = ranked[0][1] - ranked[1][1]
    return result


def _load_ml_dependencies() -> dict[str, Any]:
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError(
            "joblib is required for ML inference. Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return {"joblib": joblib}
