#!/usr/bin/env python3
"""Offline replay from logger clean CSV files through reconstruction."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.processing.baseline import load_baseline
from host.ml.features import parse_bool
from host.ml.inference import (
    apply_ml_inference_to_frame,
    load_ml_models,
    validate_ml_min_presence_proba,
    warn_if_runtime_rti_features_mismatch,
)
from host.ml.localisation_stability import (
    MLCellStabilizer,
    PresenceStabilizer,
    apply_display_heatmap,
    apply_hybrid_position,
    validate_blob_min_location_proba,
    validate_blob_peak_value,
    validate_blob_sigma,
    validate_display_heatmap_mode,
    validate_hybrid_blob_sigma,
    validate_hybrid_max_ml_rti_distance,
    validate_hybrid_min_location_proba,
    validate_hybrid_min_proba_gap,
    validate_hybrid_position_weight,
    validate_ml_cell_smoothing_window,
    validate_ml_min_location_proba,
    validate_ml_rti_max_manhattan_distance,
    validate_hold_occupied_seconds,
    validate_presence_probability_threshold,
    validate_presence_stability_window,
    validate_presence_votes,
)
from host.ml.rti_features import build_rti_feature_config
from host.processing.geometry import (
    WEIGHT_MODEL_BINARY,
    WEIGHT_MODEL_GRADUAL,
    load_geometry_config,
    validate_weight_model,
)
from host.processing.heatmap_diagnostics import (
    apply_heatmap_diagnostics,
    apply_blob_diagnostics,
    apply_rti_centroid,
    validate_rti_dot_min_peak,
    validate_rti_dot_threshold,
    validate_blob_min_confidence,
    validate_blob_min_separation,
    validate_blob_threshold,
)
from host.processing.io import load_clean_csv
from host.processing.link_weighting import (
    LINK_WEIGHTING_BASELINE_STD,
    LINK_WEIGHTING_NONE,
    ordered_link_weight_values,
    validate_link_weight_epsilon,
)
from host.processing.presence import (
    DISPLAY_STATUS_SOURCE_COMBINED,
    DISPLAY_STATUS_SOURCE_ML,
    DISPLAY_STATUS_SOURCE_RTI,
    DEFAULT_PRESENCE_THRESHOLD,
    DEFAULT_PRESENCE_TOP_K,
    apply_final_room_status,
    classify_room_presence,
    validate_display_status_source,
    validate_presence_threshold,
    validate_presence_top_k,
)
from host.processing.preprocess import DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE, group_records_into_windows, process_records
from host.processing.reconstruct import reconstruct_heatmap
from host.processing.smoothing import TemporalHeatmapSmoother, validate_smoothing_alpha
from host.ui.app import HeatmapUI, matplotlib_backend_name, validate_hybrid_position_display_mode


def build_replay_frames(
    input_csv: str | Path,
    baseline_json: str | Path,
    geometry_json: str | Path,
    window_seconds: float = 1.0,
    window_step_seconds: float | None = None,
    min_active_links: int = 6,
    alpha: float = 0.1,
    ellipse_lambda: float = 0.3,
    delta_mode: str = DELTA_MODE_ABSOLUTE,
    zscore_epsilon: float = 1.0,
    smoothing_alpha: float = 0.0,
    link_weighting: str = LINK_WEIGHTING_NONE,
    link_weight_epsilon: float = 1.0,
    weight_model: str = WEIGHT_MODEL_BINARY,
    presence_threshold: float = DEFAULT_PRESENCE_THRESHOLD,
    presence_top_k: int = DEFAULT_PRESENCE_TOP_K,
    enable_ml: bool = False,
    ml_model_dir: str | Path = "",
    ml_min_presence_proba: float = 0.5,
    ml_show_cell: bool = True,
    ml_cell_smoothing_window: int = 1,
    ml_min_location_proba: float = 0.0,
    ml_require_rti_consistency: bool = False,
    ml_rti_max_manhattan_distance: int = 1,
    display_status_source: str = DISPLAY_STATUS_SOURCE_RTI,
    enable_presence_stabilisation: bool = False,
    presence_stability_window: int = 5,
    presence_occupied_votes: int = 3,
    presence_empty_votes: int = 5,
    presence_enter_threshold: float = 0.75,
    presence_exit_threshold: float = 0.45,
    hold_occupied_seconds: float = 3.0,
    rti_dot_threshold: float = 0.60,
    rti_dot_min_peak: float = 0.20,
    enable_hybrid_location_confidence: bool = False,
    hybrid_min_location_proba: float = 0.60,
    hybrid_min_proba_gap: float = 0.10,
    hybrid_max_ml_rti_distance: float = 1.0,
    enable_hybrid_position: bool = False,
    hybrid_ml_weight: float = 0.65,
    hybrid_rti_weight: float = 0.35,
    hybrid_min_ml_proba: float = 0.60,
    display_heatmap_mode: str = "raw",
    blob_sigma: float = 0.45,
    blob_peak_value: float = 1.0,
    blob_min_location_proba: float = 0.30,
    fallback_to_raw_heatmap: bool = True,
    clear_empty_heatmap: bool = False,
    enable_blob_count: bool = False,
    blob_threshold: float = 0.60,
    blob_min_separation: float = 1.0,
    blob_min_confidence: float = 0.40,
) -> list[dict[str, Any]]:
    """Build reconstructed replay frames from clean CSV, baseline, and geometry files."""
    weight_model = validate_weight_model(weight_model)
    display_status_source = validate_display_status_source(display_status_source)
    display_heatmap_mode = validate_display_heatmap_mode(display_heatmap_mode)
    blob_sigma = validate_blob_sigma(blob_sigma)
    blob_peak_value = validate_blob_peak_value(blob_peak_value)
    blob_min_location_proba = validate_blob_min_location_proba(blob_min_location_proba)
    if weight_model == WEIGHT_MODEL_GRADUAL and ellipse_lambda <= 0.0:
        raise ValueError("ellipse_lambda must be greater than 0 for gradual weight model")

    records = load_clean_csv(input_csv)
    baseline = load_baseline(baseline_json)
    geometry = load_geometry_config(geometry_json)
    window_records = (
        group_records_into_windows(
            records,
            window_seconds=window_seconds,
            window_step_seconds=window_step_seconds,
        )
        if enable_ml
        else []
    )
    runtime_rti_feature_config = build_rti_feature_config(
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        smoothing_alpha=smoothing_alpha,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
        weight_model=weight_model,
        ellipse_lambda=ellipse_lambda,
    )
    ml_bundle = load_ml_models(ml_model_dir) if enable_ml else None
    if ml_bundle is not None:
        warn_if_runtime_rti_features_mismatch(ml_bundle, runtime_rti_feature_config)
    preprocessed_frames = process_records(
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

    replay_frames = []
    smoother = TemporalHeatmapSmoother(smoothing_alpha=smoothing_alpha)
    ml_cell_stabilizer = MLCellStabilizer(
        smoothing_window=ml_cell_smoothing_window,
        min_location_proba=ml_min_location_proba,
        require_rti_consistency=ml_require_rti_consistency,
        rti_max_manhattan_distance=ml_rti_max_manhattan_distance,
    )
    presence_stabilizer = PresenceStabilizer(
        enabled=enable_presence_stabilisation,
        stability_window=presence_stability_window,
        occupied_votes=presence_occupied_votes,
        empty_votes=presence_empty_votes,
        enter_threshold=presence_enter_threshold,
        exit_threshold=presence_exit_threshold,
        hold_occupied_seconds=hold_occupied_seconds,
    )
    for frame_index, preprocessed in enumerate(preprocessed_frames):
        reconstruction = reconstruct_heatmap(
            preprocessed["y"],
            preprocessed["active_links"],
            geometry,
            alpha=alpha,
            ellipse_lambda=ellipse_lambda,
            link_weights=ordered_link_weight_values(
                preprocessed["active_links"],
                preprocessed["link_weights"],
            ),
            weight_model=weight_model,
        )
        replay_frames.append(
            {
                "frame_index": frame_index,
                "window_start_ts": preprocessed["window_start_ts"],
                "window_end_ts": preprocessed["window_end_ts"],
                "y": preprocessed["y"],
                "active_links": preprocessed["active_links"],
                "packet_count": preprocessed["packet_count"],
                "active_measurement_count": preprocessed["active_measurement_count"],
                "confidence": preprocessed["confidence"],
                "delta_mode": preprocessed["delta_mode"],
                "zscore_epsilon": preprocessed["zscore_epsilon"],
                "link_weighting": preprocessed["link_weighting"],
                "link_weight_epsilon": preprocessed["link_weight_epsilon"],
                "link_weights": preprocessed["link_weights"],
                "weight_model": weight_model,
                "heatmap": reconstruction["heatmap"],
                "peak_cell": reconstruction["peak_cell"],
                "frame_created_ts": datetime.now(timezone.utc).isoformat(),
                "ui_updated": False,
                "held_previous_valid_frame": False,
                "ui_held_reason": "NONE",
            }
        )
        classify_room_presence(
            replay_frames[-1],
            presence_threshold=presence_threshold,
            presence_top_k=presence_top_k,
        )
        smoother.apply_to_frame(replay_frames[-1])
        apply_heatmap_diagnostics(
            replay_frames[-1],
            centroid_threshold=rti_dot_threshold,
            centroid_min_peak=rti_dot_min_peak,
        )
        if ml_bundle is not None:
            apply_ml_inference_to_frame(
                replay_frames[-1],
                window_records[frame_index] if frame_index < len(window_records) else [],
                baseline,
                geometry,
                ml_bundle,
                min_active_links=min_active_links,
                delta_mode=delta_mode,
                zscore_epsilon=zscore_epsilon,
                smoothing_alpha=smoothing_alpha,
                link_weighting=link_weighting,
                link_weight_epsilon=link_weight_epsilon,
                weight_model=weight_model,
                ellipse_lambda=ellipse_lambda,
                min_presence_proba=ml_min_presence_proba,
                show_cell=ml_show_cell,
                cell_stabilizer=ml_cell_stabilizer,
                enable_hybrid_location_confidence=enable_hybrid_location_confidence,
                hybrid_min_location_proba=hybrid_min_location_proba,
                hybrid_min_proba_gap=hybrid_min_proba_gap,
                hybrid_max_ml_rti_distance=hybrid_max_ml_rti_distance,
            )
        apply_final_room_status(replay_frames[-1], display_status_source=display_status_source)
        presence_stabilizer.apply_to_frame(replay_frames[-1])
        apply_rti_centroid(
            replay_frames[-1],
            centroid_threshold=rti_dot_threshold,
            centroid_min_peak=rti_dot_min_peak,
        )
        apply_hybrid_position(
            replay_frames[-1],
            enabled=enable_hybrid_position,
            ml_weight=hybrid_ml_weight,
            rti_weight=hybrid_rti_weight,
            min_ml_proba=hybrid_min_ml_proba,
            min_proba_gap=hybrid_min_proba_gap,
            max_ml_rti_distance=hybrid_max_ml_rti_distance,
        )
        apply_display_heatmap(
            replay_frames[-1],
            mode=display_heatmap_mode,
            sigma=blob_sigma,
            peak_value=blob_peak_value,
            min_location_proba=blob_min_location_proba,
            fallback_to_raw_heatmap=fallback_to_raw_heatmap,
            clear_empty_heatmap=clear_empty_heatmap,
        )
        apply_blob_diagnostics(
            replay_frames[-1],
            enabled=enable_blob_count,
            blob_threshold=blob_threshold,
            blob_min_separation=blob_min_separation,
            blob_min_confidence=blob_min_confidence,
        )

    return replay_frames


def write_frames_jsonl(frames: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write replay frames as JSON Lines, creating the output directory if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for frame in frames:
            f.write(json.dumps(frame) + "\n")


def _smoothing_alpha_arg(value: str) -> float:
    try:
        return validate_smoothing_alpha(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _link_weight_epsilon_arg(value: str) -> float:
    try:
        return validate_link_weight_epsilon(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _presence_threshold_arg(value: str) -> float:
    try:
        return validate_presence_threshold(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _presence_top_k_arg(value: str) -> int:
    try:
        return validate_presence_top_k(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _snapshot_every_arg(value: str) -> int:
    try:
        snapshot_every = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("snapshot_every must be an integer greater than 0") from exc
    if snapshot_every <= 0:
        raise argparse.ArgumentTypeError("snapshot_every must be greater than 0")
    return snapshot_every


def _ml_min_presence_proba_arg(value: str) -> float:
    try:
        return validate_ml_min_presence_proba(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _ml_cell_smoothing_window_arg(value: str) -> int:
    try:
        return validate_ml_cell_smoothing_window(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _ml_min_location_proba_arg(value: str) -> float:
    try:
        return validate_ml_min_location_proba(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _ml_rti_max_manhattan_distance_arg(value: str) -> int:
    try:
        return validate_ml_rti_max_manhattan_distance(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _display_status_source_arg(value: str) -> str:
    try:
        return validate_display_status_source(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _presence_stability_window_arg(value: str) -> int:
    try:
        return validate_presence_stability_window(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _presence_votes_arg(value: str) -> int:
    try:
        return validate_presence_votes(int(value), "presence vote count")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _presence_probability_threshold_arg(value: str) -> float:
    try:
        return validate_presence_probability_threshold(float(value), "presence probability threshold")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hold_occupied_seconds_arg(value: str) -> float:
    try:
        return validate_hold_occupied_seconds(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _rti_dot_threshold_arg(value: str) -> float:
    try:
        return validate_rti_dot_threshold(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _rti_dot_min_peak_arg(value: str) -> float:
    try:
        return validate_rti_dot_min_peak(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hybrid_min_location_proba_arg(value: str) -> float:
    try:
        return validate_hybrid_min_location_proba(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hybrid_min_proba_gap_arg(value: str) -> float:
    try:
        return validate_hybrid_min_proba_gap(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hybrid_max_ml_rti_distance_arg(value: str) -> float:
    try:
        return validate_hybrid_max_ml_rti_distance(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hybrid_position_weight_arg(value: str) -> float:
    try:
        return validate_hybrid_position_weight(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hybrid_blob_sigma_arg(value: str) -> float:
    try:
        return validate_hybrid_blob_sigma(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _hybrid_position_display_mode_arg(value: str) -> str:
    try:
        return validate_hybrid_position_display_mode(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _display_heatmap_mode_arg(value: str) -> str:
    try:
        return validate_display_heatmap_mode(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _blob_sigma_arg(value: str) -> float:
    try:
        return validate_blob_sigma(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _blob_peak_value_arg(value: str) -> float:
    try:
        return validate_blob_peak_value(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _blob_min_location_proba_arg(value: str) -> float:
    try:
        return validate_blob_min_location_proba(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _blob_threshold_arg(value: str) -> float:
    try:
        return validate_blob_threshold(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _blob_min_separation_arg(value: str) -> float:
    try:
        return validate_blob_min_separation(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _blob_min_confidence_arg(value: str) -> float:
    try:
        return validate_blob_min_confidence(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def print_presence_debug(frame: dict[str, Any]) -> None:
    """Print per-frame RTI/ML presence fields for debugging sticky states."""
    print(
        "[PRESENCE DEBUG] "
        f"frame={frame.get('frame_index')} "
        f"rti_room_status={frame.get('room_status')} "
        f"ml_presence_after_threshold={frame.get('ml_presence_after_threshold')} "
        f"ml_presence_raw_proba={_fmt_debug_value(frame.get('ml_presence_raw_proba'))} "
        f"raw_ml_room_status={frame.get('raw_ml_room_status')} "
        f"raw_ml_presence_proba={_fmt_debug_value(frame.get('raw_ml_presence_proba'))} "
        f"ml_min_presence_proba={_fmt_debug_value(frame.get('ml_min_presence_proba'))} "
        f"final_room_status={frame.get('final_room_status')} "
        f"stable_room_status={frame.get('stable_room_status')} "
        f"presence_stabilised={frame.get('presence_stabilised')} "
        f"presence_stabilisation_reason={frame.get('presence_stabilisation_reason')} "
        f"presence_score={float(frame.get('presence_score', 0.0)):.3f} "
        f"presence_threshold={float(frame.get('presence_threshold', 0.0)):.3f} "
        f"ml_cell={frame.get('ml_predicted_cell')} "
        f"ml_cell_raw={frame.get('ml_cell_raw')} "
        f"ml_cell_smoothed={frame.get('ml_cell_smoothed')} "
        f"ml_cell_display_reason={frame.get('ml_cell_display_reason')} "
        f"ml_cell_displayed={frame.get('ml_cell_displayed')} "
        f"active_measurement_count={frame.get('active_measurement_count')} "
        f"ui_updated={frame.get('ui_updated')} "
        f"held_previous_valid_frame={frame.get('held_previous_valid_frame')}"
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay clean CSV RSSI records through the RTI pipeline")
    parser.add_argument("--input", required=True, help="Path to logger clean CSV file")
    parser.add_argument("--baseline", required=True, help="Path to baseline JSON file")
    parser.add_argument("--geometry", default="config/nodes.json", help="Path to geometry JSON file")
    parser.add_argument("--output", required=True, help="Path to write replay frame JSONL")
    parser.add_argument("--show-ui", action="store_true", help="Show local Matplotlib heat-map UI")
    parser.add_argument("--show-nodes", action="store_true", help="Show configured node labels on the Matplotlib UI")
    parser.add_argument(
        "--show-rti-dot",
        type=parse_bool,
        default=False,
        help="Show an optional black dot at the reliable RTI heat-map centroid",
    )
    parser.add_argument(
        "--rti-dot-threshold",
        type=_rti_dot_threshold_arg,
        default=0.60,
        help="Relative-to-peak heat-map threshold used by the RTI centroid",
    )
    parser.add_argument(
        "--rti-dot-min-peak",
        type=_rti_dot_min_peak_arg,
        default=0.20,
        help="Minimum normalised RTI peak required to show a centroid dot",
    )
    parser.add_argument(
        "--clear-empty-heatmap",
        action="store_true",
        help="Display a zero heatmap for VALID EMPTY frames while preserving frame JSONL values",
    )
    parser.add_argument(
        "--hold-last-valid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep displaying the last VALID heat map when a LOW_CONFIDENCE frame arrives",
    )
    parser.add_argument("--window-seconds", type=float, default=1.0, help="Preprocessing window size in seconds")
    parser.add_argument("--window-step-seconds", type=float, help="Optional step size for overlapping preprocessing windows")
    parser.add_argument("--min-active-links", type=int, default=6, help="Minimum active links for VALID confidence")
    parser.add_argument("--alpha", type=float, default=0.1, help="Tikhonov regularisation alpha")
    parser.add_argument("--ellipse-lambda", type=float, default=0.3, help="Ellipse width parameter")
    parser.add_argument(
        "--delta-mode",
        choices=[DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE],
        default=DELTA_MODE_ABSOLUTE,
        help="RSSI delta mode for preprocessing",
    )
    parser.add_argument("--zscore-epsilon", type=float, default=1.0, help="Minimum std denominator for zscore mode")
    parser.add_argument(
        "--link-weighting",
        choices=[LINK_WEIGHTING_NONE, LINK_WEIGHTING_BASELINE_STD],
        default=LINK_WEIGHTING_NONE,
        help="Optional link reliability weighting mode",
    )
    parser.add_argument(
        "--link-weight-epsilon",
        type=_link_weight_epsilon_arg,
        default=1.0,
        help="Minimum std denominator for link weighting",
    )
    parser.add_argument(
        "--smoothing-alpha",
        type=_smoothing_alpha_arg,
        default=0.0,
        help="Temporal smoothing alpha, 0.0 <= alpha < 1.0",
    )
    parser.add_argument(
        "--weight-model",
        choices=[WEIGHT_MODEL_BINARY, WEIGHT_MODEL_GRADUAL],
        default=WEIGHT_MODEL_BINARY,
        help="Geometry cell weight model",
    )
    parser.add_argument(
        "--presence-threshold",
        type=_presence_threshold_arg,
        default=DEFAULT_PRESENCE_THRESHOLD,
        help="Presence threshold applied to top-k directed RSSI-change score",
    )
    parser.add_argument(
        "--presence-top-k",
        type=_presence_top_k_arg,
        default=DEFAULT_PRESENCE_TOP_K,
        help="Number of strongest directed links used for presence score",
    )
    parser.add_argument(
        "--save-ui-snapshots",
        default="",
        help="Directory for optional PNG snapshots of the Matplotlib UI",
    )
    parser.add_argument(
        "--snapshot-every",
        type=_snapshot_every_arg,
        default=10,
        help="Save a UI snapshot every N processed frames when --save-ui-snapshots is set",
    )
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between replayed frames")
    parser.add_argument("--enable-ml", action="store_true", help="Enable optional trained ML inference")
    parser.add_argument("--ml-model-dir", default="", help="Directory containing trained ML model files")
    parser.add_argument(
        "--ml-min-presence-proba",
        type=_ml_min_presence_proba_arg,
        default=0.5,
        help="Minimum occupied probability required before predicting a cell",
    )
    parser.add_argument(
        "--ml-show-cell",
        type=parse_bool,
        default=True,
        help="Whether ML should display/persist occupied cell predictions",
    )
    parser.add_argument(
        "--ml-cell-smoothing-window",
        type=_ml_cell_smoothing_window_arg,
        default=1,
        help="Probability-weighted vote window over recent ML OCCUPIED cell predictions",
    )
    parser.add_argument(
        "--ml-min-location-proba",
        type=_ml_min_location_proba_arg,
        default=0.0,
        help="Minimum location probability required to display the ML cell outline",
    )
    parser.add_argument(
        "--ml-require-rti-consistency",
        type=parse_bool,
        default=False,
        help="Show ML cell outline only when it is close to the RTI peak cell",
    )
    parser.add_argument(
        "--ml-rti-max-manhattan-distance",
        type=_ml_rti_max_manhattan_distance_arg,
        default=1,
        help="Maximum ML-to-RTI peak-cell Manhattan distance when consistency gating is enabled",
    )
    parser.add_argument(
        "--display-status-source",
        type=_display_status_source_arg,
        choices=[
            DISPLAY_STATUS_SOURCE_RTI,
            DISPLAY_STATUS_SOURCE_ML,
            DISPLAY_STATUS_SOURCE_COMBINED,
        ],
        default=DISPLAY_STATUS_SOURCE_RTI,
        help="Source for final display/demo status",
    )
    parser.add_argument(
        "--enable-presence-stabilisation",
        type=parse_bool,
        default=False,
        help="Enable temporal hysteresis for displayed EMPTY/OCCUPIED status",
    )
    parser.add_argument("--presence-stability-window", type=_presence_stability_window_arg, default=5)
    parser.add_argument("--presence-occupied-votes", type=_presence_votes_arg, default=3)
    parser.add_argument("--presence-empty-votes", type=_presence_votes_arg, default=5)
    parser.add_argument("--presence-enter-threshold", type=_presence_probability_threshold_arg, default=0.75)
    parser.add_argument("--presence-exit-threshold", type=_presence_probability_threshold_arg, default=0.45)
    parser.add_argument("--hold-occupied-seconds", type=_hold_occupied_seconds_arg, default=3.0)
    parser.add_argument(
        "--enable-hybrid-location-confidence",
        type=parse_bool,
        default=False,
        help="Gate exact ML cell outlines using combined ML and RTI confidence",
    )
    parser.add_argument(
        "--hybrid-min-location-proba",
        type=_hybrid_min_location_proba_arg,
        default=0.60,
        help="Minimum ML top-cell probability used by the optional hybrid gate",
    )
    parser.add_argument(
        "--hybrid-min-proba-gap",
        type=_hybrid_min_proba_gap_arg,
        default=0.10,
        help="Minimum ML top1-to-top2 probability gap used by the optional hybrid gate",
    )
    parser.add_argument(
        "--hybrid-max-ml-rti-distance",
        type=_hybrid_max_ml_rti_distance_arg,
        default=1.0,
        help="Maximum Manhattan distance between ML cell and RTI peak or centroid",
    )
    parser.add_argument(
        "--enable-hybrid-position",
        type=parse_bool,
        default=False,
        help="Enable display-facing fused ML/RTI single-position estimate",
    )
    parser.add_argument(
        "--hybrid-position-display-mode",
        type=_hybrid_position_display_mode_arg,
        choices=["raw", "marker", "blob"],
        default="raw",
        help="Hybrid display mode: raw heatmap, single marker, or display-only blob",
    )
    parser.add_argument("--hybrid-ml-weight", type=_hybrid_position_weight_arg, default=0.65)
    parser.add_argument("--hybrid-rti-weight", type=_hybrid_position_weight_arg, default=0.35)
    parser.add_argument(
        "--hybrid-min-ml-proba",
        type=_hybrid_min_location_proba_arg,
        default=0.60,
        help="Minimum ML top-cell probability required for ML-driven hybrid position",
    )
    parser.add_argument("--hybrid-blob-sigma", type=_hybrid_blob_sigma_arg, default=0.45)
    parser.add_argument(
        "--hybrid-hide-ml-outline",
        type=parse_bool,
        default=False,
        help="Hide the ML cell outline in the UI without changing frame ML fields",
    )
    parser.add_argument(
        "--hybrid-hide-rti-dot",
        type=parse_bool,
        default=False,
        help="Hide the RTI centroid dot in the UI without changing frame RTI fields",
    )
    parser.add_argument(
        "--display-heatmap-mode",
        type=_display_heatmap_mode_arg,
        choices=["raw", "ml_blob", "hybrid_blob"],
        default="raw",
        help="Display heatmap mode: raw RTI heatmap, ML-cell blob, or hybrid-position blob",
    )
    parser.add_argument(
        "--blob-sigma",
        type=_blob_sigma_arg,
        default=0.45,
        help="Gaussian width for display-only ML/hybrid blob heatmaps",
    )
    parser.add_argument(
        "--blob-peak-value",
        type=_blob_peak_value_arg,
        default=1.0,
        help="Peak value for display-only ML/hybrid blob heatmaps",
    )
    parser.add_argument(
        "--blob-min-location-proba",
        type=_blob_min_location_proba_arg,
        default=0.30,
        help="Minimum ML location probability required for ML blob display",
    )
    parser.add_argument(
        "--hide-ml-outline-in-blob-mode",
        type=parse_bool,
        default=True,
        help="Hide the dashed ML outline when display heatmap mode is a blob mode",
    )
    parser.add_argument(
        "--hide-rti-dot-in-blob-mode",
        type=parse_bool,
        default=True,
        help="Hide the RTI centroid dot when display heatmap mode is a blob mode",
    )
    parser.add_argument(
        "--fallback-to-raw-heatmap",
        type=parse_bool,
        default=True,
        help="Use raw RTI heatmap when blob mode has no valid ML/hybrid position",
    )
    parser.add_argument(
        "--enable-blob-count",
        type=parse_bool,
        default=False,
        help="Enable experimental separated bright-region diagnostics; not validated people counting",
    )
    parser.add_argument("--blob-threshold", type=_blob_threshold_arg, default=0.60)
    parser.add_argument("--blob-min-separation", type=_blob_min_separation_arg, default=1.0)
    parser.add_argument("--blob-min-confidence", type=_blob_min_confidence_arg, default=0.40)
    parser.add_argument("--debug-presence", action="store_true", help="Print per-frame RTI/ML presence diagnostics")
    return parser


def run_replay_ui(
    frames: list[dict[str, Any]],
    geometry_config: dict[str, Any] | None = None,
    show_ui: bool = False,
    show_nodes: bool = False,
    hold_last_valid: bool = True,
    clear_empty_heatmap: bool = False,
    show_rti_dot: bool = False,
    enable_blob_count: bool = False,
    hybrid_position_display_mode: str = "raw",
    hybrid_blob_sigma: float = 0.45,
    hybrid_hide_ml_outline: bool = False,
    hybrid_hide_rti_dot: bool = False,
    display_heatmap_mode: str = "raw",
    hide_ml_outline_in_blob_mode: bool = True,
    hide_rti_dot_in_blob_mode: bool = True,
    save_ui_snapshots: str | Path = "",
    snapshot_every: int = 10,
    sleep_seconds: float = 0.0,
) -> None:
    """Update the optional replay UI and write optional UI snapshots."""
    if not show_ui and not save_ui_snapshots:
        return

    snapshot_every = _snapshot_every_arg(str(snapshot_every))
    snapshot_dir = Path(save_ui_snapshots) if save_ui_snapshots else None
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    if show_ui:
        print(f"[UI] Matplotlib backend: {matplotlib_backend_name()}")
    ui = HeatmapUI(
        geometry_config=geometry_config,
        show_nodes=show_nodes,
        hold_last_valid=hold_last_valid,
        clear_empty_heatmap=clear_empty_heatmap,
        show_rti_dot=show_rti_dot,
        enable_blob_count=enable_blob_count,
        hybrid_position_display_mode=hybrid_position_display_mode,
        hybrid_blob_sigma=hybrid_blob_sigma,
        hybrid_hide_ml_outline=hybrid_hide_ml_outline,
        hybrid_hide_rti_dot=hybrid_hide_rti_dot,
        display_heatmap_mode=display_heatmap_mode,
        hide_ml_outline_in_blob_mode=hide_ml_outline_in_blob_mode,
        hide_rti_dot_in_blob_mode=hide_rti_dot_in_blob_mode,
        show_window=show_ui,
    )
    if show_ui:
        print(f"[UI] HeatmapUI initialised show_nodes={show_nodes} hold_last_valid={hold_last_valid}")

    first_update_logged = False
    for frame_index, frame in enumerate(frames):
        ui_update_ts = time.time()
        frame["ui_update_ts"] = ui_update_ts
        window_end_ts = frame.get("window_end_ts")
        frame["display_delay"] = None if window_end_ts is None else ui_update_ts - float(window_end_ts)
        ui.update(frame)
        if show_ui and not first_update_logged:
            print("[UI] First frame displayed")
            first_update_logged = True
        if snapshot_dir is not None and _should_save_snapshot(frame_index, snapshot_every):
            ui.save_snapshot(snapshot_dir / f"frame_{frame_index:06d}.png")
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if snapshot_dir is not None:
        ui.save_snapshot(snapshot_dir / "final.png")


def main() -> None:
    args = build_argparser().parse_args()
    frames = build_replay_frames(
        input_csv=args.input,
        baseline_json=args.baseline,
        geometry_json=args.geometry,
        window_seconds=args.window_seconds,
        window_step_seconds=args.window_step_seconds,
        min_active_links=args.min_active_links,
        alpha=args.alpha,
        ellipse_lambda=args.ellipse_lambda,
        delta_mode=args.delta_mode,
        zscore_epsilon=args.zscore_epsilon,
        smoothing_alpha=args.smoothing_alpha,
        link_weighting=args.link_weighting,
        link_weight_epsilon=args.link_weight_epsilon,
        weight_model=args.weight_model,
        presence_threshold=args.presence_threshold,
        presence_top_k=args.presence_top_k,
        enable_ml=args.enable_ml,
        ml_model_dir=args.ml_model_dir,
        ml_min_presence_proba=args.ml_min_presence_proba,
        ml_show_cell=args.ml_show_cell,
        ml_cell_smoothing_window=args.ml_cell_smoothing_window,
        ml_min_location_proba=args.ml_min_location_proba,
        ml_require_rti_consistency=args.ml_require_rti_consistency,
        ml_rti_max_manhattan_distance=args.ml_rti_max_manhattan_distance,
        display_status_source=args.display_status_source,
        enable_presence_stabilisation=args.enable_presence_stabilisation,
        presence_stability_window=args.presence_stability_window,
        presence_occupied_votes=args.presence_occupied_votes,
        presence_empty_votes=args.presence_empty_votes,
        presence_enter_threshold=args.presence_enter_threshold,
        presence_exit_threshold=args.presence_exit_threshold,
        hold_occupied_seconds=args.hold_occupied_seconds,
        rti_dot_threshold=args.rti_dot_threshold,
        rti_dot_min_peak=args.rti_dot_min_peak,
        enable_hybrid_location_confidence=args.enable_hybrid_location_confidence,
        hybrid_min_location_proba=args.hybrid_min_location_proba,
        hybrid_min_proba_gap=args.hybrid_min_proba_gap,
        hybrid_max_ml_rti_distance=args.hybrid_max_ml_rti_distance,
        enable_hybrid_position=args.enable_hybrid_position,
        hybrid_ml_weight=args.hybrid_ml_weight,
        hybrid_rti_weight=args.hybrid_rti_weight,
        hybrid_min_ml_proba=args.hybrid_min_ml_proba,
        display_heatmap_mode=args.display_heatmap_mode,
        blob_sigma=args.blob_sigma,
        blob_peak_value=args.blob_peak_value,
        blob_min_location_proba=args.blob_min_location_proba,
        fallback_to_raw_heatmap=args.fallback_to_raw_heatmap,
        clear_empty_heatmap=args.clear_empty_heatmap,
        enable_blob_count=args.enable_blob_count,
        blob_threshold=args.blob_threshold,
        blob_min_separation=args.blob_min_separation,
        blob_min_confidence=args.blob_min_confidence,
    )

    geometry = load_geometry_config(args.geometry) if args.show_nodes else None
    run_replay_ui(
        frames,
        geometry_config=geometry,
        show_ui=args.show_ui,
        show_nodes=args.show_nodes,
        hold_last_valid=args.hold_last_valid,
        clear_empty_heatmap=args.clear_empty_heatmap,
        show_rti_dot=args.show_rti_dot,
        enable_blob_count=args.enable_blob_count,
        hybrid_position_display_mode=args.hybrid_position_display_mode,
        hybrid_blob_sigma=args.hybrid_blob_sigma,
        hybrid_hide_ml_outline=args.hybrid_hide_ml_outline,
        hybrid_hide_rti_dot=args.hybrid_hide_rti_dot,
        display_heatmap_mode=args.display_heatmap_mode,
        hide_ml_outline_in_blob_mode=args.hide_ml_outline_in_blob_mode,
        hide_rti_dot_in_blob_mode=args.hide_rti_dot_in_blob_mode,
        save_ui_snapshots=args.save_ui_snapshots,
        snapshot_every=args.snapshot_every,
        sleep_seconds=args.sleep,
    )
    if args.debug_presence:
        for frame in frames:
            print_presence_debug(frame)

    write_frames_jsonl(frames, args.output)


def _should_save_snapshot(frame_index: int, snapshot_every: int) -> bool:
    return frame_index == 0 or frame_index % snapshot_every == 0


def _fmt_debug_value(value: Any) -> str:
    if value is None:
        return "None"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
