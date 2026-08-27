#!/usr/bin/env python3
"""Sweep display-only ML localisation stabilisation settings on labelled replays."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.ml.localisation_stability import MLCellStabilizer, ml_localisation_stability_metrics
from scripts.run_replay import build_replay_frames


SWEEP_SMOOTHING_WINDOWS = (1, 3, 5, 7)
SWEEP_MIN_LOCATION_PROBAS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
SWEEP_REQUIRE_RTI_CONSISTENCY = (False, True)
SWEEP_RTI_MAX_MANHATTAN_DISTANCES = (1, 2)
OUTPUT_COLUMNS = [
    "ml_cell_smoothing_window",
    "ml_min_location_proba",
    "ml_require_rti_consistency",
    "ml_rti_max_manhattan_distance",
    "frame_count",
    "displayed_cell_frame_count",
    "hidden_frame_count",
    "displayed_frame_coverage",
    "displayed_exact_cell_accuracy",
    "displayed_adjacent_cell_accuracy",
    "raw_cell_switch_count",
    "smoothed_cell_switch_count",
    "displayed_cell_switch_count",
    "per_cell_displayed_accuracy",
]


def run_sweep(
    manifest: str | Path,
    baseline: str | Path,
    geometry: str | Path,
    model_dir: str | Path,
    output_csv: str | Path,
    output_summary: str | Path,
    window_seconds: float = 2.0,
    min_active_links: int = 20,
) -> dict[str, Any]:
    """Build raw replay predictions once, sweep display settings, and write evidence."""
    sessions = load_audited_static_sessions(manifest)
    replay_sessions = [
        {
            **session,
            "frames": build_replay_frames(
                input_csv=session["clean_csv"],
                baseline_json=baseline,
                geometry_json=geometry,
                window_seconds=window_seconds,
                min_active_links=min_active_links,
                delta_mode="zscore",
                zscore_epsilon=1.0,
                smoothing_alpha=0.6,
                link_weighting="baseline_std",
                link_weight_epsilon=1.0,
                weight_model="gradual",
                ellipse_lambda=0.5,
                enable_ml=True,
                ml_model_dir=model_dir,
                ml_min_presence_proba=0.5,
                display_status_source="ml",
            ),
        }
        for session in sessions
    ]
    legacy = evaluate_configuration(
        replay_sessions,
        smoothing_window=1,
        min_location_proba=0.0,
        require_rti_consistency=False,
        rti_max_manhattan_distance=1,
    )
    results = []
    for smoothing_window in SWEEP_SMOOTHING_WINDOWS:
        for min_location_proba in SWEEP_MIN_LOCATION_PROBAS:
            for require_rti_consistency in SWEEP_REQUIRE_RTI_CONSISTENCY:
                for rti_max_manhattan_distance in SWEEP_RTI_MAX_MANHATTAN_DISTANCES:
                    results.append(
                        evaluate_configuration(
                            replay_sessions,
                            smoothing_window=smoothing_window,
                            min_location_proba=min_location_proba,
                            require_rti_consistency=require_rti_consistency,
                            rti_max_manhattan_distance=rti_max_manhattan_distance,
                        )
                    )
    selection = select_best_configuration(results, legacy)
    summary = {
        "scope": "audited OK static occupied-cell sessions",
        "session_count": len(replay_sessions),
        "selection_rule": [
            "displayed_exact_cell_accuracy between 0.95 and 0.99 inclusive",
            "higher displayed_frame_coverage",
            "lower displayed_cell_switch_count",
            "prefer no RTI consistency gate when otherwise tied",
        ],
        "important_limitation": (
            "These are display-filter metrics on recorded static-cell sessions, not independent-session "
            "localisation generalisation metrics."
        ),
        "legacy": legacy,
        **selection,
    }
    write_sweep_outputs(results, summary, output_csv, output_summary)
    return summary


def load_audited_static_sessions(manifest: str | Path) -> list[dict[str, Any]]:
    """Load only audited OK occupied-cell rows from the manifest."""
    with Path(manifest).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sessions = []
    for row in rows:
        if row.get("label") != "OCCUPIED" or (row.get("quality_status") or "OK") != "OK":
            continue
        sessions.append(
            {
                "session_id": row["session_id"],
                "clean_csv": row["clean_csv"],
                "ground_truth_cell": int(row["cell"]),
            }
        )
    if not sessions:
        raise ValueError("Manifest does not contain audited OK OCCUPIED static-cell sessions")
    return sessions


def evaluate_configuration(
    replay_sessions: list[dict[str, Any]],
    smoothing_window: int,
    min_location_proba: float,
    require_rti_consistency: bool,
    rti_max_manhattan_distance: int,
) -> dict[str, Any]:
    """Evaluate one display-only stabilisation configuration."""
    all_frames = []
    per_cell = {}
    session_metrics = []
    for session in replay_sessions:
        stabilizer = MLCellStabilizer(
            smoothing_window=smoothing_window,
            min_location_proba=min_location_proba,
            require_rti_consistency=require_rti_consistency,
            rti_max_manhattan_distance=rti_max_manhattan_distance,
        )
        frames = []
        for original_frame in session["frames"]:
            frame = copy.deepcopy(original_frame)
            stabilizer.apply_to_frame(frame)
            frames.append(frame)
        metrics = ml_localisation_stability_metrics(frames, ground_truth_cell=session["ground_truth_cell"])
        session_metrics.append(metrics)
        per_cell[str(session["ground_truth_cell"])] = {
            "session_id": session["session_id"],
            "displayed_cell_frame_count": metrics["displayed_cell_frame_count"],
            "hidden_frame_count": metrics["hidden_frame_count"],
            "displayed_exact_cell_accuracy": metrics["displayed_exact_cell_accuracy"],
            "displayed_adjacent_cell_accuracy": metrics["displayed_adjacent_cell_accuracy"],
        }
        all_frames.extend({**frame, "_ground_truth_cell": session["ground_truth_cell"]} for frame in frames)

    displayed_frames = [frame for frame in all_frames if frame.get("ml_cell_displayed")]
    exact_count = sum(int(frame["ml_predicted_cell"]) == int(frame["_ground_truth_cell"]) for frame in displayed_frames)
    adjacent_count = sum(
        _manhattan_distance(frame["ml_predicted_cell"], frame["_ground_truth_cell"]) <= 1
        for frame in displayed_frames
    )
    displayed_count = len(displayed_frames)
    return {
        "ml_cell_smoothing_window": int(smoothing_window),
        "ml_min_location_proba": float(min_location_proba),
        "ml_require_rti_consistency": bool(require_rti_consistency),
        "ml_rti_max_manhattan_distance": int(rti_max_manhattan_distance),
        "frame_count": len(all_frames),
        "displayed_cell_frame_count": displayed_count,
        "hidden_frame_count": len(all_frames) - displayed_count,
        "displayed_frame_coverage": displayed_count / len(all_frames) if all_frames else 0.0,
        "displayed_exact_cell_accuracy": exact_count / displayed_count if displayed_count else 0.0,
        "displayed_adjacent_cell_accuracy": adjacent_count / displayed_count if displayed_count else 0.0,
        "raw_cell_switch_count": sum(metrics["raw_cell_switch_count"] for metrics in session_metrics),
        "smoothed_cell_switch_count": sum(metrics["smoothed_cell_switch_count"] for metrics in session_metrics),
        "displayed_cell_switch_count": sum(metrics["displayed_cell_switch_count"] for metrics in session_metrics),
        "per_cell_displayed_accuracy": per_cell,
    }


def select_best_configuration(results: list[dict[str, Any]], legacy: dict[str, Any]) -> dict[str, Any]:
    """Select a practical display operating point using the requested constraints."""
    candidates = [
        result
        for result in results
        if 0.95 <= result["displayed_exact_cell_accuracy"] <= 0.99
        and result["displayed_cell_switch_count"] < legacy["displayed_cell_switch_count"]
    ]
    candidates.sort(key=_selection_key)
    if candidates:
        return {
            "selection_status": "inside_requested_accuracy_range",
            "best_configuration": candidates[0],
            "eligible_configuration_count": len(candidates),
        }

    below = [result for result in results if result["displayed_exact_cell_accuracy"] < 0.95]
    above = [result for result in results if result["displayed_exact_cell_accuracy"] > 0.99]
    below.sort(key=lambda result: (0.95 - result["displayed_exact_cell_accuracy"], *_selection_key(result)))
    above.sort(key=lambda result: (result["displayed_exact_cell_accuracy"] - 0.99, *_selection_key(result)))
    return {
        "selection_status": "no_configuration_inside_requested_accuracy_range",
        "best_configuration": None,
        "closest_below_range": below[0] if below else None,
        "closest_above_range": above[0] if above else None,
        "eligible_configuration_count": 0,
    }


def write_sweep_outputs(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    output_csv: str | Path,
    output_summary: str | Path,
) -> None:
    """Write CSV sweep rows and JSON ranked-selection summary."""
    csv_path = Path(output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    **result,
                    "per_cell_displayed_accuracy": json.dumps(result["per_cell_displayed_accuracy"], sort_keys=True),
                }
            )

    summary_path = Path(output_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep display-only ML localisation stabilisation settings.")
    parser.add_argument("--manifest", default="data/ml/ml_manifest_spunnn_draft.csv")
    parser.add_argument("--baseline", default="data/baseline/spunnn_6node_baseline.json")
    parser.add_argument("--geometry", default="config/nodes.json")
    parser.add_argument("--model-dir", default="data/ml/models_improved_session_balanced")
    parser.add_argument("--output-csv", default="data/frames/ml_stability_threshold_sweep.csv")
    parser.add_argument("--output-summary", default="data/frames/ml_stability_threshold_sweep_summary.json")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--min-active-links", type=int, default=20)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = run_sweep(
        manifest=args.manifest,
        baseline=args.baseline,
        geometry=args.geometry,
        model_dir=args.model_dir,
        output_csv=args.output_csv,
        output_summary=args.output_summary,
        window_seconds=args.window_seconds,
        min_active_links=args.min_active_links,
    )
    print(json.dumps(summary, indent=2))


def _selection_key(result: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -result["displayed_frame_coverage"],
        result["displayed_cell_switch_count"],
        bool(result["ml_require_rti_consistency"]),
        result["ml_cell_smoothing_window"],
        result["ml_min_location_proba"],
        result["ml_rti_max_manhattan_distance"],
    )


def _manhattan_distance(cell_a: int, cell_b: int) -> int:
    from host.ml.cell_mapping import manhattan_cell_distance

    return manhattan_cell_distance(cell_a, cell_b)


if __name__ == "__main__":
    main()
