#!/usr/bin/env python3
"""Tune optional RTI improvement settings against one known ground-truth cell."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.processing.geometry import WEIGHT_MODEL_BINARY, WEIGHT_MODEL_GRADUAL
from host.processing.link_weighting import LINK_WEIGHTING_BASELINE_STD, LINK_WEIGHTING_NONE
from host.processing.preprocess import DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE
from scripts.compare_rti_modes import (
    BASIC_MODE_CONFIG,
    average_heatmap,
    average_heatmap_temporal_difference,
    mean_absolute_heatmap_difference,
    peak_cell_count_map,
)
from scripts.run_replay import build_replay_frames, write_frames_jsonl


DEFAULT_ELLIPSE_LAMBDAS = (0.2, 0.3, 0.5)
TUNING_RESULT_COLUMNS = [
    "rank",
    "delta_mode",
    "zscore_epsilon",
    "smoothing_alpha",
    "link_weighting",
    "link_weight_epsilon",
    "weight_model",
    "ellipse_lambda",
    "valid_frame_count",
    "low_confidence_count",
    "exact_cell_accuracy",
    "close_cell_accuracy",
    "mean_manhattan_distance_to_ground_truth",
    "peak_cell_switch_count",
    "average_temporal_heatmap_difference",
    "average_active_measurements",
    "average_packet_count",
]


def candidate_configs(ellipse_lambdas: tuple[float, ...] = DEFAULT_ELLIPSE_LAMBDAS) -> list[dict[str, Any]]:
    """Return the candidate RTI improvement configurations to evaluate."""
    configs = []
    for delta_mode in (DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE):
        zscore_values = (1.0,) if delta_mode == DELTA_MODE_ABSOLUTE else (0.5, 1.0, 2.0)
        for zscore_epsilon in zscore_values:
            for smoothing_alpha in (0.0, 0.2, 0.4, 0.6):
                for link_weighting in (LINK_WEIGHTING_NONE, LINK_WEIGHTING_BASELINE_STD):
                    link_epsilon_values = (1.0,) if link_weighting == LINK_WEIGHTING_NONE else (0.5, 1.0, 2.0)
                    for link_weight_epsilon in link_epsilon_values:
                        for weight_model in (WEIGHT_MODEL_BINARY, WEIGHT_MODEL_GRADUAL):
                            for ellipse_lambda in ellipse_lambdas:
                                configs.append(
                                    {
                                        "delta_mode": delta_mode,
                                        "zscore_epsilon": zscore_epsilon,
                                        "smoothing_alpha": smoothing_alpha,
                                        "link_weighting": link_weighting,
                                        "link_weight_epsilon": link_weight_epsilon,
                                        "weight_model": weight_model,
                                        "ellipse_lambda": ellipse_lambda,
                                    }
                                )
    return configs


def run_tuning(
    input_csv: str | Path,
    baseline_json: str | Path,
    geometry_json: str | Path,
    ground_truth_row: int,
    ground_truth_col: int,
    output_dir: str | Path,
    window_seconds: float = 1.0,
    min_active_links: int = 20,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run RTI candidate configurations and write tuning artifacts."""
    ground_truth_row, ground_truth_col = validate_ground_truth_cell(ground_truth_row, ground_truth_col)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    basic_config = dict(BASIC_MODE_CONFIG)
    basic_config["ellipse_lambda"] = 0.3
    basic_frames = build_replay_frames(
        input_csv,
        baseline_json,
        geometry_json,
        window_seconds=window_seconds,
        min_active_links=min_active_links,
        **basic_config,
    )
    basic_metrics = ground_truth_metrics(basic_frames, ground_truth_row, ground_truth_col)

    evaluated = []
    for config in candidates or candidate_configs():
        frames = build_replay_frames(
            input_csv,
            baseline_json,
            geometry_json,
            window_seconds=window_seconds,
            min_active_links=min_active_links,
            **config,
        )
        metrics = ground_truth_metrics(frames, ground_truth_row, ground_truth_col)
        evaluated.append({"config": dict(config), "metrics": metrics, "frames": frames})

    ranked = rank_candidates(evaluated)
    best = ranked[0] if ranked else {"config": {}, "metrics": {}, "frames": []}

    basic_frames_path = output_path / "basic_frames.jsonl"
    best_frames_path = output_path / "best_frames.jsonl"
    results_path = output_path / "tuning_results.csv"
    summary_path = output_path / "tuning_summary.json"
    best_config_path = output_path / "best_config.json"
    overview_path = output_path / "basic_vs_best_overview.png"

    write_frames_jsonl(basic_frames, basic_frames_path)
    write_frames_jsonl(best["frames"], best_frames_path)
    write_tuning_results_csv(ranked, results_path)
    best_config_path.write_text(json.dumps(best["config"], indent=2), encoding="utf-8")
    write_basic_vs_best_overview(
        basic_frames,
        best["frames"],
        overview_path,
        ground_truth_row=ground_truth_row,
        ground_truth_col=ground_truth_col,
    )

    summary = {
        "input_csv": str(input_csv),
        "baseline": str(baseline_json),
        "geometry": str(geometry_json),
        "ground_truth_row": ground_truth_row,
        "ground_truth_col": ground_truth_col,
        "window_seconds": window_seconds,
        "min_active_links": min_active_links,
        "candidate_count": len(ranked),
        "selection_rule": [
            "highest exact_cell_accuracy",
            "highest close_cell_accuracy",
            "lowest mean_manhattan_distance_to_ground_truth",
            "lowest peak_cell_switch_count",
            "lowest average_temporal_heatmap_difference",
        ],
        "basic_config": basic_config,
        "basic_metrics": basic_metrics,
        "best_config": best["config"],
        "best_metrics": best["metrics"],
        "outputs": {
            "tuning_results": str(results_path),
            "tuning_summary": str(summary_path),
            "best_config": str(best_config_path),
            "best_frames": str(best_frames_path),
            "basic_frames": str(basic_frames_path),
            "basic_vs_best_overview": str(overview_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def ground_truth_metrics(frames: list[dict[str, Any]], ground_truth_row: int, ground_truth_col: int) -> dict[str, Any]:
    """Compute frame metrics against one ground-truth heat-map cell."""
    ground_truth_row, ground_truth_col = validate_ground_truth_cell(ground_truth_row, ground_truth_col)
    valid_frames = [frame for frame in frames if frame.get("confidence") == "VALID"]
    low_confidence_count = sum(1 for frame in frames if frame.get("confidence") == "LOW_CONFIDENCE")
    valid_count = len(valid_frames)
    distances = []
    exact_count = 0
    close_count = 0
    previous_peak = None
    switch_count = 0

    for frame in valid_frames:
        peak_cell = frame.get("peak_cell")
        distance = manhattan_distance_to_ground_truth(peak_cell, ground_truth_row, ground_truth_col)
        distances.append(distance)
        if distance == 0:
            exact_count += 1
        if distance <= 1:
            close_count += 1
        if previous_peak is not None and peak_cell != previous_peak:
            switch_count += 1
        previous_peak = peak_cell

    return {
        "valid_frame_count": valid_count,
        "low_confidence_count": low_confidence_count,
        "exact_cell_accuracy": _percent(exact_count, valid_count),
        "close_cell_accuracy": _percent(close_count, valid_count),
        "mean_manhattan_distance_to_ground_truth": _mean(distances) if distances else 999.0,
        "peak_cell_switch_count": switch_count,
        "average_temporal_heatmap_difference": average_heatmap_temporal_difference(frames),
        "average_active_measurements": _mean([float(frame.get("active_measurement_count", 0)) for frame in frames]),
        "average_packet_count": _mean([float(frame.get("packet_count", 0)) for frame in frames]),
    }


def rank_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return candidates sorted by the configured selection rule."""
    ranked = sorted(candidates, key=_candidate_sort_key)
    for rank, candidate in enumerate(ranked, start=1):
        candidate["rank"] = rank
    return ranked


def write_tuning_results_csv(candidates: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write ranked tuning results as CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TUNING_RESULT_COLUMNS)
        writer.writeheader()
        for candidate in candidates:
            row = {"rank": candidate.get("rank", "")}
            row.update(candidate["config"])
            row.update(candidate["metrics"])
            writer.writerow(row)


def write_basic_vs_best_overview(
    basic_frames: list[dict[str, Any]],
    best_frames: list[dict[str, Any]],
    output_path: str | Path,
    ground_truth_row: int,
    ground_truth_col: int,
) -> None:
    """Write a four-panel basic-vs-best overview with ground-truth highlight."""
    basic_average = average_heatmap(basic_frames)
    best_average = average_heatmap(best_frames)
    basic_peak_counts = peak_cell_count_map(basic_frames, len(basic_average), len(basic_average[0]))
    best_peak_counts = peak_cell_count_map(best_frames, len(best_average), len(best_average[0]))

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    panels = [
        (axes[0][0], basic_average, "Basic average heatmap"),
        (axes[0][1], best_average, "Best improved average heatmap"),
        (axes[1][0], basic_peak_counts, "Basic peak-cell counts"),
        (axes[1][1], best_peak_counts, "Best improved peak-cell counts"),
    ]
    for axis, data, title in panels:
        image = axis.imshow(data, cmap="inferno", vmin=0.0)
        axis.set_title(title)
        axis.set_xticks(range(len(data[0])))
        axis.set_yticks(range(len(data)))
        _highlight_ground_truth(axis, ground_truth_row, ground_truth_col)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def manhattan_distance_to_ground_truth(peak_cell: Any, ground_truth_row: int, ground_truth_col: int) -> int:
    """Return Manhattan distance from a peak cell to the ground-truth cell."""
    if not isinstance(peak_cell, list) or len(peak_cell) != 2:
        return 999
    return abs(int(peak_cell[0]) - ground_truth_row) + abs(int(peak_cell[1]) - ground_truth_col)


def validate_ground_truth_cell(row: int, col: int) -> tuple[int, int]:
    """Validate a 4 x 4 heat-map ground-truth cell."""
    row_index = int(row)
    col_index = int(col)
    if not (0 <= row_index <= 3 and 0 <= col_index <= 3):
        raise ValueError("ground truth row and col must both be in the range 0..3")
    return row_index, col_index


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune improved RTI parameters against a known ground-truth cell")
    parser.add_argument("--input", required=True, help="Path to logger clean CSV file")
    parser.add_argument("--baseline", required=True, help="Path to baseline JSON file")
    parser.add_argument("--geometry", default="config/nodes.json", help="Path to geometry JSON file")
    parser.add_argument("--ground-truth-row", type=int, required=True, help="Ground-truth heat-map row, 0..3")
    parser.add_argument("--ground-truth-col", type=int, required=True, help="Ground-truth heat-map col, 0..3")
    parser.add_argument("--output-dir", required=True, help="Directory for tuning artifacts")
    parser.add_argument("--window-seconds", type=float, default=1.0, help="Preprocessing window size in seconds")
    parser.add_argument("--min-active-links", type=int, default=20, help="Minimum active links for VALID confidence")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = run_tuning(
        input_csv=args.input,
        baseline_json=args.baseline,
        geometry_json=args.geometry,
        ground_truth_row=args.ground_truth_row,
        ground_truth_col=args.ground_truth_col,
        output_dir=args.output_dir,
        window_seconds=args.window_seconds,
        min_active_links=args.min_active_links,
    )
    print(json.dumps({"best_config": summary["best_config"], "best_metrics": summary["best_metrics"]}, indent=2))


def _candidate_sort_key(candidate: dict[str, Any]) -> tuple[float, float, float, int, float]:
    metrics = candidate["metrics"]
    return (
        -float(metrics["exact_cell_accuracy"]),
        -float(metrics["close_cell_accuracy"]),
        float(metrics["mean_manhattan_distance_to_ground_truth"]),
        int(metrics["peak_cell_switch_count"]),
        float(metrics["average_temporal_heatmap_difference"]),
    )


def _highlight_ground_truth(axis: Any, row: int, col: int) -> None:
    axis.add_patch(
        plt.Rectangle(
            (int(col) - 0.5, int(row) - 0.5),
            1,
            1,
            fill=False,
            edgecolor="cyan",
            linewidth=2.0,
        )
    )


def _percent(count: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return 100.0 * count / total


def _mean(values: list[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values)) / len(values)


if __name__ == "__main__":
    main()
