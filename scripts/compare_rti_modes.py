#!/usr/bin/env python3
"""Compare basic and improved offline RTI replay modes."""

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
from scripts.run_replay import build_replay_frames, write_frames_jsonl


BASIC_MODE_CONFIG = {
    "delta_mode": DELTA_MODE_ABSOLUTE,
    "zscore_epsilon": 1.0,
    "smoothing_alpha": 0.0,
    "link_weighting": LINK_WEIGHTING_NONE,
    "link_weight_epsilon": 1.0,
    "weight_model": WEIGHT_MODEL_BINARY,
}

IMPROVED_MODE_CONFIG = {
    "delta_mode": DELTA_MODE_ZSCORE,
    "zscore_epsilon": 1.0,
    "smoothing_alpha": 0.6,
    "link_weighting": LINK_WEIGHTING_BASELINE_STD,
    "link_weight_epsilon": 1.0,
    "weight_model": WEIGHT_MODEL_GRADUAL,
}

METRIC_COLUMNS = [
    "frame_index",
    "window_start",
    "window_end",
    "basic_confidence",
    "improved_confidence",
    "basic_peak_cell",
    "improved_peak_cell",
    "basic_active_measurements",
    "improved_active_measurements",
    "basic_packet_count",
    "improved_packet_count",
    "basic_heatmap_max",
    "improved_heatmap_max",
    "basic_heatmap_sum",
    "improved_heatmap_sum",
    "basic_temporal_diff",
    "improved_temporal_diff",
]


def run_comparison(
    input_csv: str | Path,
    baseline_json: str | Path,
    geometry_json: str | Path,
    output_dir: str | Path,
    window_seconds: float = 1.0,
    min_active_links: int = 20,
    experiment_label: str = "",
    notes: str = "",
    ground_truth_row: int | None = None,
    ground_truth_col: int | None = None,
) -> dict[str, Any]:
    """Run basic and improved RTI replays and write comparison artifacts."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    basic_frames = build_replay_frames(
        input_csv,
        baseline_json,
        geometry_json,
        window_seconds=window_seconds,
        min_active_links=min_active_links,
        **BASIC_MODE_CONFIG,
    )
    improved_frames = build_replay_frames(
        input_csv,
        baseline_json,
        geometry_json,
        window_seconds=window_seconds,
        min_active_links=min_active_links,
        **IMPROVED_MODE_CONFIG,
    )

    basic_frames_path = output_path / "basic_frames.jsonl"
    improved_frames_path = output_path / "improved_frames.jsonl"
    metrics_path = output_path / "comparison_metrics.csv"
    summary_path = output_path / "comparison_summary.json"
    overview_path = output_path / "comparison_overview.png"

    write_frames_jsonl(basic_frames, basic_frames_path)
    write_frames_jsonl(improved_frames, improved_frames_path)

    metric_rows = build_metric_rows(basic_frames, improved_frames)
    write_metrics_csv(metric_rows, metrics_path)

    summary = build_summary(
        input_csv=input_csv,
        baseline_json=baseline_json,
        geometry_json=geometry_json,
        experiment_label=experiment_label,
        notes=notes,
        basic_frames=basic_frames,
        improved_frames=improved_frames,
        window_seconds=window_seconds,
        min_active_links=min_active_links,
        ground_truth_row=ground_truth_row,
        ground_truth_col=ground_truth_col,
    )
    summary["outputs"] = {
        "basic_frames": str(basic_frames_path),
        "improved_frames": str(improved_frames_path),
        "comparison_metrics": str(metrics_path),
        "comparison_summary": str(summary_path),
        "comparison_overview": str(overview_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_overview_png(
        basic_frames,
        improved_frames,
        overview_path,
        ground_truth_row=ground_truth_row,
        ground_truth_col=ground_truth_col,
    )
    return summary


def build_summary(
    input_csv: str | Path,
    baseline_json: str | Path,
    geometry_json: str | Path,
    experiment_label: str,
    notes: str,
    basic_frames: list[dict[str, Any]],
    improved_frames: list[dict[str, Any]],
    window_seconds: float,
    min_active_links: int,
    ground_truth_row: int | None = None,
    ground_truth_col: int | None = None,
) -> dict[str, Any]:
    """Build a JSON-serialisable comparison summary."""
    basic_stats = summarise_frames(basic_frames)
    improved_stats = summarise_frames(improved_frames)
    return {
        "input_csv": str(input_csv),
        "baseline": str(baseline_json),
        "geometry": str(geometry_json),
        "experiment_label": experiment_label,
        "notes": notes,
        "window_seconds": window_seconds,
        "min_active_links": min_active_links,
        "ground_truth_row": ground_truth_row,
        "ground_truth_col": ground_truth_col,
        "basic": basic_stats,
        "improved": improved_stats,
        "mode_configurations": {
            "basic": dict(BASIC_MODE_CONFIG),
            "improved": dict(IMPROVED_MODE_CONFIG),
        },
    }


def summarise_frames(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Return aggregate metrics for one replay mode."""
    confidence_counts = _confidence_counts(frames)
    active_counts = [float(frame.get("active_measurement_count", 0)) for frame in frames]
    packet_counts = [float(frame.get("packet_count", 0)) for frame in frames]
    return {
        "total_frames": len(frames),
        "valid_frame_count": confidence_counts["VALID"],
        "low_confidence_frame_count": confidence_counts["LOW_CONFIDENCE"],
        "average_active_directed_measurements": _mean(active_counts),
        "average_packet_count": _mean(packet_counts),
        "peak_cell_stability": peak_cell_stability(frames),
        "average_heatmap_temporal_difference": average_heatmap_temporal_difference(frames),
    }


def build_metric_rows(
    basic_frames: list[dict[str, Any]],
    improved_frames: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build one CSV metric row per frame index."""
    basic_diffs = temporal_diffs_by_frame(basic_frames)
    improved_diffs = temporal_diffs_by_frame(improved_frames)
    rows = []
    frame_count = max(len(basic_frames), len(improved_frames))
    for index in range(frame_count):
        basic = basic_frames[index] if index < len(basic_frames) else {}
        improved = improved_frames[index] if index < len(improved_frames) else {}
        rows.append(
            {
                "frame_index": index,
                "window_start": _first_present(basic.get("window_start_ts"), improved.get("window_start_ts")),
                "window_end": _first_present(basic.get("window_end_ts"), improved.get("window_end_ts")),
                "basic_confidence": basic.get("confidence", ""),
                "improved_confidence": improved.get("confidence", ""),
                "basic_peak_cell": _peak_cell_text(basic.get("peak_cell")),
                "improved_peak_cell": _peak_cell_text(improved.get("peak_cell")),
                "basic_active_measurements": basic.get("active_measurement_count", ""),
                "improved_active_measurements": improved.get("active_measurement_count", ""),
                "basic_packet_count": basic.get("packet_count", ""),
                "improved_packet_count": improved.get("packet_count", ""),
                "basic_heatmap_max": heatmap_max(basic.get("heatmap")),
                "improved_heatmap_max": heatmap_max(improved.get("heatmap")),
                "basic_heatmap_sum": heatmap_sum(basic.get("heatmap")),
                "improved_heatmap_sum": heatmap_sum(improved.get("heatmap")),
                "basic_temporal_diff": basic_diffs.get(index, ""),
                "improved_temporal_diff": improved_diffs.get(index, ""),
            }
        )
    return rows


def write_metrics_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write per-frame comparison metrics as CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_overview_png(
    basic_frames: list[dict[str, Any]],
    improved_frames: list[dict[str, Any]],
    output_path: str | Path,
    ground_truth_row: int | None = None,
    ground_truth_col: int | None = None,
) -> None:
    """Write a four-panel overview figure for report use."""
    basic_average = average_heatmap(basic_frames)
    improved_average = average_heatmap(improved_frames)
    basic_peak_counts = peak_cell_count_map(basic_frames, len(basic_average), len(basic_average[0]))
    improved_peak_counts = peak_cell_count_map(improved_frames, len(improved_average), len(improved_average[0]))

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    panels = [
        (axes[0][0], basic_average, "Basic average heatmap"),
        (axes[0][1], improved_average, "Improved average heatmap"),
        (axes[1][0], basic_peak_counts, "Basic peak-cell counts"),
        (axes[1][1], improved_peak_counts, "Improved peak-cell counts"),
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


def peak_cell_stability(frames: list[dict[str, Any]]) -> float:
    """Return percentage of VALID frames whose peak matches the previous VALID frame."""
    previous_peak = None
    comparisons = 0
    matches = 0
    for frame in frames:
        if frame.get("confidence") != "VALID":
            continue
        peak_cell = frame.get("peak_cell")
        if previous_peak is not None:
            comparisons += 1
            if peak_cell == previous_peak:
                matches += 1
        previous_peak = peak_cell
    if comparisons == 0:
        return 0.0
    return 100.0 * matches / comparisons


def average_heatmap_temporal_difference(frames: list[dict[str, Any]]) -> float:
    """Return mean absolute difference between consecutive VALID heat maps."""
    diffs = [value for value in temporal_diffs_by_frame(frames).values() if value != ""]
    return _mean([float(value) for value in diffs])


def temporal_diffs_by_frame(frames: list[dict[str, Any]]) -> dict[int, float | str]:
    """Return per-frame temporal differences against the previous VALID heat map."""
    previous_heatmap = None
    diffs: dict[int, float | str] = {}
    for index, frame in enumerate(frames):
        if frame.get("confidence") != "VALID":
            diffs[index] = ""
            continue
        heatmap = frame.get("heatmap")
        if previous_heatmap is None:
            diffs[index] = ""
        else:
            diffs[index] = mean_absolute_heatmap_difference(previous_heatmap, heatmap)
        previous_heatmap = heatmap
    return diffs


def mean_absolute_heatmap_difference(first: Any, second: Any) -> float:
    """Return the mean absolute difference between two heat maps."""
    first_values = _flat_heatmap(first)
    second_values = _flat_heatmap(second)
    if not first_values or len(first_values) != len(second_values):
        return 0.0
    return sum(abs(a - b) for a, b in zip(first_values, second_values)) / len(first_values)


def average_heatmap(frames: list[dict[str, Any]]) -> list[list[float]]:
    """Return the average VALID heat map, or a zero 4 x 4 heat map if none exist."""
    valid_heatmaps = [frame.get("heatmap") for frame in frames if frame.get("confidence") == "VALID"]
    valid_heatmaps = [heatmap for heatmap in valid_heatmaps if _is_rectangular_heatmap(heatmap)]
    if not valid_heatmaps:
        return _zero_heatmap(4, 4)

    rows = len(valid_heatmaps[0])
    cols = len(valid_heatmaps[0][0])
    totals = _zero_heatmap(rows, cols)
    for heatmap in valid_heatmaps:
        for row_index, row in enumerate(heatmap):
            for col_index, value in enumerate(row):
                totals[row_index][col_index] += float(value)

    count = float(len(valid_heatmaps))
    return [[value / count for value in row] for row in totals]


def peak_cell_count_map(frames: list[dict[str, Any]], rows: int = 4, cols: int = 4) -> list[list[float]]:
    """Return a grid of VALID-frame peak-cell counts."""
    counts = _zero_heatmap(rows, cols)
    for frame in frames:
        if frame.get("confidence") != "VALID":
            continue
        peak_cell = frame.get("peak_cell")
        if not _valid_peak_cell(peak_cell, rows, cols):
            continue
        row, col = int(peak_cell[0]), int(peak_cell[1])
        counts[row][col] += 1.0
    return counts


def heatmap_max(heatmap: Any) -> float | str:
    values = _flat_heatmap(heatmap)
    return max(values) if values else ""


def heatmap_sum(heatmap: Any) -> float | str:
    values = _flat_heatmap(heatmap)
    return sum(values) if values else ""


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare basic and improved offline RTI replay modes")
    parser.add_argument("--input", required=True, help="Path to logger clean CSV file")
    parser.add_argument("--baseline", required=True, help="Path to baseline JSON file")
    parser.add_argument("--geometry", default="config/nodes.json", help="Path to geometry JSON file")
    parser.add_argument("--output-dir", required=True, help="Directory for comparison artifacts")
    parser.add_argument("--window-seconds", type=float, default=1.0, help="Preprocessing window size in seconds")
    parser.add_argument("--min-active-links", type=int, default=20, help="Minimum active links for VALID confidence")
    parser.add_argument("--experiment-label", default="", help="Short label for this comparison run")
    parser.add_argument("--notes", default="", help="Optional notes stored in comparison_summary.json")
    parser.add_argument("--ground-truth-row", type=int, default=None, help="Optional ground-truth row for plot highlight")
    parser.add_argument("--ground-truth-col", type=int, default=None, help="Optional ground-truth col for plot highlight")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    run_comparison(
        input_csv=args.input,
        baseline_json=args.baseline,
        geometry_json=args.geometry,
        output_dir=args.output_dir,
        window_seconds=args.window_seconds,
        min_active_links=args.min_active_links,
        experiment_label=args.experiment_label,
        notes=args.notes,
        ground_truth_row=args.ground_truth_row,
        ground_truth_col=args.ground_truth_col,
    )


def _confidence_counts(frames: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "VALID": sum(1 for frame in frames if frame.get("confidence") == "VALID"),
        "LOW_CONFIDENCE": sum(1 for frame in frames if frame.get("confidence") == "LOW_CONFIDENCE"),
    }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _flat_heatmap(heatmap: Any) -> list[float]:
    if not _is_rectangular_heatmap(heatmap):
        return []
    return [float(value) for row in heatmap for value in row]


def _is_rectangular_heatmap(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    row_length = None
    for row in value:
        if not isinstance(row, list) or not row:
            return False
        if row_length is None:
            row_length = len(row)
        elif len(row) != row_length:
            return False
    return True


def _zero_heatmap(rows: int, cols: int) -> list[list[float]]:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _valid_peak_cell(peak_cell: Any, rows: int, cols: int) -> bool:
    if not isinstance(peak_cell, list) or len(peak_cell) != 2:
        return False
    row, col = int(peak_cell[0]), int(peak_cell[1])
    return 0 <= row < rows and 0 <= col < cols


def _highlight_ground_truth(axis: Any, row: int | None, col: int | None) -> None:
    if row is None or col is None:
        return
    try:
        row_index = int(row)
        col_index = int(col)
    except (TypeError, ValueError):
        return
    axis.add_patch(
        plt.Rectangle(
            (col_index - 0.5, row_index - 0.5),
            1,
            1,
            fill=False,
            edgecolor="cyan",
            linewidth=2.0,
        )
    )


def _peak_cell_text(peak_cell: Any) -> str:
    if not isinstance(peak_cell, list) or len(peak_cell) != 2:
        return ""
    return f"{peak_cell[0]},{peak_cell[1]}"


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return ""


if __name__ == "__main__":
    main()
