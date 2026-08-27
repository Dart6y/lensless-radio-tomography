#!/usr/bin/env python3
"""Evaluate optional RTI centroid and hybrid display diagnostics on static sessions."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from host.ml.cell_mapping import cell_to_row_col
from host.ml.features import parse_bool
from host.ml.localisation_stability import apply_hybrid_location_confidence
from host.processing.heatmap_diagnostics import apply_blob_diagnostics
from scripts.run_replay import build_replay_frames


OUTPUT_COLUMNS = [
    "Method",
    "Exact count",
    "Adjacent count",
    "Incorrect count",
    "Hidden uncertain count",
    "Displayed coverage",
    "Dot displayed count",
    "High confidence count",
    "Medium confidence count",
    "Low confidence count",
    "Possible people count distribution",
]


def load_static_sessions(manifest: str | Path) -> list[dict[str, Any]]:
    """Load audited occupied sessions while preserving folder-encoded row/col labels."""
    with Path(manifest).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sessions = [
        {
            "session_id": row["session_id"],
            "clean_csv": row["clean_csv"],
            "ground_truth_cell": int(row["cell"]),
            "ground_truth_row": int(row["row"]),
            "ground_truth_col": int(row["col"]),
        }
        for row in rows
        if row.get("label") == "OCCUPIED" and (row.get("quality_status") or "OK") == "OK"
    ]
    if not sessions:
        raise ValueError("Manifest does not contain audited OK OCCUPIED static-cell sessions")
    return sessions


def evaluate_hybrid_location(
    manifest: str | Path,
    baseline: str | Path,
    geometry: str | Path,
    model_dir: str | Path,
    output_dir: str | Path,
    window_seconds: float = 2.0,
    min_active_links: int = 20,
    ml_min_presence_proba: float = 0.90,
    rti_dot_threshold: float = 0.60,
    rti_dot_min_peak: float = 0.20,
    hybrid_min_location_proba: float = 0.60,
    hybrid_min_proba_gap: float = 0.10,
    hybrid_max_ml_rti_distance: float = 1.0,
    enable_blob_count: bool = False,
    blob_threshold: float = 0.60,
    blob_min_separation: float = 1.0,
    blob_min_confidence: float = 0.40,
) -> dict[str, Any]:
    """Replay labelled sessions and write report-ready display comparison outputs."""
    sessions = load_static_sessions(manifest)
    all_frames = []
    for session in sessions:
        frames = build_replay_frames(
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
            ml_min_presence_proba=ml_min_presence_proba,
            display_status_source="ml",
            rti_dot_threshold=rti_dot_threshold,
            rti_dot_min_peak=rti_dot_min_peak,
        )
        for frame in frames:
            frame["_ground_truth_cell"] = session["ground_truth_cell"]
            frame["_ground_truth_row"] = session["ground_truth_row"]
            frame["_ground_truth_col"] = session["ground_truth_col"]
            apply_blob_diagnostics(
                frame,
                enabled=enable_blob_count,
                blob_threshold=blob_threshold,
                blob_min_separation=blob_min_separation,
                blob_min_confidence=blob_min_confidence,
            )
            all_frames.append(frame)

    hybrid_frames = []
    for original_frame in all_frames:
        frame = copy.deepcopy(original_frame)
        apply_hybrid_location_confidence(
            frame,
            enabled=True,
            min_location_proba=hybrid_min_location_proba,
            min_proba_gap=hybrid_min_proba_gap,
            max_ml_rti_distance=hybrid_max_ml_rti_distance,
        )
        hybrid_frames.append(frame)

    rows = [
        evaluate_display_method("Old displayed ML cell behaviour", all_frames, _legacy_ml_coordinate),
        evaluate_display_method("RTI peak behaviour", all_frames, _rti_peak_coordinate),
        evaluate_display_method("RTI centroid black dot behaviour", all_frames, _rti_centroid_coordinate),
        evaluate_display_method("Hybrid confidence gated behaviour", hybrid_frames, _hybrid_ml_coordinate),
    ]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    table_path = output_path / "table_hybrid_location_confidence.csv"
    image_path = output_path / "table_hybrid_location_confidence.png"
    summary_path = output_path / "hybrid_location_confidence_summary.json"
    table = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    table.to_csv(table_path, index=False)
    render_table(table, image_path)
    summary = {
        "scope": "audited OK static occupied-cell sessions",
        "session_count": len(sessions),
        "frame_count": len(all_frames),
        "important_limitation": (
            "These are corrected static-session display diagnostics, not independent-session localisation "
            "generalisation metrics and not validated people-counting metrics."
        ),
        "ground_truth_source": "Manifest row/col values inferred from folder-encoded _rX_cY_ tokens.",
        "mapping_warning": (
            "Cell 4 and Cell 13 currently share manifest coordinate row 0, col 3. "
            "This should be checked against the physical recording notes before making spatial claims."
        ),
        "parameters": {
            "window_seconds": window_seconds,
            "min_active_links": min_active_links,
            "ml_min_presence_proba": ml_min_presence_proba,
            "rti_dot_threshold": rti_dot_threshold,
            "rti_dot_min_peak": rti_dot_min_peak,
            "hybrid_min_location_proba": hybrid_min_location_proba,
            "hybrid_min_proba_gap": hybrid_min_proba_gap,
            "hybrid_max_ml_rti_distance": hybrid_max_ml_rti_distance,
            "enable_blob_count": enable_blob_count,
            "blob_threshold": blob_threshold,
            "blob_min_separation": blob_min_separation,
            "blob_min_confidence": blob_min_confidence,
        },
        "methods": rows,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_display_method(
    method: str,
    frames: list[dict[str, Any]],
    coordinate_getter: Callable[[dict[str, Any]], tuple[float, float] | None],
) -> dict[str, Any]:
    """Calculate exact, adjacent, hidden, and confidence counts for one display method."""
    exact = 0
    adjacent = 0
    displayed = 0
    for frame in frames:
        coordinate = coordinate_getter(frame)
        if coordinate is None:
            continue
        displayed += 1
        distance = _manhattan_coordinate_distance(
            coordinate,
            (float(frame["_ground_truth_row"]), float(frame["_ground_truth_col"])),
        )
        if distance < 0.5:
            exact += 1
        if distance <= 1.0:
            adjacent += 1
    total = len(frames)
    confidence_counts = Counter(str(frame.get("location_confidence_level")) for frame in frames)
    blob_counts = Counter(int(frame.get("possible_people_count", 0)) for frame in frames)
    return {
        "Method": method,
        "Exact count": exact,
        "Adjacent count": adjacent,
        "Incorrect count": displayed - adjacent,
        "Hidden uncertain count": total - displayed,
        "Displayed coverage": f"{(100.0 * displayed / total) if total else 0.0:.2f}%",
        "Dot displayed count": displayed if "centroid" in method.lower() else 0,
        "High confidence count": confidence_counts.get("HIGH", 0),
        "Medium confidence count": confidence_counts.get("MEDIUM", 0),
        "Low confidence count": confidence_counts.get("LOW", 0),
        "Possible people count distribution": json.dumps(dict(sorted(blob_counts.items()))),
    }


def render_table(table: pd.DataFrame, output_path: str | Path) -> None:
    """Render a compact report-ready PNG table."""
    display_table = table.copy()
    display_table["Method"] = display_table["Method"].replace(
        {
            "Old displayed ML cell behaviour": "Old displayed ML\ncell behaviour",
            "RTI centroid black dot behaviour": "RTI centroid black\ndot behaviour",
            "Hybrid confidence gated behaviour": "Hybrid confidence\ngated behaviour",
        }
    )
    display_table.columns = [
        "Method",
        "Exact\ncount",
        "Adjacent\ncount",
        "Incorrect\ncount",
        "Hidden uncertain\ncount",
        "Displayed\ncoverage",
        "Dot displayed\ncount",
        "High confidence\ncount",
        "Medium confidence\ncount",
        "Low confidence\ncount",
        "Possible people count\ndistribution",
    ]
    fig, ax = plt.subplots(figsize=(20.0, 4.8))
    ax.axis("off")
    plotted = ax.table(
        cellText=display_table.values,
        colLabels=display_table.columns,
        cellLoc="center",
        loc="center",
        colWidths=[0.15, 0.07, 0.08, 0.08, 0.10, 0.09, 0.08, 0.08, 0.09, 0.08, 0.10],
    )
    plotted.auto_set_font_size(False)
    plotted.set_fontsize(7.5)
    plotted.scale(1.0, 2.0)
    for (row, _col), cell in plotted.get_celld().items():
        if row == 0:
            cell.set_facecolor("#24557f")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#edf3f7")
    ax.set_title("Hybrid RTI and ML Location Display Diagnostics", fontsize=15, fontweight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _legacy_ml_coordinate(frame: dict[str, Any]) -> tuple[float, float] | None:
    cell = frame.get("ml_predicted_cell")
    if cell in (None, "") or not frame.get("ml_cell_displayed"):
        return None
    row, col = cell_to_row_col(cell)
    return float(row), float(col)


def _hybrid_ml_coordinate(frame: dict[str, Any]) -> tuple[float, float] | None:
    return _legacy_ml_coordinate(frame)


def _rti_peak_coordinate(frame: dict[str, Any]) -> tuple[float, float] | None:
    if frame.get("confidence") != "VALID" or frame.get("final_room_status") != "OCCUPIED":
        return None
    try:
        row, col = frame.get("peak_cell")
        return float(row), float(col)
    except (TypeError, ValueError):
        return None


def _rti_centroid_coordinate(frame: dict[str, Any]) -> tuple[float, float] | None:
    if not frame.get("rti_centroid_valid"):
        return None
    try:
        return float(frame["rti_centroid_row"]), float(frame["rti_centroid_col"])
    except (KeyError, TypeError, ValueError):
        return None


def _manhattan_coordinate_distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate optional RTI centroid and hybrid location display diagnostics.")
    parser.add_argument("--manifest", default="data/ml/ml_manifest_spunnn_draft.csv")
    parser.add_argument("--baseline", default="data/baseline/spunnn_6node_baseline.json")
    parser.add_argument("--geometry", default="config/nodes.json")
    parser.add_argument("--model-dir", default="data/ml/models_improved_session_balanced")
    parser.add_argument("--output-dir", default="data/report/ml_section_7_9")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--min-active-links", type=int, default=20)
    parser.add_argument("--ml-min-presence-proba", type=float, default=0.90)
    parser.add_argument("--rti-dot-threshold", type=float, default=0.60)
    parser.add_argument("--rti-dot-min-peak", type=float, default=0.20)
    parser.add_argument("--hybrid-min-location-proba", type=float, default=0.60)
    parser.add_argument("--hybrid-min-proba-gap", type=float, default=0.10)
    parser.add_argument("--hybrid-max-ml-rti-distance", type=float, default=1.0)
    parser.add_argument("--enable-blob-count", type=parse_bool, default=False)
    parser.add_argument("--blob-threshold", type=float, default=0.60)
    parser.add_argument("--blob-min-separation", type=float, default=1.0)
    parser.add_argument("--blob-min-confidence", type=float, default=0.40)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = evaluate_hybrid_location(
        manifest=args.manifest,
        baseline=args.baseline,
        geometry=args.geometry,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        window_seconds=args.window_seconds,
        min_active_links=args.min_active_links,
        ml_min_presence_proba=args.ml_min_presence_proba,
        rti_dot_threshold=args.rti_dot_threshold,
        rti_dot_min_peak=args.rti_dot_min_peak,
        hybrid_min_location_proba=args.hybrid_min_location_proba,
        hybrid_min_proba_gap=args.hybrid_min_proba_gap,
        hybrid_max_ml_rti_distance=args.hybrid_max_ml_rti_distance,
        enable_blob_count=args.enable_blob_count,
        blob_threshold=args.blob_threshold,
        blob_min_separation=args.blob_min_separation,
        blob_min_confidence=args.blob_min_confidence,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
