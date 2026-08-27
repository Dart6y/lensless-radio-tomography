"""Build a windowed ML dataset from labelled clean CSV sessions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.ml.features import (
    AGGREGATE_FEATURE_COLUMNS,
    DELTA_FEATURE_COLUMNS,
    HEATMAP_FEATURE_COLUMNS,
    LINK_WINDOW_STAT_FEATURE_COLUMNS,
    MISSING_FEATURE_COLUMNS,
    build_dataset_rows,
    load_manifest,
    parse_bool,
    write_dataset_csv,
)
from host.ml.rti_features import build_rti_feature_config
from host.processing.baseline import load_baseline
from host.processing.geometry import load_geometry_config


def build_ml_dataset(
    manifest: str | Path,
    baseline: str | Path,
    output: str | Path,
    geometry: str | Path = "config/nodes.json",
    window_seconds: float = 2.0,
    window_step_seconds: float | None = None,
    min_active_links: int = 20,
    delta_mode: str = "zscore",
    zscore_epsilon: float = 1.0,
    trim_start_seconds: float = 10.0,
    trim_end_seconds: float = 10.0,
    include_heatmap_features: bool = False,
    include_link_window_stats: bool = False,
    include_suspicious: bool = False,
    smoothing_alpha: float = 0.0,
    link_weighting: str = "none",
    link_weight_epsilon: float = 1.0,
    weight_model: str = "binary",
    ellipse_lambda: float = 0.3,
) -> list[dict[str, object]]:
    """Build and write ML dataset rows."""
    manifest_rows = load_manifest(manifest)
    selected_rows, skipped_rows = select_manifest_rows(manifest_rows, include_suspicious=include_suspicious)
    if not Path(baseline).exists():
        available = sorted(str(path) for path in Path("data/baseline").glob("*.json"))
        available_text = ", ".join(available) if available else "none found"
        raise FileNotFoundError(f"Baseline JSON not found: {baseline}. Available baseline JSON files: {available_text}")
    baseline_data = load_baseline(baseline)
    geometry_config = load_geometry_config(geometry) if include_heatmap_features else None
    rti_feature_config = build_rti_feature_config(
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        smoothing_alpha=smoothing_alpha,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
        weight_model=weight_model,
        ellipse_lambda=ellipse_lambda,
    )
    rows = build_dataset_rows(
        selected_rows,
        baseline_data,
        geometry=geometry_config,
        window_seconds=window_seconds,
        window_step_seconds=window_step_seconds,
        min_active_links=min_active_links,
        include_heatmap_features=include_heatmap_features,
        include_link_window_stats=include_link_window_stats,
        trim_start_seconds=trim_start_seconds,
        trim_end_seconds=trim_end_seconds,
        **rti_feature_config,
    )
    write_dataset_csv(
        rows,
        output,
        include_heatmap_features=include_heatmap_features,
        include_link_window_stats=include_link_window_stats,
    )
    write_dataset_summary(
        rows,
        output,
        selected_rows,
        skipped_rows,
        window_seconds=window_seconds,
        window_step_seconds=window_step_seconds,
        trim_start_seconds=trim_start_seconds,
        trim_end_seconds=trim_end_seconds,
        min_active_links=min_active_links,
        include_heatmap_features=include_heatmap_features,
        include_link_window_stats=include_link_window_stats,
        include_suspicious=include_suspicious,
        rti_feature_config=rti_feature_config,
    )
    return rows


def select_manifest_rows(
    manifest_rows: list[dict[str, str]],
    include_suspicious: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Select manifest rows, excluding suspicious sessions unless requested."""
    selected = []
    skipped = []
    for row in manifest_rows:
        quality_status = (row.get("quality_status") or "OK").upper()
        if quality_status == "SUSPICIOUS" and not include_suspicious:
            skipped.append({**row, "skip_reason": "quality_status=SUSPICIOUS"})
        else:
            selected.append(row)
    return selected, skipped


def write_dataset_summary(
    rows: list[dict[str, Any]],
    output: str | Path,
    selected_manifest_rows: list[dict[str, str]],
    skipped_manifest_rows: list[dict[str, str]],
    window_seconds: float,
    window_step_seconds: float | None,
    trim_start_seconds: float,
    trim_end_seconds: float,
    min_active_links: int,
    include_heatmap_features: bool,
    include_link_window_stats: bool,
    include_suspicious: bool,
    rti_feature_config: dict[str, Any],
) -> dict[str, Any]:
    """Write a sidecar JSON summary for the generated ML dataset."""
    output_path = Path(output)
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    rows_by_label = _counts(row.get("label_binary", "") for row in rows)
    rows_by_cell = _counts(str(row.get("label_cell", "")) for row in rows if row.get("label_cell") not in ("", None))
    sessions_used = sorted({str(row.get("session_id", "")) for row in rows if row.get("session_id")})
    selected_session_ids = {row.get("session_id", "") for row in selected_manifest_rows}
    sessions_with_rows = set(sessions_used)
    no_row_sessions = sorted(session_id for session_id in selected_session_ids if session_id and session_id not in sessions_with_rows)
    suspicious_skipped = [row.get("session_id", "") for row in skipped_manifest_rows if row.get("quality_status") == "SUSPICIOUS"]
    feature_column_count = (
        1
        + len(AGGREGATE_FEATURE_COLUMNS)
        + len(DELTA_FEATURE_COLUMNS)
        + len(MISSING_FEATURE_COLUMNS)
        + (len(LINK_WINDOW_STAT_FEATURE_COLUMNS) if include_link_window_stats else 0)
        + (len(HEATMAP_FEATURE_COLUMNS) if include_heatmap_features else 0)
    )
    warnings = []
    if suspicious_skipped:
        warnings.append(f"Skipped {len(suspicious_skipped)} suspicious manifest rows by default")
    if no_row_sessions:
        warnings.append(f"{len(no_row_sessions)} selected sessions produced no windows after trimming")
    if include_suspicious:
        warnings.append("Suspicious sessions were explicitly included")

    summary = {
        "total_rows": len(rows),
        "rows_by_label_binary": rows_by_label,
        "rows_by_label_cell": rows_by_cell,
        "sessions_used": sessions_used,
        "sessions_skipped": skipped_manifest_rows + [{"session_id": session_id, "skip_reason": "no rows after trimming"} for session_id in no_row_sessions],
        "suspicious_sessions_skipped": suspicious_skipped,
        "feature_column_count": feature_column_count,
        "window_seconds": float(window_seconds),
        "window_step_seconds": None if window_step_seconds is None else float(window_step_seconds),
        "trim_start_seconds": float(trim_start_seconds),
        "trim_end_seconds": float(trim_end_seconds),
        "min_active_links": int(min_active_links),
        "include_link_window_stats": bool(include_link_window_stats),
        "low_active_window_count": sum(1 for row in rows if row.get("confidence") == "LOW_CONFIDENCE"),
        "dataset_warnings": warnings,
        "rti_feature_config": rti_feature_config,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an ML dataset from labelled clean CSV RTI sessions.")
    parser.add_argument("--manifest", required=True, help="Path to ML manifest CSV.")
    parser.add_argument("--baseline", required=True, help="Path to baseline JSON.")
    parser.add_argument("--output", required=True, help="Output dataset CSV path.")
    parser.add_argument("--geometry", default="config/nodes.json", help="Geometry JSON used for optional heatmap features.")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--window-step-seconds", type=float)
    parser.add_argument("--min-active-links", type=int, default=20)
    parser.add_argument("--delta-mode", choices=["absolute", "zscore"], default="zscore")
    parser.add_argument("--zscore-epsilon", type=float, default=1.0)
    parser.add_argument("--trim-start-seconds", type=float, default=10.0)
    parser.add_argument("--trim-end-seconds", type=float, default=10.0)
    parser.add_argument(
        "--include-heatmap-features",
        nargs="?",
        const=True,
        type=parse_bool,
        default=False,
        help="Whether to append heatmap_0_0..heatmap_3_3 features.",
    )
    parser.add_argument(
        "--include-link-window-stats",
        nargs="?",
        const=True,
        type=parse_bool,
        default=False,
        help="Whether to append detailed per-link RSSI statistics for each window.",
    )
    parser.add_argument("--include-suspicious", action="store_true", help="Include manifest rows marked SUSPICIOUS")
    parser.add_argument("--smoothing-alpha", type=float, default=0.0)
    parser.add_argument("--link-weighting", choices=["none", "baseline_std"], default="none")
    parser.add_argument("--link-weight-epsilon", type=float, default=1.0)
    parser.add_argument("--weight-model", choices=["binary", "gradual"], default="binary")
    parser.add_argument("--ellipse-lambda", type=float, default=0.3)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    rows = build_ml_dataset(
        manifest=args.manifest,
        baseline=args.baseline,
        output=args.output,
        geometry=args.geometry,
        window_seconds=args.window_seconds,
        window_step_seconds=args.window_step_seconds,
        min_active_links=args.min_active_links,
        delta_mode=args.delta_mode,
        zscore_epsilon=args.zscore_epsilon,
        trim_start_seconds=args.trim_start_seconds,
        trim_end_seconds=args.trim_end_seconds,
        include_heatmap_features=args.include_heatmap_features,
        include_link_window_stats=args.include_link_window_stats,
        include_suspicious=args.include_suspicious,
        smoothing_alpha=args.smoothing_alpha,
        link_weighting=args.link_weighting,
        link_weight_epsilon=args.link_weight_epsilon,
        weight_model=args.weight_model,
        ellipse_lambda=args.ellipse_lambda,
    )
    print(f"Wrote {len(rows)} ML dataset rows to {args.output}")
    print(f"Wrote summary to {Path(args.output).with_name(f'{Path(args.output).stem}_summary.json')}")


if __name__ == "__main__":
    main()
