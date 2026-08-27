"""Analyse official blob replay recordings for report-ready localisation evidence."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_replay import build_replay_frames, write_frames_jsonl


BASELINE = ROOT / "data" / "baseline" / "baseline_nodes6_20260604_live.json"
GEOMETRY = ROOT / "config" / "nodes.json"
MODEL_DIR = ROOT / "data" / "ml" / "models_nodes6_20260604_presence_calibrated"
FRAME_DIR = ROOT / "data" / "frames" / "official_blob_eval"
REPORT_DIR = ROOT / "data" / "report" / "official_blob_eval"
CELLS = [
    (1, 0, 0),
    (2, 1, 0),
    (3, 2, 0),
    (4, 3, 0),
    (5, 0, 1),
    (6, 1, 1),
    (7, 2, 1),
    (8, 3, 1),
    (9, 0, 2),
    (10, 1, 2),
    (11, 2, 2),
    (12, 3, 2),
    (13, 0, 3),
    (14, 1, 3),
    (15, 2, 3),
    (16, 3, 3),
]
PALETTE = {
    "background": "#FAF7FF",
    "light": "#F3E8FF",
    "medium": "#C4B5FD",
    "dark": "#5B21B6",
    "border": "#DDD6FE",
    "text": "#1F2937",
    "white": "#FFFFFF",
}


def cell_from_row_col(row: int, col: int) -> int:
    return int(col) * 4 + int(row) + 1


def fmt_rate(value: Any) -> str:
    return f"{100.0 * float(value):.2f}%"


def find_selected_csv(folder: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    """Select the longest clean CSV under one official recording folder."""
    if not folder.exists():
        return None, [], "missing_folder"
    candidates = sorted(folder.glob("**/processed/clean_*.csv"))
    if not candidates:
        return None, [], "missing_clean_csv"
    ranked = []
    for path in candidates:
        rows = 0
        first = None
        last = None
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for record in reader:
                rows += 1
                try:
                    timestamp = float(record.get("pc_time_unix") or 0.0)
                except (TypeError, ValueError):
                    timestamp = None
                if timestamp is not None:
                    if first is None:
                        first = timestamp
                    last = timestamp
        duration = 0.0 if first is None or last is None else max(0.0, last - first)
        ranked.append({"path": path, "rows": rows, "duration_seconds": duration})
    ranked.sort(key=lambda item: (item["rows"], item["duration_seconds"], str(item["path"])), reverse=True)
    return ranked[0], ranked, ""


def prediction_from_frame(frame: dict[str, Any]) -> tuple[int | None, int | None, int | None, str]:
    """Return preferred displayed/blob prediction, then ML fallback."""
    if frame.get("display_blob_valid"):
        try:
            row = int(round(float(frame["display_blob_row"])))
            col = int(round(float(frame["display_blob_col"])))
            if 0 <= row <= 3 and 0 <= col <= 3:
                return row, col, cell_from_row_col(row, col), "display_blob"
        except (KeyError, TypeError, ValueError):
            pass
    try:
        row = int(frame.get("ml_predicted_row"))
        col = int(frame.get("ml_predicted_col"))
        if 0 <= row <= 3 and 0 <= col <= 3:
            return row, col, cell_from_row_col(row, col), "ml_predicted_cell"
    except (TypeError, ValueError):
        pass
    return None, None, None, "none"


def render_table(
    table_data: pd.DataFrame,
    output_path: Path,
    title: str,
    figsize: tuple[float, float],
    col_widths: list[float] | None = None,
    font_size: float = 8.5,
    row_scale: float = 1.45,
    display_columns: list[str] | None = None,
) -> None:
    display_data = table_data.copy() if display_columns is None else table_data[display_columns].copy()
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(PALETTE["background"])
    ax.set_facecolor(PALETTE["background"])
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", color=PALETTE["dark"], pad=14)
    table = ax.table(
        cellText=display_data.values,
        colLabels=display_data.columns,
        cellLoc="center",
        colLoc="center",
        colWidths=col_widths,
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, row_scale)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(PALETTE["border"])
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor(PALETTE["medium"])
            cell.get_text().set_color(PALETTE["dark"])
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor(PALETTE["light"] if row % 2 else PALETTE["white"])
            cell.get_text().set_color(PALETTE["text"])
        if column == 0 and row > 0:
            cell.get_text().set_ha("left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["background"])
    plt.close(fig)


def replay_cell(cell: int, truth_row: int, truth_col: int, clean_csv: Path, frame_jsonl: Path) -> list[dict[str, Any]]:
    frames = build_replay_frames(
        input_csv=clean_csv,
        baseline_json=BASELINE,
        geometry_json=GEOMETRY,
        window_seconds=2.0,
        min_active_links=20,
        delta_mode="zscore",
        zscore_epsilon=1.0,
        smoothing_alpha=0.6,
        link_weighting="baseline_std",
        link_weight_epsilon=1.0,
        weight_model="gradual",
        ellipse_lambda=0.5,
        enable_ml=True,
        ml_model_dir=MODEL_DIR,
        ml_min_presence_proba=0.75,
        ml_cell_smoothing_window=7,
        ml_min_location_proba=0.30,
        ml_require_rti_consistency=False,
        display_status_source="ml",
        display_heatmap_mode="ml_blob",
        clear_empty_heatmap=True,
    )
    write_frames_jsonl(frames, frame_jsonl)
    return frames


def replay_command(clean_csv: Path, frame_jsonl: Path) -> str:
    return (
        f".\\.venv\\Scripts\\python.exe scripts\\run_replay.py --input {clean_csv.relative_to(ROOT)} "
        "--baseline data\\baseline\\baseline_nodes6_20260604_live.json --geometry config\\nodes.json "
        f"--output {frame_jsonl.relative_to(ROOT)} --window-seconds 2.0 --min-active-links 20 "
        "--delta-mode zscore --zscore-epsilon 1.0 --smoothing-alpha 0.6 --link-weighting baseline_std "
        "--link-weight-epsilon 1.0 --weight-model gradual --ellipse-lambda 0.5 --enable-ml "
        "--ml-model-dir data\\ml\\models_nodes6_20260604_presence_calibrated --ml-min-presence-proba 0.75 "
        "--ml-cell-smoothing-window 7 --ml-min-location-proba 0.30 --ml-require-rti-consistency false "
        "--display-status-source ml --display-heatmap-mode ml_blob --clear-empty-heatmap --show-rti-dot false "
        "--hide-ml-outline-in-blob-mode true --hide-rti-dot-in-blob-mode true"
    )


def analyse_frames(
    frames: list[dict[str, Any]],
    cell: int,
    truth_row: int,
    truth_col: int,
    clean_csv: Path,
    selected: dict[str, Any],
    frame_jsonl: Path,
    confusion: dict[int, Counter],
) -> dict[str, Any]:
    predicted_cells = []
    source_counts: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    distances = []
    valid_frames = occupied_frames = empty_frames = low_confidence_frames = prediction_frames = 0
    for frame in frames:
        status = str(frame.get("final_room_status", frame.get("room_status", "UNKNOWN")))
        if frame.get("confidence") == "VALID":
            valid_frames += 1
        if status == "OCCUPIED":
            occupied_frames += 1
        elif status == "EMPTY":
            empty_frames += 1
        elif status == "LOW_CONFIDENCE":
            low_confidence_frames += 1

        pred_row, pred_col, pred_cell, source = prediction_from_frame(frame)
        source_counts[source] += 1
        if pred_cell is None:
            counts["no_prediction"] += 1
            confusion[cell]["NO_PREDICTION"] += 1
            continue

        predicted_cells.append(pred_cell)
        prediction_frames += 1
        distance = abs(pred_row - truth_row) + abs(pred_col - truth_col)
        distances.append(distance)
        confusion[cell][pred_cell] += 1
        if distance == 0:
            counts["exact"] += 1
        elif distance == 1:
            counts["adjacent"] += 1
        else:
            counts["wrong"] += 1

    total = len(frames)
    most_common_pred = None
    majority_category = "no_prediction"
    if predicted_cells:
        most_common_pred = Counter(predicted_cells).most_common(1)[0][0]
        pred_row = (most_common_pred - 1) % 4
        pred_col = (most_common_pred - 1) // 4
        majority_distance = abs(pred_row - truth_row) + abs(pred_col - truth_col)
        if majority_distance == 0:
            majority_category = "exact"
        elif majority_distance == 1:
            majority_category = "adjacent"
        else:
            majority_category = "wrong"
    mean_distance = sum(distances) / len(distances) if distances else None
    return {
        "cell": cell,
        "truth_row": truth_row,
        "truth_col": truth_col,
        "source_csv": str(clean_csv.relative_to(ROOT)),
        "frame_jsonl": str(frame_jsonl.relative_to(ROOT)),
        "clean_csv_rows": selected["rows"],
        "clean_csv_duration_seconds": round(selected["duration_seconds"], 1),
        "total_frames": total,
        "valid_frames": valid_frames,
        "occupied_frames": occupied_frames,
        "empty_frames": empty_frames,
        "low_confidence_frames": low_confidence_frames,
        "frames_with_prediction": prediction_frames,
        "most_common_predicted_cell": "" if most_common_pred is None else most_common_pred,
        "majority_category": majority_category,
        "exact_frame_count": counts["exact"],
        "exact_frame_rate": counts["exact"] / total if total else 0.0,
        "adjacent_frame_count": counts["adjacent"],
        "adjacent_frame_rate": counts["adjacent"] / total if total else 0.0,
        "wrong_frame_count": counts["wrong"],
        "wrong_frame_rate": counts["wrong"] / total if total else 0.0,
        "no_prediction_frame_count": counts["no_prediction"],
        "no_prediction_frame_rate": counts["no_prediction"] / total if total else 0.0,
        "mean_manhattan_distance_where_prediction_exists": "" if mean_distance is None else round(mean_distance, 3),
        "display_blob_prediction_frames": source_counts["display_blob"],
        "ml_predicted_cell_fallback_frames": source_counts["ml_predicted_cell"],
    }


def write_outputs(per_cell_rows: list[dict[str, Any]], missing: list[dict[str, Any]], confusion: dict[int, Counter]) -> dict[str, Any]:
    per_cell_df = pd.DataFrame(per_cell_rows)
    per_cell_df.to_csv(REPORT_DIR / "official_blob_per_cell_results.csv", index=False)

    labels: list[int | str] = list(range(1, 17)) + ["NO_PREDICTION"]
    confusion_rows = []
    for actual in range(1, 17):
        row = {"actual_cell": actual}
        for label in labels:
            row[str(label)] = int(confusion[actual][label])
        confusion_rows.append(row)
    pd.DataFrame(confusion_rows).to_csv(REPORT_DIR / "official_blob_confusion_matrix.csv", index=False)

    cell_majority_counts = Counter(row["majority_category"] for row in per_cell_rows)
    total_frames = int(sum(row["total_frames"] for row in per_cell_rows))
    overall_counts: Counter[str] = Counter()
    for row in per_cell_rows:
        overall_counts["exact"] += int(row["exact_frame_count"])
        overall_counts["adjacent"] += int(row["adjacent_frame_count"])
        overall_counts["wrong"] += int(row["wrong_frame_count"])
        overall_counts["no_prediction"] += int(row["no_prediction_frame_count"])
    exact_or_adjacent = overall_counts["exact"] + overall_counts["adjacent"]
    summary = {
        "evaluation": "official controlled-room replay evaluation from recorded live sessions",
        "generalisation_note": (
            "These results describe the official recorded replay sessions only and are not a broad "
            "localisation generalisation claim."
        ),
        "baseline": "data/baseline/baseline_nodes6_20260604_live.json",
        "geometry": "config/nodes.json",
        "model_dir": "data/ml/models_nodes6_20260604_presence_calibrated",
        "display_status_source": "ml",
        "display_heatmap_mode": "ml_blob",
        "ml_min_presence_proba": 0.75,
        "ml_cell_smoothing_window": 7,
        "ml_min_location_proba": 0.30,
        "ml_require_rti_consistency": False,
        "missing": missing,
        "cells_evaluated": len(per_cell_rows),
        "cell_majority_counts": {
            "exact": int(cell_majority_counts["exact"]),
            "adjacent": int(cell_majority_counts["adjacent"]),
            "wrong": int(cell_majority_counts["wrong"]),
            "no_prediction": int(cell_majority_counts["no_prediction"]),
        },
        "total_frames": total_frames,
        "overall_counts": dict(overall_counts),
        "overall_exact_frame_rate": overall_counts["exact"] / total_frames if total_frames else 0.0,
        "overall_exact_or_adjacent_frame_rate": exact_or_adjacent / total_frames if total_frames else 0.0,
        "overall_wrong_frame_rate": overall_counts["wrong"] / total_frames if total_frames else 0.0,
        "overall_no_prediction_frame_rate": overall_counts["no_prediction"] / total_frames if total_frames else 0.0,
        "best_cells_by_exact_rate": sorted(
            [
                {
                    "cell": int(row["cell"]),
                    "exact_frame_rate": row["exact_frame_rate"],
                    "majority_category": row["majority_category"],
                }
                for row in per_cell_rows
            ],
            key=lambda item: (item["exact_frame_rate"], item["cell"]),
            reverse=True,
        )[:5],
        "worst_cells_by_exact_rate": sorted(
            [
                {
                    "cell": int(row["cell"]),
                    "exact_frame_rate": row["exact_frame_rate"],
                    "wrong_frame_rate": row["wrong_frame_rate"],
                    "no_prediction_frame_rate": row["no_prediction_frame_rate"],
                    "majority_category": row["majority_category"],
                }
                for row in per_cell_rows
            ],
            key=lambda item: (item["exact_frame_rate"], -item["wrong_frame_rate"], -item["no_prediction_frame_rate"]),
        )[:5],
        "per_cell": per_cell_rows,
    }
    (REPORT_DIR / "official_blob_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_report_tables(per_cell_df, summary)
    return summary


def render_report_tables(per_cell_df: pd.DataFrame, summary: dict[str, Any]) -> None:
    display_df = per_cell_df.copy()
    for column in ["exact_frame_rate", "adjacent_frame_rate", "wrong_frame_rate", "no_prediction_frame_rate"]:
        display_df[column] = display_df[column].map(fmt_rate)
    display_df["mean_manhattan_distance_where_prediction_exists"] = display_df[
        "mean_manhattan_distance_where_prediction_exists"
    ].map(lambda value: "N/A" if value == "" else f"{float(value):.3f}")
    render_table(
        display_df,
        REPORT_DIR / "table_official_blob_per_cell_results.png",
        "Official Blob Replay Per-cell Localisation Results",
        figsize=(18.0, 8.4),
        col_widths=[0.055, 0.085, 0.085, 0.12, 0.11, 0.12, 0.095, 0.105, 0.095, 0.12, 0.135],
        font_size=7.8,
        row_scale=1.45,
        display_columns=[
            "cell",
            "total_frames",
            "valid_frames",
            "frames_with_prediction",
            "most_common_predicted_cell",
            "majority_category",
            "exact_frame_rate",
            "adjacent_frame_rate",
            "wrong_frame_rate",
            "no_prediction_frame_rate",
            "mean_manhattan_distance_where_prediction_exists",
        ],
    )
    summary_table = pd.DataFrame(
        [
            {"Metric": "Cells evaluated", "Value": str(summary["cells_evaluated"])},
            {"Metric": "Cells majority exact", "Value": str(summary["cell_majority_counts"]["exact"])},
            {"Metric": "Cells majority adjacent", "Value": str(summary["cell_majority_counts"]["adjacent"])},
            {"Metric": "Cells majority wrong", "Value": str(summary["cell_majority_counts"]["wrong"])},
            {"Metric": "Cells majority no prediction", "Value": str(summary["cell_majority_counts"]["no_prediction"])},
            {"Metric": "Overall exact frame rate", "Value": fmt_rate(summary["overall_exact_frame_rate"])},
            {
                "Metric": "Overall exact-or-adjacent frame rate",
                "Value": fmt_rate(summary["overall_exact_or_adjacent_frame_rate"]),
            },
            {"Metric": "Overall wrong frame rate", "Value": fmt_rate(summary["overall_wrong_frame_rate"])},
            {"Metric": "Overall no-prediction frame rate", "Value": fmt_rate(summary["overall_no_prediction_frame_rate"])},
        ]
    )
    render_table(
        summary_table,
        REPORT_DIR / "table_official_blob_summary.png",
        "Official Blob Replay Summary",
        figsize=(9.8, 4.9),
        col_widths=[0.58, 0.28],
        font_size=10.0,
        row_scale=1.55,
    )


def write_replay_index(index_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Official blob replay evaluation index",
        "",
        "Controlled-room replay evaluation using recorded official blob sessions. This is not a broad generalisation claim.",
        "",
    ]
    for row in index_rows:
        lines.extend(
            [
                f"## Cell {row['cell']:02d} (r{row['truth_row']}, c{row['truth_col']})",
                "",
                f"- Clean CSV: `{row['clean_csv']}`",
                f"- Frame JSONL: `{row['frame_jsonl']}`",
                f"- Clean rows: {row['clean_csv_rows']}; duration: {row['clean_csv_duration_seconds']:.1f} s",
                "",
                "```powershell",
                row["command"],
                "```",
                "",
            ]
        )
    (REPORT_DIR / "official_blob_replay_index.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis() -> dict[str, Any]:
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    per_cell_rows = []
    index_rows = []
    missing = []
    confusion: dict[int, Counter] = defaultdict(Counter)
    for cell, truth_row, truth_col in CELLS:
        folder = ROOT / "wifi_sensing_logs" / f"official_blob_cell_{cell:02d}_r{truth_row}_c{truth_col}_20260604"
        selected, _candidates, issue = find_selected_csv(folder)
        if issue:
            missing.append({"cell": cell, "folder": str(folder.relative_to(ROOT)), "issue": issue})
            continue
        clean_csv = selected["path"]
        frame_jsonl = FRAME_DIR / f"cell{cell:02d}_r{truth_row}_c{truth_col}_frames.jsonl"
        frames = replay_cell(cell, truth_row, truth_col, clean_csv, frame_jsonl)
        per_cell_rows.append(
            analyse_frames(frames, cell, truth_row, truth_col, clean_csv, selected, frame_jsonl, confusion)
        )
        index_rows.append(
            {
                "cell": cell,
                "truth_row": truth_row,
                "truth_col": truth_col,
                "clean_csv": str(clean_csv.relative_to(ROOT)),
                "frame_jsonl": str(frame_jsonl.relative_to(ROOT)),
                "clean_csv_rows": selected["rows"],
                "clean_csv_duration_seconds": selected["duration_seconds"],
                "command": replay_command(clean_csv, frame_jsonl),
            }
        )
    write_replay_index(index_rows)
    return write_outputs(per_cell_rows, missing, confusion)


def build_argparser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description="Analyse official blob replay localisation frame outputs")


def main() -> None:
    build_argparser().parse_args()
    summary = run_analysis()
    print(
        json.dumps(
            {
                "frames_dir": str(FRAME_DIR.relative_to(ROOT)),
                "report_dir": str(REPORT_DIR.relative_to(ROOT)),
                "missing": summary["missing"],
                "cells_evaluated": summary["cells_evaluated"],
                "total_frames": summary["total_frames"],
                "overall_exact_frame_rate": summary["overall_exact_frame_rate"],
                "overall_exact_or_adjacent_frame_rate": summary["overall_exact_or_adjacent_frame_rate"],
                "overall_wrong_frame_rate": summary["overall_wrong_frame_rate"],
                "overall_no_prediction_frame_rate": summary["overall_no_prediction_frame_rate"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
