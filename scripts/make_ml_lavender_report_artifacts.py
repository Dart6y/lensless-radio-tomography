"""Generate lavender-styled ML result artifacts for the report appendix/section."""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_DATASET = ROOT / "data" / "ml" / "ml_dataset_nodes6_20260604_presence_calibrated.csv"
DEFAULT_DATASET_SUMMARY = ROOT / "data" / "ml" / "ml_dataset_nodes6_20260604_presence_calibrated_summary.json"
DEFAULT_MODEL_DIR = ROOT / "data" / "ml" / "models_nodes6_20260604_presence_calibrated"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "report" / "ml_section_7_9"

CLASS_DISTRIBUTION_CSV = "ml_class_distribution_lavender.csv"
CLASS_DISTRIBUTION_PNG = "ml_class_distribution_lavender.png"
PRESENCE_CONFUSION_CSV = "ml_presence_confusion_matrix_lavender.csv"
PRESENCE_CONFUSION_PNG = "ml_presence_confusion_matrix_lavender.png"
PRESENCE_METRICS_CSV = "ml_presence_metrics_lavender.csv"
PRESENCE_METRICS_PNG = "ml_presence_metrics_lavender.png"
CELL_RESULTS_CSV = "ml_cell_prediction_results_lavender.csv"
CELL_RESULTS_PNG = "ml_cell_prediction_results_lavender.png"
CELL_OVERALL_CSV = "ml_cell_overall_metrics_lavender.csv"
CELL_OVERALL_PNG = "ml_cell_overall_metrics_lavender.png"
CELL_OVERALL_MD = "ml_cell_overall_metrics_lavender.md"
CELL_CONFUSION_CSV = "ml_cell_confusion_matrix_lavender.csv"
CELL_CONFUSION_PNG = "ml_cell_confusion_matrix_lavender.png"
SUMMARY_JSON = "ml_lavender_results_summary.json"
NOTE_MD = "ml_lavender_results_note.md"

PALETTE = {
    "background": "#FAF7FF",
    "main": "#E6E6FA",
    "light": "#F3E8FF",
    "medium": "#C4B5FD",
    "dark": "#5B21B6",
    "border": "#DDD6FE",
    "text": "#1F2937",
    "white": "#FFFFFF",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def format_percent(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    return f"{100.0 * number:.{digits}f}%" if math.isfinite(number) else "N/A"


def build_class_distribution(dataset: pd.DataFrame) -> pd.DataFrame:
    """Build EMPTY/OCCUPIED window counts and percentages."""
    counts = dataset["label_binary"].astype(str).str.upper().value_counts().to_dict()
    total = int(sum(counts.values()))
    rows = []
    for label in ("EMPTY", "OCCUPIED"):
        count = int(counts.get(label, 0))
        rows.append(
            {
                "Class": label,
                "Window count": count,
                "Percentage": (count / total) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def confusion_counts(presence_metrics: dict[str, Any]) -> dict[str, int]:
    matrix = presence_metrics["confusion_matrix"]
    labels = matrix["labels"]
    values = matrix["values"]
    if labels != ["EMPTY", "OCCUPIED"]:
        raise ValueError("Presence confusion matrix labels must be EMPTY, OCCUPIED")
    tn, fp = values[0]
    fn, tp = values[1]
    return {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}


def build_presence_metrics_table(presence_metrics: dict[str, Any]) -> pd.DataFrame:
    counts = confusion_counts(presence_metrics)
    empty_total = counts["TN"] + counts["FP"]
    occupied_total = counts["TP"] + counts["FN"]
    rows = [
        {"Metric": "Accuracy", "Value": presence_metrics.get("accuracy"), "Formatted value": format_percent(presence_metrics.get("accuracy"))},
        {"Metric": "Precision", "Value": presence_metrics.get("precision"), "Formatted value": format_percent(presence_metrics.get("precision"))},
        {"Metric": "Recall", "Value": presence_metrics.get("recall"), "Formatted value": format_percent(presence_metrics.get("recall"))},
        {"Metric": "F1 score", "Value": presence_metrics.get("f1"), "Formatted value": format_percent(presence_metrics.get("f1"))},
        {"Metric": "False positive count", "Value": counts["FP"], "Formatted value": str(counts["FP"])},
        {
            "Metric": "False positive rate",
            "Value": presence_metrics.get("false_occupied_rate"),
            "Formatted value": f"{counts['FP']} / {empty_total} ({format_percent(presence_metrics.get('false_occupied_rate'))})",
        },
        {"Metric": "False negative count", "Value": counts["FN"], "Formatted value": str(counts["FN"])},
        {
            "Metric": "False negative rate",
            "Value": presence_metrics.get("false_empty_rate"),
            "Formatted value": f"{counts['FN']} / {occupied_total} ({format_percent(presence_metrics.get('false_empty_rate'))})",
        },
    ]
    return pd.DataFrame(rows)


def build_presence_confusion_matrix(presence_metrics: dict[str, Any]) -> pd.DataFrame:
    matrix = presence_metrics["confusion_matrix"]
    labels = [str(label) for label in matrix["labels"]]
    return pd.DataFrame(matrix["values"], index=labels, columns=labels)


def build_cell_confusion_matrix(location_metrics: dict[str, Any]) -> pd.DataFrame:
    matrix = location_metrics["confusion_matrix"]
    labels = [int(label) for label in matrix["labels"]]
    return pd.DataFrame(matrix["values"], index=labels, columns=labels)


def build_cell_results_table(dataset: pd.DataFrame, location_metrics: dict[str, Any]) -> pd.DataFrame:
    occupied = dataset[dataset["label_binary"].astype(str).str.upper() == "OCCUPIED"].copy()
    occupied["label_cell"] = pd.to_numeric(occupied["label_cell"], errors="coerce").astype("Int64")
    dataset_counts = occupied["label_cell"].value_counts().to_dict()
    confusion = build_cell_confusion_matrix(location_metrics)
    per_cell_accuracy = location_metrics.get("per_cell_accuracy", {})
    rows = []
    for cell in range(1, 17):
        test_windows = int(confusion.loc[cell].sum()) if cell in confusion.index else 0
        correct = int(confusion.loc[cell, cell]) if cell in confusion.index and cell in confusion.columns else 0
        rows.append(
            {
                "Cell": cell,
                "Occupied feature windows": int(dataset_counts.get(cell, 0)),
                "Test windows": test_windows,
                "Correct predictions": correct,
                "Exact accuracy": float(per_cell_accuracy.get(str(cell), 0.0)),
            }
        )
    return pd.DataFrame(rows)


def build_overall_cell_metrics(location_metrics: dict[str, Any]) -> pd.DataFrame:
    rows = [
        {"Metric": "Occupied test windows", "Value": int(sum(sum(row) for row in location_metrics["confusion_matrix"]["values"])), "Formatted value": str(int(sum(sum(row) for row in location_metrics["confusion_matrix"]["values"])))},
        {"Metric": "Classes", "Value": len(location_metrics["confusion_matrix"]["labels"]), "Formatted value": str(len(location_metrics["confusion_matrix"]["labels"]))},
        {"Metric": "Exact accuracy", "Value": location_metrics.get("exact_cell_accuracy"), "Formatted value": format_percent(location_metrics.get("exact_cell_accuracy"))},
        {"Metric": "Adjacent accuracy", "Value": location_metrics.get("adjacent_cell_accuracy"), "Formatted value": format_percent(location_metrics.get("adjacent_cell_accuracy"))},
        {"Metric": "Macro F1", "Value": location_metrics.get("macro_f1"), "Formatted value": format_percent(location_metrics.get("macro_f1"))},
        {"Metric": "Weighted F1", "Value": location_metrics.get("weighted_f1"), "Formatted value": format_percent(location_metrics.get("weighted_f1"))},
        {"Metric": "Mean Manhattan cell error", "Value": location_metrics.get("mean_manhattan_cell_error"), "Formatted value": f"{float(location_metrics.get('mean_manhattan_cell_error', 0.0)):.3f}"},
    ]
    return pd.DataFrame(rows)


def _display_table_data(table_data: pd.DataFrame) -> pd.DataFrame:
    display_data = table_data.copy()
    for column in display_data.columns:
        lower = str(column).lower()
        if "percentage" in lower or "accuracy" in lower:
            display_data[column] = display_data[column].map(lambda value: format_percent(value))
    return display_data


def render_table(
    table_data: pd.DataFrame,
    output_path: Path,
    title: str,
    figsize: tuple[float, float],
    col_widths: list[float] | None = None,
    font_size: float = 10.0,
    row_scale: float = 1.7,
    wrap_columns: dict[str, int] | None = None,
) -> None:
    display_data = _display_table_data(table_data)
    for column, width in (wrap_columns or {}).items():
        if column in display_data.columns:
            display_data[column] = display_data[column].map(lambda value: textwrap.fill(str(value), width=width))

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


def render_confusion_matrix(
    matrix: pd.DataFrame,
    output_path: Path,
    title: str,
    figsize: tuple[float, float],
    font_size: float = 10.0,
) -> None:
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(PALETTE["background"])
    ax.set_facecolor(PALETTE["background"])
    image = ax.imshow(matrix.values, cmap="Purples")
    ax.set_title(title, fontsize=15, fontweight="bold", color=PALETTE["dark"], pad=14)
    ax.set_xlabel("Predicted", color=PALETTE["text"])
    ax.set_ylabel("Actual", color=PALETTE["text"])
    ax.set_xticks(range(len(matrix.columns)), labels=[str(value) for value in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), labels=[str(value) for value in matrix.index])
    ax.tick_params(colors=PALETTE["text"], labelsize=font_size)
    threshold = float(matrix.values.max()) * 0.55 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix.iloc[row, col])
            colour = PALETTE["white"] if value > threshold else PALETTE["text"]
            ax.text(col, row, str(value), ha="center", va="center", color=colour, fontsize=font_size)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    cbar = fig.colorbar(image, ax=ax, shrink=0.84)
    cbar.outline.set_edgecolor(PALETTE["border"])
    cbar.ax.tick_params(colors=PALETTE["text"])
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["background"])
    plt.close(fig)


def write_markdown_table(table_data: pd.DataFrame, output_path: Path) -> None:
    columns = [str(column) for column in table_data.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _column in columns) + " |",
    ]
    for row in table_data.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_note(
    dataset_path: Path,
    model_dir: Path,
    dataset_summary: dict[str, Any],
    session_metrics: dict[str, Any],
) -> str:
    presence_split = session_metrics.get("presence_split", {})
    location_split = session_metrics.get("location_split", {})
    sessions = dataset_summary.get("sessions_used", [])
    source_summary = ", ".join(sessions[:4])
    if len(sessions) > 4:
        source_summary += f", ... ({len(sessions)} sessions total)"
    return (
        "# Lavender ML result artifacts\n\n"
        f"- Dataset: `{dataset_path.relative_to(ROOT) if dataset_path.is_relative_to(ROOT) else dataset_path}`\n"
        f"- Model directory: `{model_dir.relative_to(ROOT) if model_dir.is_relative_to(ROOT) else model_dir}`\n"
        f"- Dataset/log sessions used: {source_summary}\n"
        f"- Presence evaluation method: `{presence_split.get('method', 'N/A')}`; "
        f"session leakage detected: `{presence_split.get('session_leakage_detected', 'N/A')}`.\n"
        f"- Location evaluation method: `{location_split.get('method', 'N/A')}`; "
        f"session leakage detected: `{location_split.get('session_leakage_detected', 'N/A')}`.\n"
        "- Presence detection is reported using whole-session/session-aware testing from the saved model metrics.\n"
        "- Cell prediction is evaluated only on OCCUPIED RSSI feature windows.\n"
        "- These figures use the lavender/light purple report theme and do not change firmware, UDP schema, RTI, raw data, clean CSVs, datasets, or trained models.\n"
    )


def generate_artifacts(
    dataset_path: Path,
    dataset_summary_path: Path,
    model_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    dataset = pd.read_csv(dataset_path, low_memory=False)
    dataset_summary = load_json(dataset_summary_path)
    metrics = load_json(model_dir / "metrics.json")
    session_metrics = load_json(model_dir / "session_split_metrics.json")
    presence_metrics = session_metrics["presence"]
    location_metrics = session_metrics["location"]

    output_dir.mkdir(parents=True, exist_ok=True)
    class_distribution = build_class_distribution(dataset)
    presence_matrix = build_presence_confusion_matrix(presence_metrics)
    presence_table = build_presence_metrics_table(presence_metrics)
    cell_results = build_cell_results_table(dataset, location_metrics)
    cell_overall = build_overall_cell_metrics(location_metrics)
    cell_overall_display = cell_overall[["Metric", "Formatted value"]].rename(columns={"Formatted value": "Value"})
    cell_matrix = build_cell_confusion_matrix(location_metrics)

    class_distribution.to_csv(output_dir / CLASS_DISTRIBUTION_CSV, index=False)
    presence_matrix.to_csv(output_dir / PRESENCE_CONFUSION_CSV)
    presence_table.to_csv(output_dir / PRESENCE_METRICS_CSV, index=False)
    cell_results.to_csv(output_dir / CELL_RESULTS_CSV, index=False)
    cell_overall_display.to_csv(output_dir / CELL_OVERALL_CSV, index=False)
    cell_matrix.to_csv(output_dir / CELL_CONFUSION_CSV)

    write_markdown_table(class_distribution, output_dir / CLASS_DISTRIBUTION_CSV.replace(".csv", ".md"))
    write_markdown_table(presence_table[["Metric", "Formatted value"]], output_dir / PRESENCE_METRICS_CSV.replace(".csv", ".md"))
    write_markdown_table(cell_results, output_dir / CELL_RESULTS_CSV.replace(".csv", ".md"))
    write_markdown_table(cell_overall_display, output_dir / CELL_OVERALL_MD)

    render_table(
        class_distribution,
        output_dir / CLASS_DISTRIBUTION_PNG,
        "ML Class Distribution",
        figsize=(7.0, 2.5),
        col_widths=[0.28, 0.32, 0.28],
        font_size=11.0,
    )
    render_confusion_matrix(
        presence_matrix,
        output_dir / PRESENCE_CONFUSION_PNG,
        "ML Presence Confusion Matrix",
        figsize=(5.4, 4.8),
        font_size=11.0,
    )
    render_table(
        presence_table[["Metric", "Formatted value"]],
        output_dir / PRESENCE_METRICS_PNG,
        "ML Presence Detection Metrics",
        figsize=(8.7, 4.4),
        col_widths=[0.45, 0.45],
        font_size=10.3,
    )
    render_table(
        cell_results,
        output_dir / CELL_RESULTS_PNG,
        "ML Occupied-cell Prediction Results",
        figsize=(11.5, 8.0),
        col_widths=[0.08, 0.24, 0.17, 0.2, 0.17],
        font_size=9.2,
        row_scale=1.45,
    )
    render_table(
        cell_overall_display,
        output_dir / CELL_OVERALL_PNG,
        "ML Occupied-cell Overall Metrics",
        figsize=(8.8, 4.3),
        col_widths=[0.58, 0.28],
        font_size=10.5,
        row_scale=1.75,
    )
    render_confusion_matrix(
        cell_matrix,
        output_dir / CELL_CONFUSION_PNG,
        "ML Cell Confusion Matrix",
        figsize=(11.0, 9.2),
        font_size=6.8,
    )

    note = build_note(dataset_path, model_dir, dataset_summary, session_metrics)
    (output_dir / NOTE_MD).write_text(note, encoding="utf-8")

    summary = {
        "dataset": str(dataset_path.relative_to(ROOT) if dataset_path.is_relative_to(ROOT) else dataset_path),
        "model_dir": str(model_dir.relative_to(ROOT) if model_dir.is_relative_to(ROOT) else model_dir),
        "total_windows": int(len(dataset)),
        "class_distribution": class_distribution.to_dict(orient="records"),
        "presence_evaluation_method": session_metrics.get("presence_split", {}).get("method"),
        "presence_metrics": presence_metrics,
        "presence_confusion_counts": confusion_counts(presence_metrics),
        "cell_evaluation_method": session_metrics.get("location_split", {}).get("method"),
        "cell_prediction_evaluated_on": "occupied windows only",
        "cell_overall_metrics": cell_overall.to_dict(orient="records"),
        "cell_results": cell_results.to_dict(orient="records"),
        "outputs": [
            CLASS_DISTRIBUTION_CSV,
            CLASS_DISTRIBUTION_PNG,
            PRESENCE_CONFUSION_CSV,
            PRESENCE_CONFUSION_PNG,
            PRESENCE_METRICS_CSV,
            PRESENCE_METRICS_PNG,
            CELL_RESULTS_CSV,
            CELL_RESULTS_PNG,
            CELL_OVERALL_CSV,
            CELL_OVERALL_PNG,
            CELL_OVERALL_MD,
            CELL_CONFUSION_CSV,
            CELL_CONFUSION_PNG,
            NOTE_MD,
        ],
        "visual_theme": PALETTE,
    }
    (output_dir / SUMMARY_JSON).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate lavender report artifacts from current ML metrics")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-summary", type=Path, default=DEFAULT_DATASET_SUMMARY)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = generate_artifacts(
        dataset_path=args.dataset,
        dataset_summary_path=args.dataset_summary,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
    )
    for filename in summary["outputs"]:
        print((args.output_dir / filename).relative_to(ROOT))
    print((args.output_dir / SUMMARY_JSON).relative_to(ROOT))
    print(json.dumps({k: summary[k] for k in ("total_windows", "presence_evaluation_method", "cell_evaluation_method")}, indent=2))


if __name__ == "__main__":
    main()
