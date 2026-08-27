"""Generate a report-ready binary ML presence metrics table."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "ml" / "models_improved_session_balanced"
SESSION_METRICS_PATH = MODEL_DIR / "session_split_metrics.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "presence_confusion_matrix.csv"
OUTPUT_DIR = ROOT / "data" / "report" / "ml_section_7_9"
OUTPUT_CSV = OUTPUT_DIR / "table_presence_metrics.csv"
OUTPUT_PNG = OUTPUT_DIR / "table_presence_metrics.png"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def first_mapping(*values: Any) -> dict[str, Any] | None:
    for value in values:
        if isinstance(value, dict):
            return value
    return None


def get_nested(mapping: dict[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def format_percent(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number * 100:.2f}%"


def presence_row(
    evaluation: str,
    metrics: dict[str, Any] | None,
    notes: str,
) -> dict[str, str]:
    values = metrics or {}
    tp, tn, fp, fn = confusion_counts(values)
    return {
        "Evaluation": evaluation,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": format_percent(values.get("accuracy")),
        "Recall": format_percent(values.get("recall")),
        "F1 score": format_percent(values.get("f1")),
        "FP rate": format_percent(values.get("false_occupied_rate")),
        "FN rate": format_percent(values.get("false_empty_rate")),
        "Notes": notes,
    }


def confusion_counts(metrics: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    confusion_matrix = metrics.get("confusion_matrix")
    if not isinstance(confusion_matrix, dict):
        return "N/A", "N/A", "N/A", "N/A"
    labels = confusion_matrix.get("labels")
    values = confusion_matrix.get("values")
    if labels != ["EMPTY", "OCCUPIED"] or not isinstance(values, list):
        return "N/A", "N/A", "N/A", "N/A"
    try:
        tn, fp = values[0]
        fn, tp = values[1]
    except (IndexError, TypeError, ValueError):
        return "N/A", "N/A", "N/A", "N/A"
    return tp, tn, fp, fn


def build_table(
    session_metrics: dict[str, Any],
    metrics: dict[str, Any],
) -> pd.DataFrame:
    session_presence = first_mapping(
        get_nested(session_metrics, "presence"),
        get_nested(metrics, "session_aware_split", "presence"),
        get_nested(metrics, "presence"),
    )
    rows = [
        presence_row(
            "Whole session presence test",
            session_presence,
            "Tested on held out recording sessions",
        ),
    ]
    return pd.DataFrame(rows)


def render_table(table_data: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 2.8), dpi=200)
    ax.axis("off")
    ax.set_title("ML Room Presence Test Results", fontsize=15, fontweight="bold", pad=14)

    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.18, 0.045, 0.045, 0.045, 0.045, 0.09, 0.08, 0.09, 0.08, 0.08, 0.245],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.75)

    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#B7C4CE")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#F2F6F9" if row % 2 == 0 else "white")
        if column in (0, 10) and row > 0:
            cell.get_text().set_ha("left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    session_metrics = load_json(SESSION_METRICS_PATH)
    metrics = load_json(METRICS_PATH)
    pd.read_csv(CONFUSION_MATRIX_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_data = build_table(session_metrics, metrics)
    table_data.to_csv(OUTPUT_CSV, index=False)
    render_table(table_data, OUTPUT_PNG)

    print(OUTPUT_CSV.relative_to(ROOT))
    print(OUTPUT_PNG.relative_to(ROOT))


if __name__ == "__main__":
    main()
