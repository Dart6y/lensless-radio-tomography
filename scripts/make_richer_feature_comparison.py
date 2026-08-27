"""Compare the corrected RSSI-RTI model with the optional richer RSSI feature model."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "report" / "ml_section_7_9"
OUTPUT_CSV = OUTPUT_DIR / "table_richer_feature_comparison.csv"
OUTPUT_PNG = OUTPUT_DIR / "table_richer_feature_comparison.png"
OUTPUT_JSON = OUTPUT_DIR / "richer_feature_summary.json"
CURRENT_MODEL_DIR = ROOT / "data" / "ml" / "models_improved_session_balanced"
RICHER_MODEL_DIR = ROOT / "data" / "ml" / "models_improved_richer_session_balanced"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_comparison(
    current_model_dir: Path = CURRENT_MODEL_DIR,
    richer_model_dir: Path = RICHER_MODEL_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build comparable presence and preliminary random-window location rows."""
    model_rows = []
    for label, model_dir in (("Current corrected", current_model_dir), ("Richer RSSI windows", richer_model_dir)):
        selected = load_json(model_dir / "metrics.json")
        random_split = load_json(model_dir / "random_split_metrics.json")
        presence = selected["presence"]
        location = random_split["location"]
        macro_f1, weighted_f1 = _location_f1_values(location)
        model_rows.append(
            {
                "Model": label,
                "Presence accuracy": presence["accuracy"],
                "Presence precision": presence["precision"],
                "Presence recall": presence["recall"],
                "Presence F1": presence["f1"],
                "Presence false positive rate": presence["false_occupied_rate"],
                "Location exact accuracy": location["exact_cell_accuracy"],
                "Location adjacent accuracy": location["adjacent_cell_accuracy"],
                "Location macro F1": macro_f1,
                "Location weighted F1": weighted_f1,
            }
        )
    current, richer = model_rows
    summary = {
        "presence_evaluation_scope": "session-aware held-out recording sessions",
        "location_evaluation_scope": "preliminary random-window split; nearby windows can be correlated",
        "important_limitation": (
            "Only one static occupied recording exists per cell, so independent class-covered location "
            "generalisation cannot be measured yet."
        ),
        "current_model_dir": str(current_model_dir.relative_to(ROOT)),
        "richer_model_dir": str(richer_model_dir.relative_to(ROOT)),
        "comparison_rows": model_rows,
        "localisation_exact_accuracy_change": richer["Location exact accuracy"] - current["Location exact accuracy"],
        "localisation_macro_f1_change": richer["Location macro F1"] - current["Location macro F1"],
        "presence_false_positive_rate_change": (
            richer["Presence false positive rate"] - current["Presence false positive rate"]
        ),
    }
    return model_rows, summary


def _location_f1_values(location: dict[str, Any]) -> tuple[float, float]:
    """Return stored F1 values or derive them for older compatible model artifacts."""
    if "macro_f1" in location and "weighted_f1" in location:
        return float(location["macro_f1"]), float(location["weighted_f1"])
    matrix = location["confusion_matrix"]["values"]
    supports = [sum(row) for row in matrix]
    f1_values = []
    for index, support in enumerate(supports):
        tp = matrix[index][index]
        fp = sum(row[index] for row in matrix) - tp
        fn = support - tp
        f1_values.append((2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) else 0.0)
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    total_support = sum(supports)
    weighted_f1 = sum(f1 * support for f1, support in zip(f1_values, supports)) / total_support if total_support else 0.0
    return macro_f1, weighted_f1


def write_outputs(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    display_rows = [[row["Model"], *[f"{100.0 * float(value):.2f}%" for value in list(row.values())[1:]]] for row in rows]
    fig, ax = plt.subplots(figsize=(17.0, 2.8), dpi=200)
    ax.axis("off")
    ax.set_title("Current vs Richer RSSI Window Feature Models", fontsize=15, fontweight="bold", pad=14)
    table = ax.table(
        cellText=display_rows,
        colLabels=list(rows[0]),
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.8)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#B7C4CE")
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#F2F6F9" if row % 2 == 0 else "white")
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    rows, summary = build_comparison()
    write_outputs(rows, summary)
    print(OUTPUT_CSV.relative_to(ROOT))
    print(OUTPUT_PNG.relative_to(ROOT))
    print(OUTPUT_JSON.relative_to(ROOT))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
