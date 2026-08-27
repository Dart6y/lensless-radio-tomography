"""Generate a report-ready ML dataset class distribution table."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "ml" / "spunnn_ml_dataset_improved.csv"
OUTPUT_DIR = ROOT / "data" / "report" / "ml_section_7_9"
OUTPUT_CSV = OUTPUT_DIR / "table_ml_data_collection_summary.csv"
OUTPUT_PNG = OUTPUT_DIR / "table_ml_data_collection_summary.png"


def detect_label_column(dataset: pd.DataFrame) -> str:
    """Return the preferred binary label column from the ML dataset."""
    for column in ("label_binary", "label"):
        if column in dataset.columns:
            return column
    raise ValueError("Dataset must contain label_binary or label")


def build_summary_table(dataset: pd.DataFrame) -> pd.DataFrame:
    """Build EMPTY, OCCUPIED, and total window-count rows."""
    label_column = detect_label_column(dataset)
    labels = dataset[label_column].astype(str).str.strip().str.upper()
    total_count = int(len(dataset))
    empty_count = int((labels == "EMPTY").sum())
    occupied_count = int((labels == "OCCUPIED").sum())

    def percentage(count: int) -> str:
        value = (100.0 * count / total_count) if total_count else 0.0
        return f"{value:.2f}%"

    return pd.DataFrame(
        [
            {
                "Dataset class": "EMPTY",
                "Window count": empty_count,
                "Percentage": percentage(empty_count),
                "Purpose": "Empty-room training examples",
            },
            {
                "Dataset class": "OCCUPIED",
                "Window count": occupied_count,
                "Percentage": percentage(occupied_count),
                "Purpose": "Occupied-room and cell-localisation examples",
            },
            {
                "Dataset class": "Total",
                "Window count": total_count,
                "Percentage": percentage(total_count),
                "Purpose": "All ML dataset windows",
            },
        ]
    )


def render_table(table_data: pd.DataFrame, output_path: Path) -> None:
    """Render a clean screenshot-ready class-distribution table."""
    fig, ax = plt.subplots(figsize=(10.5, 3.0), dpi=200)
    ax.axis("off")
    ax.set_title("ML Dataset Class Distribution", fontsize=15, fontweight="bold", pad=14)

    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.20, 0.16, 0.16, 0.48],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#B7C4CE")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#1F4E78")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#F2F6F9" if row % 2 == 0 else "white")
        if column == 3 and row > 0:
            cell.get_text().set_ha("left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    dataset = pd.read_csv(DATASET_PATH)
    table_data = build_summary_table(dataset)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_data.to_csv(OUTPUT_CSV, index=False)
    render_table(table_data, OUTPUT_PNG)

    print(OUTPUT_CSV.relative_to(ROOT))
    print(OUTPUT_PNG.relative_to(ROOT))
    print(table_data.to_csv(index=False).strip())


if __name__ == "__main__":
    main()
