"""Baseline calibration helpers for clean logger CSV records."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from host.processing.io import directed_link_key, filter_directed_rti_records, load_clean_csv


DEFAULT_NODE_IDS = ["1", "2", "3", "4", "5", "6"]


def build_baseline(
    records: list[dict[str, Any]],
    source_file: str = "",
    min_samples_per_link: int = 10,
) -> dict[str, Any]:
    """Build per-directed-link RSSI baseline statistics from clean records."""
    rti_records = filter_directed_rti_records(records, node_ids=DEFAULT_NODE_IDS)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in rti_records:
        link_key = record.get("link_key") or directed_link_key(record["tx"], record["rx"])
        grouped[str(link_key)].append(record)

    link_means: dict[str, float] = {}
    link_counts: dict[str, int] = {}
    link_stats: dict[str, dict[str, Any]] = {}
    weak_links: list[str] = []

    for link_key in sorted(grouped):
        link_records = grouped[link_key]
        rssi_values = [float(record["rssi"]) for record in link_records]
        timestamps = [float(record["pc_time_unix"]) for record in link_records]
        count = len(link_records)
        mean_rssi = fmean(rssi_values)

        link_means[link_key] = mean_rssi
        link_counts[link_key] = count
        link_stats[link_key] = {
            "count": count,
            "mean_rssi": mean_rssi,
            "std_rssi": pstdev(rssi_values) if count > 1 else 0.0,
            "min_rssi": min(rssi_values),
            "max_rssi": max(rssi_values),
            "first_ts": min(timestamps),
            "last_ts": max(timestamps),
        }

        if count < min_samples_per_link:
            weak_links.append(link_key)

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_file": source_file,
        "min_samples_per_link": min_samples_per_link,
        "node_ids": DEFAULT_NODE_IDS.copy(),
        "link_means": link_means,
        "link_counts": link_counts,
        "link_stats": link_stats,
        "weak_links": weak_links,
    }


def save_baseline(baseline: dict[str, Any], output_path: str | Path) -> None:
    """Save a baseline JSON file, creating the parent directory if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)


def load_baseline(path: str | Path) -> dict[str, Any]:
    """Load a baseline JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def build_baseline_from_csv(
    input_path: str | Path,
    output_path: str | Path,
    min_samples_per_link: int = 10,
) -> dict[str, Any]:
    """Load clean CSV records, build a baseline, save it, and return it."""
    input_file = Path(input_path)
    records = load_clean_csv(input_file)
    baseline = build_baseline(
        records,
        source_file=str(input_file),
        min_samples_per_link=min_samples_per_link,
    )
    save_baseline(baseline, output_path)
    return baseline


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an RSSI baseline from logger clean CSV output")
    parser.add_argument("--input", required=True, help="Path to logger clean CSV file")
    parser.add_argument("--output", required=True, help="Path to write baseline JSON")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum samples per directed link")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    build_baseline_from_csv(
        input_path=args.input,
        output_path=args.output,
        min_samples_per_link=args.min_samples,
    )


if __name__ == "__main__":
    main()
