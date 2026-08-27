"""Feature extraction helpers for privacy-safe RSSI ML datasets."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any, Iterable

from host.ml.cell_mapping import cell_to_row_col
from host.ml.rti_features import build_rti_feature_config
from host.processing.io import (
    DEFAULT_RTI_NODE_IDS,
    directed_link_key,
    is_directed_rti_record,
    load_clean_csv,
)
from host.processing.preprocess import DELTA_MODE_ABSOLUTE, DELTA_MODE_ZSCORE, group_records_into_windows
from host.processing.presence import presence_score_from_y
from host.processing.link_weighting import compute_link_weights, ordered_link_weight_values
from host.processing.reconstruct import reconstruct_heatmap
from host.processing.smoothing import TemporalHeatmapSmoother


REQUIRED_MANIFEST_COLUMNS = ["session_id", "clean_csv", "label", "cell", "row", "col", "split", "notes"]
MANIFEST_COLUMNS = [*REQUIRED_MANIFEST_COLUMNS, "quality_status"]
LABEL_EMPTY = "EMPTY"
LABEL_OCCUPIED = "OCCUPIED"
VALID_LABELS = {LABEL_EMPTY, LABEL_OCCUPIED}

AGGREGATE_FEATURE_COLUMNS = [
    "active_measurement_count",
    "active_link_ratio",
    "presence_score_top5",
    "mean_delta",
    "max_delta",
    "changed_link_count",
    "session_duration_seconds",
    "window_index",
]


def link_to_column(prefix: str, link_key: str) -> str:
    tx, rx = link_key.split("->", maxsplit=1)
    return f"{prefix}_{tx}_{rx}"


def directed_feature_links(node_ids: Iterable[str] = DEFAULT_RTI_NODE_IDS) -> list[str]:
    """Return directed links in stable tx-major order."""
    nodes = [str(node_id) for node_id in node_ids]
    return [directed_link_key(tx, rx) for tx in nodes for rx in nodes if tx != rx]


DIRECTED_FEATURE_LINKS = directed_feature_links()
DELTA_FEATURE_COLUMNS = [link_to_column("delta", link) for link in DIRECTED_FEATURE_LINKS]
MISSING_FEATURE_COLUMNS = [link_to_column("missing", link) for link in DIRECTED_FEATURE_LINKS]
LINK_WINDOW_STAT_PREFIXES = [
    "link_mean_rssi",
    "link_std_rssi",
    "link_min_rssi",
    "link_max_rssi",
    "link_rssi_range",
    "link_packet_count",
    "link_missing_ratio",
    "link_delta_mean_from_baseline",
    "link_delta_std_from_baseline",
]
LINK_WINDOW_STAT_FEATURE_COLUMNS = [
    link_to_column(prefix, link)
    for prefix in LINK_WINDOW_STAT_PREFIXES
    for link in DIRECTED_FEATURE_LINKS
]
HEATMAP_FEATURE_COLUMNS = [f"heatmap_{row}_{col}" for row in range(4) for col in range(4)]


def parse_bool(value: str | bool) -> bool:
    """Parse simple CLI bool values."""
    if isinstance(value, bool):
        return value
    value_normalised = value.strip().lower()
    if value_normalised in {"1", "true", "yes", "y"}:
        return True
    if value_normalised in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Expected true/false value, got {value!r}")


def load_manifest(path: str | Path) -> list[dict[str, str]]:
    """Load and validate an ML manifest CSV."""
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [column for column in REQUIRED_MANIFEST_COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Manifest is missing required columns: {', '.join(missing)}")
        rows = [dict(row) for row in reader]

    for row in rows:
        row.setdefault("quality_status", "OK")
        validate_manifest_row(row)
    return rows


def validate_manifest_row(row: dict[str, str]) -> None:
    """Validate one manifest row without storing identity-bearing data."""
    label = (row.get("label") or "").strip().upper()
    if label not in VALID_LABELS:
        raise ValueError(f"Manifest label must be EMPTY or OCCUPIED, got {label!r}")
    row["label"] = label

    split = (row.get("split") or "auto").strip().lower()
    if split not in {"train", "val", "test", "auto"}:
        raise ValueError(f"Manifest split must be train, val, test, or auto, got {split!r}")
    row["split"] = split

    quality_status = (row.get("quality_status") or "OK").strip().upper()
    if quality_status not in {"OK", "SUSPICIOUS"}:
        raise ValueError(f"Manifest quality_status must be OK or SUSPICIOUS, got {quality_status!r}")
    row["quality_status"] = quality_status

    if label == LABEL_EMPTY:
        if any((row.get(key) or "").strip() for key in ("cell", "row", "col")):
            raise ValueError("EMPTY manifest rows must leave cell, row, and col empty")
        return

    cell = (row.get("cell") or "").strip()
    row_value = (row.get("row") or "").strip()
    col_value = (row.get("col") or "").strip()
    if not cell or not row_value or not col_value:
        raise ValueError("OCCUPIED manifest rows must include cell, row, and col")
    row_col_match = re.search(r"_r(\d+)_c(\d+)_", row.get("clean_csv") or "")
    expected_row, expected_col = (
        map(int, row_col_match.groups())
        if row_col_match
        else cell_to_row_col(cell)
    )
    if int(row_value) != expected_row or int(col_value) != expected_col:
        raise ValueError(
            f"Manifest row/col for cell {cell} should be {expected_row},{expected_col}, "
            f"got {row_value},{col_value}"
        )


def build_dataset_rows(
    manifest_rows: list[dict[str, str]],
    baseline: dict[str, Any],
    geometry: dict[str, Any] | None = None,
    window_seconds: float = 2.0,
    window_step_seconds: float | None = None,
    min_active_links: int = 20,
    delta_mode: str = "zscore",
    zscore_epsilon: float = 1.0,
    include_heatmap_features: bool = True,
    include_link_window_stats: bool = False,
    trim_start_seconds: float = 0.0,
    trim_end_seconds: float = 0.0,
    smoothing_alpha: float = 0.0,
    link_weighting: str = "none",
    link_weight_epsilon: float = 1.0,
    weight_model: str = "binary",
    ellipse_lambda: float = 0.3,
) -> list[dict[str, Any]]:
    """Build one ML feature row per time window for every manifest entry."""
    rows: list[dict[str, Any]] = []
    rti_feature_config = build_rti_feature_config(
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        smoothing_alpha=smoothing_alpha,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
        weight_model=weight_model,
        ellipse_lambda=ellipse_lambda,
    )
    for manifest_row in manifest_rows:
        clean_csv = Path(manifest_row["clean_csv"])
        records = load_clean_csv(clean_csv)
        trimmed_records = trim_records_by_time(records, trim_start_seconds, trim_end_seconds)
        session_duration_seconds = session_duration(trimmed_records)
        windows = group_records_into_windows(
            trimmed_records,
            window_seconds=window_seconds,
            window_step_seconds=window_step_seconds,
        )
        smoother = TemporalHeatmapSmoother(smoothing_alpha=smoothing_alpha)
        for window_index, window_records in enumerate(windows):
            window_start = min(float(record["pc_time_unix"]) for record in window_records)
            feature_row = build_window_feature_row(
                window_records,
                baseline,
                manifest_row,
                window_start=float(window_start),
                window_end=float(window_start) + float(window_seconds),
                min_active_links=min_active_links,
                delta_mode=delta_mode,
                zscore_epsilon=zscore_epsilon,
                include_heatmap_features=include_heatmap_features,
                include_link_window_stats=include_link_window_stats,
                geometry=geometry,
                session_duration_seconds=session_duration_seconds,
                window_index=window_index,
                rti_feature_config=rti_feature_config,
                smoother=smoother,
            )
            rows.append(feature_row)
    return rows


def build_window_feature_row(
    window_records: list[dict[str, Any]],
    baseline: dict[str, Any],
    manifest_row: dict[str, str],
    window_start: float,
    window_end: float,
    min_active_links: int = 20,
    delta_mode: str = "zscore",
    zscore_epsilon: float = 1.0,
    include_heatmap_features: bool = True,
    include_link_window_stats: bool = False,
    geometry: dict[str, Any] | None = None,
    session_duration_seconds: float = 0.0,
    window_index: int = 0,
    smoothing_alpha: float = 0.0,
    link_weighting: str = "none",
    link_weight_epsilon: float = 1.0,
    weight_model: str = "binary",
    ellipse_lambda: float = 0.3,
    rti_feature_config: dict[str, Any] | None = None,
    smoother: TemporalHeatmapSmoother | None = None,
    heatmap_override: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Build fixed-order directed-link features for one window."""
    current_means = _current_link_means(window_records)
    current_values = _current_link_values(window_records)
    baseline_means = baseline.get("link_means", {})
    rti_feature_config = rti_feature_config or build_rti_feature_config(
        delta_mode=delta_mode,
        zscore_epsilon=zscore_epsilon,
        smoothing_alpha=smoothing_alpha,
        link_weighting=link_weighting,
        link_weight_epsilon=link_weight_epsilon,
        weight_model=weight_model,
        ellipse_lambda=ellipse_lambda,
    )

    deltas_by_link: dict[str, float] = {}
    missing_by_link: dict[str, int] = {}
    active_links: list[str] = []
    y: list[float] = []

    for link in DIRECTED_FEATURE_LINKS:
        if link in current_means and link in baseline_means:
            value = compute_link_delta(
                current_means[link],
                float(baseline_means[link]),
                baseline,
                link,
                delta_mode=delta_mode,
                zscore_epsilon=zscore_epsilon,
            )
            deltas_by_link[link] = float(value)
            missing_by_link[link] = 0
            active_links.append(link)
            y.append(float(value))
        else:
            deltas_by_link[link] = 0.0
            missing_by_link[link] = 1

    delta_values = [deltas_by_link[link] for link in DIRECTED_FEATURE_LINKS]
    active_measurement_count = len(active_links)

    row: dict[str, Any] = {
        "session_id": manifest_row.get("session_id", ""),
        "window_start": window_start,
        "window_end": window_end,
        "source_csv": manifest_row.get("clean_csv", ""),
        "split": manifest_row.get("split", "auto") or "auto",
        "notes": manifest_row.get("notes", ""),
        "quality_status": manifest_row.get("quality_status", "OK") or "OK",
        "packet_count": len(window_records),
        "active_measurement_count": active_measurement_count,
        "active_link_ratio": active_measurement_count / len(DIRECTED_FEATURE_LINKS),
        "presence_score_top5": presence_score_from_y(delta_values, presence_top_k=5),
        "mean_delta": _mean(delta_values),
        "max_delta": max(delta_values) if delta_values else 0.0,
        "changed_link_count": sum(1 for value in delta_values if value > 0.0),
        "session_duration_seconds": float(session_duration_seconds),
        "window_index": int(window_index),
        "confidence": "VALID" if active_measurement_count >= min_active_links else "LOW_CONFIDENCE",
        "delta_mode": delta_mode,
        "zscore_epsilon": zscore_epsilon,
        "label_binary": manifest_row["label"],
        "label_cell": "",
        "true_row": "",
        "true_col": "",
    }

    if manifest_row["label"] == LABEL_OCCUPIED:
        row["label_cell"] = int(manifest_row["cell"])
        row["true_row"] = int(manifest_row["row"])
        row["true_col"] = int(manifest_row["col"])

    for link in DIRECTED_FEATURE_LINKS:
        row[link_to_column("delta", link)] = deltas_by_link[link]
        row[link_to_column("missing", link)] = missing_by_link[link]

    if include_link_window_stats:
        row.update(_link_window_stat_features(current_values, baseline_means))

    if include_heatmap_features:
        heatmap = heatmap_override or _reconstruct_feature_heatmap(
            y,
            active_links,
            geometry,
            baseline,
            confidence=row["confidence"],
            rti_feature_config=rti_feature_config,
            smoother=smoother,
        )
        for heat_row, values in enumerate(heatmap):
            for heat_col, value in enumerate(values):
                row[f"heatmap_{heat_row}_{heat_col}"] = float(value)

    return row


def compute_link_delta(
    current_mean: float,
    baseline_mean: float,
    baseline: dict[str, Any],
    link_key: str,
    delta_mode: str = "zscore",
    zscore_epsilon: float = 1.0,
) -> float:
    """Compute absolute or baseline-normalised RSSI delta for one directed link."""
    absolute_delta = abs(float(current_mean) - float(baseline_mean))
    if delta_mode == DELTA_MODE_ABSOLUTE:
        return absolute_delta
    if delta_mode != DELTA_MODE_ZSCORE:
        raise ValueError("delta_mode must be absolute or zscore")
    denominator = _baseline_std_or_epsilon(baseline, link_key, zscore_epsilon)
    return absolute_delta / denominator


def _baseline_std_or_epsilon(baseline: dict[str, Any], link_key: str, epsilon: float) -> float:
    link_stats = baseline.get("link_stats", {}).get(link_key, {})
    try:
        std_rssi = float(link_stats.get("std_rssi"))
    except (TypeError, ValueError):
        std_rssi = epsilon
    if not math.isfinite(std_rssi) or std_rssi <= 0.0:
        std_rssi = epsilon
    return max(std_rssi, epsilon)


def dataset_fieldnames(
    include_heatmap_features: bool = True,
    include_link_window_stats: bool = False,
) -> list[str]:
    """Return stable CSV field order for ML datasets."""
    fields = [
        "session_id",
        "window_start",
        "window_end",
        "source_csv",
        "split",
        "notes",
        "quality_status",
        "packet_count",
        *AGGREGATE_FEATURE_COLUMNS,
        "confidence",
        "delta_mode",
        "zscore_epsilon",
        *DELTA_FEATURE_COLUMNS,
        *MISSING_FEATURE_COLUMNS,
    ]
    if include_link_window_stats:
        fields.extend(LINK_WINDOW_STAT_FEATURE_COLUMNS)
    if include_heatmap_features:
        fields.extend(HEATMAP_FEATURE_COLUMNS)
    fields.extend(["label_binary", "label_cell", "true_row", "true_col"])
    return fields


def write_dataset_csv(
    rows: list[dict[str, Any]],
    output_path: str | Path,
    include_heatmap_features: bool = True,
    include_link_window_stats: bool = False,
) -> None:
    """Write ML dataset rows to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = dataset_fieldnames(
        include_heatmap_features=include_heatmap_features,
        include_link_window_stats=include_link_window_stats,
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _current_link_means(records: list[dict[str, Any]]) -> dict[str, float]:
    return {link: _mean(values) for link, values in _current_link_values(records).items()}


def _current_link_values(records: list[dict[str, Any]]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for record in records:
        if not is_directed_rti_record(record):
            continue
        link = record["link_key"]
        grouped.setdefault(link, []).append(float(record["rssi"]))
    return grouped


def _link_window_stat_features(
    current_values: dict[str, list[float]],
    baseline_means: dict[str, Any],
) -> dict[str, float | int]:
    """Return optional detailed RSSI statistics in stable directed-link order."""
    reference_count = max((len(values) for values in current_values.values()), default=0)
    features: dict[str, float | int] = {}
    for link in DIRECTED_FEATURE_LINKS:
        values = current_values.get(link, [])
        count = len(values)
        mean_rssi = _mean(values)
        std_rssi = _population_std(values)
        min_rssi = min(values) if values else 0.0
        max_rssi = max(values) if values else 0.0
        baseline_mean = finite_float(baseline_means.get(link), default=0.0)
        features[link_to_column("link_mean_rssi", link)] = mean_rssi
        features[link_to_column("link_std_rssi", link)] = std_rssi
        features[link_to_column("link_min_rssi", link)] = min_rssi
        features[link_to_column("link_max_rssi", link)] = max_rssi
        features[link_to_column("link_rssi_range", link)] = max_rssi - min_rssi if values else 0.0
        features[link_to_column("link_packet_count", link)] = count
        features[link_to_column("link_missing_ratio", link)] = (
            1.0 - (count / reference_count) if reference_count else 1.0
        )
        features[link_to_column("link_delta_mean_from_baseline", link)] = mean_rssi - baseline_mean if values else 0.0
        features[link_to_column("link_delta_std_from_baseline", link)] = std_rssi
    return features


def trim_records_by_time(
    records: list[dict[str, Any]],
    trim_start_seconds: float = 0.0,
    trim_end_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Remove start/end transition periods from a session."""
    if trim_start_seconds < 0.0 or trim_end_seconds < 0.0:
        raise ValueError("trim seconds must be greater than or equal to 0")
    if not records:
        return []
    start_ts = float(records[0]["pc_time_unix"]) + float(trim_start_seconds)
    end_ts = float(records[-1]["pc_time_unix"]) - float(trim_end_seconds)
    if end_ts < start_ts:
        return []
    return [record for record in records if start_ts <= float(record["pc_time_unix"]) <= end_ts]


def session_duration(records: list[dict[str, Any]]) -> float:
    """Return duration in seconds for a record list."""
    if len(records) < 2:
        return 0.0
    return max(0.0, float(records[-1]["pc_time_unix"]) - float(records[0]["pc_time_unix"]))


def _reconstruct_feature_heatmap(
    y: list[float],
    active_links: list[str],
    geometry: dict[str, Any] | None,
    baseline: dict[str, Any],
    confidence: str,
    rti_feature_config: dict[str, Any],
    smoother: TemporalHeatmapSmoother | None = None,
) -> list[list[float]]:
    if geometry is None:
        return [[0.0 for _ in range(4)] for _ in range(4)]
    link_weights = compute_link_weights(
        active_links,
        baseline,
        mode=rti_feature_config["link_weighting"],
        epsilon=rti_feature_config["link_weight_epsilon"],
    )
    result = reconstruct_heatmap(
        y,
        active_links,
        geometry,
        ellipse_lambda=rti_feature_config["ellipse_lambda"],
        link_weights=ordered_link_weight_values(active_links, link_weights),
        weight_model=rti_feature_config["weight_model"],
    )
    frame = {
        "confidence": confidence,
        "heatmap": result["heatmap"],
        "peak_cell": result["peak_cell"],
    }
    (smoother or TemporalHeatmapSmoother(rti_feature_config["smoothing_alpha"])).apply_to_frame(frame)
    return frame["heatmap"]


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _population_std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean_value = _mean(values)
    return math.sqrt(sum((value - mean_value) ** 2 for value in values) / len(values))


def finite_float(value: Any, default: float = 0.0) -> float:
    """Convert to a finite float for training/prediction matrices."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return parsed
