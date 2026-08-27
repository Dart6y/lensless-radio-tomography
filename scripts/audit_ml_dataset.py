"""Audit recorded clean CSV sessions before ML dataset training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from host.ml.cell_mapping import cell_to_row_col
from host.processing.io import DEFAULT_RTI_NODE_IDS, expected_directed_links, is_directed_rti_record, load_clean_csv


MANIFEST_COLUMNS = ["session_id", "clean_csv", "label", "cell", "row", "col", "split", "notes", "quality_status"]
LIKELY_SESSION_KEYWORDS = (
    "ml",
    "empty",
    "baseline",
    "static",
    "occupied",
    "movement",
    "live",
    "rti",
)
LOW_ROW_COUNT_THRESHOLD = 100
LOW_LINK_PPS_THRESHOLD = 0.05
UNSTABLE_RSSI_STD_THRESHOLD = 8.0


def discover_clean_csv_files(logs_root: str | Path) -> list[Path]:
    """Return likely ML-related clean CSV files under a logs root."""
    root = Path(logs_root)
    if not root.exists():
        raise FileNotFoundError(f"logs root does not exist: {root}")

    files = []
    for path in root.rglob("processed/clean_*.csv"):
        text = str(path.relative_to(root)).lower()
        if any(keyword in text for keyword in LIKELY_SESSION_KEYWORDS):
            files.append(path)
    return sorted(files)


def audit_dataset(
    logs_root: str | Path = "wifi_sensing_logs",
    output_dir: str | Path = "data/ml/audit",
    expected_nodes: int = 6,
    min_duration_seconds: float = 90.0,
    expected_directed_links_count: int = 30,
    expected_total_links: int = 36,
    window_seconds: float = 2.0,
    min_active_links: int = 20,
) -> dict[str, Any]:
    """Run the dataset audit and write JSON, CSV, and PNG outputs."""
    logs_root_path = Path(logs_root)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    clean_csvs = discover_clean_csv_files(logs_root_path)
    node_ids = tuple(str(node_id) for node_id in range(1, expected_nodes + 1))
    expected_ap_links = [f"{node_id}->0" for node_id in node_ids]
    expected_rti_links = expected_directed_links(node_ids)

    session_rows: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    for clean_csv in clean_csvs:
        audit = audit_clean_csv(
            clean_csv,
            logs_root_path,
            node_ids=node_ids,
            expected_ap_links=expected_ap_links,
            expected_rti_links=expected_rti_links,
            expected_directed_links_count=expected_directed_links_count,
            expected_total_links=expected_total_links,
            min_duration_seconds=min_duration_seconds,
            window_seconds=window_seconds,
            min_active_links=min_active_links,
        )
        session_rows.append(audit["session"])
        link_rows.extend(audit["links"])

    suspicious_rows = [row for row in session_rows if row["quality_status"] == "SUSPICIOUS"]
    _write_csv(output_path / "dataset_audit_sessions.csv", session_rows)
    _write_csv(output_path / "dataset_audit_link_quality.csv", link_rows)
    _write_csv(output_path / "bad_or_suspicious_sessions.csv", suspicious_rows)
    summary = _summary_payload(
        session_rows,
        logs_root_path,
        expected_nodes,
        min_duration_seconds,
        expected_directed_links_count,
        expected_total_links,
        window_seconds,
        min_active_links,
    )
    (output_path / "dataset_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_manifest_draft(session_rows, Path("data/ml/ml_manifest_spunnn_draft.csv"))
    plot_link_coverage(session_rows, output_path / "link_coverage_overview.png", expected_total_links)
    return {
        "summary": summary,
        "sessions": session_rows,
        "links": link_rows,
        "suspicious": suspicious_rows,
        "output_dir": str(output_path),
    }


def audit_clean_csv(
    clean_csv: str | Path,
    logs_root: str | Path,
    node_ids: tuple[str, ...] = DEFAULT_RTI_NODE_IDS,
    expected_ap_links: list[str] | None = None,
    expected_rti_links: list[str] | None = None,
    expected_directed_links_count: int = 30,
    expected_total_links: int = 36,
    min_duration_seconds: float = 90.0,
    window_seconds: float = 2.0,
    min_active_links: int = 20,
) -> dict[str, Any]:
    """Audit one clean CSV and return session/link rows."""
    path = Path(clean_csv)
    root = Path(logs_root)
    expected_ap_links = expected_ap_links or [f"{node_id}->0" for node_id in node_ids]
    expected_rti_links = expected_rti_links or expected_directed_links(node_ids)
    session_meta = infer_session_metadata(path, root)
    records = load_clean_csv(path)
    row_count = len(records)
    first_ts = records[0]["pc_time_unix"] if records else None
    last_ts = records[-1]["pc_time_unix"] if records else None
    duration_seconds = max(0.0, float(last_ts) - float(first_ts)) if first_ts is not None and last_ts is not None else 0.0
    packets_per_second = row_count / duration_seconds if duration_seconds > 0.0 else 0.0

    link_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        link_groups[str(record["link_key"])].append(record)
    unique_links = sorted(link_groups)
    ap_links = sorted(link for link in unique_links if _is_ap_fallback_link(link, node_ids))
    directed_links = sorted(link for link in unique_links if _is_directed_link_key(link, node_ids))
    missing_ap_links = [link for link in expected_ap_links if link not in ap_links]
    missing_directed_links = [link for link in expected_rti_links if link not in directed_links]
    node_ids_present = _node_ids_present(records, node_ids)
    missing_node_ids = [node_id for node_id in node_ids if node_id not in node_ids_present]
    window_stats = _window_quality(records, node_ids, window_seconds, min_active_links)
    link_rows = [
        _link_quality_row(
            session_meta,
            path,
            link_key,
            link_groups.get(link_key, []),
            duration_seconds,
            node_ids,
        )
        for link_key in sorted(set(expected_ap_links + expected_rti_links + unique_links))
    ]
    suspicious_reasons = _suspicious_reasons(
        session_meta,
        row_count,
        duration_seconds,
        len(directed_links),
        len(unique_links),
        len(ap_links),
        expected_directed_links_count,
        expected_total_links,
        missing_ap_links,
        missing_directed_links,
        missing_node_ids,
        window_stats,
        min_duration_seconds,
    )
    session_row = {
        **session_meta,
        "clean_csv": str(path),
        "row_count": row_count,
        "duration_seconds": round(duration_seconds, 3),
        "packets_per_second": round(packets_per_second, 3),
        "first_timestamp": "" if first_ts is None else float(first_ts),
        "last_timestamp": "" if last_ts is None else float(last_ts),
        "unique_link_count": len(unique_links),
        "ap_fallback_link_count": len(ap_links),
        "directed_rti_link_count": len(directed_links),
        "total_active_link_count": len(unique_links),
        "missing_ap_fallback_links": " ".join(missing_ap_links),
        "missing_directed_rti_links": " ".join(missing_directed_links),
        "missing_node_ids": " ".join(missing_node_ids),
        "window_count": window_stats["window_count"],
        "valid_window_count": window_stats["valid_window_count"],
        "low_confidence_window_count": window_stats["low_confidence_window_count"],
        "valid_frame_rate": round(window_stats["valid_frame_rate"], 4),
        "low_confidence_rate": round(window_stats["low_confidence_rate"], 4),
        "average_active_directed_links_per_window": round(window_stats["average_active_directed_links"], 3),
        "minimum_active_directed_links_per_window": window_stats["minimum_active_directed_links"],
        "quality_status": "SUSPICIOUS" if suspicious_reasons else "OK",
        "suspicious_reasons": "; ".join(suspicious_reasons),
    }
    return {"session": session_row, "links": link_rows}


def infer_session_metadata(clean_csv: Path, logs_root: Path) -> dict[str, Any]:
    """Infer likely label/cell metadata from a clean CSV path."""
    relative = clean_csv.relative_to(logs_root)
    session_group = relative.parts[0]
    session_folder = Path(*relative.parts[:-2]) if len(relative.parts) >= 3 else Path(session_group)
    session_id = _session_id_from_path(relative)
    text = str(relative).lower()
    label = "UNKNOWN"
    cell = ""
    row = ""
    col = ""
    if "empty" in text:
        label = "EMPTY"
    cell_match = re.search(r"ml_static_cell_(\d{1,2})", text)
    if cell_match:
        label = "OCCUPIED"
        cell_number = int(cell_match.group(1))
        try:
            row_col_match = re.search(r"_r(\d+)_c(\d+)_", text)
            if row_col_match:
                row_value, col_value = map(int, row_col_match.groups())
            else:
                row_value, col_value = cell_to_row_col(cell_number)
            cell = cell_number
            row = row_value
            col = col_value
        except ValueError:
            cell = cell_number
    elif "occupied" in text:
        label = "OCCUPIED"
    elif "movement" in text or "live" in text:
        label = "UNKNOWN"

    return {
        "session_id": session_id,
        "session_group": session_group,
        "session_folder": str(session_folder),
        "likely_label": label,
        "label_binary": "" if label == "UNKNOWN" else label,
        "label_cell": cell,
        "cell": cell,
        "row": row,
        "col": col,
    }


def write_manifest_draft(session_rows: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write a quality-aware manifest draft from audited labelled sessions."""
    rows = []
    for session in session_rows:
        label = session.get("label_binary", "")
        if label not in {"EMPTY", "OCCUPIED"}:
            continue
        if label == "OCCUPIED" and session.get("label_cell") == "":
            continue
        rows.append(
            {
                "session_id": session["session_id"],
                "clean_csv": session["clean_csv"],
                "label": label,
                "cell": "" if label == "EMPTY" else session["label_cell"],
                "row": "" if label == "EMPTY" else session["row"],
                "col": "" if label == "EMPTY" else session["col"],
                "split": "auto",
                "notes": session.get("suspicious_reasons", ""),
                "quality_status": session["quality_status"],
            }
        )
    rows.sort(key=lambda row: (row["label"] != "EMPTY", str(row["cell"]).zfill(2), row["session_id"]))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(output, rows, fieldnames=MANIFEST_COLUMNS)


def plot_link_coverage(session_rows: list[dict[str, Any]], output_path: str | Path, expected_total_links: int) -> None:
    """Create a compact overview plot of link coverage and valid frame rate."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not session_rows:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "No sessions discovered", ha="center", va="center")
        fig.savefig(path)
        plt.close(fig)
        return

    labels = [str(row["session_id"]) for row in session_rows]
    x_values = list(range(len(session_rows)))
    directed_counts = [int(row["directed_rti_link_count"]) for row in session_rows]
    total_counts = [int(row["total_active_link_count"]) for row in session_rows]
    valid_rates = [float(row["valid_frame_rate"]) * expected_total_links for row in session_rows]

    fig, ax = plt.subplots(figsize=(max(10, len(session_rows) * 0.35), 5))
    ax.plot(x_values, directed_counts, label="directed RTI links", marker="o", linewidth=1)
    ax.plot(x_values, total_counts, label="total active links", marker="s", linewidth=1)
    ax.plot(x_values, valid_rates, label=f"valid frame rate x {expected_total_links}", marker="^", linewidth=1)
    ax.axhline(expected_total_links, color="0.7", linestyle="--", linewidth=1, label="expected total links")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("Count / scaled rate")
    ax.set_title("ML Dataset Link Coverage Overview")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _window_quality(
    records: list[dict[str, Any]],
    node_ids: tuple[str, ...],
    window_seconds: float,
    min_active_links: int,
) -> dict[str, Any]:
    if window_seconds <= 0:
        raise ValueError("window_seconds must be greater than 0")
    if not records:
        return {
            "window_count": 0,
            "valid_window_count": 0,
            "low_confidence_window_count": 0,
            "valid_frame_rate": 0.0,
            "low_confidence_rate": 0.0,
            "average_active_directed_links": 0.0,
            "minimum_active_directed_links": 0,
        }

    origin = float(records[0]["pc_time_unix"])
    windows: dict[int, set[str]] = defaultdict(set)
    for record in records:
        window_index = int((float(record["pc_time_unix"]) - origin) // window_seconds)
        if is_directed_rti_record(record, node_ids=node_ids):
            windows[window_index].add(str(record["link_key"]))
        else:
            windows.setdefault(window_index, set())

    active_counts = [len(windows[index]) for index in sorted(windows)]
    valid_count = sum(1 for count in active_counts if count >= min_active_links)
    window_count = len(active_counts)
    low_count = window_count - valid_count
    return {
        "window_count": window_count,
        "valid_window_count": valid_count,
        "low_confidence_window_count": low_count,
        "valid_frame_rate": valid_count / window_count if window_count else 0.0,
        "low_confidence_rate": low_count / window_count if window_count else 0.0,
        "average_active_directed_links": fmean(active_counts) if active_counts else 0.0,
        "minimum_active_directed_links": min(active_counts) if active_counts else 0,
    }


def _link_quality_row(
    session_meta: dict[str, Any],
    clean_csv: Path,
    link_key: str,
    records: list[dict[str, Any]],
    duration_seconds: float,
    node_ids: tuple[str, ...],
) -> dict[str, Any]:
    rssis = [float(record["rssi"]) for record in records]
    seqs = [int(record["seq"]) for record in records]
    packet_count = len(records)
    pps = packet_count / duration_seconds if duration_seconds > 0 else 0.0
    duplicate_count = _duplicate_count(seqs)
    lost_count = _lost_count(seqs)
    flags = []
    if packet_count == 0 or pps < LOW_LINK_PPS_THRESHOLD:
        flags.append("LOW_PACKET_COUNT")
    if lost_count > packet_count * 0.5 and packet_count > 0:
        flags.append("HIGH_SEQ_GAP_COUNT")
    if len(rssis) >= 2 and pstdev(rssis) > UNSTABLE_RSSI_STD_THRESHOLD:
        flags.append("UNSTABLE_RSSI_STD")

    return {
        "session_id": session_meta["session_id"],
        "clean_csv": str(clean_csv),
        "link_key": link_key,
        "link_type": "AP_FALLBACK" if _is_ap_fallback_link(link_key, node_ids) else "DIRECTED_RTI"
        if _is_directed_link_key(link_key, node_ids)
        else "OTHER",
        "packet_count": packet_count,
        "pps": round(pps, 4),
        "mean_rssi": "" if not rssis else round(fmean(rssis), 4),
        "std_rssi": "" if len(rssis) < 2 else round(pstdev(rssis), 4),
        "lost_count": lost_count,
        "duplicate_count": duplicate_count,
        "quality_flags": " ".join(flags),
    }


def _suspicious_reasons(
    session_meta: dict[str, Any],
    row_count: int,
    duration_seconds: float,
    directed_link_count: int,
    total_link_count: int,
    ap_link_count: int,
    expected_directed_links_count: int,
    expected_total_links: int,
    missing_ap_links: list[str],
    missing_directed_links: list[str],
    missing_node_ids: list[str],
    window_stats: dict[str, Any],
    min_duration_seconds: float,
) -> list[str]:
    reasons = []
    if directed_link_count < expected_directed_links_count:
        reasons.append(f"missing directed RTI links ({directed_link_count}/{expected_directed_links_count})")
    if total_link_count < expected_total_links:
        reasons.append(f"total links below expected ({total_link_count}/{expected_total_links})")
    if missing_ap_links:
        reasons.append(f"missing AP fallback links: {' '.join(missing_ap_links)}")
    if window_stats["valid_frame_rate"] < 0.80:
        reasons.append(f"valid_frame_rate below 0.80 ({window_stats['valid_frame_rate']:.2f})")
    if window_stats["low_confidence_rate"] > 0.20:
        reasons.append(f"low_confidence_rate above 0.20 ({window_stats['low_confidence_rate']:.2f})")
    if session_meta.get("label_binary") == "OCCUPIED" and duration_seconds < min_duration_seconds:
        reasons.append(f"static cell duration below {min_duration_seconds:g}s ({duration_seconds:.1f}s)")
    if row_count < LOW_ROW_COUNT_THRESHOLD:
        reasons.append(f"row_count very low ({row_count})")
    if directed_link_count == 0 and ap_link_count > 0:
        reasons.append("only rx=0 AP fallback links present")
    if missing_node_ids:
        reasons.append(f"missing node IDs: {' '.join(missing_node_ids)}")
    if "ml_static_cell_" in str(session_meta.get("session_folder", "")).lower() and session_meta.get("label_cell") == "":
        reasons.append("static cell folder but cell mapping could not be inferred")
    if missing_directed_links:
        preview = " ".join(missing_directed_links[:8])
        suffix = " ..." if len(missing_directed_links) > 8 else ""
        reasons.append(f"missing directed links: {preview}{suffix}")
    return reasons


def _summary_payload(
    session_rows: list[dict[str, Any]],
    logs_root: Path,
    expected_nodes: int,
    min_duration_seconds: float,
    expected_directed_links_count: int,
    expected_total_links: int,
    window_seconds: float,
    min_active_links: int,
) -> dict[str, Any]:
    by_label: dict[str, int] = defaultdict(int)
    for row in session_rows:
        by_label[str(row.get("likely_label", "UNKNOWN"))] += 1
    return {
        "logs_root": str(logs_root),
        "session_count": len(session_rows),
        "ok_session_count": sum(1 for row in session_rows if row["quality_status"] == "OK"),
        "suspicious_session_count": sum(1 for row in session_rows if row["quality_status"] == "SUSPICIOUS"),
        "session_count_by_likely_label": dict(sorted(by_label.items())),
        "expected_nodes": expected_nodes,
        "min_duration_seconds": min_duration_seconds,
        "expected_directed_links": expected_directed_links_count,
        "expected_total_links": expected_total_links,
        "window_seconds": window_seconds,
        "min_active_links": min_active_links,
    }


def _session_id_from_path(relative: Path) -> str:
    stem = relative.stem.replace("clean_", "")
    top = relative.parts[0]
    if top.startswith("ml_static_cell_"):
        match = re.search(r"ml_static_cell_(\d{1,2})", top)
        return f"ml_static_cell_{int(match.group(1)):02d}" if match else top
    if top in {"empty_room_log", "RTI_baseline"}:
        return f"{top}_{stem}"
    return f"{top}_{stem}" if stem not in top else top


def _node_ids_present(records: list[dict[str, Any]], node_ids: tuple[str, ...]) -> set[str]:
    present = set()
    for record in records:
        tx = str(record.get("tx", ""))
        rx = str(record.get("rx", ""))
        if tx in node_ids:
            present.add(tx)
        if rx in node_ids:
            present.add(rx)
    return present


def _is_ap_fallback_link(link_key: str, node_ids: tuple[str, ...]) -> bool:
    if "->" not in link_key:
        return False
    tx, rx = link_key.split("->", maxsplit=1)
    return tx in node_ids and rx == "0"


def _is_directed_link_key(link_key: str, node_ids: tuple[str, ...]) -> bool:
    if "->" not in link_key:
        return False
    tx, rx = link_key.split("->", maxsplit=1)
    return is_directed_rti_record({"tx": tx, "rx": rx}, node_ids=node_ids)


def _duplicate_count(seqs: list[int]) -> int:
    seen = set()
    duplicates = 0
    for seq in seqs:
        if seq in seen:
            duplicates += 1
        seen.add(seq)
    return duplicates


def _lost_count(seqs: list[int]) -> int:
    if len(seqs) < 2:
        return 0
    lost = 0
    previous = seqs[0]
    for seq in seqs[1:]:
        if seq > previous:
            lost += max(0, seq - previous - 1)
        previous = seq
    return lost


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit ML clean CSV recordings before model training.")
    parser.add_argument("--logs-root", default="wifi_sensing_logs")
    parser.add_argument("--output-dir", default="data/ml/audit")
    parser.add_argument("--expected-nodes", type=int, default=6)
    parser.add_argument("--min-duration-seconds", type=float, default=90.0)
    parser.add_argument("--expected-directed-links", type=int, default=30)
    parser.add_argument("--expected-total-links", type=int, default=36)
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--min-active-links", type=int, default=20)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    result = audit_dataset(
        logs_root=args.logs_root,
        output_dir=args.output_dir,
        expected_nodes=args.expected_nodes,
        min_duration_seconds=args.min_duration_seconds,
        expected_directed_links_count=args.expected_directed_links,
        expected_total_links=args.expected_total_links,
        window_seconds=args.window_seconds,
        min_active_links=args.min_active_links,
    )
    summary = result["summary"]
    print(f"Audited {summary['session_count']} clean CSV sessions")
    print(f"OK: {summary['ok_session_count']}  SUSPICIOUS: {summary['suspicious_session_count']}")
    print(f"Outputs written to {result['output_dir']}")


if __name__ == "__main__":
    main()
