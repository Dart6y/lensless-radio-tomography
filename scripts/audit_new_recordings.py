"""Audit the June 2026 six-node RSSI RTI recordings before ML training."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.processing.io import DEFAULT_RTI_NODE_IDS, expected_directed_links, load_clean_csv


EXPECTED_TOTAL_LINKS = 36
EXPECTED_DIRECTED_LINKS = 30
EXPECTED_AP_LINKS = 6


def build_expected_sessions() -> list[dict[str, Any]]:
    """Return the fixed logical sessions expected for the new recording set."""
    sessions: list[dict[str, Any]] = [
        {
            "logical_session_id": "baseline_empty_room_nodes6_20260603_10min",
            "label": "EMPTY",
            "cell": "",
            "row": "",
            "col": "",
            "repeat": "",
            "expected_duration_seconds": 600.0,
        },
        {
            "logical_session_id": "empty_room_ml_nodes6_20260603_40min",
            "label": "EMPTY",
            "cell": "",
            "row": "",
            "col": "",
            "repeat": "",
            "expected_duration_seconds": 2400.0,
        },
    ]
    for repeat in (1, 2):
        for col in range(4):
            for row in range(4):
                cell = col * 4 + row + 1
                sessions.append(
                    {
                        "logical_session_id": f"ml_static_cell_{cell:02d}_r{row}_c{col}_repeat_{repeat}",
                        "label": "OCCUPIED",
                        "cell": cell,
                        "row": row,
                        "col": col,
                        "repeat": repeat,
                        "expected_duration_seconds": 120.0,
                    }
                )
    return sessions


def audit_new_recordings(
    logs_root: str | Path = "wifi_sensing_logs",
    output_dir: str | Path = "data/report/new_recording_audit",
    manifest_path: str | Path = "data/ml/ml_manifest_nodes6_20260603_draft.csv",
) -> dict[str, Any]:
    """Audit all expected logical recording folders and write report outputs."""
    logs_root = Path(logs_root)
    output_dir = Path(output_dir)
    manifest_path = Path(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    node_ids = tuple(str(node_id) for node_id in DEFAULT_RTI_NODE_IDS)
    expected_directed = set(expected_directed_links(node_ids))
    expected_ap = {f"{node_id}->0" for node_id in node_ids}
    expected_total = expected_directed | expected_ap

    session_rows: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    missing_folders: list[str] = []
    missing_clean_csv_folders: list[str] = []

    for expected in build_expected_sessions():
        session_row, session_link_rows, session_manifest_rows = audit_logical_session(
            logs_root=logs_root,
            expected_session=expected,
            expected_directed=expected_directed,
            expected_ap=expected_ap,
            expected_total=expected_total,
        )
        session_rows.append(session_row)
        link_rows.extend(session_link_rows)
        manifest_rows.extend(session_manifest_rows)
        if not session_row["folder_exists"]:
            missing_folders.append(session_row["folder"])
        if session_row["folder_exists"] and int(session_row["clean_csv_count"]) == 0:
            missing_clean_csv_folders.append(session_row["folder"])

    mark_extremely_low_packet_sessions(session_rows)

    bad_rows = [
        row
        for row in session_rows
        if row["quality_status"] == "SUSPICIOUS" or not row["folder_exists"] or int(row["clean_csv_count"]) == 0
    ]

    write_csv(output_dir / "new_recording_audit_sessions.csv", session_rows, SESSION_COLUMNS)
    write_csv(output_dir / "new_recording_audit_link_quality.csv", link_rows, LINK_COLUMNS)
    write_csv(output_dir / "new_recording_bad_or_suspicious_sessions.csv", bad_rows, SESSION_COLUMNS)
    write_csv(manifest_path, manifest_rows, MANIFEST_COLUMNS)

    ok_rows = [row for row in session_rows if row["quality_status"] == "OK"]
    suspicious_rows = [row for row in session_rows if row["quality_status"] == "SUSPICIOUS"]
    summary = {
        "expected_session_count": len(session_rows),
        "found_folder_count": sum(1 for row in session_rows if row["folder_exists"]),
        "missing_folders": missing_folders,
        "missing_clean_csv_folders": missing_clean_csv_folders,
        "clean_csv_count": sum(int(row["clean_csv_count"]) for row in session_rows),
        "clean_csv_count_by_logical_session": {
            row["logical_session_id"]: int(row["clean_csv_count"]) for row in session_rows
        },
        "ok_session_count": len(ok_rows),
        "suspicious_session_count": len(suspicious_rows),
        "all_ok_sessions_have_36_total_links": all(int(row["total_links"]) == EXPECTED_TOTAL_LINKS for row in ok_rows),
        "all_ok_sessions_have_30_directed_links": all(
            int(row["directed_rti_links"]) == EXPECTED_DIRECTED_LINKS for row in ok_rows
        ),
        "bad_or_suspicious_session_ids": [row["logical_session_id"] for row in bad_rows],
        "audit_outputs": {
            "sessions_csv": relative_path(output_dir / "new_recording_audit_sessions.csv"),
            "link_quality_csv": relative_path(output_dir / "new_recording_audit_link_quality.csv"),
            "summary_json": relative_path(output_dir / "new_recording_audit_summary.json"),
            "bad_or_suspicious_csv": relative_path(output_dir / "new_recording_bad_or_suspicious_sessions.csv"),
            "proposed_manifest": relative_path(manifest_path),
        },
    }
    (output_dir / "new_recording_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def audit_logical_session(
    logs_root: Path,
    expected_session: dict[str, Any],
    expected_directed: set[str],
    expected_ap: set[str],
    expected_total: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit one logical folder by aggregating all clean CSV chunks under it."""
    logical_session_id = str(expected_session["logical_session_id"])
    folder = logs_root / logical_session_id
    clean_csvs = sorted(folder.rglob("processed/clean_*.csv")) if folder.exists() else []
    notes: list[str] = []
    records: list[dict[str, Any]] = []
    read_errors: list[str] = []

    for clean_csv in clean_csvs:
        try:
            records.extend(load_clean_csv(clean_csv))
        except Exception as exc:  # pragma: no cover - defensive path
            read_errors.append(f"{relative_path(clean_csv)}: {exc}")

    if not folder.exists():
        notes.append("missing folder")
    if folder.exists() and not clean_csvs:
        notes.append("missing clean CSV")
    if read_errors:
        notes.extend(f"failed to read clean CSV: {error}" for error in read_errors)

    counts = Counter(str(record["link_key"]) for record in records)
    tx_ids = sorted({str(record["tx"]) for record in records}, key=node_sort_key)
    rx_ids = sorted({str(record["rx"]) for record in records}, key=node_sort_key)
    times = [float(record["pc_time_unix"]) for record in records]
    session_start_ts = min(times) if times else ""
    session_end_ts = max(times) if times else ""
    duration_seconds = (float(session_end_ts) - float(session_start_ts)) if times else 0.0

    directed_present = set(counts) & expected_directed
    ap_present = set(counts) & expected_ap
    total_present = set(counts) & expected_total
    missing_directed = sorted(expected_directed - directed_present, key=link_sort_key)
    missing_total = sorted(expected_total - total_present, key=link_sort_key)
    directed_counts = {link: counts.get(link, 0) for link in expected_directed}
    directed_values = list(directed_counts.values())
    lowest_5 = sorted(directed_counts.items(), key=lambda item: (item[1], link_sort_key(item[0])))[:5]

    folder_meta_ok = cell_mapping_ok(logical_session_id)
    if folder_meta_ok is False:
        notes.append("cell numbering does not match row/col metadata")

    expected_duration = float(expected_session["expected_duration_seconds"])
    if duration_seconds < expected_duration * 0.85:
        notes.append(f"duration shorter than expected ({duration_seconds:.1f}s vs {expected_duration:.0f}s)")
    if len(directed_present) < EXPECTED_DIRECTED_LINKS:
        notes.append(f"directed links <30 ({len(directed_present)})")
    if len(total_present) < EXPECTED_TOTAL_LINKS:
        notes.append(f"total links <36 ({len(total_present)})")
    if missing_directed:
        notes.append("one or more directed links missing")
    expected_nodes = set(DEFAULT_RTI_NODE_IDS)
    if ({tx for tx in tx_ids if tx in expected_nodes} != expected_nodes) and records:
        notes.append("one or more tx nodes missing")
    rx_nodes_no_ap = {rx for rx in rx_ids if rx != "0"}
    if ({rx for rx in rx_nodes_no_ap if rx in expected_nodes} != expected_nodes) and records:
        notes.append("one or more rx nodes missing")

    session_row = {
        "logical_session_id": logical_session_id,
        "folder": relative_path(folder),
        "folder_exists": folder.exists(),
        "label": expected_session["label"],
        "cell": expected_session["cell"],
        "row": expected_session["row"],
        "col": expected_session["col"],
        "repeat": expected_session["repeat"],
        "expected_duration_seconds": f"{expected_duration:.3f}",
        "clean_csv_count": len(clean_csvs),
        "clean_csv_files": "|".join(relative_path(path) for path in clean_csvs),
        "session_start_ts": f"{session_start_ts:.6f}" if times else "",
        "session_end_ts": f"{session_end_ts:.6f}" if times else "",
        "duration_seconds": f"{duration_seconds:.3f}",
        "duration_minutes": f"{duration_seconds / 60.0:.3f}",
        "total_rows": len(records),
        "unique_tx_node_ids": "|".join(tx_ids),
        "unique_rx_node_ids": "|".join(rx_ids),
        "total_links": len(total_present),
        "total_unique_links": len(total_present),
        "directed_rti_links": len(directed_present),
        "ap_fallback_links": len(ap_present),
        "missing_directed_link_count": len(missing_directed),
        "missing_directed_links": "|".join(missing_directed),
        "missing_total_link_count": len(missing_total),
        "missing_total_links": "|".join(missing_total),
        "samples_per_directed_link_min": min(directed_values) if directed_values else 0,
        "samples_per_directed_link_mean": f"{sum(directed_values) / len(directed_values):.3f}" if directed_values else "",
        "samples_per_directed_link_median": sorted(directed_values)[len(directed_values) // 2] if directed_values else "",
        "lowest_5_directed_links_by_sample_count": "|".join(f"{link}:{count}" for link, count in lowest_5),
        "cell_mapping_ok": "" if folder_meta_ok is None else folder_meta_ok,
        "quality_status": "SUSPICIOUS" if notes else "OK",
        "notes": "; ".join(notes),
    }

    link_rows = []
    for link in sorted(expected_total | set(counts), key=link_sort_key):
        tx, rx = split_link(link)
        link_rows.append(
            {
                "logical_session_id": logical_session_id,
                "clean_csv_count": len(clean_csvs),
                "clean_csv_files": "|".join(relative_path(path) for path in clean_csvs),
                "tx": tx,
                "rx": rx,
                "link": link,
                "link_type": "directed_rti"
                if link in expected_directed
                else ("ap_fallback" if link in expected_ap else "unexpected"),
                "sample_count": counts.get(link, 0),
                "present": counts.get(link, 0) > 0,
            }
        )

    manifest_rows = build_manifest_rows(expected_session, clean_csvs, session_row)
    return session_row, link_rows, manifest_rows


def build_manifest_rows(
    expected_session: dict[str, Any],
    clean_csvs: list[Path],
    session_row: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return one manifest row per clean CSV chunk for dataset-builder compatibility."""
    rows = []
    logical_session_id = str(expected_session["logical_session_id"])
    for index, clean_csv in enumerate(clean_csvs, start=1):
        session_id = logical_session_id
        if len(clean_csvs) > 1:
            session_id = f"{logical_session_id}__chunk_{index:02d}"
        rows.append(
            {
                "session_id": session_id,
                "clean_csv": relative_path(clean_csv),
                "label": expected_session["label"],
                "cell": expected_session["cell"],
                "row": expected_session["row"],
                "col": expected_session["col"],
                "repeat": expected_session["repeat"],
                "split": "train",
                "notes": session_row["notes"],
                "quality_status": session_row["quality_status"],
                "session_group": logical_session_id,
                "chunk_index": index,
                "logical_session_id": logical_session_id,
            }
        )
    return rows


def mark_extremely_low_packet_sessions(session_rows: list[dict[str, Any]]) -> None:
    """Mark packet-count outliers within matching expected-duration classes."""
    by_expected_duration: dict[str, list[dict[str, Any]]] = {}
    for row in session_rows:
        if int(row["clean_csv_count"]) > 0:
            by_expected_duration.setdefault(str(row["expected_duration_seconds"]), []).append(row)
    for rows in by_expected_duration.values():
        counts = sorted(int(row["total_rows"]) for row in rows)
        if not counts:
            continue
        median = counts[len(counts) // 2]
        if median <= 0:
            continue
        for row in rows:
            if int(row["total_rows"]) < median * 0.25:
                note = f"packet count extremely low vs similar sessions ({row['total_rows']} vs median {median})"
                row["notes"] = "; ".join(part for part in (row["notes"], note) if part)
                row["quality_status"] = "SUSPICIOUS"


def cell_mapping_ok(folder_name: str) -> bool | None:
    """Check ml_static_cell_XX_rR_cC_repeat_N numbering against row/col metadata."""
    match = re.fullmatch(r"ml_static_cell_(\d{2})_r(\d+)_c(\d+)_repeat_(\d+)", folder_name)
    if not match:
        return None
    cell, row, col, _repeat = (int(value) for value in match.groups())
    return cell == col * 4 + row + 1


def split_link(link: str) -> tuple[str, str]:
    if "->" not in link:
        return link, ""
    left, right = link.split("->", maxsplit=1)
    return left, right


def link_sort_key(link: str) -> tuple[int, int]:
    tx, rx = split_link(link)
    return node_sort_key(tx), node_sort_key(rx)


def node_sort_key(value: str) -> int:
    return int(value) if str(value).isdigit() else 999


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


SESSION_COLUMNS = [
    "logical_session_id",
    "folder",
    "folder_exists",
    "label",
    "cell",
    "row",
    "col",
    "repeat",
    "expected_duration_seconds",
    "clean_csv_count",
    "clean_csv_files",
    "session_start_ts",
    "session_end_ts",
    "duration_seconds",
    "duration_minutes",
    "total_rows",
    "unique_tx_node_ids",
    "unique_rx_node_ids",
    "total_links",
    "total_unique_links",
    "directed_rti_links",
    "ap_fallback_links",
    "missing_directed_link_count",
    "missing_directed_links",
    "missing_total_link_count",
    "missing_total_links",
    "samples_per_directed_link_min",
    "samples_per_directed_link_mean",
    "samples_per_directed_link_median",
    "lowest_5_directed_links_by_sample_count",
    "cell_mapping_ok",
    "quality_status",
    "notes",
]

LINK_COLUMNS = [
    "logical_session_id",
    "clean_csv_count",
    "clean_csv_files",
    "tx",
    "rx",
    "link",
    "link_type",
    "sample_count",
    "present",
]

MANIFEST_COLUMNS = [
    "session_id",
    "clean_csv",
    "label",
    "cell",
    "row",
    "col",
    "repeat",
    "split",
    "notes",
    "quality_status",
    "session_group",
    "chunk_index",
    "logical_session_id",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit new June 2026 six-node RSSI RTI recordings.")
    parser.add_argument("--logs-root", default="wifi_sensing_logs")
    parser.add_argument("--output-dir", default="data/report/new_recording_audit")
    parser.add_argument("--manifest", default="data/ml/ml_manifest_nodes6_20260603_draft.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    summary = audit_new_recordings(
        logs_root=args.logs_root,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
