from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_new_recordings import (
    audit_logical_session,
    build_manifest_rows,
)


NODE_IDS = tuple(str(node_id) for node_id in range(1, 7))
EXPECTED_DIRECTED = {f"{tx}->{rx}" for tx in NODE_IDS for rx in NODE_IDS if tx != rx}
EXPECTED_AP = {f"{tx}->0" for tx in NODE_IDS}
EXPECTED_TOTAL = EXPECTED_DIRECTED | EXPECTED_AP


def test_logical_session_aggregates_multiple_clean_csv_chunks(tmp_path: Path) -> None:
    logs_root = tmp_path / "wifi_sensing_logs"
    session = logs_root / "baseline_empty_room_nodes6_20260603_10min"
    first = session / "20260603_212820" / "processed" / "clean_20260603_212820.csv"
    second = session / "20260603_213041" / "processed" / "clean_20260603_213041.csv"
    write_clean_csv(first, start_ts=1000.0, seq_offset=0)
    write_clean_csv(second, start_ts=1600.0, seq_offset=100)

    expected_session = {
        "logical_session_id": "baseline_empty_room_nodes6_20260603_10min",
        "label": "EMPTY",
        "cell": "",
        "row": "",
        "col": "",
        "repeat": "",
        "expected_duration_seconds": 600.0,
    }

    session_row, link_rows, manifest_rows = audit_logical_session(
        logs_root=logs_root,
        expected_session=expected_session,
        expected_directed=EXPECTED_DIRECTED,
        expected_ap=EXPECTED_AP,
        expected_total=EXPECTED_TOTAL,
    )

    assert session_row["clean_csv_count"] == 2
    assert float(session_row["duration_seconds"]) == 600.0
    assert session_row["total_rows"] == 72
    assert session_row["total_links"] == 36
    assert session_row["directed_rti_links"] == 30
    assert session_row["ap_fallback_links"] == 6
    assert session_row["missing_directed_link_count"] == 0
    assert session_row["quality_status"] == "OK"
    assert len([row for row in link_rows if row["present"]]) == 36
    assert [row["chunk_index"] for row in manifest_rows] == [1, 2]
    assert manifest_rows[0]["session_id"].endswith("__chunk_01")
    assert manifest_rows[1]["session_id"].endswith("__chunk_02")
    assert manifest_rows[0]["logical_session_id"] == expected_session["logical_session_id"]


def test_single_chunk_manifest_keeps_logical_session_id() -> None:
    expected_session = {
        "logical_session_id": "ml_static_cell_01_r0_c0_repeat_1",
        "label": "OCCUPIED",
        "cell": 1,
        "row": 0,
        "col": 0,
        "repeat": 1,
    }
    session_row = {"quality_status": "OK", "notes": ""}

    rows = build_manifest_rows(expected_session, [Path("clean.csv")], session_row)

    assert rows == [
        {
            "session_id": "ml_static_cell_01_r0_c0_repeat_1",
            "clean_csv": "clean.csv",
            "label": "OCCUPIED",
            "cell": 1,
            "row": 0,
            "col": 0,
            "repeat": 1,
            "split": "train",
            "notes": "",
            "quality_status": "OK",
            "session_group": "ml_static_cell_01_r0_c0_repeat_1",
            "chunk_index": 1,
            "logical_session_id": "ml_static_cell_01_r0_c0_repeat_1",
        }
    ]


def write_clean_csv(path: Path, start_ts: float, seq_offset: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    seq = seq_offset
    for tx in NODE_IDS:
        rows.append(make_row(start_ts, tx, "0", seq))
        seq += 1
        for rx in NODE_IDS:
            if tx == rx:
                continue
            rows.append(make_row(start_ts, tx, rx, seq))
            seq += 1
    rows[-1]["pc_time_unix"] = f"{start_ts + 0.001:.3f}"
    if seq_offset:
        rows[-1]["pc_time_unix"] = f"{start_ts:.3f}"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pc_time_iso",
                "pc_time_unix",
                "src_ip",
                "src_port",
                "format",
                "tx",
                "rx",
                "seq",
                "rssi",
                "node_ts",
                "payload_json",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def make_row(ts: float, tx: str, rx: str, seq: int) -> dict[str, str]:
    return {
        "pc_time_iso": "2026-06-03T00:00:00.000",
        "pc_time_unix": f"{ts:.3f}",
        "src_ip": "192.0.2.81",
        "src_port": "5555",
        "format": "json",
        "tx": tx,
        "rx": rx,
        "seq": str(seq),
        "rssi": "-55.0",
        "node_ts": str(seq * 1000),
        "payload_json": f'{{"tx":{tx},"rx":{rx},"rssi":-55,"seq":{seq},"node_ts":{seq * 1000}}}',
    }
