"""CSV IO helpers for logger clean CSV output."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable


REQUIRED_CLEAN_CSV_COLUMNS = (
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
)

DEFAULT_RTI_NODE_IDS = ("1", "2", "3", "4", "5", "6")


def directed_link_key(tx: Any, rx: Any) -> str:
    """Return the directed link key used by processing stages."""
    return f"{tx}->{rx}"


def expected_directed_links(node_ids: Iterable[Any] = DEFAULT_RTI_NODE_IDS) -> list[str]:
    """Return all non-self directed links for the configured RTI nodes."""
    ids = [str(node_id) for node_id in node_ids]
    return [directed_link_key(tx, rx) for tx in ids for rx in ids if tx != rx]


def is_directed_rti_record(
    record: dict[str, Any],
    node_ids: Iterable[Any] = DEFAULT_RTI_NODE_IDS,
) -> bool:
    """Return whether a record is a real node-to-node RTI link measurement."""
    valid_nodes = {str(node_id) for node_id in node_ids}
    tx, rx = _record_tx_rx(record)
    return tx in valid_nodes and rx in valid_nodes and tx != rx


def sort_records_by_time(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return records sorted by logger PC Unix timestamp."""
    return sorted(records, key=lambda record: record["pc_time_unix"])


def filter_directed_rti_records(
    records: Iterable[dict[str, Any]],
    node_ids: Iterable[Any] = DEFAULT_RTI_NODE_IDS,
) -> list[dict[str, Any]]:
    """Return only ESP-NOW directed node-to-node records used by RTI."""
    return [record for record in records if is_directed_rti_record(record, node_ids=node_ids)]


def load_clean_csv(path: str | Path) -> list[dict[str, Any]]:
    """Load and normalise a clean CSV file produced by the UDP logger."""
    csv_path = Path(path)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        _validate_required_columns(reader.fieldnames, csv_path)

        records = []
        for row_number, row in enumerate(reader, start=2):
            if _is_empty_row(row):
                continue
            records.append(_normalise_row(row, row_number, csv_path))

    return sort_records_by_time(records)


def _validate_required_columns(fieldnames: list[str] | None, path: Path) -> None:
    if fieldnames is None:
        raise ValueError(f"{path} is missing a CSV header row")

    missing = [name for name in REQUIRED_CLEAN_CSV_COLUMNS if name not in fieldnames]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"{path} is missing required clean CSV columns: {missing_text}")


def _is_empty_row(row: dict[str, str | None]) -> bool:
    return all(value is None or value.strip() == "" for value in row.values())


def _normalise_row(row: dict[str, str | None], row_number: int, path: Path) -> dict[str, Any]:
    tx = _required_string(row, "tx", row_number, path)
    rx = _required_string(row, "rx", row_number, path)

    record = {
        "pc_time_iso": _string_value(row, "pc_time_iso"),
        "pc_time_unix": _required_float(row, "pc_time_unix", row_number, path),
        "src_ip": _string_value(row, "src_ip"),
        "src_port": _optional_int(row, "src_port"),
        "format": _string_value(row, "format"),
        "tx": tx,
        "rx": rx,
        "seq": _required_int(row, "seq", row_number, path),
        "rssi": _required_float(row, "rssi", row_number, path),
        "node_ts": _string_value(row, "node_ts"),
        "payload_json": _string_value(row, "payload_json"),
    }
    record["link_key"] = directed_link_key(tx, rx)
    return record


def _record_tx_rx(record: dict[str, Any]) -> tuple[str, str]:
    tx = record.get("tx")
    rx = record.get("rx")
    if tx is not None and rx is not None:
        return str(tx), str(rx)

    link_key = str(record.get("link_key", ""))
    if "->" in link_key:
        left, right = link_key.split("->", maxsplit=1)
        return left, right

    return "", ""


def _string_value(row: dict[str, str | None], field: str) -> str:
    value = row.get(field)
    return "" if value is None else value.strip()


def _required_string(row: dict[str, str | None], field: str, row_number: int, path: Path) -> str:
    value = _string_value(row, field)
    if value == "":
        raise ValueError(f"{path} row {row_number} has empty required field: {field}")
    return value


def _required_int(row: dict[str, str | None], field: str, row_number: int, path: Path) -> int:
    value = _required_string(row, field, row_number, path)
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{path} row {row_number} has invalid integer field {field}: {value}") from exc


def _required_float(row: dict[str, str | None], field: str, row_number: int, path: Path) -> float:
    value = _required_string(row, field, row_number, path)
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{path} row {row_number} has invalid float field {field}: {value}") from exc


def _optional_int(row: dict[str, str | None], field: str) -> int | str:
    value = _string_value(row, field)
    if value == "":
        return ""
    try:
        return int(value)
    except ValueError:
        return value
