import csv

import pytest

from host.processing.io import directed_link_key, expected_directed_links, is_directed_rti_record, load_clean_csv


FIELDNAMES = [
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
]


def write_clean_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_row(**overrides):
    row = {
        "pc_time_iso": "2026-04-24T00:41:34.000",
        "pc_time_unix": "1776991294.500000",
        "src_ip": "192.0.2.10",
        "src_port": "5555",
        "format": "json",
        "tx": "1",
        "rx": "2",
        "seq": "42",
        "rssi": "-61.25",
        "node_ts": "123456",
        "payload_json": '{"tx":"1","rx":"2","seq":42,"rssi":-61.25}',
    }
    row.update(overrides)
    return row


def test_directed_link_key():
    assert directed_link_key("1", "2") == "1->2"


def test_load_clean_csv_converts_types(tmp_path):
    csv_path = tmp_path / "clean.csv"
    write_clean_csv(csv_path, [clean_row()])

    records = load_clean_csv(csv_path)

    assert len(records) == 1
    record = records[0]
    assert record["tx"] == "1"
    assert record["rx"] == "2"
    assert record["seq"] == 42
    assert record["rssi"] == -61.25
    assert record["pc_time_unix"] == 1776991294.5
    assert record["src_port"] == 5555
    assert record["node_ts"] == "123456"
    assert record["link_key"] == "1->2"


def test_load_clean_csv_sorts_by_time(tmp_path):
    csv_path = tmp_path / "clean.csv"
    write_clean_csv(
        csv_path,
        [
            clean_row(pc_time_unix="3.0", seq="3"),
            clean_row(pc_time_unix="1.0", seq="1"),
            clean_row(pc_time_unix="2.0", seq="2"),
            {name: "" for name in FIELDNAMES},
        ],
    )

    records = load_clean_csv(csv_path)

    assert [record["seq"] for record in records] == [1, 2, 3]


def test_load_clean_csv_missing_columns(tmp_path):
    csv_path = tmp_path / "clean.csv"
    fieldnames = [name for name in FIELDNAMES if name != "payload_json"]
    write_clean_csv(csv_path, [clean_row()], fieldnames=fieldnames)

    with pytest.raises(ValueError, match="missing required clean CSV columns: payload_json"):
        load_clean_csv(csv_path)


def test_directed_links_are_separate(tmp_path):
    csv_path = tmp_path / "clean.csv"
    write_clean_csv(
        csv_path,
        [
            clean_row(tx="1", rx="2", seq="1"),
            clean_row(tx="2", rx="1", seq="2"),
        ],
    )

    records = load_clean_csv(csv_path)

    assert {record["link_key"] for record in records} == {"1->2", "2->1"}


def test_expected_directed_links_for_six_nodes():
    links = expected_directed_links(["1", "2", "3", "4", "5", "6"])

    assert len(links) == 30
    assert "1->2" in links
    assert "6->5" in links
    assert "1->1" not in links
    assert "1->0" not in links


def test_is_directed_rti_record_excludes_ap_fallback():
    assert is_directed_rti_record({"tx": "1", "rx": "2"})
    assert not is_directed_rti_record({"tx": "1", "rx": "0"})
    assert not is_directed_rti_record({"tx": "1", "rx": "1"})
