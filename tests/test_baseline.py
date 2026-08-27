import csv

from host.processing.baseline import (
    build_baseline,
    build_baseline_from_csv,
    load_baseline,
    save_baseline,
)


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


def clean_row(tx="1", rx="2", seq="1", rssi="-60.0", pc_time_unix="100.0"):
    return {
        "pc_time_iso": "2026-04-24T00:41:34.000",
        "pc_time_unix": pc_time_unix,
        "src_ip": "192.0.2.10",
        "src_port": "5555",
        "format": "json",
        "tx": tx,
        "rx": rx,
        "seq": seq,
        "rssi": rssi,
        "node_ts": "123456",
        "payload_json": '{"tx":"1","rx":"2","seq":1,"rssi":-60.0}',
    }


def write_clean_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def test_build_baseline_groups_by_directed_link():
    records = [
        {"link_key": "1->2", "rssi": -60.0, "pc_time_unix": 1.0},
        {"link_key": "1->2", "rssi": -62.0, "pc_time_unix": 2.0},
        {"link_key": "2->1", "rssi": -70.0, "pc_time_unix": 3.0},
    ]

    baseline = build_baseline(records, min_samples_per_link=1)

    assert set(baseline["link_stats"]) == {"1->2", "2->1"}
    assert baseline["link_counts"]["1->2"] == 2
    assert baseline["link_counts"]["2->1"] == 1


def test_build_baseline_ignores_ap_fallback_links():
    records = [
        {"tx": "1", "rx": "0", "link_key": "1->0", "rssi": -40.0, "pc_time_unix": 1.0},
        {"tx": "1", "rx": "2", "link_key": "1->2", "rssi": -60.0, "pc_time_unix": 2.0},
        {"tx": "2", "rx": "1", "link_key": "2->1", "rssi": -61.0, "pc_time_unix": 3.0},
    ]

    baseline = build_baseline(records, min_samples_per_link=1)

    assert set(baseline["link_means"]) == {"1->2", "2->1"}
    assert "1->0" not in baseline["link_counts"]


def test_build_baseline_computes_mean_count_min_max():
    records = [
        {"link_key": "1->2", "rssi": -60.0, "pc_time_unix": 10.0},
        {"link_key": "1->2", "rssi": -62.0, "pc_time_unix": 12.0},
        {"link_key": "1->2", "rssi": -58.0, "pc_time_unix": 11.0},
    ]

    baseline = build_baseline(records, min_samples_per_link=1)
    stats = baseline["link_stats"]["1->2"]

    assert baseline["link_means"]["1->2"] == -60.0
    assert baseline["link_counts"]["1->2"] == 3
    assert stats["count"] == 3
    assert stats["mean_rssi"] == -60.0
    assert round(stats["std_rssi"], 6) == round(1.632993161855452, 6)
    assert stats["min_rssi"] == -62.0
    assert stats["max_rssi"] == -58.0
    assert stats["first_ts"] == 10.0
    assert stats["last_ts"] == 12.0


def test_build_baseline_marks_weak_links():
    records = [
        {"link_key": "1->2", "rssi": -60.0, "pc_time_unix": 1.0},
        {"link_key": "1->2", "rssi": -61.0, "pc_time_unix": 2.0},
        {"link_key": "2->3", "rssi": -70.0, "pc_time_unix": 3.0},
    ]

    baseline = build_baseline(records, min_samples_per_link=2)

    assert baseline["weak_links"] == ["2->3"]


def test_save_and_load_baseline(tmp_path):
    baseline = build_baseline(
        [{"link_key": "1->2", "rssi": -60.0, "pc_time_unix": 1.0}],
        source_file="source.csv",
        min_samples_per_link=1,
    )
    output_path = tmp_path / "nested" / "baseline.json"

    save_baseline(baseline, output_path)
    loaded = load_baseline(output_path)

    assert loaded == baseline


def test_build_baseline_from_csv_uses_io_loader(tmp_path):
    csv_path = tmp_path / "clean.csv"
    output_path = tmp_path / "baseline" / "baseline.json"
    write_clean_csv(
        csv_path,
        [
            clean_row(seq="2", rssi="-62.0", pc_time_unix="2.0"),
            clean_row(seq="1", rssi="-60.0", pc_time_unix="1.0"),
            clean_row(tx="2", rx="1", seq="3", rssi="-70.0", pc_time_unix="3.0"),
        ],
    )

    baseline = build_baseline_from_csv(csv_path, output_path, min_samples_per_link=2)
    loaded = load_baseline(output_path)

    assert baseline == loaded
    assert baseline["source_file"] == str(csv_path)
    assert baseline["link_means"]["1->2"] == -61.0
    assert baseline["link_counts"]["1->2"] == 2
    assert baseline["link_counts"]["2->1"] == 1
    assert baseline["weak_links"] == ["2->1"]
