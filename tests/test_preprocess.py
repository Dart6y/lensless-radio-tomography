import csv

from host.processing.baseline import save_baseline
from host.processing.preprocess import (
    group_records_into_windows,
    process_csv_with_baseline,
    process_records,
    process_window,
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


def record(link_key="1->2", rssi=-60.0, pc_time_unix=1.0):
    tx, rx = link_key.split("->")
    return {
        "pc_time_iso": "2026-04-24T00:41:34.000",
        "pc_time_unix": pc_time_unix,
        "src_ip": "192.0.2.10",
        "src_port": 5555,
        "format": "json",
        "tx": tx,
        "rx": rx,
        "seq": 1,
        "rssi": rssi,
        "node_ts": "123456",
        "payload_json": "{}",
        "link_key": link_key,
    }


def clean_csv_row(tx="1", rx="2", seq="1", rssi="-60.0", pc_time_unix="1.0"):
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
        "payload_json": "{}",
    }


def write_clean_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def baseline_for(link_means):
    return {
        "created_at": "2026-04-24T00:00:00+00:00",
        "source_file": "baseline.csv",
        "min_samples_per_link": 1,
        "node_ids": ["1", "2", "3", "4", "5", "6"],
        "link_means": link_means,
        "link_counts": {key: 1 for key in link_means},
        "link_stats": {},
        "weak_links": [],
    }


def baseline_with_stats(link_means, link_stds):
    baseline = baseline_for(link_means)
    baseline["link_stats"] = {
        key: {"std_rssi": value}
        for key, value in link_stds.items()
    }
    return baseline


def test_group_records_into_windows():
    records = [
        record(pc_time_unix=2.1),
        record(pc_time_unix=1.0),
        record(pc_time_unix=1.4),
        record(pc_time_unix=3.2),
    ]

    windows = group_records_into_windows(records, window_seconds=1.0)

    assert [[r["pc_time_unix"] for r in window] for window in windows] == [
        [1.0, 1.4],
        [2.1],
        [3.2],
    ]


def test_group_records_into_overlapping_windows():
    records = [
        record(pc_time_unix=1.0),
        record(pc_time_unix=1.5),
        record(pc_time_unix=2.0),
        record(pc_time_unix=2.5),
    ]

    windows = group_records_into_windows(records, window_seconds=2.0, window_step_seconds=0.5)

    assert [[r["pc_time_unix"] for r in window] for window in windows] == [
        [1.0, 1.5, 2.0, 2.5],
        [1.5, 2.0, 2.5],
        [2.0, 2.5],
        [2.5],
    ]


def test_process_window_computes_rssi_change_magnitude():
    baseline = baseline_for({"1->2": -60.0})
    window = [
        record("1->2", rssi=-62.0, pc_time_unix=1.0),
        record("1->2", rssi=-64.0, pc_time_unix=1.2),
    ]

    frame = process_window(window, baseline, min_active_links=1)

    assert frame["active_links"] == ["1->2"]
    assert frame["y"] == [3.0]
    assert frame["packet_count"] == 2
    assert frame["active_measurement_count"] == 1
    assert frame["delta_mode"] == "absolute"


def test_process_window_zscore_delta_divides_by_baseline_std():
    baseline = baseline_with_stats({"1->2": -60.0}, {"1->2": 2.0})
    window = [
        record("1->2", rssi=-62.0, pc_time_unix=1.0),
        record("1->2", rssi=-66.0, pc_time_unix=1.2),
    ]

    frame = process_window(
        window,
        baseline,
        min_active_links=1,
        delta_mode="zscore",
        zscore_epsilon=1.0,
    )

    assert frame["active_links"] == ["1->2"]
    assert frame["y"] == [2.0]
    assert frame["delta_mode"] == "zscore"
    assert frame["zscore_epsilon"] == 1.0


def test_process_window_computes_link_weights_aligned_with_active_links():
    baseline = baseline_with_stats({"2->1": -61.0, "1->2": -60.0}, {"2->1": 4.0, "1->2": 2.0})
    window = [
        record("2->1", rssi=-65.0),
        record("1->2", rssi=-62.0),
        record("1->0", rssi=-50.0),
    ]

    frame = process_window(
        window,
        baseline,
        min_active_links=1,
        link_weighting="baseline_std",
        link_weight_epsilon=1.0,
    )

    assert frame["active_links"] == ["1->2", "2->1"]
    assert frame["link_weighting"] == "baseline_std"
    assert frame["link_weight_epsilon"] == 1.0
    assert frame["link_weights"] == {"1->2": 0.5, "2->1": 0.25}


def test_process_window_zscore_uses_epsilon_for_zero_small_missing_or_invalid_std():
    baseline = baseline_with_stats(
        {
            "1->2": -60.0,
            "2->1": -60.0,
            "2->3": -60.0,
            "3->2": -60.0,
        },
        {
            "1->2": 0.0,
            "2->1": 0.5,
            "3->2": None,
        },
    )
    window = [
        record("1->2", rssi=-64.0),
        record("2->1", rssi=-64.0),
        record("2->3", rssi=-64.0),
        record("3->2", rssi=-64.0),
    ]

    frame = process_window(
        window,
        baseline,
        min_active_links=1,
        delta_mode="zscore",
        zscore_epsilon=2.0,
    )

    assert frame["active_links"] == ["1->2", "2->1", "2->3", "3->2"]
    assert frame["y"] == [2.0, 2.0, 2.0, 2.0]


def test_process_window_ignores_links_missing_from_baseline():
    baseline = baseline_for({"1->2": -60.0})
    window = [
        record("1->2", rssi=-62.0),
        record("2->3", rssi=-80.0),
    ]

    frame = process_window(window, baseline, min_active_links=1)

    assert frame["active_links"] == ["1->2"]
    assert frame["y"] == [2.0]
    assert frame["packet_count"] == 2


def test_process_window_ignores_ap_fallback_links():
    baseline = baseline_for({"1->0": -40.0, "1->2": -60.0})
    window = [
        record("1->0", rssi=-50.0),
        record("1->2", rssi=-62.0),
    ]

    frame = process_window(window, baseline, min_active_links=1, delta_mode="zscore")

    assert frame["packet_count"] == 2
    assert frame["active_links"] == ["1->2"]
    assert frame["y"] == [2.0]


def test_process_window_valid_confidence():
    baseline = baseline_for({"1->2": -60.0, "2->3": -70.0})
    window = [record("1->2", rssi=-61.0), record("2->3", rssi=-72.0)]

    frame = process_window(window, baseline, min_active_links=2)

    assert frame["confidence"] == "VALID"


def test_process_window_low_confidence():
    baseline = baseline_for({"1->2": -60.0, "2->3": -70.0})
    window = [record("1->2", rssi=-61.0)]

    frame = process_window(window, baseline, min_active_links=2)

    assert frame["confidence"] == "LOW_CONFIDENCE"


def test_process_records_returns_ordered_frames():
    baseline = baseline_for({"1->2": -60.0})
    records = [
        record("1->2", rssi=-64.0, pc_time_unix=2.1),
        record("1->2", rssi=-61.0, pc_time_unix=1.0),
    ]

    frames = process_records(records, baseline, window_seconds=1.0, min_active_links=1)

    assert [frame["window_start_ts"] for frame in frames] == [1.0, 2.1]
    assert [frame["y"] for frame in frames] == [[1.0], [4.0]]


def test_active_links_are_sorted():
    baseline = baseline_for({"2->3": -70.0, "1->2": -60.0})
    window = [record("2->3", rssi=-75.0), record("1->2", rssi=-61.0)]

    frame = process_window(window, baseline, min_active_links=1)

    assert frame["active_links"] == ["1->2", "2->3"]
    assert frame["y"] == [1.0, 5.0]


def test_process_csv_with_baseline(tmp_path):
    csv_path = tmp_path / "clean.csv"
    baseline_path = tmp_path / "baseline.json"
    write_clean_csv(
        csv_path,
        [
            clean_csv_row(tx="1", rx="2", seq="1", rssi="-61.0", pc_time_unix="1.0"),
            clean_csv_row(tx="1", rx="2", seq="2", rssi="-63.0", pc_time_unix="1.2"),
            clean_csv_row(tx="2", rx="3", seq="3", rssi="-75.0", pc_time_unix="2.2"),
        ],
    )
    save_baseline(baseline_for({"1->2": -60.0, "2->3": -70.0}), baseline_path)

    frames = process_csv_with_baseline(
        str(csv_path),
        str(baseline_path),
        window_seconds=1.0,
        min_active_links=1,
    )

    assert len(frames) == 2
    assert frames[0]["active_links"] == ["1->2"]
    assert frames[0]["y"] == [2.0]
    assert frames[1]["active_links"] == ["2->3"]
    assert frames[1]["y"] == [5.0]
