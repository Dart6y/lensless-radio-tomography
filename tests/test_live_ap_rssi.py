import math

from host.live.ap_rssi_live import APRSSILiveAnalyzer, create_record_queue, enqueue_record


def record(tx="1", rx="0", rssi=-50.0, ts=100.0, seq=1):
    return {
        "pc_time_unix": ts,
        "tx": tx,
        "rx": rx,
        "rssi": rssi,
        "seq": seq,
    }


def test_queue_record_handling():
    q = create_record_queue()
    analyzer = APRSSILiveAnalyzer(window_seconds=30.0)

    assert enqueue_record(q, record(tx="1", rssi=-50.0))
    snapshot = analyzer.process_queue(q)

    assert q.empty()
    assert snapshot["1"]["latest_rssi"] == -50.0


def test_rolling_mean_std():
    analyzer = APRSSILiveAnalyzer(window_seconds=30.0)
    analyzer.update(record(tx="1", rssi=-50.0, ts=1.0))
    stats = analyzer.update(record(tx="1", rssi=-54.0, ts=2.0))

    assert stats["mean_rssi"] == -52.0
    assert math.isclose(stats["std_rssi"], 2.0)
    assert stats["packet_count"] == 2


def test_activity_score():
    analyzer = APRSSILiveAnalyzer(window_seconds=30.0)
    analyzer.update(record(tx="1", rssi=-50.0, ts=1.0))
    stats = analyzer.update(record(tx="1", rssi=-56.0, ts=2.0))

    assert stats["activity"] == 3.0


def test_active_and_stable_classification():
    analyzer = APRSSILiveAnalyzer(window_seconds=30.0, activity_threshold_db=2.0)
    analyzer.update(record(tx="1", rssi=-50.0, ts=1.0))
    active = analyzer.update(record(tx="1", rssi=-56.0, ts=2.0))
    stable = analyzer.update(record(tx="2", rssi=-60.0, ts=2.0))

    assert active["status"] == "ACTIVE"
    assert stable["status"] == "STABLE"


def test_ignores_non_rx_zero_records():
    analyzer = APRSSILiveAnalyzer(window_seconds=30.0)

    result = analyzer.update(record(tx="1", rx="2", rssi=-50.0))
    snapshot = analyzer.snapshot()

    assert result is None
    assert snapshot["1"]["status"] == "NO DATA"
