"""Live AP RSSI disturbance monitoring for rx=0 proof-of-life records."""

from __future__ import annotations

import queue
import time
from collections import defaultdict, deque
from statistics import fmean, pstdev
from typing import Any, Deque


DEFAULT_NODE_IDS = ("1", "2", "3", "4", "5", "6")


def create_record_queue(maxsize: int = 2000) -> queue.Queue[dict[str, Any]]:
    """Create the queue used to decouple logger callbacks from live analysis."""
    return queue.Queue(maxsize=max(1, maxsize))


def enqueue_record(record_queue: queue.Queue[dict[str, Any]], record: dict[str, Any]) -> bool:
    """Try to enqueue a clean record without blocking the logger callback."""
    try:
        record_queue.put_nowait(record)
        return True
    except queue.Full:
        return False


class APRSSILiveAnalyzer:
    """Rolling AP RSSI monitor for rx=0 records.

    This is AP RSSI disturbance monitoring, not full directed ESP32-to-ESP32 RTI.
    """

    def __init__(
        self,
        window_seconds: float = 30.0,
        activity_threshold_db: float = 3.0,
        node_ids: tuple[str, ...] = DEFAULT_NODE_IDS,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than 0")

        self.window_seconds = float(window_seconds)
        self.activity_threshold_db = float(activity_threshold_db)
        self.node_ids = tuple(str(node_id) for node_id in node_ids)
        self.samples: dict[str, Deque[tuple[float, float]]] = defaultdict(deque)
        self.latest_stats: dict[str, dict[str, Any]] = {}

    def update(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Update rolling state from one clean logger record."""
        if str(record.get("rx")) != "0":
            return None

        tx = str(record["tx"])
        now = float(record.get("pc_time_unix", time.time()))
        rssi = float(record["rssi"])
        node_samples = self.samples[tx]
        node_samples.append((now, rssi))
        self._prune(tx, now)

        stats = self._build_node_stats(tx, now)
        self.latest_stats[tx] = stats
        return stats

    def process_queue(self, record_queue: queue.Queue[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Drain currently queued records and return a full node snapshot."""
        while True:
            try:
                record = record_queue.get_nowait()
            except queue.Empty:
                break
            try:
                self.update(record)
            finally:
                record_queue.task_done()
        return self.snapshot()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return current per-node AP RSSI status."""
        output = {}
        for node_id in self.node_ids:
            output[node_id] = self.latest_stats.get(node_id, _no_data_stats(node_id))
        return output

    def _prune(self, tx: str, now: float) -> None:
        cutoff = now - self.window_seconds
        node_samples = self.samples[tx]
        while node_samples and node_samples[0][0] < cutoff:
            node_samples.popleft()

    def _build_node_stats(self, tx: str, now: float) -> dict[str, Any]:
        values = [rssi for _, rssi in self.samples[tx]]
        latest_rssi = values[-1]
        mean_rssi = fmean(values)
        std_rssi = pstdev(values) if len(values) > 1 else 0.0
        activity = abs(latest_rssi - mean_rssi)

        return {
            "node_id": tx,
            "latest_rssi": latest_rssi,
            "mean_rssi": mean_rssi,
            "std_rssi": std_rssi,
            "packet_count": len(values),
            "last_update_time": now,
            "activity": activity,
            "status": "ACTIVE" if activity > self.activity_threshold_db else "STABLE",
        }


def _no_data_stats(node_id: str) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "latest_rssi": None,
        "mean_rssi": None,
        "std_rssi": None,
        "packet_count": 0,
        "last_update_time": None,
        "activity": None,
        "status": "NO DATA",
    }
