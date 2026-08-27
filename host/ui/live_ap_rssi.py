"""Local Matplotlib UI for live AP RSSI monitoring."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt


class LiveAPRSSIUI:
    """Simple local display for AP RSSI proof-of-life node status."""

    def __init__(self, node_ids: tuple[str, ...] = ("1", "2", "3", "4", "5", "6")) -> None:
        self.node_ids = tuple(str(node_id) for node_id in node_ids)
        self.fig, (self.rssi_ax, self.activity_ax) = plt.subplots(2, 1, figsize=(8, 6))

        x = list(range(len(self.node_ids)))
        self.rssi_bars = self.rssi_ax.bar(x, [0.0] * len(self.node_ids), color="#4c78a8")
        self.activity_bars = self.activity_ax.bar(x, [0.0] * len(self.node_ids), color="#f58518")

        for ax in (self.rssi_ax, self.activity_ax):
            ax.set_xticks(x)
            ax.set_xticklabels([f"Node {node_id}" for node_id in self.node_ids])
            ax.grid(axis="y", alpha=0.25)

        self.rssi_ax.set_ylabel("Latest RSSI (dBm)")
        self.rssi_ax.set_ylim(-100, 0)
        self.activity_ax.set_ylabel("Activity (dB)")
        self.activity_ax.set_ylim(0, 20)
        self.status_text = self.fig.text(0.5, 0.02, "NO DATA", ha="center")
        self.fig.tight_layout(rect=(0, 0.05, 1, 1))

    def update(self, snapshot: dict[str, dict[str, Any]]) -> None:
        """Update the display from analyzer snapshot data."""
        status_parts = []
        max_activity = 20.0

        for index, node_id in enumerate(self.node_ids):
            stats = snapshot.get(node_id, {})
            latest_rssi = stats.get("latest_rssi")
            activity = stats.get("activity")
            status = stats.get("status", "NO DATA")

            self.rssi_bars[index].set_height(0.0 if latest_rssi is None else float(latest_rssi))
            self.activity_bars[index].set_height(0.0 if activity is None else float(activity))
            if activity is not None:
                max_activity = max(max_activity, float(activity) + 2.0)

            status_parts.append(
                f"{node_id}: {status} "
                f"RSSI={_format_value(latest_rssi)} "
                f"activity={_format_value(activity)}"
            )

        self.activity_ax.set_ylim(0, max_activity)
        self.fig.suptitle(f"Live AP RSSI Monitor - {datetime.now().isoformat(timespec='seconds')}")
        self.status_text.set_text(" | ".join(status_parts))
        self.fig.canvas.draw_idle()
        plt.pause(0.001)


def _format_value(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.2f}"
