"""Local Matplotlib heat-map UI for reconstructed RTI frames."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ZERO_HEATMAP_4X4 = [
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
]

ROOM_STATUS_COLOURS = {
    "OCCUPIED": "#2ca02c",
    "EMPTY": "#d62728",
    "LOW_CONFIDENCE": "#f0c419",
}
HYBRID_DISPLAY_RAW = "raw"
HYBRID_DISPLAY_MARKER = "marker"
HYBRID_DISPLAY_BLOB = "blob"
HYBRID_DISPLAY_MODES = {HYBRID_DISPLAY_RAW, HYBRID_DISPLAY_MARKER, HYBRID_DISPLAY_BLOB}
DISPLAY_HEATMAP_RAW = "raw"
DISPLAY_HEATMAP_ML_BLOB = "ml_blob"
DISPLAY_HEATMAP_HYBRID_BLOB = "hybrid_blob"
DISPLAY_HEATMAP_BLOB_MODES = {DISPLAY_HEATMAP_ML_BLOB, DISPLAY_HEATMAP_HYBRID_BLOB}


def node_label_positions(geometry_config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return node label positions mapped from metres to heat-map display coordinates."""
    if not geometry_config:
        return []

    nodes = geometry_config.get("nodes", {})
    if not isinstance(nodes, dict):
        return []

    area_width = float(geometry_config.get("area_width_m", 2.0))
    area_height = float(geometry_config.get("area_height_m", 2.0))
    grid_rows = int(geometry_config.get("grid_rows", 4))
    grid_cols = int(geometry_config.get("grid_cols", 4))
    if area_width <= 0.0 or area_height <= 0.0 or grid_rows <= 0 or grid_cols <= 0:
        return []

    positions = []
    for node_id in sorted(nodes, key=_node_sort_key):
        try:
            x_m, y_m = nodes[node_id]
        except (TypeError, ValueError):
            continue
        positions.append(
            {
                "node_id": str(node_id),
                "label": f"Node {node_id}",
                "x": float(x_m) / area_width * grid_cols - 0.5,
                "y": float(y_m) / area_height * grid_rows - 0.5,
            }
        )
    return positions


def is_valid_display_frame(frame: dict[str, Any]) -> bool:
    """Return whether a frame is valid for updating the displayed heat map."""
    if frame.get("confidence") != "VALID":
        return False

    heatmap = frame.get("heatmap")
    return _is_4x4_heatmap(heatmap)


def frame_status_text(frame: dict[str, Any]) -> str:
    """Return a compact human-readable status line for a frame."""
    confidence = frame.get("confidence", "UNKNOWN")
    rti_room_status = frame.get("room_status")
    final_room_status = display_room_status(frame)
    presence_score = frame.get("presence_score")
    presence_threshold = frame.get("presence_threshold")
    packet_count = frame.get("packet_count", 0)
    active_count = frame.get("active_directed_measurement_count", frame.get("active_measurement_count", 0))
    peak_cell = frame.get("peak_cell")
    estimated_zone = "None" if peak_cell is None else f"row {peak_cell[0]}, col {peak_cell[1]}"
    lines = []
    if final_room_status is not None:
        lines.append(f"FINAL STATUS: {final_room_status}")
    if rti_room_status is not None:
        lines.append(f"RTI status: {rti_room_status}")
    if frame.get("presence_stabilised"):
        lines.append(
            f"Stable status: {frame.get('stable_room_status')} "
            f"({frame.get('presence_stabilisation_reason')})"
        )
    if presence_score is not None:
        lines.append(f"Presence score: {float(presence_score):.2f}")
    if presence_threshold is not None:
        lines.append(f"Threshold: {float(presence_threshold):.2f}")
    lines.append(
        f"{confidence} | packets={packet_count} | "
        f"active_measurements={active_count} | peak_cell={estimated_zone}"
    )
    if frame.get("held_previous_valid_frame"):
        lines.append("Holding last valid heat map")
    ml_text = ml_status_text(frame)
    if ml_text:
        lines.append(ml_text)
    hybrid_text = hybrid_status_text(frame)
    if hybrid_text:
        lines.append(hybrid_text)
    return "\n".join(lines)


def ml_status_text(frame: dict[str, Any]) -> str:
    """Return compact ML status text for display, if ML metadata is present."""
    if not frame.get("ml_enabled"):
        return ""
    presence = frame.get("ml_presence", "UNKNOWN")
    presence_proba = frame.get("ml_presence_proba")
    min_presence_proba = frame.get("ml_min_presence_proba")
    cell = frame.get("ml_predicted_cell")
    location_proba = frame.get("ml_location_proba")
    if presence == "OCCUPIED" and frame.get("ml_cell_displayed") and cell not in (None, ""):
        return (
            f"ML: {presence}, cell {cell}, "
            f"p={_format_optional_float(presence_proba)}, "
            f"cell_p={_format_optional_float(location_proba)}"
        )
    reason = frame.get("ml_cell_display_reason")
    reason_text = "" if reason in (None, "") else f", cell={reason}"
    return (
        f"ML: {presence}, occupied_p={_format_optional_float(presence_proba)}, "
        f"threshold={_format_optional_float(min_presence_proba)}{reason_text}"
    )


def hybrid_status_text(frame: dict[str, Any]) -> str:
    """Return compact hybrid position status text, when enabled."""
    if not frame.get("enable_hybrid_position"):
        return ""
    if not frame.get("hybrid_position_valid"):
        reason = frame.get("hybrid_position_reason", "UNKNOWN")
        return f"Hybrid position: hidden ({reason})"
    return (
        f"Hybrid position: {frame.get('hybrid_position_source')}, "
        f"row={_format_optional_float(frame.get('hybrid_position_row'))}, "
        f"col={_format_optional_float(frame.get('hybrid_position_col'))}, "
        f"conf={_format_optional_float(frame.get('hybrid_position_confidence'))}"
    )


def room_status_colour(room_status: str | None) -> str:
    """Return the display colour for a room-status badge."""
    return ROOM_STATUS_COLOURS.get(str(room_status), "#808080")


def display_room_status(frame: dict[str, Any]) -> str:
    """Return the room status that should control display-only UI state."""
    if frame.get("presence_stabilised") and frame.get("stable_room_status"):
        return str(frame["stable_room_status"])
    return str(frame.get("final_room_status", frame.get("room_status", frame.get("confidence", "UNKNOWN"))))


def matplotlib_backend_name() -> str:
    """Return the active Matplotlib backend name."""
    return str(plt.get_backend())


class HeatmapUI:
    """Small local Matplotlib UI for displaying 4 x 4 RTI heat-map frames."""

    def __init__(
        self,
        geometry_config: dict[str, Any] | None = None,
        show_nodes: bool = False,
        hold_last_valid: bool = True,
        clear_empty_heatmap: bool = False,
        show_rti_dot: bool = False,
        enable_blob_count: bool = False,
        hybrid_position_display_mode: str = HYBRID_DISPLAY_RAW,
        hybrid_blob_sigma: float = 0.45,
        hybrid_hide_ml_outline: bool = False,
        hybrid_hide_rti_dot: bool = False,
        display_heatmap_mode: str = DISPLAY_HEATMAP_RAW,
        hide_ml_outline_in_blob_mode: bool = True,
        hide_rti_dot_in_blob_mode: bool = True,
        show_window: bool = False,
    ) -> None:
        self.current_heatmap = [row[:] for row in ZERO_HEATMAP_4X4]
        self.last_update_time = None
        self.geometry_config = geometry_config
        self.show_nodes = show_nodes
        self.hold_last_valid = hold_last_valid
        self.clear_empty_heatmap = clear_empty_heatmap
        self.show_rti_dot = show_rti_dot
        self.enable_blob_count = enable_blob_count
        self.hybrid_position_display_mode = validate_hybrid_position_display_mode(hybrid_position_display_mode)
        self.hybrid_blob_sigma = validate_hybrid_blob_sigma(hybrid_blob_sigma)
        self.hybrid_hide_ml_outline = bool(hybrid_hide_ml_outline)
        self.hybrid_hide_rti_dot = bool(hybrid_hide_rti_dot)
        self.display_heatmap_mode = validate_display_heatmap_mode(display_heatmap_mode)
        self.hide_ml_outline_in_blob_mode = bool(hide_ml_outline_in_blob_mode)
        self.hide_rti_dot_in_blob_mode = bool(hide_rti_dot_in_blob_mode)
        self.show_window = show_window
        self.has_valid_heatmap = False

        self.fig, self.ax = plt.subplots()
        self.image = self.ax.imshow(self.current_heatmap, vmin=0.0, vmax=1.0, cmap="hot", origin="lower")
        self.fig.colorbar(self.image, ax=self.ax)
        self.room_badge = self.ax.text(
            0.02,
            1.08,
            "\u25a0",
            transform=self.ax.transAxes,
            color=room_status_colour(None),
            fontsize=14,
            ha="left",
            va="bottom",
        )
        self.room_status_text = self.ax.text(
            0.09,
            1.085,
            "ROOM STATUS: UNKNOWN",
            transform=self.ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
        self.status_text = self.ax.text(
            0.5,
            -0.16,
            "WAITING FOR DATA",
            transform=self.ax.transAxes,
            ha="center",
            va="top",
        )
        self.ml_cell_marker = Rectangle(
            (-0.5, -0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="deepskyblue",
            linewidth=2.0,
            linestyle="--",
            visible=False,
        )
        self.ax.add_patch(self.ml_cell_marker)
        (self.rti_centroid_marker,) = self.ax.plot(
            [],
            [],
            marker="o",
            markersize=7,
            markerfacecolor="black",
            markeredgecolor="white",
            markeredgewidth=0.8,
            linestyle="None",
            visible=False,
            zorder=6,
        )
        self.rti_blob_markers = self.ax.scatter(
            [],
            [],
            s=42,
            facecolors="black",
            edgecolors="white",
            linewidths=0.8,
            visible=False,
            zorder=7,
        )
        (self.hybrid_position_marker,) = self.ax.plot(
            [],
            [],
            marker="o",
            markersize=18,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.2,
            alpha=0.95,
            linestyle="None",
            visible=False,
            zorder=8,
        )
        self.ax.set_xticks(range(4))
        self.ax.set_yticks(range(4))
        self.ax.set_xlabel("Grid column")
        self.ax.set_ylabel("Grid row")
        self.node_artists = []
        if self.show_nodes:
            self._draw_node_labels()
        self.ax.set_title("WAITING FOR DATA")
        self.fig.tight_layout()
        if self.show_window:
            self.show()

    def show(self) -> None:
        """Show the Matplotlib figure without blocking the caller."""
        plt.ion()
        self.fig.canvas.draw_idle()
        plt.show(block=False)
        self.flush_events()

    def flush_events(self) -> None:
        """Flush pending GUI events when the active backend supports it."""
        self.fig.canvas.flush_events()
        if _is_interactive_backend():
            plt.pause(0.05)

    def save_snapshot(self, output_path: str | Path) -> None:
        """Save the current UI figure to a PNG file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path)

    def update(self, frame: dict[str, Any]) -> bool:
        """Update the UI for a frame and return whether the heat map changed."""
        updated_heatmap = False
        held_previous = False
        display_status = display_room_status(frame)

        if is_valid_display_frame(frame):
            # Blob mode is display-only: frame["heatmap"] remains the raw RTI reconstruction in JSONL.
            if self._should_use_display_heatmap(frame):
                self.current_heatmap = [list(row) for row in frame["display_heatmap"]]
            elif self.clear_empty_heatmap and display_status == "EMPTY":
                self.current_heatmap = [row[:] for row in ZERO_HEATMAP_4X4]
            elif self._should_show_hybrid_blob(frame, display_status):
                self.current_heatmap = hybrid_blob_heatmap(frame, sigma=self.hybrid_blob_sigma)
            else:
                self.current_heatmap = [list(row) for row in frame["heatmap"]]
            self.image.set_data(self.current_heatmap)
            updated_heatmap = True
            self.has_valid_heatmap = True
        elif frame.get("confidence") == "LOW_CONFIDENCE" and self.hold_last_valid and self.has_valid_heatmap:
            held_previous = True
        elif not self.hold_last_valid and _is_4x4_heatmap(frame.get("heatmap")):
            self.current_heatmap = [list(row) for row in frame["heatmap"]]
            self.image.set_data(self.current_heatmap)
            updated_heatmap = True

        frame["ui_updated"] = updated_heatmap
        frame["held_previous_valid_frame"] = held_previous
        frame["ui_held_reason"] = "LOW_CONFIDENCE" if held_previous else "NONE"
        self.last_update_time = datetime.now().isoformat(timespec="seconds")
        title = f"{frame.get('confidence', 'UNKNOWN')} | updated {self.last_update_time}"
        if held_previous:
            title = f"{title} | holding last valid heat map"
        self.ax.set_title(title)
        self.room_badge.set_color(room_status_colour(display_status))
        self.room_status_text.set_text(f"FINAL STATUS: {display_status}")
        self.status_text.set_text(frame_status_text(frame))
        self._update_ml_marker(frame)
        self._update_rti_centroid_marker(frame)
        self._update_rti_blob_markers(frame)
        self._update_hybrid_position_marker(frame)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        if _is_interactive_backend():
            plt.pause(0.01)

        return updated_heatmap

    def _draw_node_labels(self) -> None:
        positions = node_label_positions(self.geometry_config)
        if not positions:
            return

        xs = [position["x"] for position in positions]
        ys = [position["y"] for position in positions]
        scatter = self.ax.scatter(
            xs,
            ys,
            s=36,
            facecolors="none",
            edgecolors="cyan",
            linewidths=1.2,
            clip_on=False,
        )
        self.node_artists.append(scatter)

        for position in positions:
            text = self.ax.annotate(
                position["label"],
                (position["x"], position["y"]),
                xytext=(4, 4),
                textcoords="offset points",
                color="cyan",
                fontsize=8,
                ha="left",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.18", "fc": "black", "ec": "none", "alpha": 0.55},
                clip_on=False,
            )
            self.node_artists.append(text)

        self.ax.set_xlim(min(-0.5, min(xs) - 0.2), max(3.5, max(xs) + 0.2))
        self.ax.set_ylim(min(-0.5, min(ys) - 0.2), max(3.5, max(ys) + 0.2))

    def _update_ml_marker(self, frame: dict[str, Any]) -> None:
        if self.hybrid_hide_ml_outline or self._hide_ml_outline_for_display_mode():
            self.ml_cell_marker.set_visible(False)
            return
        display_status = display_room_status(frame)
        if display_status != "OCCUPIED":
            self.ml_cell_marker.set_visible(False)
            return
        if frame.get("ml_presence") != "OCCUPIED" or not frame.get("ml_cell_displayed"):
            self.ml_cell_marker.set_visible(False)
            return
        row = frame.get("ml_predicted_row")
        col = frame.get("ml_predicted_col")
        try:
            row_value = int(row)
            col_value = int(col)
        except (TypeError, ValueError):
            self.ml_cell_marker.set_visible(False)
            return
        if not (0 <= row_value <= 3 and 0 <= col_value <= 3):
            self.ml_cell_marker.set_visible(False)
            return
        self.ml_cell_marker.set_xy((col_value - 0.5, row_value - 0.5))
        self.ml_cell_marker.set_visible(True)

    def _update_rti_centroid_marker(self, frame: dict[str, Any]) -> None:
        if (
            self.hybrid_hide_rti_dot
            or self._hide_rti_dot_for_display_mode()
            or not self.show_rti_dot
            or not frame.get("rti_centroid_valid")
        ):
            self.rti_centroid_marker.set_visible(False)
            return
        if frame.get("location_confidence_level") == "LOW":
            self.rti_centroid_marker.set_visible(False)
            return
        try:
            x = float(frame["rti_centroid_x"])
            y = float(frame["rti_centroid_y"])
        except (KeyError, TypeError, ValueError):
            self.rti_centroid_marker.set_visible(False)
            return
        self.rti_centroid_marker.set_data([x], [y])
        self.rti_centroid_marker.set_visible(True)

    def _update_rti_blob_markers(self, frame: dict[str, Any]) -> None:
        centres = frame.get("rti_blob_centres")
        if not self.enable_blob_count or not frame.get("people_count_experimental") or not isinstance(centres, list):
            self.rti_blob_markers.set_visible(False)
            return
        offsets = []
        for centre in centres:
            try:
                row, col = centre
                offsets.append([float(col), float(row)])
            except (TypeError, ValueError):
                continue
        if not offsets:
            self.rti_blob_markers.set_visible(False)
            return
        self.rti_blob_markers.set_offsets(offsets)
        self.rti_blob_markers.set_visible(True)

    def _update_hybrid_position_marker(self, frame: dict[str, Any]) -> None:
        if self.hybrid_position_display_mode != HYBRID_DISPLAY_MARKER or not frame.get("hybrid_position_valid"):
            self.hybrid_position_marker.set_visible(False)
            return
        try:
            x = float(frame["hybrid_position_x"])
            y = float(frame["hybrid_position_y"])
        except (KeyError, TypeError, ValueError):
            self.hybrid_position_marker.set_visible(False)
            return
        self.hybrid_position_marker.set_data([x], [y])
        self.hybrid_position_marker.set_visible(True)

    def _should_show_hybrid_blob(self, frame: dict[str, Any], display_status: str) -> bool:
        return (
            self.hybrid_position_display_mode == HYBRID_DISPLAY_BLOB
            and display_status == "OCCUPIED"
            and bool(frame.get("hybrid_position_valid"))
        )

    def _should_use_display_heatmap(self, frame: dict[str, Any]) -> bool:
        return (
            self.display_heatmap_mode in DISPLAY_HEATMAP_BLOB_MODES
            and frame.get("display_heatmap_mode") == self.display_heatmap_mode
            and _is_4x4_heatmap(frame.get("display_heatmap"))
        )

    def _hide_ml_outline_for_display_mode(self) -> bool:
        return self.display_heatmap_mode in DISPLAY_HEATMAP_BLOB_MODES and self.hide_ml_outline_in_blob_mode

    def _hide_rti_dot_for_display_mode(self) -> bool:
        return self.display_heatmap_mode in DISPLAY_HEATMAP_BLOB_MODES and self.hide_rti_dot_in_blob_mode


def validate_hybrid_position_display_mode(value: str) -> str:
    mode = str(value).lower()
    if mode not in HYBRID_DISPLAY_MODES:
        raise ValueError(f"hybrid_position_display_mode must be one of: {', '.join(sorted(HYBRID_DISPLAY_MODES))}")
    return mode


def validate_display_heatmap_mode(value: str) -> str:
    mode = str(value).lower()
    modes = {DISPLAY_HEATMAP_RAW, *DISPLAY_HEATMAP_BLOB_MODES}
    if mode not in modes:
        raise ValueError(f"display_heatmap_mode must be one of: {', '.join(sorted(modes))}")
    return mode


def validate_hybrid_blob_sigma(value: float) -> float:
    sigma = float(value)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("hybrid_blob_sigma must be greater than 0.0")
    return sigma


def hybrid_blob_heatmap(frame: dict[str, Any], sigma: float = 0.45) -> list[list[float]]:
    """Return a display-only Gaussian blob centred on the hybrid position."""
    sigma = validate_hybrid_blob_sigma(sigma)
    try:
        centre_row = float(frame["hybrid_position_row"])
        centre_col = float(frame["hybrid_position_col"])
    except (KeyError, TypeError, ValueError):
        return [row[:] for row in ZERO_HEATMAP_4X4]
    values = []
    for row in range(4):
        output_row = []
        for col in range(4):
            distance_squared = (row - centre_row) ** 2 + (col - centre_col) ** 2
            output_row.append(math.exp(-distance_squared / (2.0 * sigma * sigma)))
        values.append(output_row)
    peak = max(max(row) for row in values)
    if peak <= 0.0:
        return values
    return [[float(value / peak) for value in row] for row in values]


def _is_4x4_heatmap(value: Any) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    return all(isinstance(row, list) and len(row) == 4 for row in value)


def _node_sort_key(node_id: Any) -> tuple[int, str]:
    text = str(node_id)
    try:
        return int(text), text
    except ValueError:
        return 0, text


def _is_interactive_backend() -> bool:
    backend = matplotlib_backend_name().lower()
    return "agg" not in backend


def _format_optional_float(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"
