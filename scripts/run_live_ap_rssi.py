#!/usr/bin/env python3
"""Run existing UDP logger with live AP RSSI monitoring."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from host.live.ap_rssi_live import APRSSILiveAnalyzer, create_record_queue, enqueue_record
from host.logger.wifi_logger import Config, WifiSensingUDPLogger
from host.ui.live_ap_rssi import LiveAPRSSIUI


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live AP RSSI monitoring from incoming UDP logger packets")
    parser.add_argument("--ip", default="0.0.0.0", help="Logger bind IP")
    parser.add_argument("--port", type=int, default=5555, help="Logger UDP port")
    parser.add_argument("--outdir", default="wifi_sensing_logs", help="Logger output directory")
    parser.add_argument("--window-seconds", type=float, default=30.0, help="Rolling RSSI window seconds")
    parser.add_argument("--activity-threshold-db", type=float, default=3.0, help="ACTIVE threshold in dB")
    parser.add_argument("--ui-interval", type=float, default=0.5, help="UI refresh interval seconds")
    parser.add_argument("--frames-output", default="", help="Optional JSONL output path for live AP RSSI snapshots")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    record_queue = create_record_queue()

    def on_valid_record(record):
        if not enqueue_record(record_queue, record):
            # Keep the logger callback non-blocking. Dropped live records are still stored by the logger.
            pass

    cfg = Config(
        bind_ip=args.ip,
        port=args.port,
        outdir=args.outdir,
        clear_screen=False,
    )
    logger = WifiSensingUDPLogger(cfg, on_valid_record=on_valid_record)
    analyzer = APRSSILiveAnalyzer(
        window_seconds=args.window_seconds,
        activity_threshold_db=args.activity_threshold_db,
    )
    ui = LiveAPRSSIUI()
    frames_file = None

    if args.frames_output:
        frames_path = Path(args.frames_output)
        frames_path.parent.mkdir(parents=True, exist_ok=True)
        frames_file = open(frames_path, "a", encoding="utf-8")

    logger_thread = threading.Thread(target=logger.run, name="udp_logger", daemon=True)
    logger_thread.start()

    try:
        while logger_thread.is_alive():
            snapshot = analyzer.process_queue(record_queue)
            if frames_file:
                frames_file.write(
                    json.dumps(
                        {
                            "frame_created_ts": time.time(),
                            "mode": "ap_rssi_live",
                            "window_seconds": args.window_seconds,
                            "activity_threshold_db": args.activity_threshold_db,
                            "nodes": snapshot,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                frames_file.flush()
            ui.update(snapshot)
            time.sleep(args.ui_interval)
    except KeyboardInterrupt:
        logger.stop()
    finally:
        logger.stop()
        logger_thread.join(timeout=2.0)
        if frames_file:
            frames_file.close()


if __name__ == "__main__":
    main()
