#!/usr/bin/env python3
"""
Robust UDP Logger for ESP32 Wi-Fi Sensing / RTI (Scientific-ready)
- Supports JSON Lines and KV strings with auto-detect
- Rotates logs every N minutes
- Writes: raw JSONL, clean CSV (valid packets), errors log (bad lines)
- Per-source + per-(tx,rx) seq loss/dup tracking
- Sliding-window online stats: pps, loss%, RSSI mean/std per link
- Graceful shutdown + forced flush/close

Author: Wi-Fi Sensing/RTI Engineer
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import queue
import re
import signal
import socket
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Callable, Deque, Dict, Optional, Tuple


# ----------------------------
# Config
# ----------------------------

@dataclass
class Config:
    bind_ip: str = "0.0.0.0"
    port: int = 5555
    outdir: str = "wifi_sensing_logs"
    rotation_minutes: int = 10

    # sliding window for link stats
    window_seconds: int = 30
    stats_every_seconds: float = 2.0

    # IO safety
    flush_every_seconds: float = 5.0
    enable_fsync: bool = True

    # display
    top_k_links: Optional[int] = 8
    clear_screen: bool = True

    # internal
    udp_buf_bytes: int = 4096
    version: str = "3.0.0"


# ----------------------------
# Parsing
# ----------------------------

_KV_PAIR_RE = re.compile(r"(?P<k>[A-Za-z0-9_\-\.]+)\s*=\s*(?P<v>[^,; ]+)")


def detect_format(line: str) -> str:
    s = line.strip()
    if not s:
        return "empty"
    if s.startswith("{") and s.endswith("}"):
        try:
            json.loads(s)
            return "json"
        except Exception:
            pass
    if "=" in s:
        return "kv"
    return "unknown"


def parse_json_line(line: str) -> Dict[str, Any]:
    obj = json.loads(line.strip())
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


def parse_kv_line(line: str) -> Dict[str, Any]:
    s = line.strip()
    if not s:
        raise ValueError("Empty KV line")

    matches = list(_KV_PAIR_RE.finditer(s))
    if not matches:
        raise ValueError("No key=value pairs found")

    out: Dict[str, Any] = {}
    for m in matches:
        k = m.group("k").strip()
        v_raw = m.group("v").strip()

        v_lower = v_raw.lower()
        if v_lower in ("true", "false"):
            out[k] = (v_lower == "true")
            continue
        try:
            out[k] = int(v_raw)
            continue
        except Exception:
            pass
        try:
            out[k] = float(v_raw)
            continue
        except Exception:
            pass
        out[k] = v_raw

    return out


def parse_packet(line: str) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
    fmt = detect_format(line)
    try:
        if fmt == "json":
            return parse_json_line(line), "json", None
        if fmt == "kv":
            return parse_kv_line(line), "kv", None
        if fmt == "empty":
            return None, "empty", "empty_line"
        return None, "unknown", "unknown_format"
    except Exception as e:
        return None, fmt, f"parse_error:{e}"


# ----------------------------
# Statistics
# ----------------------------

class RecentSeqSet:
    """Bounded memory recent sequence tracker (for duplicate detection)."""
    def __init__(self, maxlen: int = 256):
        self.maxlen = maxlen
        self._dq: Deque[int] = deque()
        self._set = set()

    def seen(self, seq: int) -> bool:
        return seq in self._set

    def add(self, seq: int) -> None:
        if seq in self._set:
            return
        self._dq.append(seq)
        self._set.add(seq)
        while len(self._dq) > self.maxlen:
            old = self._dq.popleft()
            self._set.discard(old)


class LinkWindowStats:
    """
    Sliding window stats for one logical link:
    - window pps
    - window loss%
    - RSSI mean/std
    - cumulative counters also stored
    """
    def __init__(self, window_seconds: int):
        self.window_seconds = float(window_seconds)

        # (ts, rssi)
        self._rssi_ts: Deque[Tuple[float, float]] = deque()

        # (ts, ok_count, lost_count, dup_count)
        self._events: Deque[Tuple[float, int, int, int]] = deque()

        # cumulative
        self.total_ok = 0
        self.total_lost = 0
        self.total_dup = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._rssi_ts and self._rssi_ts[0][0] < cutoff:
            self._rssi_ts.popleft()
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def update(self, now: float, rssi: Optional[float], ok_inc: int, lost_inc: int, dup_inc: int) -> None:
        self._prune(now)

        # record event
        self._events.append((now, ok_inc, lost_inc, dup_inc))

        if rssi is not None:
            self._rssi_ts.append((now, float(rssi)))

        self.total_ok += ok_inc
        self.total_lost += lost_inc
        self.total_dup += dup_inc

    def snapshot(self, now: float) -> Dict[str, Any]:
        self._prune(now)

        ok_w = sum(e[1] for e in self._events)
        lost_w = sum(e[2] for e in self._events)
        dup_w = sum(e[3] for e in self._events)

        denom = ok_w + lost_w
        loss_pct_w = (100.0 * lost_w / denom) if denom > 0 else 0.0
        pps = ok_w / self.window_seconds if self.window_seconds > 0 else 0.0

        rssi_vals = [v for _, v in self._rssi_ts]
        if rssi_vals:
            mu = fmean(rssi_vals)
            sigma = pstdev(rssi_vals) if len(rssi_vals) > 1 else 0.0
        else:
            mu, sigma = 0.0, 0.0

        return {
            "pps": pps,
            "loss_pct": loss_pct_w,
            "dup_w": dup_w,
            "ok_w": ok_w,
            "lost_w": lost_w,
            "rssi_mean": mu,
            "rssi_std": sigma,
            "total_ok": self.total_ok,
            "total_lost": self.total_lost,
            "total_dup": self.total_dup,
        }


# ----------------------------
# Logger Core
# ----------------------------

CLEAN_CSV_FIELDS = [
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
    "payload_json",  # full parsed dict (without internal meta), compact JSON string
]


class WifiSensingUDPLogger:
    def __init__(
        self,
        cfg: Config,
        on_valid_record: Optional[Callable[[Dict[str, Any]], None]] = None,
        callback_queue_size: int = 1000,
    ):
        self.cfg = cfg
        self.running = False
        self.on_valid_record = on_valid_record
        self.callback_queue_size = callback_queue_size
        self.callback_queue: Optional[queue.Queue[Dict[str, Any]]] = None
        self.callback_stop = threading.Event()
        self.callback_thread: Optional[threading.Thread] = None

        self.base_dir = Path(cfg.outdir)
        self.session_dir = self.base_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.raw_dir = self.session_dir / "raw"
        self.proc_dir = self.session_dir / "processed"
        self.err_dir = self.session_dir / "errors"

        self.sock: Optional[socket.socket] = None
        self.raw_f = None
        self.err_f = None
        self.csv_f = None
        self.csv_writer: Optional[csv.DictWriter] = None

        self.last_rotation = 0.0
        self.last_flush = 0.0
        self.last_stats = 0.0

        # seq tracking per (src_ip, tx, rx)
        self.last_seq: Dict[Tuple[str, str, str], int] = {}
        self.recent_seqs: Dict[Tuple[str, str, str], RecentSeqSet] = defaultdict(lambda: RecentSeqSet(maxlen=256))

        # window stats:
        # per source+link for seq correctness
        self.src_link_stats: Dict[Tuple[str, str, str], LinkWindowStats] = defaultdict(lambda: LinkWindowStats(cfg.window_seconds))
        # aggregated by (tx, rx) across sources
        self.link_stats: Dict[Tuple[str, str], LinkWindowStats] = defaultdict(lambda: LinkWindowStats(cfg.window_seconds))
        # global
        self.global_stats = LinkWindowStats(cfg.window_seconds)

        # counts
        self.total_bad = 0
        self.total_recv = 0

        self._setup_dirs()
        self._setup_logging()
        self._setup_callback_worker()
        self._setup_signals()
        self._write_meta()

    # ---------- setup ----------

    def _setup_dirs(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(exist_ok=True)
        self.proc_dir.mkdir(exist_ok=True)
        self.err_dir.mkdir(exist_ok=True)

    def _setup_logging(self) -> None:
        log_path = self.session_dir / "logger.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        )
        self.log = logging.getLogger("udp_logger")

    def _setup_signals(self) -> None:
        def _handler(signum, _frame):
            self.log.info(f"Signal {signum} received -> stopping...")
            self.stop()

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

    def _write_meta(self) -> None:
        meta = {
            "version": self.cfg.version,
            "start_time_iso": datetime.now().isoformat(),
            "config": asdict(self.cfg),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
        }
        with open(self.session_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _setup_callback_worker(self) -> None:
        if self.on_valid_record is None:
            return

        self.callback_queue = queue.Queue(maxsize=max(1, self.callback_queue_size))
        self.callback_thread = threading.Thread(
            target=self._callback_worker_loop,
            name="valid_record_callback_worker",
            daemon=True,
        )
        self.callback_thread.start()

    def _callback_worker_loop(self) -> None:
        while not self.callback_stop.is_set() or (self.callback_queue and not self.callback_queue.empty()):
            if self.callback_queue is None or self.on_valid_record is None:
                return
            try:
                record = self.callback_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                self.on_valid_record(record)
            except Exception as e:
                self.log.warning(f"Valid-record callback failed: {e}")
            finally:
                self.callback_queue.task_done()

    def _emit_valid_record(self, record: Dict[str, Any]) -> None:
        if self.callback_queue is None:
            return
        try:
            self.callback_queue.put_nowait(record)
        except queue.Full:
            self.log.warning("Valid-record callback queue is full; dropping live callback record")

    def _stop_callback_worker(self) -> None:
        self.callback_stop.set()
        if self.callback_thread and self.callback_thread.is_alive():
            self.callback_thread.join(timeout=1.0)

    # ---------- rotation / IO ----------

    def _rotate_files(self) -> None:
        self._close_files()

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        raw_path = self.raw_dir / f"data_{stamp}.jsonl"
        err_path = self.err_dir / f"errors_{stamp}.log"
        csv_path = self.proc_dir / f"clean_{stamp}.csv"

        self.raw_f = open(raw_path, "a", encoding="utf-8", buffering=1)
        self.err_f = open(err_path, "a", encoding="utf-8", buffering=1)
        self.csv_f = open(csv_path, "w", encoding="utf-8", newline="")

        self.csv_writer = csv.DictWriter(self.csv_f, fieldnames=CLEAN_CSV_FIELDS, extrasaction="ignore")
        self.csv_writer.writeheader()

        self.last_rotation = time.time()
        self.log.info(f"Rotated files -> raw={raw_path.name}, clean={csv_path.name}, errors={err_path.name}")

    def _flush_files(self) -> None:
        try:
            for f in (self.raw_f, self.err_f, self.csv_f):
                if f:
                    f.flush()
                    if self.cfg.enable_fsync:
                        os.fsync(f.fileno())
        except Exception as e:
            self.log.warning(f"Flush/fsync failed: {e}")

        self.last_flush = time.time()

    def _close_files(self) -> None:
        for f in (self.raw_f, self.err_f, self.csv_f):
            try:
                if f:
                    f.flush()
                    if self.cfg.enable_fsync:
                        os.fsync(f.fileno())
                    f.close()
            except Exception:
                pass
        self.raw_f = self.err_f = self.csv_f = None
        self.csv_writer = None

    # ---------- network ----------

    def _open_socket(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.cfg.bind_ip, self.cfg.port))
        self.sock.settimeout(1.0)
        self.log.info(f"Listening UDP on {self.cfg.bind_ip}:{self.cfg.port}")

    # ---------- packet validation helpers ----------

    @staticmethod
    def _get_field(d: Dict[str, Any], *names: str) -> Optional[Any]:
        for n in names:
            if n in d:
                return d[n]
        return None

    def _validate_and_normalize(self, pkt: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """
        Returns: (is_valid, reason_if_invalid, normalized_fields)
        """
        tx = self._get_field(pkt, "tx", "TX", "transmitter")
        rx = self._get_field(pkt, "rx", "RX", "receiver")
        rssi = self._get_field(pkt, "rssi", "RSSI")
        seq = self._get_field(pkt, "seq", "SEQ", "sequence")

        if tx is None or rx is None or rssi is None or seq is None:
            return False, "missing_required_fields(tx,rx,rssi,seq)", {}

        # normalize to strings for keys
        tx_s = str(tx)
        rx_s = str(rx)

        try:
            seq_i = int(seq)
        except Exception:
            return False, "bad_seq_int", {}

        try:
            rssi_f = float(rssi)
        except Exception:
            return False, "bad_rssi_float", {}

        node_ts = self._get_field(pkt, "node_ts", "ts", "timestamp", "nodeTime")

        return True, None, {
            "tx": tx_s,
            "rx": rx_s,
            "seq": seq_i,
            "rssi": rssi_f,
            "node_ts": "" if node_ts is None else str(node_ts),
        }

    # ---------- seq loss/dup ----------

    @staticmethod
    def _seq_gap(prev: int, curr: int) -> int:
        """
        Computes number of lost packets between prev and curr, considering 16-bit wrap.
        Returns 0..65535-ish (sanity limited by caller).
        """
        MOD = 65536
        expected = (prev + 1) % MOD
        if curr == expected:
            return 0

        # forward distance (wrap-aware)
        dist = (curr - prev) % MOD
        gap = dist - 1
        if gap < 0:
            return 0
        return gap

    def _update_seq_and_stats(
        self,
        now: float,
        src_ip: str,
        tx: str,
        rx: str,
        seq: int,
        rssi: float
    ) -> None:
        """
        Updates per-source-link seq tracking and window stats.
        """
        key_src_link = (src_ip, tx, rx)
        key_link = (tx, rx)

        ok_inc = 1
        lost_inc = 0
        dup_inc = 0

        # duplicate detection (bounded memory)
        recent = self.recent_seqs[key_src_link]
        if recent.seen(seq):
            dup_inc = 1
        recent.add(seq)

        # loss estimation using last_seq (wrap-aware)
        if key_src_link in self.last_seq:
            prev = self.last_seq[key_src_link]
            if seq == prev:
                dup_inc = max(dup_inc, 1)
            else:
                gap = self._seq_gap(prev, seq)
                # sanity limit to avoid nonsense jumps
                if 0 < gap < 2000:
                    lost_inc = gap
        self.last_seq[key_src_link] = seq

        # update window stats (per src-link, aggregated link, global)
        self.src_link_stats[key_src_link].update(now, rssi, ok_inc, lost_inc, dup_inc)
        self.link_stats[key_link].update(now, rssi, ok_inc, lost_inc, dup_inc)
        self.global_stats.update(now, rssi, ok_inc, lost_inc, dup_inc)

    # ---------- processing ----------

    def _log_error(self, now: float, addr: Tuple[str, int], raw: str, reason: str, fmt: str) -> None:
        self.total_bad += 1
        err_entry = {
            "time_unix": now,
            "time_iso": datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
            "src_ip": addr[0],
            "src_port": addr[1],
            "format": fmt,
            "reason": reason,
            "raw": raw[:500],
        }
        if self.err_f:
            self.err_f.write(json.dumps(err_entry, ensure_ascii=False) + "\n")

        # also store in raw (marked invalid) for full traceability
        if self.raw_f:
            self.raw_f.write(json.dumps({"_invalid": True, **err_entry}, ensure_ascii=False) + "\n")

    def _write_raw(self, obj: Dict[str, Any]) -> None:
        if self.raw_f:
            self.raw_f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _write_clean_csv(
        self,
        now: float,
        addr: Tuple[str, int],
        fmt: str,
        norm: Dict[str, Any],
        payload_dict: Dict[str, Any]
    ) -> None:
        if not self.csv_writer:
            return
        pc_iso = datetime.fromtimestamp(now).isoformat(timespec="milliseconds")
        payload_json = json.dumps(payload_dict, ensure_ascii=False, separators=(",", ":"))
        row = {
            "pc_time_iso": pc_iso,
            "pc_time_unix": f"{now:.6f}",
            "src_ip": addr[0],
            "src_port": str(addr[1]),
            "format": fmt,
            "tx": norm["tx"],
            "rx": norm["rx"],
            "seq": str(norm["seq"]),
            "rssi": f"{norm['rssi']:.2f}",
            "node_ts": norm.get("node_ts", ""),
            "payload_json": payload_json,
        }
        self.csv_writer.writerow(row)

        clean_record = {
            "pc_time_iso": pc_iso,
            "pc_time_unix": float(now),
            "src_ip": addr[0],
            "src_port": int(addr[1]),
            "format": fmt,
            "tx": norm["tx"],
            "rx": norm["rx"],
            "seq": int(norm["seq"]),
            "rssi": float(norm["rssi"]),
            "node_ts": norm.get("node_ts", ""),
            "payload_json": payload_json,
            "link_key": f"{norm['tx']}->{norm['rx']}",
        }
        self._emit_valid_record(clean_record)

    # ---------- UI stats ----------

    def _print_stats(self) -> None:
        now = time.time()
        if not (now - self.last_stats >= self.cfg.stats_every_seconds):
            return

        self.last_stats = now

        if self.cfg.clear_screen:
            os.system("cls" if os.name == "nt" else "clear")

        g = self.global_stats.snapshot(now)

        print("=" * 88)
        print(f"Wi-Fi Sensing UDP Logger v{self.cfg.version} | session={self.session_dir.name}")
        print(f"Listening: {self.cfg.bind_ip}:{self.cfg.port} | window={self.cfg.window_seconds}s | rotation={self.cfg.rotation_minutes}min")
        print("=" * 88)

        print("\n[GLOBAL]")
        print(f"  recv_ok_total={g['total_ok']}  bad_total={self.total_bad}  dup_total={g['total_dup']}  lost_total={g['total_lost']}")
        print(f"  pps={g['pps']:.2f}  loss%={g['loss_pct']:.2f}  rssi_mean={g['rssi_mean']:.2f}  rssi_std={g['rssi_std']:.2f}")

        # Top links by window ok count
        items = []
        for (tx, rx), st in self.link_stats.items():
            snap = st.snapshot(now)
            items.append(((tx, rx), snap))
        items.sort(key=lambda x: x[1]["ok_w"], reverse=True)
        if self.cfg.top_k_links is None:
            displayed = items
            display_label = f"all {len(items)} active links"
        else:
            link_limit = max(1, self.cfg.top_k_links)
            displayed = items[:link_limit]
            display_label = f"top {min(link_limit, len(items))} of {len(items)} active links"

        print(f"\n[TOP LINKS]  (aggregated across sources; {display_label})")
        print(f"{'link(tx->rx)':<18} {'pps':>7} {'loss%':>8} {'rssi_mu':>9} {'rssi_std':>9} {'ok_w':>7} {'lost_w':>8} {'dup_w':>7}")
        print("-" * 88)
        for (tx, rx), s in displayed:
            print(
                f"{(tx+'->'+rx):<18} "
                f"{s['pps']:>7.2f} {s['loss_pct']:>8.2f} "
                f"{s['rssi_mean']:>9.2f} {s['rssi_std']:>9.2f} "
                f"{s['ok_w']:>7d} {s['lost_w']:>8d} {s['dup_w']:>7d}"
            )

        # file/rotation info
        rot_in = max(0.0, self.cfg.rotation_minutes * 60 - (now - self.last_rotation))
        print("\n[FILES]")
        print(f"  next_rotation_in={rot_in:.0f}s  flush_every={self.cfg.flush_every_seconds}s  fsync={'on' if self.cfg.enable_fsync else 'off'}")
        print("Press Ctrl+C to stop.\n")

    # ---------- lifecycle ----------

    def run(self) -> None:
        self.running = True
        self._open_socket()
        self._rotate_files()
        self.last_flush = time.time()
        self.last_stats = time.time()

        try:
            while self.running:
                now = time.time()

                # rotation
                if now - self.last_rotation >= self.cfg.rotation_minutes * 60:
                    self._rotate_files()

                # receive
                try:
                    data, addr = self.sock.recvfrom(self.cfg.udp_buf_bytes)  # type: ignore[union-attr]
                    self.total_recv += 1
                except socket.timeout:
                    data, addr = None, None
                except Exception as e:
                    self.log.error(f"Socket recv error: {e}")
                    data, addr = None, None

                # process packet if received
                if data is not None and addr is not None:
                    raw_line = data.decode("utf-8", errors="ignore").strip()
                    pkt, fmt, perr = parse_packet(raw_line)

                    if pkt is None:
                        self._log_error(now, addr, raw_line, perr or "parse_failed", fmt)
                    else:
                        valid, reason, norm = self._validate_and_normalize(pkt)

                        # write raw always (for reproducibility)
                        raw_obj = {
                            "_time_unix": now,
                            "_time_iso": datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
                            "_src_ip": addr[0],
                            "_src_port": addr[1],
                            "_format": fmt,
                            "_valid": bool(valid),
                            "_error": None if valid else reason,
                            "payload": pkt,
                        }
                        self._write_raw(raw_obj)

                        if not valid:
                            self._log_error(now, addr, raw_line, reason or "invalid_packet", fmt)
                        else:
                            # update seq & window stats using per-source link
                            self._update_seq_and_stats(
                                now=now,
                                src_ip=addr[0],
                                tx=norm["tx"],
                                rx=norm["rx"],
                                seq=norm["seq"],
                                rssi=norm["rssi"],
                            )
                            # write clean CSV
                            self._write_clean_csv(now, addr, fmt, norm, pkt)

                # periodic flush
                now2 = time.time()
                if now2 - self.last_flush >= self.cfg.flush_every_seconds:
                    self._flush_files()

                # periodic stats
                self._print_stats()

        finally:
            self.stop()

    def stop(self) -> None:
        if not self.running and self.sock is None:
            self._stop_callback_worker()
            return

        self.running = False
        self.log.info("Stopping...")

        # final flush/close
        try:
            self._flush_files()
        except Exception:
            pass

        # save final summary
        try:
            now = time.time()
            final = {
                "end_time_iso": datetime.fromtimestamp(now).isoformat(),
                "global": self.global_stats.snapshot(now),
                "bad_total": self.total_bad,
                "recv_total": self.total_recv,
                "links_aggregated": {},
            }
            # save aggregated link snapshots
            for (tx, rx), st in self.link_stats.items():
                final["links_aggregated"][f"{tx}->{rx}"] = st.snapshot(now)

            with open(self.session_dir / "final_statistics.json", "w", encoding="utf-8") as f:
                json.dump(final, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.log.warning(f"Failed to save final statistics: {e}")

        # close files + socket
        try:
            self._close_files()
        except Exception:
            pass

        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        self.sock = None

        self._stop_callback_worker()

        self.log.info("Stopped cleanly.")


# ----------------------------
# CLI
# ----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Scientific UDP Logger for ESP32 Wi-Fi Sensing / RTI")
    ap.add_argument("--ip", default="0.0.0.0", help="Bind IP (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=5555, help="UDP port (default: 5555)")
    ap.add_argument("--outdir", default="wifi_sensing_logs", help="Output base directory")

    ap.add_argument("--rotation", type=int, default=10, help="Rotate logs every N minutes (default: 10)")
    ap.add_argument("--window", type=int, default=30, help="Sliding window seconds for stats (default: 30)")
    ap.add_argument("--stats-every", type=float, default=2.0, help="Print stats every N seconds (default: 2.0)")
    ap.add_argument("--flush-every", type=float, default=5.0, help="Flush files every N seconds (default: 5.0)")

    ap.add_argument(
        "--topk",
        "--top-links",
        dest="top_links",
        type=int,
        default=8,
        help="Top K links to show in the live console (default: 8)",
    )
    ap.add_argument(
        "--show-all-links",
        action="store_true",
        help="Show every active link in the live console; useful for RTI mesh testing",
    )
    ap.add_argument("--no-clear", action="store_true", help="Do not clear screen on stats refresh")
    ap.add_argument("--no-fsync", action="store_true", help="Disable os.fsync on flush (faster, less safe)")

    return ap


def main() -> None:
    ap = build_argparser()
    args = ap.parse_args()

    cfg = Config(
        bind_ip=args.ip,
        port=args.port,
        outdir=args.outdir,
        rotation_minutes=args.rotation,
        window_seconds=args.window,
        stats_every_seconds=args.stats_every,
        flush_every_seconds=args.flush_every,
        top_k_links=None if args.show_all_links else args.top_links,
        clear_screen=(not args.no_clear),
        enable_fsync=(not args.no_fsync),
    )

    logger = WifiSensingUDPLogger(cfg)
    logger.run()


if __name__ == "__main__":
    main()
