import json
from pathlib import Path

from host.processing.baseline import build_baseline_from_csv
from scripts.run_replay import build_replay_frames, write_frames_jsonl


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_BASELINE_CSV = REPO_ROOT / "data" / "samples" / "sample_baseline_clean.csv"
SAMPLE_LIVE_CSV = REPO_ROOT / "data" / "samples" / "sample_live_clean.csv"
GEOMETRY_JSON = REPO_ROOT / "config" / "nodes.json"


def test_sample_offline_pipeline_writes_valid_frames(tmp_path):
    baseline_json = tmp_path / "baseline.json"
    frames_jsonl = tmp_path / "frames" / "replay_frames.jsonl"

    build_baseline_from_csv(
        SAMPLE_BASELINE_CSV,
        baseline_json,
        min_samples_per_link=5,
    )
    frames = build_replay_frames(
        SAMPLE_LIVE_CSV,
        baseline_json,
        GEOMETRY_JSON,
        window_seconds=1.0,
        min_active_links=3,
    )

    assert len(frames) >= 1
    for frame in frames:
        assert {
            "heatmap",
            "confidence",
            "active_links",
            "y",
            "packet_count",
            "active_measurement_count",
            "peak_cell",
        }.issubset(frame)
        assert len(frame["heatmap"]) == 4
        assert all(len(row) == 4 for row in frame["heatmap"])
        values = [value for row in frame["heatmap"] for value in row]
        assert all(0.0 <= value <= 1.0 for value in values)

    write_frames_jsonl(frames, frames_jsonl)

    saved_frames = [json.loads(line) for line in frames_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(saved_frames) == len(frames)
    assert all("heatmap" in frame for frame in saved_frames)
