from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.manifest import (
    artifact_map,
    duration_seconds,
    elapsed_seconds,
    format_duration,
    is_orphaned_running,
    read_manifest,
    write_manifest,
)


def test_write_then_read_manifest_round_trips(tmp_path: Path) -> None:
    manifest = {"schema_version": 1, "steps": {"setup": {"status": "completed"}}}

    write_manifest(tmp_path, manifest)
    loaded = read_manifest(tmp_path)

    assert loaded["steps"] == {"setup": {"status": "completed"}}
    assert "updated_at" in loaded
    assert loaded["artifacts"] == artifact_map(tmp_path)


def test_read_manifest_falls_back_to_empty_on_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / "gui_manifest.json").write_text("{not valid json")

    loaded = read_manifest(tmp_path)

    assert loaded == {"steps": {}, "artifacts": artifact_map(tmp_path)}


def test_read_manifest_falls_back_to_empty_when_missing(tmp_path: Path) -> None:
    loaded = read_manifest(tmp_path)

    assert loaded == {"steps": {}, "artifacts": {}}


def test_artifact_map_only_lists_existing_files(tmp_path: Path) -> None:
    (tmp_path / "lit_review.md").write_text("review\n")

    result = artifact_map(tmp_path)

    assert result == {"lit_review.md": str(tmp_path / "lit_review.md")}


def test_duration_seconds_computes_from_iso_timestamps() -> None:
    record = {
        "started_at": "2024-01-01T00:00:00+00:00",
        "finished_at": "2024-01-01T00:00:12+00:00",
    }
    assert duration_seconds(record) == 12.0


def test_duration_seconds_is_none_when_missing_a_timestamp() -> None:
    assert duration_seconds({"started_at": "2024-01-01T00:00:00+00:00"}) is None
    assert duration_seconds({}) is None


def test_elapsed_seconds_computes_for_a_still_running_step() -> None:
    started = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    elapsed = elapsed_seconds({"started_at": started})
    assert elapsed is not None
    assert 4.5 < elapsed < 10


def test_elapsed_seconds_none_once_finished() -> None:
    record = {
        "started_at": "2024-01-01T00:00:00+00:00",
        "finished_at": "2024-01-01T00:00:12+00:00",
    }
    assert elapsed_seconds(record) is None


def test_elapsed_seconds_none_when_not_started() -> None:
    assert elapsed_seconds({}) is None


def test_is_orphaned_running_true_when_started_well_past_timeout() -> None:
    stale_start = (datetime.now(timezone.utc) - timedelta(seconds=100)).isoformat()
    record = {"status": "running", "started_at": stale_start}
    assert is_orphaned_running(record, timeout_seconds=10) is True


def test_is_orphaned_running_false_when_within_timeout() -> None:
    recent_start = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    record = {"status": "running", "started_at": recent_start}
    assert is_orphaned_running(record, timeout_seconds=1800) is False


def test_is_orphaned_running_false_for_non_running_status() -> None:
    stale_start = (datetime.now(timezone.utc) - timedelta(seconds=100)).isoformat()
    assert is_orphaned_running({"status": "completed", "started_at": stale_start}, 10) is False
    assert is_orphaned_running({"status": "failed", "started_at": stale_start}, 10) is False


def test_is_orphaned_running_false_when_started_at_missing() -> None:
    assert is_orphaned_running({"status": "running"}, timeout_seconds=10) is False


def test_format_duration_boundaries() -> None:
    assert format_duration(12) == "12s"
    assert format_duration(59) == "59s"
    assert format_duration(60) == "1m 0s"
    assert format_duration(270) == "4m 30s"
    assert format_duration(3600) == "1h 0m"
    assert format_duration(3780) == "1h 3m"
